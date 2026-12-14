//! GF(2^<=8) kernels for `aarch64` SVE2 (`svtbl_u8` split-nibble shuffle and
//! predicated bit-serial Barrett elementwise multiplication).
//!
//! Covers unpadded `GF(2^8)` (`Aes8`, `Rs8`, degree-8 `Polynomial`, `Normal`,
//! `Cantor`, `FanPaar8`) as well as padded degrees `2..=7` via `MASKED = true`
//! variants that mask padding bits on input reads and write zero padding bits
//! on output.

use simdispatch::arch::aarch64::{
    Sve2Token, svand_n_u8_x, svbool_t, svcmpne_n_u8, svdup_n_u8, sveor_u8_m, sveor_u8_x,
    svlsl_n_u8_x, svlsr_n_u8_x, svptrue_b8, svtbl_u8, svuint8_t, svwhilelt_b8_u64,
};

pub use super::super::gf8::{Coeffs, Prepared};
use super::super::{
    check_butterfly_pair, check_butterfly_rows, check_gather, check_scattered_offsets,
    radix2_dir_to_butterfly, split_disjoint_rows_mut,
};
use super::{cntb, ld_u8, ld1rq_u8_arr, st_u8, st_u8_pair};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::{NibbleTable, ScaleTable, ZERO_TABLE};

const RESOLVE_CHUNK: usize = 32;

#[target_feature(enable = "sve,sve2")]
#[inline]
pub(crate) fn tbl_mul(x: svuint8_t, lo_tbl: svuint8_t, hi_tbl: svuint8_t) -> svuint8_t {
    let pg = svptrue_b8();
    let p_lo = svtbl_u8(lo_tbl, svand_n_u8_x(pg, x, 0x0f));
    let p_hi = svtbl_u8(hi_tbl, svlsr_n_u8_x(pg, x, 4));
    sveor_u8_x(pg, p_lo, p_hi)
}

#[target_feature(enable = "sve,sve2")]
pub(crate) fn multiply_vectors_sve2(
    pg: svbool_t,
    mut a: svuint8_t,
    mut b: svuint8_t,
    degree: u32,
    red: u8,
    mask: u8,
) -> svuint8_t {
    if degree < 8 {
        a = svand_n_u8_x(pg, a, mask);
        b = svand_n_u8_x(pg, b, mask);
    }
    let v_red = svdup_n_u8(red);
    let carry_bit = 1u8 << (degree - 1);
    let mut product = svdup_n_u8(0);
    for round in 0..degree {
        let active = svcmpne_n_u8(pg, svand_n_u8_x(pg, b, 1), 0);
        product = sveor_u8_m(active, product, a);
        if round + 1 == degree {
            break;
        }
        let carry = svcmpne_n_u8(pg, svand_n_u8_x(pg, a, carry_bit), 0);
        a = svlsl_n_u8_x(pg, a, 1);
        if degree < 8 {
            a = svand_n_u8_x(pg, a, mask);
        }
        a = sveor_u8_m(carry, a, v_red);
        b = svlsr_n_u8_x(pg, b, 1);
    }
    product
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn mul_add_impl<const MASKED: bool>(
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
    mask: u8,
) {
    let (lo, hi) = table.halves();
    let lo_tbl = ld1rq_u8_arr(lo);
    let hi_tbl = ld1rq_u8_arr(hi);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg = svwhilelt_b8_u64(off, len)`
        //         activates only `0..(len - off).min(vl)`, every lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within `dst` and `src`.
        unsafe {
            let mut d = ld_u8(pg, dst, off);
            if MASKED {
                d = svand_n_u8_x(pg, d, mask);
            }
            let p = tbl_mul(ld_u8(pg, src, off), lo_tbl, hi_tbl);
            st_u8(pg, dst, off, sveor_u8_x(pg, d, p));
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn mul_into_impl(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    let (lo, hi) = table.halves();
    let lo_tbl = ld1rq_u8_arr(lo);
    let hi_tbl = ld1rq_u8_arr(hi);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` enables only
        //         `0..(len - off).min(vl)`, every lane is in-bounds of `dst` and `src`.
        // THUS:   `ld_u8` and `st_u8` access strictly valid slices.
        unsafe {
            let p = tbl_mul(ld_u8(pg, src, off), lo_tbl, hi_tbl);
            st_u8(pg, dst, off, p);
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn mul_assign_impl(dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    let lo_tbl = ld1rq_u8_arr(lo);
    let hi_tbl = ld1rq_u8_arr(hi);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len()` and `pg` enables only `0..(len - off).min(vl)`,
        //         `ld_u8` and `st_u8` stay strictly within `dst`.
        // THUS:   every active lane reads and updates initialized memory in `dst`.
        unsafe {
            let x = ld_u8(pg, dst, off);
            st_u8(pg, dst, off, tbl_mul(x, lo_tbl, hi_tbl));
        }
        off += vl;
    }
}

/// `dst ^= coeff * src` over VL-agnostic SVE2 `svtbl_u8` lanes.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn mul_add_sve2(_token: Sve2Token, dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "gf8::mul_add_sve2: length mismatch");
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `dst.len() == src.len()`,
    //         calling the `#[target_feature(enable = "sve,sve2")]` worker is sound.
    // THUS:   `mul_add_impl::<false>` executes validly.
    #[allow(unsafe_code)]
    unsafe {
        mul_add_impl::<false>(dst, table, src, 0xff);
    }
}

/// Masked `dst = (dst & mask) ^ (coeff * src)` for degrees `2..=7` via SVE2.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn mul_add_masked_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
    mask: u8,
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf8::mul_add_masked_sve2: length mismatch"
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `dst.len() == src.len()`,
    //         calling the `#[target_feature(enable = "sve,sve2")]` worker is sound.
    // THUS:   `mul_add_impl::<true>` executes validly.
    #[allow(unsafe_code)]
    unsafe {
        mul_add_impl::<true>(dst, table, src, mask);
    }
}

/// `dst = coeff * dst` over VL-agnostic SVE2 `svtbl_u8` lanes.
pub fn mul_assign_sve2(_token: Sve2Token, dst: &mut [u8], table: &impl NibbleTable) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2`, entering the `sve,sve2` worker is sound.
    // THUS:   `mul_assign_impl` accesses only initialized elements of `dst`.
    #[allow(unsafe_code)]
    unsafe {
        mul_assign_impl(dst, table);
    }
}

/// `dst = coeff * src` over VL-agnostic SVE2 `svtbl_u8` lanes.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn mul_into_sve2(_token: Sve2Token, dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "gf8::mul_into_sve2: length mismatch");
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `dst.len() == src.len()`,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   `mul_into_impl` accesses only valid ranges of `dst` and `src`.
    #[allow(unsafe_code)]
    unsafe {
        mul_into_impl(dst, table, src);
    }
}

/// # Safety
/// `off < dst_row.len()` must hold, and `pg` must enable only bytes in `0..(dst_row.len() - off).min(cntb())`.
#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
#[inline]
unsafe fn scatter_step<const ACC: bool, const MASKED: bool>(
    pg: svbool_t,
    dst_row: &mut [u8],
    off: usize,
    x: svuint8_t,
    lo_tbl: svuint8_t,
    hi_tbl: svuint8_t,
    mask: u8,
) {
    let idx_lo = svand_n_u8_x(pg, x, 0x0f);
    let idx_hi = svlsr_n_u8_x(pg, x, 4);
    let prod = sveor_u8_x(pg, svtbl_u8(lo_tbl, idx_lo), svtbl_u8(hi_tbl, idx_hi));
    let out = if ACC {
        // SAFETY: SINCE caller verified `off < dst_row.len()` and `pg` covers `0..(dst_row.len() - off).min(vl)`,
        //         `ld_u8` accesses strictly within `dst_row`.
        // THUS:   existing lane read is in-bounds.
        let d = unsafe { ld_u8(pg, dst_row, off) };
        let cur = if MASKED { svand_n_u8_x(pg, d, mask) } else { d };
        sveor_u8_x(pg, cur, prod)
    } else {
        prod
    };
    // SAFETY: SINCE caller verified `off < dst_row.len()` and `pg` covers `0..(dst_row.len() - off).min(vl)`,
    //         `st_u8` writes strictly within `dst_row`.
    // THUS:   existing lane store is in-bounds.
    unsafe { st_u8(pg, dst_row, off, out) };
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn scatter_impl<const ACC: bool, const MASKED: bool>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
    mask: u8,
) {
    let nrows = coeffs.count();
    let expected = nrows
        .checked_mul(row_len)
        .expect("scatter: row count overflows");
    assert_eq!(
        rows.len(),
        expected,
        "gf8::scatter_sve2: buffer length {} != {} rows * {row_len}",
        rows.len(),
        nrows,
    );
    assert_eq!(
        src.len(),
        row_len,
        "gf8::scatter_sve2: src length {} != row_len {row_len}",
        src.len(),
    );
    if nrows == 0 || row_len == 0 {
        return;
    }

    let vl = cntb();
    let (batch4, rem_rows) = rows.split_at_mut((nrows / 4) * 4 * row_len);
    let mut row_idx = 0usize;
    for chunk in batch4.chunks_exact_mut(4 * row_len) {
        let (r0, rest) = chunk.split_at_mut(row_len);
        let (r1, rest) = rest.split_at_mut(row_len);
        let (r2, r3) = rest.split_at_mut(row_len);
        let tbl0 = coeffs.table(row_idx);
        let tbl1 = coeffs.table(row_idx + 1);
        let tbl2 = coeffs.table(row_idx + 2);
        let tbl3 = coeffs.table(row_idx + 3);
        let lo0 = ld1rq_u8_arr(&tbl0.lo);
        let lo1 = ld1rq_u8_arr(&tbl1.lo);
        let lo2 = ld1rq_u8_arr(&tbl2.lo);
        let lo3 = ld1rq_u8_arr(&tbl3.lo);
        let hi0 = ld1rq_u8_arr(&tbl0.hi);
        let hi1 = ld1rq_u8_arr(&tbl1.hi);
        let hi2 = ld1rq_u8_arr(&tbl2.hi);
        let hi3 = ld1rq_u8_arr(&tbl3.hi);
        let mut off = 0usize;
        while off < row_len {
            let pg = svwhilelt_b8_u64(off as u64, row_len as u64);
            // SAFETY: SINCE `off < row_len`, `src.len() == row_len`, each of `r0..r3`
            //         has length `row_len`, and `pg` enables only `0..(row_len - off).min(vl)`,
            //         every `ld_u8`/`st_u8` operates strictly in-bounds.
            // THUS:   all four scatter destination rows and `src` stay within valid slice bounds.
            unsafe {
                let x = ld_u8(pg, src, off);
                scatter_step::<ACC, MASKED>(pg, r0, off, x, lo0, hi0, mask);
                scatter_step::<ACC, MASKED>(pg, r1, off, x, lo1, hi1, mask);
                scatter_step::<ACC, MASKED>(pg, r2, off, x, lo2, hi2, mask);
                scatter_step::<ACC, MASKED>(pg, r3, off, x, lo3, hi3, mask);
            }
            off += vl;
        }
        row_idx += 4;
    }

    for (offset, dst_row) in rem_rows.chunks_exact_mut(row_len).enumerate() {
        let tbl = coeffs.table(row_idx + offset);
        if ACC {
            mul_add_impl::<MASKED>(dst_row, tbl, src, mask);
        } else {
            mul_into_impl(dst_row, tbl, src);
        }
    }
}

/// `rows[i] ^= coeffs[i] * src` over contiguous rows, SVE2.
///
/// # Panics
/// Panics if `rows.len() != coeffs.count() * row_len` or `src.len() != row_len`.
pub fn mul_add_scatter_sve2(
    _token: Sve2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `scatter_impl` validates all
    //         row and source bounds before reading or writing, calling it is sound.
    // THUS:   only valid disjoint row slices are accessed.
    #[allow(unsafe_code)]
    unsafe {
        scatter_impl::<true, false>(rows, row_len, coeffs, src, 0xff);
    }
}

/// Masked `rows[i] = (rows[i] & mask) ^ (coeffs[i] * src)` for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if `rows.len() != coeffs.count() * row_len` or `src.len() != row_len`.
pub fn mul_add_scatter_masked_sve2(
    _token: Sve2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
    mask: u8,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `scatter_impl` checks bounds,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   all accesses stay within `rows` and `src`.
    #[allow(unsafe_code)]
    unsafe {
        scatter_impl::<true, true>(rows, row_len, coeffs, src, mask);
    }
}

/// `rows[i] = coeffs[i] * src` over contiguous rows, SVE2.
///
/// # Panics
/// Panics if `rows.len() != coeffs.count() * row_len` or `src.len() != row_len`.
pub fn mul_into_scatter_sve2(
    _token: Sve2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `scatter_impl` checks bounds,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   all accesses stay within `rows` and `src`.
    #[allow(unsafe_code)]
    unsafe {
        scatter_impl::<false, false>(rows, row_len, coeffs, src, 0xff);
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn gather_impl<const ACC: bool, const MASKED: bool>(
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
    mask: u8,
) {
    let count = coeffs.count();
    if count == 0 {
        if !ACC {
            dst.fill(0);
        } else if MASKED {
            for d in dst.iter_mut() {
                *d &= mask;
            }
        }
        return;
    }
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `check_gather` confirmed `srcs[t].len() == len == dst.len()`,
        //         `off < len`, and `pg` enables only `0..(len - off).min(vl)`, every
        //         load from `dst`/`srcs[t]` and store to `dst` stays in-bounds.
        // THUS:   all gather memory operations stay strictly inside `dst` and `srcs`.
        unsafe {
            let mut acc = if ACC {
                let d = ld_u8(pg, dst, off);
                if MASKED { svand_n_u8_x(pg, d, mask) } else { d }
            } else {
                svdup_n_u8(0)
            };
            for (term, &src) in srcs.iter().enumerate() {
                let tbl = coeffs.table(term);
                let x = ld_u8(pg, src, off);
                let p = tbl_mul(x, ld1rq_u8_arr(&tbl.lo), ld1rq_u8_arr(&tbl.hi));
                acc = sveor_u8_x(pg, acc, p);
            }
            st_u8(pg, dst, off, acc);
        }
        off += vl;
    }
}

/// `dst ^= sum(coeffs[i] * srcs[i])`, SVE2 `svtbl_u8`.
///
/// # Panics
/// Panics if `coeffs.count() != srcs.len()` or any `srcs[i].len() != dst.len()`.
pub fn mul_add_gather_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("gf8::mul_add_gather_sve2", dst, coeffs.count(), srcs);
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_gather` validated all
    //         source lengths against `dst.len()`, calling `gather_impl` is sound.
    // THUS:   every active lane access stays in-bounds.
    #[allow(unsafe_code)]
    unsafe {
        gather_impl::<true, false>(dst, coeffs, srcs, 0xff);
    }
}

/// Masked gather accumulate for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if `coeffs.count() != srcs.len()` or any `srcs[i].len() != dst.len()`.
pub fn mul_add_gather_masked_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
    mask: u8,
) {
    check_gather("gf8::mul_add_gather_masked_sve2", dst, coeffs.count(), srcs);
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_gather` validated lengths,
    //         calling `gather_impl` is sound.
    // THUS:   every active lane access stays in-bounds.
    #[allow(unsafe_code)]
    unsafe {
        gather_impl::<true, true>(dst, coeffs, srcs, mask);
    }
}

/// `dst = sum(coeffs[i] * srcs[i])`, SVE2 `svtbl_u8`.
///
/// # Panics
/// Panics if `coeffs.count() != srcs.len()` or any `srcs[i].len() != dst.len()`.
pub fn mul_into_gather_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("gf8::mul_into_gather_sve2", dst, coeffs.count(), srcs);
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_gather` validated lengths,
    //         calling `gather_impl` is sound.
    // THUS:   every active lane access stays in-bounds.
    #[allow(unsafe_code)]
    unsafe {
        gather_impl::<false, false>(dst, coeffs, srcs, 0xff);
    }
}

/// Masked gather overwrite for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if `coeffs.count() != srcs.len()` or any `srcs[i].len() != dst.len()`.
pub fn mul_into_gather_masked_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
    mask: u8,
) {
    check_gather(
        "gf8::mul_into_gather_masked_sve2",
        dst,
        coeffs.count(),
        srcs,
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_gather` validated lengths,
    //         calling `gather_impl` is sound.
    // THUS:   every active lane access stays in-bounds.
    #[allow(unsafe_code)]
    unsafe {
        gather_impl::<false, true>(dst, coeffs, srcs, mask);
    }
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn accum_tbl_sve(
    pg: svbool_t,
    acc: svuint8_t,
    idx_lo: svuint8_t,
    idx_hi: svuint8_t,
    tbl: &ScaleTable,
) -> svuint8_t {
    let prod = sveor_u8_x(
        pg,
        svtbl_u8(ld1rq_u8_arr(&tbl.lo), idx_lo),
        svtbl_u8(ld1rq_u8_arr(&tbl.hi), idx_hi),
    );
    sveor_u8_x(pg, acc, prod)
}

/// # Safety
/// Caller must guarantee `off < slice.len()` and every active byte lane in `pg` lies in-bounds.
#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
#[inline]
unsafe fn ld_masked_u8<const MASKED: bool>(
    pg: svbool_t,
    slice: &[u8],
    off: usize,
    mask: u8,
) -> svuint8_t {
    // SAFETY: SINCE caller guarantees `off < slice.len()` and active lanes of `pg` stay in-bounds,
    //         `ld_u8` reads strictly initialized memory within `slice`.
    // THUS:   optional bit masking operates on valid loaded lane bytes.
    let d = unsafe { ld_u8(pg, slice, off) };
    if MASKED { svand_n_u8_x(pg, d, mask) } else { d }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn matrix_group_impl<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool, const MASKED: bool>(
    rows: &mut [&mut [u8]],
    row_start: usize,
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    let count = rows.len();
    debug_assert!(count > 0 && count <= 4);
    let nterms = terms.len();
    if row_len == 0 {
        return;
    }
    if nterms == 0 {
        if OVERWRITE {
            for row in rows.iter_mut() {
                row.fill(0);
            }
        } else if MASKED {
            for row in rows.iter_mut() {
                for b in row.iter_mut() {
                    *b &= mask;
                }
            }
        }
        return;
    }

    let vl = cntb();
    let pg_full = svptrue_b8();
    let mut offset = 0usize;
    while offset < row_len {
        let pg = svwhilelt_b8_u64(offset as u64, row_len as u64);
        let mut acc0 = svdup_n_u8(0);
        let mut acc1 = svdup_n_u8(0);
        let mut acc2 = svdup_n_u8(0);
        let mut acc3 = svdup_n_u8(0);
        if !OVERWRITE {
            // SAFETY: SINCE `offset < row_len == rows[slot].len()` and `pg` enables only
            //         `0..(row_len - offset).min(vl)`, every `ld_u8` stays within its row.
            // THUS:   initial accumulator reads are strictly in-bounds.
            unsafe {
                acc0 = ld_masked_u8::<MASKED>(pg, rows[0], offset, mask);
                if count > 1 {
                    acc1 = ld_masked_u8::<MASKED>(pg, rows[1], offset, mask);
                }
                if count > 2 {
                    acc2 = ld_masked_u8::<MASKED>(pg, rows[2], offset, mask);
                }
                if count > 3 {
                    acc3 = ld_masked_u8::<MASKED>(pg, rows[3], offset, mask);
                }
            }
        }

        let mut term_base = 0usize;
        while term_base < nterms {
            let chunk = (nterms - term_base).min(RESOLVE_CHUNK);
            let mut tbls = [[&ZERO_TABLE; 4]; RESOLVE_CHUNK];
            for (k, entry) in tbls.iter_mut().take(chunk).enumerate() {
                let term = term_base + k;
                for (slot, dst_tbl) in entry.iter_mut().take(count).enumerate() {
                    *dst_tbl = terms.coefficient(term, row_start + slot).table;
                }
            }
            for (k, entry) in tbls.iter().take(chunk).enumerate() {
                let src = terms.source(term_base + k);
                // SAFETY: SINCE `terms.source(_).len() == row_len` was asserted and
                //         `offset < row_len`, `ld_u8` reads strictly within `src`.
                // THUS:   source lane load is in-bounds.
                let x = unsafe { ld_u8(pg, src, offset) };
                let idx_lo = svand_n_u8_x(pg_full, x, 0x0f);
                let idx_hi = svlsr_n_u8_x(pg_full, x, 4);
                acc0 = accum_tbl_sve(pg_full, acc0, idx_lo, idx_hi, entry[0]);
                if count > 1 {
                    acc1 = accum_tbl_sve(pg_full, acc1, idx_lo, idx_hi, entry[1]);
                }
                if count > 2 {
                    acc2 = accum_tbl_sve(pg_full, acc2, idx_lo, idx_hi, entry[2]);
                }
                if count > 3 {
                    acc3 = accum_tbl_sve(pg_full, acc3, idx_lo, idx_hi, entry[3]);
                }
            }
            term_base += chunk;
        }

        // SAFETY: SINCE `offset < row_len == rows[slot].len()` and `pg` activates only
        //         `0..(row_len - offset).min(vl)`, every `st_u8` writes strictly inside its row.
        // THUS:   only active output bytes in each row are modified.
        unsafe {
            st_u8(pg, rows[0], offset, acc0);
            if count > 1 {
                st_u8(pg, rows[1], offset, acc1);
            }
            if count > 2 {
                st_u8(pg, rows[2], offset, acc2);
            }
            if count > 3 {
                st_u8(pg, rows[3], offset, acc3);
            }
        }
        offset += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn matrix_contiguous_impl<
    M: Matrix<Prepared> + ?Sized,
    const OVERWRITE: bool,
    const MASKED: bool,
>(
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    assert!(
        row_len == 0 || dst.len().is_multiple_of(row_len),
        "gf8::matrix_sve2: dst length {} is not a multiple of row_len {row_len}",
        dst.len(),
    );
    if row_len == 0 || dst.is_empty() {
        return;
    }
    let nrows = dst.len() / row_len;
    for t in 0..terms.len() {
        assert_eq!(
            terms.source(t).len(),
            row_len,
            "gf8::matrix_sve2: term {t} source length {} != row_len {row_len}",
            terms.source(t).len(),
        );
    }

    let (batch4, rem_rows) = dst.split_at_mut((nrows / 4) * 4 * row_len);
    let mut row_start = 0usize;
    for chunk in batch4.chunks_exact_mut(4 * row_len) {
        let (r0, rest) = chunk.split_at_mut(row_len);
        let (r1, rest) = rest.split_at_mut(row_len);
        let (r2, r3) = rest.split_at_mut(row_len);
        let mut group = [r0, r1, r2, r3];
        matrix_group_impl::<M, OVERWRITE, MASKED>(&mut group, row_start, row_len, terms, mask);
        row_start += 4;
    }
    if !rem_rows.is_empty() {
        let rem_count = rem_rows.len() / row_len;
        let (r0, rest) = rem_rows.split_at_mut(row_len);
        if rem_count == 1 {
            matrix_group_impl::<M, OVERWRITE, MASKED>(&mut [r0], row_start, row_len, terms, mask);
        } else if rem_count == 2 {
            matrix_group_impl::<M, OVERWRITE, MASKED>(
                &mut [r0, rest],
                row_start,
                row_len,
                terms,
                mask,
            );
        } else {
            let (r1, r2) = rest.split_at_mut(row_len);
            matrix_group_impl::<M, OVERWRITE, MASKED>(
                &mut [r0, r1, r2],
                row_start,
                row_len,
                terms,
                mask,
            );
        }
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn matrix_at_impl<
    O: RowOffsets + ?Sized,
    M: Matrix<Prepared> + ?Sized,
    const OVERWRITE: bool,
    const MASKED: bool,
>(
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    let nrows = offsets.len();
    check_scattered_offsets("gf8::matrix_at_sve2", buf.len(), row_len, offsets);
    for t in 0..terms.len() {
        assert_eq!(
            terms.source(t).len(),
            row_len,
            "gf8::matrix_at_sve2: term {t} source length {} != row_len {row_len}",
            terms.source(t).len(),
        );
    }
    if nrows == 0 || row_len == 0 {
        return;
    }
    let mut row_start = 0usize;
    while row_start < nrows {
        let count = (nrows - row_start).min(4);
        let mut starts = [0usize; 4];
        for (slot, dst_start) in starts.iter_mut().take(count).enumerate() {
            *dst_start = offsets.row_start(row_start + slot);
        }
        let mut slots = split_disjoint_rows_mut::<4>(buf, row_len, &starts, count);
        matrix_group_impl::<M, OVERWRITE, MASKED>(
            &mut slots[..count],
            row_start,
            row_len,
            terms,
            mask,
        );
        row_start += count;
    }
}

/// Contiguous fused matrix-multiply-accumulate `dst += sum(coeff[t, r] * src[t])`, SVE2.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `row_len` or any source length differs.
pub fn mul_add_matrix_sve2_with<M: Matrix<Prepared> + ?Sized>(
    _token: Sve2Token,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `matrix_contiguous_impl` validates
    //         all row and source dimensions, entering the `sve,sve2` worker is sound.
    // THUS:   only valid row slices are accessed.
    #[allow(unsafe_code)]
    unsafe {
        matrix_contiguous_impl::<M, false, false>(dst, row_len, terms, 0xff);
    }
}

/// Contiguous fused matrix-multiply-overwrite `dst = sum(coeff[t, r] * src[t])`, SVE2.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `row_len` or any source length differs.
pub fn mul_into_matrix_sve2_with<M: Matrix<Prepared> + ?Sized>(
    _token: Sve2Token,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `matrix_contiguous_impl` validates
    //         geometry, entering the `sve,sve2` worker is sound.
    // THUS:   only valid row slices are accessed.
    #[allow(unsafe_code)]
    unsafe {
        matrix_contiguous_impl::<M, true, false>(dst, row_len, terms, 0xff);
    }
}

/// Masked contiguous matrix multiply for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `row_len` or any source length differs.
pub fn mul_matrix_masked_sve2_with<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    _token: Sve2Token,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `matrix_contiguous_impl` validates
    //         geometry, entering the `sve,sve2` worker is sound.
    // THUS:   only valid row slices are accessed.
    #[allow(unsafe_code)]
    unsafe {
        if OVERWRITE {
            matrix_contiguous_impl::<M, true, true>(dst, row_len, terms, mask);
        } else {
            matrix_contiguous_impl::<M, false, true>(dst, row_len, terms, mask);
        }
    }
}

/// Scattered fused matrix-multiply-accumulate, SVE2.
///
/// # Panics
/// Panics on out-of-bounds/overlapping row windows or source length mismatch.
pub fn mul_add_matrix_at_sve2_with<O: RowOffsets + ?Sized, M: Matrix<Prepared> + ?Sized>(
    _token: Sve2Token,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `matrix_at_impl` checks bounds
    //         and pairwise disjointness, entering the `sve,sve2` worker is sound.
    // THUS:   all row accesses stay within disjoint windows of `buf`.
    #[allow(unsafe_code)]
    unsafe {
        matrix_at_impl::<O, M, false, false>(buf, offsets, row_len, terms, 0xff);
    }
}

/// Scattered fused matrix-multiply-overwrite, SVE2.
///
/// # Panics
/// Panics on out-of-bounds/overlapping row windows or source length mismatch.
pub fn mul_into_matrix_at_sve2_with<O: RowOffsets + ?Sized, M: Matrix<Prepared> + ?Sized>(
    _token: Sve2Token,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `matrix_at_impl` validates bounds
    //         and pairwise disjointness, entering the `sve,sve2` worker is sound.
    // THUS:   all row accesses stay within disjoint windows of `buf`.
    #[allow(unsafe_code)]
    unsafe {
        matrix_at_impl::<O, M, true, false>(buf, offsets, row_len, terms, 0xff);
    }
}

/// Masked scattered matrix multiply for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics on out-of-bounds/overlapping row windows or source length mismatch.
pub fn mul_matrix_at_masked_sve2_with<
    O: RowOffsets + ?Sized,
    M: Matrix<Prepared> + ?Sized,
    const OVERWRITE: bool,
>(
    _token: Sve2Token,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `matrix_at_impl` checks bounds
    //         and pairwise disjointness, entering the `sve,sve2` worker is sound.
    // THUS:   all row accesses stay within disjoint windows of `buf`.
    #[allow(unsafe_code)]
    unsafe {
        if OVERWRITE {
            matrix_at_impl::<O, M, true, true>(buf, offsets, row_len, terms, mask);
        } else {
            matrix_at_impl::<O, M, false, true>(buf, offsets, row_len, terms, mask);
        }
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn mul_elementwise_impl(degree: u32, red: u8, mask: u8, dst: &mut [u8], a: &[u8], b: &[u8]) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg` enables only
        //         `0..(len - off).min(vl)`, every lane access stays inside `dst`, `a`, and `b`.
        // THUS:   all loads and stores are strictly in-bounds.
        unsafe {
            let xv = ld_u8(pg, a, off);
            let yv = ld_u8(pg, b, off);
            st_u8(
                pg,
                dst,
                off,
                multiply_vectors_sve2(pg, xv, yv, degree, red, mask),
            );
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn mul_elementwise_assign_impl(degree: u32, red: u8, mask: u8, dst: &mut [u8], src: &[u8]) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` enables only
        //         `0..(len - off).min(vl)`, every lane access stays inside `dst` and `src`.
        // THUS:   all loads and stores are strictly in-bounds.
        unsafe {
            let xv = ld_u8(pg, dst, off);
            let yv = ld_u8(pg, src, off);
            st_u8(
                pg,
                dst,
                off,
                multiply_vectors_sve2(pg, xv, yv, degree, red, mask),
            );
        }
        off += vl;
    }
}

/// `dst[i] = a[i] * b[i]` in degree-8 `GF(2)[x]/(x^8 + reduction)` over SVE2 lanes.
///
/// # Panics
/// Panics if the three slices differ in length.
pub fn mul_elementwise_sve2(_token: Sve2Token, reduction: u8, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert_eq!(
        dst.len(),
        a.len(),
        "gf8::mul_elementwise_sve2: dst/a mismatch"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "gf8::mul_elementwise_sve2: dst/b mismatch"
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and slice lengths match,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   all accesses stay within `dst`, `a`, and `b`.
    #[allow(unsafe_code)]
    unsafe {
        mul_elementwise_impl(8, reduction, 0xff, dst, a, b);
    }
}

/// `dst[i] *= src[i]` in degree-8 `GF(2)[x]/(x^8 + reduction)` over SVE2 lanes.
///
/// # Panics
/// Panics if the two slices differ in length.
pub fn mul_elementwise_assign_sve2(_token: Sve2Token, reduction: u8, dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf8::mul_elementwise_assign_sve2: dst/src mismatch"
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and slice lengths match,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   all accesses stay within `dst` and `src`.
    #[allow(unsafe_code)]
    unsafe {
        mul_elementwise_assign_impl(8, reduction, 0xff, dst, src);
    }
}

/// Masked polynomial elementwise `dst = a * b` for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if the three slices differ in length.
pub fn mul_elementwise_masked_sve2(
    _token: Sve2Token,
    degree: u32,
    red: u8,
    mask: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "gf8::mul_elementwise_masked_sve2: dst/a mismatch"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "gf8::mul_elementwise_masked_sve2: dst/b mismatch"
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and slice lengths match,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   all accesses stay within `dst`, `a`, and `b`.
    #[allow(unsafe_code)]
    unsafe {
        mul_elementwise_impl(degree, red, mask, dst, a, b);
    }
}

/// Masked polynomial elementwise `dst *= src` for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if the two slices differ in length.
pub fn mul_elementwise_assign_masked_sve2(
    _token: Sve2Token,
    degree: u32,
    red: u8,
    mask: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf8::mul_elementwise_assign_masked_sve2: dst/src mismatch"
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and slice lengths match,
    //         entering the `sve,sve2` worker is sound.
    // THUS:   all accesses stay within `dst` and `src`.
    #[allow(unsafe_code)]
    unsafe {
        mul_elementwise_assign_impl(degree, red, mask, dst, src);
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn butterfly_slice_sve2<const MASKED: bool>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
    mask: u8,
) {
    let (lo, hi) = table.halves();
    let len = low.len();
    let vl = cntb();
    if *lo == [0; 16] && *hi == [0; 16] {
        let zero = svdup_n_u8(0);
        let mut off = 0usize;
        while off < len {
            let pg = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` activates only
            //         `0..(len - off).min(vl)`, loads/stores stay strictly within `low` and `high`.
            // THUS:   every active lane access is in-bounds.
            unsafe {
                match dir {
                    ButterflyDir::Dit => {
                        let a = if MASKED {
                            svand_n_u8_x(pg, ld_u8(pg, low, off), mask)
                        } else {
                            ld_u8(pg, low, off)
                        };
                        if MASKED {
                            st_u8(pg, low, off, a);
                        }
                        st_u8(pg, high, off, a);
                    }
                    ButterflyDir::Dif => {
                        let diff = sveor_u8_x(pg, ld_u8(pg, low, off), ld_u8(pg, high, off));
                        let out_lo = if MASKED {
                            svand_n_u8_x(pg, diff, mask)
                        } else {
                            diff
                        };
                        st_u8(pg, low, off, out_lo);
                        st_u8(pg, high, off, zero);
                    }
                    ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                        let a = ld_u8(pg, low, off);
                        let b = ld_u8(pg, high, off);
                        let sum = sveor_u8_x(pg, a, b);
                        if MASKED {
                            st_u8(pg, low, off, svand_n_u8_x(pg, a, mask));
                            st_u8(pg, high, off, svand_n_u8_x(pg, sum, mask));
                        } else {
                            st_u8(pg, high, off, sum);
                        }
                    }
                }
            }
            off += vl;
        }
        return;
    }

    let lo_tbl = ld1rq_u8_arr(lo);
    let hi_tbl = ld1rq_u8_arr(hi);
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` activates only
        //         `0..(len - off).min(vl)`, loads/stores stay strictly within `low` and `high`.
        // THUS:   every active lane access is in-bounds.
        unsafe {
            let a = ld_u8(pg, low, off);
            let b = ld_u8(pg, high, off);
            match dir {
                ButterflyDir::Dit => {
                    let lhs = if MASKED { svand_n_u8_x(pg, a, mask) } else { a };
                    let out = sveor_u8_x(pg, lhs, tbl_mul(b, lo_tbl, hi_tbl));
                    st_u8_pair(pg, low, high, off, out, out);
                }
                ButterflyDir::Dif => {
                    let raw = sveor_u8_x(pg, a, b);
                    let diff = if MASKED {
                        svand_n_u8_x(pg, raw, mask)
                    } else {
                        raw
                    };
                    st_u8_pair(pg, low, high, off, diff, tbl_mul(diff, lo_tbl, hi_tbl));
                }
                ButterflyDir::AdditiveForward => {
                    let lhs = if MASKED { svand_n_u8_x(pg, a, mask) } else { a };
                    let rhs = if MASKED { svand_n_u8_x(pg, b, mask) } else { b };
                    let lo_v = sveor_u8_x(pg, lhs, tbl_mul(rhs, lo_tbl, hi_tbl));
                    st_u8_pair(pg, low, high, off, lo_v, sveor_u8_x(pg, lo_v, rhs));
                }
                ButterflyDir::AdditiveInverse => {
                    let lhs = if MASKED { svand_n_u8_x(pg, a, mask) } else { a };
                    let raw = sveor_u8_x(pg, a, b);
                    let hi_v = if MASKED {
                        svand_n_u8_x(pg, raw, mask)
                    } else {
                        raw
                    };
                    st_u8_pair(
                        pg,
                        low,
                        high,
                        off,
                        sveor_u8_x(pg, lhs, tbl_mul(hi_v, lo_tbl, hi_tbl)),
                        hi_v,
                    );
                }
            }
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn butterfly_rows_impl<T: NibbleTable, const MASKED: bool>(
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
    mask: u8,
) {
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let tbl = twiddle(j);
        butterfly_slice_sve2::<MASKED>(lo_row, hi_row, bdir, &tbl, mask);
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^8), SVE2.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(private_interfaces)]
pub fn butterfly_assign_sve2(
    _token: Sve2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
) {
    check_butterfly_pair("gf8::butterfly_assign_sve2", low.len(), high.len(), 1);
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_butterfly_pair` confirmed
    //         equal lengths, entering `butterfly_slice_sve2` is sound.
    // THUS:   all accesses stay within `low` and `high`.
    #[allow(unsafe_code)]
    unsafe {
        butterfly_slice_sve2::<false>(low, high, dir, table, 0xff);
    }
}

/// Masked single-pass butterfly for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(private_interfaces)]
pub fn butterfly_assign_masked_sve2(
    _token: Sve2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
    mask: u8,
) {
    check_butterfly_pair(
        "gf8::butterfly_assign_masked_sve2",
        low.len(),
        high.len(),
        1,
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_butterfly_pair` confirmed
    //         equal lengths, entering `butterfly_slice_sve2` is sound.
    // THUS:   all accesses stay within `low` and `high`.
    #[allow(unsafe_code)]
    unsafe {
        butterfly_slice_sve2::<true>(low, high, dir, table, mask);
    }
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^8), SVE2.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(private_interfaces)]
pub fn butterfly_rows_assign_sve2<T: NibbleTable>(
    _token: Sve2Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_sve2",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        1,
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_butterfly_rows` validated
    //         row geometry, entering `butterfly_rows_impl` is sound.
    // THUS:   each row chunk has equal length `row_len`.
    #[allow(unsafe_code)]
    unsafe {
        butterfly_rows_impl::<T, false>(low, high, row_len, dir, twiddle, 0xff);
    }
}

/// Masked row-batched radix-2 butterfly for degrees `2..=7`, SVE2.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(clippy::too_many_arguments, private_interfaces)]
pub fn butterfly_rows_assign_masked_sve2<T: NibbleTable>(
    _token: Sve2Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
    mask: u8,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_masked_sve2",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        1,
    );
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `check_butterfly_rows` validated
    //         row geometry, entering `butterfly_rows_impl` is sound.
    // THUS:   each row chunk has equal length `row_len`.
    #[allow(unsafe_code)]
    unsafe {
        butterfly_rows_impl::<T, true>(low, high, row_len, dir, twiddle, mask);
    }
}
