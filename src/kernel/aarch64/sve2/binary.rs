//! Binary extension and flat polynomial kernels for `aarch64` SVE2 and SVE2-AES.
//!
//! All loops are predicated and strictly vector-length-agnostic (`svwhilelt_b8_u64`
//! + dynamic `svcntb()` per call, with zero cached VL state):
//! - `Sve2Token`: `svtbl_u8` GF(2^16) (`Rijndael16`, `FanPaar16`) and
//!   GF(2^32) / GF(2^64) tower arithmetic (`Rijndael32`, `FanPaar32`,
//!   `Rijndael64`, `FanPaar64`).
//! - `Sve2AesToken`: predicated `svpmullb`/`svpmullt` (`BYTES in {2, 4}`) and
//!   `svpmullb_pair_u64`/`svpmullt_pair_u64` (`BYTES == 8`) single-pass GF(2)
//!   Barrett kernels for `Polynomial<S, u16/u32/u64>`.

use simdispatch::arch::aarch64::{
    Sve2AesToken, Sve2Token, svand_n_u8_x, svand_n_u32_x, svand_n_u64_x, svbool_t, svdup_n_u8,
    svdup_n_u32, svdup_n_u64, sveor_u8_x, sveor_u64_x, svlsl_n_u32_x, svlsl_n_u64_x, svlsr_n_u8_x,
    svlsr_n_u32_x, svlsr_n_u64_x, svorr_u32_x, svpmullb_pair_u64, svpmullb_u64, svpmullt_pair_u64,
    svpmullt_u64, svptrue_b8, svptrue_b16, svptrue_b32, svptrue_b64, svreinterpret_u8_u16,
    svreinterpret_u8_u32, svreinterpret_u8_u64, svreinterpret_u16_u8, svreinterpret_u32_u8,
    svreinterpret_u32_u64, svreinterpret_u64_u8, svrevb_u16_x, svrevh_u32_x, svrevw_u64_x,
    svsel_u8, svsel_u16, svsel_u32, svtbl_u8, svtrn1_u32, svtrn1_u64, svtrn2_u64, svuint8_t,
    svuint32_t, svuint64_t, svwhilelt_b8_u64,
};

pub use super::super::binary::{Coeffs16, PolyBarrett};
use super::super::{
    check_butterfly_pair, check_butterfly_rows, check_gather, check_scattered_offsets,
    radix2_dir_to_butterfly, split_disjoint_rows_mut,
};
use super::{cntb, gf8, ld_u8, ld1rq_u8_arr, st_u8, st_u8_pair};
use crate::binary::{FanPaar32, FanPaar64, Rijndael16, Rijndael32, Rijndael64};
use crate::field::Elem;
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::{FpTowerTables, NibbleFactors, ScaleTable, Tower2Coeff, TowerTables};

const RESOLVE_CHUNK: usize = 32;

// ---------------------------------------------------------------------------
// Shared SVE2 predicate & zero-twiddle helpers
// ---------------------------------------------------------------------------

#[inline]
fn nibble_factors_zero(tables: &impl NibbleFactors) -> bool {
    (0..4).all(|i| *tables.lo(i) == [0; 16] && *tables.hi(i) == [0; 16])
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn slice_zero_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir) {
    if matches!(dir, ButterflyDir::Dit) {
        high.copy_from_slice(low);
        return;
    }
    let len = low.len();
    let vl = cntb();
    let zero = svdup_n_u8(0);
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` activates only
        //         offsets `< (len - off).min(vl)`, every byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within `low` and `high`.
        unsafe {
            let a = ld_u8(pg, low, off);
            let b = ld_u8(pg, high, off);
            let sum = sveor_u8_x(pg, a, b);
            match dir {
                ButterflyDir::Dit => unreachable!(),
                ButterflyDir::Dif => {
                    st_u8(pg, low, off, sum);
                    st_u8(pg, high, off, zero);
                }
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    st_u8(pg, high, off, sum);
                }
            }
        }
        off += vl;
    }
}

// ---------------------------------------------------------------------------
// SVE2 (svtbl_u8) GF(2^16) kernels for Rijndael16 & FanPaar16
// ---------------------------------------------------------------------------

#[target_feature(enable = "sve,sve2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn scale16_regs(
    src: svuint8_t,
    lo0: svuint8_t,
    lo1: svuint8_t,
    lo2: svuint8_t,
    lo3: svuint8_t,
    hi0: svuint8_t,
    hi1: svuint8_t,
    hi2: svuint8_t,
    hi3: svuint8_t,
) -> svuint8_t {
    let pg = svptrue_b8();
    let swapped = svreinterpret_u8_u16(svrevb_u16_x(svptrue_b16(), svreinterpret_u16_u8(src)));
    let d_lo = svand_n_u8_x(pg, src, 0x0f);
    let d_hi = svlsr_n_u8_x(pg, src, 4);
    let c_lo = svand_n_u8_x(pg, swapped, 0x0f);
    let c_hi = svlsr_n_u8_x(pg, swapped, 4);

    let even = sveor_u8_x(
        pg,
        sveor_u8_x(pg, svtbl_u8(lo0, d_lo), svtbl_u8(hi0, d_hi)),
        sveor_u8_x(pg, svtbl_u8(lo2, c_lo), svtbl_u8(hi2, c_hi)),
    );
    let odd = sveor_u8_x(
        pg,
        sveor_u8_x(pg, svtbl_u8(lo1, d_lo), svtbl_u8(hi1, d_hi)),
        sveor_u8_x(pg, svtbl_u8(lo3, c_lo), svtbl_u8(hi3, c_hi)),
    );
    svsel_u8(svptrue_b16(), even, odd)
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn scale16_sve2(src: svuint8_t, tables: &impl NibbleFactors) -> svuint8_t {
    scale16_regs(
        src,
        ld1rq_u8_arr(tables.lo(0)),
        ld1rq_u8_arr(tables.lo(1)),
        ld1rq_u8_arr(tables.lo(2)),
        ld1rq_u8_arr(tables.lo(3)),
        ld1rq_u8_arr(tables.hi(0)),
        ld1rq_u8_arr(tables.hi(1)),
        ld1rq_u8_arr(tables.hi(2)),
        ld1rq_u8_arr(tables.hi(3)),
    )
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn mul_add_gf16_impl(dst: &mut [u8], tables: &impl NibbleFactors, src: &[u8]) {
    let lo0 = ld1rq_u8_arr(tables.lo(0));
    let lo1 = ld1rq_u8_arr(tables.lo(1));
    let lo2 = ld1rq_u8_arr(tables.lo(2));
    let lo3 = ld1rq_u8_arr(tables.lo(3));
    let hi0 = ld1rq_u8_arr(tables.hi(0));
    let hi1 = ld1rq_u8_arr(tables.hi(1));
    let hi2 = ld1rq_u8_arr(tables.hi(2));
    let hi3 = ld1rq_u8_arr(tables.hi(3));
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers `0..(len - off).min(vl)`,
        //         every active byte lane is in-bounds of `dst` and `src`.
        // THUS:   `ld_u8` and `st_u8` access only initialized memory within those slices.
        unsafe {
            let d = ld_u8(pg, dst, off);
            let p = scale16_regs(ld_u8(pg, src, off), lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3);
            st_u8(pg, dst, off, sveor_u8_x(pg, d, p));
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn mul_assign_gf16_impl(dst: &mut [u8], tables: &impl NibbleFactors) {
    let lo0 = ld1rq_u8_arr(tables.lo(0));
    let lo1 = ld1rq_u8_arr(tables.lo(1));
    let lo2 = ld1rq_u8_arr(tables.lo(2));
    let lo3 = ld1rq_u8_arr(tables.lo(3));
    let hi0 = ld1rq_u8_arr(tables.hi(0));
    let hi1 = ld1rq_u8_arr(tables.hi(1));
    let hi2 = ld1rq_u8_arr(tables.hi(2));
    let hi3 = ld1rq_u8_arr(tables.hi(3));
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len()` and `pg` covers `0..(len - off).min(vl)`,
        //         every active byte lane is in-bounds of `dst`.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within `dst`.
        unsafe {
            let x = ld_u8(pg, dst, off);
            st_u8(
                pg,
                dst,
                off,
                scale16_regs(x, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3),
            );
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn mul_into_gf16_impl(dst: &mut [u8], tables: &impl NibbleFactors, src: &[u8]) {
    let lo0 = ld1rq_u8_arr(tables.lo(0));
    let lo1 = ld1rq_u8_arr(tables.lo(1));
    let lo2 = ld1rq_u8_arr(tables.lo(2));
    let lo3 = ld1rq_u8_arr(tables.lo(3));
    let hi0 = ld1rq_u8_arr(tables.hi(0));
    let hi1 = ld1rq_u8_arr(tables.hi(1));
    let hi2 = ld1rq_u8_arr(tables.hi(2));
    let hi3 = ld1rq_u8_arr(tables.hi(3));
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers `0..(len - off).min(vl)`,
        //         every active byte lane is in-bounds of `dst` and `src`.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within those slices.
        unsafe {
            let x = ld_u8(pg, src, off);
            st_u8(
                pg,
                dst,
                off,
                scale16_regs(x, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3),
            );
        }
        off += vl;
    }
}

/// `dst ^= coeff * src` in GF(2^16) (`Rijndael16` / `FanPaar16`), SVE2 `svtbl_u8`.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial 2-byte element.
#[allow(unsafe_code)]
pub fn mul_add_gf16_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    tables: &impl NibbleFactors,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(2));
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling the `sve,sve2`
    //         implementation is valid on this thread.
    // THUS:   executing SVE2 intrinsics inside `mul_add_gf16_impl` is sound.
    unsafe { mul_add_gf16_impl(dst, tables, src) };
}

/// `dst = coeff * dst` in GF(2^16) (`Rijndael16` / `FanPaar16`), SVE2 `svtbl_u8`.
///
/// # Panics
/// Panics if `dst.len()` holds a partial 2-byte element.
#[allow(unsafe_code)]
pub fn mul_assign_gf16_sve2(_token: Sve2Token, dst: &mut [u8], tables: &impl NibbleFactors) {
    assert!(dst.len().is_multiple_of(2));
    if nibble_factors_zero(tables) {
        dst.fill(0);
        return;
    }
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling `mul_assign_gf16_impl`
    //         with `#[target_feature(enable = "sve,sve2")]` is sound.
    // THUS:   every SVE2 instruction executed inside `mul_assign_gf16_impl` is valid.
    unsafe { mul_assign_gf16_impl(dst, tables) };
}

/// `dst = coeff * src` in GF(2^16) (`Rijndael16` / `FanPaar16`), SVE2 `svtbl_u8`.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial 2-byte element.
#[allow(unsafe_code)]
pub fn mul_into_gf16_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    tables: &impl NibbleFactors,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(2));
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling `mul_into_gf16_impl`
    //         with `#[target_feature(enable = "sve,sve2")]` is sound.
    // THUS:   every SVE2 instruction executed inside `mul_into_gf16_impl` is valid.
    unsafe { mul_into_gf16_impl(dst, tables, src) };
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn gather_gf16_impl<T: NibbleFactors, const ACC: bool>(
    dst: &mut [u8],
    coeffs: &(impl Coeffs16<T> + ?Sized),
    srcs: &[&[u8]],
) {
    let count = coeffs.count();
    if count == 0 {
        if !ACC {
            dst.fill(0);
        }
        return;
    }
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `check_gather` validated `src.len() == len == dst.len()` for every source
        //         and `off < len`, `pg` activates strictly `0..(len - off).min(vl)` in-bounds bytes.
        // THUS:   all loads from `dst`/`srcs` and stores to `dst` stay strictly in-bounds.
        unsafe {
            let mut acc = if ACC {
                ld_u8(pg, dst, off)
            } else {
                svdup_n_u8(0)
            };
            for (term, &src) in srcs.iter().enumerate() {
                let tbl = coeffs.factors(term);
                acc = sveor_u8_x(pg, acc, scale16_sve2(ld_u8(pg, src, off), &tbl));
            }
            st_u8(pg, dst, off, acc);
        }
        off += vl;
    }
}

/// `dst ^= sum(coeffs[i] * srcs[i])` in GF(2^16), SVE2.
///
/// # Panics
/// Panics if lengths mismatch or are not multiples of 2 bytes.
#[allow(unsafe_code)]
pub fn mul_add_gather_gf16_sve2<T: NibbleFactors>(
    _token: Sve2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs16<T> + ?Sized),
    srcs: &[&[u8]],
) {
    assert!(dst.len().is_multiple_of(2));
    check_gather(
        "binary::sve2::mul_add_gather_gf16_sve2",
        dst,
        coeffs.count(),
        srcs,
    );
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling `gather_gf16_impl`
    //         is sound.
    // THUS:   predicated SVE2 execution over validated gather slices is valid.
    unsafe { gather_gf16_impl::<T, true>(dst, coeffs, srcs) };
}

/// `dst = sum(coeffs[i] * srcs[i])` in GF(2^16), SVE2.
///
/// # Panics
/// Panics if lengths mismatch or are not multiples of 2 bytes.
#[allow(unsafe_code)]
pub fn mul_into_gather_gf16_sve2<T: NibbleFactors>(
    _token: Sve2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs16<T> + ?Sized),
    srcs: &[&[u8]],
) {
    assert!(dst.len().is_multiple_of(2));
    check_gather(
        "binary::sve2::mul_into_gather_gf16_sve2",
        dst,
        coeffs.count(),
        srcs,
    );
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling `gather_gf16_impl`
    //         is sound.
    // THUS:   predicated SVE2 execution over validated gather slices is valid.
    unsafe { gather_gf16_impl::<T, false>(dst, coeffs, srcs) };
}

/// `rows[i] (+)= coeffs[i] * src` over contiguous GF(2^16) rows, SVE2.
///
/// # Panics
/// Panics on geometry mismatch or odd byte length.
#[allow(unsafe_code)]
pub fn mul_scatter_gf16_sve2<T: NibbleFactors, const ACC: bool>(
    _token: Sve2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs16<T> + ?Sized),
    src: &[u8],
) {
    assert!(row_len.is_multiple_of(2));
    let nrows = coeffs.count();
    assert_eq!(
        rows.len(),
        nrows.checked_mul(row_len).expect("scatter overflow")
    );
    assert_eq!(src.len(), row_len);
    if row_len == 0 || nrows == 0 {
        return;
    }
    for (row_idx, dst_row) in rows.chunks_exact_mut(row_len).enumerate() {
        let tbl = coeffs.factors(row_idx);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and each row has exact length `row_len == src.len()`,
        //         dispatching to `mul_add_gf16_impl`/`mul_into_gf16_impl` is sound.
        // THUS:   every SVE2 row scatter step stays strictly within `dst_row` and `src`.
        unsafe {
            if ACC {
                mul_add_gf16_impl(dst_row, &tbl, src);
            } else {
                mul_into_gf16_impl(dst_row, &tbl, src);
            }
        }
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn matrix_group_gf16_impl<
    T: NibbleFactors + Clone,
    M: Matrix<T> + ?Sized,
    const ACC: bool,
>(
    rows: &mut [&mut [u8]],
    row_start: usize,
    row_len: usize,
    terms: &M,
) {
    let count = rows.len();
    let nterms = terms.len();
    if row_len == 0 {
        return;
    }
    if nterms == 0 {
        if !ACC {
            for r in rows.iter_mut() {
                r.fill(0);
            }
        }
        return;
    }
    let vl = cntb();
    let mut off = 0usize;
    while off < row_len {
        let pg = svwhilelt_b8_u64(off as u64, row_len as u64);
        let mut acc0 = svdup_n_u8(0);
        let mut acc1 = svdup_n_u8(0);
        let mut acc2 = svdup_n_u8(0);
        let mut acc3 = svdup_n_u8(0);
        if ACC {
            // SAFETY: SINCE `off < row_len == rows[slot].len()` and `pg` activates only
            //         `0..(row_len - off).min(vl)`, every byte lane is in-bounds of `rows[slot]`.
            // THUS:   `ld_u8` reads initialized memory strictly within each row.
            unsafe {
                acc0 = ld_u8(pg, rows[0], off);
                if count > 1 {
                    acc1 = ld_u8(pg, rows[1], off);
                }
                if count > 2 {
                    acc2 = ld_u8(pg, rows[2], off);
                }
                if count > 3 {
                    acc3 = ld_u8(pg, rows[3], off);
                }
            }
        }
        let mut term = 0usize;
        while term < nterms {
            let chunk = (nterms - term).min(RESOLVE_CHUNK);
            for k in 0..chunk {
                let src = terms.source(term + k);
                // SAFETY: SINCE caller checked `src.len() == row_len` and `off < row_len`,
                //         `pg` activates only in-bounds bytes of `src`.
                // THUS:   `ld_u8` reads strictly within `src`.
                let x = unsafe { ld_u8(pg, src, off) };
                let tbl0 = terms.coefficient(term + k, row_start);
                acc0 = sveor_u8_x(pg, acc0, scale16_sve2(x, &tbl0));
                if count > 1 {
                    let tbl1 = terms.coefficient(term + k, row_start + 1);
                    acc1 = sveor_u8_x(pg, acc1, scale16_sve2(x, &tbl1));
                }
                if count > 2 {
                    let tbl2 = terms.coefficient(term + k, row_start + 2);
                    acc2 = sveor_u8_x(pg, acc2, scale16_sve2(x, &tbl2));
                }
                if count > 3 {
                    let tbl3 = terms.coefficient(term + k, row_start + 3);
                    acc3 = sveor_u8_x(pg, acc3, scale16_sve2(x, &tbl3));
                }
            }
            term += chunk;
        }
        // SAFETY: SINCE `off < row_len == rows[slot].len()` and `pg` activates only
        //         `0..(row_len - off).min(vl)`, `st_u8` writes strictly within each row.
        // THUS:   no out-of-bounds write can occur.
        unsafe {
            st_u8(pg, rows[0], off, acc0);
            if count > 1 {
                st_u8(pg, rows[1], off, acc1);
            }
            if count > 2 {
                st_u8(pg, rows[2], off, acc2);
            }
            if count > 3 {
                st_u8(pg, rows[3], off, acc3);
            }
        }
        off += vl;
    }
}

/// Contiguous GF(2^16) matrix multiply (`ACC = true` accumulates, `false` overwrites), SVE2.
///
/// # Panics
/// Panics on geometry mismatch or partial elements.
#[allow(unsafe_code)]
pub fn mul_matrix_gf16_sve2_with<
    T: NibbleFactors + Clone,
    M: Matrix<T> + ?Sized,
    const ACC: bool,
>(
    _token: Sve2Token,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
) {
    assert!(row_len.is_multiple_of(2));
    assert!(row_len == 0 || dst.len().is_multiple_of(row_len));
    if row_len == 0 || dst.is_empty() {
        return;
    }
    for t in 0..terms.len() {
        assert_eq!(terms.source(t).len(), row_len);
    }
    let nrows = dst.len() / row_len;
    let (batch4, rem) = dst.split_at_mut((nrows / 4) * 4 * row_len);
    let mut row_start = 0usize;
    for chunk in batch4.chunks_exact_mut(4 * row_len) {
        let (r0, rest) = chunk.split_at_mut(row_len);
        let (r1, rest) = rest.split_at_mut(row_len);
        let (r2, r3) = rest.split_at_mut(row_len);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and all 4 rows and term sources
        //         have length `row_len`, calling `matrix_group_gf16_impl` is sound.
        // THUS:   predicated SVE2 accesses remain strictly within each slice.
        unsafe {
            matrix_group_gf16_impl::<T, M, ACC>(&mut [r0, r1, r2, r3], row_start, row_len, terms);
        }
        row_start += 4;
    }
    if !rem.is_empty() {
        let rem_n = rem.len() / row_len;
        let (r0, rest) = rem.split_at_mut(row_len);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and every remainder row and term source
        //         has length `row_len`, calling `matrix_group_gf16_impl` is sound.
        // THUS:   predicated SVE2 accesses remain strictly within each slice.
        unsafe {
            if rem_n == 1 {
                matrix_group_gf16_impl::<T, M, ACC>(&mut [r0], row_start, row_len, terms);
            } else if rem_n == 2 {
                matrix_group_gf16_impl::<T, M, ACC>(&mut [r0, rest], row_start, row_len, terms);
            } else {
                let (r1, r2) = rest.split_at_mut(row_len);
                matrix_group_gf16_impl::<T, M, ACC>(&mut [r0, r1, r2], row_start, row_len, terms);
            }
        }
    }
}

/// Scattered GF(2^16) matrix multiply (`ACC = true` accumulates, `false` overwrites), SVE2.
///
/// # Panics
/// Panics on geometry/bounds/overlap violations or partial elements.
#[allow(unsafe_code)]
pub fn mul_matrix_at_gf16_sve2_with<
    T: NibbleFactors + Clone,
    O: RowOffsets + ?Sized,
    M: Matrix<T> + ?Sized,
    const ACC: bool,
>(
    _token: Sve2Token,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
) {
    assert!(row_len.is_multiple_of(2));
    check_scattered_offsets(
        "binary::sve2::mul_matrix_at_gf16_sve2_with",
        buf.len(),
        row_len,
        offsets,
    );
    for t in 0..terms.len() {
        assert_eq!(terms.source(t).len(), row_len);
    }
    let nrows = offsets.len();
    if nrows == 0 || row_len == 0 {
        return;
    }
    let mut row_start = 0usize;
    while row_start < nrows {
        let count = (nrows - row_start).min(4);
        let mut starts = [0usize; 4];
        for (slot, s) in starts.iter_mut().take(count).enumerate() {
            *s = offsets.row_start(row_start + slot);
        }
        let mut slots = split_disjoint_rows_mut::<4>(buf, row_len, &starts, count);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and `slots[..count]` are
        //         disjoint slices of exact length `row_len`, calling `matrix_group_gf16_impl` is sound.
        // THUS:   predicated SVE2 accesses stay strictly within each slice.
        unsafe {
            matrix_group_gf16_impl::<T, M, ACC>(&mut slots[..count], row_start, row_len, terms);
        }
        row_start += count;
    }
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn mul_vec_gf16_sve2(
    pg: svbool_t,
    x: svuint8_t,
    y: svuint8_t,
    dlo: svuint8_t,
    dhi: svuint8_t,
    reduction: u8,
) -> svuint8_t {
    let pg16 = svptrue_b16();
    let y_swap = svreinterpret_u8_u16(svrevb_u16_x(pg16, svreinterpret_u16_u8(y)));
    let direct = gf8::multiply_vectors_sve2(pg, x, y, 8, reduction, 0xff);
    let crossed = gf8::multiply_vectors_sve2(pg, x, y_swap, 8, reduction, 0xff);
    let swapped_direct = svreinterpret_u8_u16(svrevb_u16_x(pg16, svreinterpret_u16_u8(direct)));
    let delta_bd = gf8::tbl_mul(swapped_direct, dlo, dhi);
    let constant = sveor_u8_x(pg, direct, delta_bd);
    let cross_swap = svreinterpret_u8_u16(svrevb_u16_x(pg16, svreinterpret_u16_u8(crossed)));
    let cross_sum = sveor_u8_x(pg, crossed, cross_swap);
    let extension = sveor_u8_x(pg, cross_sum, direct);
    svsel_u8(pg16, constant, extension)
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn mul_elementwise_gf16_impl(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    let dlo = ld1rq_u8_arr(&delta.lo);
    let dhi = ld1rq_u8_arr(&delta.hi);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg` covers
        //         `0..(len - off).min(vl)`, every byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within those slices.
        unsafe {
            let x = ld_u8(pg, a, off);
            let y = ld_u8(pg, b, off);
            st_u8(
                pg,
                dst,
                off,
                mul_vec_gf16_sve2(pg, x, y, dlo, dhi, reduction),
            );
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn mul_elementwise_assign_gf16_impl(
    dst: &mut [u8],
    src: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    let dlo = ld1rq_u8_arr(&delta.lo);
    let dhi = ld1rq_u8_arr(&delta.hi);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers
        //         `0..(len - off).min(vl)`, every byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within `dst` and `src`.
        unsafe {
            let x = ld_u8(pg, dst, off);
            let y = ld_u8(pg, src, off);
            st_u8(
                pg,
                dst,
                off,
                mul_vec_gf16_sve2(pg, x, y, dlo, dhi, reduction),
            );
        }
        off += vl;
    }
}

/// `dst[i] = a[i] * b[i]` in `Rijndael16` (`GF(2^8)[u]/(u^2 + u + delta)`), SVE2.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial 2-byte element.
#[allow(unsafe_code)]
pub fn mul_elementwise_gf16_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    assert!(dst.len().is_multiple_of(2));
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling `mul_elementwise_gf16_impl`
    //         with `#[target_feature(enable = "sve,sve2")]` is sound.
    // THUS:   predicated SVE2 execution over validated slices is valid.
    unsafe { mul_elementwise_gf16_impl(dst, a, b, delta, reduction) };
}

/// `dst[i] *= src[i]` in `Rijndael16`, SVE2.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial 2-byte element.
#[allow(unsafe_code)]
pub fn mul_elementwise_assign_gf16_sve2(
    _token: Sve2Token,
    dst: &mut [u8],
    src: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(2));
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, calling `mul_elementwise_assign_gf16_impl`
    //         with `#[target_feature(enable = "sve,sve2")]` is sound.
    // THUS:   predicated SVE2 execution over validated slices is valid.
    unsafe { mul_elementwise_assign_gf16_impl(dst, src, delta, reduction) };
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
unsafe fn butterfly_slice_gf16_sve2(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &impl NibbleFactors,
) {
    if nibble_factors_zero(tables) {
        // SAFETY: SINCE caller verified `low.len() == high.len()` and `Sve2`, forwarding to
        //         `slice_zero_butterfly` is sound.
        // THUS:   predicated zero-twiddle butterfly updates stay strictly within `low` and `high`.
        unsafe { slice_zero_butterfly(low, high, dir) };
        return;
    }
    let lo0 = ld1rq_u8_arr(tables.lo(0));
    let lo1 = ld1rq_u8_arr(tables.lo(1));
    let lo2 = ld1rq_u8_arr(tables.lo(2));
    let lo3 = ld1rq_u8_arr(tables.lo(3));
    let hi0 = ld1rq_u8_arr(tables.hi(0));
    let hi1 = ld1rq_u8_arr(tables.hi(1));
    let hi2 = ld1rq_u8_arr(tables.hi(2));
    let hi3 = ld1rq_u8_arr(tables.hi(3));
    let len = low.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` covers
        //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within `low` and `high`.
        unsafe {
            let a = ld_u8(pg, low, off);
            let b = ld_u8(pg, high, off);
            match dir {
                ButterflyDir::Dit => {
                    let s = sveor_u8_x(
                        pg,
                        a,
                        scale16_regs(b, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3),
                    );
                    st_u8_pair(pg, low, high, off, s, s);
                }
                ButterflyDir::Dif => {
                    let diff = sveor_u8_x(pg, a, b);
                    st_u8_pair(
                        pg,
                        low,
                        high,
                        off,
                        diff,
                        scale16_regs(diff, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3),
                    );
                }
                ButterflyDir::AdditiveForward => {
                    let lo_v = sveor_u8_x(
                        pg,
                        a,
                        scale16_regs(b, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3),
                    );
                    st_u8_pair(pg, low, high, off, lo_v, sveor_u8_x(pg, lo_v, b));
                }
                ButterflyDir::AdditiveInverse => {
                    let hi_v = sveor_u8_x(pg, a, b);
                    st_u8_pair(
                        pg,
                        low,
                        high,
                        off,
                        sveor_u8_x(
                            pg,
                            a,
                            scale16_regs(hi_v, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3),
                        ),
                        hi_v,
                    );
                }
            }
        }
        off += vl;
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^16), SVE2.
///
/// # Panics
/// Panics if lengths mismatch or are not multiples of 2 bytes.
#[allow(private_interfaces, unsafe_code)]
pub fn butterfly_assign_gf16_sve2(
    _token: Sve2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &impl NibbleFactors,
) {
    check_butterfly_pair(
        "binary::sve2::butterfly_assign_gf16_sve2",
        low.len(),
        high.len(),
        2,
    );
    // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and `check_butterfly_pair` validated geometry,
    //         calling `butterfly_slice_gf16_sve2` is sound.
    // THUS:   predicated SVE2 butterfly execution over `low` and `high` is valid.
    unsafe { butterfly_slice_gf16_sve2(low, high, dir, tables) };
}

/// Row-batched radix-2 butterfly over `(low, high)` in GF(2^16), SVE2.
///
/// # Panics
/// Panics on bad geometry.
#[allow(private_interfaces, unsafe_code)]
pub fn butterfly_rows_assign_gf16_sve2<T: NibbleFactors>(
    _token: Sve2Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
) {
    check_butterfly_rows(
        "binary::sve2::butterfly_rows_assign_gf16_sve2",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        2,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let tbl = twiddle(j);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and `lo_row.len() == hi_row.len() == row_len`,
        //         calling `butterfly_slice_gf16_sve2` is sound.
        // THUS:   every row pair is updated strictly within its bounds.
        unsafe { butterfly_slice_gf16_sve2(lo_row, hi_row, bdir, &tbl) };
    }
}

// ---------------------------------------------------------------------------
// SVE2 (svtbl_u8 + SVE lane shuffles) GF(2^32) and GF(2^64) tower kernels
// ---------------------------------------------------------------------------

struct FanPaar32Lanes {
    a: FpTowerTables,
    b: FpTowerTables,
    c: FpTowerTables,
}

fn fp32_lanes(coeff: Elem<FanPaar32>) -> FanPaar32Lanes {
    let [c0, c1] = coeff.to_components();
    FanPaar32Lanes {
        a: FpTowerTables::new(c0),
        b: FpTowerTables::new(c0 + c1.mul_alpha()),
        c: FpTowerTables::new(c1),
    }
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn swap_u16_in_u32(x: svuint8_t) -> svuint8_t {
    svreinterpret_u8_u32(svrevh_u32_x(svptrue_b32(), svreinterpret_u32_u8(x)))
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn swap_u32_in_u64(x: svuint8_t) -> svuint8_t {
    svreinterpret_u8_u64(svrevw_u64_x(svptrue_b64(), svreinterpret_u64_u8(x)))
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn sel_u16_even_odd(even: svuint8_t, odd: svuint8_t) -> svuint8_t {
    svreinterpret_u8_u16(svsel_u16(
        svptrue_b32(),
        svreinterpret_u16_u8(even),
        svreinterpret_u16_u8(odd),
    ))
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn sel_u32_even_odd(even: svuint8_t, odd: svuint8_t) -> svuint8_t {
    svreinterpret_u8_u32(svsel_u32(
        svptrue_b64(),
        svreinterpret_u32_u8(even),
        svreinterpret_u32_u8(odd),
    ))
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn scale_fp32_sve2(x: svuint8_t, l: &FanPaar32Lanes) -> svuint8_t {
    let xa = scale16_sve2(x, &l.a);
    let xb = scale16_sve2(x, &l.b);
    let same = sel_u16_even_odd(xa, xb);
    let cross = scale16_sve2(swap_u16_in_u32(x), &l.c);
    sveor_u8_x(svptrue_b8(), same, cross)
}

struct Rij32Lanes {
    s0: TowerTables,
    s1: TowerTables,
    x0: TowerTables,
    x1: TowerTables,
}

fn r32_lanes(coeff: Elem<Rijndael32>) -> Rij32Lanes {
    let [c0, c1] = coeff.to_components();
    let delta = Elem::<Rijndael16>::from_raw(0x2000);
    let t = Tower2Coeff::derive(c0, c1, delta);
    Rij32Lanes {
        s0: TowerTables::new(t.same[0]),
        s1: TowerTables::new(t.same[1]),
        x0: TowerTables::new(t.cross[0]),
        x1: TowerTables::new(t.cross[1]),
    }
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn scale_r32_sve2(x: svuint8_t, l: &Rij32Lanes) -> svuint8_t {
    let same = sel_u16_even_odd(scale16_sve2(x, &l.s0), scale16_sve2(x, &l.s1));
    let swapped = swap_u16_in_u32(x);
    let cross = sel_u16_even_odd(scale16_sve2(swapped, &l.x0), scale16_sve2(swapped, &l.x1));
    sveor_u8_x(svptrue_b8(), same, cross)
}

struct FanPaar64Lanes {
    a: FanPaar32Lanes,
    b: FanPaar32Lanes,
    c: FanPaar32Lanes,
}

fn fp64_lanes(coeff: Elem<FanPaar64>) -> FanPaar64Lanes {
    let [c0, c1] = coeff.to_components();
    FanPaar64Lanes {
        a: fp32_lanes(c0),
        b: fp32_lanes(c0 + c1.mul_alpha()),
        c: fp32_lanes(c1),
    }
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn scale_fp64_sve2(x: svuint8_t, l: &FanPaar64Lanes) -> svuint8_t {
    let xa = scale_fp32_sve2(x, &l.a);
    let xb = scale_fp32_sve2(x, &l.b);
    let same = sel_u32_even_odd(xa, xb);
    let cross = scale_fp32_sve2(swap_u32_in_u64(x), &l.c);
    sveor_u8_x(svptrue_b8(), same, cross)
}

struct Rij64Lanes {
    c0: Rij32Lanes,
    c1: Rij32Lanes,
    d0: TowerTables,
    d1: TowerTables,
}

fn r64_lanes(coeff: Elem<Rijndael64>) -> Rij64Lanes {
    let [c0, c1] = coeff.to_components();
    let delta16 = Elem::<Rijndael16>::from_raw(0x2000);
    let delta16_sq = delta16 * delta16;
    Rij64Lanes {
        c0: r32_lanes(c0),
        c1: r32_lanes(c1),
        d0: TowerTables::new(delta16_sq),
        d1: TowerTables::new(delta16),
    }
}

#[target_feature(enable = "sve,sve2")]
#[inline]
fn scale_r64_sve2(x: svuint8_t, l: &Rij64Lanes) -> svuint8_t {
    let p_c0 = scale_r32_sve2(x, &l.c0);
    let p_c1 = scale_r32_sve2(swap_u32_in_u64(x), &l.c1);

    let p_c1_32 = svreinterpret_u32_u8(p_c1);
    let y_dup = svreinterpret_u8_u32(svtrn1_u32(p_c1_32, p_c1_32));
    let y_swap16 = swap_u16_in_u32(p_c1);
    let y_xor = sveor_u8_x(svptrue_b8(), p_c1, y_swap16);
    let delta_y = sel_u16_even_odd(scale16_sve2(y_swap16, &l.d0), scale16_sve2(y_xor, &l.d1));

    let contrib = sel_u32_even_odd(delta_y, y_dup);
    let p_hi = svreinterpret_u8_u64(svand_n_u64_x(
        svptrue_b64(),
        svreinterpret_u64_u8(p_c1),
        0xffff_ffff_0000_0000,
    ));
    let pg = svptrue_b8();
    sveor_u8_x(pg, sveor_u8_x(pg, p_c0, p_hi), contrib)
}

macro_rules! impl_tower_sve2_ops {
    (
        $elem_ty:ty,
        $bytes:literal,
        $lanes_ty:ty,
        $make_lanes:ident,
        $scale_fn:ident,
        $mul_add_fn:ident,
        $mul_assign_fn:ident,
        $mul_into_fn:ident,
        $bfly_fn:ident,
        $bfly_rows_fn:ident
    ) => {
        #[allow(unsafe_code)]
        #[target_feature(enable = "sve,sve2")]
        unsafe fn mul_add_impl(dst: &mut [u8], l: &$lanes_ty, src: &[u8]) {
            let len = dst.len();
            let vl = cntb();
            let mut off = 0usize;
            while off < len {
                let pg = svwhilelt_b8_u64(off as u64, len as u64);
                // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers
                //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
                // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within those slices.
                unsafe {
                    let d = ld_u8(pg, dst, off);
                    let s = ld_u8(pg, src, off);
                    st_u8(pg, dst, off, sveor_u8_x(pg, d, $scale_fn(s, l)));
                }
                off += vl;
            }
        }

        #[allow(unsafe_code)]
        #[target_feature(enable = "sve,sve2")]
        unsafe fn mul_assign_impl(dst: &mut [u8], l: &$lanes_ty) {
            let len = dst.len();
            let vl = cntb();
            let mut off = 0usize;
            while off < len {
                let pg = svwhilelt_b8_u64(off as u64, len as u64);
                // SAFETY: SINCE `off < len == dst.len()` and `pg` covers `0..(len - off).min(vl)`,
                //         every active byte lane is in-bounds of `dst`.
                // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within `dst`.
                unsafe {
                    let x = ld_u8(pg, dst, off);
                    st_u8(pg, dst, off, $scale_fn(x, l));
                }
                off += vl;
            }
        }

        #[allow(unsafe_code)]
        #[target_feature(enable = "sve,sve2")]
        unsafe fn mul_into_impl(dst: &mut [u8], l: &$lanes_ty, src: &[u8]) {
            let len = dst.len();
            let vl = cntb();
            let mut off = 0usize;
            while off < len {
                let pg = svwhilelt_b8_u64(off as u64, len as u64);
                // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers
                //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
                // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within those slices.
                unsafe {
                    let s = ld_u8(pg, src, off);
                    st_u8(pg, dst, off, $scale_fn(s, l));
                }
                off += vl;
            }
        }

        #[allow(unsafe_code)]
        #[target_feature(enable = "sve,sve2")]
        unsafe fn slice_butterfly(
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<$elem_ty>,
        ) {
            if coeff == Elem::<$elem_ty>::ZERO {
                // SAFETY: SINCE `low.len() == high.len()` and `Sve2` is active,
                //         `slice_zero_butterfly` executes valid predicated SVE2 operations.
                // THUS:   updates stay strictly within `low` and `high`.
                unsafe { slice_zero_butterfly(low, high, dir) };
                return;
            }
            let l = $make_lanes(coeff);
            let len = low.len();
            let vl = cntb();
            let mut off = 0usize;
            while off < len {
                let pg = svwhilelt_b8_u64(off as u64, len as u64);
                // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` covers
                //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
                // THUS:   `ld_u8` and `st_u8` access strictly initialized memory within those slices.
                unsafe {
                    let a = ld_u8(pg, low, off);
                    let b = ld_u8(pg, high, off);
                    let out_lo;
                    let out_hi;
                    match dir {
                        ButterflyDir::Dit => {
                            let s = sveor_u8_x(pg, a, $scale_fn(b, &l));
                            out_lo = s;
                            out_hi = s;
                        }
                        ButterflyDir::Dif => {
                            let diff = sveor_u8_x(pg, a, b);
                            out_lo = diff;
                            out_hi = $scale_fn(diff, &l);
                        }
                        ButterflyDir::AdditiveForward => {
                            let lo_v = sveor_u8_x(pg, a, $scale_fn(b, &l));
                            out_lo = lo_v;
                            out_hi = sveor_u8_x(pg, lo_v, b);
                        }
                        ButterflyDir::AdditiveInverse => {
                            let hi_v = sveor_u8_x(pg, a, b);
                            out_lo = sveor_u8_x(pg, a, $scale_fn(hi_v, &l));
                            out_hi = hi_v;
                        }
                    }
                    st_u8(pg, low, off, out_lo);
                    st_u8(pg, high, off, out_hi);
                }
                off += vl;
            }
        }

        /// `dst ^= coeff * src` over predicated VL-agnostic SVE2 lanes.
        ///
        /// # Panics
        /// Panics if lengths mismatch or hold a partial element.
        #[allow(unsafe_code)]
        pub fn $mul_add_fn(_token: Sve2Token, dst: &mut [u8], coeff: Elem<$elem_ty>, src: &[u8]) {
            assert_eq!(dst.len(), src.len());
            assert!(dst.len().is_multiple_of($bytes));
            if coeff == Elem::<$elem_ty>::ZERO {
                return;
            }
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `#[target_feature(enable = "sve,sve2")]`
            //         and running predicated `mul_add_impl` over validated slices is sound.
            // THUS:   every SVE2 memory and arithmetic instruction is valid.
            unsafe {
                #[target_feature(enable = "sve,sve2")]
                unsafe fn run(dst: &mut [u8], coeff: Elem<$elem_ty>, src: &[u8]) {
                    let l = $make_lanes(coeff);
                    unsafe { mul_add_impl(dst, &l, src) };
                }
                run(dst, coeff, src);
            }
        }

        /// `dst = coeff * dst` over predicated VL-agnostic SVE2 lanes.
        ///
        /// # Panics
        /// Panics if `dst.len()` holds a partial element.
        #[allow(unsafe_code)]
        pub fn $mul_assign_fn(_token: Sve2Token, dst: &mut [u8], coeff: Elem<$elem_ty>) {
            assert!(dst.len().is_multiple_of($bytes));
            if coeff == Elem::<$elem_ty>::ZERO {
                dst.fill(0);
                return;
            }
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `#[target_feature(enable = "sve,sve2")]`
            //         and running predicated `mul_assign_impl` is sound.
            // THUS:   every SVE2 memory and arithmetic instruction is valid.
            unsafe {
                #[target_feature(enable = "sve,sve2")]
                unsafe fn run(dst: &mut [u8], coeff: Elem<$elem_ty>) {
                    let l = $make_lanes(coeff);
                    unsafe { mul_assign_impl(dst, &l) };
                }
                run(dst, coeff);
            }
        }

        /// `dst = coeff * src` over predicated VL-agnostic SVE2 lanes.
        ///
        /// # Panics
        /// Panics if lengths mismatch or hold a partial element.
        #[allow(unsafe_code)]
        pub fn $mul_into_fn(_token: Sve2Token, dst: &mut [u8], coeff: Elem<$elem_ty>, src: &[u8]) {
            assert_eq!(dst.len(), src.len());
            assert!(dst.len().is_multiple_of($bytes));
            if coeff == Elem::<$elem_ty>::ZERO {
                dst.fill(0);
                return;
            }
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `#[target_feature(enable = "sve,sve2")]`
            //         and running predicated `mul_into_impl` is sound.
            // THUS:   every SVE2 memory and arithmetic instruction is valid.
            unsafe {
                #[target_feature(enable = "sve,sve2")]
                unsafe fn run(dst: &mut [u8], coeff: Elem<$elem_ty>, src: &[u8]) {
                    let l = $make_lanes(coeff);
                    unsafe { mul_into_impl(dst, &l, src) };
                }
                run(dst, coeff, src);
            }
        }

        /// Fused single-pass butterfly over `(low, high)` in SVE2.
        ///
        /// # Panics
        /// Panics if lengths mismatch or hold a partial element.
        #[allow(private_interfaces, unsafe_code)]
        pub fn $bfly_fn(
            _token: Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<$elem_ty>,
        ) {
            check_butterfly_pair(stringify!($bfly_fn), low.len(), high.len(), $bytes);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and geometry is validated,
            //         calling `slice_butterfly` is sound.
            // THUS:   predicated SVE2 butterfly updates stay strictly within `low` and `high`.
            unsafe { slice_butterfly(low, high, dir, coeff) };
        }

        /// Row-batched radix-2 butterfly over `(low, high)` in SVE2.
        ///
        /// # Panics
        /// Panics on bad geometry.
        #[allow(private_interfaces, unsafe_code)]
        pub fn $bfly_rows_fn(
            _token: Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<$elem_ty>,
        ) {
            check_butterfly_rows(
                stringify!($bfly_rows_fn),
                low.len(),
                high.len(),
                row_len,
                n_rows,
                $bytes,
            );
            let bdir = radix2_dir_to_butterfly(dir);
            for (j, (lo_row, hi_row)) in low
                .chunks_exact_mut(row_len)
                .zip(high.chunks_exact_mut(row_len))
                .enumerate()
            {
                let coeff = twiddle(j);
                // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and each row pair has length `row_len`,
                //         calling `slice_butterfly` is sound.
                // THUS:   predicated SVE2 updates stay strictly within `lo_row` and `hi_row`.
                unsafe { slice_butterfly(lo_row, hi_row, bdir, coeff) };
            }
        }
    };
}

mod fp32_impl {
    use super::*;
    impl_tower_sve2_ops!(
        FanPaar32,
        4,
        FanPaar32Lanes,
        fp32_lanes,
        scale_fp32_sve2,
        mul_add_fan_paar32_sve2,
        mul_assign_fan_paar32_sve2,
        mul_into_fan_paar32_sve2,
        butterfly_assign_fan_paar32_sve2,
        butterfly_rows_assign_fan_paar32_sve2
    );
}

mod r32_impl {
    use super::*;
    impl_tower_sve2_ops!(
        Rijndael32,
        4,
        Rij32Lanes,
        r32_lanes,
        scale_r32_sve2,
        mul_add_rijndael32_sve2,
        mul_assign_rijndael32_sve2,
        mul_into_rijndael32_sve2,
        butterfly_assign_rijndael32_sve2,
        butterfly_rows_assign_rijndael32_sve2
    );
}

mod fp64_impl {
    use super::*;
    impl_tower_sve2_ops!(
        FanPaar64,
        8,
        FanPaar64Lanes,
        fp64_lanes,
        scale_fp64_sve2,
        mul_add_fan_paar64_sve2,
        mul_assign_fan_paar64_sve2,
        mul_into_fan_paar64_sve2,
        butterfly_assign_fan_paar64_sve2,
        butterfly_rows_assign_fan_paar64_sve2
    );
}

mod r64_impl {
    use super::*;
    impl_tower_sve2_ops!(
        Rijndael64,
        8,
        Rij64Lanes,
        r64_lanes,
        scale_r64_sve2,
        mul_add_rijndael64_sve2,
        mul_assign_rijndael64_sve2,
        mul_into_rijndael64_sve2,
        butterfly_assign_rijndael64_sve2,
        butterfly_rows_assign_rijndael64_sve2
    );
}

pub use fp32_impl::{
    butterfly_assign_fan_paar32_sve2, butterfly_rows_assign_fan_paar32_sve2,
    mul_add_fan_paar32_sve2, mul_assign_fan_paar32_sve2, mul_into_fan_paar32_sve2,
};
pub use fp64_impl::{
    butterfly_assign_fan_paar64_sve2, butterfly_rows_assign_fan_paar64_sve2,
    mul_add_fan_paar64_sve2, mul_assign_fan_paar64_sve2, mul_into_fan_paar64_sve2,
};
pub use r32_impl::{
    butterfly_assign_rijndael32_sve2, butterfly_rows_assign_rijndael32_sve2,
    mul_add_rijndael32_sve2, mul_assign_rijndael32_sve2, mul_into_rijndael32_sve2,
};
pub use r64_impl::{
    butterfly_assign_rijndael64_sve2, butterfly_rows_assign_rijndael64_sve2,
    mul_add_rijndael64_sve2, mul_assign_rijndael64_sve2, mul_into_rijndael64_sve2,
};

// ---------------------------------------------------------------------------
// SVE2-AES (`svpmullb`/`svpmullt` & `svpmull{b,t}_pair_u64`) Barrett kernels
// ---------------------------------------------------------------------------

/// Precondition: inputs `a` and `b` are already masked to `<= 32` active bits (`p.degree <= 32`).
#[allow(clippy::cast_possible_truncation)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
#[inline]
fn barrett_mul_u32_sve2_aes(lhs: svuint32_t, rhs: svuint32_t, params: &PolyBarrett) -> svuint32_t {
    let pg32 = svptrue_b32();
    let pg64 = svptrue_b64();
    let deg = u64::from(params.degree);
    let q_shift = u64::from(params.degree - 2);
    let mu = svdup_n_u32(params.mu as u32);
    let poly_lo = svdup_n_u32(params.poly_lo as u32);

    let pe = svpmullb_u64(lhs, rhs);
    let po = svpmullt_u64(lhs, rhs);
    let hi_e = svlsr_n_u64_x(pg64, pe, deg);
    let hi_o = svlsr_n_u64_x(pg64, po, deg);
    let hi = svtrn1_u32(svreinterpret_u32_u64(hi_e), svreinterpret_u32_u64(hi_o));

    let qe = svlsr_n_u64_x(pg64, svpmullb_u64(hi, mu), q_shift);
    let qo = svlsr_n_u64_x(pg64, svpmullt_u64(hi, mu), q_shift);
    let quot = svtrn1_u32(svreinterpret_u32_u64(qe), svreinterpret_u32_u64(qo));

    let qre = svpmullb_u64(quot, poly_lo);
    let qro = svpmullt_u64(quot, poly_lo);
    let res_e = sveor_u64_x(pg64, pe, qre);
    let res_o = sveor_u64_x(pg64, po, qro);
    let raw = svtrn1_u32(svreinterpret_u32_u64(res_e), svreinterpret_u32_u64(res_o));
    svand_n_u32_x(pg32, raw, params.mask as u32)
}

#[target_feature(enable = "sve,sve2,sve2-aes")]
#[inline]
fn barrett_mul_u64_sve2_aes(a: svuint64_t, b: svuint64_t, p: &PolyBarrett) -> svuint64_t {
    let pg64 = svptrue_b64();
    let pe = svpmullb_pair_u64(a, b);
    let po = svpmullt_pair_u64(a, b);
    let prod_lo = svtrn1_u64(pe, po);
    let prod_hi = svtrn2_u64(pe, po);

    let hi = if p.degree >= 64 {
        prod_hi
    } else {
        let d = u64::from(p.degree);
        let inv_d = u64::from(64 - p.degree);
        sveor_u64_x(
            pg64,
            svlsr_n_u64_x(pg64, prod_lo, d),
            svlsl_n_u64_x(pg64, prod_hi, inv_d),
        )
    };

    let q_shift = u64::from(p.degree - 2);
    let q_inv = u64::from(66 - p.degree);
    let v_mu = svdup_n_u64(p.mu);
    let qe = svpmullb_pair_u64(hi, v_mu);
    let qo = svpmullt_pair_u64(hi, v_mu);
    let qprod_lo = svtrn1_u64(qe, qo);
    let qprod_hi = svtrn2_u64(qe, qo);
    let q = sveor_u64_x(
        pg64,
        svlsr_n_u64_x(pg64, qprod_lo, q_shift),
        svlsl_n_u64_x(pg64, qprod_hi, q_inv),
    );

    let v_poly = svdup_n_u64(p.poly_lo);
    let qre = svpmullb_pair_u64(q, v_poly);
    let qro = svpmullt_pair_u64(q, v_poly);
    let qr_lo = svtrn1_u64(qre, qro);
    let raw = sveor_u64_x(pg64, prod_lo, qr_lo);
    svand_n_u64_x(pg64, raw, p.mask)
}

#[allow(clippy::cast_possible_truncation)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
#[inline]
fn barrett_mul_u16_packed_sve2_aes(x8: svuint8_t, y8: svuint8_t, p: &PolyBarrett) -> svuint8_t {
    let pg32 = svptrue_b32();
    let mask32 = p.mask as u32;
    let x32 = svreinterpret_u32_u8(x8);
    let y32 = svreinterpret_u32_u8(y8);
    let a_lo = svand_n_u32_x(pg32, x32, mask32);
    let b_lo = svand_n_u32_x(pg32, y32, mask32);
    let a_hi = svand_n_u32_x(pg32, svlsr_n_u32_x(pg32, x32, 16), mask32);
    let b_hi = svand_n_u32_x(pg32, svlsr_n_u32_x(pg32, y32, 16), mask32);
    let r_lo = barrett_mul_u32_sve2_aes(a_lo, b_lo, p);
    let r_hi = barrett_mul_u32_sve2_aes(a_hi, b_hi, p);
    svreinterpret_u8_u32(svorr_u32_x(pg32, r_lo, svlsl_n_u32_x(pg32, r_hi, 16)))
}

#[allow(clippy::cast_possible_truncation)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
#[inline]
fn mask_vec_poly<const BYTES: usize>(v: svuint8_t, p: &PolyBarrett) -> svuint8_t {
    if BYTES == 8 {
        if p.mask == u64::MAX {
            v
        } else {
            svreinterpret_u8_u64(svand_n_u64_x(
                svptrue_b64(),
                svreinterpret_u64_u8(v),
                p.mask,
            ))
        }
    } else if BYTES == 4 {
        let mask32 = p.mask as u32;
        if mask32 == u32::MAX {
            v
        } else {
            svreinterpret_u8_u32(svand_n_u32_x(
                svptrue_b32(),
                svreinterpret_u32_u8(v),
                mask32,
            ))
        }
    } else {
        let mask16 = p.mask as u32;
        if mask16 == 0xffff {
            v
        } else {
            let mask32 = mask16 | (mask16 << 16);
            svreinterpret_u8_u32(svand_n_u32_x(
                svptrue_b32(),
                svreinterpret_u32_u8(v),
                mask32,
            ))
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
#[inline]
fn splat_poly<const BYTES: usize>(val: u64, p: &PolyBarrett) -> svuint8_t {
    let val = val & p.mask;
    if BYTES == 8 {
        svreinterpret_u8_u64(svdup_n_u64(val))
    } else if BYTES == 4 {
        svreinterpret_u8_u32(svdup_n_u32(val as u32))
    } else {
        let lo = val as u32;
        svreinterpret_u8_u32(svdup_n_u32(lo | (lo << 16)))
    }
}

#[allow(clippy::cast_possible_truncation)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
#[inline]
fn barrett_mul_vec_poly<const BYTES: usize>(
    a: svuint8_t,
    b: svuint8_t,
    p: &PolyBarrett,
) -> svuint8_t {
    if BYTES == 8 {
        let a64 = svand_n_u64_x(svptrue_b64(), svreinterpret_u64_u8(a), p.mask);
        let b64 = svand_n_u64_x(svptrue_b64(), svreinterpret_u64_u8(b), p.mask);
        svreinterpret_u8_u64(barrett_mul_u64_sve2_aes(a64, b64, p))
    } else if BYTES == 4 {
        let pg32 = svptrue_b32();
        let mask32 = p.mask as u32;
        let a32 = svand_n_u32_x(pg32, svreinterpret_u32_u8(a), mask32);
        let b32 = svand_n_u32_x(pg32, svreinterpret_u32_u8(b), mask32);
        svreinterpret_u8_u32(barrett_mul_u32_sve2_aes(a32, b32, p))
    } else {
        barrett_mul_u16_packed_sve2_aes(a, b, p)
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
unsafe fn mask_assign_poly_impl<const BYTES: usize>(dst: &mut [u8], p: &PolyBarrett) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len()` and `pg` covers `0..(len - off).min(vl)`,
        //         every active byte lane is in-bounds of `dst`.
        // THUS:   `ld_u8` and `st_u8` access strictly within `dst`.
        unsafe {
            let d = ld_u8(pg, dst, off);
            st_u8(pg, dst, off, mask_vec_poly::<BYTES>(d, p));
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
unsafe fn mul_assign_poly_impl<const BYTES: usize>(dst: &mut [u8], coeff: u64, p: &PolyBarrett) {
    let coeff = coeff & p.mask;
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == 1 {
        // SAFETY: SINCE `dst` length is validated by the caller and `sve2-aes` is enabled,
        //         calling `mask_assign_poly_impl` is sound.
        // THUS:   `dst` padding bits are cleared cleanly.
        unsafe { mask_assign_poly_impl::<BYTES>(dst, p) };
        return;
    }
    let vc = splat_poly::<BYTES>(coeff, p);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len()` and `pg` covers `0..(len - off).min(vl)`,
        //         every active byte lane is in-bounds of `dst`.
        // THUS:   `ld_u8` and `st_u8` access strictly within `dst`.
        unsafe {
            let d = ld_u8(pg, dst, off);
            st_u8(pg, dst, off, barrett_mul_vec_poly::<BYTES>(d, vc, p));
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
unsafe fn mul_row_poly_impl<const BYTES: usize, const ACC: bool>(
    dst: &mut [u8],
    coeff: u64,
    src: &[u8],
    p: &PolyBarrett,
) {
    let coeff = coeff & p.mask;
    if coeff == 0 {
        if !ACC {
            dst.fill(0);
        }
        return;
    }
    let len = dst.len();
    let vl = cntb();
    if coeff == 1 {
        let mut off = 0usize;
        while off < len {
            let pg = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds.
            // THUS:   `ld_u8` and `st_u8` access strictly within `dst` and `src`.
            unsafe {
                let sv = mask_vec_poly::<BYTES>(ld_u8(pg, src, off), p);
                let out = if ACC {
                    let dv = mask_vec_poly::<BYTES>(ld_u8(pg, dst, off), p);
                    sveor_u8_x(pg, dv, sv)
                } else {
                    sv
                };
                st_u8(pg, dst, off, out);
            }
            off += vl;
        }
        return;
    }
    let vc = splat_poly::<BYTES>(coeff, p);
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers `0..(len - off).min(vl)`,
        //         every active byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly within `dst` and `src`.
        unsafe {
            let sv = ld_u8(pg, src, off);
            let prod = barrett_mul_vec_poly::<BYTES>(sv, vc, p);
            let out = if ACC {
                let dv = mask_vec_poly::<BYTES>(ld_u8(pg, dst, off), p);
                sveor_u8_x(pg, dv, prod)
            } else {
                prod
            };
            st_u8(pg, dst, off, out);
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
unsafe fn mul_elementwise_into_poly_impl<const BYTES: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: &PolyBarrett,
) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg` covers
        //         `0..(len - off).min(vl)`, every byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly within those slices.
        unsafe {
            let av = ld_u8(pg, a, off);
            let bv = ld_u8(pg, b, off);
            st_u8(pg, dst, off, barrett_mul_vec_poly::<BYTES>(av, bv, p));
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
unsafe fn mul_elementwise_assign_poly_impl<const BYTES: usize>(
    dst: &mut [u8],
    src: &[u8],
    p: &PolyBarrett,
) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg` covers
        //         `0..(len - off).min(vl)`, every byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly within `dst` and `src`.
        unsafe {
            let dv = ld_u8(pg, dst, off);
            let sv = ld_u8(pg, src, off);
            st_u8(pg, dst, off, barrett_mul_vec_poly::<BYTES>(dv, sv, p));
        }
        off += vl;
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2,sve2-aes")]
unsafe fn butterfly_poly_impl<const BYTES: usize>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
    p: &PolyBarrett,
) {
    let tw = twiddle & p.mask;
    let len = low.len();
    let vl = cntb();
    let mut off = 0usize;

    if tw == 0 {
        let zero = svdup_n_u8(0);
        while off < len {
            let pg = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u8` and `st_u8` access strictly within `low` and `high`.
            unsafe {
                let u = mask_vec_poly::<BYTES>(ld_u8(pg, low, off), p);
                let v = mask_vec_poly::<BYTES>(ld_u8(pg, high, off), p);
                match dir {
                    ButterflyDir::Dit => st_u8_pair(pg, low, high, off, u, u),
                    ButterflyDir::Dif => {
                        st_u8_pair(pg, low, high, off, sveor_u8_x(pg, u, v), zero);
                    }
                    ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                        st_u8_pair(pg, low, high, off, u, sveor_u8_x(pg, u, v));
                    }
                }
            }
            off += vl;
        }
        return;
    }

    if tw == 1 {
        while off < len {
            let pg = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u8` and `st_u8` access strictly within `low` and `high`.
            unsafe {
                let u = mask_vec_poly::<BYTES>(ld_u8(pg, low, off), p);
                let v = mask_vec_poly::<BYTES>(ld_u8(pg, high, off), p);
                let s = sveor_u8_x(pg, u, v);
                match dir {
                    ButterflyDir::Dit | ButterflyDir::Dif => st_u8_pair(pg, low, high, off, s, s),
                    ButterflyDir::AdditiveForward => st_u8_pair(pg, low, high, off, s, u),
                    ButterflyDir::AdditiveInverse => st_u8_pair(pg, low, high, off, v, s),
                }
            }
            off += vl;
        }
        return;
    }

    let vtw = splat_poly::<BYTES>(tw, p);
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg` covers
        //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
        // THUS:   `ld_u8` and `st_u8` access strictly within `low` and `high`.
        unsafe {
            let u = mask_vec_poly::<BYTES>(ld_u8(pg, low, off), p);
            let v = mask_vec_poly::<BYTES>(ld_u8(pg, high, off), p);
            match dir {
                ButterflyDir::Dit => {
                    let s = sveor_u8_x(pg, u, barrett_mul_vec_poly::<BYTES>(v, vtw, p));
                    st_u8_pair(pg, low, high, off, s, s);
                }
                ButterflyDir::Dif => {
                    let d = sveor_u8_x(pg, u, v);
                    st_u8_pair(
                        pg,
                        low,
                        high,
                        off,
                        d,
                        barrett_mul_vec_poly::<BYTES>(d, vtw, p),
                    );
                }
                ButterflyDir::AdditiveForward => {
                    let lo_v = sveor_u8_x(pg, u, barrett_mul_vec_poly::<BYTES>(v, vtw, p));
                    st_u8_pair(pg, low, high, off, lo_v, sveor_u8_x(pg, v, lo_v));
                }
                ButterflyDir::AdditiveInverse => {
                    let hi_v = sveor_u8_x(pg, v, u);
                    st_u8_pair(
                        pg,
                        low,
                        high,
                        off,
                        sveor_u8_x(pg, u, barrett_mul_vec_poly::<BYTES>(hi_v, vtw, p)),
                        hi_v,
                    );
                }
            }
        }
        off += vl;
    }
}

/// `dst = coeff * dst` for flat polynomial fields (`BYTES in {2, 4, 8}`) via SVE2-AES Barrett.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `BYTES`.
#[allow(unsafe_code)]
pub fn mul_assign_poly_sve2_aes<const BYTES: usize>(
    _token: Sve2AesToken,
    dst: &mut [u8],
    coeff: u64,
    p: &PolyBarrett,
) {
    assert!(dst.len().is_multiple_of(BYTES));
    // SAFETY: SINCE `_token: Sve2AesToken` proves `FEAT_SVE2` and `FEAT_SVE_AES`,
    //         calling `mul_assign_poly_impl` is sound.
    // THUS:   predicated `svpmull{b,t}` execution over `dst` is valid.
    unsafe { mul_assign_poly_impl::<BYTES>(dst, coeff, p) };
}

/// `dst (+)= coeff * src` for flat polynomial fields (`BYTES in {2, 4, 8}`) via SVE2-AES Barrett.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(unsafe_code)]
pub fn mul_row_poly_sve2_aes<const BYTES: usize, const ACC: bool>(
    _token: Sve2AesToken,
    dst: &mut [u8],
    coeff: u64,
    src: &[u8],
    p: &PolyBarrett,
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(BYTES));
    // SAFETY: SINCE `_token: Sve2AesToken` proves `FEAT_SVE2` and `FEAT_SVE_AES`,
    //         calling `mul_row_poly_impl` is sound.
    // THUS:   predicated `svpmull{b,t}` execution over `dst` and `src` is valid.
    unsafe { mul_row_poly_impl::<BYTES, ACC>(dst, coeff, src, p) };
}

/// `dst[i] = a[i] * b[i]` for flat polynomial fields (`BYTES in {2, 4, 8}`) via SVE2-AES Barrett.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(unsafe_code)]
pub fn mul_elementwise_into_poly_sve2_aes<const BYTES: usize>(
    _token: Sve2AesToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: &PolyBarrett,
) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    assert!(dst.len().is_multiple_of(BYTES));
    // SAFETY: SINCE `_token: Sve2AesToken` proves `FEAT_SVE2` and `FEAT_SVE_AES`,
    //         calling `mul_elementwise_into_poly_impl` is sound.
    // THUS:   predicated `svpmull{b,t}` execution over validated slices is valid.
    unsafe { mul_elementwise_into_poly_impl::<BYTES>(dst, a, b, p) };
}

/// `dst[i] *= src[i]` for flat polynomial fields (`BYTES in {2, 4, 8}`) via SVE2-AES Barrett.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(unsafe_code)]
pub fn mul_elementwise_assign_poly_sve2_aes<const BYTES: usize>(
    _token: Sve2AesToken,
    dst: &mut [u8],
    src: &[u8],
    p: &PolyBarrett,
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(BYTES));
    // SAFETY: SINCE `_token: Sve2AesToken` proves `FEAT_SVE2` and `FEAT_SVE_AES`,
    //         calling `mul_elementwise_assign_poly_impl` is sound.
    // THUS:   predicated `svpmull{b,t}` execution over `dst` and `src` is valid.
    unsafe { mul_elementwise_assign_poly_impl::<BYTES>(dst, src, p) };
}

/// Fused single-pass butterfly for flat polynomial fields via SVE2-AES Barrett.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(private_interfaces, unsafe_code)]
pub fn butterfly_assign_poly_sve2_aes<const BYTES: usize>(
    _token: Sve2AesToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
    p: &PolyBarrett,
) {
    check_butterfly_pair(
        "binary::sve2::butterfly_assign_poly_sve2_aes",
        low.len(),
        high.len(),
        BYTES,
    );
    // SAFETY: SINCE `_token: Sve2AesToken` proves `FEAT_SVE2` and `FEAT_SVE_AES`,
    //         and geometry is validated, calling `butterfly_poly_impl` is sound.
    // THUS:   predicated `svpmull{b,t}` updates stay strictly within `low` and `high`.
    unsafe { butterfly_poly_impl::<BYTES>(low, high, dir, twiddle, p) };
}

/// Row-batched radix-2 butterfly for flat polynomial fields via SVE2-AES Barrett.
///
/// # Panics
/// Panics on bad geometry.
#[allow(clippy::too_many_arguments, private_interfaces, unsafe_code)]
pub fn butterfly_rows_assign_poly_sve2_aes<const BYTES: usize>(
    _token: Sve2AesToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: &PolyBarrett,
) {
    check_butterfly_rows(
        "binary::sve2::butterfly_rows_assign_poly_sve2_aes",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        BYTES,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        // SAFETY: SINCE `_token: Sve2AesToken` proves `FEAT_SVE2` and `FEAT_SVE_AES`,
        //         and row slices have length `row_len`, calling `butterfly_poly_impl` is sound.
        // THUS:   every row pair is updated strictly within its bounds.
        unsafe { butterfly_poly_impl::<BYTES>(lo_row, hi_row, bdir, twiddle(j), p) };
    }
}
