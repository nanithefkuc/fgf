//! Binary extension and flat polynomial kernels for `aarch64` NEON and NEON-AES.
//!
//! - `NeonToken` (`vqtbl1q_u8`): GF(2^16) towers (`Rijndael16`, `FanPaar16`),
//!   GF(2^32) / GF(2^64) towers (`Rijndael32`, `FanPaar32`, `Rijndael64`,
//!   `FanPaar64`), and elementwise multiplication.
//! - `NeonAesToken` (`vmull_p64` + `vmull_high_p64`): single-pass carry-less
//!   polynomial multiplication with branchless GF(2) Barrett reduction for
//!   `Polynomial<S, u16/u32/u64>` (degrees `9..=64`, masking padding bits when
//!   `DEGREE != {16, 32, 64}`).

use super::{
    check_butterfly_pair, check_butterfly_rows, check_gather, check_scattered_offsets, gf8,
    radix2_dir_to_butterfly, split_disjoint_rows_mut,
};
use crate::binary::{FanPaar32, FanPaar64, Rijndael16, Rijndael32, Rijndael64};
use crate::field::Elem;
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::fallback;
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::{FpTowerTables, NibbleFactors, ScaleTable, Tower2Coeff, TowerTables};

const RESOLVE_CHUNK: usize = 32;

// ---------------------------------------------------------------------------
// Scalar helpers shared with vector tails
// ---------------------------------------------------------------------------

#[inline]
fn nibble_factors_zero(tables: &impl NibbleFactors) -> bool {
    (0..4).all(|i| *tables.lo(i) == [0; 16] && *tables.hi(i) == [0; 16])
}

#[inline]
fn scale16_scalar(x: u16, tables: &impl NibbleFactors) -> u16 {
    let [a, b] = x.to_le_bytes();
    let a_lo = usize::from(a & 0x0f);
    let a_hi = usize::from(a >> 4);
    let b_lo = usize::from(b & 0x0f);
    let b_hi = usize::from(b >> 4);
    let lo = tables.lo(0)[a_lo] ^ tables.hi(0)[a_hi] ^ tables.lo(2)[b_lo] ^ tables.hi(2)[b_hi];
    let hi = tables.lo(1)[b_lo] ^ tables.hi(1)[b_hi] ^ tables.lo(3)[a_lo] ^ tables.hi(3)[a_hi];
    u16::from_le_bytes([lo, hi])
}

#[inline]
fn mul_table_delta(table: &ScaleTable, x: u8) -> u8 {
    table.lo[usize::from(x & 0x0f)] ^ table.hi[usize::from(x >> 4)]
}

#[inline]
fn tail_product_gf16(a: [u8; 2], b: [u8; 2], delta: &ScaleTable, reduction: u8) -> [u8; 2] {
    let a0 = a[0];
    let a1 = a[1];
    let b0 = b[0];
    let b1 = b[1];
    let a0b0 = gf8::poly_mul_scalar(a0, b0, 8, reduction, 0xff);
    let a1b1 = gf8::poly_mul_scalar(a1, b1, 8, reduction, 0xff);
    let ab_sum = gf8::poly_mul_scalar(a0 ^ a1, b0 ^ b1, 8, reduction, 0xff);
    let even = a0b0 ^ mul_table_delta(delta, a1b1);
    let odd = ab_sum ^ a0b0;
    [even, odd]
}

#[inline]
fn tail_butterfly_gf16(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &impl NibbleFactors,
) {
    for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
        let a = u16::from_le_bytes([l[0], l[1]]);
        let b = u16::from_le_bytes([h[0], h[1]]);
        let (out_lo, out_hi) = match dir {
            ButterflyDir::Dit => {
                let s = a ^ scale16_scalar(b, tables);
                (s, s)
            }
            ButterflyDir::Dif => {
                let d = a ^ b;
                (d, scale16_scalar(d, tables))
            }
            ButterflyDir::AdditiveForward => {
                let u = a ^ scale16_scalar(b, tables);
                (u, b ^ u)
            }
            ButterflyDir::AdditiveInverse => {
                let v = b ^ a;
                (a ^ scale16_scalar(v, tables), v)
            }
        };
        l.copy_from_slice(&out_lo.to_le_bytes());
        h.copy_from_slice(&out_hi.to_le_bytes());
    }
}

#[inline]
fn tail_zero_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir) {
    match dir {
        ButterflyDir::Dit => high.copy_from_slice(low),
        ButterflyDir::Dif => {
            for (l, h) in low.iter_mut().zip(high.iter_mut()) {
                *l ^= *h;
                *h = 0;
            }
        }
        ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
            for (l, h) in low.iter_mut().zip(high.iter_mut()) {
                *h ^= *l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEON (vqtbl1q_u8) GF(2^16) kernels for Rijndael16 & FanPaar16
// ---------------------------------------------------------------------------

struct NibbleNeon {
    lo: [core::arch::aarch64::uint8x16_t; 4],
    hi: [core::arch::aarch64::uint8x16_t; 4],
    lo_mask: core::arch::aarch64::uint8x16_t,
    even: core::arch::aarch64::uint8x16_t,
}

#[archmage::rite(neon, import_intrinsics)]
fn nibble_neon<T: NibbleFactors>(tables: &T) -> NibbleNeon {
    NibbleNeon {
        lo: [
            vld1q_u8(tables.lo(0)),
            vld1q_u8(tables.lo(1)),
            vld1q_u8(tables.lo(2)),
            vld1q_u8(tables.lo(3)),
        ],
        hi: [
            vld1q_u8(tables.hi(0)),
            vld1q_u8(tables.hi(1)),
            vld1q_u8(tables.hi(2)),
            vld1q_u8(tables.hi(3)),
        ],
        lo_mask: vdupq_n_u8(0x0f),
        even: vreinterpretq_u8_u16(vdupq_n_u16(0x00ff)),
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn scale16_neon(
    src: core::arch::aarch64::uint8x16_t,
    t: &NibbleNeon,
) -> core::arch::aarch64::uint8x16_t {
    let swapped = vrev16q_u8(src);
    let d_lo = vandq_u8(src, t.lo_mask);
    let d_hi = vshrq_n_u8::<4>(src);
    let c_lo = vandq_u8(swapped, t.lo_mask);
    let c_hi = vshrq_n_u8::<4>(swapped);

    let even = veorq_u8(
        veorq_u8(vqtbl1q_u8(t.lo[0], d_lo), vqtbl1q_u8(t.hi[0], d_hi)),
        veorq_u8(vqtbl1q_u8(t.lo[2], c_lo), vqtbl1q_u8(t.hi[2], c_hi)),
    );
    let odd = veorq_u8(
        veorq_u8(vqtbl1q_u8(t.lo[1], d_lo), vqtbl1q_u8(t.hi[1], d_hi)),
        veorq_u8(vqtbl1q_u8(t.lo[3], c_lo), vqtbl1q_u8(t.hi[3], c_hi)),
    );
    vbslq_u8(t.even, even, odd)
}

#[archmage::rite(neon, import_intrinsics)]
fn mul_add_gf16_impl(dst: &mut [u8], tables: &impl NibbleFactors, src: &[u8]) {
    let v = nibble_neon(tables);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dl, sl) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = vld1q_u8(&*dl);
        let p = scale16_neon(vld1q_u8(sl), &v);
        vst1q_u8(dl, veorq_u8(d, p));
    }
    for (d, s) in dst_tail.chunks_exact_mut(2).zip(src_tail.chunks_exact(2)) {
        let cur = u16::from_le_bytes([d[0], d[1]]);
        let prod = scale16_scalar(u16::from_le_bytes([s[0], s[1]]), tables);
        d.copy_from_slice(&(cur ^ prod).to_le_bytes());
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn mul_into_gf16_impl(dst: &mut [u8], tables: &impl NibbleFactors, src: &[u8]) {
    let v = nibble_neon(tables);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dl, sl) in dst_lanes.iter_mut().zip(src_lanes) {
        vst1q_u8(dl, scale16_neon(vld1q_u8(sl), &v));
    }
    for (d, s) in dst_tail.chunks_exact_mut(2).zip(src_tail.chunks_exact(2)) {
        let prod = scale16_scalar(u16::from_le_bytes([s[0], s[1]]), tables);
        d.copy_from_slice(&prod.to_le_bytes());
    }
}

/// `dst ^= coeff * src` in GF(2^16) (`Rijndael16` / `FanPaar16`), NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if slices differ in length or are not multiples of 2 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gf16_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    tables: &impl NibbleFactors,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(2));
    mul_add_gf16_impl(dst, tables, src);
}

/// `dst = coeff * dst` in GF(2^16) (`Rijndael16` / `FanPaar16`), NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of 2 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_gf16_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    tables: &impl NibbleFactors,
) {
    assert!(dst.len().is_multiple_of(2));
    let v = nibble_neon(tables);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dl in dst_lanes {
        let x = vld1q_u8(&*dl);
        vst1q_u8(dl, scale16_neon(x, &v));
    }
    for d in dst_tail.chunks_exact_mut(2) {
        let x = u16::from_le_bytes([d[0], d[1]]);
        d.copy_from_slice(&scale16_scalar(x, tables).to_le_bytes());
    }
}

/// `dst = coeff * src` in GF(2^16) (`Rijndael16` / `FanPaar16`), NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if slices differ in length or are not multiples of 2 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_gf16_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    tables: &impl NibbleFactors,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(2));
    mul_into_gf16_impl(dst, tables, src);
}

/// Random access to `NibbleFactors` tables for GF(2^16) gather/scatter.
#[allow(dead_code)]
pub trait Coeffs16<T: NibbleFactors> {
    /// Number of coefficients.
    fn count(&self) -> usize;
    /// Returns the factor tables for coefficient `index`.
    fn factors(&self, index: usize) -> T;
}

impl<T: NibbleFactors + Copy> Coeffs16<T> for [T] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }
    #[inline]
    fn factors(&self, index: usize) -> T {
        self[index]
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn gather_gf16_impl<T: NibbleFactors, const ACC: bool>(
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
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for (lane_idx, dst_lane) in dst_lanes.iter_mut().enumerate() {
        let mut acc = if ACC {
            vld1q_u8(&*dst_lane)
        } else {
            vdupq_n_u8(0)
        };
        let off = lane_idx * 16;
        for (term, &src) in srcs.iter().enumerate() {
            let tbl = coeffs.factors(term);
            let v = nibble_neon(&tbl);
            let s = vld1q_u8(src[off..off + 16].first_chunk::<16>().unwrap());
            acc = veorq_u8(acc, scale16_neon(s, &v));
        }
        vst1q_u8(dst_lane, acc);
    }
    if !dst_tail.is_empty() {
        let off = dst_lanes.len() * 16;
        if !ACC {
            dst_tail.fill(0);
        }
        for (term, &src) in srcs.iter().enumerate() {
            let tbl = coeffs.factors(term);
            for (d, s) in dst_tail.chunks_exact_mut(2).zip(src[off..].chunks_exact(2)) {
                let cur = u16::from_le_bytes([d[0], d[1]]);
                let prod = scale16_scalar(u16::from_le_bytes([s[0], s[1]]), &tbl);
                d.copy_from_slice(&(cur ^ prod).to_le_bytes());
            }
        }
    }
}

/// `dst ^= sum(coeffs[i] * srcs[i])` in GF(2^16), NEON.
///
/// # Panics
/// Panics if lengths mismatch or are not multiples of 2 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gather_gf16_neon<T: NibbleFactors>(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs16<T> + ?Sized),
    srcs: &[&[u8]],
) {
    assert!(dst.len().is_multiple_of(2));
    check_gather(
        "binary::mul_add_gather_gf16_neon",
        dst,
        coeffs.count(),
        srcs,
    );
    gather_gf16_impl::<T, true>(dst, coeffs, srcs);
}

/// `dst = sum(coeffs[i] * srcs[i])` in GF(2^16), NEON.
///
/// # Panics
/// Panics if lengths mismatch or are not multiples of 2 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_gather_gf16_neon<T: NibbleFactors>(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs16<T> + ?Sized),
    srcs: &[&[u8]],
) {
    assert!(dst.len().is_multiple_of(2));
    check_gather(
        "binary::mul_into_gather_gf16_neon",
        dst,
        coeffs.count(),
        srcs,
    );
    gather_gf16_impl::<T, false>(dst, coeffs, srcs);
}

/// `rows[i] (+)= coeffs[i] * src` over contiguous GF(2^16) rows, NEON.
///
/// # Panics
/// Panics on geometry mismatch or odd byte length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_scatter_gf16_neon<T: NibbleFactors, const ACC: bool>(
    _token: archmage::NeonToken,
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
        if ACC {
            mul_add_gf16_impl(dst_row, &tbl, src);
        } else {
            mul_into_gf16_impl(dst_row, &tbl, src);
        }
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn matrix_group_gf16_impl<T: NibbleFactors + Clone, M: Matrix<T> + ?Sized, const ACC: bool>(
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
    let vector_len = row_len & !15;
    let mut offset = 0usize;
    while offset < vector_len {
        let mut acc = [vdupq_n_u8(0); 4];
        if ACC {
            for (slot, row) in rows.iter().enumerate() {
                acc[slot] = vld1q_u8(row[offset..offset + 16].first_chunk::<16>().unwrap());
            }
        }
        let mut term = 0usize;
        while term < nterms {
            let chunk = (nterms - term).min(RESOLVE_CHUNK);
            for k in 0..chunk {
                let src = terms.source(term + k);
                let x = vld1q_u8(src[offset..offset + 16].first_chunk::<16>().unwrap());
                for (slot, acc_slot) in acc.iter_mut().take(count).enumerate() {
                    let tbl = terms.coefficient(term + k, row_start + slot);
                    let v = nibble_neon(&tbl);
                    *acc_slot = veorq_u8(*acc_slot, scale16_neon(x, &v));
                }
            }
            term += chunk;
        }
        for (slot, row) in rows.iter_mut().enumerate() {
            vst1q_u8(
                row[offset..offset + 16].first_chunk_mut::<16>().unwrap(),
                acc[slot],
            );
        }
        offset += 16;
    }
    if vector_len < row_len {
        for (slot, row) in rows.iter_mut().enumerate() {
            let tail = &mut row[vector_len..];
            if !ACC {
                tail.fill(0);
            }
            for term in 0..nterms {
                let tbl = terms.coefficient(term, row_start + slot);
                let src_tail = &terms.source(term)[vector_len..];
                for (d, s) in tail.chunks_exact_mut(2).zip(src_tail.chunks_exact(2)) {
                    let cur = u16::from_le_bytes([d[0], d[1]]);
                    let prod = scale16_scalar(u16::from_le_bytes([s[0], s[1]]), &tbl);
                    d.copy_from_slice(&(cur ^ prod).to_le_bytes());
                }
            }
        }
    }
}

/// Contiguous GF(2^16) matrix multiply (`ACC = true` accumulates, `false` overwrites).
///
/// # Panics
/// Panics on geometry mismatch or partial elements.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_matrix_gf16_neon_with<
    T: NibbleFactors + Clone,
    M: Matrix<T> + ?Sized,
    const ACC: bool,
>(
    _token: archmage::NeonToken,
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
        matrix_group_gf16_impl::<T, M, ACC>(&mut [r0, r1, r2, r3], row_start, row_len, terms);
        row_start += 4;
    }
    if !rem.is_empty() {
        let rem_n = rem.len() / row_len;
        let (r0, rest) = rem.split_at_mut(row_len);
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

/// Scattered GF(2^16) matrix multiply (`ACC = true` accumulates, `false` overwrites).
///
/// # Panics
/// Panics on geometry/bounds/overlap violations or partial elements.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_matrix_at_gf16_neon_with<
    T: NibbleFactors + Clone,
    O: RowOffsets + ?Sized,
    M: Matrix<T> + ?Sized,
    const ACC: bool,
>(
    _token: archmage::NeonToken,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
) {
    assert!(row_len.is_multiple_of(2));
    check_scattered_offsets(
        "binary::mul_matrix_at_gf16_neon",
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
        matrix_group_gf16_impl::<T, M, ACC>(&mut slots[..count], row_start, row_len, terms);
        row_start += count;
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn mul_vec_gf16_neon(
    x: core::arch::aarch64::uint8x16_t,
    y: core::arch::aarch64::uint8x16_t,
    delta_lo: core::arch::aarch64::uint8x16_t,
    delta_hi: core::arch::aarch64::uint8x16_t,
    reduction: u8,
) -> core::arch::aarch64::uint8x16_t {
    let lo_mask = vdupq_n_u8(0x0f);
    let even = vreinterpretq_u8_u16(vdupq_n_u16(0x00ff));
    let direct = gf8::multiply_vectors_neon(x, y, reduction);
    let crossed = gf8::multiply_vectors_neon(x, vrev16q_u8(y), reduction);
    let swapped_direct = vrev16q_u8(direct);
    let delta_bd = veorq_u8(
        vqtbl1q_u8(delta_lo, vandq_u8(swapped_direct, lo_mask)),
        vqtbl1q_u8(delta_hi, vshrq_n_u8::<4>(swapped_direct)),
    );
    let constant = veorq_u8(direct, delta_bd);
    let cross_sum = veorq_u8(crossed, vrev16q_u8(crossed));
    let extension = veorq_u8(cross_sum, direct);
    vbslq_u8(even, constant, extension)
}

/// `dst[i] = a[i] * b[i]` in `Rijndael16` (`GF(2^8)[u]/(u^2 + u + delta)`), NEON.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial 2-byte element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_gf16_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    assert!(dst.len().is_multiple_of(2));
    let dlo = vld1q_u8(&delta.lo);
    let dhi = vld1q_u8(&delta.hi);
    let (dl, dt) = dst.as_chunks_mut::<16>();
    let (al, at) = a.as_chunks::<16>();
    let (bl, bt) = b.as_chunks::<16>();
    for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
        vst1q_u8(
            d,
            mul_vec_gf16_neon(vld1q_u8(x), vld1q_u8(y), dlo, dhi, reduction),
        );
    }
    for (d, (x, y)) in dt
        .chunks_exact_mut(2)
        .zip(at.chunks_exact(2).zip(bt.chunks_exact(2)))
    {
        d.copy_from_slice(&tail_product_gf16(
            [x[0], x[1]],
            [y[0], y[1]],
            delta,
            reduction,
        ));
    }
}

/// `dst[i] *= src[i]` in `Rijndael16`, NEON.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial 2-byte element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_gf16_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    src: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(2));
    let dlo = vld1q_u8(&delta.lo);
    let dhi = vld1q_u8(&delta.hi);
    let (dl, dt) = dst.as_chunks_mut::<16>();
    let (sl, st) = src.as_chunks::<16>();
    for (d, s) in dl.iter_mut().zip(sl) {
        let x = vld1q_u8(&*d);
        let y = vld1q_u8(s);
        vst1q_u8(d, mul_vec_gf16_neon(x, y, dlo, dhi, reduction));
    }
    for (d, s) in dt.chunks_exact_mut(2).zip(st.chunks_exact(2)) {
        d.copy_from_slice(&tail_product_gf16(
            [d[0], d[1]],
            [s[0], s[1]],
            delta,
            reduction,
        ));
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn butterfly_slice_gf16_neon(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &impl NibbleFactors,
) {
    if nibble_factors_zero(tables) {
        let zero = vdupq_n_u8(0);
        let (ll, lt) = low.as_chunks_mut::<16>();
        let (hl, ht) = high.as_chunks_mut::<16>();
        match dir {
            ButterflyDir::Dit => high.copy_from_slice(low),
            ButterflyDir::Dif => {
                for (a, b) in ll.iter_mut().zip(hl) {
                    vst1q_u8(a, veorq_u8(vld1q_u8(&*a), vld1q_u8(&*b)));
                    vst1q_u8(b, zero);
                }
                tail_zero_butterfly(lt, ht, dir);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                for (a, b) in ll.iter().zip(hl) {
                    vst1q_u8(b, veorq_u8(vld1q_u8(a), vld1q_u8(&*b)));
                }
                tail_zero_butterfly(lt, ht, dir);
            }
        }
        return;
    }

    let v = nibble_neon(tables);
    let (ll, lt) = low.as_chunks_mut::<16>();
    let (hl, ht) = high.as_chunks_mut::<16>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in ll.iter_mut().zip(hl) {
                let out = veorq_u8(vld1q_u8(&*dl), scale16_neon(vld1q_u8(&*dh), &v));
                vst1q_u8(dl, out);
                vst1q_u8(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in ll.iter_mut().zip(hl) {
                let diff = veorq_u8(vld1q_u8(&*dl), vld1q_u8(&*dh));
                let out_hi = scale16_neon(diff, &v);
                vst1q_u8(dl, diff);
                vst1q_u8(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in ll.iter_mut().zip(hl) {
                let b = vld1q_u8(&*dh);
                let out_lo = veorq_u8(vld1q_u8(&*dl), scale16_neon(b, &v));
                let out_hi = veorq_u8(out_lo, b);
                vst1q_u8(dl, out_lo);
                vst1q_u8(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in ll.iter_mut().zip(hl) {
                let a = vld1q_u8(&*dl);
                let out_hi = veorq_u8(a, vld1q_u8(&*dh));
                let out_lo = veorq_u8(a, scale16_neon(out_hi, &v));
                vst1q_u8(dl, out_lo);
                vst1q_u8(dh, out_hi);
            }
        }
    }
    tail_butterfly_gf16(lt, ht, dir, tables);
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^16), NEON.
///
/// # Panics
/// Panics if lengths mismatch or are not multiples of 2 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_gf16_neon(
    _token: archmage::NeonToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &impl NibbleFactors,
) {
    check_butterfly_pair(
        "binary::butterfly_assign_gf16_neon",
        low.len(),
        high.len(),
        2,
    );
    butterfly_slice_gf16_neon(low, high, dir, tables);
}

/// Row-batched radix-2 butterfly over `(low, high)` in GF(2^16), NEON.
///
/// # Panics
/// Panics on bad geometry.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_gf16_neon<T: NibbleFactors>(
    _token: archmage::NeonToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
) {
    check_butterfly_rows(
        "binary::butterfly_rows_assign_gf16_neon",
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
        butterfly_slice_gf16_neon(lo_row, hi_row, bdir, &tbl);
    }
}

// ---------------------------------------------------------------------------
// NEON (vqtbl1q_u8) GF(2^32) and GF(2^64) tower kernels
// ---------------------------------------------------------------------------

struct FanPaar32Lanes {
    a: NibbleNeon,
    b: NibbleNeon,
    c: NibbleNeon,
    even: core::arch::aarch64::uint8x16_t,
}

#[archmage::rite(neon, import_intrinsics)]
fn fp32_lanes(coeff: Elem<FanPaar32>) -> FanPaar32Lanes {
    let [c0, c1] = coeff.to_components();
    FanPaar32Lanes {
        a: nibble_neon(&FpTowerTables::new(c0)),
        b: nibble_neon(&FpTowerTables::new(c0 + c1.mul_alpha())),
        c: nibble_neon(&FpTowerTables::new(c1)),
        even: vreinterpretq_u8_u32(vdupq_n_u32(0x0000_ffff)),
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn scale_fp32_neon(
    x: core::arch::aarch64::uint8x16_t,
    l: &FanPaar32Lanes,
) -> core::arch::aarch64::uint8x16_t {
    let xa = scale16_neon(x, &l.a);
    let xb = scale16_neon(x, &l.b);
    let same = vbslq_u8(l.even, xa, xb);
    let swapped = vreinterpretq_u8_u16(vrev32q_u16(vreinterpretq_u16_u8(x)));
    let cross = scale16_neon(swapped, &l.c);
    veorq_u8(same, cross)
}

struct Rij32Lanes {
    s0: NibbleNeon,
    s1: NibbleNeon,
    x0: NibbleNeon,
    x1: NibbleNeon,
    even: core::arch::aarch64::uint8x16_t,
}

#[archmage::rite(neon, import_intrinsics)]
fn r32_lanes(coeff: Elem<Rijndael32>) -> Rij32Lanes {
    let [c0, c1] = coeff.to_components();
    let delta = Elem::<Rijndael16>::from_raw(0x2000);
    let t = Tower2Coeff::derive(c0, c1, delta);
    Rij32Lanes {
        s0: nibble_neon(&TowerTables::new(t.same[0])),
        s1: nibble_neon(&TowerTables::new(t.same[1])),
        x0: nibble_neon(&TowerTables::new(t.cross[0])),
        x1: nibble_neon(&TowerTables::new(t.cross[1])),
        even: vreinterpretq_u8_u32(vdupq_n_u32(0x0000_ffff)),
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn scale_r32_neon(
    x: core::arch::aarch64::uint8x16_t,
    l: &Rij32Lanes,
) -> core::arch::aarch64::uint8x16_t {
    let same = vbslq_u8(l.even, scale16_neon(x, &l.s0), scale16_neon(x, &l.s1));
    let swapped = vreinterpretq_u8_u16(vrev32q_u16(vreinterpretq_u16_u8(x)));
    let cross = vbslq_u8(
        l.even,
        scale16_neon(swapped, &l.x0),
        scale16_neon(swapped, &l.x1),
    );
    veorq_u8(same, cross)
}

struct FanPaar64Lanes {
    a: FanPaar32Lanes,
    b: FanPaar32Lanes,
    c: FanPaar32Lanes,
    even: core::arch::aarch64::uint8x16_t,
}

#[archmage::rite(neon, import_intrinsics)]
fn fp64_lanes(coeff: Elem<FanPaar64>) -> FanPaar64Lanes {
    let [c0, c1] = coeff.to_components();
    FanPaar64Lanes {
        a: fp32_lanes(c0),
        b: fp32_lanes(c0 + c1.mul_alpha()),
        c: fp32_lanes(c1),
        even: vreinterpretq_u8_u64(vdupq_n_u64(0x0000_0000_ffff_ffff)),
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn scale_fp64_neon(
    x: core::arch::aarch64::uint8x16_t,
    l: &FanPaar64Lanes,
) -> core::arch::aarch64::uint8x16_t {
    let xa = scale_fp32_neon(x, &l.a);
    let xb = scale_fp32_neon(x, &l.b);
    let same = vbslq_u8(l.even, xa, xb);
    let swapped = vreinterpretq_u8_u32(vrev64q_u32(vreinterpretq_u32_u8(x)));
    let cross = scale_fp32_neon(swapped, &l.c);
    veorq_u8(same, cross)
}

struct Rij64Lanes {
    c0: Rij32Lanes,
    c1: Rij32Lanes,
    d0: NibbleNeon,
    d1: NibbleNeon,
    d_zero: core::arch::aarch64::uint8x16_t,
    dup_lo32_tbl: core::arch::aarch64::uint8x16_t,
}

#[archmage::rite(neon, import_intrinsics)]
fn r64_lanes(coeff: Elem<Rijndael64>) -> Rij64Lanes {
    let [c0, c1] = coeff.to_components();
    // Delta = 0x2000_0000 in Rijndael32 = 0x2000 * v over u^2 + u + 0x2000:
    // (y0 + y1*v) * (0x2000*v) = (y1 * 0x2000^2) + ((y0 + y1) * 0x2000)*v.
    let delta16 = Elem::<Rijndael16>::from_raw(0x2000);
    let delta16_sq = delta16 * delta16;
    Rij64Lanes {
        c0: r32_lanes(c0),
        c1: r32_lanes(c1),
        d0: nibble_neon(&TowerTables::new(delta16_sq)),
        d1: nibble_neon(&TowerTables::new(delta16)),
        d_zero: vreinterpretq_u8_u32(vdupq_n_u32(0x0000_ffff)),
        dup_lo32_tbl: vld1q_u8(&[0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11]),
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn scale_r64_neon(
    x: core::arch::aarch64::uint8x16_t,
    l: &Rij64Lanes,
) -> core::arch::aarch64::uint8x16_t {
    let p_c0 = scale_r32_neon(x, &l.c0);
    let swapped64 = vreinterpretq_u8_u32(vrev64q_u32(vreinterpretq_u32_u8(x)));
    let p_c1 = scale_r32_neon(swapped64, &l.c1);

    // Low 32 of each 64-bit element in `p_c1` holds `y = x1 * c1`; upper 32 holds `x0 * c1`.
    // Compute `[delta32 * y, 0]` in the low32/hi32 slots, plus `[0, y]`.
    let y_dup = vqtbl1q_u8(p_c1, l.dup_lo32_tbl);
    let y_swap16 = vreinterpretq_u8_u16(vrev32q_u16(vreinterpretq_u16_u8(p_c1)));
    let y_xor = veorq_u8(p_c1, y_swap16);
    let d_lo = scale16_neon(y_swap16, &l.d0);
    let d_hi = scale16_neon(y_xor, &l.d1);
    let delta_y = vbslq_u8(l.d_zero, d_lo, d_hi);

    // Target low32 = lo32(p_c0) ^ lo32(delta_y),
    // target hi32  = hi32(p_c0) ^ hi32(p_c1) ^ lo32(p_c1).
    let mask_lo32 = l.c0.even; // 0x0000_ffff? No, need 0x0000_0000_ffff_ffff!
    let even64 = vreinterpretq_u8_u64(vdupq_n_u64(0x0000_0000_ffff_ffff));
    let _ = mask_lo32;
    let contrib = vbslq_u8(even64, delta_y, y_dup);
    let p_hi = vandq_u8(
        p_c1,
        vreinterpretq_u8_u64(vdupq_n_u64(0xffff_ffff_0000_0000)),
    );
    veorq_u8(veorq_u8(p_c0, p_hi), contrib)
}

macro_rules! impl_tower_ops {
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
        /// `dst ^= coeff * src` over 16-byte NEON lanes.
        ///
        /// # Panics
        /// Panics if lengths mismatch or hold a partial element.
        #[allow(clippy::used_underscore_binding)]
        #[archmage::arcane(import_intrinsics)]
        pub fn $mul_add_fn(
            _token: archmage::NeonToken,
            dst: &mut [u8],
            coeff: Elem<$elem_ty>,
            src: &[u8],
        ) {
            assert_eq!(dst.len(), src.len());
            assert!(dst.len().is_multiple_of($bytes));
            let l = $make_lanes(coeff);
            let (dl, dt) = dst.as_chunks_mut::<16>();
            let (sl, st) = src.as_chunks::<16>();
            for (d, s) in dl.iter_mut().zip(sl) {
                vst1q_u8(d, veorq_u8(vld1q_u8(&*d), $scale_fn(vld1q_u8(s), &l)));
            }
            fallback::mul_row::<$elem_ty, true>(dt, coeff, st);
        }

        /// `dst = coeff * dst` over 16-byte NEON lanes.
        ///
        /// # Panics
        /// Panics if `dst.len()` holds a partial element.
        #[allow(clippy::used_underscore_binding)]
        #[archmage::arcane(import_intrinsics)]
        pub fn $mul_assign_fn(_token: archmage::NeonToken, dst: &mut [u8], coeff: Elem<$elem_ty>) {
            assert!(dst.len().is_multiple_of($bytes));
            let l = $make_lanes(coeff);
            let (dl, dt) = dst.as_chunks_mut::<16>();
            for d in dl {
                let x = vld1q_u8(&*d);
                vst1q_u8(d, $scale_fn(x, &l));
            }
            fallback::mul_assign::<$elem_ty>(dt, coeff);
        }

        /// `dst = coeff * src` over 16-byte NEON lanes.
        ///
        /// # Panics
        /// Panics if lengths mismatch or hold a partial element.
        #[allow(clippy::used_underscore_binding)]
        #[archmage::arcane(import_intrinsics)]
        pub fn $mul_into_fn(
            _token: archmage::NeonToken,
            dst: &mut [u8],
            coeff: Elem<$elem_ty>,
            src: &[u8],
        ) {
            assert_eq!(dst.len(), src.len());
            assert!(dst.len().is_multiple_of($bytes));
            let l = $make_lanes(coeff);
            let (dl, dt) = dst.as_chunks_mut::<16>();
            let (sl, st) = src.as_chunks::<16>();
            for (d, s) in dl.iter_mut().zip(sl) {
                vst1q_u8(d, $scale_fn(vld1q_u8(s), &l));
            }
            fallback::mul_row::<$elem_ty, false>(dt, coeff, st);
        }

        #[archmage::rite(neon, import_intrinsics)]
        fn slice_butterfly(
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<$elem_ty>,
        ) {
            if coeff == Elem::<$elem_ty>::ZERO {
                let zero = vdupq_n_u8(0);
                let (ll, lt) = low.as_chunks_mut::<16>();
                let (hl, ht) = high.as_chunks_mut::<16>();
                match dir {
                    ButterflyDir::Dit => high.copy_from_slice(low),
                    ButterflyDir::Dif => {
                        for (a, b) in ll.iter_mut().zip(hl) {
                            vst1q_u8(a, veorq_u8(vld1q_u8(&*a), vld1q_u8(&*b)));
                            vst1q_u8(b, zero);
                        }
                        tail_zero_butterfly(lt, ht, dir);
                    }
                    ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                        for (a, b) in ll.iter().zip(hl) {
                            vst1q_u8(b, veorq_u8(vld1q_u8(a), vld1q_u8(&*b)));
                        }
                        tail_zero_butterfly(lt, ht, dir);
                    }
                }
                return;
            }
            let l = $make_lanes(coeff);
            let (ll, lt) = low.as_chunks_mut::<16>();
            let (hl, ht) = high.as_chunks_mut::<16>();
            match dir {
                ButterflyDir::Dit => {
                    for (dl, dh) in ll.iter_mut().zip(hl) {
                        let out = veorq_u8(vld1q_u8(&*dl), $scale_fn(vld1q_u8(&*dh), &l));
                        vst1q_u8(dl, out);
                        vst1q_u8(dh, out);
                    }
                }
                ButterflyDir::Dif => {
                    for (dl, dh) in ll.iter_mut().zip(hl) {
                        let diff = veorq_u8(vld1q_u8(&*dl), vld1q_u8(&*dh));
                        let out_hi = $scale_fn(diff, &l);
                        vst1q_u8(dl, diff);
                        vst1q_u8(dh, out_hi);
                    }
                }
                ButterflyDir::AdditiveForward => {
                    for (dl, dh) in ll.iter_mut().zip(hl) {
                        let b = vld1q_u8(&*dh);
                        let out_lo = veorq_u8(vld1q_u8(&*dl), $scale_fn(b, &l));
                        let out_hi = veorq_u8(out_lo, b);
                        vst1q_u8(dl, out_lo);
                        vst1q_u8(dh, out_hi);
                    }
                }
                ButterflyDir::AdditiveInverse => {
                    for (dl, dh) in ll.iter_mut().zip(hl) {
                        let a = vld1q_u8(&*dl);
                        let out_hi = veorq_u8(a, vld1q_u8(&*dh));
                        let out_lo = veorq_u8(a, $scale_fn(out_hi, &l));
                        vst1q_u8(dl, out_lo);
                        vst1q_u8(dh, out_hi);
                    }
                }
            }
            fallback::butterfly_assign::<$elem_ty>(lt, ht, dir, coeff);
        }

        /// Fused single-pass butterfly over `(low, high)` in NEON.
        ///
        /// # Panics
        /// Panics if lengths mismatch or hold a partial element.
        #[allow(private_interfaces, clippy::used_underscore_binding)]
        #[archmage::arcane(import_intrinsics)]
        pub fn $bfly_fn(
            _token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<$elem_ty>,
        ) {
            check_butterfly_pair(stringify!($bfly_fn), low.len(), high.len(), $bytes);
            slice_butterfly(low, high, dir, coeff);
        }

        /// Row-batched radix-2 butterfly over `(low, high)` in NEON.
        ///
        /// # Panics
        /// Panics on bad geometry.
        #[allow(private_interfaces, clippy::used_underscore_binding)]
        #[archmage::arcane(import_intrinsics)]
        pub fn $bfly_rows_fn(
            _token: archmage::NeonToken,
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
                slice_butterfly(lo_row, hi_row, bdir, twiddle(j));
            }
        }
    };
}

mod fp32_impl {
    use super::*;
    impl_tower_ops!(
        FanPaar32,
        4,
        FanPaar32Lanes,
        fp32_lanes,
        scale_fp32_neon,
        mul_add_fan_paar32_neon,
        mul_assign_fan_paar32_neon,
        mul_into_fan_paar32_neon,
        butterfly_assign_fan_paar32_neon,
        butterfly_rows_assign_fan_paar32_neon
    );
}

mod r32_impl {
    use super::*;
    impl_tower_ops!(
        Rijndael32,
        4,
        Rij32Lanes,
        r32_lanes,
        scale_r32_neon,
        mul_add_rijndael32_neon,
        mul_assign_rijndael32_neon,
        mul_into_rijndael32_neon,
        butterfly_assign_rijndael32_neon,
        butterfly_rows_assign_rijndael32_neon
    );
}

mod fp64_impl {
    use super::*;
    impl_tower_ops!(
        FanPaar64,
        8,
        FanPaar64Lanes,
        fp64_lanes,
        scale_fp64_neon,
        mul_add_fan_paar64_neon,
        mul_assign_fan_paar64_neon,
        mul_into_fan_paar64_neon,
        butterfly_assign_fan_paar64_neon,
        butterfly_rows_assign_fan_paar64_neon
    );
}

mod r64_impl {
    use super::*;
    impl_tower_ops!(
        Rijndael64,
        8,
        Rij64Lanes,
        r64_lanes,
        scale_r64_neon,
        mul_add_rijndael64_neon,
        mul_assign_rijndael64_neon,
        mul_into_rijndael64_neon,
        butterfly_assign_rijndael64_neon,
        butterfly_rows_assign_rijndael64_neon
    );
}

pub use fp32_impl::{
    butterfly_assign_fan_paar32_neon, butterfly_rows_assign_fan_paar32_neon,
    mul_add_fan_paar32_neon, mul_assign_fan_paar32_neon, mul_into_fan_paar32_neon,
};
pub use fp64_impl::{
    butterfly_assign_fan_paar64_neon, butterfly_rows_assign_fan_paar64_neon,
    mul_add_fan_paar64_neon, mul_assign_fan_paar64_neon, mul_into_fan_paar64_neon,
};
pub use r32_impl::{
    butterfly_assign_rijndael32_neon, butterfly_rows_assign_rijndael32_neon,
    mul_add_rijndael32_neon, mul_assign_rijndael32_neon, mul_into_rijndael32_neon,
};
pub use r64_impl::{
    butterfly_assign_rijndael64_neon, butterfly_rows_assign_rijndael64_neon,
    mul_add_rijndael64_neon, mul_assign_rijndael64_neon, mul_into_rijndael64_neon,
};

// ---------------------------------------------------------------------------
// NEON-AES (vmull_p64) GF(2) Barrett kernels for Polynomial<S, u16/u32/u64>
// ---------------------------------------------------------------------------

/// Precomputed GF(2) Barrett reduction parameters for degrees `2..=64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolyBarrett {
    /// Field extension degree `2..=64`.
    pub degree: u32,
    /// Low `degree` bits of the defining polynomial (`poly ^ (1 << degree)`).
    pub poly_lo: u64,
    /// Precomputed quotient polynomial `floor(x^(2*degree - 2) / poly)`.
    pub mu: u64,
    /// Active bit mask (`(1 << degree) - 1`, or `u64::MAX` for degree 64).
    pub mask: u64,
}

impl PolyBarrett {
    /// Builds Barrett parameters at compile time for `degree in 2..=64`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn new(degree: u32, poly: u128) -> Self {
        let mask = if degree >= 64 {
            u64::MAX
        } else {
            (1u64 << degree) - 1
        };
        let poly_lo = (poly as u64) & mask;
        let top_deg = 2 * degree - 2;
        let mut rem = 1u128 << top_deg;
        let mut q = 0u64;
        let mut shift = top_deg.cast_signed() - degree.cast_signed();
        while shift >= 0 {
            let bit = (degree.cast_signed() + shift).cast_unsigned();
            if (rem >> bit) & 1 != 0 {
                q |= 1u64 << shift;
                rem ^= poly << shift;
            }
            shift -= 1;
        }
        Self {
            degree,
            poly_lo,
            mu: q,
            mask,
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
#[archmage::rite(neon_aes, import_intrinsics)]
#[inline]
fn barrett_mul_u64(a: u64, b: u64, p: &PolyBarrett) -> u64 {
    let a = a & p.mask;
    let b = b & p.mask;
    let prod = vmull_p64(a, b);
    let hi = (prod >> p.degree) as u64;
    let q = (vmull_p64(hi, p.mu) >> (p.degree - 2)) as u64;
    let qr = vmull_p64(q, p.poly_lo) as u64;
    ((prod as u64) ^ qr) & p.mask
}

/// Element-width adapter over 2/4/8-byte lanes driven by `vmull_p64` Barrett.
#[archmage::rite(neon_aes, import_intrinsics)]
fn mul_row_poly_impl<const BYTES: usize, const ACC: bool>(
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
    if BYTES == 8 {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let sv = u64::from_le_bytes(s.try_into().unwrap());
            let prod = if coeff == 1 {
                sv & p.mask
            } else {
                barrett_mul_u64(sv, coeff, p)
            };
            let out = if ACC {
                (u64::from_le_bytes(d.try_into().unwrap()) & p.mask) ^ prod
            } else {
                prod
            };
            d.copy_from_slice(&out.to_le_bytes());
        }
    } else if BYTES == 4 {
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let sv = u64::from(u32::from_le_bytes(s.try_into().unwrap()));
            let prod = if coeff == 1 {
                sv & p.mask
            } else {
                barrett_mul_u64(sv, coeff, p)
            };
            let out = if ACC {
                (u64::from(u32::from_le_bytes(d.try_into().unwrap())) & p.mask) ^ prod
            } else {
                prod
            };
            #[allow(clippy::cast_possible_truncation)]
            d.copy_from_slice(&(out as u32).to_le_bytes());
        }
    } else {
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let sv = u64::from(u16::from_le_bytes(s.try_into().unwrap()));
            let prod = if coeff == 1 {
                sv & p.mask
            } else {
                barrett_mul_u64(sv, coeff, p)
            };
            let out = if ACC {
                (u64::from(u16::from_le_bytes(d.try_into().unwrap())) & p.mask) ^ prod
            } else {
                prod
            };
            #[allow(clippy::cast_possible_truncation)]
            d.copy_from_slice(&(out as u16).to_le_bytes());
        }
    }
}

#[archmage::rite(neon_aes, import_intrinsics)]
fn mul_assign_poly_impl<const BYTES: usize>(dst: &mut [u8], coeff: u64, p: &PolyBarrett) {
    let coeff = coeff & p.mask;
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == 1 {
        if BYTES == 8 {
            for d in dst.chunks_exact_mut(8) {
                let dv = u64::from_le_bytes(d.try_into().unwrap()) & p.mask;
                d.copy_from_slice(&dv.to_le_bytes());
            }
        } else if BYTES == 4 {
            #[allow(clippy::cast_possible_truncation)]
            let mask32 = p.mask as u32;
            for d in dst.chunks_exact_mut(4) {
                let dv = u32::from_le_bytes(d.try_into().unwrap()) & mask32;
                d.copy_from_slice(&dv.to_le_bytes());
            }
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let mask16 = p.mask as u16;
            for d in dst.chunks_exact_mut(2) {
                let dv = u16::from_le_bytes(d.try_into().unwrap()) & mask16;
                d.copy_from_slice(&dv.to_le_bytes());
            }
        }
        return;
    }
    if BYTES == 8 {
        for d in dst.chunks_exact_mut(8) {
            let dv = u64::from_le_bytes(d.try_into().unwrap());
            d.copy_from_slice(&barrett_mul_u64(dv, coeff, p).to_le_bytes());
        }
    } else if BYTES == 4 {
        #[allow(clippy::cast_possible_truncation)]
        for d in dst.chunks_exact_mut(4) {
            let dv = u64::from(u32::from_le_bytes(d.try_into().unwrap()));
            let res = barrett_mul_u64(dv, coeff, p) as u32;
            d.copy_from_slice(&res.to_le_bytes());
        }
    } else {
        #[allow(clippy::cast_possible_truncation)]
        for d in dst.chunks_exact_mut(2) {
            let dv = u64::from(u16::from_le_bytes(d.try_into().unwrap()));
            let res = barrett_mul_u64(dv, coeff, p) as u16;
            d.copy_from_slice(&res.to_le_bytes());
        }
    }
}

#[archmage::rite(neon_aes, import_intrinsics)]
fn butterfly_poly_impl<const BYTES: usize>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
    p: &PolyBarrett,
) {
    let tw = twiddle & p.mask;
    if BYTES == 8 {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = u64::from_le_bytes(l.try_into().unwrap()) & p.mask;
            let v = u64::from_le_bytes(h.try_into().unwrap()) & p.mask;
            let (u_out, v_out) = poly_bfly_step(u, v, dir, tw, p);
            l.copy_from_slice(&u_out.to_le_bytes());
            h.copy_from_slice(&v_out.to_le_bytes());
        }
    } else if BYTES == 4 {
        #[allow(clippy::cast_possible_truncation)]
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = u64::from(u32::from_le_bytes(l.try_into().unwrap())) & p.mask;
            let v = u64::from(u32::from_le_bytes(h.try_into().unwrap())) & p.mask;
            let (u_out, v_out) = poly_bfly_step(u, v, dir, tw, p);
            l.copy_from_slice(&(u_out as u32).to_le_bytes());
            h.copy_from_slice(&(v_out as u32).to_le_bytes());
        }
    } else {
        #[allow(clippy::cast_possible_truncation)]
        for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
            let u = u64::from(u16::from_le_bytes(l.try_into().unwrap())) & p.mask;
            let v = u64::from(u16::from_le_bytes(h.try_into().unwrap())) & p.mask;
            let (u_out, v_out) = poly_bfly_step(u, v, dir, tw, p);
            l.copy_from_slice(&(u_out as u16).to_le_bytes());
            h.copy_from_slice(&(v_out as u16).to_le_bytes());
        }
    }
}

#[archmage::rite(neon_aes, import_intrinsics)]
#[inline]
fn poly_bfly_step(u: u64, v: u64, dir: ButterflyDir, tw: u64, p: &PolyBarrett) -> (u64, u64) {
    if tw == 0 {
        return match dir {
            ButterflyDir::Dit => (u, u),
            ButterflyDir::Dif => (u ^ v, 0),
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, u ^ v),
        };
    }
    if tw == 1 {
        return match dir {
            ButterflyDir::Dit | ButterflyDir::Dif => {
                let s = u ^ v;
                (s, s)
            }
            ButterflyDir::AdditiveForward => (u ^ v, u),
            ButterflyDir::AdditiveInverse => (v, u ^ v),
        };
    }
    match dir {
        ButterflyDir::Dit => {
            let s = u ^ barrett_mul_u64(v, tw, p);
            (s, s)
        }
        ButterflyDir::Dif => {
            let d = u ^ v;
            (d, barrett_mul_u64(d, tw, p))
        }
        ButterflyDir::AdditiveForward => {
            let lo = u ^ barrett_mul_u64(v, tw, p);
            (lo, v ^ lo)
        }
        ButterflyDir::AdditiveInverse => {
            let hi = v ^ u;
            (u ^ barrett_mul_u64(hi, tw, p), hi)
        }
    }
}

/// `dst = coeff * dst` for flat polynomial fields (`BYTES in {2, 4, 8}`) via `vmull_p64`.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `BYTES`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_poly_neon_aes<const BYTES: usize>(
    _token: archmage::NeonAesToken,
    dst: &mut [u8],
    coeff: u64,
    p: &PolyBarrett,
) {
    assert!(dst.len().is_multiple_of(BYTES));
    mul_assign_poly_impl::<BYTES>(dst, coeff, p);
}

/// `dst (+)= coeff * src` for flat polynomial fields (`BYTES in {2, 4, 8}`) via `vmull_p64`.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_row_poly_neon_aes<const BYTES: usize, const ACC: bool>(
    _token: archmage::NeonAesToken,
    dst: &mut [u8],
    coeff: u64,
    src: &[u8],
    p: &PolyBarrett,
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(BYTES));
    mul_row_poly_impl::<BYTES, ACC>(dst, coeff, src, p);
}

/// `dst[i] = a[i] * b[i]` for flat polynomial fields (`BYTES in {2, 4, 8}`) via `vmull_p64`.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_into_poly_neon_aes<const BYTES: usize>(
    _token: archmage::NeonAesToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: &PolyBarrett,
) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    assert!(dst.len().is_multiple_of(BYTES));
    if BYTES == 8 {
        for ((d, x), y) in dst
            .chunks_exact_mut(8)
            .zip(a.chunks_exact(8))
            .zip(b.chunks_exact(8))
        {
            let xv = u64::from_le_bytes(x.try_into().unwrap());
            let yv = u64::from_le_bytes(y.try_into().unwrap());
            d.copy_from_slice(&barrett_mul_u64(xv, yv, p).to_le_bytes());
        }
    } else if BYTES == 4 {
        #[allow(clippy::cast_possible_truncation)]
        for ((d, x), y) in dst
            .chunks_exact_mut(4)
            .zip(a.chunks_exact(4))
            .zip(b.chunks_exact(4))
        {
            let xv = u64::from(u32::from_le_bytes(x.try_into().unwrap()));
            let yv = u64::from(u32::from_le_bytes(y.try_into().unwrap()));
            let res = barrett_mul_u64(xv, yv, p) as u32;
            d.copy_from_slice(&res.to_le_bytes());
        }
    } else {
        #[allow(clippy::cast_possible_truncation)]
        for ((d, x), y) in dst
            .chunks_exact_mut(2)
            .zip(a.chunks_exact(2))
            .zip(b.chunks_exact(2))
        {
            let xv = u64::from(u16::from_le_bytes(x.try_into().unwrap()));
            let yv = u64::from(u16::from_le_bytes(y.try_into().unwrap()));
            let res = barrett_mul_u64(xv, yv, p) as u16;
            d.copy_from_slice(&res.to_le_bytes());
        }
    }
}

/// `dst[i] *= src[i]` for flat polynomial fields (`BYTES in {2, 4, 8}`) via `vmull_p64`.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_poly_neon_aes<const BYTES: usize>(
    _token: archmage::NeonAesToken,
    dst: &mut [u8],
    src: &[u8],
    p: &PolyBarrett,
) {
    assert_eq!(dst.len(), src.len());
    assert!(dst.len().is_multiple_of(BYTES));
    if BYTES == 8 {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let dv = u64::from_le_bytes(d.try_into().unwrap());
            let sv = u64::from_le_bytes(s.try_into().unwrap());
            d.copy_from_slice(&barrett_mul_u64(dv, sv, p).to_le_bytes());
        }
    } else if BYTES == 4 {
        #[allow(clippy::cast_possible_truncation)]
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let dv = u64::from(u32::from_le_bytes(d.try_into().unwrap()));
            let sv = u64::from(u32::from_le_bytes(s.try_into().unwrap()));
            let res = barrett_mul_u64(dv, sv, p) as u32;
            d.copy_from_slice(&res.to_le_bytes());
        }
    } else {
        #[allow(clippy::cast_possible_truncation)]
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let dv = u64::from(u16::from_le_bytes(d.try_into().unwrap()));
            let sv = u64::from(u16::from_le_bytes(s.try_into().unwrap()));
            let res = barrett_mul_u64(dv, sv, p) as u16;
            d.copy_from_slice(&res.to_le_bytes());
        }
    }
}

/// Fused single-pass butterfly for flat polynomial fields via `vmull_p64`.
///
/// # Panics
/// Panics if lengths mismatch or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_poly_neon_aes<const BYTES: usize>(
    _token: archmage::NeonAesToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
    p: &PolyBarrett,
) {
    check_butterfly_pair(
        "binary::butterfly_assign_poly_neon_aes",
        low.len(),
        high.len(),
        BYTES,
    );
    butterfly_poly_impl::<BYTES>(low, high, dir, twiddle, p);
}

/// Row-batched radix-2 butterfly for flat polynomial fields via `vmull_p64`.
///
/// # Panics
/// Panics on bad geometry.
#[allow(clippy::too_many_arguments, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_poly_neon_aes<const BYTES: usize>(
    _token: archmage::NeonAesToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: &PolyBarrett,
) {
    check_butterfly_rows(
        "binary::butterfly_rows_assign_poly_neon_aes",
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
        butterfly_poly_impl::<BYTES>(lo_row, hi_row, bdir, twiddle(j), p);
    }
}
