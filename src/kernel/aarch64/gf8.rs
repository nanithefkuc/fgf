//! GF(2^<=8) kernels for `aarch64` NEON (`vqtbl1q_u8` split-nibble shuffle and
//! `vmull_p8` elementwise Barrett multiplication).
//!
//! Covers unpadded `GF(2^8)` (`Aes8`, `Rs8`, degree-8 `Polynomial`, `Normal`,
//! `Cantor`, `FanPaar8`) as well as padded degrees `2..=7` via `MASKED = true`
//! variants that mask padding bits on input reads and write zero padding bits
//! on output.

use super::{
    check_butterfly_pair, check_butterfly_rows, check_gather, check_scattered_offsets,
    radix2_dir_to_butterfly, split_disjoint_rows_mut,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::{AES_BANK, NibbleTable, ScaleTable, ZERO_TABLE, fp_scale_table_entry};

/// Representation-erased GF(2^<=8) multiplier state for `aarch64` kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    /// Nibble multiplication table pair (`lo`, `hi`) for `vqtbl1q_u8` and scalar tails.
    pub table: &'static ScaleTable,
}

impl Prepared {
    /// Constructs a prepared GF(2^<=8) coefficient from a nibble scale table.
    #[inline]
    #[must_use]
    pub const fn from_table(table: &'static ScaleTable) -> Self {
        Self { table }
    }

    /// Resolves an AES (`0x11B`) byte coefficient against the shared scale bank.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn aes(raw: u8) -> Self {
        Self {
            table: &AES_BANK[raw as usize],
        }
    }

    /// Resolves a Fan-Paar byte coefficient against the shared scale bank.
    #[inline]
    #[must_use]
    pub fn fan_paar(raw: u8) -> Self {
        Self {
            table: fp_scale_table_entry(raw),
        }
    }

    /// Raw coefficient byte encoded in this prepared coefficient.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn byte(self) -> u8 {
        self.table.coeff
    }

    /// Prepared representation of additive zero.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self { table: &ZERO_TABLE }
    }

    /// Returns `true` if this coefficient is zero.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.table.coeff == 0
    }
}

/// Random access to prepared GF(2^<=8) coefficients for scatter and gather entries.
pub trait Coeffs {
    /// Number of coefficients in this sequence.
    fn count(&self) -> usize;

    /// Returns the prepared coefficient at `index`.
    fn resolved(&self, index: usize) -> Prepared;

    /// Returns the nibble scale table at `index`.
    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        self.resolved(index).table
    }
}

impl Coeffs for [Prepared] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

#[cfg(feature = "alloc")]
impl Coeffs for alloc::vec::Vec<Prepared> {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

impl<const N: usize> Coeffs for [Prepared; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

const RESOLVE_CHUNK: usize = 32;

#[inline]
fn mul_table_scalar(table: &impl NibbleTable, x: u8) -> u8 {
    let (lo, hi) = table.halves();
    lo[usize::from(x & 0x0f)] ^ hi[usize::from(x >> 4)]
}

#[inline]
fn mul_add_nibble<const MASKED: bool>(
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
    mask: u8,
) {
    let (lo, hi) = table.halves();
    for (d, &s) in dst.iter_mut().zip(src) {
        let base = if MASKED { *d & mask } else { *d };
        *d = base ^ lo[usize::from(s & 0x0f)] ^ hi[usize::from(s >> 4)];
    }
}

#[inline]
fn mul_assign_nibble(dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    for d in dst.iter_mut() {
        let x = *d;
        *d = lo[usize::from(x & 0x0f)] ^ hi[usize::from(x >> 4)];
    }
}

#[inline]
fn mul_into_nibble(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    let (lo, hi) = table.halves();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = lo[usize::from(s & 0x0f)] ^ hi[usize::from(s >> 4)];
    }
}

#[inline]
fn tail_butterfly_nibble<const MASKED: bool>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
    mask: u8,
) {
    let (lo_tbl, hi_tbl) = table.halves();
    let mul = |x: u8| lo_tbl[usize::from(x & 0x0f)] ^ hi_tbl[usize::from(x >> 4)];
    match dir {
        ButterflyDir::Dit => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let lhs = if MASKED { *a & mask } else { *a };
                let out = lhs ^ mul(*b);
                *a = out;
                *b = out;
            }
        }
        ButterflyDir::Dif => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let diff = if MASKED { (*a ^ *b) & mask } else { *a ^ *b };
                *a = diff;
                *b = mul(diff);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let lhs = if MASKED { *a & mask } else { *a };
                let rhs = if MASKED { *b & mask } else { *b };
                let out_lo = lhs ^ mul(rhs);
                *a = out_lo;
                *b = rhs ^ out_lo;
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let lhs = if MASKED { *a & mask } else { *a };
                let out_hi = if MASKED { (*b ^ *a) & mask } else { *b ^ *a };
                *a = lhs ^ mul(out_hi);
                *b = out_hi;
            }
        }
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn vqtbl_mul(
    x: core::arch::aarch64::uint8x16_t,
    lo_tbl: core::arch::aarch64::uint8x16_t,
    hi_tbl: core::arch::aarch64::uint8x16_t,
    lo_mask: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
    let p_lo = vqtbl1q_u8(lo_tbl, vandq_u8(x, lo_mask));
    let p_hi = vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(x));
    veorq_u8(p_lo, p_hi)
}

#[archmage::rite(neon, import_intrinsics)]
fn mul_add_impl<const MASKED: bool>(
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
    mask: u8,
) {
    let (lo, hi) = table.halves();
    let lo_tbl = vld1q_u8(lo);
    let hi_tbl = vld1q_u8(hi);
    let lo_mask = vdupq_n_u8(0x0f);
    let v_mask = vdupq_n_u8(mask);

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dt, st) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dl, _) = dt.as_chunks_mut::<16>();
        let (sl, _) = st.as_chunks::<16>();
        for (dst_lane, src_lane) in dl.iter_mut().zip(sl) {
            let mut d = vld1q_u8(&*dst_lane);
            if MASKED {
                d = vandq_u8(d, v_mask);
            }
            let p = vqtbl_mul(vld1q_u8(src_lane), lo_tbl, hi_tbl, lo_mask);
            vst1q_u8(dst_lane, veorq_u8(d, p));
        }
    }

    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let mut d = vld1q_u8(&*dst_lane);
        if MASKED {
            d = vandq_u8(d, v_mask);
        }
        let p = vqtbl_mul(vld1q_u8(src_lane), lo_tbl, hi_tbl, lo_mask);
        vst1q_u8(dst_lane, veorq_u8(d, p));
    }
    mul_add_nibble::<MASKED>(dst_tail, table, src_tail, mask);
}

#[archmage::rite(neon, import_intrinsics)]
fn mul_assign_impl(dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    let lo_tbl = vld1q_u8(lo);
    let hi_tbl = vld1q_u8(hi);
    let lo_mask = vdupq_n_u8(0x0f);

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for tile in dst_tiles {
        let (lanes, _) = tile.as_chunks_mut::<16>();
        for lane in lanes {
            let x = vld1q_u8(&*lane);
            vst1q_u8(lane, vqtbl_mul(x, lo_tbl, hi_tbl, lo_mask));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for lane in dst_lanes {
        let x = vld1q_u8(&*lane);
        vst1q_u8(lane, vqtbl_mul(x, lo_tbl, hi_tbl, lo_mask));
    }
    mul_assign_nibble(dst_tail, table);
}

#[archmage::rite(neon, import_intrinsics)]
fn mul_into_impl(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    let (lo, hi) = table.halves();
    let lo_tbl = vld1q_u8(lo);
    let hi_tbl = vld1q_u8(hi);
    let lo_mask = vdupq_n_u8(0x0f);

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dt, st) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dl, _) = dt.as_chunks_mut::<16>();
        let (sl, _) = st.as_chunks::<16>();
        for (dst_lane, src_lane) in dl.iter_mut().zip(sl) {
            vst1q_u8(
                dst_lane,
                vqtbl_mul(vld1q_u8(src_lane), lo_tbl, hi_tbl, lo_mask),
            );
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        vst1q_u8(
            dst_lane,
            vqtbl_mul(vld1q_u8(src_lane), lo_tbl, hi_tbl, lo_mask),
        );
    }
    mul_into_nibble(dst_tail, table, src_tail);
}

/// `dst ^= coeff * src` over 16-byte NEON lanes via `vqtbl1q_u8`.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    mul_add_impl::<false>(dst, table, src, 0xff);
}

/// Masked `dst = (dst & mask) ^ (coeff * src)` for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_add_masked_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
    mask: u8,
) {
    assert_eq!(dst.len(), src.len());
    mul_add_impl::<true>(dst, table, src, mask);
}

/// `dst = coeff * dst` over 16-byte NEON lanes via `vqtbl1q_u8`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], table: &impl NibbleTable) {
    mul_assign_impl(dst, table);
}

/// `dst = coeff * src` over 16-byte NEON lanes via `vqtbl1q_u8`.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    mul_into_impl(dst, table, src);
}

#[archmage::rite(neon, import_intrinsics)]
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
        "gf8::scatter_neon: buffer length {} != {} rows * {row_len}",
        rows.len(),
        nrows,
    );
    assert_eq!(
        src.len(),
        row_len,
        "gf8::scatter_neon: src length {} != row_len {row_len}",
        src.len(),
    );
    if nrows == 0 || row_len == 0 {
        return;
    }
    let lo_mask = vdupq_n_u8(0x0f);
    let v_mask = vdupq_n_u8(mask);

    let (batch4, rem_rows) = rows.split_at_mut((nrows / 4) * 4 * row_len);
    let mut row_idx = 0usize;
    for chunk in batch4.chunks_exact_mut(4 * row_len) {
        let (r0, rest) = chunk.split_at_mut(row_len);
        let (r1, rest) = rest.split_at_mut(row_len);
        let (r2, r3) = rest.split_at_mut(row_len);
        let tbls = [
            coeffs.table(row_idx),
            coeffs.table(row_idx + 1),
            coeffs.table(row_idx + 2),
            coeffs.table(row_idx + 3),
        ];
        let lo = [
            vld1q_u8(&tbls[0].lo),
            vld1q_u8(&tbls[1].lo),
            vld1q_u8(&tbls[2].lo),
            vld1q_u8(&tbls[3].lo),
        ];
        let hi = [
            vld1q_u8(&tbls[0].hi),
            vld1q_u8(&tbls[1].hi),
            vld1q_u8(&tbls[2].hi),
            vld1q_u8(&tbls[3].hi),
        ];

        let (s_lanes, s_tail) = src.as_chunks::<16>();
        let (d0, t0) = r0.as_chunks_mut::<16>();
        let (d1, t1) = r1.as_chunks_mut::<16>();
        let (d2, t2) = r2.as_chunks_mut::<16>();
        let (d3, t3) = r3.as_chunks_mut::<16>();
        for (idx, s_lane) in s_lanes.iter().enumerate() {
            let x = vld1q_u8(s_lane);
            let idx_lo = vandq_u8(x, lo_mask);
            let idx_hi = vshrq_n_u8::<4>(x);
            let dst_lanes = [&mut d0[idx], &mut d1[idx], &mut d2[idx], &mut d3[idx]];
            for slot in 0..4 {
                let prod = veorq_u8(vqtbl1q_u8(lo[slot], idx_lo), vqtbl1q_u8(hi[slot], idx_hi));
                let out = if ACC {
                    let cur = if MASKED {
                        vandq_u8(vld1q_u8(&*dst_lanes[slot]), v_mask)
                    } else {
                        vld1q_u8(&*dst_lanes[slot])
                    };
                    veorq_u8(cur, prod)
                } else {
                    prod
                };
                vst1q_u8(dst_lanes[slot], out);
            }
        }
        for (slot, tail) in [t0, t1, t2, t3].into_iter().enumerate() {
            if ACC {
                mul_add_nibble::<MASKED>(tail, tbls[slot], s_tail, mask);
            } else {
                mul_into_nibble(tail, tbls[slot], s_tail);
            }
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

/// `rows[i] ^= coeffs[i] * src` over contiguous rows, NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if `rows.len() != coeffs.count() * row_len` or `src.len() != row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_scatter_neon(
    _token: archmage::NeonToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    scatter_impl::<true, false>(rows, row_len, coeffs, src, 0xff);
}

/// Masked `rows[i] = (rows[i] & mask) ^ (coeffs[i] * src)`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_add_scatter_masked_neon(
    _token: archmage::NeonToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
    mask: u8,
) {
    scatter_impl::<true, true>(rows, row_len, coeffs, src, mask);
}

/// `rows[i] = coeffs[i] * src` over contiguous rows, NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if `rows.len() != coeffs.count() * row_len` or `src.len() != row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_scatter_neon(
    _token: archmage::NeonToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    scatter_impl::<false, false>(rows, row_len, coeffs, src, 0xff);
}

#[archmage::rite(neon, import_intrinsics)]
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
    let lo_mask = vdupq_n_u8(0x0f);
    let v_mask = vdupq_n_u8(mask);

    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for (lane_idx, dst_lane) in dst_lanes.iter_mut().enumerate() {
        let mut acc = if ACC {
            let d = vld1q_u8(&*dst_lane);
            if MASKED { vandq_u8(d, v_mask) } else { d }
        } else {
            vdupq_n_u8(0)
        };
        let byte_off = lane_idx * 16;
        for (term, &src) in srcs.iter().enumerate() {
            let tbl = coeffs.table(term);
            let s_lane = src[byte_off..byte_off + 16].first_chunk::<16>().unwrap();
            let x = vld1q_u8(s_lane);
            let p = vqtbl_mul(x, vld1q_u8(&tbl.lo), vld1q_u8(&tbl.hi), lo_mask);
            acc = veorq_u8(acc, p);
        }
        vst1q_u8(dst_lane, acc);
    }

    if !dst_tail.is_empty() {
        let tail_start = dst_lanes.len() * 16;
        if !ACC {
            dst_tail.fill(0);
        } else if MASKED {
            for d in dst_tail.iter_mut() {
                *d &= mask;
            }
        }
        for (term, &src) in srcs.iter().enumerate() {
            mul_add_nibble::<MASKED>(dst_tail, coeffs.table(term), &src[tail_start..], mask);
        }
    }
}

/// `dst ^= sum(coeffs[i] * srcs[i])`, NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if `coeffs.count() != srcs.len()` or any `srcs[i].len() != dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gather_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("gf8::mul_add_gather_neon", dst, coeffs.count(), srcs);
    gather_impl::<true, false>(dst, coeffs, srcs, 0xff);
}

/// Masked gather accumulate for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_add_gather_masked_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
    mask: u8,
) {
    check_gather("gf8::mul_add_gather_masked_neon", dst, coeffs.count(), srcs);
    gather_impl::<true, true>(dst, coeffs, srcs, mask);
}

/// `dst = sum(coeffs[i] * srcs[i])`, NEON `vqtbl1q_u8`.
///
/// # Panics
/// Panics if `coeffs.count() != srcs.len()` or any `srcs[i].len() != dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_gather_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("gf8::mul_into_gather_neon", dst, coeffs.count(), srcs);
    gather_impl::<false, false>(dst, coeffs, srcs, 0xff);
}

/// Masked gather overwrite for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_into_gather_masked_neon(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
    mask: u8,
) {
    check_gather(
        "gf8::mul_into_gather_masked_neon",
        dst,
        coeffs.count(),
        srcs,
    );
    gather_impl::<false, true>(dst, coeffs, srcs, mask);
}

#[archmage::rite(neon, import_intrinsics)]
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

    let lo_mask = vdupq_n_u8(0x0f);
    let v_mask = vdupq_n_u8(mask);
    let vector_len = row_len & !15;

    let mut offset = 0usize;
    while offset < vector_len {
        let mut acc = [vdupq_n_u8(0); 4];
        if !OVERWRITE {
            for (slot, row) in rows.iter().enumerate() {
                let d = vld1q_u8(row[offset..offset + 16].first_chunk::<16>().unwrap());
                acc[slot] = if MASKED { vandq_u8(d, v_mask) } else { d };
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
                let x = vld1q_u8(src[offset..offset + 16].first_chunk::<16>().unwrap());
                let idx_lo = vandq_u8(x, lo_mask);
                let idx_hi = vshrq_n_u8::<4>(x);
                for (slot, &tbl) in entry.iter().take(count).enumerate() {
                    let prod = veorq_u8(
                        vqtbl1q_u8(vld1q_u8(&tbl.lo), idx_lo),
                        vqtbl1q_u8(vld1q_u8(&tbl.hi), idx_hi),
                    );
                    acc[slot] = veorq_u8(acc[slot], prod);
                }
            }
            term_base += chunk;
        }

        for (slot, row) in rows.iter_mut().enumerate() {
            let dst_lane = row[offset..offset + 16].first_chunk_mut::<16>().unwrap();
            vst1q_u8(dst_lane, acc[slot]);
        }
        offset += 16;
    }

    if vector_len < row_len {
        for (slot, row) in rows.iter_mut().enumerate() {
            let tail = &mut row[vector_len..];
            if OVERWRITE {
                tail.fill(0);
            } else if MASKED {
                for b in tail.iter_mut() {
                    *b &= mask;
                }
            }
            for term in 0..nterms {
                let tbl = terms.coefficient(term, row_start + slot).table;
                let src_tail = &terms.source(term)[vector_len..];
                mul_add_nibble::<MASKED>(tail, tbl, src_tail, mask);
            }
        }
    }
}

#[archmage::rite(neon, import_intrinsics)]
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
        "gf8::matrix_neon: dst length {} is not a multiple of row_len {row_len}",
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
            "gf8::matrix_neon: term {t} source length {} != row_len {row_len}",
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

#[archmage::rite(neon, import_intrinsics)]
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
    check_scattered_offsets("gf8::matrix_at_neon", buf.len(), row_len, offsets);
    for t in 0..terms.len() {
        assert_eq!(
            terms.source(t).len(),
            row_len,
            "gf8::matrix_at_neon: term {t} source length {} != row_len {row_len}",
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

/// Contiguous fused matrix-multiply-accumulate `dst += sum(coeff[t, r] * src[t])`, NEON.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `row_len` or any source length differs.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_neon_with<M: Matrix<Prepared> + ?Sized>(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
) {
    matrix_contiguous_impl::<M, false, false>(dst, row_len, terms, 0xff);
}

/// Contiguous fused matrix-multiply-overwrite `dst = sum(coeff[t, r] * src[t])`, NEON.
///
/// # Panics
/// Panics if `dst.len()` is not a multiple of `row_len` or any source length differs.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_neon_with<M: Matrix<Prepared> + ?Sized>(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
) {
    matrix_contiguous_impl::<M, true, false>(dst, row_len, terms, 0xff);
}

/// Masked contiguous matrix multiply for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_matrix_masked_neon_with<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    _token: archmage::NeonToken,
    dst: &mut [u8],
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    if OVERWRITE {
        matrix_contiguous_impl::<M, true, true>(dst, row_len, terms, mask);
    } else {
        matrix_contiguous_impl::<M, false, true>(dst, row_len, terms, mask);
    }
}

/// Scattered fused matrix-multiply-accumulate, NEON.
///
/// # Panics
/// Panics on out-of-bounds/overlapping row windows or source length mismatch.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_neon_with<O: RowOffsets + ?Sized, M: Matrix<Prepared> + ?Sized>(
    _token: archmage::NeonToken,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
) {
    matrix_at_impl::<O, M, false, false>(buf, offsets, row_len, terms, 0xff);
}

/// Scattered fused matrix-multiply-overwrite, NEON.
///
/// # Panics
/// Panics on out-of-bounds/overlapping row windows or source length mismatch.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_neon_with<O: RowOffsets + ?Sized, M: Matrix<Prepared> + ?Sized>(
    _token: archmage::NeonToken,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
) {
    matrix_at_impl::<O, M, true, false>(buf, offsets, row_len, terms, 0xff);
}

/// Masked scattered matrix multiply for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_matrix_at_masked_neon_with<
    O: RowOffsets + ?Sized,
    M: Matrix<Prepared> + ?Sized,
    const OVERWRITE: bool,
>(
    _token: archmage::NeonToken,
    buf: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
    mask: u8,
) {
    if OVERWRITE {
        matrix_at_impl::<O, M, true, true>(buf, offsets, row_len, terms, mask);
    } else {
        matrix_at_impl::<O, M, false, true>(buf, offsets, row_len, terms, mask);
    }
}

/// Scalar polynomial multiply over GF(2) modulo `x^degree + red` for degrees `2..=8`.
#[inline]
pub(crate) fn poly_mul_scalar(mut a: u8, mut b: u8, degree: u32, red: u8, mask: u8) -> u8 {
    a &= mask;
    b &= mask;
    let carry_bit = 1u8 << (degree - 1);
    let mut prod = 0u8;
    let mut i = 0u32;
    while i < degree {
        if (b & 1) != 0 {
            prod ^= a;
        }
        let carry = (a & carry_bit) != 0;
        a = (a << 1) & mask;
        if carry {
            a ^= red;
        }
        b >>= 1;
        i += 1;
    }
    prod
}

#[archmage::rite(neon, import_intrinsics)]
pub(crate) fn multiply_vectors_neon(
    mut a: core::arch::aarch64::uint8x16_t,
    mut b: core::arch::aarch64::uint8x16_t,
    reduction: u8,
) -> core::arch::aarch64::uint8x16_t {
    let one = vdupq_n_u8(1);
    let v_red = vdupq_n_u8(reduction);
    let zero_s8 = vdupq_n_s8(0);
    let mut product = vdupq_n_u8(0);
    for round in 0..8 {
        let active = vtstq_u8(b, one);
        product = veorq_u8(product, vandq_u8(a, active));
        if round == 7 {
            break;
        }
        let carry = vcltq_s8(vreinterpretq_s8_u8(a), zero_s8);
        a = veorq_u8(vaddq_u8(a, a), vandq_u8(v_red, carry));
        b = vshrq_n_u8::<1>(b);
    }
    product
}

#[archmage::rite(neon, import_intrinsics)]
fn multiply_vectors_masked_neon(
    a: core::arch::aarch64::uint8x16_t,
    b: core::arch::aarch64::uint8x16_t,
    degree: u32,
    red: u8,
    mask: u8,
) -> core::arch::aarch64::uint8x16_t {
    let v_mask = vdupq_n_u8(mask);
    let one = vdupq_n_u8(1);
    let carry_bit = vdupq_n_u8(1u8 << (degree - 1));
    let v_red = vdupq_n_u8(red);
    let mut a = vandq_u8(a, v_mask);
    let mut b = vandq_u8(b, v_mask);
    let mut product = vdupq_n_u8(0);
    for round in 0..degree {
        let active = vtstq_u8(b, one);
        product = veorq_u8(product, vandq_u8(a, active));
        if round + 1 == degree {
            break;
        }
        let carry = vtstq_u8(a, carry_bit);
        a = veorq_u8(vandq_u8(vaddq_u8(a, a), v_mask), vandq_u8(v_red, carry));
        b = vshrq_n_u8::<1>(b);
    }
    product
}

/// `dst[i] = a[i] * b[i]` in degree-8 `GF(2)[x]/(x^8 + reduction)` over NEON lanes.
///
/// # Panics
/// Panics if the three slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_neon(
    _token: archmage::NeonToken,
    reduction: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "gf8::mul_elementwise_neon: dst/a length mismatch"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "gf8::mul_elementwise_neon: dst/b length mismatch"
    );
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        vst1q_u8(
            d,
            multiply_vectors_neon(vld1q_u8(x), vld1q_u8(y), reduction),
        );
    }
    for ((d, &x), &y) in dst_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *d = poly_mul_scalar(x, y, 8, reduction, 0xff);
    }
}

/// `dst[i] *= src[i]` in degree-8 `GF(2)[x]/(x^8 + reduction)` over NEON lanes.
///
/// # Panics
/// Panics if the two slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_neon(
    _token: archmage::NeonToken,
    reduction: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf8::mul_elementwise_assign_neon: dst/src length mismatch"
    );
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = vld1q_u8(&*d);
        let y = vld1q_u8(s);
        vst1q_u8(d, multiply_vectors_neon(x, y, reduction));
    }
    for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
        *d = poly_mul_scalar(*d, s, 8, reduction, 0xff);
    }
}

/// Masked polynomial elementwise `dst = a * b` for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_elementwise_masked_neon(
    _token: archmage::NeonToken,
    degree: u32,
    red: u8,
    mask: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        vst1q_u8(
            d,
            multiply_vectors_masked_neon(vld1q_u8(x), vld1q_u8(y), degree, red, mask),
        );
    }
    for ((d, &x), &y) in dst_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *d = poly_mul_scalar(x, y, degree, red, mask);
    }
}

/// Masked polynomial elementwise `dst *= src` for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn mul_elementwise_assign_masked_neon(
    _token: archmage::NeonToken,
    degree: u32,
    red: u8,
    mask: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = vld1q_u8(&*d);
        let y = vld1q_u8(s);
        vst1q_u8(d, multiply_vectors_masked_neon(x, y, degree, red, mask));
    }
    for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
        *d = poly_mul_scalar(*d, s, degree, red, mask);
    }
}

#[archmage::rite(neon, import_intrinsics)]
fn butterfly_slice_neon<const MASKED: bool>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
    mask: u8,
) {
    let (lo, hi) = table.halves();
    let v_mask = vdupq_n_u8(mask);
    if *lo == [0; 16] && *hi == [0; 16] {
        let zero = vdupq_n_u8(0);
        let (lo_lanes, lo_rest) = low.as_chunks_mut::<16>();
        let (hi_lanes, hi_rest) = high.as_chunks_mut::<16>();
        match dir {
            ButterflyDir::Dit => {
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = if MASKED {
                        vandq_u8(vld1q_u8(&*dl), v_mask)
                    } else {
                        vld1q_u8(&*dl)
                    };
                    if MASKED {
                        vst1q_u8(dl, a);
                    }
                    vst1q_u8(dh, a);
                }
                for (a, b) in lo_rest.iter_mut().zip(hi_rest) {
                    let v = if MASKED { *a & mask } else { *a };
                    *a = v;
                    *b = v;
                }
            }
            ButterflyDir::Dif => {
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let diff = veorq_u8(vld1q_u8(&*dl), vld1q_u8(&*dh));
                    let out_lo = if MASKED { vandq_u8(diff, v_mask) } else { diff };
                    vst1q_u8(dl, out_lo);
                    vst1q_u8(dh, zero);
                }
                for (a, b) in lo_rest.iter_mut().zip(hi_rest) {
                    let diff = if MASKED { (*a ^ *b) & mask } else { *a ^ *b };
                    *a = diff;
                    *b = 0;
                }
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = vld1q_u8(&*dl);
                    let b = vld1q_u8(&*dh);
                    if MASKED {
                        let a_m = vandq_u8(a, v_mask);
                        vst1q_u8(dl, a_m);
                        vst1q_u8(dh, vandq_u8(veorq_u8(a, b), v_mask));
                    } else {
                        vst1q_u8(dh, veorq_u8(a, b));
                    }
                }
                for (a, b) in lo_rest.iter_mut().zip(hi_rest) {
                    if MASKED {
                        *a &= mask;
                        *b = (*a ^ *b) & mask;
                    } else {
                        *b ^= *a;
                    }
                }
            }
        }
        return;
    }

    let lo_tbl = vld1q_u8(lo);
    let hi_tbl = vld1q_u8(hi);
    let lo_mask = vdupq_n_u8(0x0f);
    let (lo_lanes, lo_rest) = low.as_chunks_mut::<16>();
    let (hi_lanes, hi_rest) = high.as_chunks_mut::<16>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = if MASKED {
                    vandq_u8(vld1q_u8(&*dl), v_mask)
                } else {
                    vld1q_u8(&*dl)
                };
                let b = vld1q_u8(&*dh);
                let out = veorq_u8(a, vqtbl_mul(b, lo_tbl, hi_tbl, lo_mask));
                vst1q_u8(dl, out);
                vst1q_u8(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let raw = veorq_u8(vld1q_u8(&*dl), vld1q_u8(&*dh));
                let diff = if MASKED { vandq_u8(raw, v_mask) } else { raw };
                let out_hi = vqtbl_mul(diff, lo_tbl, hi_tbl, lo_mask);
                vst1q_u8(dl, diff);
                vst1q_u8(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let mut a = vld1q_u8(&*dl);
                let mut b = vld1q_u8(&*dh);
                if MASKED {
                    a = vandq_u8(a, v_mask);
                    b = vandq_u8(b, v_mask);
                }
                let out_lo = veorq_u8(a, vqtbl_mul(b, lo_tbl, hi_tbl, lo_mask));
                let out_hi = veorq_u8(out_lo, b);
                vst1q_u8(dl, out_lo);
                vst1q_u8(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = vld1q_u8(&*dl);
                let b = vld1q_u8(&*dh);
                let out_hi = if MASKED {
                    vandq_u8(veorq_u8(a, b), v_mask)
                } else {
                    veorq_u8(a, b)
                };
                let lhs = if MASKED { vandq_u8(a, v_mask) } else { a };
                let out_lo = veorq_u8(lhs, vqtbl_mul(out_hi, lo_tbl, hi_tbl, lo_mask));
                vst1q_u8(dl, out_lo);
                vst1q_u8(dh, out_hi);
            }
        }
    }
    tail_butterfly_nibble::<MASKED>(lo_rest, hi_rest, dir, table, mask);
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^8), NEON.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_neon(
    _token: archmage::NeonToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
) {
    check_butterfly_pair("gf8::butterfly_assign_neon", low.len(), high.len(), 1);
    butterfly_slice_neon::<false>(low, high, dir, table, 0xff);
}

/// Masked single-pass butterfly for degrees `2..=7`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn butterfly_assign_masked_neon(
    _token: archmage::NeonToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
    mask: u8,
) {
    check_butterfly_pair(
        "gf8::butterfly_assign_masked_neon",
        low.len(),
        high.len(),
        1,
    );
    butterfly_slice_neon::<true>(low, high, dir, table, mask);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^8), NEON.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_neon<T: NibbleTable>(
    _token: archmage::NeonToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_neon",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        1,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let tbl = twiddle(j);
        butterfly_slice_neon::<false>(lo_row, hi_row, bdir, &tbl, 0xff);
    }
}

/// Masked row-batched radix-2 butterfly for degrees `2..=7`.
#[allow(clippy::too_many_arguments, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn butterfly_rows_assign_masked_neon<T: NibbleTable>(
    _token: archmage::NeonToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
    mask: u8,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_masked_neon",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        1,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let tbl = twiddle(j);
        butterfly_slice_neon::<true>(lo_row, hi_row, bdir, &tbl, mask);
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn mul_table_scalar_byte(table: &impl NibbleTable, x: u8) -> u8 {
    mul_table_scalar(table, x)
}
