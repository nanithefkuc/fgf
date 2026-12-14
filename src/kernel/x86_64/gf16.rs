//! GF(2^16) tower kernels for `x86_64`.
//!
//! Interleaved bytes `[a, b]` represent `a + b*u` over the base GF(2^8) field;
//! multiplying by `c0 + c1*u` yields:
//!
//! ```text
//! even lane = c0 * a       ^ (DELTA * c1) * b
//! odd  lane = (c0 + c1) * b ^ c1 * a
//! ```
//!
//! Submodules split on instruction set: `ssse3`, `avx2`, `gfni`, and `avx512`
//! under `simd512`.

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod gfni;
mod ssse3;

use crate::binary::Rijndael16;
use crate::field::Elem;
use crate::field::dispatch::ButterflyDir;
use crate::kernel::tables::{NibbleFactors, TowerCoeff, TowerTables};

pub use avx2::{
    butterfly_assign_avx2, butterfly_rows_assign_avx2, mul_add_avx2, mul_add_matrix_at_avx2_with,
    mul_add_matrix_avx2_with, mul_add_scatter_avx2, mul_assign_avx2, mul_elementwise_assign_avx2,
    mul_elementwise_avx2, mul_into_avx2, mul_into_matrix_at_avx2_with, mul_into_matrix_avx2_with,
};
#[cfg(feature = "simd512")]
#[allow(unused_imports)]
pub use avx512::{
    butterfly_assign_avx512, butterfly_rows_assign_avx512, mul_add_avx512,
    mul_add_matrix_at_avx512_with, mul_add_matrix_avx512, mul_add_matrix_avx512_with,
    mul_add_matrix_rows_avx512_with, mul_assign_avx512, mul_elementwise_assign_avx512,
    mul_elementwise_avx512, mul_into_avx512, mul_into_matrix_at_avx512_with,
    mul_into_matrix_avx512_with, mul_into_matrix_rows_avx512_with,
};
#[allow(unused_imports)]
pub use gfni::{
    butterfly_assign_gfni, butterfly_rows_assign_gfni, horner_lanes_gfni, mul_add_gather_gfni,
    mul_add_gfni, mul_add_matrix_at_gfni_with, mul_add_matrix_gfni, mul_add_matrix_gfni_with,
    mul_add_matrix_rows_gfni_with, mul_add_scatter_gfni, mul_assign_gfni,
    mul_elementwise_assign_gfni, mul_elementwise_gfni, mul_into_gfni, mul_into_matrix_at_gfni_with,
    mul_into_matrix_gfni_with, mul_into_matrix_rows_gfni_with,
};
#[allow(unused_imports)]
pub use ssse3::{
    butterfly_assign_ssse3, butterfly_rows_assign_ssse3, mul_add_gather_ssse3,
    mul_add_matrix_at_ssse3_with, mul_add_matrix_ssse3, mul_add_matrix_ssse3_with,
    mul_add_scatter_ssse3, mul_add_ssse3, mul_assign_ssse3, mul_elementwise_assign_ssse3,
    mul_elementwise_ssse3, mul_into_matrix_at_ssse3_with, mul_into_matrix_ssse3_with,
    mul_into_ssse3,
};

pub(in crate::kernel::x86_64) use avx2::{
    NibbleAvx2, butterfly_slice_avx2, nibble_avx2, scale_avx2,
};
pub(in crate::kernel::x86_64) use ssse3::{butterfly_slice_ssse3, nibble_ssse3, scale_ssse3};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Random access to prepared GF(2^16) coefficients for scatter and gather entries.
pub trait Coeffs {
    /// Number of coefficients in this sequence.
    fn count(&self) -> usize;

    /// Returns the compact GFNI byte-multiplier word pair for coefficient `index`.
    fn compact(&self, index: usize) -> TowerCoeff;

    /// Returns the split-nibble lookup tables for coefficient `index`.
    fn resolved(&self, index: usize) -> TowerTables;
}

impl Coeffs for [u16] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        TowerCoeff::from_raw(self[index])
    }

    #[inline]
    fn resolved(&self, index: usize) -> TowerTables {
        TowerTables::from_raw(self[index])
    }
}

impl<const N: usize> Coeffs for [u16; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        TowerCoeff::from_raw(self[index])
    }

    #[inline]
    fn resolved(&self, index: usize) -> TowerTables {
        TowerTables::from_raw(self[index])
    }
}

impl Coeffs for [Elem<Rijndael16>] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        TowerCoeff::from_raw(self[index].to_raw())
    }

    #[inline]
    fn resolved(&self, index: usize) -> TowerTables {
        TowerTables::from_raw(self[index].to_raw())
    }
}

impl Coeffs for [TowerCoeff] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        self[index]
    }

    #[inline]
    fn resolved(&self, index: usize) -> TowerTables {
        TowerTables::from_raw(self[index].coeff)
    }
}

impl Coeffs for [TowerTables] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        TowerCoeff::from_raw(self[index].coeff)
    }

    #[inline]
    fn resolved(&self, index: usize) -> TowerTables {
        self[index]
    }
}

#[cfg(feature = "alloc")]
impl<T> Coeffs for alloc::vec::Vec<T>
where
    [T]: Coeffs,
{
    #[inline]
    fn count(&self) -> usize {
        self.as_slice().count()
    }

    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        self.as_slice().compact(index)
    }

    #[inline]
    fn resolved(&self, index: usize) -> TowerTables {
        self.as_slice().resolved(index)
    }
}

/// Rejects byte lengths that end inside a GF(2^16) element.
#[inline]
fn check_elements(name: &str, bytes: usize) {
    assert!(
        bytes.is_multiple_of(2),
        "{name}: buffer of {bytes} bytes ends with a partial GF(2^16) element",
    );
}

/// Validates slice-based matrix geometry before delegating to `_with`.
#[allow(dead_code)]
#[inline]
fn check_terms<E>(name: &str, row_len: usize, nrows: usize, terms: &[(&[E], &[u8])]) {
    for (term, &(coeffs, src)) in terms.iter().enumerate() {
        assert_eq!(
            coeffs.len(),
            nrows,
            "{name}: term {term} provides {} coefficients for {nrows} rows",
            coeffs.len()
        );
        assert_eq!(
            src.len(),
            row_len,
            "{name}: term {term} source is {} bytes for {row_len}-byte rows",
            src.len()
        );
    }
}

/// `PSHUFB` control that exchanges the two bytes of every element.
const SWAP_ADJACENT: [u8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];

/// The same control repeated for AVX2's two 128-bit lanes.
const SWAP_ADJACENT_AVX2: [u8; 32] = {
    let mut wide = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        wide[i] = SWAP_ADJACENT[i & 15];
        i += 1;
    }
    wide
};

/// Two broadcast words of a coefficient, as halfwords `set1_epi16` takes.
#[inline]
fn broadcast_words(coeff: TowerCoeff) -> (i16, i16) {
    (
        i16::from_ne_bytes(coeff.same.to_ne_bytes()),
        i16::from_ne_bytes(coeff.cross.to_ne_bytes()),
    )
}

#[archmage::rite(v3, import_intrinsics)]
fn swap_mask_avx2() -> __m256i {
    _mm256_loadu_si256(&SWAP_ADJACENT_AVX2)
}

#[archmage::rite(v2, import_intrinsics)]
fn swap_mask_ssse3() -> __m128i {
    _mm_loadu_si128(&SWAP_ADJACENT)
}

/// Prepared coefficient sets the blocked gather and matrix shapes hold at once.
const TERM_TILE: usize = 8;

/// Returns `true` when all four nibble factor tables are identically zero.
#[inline]
pub(super) fn nibble_factors_zero(tables: &impl NibbleFactors) -> bool {
    *tables.lo(0) == [0; 16]
        && *tables.lo(1) == [0; 16]
        && *tables.lo(2) == [0; 16]
        && *tables.lo(3) == [0; 16]
}

/// Multiplies one 2-byte GF(2^16) tower element `[a, b]` using split-nibble factor tables.
#[inline]
fn mul_u16_nibble(s: [u8; 2], tables: &impl NibbleFactors) -> [u8; 2] {
    let (f0_lo, f0_hi) = (tables.lo(0), tables.hi(0));
    let (f1_lo, f1_hi) = (tables.lo(1), tables.hi(1));
    let (f2_lo, f2_hi) = (tables.lo(2), tables.hi(2));
    let (f3_lo, f3_hi) = (tables.lo(3), tables.hi(3));
    let (a_lo, a_hi) = ((s[0] & 0x0f) as usize, (s[0] >> 4) as usize);
    let (b_lo, b_hi) = ((s[1] & 0x0f) as usize, (s[1] >> 4) as usize);
    [
        f0_lo[a_lo] ^ f0_hi[a_hi] ^ f2_lo[b_lo] ^ f2_hi[b_hi],
        f1_lo[b_lo] ^ f1_hi[b_hi] ^ f3_lo[a_lo] ^ f3_hi[a_hi],
    ]
}

/// `dst ^= coeff * src` over interleaved 2-byte elements via nibble factor lookup.
#[inline]
pub(super) fn mul_add_scalar(dst: &mut [u8], tables: &impl NibbleFactors, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    if nibble_factors_zero(tables) {
        return;
    }
    for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        let [p0, p1] = mul_u16_nibble([s[0], s[1]], tables);
        d[0] ^= p0;
        d[1] ^= p1;
    }
}

/// `dst = coeff * dst` over interleaved 2-byte elements via nibble factor lookup.
#[inline]
pub(super) fn mul_assign_scalar(dst: &mut [u8], tables: &impl NibbleFactors) {
    if nibble_factors_zero(tables) {
        dst.fill(0);
        return;
    }
    for d in dst.chunks_exact_mut(2) {
        let [p0, p1] = mul_u16_nibble([d[0], d[1]], tables);
        d[0] = p0;
        d[1] = p1;
    }
}

/// `dst = coeff * src` over interleaved 2-byte elements via nibble factor lookup.
#[inline]
pub(super) fn mul_into_scalar(dst: &mut [u8], tables: &impl NibbleFactors, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    if nibble_factors_zero(tables) {
        dst.fill(0);
        return;
    }
    for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        let [p0, p1] = mul_u16_nibble([s[0], s[1]], tables);
        d[0] = p0;
        d[1] = p1;
    }
}

/// Single-pass scalar butterfly tail over interleaved 2-byte elements via nibble factor lookup.
#[inline]
pub(super) fn tail_butterfly_scalar(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &impl NibbleFactors,
) {
    debug_assert_eq!(low.len(), high.len());
    match dir {
        ButterflyDir::Dit => {
            for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
                let [p0, p1] = mul_u16_nibble([h[0], h[1]], tables);
                let out = [l[0] ^ p0, l[1] ^ p1];
                l[0] = out[0];
                l[1] = out[1];
                h[0] = out[0];
                h[1] = out[1];
            }
        }
        ButterflyDir::Dif => {
            for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
                let diff = [l[0] ^ h[0], l[1] ^ h[1]];
                let [p0, p1] = mul_u16_nibble(diff, tables);
                l[0] = diff[0];
                l[1] = diff[1];
                h[0] = p0;
                h[1] = p1;
            }
        }
        ButterflyDir::AdditiveForward => {
            for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
                let [p0, p1] = mul_u16_nibble([h[0], h[1]], tables);
                let out_lo = [l[0] ^ p0, l[1] ^ p1];
                let out_hi = [h[0] ^ out_lo[0], h[1] ^ out_lo[1]];
                l[0] = out_lo[0];
                l[1] = out_lo[1];
                h[0] = out_hi[0];
                h[1] = out_hi[1];
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
                let out_hi = [l[0] ^ h[0], l[1] ^ h[1]];
                let [p0, p1] = mul_u16_nibble(out_hi, tables);
                l[0] ^= p0;
                l[1] ^= p1;
                h[0] = out_hi[0];
                h[1] = out_hi[1];
            }
        }
    }
}
