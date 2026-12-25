//! GF(2^32) tower kernels for `x86_64`, split by instruction set.
//!
//! Shuffle masks and their AVX2 load are shared with the wider tower and Fan–Paar families.

#[cfg(feature = "simd512")]
mod avx512;
mod gfni;

#[cfg(feature = "simd512")]
pub use avx512::{
    dot_product_avx512, mul_add_avx512, mul_assign_avx512, mul_elementwise_assign_avx512,
    mul_elementwise_avx512, mul_into_avx512,
};
pub use gfni::{
    dot_product_gfni, mul_add_gfni, mul_assign_gfni, mul_elementwise_assign_gfni,
    mul_elementwise_gfni, mul_into_gfni,
};

#[cfg(feature = "simd512")]
pub(in crate::kernel::x86) use avx512::gf32_mul_512;
pub(in crate::kernel::x86) use gfni::gf32_mul_256;

use crate::field::Elem;
use crate::field::binary::tower::{Rijndael16Field, Rijndael32Field};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `PSHUFB` control that exchanges adjacent bytes within every 2-byte
/// element — the GF(2^16) tower swap. The 16-byte pattern repeats because
/// `PSHUFB` indexes within each 128-bit lane independently.
pub(crate) const SWAP1: [u8; 32] = [
    1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13,
    12, 15, 14,
];

/// `PSHUFB` control that exchanges the two GF(2^16) halves of every GF(2^32)
/// element — a 2-byte-granular swap, period 4.
pub(crate) const SWAP2: [u8; 32] = [
    2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14,
    15, 12, 13,
];

/// `PSHUFB` control that reverses every 4-byte group — `SWAP1` composed
/// with `SWAP2`, the swap the second GF(2^16) lane multiply applies to its
/// already-half-swapped input.
pub(crate) const REV4: [u8; 32] = [
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15,
    14, 13, 12,
];

/// 64-byte repetition of [`SWAP1`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
pub(crate) const SWAP1_64: [u8; 64] = [
    1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13,
    12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8,
    11, 10, 13, 12, 15, 14,
];

/// 64-byte repetition of [`SWAP2`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
pub(crate) const SWAP2_64: [u8; 64] = [
    2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14,
    15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10,
    11, 8, 9, 14, 15, 12, 13,
];

/// 64-byte repetition of [`REV4`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
pub(crate) const REV4_64: [u8; 64] = [
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15,
    14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11,
    10, 9, 8, 15, 14, 13, 12,
];

/// Load a 32-byte shuffle control. The mask arrays are exactly one vector
/// wide, so the load is of a complete, in-bounds lane.
///
/// A V3 [`archmage::attune`] helper: the Fan–Paar lane builders hold exactly
/// V3, and the GFNI tower lane builders cover V3 in turn.
#[archmage::attune(v3, import_intrinsics)]
pub(crate) fn load_mask(m: &[u8; 32]) -> __m256i {
    _mm256_loadu_si256(m)
}

/// Load a 64-byte shuffle control for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
#[archmage::attune(v4x, import_intrinsics)]
pub(crate) fn load_mask_512(m: &[u8; 64]) -> __m512i {
    _mm512_loadu_si512(m)
}

/// XOR-fold a 256-bit accumulator into one 8-byte lane.
#[archmage::attune(v3, import_intrinsics)]
pub(crate) fn hxor_256_to_8(v: __m256i) -> [u8; 8] {
    let mut buf = [0u8; 32];
    _mm256_storeu_si256(&mut buf, v);
    core::array::from_fn(|i| buf[i] ^ buf[i + 8] ^ buf[i + 16] ^ buf[i + 24])
}

/// XOR-fold a 512-bit accumulator into one 8-byte lane.
#[cfg(feature = "simd512")]
#[archmage::attune(v4x, import_intrinsics)]
pub(crate) fn hxor_512_to_8(v: __m512i) -> [u8; 8] {
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    hxor_256_to_8(_mm256_xor_si256(lo, hi))
}

/// XOR-fold a 256-bit accumulator into one 4-byte lane.
#[archmage::attune(v3, import_intrinsics)]
pub(crate) fn hxor_256_to_4(v: __m256i) -> [u8; 4] {
    let b = hxor_256_to_8(v);
    [b[0] ^ b[4], b[1] ^ b[5], b[2] ^ b[6], b[3] ^ b[7]]
}

/// XOR-fold a 512-bit accumulator into one 4-byte lane.
#[cfg(feature = "simd512")]
#[archmage::attune(v4x, import_intrinsics)]
pub(crate) fn hxor_512_to_4(v: __m512i) -> [u8; 4] {
    let b = hxor_512_to_8(v);
    [b[0] ^ b[4], b[1] ^ b[5], b[2] ^ b[6], b[3] ^ b[7]]
}

/// Reconstruct one `Rijndael16` element from deferred `[ac, bd]` and `[ad, bc]`
/// byte sums.
#[inline]
fn reduce_gf16_quad(id: [u8; 2], s1: [u8; 2]) -> Elem<Rijndael16Field> {
    let [ac, bd] = id;
    let [ad, bc] = s1;
    let delta_bd = Elem::<Rijndael16Field>::from_raw(0x20)
        .mul(Elem::<Rijndael16Field>::from_raw(u16::from(bd)))
        .to_bytes()[0];
    Elem::<Rijndael16Field>::from_bytes([ac ^ delta_bd, ad ^ bc ^ bd])
}

/// Reconstruct one `Rijndael32` element from deferred `{id, s1, s2, rev4}`
/// four-byte sums.
#[inline]
pub(crate) fn reduce_gf32_quad(
    id: [u8; 4],
    s1: [u8; 4],
    s2: [u8; 4],
    rev4: [u8; 4],
) -> Elem<Rijndael32Field> {
    let p00 = reduce_gf16_quad([id[0], id[1]], [s1[0], s1[1]]);
    let p11 = reduce_gf16_quad([id[2], id[3]], [s1[2], s1[3]]);
    let p01 = reduce_gf16_quad([s2[0], s2[1]], [rev4[0], rev4[1]]);
    let p10 = reduce_gf16_quad([s2[2], s2[3]], [rev4[2], rev4[3]]);
    let delta = Elem::<Rijndael16Field>::from_raw(0x2000);
    let lo = p00.add(delta.mul(p11));
    let hi = p01.add(p10).add(p11);
    Elem::<Rijndael32Field>::from_components([lo, hi])
}
