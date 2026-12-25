//! GF(2^64) tower kernels for `x86_64`, split by instruction set.
//!
//! The half-swap mask is shared with the Fan–Paar family.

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

use super::gf32::reduce_gf32_quad;
use crate::field::Elem;
use crate::field::binary::tower::{Rijndael32Field, Rijndael64Field};

/// `PSHUFB` control that exchanges the two GF(2^32) halves of every
/// GF(2^64) element — a 4-byte-granular swap, period 8.
pub(crate) const SWAP4: [u8; 32] = [
    4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15,
    8, 9, 10, 11,
];

/// `SWAP1` composed with `SWAP4`.
const SWAP1_4: [u8; 32] = [
    5, 4, 7, 6, 1, 0, 3, 2, 13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2, 13, 12, 15, 14,
    9, 8, 11, 10,
];

/// `SWAP2` composed with `SWAP4`.
const SWAP2_4: [u8; 32] = [
    6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13,
    10, 11, 8, 9,
];

/// `REV4` composed with `SWAP4` — a full reversal of every 8-byte element.
const REV8: [u8; 32] = [
    7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12,
    11, 10, 9, 8,
];

/// 64-byte repetition of [`SWAP4`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
const SWAP4_64: [u8; 64] = [
    4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15,
    8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12,
    13, 14, 15, 8, 9, 10, 11,
];

/// 64-byte repetition of [`SWAP1_4`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
const SWAP1_4_64: [u8; 64] = [
    5, 4, 7, 6, 1, 0, 3, 2, 13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2, 13, 12, 15, 14,
    9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2, 13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2, 13,
    12, 15, 14, 9, 8, 11, 10,
];

/// 64-byte repetition of [`SWAP2_4`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
const SWAP2_4_64: [u8; 64] = [
    6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13,
    10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14,
    15, 12, 13, 10, 11, 8, 9,
];

/// 64-byte repetition of [`REV8`] for 512-bit `VPSHUFB`.
#[cfg(feature = "simd512")]
const REV8_64: [u8; 64] = [
    7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12,
    11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15,
    14, 13, 12, 11, 10, 9, 8,
];

#[inline]
fn split4(v: [u8; 8]) -> ([u8; 4], [u8; 4]) {
    ([v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]])
}

/// Reconstruct one `Rijndael64` element from the eight deferred 8-byte sums.
#[inline]
#[allow(clippy::too_many_arguments)]
fn reduce_gf64_oct(
    id: [u8; 8],
    s1: [u8; 8],
    s2: [u8; 8],
    rev4: [u8; 8],
    s4: [u8; 8],
    s1_4: [u8; 8],
    s2_4: [u8; 8],
    rev8: [u8; 8],
) -> Elem<Rijndael64Field> {
    let (id_lo, id_hi) = split4(id);
    let (s1_lo, s1_hi) = split4(s1);
    let (s2_lo, s2_hi) = split4(s2);
    let (rev4_lo, rev4_hi) = split4(rev4);
    let (s4_lo, s4_hi) = split4(s4);
    let (s1_4_lo, s1_4_hi) = split4(s1_4);
    let (s2_4_lo, s2_4_hi) = split4(s2_4);
    let (rev8_lo, rev8_hi) = split4(rev8);
    let q00 = reduce_gf32_quad(id_lo, s1_lo, s2_lo, rev4_lo);
    let q11 = reduce_gf32_quad(id_hi, s1_hi, s2_hi, rev4_hi);
    let q01 = reduce_gf32_quad(s4_lo, s1_4_lo, s2_4_lo, rev8_lo);
    let q10 = reduce_gf32_quad(s4_hi, s1_4_hi, s2_4_hi, rev8_hi);
    let delta = Elem::<Rijndael32Field>::from_raw(0x2000_0000);
    let lo = q00.add(delta.mul(q11));
    let hi = q01.add(q10).add(q11);
    Elem::<Rijndael64Field>::from_components([lo, hi])
}
