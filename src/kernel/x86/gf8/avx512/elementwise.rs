//! GF(2^8) lane-wise products over 64-byte lanes: `dst[i] = a[i] * b[i]`.
//!
//! Both operands vary per lane. In the AES encoding the product is one
//! vector-by-vector `GF2P8MULB`; every other representation conjugates that
//! multiply by the isomorphism onto `0x11B`: two affine maps in, one native
//! multiply, one affine map out. The isomorphism qwords and the reduction
//! byte arrive as explicit arguments, and `NATIVE` selects the native versus
//! conjugated bodies.
//!
//! Every entry is a safe [`archmage`] capability-token function over
//! reference-based intrinsics. Complete 64-byte lanes run here; the remainder
//! descends through the matching 32-byte entry in [`super::super::gfni`],
//! which carries its own 16-byte and scalar tail. The kernels dispatch on the
//! `V4x` tier under the `simd512` feature.

use super::super::gfni::{
    dot_product_gfni, inverse_byte, mul_elementwise_assign_gfni, mul_elementwise_gfni,
};
use super::super::ssse3::hxor_128_to_u8;
use crate::kernel::tables::Isomorphism;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `dst[i] = a[i] * b[i]` over 64-byte lanes.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    iso: Isomorphism,
    reduction: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "mul_elementwise_avx512: dst and a differ in length"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "mul_elementwise_avx512: dst and b differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm512_loadu_si512(alane);
        let y = _mm512_loadu_si512(blane);
        _mm512_storeu_si512(dlane, multiply_vectors::<NATIVE>(x, y, iso));
    }
    mul_elementwise_gfni::<NATIVE>(
        token.v3_gfni_crypto(),
        iso,
        reduction,
        dst_rest,
        a_rest,
        b_rest,
    );
}

/// `dst[i] = dst[i] * src[i]` over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    iso: Isomorphism,
    reduction: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_elementwise_assign_avx512: dst and src differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_rest) = src.as_chunks::<64>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(&*dlane);
        let y = _mm512_loadu_si512(slane);
        _mm512_storeu_si512(dlane, multiply_vectors::<NATIVE>(x, y, iso));
    }
    mul_elementwise_assign_gfni::<NATIVE>(
        token.v3_gfni_crypto(),
        iso,
        reduction,
        dst_rest,
        src_rest,
    );
}

/// `x * y` over a 512-bit lane: the native multiply when `NATIVE`, else
/// `φ⁻¹(GF2P8MULB(φx, φy))` with the maps elided in the native case.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn multiply_vectors<const NATIVE: bool>(x: __m512i, y: __m512i, iso: Isomorphism) -> __m512i {
    if NATIVE {
        return _mm512_gf2p8mul_epi8(x, y);
    }
    let forward = _mm512_set1_epi64(iso.forward.cast_signed());
    let inverse = _mm512_set1_epi64(iso.inverse.cast_signed());
    let px = _mm512_gf2p8affine_epi64_epi8::<0>(x, forward);
    let py = _mm512_gf2p8affine_epi64_epi8::<0>(y, forward);
    _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_gf2p8mul_epi8(px, py), inverse)
}

/// `sum(a[i] * b[i])` in `GF(2^8)` over 64-byte lanes using AVX-512 GFNI.
///
/// Accumulates products directly in AES space across 64-byte lanes and applies
/// the inverse isomorphism once at horizontal reduction when `!NATIVE`.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    iso: Isomorphism,
    reduction: u8,
    a: &[u8],
    b: &[u8],
) -> u8 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_product_avx512: a and b differ in length"
    );
    if a.len() < 64 {
        return dot_product_gfni::<NATIVE>(token.v3_gfni_crypto(), iso, reduction, a, b);
    }
    let forward = _mm512_set1_epi64(iso.forward.cast_signed());
    let mut acc = _mm512_setzero_si512();
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for (alane, blane) in a_lanes.iter().zip(b_lanes) {
        let mut x = _mm512_loadu_si512(alane);
        let mut y = _mm512_loadu_si512(blane);
        if !NATIVE {
            x = _mm512_gf2p8affine_epi64_epi8::<0>(x, forward);
            y = _mm512_gf2p8affine_epi64_epi8::<0>(y, forward);
        }
        acc = _mm512_xor_si512(acc, _mm512_gf2p8mul_epi8(x, y));
    }
    let acc256 = _mm256_xor_si256(
        _mm512_castsi512_si256(acc),
        _mm512_extracti64x4_epi64::<1>(acc),
    );
    let acc128 = _mm_xor_si128(
        _mm256_castsi256_si128(acc256),
        _mm256_extracti128_si256::<1>(acc256),
    );
    let aes_byte = hxor_128_to_u8(acc128);
    let mut sum = if NATIVE {
        aes_byte
    } else {
        inverse_byte(aes_byte, iso.inverse)
    };
    if !a_rest.is_empty() {
        sum ^= dot_product_gfni::<NATIVE>(token.v3_gfni_crypto(), iso, reduction, a_rest, b_rest);
    }
    sum
}
