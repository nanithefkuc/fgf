//! AVX-512 GF(2^8) reciprocal and elementwise division kernels over 64-byte lanes.
//!
//! Complete 64-byte lanes execute `VGF2P8AFFINEINVQB` (and `GF2P8MULB` for
//! division); remainders below 64 bytes descend through the matching 32-byte
//! GFNI entry in [`super::super::gfni`], which handles 32-byte, 16-byte, and
//! direct-table scalar tails.

use super::super::gfni::{
    div_elementwise_assign_gfni, div_elementwise_into_gfni, inv_assign_gfni, inv_into_gfni,
};
use crate::kernel::tables::{IDENTITY_MAP, Isomorphism};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Multiplicative inverse over a 512-bit lane, mapping zero to zero.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn inv_vec_avx512<const NATIVE: bool>(x: __m512i, forward: __m512i, inverse: __m512i) -> __m512i {
    if NATIVE {
        _mm512_gf2p8affineinv_epi64_epi8::<0>(x, inverse)
    } else {
        let px = _mm512_gf2p8affine_epi64_epi8::<0>(x, forward);
        _mm512_gf2p8affineinv_epi64_epi8::<0>(px, inverse)
    }
}

/// `a / b` over a 512-bit lane, mapping zero divisors to zero.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn div_vec_avx512<const NATIVE: bool>(
    a: __m512i,
    b: __m512i,
    forward: __m512i,
    inverse: __m512i,
    identity: __m512i,
) -> __m512i {
    if NATIVE {
        _mm512_gf2p8mul_epi8(a, _mm512_gf2p8affineinv_epi64_epi8::<0>(b, identity))
    } else {
        let pa = _mm512_gf2p8affine_epi64_epi8::<0>(a, forward);
        let pb = _mm512_gf2p8affine_epi64_epi8::<0>(b, forward);
        let prod = _mm512_gf2p8mul_epi8(pa, _mm512_gf2p8affineinv_epi64_epi8::<0>(pb, identity));
        _mm512_gf2p8affine_epi64_epi8::<0>(prod, inverse)
    }
}

/// `dst[i] = 1 / src[i]` (`1 / 0 == 0`) over 64-byte AVX-512 lanes, descending
/// through [`inv_into_gfni`] for the remainder.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_into_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    forward: u64,
    inverse: u64,
    inv_table: &[u8; 256],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "inv_into_avx512: dst and src differ in length"
    );
    let inv_map = if NATIVE { IDENTITY_MAP } else { inverse };
    let fwd = _mm512_set1_epi64(forward.cast_signed());
    let inv = _mm512_set1_epi64(inv_map.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_rest) = src.as_chunks::<64>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(slane);
        _mm512_storeu_si512(dlane, inv_vec_avx512::<NATIVE>(x, fwd, inv));
    }
    inv_into_gfni::<NATIVE>(
        token.v3_gfni_crypto(),
        dst_rest,
        src_rest,
        forward,
        inverse,
        inv_table,
    );
}

/// `dst[i] = 1 / dst[i]` (`1 / 0 == 0`) in place over 64-byte AVX-512 lanes,
/// descending through [`inv_assign_gfni`] for the remainder.
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_assign_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    forward: u64,
    inverse: u64,
    inv_table: &[u8; 256],
) {
    let inv_map = if NATIVE { IDENTITY_MAP } else { inverse };
    let fwd = _mm512_set1_epi64(forward.cast_signed());
    let inv = _mm512_set1_epi64(inv_map.cast_signed());
    let (lanes, rest) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let x = _mm512_loadu_si512(&*lane);
        _mm512_storeu_si512(lane, inv_vec_avx512::<NATIVE>(x, fwd, inv));
    }
    inv_assign_gfni::<NATIVE>(token.v3_gfni_crypto(), rest, forward, inverse, inv_table);
}

/// `dst[i] = a[i] / b[i]` (`x / 0 == 0`) over 64-byte AVX-512 lanes,
/// descending through [`div_elementwise_into_gfni`] for the remainder.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_into_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    iso: Isomorphism,
    reduction: u8,
    inv_table: &[u8; 256],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "div_elementwise_into_avx512: dst and a differ in length"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "div_elementwise_into_avx512: dst and b differ in length"
    );
    let fwd = _mm512_set1_epi64(iso.forward.cast_signed());
    let inv = _mm512_set1_epi64(iso.inverse.cast_signed());
    let id = _mm512_set1_epi64(IDENTITY_MAP.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm512_loadu_si512(alane);
        let vb = _mm512_loadu_si512(blane);
        _mm512_storeu_si512(dlane, div_vec_avx512::<NATIVE>(va, vb, fwd, inv, id));
    }
    div_elementwise_into_gfni::<NATIVE>(
        token.v3_gfni_crypto(),
        dst_rest,
        a_rest,
        b_rest,
        iso,
        reduction,
        inv_table,
    );
}

/// `dst[i] /= src[i]` (`x / 0 == 0`) in place over 64-byte AVX-512 lanes,
/// descending through [`div_elementwise_assign_gfni`] for the remainder.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_assign_avx512<const NATIVE: bool>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    iso: Isomorphism,
    reduction: u8,
    inv_table: &[u8; 256],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "div_elementwise_assign_avx512: dst and src differ in length"
    );
    let fwd = _mm512_set1_epi64(iso.forward.cast_signed());
    let inv = _mm512_set1_epi64(iso.inverse.cast_signed());
    let id = _mm512_set1_epi64(IDENTITY_MAP.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_rest) = src.as_chunks::<64>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let va = _mm512_loadu_si512(&*dlane);
        let vb = _mm512_loadu_si512(slane);
        _mm512_storeu_si512(dlane, div_vec_avx512::<NATIVE>(va, vb, fwd, inv, id));
    }
    div_elementwise_assign_gfni::<NATIVE>(
        token.v3_gfni_crypto(),
        dst_rest,
        src_rest,
        iso,
        reduction,
        inv_table,
    );
}
