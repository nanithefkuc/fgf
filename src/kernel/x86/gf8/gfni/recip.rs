//! GFNI GF(2^8) reciprocal and elementwise division kernels over 32-byte lanes.
//!
//! `VGF2P8AFFINEINVQB` computes `A * inv_AES(x) ^ imm8` per byte lane, with
//! `inv_AES(0) == 0` guaranteed by hardware. In the AES polynomial basis
//! (`NATIVE == true`), inversion is one instruction per vector with the
//! identity matrix, and division is `GF2P8MULB(a, inv_AES(b))`. For any other
//! polynomial basis (`NATIVE == false`), the forward isomorphism maps into
//! `0x11B` and `VGF2P8AFFINEINVQB` fuses `inv_AES` with the inverse
//! isomorphism back out. Sub-XMM remainders use the direct 256-byte inverse
//! table (and shift/reduce multiplication for division).

use crate::kernel::tables::{IDENTITY_MAP, Isomorphism};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Multiplicative inverse over a 256-bit lane, mapping zero to zero.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn inv_vec_gfni<const NATIVE: bool>(x: __m256i, forward: __m256i, inverse: __m256i) -> __m256i {
    if NATIVE {
        _mm256_gf2p8affineinv_epi64_epi8::<0>(x, inverse)
    } else {
        let px = _mm256_gf2p8affine_epi64_epi8::<0>(x, forward);
        _mm256_gf2p8affineinv_epi64_epi8::<0>(px, inverse)
    }
}

/// Multiplicative inverse over a 128-bit lane, mapping zero to zero.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn inv_vec_gfni_half<const NATIVE: bool>(
    x: __m128i,
    forward: __m128i,
    inverse: __m128i,
) -> __m128i {
    if NATIVE {
        _mm_gf2p8affineinv_epi64_epi8::<0>(x, inverse)
    } else {
        let px = _mm_gf2p8affine_epi64_epi8::<0>(x, forward);
        _mm_gf2p8affineinv_epi64_epi8::<0>(px, inverse)
    }
}

/// `a / b` over a 256-bit lane, mapping zero divisors to zero.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn div_vec_gfni<const NATIVE: bool>(
    a: __m256i,
    b: __m256i,
    forward: __m256i,
    inverse: __m256i,
    identity: __m256i,
) -> __m256i {
    if NATIVE {
        _mm256_gf2p8mul_epi8(a, _mm256_gf2p8affineinv_epi64_epi8::<0>(b, identity))
    } else {
        let pa = _mm256_gf2p8affine_epi64_epi8::<0>(a, forward);
        let pb = _mm256_gf2p8affine_epi64_epi8::<0>(b, forward);
        let prod = _mm256_gf2p8mul_epi8(pa, _mm256_gf2p8affineinv_epi64_epi8::<0>(pb, identity));
        _mm256_gf2p8affine_epi64_epi8::<0>(prod, inverse)
    }
}

/// `a / b` over a 128-bit lane, mapping zero divisors to zero.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn div_vec_gfni_half<const NATIVE: bool>(
    a: __m128i,
    b: __m128i,
    forward: __m128i,
    inverse: __m128i,
    identity: __m128i,
) -> __m128i {
    if NATIVE {
        _mm_gf2p8mul_epi8(a, _mm_gf2p8affineinv_epi64_epi8::<0>(b, identity))
    } else {
        let pa = _mm_gf2p8affine_epi64_epi8::<0>(a, forward);
        let pb = _mm_gf2p8affine_epi64_epi8::<0>(b, forward);
        let prod = _mm_gf2p8mul_epi8(pa, _mm_gf2p8affineinv_epi64_epi8::<0>(pb, identity));
        _mm_gf2p8affine_epi64_epi8::<0>(prod, inverse)
    }
}

/// `dst[i] = 1 / src[i]` (`1 / 0 == 0`) over 32- and 16-byte GFNI lanes with
/// a direct `inv_table` scalar tail.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_into_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    src: &[u8],
    forward: u64,
    inverse: u64,
    inv_table: &[u8; 256],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "inv_into_gfni: dst and src differ in length"
    );
    let inv_map = if NATIVE { IDENTITY_MAP } else { inverse };
    let fwd256 = _mm256_set1_epi64x(forward.cast_signed());
    let inv256 = _mm256_set1_epi64x(inv_map.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(slane);
        _mm256_storeu_si256(dlane, inv_vec_gfni::<NATIVE>(x, fwd256, inv256));
    }
    let fwd128 = _mm256_castsi256_si128(fwd256);
    let inv128 = _mm256_castsi256_si128(inv256);
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src16, src_tail) = src_rest.as_chunks::<16>();
    for (d16, s16) in dst16.iter_mut().zip(src16) {
        let x = _mm_loadu_si128(s16);
        _mm_storeu_si128(d16, inv_vec_gfni_half::<NATIVE>(x, fwd128, inv128));
    }
    for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
        *d = inv_table[s as usize];
    }
}

/// `dst[i] = 1 / dst[i]` (`1 / 0 == 0`) in place over 32- and 16-byte GFNI
/// lanes with a direct `inv_table` scalar tail.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    forward: u64,
    inverse: u64,
    inv_table: &[u8; 256],
) {
    let inv_map = if NATIVE { IDENTITY_MAP } else { inverse };
    let fwd256 = _mm256_set1_epi64x(forward.cast_signed());
    let inv256 = _mm256_set1_epi64x(inv_map.cast_signed());
    let (lanes, rest) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let x = _mm256_loadu_si256(&*lane);
        _mm256_storeu_si256(lane, inv_vec_gfni::<NATIVE>(x, fwd256, inv256));
    }
    let fwd128 = _mm256_castsi256_si128(fwd256);
    let inv128 = _mm256_castsi256_si128(inv256);
    let (sixteens, tail) = rest.as_chunks_mut::<16>();
    for d16 in sixteens {
        let x = _mm_loadu_si128(&*d16);
        _mm_storeu_si128(d16, inv_vec_gfni_half::<NATIVE>(x, fwd128, inv128));
    }
    for d in tail {
        *d = inv_table[*d as usize];
    }
}

/// `dst[i] = a[i] / b[i]` (`x / 0 == 0`) over 32- and 16-byte GFNI lanes with
/// a direct-table scalar tail.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_into_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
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
        "div_elementwise_into_gfni: dst and a differ in length"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "div_elementwise_into_gfni: dst and b differ in length"
    );
    let fwd256 = _mm256_set1_epi64x(iso.forward.cast_signed());
    let inv256 = _mm256_set1_epi64x(iso.inverse.cast_signed());
    let id256 = _mm256_set1_epi64x(IDENTITY_MAP.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm256_loadu_si256(alane);
        let vb = _mm256_loadu_si256(blane);
        _mm256_storeu_si256(dlane, div_vec_gfni::<NATIVE>(va, vb, fwd256, inv256, id256));
    }
    let fwd128 = _mm256_castsi256_si128(fwd256);
    let inv128 = _mm256_castsi256_si128(inv256);
    let id128 = _mm256_castsi256_si128(id256);
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for ((d16, a16s), b16s) in dst16.iter_mut().zip(a16).zip(b16) {
        let va = _mm_loadu_si128(a16s);
        let vb = _mm_loadu_si128(b16s);
        _mm_storeu_si128(
            d16,
            div_vec_gfni_half::<NATIVE>(va, vb, fwd128, inv128, id128),
        );
    }
    for ((d, &x), &y) in dst_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *d = super::super::ssse3::gf_mul_ref(x, inv_table[y as usize], reduction);
    }
}

/// `dst[i] /= src[i]` (`x / 0 == 0`) in place over 32- and 16-byte GFNI lanes
/// with a direct-table scalar tail.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    src: &[u8],
    iso: Isomorphism,
    reduction: u8,
    inv_table: &[u8; 256],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "div_elementwise_assign_gfni: dst and src differ in length"
    );
    let fwd256 = _mm256_set1_epi64x(iso.forward.cast_signed());
    let inv256 = _mm256_set1_epi64x(iso.inverse.cast_signed());
    let id256 = _mm256_set1_epi64x(IDENTITY_MAP.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let va = _mm256_loadu_si256(&*dlane);
        let vb = _mm256_loadu_si256(slane);
        _mm256_storeu_si256(dlane, div_vec_gfni::<NATIVE>(va, vb, fwd256, inv256, id256));
    }
    let fwd128 = _mm256_castsi256_si128(fwd256);
    let inv128 = _mm256_castsi256_si128(inv256);
    let id128 = _mm256_castsi256_si128(id256);
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src16, src_tail) = src_rest.as_chunks::<16>();
    for (d16, s16) in dst16.iter_mut().zip(src16) {
        let va = _mm_loadu_si128(&*d16);
        let vb = _mm_loadu_si128(s16);
        _mm_storeu_si128(
            d16,
            div_vec_gfni_half::<NATIVE>(va, vb, fwd128, inv128, id128),
        );
    }
    for (d, &y) in dst_tail.iter_mut().zip(src_tail) {
        *d = super::super::ssse3::gf_mul_ref(*d, inv_table[y as usize], reduction);
    }
}
