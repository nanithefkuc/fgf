//! Lane-wise products of two buffers: `dst[i] = a[i] * b[i]`.
//!
//! No coefficient and no table: both operands vary per lane. In the AES
//! encoding the product is one vector-by-vector `GF2P8MULB`; every other
//! representation conjugates that multiply by the isomorphism onto `0x11B`,
//! `a · b = φ⁻¹(GF2P8MULB(φa, φb))` — two affine maps in, one native
//! multiply, one affine map out. The isomorphism qwords and the reduction
//! byte arrive as explicit arguments; nothing here derives a field fact from
//! a polynomial.
//!
//! The buffer entries are safe [`archmage`] capability-token functions over
//! reference-based intrinsics.

use super::super::ssse3::{mul_elementwise_assign_ssse3, mul_elementwise_ssse3};
use crate::kernel::tables::Isomorphism;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `x * y` over a 256-bit lane: the native multiply when `NATIVE`, else the
/// isomorphism-conjugated one.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(in crate::kernel::x86::gf8) fn multiply_vectors_gfni<const NATIVE: bool>(
    x: __m256i,
    y: __m256i,
    iso: Isomorphism,
) -> __m256i {
    if NATIVE {
        return _mm256_gf2p8mul_epi8(x, y);
    }
    let forward = _mm256_set1_epi64x(iso.forward.cast_signed());
    let inverse = _mm256_set1_epi64x(iso.inverse.cast_signed());
    let px = _mm256_gf2p8affine_epi64_epi8::<0>(x, forward);
    let py = _mm256_gf2p8affine_epi64_epi8::<0>(y, forward);
    _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_gf2p8mul_epi8(px, py), inverse)
}

/// `x * y` over a 128-bit lane.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn multiply_vectors_gfni_half<const NATIVE: bool>(
    x: __m128i,
    y: __m128i,
    iso: Isomorphism,
) -> __m128i {
    if NATIVE {
        return _mm_gf2p8mul_epi8(x, y);
    }
    let forward = _mm_set1_epi64x(iso.forward.cast_signed());
    let inverse = _mm_set1_epi64x(iso.inverse.cast_signed());
    let px = _mm_gf2p8affine_epi64_epi8::<0>(x, forward);
    let py = _mm_gf2p8affine_epi64_epi8::<0>(y, forward);
    _mm_gf2p8affine_epi64_epi8::<0>(_mm_gf2p8mul_epi8(px, py), inverse)
}

/// `dst[i] = a[i] * b[i]`.
///
/// `NATIVE` selects the AES-encoding bodies; otherwise the lanes conjugate
/// by `iso` and the remainder threads `reduction` through the shift/reduce
/// seam.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    iso: Isomorphism,
    reduction: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "mul_elementwise_gfni: dst and a differ in length"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "mul_elementwise_gfni: dst and b differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm256_loadu_si256(alane);
        let y = _mm256_loadu_si256(blane);
        _mm256_storeu_si256(dlane, multiply_vectors_gfni::<NATIVE>(x, y, iso));
    }
    if NATIVE {
        let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
        let (a16, a_tail) = a_rest.as_chunks::<16>();
        let (b16, b_tail) = b_rest.as_chunks::<16>();
        for ((d16, a16s), b16s) in dst16.iter_mut().zip(a16).zip(b16) {
            let x = _mm_loadu_si128(a16s);
            let y = _mm_loadu_si128(b16s);
            _mm_storeu_si128(d16, multiply_vectors_gfni_half::<NATIVE>(x, y, iso));
        }
        for ((d, &x), &y) in dst_tail.iter_mut().zip(a_tail).zip(b_tail) {
            // `NATIVE` means the encoding is the AES polynomial basis, so the
            // caller's reduction byte is 0x1b by construction.
            *d = super::super::ssse3::gf_mul_ref(x, y, reduction);
        }
    } else {
        // GFNI implies AVX2 and SSSE3; the remainder keeps the shift/reduce
        // seam at 128-bit lanes and scalar.
        mul_elementwise_ssse3(_token.v3().v2(), reduction, dst_rest, a_rest, b_rest);
    }
}

/// Apply the inverse AES isomorphism to one accumulated byte in GFNI context.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(in crate::kernel::x86::gf8) fn inverse_byte(aes_byte: u8, inverse: u64) -> u8 {
    let v = _mm_cvtsi32_si128(i32::from(aes_byte));
    let inv = _mm_set1_epi64x(inverse.cast_signed());
    _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(v, inv)).to_le_bytes()[0]
}

/// `sum(a[i] * b[i])` in `GF(2^8)` using GFNI, accumulating products in AES
/// space and applying at most one deferred inverse isomorphism at the end.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    iso: Isomorphism,
    _reduction: u8,
    a: &[u8],
    b: &[u8],
) -> u8 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_product_gfni: a and b differ in length"
    );
    let forward256 = _mm256_set1_epi64x(iso.forward.cast_signed());
    let mut acc256 = _mm256_setzero_si256();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for (alane, blane) in a_lanes.iter().zip(b_lanes) {
        let mut x = _mm256_loadu_si256(alane);
        let mut y = _mm256_loadu_si256(blane);
        if !NATIVE {
            x = _mm256_gf2p8affine_epi64_epi8::<0>(x, forward256);
            y = _mm256_gf2p8affine_epi64_epi8::<0>(y, forward256);
        }
        acc256 = _mm256_xor_si256(acc256, _mm256_gf2p8mul_epi8(x, y));
    }
    let mut acc128 = _mm_xor_si128(
        _mm256_castsi256_si128(acc256),
        _mm256_extracti128_si256::<1>(acc256),
    );
    let forward128 = _mm_set1_epi64x(iso.forward.cast_signed());
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for (alane, blane) in a16.iter().zip(b16) {
        let mut x = _mm_loadu_si128(alane);
        let mut y = _mm_loadu_si128(blane);
        if !NATIVE {
            x = _mm_gf2p8affine_epi64_epi8::<0>(x, forward128);
            y = _mm_gf2p8affine_epi64_epi8::<0>(y, forward128);
        }
        acc128 = _mm_xor_si128(acc128, _mm_gf2p8mul_epi8(x, y));
    }
    if !a_tail.is_empty() {
        let len = a_tail.len();
        let mut x_buf = [0u8; 16];
        let mut y_buf = [0u8; 16];
        x_buf[..len].copy_from_slice(a_tail);
        y_buf[..len].copy_from_slice(b_tail);
        let mut x = _mm_loadu_si128(&x_buf);
        let mut y = _mm_loadu_si128(&y_buf);
        if !NATIVE {
            x = _mm_gf2p8affine_epi64_epi8::<0>(x, forward128);
            y = _mm_gf2p8affine_epi64_epi8::<0>(y, forward128);
        }
        acc128 = _mm_xor_si128(acc128, _mm_gf2p8mul_epi8(x, y));
    }
    let aes_byte = super::super::ssse3::hxor_128_to_u8(acc128);
    if NATIVE {
        aes_byte
    } else {
        inverse_byte(aes_byte, iso.inverse)
    }
}

/// `dst[i] = dst[i] * src[i]`.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    iso: Isomorphism,
    reduction: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_elementwise_assign_gfni: dst and src differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(&*dlane);
        let y = _mm256_loadu_si256(slane);
        _mm256_storeu_si256(dlane, multiply_vectors_gfni::<NATIVE>(x, y, iso));
    }
    if NATIVE {
        let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
        let (src16, src_tail) = src_rest.as_chunks::<16>();
        for (d16, s16) in dst16.iter_mut().zip(src16) {
            let x = _mm_loadu_si128(&*d16);
            let y = _mm_loadu_si128(s16);
            _mm_storeu_si128(d16, multiply_vectors_gfni_half::<NATIVE>(x, y, iso));
        }
        for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
            *d = super::super::ssse3::gf_mul_ref(*d, s, reduction);
        }
    } else {
        // As in `mul_elementwise_gfni`: the shift/reduce seam finishes the
        // 128-bit lanes and the scalar tail.
        mul_elementwise_assign_ssse3(_token.v3().v2(), reduction, dst_rest, src_rest);
    }
}

/// Fused register-resident lane-Horner evaluation over `GF(2^8)` using GFNI.
///
/// For non-AES polynomials (`!NATIVE`), points are conjugated into `0x11B` once
/// per lane, every Horner step runs in native `GF2P8MULB`, and the final
/// accumulator is conjugated back once.
///
/// # Panics
/// Panics unless `dst` and `points` have equal lengths.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn horner_lanes_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    iso: Isomorphism,
    dst: &mut [u8],
    points: &[u8],
    coeffs: &[u8],
) {
    assert_eq!(
        dst.len(),
        points.len(),
        "horner_lanes_gfni: dst and points differ in length"
    );
    if dst.is_empty() {
        return;
    }
    if coeffs.is_empty() {
        dst.fill(0);
        return;
    }
    let fwd = _mm256_set1_epi64x(iso.forward.cast_signed());
    let inv = _mm256_set1_epi64x(iso.inverse.cast_signed());
    let (&lead, lower) = coeffs.split_last().expect("nonempty coeffs");
    let lead_vec = {
        let v = _mm256_set1_epi8(lead.cast_signed());
        if NATIVE {
            v
        } else {
            _mm256_gf2p8affine_epi64_epi8::<0>(v, fwd)
        }
    };

    // Process 2 × 32-byte lanes (64 points) per pass to share coefficient
    // broadcasts and hide `GF2P8MULB` latency.
    let (dst64, dst_rem) = dst.as_chunks_mut::<64>();
    let (pts64, pts_rem) = points.as_chunks::<64>();
    for (d64, p64) in dst64.iter_mut().zip(pts64) {
        let (p0, p1) = p64.split_at(32);
        let p0: &[u8; 32] = p0.try_into().expect("32-byte half");
        let p1: &[u8; 32] = p1.try_into().expect("32-byte half");
        let mut py0 = _mm256_loadu_si256(p0);
        let mut py1 = _mm256_loadu_si256(p1);
        if !NATIVE {
            py0 = _mm256_gf2p8affine_epi64_epi8::<0>(py0, fwd);
            py1 = _mm256_gf2p8affine_epi64_epi8::<0>(py1, fwd);
        }
        let mut acc0 = lead_vec;
        let mut acc1 = lead_vec;
        for &c in lower.iter().rev() {
            let mut pc = _mm256_set1_epi8(c.cast_signed());
            if !NATIVE {
                pc = _mm256_gf2p8affine_epi64_epi8::<0>(pc, fwd);
            }
            acc0 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(acc0, py0), pc);
            acc1 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(acc1, py1), pc);
        }
        if !NATIVE {
            acc0 = _mm256_gf2p8affine_epi64_epi8::<0>(acc0, inv);
            acc1 = _mm256_gf2p8affine_epi64_epi8::<0>(acc1, inv);
        }
        let (d0, d1) = d64.split_at_mut(32);
        let d0: &mut [u8; 32] = d0.try_into().expect("32-byte half");
        let d1: &mut [u8; 32] = d1.try_into().expect("32-byte half");
        _mm256_storeu_si256(d0, acc0);
        _mm256_storeu_si256(d1, acc1);
    }

    let (dst32, dst_tail) = dst_rem.as_chunks_mut::<32>();
    let (pts32, pts_tail) = pts_rem.as_chunks::<32>();
    for (d32, p32) in dst32.iter_mut().zip(pts32) {
        let mut py = _mm256_loadu_si256(p32);
        if !NATIVE {
            py = _mm256_gf2p8affine_epi64_epi8::<0>(py, fwd);
        }
        let mut acc = lead_vec;
        for &c in lower.iter().rev() {
            let mut pc = _mm256_set1_epi8(c.cast_signed());
            if !NATIVE {
                pc = _mm256_gf2p8affine_epi64_epi8::<0>(pc, fwd);
            }
            acc = _mm256_xor_si256(_mm256_gf2p8mul_epi8(acc, py), pc);
        }
        if !NATIVE {
            acc = _mm256_gf2p8affine_epi64_epi8::<0>(acc, inv);
        }
        _mm256_storeu_si256(d32, acc);
    }

    if !dst_tail.is_empty() {
        let len = dst_tail.len();
        let mut p_buf = [0u8; 32];
        let mut d_buf = [0u8; 32];
        p_buf[..len].copy_from_slice(pts_tail);
        let mut py = _mm256_loadu_si256(&p_buf);
        if !NATIVE {
            py = _mm256_gf2p8affine_epi64_epi8::<0>(py, fwd);
        }
        let mut acc = lead_vec;
        for &c in lower.iter().rev() {
            let mut pc = _mm256_set1_epi8(c.cast_signed());
            if !NATIVE {
                pc = _mm256_gf2p8affine_epi64_epi8::<0>(pc, fwd);
            }
            acc = _mm256_xor_si256(_mm256_gf2p8mul_epi8(acc, py), pc);
        }
        if !NATIVE {
            acc = _mm256_gf2p8affine_epi64_epi8::<0>(acc, inv);
        }
        _mm256_storeu_si256(&mut d_buf, acc);
        dst_tail.copy_from_slice(&d_buf[..len]);
    }
}
