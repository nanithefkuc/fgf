//! Mersenne31 (`u32` lanes) SSE4.2 kernels.
//!
//! Four lanes per vector, same direct `vpminud` canonicalization as the
//! AVX2 path. Serves the `V2` backend (x86-64-v2 guarantees SSE4.1
//! `pminud` and SSE4.2 `pcmpgtq`): each entry is a safe capability-token
//! function taking an `X64V2Token` and validating its own geometry.

use super::P;
use crate::field::Elem;
use crate::field::mersenne31::{self, Mersenne31};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::{prime, scalar};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Canonicalize arbitrary raw `u32` lanes below `p` in two unconditional
/// subtract-and-min steps; every lane value fits `0..=2p + 1`
/// (`u32::MAX == 2p + 1`).
#[archmage::attune(v2)]
pub(in crate::kernel::x86) fn min_chain_sse42(x: __m128i, p: __m128i) -> __m128i {
    let u = _mm_min_epu32(x, _mm_sub_epi32(x, p));
    _mm_min_epu32(u, _mm_sub_epi32(u, p))
}

/// Reduce multiplication inputs to `0..=p`, retaining redundant zero.
///
/// Lanes without their high bit set already meet the product's range.
/// Other vectors canonicalize before the product, including raw aliases.
#[archmage::attune(v2)]
#[must_use]
fn mul_input(x: __m128i, p: __m128i) -> __m128i {
    if _mm_movemask_ps(_mm_castsi128_ps(x)) == 0 {
        x
    } else {
        min_chain_sse42(x, p)
    }
}

/// `dst += src (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::add_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::add_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
            let sum = _mm_add_epi32(d, s); // <= 2p - 2
            _mm_storeu_si128(dst_lane, _mm_min_epu32(sum, _mm_sub_epi32(sum, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
        let sum = _mm_add_epi32(d, s); // <= 2p - 2
        _mm_storeu_si128(dst_lane, _mm_min_epu32(sum, _mm_sub_epi32(sum, p)));
    }
    prime::add_assign::<Mersenne31>(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::sub_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::sub_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
            let diff = _mm_sub_epi32(d, s); // wraps iff negative
            _mm_storeu_si128(dst_lane, _mm_min_epu32(diff, _mm_add_epi32(diff, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
        let diff = _mm_sub_epi32(d, s); // wraps iff negative
        _mm_storeu_si128(dst_lane, _mm_min_epu32(diff, _mm_add_epi32(diff, p)));
    }
    prime::sub_assign::<Mersenne31>(dst_tail, src_tail);
}

/// `dst += coeff * src (mod p)`, Mersenne31, SSE4.2.
///
/// A zero coefficient leaves `dst` untouched, mirroring the portable
/// reference. The source canonicalizes through `mul_input` and the
/// product stays canonical, so the destination needs only the
/// redundant range `0..=p` (retaining redundant zero): `prod + dst <=`
/// `2p - 1`, and the single trailing subtract-and-min canonicalizes
/// every raw lane bit pattern. Every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_add_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_add_sse42", dst.len(), 4);
    // Reduce the raw word once; the zero check runs on the value, matching
    // the portable reference.
    let folded = (coeff & crate::field::mersenne31::MODULUS) + (coeff >> 31);
    let c = if folded >= crate::field::mersenne31::MODULUS {
        folded - crate::field::mersenne31::MODULUS
    } else {
        folded
    };
    if c == 0 {
        return;
    }
    let p = _mm_set1_epi32(P);
    let cred = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let prod = mulmod(cred, mul_input(_mm_loadu_si128(src_lane), p), p);
            let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
            let sum = _mm_add_epi32(d, prod); // <= 2p - 1
            let u = _mm_min_epu32(sum, _mm_sub_epi32(sum, p));
            _mm_storeu_si128(dst_lane, u);
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let prod = mulmod(cred, mul_input(_mm_loadu_si128(src_lane), p), p);
        let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
        let sum = _mm_add_epi32(d, prod);
        let u = _mm_min_epu32(sum, _mm_sub_epi32(sum, p));
        _mm_storeu_si128(dst_lane, u);
    }
    prime::mul_add::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(coeff), src_tail);
}

/// `dst *= coeff (mod p)`, Mersenne31, SSE4.2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u32) {
    check_elem_multiple("mersenne31::mul_assign_sse42", dst.len(), 4);
    // Reduce the raw word once; the unit check runs on the value, matching
    // the portable reference.
    let folded = (coeff & crate::field::mersenne31::MODULUS) + (coeff >> 31);
    let c = if folded >= crate::field::mersenne31::MODULUS {
        folded - crate::field::mersenne31::MODULUS
    } else {
        folded
    };
    if c == 1 {
        return;
    }
    let p = _mm_set1_epi32(P);
    let cred = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        for dst_lane in dst_lanes {
            let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(cred, d, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(cred, d, p));
    }
    prime::mul_assign::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(coeff));
}

/// `dst = coeff * src (mod p)`, Mersenne31, SSE4.2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_into_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_into_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    // The coefficient is loop-invariant: canonicalize the raw broadcast once.
    let cred = mul_input(_mm_set1_epi32(coeff as i32), p);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = mul_input(_mm_loadu_si128(src_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(cred, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(cred, s, p));
    }
    // Scalar tail.
    for (d, s) in dst_tail.chunks_exact_mut(4).zip(src_tail.chunks_exact(4)) {
        let v = Elem::<Mersenne31>::from_raw(coeff)
            * Elem::<Mersenne31>::from_raw(u32::from_le_bytes(s.try_into().unwrap()));
        d.copy_from_slice(&v.to_raw().to_le_bytes());
    }
}

/// `dst[i] = a[i] * b[i] (mod p)`, Mersenne31, SSE4.2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "mersenne31::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_tiles, a_rest) = a.as_chunks::<64>();
    let (b_tiles, b_rest) = b.as_chunks::<64>();
    for (dst_tile, (a_tile, b_tile)) in dst_tiles.iter_mut().zip(a_tiles.iter().zip(b_tiles)) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (a_lanes, _) = a_tile.as_chunks::<16>();
        let (b_lanes, _) = b_tile.as_chunks::<16>();
        for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let va = mul_input(_mm_loadu_si128(a_lane), p);
            let vb = mul_input(_mm_loadu_si128(b_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(va, vb, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a_rest.as_chunks::<16>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<16>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = mul_input(_mm_loadu_si128(a_lane), p);
        let vb = mul_input(_mm_loadu_si128(b_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(va, vb, p));
    }
    prime::mul_elementwise::<Mersenne31>(dst_tail, a_tail, b_tail);
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let vd = mul_input(_mm_loadu_si128(&*dst_lane), p);
            let vs = mul_input(_mm_loadu_si128(src_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(vd, vs, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = mul_input(_mm_loadu_si128(&*dst_lane), p);
        let vs = mul_input(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(vd, vs, p));
    }
    scalar::mul_elementwise_assign::<Mersenne31>(dst_tail, src_tail);
}

/// `(a + b) mod p` for canonical `0..p` inputs over four lanes.
#[inline]
#[archmage::attune(v2)]
pub(super) fn addmod_sse42(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let sum = _mm_add_epi32(a, b);
    _mm_min_epu32(sum, _mm_sub_epi32(sum, p))
}

/// Horizontal sum modulo `p` over four canonical `u32` lanes.
#[inline]
#[archmage::attune(v2)]
pub(super) fn hsum_128_mod(acc: __m128i, p: __m128i) -> u32 {
    let s = addmod_sse42(acc, _mm_shuffle_epi32::<0b01_00_11_10>(acc), p);
    let s = addmod_sse42(s, _mm_shuffle_epi32::<0b10_11_00_01>(s), p);
    _mm_cvtsi128_si32(s).cast_unsigned()
}

/// Inner product `sum(a[i] * b[i]) (mod p)`, Mersenne31, SSE4.2.
///
/// Every input lane bit pattern is legal; output is canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding, clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_sse42(_token: archmage::X64V2Token, a: &[u8], b: &[u8]) -> u32 {
    check_equal("mersenne31::dot_product_sse42", "a", a.len(), "b", b.len());
    check_elem_multiple("mersenne31::dot_product_sse42", a.len(), 4);
    let p = _mm_set1_epi32(P);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (a_pairs, a_rest) = a.as_chunks::<32>();
    let (b_pairs, b_rest) = b.as_chunks::<32>();
    for (a_pair, b_pair) in a_pairs.iter().zip(b_pairs) {
        let (a_lanes, _) = a_pair.as_chunks::<16>();
        let (b_lanes, _) = b_pair.as_chunks::<16>();
        let va0 = mul_input(_mm_loadu_si128(&a_lanes[0]), p);
        let vb0 = mul_input(_mm_loadu_si128(&b_lanes[0]), p);
        acc0 = addmod_sse42(acc0, mulmod(va0, vb0, p), p);
        let va1 = mul_input(_mm_loadu_si128(&a_lanes[1]), p);
        let vb1 = mul_input(_mm_loadu_si128(&b_lanes[1]), p);
        acc1 = addmod_sse42(acc1, mulmod(va1, vb1, p), p);
    }
    let mut acc = addmod_sse42(acc0, acc1, p);
    let (a_lanes, a_tail) = a_rest.as_chunks::<16>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<16>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let va = mul_input(_mm_loadu_si128(a_lane), p);
        let vb = mul_input(_mm_loadu_si128(b_lane), p);
        acc = addmod_sse42(acc, mulmod(va, vb, p), p);
    }
    let vec_sum = hsum_128_mod(acc, p);
    let tail_sum = scalar::dot_product::<Mersenne31>(a_tail, b_tail).to_raw();
    let total = u64::from(vec_sum) + u64::from(tail_sum);
    let p64 = u64::from(mersenne31::MODULUS);
    (if total >= p64 { total - p64 } else { total }) as u32
}

/// `dst[i] += value (mod p)`, Mersenne31, SSE4.2. The raw `value` word is
/// canonicalized once on entry. The destination lanes canonicalize on
/// load; the canonical sum reduces with one subtract-and-min, and every
/// stored lane is canonical.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::add_assign_scalar_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    // The broadcast value is loop-invariant: canonicalize the raw word once.
    let svec = _mm_set1_epi32(Elem::<Mersenne31>::from_raw(value).to_raw().cast_signed());
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        for dst_lane in dst_lanes {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            let sum = _mm_add_epi32(d, svec); // <= 2p - 2
            _mm_storeu_si128(dst_lane, _mm_min_epu32(sum, _mm_sub_epi32(sum, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let sum = _mm_add_epi32(d, svec); // <= 2p - 2
        _mm_storeu_si128(dst_lane, _mm_min_epu32(sum, _mm_sub_epi32(sum, p)));
    }
    prime::add_assign_scalar::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(value));
}

/// `dst[i] -= value (mod p)`, Mersenne31, SSE4.2. The raw `value` word is
/// canonicalized once on entry. The destination lanes canonicalize on
/// load; the canonical difference is canonical after one unsigned min with
/// its `+p` fixup.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::sub_assign_scalar_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let svec = _mm_set1_epi32(Elem::<Mersenne31>::from_raw(value).to_raw().cast_signed());
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        for dst_lane in dst_lanes {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            let diff = _mm_sub_epi32(d, svec); // wraps iff negative
            _mm_storeu_si128(dst_lane, _mm_min_epu32(diff, _mm_add_epi32(diff, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let diff = _mm_sub_epi32(d, svec); // wraps iff negative
        _mm_storeu_si128(dst_lane, _mm_min_epu32(diff, _mm_add_epi32(diff, p)));
    }
    prime::sub_assign_scalar::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(value));
}

/// `a * b (mod p)` over four 31-bit lanes (canonical operands in,
/// canonical out).
/// Doubled-odd-limb form; the odd-lane gather of `b` is a port-5 shuffle.
///
/// `_mm_blend_epi16::<0b1100_1100>` selects both 16-bit halves of each odd
/// 32-bit lane. That is the SSE4.1 spelling of the same lane selection as a
/// 32-bit blend, without the standard library's stricter AVX2 gate.
#[archmage::attune(v2)]
fn mulmod(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let a_odd = _mm_srli_epi64::<31>(a);
    let b_odd = _mm_shuffle_epi32::<0b11_11_01_01>(b);
    let prod_odd_dbl = _mm_mul_epu32(a_odd, b_odd);
    let prod_evn = _mm_mul_epu32(a, b);
    let prod_odd_lo = _mm_slli_epi64::<31>(prod_odd_dbl);
    let prod_evn_hi = _mm_srli_epi64::<31>(prod_evn);
    let lo_dirty = _mm_blend_epi16::<0b1100_1100>(prod_evn, prod_odd_lo);
    let hi = _mm_blend_epi16::<0b1100_1100>(prod_evn_hi, prod_odd_dbl);
    let lo = _mm_and_si128(lo_dirty, p);
    let t = _mm_add_epi32(lo, hi);
    _mm_min_epu32(t, _mm_sub_epi32(t, p))
}

/// Whether every raw `u32` lane is zero modulo `p`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_zero_sse42(_token: archmage::X64V2Token, row: &[u8]) -> bool {
    check_elem_multiple("mersenne31::is_zero_sse42", row.len(), 4);
    let p = _mm_set1_epi32(P);
    let (lanes, rest) = row.as_chunks::<16>();
    for lane in lanes {
        let value = min_chain_sse42(_mm_loadu_si128(lane), p);
        if _mm_testz_si128(value, value) == 0 {
            return false;
        }
    }
    crate::kernel::fallback::is_zero::<Mersenne31>(rest)
}

/// Whether corresponding raw lanes are equal modulo `p`, SSE4.2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_equal_sse42(_token: archmage::X64V2Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "mersenne31::is_equal_sse42",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("mersenne31::is_equal_sse42", left.len(), 4);
    let p = _mm_set1_epi32(P);
    let (left_lanes, left_rest) = left.as_chunks::<16>();
    let (right_lanes, right_rest) = right.as_chunks::<16>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = min_chain_sse42(_mm_loadu_si128(left_lane), p);
        let b = min_chain_sse42(_mm_loadu_si128(right_lane), p);
        if _mm_movemask_epi8(_mm_cmpeq_epi32(a, b)) != 0xFFFF {
            return false;
        }
    }
    crate::kernel::fallback::is_equal::<Mersenne31>(left_rest, right_rest)
}

/// Canonicalize raw `u32` lanes in place, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn canonicalize_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8]) {
    check_elem_multiple("mersenne31::canonicalize_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (lanes, rest) = dst.as_chunks_mut::<16>();
    for lane in lanes {
        let value = min_chain_sse42(_mm_loadu_si128(&*lane), p);
        _mm_storeu_si128(lane, value);
    }
    crate::kernel::fallback::canonicalize_assign::<Mersenne31>(rest);
}
