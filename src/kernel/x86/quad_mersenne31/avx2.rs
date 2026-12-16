//! `QuadMersenne31` (`(re, im)` Mersenne31 limb pairs) AVX2 kernels.
//!
//! Four complex elements per 256-bit vector: eight 32-bit lanes holding
//! `[re0, im0, re1, im1, re2, im2, re3, im3]`, little-endian, so the even
//! 32-bit lanes are the real limbs and the odd lanes the imaginary limbs.
//! The limb arithmetic — the direct canonicalizing min chain — is the
//! Mersenne31 discipline shared with
//! [`crate::kernel::x86::mersenne31`]; this module adds the complex layer
//! on top of it.
//!
//! A complex product defers its reduction to 64-bit accumulators. The
//! coefficient multiply prepares separate `cr`, `ci`, and `nci` (the
//! `p - ci` negate) broadcasts and accumulates `re*cr + im*nci` and
//! `im*cr + re*ci` per element over the element's duplicated imaginary
//! limb. The elementwise product, where both factors vary, duplicates the
//! imaginary limbs of both factors, negates one copy of `b`'s imaginary
//! limbs with `p`, and accumulates `ar*br + ai*(p-bi)` and
//! `ar*bi + ai*br` the same way. Both forms reduce through [`reduce_pair`],
//! which splits each 64-bit accumulator against `2^31 ≡ 1 (mod p)` and
//! canonicalizes with the min chain, so every stored limb is below the
//! modulus. The tests validate every lane construction against an
//! independent `u128 % p` limb model.
//!
//! Packed buffers accept arbitrary limb bit patterns, as specified by
//! [`crate::ops`]. Multiplication keeps limbs in the redundant range
//! `0..=p` internally; all arithmetic stores canonical limbs, except the
//! documented byte-preserving coefficient shortcuts. Coefficients enter
//! through canonical [`Elem`] storage.
//!
//! Reaching these entries directly is an `internals` surface, like the
//! other direct x86 kernels: each is a safe capability-token function
//! taking an `X64V3Token`, validating its own geometry, and handing
//! whole-element tails to the portable [`crate::kernel::prime`] path. The
//! zero and one coefficient shortcuts mirror the scalar control exactly,
//! byte for byte.

use super::TwiddleKind;
use crate::field::Elem;
use crate::field::quad_mersenne31::QuadMersenne31;
use crate::field::{FieldBuffer, mersenne31};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::x86::mersenne31::{P, min_chain_avx2};
use crate::kernel::{prime, scalar};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Duplicate each element's imaginary limb into both lanes of its pair.
#[archmage::attune(v3)]
#[must_use]
fn dup_im(x: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)))
}

/// Reduce complex-multiply inputs to `0..=p`, retaining redundant zero.
/// Lanes without their high bit set are already below `2^31`, i.e. `0..=p`.
/// That range keeps `cmul`'s and `cmul_vec`'s deferred 64-bit accumulators at
/// most `2p^2`, which `reduce_pair` still folds to canonical limbs, and it
/// keeps `cmul_vec`'s `XOR p` negation exact (`p` is all low 31 bits set, so
/// the XOR flips only those bits). Vectors with any high bit set
/// canonicalize before the product, including raw aliases.
#[archmage::attune(v3)]
#[must_use]
fn mul_input(x: __m256i, p: __m256i) -> __m256i {
    if _mm256_movemask_ps(_mm256_castsi256_ps(x)) == 0 {
        x
    } else {
        min_chain_avx2(x, p)
    }
}

/// `a + b (mod p)` over eight lanes (`0..=p` in, canonical out).
#[archmage::attune(v3)]
#[must_use]
fn addmod(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    min_chain_avx2(_mm256_add_epi32(a, b), p) // sum <= 2p
}

/// Multiply four complex elements by prepared coefficient broadcasts, each
/// input lane in `0..=p + 1`: `cr`, `ci`, and `nci` broadcast to all
/// lanes. The real lanes accumulate `cr*re + nci*im = cr*re - ci*im` and
/// the imaginary lanes `cr*im + ci*re`, both deferred at 64 bits for
/// [`reduce_pair`].
///
/// With limb inputs in `0..=p + 1` and broadcasts in `0..=p - 1`, each
/// accumulator stays at most `2(p+1)(p-1) = 2p^2 - 2`, inside
/// [`reduce_pair`]'s proven range; `nci` broadcasts zero when `ci` is
/// zero, so the negated imaginary product vanishes exactly.
#[archmage::attune(v3)]
#[must_use]
fn cmul(x: __m256i, cr: __m256i, ci: __m256i, nci: __m256i, p: __m256i) -> __m256i {
    let xi = dup_im(x);
    let re = _mm256_add_epi64(_mm256_mul_epu32(x, cr), _mm256_mul_epu32(xi, nci));
    let im = _mm256_add_epi64(_mm256_mul_epu32(xi, cr), _mm256_mul_epu32(x, ci));
    reduce_pair(re, im, p)
}

/// Complex multiply of two vectors with each input lane `0..=p`,
/// `(ar*br - ai*bi, ar*bi + ai*br)` per element, negating the duplicated
/// imaginary limbs of `b` with `p` and reducing the deferred 64-bit
/// accumulators.
#[archmage::attune(v3)]
#[must_use]
fn cmul_vec(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let ai = dup_im(a);
    let bi = dup_im(b);
    let neg_bi = _mm256_xor_si256(bi, p);
    let re = _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_mul_epu32(ai, neg_bi));
    let im = _mm256_add_epi64(_mm256_mul_epu32(a, bi), _mm256_mul_epu32(ai, b));
    reduce_pair(re, im, p)
}

/// Reduce deferred 64-bit product accumulators into packed canonical limb
/// pairs: the even dwords carry the real part and the odd dwords the
/// imaginary part, each split against `2^31 ≡ 1 (mod p)` and canonicalized
/// with the min chain.
#[archmage::attune(v3)]
#[must_use]
fn reduce_pair(re: __m256i, im: __m256i, p: __m256i) -> __m256i {
    let hi =
        _mm256_blend_epi32::<0b1010_1010>(_mm256_srli_epi64::<31>(re), _mm256_slli_epi64::<1>(im));
    let hi = _mm256_min_epu32(hi, _mm256_sub_epi32(hi, p));
    let lo = _mm256_and_si256(
        _mm256_blend_epi32::<0b1010_1010>(re, _mm256_slli_epi64::<32>(im)),
        p,
    );
    let t = _mm256_add_epi32(lo, hi);
    _mm256_min_epu32(t, _mm256_sub_epi32(t, p))
}

/// The coefficient broadcasts every coefficient multiply entry builds:
/// `cr` and `ci` as-is, plus `nci` holding `p - ci` for the negated
/// imaginary product — zero when `ci` is zero, so the negated product
/// vanishes exactly and the accumulators stay inside [`cmul`]'s proven
/// range. Both limbs enter canonical.
#[archmage::attune(v3)]
#[allow(clippy::cast_possible_wrap)]
pub(super) fn coeff_vectors(cr: u32, ci: u32) -> (__m256i, __m256i, __m256i) {
    let nci = if ci == 0 { 0 } else { mersenne31::MODULUS - ci };
    (
        _mm256_set1_epi32(cr as i32),
        _mm256_set1_epi32(ci as i32),
        _mm256_set1_epi32(nci as i32),
    )
}

/// One butterfly row pair over one 32-byte element group, AVX2, from the
/// raw low and high vectors and prepared coefficient broadcasts. Returns
/// the canonical `low + tw · high` and `low - tw · high` element vectors.
///
/// The low element canonicalizes through the full min chain; the high
/// element canonicalizes with a single subtract-and-min, which leaves its
/// limbs in `0..=p + 1` — inside [`cmul`]'s proven accumulator range with
/// coefficient broadcasts at most `p - 1`. The deferred complex product
/// and the single-step add and the borrow-aware subtract complete both
/// outputs. Every raw element bit pattern is legal, and both returned
/// vectors are canonical.
#[archmage::attune(v3)]
#[must_use]
pub(super) fn butterfly_lanes_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    cr_v: __m256i,
    ci_v: __m256i,
    nci: __m256i,
    p: __m256i,
) -> (__m256i, __m256i) {
    let u = min_chain_avx2(u_raw, p);
    // A single subtract-and-min keeps the product's input limbs in
    // `0..=p + 1`; the twiddle broadcasts stay at most `p - 1`, so the
    // deferred accumulators stay inside `reduce_pair`'s proven range.
    let v = _mm256_min_epu32(v_raw, _mm256_sub_epi32(v_raw, p));
    let w = cmul(v, cr_v, ci_v, nci, p);
    // Canonical limbs sum to at most `2p - 2` per lane, so one
    // subtract-and-min completes the reduction.
    let sum = _mm256_add_epi32(u, w);
    let low = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
    // The unsigned min of the wrapping difference and its `+p` fixup is
    // already canonical for canonical limbs.
    let diff = _mm256_sub_epi32(u, w);
    let high = _mm256_min_epu32(diff, _mm256_add_epi32(diff, p));
    (low, high)
}

/// One butterfly row pair over one 32-byte element group for the unit
/// twiddle: the high element needs no product, only its canonical form.
/// Returns canonical `(u + v, u - v)` over four elements.
///
/// Both raw elements canonicalize through the full min chain — the
/// subtract must see limbs below `p` — and the single-step add and
/// subtract complete both outputs.
#[archmage::attune(v3)]
#[must_use]
pub(super) fn butterfly_lanes_unit_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    p: __m256i,
) -> (__m256i, __m256i) {
    let u = min_chain_avx2(u_raw, p);
    let v = min_chain_avx2(v_raw, p);
    let sum = _mm256_add_epi32(u, v);
    let low = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
    let diff = _mm256_sub_epi32(u, v);
    let high = _mm256_min_epu32(diff, _mm256_add_epi32(diff, p));
    (low, high)
}

/// One butterfly row pair over one 32-byte element group for the `±i`
/// twiddle: the product swaps each element's limbs and negates one of
/// them. Returns canonical `(u + tw · v, u - tw · v)` over four elements.
///
/// `i · (a, b) = (−b, a) = (p − b, a)` and `−i · (a, b) = (b, p − a)`: a
/// limbwise swap, one `p − x` subtract, and one blend. Both raw elements
/// canonicalize through the full min chain first, so the swapped limb is
/// below `p` and the negated limb reaches at most `p`, the redundant zero
/// at `b == 0`. The single-step add and subtract stay exact there: the
/// wrapped `u − p` regains `u` when its `+p` fixup crosses `2^32`, so the
/// product limb needs no extra reduction.
#[archmage::attune(v3)]
#[must_use]
pub(super) fn butterfly_lanes_imag_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    negate: bool,
    p: __m256i,
) -> (__m256i, __m256i) {
    let u = min_chain_avx2(u_raw, p);
    let v = min_chain_avx2(v_raw, p);
    // Swap each element's (re, im) pair, negate every limb, and blend back
    // the un-negated second limb: `+i` keeps `(p − b, a)` and `−i` keeps
    // `(b, p − a)`.
    let swapped = _mm256_shuffle_epi32::<0b1011_0001>(v);
    let negated = _mm256_sub_epi32(p, swapped);
    let w = if negate {
        _mm256_blend_epi32::<0b0101_0101>(negated, swapped)
    } else {
        _mm256_blend_epi32::<0b1010_1010>(negated, swapped)
    };
    let sum = _mm256_add_epi32(u, w);
    let low = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
    let diff = _mm256_sub_epi32(u, w);
    let high = _mm256_min_epu32(diff, _mm256_add_epi32(diff, p));
    (low, high)
}

/// `dst += src` in GF((2^31 - 1)^2), AVX2.
///
/// Every input limb bit pattern is legal: limbs canonicalize on load,
/// and every stored limb is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::add_assign_avx2", dst.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // Canonical limbs sum to at most `2p - 2` per lane, so one final
        // subtract-and-min completes the reduction.
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        let sum = _mm256_add_epi32(d, s); // <= 2p - 2
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
    }
    prime::add_assign::<QuadMersenne31>(dst_tail, src_tail);
}

/// `dst -= src` in GF((2^31 - 1)^2), AVX2.
///
/// Every input limb bit pattern is legal: limbs canonicalize on load,
/// and every stored limb is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_assign_avx2", dst.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // The unsigned min of the wrapping difference and its `+p` fixup is
        // already canonical for canonical limbs.
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        let diff = _mm256_sub_epi32(d, s); // wraps iff negative
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
    }
    prime::sub_assign::<QuadMersenne31>(dst_tail, src_tail);
}

/// `dst += coeff * src` in GF((2^31 - 1)^2), AVX2.
///
/// Every input limb bit pattern is legal: limbs canonicalize on load,
/// and every stored limb is canonical. A zero coefficient leaves
/// `dst` untouched and the coefficient `1 + 0i` adds `src` elementwise,
/// mirroring the scalar control.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeff: Elem<QuadMersenne31>,
    src: &[u8],
) {
    check_equal(
        "quad_mersenne31::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_add_avx2", dst.len(), 8);
    let [cr, ci] = coeff.to_raw();
    if cr == 0 && ci == 0 {
        return;
    }
    if cr == 1 && ci == 0 {
        add_assign_avx2(_token, dst, src);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(cr, ci);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // `mul_input` keeps `cmul`'s deferred reduction and the final
        // `addmod` inside their proven ranges.
        let prod = cmul(
            mul_input(_mm256_loadu_si256(src_lane), p),
            cr_v,
            ci_v,
            nci,
            p,
        );
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, addmod(d, prod, p));
    }
    prime::mul_add::<QuadMersenne31>(dst_tail, coeff, src_tail);
}

/// `dst *= coeff` in GF((2^31 - 1)^2), AVX2.
///
/// The buffer holds canonical lanes; the coefficient may hold any raw
/// limbs, canonicalized once before the loop. A zero coefficient zeroes
/// `dst` and the coefficient `1 + 0i` leaves it untouched, mirroring the
/// scalar control.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: Elem<QuadMersenne31>) {
    check_elem_multiple("quad_mersenne31::mul_assign_avx2", dst.len(), 8);
    let [cr, ci] = coeff.to_raw();
    if cr == 0 && ci == 0 {
        dst.fill(0);
        return;
    }
    if cr == 1 && ci == 0 {
        return;
    }
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(cr, ci);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        // `mul_input` suffices for `cmul`, as above.
        let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, cmul(d, cr_v, ci_v, nci, p));
    }
    prime::mul_assign::<QuadMersenne31>(dst_tail, coeff);
}

/// `dst = coeff * src` in GF((2^31 - 1)^2), AVX2. The destination is
/// write-only: its prior contents are ignored, never read.
///
/// Every input limb bit pattern is legal: limbs canonicalize on load,
/// and every stored limb is canonical. A zero coefficient zeroes
/// `dst`, mirroring the scalar control.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeff: Elem<QuadMersenne31>,
    src: &[u8],
) {
    check_equal(
        "quad_mersenne31::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_into_avx2", dst.len(), 8);
    let [cr, ci] = coeff.to_raw();
    if cr == 0 && ci == 0 {
        dst.fill(0);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(cr, ci);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // `mul_input` suffices for `cmul`, as above.
        let s = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, cmul(s, cr_v, ci_v, nci, p));
    }
    // Whole-element scalar tail.
    for (d, s) in dst_tail.chunks_exact_mut(8).zip(src_tail.chunks_exact(8)) {
        let v = coeff * QuadMersenne31::decode(s);
        d.copy_from_slice(&v.to_bytes());
    }
}

/// `dst[i] = a[i] * b[i]` in GF((2^31 - 1)^2), AVX2.
///
/// Every input limb bit pattern is legal: limbs canonicalize on load,
/// and every stored limb is canonical.
///
/// # Panics
/// Panics unless all three buffers match in length (whole elements).
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "quad_mersenne31::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_elementwise_avx2", dst.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        // `mul_input` keeps every lane `0..=p`: the duplicated-imaginary
        // `XOR p` negation below stays exact and the deferred accumulators
        // stay inside `reduce_pair`'s proven range.
        let va = mul_input(_mm256_loadu_si256(a_lane), p);
        let vb = mul_input(_mm256_loadu_si256(b_lane), p);
        _mm256_storeu_si256(dst_lane, cmul_vec(va, vb, p));
    }
    prime::mul_elementwise::<QuadMersenne31>(dst_tail, a_tail, b_tail);
}

/// `dst[i] = dst[i] * src[i]` in GF((2^31 - 1)^2), AVX2.
///
/// Every input limb bit pattern is legal: limbs canonicalize on load,
/// and every stored limb is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_elementwise_assign_avx2", dst.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // As above: `mul_input` keeps the negation exact.
        let vd = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        let vs = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, cmul_vec(vd, vs, p));
    }
    scalar::mul_elementwise_assign::<QuadMersenne31>(dst_tail, src_tail);
}

/// Inner product `sum(a[i] * b[i])` in `GF((2^31 - 1)^2)`, AVX2.
///
/// Every input limb bit pattern is legal; output `[re, im]` limbs are
/// canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding, clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx2(_token: archmage::X64V3Token, a: &[u8], b: &[u8]) -> [u32; 2] {
    check_equal(
        "quad_mersenne31::dot_product_avx2",
        "a",
        a.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::dot_product_avx2", a.len(), 8);
    let p = _mm256_set1_epi32(P);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let (a_pairs, a_rest) = a.as_chunks::<64>();
    let (b_pairs, b_rest) = b.as_chunks::<64>();
    for (a_pair, b_pair) in a_pairs.iter().zip(b_pairs) {
        let (a_lanes, _) = a_pair.as_chunks::<32>();
        let (b_lanes, _) = b_pair.as_chunks::<32>();
        let va0 = mul_input(_mm256_loadu_si256(&a_lanes[0]), p);
        let vb0 = mul_input(_mm256_loadu_si256(&b_lanes[0]), p);
        acc0 = addmod(acc0, cmul_vec(va0, vb0, p), p);
        let va1 = mul_input(_mm256_loadu_si256(&a_lanes[1]), p);
        let vb1 = mul_input(_mm256_loadu_si256(&b_lanes[1]), p);
        acc1 = addmod(acc1, cmul_vec(va1, vb1, p), p);
    }
    let mut acc = addmod(acc0, acc1, p);
    let (a_lanes, a_tail) = a_rest.as_chunks::<32>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<32>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let va = mul_input(_mm256_loadu_si256(a_lane), p);
        let vb = mul_input(_mm256_loadu_si256(b_lane), p);
        acc = addmod(acc, cmul_vec(va, vb, p), p);
    }
    let mut lanes = [0u8; 32];
    _mm256_storeu_si256(&mut lanes, acc);
    let tail = scalar::dot_product::<QuadMersenne31>(a_tail, b_tail).to_raw();
    let mut re = u64::from(tail[0]);
    let mut im = u64::from(tail[1]);
    for chunk in lanes.chunks_exact(8) {
        re += u64::from(u32::from_le_bytes(chunk[..4].try_into().unwrap()));
        im += u64::from(u32::from_le_bytes(chunk[4..].try_into().unwrap()));
    }
    let p64 = u64::from(mersenne31::MODULUS);
    [(re % p64) as u32, (im % p64) as u32]
}

/// `dst[i] += value` in GF((2^31 - 1)^2), AVX2. The raw `value` limbs are
/// canonicalized once on entry.
///
/// The destination limbs canonicalize on load; the canonical sum reduces
/// with one subtract-and-min, and every stored limb is canonical.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    value: Elem<QuadMersenne31>,
) {
    check_elem_multiple("quad_mersenne31::add_assign_scalar_avx2", dst.len(), 8);
    // The broadcast value is loop-invariant: canonicalize the raw limbs once.
    let [vr, vi] = value.to_raw();
    // Broadcast the (re, im) pair onto the alternating limb lanes.
    let svec = _mm256_blend_epi32::<0b1010_1010>(
        _mm256_set1_epi32(vr as i32),
        _mm256_set1_epi32(vi as i32),
    );
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let sum = _mm256_add_epi32(d, svec); // <= 2p - 2
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
    }
    prime::add_assign_scalar::<QuadMersenne31>(dst_tail, value);
}

/// `dst[i] -= value` in GF((2^31 - 1)^2), AVX2. The raw `value` limbs are
/// canonicalized once on entry.
///
/// The destination limbs canonicalize on load; the canonical difference is
/// canonical after one unsigned min with its `+p` fixup, matching
/// [`sub_assign_avx2`].
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    value: Elem<QuadMersenne31>,
) {
    check_elem_multiple("quad_mersenne31::sub_assign_scalar_avx2", dst.len(), 8);
    let [vr, vi] = value.to_raw();
    let svec = _mm256_blend_epi32::<0b1010_1010>(
        _mm256_set1_epi32(vr as i32),
        _mm256_set1_epi32(vi as i32),
    );
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let diff = _mm256_sub_epi32(d, svec); // wraps iff negative
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
    }
    prime::sub_assign_scalar::<QuadMersenne31>(dst_tail, value);
}

// ---------------------------------------------------------------------------
// Radix-2 DIT butterfly stage
// ---------------------------------------------------------------------------

/// Whole-block butterfly geometry: a positive whole-element row width, a
/// nonempty twiddle table, and a whole number of `2 * half`-row blocks.
fn check_stage_geometry(name: &str, rows_len: usize, row_width: usize, half: usize) {
    assert!(
        row_width > 0 && row_width.is_multiple_of(8),
        "{name}: row_width is {row_width}, not a positive whole eight-byte element width"
    );
    assert!(half > 0, "{name}: twiddles is empty");
    let block = half
        .checked_mul(row_width)
        .and_then(|bytes| bytes.checked_mul(2))
        .unwrap_or_else(|| panic!("{name}: the block byte length overflows usize"));
    assert!(
        rows_len.is_multiple_of(block),
        "{name}: rows of {rows_len} bytes is not a whole number of {block}-byte blocks"
    );
}

/// The portable tail of one butterfly row pair: decode both raw elements,
/// take the high element's twiddle product, then add and subtract.
fn tail_butterfly(low: &mut [u8], high: &mut [u8], tw: Elem<QuadMersenne31>) {
    for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
        let u = Elem::<QuadMersenne31>::from_bytes(l.try_into().expect("whole eight-byte element"));
        let v = Elem::<QuadMersenne31>::from_bytes(h.try_into().expect("whole eight-byte element"));
        let w = v * tw;
        l.copy_from_slice(&(u + w).to_bytes());
        h.copy_from_slice(&(u - w).to_bytes());
    }
}

/// One radix-2 DIT butterfly stage over QM31 elements, AVX2.
///
/// `rows` holds whole blocks of `2 * half` contiguous `row_len`-byte rows:
/// `half` low rows followed by `half` high rows. For every block and every
/// `j`, the low row `j` becomes `low[j] + twiddles[j] * high[j]` and the
/// high row `j` becomes `low[j] - twiddles[j] * high[j]`, all in the field.
/// The twiddles enter through `twiddle` as canonical `(re, im)` limbs, so a
/// structurally matched component row reads its raw words in place. Every
/// row pair runs one fused single-pass body: each vector loads its low and
/// high elements once, both canonicalize, the canonical high element joins
/// the deferred complex product, and the single-step add and the
/// borrow-aware subtract complete both outputs. Every raw element bit
/// pattern is legal, and every stored limb is canonical — zero, unit, and
/// imaginary-unit twiddles included. The unit and `±i` twiddles skip the
/// product: the unit path copies the canonical high element, and the
/// imaginary path swaps limbs and negates one of them.
///
/// # Panics
///
/// Panics if `row_len` is zero or holds a partial eight-byte element, if
/// `half` is zero, or if `rows.len()` is not a whole number of
/// `2 * half * row_len`-byte blocks.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn butterfly_dit_stage_avx2(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    twiddle: impl Fn(usize) -> [u32; 2],
) {
    check_stage_geometry(
        "quad_mersenne31::avx2::butterfly_dit_stage_avx2",
        rows.len(),
        row_len,
        half,
    );
    let p = _mm256_set1_epi32(P);
    let half_bytes = half * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        for (j, (low, high)) in lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .enumerate()
        {
            let tw = twiddle(j);
            // Per-row dispatch: the unit and `±i` twiddles skip the
            // product, the generic path keeps it.
            let kind = super::twiddle_kind(tw);
            let (cr_v, ci_v, nci) = coeff_vectors(tw[0], tw[1]);
            let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
            let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
            for (dl, dh) in low_lanes.iter_mut().zip(high_lanes.iter_mut()) {
                let u = _mm256_loadu_si256(&*dl);
                let v = _mm256_loadu_si256(&*dh);
                let (low_v, high_v) = match kind {
                    TwiddleKind::Unit => butterfly_lanes_unit_avx2(u, v, p),
                    TwiddleKind::PosI => butterfly_lanes_imag_avx2(u, v, false, p),
                    TwiddleKind::NegI => butterfly_lanes_imag_avx2(u, v, true, p),
                    TwiddleKind::Generic => butterfly_lanes_avx2(u, v, cr_v, ci_v, nci, p),
                };
                _mm256_storeu_si256(dl, low_v);
                _mm256_storeu_si256(dh, high_v);
            }
            tail_butterfly(low_tail, high_tail, Elem { raw: tw });
        }
    }
}
