//! `QuadMersenne31` kernels over 512-bit lanes (`V4x`).
//!
//! Element-for-element ports of the `avx2` multiply bodies at eight complex
//! elements per vector: the same deferred 64-bit complex products, the same
//! split against `2^31 ≡ 1 (mod p)`, and the same direct min-chain
//! canonicalization, so every element produces the bytes the AVX2 kernel
//! produces. Only AVX-512F instructions are used, so each entry takes
//! `X64V4Token`. Complete 64-byte lanes run here; the remainder is handed
//! to the matching AVX2 entry.
//!
//! The entries screen limbs for bit 31 instead of canonicalizing every
//! load: a limb with bit 31 clear lies in `0..=p`, which [`cmul`],
//! [`cmul_vec`], and [`addmod`] accept as loaded. The out-of-place entries
//! multiply optimistically and recompute every element through
//! [`min_chain`] when any source limb carries bit 31; the accumulating
//! entry loads [`SCREEN_LANES`] lanes of each operand into registers and
//! canonicalizes them only when one carries it, before any store.

use super::TwiddleKind;
use crate::field::Elem;
use crate::field::mersenne31;
use crate::field::quad_mersenne31::QuadMersenne31;
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::x86::mersenne31::P;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Odd 32-bit lanes of a 512-bit vector, as a blend mask.
const ODD_LANES: __mmask16 = 0xAAAA;

/// Lanes per register group of the accumulating multiply: every operand
/// lane of a group is loaded and screened before the group's first store.
const SCREEN_LANES: usize = 4;

/// Whether any 32-bit limb of `seen` carries bit 31, the one bit outside
/// the `0..=p` limb range of [`cmul`] and [`cmul_vec`].
#[archmage::attune(v4)]
fn any_bit31(seen: __m512i) -> bool {
    _mm512_test_epi32_mask(seen, _mm512_set1_epi32(i32::MIN)) != 0
}

/// Duplicate each element's imaginary limb into both lanes of its pair.
#[archmage::attune(v4)]
#[must_use]
fn dup_im(x: __m512i) -> __m512i {
    _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(x)))
}

/// Canonicalize arbitrary raw `u32` lanes below `p` in two unconditional
/// subtract-and-min steps; every lane value fits `0..=2p + 1`
/// (`u32::MAX == 2p + 1`).
#[archmage::attune(v4)]
#[must_use]
fn min_chain(x: __m512i, p: __m512i) -> __m512i {
    let u = _mm512_min_epu32(x, _mm512_sub_epi32(x, p));
    _mm512_min_epu32(u, _mm512_sub_epi32(u, p))
}

/// `a + b (mod p)` over sixteen lanes (`0..=p` in, canonical out).
#[archmage::attune(v4)]
#[must_use]
fn addmod(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let t = _mm512_add_epi32(a, b);
    let u = _mm512_min_epu32(t, _mm512_sub_epi32(t, p));
    _mm512_min_epu32(u, _mm512_sub_epi32(u, p))
}

/// Reduce deferred 64-bit product accumulators into packed canonical limb
/// pairs: the even dwords carry the real part and the odd dwords the
/// imaginary part, each split against `2^31 ≡ 1 (mod p)` and canonicalized
/// with the min chain.
#[archmage::attune(v4)]
#[must_use]
fn reduce_pair(re: __m512i, im: __m512i, p: __m512i) -> __m512i {
    let hi = _mm512_mask_blend_epi32(
        ODD_LANES,
        _mm512_srli_epi64::<31>(re),
        _mm512_slli_epi64::<1>(im),
    );
    let hi = _mm512_min_epu32(hi, _mm512_sub_epi32(hi, p));
    let lo = _mm512_and_si512(
        _mm512_mask_blend_epi32(ODD_LANES, re, _mm512_slli_epi64::<32>(im)),
        p,
    );
    let t = _mm512_add_epi32(lo, hi);
    _mm512_min_epu32(t, _mm512_sub_epi32(t, p))
}

/// Multiply eight complex elements with limbs in `0..=p` by prepared
/// coefficient broadcasts: `cr` and `ci` as-is, `nci` holding `p - ci`.
/// The real lanes accumulate `re*cr + im*(p-ci) ≡ re*cr - im*ci` and the
/// imaginary lanes `im*cr + re*ci`, both deferred at 64 bits for
/// [`reduce_pair`].
#[archmage::attune(v4)]
#[must_use]
fn cmul(x: __m512i, cr: __m512i, ci: __m512i, nci: __m512i, p: __m512i) -> __m512i {
    let xi = dup_im(x);
    let re = _mm512_add_epi64(_mm512_mul_epu32(x, cr), _mm512_mul_epu32(xi, nci));
    let im = _mm512_add_epi64(_mm512_mul_epu32(xi, cr), _mm512_mul_epu32(x, ci));
    reduce_pair(re, im, p)
}

/// Complex multiply of two vectors with limbs in `0..=p`,
/// `(ar*br - ai*bi, ar*bi + ai*br)` per element, negating the duplicated
/// imaginary limbs of `b` by XOR with `p` (exact on `0..=p`) and reducing
/// the deferred 64-bit accumulators.
#[archmage::attune(v4)]
#[must_use]
fn cmul_vec(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let ai = dup_im(a);
    let bi = dup_im(b);
    let neg_bi = _mm512_xor_si512(bi, p);
    let re = _mm512_add_epi64(_mm512_mul_epu32(a, b), _mm512_mul_epu32(ai, neg_bi));
    let im = _mm512_add_epi64(_mm512_mul_epu32(a, bi), _mm512_mul_epu32(ai, b));
    reduce_pair(re, im, p)
}

/// The coefficient broadcasts every coefficient multiply entry builds:
/// `cr` and `ci` as-is, plus `nci` holding `p - ci` for the negated
/// imaginary product — zero when `ci` is zero, so the negated product
/// vanishes exactly and the accumulators stay inside [`cmul`]'s proven
/// range. Both limbs enter canonical.
#[archmage::attune(v4)]
fn coeff_vectors(cr: u32, ci: u32) -> (__m512i, __m512i, __m512i) {
    let nci = if ci == 0 { 0 } else { mersenne31::MODULUS - ci };
    (
        _mm512_set1_epi32(cr.cast_signed()),
        _mm512_set1_epi32(ci.cast_signed()),
        _mm512_set1_epi32(nci.cast_signed()),
    )
}

/// `dst += src` in `GF((2^31 - 1)^2)`, AVX-512.
///
/// Componentwise addition over packed `(re, im)` `u32` limbs delegates directly
/// to [`crate::kernel::x86::mersenne31::add_assign_avx512`] after verifying
/// whole eight-byte element geometry. Every raw limb bit pattern is legal and
/// every stored limb is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[inline]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::add_assign_avx512", dst.len(), 8);
    crate::kernel::x86::mersenne31::add_assign_avx512(token, dst, src);
}

/// `dst -= src` in `GF((2^31 - 1)^2)`, AVX-512.
///
/// Componentwise subtraction over packed `(re, im)` `u32` limbs delegates
/// directly to [`crate::kernel::x86::mersenne31::sub_assign_avx512`] after
/// verifying whole eight-byte element geometry. Every raw limb bit pattern is
/// legal and every stored limb is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[inline]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_assign_avx512", dst.len(), 8);
    crate::kernel::x86::mersenne31::sub_assign_avx512(token, dst, src);
}

/// `dst = coeff * src` in GF((2^31 - 1)^2), AVX-512. The destination is
/// write-only: its prior contents are ignored, never read.
///
/// Every input limb bit pattern is legal: the first pass multiplies the
/// limbs as loaded, a second pass recomputes every element from
/// canonicalized loads when any source limb has bit 31 set, and every
/// stored limb is canonical. A zero coefficient zeroes `dst`, mirroring
/// the scalar control.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    coeff: Elem<QuadMersenne31>,
    src: &[u8],
) {
    check_equal(
        "quad_mersenne31::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_into_avx512", dst.len(), 8);
    let [cr, ci] = coeff.to_raw();
    let p = _mm512_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(cr, ci);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    let mut seen = _mm512_setzero_si512();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm512_loadu_si512(src_lane);
        seen = _mm512_or_si512(seen, s);
        _mm512_storeu_si512(dst_lane, cmul(s, cr_v, ci_v, nci, p));
    }
    // The destination is write-only and never aliases the source, so the
    // recomputing pass reads the same source lanes.
    if any_bit31(seen) {
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = min_chain(_mm512_loadu_si512(src_lane), p);
            _mm512_storeu_si512(dst_lane, cmul(s, cr_v, ci_v, nci, p));
        }
    }
    if !dst_tail.is_empty() {
        super::mul_into_avx2(token.v3(), dst_tail, coeff, src_tail);
    }
}

/// `dst += coeff * src` in GF((2^31 - 1)^2), AVX-512.
///
/// Every input limb bit pattern is legal: a register group whose limbs all
/// have bit 31 clear multiplies as loaded, any other group and the lanes
/// past the last whole group canonicalize first, and every stored limb is
/// canonical. A zero coefficient leaves `dst` untouched and the coefficient
/// `1 + 0i` adds `src` elementwise, mirroring the scalar control.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    coeff: Elem<QuadMersenne31>,
    src: &[u8],
) {
    check_equal(
        "quad_mersenne31::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_add_avx512", dst.len(), 8);
    let [cr, ci] = coeff.to_raw();
    if cr == 0 && ci == 0 {
        return;
    }
    if cr == 1 && ci == 0 {
        super::add_assign_avx2(token.v3(), dst, src);
        return;
    }
    let p = _mm512_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(cr, ci);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    let (dst_groups, dst_rest) = dst_lanes.as_chunks_mut::<SCREEN_LANES>();
    let (src_groups, src_rest) = src_lanes.as_chunks::<SCREEN_LANES>();
    for (dst_group, src_group) in dst_groups.iter_mut().zip(src_groups) {
        let mut d = [_mm512_setzero_si512(); SCREEN_LANES];
        let mut s = [_mm512_setzero_si512(); SCREEN_LANES];
        let mut seen = _mm512_setzero_si512();
        for (((dv, sv), dst_lane), src_lane) in
            d.iter_mut().zip(&mut s).zip(&*dst_group).zip(src_group)
        {
            *dv = _mm512_loadu_si512(dst_lane);
            *sv = _mm512_loadu_si512(src_lane);
            seen = _mm512_or_si512(seen, _mm512_or_si512(*dv, *sv));
        }
        if any_bit31(seen) {
            for v in &mut d {
                *v = min_chain(*v, p);
            }
            for v in &mut s {
                *v = min_chain(*v, p);
            }
        }
        for ((dst_lane, dv), sv) in dst_group.iter_mut().zip(&d).zip(&s) {
            _mm512_storeu_si512(dst_lane, addmod(*dv, cmul(*sv, cr_v, ci_v, nci, p), p));
        }
    }
    for (dst_lane, src_lane) in dst_rest.iter_mut().zip(src_rest) {
        let s = min_chain(_mm512_loadu_si512(src_lane), p);
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, addmod(d, cmul(s, cr_v, ci_v, nci, p), p));
    }
    if !dst_tail.is_empty() {
        super::mul_add_avx2(token.v3(), dst_tail, coeff, src_tail);
    }
}

/// `dst[i] = a[i] * b[i]` in GF((2^31 - 1)^2), AVX-512.
///
/// Every input limb bit pattern is legal: the first pass multiplies the
/// limbs as loaded, a second pass recomputes every element from
/// canonicalized loads when any source limb has bit 31 set, and every
/// stored limb is canonical.
///
/// # Panics
/// Panics unless all three buffers match in length (whole elements).
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "quad_mersenne31::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_elementwise_avx512", dst.len(), 8);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    let mut seen = _mm512_setzero_si512();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm512_loadu_si512(a_lane);
        let vb = _mm512_loadu_si512(b_lane);
        seen = _mm512_or_si512(seen, _mm512_or_si512(va, vb));
        _mm512_storeu_si512(dst_lane, cmul_vec(va, vb, p));
    }
    // The destination is write-only and never aliases a source, so the
    // recomputing pass reads the same source lanes.
    if any_bit31(seen) {
        for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let va = min_chain(_mm512_loadu_si512(a_lane), p);
            let vb = min_chain(_mm512_loadu_si512(b_lane), p);
            _mm512_storeu_si512(dst_lane, cmul_vec(va, vb, p));
        }
    }
    if !dst_tail.is_empty() {
        super::mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// Inner product `sum(a[i] * b[i])` in `GF((2^31 - 1)^2)`, AVX-512.
///
/// Every input limb bit pattern is legal; output `[re, im]` limbs are
/// canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(token: archmage::X64V4Token, a: &[u8], b: &[u8]) -> [u32; 2] {
    check_equal(
        "quad_mersenne31::dot_product_avx512",
        "a",
        a.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::dot_product_avx512", a.len(), 8);
    if a.len() < 64 {
        return super::dot_product_avx2(token.v3(), a, b);
    }
    let p = _mm512_set1_epi32(P);
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let (a_pairs, a_rest) = a.as_chunks::<128>();
    let (b_pairs, b_rest) = b.as_chunks::<128>();
    for (a_pair, b_pair) in a_pairs.iter().zip(b_pairs) {
        let (a_lanes, _) = a_pair.as_chunks::<64>();
        let (b_lanes, _) = b_pair.as_chunks::<64>();
        let mut va0 = _mm512_loadu_si512(&a_lanes[0]);
        let mut vb0 = _mm512_loadu_si512(&b_lanes[0]);
        let mut va1 = _mm512_loadu_si512(&a_lanes[1]);
        let mut vb1 = _mm512_loadu_si512(&b_lanes[1]);
        let seen = _mm512_or_si512(_mm512_or_si512(va0, vb0), _mm512_or_si512(va1, vb1));
        if any_bit31(seen) {
            va0 = min_chain(va0, p);
            vb0 = min_chain(vb0, p);
            va1 = min_chain(va1, p);
            vb1 = min_chain(vb1, p);
        }
        acc0 = addmod(acc0, cmul_vec(va0, vb0, p), p);
        acc1 = addmod(acc1, cmul_vec(va1, vb1, p), p);
    }
    let mut acc = addmod(acc0, acc1, p);
    let (a_lanes, a_tail) = a_rest.as_chunks::<64>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<64>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let mut va = _mm512_loadu_si512(a_lane);
        let mut vb = _mm512_loadu_si512(b_lane);
        if any_bit31(_mm512_or_si512(va, vb)) {
            va = min_chain(va, p);
            vb = min_chain(vb, p);
        }
        acc = addmod(acc, cmul_vec(va, vb, p), p);
    }
    let mut lanes = [0u8; 64];
    _mm512_storeu_si512(&mut lanes, acc);
    let tail = if a_tail.is_empty() {
        [0u32; 2]
    } else {
        super::dot_product_avx2(token.v3(), a_tail, b_tail)
    };
    let mut re = u64::from(tail[0]);
    let mut im = u64::from(tail[1]);
    for chunk in lanes.chunks_exact(8) {
        re += u64::from(u32::from_le_bytes(chunk[..4].try_into().unwrap()));
        im += u64::from(u32::from_le_bytes(chunk[4..].try_into().unwrap()));
    }
    let p64 = u64::from(mersenne31::MODULUS);
    [(re % p64) as u32, (im % p64) as u32]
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

/// One butterfly row pair over one 64-byte element group, from the raw low
/// and high vectors and prepared coefficient broadcasts. Returns the
/// canonical `low + tw · high` and `low - tw · high` element vectors.
///
/// The low element canonicalizes through the full min chain; the high
/// element canonicalizes with a single subtract-and-min, which leaves its
/// limbs in `0..=p + 1` — inside [`cmul`]'s proven accumulator range with
/// coefficient broadcasts at most `p - 1`. The deferred complex product
/// and the single-step add and borrow-aware subtract complete both
/// outputs, matching the AVX2 stage limb for limb.
#[archmage::attune(v4)]
#[must_use]
fn butterfly_lanes(
    u_raw: __m512i,
    v_raw: __m512i,
    cr_v: __m512i,
    ci_v: __m512i,
    nci: __m512i,
    p: __m512i,
) -> (__m512i, __m512i) {
    let u = min_chain(u_raw, p);
    // A single subtract-and-min keeps the product's input limbs in
    // `0..=p + 1`; the twiddle broadcasts stay at most `p - 1`, so the
    // deferred accumulators stay inside `reduce_pair`'s proven range.
    let v = _mm512_min_epu32(v_raw, _mm512_sub_epi32(v_raw, p));
    let w = cmul(v, cr_v, ci_v, nci, p);
    // Canonical limbs sum to at most `2p - 2` per lane, so one
    // subtract-and-min completes the reduction.
    let sum = _mm512_add_epi32(u, w);
    let low = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p));
    // The unsigned min of the wrapping difference and its `+p` fixup is
    // already canonical for canonical limbs.
    let diff = _mm512_sub_epi32(u, w);
    let high = _mm512_min_epu32(diff, _mm512_add_epi32(diff, p));
    (low, high)
}

/// One butterfly row pair over one 64-byte element group for the unit
/// twiddle: the high element needs no product, only its canonical form.
/// Returns canonical `(u + v, u - v)` over eight elements.
///
/// Both raw elements canonicalize through the full min chain — the
/// subtract must see limbs below `p` — and the single-step add and
/// subtract complete both outputs.
#[archmage::attune(v4)]
#[must_use]
fn butterfly_lanes_unit(u_raw: __m512i, v_raw: __m512i, p: __m512i) -> (__m512i, __m512i) {
    let u = min_chain(u_raw, p);
    let v = min_chain(v_raw, p);
    let sum = _mm512_add_epi32(u, v);
    let low = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p));
    let diff = _mm512_sub_epi32(u, v);
    let high = _mm512_min_epu32(diff, _mm512_add_epi32(diff, p));
    (low, high)
}

/// One butterfly row pair over one 64-byte element group for the `±i`
/// twiddle: the product swaps each element's limbs and negates one of
/// them. Returns canonical `(u + tw · v, u - tw · v)` over eight elements.
///
/// `i · (a, b) = (−b, a) = (p − b, a)` and `−i · (a, b) = (b, p − a)`: a
/// limbwise swap, one `p − x` subtract, and one blend. Both raw elements
/// canonicalize through the full min chain first, so the swapped limb is
/// below `p` and the negated limb reaches at most `p`, the redundant zero
/// at `b == 0`. The single-step add and subtract stay exact there: the
/// wrapped `u − p` regains `u` when its `+p` fixup crosses `2^32`, so the
/// product limb needs no extra reduction.
#[archmage::attune(v4)]
#[must_use]
fn butterfly_lanes_imag(
    u_raw: __m512i,
    v_raw: __m512i,
    negate: bool,
    p: __m512i,
) -> (__m512i, __m512i) {
    let u = min_chain(u_raw, p);
    let v = min_chain(v_raw, p);
    // Swap each element's (re, im) pair, negate every limb, and blend back
    // the un-negated second limb: `+i` keeps `(p − b, a)` and `−i` keeps
    // `(b, p − a)`.
    let swapped = _mm512_shuffle_epi32::<0b1011_0001>(v);
    let negated = _mm512_sub_epi32(p, swapped);
    let w = if negate {
        _mm512_mask_blend_epi32(0x5555, negated, swapped)
    } else {
        _mm512_mask_blend_epi32(ODD_LANES, negated, swapped)
    };
    let sum = _mm512_add_epi32(u, w);
    let low = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p));
    let diff = _mm512_sub_epi32(u, w);
    let high = _mm512_min_epu32(diff, _mm512_add_epi32(diff, p));
    (low, high)
}

/// One radix-2 DIT butterfly stage over QM31 elements, AVX-512.
///
/// `rows` holds whole blocks of `2 * half` contiguous `row_len`-byte rows:
/// `half` low rows followed by `half` high rows. For every block and every
/// `j`, the low row `j` becomes `low[j] + twiddles[j] * high[j]` and the
/// high row `j` becomes `low[j] - twiddles[j] * high[j]`, all in the field.
/// The twiddles enter through `twiddle` as canonical `(re, im)` limbs, so a
/// structurally matched component row reads its raw words in place. Eight
/// complex elements per vector share the fused single-pass body of the
/// AVX2 stage: both elements canonicalize, the canonical high element
/// joins the deferred complex product, and the single-step add and the
/// borrow-aware subtract complete both outputs. Every raw element bit
/// pattern is legal, and every stored limb is canonical — zero, unit, and
/// imaginary-unit twiddles included. The unit and `±i` twiddles skip the
/// product: the unit path copies the canonical high element, and the
/// imaginary path swaps limbs and negates one of them. The 32-byte
/// remainder of each row pair runs the matching AVX2 lane pair, and its
/// own sub-lane remainder runs the portable tail.
///
/// # Panics
///
/// Panics if `row_len` is zero or holds a partial eight-byte element, if
/// `half` is zero, or if `rows.len()` is not a whole number of
/// `2 * half * row_len`-byte blocks.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn butterfly_dit_stage_avx512(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    twiddle: impl Fn(usize) -> [u32; 2],
) {
    check_stage_geometry(
        "quad_mersenne31::avx512::butterfly_dit_stage_avx512",
        rows.len(),
        row_len,
        half,
    );
    let p = _mm512_set1_epi32(P);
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
            let (low_lanes, low_rest) = low.as_chunks_mut::<64>();
            let (high_lanes, high_rest) = high.as_chunks_mut::<64>();
            for (dl, dh) in low_lanes.iter_mut().zip(high_lanes.iter_mut()) {
                let u = _mm512_loadu_si512(&*dl);
                let v = _mm512_loadu_si512(&*dh);
                let (low_v, high_v) = match kind {
                    TwiddleKind::Unit => butterfly_lanes_unit(u, v, p),
                    TwiddleKind::PosI => butterfly_lanes_imag(u, v, false, p),
                    TwiddleKind::NegI => butterfly_lanes_imag(u, v, true, p),
                    TwiddleKind::Generic => butterfly_lanes(u, v, cr_v, ci_v, nci, p),
                };
                _mm512_storeu_si512(dl, low_v);
                _mm512_storeu_si512(dh, high_v);
            }
            // The 32-byte remainder runs the matching AVX2 lane pair.
            let (low_32, low_tail) = low_rest.as_chunks_mut::<32>();
            let (high_32, high_tail) = high_rest.as_chunks_mut::<32>();
            if !low_32.is_empty() {
                let p32 = _mm256_set1_epi32(P);
                let (cr_v, ci_v, nci) = super::avx2::coeff_vectors(tw[0], tw[1]);
                for (dl, dh) in low_32.iter_mut().zip(high_32.iter_mut()) {
                    let u = _mm256_loadu_si256(&*dl);
                    let v = _mm256_loadu_si256(&*dh);
                    let (low_v, high_v) = match kind {
                        TwiddleKind::Unit => super::avx2::butterfly_lanes_unit_avx2(u, v, p32),
                        TwiddleKind::PosI => {
                            super::avx2::butterfly_lanes_imag_avx2(u, v, false, p32)
                        }
                        TwiddleKind::NegI => {
                            super::avx2::butterfly_lanes_imag_avx2(u, v, true, p32)
                        }
                        TwiddleKind::Generic => {
                            super::avx2::butterfly_lanes_avx2(u, v, cr_v, ci_v, nci, p32)
                        }
                    };
                    _mm256_storeu_si256(dl, low_v);
                    _mm256_storeu_si256(dh, high_v);
                }
            }
            tail_butterfly(low_tail, high_tail, Elem { raw: tw });
        }
    }
}

/// Broadcast canonical `(re, im)` `u32` limb pair into alternating lanes of a
/// 512-bit vector.
#[archmage::attune(v4)]
fn broadcast_pair(value: Elem<QuadMersenne31>) -> __m512i {
    let [vr, vi] = value.to_raw();
    _mm512_set1_epi64((u64::from(vr) | (u64::from(vi) << 32)).cast_signed())
}

/// `true` when every 32-bit limb across four 64-byte vectors is strictly `< p`.
#[archmage::attune(v4)]
fn tile_strictly_below_p_4(v: [__m512i; 4], p: __m512i) -> bool {
    let max01 = _mm512_max_epu32(v[0], v[1]);
    let max23 = _mm512_max_epu32(v[2], v[3]);
    let max_all = _mm512_max_epu32(max01, max23);
    _mm512_cmpge_epu32_mask(max_all, p) == 0
}

/// `dst[i] += value` in `GF((2^31 - 1)^2)`, AVX-512.
///
/// Every raw limb bit pattern is legal and every stored limb is canonical.
///
/// # Panics
/// Panics if `dst` holds a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    value: Elem<QuadMersenne31>,
) {
    check_elem_multiple("quad_mersenne31::add_assign_scalar_avx512", dst.len(), 8);
    let svec = broadcast_pair(value);
    let p = _mm512_set1_epi32(P);
    let (tiles, rest) = dst.as_chunks_mut::<256>();
    for tile in tiles {
        let (lanes, _) = tile.as_chunks_mut::<64>();
        let v = [
            _mm512_loadu_si512(&lanes[0]),
            _mm512_loadu_si512(&lanes[1]),
            _mm512_loadu_si512(&lanes[2]),
            _mm512_loadu_si512(&lanes[3]),
        ];
        if tile_strictly_below_p_4(v, p) {
            for (lane, &d) in lanes.iter_mut().zip(&v) {
                let sum = _mm512_add_epi32(d, svec);
                _mm512_storeu_si512(lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
            }
        } else {
            for (lane, &d) in lanes.iter_mut().zip(&v) {
                let dc = min_chain(d, p);
                let sum = _mm512_add_epi32(dc, svec);
                _mm512_storeu_si512(lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
            }
        }
    }
    let (lanes, tail) = rest.as_chunks_mut::<64>();
    for lane in lanes {
        let dc = min_chain(_mm512_loadu_si512(&*lane), p);
        let sum = _mm512_add_epi32(dc, svec);
        _mm512_storeu_si512(lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
    }
    if !tail.is_empty() {
        super::avx2::add_assign_scalar_avx2(token.v3(), tail, value);
    }
}

/// `dst[i] -= value` in `GF((2^31 - 1)^2)`, AVX-512.
///
/// Every raw limb bit pattern is legal and every stored limb is canonical.
///
/// # Panics
/// Panics if `dst` holds a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    value: Elem<QuadMersenne31>,
) {
    check_elem_multiple("quad_mersenne31::sub_assign_scalar_avx512", dst.len(), 8);
    let svec = broadcast_pair(value);
    let p = _mm512_set1_epi32(P);
    let (tiles, rest) = dst.as_chunks_mut::<256>();
    for tile in tiles {
        let (lanes, _) = tile.as_chunks_mut::<64>();
        let v = [
            _mm512_loadu_si512(&lanes[0]),
            _mm512_loadu_si512(&lanes[1]),
            _mm512_loadu_si512(&lanes[2]),
            _mm512_loadu_si512(&lanes[3]),
        ];
        if tile_strictly_below_p_4(v, p) {
            for (lane, &d) in lanes.iter_mut().zip(&v) {
                let diff = _mm512_sub_epi32(d, svec);
                _mm512_storeu_si512(lane, _mm512_min_epu32(diff, _mm512_add_epi32(diff, p)));
            }
        } else {
            for (lane, &d) in lanes.iter_mut().zip(&v) {
                let dc = min_chain(d, p);
                let diff = _mm512_sub_epi32(dc, svec);
                _mm512_storeu_si512(lane, _mm512_min_epu32(diff, _mm512_add_epi32(diff, p)));
            }
        }
    }
    let (lanes, tail) = rest.as_chunks_mut::<64>();
    for lane in lanes {
        let dc = min_chain(_mm512_loadu_si512(&*lane), p);
        let diff = _mm512_sub_epi32(dc, svec);
        _mm512_storeu_si512(lane, _mm512_min_epu32(diff, _mm512_add_epi32(diff, p)));
    }
    if !tail.is_empty() {
        super::avx2::sub_assign_scalar_avx2(token.v3(), tail, value);
    }
}
