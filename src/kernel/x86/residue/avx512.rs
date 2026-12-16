//! AVX-512 kernels for the generic residue rows.
//!
//! One submodule per fan shape: `single` holds the elementwise and
//! single-row fixed-coefficient entries, `matrix` the delayed-reduction
//! matrix entries. The vector helpers both shapes share live here with an
//! `_avx512` suffix.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub mod matrix;
pub mod single;

/// One conditional subtract of `p` over eight packed 64-bit lanes.
#[archmage::attune(v4)]
fn subtract_p(r: __m512i, p: __m512i) -> __m512i {
    let ge = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_NLT }>(r, p);
    _mm512_mask_sub_epi64(r, ge, r, p)
}

/// Reduce a 64-bit product below `2^32 * P` modulo `p` through the narrow
/// Barrett form.
///
/// With one factor canonical the product is below `2^32 * P`; the floor
/// quotient estimate undershoots by at most two, so two conditional
/// subtractions canonicalize. `floor(t * mu / 2^32)` is assembled from two
/// exact 32x32 products without losing a carry: the low half of the first
/// product contributes only its high 32 bits, the second product is already
/// a high half, and their sum holds the full intermediate without
/// overflow.
#[archmage::attune(v4)]
pub(super) fn narrow_avx512(t: __m512i, mu: __m512i, p: __m512i, shift: i32) -> __m512i {
    let mid = _mm512_add_epi64(
        _mm512_srli_epi64::<32>(_mm512_mul_epu32(t, mu)),
        _mm512_mul_epu32(_mm512_srli_epi64::<32>(t), mu),
    );
    let q = _mm512_srl_epi64(mid, _mm_cvtsi32_si128(shift));
    let r = _mm512_sub_epi64(t, _mm512_mul_epu32(q, p));
    subtract_p(subtract_p(r, p), p)
}

/// Canonicalize raw 32-bit lanes: the Barrett quotient estimate leaves a
/// value below `2P` and one unsigned-min correction canonicalizes it,
/// including for `P > 2^31`, where the wrapping subtraction still selects
/// the canonical representative through the unsigned min.
#[archmage::attune(v4)]
pub(super) fn normalize_avx512(x: __m512i, norm_mu: __m512i, p32: __m512i) -> __m512i {
    let e = _mm512_srli_epi64::<32>(_mm512_mul_epu32(x, norm_mu));
    let o = _mm512_srli_epi64::<32>(_mm512_mul_epu32(_mm512_srli_epi64::<32>(x), norm_mu));
    let q = _mm512_or_si512(e, _mm512_slli_epi64::<32>(o));
    let r = _mm512_sub_epi32(x, _mm512_mullo_epi32(q, p32));
    _mm512_min_epu32(r, _mm512_sub_epi32(r, p32))
}

/// Interleave eight `u32` results per lane set from the even and odd
/// widened lane sets into element order.
#[archmage::attune(v4)]
#[must_use]
pub(super) fn combine_halves_avx512(ev: __m512i, od: __m512i) -> __m512i {
    _mm512_or_si512(ev, _mm512_slli_epi64::<32>(od))
}

/// Subtract two canonical 32-bit lane sets modulo `p` in 32-bit lanes: the
/// wrapping difference borrows exactly when `b` exceeds `a`, and one
/// unsigned comparison adds `p` back. `p64` holds `p` in each 64-bit lane.
/// The result is sixteen canonical lanes in element order.
#[archmage::attune(v4)]
pub(super) fn sub_mod_avx512(a: __m512i, b: __m512i, p64: __m512i) -> __m512i {
    let p = _mm512_shuffle_epi32::<0xa0>(p64);
    let borrow = _mm512_cmp_epu32_mask::<{ _MM_CMPINT_LT }>(a, b);
    let diff = _mm512_sub_epi32(a, b);
    _mm512_mask_add_epi32(diff, borrow, diff, p)
}

/// Add two canonical 32-bit lane sets modulo `p` in 32-bit lanes: the sum
/// exceeds `p - 1` exactly when the wrapping add carries or the wrapped sum
/// does, and one subtraction of `p` canonicalizes it. `p64` and `p_m1`
/// hold `p` and `p - 1` in each 64-bit lane. The result is sixteen
/// canonical lanes in element order.
#[archmage::attune(v4)]
pub(super) fn add_mod_avx512(a: __m512i, b: __m512i, p64: __m512i, p_m1: __m512i) -> __m512i {
    let p = _mm512_shuffle_epi32::<0xa0>(p64);
    let limit = _mm512_shuffle_epi32::<0xa0>(p_m1);
    let sum = _mm512_add_epi32(a, b);
    let carry = _mm512_cmp_epu32_mask::<{ _MM_CMPINT_LT }>(sum, a);
    let ge = _mm512_cmp_epu32_mask::<{ _MM_CMPINT_NLE }>(sum, limit);
    _mm512_mask_sub_epi32(sum, carry | ge, sum, p)
}
