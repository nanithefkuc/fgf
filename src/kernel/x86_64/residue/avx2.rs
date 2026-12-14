//! Generic prime-residue AVX2 kernels (`X64V3Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub mod matrix;
pub mod single;

/// One conditional subtract of `p` over four packed 64-bit lanes.
#[archmage::rite(v3)]
fn subtract_p(r: __m256i, p: __m256i) -> __m256i {
    let ge = _mm256_cmpgt_epi64(r, _mm256_sub_epi64(p, _mm256_set1_epi64x(1)));
    _mm256_sub_epi64(r, _mm256_and_si256(ge, p))
}

/// Narrow-Barrett reduction over 64-bit lanes (`t < 2^32 * p`).
#[archmage::rite(v3)]
pub(super) fn narrow_avx2(t: __m256i, mu: __m256i, p: __m256i, shift: i32) -> __m256i {
    let mid = _mm256_add_epi64(
        _mm256_srli_epi64::<32>(_mm256_mul_epu32(t, mu)),
        _mm256_mul_epu32(_mm256_srli_epi64::<32>(t), mu),
    );
    let q = _mm256_srl_epi64(mid, _mm_cvtsi32_si128(shift));
    let r = _mm256_sub_epi64(t, _mm256_mul_epu32(q, p));
    subtract_p(subtract_p(r, p), p)
}

/// Normalize arbitrary raw 32-bit lanes into `0..p`.
#[archmage::rite(v3)]
pub(super) fn normalize_avx2(x: __m256i, norm_mu: __m256i, p32: __m256i) -> __m256i {
    let e = _mm256_srli_epi64::<32>(_mm256_mul_epu32(x, norm_mu));
    let o = _mm256_srli_epi64::<32>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(x), norm_mu));
    let q = _mm256_or_si256(e, _mm256_slli_epi64::<32>(o));
    let r = _mm256_sub_epi32(x, _mm256_mullo_epi32(q, p32));
    _mm256_min_epu32(r, _mm256_sub_epi32(r, p32))
}

/// Interleave even and odd widened `u32` results back into element order.
#[archmage::rite(v3)]
#[must_use]
pub(super) fn combine_halves_avx2(ev: __m256i, od: __m256i) -> __m256i {
    _mm256_unpacklo_epi64(_mm256_unpacklo_epi32(ev, od), _mm256_unpackhi_epi32(ev, od))
}

/// Canonical `(a - b) mod p` over eight 32-bit lanes.
#[archmage::rite(v3)]
pub(super) fn sub_mod_avx2(a: __m256i, b: __m256i, p64: __m256i) -> __m256i {
    let sign = _mm256_set1_epi32(i32::MIN);
    let p = _mm256_shuffle_epi32::<0xA0>(p64);
    let borrow = _mm256_cmpgt_epi32(_mm256_xor_si256(b, sign), _mm256_xor_si256(a, sign));
    _mm256_add_epi32(_mm256_sub_epi32(a, b), _mm256_and_si256(borrow, p))
}

/// Canonical `(a + b) mod p` over eight 32-bit lanes.
#[archmage::rite(v3)]
pub(super) fn add_mod_avx2(a: __m256i, b: __m256i, p64: __m256i, p_m1: __m256i) -> __m256i {
    let sign = _mm256_set1_epi32(i32::MIN);
    let p = _mm256_shuffle_epi32::<0xA0>(p64);
    let limit = _mm256_shuffle_epi32::<0xA0>(p_m1);
    let sum = _mm256_add_epi32(a, b);
    let biased = _mm256_xor_si256(sum, sign);
    let carry = _mm256_cmpgt_epi32(_mm256_xor_si256(a, sign), biased);
    let ge = _mm256_cmpgt_epi32(biased, _mm256_xor_si256(limit, sign));
    _mm256_sub_epi32(sum, _mm256_and_si256(_mm256_or_si256(carry, ge), p))
}
