//! Mersenne31 kernels over 512-bit lanes (`V4x`).
//!
//! Lane-for-lane ports of the `avx2` entries at sixteen 32-bit lanes per
//! vector: the same direct `vpminud` canonicalization, so every lane
//! produces the bytes the AVX2 kernel produces. The multiply
//! recombination differs from the AVX2 blend form: both `a` limb sets are
//! doubled, the odd `b` limbs are gathered with `vmovehdup`, and two
//! two-source dword permutes (`vpermt2d`) pair each doubled partial product
//! for one right shift and one conditional subtract. Only AVX-512F
//! instructions are used, so each entry takes `X64V4Token`. Complete 64-byte
//! lanes run here; the remainder descends through the matching AVX2 entry,
//! which carries its own scalar tail.
//!
//! The multiply entries screen operand lanes for bit 31 instead of
//! canonicalizing every load: a lane with bit 31 clear lies in `0..=p`,
//! which [`mulmod`] and the accumulate reduction accept as loaded. The
//! out-of-place entries multiply optimistically and recompute every lane
//! through [`min_chain`] when any source lane carries bit 31; the in-place
//! entries load [`SCREEN_LANES`] lanes of each operand into registers and
//! canonicalize them only when one carries it, before any store.

use super::avx2::addmod_avx2;
use super::sse42::{addmod_sse42, hsum_128_mod};
use super::{
    P, add_assign_avx2, add_assign_scalar_avx2, dot_product_avx2, mul_add_avx2, mul_assign_avx2,
    mul_elementwise_assign_avx2, mul_elementwise_avx2, mul_into_avx2, sub_assign_avx2,
    sub_assign_scalar_avx2,
};
use crate::field::Elem;
use crate::field::mersenne31::{self, Mersenne31};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Lanes per register group of the in-place multiplies: every operand
/// lane of a group is loaded and screened before the group's first store.
const SCREEN_LANES: usize = 4;

/// Whether any 32-bit lane of `seen` carries bit 31, the one bit outside
/// the `0..=p` operand range of [`mulmod`].
#[archmage::attune(v4)]
fn any_bit31(seen: __m512i) -> bool {
    _mm512_test_epi32_mask(seen, _mm512_set1_epi32(i32::MIN)) != 0
}

/// Canonicalize arbitrary raw `u32` lanes below `p` in two unconditional
/// subtract-and-min steps; every lane value fits `0..=2p + 1`
/// (`u32::MAX == 2p + 1`).
#[archmage::attune(v4)]
fn min_chain(x: __m512i, p: __m512i) -> __m512i {
    let u = _mm512_min_epu32(x, _mm512_sub_epi32(x, p));
    _mm512_min_epu32(u, _mm512_sub_epi32(u, p))
}

/// `a * b (mod p)` over sixteen 31-bit lanes (`0..=p` in, canonical out).
#[archmage::attune(v4)]
fn mulmod(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let a_even_dbl = _mm512_add_epi32(a, a);
    let a_odd_dbl = _mm512_srli_epi64::<31>(a);
    let b_odd = _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(b)));
    let even = _mm512_mul_epu32(a_even_dbl, b);
    let odd = _mm512_mul_epu32(a_odd_dbl, b_odd);
    // Lane `2i` takes a dword of the even product `i`, lane `2i + 1` the
    // same dword of the odd product `i`: the low dwords hold `2 * lo`, the
    // high dwords `hi`.
    let lo_dbl = _mm512_permutex2var_epi32(
        even,
        _mm512_setr_epi32(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30),
        odd,
    );
    let hi = _mm512_permutex2var_epi32(
        even,
        _mm512_setr_epi32(1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31),
        odd,
    );
    let lo = _mm512_srli_epi32::<1>(lo_dbl);
    let t = _mm512_add_epi32(lo, hi);
    _mm512_min_epu32(t, _mm512_sub_epi32(t, p))
}

/// The canonical broadcast of a raw coefficient or value word.
#[allow(clippy::cast_possible_wrap)]
#[archmage::attune(v4)]
fn broadcast(word: u32, p: __m512i) -> __m512i {
    min_chain(_mm512_set1_epi32(word as i32), p)
}

/// `dst += src (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::add_assign_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // Canonical operands sum to at most `2p - 2`: one final
        // subtract-and-min completes the reduction.
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain(_mm512_loadu_si512(src_lane), p);
        let sum = _mm512_add_epi32(d, s); // <= 2p - 2
        _mm512_storeu_si512(dst_lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
    }
    if !dst_tail.is_empty() {
        add_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst -= src (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::sub_assign_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // The unsigned min of the wrapping difference and its `+p` fixup is
        // already canonical for canonical operands.
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain(_mm512_loadu_si512(src_lane), p);
        let diff = _mm512_sub_epi32(d, s); // wraps iff negative
        _mm512_storeu_si512(dst_lane, _mm512_min_epu32(diff, _mm512_add_epi32(diff, p)));
    }
    if !dst_tail.is_empty() {
        sub_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst += coeff * src (mod p)`, Mersenne31, AVX-512.
///
/// A zero coefficient leaves `dst` untouched, mirroring the portable
/// reference. Every input lane bit pattern is legal: a register group whose
/// lanes all have bit 31 clear multiplies as loaded, any other group and
/// the lanes past the last whole group canonicalize first, and every stored
/// lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_add_avx512", dst.len(), 4);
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
    let p = _mm512_set1_epi32(P);
    let cred = _mm512_set1_epi32(c as i32);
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
            let sum = _mm512_add_epi32(*dv, mulmod(cred, *sv, p)); // <= 2p - 1
            _mm512_storeu_si512(dst_lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
        }
    }
    for (dst_lane, src_lane) in dst_rest.iter_mut().zip(src_rest) {
        let prod = mulmod(cred, min_chain(_mm512_loadu_si512(src_lane), p), p);
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let sum = _mm512_add_epi32(d, prod); // <= 2p - 1
        _mm512_storeu_si512(dst_lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
    }
    if !dst_tail.is_empty() {
        mul_add_avx2(token.v3(), dst_tail, coeff, src_tail);
    }
}

/// `dst *= coeff (mod p)`, Mersenne31, AVX-512.
///
/// Every input lane bit pattern is legal: a register group whose lanes all
/// have bit 31 clear multiplies as loaded, any other group and the lanes
/// past the last whole group canonicalize first, and every stored lane is
/// canonical.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u32) {
    check_elem_multiple("mersenne31::mul_assign_avx512", dst.len(), 4);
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
    let p = _mm512_set1_epi32(P);
    let cred = _mm512_set1_epi32(c as i32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (dst_groups, dst_rest) = dst_lanes.as_chunks_mut::<SCREEN_LANES>();
    for dst_group in dst_groups.iter_mut() {
        let mut d = [_mm512_setzero_si512(); SCREEN_LANES];
        let mut seen = _mm512_setzero_si512();
        for (dv, dst_lane) in d.iter_mut().zip(&*dst_group) {
            *dv = _mm512_loadu_si512(dst_lane);
            seen = _mm512_or_si512(seen, *dv);
        }
        if any_bit31(seen) {
            for v in &mut d {
                *v = min_chain(*v, p);
            }
        }
        for (dst_lane, dv) in dst_group.iter_mut().zip(&d) {
            _mm512_storeu_si512(dst_lane, mulmod(cred, *dv, p));
        }
    }
    for dst_lane in dst_rest.iter_mut() {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, mulmod(cred, d, p));
    }
    if !dst_tail.is_empty() {
        mul_assign_avx2(token.v3(), dst_tail, coeff);
    }
}

/// `dst = coeff * src (mod p)`, Mersenne31, AVX-512.
///
/// Every input lane bit pattern is legal: the first pass multiplies the
/// lanes as loaded, a second pass recomputes every lane from
/// canonicalized loads when any source lane has bit 31 set, and every
/// stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_into_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let cred = broadcast(coeff, p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    let mut seen = _mm512_setzero_si512();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm512_loadu_si512(src_lane);
        seen = _mm512_or_si512(seen, s);
        _mm512_storeu_si512(dst_lane, mulmod(cred, s, p));
    }
    // The destination is write-only and never aliases the source, so the
    // recomputing pass reads the same source lanes.
    if any_bit31(seen) {
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = min_chain(_mm512_loadu_si512(src_lane), p);
            _mm512_storeu_si512(dst_lane, mulmod(cred, s, p));
        }
    }
    if !dst_tail.is_empty() {
        mul_into_avx2(token.v3(), dst_tail, coeff, src_tail);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)`, Mersenne31, AVX-512.
///
/// Every input lane bit pattern is legal: the first pass multiplies the
/// lanes as loaded, a second pass recomputes every lane from
/// canonicalized loads when any source lane has bit 31 set, and every
/// stored lane is canonical.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "mersenne31::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    let mut seen = _mm512_setzero_si512();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm512_loadu_si512(a_lane);
        let vb = _mm512_loadu_si512(b_lane);
        seen = _mm512_or_si512(seen, _mm512_or_si512(va, vb));
        _mm512_storeu_si512(dst_lane, mulmod(va, vb, p));
    }
    // The destination is write-only and never aliases a source, so the
    // recomputing pass reads the same source lanes.
    if any_bit31(seen) {
        for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let va = min_chain(_mm512_loadu_si512(a_lane), p);
            let vb = min_chain(_mm512_loadu_si512(b_lane), p);
            _mm512_storeu_si512(dst_lane, mulmod(va, vb, p));
        }
    }
    if !dst_tail.is_empty() {
        mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Mersenne31, AVX-512.
///
/// Every input lane bit pattern is legal: a register group whose lanes all
/// have bit 31 clear multiplies as loaded, any other group and the lanes
/// past the last whole group canonicalize first, and every stored lane is
/// canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_assign_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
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
            _mm512_storeu_si512(dst_lane, mulmod(*dv, *sv, p));
        }
    }
    for (dst_lane, src_lane) in dst_rest.iter_mut().zip(src_rest) {
        let vd = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let vs = min_chain(_mm512_loadu_si512(src_lane), p);
        _mm512_storeu_si512(dst_lane, mulmod(vd, vs, p));
    }
    if !dst_tail.is_empty() {
        mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `(a + b) mod p` for canonical `0..p` inputs over sixteen lanes.
#[inline]
#[archmage::attune(v4)]
fn addmod_avx512(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let sum = _mm512_add_epi32(a, b);
    _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p))
}

/// Inner product `sum(a[i] * b[i]) (mod p)`, Mersenne31, AVX-512.
///
/// Every input lane bit pattern is legal; output is canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(token: archmage::X64V4Token, a: &[u8], b: &[u8]) -> u32 {
    check_equal("mersenne31::dot_product_avx512", "a", a.len(), "b", b.len());
    check_elem_multiple("mersenne31::dot_product_avx512", a.len(), 4);
    if a.len() < 64 {
        return dot_product_avx2(token.v3(), a, b);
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
        acc0 = addmod_avx512(acc0, mulmod(va0, vb0, p), p);
        acc1 = addmod_avx512(acc1, mulmod(va1, vb1, p), p);
    }
    let mut acc = addmod_avx512(acc0, acc1, p);
    let (a_lanes, a_tail) = a_rest.as_chunks::<64>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<64>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let mut va = _mm512_loadu_si512(a_lane);
        let mut vb = _mm512_loadu_si512(b_lane);
        if any_bit31(_mm512_or_si512(va, vb)) {
            va = min_chain(va, p);
            vb = min_chain(vb, p);
        }
        acc = addmod_avx512(acc, mulmod(va, vb, p), p);
    }
    let p256 = _mm512_castsi512_si256(p);
    let half256 = addmod_avx2(
        _mm512_castsi512_si256(acc),
        _mm512_extracti64x4_epi64::<1>(acc),
        p256,
    );
    let p128 = _mm256_castsi256_si128(p256);
    let half128 = addmod_sse42(
        _mm256_castsi256_si128(half256),
        _mm256_extracti128_si256::<1>(half256),
        p128,
    );
    let vec_sum = hsum_128_mod(half128, p128);
    if a_tail.is_empty() {
        vec_sum
    } else {
        let tail_sum = dot_product_avx2(token.v3(), a_tail, b_tail);
        let total = u64::from(vec_sum) + u64::from(tail_sum);
        let p64 = u64::from(mersenne31::MODULUS);
        (if total >= p64 { total - p64 } else { total }) as u32
    }
}

/// `dst[i] += value (mod p)`, Mersenne31, AVX-512. The raw `value` word is
/// canonicalized once on entry. The destination lanes canonicalize on
/// load; the canonical sum reduces with one subtract-and-min.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::add_assign_scalar_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let svec = _mm512_set1_epi32(Elem::<Mersenne31>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let sum = _mm512_add_epi32(d, svec); // <= 2p - 2
        _mm512_storeu_si512(dst_lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
    }
    if !dst_tail.is_empty() {
        add_assign_scalar_avx2(token.v3(), dst_tail, value);
    }
}

/// `dst[i] -= value (mod p)`, Mersenne31, AVX-512. The raw `value` word is
/// canonicalized once on entry. The destination lanes canonicalize on
/// load; the canonical difference is canonical after one unsigned min with
/// its `+p` fixup.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::sub_assign_scalar_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let svec = _mm512_set1_epi32(Elem::<Mersenne31>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let diff = _mm512_sub_epi32(d, svec); // wraps iff negative
        _mm512_storeu_si512(dst_lane, _mm512_min_epu32(diff, _mm512_add_epi32(diff, p)));
    }
    if !dst_tail.is_empty() {
        sub_assign_scalar_avx2(token.v3(), dst_tail, value);
    }
}

// ---------------------------------------------------------------------------
// Multi-row gather and matrix kernels
// ---------------------------------------------------------------------------

const TERM_BLOCK_GATHER: usize = 32;
const TERM_BLOCK_MATRIX: usize = 16;

/// `a * c (mod p)` using pre-doubled source limbs and a broadcast canonical
/// coefficient `cvec` (`0..p`), eliminating `movehdup` and hoisting the
/// source prep and permute index vectors across output rows.
#[inline]
#[archmage::attune(v4)]
fn mulmod_prepared(
    x_even_dbl: __m512i,
    x_odd_dbl: __m512i,
    cvec: __m512i,
    p: __m512i,
    idx_lo: __m512i,
    idx_hi: __m512i,
) -> __m512i {
    let even = _mm512_mul_epu32(x_even_dbl, cvec);
    let odd = _mm512_mul_epu32(x_odd_dbl, cvec);
    let lo_dbl = _mm512_permutex2var_epi32(even, idx_lo, odd);
    let hi = _mm512_permutex2var_epi32(even, idx_hi, odd);
    let lo = _mm512_srli_epi32::<1>(lo_dbl);
    let t = _mm512_add_epi32(lo, hi);
    _mm512_min_epu32(t, _mm512_sub_epi32(t, p))
}

/// Fused gather accumulation: `dst += sum_t coeffs[t] * srcs[t] (mod p)`,
/// AVX-512.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every slice has equal
/// whole-element length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gather_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    gather_impl_avx512::<false>(dst, coeffs, srcs, token);
}

/// Fused gather overwrite: `dst = sum_t coeffs[t] * srcs[t] (mod p)`,
/// AVX-512.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every slice has equal
/// whole-element length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gather_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    gather_impl_avx512::<true>(dst, coeffs, srcs, token);
}

#[archmage::attune(wrap, import_intrinsics)]
fn gather_impl_avx512<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
    token: archmage::X64V4Token,
) {
    check_elem_multiple("mersenne31::gather_avx512", dst.len(), 4);
    assert_eq!(coeffs.len(), srcs.len());
    for &src in srcs {
        assert_eq!(src.len(), dst.len());
    }
    if dst.is_empty() {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            dst.fill(0);
        }
        return;
    }
    if coeffs.iter().all(|c| mersenne31::reduce(c.to_raw()) == 0) {
        if OVERWRITE {
            dst.fill(0);
        }
        return;
    }
    let full = dst.len() / 64 * 64;
    if full > 0 {
        gather_body_avx512::<OVERWRITE>(&mut dst[..full], coeffs, srcs);
    }
    if full < dst.len() {
        let tail = &mut dst[full..];
        if OVERWRITE {
            tail.fill(0);
        }
        let v3 = token.v3();
        for (&coeff, &src) in coeffs.iter().zip(srcs) {
            let raw = mersenne31::reduce(coeff.to_raw());
            if raw != 0 {
                mul_add_avx2(v3, tail, raw, &src[full..]);
            }
        }
    }
}

#[archmage::attune(v4, import_intrinsics)]
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
fn gather_body_avx512<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    let p = _mm512_set1_epi32(P);
    let idx_lo = _mm512_setr_epi32(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30);
    let idx_hi = _mm512_setr_epi32(1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31);
    let full = dst.len();
    let full4 = full / 256 * 256;
    let mut first_block = true;
    for block in (0..srcs.len()).step_by(TERM_BLOCK_GATHER) {
        let end = (block + TERM_BLOCK_GATHER).min(srcs.len());
        let mut term_raw = [0u32; TERM_BLOCK_GATHER];
        let mut term_cvec = [_mm512_setzero_si512(); TERM_BLOCK_GATHER];
        let mut term_src: [&[u8]; TERM_BLOCK_GATHER] = [&[]; TERM_BLOCK_GATHER];
        let mut active = 0usize;
        for (&coeff, &src) in coeffs[block..end].iter().zip(&srcs[block..end]) {
            let raw = mersenne31::reduce(coeff.to_raw());
            if raw != 0 {
                term_raw[active] = raw;
                term_cvec[active] = _mm512_set1_epi32(raw as i32);
                term_src[active] = src;
                active += 1;
            }
        }
        if active == 0 {
            continue;
        }
        let overwrite_block = OVERWRITE && first_block;
        let load_canon = !OVERWRITE && first_block;
        first_block = false;
        for offset in (0..full4).step_by(256) {
            let (mut acc0, mut acc1, mut acc2, mut acc3) = if overwrite_block {
                let z = _mm512_setzero_si512();
                (z, z, z, z)
            } else {
                let (lanes, _) = dst[offset..offset + 256].as_chunks::<64>();
                let a0 = _mm512_loadu_si512(&lanes[0]);
                let a1 = _mm512_loadu_si512(&lanes[1]);
                let a2 = _mm512_loadu_si512(&lanes[2]);
                let a3 = _mm512_loadu_si512(&lanes[3]);
                if load_canon {
                    (
                        min_chain(a0, p),
                        min_chain(a1, p),
                        min_chain(a2, p),
                        min_chain(a3, p),
                    )
                } else {
                    (a0, a1, a2, a3)
                }
            };
            for t in 0..active {
                let raw = term_raw[t];
                let cvec = term_cvec[t];
                let (lanes, _) = term_src[t][offset..offset + 256].as_chunks::<64>();
                let mut x0 = _mm512_loadu_si512(&lanes[0]);
                let mut x1 = _mm512_loadu_si512(&lanes[1]);
                let mut x2 = _mm512_loadu_si512(&lanes[2]);
                let mut x3 = _mm512_loadu_si512(&lanes[3]);
                let seen = _mm512_or_si512(_mm512_or_si512(x0, x1), _mm512_or_si512(x2, x3));
                if any_bit31(seen) {
                    x0 = min_chain(x0, p);
                    x1 = min_chain(x1, p);
                    x2 = min_chain(x2, p);
                    x3 = min_chain(x3, p);
                }
                if raw == 1 {
                    x0 = _mm512_min_epu32(x0, _mm512_sub_epi32(x0, p));
                    x1 = _mm512_min_epu32(x1, _mm512_sub_epi32(x1, p));
                    x2 = _mm512_min_epu32(x2, _mm512_sub_epi32(x2, p));
                    x3 = _mm512_min_epu32(x3, _mm512_sub_epi32(x3, p));
                } else {
                    x0 = mulmod_prepared(
                        _mm512_add_epi32(x0, x0),
                        _mm512_srli_epi64::<31>(x0),
                        cvec,
                        p,
                        idx_lo,
                        idx_hi,
                    );
                    x1 = mulmod_prepared(
                        _mm512_add_epi32(x1, x1),
                        _mm512_srli_epi64::<31>(x1),
                        cvec,
                        p,
                        idx_lo,
                        idx_hi,
                    );
                    x2 = mulmod_prepared(
                        _mm512_add_epi32(x2, x2),
                        _mm512_srli_epi64::<31>(x2),
                        cvec,
                        p,
                        idx_lo,
                        idx_hi,
                    );
                    x3 = mulmod_prepared(
                        _mm512_add_epi32(x3, x3),
                        _mm512_srli_epi64::<31>(x3),
                        cvec,
                        p,
                        idx_lo,
                        idx_hi,
                    );
                }
                acc0 = addmod_avx512(acc0, x0, p);
                acc1 = addmod_avx512(acc1, x1, p);
                acc2 = addmod_avx512(acc2, x2, p);
                acc3 = addmod_avx512(acc3, x3, p);
            }
            let (lanes, _) = dst[offset..offset + 256].as_chunks_mut::<64>();
            _mm512_storeu_si512(&mut lanes[0], acc0);
            _mm512_storeu_si512(&mut lanes[1], acc1);
            _mm512_storeu_si512(&mut lanes[2], acc2);
            _mm512_storeu_si512(&mut lanes[3], acc3);
        }
        for offset in (full4..full).step_by(64) {
            let lane: &[u8; 64] = dst[offset..offset + 64].try_into().expect("64-byte lane");
            let mut acc = if overwrite_block {
                _mm512_setzero_si512()
            } else if load_canon {
                min_chain(_mm512_loadu_si512(lane), p)
            } else {
                _mm512_loadu_si512(lane)
            };
            for t in 0..active {
                let raw = term_raw[t];
                let cvec = term_cvec[t];
                let s: &[u8; 64] = term_src[t][offset..offset + 64]
                    .try_into()
                    .expect("64-byte lane");
                let mut x = _mm512_loadu_si512(s);
                if any_bit31(x) {
                    x = min_chain(x, p);
                }
                let prod = if raw == 1 {
                    _mm512_min_epu32(x, _mm512_sub_epi32(x, p))
                } else {
                    mulmod_prepared(
                        _mm512_add_epi32(x, x),
                        _mm512_srli_epi64::<31>(x),
                        cvec,
                        p,
                        idx_lo,
                        idx_hi,
                    )
                };
                acc = addmod_avx512(acc, prod, p);
            }
            let lane: &mut [u8; 64] = (&mut dst[offset..offset + 64])
                .try_into()
                .expect("64-byte lane");
            _mm512_storeu_si512(lane, acc);
        }
    }
}

/// Fused matrix accumulation into contiguous rows:
/// `rows[j] += sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_avx512(
    token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx512::<false>(rows, row_len, nrows, coeffs, srcs, token);
}

/// Fused matrix overwrite into contiguous rows:
/// `rows[j] = sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_avx512(
    token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx512::<true>(rows, row_len, nrows, coeffs, srcs, token);
}

#[archmage::attune(wrap, import_intrinsics)]
fn matrix_contiguous_impl_avx512<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
    token: archmage::X64V4Token,
) {
    check_elem_multiple("mersenne31::matrix_avx512", row_len, 4);
    let used = nrows
        .checked_mul(row_len)
        .expect("mersenne31::matrix_avx512: row geometry overflows");
    assert!(rows.len() >= used);
    for &src in srcs {
        assert_eq!(src.len(), row_len);
    }
    assert_eq!(coeffs.len(), srcs.len() * nrows);
    if nrows == 0 || row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let v3 = token.v3();
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let mut group: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx512::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        first += 4;
    }
    if first + 2 <= nrows {
        let mut group: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx512::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        first += 2;
    }
    if first < nrows {
        let mut group: [&mut [u8]; 1] = [iter.next().expect("checked rows")];
        matrix_group_avx512::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
    }
}

/// Fused matrix accumulation into independent row slices:
/// `dsts[j] += sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_avx512(
    token: archmage::X64V4Token,
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx512::<false>(dsts, coeffs, srcs, token);
}

/// Fused matrix overwrite into independent row slices:
/// `dsts[j] = sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_avx512(
    token: archmage::X64V4Token,
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx512::<true>(dsts, coeffs, srcs, token);
}

#[archmage::attune(wrap, import_intrinsics)]
fn matrix_rows_impl_avx512<const OVERWRITE: bool>(
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
    token: archmage::X64V4Token,
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    let row_len = dsts[0].len();
    check_elem_multiple("mersenne31::matrix_rows_avx512", row_len, 4);
    for dst in dsts.iter() {
        assert_eq!(dst.len(), row_len);
    }
    for &src in srcs {
        assert_eq!(src.len(), row_len);
    }
    assert_eq!(coeffs.len(), srcs.len() * nrows);
    if row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
        }
        return;
    }
    let v3 = token.v3();
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        let mut group: [&mut [u8]; 4] = [r0, r1, r2, r3];
        matrix_group_avx512::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        let mut group: [&mut [u8]; 2] = [r0, r1];
        matrix_group_avx512::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        let mut group: [&mut [u8]; 1] = [r0];
        matrix_group_avx512::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
    }
}

fn matrix_group_tail<const N: usize, const OVERWRITE: bool>(
    rows: &mut [&mut [u8]; N],
    first: usize,
    nrows: usize,
    row_len: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
    v3: archmage::X64V3Token,
) {
    let full = row_len / 64 * 64;
    if full >= row_len {
        return;
    }
    for (k, row) in rows.iter_mut().enumerate() {
        let tail = &mut row[full..];
        if OVERWRITE {
            tail.fill(0);
        }
        for (term, &src) in srcs.iter().enumerate() {
            let raw = mersenne31::reduce(coeffs[term * nrows + first + k].to_raw());
            if raw != 0 {
                mul_add_avx2(v3, tail, raw, &src[full..]);
            }
        }
    }
}

#[archmage::attune(v4, import_intrinsics)]
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
fn matrix_group_avx512<const N: usize, const OVERWRITE: bool>(
    rows: &mut [&mut [u8]; N],
    first: usize,
    nrows: usize,
    row_len: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    let full = row_len / 64 * 64;
    if full == 0 {
        return;
    }
    let full2 = row_len / 128 * 128;
    let active_rows: [bool; N] = if OVERWRITE {
        [true; N]
    } else {
        core::array::from_fn(|k| {
            (0..srcs.len()).any(|t| mersenne31::reduce(coeffs[t * nrows + first + k].to_raw()) != 0)
        })
    };
    if !OVERWRITE && !active_rows.iter().any(|&a| a) {
        return;
    }
    let p = _mm512_set1_epi32(P);
    let idx_lo = _mm512_setr_epi32(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30);
    let idx_hi = _mm512_setr_epi32(1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31);
    let mut first_block = true;
    for block in (0..srcs.len()).step_by(TERM_BLOCK_MATRIX) {
        let count = (srcs.len() - block).min(TERM_BLOCK_MATRIX);
        let mut term_raw = [[0u32; N]; TERM_BLOCK_MATRIX];
        let mut term_cvec = [[_mm512_setzero_si512(); N]; TERM_BLOCK_MATRIX];
        let mut term_src: [&[u8]; TERM_BLOCK_MATRIX] = [&[]; TERM_BLOCK_MATRIX];
        let mut active_terms = 0usize;
        for (term, &src) in srcs[block..block + count].iter().enumerate() {
            let base = (block + term) * nrows + first;
            let mut any_nz = false;
            let mut raws = [0u32; N];
            let mut cvecs = [_mm512_setzero_si512(); N];
            for k in 0..N {
                let raw = mersenne31::reduce(coeffs[base + k].to_raw());
                if raw != 0 {
                    any_nz = true;
                    raws[k] = raw;
                    cvecs[k] = _mm512_set1_epi32(raw as i32);
                }
            }
            if any_nz {
                term_raw[active_terms] = raws;
                term_cvec[active_terms] = cvecs;
                term_src[active_terms] = src;
                active_terms += 1;
            }
        }
        if active_terms == 0 {
            continue;
        }
        let overwrite_block = OVERWRITE && first_block;
        let load_canon = !OVERWRITE && first_block;
        first_block = false;
        for offset in (0..full2).step_by(128) {
            let mut acc0: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    if !active_rows[k] {
                        return _mm512_setzero_si512();
                    }
                    let lane: &[u8; 64] = rows[k][offset..offset + 64]
                        .try_into()
                        .expect("64-byte lane");
                    let v = _mm512_loadu_si512(lane);
                    if load_canon { min_chain(v, p) } else { v }
                })
            };
            let mut acc1: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    if !active_rows[k] {
                        return _mm512_setzero_si512();
                    }
                    let lane: &[u8; 64] = rows[k][offset + 64..offset + 128]
                        .try_into()
                        .expect("64-byte lane");
                    let v = _mm512_loadu_si512(lane);
                    if load_canon { min_chain(v, p) } else { v }
                })
            };
            for t in 0..active_terms {
                let (lanes, _) = term_src[t][offset..offset + 128].as_chunks::<64>();
                let mut x0 = _mm512_loadu_si512(&lanes[0]);
                let mut x1 = _mm512_loadu_si512(&lanes[1]);
                if any_bit31(_mm512_or_si512(x0, x1)) {
                    x0 = min_chain(x0, p);
                    x1 = min_chain(x1, p);
                }
                let x0_even_dbl = _mm512_add_epi32(x0, x0);
                let x0_odd_dbl = _mm512_srli_epi64::<31>(x0);
                let x1_even_dbl = _mm512_add_epi32(x1, x1);
                let x1_odd_dbl = _mm512_srli_epi64::<31>(x1);
                let raws = term_raw[t];
                let cvecs = term_cvec[t];
                for k in 0..N {
                    let raw = raws[k];
                    if raw == 0 {
                        continue;
                    }
                    let (p0, p1) = if raw == 1 {
                        (
                            _mm512_min_epu32(x0, _mm512_sub_epi32(x0, p)),
                            _mm512_min_epu32(x1, _mm512_sub_epi32(x1, p)),
                        )
                    } else {
                        (
                            mulmod_prepared(x0_even_dbl, x0_odd_dbl, cvecs[k], p, idx_lo, idx_hi),
                            mulmod_prepared(x1_even_dbl, x1_odd_dbl, cvecs[k], p, idx_lo, idx_hi),
                        )
                    };
                    acc0[k] = addmod_avx512(acc0[k], p0, p);
                    acc1[k] = addmod_avx512(acc1[k], p1, p);
                }
            }
            for k in 0..N {
                if !active_rows[k] {
                    continue;
                }
                let (s0, s1) = rows[k][offset..offset + 128].split_at_mut(64);
                let l0: &mut [u8; 64] = s0.try_into().expect("64-byte lane");
                let l1: &mut [u8; 64] = s1.try_into().expect("64-byte lane");
                _mm512_storeu_si512(l0, acc0[k]);
                _mm512_storeu_si512(l1, acc1[k]);
            }
        }
        for offset in (full2..full).step_by(64) {
            let mut acc: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    if !active_rows[k] {
                        return _mm512_setzero_si512();
                    }
                    let lane: &[u8; 64] = rows[k][offset..offset + 64]
                        .try_into()
                        .expect("64-byte lane");
                    let v = _mm512_loadu_si512(lane);
                    if load_canon { min_chain(v, p) } else { v }
                })
            };
            for t in 0..active_terms {
                let s: &[u8; 64] = term_src[t][offset..offset + 64]
                    .try_into()
                    .expect("64-byte lane");
                let mut x = _mm512_loadu_si512(s);
                if any_bit31(x) {
                    x = min_chain(x, p);
                }
                let x_even_dbl = _mm512_add_epi32(x, x);
                let x_odd_dbl = _mm512_srli_epi64::<31>(x);
                let raws = term_raw[t];
                let cvecs = term_cvec[t];
                for k in 0..N {
                    let raw = raws[k];
                    if raw == 0 {
                        continue;
                    }
                    let prod = if raw == 1 {
                        _mm512_min_epu32(x, _mm512_sub_epi32(x, p))
                    } else {
                        mulmod_prepared(x_even_dbl, x_odd_dbl, cvecs[k], p, idx_lo, idx_hi)
                    };
                    acc[k] = addmod_avx512(acc[k], prod, p);
                }
            }
            for k in 0..N {
                if !active_rows[k] {
                    continue;
                }
                let lane: &mut [u8; 64] = (&mut rows[k][offset..offset + 64])
                    .try_into()
                    .expect("64-byte lane");
                _mm512_storeu_si512(lane, acc[k]);
            }
        }
    }
    if OVERWRITE && first_block {
        for row in rows.iter_mut() {
            row[..full].fill(0);
        }
    }
}
