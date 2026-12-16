//! Goldilocks (`u64` lanes) SSE4.2 kernels.
//!
//! Two lanes per vector, same split-fold reduction as the AVX2 path but in
//! the unshifted domain with explicit `pcmpgtq` sign-flip compares. Serves
//! the `V2` backend: each entry is a safe capability-token function taking
//! an `X64V2Token` and validating its own geometry.

use super::{EPS, P, PM1};
use crate::field::Elem;
use crate::field::goldilocks::Goldilocks;
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::{prime, scalar};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Low-32-bit lane mask, used by the unshifted-domain fold.
const M32: i64 = 0xFFFF_FFFF;

/// Unsigned `a > b` over two 64-bit lanes, via a sign-bit flip.
#[archmage::attune(v2)]
fn gt_epu64(a: __m128i, b: __m128i) -> __m128i {
    let bias = _mm_set1_epi64x(i64::MIN);
    _mm_cmpgt_epi64(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias))
}

/// Canonicalize two raw `u64` lanes to `0..p` (one conditional subtract).
#[archmage::attune(v2)]
fn canon(x: __m128i, pcst: __m128i, pm1: __m128i) -> __m128i {
    let ge = gt_epu64(x, pm1);
    _mm_sub_epi64(x, _mm_and_si128(ge, pcst))
}

/// `a + b (mod p)` over two canonicalized `u64` lanes.
#[archmage::attune(v2)]
fn addmod(a: __m128i, b: __m128i, pcst: __m128i, pm1: __m128i, eps: __m128i) -> __m128i {
    let s = _mm_add_epi64(a, b);
    let carry = gt_epu64(a, s);
    let s = _mm_add_epi64(s, _mm_and_si128(carry, eps));
    let ge = gt_epu64(s, pm1);
    _mm_sub_epi64(s, _mm_and_si128(ge, pcst))
}

/// `a - b (mod p)` over two canonicalized `u64` lanes.
#[archmage::attune(v2)]
fn submod(a: __m128i, b: __m128i, pcst: __m128i, eps: __m128i) -> __m128i {
    let d = _mm_sub_epi64(a, b);
    let borrow = gt_epu64(b, a);
    let d = _mm_sub_epi64(d, _mm_and_si128(borrow, eps));
    let ge = gt_epu64(d, _mm_sub_epi64(pcst, _mm_set1_epi64x(1)));
    _mm_sub_epi64(d, _mm_and_si128(ge, pcst))
}

/// `a * b (mod p)` over two lanes: `vpmuludq` half-products, bignum
/// assembly, then the split fold in the unshifted domain.
#[archmage::attune(v2)]
fn mulmod(
    a: __m128i,
    b: __m128i,
    m32: __m128i,
    eps: __m128i,
    pcst: __m128i,
    pm1: __m128i,
) -> __m128i {
    let a_lo = _mm_and_si128(a, m32);
    let a_hi = _mm_srli_epi64(a, 32);
    let b_lo = _mm_and_si128(b, m32);
    let b_hi = _mm_srli_epi64(b, 32);
    let ll = _mm_mul_epu32(a_lo, b_lo);
    let lh = _mm_mul_epu32(a_lo, b_hi);
    let hl = _mm_mul_epu32(a_hi, b_lo);
    let hh = _mm_mul_epu32(a_hi, b_hi);
    let mid = _mm_add_epi64(
        _mm_srli_epi64(ll, 32),
        _mm_add_epi64(_mm_and_si128(lh, m32), _mm_and_si128(hl, m32)),
    );
    let c1 = _mm_and_si128(mid, m32);
    let carry1 = _mm_srli_epi64(mid, 32);
    let hi = _mm_add_epi64(
        _mm_add_epi64(_mm_srli_epi64(lh, 32), _mm_srli_epi64(hl, 32)),
        _mm_add_epi64(hh, carry1),
    );
    let lo = _mm_or_si128(_mm_and_si128(ll, m32), _mm_slli_epi64(c1, 32));
    let x_hi_hi = _mm_srli_epi64(hi, 32);
    let x_hi_lo = _mm_and_si128(hi, m32);
    let t0 = _mm_sub_epi64(lo, x_hi_hi);
    let borrow = gt_epu64(x_hi_hi, lo);
    let t0 = _mm_sub_epi64(t0, _mm_and_si128(borrow, eps));
    let t1 = _mm_mul_epu32(x_hi_lo, eps);
    let res = _mm_add_epi64(t0, t1);
    let carry = gt_epu64(t0, res);
    let res = _mm_add_epi64(res, _mm_and_si128(carry, eps));
    let ge = gt_epu64(res, pm1);
    _mm_sub_epi64(res, _mm_and_si128(ge, pcst))
}

/// `dst += src (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::add_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::add_assign_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        let s = canon(_mm_loadu_si128(src_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, addmod(d, s, pcst, pm1, eps));
    }
    prime::add_assign::<Goldilocks>(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::sub_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::sub_assign_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let eps = _mm_set1_epi64x(EPS);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, _mm_set1_epi64x(PM1));
        let s = canon(_mm_loadu_si128(src_lane), pcst, _mm_set1_epi64x(PM1));
        _mm_storeu_si128(dst_lane, submod(d, s, pcst, eps));
    }
    prime::sub_assign::<Goldilocks>(dst_tail, src_tail);
}

/// `dst += coeff * src (mod p)`, Goldilocks, SSE4.2.
///
/// A zero coefficient leaves `dst` untouched, mirroring the portable
/// reference. Every other lane is canonicalized on load, so every input
/// lane bit pattern is legal and every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_add_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_add_sse42", dst.len(), 8);
    // Reduce the raw word once; the zero check runs on the value, matching
    // the portable reference.
    let c = {
        let modulus = crate::field::goldilocks::MODULUS;
        if coeff >= modulus {
            coeff - modulus
        } else {
            coeff
        }
    };
    if c == 0 {
        return;
    }
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(c as i64);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm_loadu_si128(src_lane);
        let prod = mulmod(cvec, s, m32, eps, pcst, pm1);
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, addmod(d, prod, pcst, pm1, eps));
    }
    prime::mul_add::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(coeff), src_tail);
}

/// `dst *= coeff (mod p)`, Goldilocks, SSE4.2. `coeff` must be canonical.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u64) {
    check_elem_multiple("goldilocks::mul_assign_sse42", dst.len(), 8);
    // Reduce the raw word once; the unit check runs on the value, matching
    // the portable reference.
    let c = {
        let modulus = crate::field::goldilocks::MODULUS;
        if coeff >= modulus {
            coeff - modulus
        } else {
            coeff
        }
    };
    if c == 1 {
        return;
    }
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(c as i64);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = _mm_loadu_si128(&*dst_lane);
        _mm_storeu_si128(dst_lane, mulmod(cvec, d, m32, eps, pcst, pm1));
    }
    prime::mul_assign::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(coeff));
}

/// `dst[i] = a[i] * b[i] (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "goldilocks::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm_loadu_si128(a_lane);
        let vb = _mm_loadu_si128(b_lane);
        _mm_storeu_si128(dst_lane, mulmod(va, vb, m32, eps, pcst, pm1));
    }
    prime::mul_elementwise::<Goldilocks>(dst_tail, a_tail, b_tail);
}

/// `dst = coeff * src (mod p)`, Goldilocks, SSE4.2. `coeff` must be canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_into_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_into_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(coeff as i64);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm_loadu_si128(src_lane);
        _mm_storeu_si128(dst_lane, mulmod(cvec, s, m32, eps, pcst, pm1));
    }
    // Scalar tail.
    for (d, s) in dst_tail.chunks_exact_mut(8).zip(src_tail.chunks_exact(8)) {
        let v = Elem::<Goldilocks>::from_raw(coeff)
            * Elem::<Goldilocks>::from_raw(u64::from_le_bytes(s.try_into().unwrap()));
        d.copy_from_slice(&v.to_raw().to_le_bytes());
    }
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_assign_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = _mm_loadu_si128(&*dst_lane);
        let s = _mm_loadu_si128(src_lane);
        _mm_storeu_si128(dst_lane, mulmod(d, s, m32, eps, pcst, pm1));
    }
    scalar::mul_elementwise_assign::<Goldilocks>(dst_tail, src_tail);
}

/// Inner product `sum(a[i] * b[i]) (mod p)`, Goldilocks, SSE4.2.
///
/// Every input lane bit pattern is legal; output is canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding, clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_sse42(_token: archmage::X64V2Token, a: &[u8], b: &[u8]) -> u64 {
    check_equal("goldilocks::dot_product_sse42", "a", a.len(), "b", b.len());
    check_elem_multiple("goldilocks::dot_product_sse42", a.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (a_pairs, a_rest) = a.as_chunks::<32>();
    let (b_pairs, b_rest) = b.as_chunks::<32>();
    for (a_pair, b_pair) in a_pairs.iter().zip(b_pairs) {
        let (a_lanes, _) = a_pair.as_chunks::<16>();
        let (b_lanes, _) = b_pair.as_chunks::<16>();
        let p0 = mulmod(
            _mm_loadu_si128(&a_lanes[0]),
            _mm_loadu_si128(&b_lanes[0]),
            m32,
            eps,
            pcst,
            pm1,
        );
        acc0 = addmod(acc0, p0, pcst, pm1, eps);
        let p1 = mulmod(
            _mm_loadu_si128(&a_lanes[1]),
            _mm_loadu_si128(&b_lanes[1]),
            m32,
            eps,
            pcst,
            pm1,
        );
        acc1 = addmod(acc1, p1, pcst, pm1, eps);
    }
    let mut acc = addmod(acc0, acc1, pcst, pm1, eps);
    let (a_lanes, a_tail) = a_rest.as_chunks::<16>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<16>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let prod = mulmod(
            _mm_loadu_si128(a_lane),
            _mm_loadu_si128(b_lane),
            m32,
            eps,
            pcst,
            pm1,
        );
        acc = addmod(acc, prod, pcst, pm1, eps);
    }
    let mut lanes = [0u8; 16];
    _mm_storeu_si128(&mut lanes, acc);
    let mut sum = u128::from(u64::from_le_bytes(lanes[..8].try_into().unwrap()))
        + u128::from(u64::from_le_bytes(lanes[8..].try_into().unwrap()));
    sum += u128::from(scalar::dot_product::<Goldilocks>(a_tail, b_tail).to_raw());
    (sum % u128::from(crate::field::goldilocks::MODULUS)) as u64
}

/// `dst[i] += value (mod p)`, Goldilocks, SSE4.2. The raw `value` word is
/// canonicalized once on entry.
///
/// The destination lanes are canonicalized on load; the broadcast value is
/// used as given.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::add_assign_scalar_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    // The broadcast value is loop-invariant: canonicalize the raw word once.
    let svec = _mm_set1_epi64x(Elem::<Goldilocks>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, addmod(d, svec, pcst, pm1, eps));
    }
    prime::add_assign_scalar::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(value));
}

/// `dst[i] -= value (mod p)`, Goldilocks, SSE4.2. The raw `value` word is
/// canonicalized once on entry.
///
/// The destination lanes are canonicalized on load; the broadcast value is
/// used as given.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::sub_assign_scalar_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let svec = _mm_set1_epi64x(Elem::<Goldilocks>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, submod(d, svec, pcst, eps));
    }
    prime::sub_assign_scalar::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(value));
}

/// Whether every raw `u64` lane is zero modulo `p`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_zero_sse42(_token: archmage::X64V2Token, row: &[u8]) -> bool {
    check_elem_multiple("goldilocks::is_zero_sse42", row.len(), 8);
    let (lanes, rest) = row.as_chunks::<16>();
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    for lane in lanes {
        if _mm_movemask_epi8(_mm_cmpeq_epi64(
            canon(_mm_loadu_si128(lane), pcst, pm1),
            _mm_setzero_si128(),
        )) != 0xFFFF
        {
            return false;
        }
    }
    crate::kernel::fallback::is_zero::<Goldilocks>(rest)
}

/// Whether corresponding raw lanes are equal modulo `p`, SSE4.2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_equal_sse42(_token: archmage::X64V2Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "goldilocks::is_equal_sse42",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("goldilocks::is_equal_sse42", left.len(), 8);
    let (left_lanes, left_rest) = left.as_chunks::<16>();
    let (right_lanes, right_rest) = right.as_chunks::<16>();
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = canon(_mm_loadu_si128(left_lane), pcst, pm1);
        let b = canon(_mm_loadu_si128(right_lane), pcst, pm1);
        if _mm_movemask_epi8(_mm_cmpeq_epi64(a, b)) != 0xFFFF {
            return false;
        }
    }
    crate::kernel::fallback::is_equal::<Goldilocks>(left_rest, right_rest)
}

/// Canonicalize raw `u64` lanes in place, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn canonicalize_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8]) {
    check_elem_multiple("goldilocks::canonicalize_assign_sse42", dst.len(), 8);
    let (lanes, rest) = dst.as_chunks_mut::<16>();
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    for lane in lanes {
        _mm_storeu_si128(lane, canon(_mm_loadu_si128(&*lane), pcst, pm1));
    }
    crate::kernel::fallback::canonicalize_assign::<Goldilocks>(rest);
}
