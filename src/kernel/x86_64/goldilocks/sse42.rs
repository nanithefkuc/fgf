//! Goldilocks (`u64` lanes) SSE4.2 kernels (`X64V2Token`).

use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::{
    EPS, P, PM1, TwiddleKind, canon_u64, radix2_to_butterfly, tail_add_assign, tail_add_scalar,
    tail_butterfly, tail_canonicalize_assign, tail_is_equal, tail_is_zero, tail_mul_add,
    tail_mul_assign, tail_mul_elementwise, tail_mul_elementwise_assign, tail_mul_into,
    tail_sub_assign, tail_sub_into, tail_sub_scalar, twiddle_kind,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Low-32-bit lane mask for the unshifted-domain split fold.
const M32: i64 = 0xFFFF_FFFF;

#[archmage::rite(v2)]
fn gt_epu64(a: __m128i, b: __m128i) -> __m128i {
    let bias = _mm_set1_epi64x(i64::MIN);
    _mm_cmpgt_epi64(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias))
}

#[archmage::rite(v2)]
fn canon(x: __m128i, pcst: __m128i, pm1: __m128i) -> __m128i {
    let ge = gt_epu64(x, pm1);
    _mm_sub_epi64(x, _mm_and_si128(ge, pcst))
}

#[archmage::rite(v2)]
fn addmod(a: __m128i, b: __m128i, pcst: __m128i, pm1: __m128i, eps: __m128i) -> __m128i {
    let s = _mm_add_epi64(a, b);
    let carry = gt_epu64(a, s);
    let s = _mm_add_epi64(s, _mm_and_si128(carry, eps));
    canon(s, pcst, pm1)
}

#[archmage::rite(v2)]
fn submod(a: __m128i, b: __m128i, eps: __m128i) -> __m128i {
    let d = _mm_sub_epi64(a, b);
    let borrow = gt_epu64(b, a);
    _mm_sub_epi64(d, _mm_and_si128(borrow, eps))
}

#[archmage::rite(v2)]
fn fold_wide(
    hi: __m128i,
    lo: __m128i,
    m32: __m128i,
    eps: __m128i,
    pcst: __m128i,
    pm1: __m128i,
) -> __m128i {
    let x_hi_hi = _mm_srli_epi64::<32>(hi);
    let x_hi_lo = _mm_and_si128(hi, m32);
    let t0 = _mm_sub_epi64(lo, x_hi_hi);
    let borrow = gt_epu64(x_hi_hi, lo);
    let t0 = _mm_sub_epi64(t0, _mm_and_si128(borrow, eps));
    let t1 = _mm_mul_epu32(x_hi_lo, eps);
    let res = _mm_add_epi64(t0, t1);
    let carry = gt_epu64(t0, res);
    let res = _mm_add_epi64(res, _mm_and_si128(carry, eps));
    canon(res, pcst, pm1)
}

#[archmage::rite(v2)]
fn mulmod(
    a: __m128i,
    b: __m128i,
    m32: __m128i,
    eps: __m128i,
    pcst: __m128i,
    pm1: __m128i,
) -> __m128i {
    let a_lo = _mm_and_si128(a, m32);
    let a_hi = _mm_srli_epi64::<32>(a);
    let b_lo = _mm_and_si128(b, m32);
    let b_hi = _mm_srli_epi64::<32>(b);
    let ll = _mm_mul_epu32(a_lo, b_lo);
    let lh = _mm_mul_epu32(a_lo, b_hi);
    let hl = _mm_mul_epu32(a_hi, b_lo);
    let hh = _mm_mul_epu32(a_hi, b_hi);
    let mid = _mm_add_epi64(
        _mm_srli_epi64::<32>(ll),
        _mm_add_epi64(_mm_and_si128(lh, m32), _mm_and_si128(hl, m32)),
    );
    let c1 = _mm_and_si128(mid, m32);
    let carry1 = _mm_srli_epi64::<32>(mid);
    let hi = _mm_add_epi64(
        _mm_add_epi64(_mm_srli_epi64::<32>(lh), _mm_srli_epi64::<32>(hl)),
        _mm_add_epi64(hh, carry1),
    );
    let lo = _mm_or_si128(_mm_and_si128(ll, m32), _mm_slli_epi64::<32>(c1));
    fold_wide(hi, lo, m32, eps, pcst, pm1)
}

#[archmage::rite(v2)]
fn shift_fold(
    v: __m128i,
    k: u32,
    m32: __m128i,
    eps: __m128i,
    pcst: __m128i,
    pm1: __m128i,
) -> __m128i {
    let kvec = _mm_cvtsi32_si128(k.cast_signed());
    let nkvec = _mm_cvtsi32_si128((64 - k).cast_signed());
    let hi = _mm_srl_epi64(v, nkvec);
    let lo = _mm_sll_epi64(v, kvec);
    fold_wide(hi, lo, m32, eps, pcst, pm1)
}

#[archmage::rite(v2)]
#[allow(clippy::too_many_arguments)]
fn butterfly_lanes(
    u_raw: __m128i,
    v_raw: __m128i,
    dir: ButterflyDir,
    kind: TwiddleKind,
    cvec: __m128i,
    m32: __m128i,
    eps: __m128i,
    pcst: __m128i,
    pm1: __m128i,
) -> (__m128i, __m128i) {
    let u = canon(u_raw, pcst, pm1);
    match dir {
        ButterflyDir::Dit => match kind {
            TwiddleKind::Zero => (u, u),
            TwiddleKind::Unit => {
                let w = canon(v_raw, pcst, pm1);
                (addmod(u, w, pcst, pm1, eps), submod(u, w, eps))
            }
            TwiddleKind::NegUnit => {
                let w = canon(v_raw, pcst, pm1);
                (submod(u, w, eps), addmod(u, w, pcst, pm1, eps))
            }
            TwiddleKind::Shift(k) => {
                let w = shift_fold(v_raw, k, m32, eps, pcst, pm1);
                (addmod(u, w, pcst, pm1, eps), submod(u, w, eps))
            }
            TwiddleKind::NegShift(k) => {
                let w = shift_fold(v_raw, k, m32, eps, pcst, pm1);
                (submod(u, w, eps), addmod(u, w, pcst, pm1, eps))
            }
            TwiddleKind::Generic => {
                let w = mulmod(cvec, v_raw, m32, eps, pcst, pm1);
                (addmod(u, w, pcst, pm1, eps), submod(u, w, eps))
            }
        },
        ButterflyDir::Dif => {
            let v = canon(v_raw, pcst, pm1);
            let sum = addmod(u, v, pcst, pm1, eps);
            match kind {
                TwiddleKind::Zero => (sum, _mm_setzero_si128()),
                TwiddleKind::Unit => (sum, submod(u, v, eps)),
                TwiddleKind::NegUnit => (sum, submod(v, u, eps)),
                TwiddleKind::Shift(k) => {
                    let diff = submod(u, v, eps);
                    (sum, shift_fold(diff, k, m32, eps, pcst, pm1))
                }
                TwiddleKind::NegShift(k) => {
                    let diff_neg = submod(v, u, eps);
                    (sum, shift_fold(diff_neg, k, m32, eps, pcst, pm1))
                }
                TwiddleKind::Generic => {
                    let diff = submod(u, v, eps);
                    (sum, mulmod(cvec, diff, m32, eps, pcst, pm1))
                }
            }
        }
        ButterflyDir::AdditiveForward => {
            let v = canon(v_raw, pcst, pm1);
            let s = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, v, pcst, pm1, eps),
                _ => addmod(u, mulmod(cvec, v, m32, eps, pcst, pm1), pcst, pm1, eps),
            };
            (s, addmod(s, v, pcst, pm1, eps))
        }
        ButterflyDir::AdditiveInverse => {
            let v = canon(v_raw, pcst, pm1);
            let s = addmod(u, v, pcst, pm1, eps);
            let lo = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, s, pcst, pm1, eps),
                _ => addmod(u, mulmod(cvec, s, m32, eps, pcst, pm1), pcst, pm1, eps),
            };
            (lo, s)
        }
    }
}

#[archmage::rite(v2, import_intrinsics)]
pub(super) fn butterfly_slice_sse42(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
) {
    let w = canon_u64(twiddle);
    let kind = twiddle_kind(w);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(w.cast_signed());
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<16>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<16>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm_loadu_si128(&*dl),
            _mm_loadu_si128(&*dh),
            dir,
            kind,
            cvec,
            m32,
            eps,
            pcst,
            pm1,
        );
        _mm_storeu_si128(dl, out_lo);
        _mm_storeu_si128(dh, out_hi);
    }
    tail_butterfly(lo_tail, hi_tail, dir, w);
}

/// `dst += src (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    tail_add_assign(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        let s = canon(_mm_loadu_si128(src_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, submod(d, s, eps));
    }
    tail_sub_assign(dst_tail, src_tail);
}

/// `dst = a - b (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal("goldilocks::sub_into_sse42", "dst", dst.len(), "a", a.len());
    check_equal("goldilocks::sub_into_sse42", "dst", dst.len(), "b", b.len());
    check_elem_multiple("goldilocks::sub_into_sse42", dst.len(), 8);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon(_mm_loadu_si128(a_lane), pcst, pm1);
        let vb = canon(_mm_loadu_si128(b_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, submod(va, vb, eps));
    }
    tail_sub_into(dst_tail, a_tail, b_tail);
}

/// `dst += coeff * src (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_add_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_add_sse42", dst.len(), 8);
    let c = canon_u64(coeff);
    if c == 0 {
        return;
    }
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm_loadu_si128(src_lane);
        let prod = mulmod(cvec, s, m32, eps, pcst, pm1);
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, addmod(d, prod, pcst, pm1, eps));
    }
    tail_mul_add(dst_tail, c, src_tail);
}

/// `dst *= coeff (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u64) {
    check_elem_multiple("goldilocks::mul_assign_sse42", dst.len(), 8);
    let c = canon_u64(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = _mm_loadu_si128(&*dst_lane);
        _mm_storeu_si128(dst_lane, mulmod(cvec, d, m32, eps, pcst, pm1));
    }
    tail_mul_assign(dst_tail, c);
}

/// `dst[i] = a[i] * b[i] (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    tail_mul_elementwise(dst_tail, a_tail, b_tail);
}

/// `dst = coeff * src (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_into_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_into_sse42", dst.len(), 8);
    let c = canon_u64(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let m32 = _mm_set1_epi64x(M32);
    let cvec = _mm_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm_loadu_si128(src_lane);
        _mm_storeu_si128(dst_lane, mulmod(cvec, s, m32, eps, pcst, pm1));
    }
    tail_mul_into(dst_tail, c, src_tail);
}

/// `dst[i] *= src[i] (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    tail_mul_elementwise_assign(dst_tail, src_tail);
}

/// `dst[i] += value (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::add_assign_scalar_sse42", dst.len(), 8);
    let c = canon_u64(value);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let svec = _mm_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, addmod(d, svec, pcst, pm1, eps));
    }
    tail_add_scalar(dst_tail, c);
}

/// `dst[i] -= value (mod p)`, Goldilocks, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::sub_assign_scalar_sse42", dst.len(), 8);
    let c = canon_u64(value);
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    let eps = _mm_set1_epi64x(EPS);
    let svec = _mm_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = canon(_mm_loadu_si128(&*dst_lane), pcst, pm1);
        _mm_storeu_si128(dst_lane, submod(d, svec, eps));
    }
    tail_sub_scalar(dst_tail, c);
}

/// Elementwise single-pass butterfly over `(low, high)` in Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if buffers differ in length or contain partial lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_sse42(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
) {
    check_butterfly_pair(
        "goldilocks::butterfly_assign_sse42",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice_sse42(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Goldilocks, SSE4.2.
///
/// # Panics
/// Panics if geometry is invalid.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_sse42(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
) {
    check_butterfly_rows(
        "goldilocks::butterfly_rows_assign_sse42",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        8,
    );
    let bdir = radix2_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice_sse42(lo_row, hi_row, bdir, twiddle(j));
    }
}

/// Whether every raw `u64` lane is zero modulo `p`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    tail_is_zero(rest)
}

/// Whether corresponding raw lanes are equal modulo `p`, SSE4.2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    tail_is_equal(left_rest, right_rest)
}

/// Canonicalize raw `u64` lanes in place, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8]) {
    check_elem_multiple("goldilocks::canonicalize_assign_sse42", dst.len(), 8);
    let (lanes, rest) = dst.as_chunks_mut::<16>();
    let pcst = _mm_set1_epi64x(P);
    let pm1 = _mm_set1_epi64x(PM1);
    for lane in lanes {
        _mm_storeu_si128(lane, canon(_mm_loadu_si128(&*lane), pcst, pm1));
    }
    tail_canonicalize_assign(rest);
}
