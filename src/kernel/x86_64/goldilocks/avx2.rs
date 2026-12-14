//! Goldilocks (`u64` lanes) AVX2 kernels (`X64V3Token`).

use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::sse42::{
    butterfly_slice_sse42, canonicalize_assign_sse42, is_equal_sse42, is_zero_sse42,
};
use super::{
    Coeffs, EPS, P, PM1, TwiddleKind, canon_u64, radix2_to_butterfly, tail_add_assign,
    tail_add_scalar, tail_mul_add, tail_mul_assign, tail_mul_elementwise,
    tail_mul_elementwise_assign, tail_mul_into, tail_sub_assign, tail_sub_into, tail_sub_scalar,
    twiddle_kind,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::Matrix;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const SIGN: i64 = i64::MIN;
#[allow(clippy::cast_possible_wrap)]
const SHIFTED_P: i64 = 0x7FFF_FFFF_0000_0001_u64 as i64;

#[archmage::rite(v3)]
fn gt_epu64(a: __m256i, b: __m256i) -> __m256i {
    let bias = _mm256_set1_epi64x(i64::MIN);
    _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias))
}

#[archmage::rite(v3)]
fn canon(x: __m256i, pcst: __m256i, pm1: __m256i) -> __m256i {
    let ge = gt_epu64(x, pm1);
    _mm256_sub_epi64(x, _mm256_and_si256(ge, pcst))
}

#[archmage::rite(v3)]
fn canon_s(x_s: __m256i, sp: __m256i, eps: __m256i) -> __m256i {
    let mask = _mm256_cmpgt_epi64(sp, x_s);
    _mm256_add_epi64(x_s, _mm256_andnot_si256(mask, eps))
}

#[archmage::rite(v3)]
fn mul_wide(x: __m256i, y: __m256i) -> (__m256i, __m256i) {
    let x_hi = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)));
    let y_hi = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(y)));
    let ll = _mm256_mul_epu32(x, y);
    let lh = _mm256_mul_epu32(x, y_hi);
    let hl = _mm256_mul_epu32(x_hi, y);
    let hh = _mm256_mul_epu32(x_hi, y_hi);
    let ll_hi = _mm256_srli_epi64::<32>(ll);
    let t0 = _mm256_add_epi64(hl, ll_hi);
    let t0_lo = _mm256_and_si256(t0, _mm256_set1_epi64x(0xFFFF_FFFF));
    let t0_hi = _mm256_srli_epi64::<32>(t0);
    let t1 = _mm256_add_epi64(lh, t0_lo);
    let t2 = _mm256_add_epi64(hh, t0_hi);
    let res_hi = _mm256_add_epi64(t2, _mm256_srli_epi64::<32>(t1));
    let t1_lo = _mm256_castps_si256(_mm256_moveldup_ps(_mm256_castsi256_ps(t1)));
    let res_lo = _mm256_blend_epi32::<0b1010_1010>(ll, t1_lo);
    (res_hi, res_lo)
}

#[archmage::rite(v3)]
fn reduce_wide_s(hi: __m256i, lo: __m256i, eps: __m256i) -> __m256i {
    let lo_s = _mm256_xor_si256(lo, _mm256_set1_epi64x(SIGN));
    let hi_hi = _mm256_srli_epi64::<32>(hi);
    let sub_wrapped = _mm256_sub_epi64(lo_s, hi_hi);
    let sub_mask = _mm256_cmpgt_epi32(sub_wrapped, lo_s);
    let folded_s = _mm256_sub_epi64(sub_wrapped, _mm256_srli_epi64::<32>(sub_mask));
    let t1 = _mm256_mul_epu32(hi, eps);
    let add_wrapped = _mm256_add_epi64(folded_s, t1);
    let add_mask = _mm256_cmpgt_epi32(folded_s, add_wrapped);
    _mm256_add_epi64(add_wrapped, _mm256_srli_epi64::<32>(add_mask))
}

#[archmage::rite(v3)]
fn mulmod(x: __m256i, y: __m256i, eps: __m256i, sp_c: __m256i, sign: __m256i) -> __m256i {
    let (hi, lo) = mul_wide(x, y);
    let res_s = canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps);
    _mm256_xor_si256(res_s, sign)
}

#[archmage::rite(v3)]
fn addmod(a: __m256i, b: __m256i, pcst: __m256i) -> __m256i {
    let q = _mm256_sub_epi64(pcst, b);
    let borrow = gt_epu64(q, a);
    let d = _mm256_sub_epi64(a, q);
    _mm256_add_epi64(d, _mm256_and_si256(borrow, pcst))
}

#[archmage::rite(v3)]
fn submod(a: __m256i, b: __m256i, eps: __m256i) -> __m256i {
    let d = _mm256_sub_epi64(a, b);
    let borrow = gt_epu64(b, a);
    _mm256_sub_epi64(d, _mm256_and_si256(borrow, eps))
}

#[archmage::rite(v3)]
fn add_sub_s(u_s: __m256i, w_s: __m256i, q_s: __m256i, eps: __m256i) -> (__m256i, __m256i) {
    let sum_mask = _mm256_cmpgt_epi64(q_s, w_s);
    let sum = _mm256_add_epi64(
        _mm256_add_epi64(u_s, w_s),
        _mm256_andnot_si256(sum_mask, eps),
    );
    let d = _mm256_sub_epi64(u_s, w_s);
    let diff = _mm256_sub_epi64(d, _mm256_and_si256(_mm256_cmpgt_epi64(w_s, u_s), eps));
    (sum, diff)
}

#[archmage::rite(v3)]
fn shift_wide(v: __m256i, k: u32) -> (__m256i, __m256i) {
    let kvec = _mm256_set1_epi64x(i64::from(k));
    let nkvec = _mm256_set1_epi64x(i64::from(64 - k));
    (_mm256_srlv_epi64(v, nkvec), _mm256_sllv_epi64(v, kvec))
}

/// Fused AVX2 lane butterfly over arbitrary raw 64-bit lanes.
#[archmage::rite(v3)]
#[must_use]
pub(super) fn butterfly_lanes_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    dir: ButterflyDir,
    kind: TwiddleKind,
    cvec: __m256i,
) -> (__m256i, __m256i) {
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let pcst = _mm256_set1_epi64x(P);
    let u_s = canon_s(_mm256_xor_si256(u_raw, sign), sp_c, eps);
    match dir {
        ButterflyDir::Dit => {
            if kind == TwiddleKind::Zero {
                let u = _mm256_xor_si256(u_s, sign);
                return (u, u);
            }
            let q_s = _mm256_sub_epi64(pcst, u_s);
            let w_s = match kind {
                TwiddleKind::Zero => unreachable!(),
                TwiddleKind::Unit | TwiddleKind::NegUnit => {
                    canon_s(_mm256_xor_si256(v_raw, sign), sp_c, eps)
                }
                TwiddleKind::Shift(k) | TwiddleKind::NegShift(k) => {
                    let (hi, lo) = shift_wide(v_raw, k);
                    canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps)
                }
                TwiddleKind::Generic => {
                    let (hi, lo) = mul_wide(cvec, v_raw);
                    canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps)
                }
            };
            let (sum, diff) = add_sub_s(u_s, w_s, q_s, eps);
            match kind {
                TwiddleKind::NegUnit | TwiddleKind::NegShift(_) => (diff, sum),
                _ => (sum, diff),
            }
        }
        ButterflyDir::Dif => {
            let v_s = canon_s(_mm256_xor_si256(v_raw, sign), sp_c, eps);
            let q_s = _mm256_sub_epi64(pcst, u_s);
            let (sum, diff) = add_sub_s(u_s, v_s, q_s, eps);
            match kind {
                TwiddleKind::Zero => (sum, _mm256_setzero_si256()),
                TwiddleKind::Unit => (sum, diff),
                TwiddleKind::NegUnit => {
                    let d_neg = _mm256_sub_epi64(v_s, u_s);
                    let neg = _mm256_sub_epi64(
                        d_neg,
                        _mm256_and_si256(_mm256_cmpgt_epi64(u_s, v_s), eps),
                    );
                    (sum, neg)
                }
                TwiddleKind::Shift(k) => {
                    let (hi, lo) = shift_wide(diff, k);
                    let prod =
                        _mm256_xor_si256(canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps), sign);
                    (sum, prod)
                }
                TwiddleKind::NegShift(k) => {
                    let d_neg = _mm256_sub_epi64(v_s, u_s);
                    let neg = _mm256_sub_epi64(
                        d_neg,
                        _mm256_and_si256(_mm256_cmpgt_epi64(u_s, v_s), eps),
                    );
                    let (hi, lo) = shift_wide(neg, k);
                    let prod =
                        _mm256_xor_si256(canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps), sign);
                    (sum, prod)
                }
                TwiddleKind::Generic => (sum, mulmod(cvec, diff, eps, sp_c, sign)),
            }
        }
        ButterflyDir::AdditiveForward => {
            let u = _mm256_xor_si256(u_s, sign);
            let v = _mm256_xor_si256(canon_s(_mm256_xor_si256(v_raw, sign), sp_c, eps), sign);
            let s = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, v, pcst),
                _ => addmod(u, mulmod(cvec, v, eps, sp_c, sign), pcst),
            };
            (s, addmod(s, v, pcst))
        }
        ButterflyDir::AdditiveInverse => {
            let u = _mm256_xor_si256(u_s, sign);
            let v = _mm256_xor_si256(canon_s(_mm256_xor_si256(v_raw, sign), sp_c, eps), sign);
            let s = addmod(u, v, pcst);
            let lo = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, s, pcst),
                _ => addmod(u, mulmod(cvec, s, eps, sp_c, sign), pcst),
            };
            (lo, s)
        }
    }
}

#[archmage::rite(v3, import_intrinsics)]
pub(super) fn butterfly_slice_avx2(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
) {
    let w = canon_u64(twiddle);
    let kind = twiddle_kind(w);
    let cvec = _mm256_set1_epi64x(w.cast_signed());
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<32>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes_avx2(
            _mm256_loadu_si256(&*dl),
            _mm256_loadu_si256(&*dh),
            dir,
            kind,
            cvec,
        );
        _mm256_storeu_si256(dl, out_lo);
        _mm256_storeu_si256(dh, out_hi);
    }
    butterfly_slice_sse42(lo_tail, hi_tail, dir, w);
}

/// `dst += src (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::add_assign_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        let s = canon(_mm256_loadu_si256(src_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, addmod(d, s, pcst));
    }
    tail_add_assign(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::sub_assign_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        let s = canon(_mm256_loadu_si256(src_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, submod(d, s, eps));
    }
    tail_sub_assign(dst_tail, src_tail);
}

/// `dst = a - b (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal("goldilocks::sub_into_avx2", "dst", dst.len(), "a", a.len());
    check_equal("goldilocks::sub_into_avx2", "dst", dst.len(), "b", b.len());
    check_elem_multiple("goldilocks::sub_into_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon(_mm256_loadu_si256(a_lane), pcst, pm1);
        let vb = canon(_mm256_loadu_si256(b_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, submod(va, vb, eps));
    }
    tail_sub_into(dst_tail, a_tail, b_tail);
}

/// `dst += coeff * src (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_add_avx2", dst.len(), 8);
    let c = canon_u64(coeff);
    if c == 0 {
        return;
    }
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let cvec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d_s = canon_s(
            _mm256_xor_si256(_mm256_loadu_si256(&*dst_lane), sign),
            sp_c,
            eps,
        );
        let d = _mm256_xor_si256(d_s, sign);
        let (hi, lo) = mul_wide(cvec, _mm256_loadu_si256(src_lane));
        let red_s = canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps);
        let sum_wrapped = _mm256_add_epi64(d, red_s);
        let carry = _mm256_cmpgt_epi64(red_s, sum_wrapped);
        let sum_s = _mm256_add_epi64(sum_wrapped, _mm256_srli_epi64::<32>(carry));
        let res = _mm256_xor_si256(canon_s(sum_s, sp_c, eps), sign);
        _mm256_storeu_si256(dst_lane, res);
    }
    tail_mul_add(dst_tail, c, src_tail);
}

/// `dst *= coeff (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u64) {
    check_elem_multiple("goldilocks::mul_assign_avx2", dst.len(), 8);
    let c = canon_u64(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let cvec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, mulmod(cvec, d, eps, sp_c, sign));
    }
    tail_mul_assign(dst_tail, c);
}

/// `dst[i] = a[i] * b[i] (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "goldilocks::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_avx2", dst.len(), 8);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let res = mulmod(
            _mm256_loadu_si256(a_lane),
            _mm256_loadu_si256(b_lane),
            eps,
            sp_c,
            sign,
        );
        _mm256_storeu_si256(dst_lane, res);
    }
    tail_mul_elementwise(dst_tail, a_tail, b_tail);
}

/// `dst = coeff * src (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_into_avx2", dst.len(), 8);
    let c = canon_u64(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let cvec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let res = mulmod(cvec, _mm256_loadu_si256(src_lane), eps, sp_c, sign);
        _mm256_storeu_si256(dst_lane, res);
    }
    tail_mul_into(dst_tail, c, src_tail);
}

/// `dst[i] *= src[i] (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_assign_avx2", dst.len(), 8);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let res = mulmod(
            _mm256_loadu_si256(&*dst_lane),
            _mm256_loadu_si256(src_lane),
            eps,
            sp_c,
            sign,
        );
        _mm256_storeu_si256(dst_lane, res);
    }
    tail_mul_elementwise_assign(dst_tail, src_tail);
}

/// `dst[i] += value (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::add_assign_scalar_avx2", dst.len(), 8);
    let c = canon_u64(value);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let svec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, addmod(d, svec, pcst));
    }
    tail_add_scalar(dst_tail, c);
}

/// `dst[i] -= value (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::sub_assign_scalar_avx2", dst.len(), 8);
    let c = canon_u64(value);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let svec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, submod(d, svec, eps));
    }
    tail_sub_scalar(dst_tail, c);
}

/// Elementwise single-pass butterfly over `(low, high)` in Goldilocks, AVX2.
///
/// # Panics
/// Panics if buffers differ in length or contain partial lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
) {
    check_butterfly_pair(
        "goldilocks::butterfly_assign_avx2",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice_avx2(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Goldilocks, AVX2.
///
/// # Panics
/// Panics if geometry is invalid.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
) {
    check_butterfly_rows(
        "goldilocks::butterfly_rows_assign_avx2",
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
        butterfly_slice_avx2(lo_row, hi_row, bdir, twiddle(j));
    }
}

/// Whether every raw `u64` lane is zero modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx2(token: archmage::X64V3Token, row: &[u8]) -> bool {
    check_elem_multiple("goldilocks::is_zero_avx2", row.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (lanes, tail) = row.as_chunks::<32>();
    for lane in lanes {
        let value = canon(_mm256_loadu_si256(lane), pcst, pm1);
        if _mm256_testz_si256(value, value) == 0 {
            return false;
        }
    }
    is_zero_sse42(token.v2(), tail)
}

/// Whether corresponding raw lanes are equal modulo `p`, AVX2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx2(token: archmage::X64V3Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "goldilocks::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("goldilocks::is_equal_avx2", left.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (left_lanes, left_tail) = left.as_chunks::<32>();
    let (right_lanes, right_tail) = right.as_chunks::<32>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = canon(_mm256_loadu_si256(left_lane), pcst, pm1);
        let b = canon(_mm256_loadu_si256(right_lane), pcst, pm1);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi64(a, b)) != -1 {
            return false;
        }
    }
    is_equal_sse42(token.v2(), left_tail, right_tail)
}

/// Canonicalize raw `u64` lanes in place, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx2(token: archmage::X64V3Token, dst: &mut [u8]) {
    check_elem_multiple("goldilocks::canonicalize_assign_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        _mm256_storeu_si256(lane, canon(_mm256_loadu_si256(&*lane), pcst, pm1));
    }
    canonicalize_assign_sse42(token.v2(), tail);
}

/// Fused gather accumulation: `dst += sum_t coeffs[t] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless `coeffs.count() == srcs.len()` and every slice has equal
/// whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gather_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    gather_impl_avx2::<false, _>(dst, coeffs, srcs);
}

/// Fused gather overwrite: `dst = sum_t coeffs[t] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless `coeffs.count() == srcs.len()` and every slice has equal
/// whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_gather_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    gather_impl_avx2::<true, _>(dst, coeffs, srcs);
}

#[archmage::rite(v3, import_intrinsics)]
fn gather_impl_avx2<const OVERWRITE: bool, C: Coeffs + ?Sized>(
    dst: &mut [u8],
    coeffs: &C,
    srcs: &[&[u8]],
) {
    check_elem_multiple("goldilocks::gather_avx2", dst.len(), 8);
    assert_eq!(coeffs.count(), srcs.len());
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
    if !OVERWRITE && (0..coeffs.count()).all(|i| canon_u64(coeffs.coeff(i)) == 0) {
        return;
    }
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let sp = _mm256_set1_epi64x(SHIFTED_P);
    let sign = _mm256_set1_epi64x(SIGN);
    let full = dst.len() / 32 * 32;
    for offset in (0..full).step_by(32) {
        let mut acc = if OVERWRITE {
            _mm256_setzero_si256()
        } else {
            let lane: &[u8; 32] = dst[offset..offset + 32].try_into().expect("32-byte lane");
            canon(_mm256_loadu_si256(lane), pcst, pm1)
        };
        for (i, &src) in srcs.iter().enumerate() {
            let c = canon_u64(coeffs.coeff(i));
            if c == 0 {
                continue;
            }
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = canon(_mm256_loadu_si256(lane), pcst, pm1);
            let prod = if c == 1 {
                x
            } else {
                mulmod(x, _mm256_set1_epi64x(c.cast_signed()), eps, sp, sign)
            };
            acc = addmod(acc, prod, pcst);
        }
        let lane: &mut [u8; 32] = (&mut dst[offset..offset + 32])
            .try_into()
            .expect("32-byte lane");
        _mm256_storeu_si256(lane, acc);
    }
    if full < dst.len() {
        let tail = &mut dst[full..];
        if OVERWRITE {
            tail.fill(0);
        }
        for (i, &src) in srcs.iter().enumerate() {
            tail_mul_add(tail, coeffs.coeff(i), &src[full..]);
        }
    }
}

/// Fused matrix accumulation into contiguous rows:
/// `rows[j] += sum_t coeff(t, j) * src(t) (mod p)`, AVX2.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_avx2<M: Matrix<u64> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    matrix_contiguous_impl_avx2::<false, M>(rows, row_len, nrows, terms);
}

/// Fused matrix overwrite into contiguous rows:
/// `rows[j] = sum_t coeff(t, j) * src(t) (mod p)`, AVX2.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_avx2<M: Matrix<u64> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    matrix_contiguous_impl_avx2::<true, M>(rows, row_len, nrows, terms);
}

#[archmage::rite(v3, import_intrinsics)]
fn matrix_contiguous_impl_avx2<const OVERWRITE: bool, M: Matrix<u64> + ?Sized>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elem_multiple("goldilocks::matrix_avx2", row_len, 8);
    let used = nrows
        .checked_mul(row_len)
        .expect("goldilocks::matrix_avx2: row geometry overflows");
    assert!(rows.len() >= used);
    for t in 0..terms.len() {
        assert_eq!(terms.source(t).len(), row_len);
    }
    if nrows == 0 || row_len == 0 {
        return;
    }
    if terms.len() == 0 {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<4, OVERWRITE, M>(group, first, row_len, terms);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<2, OVERWRITE, M>(group, first, row_len, terms);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked rows")];
        matrix_group_avx2::<1, OVERWRITE, M>(group, first, row_len, terms);
    }
}

/// Fused matrix accumulation into independent row slices:
/// `dsts[j] += sum_t coeff(t, j) * src(t) (mod p)`, AVX2.
///
/// # Panics
/// Panics unless all destination and source slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_rows_avx2<M: Matrix<u64> + ?Sized>(
    _token: archmage::X64V3Token,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    matrix_rows_impl_avx2::<false, M>(dsts, terms);
}

/// Fused matrix overwrite into independent row slices:
/// `dsts[j] = sum_t coeff(t, j) * src(t) (mod p)`, AVX2.
///
/// # Panics
/// Panics unless all destination and source slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_rows_avx2<M: Matrix<u64> + ?Sized>(
    _token: archmage::X64V3Token,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    matrix_rows_impl_avx2::<true, M>(dsts, terms);
}

#[archmage::rite(v3, import_intrinsics)]
fn matrix_rows_impl_avx2<const OVERWRITE: bool, M: Matrix<u64> + ?Sized>(
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    let row_len = dsts[0].len();
    check_elem_multiple("goldilocks::matrix_rows_avx2", row_len, 8);
    for dst in dsts.iter() {
        assert_eq!(dst.len(), row_len);
    }
    for t in 0..terms.len() {
        assert_eq!(terms.source(t).len(), row_len);
    }
    if row_len == 0 {
        return;
    }
    if terms.len() == 0 {
        if OVERWRITE {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
        }
        return;
    }
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group_avx2::<4, OVERWRITE, M>([r0, r1, r2, r3], first, row_len, terms);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group_avx2::<2, OVERWRITE, M>([r0, r1], first, row_len, terms);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group_avx2::<1, OVERWRITE, M>([r0], first, row_len, terms);
    }
}

#[archmage::rite(v3, import_intrinsics)]
fn matrix_group_avx2<const N: usize, const OVERWRITE: bool, M: Matrix<u64> + ?Sized>(
    mut rows: [&mut [u8]; N],
    first: usize,
    row_len: usize,
    terms: &M,
) {
    let nterms = terms.len();
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let sp = _mm256_set1_epi64x(SHIFTED_P);
    let sign = _mm256_set1_epi64x(SIGN);
    let full = row_len / 32 * 32;
    let active: [bool; N] = if OVERWRITE {
        [true; N]
    } else {
        core::array::from_fn(|k| {
            (0..nterms).any(|t| canon_u64(terms.coefficient(t, first + k)) != 0)
        })
    };
    if !OVERWRITE && !active.iter().any(|&a| a) {
        return;
    }
    for offset in (0..full).step_by(32) {
        let mut acc: [__m256i; N] = if OVERWRITE {
            [_mm256_setzero_si256(); N]
        } else {
            core::array::from_fn(|k| {
                if !active[k] {
                    return _mm256_setzero_si256();
                }
                let lane: &[u8; 32] = rows[k][offset..offset + 32]
                    .try_into()
                    .expect("32-byte lane");
                canon(_mm256_loadu_si256(lane), pcst, pm1)
            })
        };
        for term in 0..nterms {
            let src = terms.source(term);
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = canon(_mm256_loadu_si256(lane), pcst, pm1);
            for (k, a) in acc.iter_mut().enumerate() {
                let c = canon_u64(terms.coefficient(term, first + k));
                if c == 0 {
                    continue;
                }
                let prod = if c == 1 {
                    x
                } else {
                    mulmod(x, _mm256_set1_epi64x(c.cast_signed()), eps, sp, sign)
                };
                *a = addmod(*a, prod, pcst);
            }
        }
        for (k, (row, value)) in rows.iter_mut().zip(acc).enumerate() {
            if !active[k] {
                continue;
            }
            let lane: &mut [u8; 32] = (&mut row[offset..offset + 32])
                .try_into()
                .expect("32-byte lane");
            _mm256_storeu_si256(lane, value);
        }
    }
    if full < row_len {
        for (k, row) in rows.iter_mut().enumerate() {
            if !active[k] {
                continue;
            }
            let tail = &mut row[full..];
            if OVERWRITE {
                tail.fill(0);
            }
            for term in 0..nterms {
                let c = terms.coefficient(term, first + k);
                tail_mul_add(tail, c, &terms.source(term)[full..]);
            }
        }
    }
}
