//! Goldilocks (`u64` lanes) AVX-512F kernels (`X64V4Token`).

use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::avx2::{
    add_assign_avx2, add_assign_scalar_avx2, butterfly_slice_avx2, canonicalize_assign_avx2,
    is_equal_avx2, is_zero_avx2, mul_add_avx2, mul_assign_avx2, mul_elementwise_assign_avx2,
    mul_elementwise_avx2, mul_into_avx2, sub_assign_avx2, sub_assign_scalar_avx2, sub_into_avx2,
};
use super::{EPS, P, TwiddleKind, canon_u64, radix2_to_butterfly, twiddle_kind};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const ODD_LANES: __mmask16 = 0xAAAA;

#[derive(Clone, Copy)]
struct Consts {
    p: __m512i,
    eps: __m512i,
}

#[archmage::rite(v4)]
fn consts() -> Consts {
    Consts {
        p: _mm512_set1_epi64(P),
        eps: _mm512_set1_epi64(EPS),
    }
}

#[archmage::rite(v4)]
fn canon(x: __m512i, c: Consts) -> __m512i {
    let ge = _mm512_cmpge_epu64_mask(x, c.p);
    _mm512_mask_sub_epi64(x, ge, x, c.p)
}

#[archmage::rite(v4)]
fn addmod(a: __m512i, b: __m512i, c: Consts) -> __m512i {
    let s = _mm512_add_epi64(a, b);
    let carry = _mm512_cmplt_epu64_mask(s, b);
    let s = _mm512_mask_add_epi64(s, carry, s, c.eps);
    canon(s, c)
}

#[archmage::rite(v4)]
fn submod(a: __m512i, b: __m512i, c: Consts) -> __m512i {
    let d = _mm512_sub_epi64(a, b);
    let borrow = _mm512_cmplt_epu64_mask(a, b);
    _mm512_mask_sub_epi64(d, borrow, d, c.eps)
}

#[archmage::rite(v4)]
fn widen(x: __m512i, y: __m512i, c: Consts) -> (__m512i, __m512i) {
    let x_hi = _mm512_srli_epi64::<32>(x);
    let y_hi = _mm512_srli_epi64::<32>(y);
    let ll = _mm512_mul_epu32(x, y);
    let lh = _mm512_mul_epu32(x, y_hi);
    let hl = _mm512_mul_epu32(x_hi, y);
    let hh = _mm512_mul_epu32(x_hi, y_hi);
    let t0 = _mm512_add_epi64(hl, _mm512_srli_epi64::<32>(ll));
    let t1 = _mm512_add_epi64(lh, _mm512_and_si512(t0, c.eps));
    let hi = _mm512_add_epi64(
        _mm512_add_epi64(hh, _mm512_srli_epi64::<32>(t0)),
        _mm512_srli_epi64::<32>(t1),
    );
    let lo = _mm512_mask_blend_epi32(ODD_LANES, ll, _mm512_slli_epi64::<32>(t1));
    (hi, lo)
}

#[archmage::rite(v4)]
fn fold_wide(hi: __m512i, lo: __m512i, c: Consts) -> __m512i {
    let hi_hi = _mm512_srli_epi64::<32>(hi);
    let borrow = _mm512_cmplt_epu64_mask(lo, hi_hi);
    let t = _mm512_sub_epi64(lo, hi_hi);
    let t = _mm512_mask_sub_epi64(t, borrow, t, c.eps);
    let m = _mm512_mul_epu32(hi, c.eps);
    let r = _mm512_add_epi64(t, m);
    let carry = _mm512_cmplt_epu64_mask(r, m);
    let r = _mm512_mask_add_epi64(r, carry, r, c.eps);
    canon(r, c)
}

#[archmage::rite(v4)]
fn mulmod(x: __m512i, y: __m512i, c: Consts) -> __m512i {
    let (hi, lo) = widen(x, y, c);
    fold_wide(hi, lo, c)
}

#[archmage::rite(v4)]
fn shift_fold(v: __m512i, k: u32, c: Consts) -> __m512i {
    let kvec = _mm512_set1_epi64(i64::from(k));
    let nkvec = _mm512_set1_epi64(i64::from(64 - k));
    let hi = _mm512_srlv_epi64(v, nkvec);
    let lo = _mm512_sllv_epi64(v, kvec);
    fold_wide(hi, lo, c)
}

#[archmage::rite(v4)]
fn butterfly_lanes(
    u_raw: __m512i,
    v_raw: __m512i,
    dir: ButterflyDir,
    kind: TwiddleKind,
    cvec: __m512i,
    c: Consts,
) -> (__m512i, __m512i) {
    let u = canon(u_raw, c);
    match dir {
        ButterflyDir::Dit => match kind {
            TwiddleKind::Zero => (u, u),
            TwiddleKind::Unit => {
                let w = canon(v_raw, c);
                (addmod(u, w, c), submod(u, w, c))
            }
            TwiddleKind::NegUnit => {
                let w = canon(v_raw, c);
                (submod(u, w, c), addmod(u, w, c))
            }
            TwiddleKind::Shift(k) => {
                let w = shift_fold(v_raw, k, c);
                (addmod(u, w, c), submod(u, w, c))
            }
            TwiddleKind::NegShift(k) => {
                let w = shift_fold(v_raw, k, c);
                (submod(u, w, c), addmod(u, w, c))
            }
            TwiddleKind::Generic => {
                let w = mulmod(cvec, v_raw, c);
                (addmod(u, w, c), submod(u, w, c))
            }
        },
        ButterflyDir::Dif => {
            let v = canon(v_raw, c);
            let sum = addmod(u, v, c);
            match kind {
                TwiddleKind::Zero => (sum, _mm512_setzero_si512()),
                TwiddleKind::Unit => (sum, submod(u, v, c)),
                TwiddleKind::NegUnit => (sum, submod(v, u, c)),
                TwiddleKind::Shift(k) => (sum, shift_fold(submod(u, v, c), k, c)),
                TwiddleKind::NegShift(k) => (sum, shift_fold(submod(v, u, c), k, c)),
                TwiddleKind::Generic => (sum, mulmod(cvec, submod(u, v, c), c)),
            }
        }
        ButterflyDir::AdditiveForward => {
            let v = canon(v_raw, c);
            let s = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, v, c),
                _ => addmod(u, mulmod(cvec, v, c), c),
            };
            (s, addmod(s, v, c))
        }
        ButterflyDir::AdditiveInverse => {
            let v = canon(v_raw, c);
            let s = addmod(u, v, c);
            let lo = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, s, c),
                _ => addmod(u, mulmod(cvec, s, c), c),
            };
            (lo, s)
        }
    }
}

#[archmage::rite(v4, import_intrinsics)]
fn butterfly_slice_avx512(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
    c: Consts,
) {
    let w = canon_u64(twiddle);
    let kind = twiddle_kind(w);
    let cvec = _mm512_set1_epi64(w.cast_signed());
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<64>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm512_loadu_si512(&*dl),
            _mm512_loadu_si512(&*dh),
            dir,
            kind,
            cvec,
            c,
        );
        _mm512_storeu_si512(dl, out_lo);
        _mm512_storeu_si512(dh, out_hi);
    }
    if !lo_tail.is_empty() {
        butterfly_slice_avx2(lo_tail, hi_tail, dir, w);
    }
}

/// `dst += src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::add_assign_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        let s = canon(_mm512_loadu_si512(src_lane), c);
        _mm512_storeu_si512(dst_lane, addmod(d, s, c));
    }
    if !dst_tail.is_empty() {
        add_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst -= src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::sub_assign_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        let s = canon(_mm512_loadu_si512(src_lane), c);
        _mm512_storeu_si512(dst_lane, submod(d, s, c));
    }
    if !dst_tail.is_empty() {
        sub_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst = a - b (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "goldilocks::sub_into_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "goldilocks::sub_into_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("goldilocks::sub_into_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon(_mm512_loadu_si512(a_lane), c);
        let vb = canon(_mm512_loadu_si512(b_lane), c);
        _mm512_storeu_si512(dst_lane, submod(va, vb, c));
    }
    if !dst_tail.is_empty() {
        sub_into_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst += coeff * src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_add_avx512", dst.len(), 8);
    let reduced = canon_u64(coeff);
    if reduced == 0 {
        return;
    }
    let c = consts();
    let cvec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        let prod = mulmod(cvec, _mm512_loadu_si512(src_lane), c);
        _mm512_storeu_si512(dst_lane, addmod(d, prod, c));
    }
    if !dst_tail.is_empty() {
        mul_add_avx2(token.v3(), dst_tail, reduced, src_tail);
    }
}

/// `dst *= coeff (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u64) {
    check_elem_multiple("goldilocks::mul_assign_avx512", dst.len(), 8);
    let reduced = canon_u64(coeff);
    if reduced == 1 {
        return;
    }
    if reduced == 0 {
        dst.fill(0);
        return;
    }
    let c = consts();
    let cvec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = _mm512_loadu_si512(&*dst_lane);
        _mm512_storeu_si512(dst_lane, mulmod(cvec, d, c));
    }
    if !dst_tail.is_empty() {
        mul_assign_avx2(token.v3(), dst_tail, reduced);
    }
}

/// `dst = coeff * src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_into_avx512", dst.len(), 8);
    let reduced = canon_u64(coeff);
    if reduced == 0 {
        dst.fill(0);
        return;
    }
    let c = consts();
    let cvec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        _mm512_storeu_si512(dst_lane, mulmod(cvec, _mm512_loadu_si512(src_lane), c));
    }
    if !dst_tail.is_empty() {
        mul_into_avx2(token.v3(), dst_tail, reduced, src_tail);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "goldilocks::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let product = mulmod(_mm512_loadu_si512(a_lane), _mm512_loadu_si512(b_lane), c);
        _mm512_storeu_si512(dst_lane, product);
    }
    if !dst_tail.is_empty() {
        mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst[i] *= src[i] (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_assign_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let product = mulmod(
            _mm512_loadu_si512(&*dst_lane),
            _mm512_loadu_si512(src_lane),
            c,
        );
        _mm512_storeu_si512(dst_lane, product);
    }
    if !dst_tail.is_empty() {
        mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst[i] += value (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::add_assign_scalar_avx512", dst.len(), 8);
    let reduced = canon_u64(value);
    let c = consts();
    let svec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        _mm512_storeu_si512(dst_lane, addmod(d, svec, c));
    }
    if !dst_tail.is_empty() {
        add_assign_scalar_avx2(token.v3(), dst_tail, reduced);
    }
}

/// `dst[i] -= value (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::sub_assign_scalar_avx512", dst.len(), 8);
    let reduced = canon_u64(value);
    let c = consts();
    let svec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        _mm512_storeu_si512(dst_lane, submod(d, svec, c));
    }
    if !dst_tail.is_empty() {
        sub_assign_scalar_avx2(token.v3(), dst_tail, reduced);
    }
}

/// Elementwise single-pass butterfly over `(low, high)` in Goldilocks, AVX-512.
///
/// # Panics
/// Panics if buffers differ in length or contain partial lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
) {
    check_butterfly_pair(
        "goldilocks::butterfly_assign_avx512",
        low.len(),
        high.len(),
        8,
    );
    let c = consts();
    butterfly_slice_avx512(low, high, dir, twiddle, c);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Goldilocks, AVX-512.
///
/// # Panics
/// Panics if geometry is invalid.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
) {
    check_butterfly_rows(
        "goldilocks::butterfly_rows_assign_avx512",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        8,
    );
    let c = consts();
    let bdir = radix2_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice_avx512(lo_row, hi_row, bdir, twiddle(j), c);
    }
}

/// Whether every raw `u64` lane is zero modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx512(token: archmage::X64V4Token, row: &[u8]) -> bool {
    check_elem_multiple("goldilocks::is_zero_avx512", row.len(), 8);
    let c = consts();
    let zero = _mm512_setzero_si512();
    let (lanes, tail) = row.as_chunks::<64>();
    for lane in lanes {
        let value = canon(_mm512_loadu_si512(lane), c);
        if _mm512_cmpneq_epu64_mask(value, zero) != 0 {
            return false;
        }
    }
    tail.is_empty() || is_zero_avx2(token.v3(), tail)
}

/// Whether corresponding raw lanes are equal modulo `p`, AVX-512.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx512(token: archmage::X64V4Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "goldilocks::is_equal_avx512",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("goldilocks::is_equal_avx512", left.len(), 8);
    let c = consts();
    let (left_lanes, left_tail) = left.as_chunks::<64>();
    let (right_lanes, right_tail) = right.as_chunks::<64>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = canon(_mm512_loadu_si512(left_lane), c);
        let b = canon(_mm512_loadu_si512(right_lane), c);
        if _mm512_cmpneq_epu64_mask(a, b) != 0 {
            return false;
        }
    }
    left_tail.is_empty() || is_equal_avx2(token.v3(), left_tail, right_tail)
}

/// Canonicalize raw `u64` lanes in place, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8]) {
    check_elem_multiple("goldilocks::canonicalize_assign_avx512", dst.len(), 8);
    let c = consts();
    let (lanes, tail) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let value = canon(_mm512_loadu_si512(&*lane), c);
        _mm512_storeu_si512(lane, value);
    }
    if !tail.is_empty() {
        canonicalize_assign_avx2(token.v3(), tail);
    }
}
