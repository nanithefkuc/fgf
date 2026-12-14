//! `QuadMersenne31` SSE4.2 kernels (`X64V2Token`).

use super::super::mersenne31::{MODULUS as M31_MOD, P, min_chain_sse42};
use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::{
    TwiddleKind, canon_pair, pair_to_i64, radix2_to_butterfly, tail_add_assign, tail_add_scalar,
    tail_butterfly, tail_canonicalize_assign, tail_is_equal, tail_is_zero, tail_mul_add,
    tail_mul_assign, tail_mul_elementwise, tail_mul_elementwise_assign, tail_mul_into,
    tail_sub_assign, tail_sub_into, tail_sub_scalar, twiddle_kind,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[archmage::rite(v2)]
#[must_use]
fn dup_im(x: __m128i) -> __m128i {
    _mm_castps_si128(_mm_movehdup_ps(_mm_castsi128_ps(x)))
}

#[archmage::rite(v2)]
#[must_use]
fn mul_input(x: __m128i, p: __m128i) -> __m128i {
    if _mm_movemask_ps(_mm_castsi128_ps(x)) == 0 {
        x
    } else {
        min_chain_sse42(x, p)
    }
}

#[archmage::rite(v2)]
#[must_use]
fn addmod(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    min_chain_sse42(_mm_add_epi32(a, b), p)
}

#[archmage::rite(v2)]
#[must_use]
fn submod(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let diff = _mm_sub_epi32(a, b);
    _mm_min_epu32(diff, _mm_add_epi32(diff, p))
}

#[archmage::rite(v2)]
#[must_use]
fn reduce_pair(re: __m128i, im: __m128i, p: __m128i) -> __m128i {
    let hi = _mm_blend_epi16::<0xCC>(_mm_srli_epi64::<31>(re), _mm_slli_epi64::<1>(im));
    let hi = _mm_min_epu32(hi, _mm_sub_epi32(hi, p));
    let lo = _mm_and_si128(_mm_blend_epi16::<0xCC>(re, _mm_slli_epi64::<32>(im)), p);
    let t = _mm_add_epi32(lo, hi);
    _mm_min_epu32(t, _mm_sub_epi32(t, p))
}

#[archmage::rite(v2)]
#[must_use]
fn cmul(x: __m128i, cr: __m128i, ci: __m128i, nci: __m128i, p: __m128i) -> __m128i {
    let xi = dup_im(x);
    let re = _mm_add_epi64(_mm_mul_epu32(x, cr), _mm_mul_epu32(xi, nci));
    let im = _mm_add_epi64(_mm_mul_epu32(xi, cr), _mm_mul_epu32(x, ci));
    reduce_pair(re, im, p)
}

#[archmage::rite(v2)]
#[must_use]
fn cmul_vec(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let ai = dup_im(a);
    let bi = dup_im(b);
    let neg_bi = _mm_xor_si128(bi, p);
    let re = _mm_add_epi64(_mm_mul_epu32(a, b), _mm_mul_epu32(ai, neg_bi));
    let im = _mm_add_epi64(_mm_mul_epu32(a, bi), _mm_mul_epu32(ai, b));
    reduce_pair(re, im, p)
}

#[archmage::rite(v2)]
#[allow(clippy::cast_possible_wrap)]
fn coeff_vectors(cr: u32, ci: u32) -> (__m128i, __m128i, __m128i) {
    let nci = if ci == 0 { 0 } else { M31_MOD - ci };
    (
        _mm_set1_epi32(cr as i32),
        _mm_set1_epi32(ci as i32),
        _mm_set1_epi32(nci as i32),
    )
}

#[archmage::rite(v2)]
#[must_use]
fn imag_mul_canon(v: __m128i, negate: bool, p: __m128i) -> __m128i {
    let swapped = _mm_shuffle_epi32::<0b1011_0001>(v);
    let negated = _mm_sub_epi32(p, swapped);
    // Zero input limb yields `p - 0 == p`; one min-sub canonicalizes it to `0`.
    let negated_canon = _mm_min_epu32(negated, _mm_sub_epi32(negated, p));
    if negate {
        _mm_blend_epi16::<0b0011_0011>(negated_canon, swapped)
    } else {
        _mm_blend_epi16::<0xCC>(negated_canon, swapped)
    }
}

#[archmage::rite(v2)]
#[allow(clippy::too_many_arguments)]
#[must_use]
fn butterfly_lanes(
    u_raw: __m128i,
    v_raw: __m128i,
    dir: ButterflyDir,
    kind: TwiddleKind,
    cr_v: __m128i,
    ci_v: __m128i,
    nci: __m128i,
    p: __m128i,
) -> (__m128i, __m128i) {
    let u = min_chain_sse42(u_raw, p);
    match dir {
        ButterflyDir::Dit => match kind {
            TwiddleKind::Zero => (u, u),
            TwiddleKind::Unit => {
                let w = min_chain_sse42(v_raw, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::NegUnit => {
                let w = min_chain_sse42(v_raw, p);
                (submod(u, w, p), addmod(u, w, p))
            }
            TwiddleKind::PosI => {
                let w = imag_mul_canon(min_chain_sse42(v_raw, p), false, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::NegI => {
                let w = imag_mul_canon(min_chain_sse42(v_raw, p), true, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::Generic => {
                let v = _mm_min_epu32(v_raw, _mm_sub_epi32(v_raw, p));
                let w = cmul(v, cr_v, ci_v, nci, p);
                (addmod(u, w, p), submod(u, w, p))
            }
        },
        ButterflyDir::Dif => {
            let v = min_chain_sse42(v_raw, p);
            let sum = addmod(u, v, p);
            match kind {
                TwiddleKind::Zero => (sum, _mm_setzero_si128()),
                TwiddleKind::Unit => (sum, submod(u, v, p)),
                TwiddleKind::NegUnit => (sum, submod(v, u, p)),
                TwiddleKind::PosI => (sum, imag_mul_canon(submod(u, v, p), false, p)),
                TwiddleKind::NegI => (sum, imag_mul_canon(submod(u, v, p), true, p)),
                TwiddleKind::Generic => (sum, cmul(submod(u, v, p), cr_v, ci_v, nci, p)),
            }
        }
        ButterflyDir::AdditiveForward => {
            let v = min_chain_sse42(v_raw, p);
            let s = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, v, p),
                TwiddleKind::PosI => addmod(u, imag_mul_canon(v, false, p), p),
                TwiddleKind::NegI => addmod(u, imag_mul_canon(v, true, p), p),
                _ => addmod(u, cmul(v, cr_v, ci_v, nci, p), p),
            };
            (s, addmod(s, v, p))
        }
        ButterflyDir::AdditiveInverse => {
            let v = min_chain_sse42(v_raw, p);
            let s = addmod(u, v, p);
            let lo = match kind {
                TwiddleKind::Zero => u,
                TwiddleKind::Unit => addmod(u, s, p),
                TwiddleKind::PosI => addmod(u, imag_mul_canon(s, false, p), p),
                TwiddleKind::NegI => addmod(u, imag_mul_canon(s, true, p), p),
                _ => addmod(u, cmul(s, cr_v, ci_v, nci, p), p),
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
    twiddle: [u32; 2],
) {
    let tw = canon_pair(twiddle);
    let kind = twiddle_kind(tw);
    let p = _mm_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(tw[0], tw[1]);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<16>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<16>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm_loadu_si128(&*dl),
            _mm_loadu_si128(&*dh),
            dir,
            kind,
            cr_v,
            ci_v,
            nci,
            p,
        );
        _mm_storeu_si128(dl, out_lo);
        _mm_storeu_si128(dh, out_hi);
    }
    tail_butterfly(lo_tail, hi_tail, dir, tw);
}

/// `dst += src` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::add_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::add_assign_sse42", dst.len(), 8);
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, addmod(d, s, p));
    }
    tail_add_assign(dst_tail, src_tail);
}

/// `dst -= src` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_assign_sse42", dst.len(), 8);
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, submod(d, s, p));
    }
    tail_sub_assign(dst_tail, src_tail);
}

/// `dst = a - b` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_into_sse42",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "quad_mersenne31::sub_into_sse42",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_into_sse42", dst.len(), 8);
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = min_chain_sse42(_mm_loadu_si128(a_lane), p);
        let vb = min_chain_sse42(_mm_loadu_si128(b_lane), p);
        _mm_storeu_si128(dst_lane, submod(va, vb, p));
    }
    tail_sub_into(dst_tail, a_tail, b_tail);
}

/// `dst += coeff * src` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_add_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_add_sse42", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        return;
    }
    if c == [1, 0] {
        add_assign_sse42(_token, dst, src);
        return;
    }
    let p = _mm_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm_loadu_si128(src_lane), p);
        let prod = cmul(s, cr_v, ci_v, nci, p);
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, addmod(d, prod, p));
    }
    tail_mul_add(dst_tail, c, src_tail);
}

/// `dst *= coeff` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::mul_assign_sse42", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    if c == [1, 0] {
        return;
    }
    let p = _mm_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, cmul(d, cr_v, ci_v, nci, p));
    }
    tail_mul_assign(dst_tail, c);
}

/// `dst = coeff * src` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_into_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_into_sse42", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    let p = _mm_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, cmul(s, cr_v, ci_v, nci, p));
    }
    tail_mul_into(dst_tail, c, src_tail);
}

/// `dst[i] = a[i] * b[i]` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole elements).
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "quad_mersenne31::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_elementwise_sse42", dst.len(), 8);
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = mul_input(_mm_loadu_si128(a_lane), p);
        let vb = mul_input(_mm_loadu_si128(b_lane), p);
        _mm_storeu_si128(dst_lane, cmul_vec(va, vb, p));
    }
    tail_mul_elementwise(dst_tail, a_tail, b_tail);
}

/// `dst[i] *= src[i]` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_elementwise_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple(
        "quad_mersenne31::mul_elementwise_assign_sse42",
        dst.len(),
        8,
    );
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = mul_input(_mm_loadu_si128(&*dst_lane), p);
        let vs = mul_input(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, cmul_vec(vd, vs, p));
    }
    tail_mul_elementwise_assign(dst_tail, src_tail);
}

/// `dst[i] += value` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::add_assign_scalar_sse42", dst.len(), 8);
    let c = canon_pair(value);
    let svec = _mm_set1_epi64x(pair_to_i64(c));
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, addmod(d, svec, p));
    }
    tail_add_scalar(dst_tail, c);
}

/// `dst[i] -= value` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::sub_assign_scalar_sse42", dst.len(), 8);
    let c = canon_pair(value);
    let svec = _mm_set1_epi64x(pair_to_i64(c));
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, submod(d, svec, p));
    }
    tail_sub_scalar(dst_tail, c);
}

/// Elementwise single-pass butterfly over `(low, high)` in `QuadMersenne31`, SSE4.2.
///
/// # Panics
/// Panics if buffers differ in length or contain partial elements.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_sse42(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: [u32; 2],
) {
    check_butterfly_pair(
        "quad_mersenne31::butterfly_assign_sse42",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice_sse42(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in `QuadMersenne31`, SSE4.2.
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
    twiddle: impl Fn(usize) -> [u32; 2],
) {
    check_butterfly_rows(
        "quad_mersenne31::butterfly_rows_assign_sse42",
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

/// Whether every `QuadMersenne31` element is zero modulo `p`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_sse42(_token: archmage::X64V2Token, row: &[u8]) -> bool {
    check_elem_multiple("quad_mersenne31::is_zero_sse42", row.len(), 8);
    let p = _mm_set1_epi32(P);
    let (lanes, rest) = row.as_chunks::<16>();
    for lane in lanes {
        let value = min_chain_sse42(_mm_loadu_si128(lane), p);
        if _mm_testz_si128(value, value) == 0 {
            return false;
        }
    }
    tail_is_zero(rest)
}

/// Whether corresponding `QuadMersenne31` elements are equal modulo `p`, SSE4.2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of elements.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_sse42(_token: archmage::X64V2Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "quad_mersenne31::is_equal_sse42",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("quad_mersenne31::is_equal_sse42", left.len(), 8);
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
    tail_is_equal(left_rest, right_rest)
}

/// Canonicalize `QuadMersenne31` elements in place, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8]) {
    check_elem_multiple("quad_mersenne31::canonicalize_assign_sse42", dst.len(), 8);
    let p = _mm_set1_epi32(P);
    let (lanes, rest) = dst.as_chunks_mut::<16>();
    for lane in lanes {
        let value = min_chain_sse42(_mm_loadu_si128(&*lane), p);
        _mm_storeu_si128(lane, value);
    }
    tail_canonicalize_assign(rest);
}
