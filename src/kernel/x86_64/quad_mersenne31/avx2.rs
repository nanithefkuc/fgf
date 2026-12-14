//! `QuadMersenne31` AVX2 kernels (`X64V3Token`).

use super::super::mersenne31::{MODULUS as M31_MOD, P, min_chain_avx2};
use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::sse42::{
    butterfly_slice_sse42, canonicalize_assign_sse42, is_equal_sse42, is_zero_sse42,
};
use super::{
    TwiddleKind, canon_pair, pair_to_i64, radix2_to_butterfly, tail_add_assign, tail_add_scalar,
    tail_mul_add, tail_mul_assign, tail_mul_elementwise, tail_mul_elementwise_assign,
    tail_mul_into, tail_sub_assign, tail_sub_into, tail_sub_scalar, twiddle_kind,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[archmage::rite(v3)]
#[must_use]
fn dup_im(x: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)))
}

#[archmage::rite(v3)]
#[must_use]
fn mul_input(x: __m256i, p: __m256i) -> __m256i {
    if _mm256_movemask_ps(_mm256_castsi256_ps(x)) == 0 {
        x
    } else {
        min_chain_avx2(x, p)
    }
}

#[archmage::rite(v3)]
#[must_use]
fn addmod(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    min_chain_avx2(_mm256_add_epi32(a, b), p)
}

#[archmage::rite(v3)]
#[must_use]
fn submod(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let diff = _mm256_sub_epi32(a, b);
    _mm256_min_epu32(diff, _mm256_add_epi32(diff, p))
}

#[archmage::rite(v3)]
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

#[archmage::rite(v3)]
#[must_use]
fn cmul(x: __m256i, cr: __m256i, ci: __m256i, nci: __m256i, p: __m256i) -> __m256i {
    let xi = dup_im(x);
    let re = _mm256_add_epi64(_mm256_mul_epu32(x, cr), _mm256_mul_epu32(xi, nci));
    let im = _mm256_add_epi64(_mm256_mul_epu32(xi, cr), _mm256_mul_epu32(x, ci));
    reduce_pair(re, im, p)
}

#[archmage::rite(v3)]
#[must_use]
fn cmul_vec(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let ai = dup_im(a);
    let bi = dup_im(b);
    let neg_bi = _mm256_xor_si256(bi, p);
    let re = _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_mul_epu32(ai, neg_bi));
    let im = _mm256_add_epi64(_mm256_mul_epu32(a, bi), _mm256_mul_epu32(ai, b));
    reduce_pair(re, im, p)
}

#[archmage::rite(v3)]
#[allow(clippy::cast_possible_wrap)]
fn coeff_vectors(cr: u32, ci: u32) -> (__m256i, __m256i, __m256i) {
    let nci = if ci == 0 { 0 } else { M31_MOD - ci };
    (
        _mm256_set1_epi32(cr as i32),
        _mm256_set1_epi32(ci as i32),
        _mm256_set1_epi32(nci as i32),
    )
}

#[archmage::rite(v3)]
#[must_use]
fn imag_mul_canon(v: __m256i, negate: bool, p: __m256i) -> __m256i {
    let swapped = _mm256_shuffle_epi32::<0b1011_0001>(v);
    let negated = _mm256_sub_epi32(p, swapped);
    // Reduce zero-limb negation `p - 0 == p` to `0`.
    let negated_canon = _mm256_min_epu32(negated, _mm256_sub_epi32(negated, p));
    if negate {
        _mm256_blend_epi32::<0b0101_0101>(negated_canon, swapped)
    } else {
        _mm256_blend_epi32::<0b1010_1010>(negated_canon, swapped)
    }
}

#[archmage::rite(v3)]
#[allow(clippy::too_many_arguments)]
#[must_use]
fn butterfly_lanes(
    u_raw: __m256i,
    v_raw: __m256i,
    dir: ButterflyDir,
    kind: TwiddleKind,
    cr_v: __m256i,
    ci_v: __m256i,
    nci: __m256i,
    p: __m256i,
) -> (__m256i, __m256i) {
    let u = min_chain_avx2(u_raw, p);
    match dir {
        ButterflyDir::Dit => match kind {
            TwiddleKind::Zero => (u, u),
            TwiddleKind::Unit => {
                let w = min_chain_avx2(v_raw, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::NegUnit => {
                let w = min_chain_avx2(v_raw, p);
                (submod(u, w, p), addmod(u, w, p))
            }
            TwiddleKind::PosI => {
                let w = imag_mul_canon(min_chain_avx2(v_raw, p), false, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::NegI => {
                let w = imag_mul_canon(min_chain_avx2(v_raw, p), true, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::Generic => {
                let v = _mm256_min_epu32(v_raw, _mm256_sub_epi32(v_raw, p));
                let w = cmul(v, cr_v, ci_v, nci, p);
                (addmod(u, w, p), submod(u, w, p))
            }
        },
        ButterflyDir::Dif => {
            let v = min_chain_avx2(v_raw, p);
            let sum = addmod(u, v, p);
            match kind {
                TwiddleKind::Zero => (sum, _mm256_setzero_si256()),
                TwiddleKind::Unit => (sum, submod(u, v, p)),
                TwiddleKind::NegUnit => (sum, submod(v, u, p)),
                TwiddleKind::PosI => (sum, imag_mul_canon(submod(u, v, p), false, p)),
                TwiddleKind::NegI => (sum, imag_mul_canon(submod(u, v, p), true, p)),
                TwiddleKind::Generic => (sum, cmul(submod(u, v, p), cr_v, ci_v, nci, p)),
            }
        }
        ButterflyDir::AdditiveForward => {
            let v = min_chain_avx2(v_raw, p);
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
            let v = min_chain_avx2(v_raw, p);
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

#[archmage::rite(v3, import_intrinsics)]
pub(super) fn butterfly_slice_avx2(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: [u32; 2],
) {
    let tw = canon_pair(twiddle);
    let kind = twiddle_kind(tw);
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(tw[0], tw[1]);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<32>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm256_loadu_si256(&*dl),
            _mm256_loadu_si256(&*dh),
            dir,
            kind,
            cr_v,
            ci_v,
            nci,
            p,
        );
        _mm256_storeu_si256(dl, out_lo);
        _mm256_storeu_si256(dh, out_hi);
    }
    butterfly_slice_sse42(lo_tail, hi_tail, dir, tw);
}

/// `dst += src` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, addmod(d, s, p));
    }
    tail_add_assign(dst_tail, src_tail);
}

/// `dst -= src` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, submod(d, s, p));
    }
    tail_sub_assign(dst_tail, src_tail);
}

/// `dst = a - b` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_into_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "quad_mersenne31::sub_into_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_into_avx2", dst.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = min_chain_avx2(_mm256_loadu_si256(a_lane), p);
        let vb = min_chain_avx2(_mm256_loadu_si256(b_lane), p);
        _mm256_storeu_si256(dst_lane, submod(va, vb, p));
    }
    tail_sub_into(dst_tail, a_tail, b_tail);
}

/// `dst += coeff * src` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_add_avx2", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        return;
    }
    if c == [1, 0] {
        add_assign_avx2(_token, dst, src);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm256_loadu_si256(src_lane), p);
        let prod = cmul(s, cr_v, ci_v, nci, p);
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, addmod(d, prod, p));
    }
    tail_mul_add(dst_tail, c, src_tail);
}

/// `dst *= coeff` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::mul_assign_avx2", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    if c == [1, 0] {
        return;
    }
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, cmul(d, cr_v, ci_v, nci, p));
    }
    tail_mul_assign(dst_tail, c);
}

/// `dst = coeff * src` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_into_avx2", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, cmul(s, cr_v, ci_v, nci, p));
    }
    tail_mul_into(dst_tail, c, src_tail);
}

/// `dst[i] = a[i] * b[i]` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole elements).
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
        let va = mul_input(_mm256_loadu_si256(a_lane), p);
        let vb = mul_input(_mm256_loadu_si256(b_lane), p);
        _mm256_storeu_si256(dst_lane, cmul_vec(va, vb, p));
    }
    tail_mul_elementwise(dst_tail, a_tail, b_tail);
}

/// `dst[i] *= src[i]` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
        let vd = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        let vs = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, cmul_vec(vd, vs, p));
    }
    tail_mul_elementwise_assign(dst_tail, src_tail);
}

/// `dst[i] += value` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::add_assign_scalar_avx2", dst.len(), 8);
    let c = canon_pair(value);
    let svec = _mm256_set1_epi64x(pair_to_i64(c));
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, addmod(d, svec, p));
    }
    tail_add_scalar(dst_tail, c);
}

/// `dst[i] -= value` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::sub_assign_scalar_avx2", dst.len(), 8);
    let c = canon_pair(value);
    let svec = _mm256_set1_epi64x(pair_to_i64(c));
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, submod(d, svec, p));
    }
    tail_sub_scalar(dst_tail, c);
}

/// Elementwise single-pass butterfly over `(low, high)` in `QuadMersenne31`, AVX2.
///
/// # Panics
/// Panics if buffers differ in length or contain partial elements.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: [u32; 2],
) {
    check_butterfly_pair(
        "quad_mersenne31::butterfly_assign_avx2",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice_avx2(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in `QuadMersenne31`, AVX2.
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
    twiddle: impl Fn(usize) -> [u32; 2],
) {
    check_butterfly_rows(
        "quad_mersenne31::butterfly_rows_assign_avx2",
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

/// Whether every `QuadMersenne31` element is zero modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx2(token: archmage::X64V3Token, row: &[u8]) -> bool {
    check_elem_multiple("quad_mersenne31::is_zero_avx2", row.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (lanes, tail) = row.as_chunks::<32>();
    for lane in lanes {
        let value = min_chain_avx2(_mm256_loadu_si256(lane), p);
        if _mm256_testz_si256(value, value) == 0 {
            return false;
        }
    }
    is_zero_sse42(token.v2(), tail)
}

/// Whether corresponding `QuadMersenne31` elements are equal modulo `p`, AVX2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of elements.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx2(token: archmage::X64V3Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "quad_mersenne31::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("quad_mersenne31::is_equal_avx2", left.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (left_lanes, left_tail) = left.as_chunks::<32>();
    let (right_lanes, right_tail) = right.as_chunks::<32>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = min_chain_avx2(_mm256_loadu_si256(left_lane), p);
        let b = min_chain_avx2(_mm256_loadu_si256(right_lane), p);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi32(a, b)) != -1 {
            return false;
        }
    }
    is_equal_sse42(token.v2(), left_tail, right_tail)
}

/// Canonicalize `QuadMersenne31` elements in place, AVX2.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx2(token: archmage::X64V3Token, dst: &mut [u8]) {
    check_elem_multiple("quad_mersenne31::canonicalize_assign_avx2", dst.len(), 8);
    let p = _mm256_set1_epi32(P);
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let value = min_chain_avx2(_mm256_loadu_si256(&*lane), p);
        _mm256_storeu_si256(lane, value);
    }
    canonicalize_assign_sse42(token.v2(), tail);
}
