//! `QuadMersenne31` AVX-512F kernels (`X64V4Token`).

use super::super::mersenne31::{MODULUS as M31_MOD, P};
use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::avx2::{
    add_assign_avx2, add_assign_scalar_avx2, butterfly_slice_avx2, canonicalize_assign_avx2,
    is_equal_avx2, is_zero_avx2, mul_add_avx2, mul_assign_avx2, mul_elementwise_assign_avx2,
    mul_elementwise_avx2, mul_into_avx2, sub_assign_avx2, sub_assign_scalar_avx2, sub_into_avx2,
};
use super::{TwiddleKind, canon_pair, pair_to_i64, radix2_to_butterfly, twiddle_kind};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const ODD_LANES: __mmask16 = 0xAAAA;
const SCREEN_LANES: usize = 4;

#[archmage::rite(v4)]
fn any_bit31(seen: __m512i) -> bool {
    _mm512_test_epi32_mask(seen, _mm512_set1_epi32(i32::MIN)) != 0
}

#[archmage::rite(v4)]
#[must_use]
fn dup_im(x: __m512i) -> __m512i {
    _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(x)))
}

#[archmage::rite(v4)]
#[must_use]
fn min_chain(x: __m512i, p: __m512i) -> __m512i {
    let u = _mm512_min_epu32(x, _mm512_sub_epi32(x, p));
    _mm512_min_epu32(u, _mm512_sub_epi32(u, p))
}

#[archmage::rite(v4)]
#[must_use]
fn addmod(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    min_chain(_mm512_add_epi32(a, b), p)
}

#[archmage::rite(v4)]
#[must_use]
fn submod(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let diff = _mm512_sub_epi32(a, b);
    _mm512_min_epu32(diff, _mm512_add_epi32(diff, p))
}

#[archmage::rite(v4)]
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

#[archmage::rite(v4)]
#[must_use]
fn cmul(x: __m512i, cr: __m512i, ci: __m512i, nci: __m512i, p: __m512i) -> __m512i {
    let xi = dup_im(x);
    let re = _mm512_add_epi64(_mm512_mul_epu32(x, cr), _mm512_mul_epu32(xi, nci));
    let im = _mm512_add_epi64(_mm512_mul_epu32(xi, cr), _mm512_mul_epu32(x, ci));
    reduce_pair(re, im, p)
}

#[archmage::rite(v4)]
#[must_use]
fn cmul_vec(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let ai = dup_im(a);
    let bi = dup_im(b);
    let neg_bi = _mm512_xor_si512(bi, p);
    let re = _mm512_add_epi64(_mm512_mul_epu32(a, b), _mm512_mul_epu32(ai, neg_bi));
    let im = _mm512_add_epi64(_mm512_mul_epu32(a, bi), _mm512_mul_epu32(ai, b));
    reduce_pair(re, im, p)
}

#[archmage::rite(v4)]
#[allow(clippy::cast_possible_wrap)]
fn coeff_vectors(cr: u32, ci: u32) -> (__m512i, __m512i, __m512i) {
    let nci = if ci == 0 { 0 } else { M31_MOD - ci };
    (
        _mm512_set1_epi32(cr as i32),
        _mm512_set1_epi32(ci as i32),
        _mm512_set1_epi32(nci as i32),
    )
}

#[archmage::rite(v4)]
#[must_use]
fn imag_mul_canon(v: __m512i, negate: bool, p: __m512i) -> __m512i {
    let swapped = _mm512_shuffle_epi32::<0b1011_0001>(v);
    let negated = _mm512_sub_epi32(p, swapped);
    let negated_canon = _mm512_min_epu32(negated, _mm512_sub_epi32(negated, p));
    if negate {
        _mm512_mask_blend_epi32(0x5555, negated_canon, swapped)
    } else {
        _mm512_mask_blend_epi32(ODD_LANES, negated_canon, swapped)
    }
}

#[archmage::rite(v4)]
#[allow(clippy::too_many_arguments)]
#[must_use]
fn butterfly_lanes(
    u_raw: __m512i,
    v_raw: __m512i,
    dir: ButterflyDir,
    kind: TwiddleKind,
    cr_v: __m512i,
    ci_v: __m512i,
    nci: __m512i,
    p: __m512i,
) -> (__m512i, __m512i) {
    let u = min_chain(u_raw, p);
    match dir {
        ButterflyDir::Dit => match kind {
            TwiddleKind::Zero => (u, u),
            TwiddleKind::Unit => {
                let w = min_chain(v_raw, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::NegUnit => {
                let w = min_chain(v_raw, p);
                (submod(u, w, p), addmod(u, w, p))
            }
            TwiddleKind::PosI => {
                let w = imag_mul_canon(min_chain(v_raw, p), false, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::NegI => {
                let w = imag_mul_canon(min_chain(v_raw, p), true, p);
                (addmod(u, w, p), submod(u, w, p))
            }
            TwiddleKind::Generic => {
                let v = _mm512_min_epu32(v_raw, _mm512_sub_epi32(v_raw, p));
                let w = cmul(v, cr_v, ci_v, nci, p);
                (addmod(u, w, p), submod(u, w, p))
            }
        },
        ButterflyDir::Dif => {
            let v = min_chain(v_raw, p);
            let sum = addmod(u, v, p);
            match kind {
                TwiddleKind::Zero => (sum, _mm512_setzero_si512()),
                TwiddleKind::Unit => (sum, submod(u, v, p)),
                TwiddleKind::NegUnit => (sum, submod(v, u, p)),
                TwiddleKind::PosI => (sum, imag_mul_canon(submod(u, v, p), false, p)),
                TwiddleKind::NegI => (sum, imag_mul_canon(submod(u, v, p), true, p)),
                TwiddleKind::Generic => (sum, cmul(submod(u, v, p), cr_v, ci_v, nci, p)),
            }
        }
        ButterflyDir::AdditiveForward => {
            let v = min_chain(v_raw, p);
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
            let v = min_chain(v_raw, p);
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

#[archmage::rite(v4, import_intrinsics)]
fn butterfly_slice_avx512(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: [u32; 2]) {
    let tw = canon_pair(twiddle);
    let kind = twiddle_kind(tw);
    let p = _mm512_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(tw[0], tw[1]);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<64>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm512_loadu_si512(&*dl),
            _mm512_loadu_si512(&*dh),
            dir,
            kind,
            cr_v,
            ci_v,
            nci,
            p,
        );
        _mm512_storeu_si512(dl, out_lo);
        _mm512_storeu_si512(dh, out_hi);
    }
    if !lo_tail.is_empty() {
        butterfly_slice_avx2(lo_tail, hi_tail, dir, tw);
    }
}

/// `dst += src` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::add_assign_avx512", dst.len(), 8);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain(_mm512_loadu_si512(src_lane), p);
        _mm512_storeu_si512(dst_lane, addmod(d, s, p));
    }
    if !dst_tail.is_empty() {
        add_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst -= src` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_assign_avx512", dst.len(), 8);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain(_mm512_loadu_si512(src_lane), p);
        _mm512_storeu_si512(dst_lane, submod(d, s, p));
    }
    if !dst_tail.is_empty() {
        sub_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst = a - b` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "quad_mersenne31::sub_into_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "quad_mersenne31::sub_into_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("quad_mersenne31::sub_into_avx512", dst.len(), 8);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = min_chain(_mm512_loadu_si512(a_lane), p);
        let vb = min_chain(_mm512_loadu_si512(b_lane), p);
        _mm512_storeu_si512(dst_lane, submod(va, vb, p));
    }
    if !dst_tail.is_empty() {
        sub_into_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst += coeff * src` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_add_avx512", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        return;
    }
    if c == [1, 0] {
        add_assign_avx2(token.v3(), dst, src);
        return;
    }
    let p = _mm512_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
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
        mul_add_avx2(token.v3(), dst_tail, c, src_tail);
    }
}

/// `dst *= coeff` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::mul_assign_avx512", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    if c == [1, 0] {
        return;
    }
    let p = _mm512_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let mut d = _mm512_loadu_si512(&*dst_lane);
        if any_bit31(d) {
            d = min_chain(d, p);
        }
        _mm512_storeu_si512(dst_lane, cmul(d, cr_v, ci_v, nci, p));
    }
    if !dst_tail.is_empty() {
        mul_assign_avx2(token.v3(), dst_tail, c);
    }
}

/// `dst = coeff * src` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("quad_mersenne31::mul_into_avx512", dst.len(), 8);
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    let p = _mm512_set1_epi32(P);
    let (cr_v, ci_v, nci) = coeff_vectors(c[0], c[1]);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    let mut seen = _mm512_setzero_si512();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm512_loadu_si512(src_lane);
        seen = _mm512_or_si512(seen, s);
        _mm512_storeu_si512(dst_lane, cmul(s, cr_v, ci_v, nci, p));
    }
    if any_bit31(seen) {
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = min_chain(_mm512_loadu_si512(src_lane), p);
            _mm512_storeu_si512(dst_lane, cmul(s, cr_v, ci_v, nci, p));
        }
    }
    if !dst_tail.is_empty() {
        mul_into_avx2(token.v3(), dst_tail, c, src_tail);
    }
}

/// `dst[i] = a[i] * b[i]` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics unless all three buffers match in length (whole elements).
#[archmage::arcane(import_intrinsics)]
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
    if any_bit31(seen) {
        for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let va = min_chain(_mm512_loadu_si512(a_lane), p);
            let vb = min_chain(_mm512_loadu_si512(b_lane), p);
            _mm512_storeu_si512(dst_lane, cmul_vec(va, vb, p));
        }
    }
    if !dst_tail.is_empty() {
        mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst[i] *= src[i]` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "quad_mersenne31::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple(
        "quad_mersenne31::mul_elementwise_assign_avx512",
        dst.len(),
        8,
    );
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let mut vd = _mm512_loadu_si512(&*dst_lane);
        let mut vs = _mm512_loadu_si512(src_lane);
        if any_bit31(_mm512_or_si512(vd, vs)) {
            vd = min_chain(vd, p);
            vs = min_chain(vs, p);
        }
        _mm512_storeu_si512(dst_lane, cmul_vec(vd, vs, p));
    }
    if !dst_tail.is_empty() {
        mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst[i] += value` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::add_assign_scalar_avx512", dst.len(), 8);
    let c = canon_pair(value);
    let svec = _mm512_set1_epi64(pair_to_i64(c));
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, addmod(d, svec, p));
    }
    if !dst_tail.is_empty() {
        add_assign_scalar_avx2(token.v3(), dst_tail, c);
    }
}

/// `dst[i] -= value` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: [u32; 2]) {
    check_elem_multiple("quad_mersenne31::sub_assign_scalar_avx512", dst.len(), 8);
    let c = canon_pair(value);
    let svec = _mm512_set1_epi64(pair_to_i64(c));
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = min_chain(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, submod(d, svec, p));
    }
    if !dst_tail.is_empty() {
        sub_assign_scalar_avx2(token.v3(), dst_tail, c);
    }
}

/// Elementwise single-pass butterfly over `(low, high)` in `QuadMersenne31`, AVX-512.
///
/// # Panics
/// Panics if buffers differ in length or contain partial elements.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: [u32; 2],
) {
    check_butterfly_pair(
        "quad_mersenne31::butterfly_assign_avx512",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice_avx512(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in `QuadMersenne31`, AVX-512.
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
    twiddle: impl Fn(usize) -> [u32; 2],
) {
    check_butterfly_rows(
        "quad_mersenne31::butterfly_rows_assign_avx512",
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
        butterfly_slice_avx512(lo_row, hi_row, bdir, twiddle(j));
    }
}

/// Whether every `QuadMersenne31` element is zero modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx512(token: archmage::X64V4Token, row: &[u8]) -> bool {
    check_elem_multiple("quad_mersenne31::is_zero_avx512", row.len(), 8);
    let p = _mm512_set1_epi32(P);
    let zero = _mm512_setzero_si512();
    let (lanes, tail) = row.as_chunks::<64>();
    for lane in lanes {
        let value = min_chain(_mm512_loadu_si512(lane), p);
        if _mm512_cmpneq_epu32_mask(value, zero) != 0 {
            return false;
        }
    }
    tail.is_empty() || is_zero_avx2(token.v3(), tail)
}

/// Whether corresponding `QuadMersenne31` elements are equal modulo `p`, AVX-512.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of elements.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx512(token: archmage::X64V4Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "quad_mersenne31::is_equal_avx512",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("quad_mersenne31::is_equal_avx512", left.len(), 8);
    let p = _mm512_set1_epi32(P);
    let (left_lanes, left_tail) = left.as_chunks::<64>();
    let (right_lanes, right_tail) = right.as_chunks::<64>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = min_chain(_mm512_loadu_si512(left_lane), p);
        let b = min_chain(_mm512_loadu_si512(right_lane), p);
        if _mm512_cmpneq_epu32_mask(a, b) != 0 {
            return false;
        }
    }
    left_tail.is_empty() || is_equal_avx2(token.v3(), left_tail, right_tail)
}

/// Canonicalize `QuadMersenne31` elements in place, AVX-512.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8]) {
    check_elem_multiple("quad_mersenne31::canonicalize_assign_avx512", dst.len(), 8);
    let p = _mm512_set1_epi32(P);
    let (lanes, tail) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let value = min_chain(_mm512_loadu_si512(&*lane), p);
        _mm512_storeu_si512(lane, value);
    }
    if !tail.is_empty() {
        canonicalize_assign_avx2(token.v3(), tail);
    }
}
