//! Mersenne31 (`u32` lanes) AVX-512 kernels (`X64V4Token`).

use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::avx2::{
    add_assign_avx2, add_assign_scalar_avx2, butterfly_slice_avx2, canonicalize_assign_avx2,
    is_equal_avx2, is_zero_avx2, mul_add_avx2, mul_assign_avx2, mul_elementwise_assign_avx2,
    mul_elementwise_avx2, mul_into_avx2, sub_assign_avx2, sub_assign_scalar_avx2, sub_into_avx2,
};
use super::{MODULUS, P, canon_u32};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const SCREEN_LANES: usize = 4;

#[archmage::rite(v4)]
fn any_bit31(seen: __m512i) -> bool {
    _mm512_test_epi32_mask(seen, _mm512_set1_epi32(i32::MIN)) != 0
}

#[archmage::rite(v4)]
pub(in crate::kernel::x86_64) fn min_chain_avx512(x: __m512i, p: __m512i) -> __m512i {
    let u = _mm512_min_epu32(x, _mm512_sub_epi32(x, p));
    _mm512_min_epu32(u, _mm512_sub_epi32(u, p))
}

#[archmage::rite(v4)]
#[inline]
pub(super) fn addmod(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let sum = _mm512_add_epi32(a, b);
    _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p))
}

#[archmage::rite(v4)]
#[inline]
pub(super) fn submod(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let diff = _mm512_sub_epi32(a, b);
    _mm512_min_epu32(diff, _mm512_add_epi32(diff, p))
}

#[archmage::rite(v4)]
pub(in crate::kernel::x86_64) fn mulmod_avx512(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let a_even_dbl = _mm512_add_epi32(a, a);
    let a_odd_dbl = _mm512_srli_epi64::<31>(a);
    let b_odd = _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(b)));
    let even = _mm512_mul_epu32(a_even_dbl, b);
    let odd = _mm512_mul_epu32(a_odd_dbl, b_odd);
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

#[allow(clippy::cast_possible_wrap)]
#[archmage::rite(v4)]
fn broadcast(word: u32, p: __m512i) -> __m512i {
    min_chain_avx512(_mm512_set1_epi32(word as i32), p)
}

#[archmage::rite(v4)]
#[allow(clippy::cast_possible_wrap)]
fn butterfly_lanes(
    u_raw: __m512i,
    v_raw: __m512i,
    dir: ButterflyDir,
    w: u32,
    w_vec: __m512i,
    p: __m512i,
) -> (__m512i, __m512i) {
    let u = min_chain_avx512(u_raw, p);
    if w == 0 {
        return match dir {
            ButterflyDir::Dit => (u, u),
            ButterflyDir::Dif => (
                addmod(u, min_chain_avx512(v_raw, p), p),
                _mm512_setzero_si512(),
            ),
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                (u, addmod(u, min_chain_avx512(v_raw, p), p))
            }
        };
    }
    let v = min_chain_avx512(v_raw, p);
    if w == 1 {
        return match dir {
            ButterflyDir::Dit | ButterflyDir::Dif => (addmod(u, v, p), submod(u, v, p)),
            ButterflyDir::AdditiveForward => {
                let s = addmod(u, v, p);
                (s, addmod(s, v, p))
            }
            ButterflyDir::AdditiveInverse => {
                let s = addmod(u, v, p);
                (addmod(u, s, p), s)
            }
        };
    }
    if w == MODULUS - 1 {
        return match dir {
            ButterflyDir::Dit => (submod(u, v, p), addmod(u, v, p)),
            ButterflyDir::Dif => (addmod(u, v, p), submod(v, u, p)),
            ButterflyDir::AdditiveForward => {
                let s = submod(u, v, p);
                (s, addmod(s, v, p))
            }
            ButterflyDir::AdditiveInverse => {
                let s = addmod(u, v, p);
                (submod(u, s, p), s)
            }
        };
    }
    match dir {
        ButterflyDir::Dit => {
            let wb = mulmod_avx512(v, w_vec, p);
            (addmod(u, wb, p), submod(u, wb, p))
        }
        ButterflyDir::Dif => (addmod(u, v, p), mulmod_avx512(submod(u, v, p), w_vec, p)),
        ButterflyDir::AdditiveForward => {
            let s = addmod(u, mulmod_avx512(v, w_vec, p), p);
            (s, addmod(s, v, p))
        }
        ButterflyDir::AdditiveInverse => {
            let s = addmod(u, v, p);
            (addmod(u, mulmod_avx512(s, w_vec, p), p), s)
        }
    }
}

#[archmage::rite(v4, import_intrinsics)]
#[allow(clippy::cast_possible_wrap)]
fn butterfly_slice_avx512(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: u32) {
    let w = canon_u32(twiddle);
    let p = _mm512_set1_epi32(P);
    let w_vec = _mm512_set1_epi32(w as i32);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<64>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm512_loadu_si512(&*dl),
            _mm512_loadu_si512(&*dh),
            dir,
            w,
            w_vec,
            p,
        );
        _mm512_storeu_si512(dl, out_lo);
        _mm512_storeu_si512(dh, out_hi);
    }
    if !lo_tail.is_empty() {
        butterfly_slice_avx2(lo_tail, hi_tail, dir, w);
    }
}

/// `dst += src (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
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
        let d = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain_avx512(_mm512_loadu_si512(src_lane), p);
        _mm512_storeu_si512(dst_lane, addmod(d, s, p));
    }
    if !dst_tail.is_empty() {
        add_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst -= src (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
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
        let d = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain_avx512(_mm512_loadu_si512(src_lane), p);
        _mm512_storeu_si512(dst_lane, submod(d, s, p));
    }
    if !dst_tail.is_empty() {
        sub_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst = a - b (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "mersenne31::sub_into_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "mersenne31::sub_into_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("mersenne31::sub_into_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dl, al), bl) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let av = min_chain_avx512(_mm512_loadu_si512(al), p);
        let bv = min_chain_avx512(_mm512_loadu_si512(bl), p);
        _mm512_storeu_si512(dl, submod(av, bv, p));
    }
    if !dst_tail.is_empty() {
        sub_into_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst += coeff * src (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_add_avx512", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 0 {
        return;
    }
    if c == 1 {
        add_assign_avx512(token, dst, src);
        return;
    }
    let p = _mm512_set1_epi32(P);
    let cred = broadcast(c, p);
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
                *v = min_chain_avx512(*v, p);
            }
            for v in &mut s {
                *v = min_chain_avx512(*v, p);
            }
        }
        for ((dst_lane, dv), sv) in dst_group.iter_mut().zip(&d).zip(&s) {
            let sum = _mm512_add_epi32(*dv, mulmod_avx512(cred, *sv, p));
            _mm512_storeu_si512(dst_lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
        }
    }
    for (dst_lane, src_lane) in dst_rest.iter_mut().zip(src_rest) {
        let d = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        let s = min_chain_avx512(_mm512_loadu_si512(src_lane), p);
        let sum = _mm512_add_epi32(d, mulmod_avx512(cred, s, p));
        _mm512_storeu_si512(dst_lane, _mm512_min_epu32(sum, _mm512_sub_epi32(sum, p)));
    }
    if !dst_tail.is_empty() {
        mul_add_avx2(token.v3(), dst_tail, c, src_tail);
    }
}

/// `dst *= coeff (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u32) {
    check_elem_multiple("mersenne31::mul_assign_avx512", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    let p = _mm512_set1_epi32(P);
    let cred = broadcast(c, p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (dst_groups, dst_rest) = dst_lanes.as_chunks_mut::<SCREEN_LANES>();
    for dst_group in dst_groups {
        let mut d = [_mm512_setzero_si512(); SCREEN_LANES];
        let mut seen = _mm512_setzero_si512();
        for (dv, dst_lane) in d.iter_mut().zip(&*dst_group) {
            *dv = _mm512_loadu_si512(dst_lane);
            seen = _mm512_or_si512(seen, *dv);
        }
        if any_bit31(seen) {
            for v in &mut d {
                *v = min_chain_avx512(*v, p);
            }
        }
        for (dst_lane, dv) in dst_group.iter_mut().zip(&d) {
            _mm512_storeu_si512(dst_lane, mulmod_avx512(cred, *dv, p));
        }
    }
    for dst_lane in dst_rest {
        let vd = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, mulmod_avx512(cred, vd, p));
    }
    if !dst_tail.is_empty() {
        mul_assign_avx2(token.v3(), dst_tail, c);
    }
}

/// `dst = coeff * src (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_into_avx512", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    if c == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let p = _mm512_set1_epi32(P);
    let cred = broadcast(c, p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm512_loadu_si512(src_lane);
        let prod = mulmod_avx512(cred, s, p);
        let out = if any_bit31(s) {
            mulmod_avx512(cred, min_chain_avx512(s, p), p)
        } else {
            prod
        };
        _mm512_storeu_si512(dst_lane, out);
    }
    if !dst_tail.is_empty() {
        mul_into_avx2(token.v3(), dst_tail, c, src_tail);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[archmage::arcane(import_intrinsics)]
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
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm512_loadu_si512(a_lane);
        let vb = _mm512_loadu_si512(b_lane);
        let prod = mulmod_avx512(va, vb, p);
        let out = if any_bit31(_mm512_or_si512(va, vb)) {
            mulmod_avx512(min_chain_avx512(va, p), min_chain_avx512(vb, p), p)
        } else {
            prod
        };
        _mm512_storeu_si512(dst_lane, out);
    }
    if !dst_tail.is_empty() {
        mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::arcane(import_intrinsics)]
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
                *v = min_chain_avx512(*v, p);
            }
            for v in &mut s {
                *v = min_chain_avx512(*v, p);
            }
        }
        for ((dst_lane, dv), sv) in dst_group.iter_mut().zip(&d).zip(&s) {
            _mm512_storeu_si512(dst_lane, mulmod_avx512(*dv, *sv, p));
        }
    }
    for (dst_lane, src_lane) in dst_rest.iter_mut().zip(src_rest) {
        let vd = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        let vs = min_chain_avx512(_mm512_loadu_si512(src_lane), p);
        _mm512_storeu_si512(dst_lane, mulmod_avx512(vd, vs, p));
    }
    if !dst_tail.is_empty() {
        mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst[i] += value (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::add_assign_scalar_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let c = canon_u32(value);
    let svec = _mm512_set1_epi32(c as i32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, addmod(d, svec, p));
    }
    if !dst_tail.is_empty() {
        add_assign_scalar_avx2(token.v3(), dst_tail, c);
    }
}

/// `dst[i] -= value (mod p)`, Mersenne31, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::sub_assign_scalar_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let c = canon_u32(value);
    let svec = _mm512_set1_epi32(c as i32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx512(_mm512_loadu_si512(&*dst_lane), p);
        _mm512_storeu_si512(dst_lane, submod(d, svec, p));
    }
    if !dst_tail.is_empty() {
        sub_assign_scalar_avx2(token.v3(), dst_tail, c);
    }
}

/// Fused single-pass butterfly over `(low, high)` in Mersenne31, AVX-512.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u32,
) {
    check_butterfly_pair(
        "mersenne31::butterfly_assign_avx512",
        low.len(),
        high.len(),
        4,
    );
    butterfly_slice_avx512(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Mersenne31, AVX-512.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 4, `low.len() != high.len()`,
/// or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u32,
) {
    check_butterfly_rows(
        "mersenne31::butterfly_rows_assign_avx512",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        4,
    );
    let bdir = match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    };
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice_avx512(lo_row, hi_row, bdir, twiddle(j));
    }
}

/// Whether every raw `u32` lane is zero modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx512(token: archmage::X64V4Token, row: &[u8]) -> bool {
    check_elem_multiple("mersenne31::is_zero_avx512", row.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (lanes, tail) = row.as_chunks::<64>();
    for lane in lanes {
        let value = min_chain_avx512(_mm512_loadu_si512(lane), p);
        if _mm512_test_epi32_mask(value, value) != 0 {
            return false;
        }
    }
    is_zero_avx2(token.v3(), tail)
}

/// Whether corresponding raw lanes are equal modulo `p`, AVX-512.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx512(token: archmage::X64V4Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "mersenne31::is_equal_avx512",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("mersenne31::is_equal_avx512", left.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (left_lanes, left_tail) = left.as_chunks::<64>();
    let (right_lanes, right_tail) = right.as_chunks::<64>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = min_chain_avx512(_mm512_loadu_si512(left_lane), p);
        let b = min_chain_avx512(_mm512_loadu_si512(right_lane), p);
        if _mm512_cmpneq_epu32_mask(a, b) != 0 {
            return false;
        }
    }
    is_equal_avx2(token.v3(), left_tail, right_tail)
}

/// Canonicalize raw `u32` lanes in place, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8]) {
    check_elem_multiple("mersenne31::canonicalize_assign_avx512", dst.len(), 4);
    let p = _mm512_set1_epi32(P);
    let (lanes, tail) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let value = min_chain_avx512(_mm512_loadu_si512(&*lane), p);
        _mm512_storeu_si512(lane, value);
    }
    canonicalize_assign_avx2(token.v3(), tail);
}
