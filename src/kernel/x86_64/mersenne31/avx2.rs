//! Mersenne31 (`u32` lanes) AVX2 kernels (`X64V3Token`).

use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::sse42::{
    butterfly_slice_sse42, canonicalize_assign_sse42, is_equal_sse42, is_zero_sse42,
};
use super::{
    Coeffs, MODULUS, P, canon_u32, tail_add_assign, tail_add_scalar, tail_mul_add, tail_mul_assign,
    tail_mul_elementwise, tail_mul_elementwise_assign, tail_mul_into, tail_sub_assign,
    tail_sub_into, tail_sub_scalar,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::Matrix;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Canonicalize arbitrary raw `u32` lanes below `p` in two subtract-and-min steps.
#[archmage::rite(v3)]
pub(in crate::kernel::x86_64) fn min_chain_avx2(x: __m256i, p: __m256i) -> __m256i {
    let u = _mm256_min_epu32(x, _mm256_sub_epi32(x, p));
    _mm256_min_epu32(u, _mm256_sub_epi32(u, p))
}

/// Reduce multiplication inputs to `0..=p`.
#[archmage::rite(v3)]
#[must_use]
fn mul_input(x: __m256i, p: __m256i) -> __m256i {
    if _mm256_movemask_ps(_mm256_castsi256_ps(x)) == 0 {
        x
    } else {
        min_chain_avx2(x, p)
    }
}

/// `a + b (mod p)` for canonical (`< p`) inputs.
#[archmage::rite(v3)]
#[inline]
pub(super) fn addmod(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let sum = _mm256_add_epi32(a, b);
    _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p))
}

/// `a - b (mod p)` for canonical (`< p`) inputs.
#[archmage::rite(v3)]
#[inline]
pub(super) fn submod(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let diff = _mm256_sub_epi32(a, b);
    _mm256_min_epu32(diff, _mm256_add_epi32(diff, p))
}

/// `a * b (mod p)` over eight 31-bit lanes (`0..=p` in, canonical `< p` out).
#[archmage::rite(v3)]
#[must_use]
pub(in crate::kernel::x86_64) fn mulmod_avx2(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let a_odd = _mm256_srli_epi64::<31>(a);
    let b_odd = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(b)));
    let prod_odd_dbl = _mm256_mul_epu32(a_odd, b_odd);
    let prod_evn = _mm256_mul_epu32(a, b);
    let prod_odd_lo = _mm256_slli_epi64::<31>(prod_odd_dbl);
    let prod_evn_hi = _mm256_srli_epi64::<31>(prod_evn);
    let lo_dirty = _mm256_blend_epi32::<0b1010_1010>(prod_evn, prod_odd_lo);
    let hi = _mm256_blend_epi32::<0b1010_1010>(prod_evn_hi, prod_odd_dbl);
    let lo = _mm256_and_si256(lo_dirty, p);
    let t = _mm256_add_epi32(lo, hi);
    _mm256_min_epu32(t, _mm256_sub_epi32(t, p))
}

/// Fused single-pass butterfly over one 32-byte lane pair `(u_raw, v_raw)`.
#[archmage::rite(v3)]
#[allow(clippy::cast_possible_wrap)]
pub(super) fn butterfly_lanes_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    dir: ButterflyDir,
    w: u32,
    w_vec: __m256i,
    p: __m256i,
) -> (__m256i, __m256i) {
    let u = min_chain_avx2(u_raw, p);
    if w == 0 {
        return match dir {
            ButterflyDir::Dit => (u, u),
            ButterflyDir::Dif => (
                addmod(u, min_chain_avx2(v_raw, p), p),
                _mm256_setzero_si256(),
            ),
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                (u, addmod(u, min_chain_avx2(v_raw, p), p))
            }
        };
    }
    let v = min_chain_avx2(v_raw, p);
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
            let wb = mulmod_avx2(v, w_vec, p);
            (addmod(u, wb, p), submod(u, wb, p))
        }
        ButterflyDir::Dif => (addmod(u, v, p), mulmod_avx2(submod(u, v, p), w_vec, p)),
        ButterflyDir::AdditiveForward => {
            let s = addmod(u, mulmod_avx2(v, w_vec, p), p);
            (s, addmod(s, v, p))
        }
        ButterflyDir::AdditiveInverse => {
            let s = addmod(u, v, p);
            (addmod(u, mulmod_avx2(s, w_vec, p), p), s)
        }
    }
}

#[archmage::rite(v3, import_intrinsics)]
#[allow(clippy::cast_possible_wrap)]
pub(super) fn butterfly_slice_avx2(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u32,
) {
    let w = canon_u32(twiddle);
    let p = _mm256_set1_epi32(P);
    let w_vec = _mm256_set1_epi32(w as i32);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<32>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes_avx2(
            _mm256_loadu_si256(&*dl),
            _mm256_loadu_si256(&*dh),
            dir,
            w,
            w_vec,
            p,
        );
        _mm256_storeu_si256(dl, out_lo);
        _mm256_storeu_si256(dh, out_hi);
    }
    butterfly_slice_sse42(lo_tail, hi_tail, dir, w);
}

/// `dst += src (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::add_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
            let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
            _mm256_storeu_si256(dst_lane, addmod(d, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, addmod(d, s, p));
    }
    tail_add_assign(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::sub_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
            let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
            _mm256_storeu_si256(dst_lane, submod(d, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, submod(d, s, p));
    }
    tail_sub_assign(dst_tail, src_tail);
}

/// `dst = a - b (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal("mersenne31::sub_into_avx2", "dst", dst.len(), "a", a.len());
    check_equal("mersenne31::sub_into_avx2", "dst", dst.len(), "b", b.len());
    check_elem_multiple("mersenne31::sub_into_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dl, al), bl) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let av = min_chain_avx2(_mm256_loadu_si256(al), p);
        let bv = min_chain_avx2(_mm256_loadu_si256(bl), p);
        _mm256_storeu_si256(dl, submod(av, bv, p));
    }
    tail_sub_into(dst_tail, a_tail, b_tail);
}

/// `dst += coeff * src (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_add_avx2", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 0 {
        return;
    }
    if c == 1 {
        add_assign_avx2(_token, dst, src);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let cred = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let prod = mulmod_avx2(cred, mul_input(_mm256_loadu_si256(src_lane), p), p);
            let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
            let sum = _mm256_add_epi32(d, prod);
            _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let prod = mulmod_avx2(cred, mul_input(_mm256_loadu_si256(src_lane), p), p);
        let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        let sum = _mm256_add_epi32(d, prod);
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
    }
    tail_mul_add(dst_tail, c, src_tail);
}

/// `dst *= coeff (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u32) {
    check_elem_multiple("mersenne31::mul_assign_avx2", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let cred = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dst_lanes {
            let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
            _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, d, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, d, p));
    }
    tail_mul_assign(dst_tail, c);
}

/// `dst = coeff * src (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_into_avx2", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    if c == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let p = _mm256_set1_epi32(P);
    let cred = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = mul_input(_mm256_loadu_si256(src_lane), p);
            _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, s, p));
    }
    tail_mul_into(dst_tail, c, src_tail);
}

/// `dst[i] = a[i] * b[i] (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "mersenne31::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (a_tiles, a_rest) = a.as_chunks::<128>();
    let (b_tiles, b_rest) = b.as_chunks::<128>();
    for (dst_tile, (a_tile, b_tile)) in dst_tiles.iter_mut().zip(a_tiles.iter().zip(b_tiles)) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (a_lanes, _) = a_tile.as_chunks::<32>();
        let (b_lanes, _) = b_tile.as_chunks::<32>();
        let va = [
            _mm256_loadu_si256(&a_lanes[0]),
            _mm256_loadu_si256(&a_lanes[1]),
            _mm256_loadu_si256(&a_lanes[2]),
            _mm256_loadu_si256(&a_lanes[3]),
        ];
        let vb = [
            _mm256_loadu_si256(&b_lanes[0]),
            _mm256_loadu_si256(&b_lanes[1]),
            _mm256_loadu_si256(&b_lanes[2]),
            _mm256_loadu_si256(&b_lanes[3]),
        ];
        let tile_or = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(va[0], va[1]), _mm256_or_si256(va[2], va[3])),
            _mm256_or_si256(_mm256_or_si256(vb[0], vb[1]), _mm256_or_si256(vb[2], vb[3])),
        );
        if _mm256_movemask_ps(_mm256_castsi256_ps(tile_or)) == 0 {
            for ((dst_lane, &x), &y) in dst_lanes.iter_mut().zip(va.iter()).zip(vb.iter()) {
                _mm256_storeu_si256(dst_lane, mulmod_avx2(x, y, p));
            }
        } else {
            for ((dst_lane, &x), &y) in dst_lanes.iter_mut().zip(va.iter()).zip(vb.iter()) {
                _mm256_storeu_si256(dst_lane, mulmod_avx2(mul_input(x, p), mul_input(y, p), p));
            }
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a_rest.as_chunks::<32>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = mul_input(_mm256_loadu_si256(a_lane), p);
        let vb = mul_input(_mm256_loadu_si256(b_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(va, vb, p));
    }
    tail_mul_elementwise(dst_tail, a_tail, b_tail);
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let vd = mul_input(_mm256_loadu_si256(&*dst_lane), p);
            let vs = mul_input(_mm256_loadu_si256(src_lane), p);
            _mm256_storeu_si256(dst_lane, mulmod_avx2(vd, vs, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        let vs = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(vd, vs, p));
    }
    tail_mul_elementwise_assign(dst_tail, src_tail);
}

/// `dst[i] += value (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::add_assign_scalar_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let c = canon_u32(value);
    let svec = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dst_lanes {
            let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
            _mm256_storeu_si256(dst_lane, addmod(d, svec, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, addmod(d, svec, p));
    }
    tail_add_scalar(dst_tail, c);
}

/// `dst[i] -= value (mod p)`, Mersenne31, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::sub_assign_scalar_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let c = canon_u32(value);
    let svec = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dst_lanes {
            let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
            _mm256_storeu_si256(dst_lane, submod(d, svec, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, submod(d, svec, p));
    }
    tail_sub_scalar(dst_tail, c);
}

/// Fused single-pass butterfly over `(low, high)` in Mersenne31, AVX2.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u32,
) {
    check_butterfly_pair(
        "mersenne31::butterfly_assign_avx2",
        low.len(),
        high.len(),
        4,
    );
    butterfly_slice_avx2(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Mersenne31, AVX2.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 4, `low.len() != high.len()`,
/// or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u32,
) {
    check_butterfly_rows(
        "mersenne31::butterfly_rows_assign_avx2",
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
        butterfly_slice_avx2(lo_row, hi_row, bdir, twiddle(j));
    }
}

/// Whether every raw `u32` lane is zero modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx2(token: archmage::X64V3Token, row: &[u8]) -> bool {
    check_elem_multiple("mersenne31::is_zero_avx2", row.len(), 4);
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

/// Whether corresponding raw lanes are equal modulo `p`, AVX2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx2(token: archmage::X64V3Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "mersenne31::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("mersenne31::is_equal_avx2", left.len(), 4);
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

/// Canonicalize raw `u32` lanes in place, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx2(token: archmage::X64V3Token, dst: &mut [u8]) {
    check_elem_multiple("mersenne31::canonicalize_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let value = min_chain_avx2(_mm256_loadu_si256(&*lane), p);
        _mm256_storeu_si256(lane, value);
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
    check_elem_multiple("mersenne31::gather_avx2", dst.len(), 4);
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
    if !OVERWRITE && (0..coeffs.count()).all(|i| canon_u32(coeffs.coeff(i)) == 0) {
        return;
    }
    let p = _mm256_set1_epi32(P);
    let full = dst.len() / 32 * 32;
    for offset in (0..full).step_by(32) {
        let mut acc = if OVERWRITE {
            _mm256_setzero_si256()
        } else {
            let lane: &[u8; 32] = dst[offset..offset + 32].try_into().expect("32-byte lane");
            min_chain_avx2(_mm256_loadu_si256(lane), p)
        };
        for (i, &src) in srcs.iter().enumerate() {
            let c = canon_u32(coeffs.coeff(i));
            if c == 0 {
                continue;
            }
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = mul_input(_mm256_loadu_si256(lane), p);
            let prod = if c == 1 {
                min_chain_avx2(x, p)
            } else {
                mulmod_avx2(x, _mm256_set1_epi32(c.cast_signed()), p)
            };
            acc = addmod(acc, prod, p);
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
pub fn mul_add_matrix_avx2<M: Matrix<u32> + ?Sized>(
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
pub fn mul_into_matrix_avx2<M: Matrix<u32> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    matrix_contiguous_impl_avx2::<true, M>(rows, row_len, nrows, terms);
}

#[archmage::rite(v3, import_intrinsics)]
fn matrix_contiguous_impl_avx2<const OVERWRITE: bool, M: Matrix<u32> + ?Sized>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elem_multiple("mersenne31::matrix_avx2", row_len, 4);
    let used = nrows
        .checked_mul(row_len)
        .expect("mersenne31::matrix_avx2: row geometry overflows");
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
    let p = _mm256_set1_epi32(P);
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<4, OVERWRITE, M>(group, first, row_len, terms, p);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<2, OVERWRITE, M>(group, first, row_len, terms, p);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked rows")];
        matrix_group_avx2::<1, OVERWRITE, M>(group, first, row_len, terms, p);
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
pub fn mul_add_matrix_rows_avx2<M: Matrix<u32> + ?Sized>(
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
pub fn mul_into_matrix_rows_avx2<M: Matrix<u32> + ?Sized>(
    _token: archmage::X64V3Token,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    matrix_rows_impl_avx2::<true, M>(dsts, terms);
}

#[archmage::rite(v3, import_intrinsics)]
fn matrix_rows_impl_avx2<const OVERWRITE: bool, M: Matrix<u32> + ?Sized>(
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    let row_len = dsts[0].len();
    check_elem_multiple("mersenne31::matrix_rows_avx2", row_len, 4);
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
    let p = _mm256_set1_epi32(P);
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group_avx2::<4, OVERWRITE, M>([r0, r1, r2, r3], first, row_len, terms, p);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group_avx2::<2, OVERWRITE, M>([r0, r1], first, row_len, terms, p);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group_avx2::<1, OVERWRITE, M>([r0], first, row_len, terms, p);
    }
}

#[archmage::rite(v3, import_intrinsics)]
fn matrix_group_avx2<const N: usize, const OVERWRITE: bool, M: Matrix<u32> + ?Sized>(
    mut rows: [&mut [u8]; N],
    first: usize,
    row_len: usize,
    terms: &M,
    p: __m256i,
) {
    let nterms = terms.len();
    let full = row_len / 32 * 32;
    let active: [bool; N] = if OVERWRITE {
        [true; N]
    } else {
        core::array::from_fn(|k| {
            (0..nterms).any(|t| canon_u32(terms.coefficient(t, first + k)) != 0)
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
                min_chain_avx2(_mm256_loadu_si256(lane), p)
            })
        };
        for term in 0..nterms {
            let src = terms.source(term);
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = mul_input(_mm256_loadu_si256(lane), p);
            for (k, a) in acc.iter_mut().enumerate() {
                let c = canon_u32(terms.coefficient(term, first + k));
                if c == 0 {
                    continue;
                }
                let prod = if c == 1 {
                    min_chain_avx2(x, p)
                } else {
                    mulmod_avx2(x, _mm256_set1_epi32(c.cast_signed()), p)
                };
                *a = addmod(*a, prod, p);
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
