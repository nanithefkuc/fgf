//! Mersenne31 (`u32` lanes) SSE4.2 kernels (`X64V2Token`).

use super::super::{check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal};
use super::{
    MODULUS, P, canon_u32, tail_add_assign, tail_add_scalar, tail_butterfly,
    tail_canonicalize_assign, tail_is_equal, tail_is_zero, tail_mul_add, tail_mul_assign,
    tail_mul_elementwise, tail_mul_elementwise_assign, tail_mul_into, tail_sub_assign,
    tail_sub_into, tail_sub_scalar,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Canonicalize arbitrary raw `u32` lanes below `p` in two subtract-and-min steps.
#[archmage::rite(v2)]
pub(in crate::kernel::x86_64) fn min_chain_sse42(x: __m128i, p: __m128i) -> __m128i {
    let u = _mm_min_epu32(x, _mm_sub_epi32(x, p));
    _mm_min_epu32(u, _mm_sub_epi32(u, p))
}

/// Reduces operands for multiplication to `0..=p`.
#[archmage::rite(v2)]
#[must_use]
fn mul_input(x: __m128i, p: __m128i) -> __m128i {
    if _mm_movemask_ps(_mm_castsi128_ps(x)) == 0 {
        x
    } else {
        min_chain_sse42(x, p)
    }
}

/// `a + b (mod p)` for canonical (`< p`) inputs.
#[archmage::rite(v2)]
#[inline]
pub(super) fn addmod(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let sum = _mm_add_epi32(a, b);
    _mm_min_epu32(sum, _mm_sub_epi32(sum, p))
}

/// `a - b (mod p)` for canonical (`< p`) inputs.
#[archmage::rite(v2)]
#[inline]
pub(super) fn submod(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let diff = _mm_sub_epi32(a, b);
    _mm_min_epu32(diff, _mm_add_epi32(diff, p))
}

/// `a * b (mod p)` over four 31-bit lanes (`0..=p` in, canonical `< p` out).
#[archmage::rite(v2)]
pub(super) fn mulmod(a: __m128i, b: __m128i, p: __m128i) -> __m128i {
    let a_hi = _mm_srli_epi64::<32>(a);
    let b_hi = _mm_srli_epi64::<32>(b);
    let p_ev = _mm_mul_epu32(a, b);
    let p_od = _mm_mul_epu32(a_hi, b_hi);
    let fold_ev = _mm_add_epi32(
        _mm_and_si128(p_ev, p),
        _mm_and_si128(_mm_srli_epi64::<31>(p_ev), p),
    );
    let fold_od = _mm_add_epi32(
        _mm_and_si128(p_od, p),
        _mm_and_si128(_mm_srli_epi64::<31>(p_od), p),
    );
    let t = _mm_castps_si128(_mm_shuffle_ps::<0x88>(
        _mm_castsi128_ps(fold_ev),
        _mm_castsi128_ps(fold_od),
    ));
    let u = _mm_shuffle_epi32::<0xD8>(t);
    _mm_min_epu32(u, _mm_sub_epi32(u, p))
}

/// Fused single-pass butterfly over one 16-byte lane pair `(u_raw, v_raw)`.
#[archmage::rite(v2)]
#[allow(clippy::cast_possible_wrap)]
fn butterfly_lanes(
    u_raw: __m128i,
    v_raw: __m128i,
    dir: ButterflyDir,
    w: u32,
    w_vec: __m128i,
    p: __m128i,
) -> (__m128i, __m128i) {
    let u = min_chain_sse42(u_raw, p);
    if w == 0 {
        return match dir {
            ButterflyDir::Dit => (u, u),
            ButterflyDir::Dif => (addmod(u, min_chain_sse42(v_raw, p), p), _mm_setzero_si128()),
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                (u, addmod(u, min_chain_sse42(v_raw, p), p))
            }
        };
    }
    let v = min_chain_sse42(v_raw, p);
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
            let wb = mulmod(v, w_vec, p);
            (addmod(u, wb, p), submod(u, wb, p))
        }
        ButterflyDir::Dif => (addmod(u, v, p), mulmod(submod(u, v, p), w_vec, p)),
        ButterflyDir::AdditiveForward => {
            let s = addmod(u, mulmod(v, w_vec, p), p);
            (s, addmod(s, v, p))
        }
        ButterflyDir::AdditiveInverse => {
            let s = addmod(u, v, p);
            (addmod(u, mulmod(s, w_vec, p), p), s)
        }
    }
}

#[archmage::rite(v2, import_intrinsics)]
#[allow(clippy::cast_possible_wrap)]
pub(super) fn butterfly_slice_sse42(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u32,
) {
    let w = canon_u32(twiddle);
    let p = _mm_set1_epi32(P);
    let w_vec = _mm_set1_epi32(w as i32);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<16>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<16>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let (out_lo, out_hi) = butterfly_lanes(
            _mm_loadu_si128(&*dl),
            _mm_loadu_si128(&*dh),
            dir,
            w,
            w_vec,
            p,
        );
        _mm_storeu_si128(dl, out_lo);
        _mm_storeu_si128(dh, out_hi);
    }
    tail_butterfly(lo_tail, hi_tail, dir, w);
}

/// `dst += src (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::add_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::add_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
            _mm_storeu_si128(dst_lane, addmod(d, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, addmod(d, s, p));
    }
    tail_add_assign(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::sub_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::sub_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
            _mm_storeu_si128(dst_lane, submod(d, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        let s = min_chain_sse42(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, submod(d, s, p));
    }
    tail_sub_assign(dst_tail, src_tail);
}

/// `dst = a - b (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal("mersenne31::sub_into_sse42", "dst", dst.len(), "a", a.len());
    check_equal("mersenne31::sub_into_sse42", "dst", dst.len(), "b", b.len());
    check_elem_multiple("mersenne31::sub_into_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a.as_chunks::<16>();
    let (b_lanes, b_tail) = b.as_chunks::<16>();
    for ((dl, al), bl) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let av = min_chain_sse42(_mm_loadu_si128(al), p);
        let bv = min_chain_sse42(_mm_loadu_si128(bl), p);
        _mm_storeu_si128(dl, submod(av, bv, p));
    }
    tail_sub_into(dst_tail, a_tail, b_tail);
}

/// `dst += coeff * src (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_add_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_add_sse42", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 0 {
        return;
    }
    if c == 1 {
        add_assign_sse42(_token, dst, src);
        return;
    }
    let p = _mm_set1_epi32(P);
    let cred = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let prod = mulmod(cred, mul_input(_mm_loadu_si128(src_lane), p), p);
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            _mm_storeu_si128(dst_lane, addmod(d, prod, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let prod = mulmod(cred, mul_input(_mm_loadu_si128(src_lane), p), p);
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, addmod(d, prod, p));
    }
    tail_mul_add(dst_tail, c, src_tail);
}

/// `dst *= coeff (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u32) {
    check_elem_multiple("mersenne31::mul_assign_sse42", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    let p = _mm_set1_epi32(P);
    let cred = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        for dst_lane in dst_lanes {
            let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(cred, d, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = mul_input(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(cred, d, p));
    }
    tail_mul_assign(dst_tail, c);
}

/// `dst = coeff * src (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_sse42(_token: archmage::X64V2Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_into_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_into_sse42", dst.len(), 4);
    let c = canon_u32(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    if c == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let p = _mm_set1_epi32(P);
    let cred = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = mul_input(_mm_loadu_si128(src_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(cred, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(cred, s, p));
    }
    tail_mul_into(dst_tail, c, src_tail);
}

/// `dst[i] = a[i] * b[i] (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_sse42(_token: archmage::X64V2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "mersenne31::mul_elementwise_sse42",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_tiles, a_rest) = a.as_chunks::<64>();
    let (b_tiles, b_rest) = b.as_chunks::<64>();
    for (dst_tile, (a_tile, b_tile)) in dst_tiles.iter_mut().zip(a_tiles.iter().zip(b_tiles)) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (a_lanes, _) = a_tile.as_chunks::<16>();
        let (b_lanes, _) = b_tile.as_chunks::<16>();
        for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let va = mul_input(_mm_loadu_si128(a_lane), p);
            let vb = mul_input(_mm_loadu_si128(b_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(va, vb, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (a_lanes, a_tail) = a_rest.as_chunks::<16>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<16>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = mul_input(_mm_loadu_si128(a_lane), p);
        let vb = mul_input(_mm_loadu_si128(b_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(va, vb, p));
    }
    tail_mul_elementwise(dst_tail, a_tail, b_tail);
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_assign_sse42",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_rest) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let vd = mul_input(_mm_loadu_si128(&*dst_lane), p);
            let vs = mul_input(_mm_loadu_si128(src_lane), p);
            _mm_storeu_si128(dst_lane, mulmod(vd, vs, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = mul_input(_mm_loadu_si128(&*dst_lane), p);
        let vs = mul_input(_mm_loadu_si128(src_lane), p);
        _mm_storeu_si128(dst_lane, mulmod(vd, vs, p));
    }
    tail_mul_elementwise_assign(dst_tail, src_tail);
}

/// `dst[i] += value (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::add_assign_scalar_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let c = canon_u32(value);
    let svec = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        for dst_lane in dst_lanes {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            _mm_storeu_si128(dst_lane, addmod(d, svec, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, addmod(d, svec, p));
    }
    tail_add_scalar(dst_tail, c);
}

/// `dst[i] -= value (mod p)`, Mersenne31, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_sse42(_token: archmage::X64V2Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::sub_assign_scalar_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let c = canon_u32(value);
    let svec = _mm_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        for dst_lane in dst_lanes {
            let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
            _mm_storeu_si128(dst_lane, submod(d, svec, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let d = min_chain_sse42(_mm_loadu_si128(&*dst_lane), p);
        _mm_storeu_si128(dst_lane, submod(d, svec, p));
    }
    tail_sub_scalar(dst_tail, c);
}

/// Fused single-pass butterfly over `(low, high)` in Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_sse42(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u32,
) {
    check_butterfly_pair(
        "mersenne31::butterfly_assign_sse42",
        low.len(),
        high.len(),
        4,
    );
    butterfly_slice_sse42(low, high, dir, twiddle);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Mersenne31, SSE4.2.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 4, `low.len() != high.len()`,
/// or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_sse42(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u32,
) {
    check_butterfly_rows(
        "mersenne31::butterfly_rows_assign_sse42",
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
        butterfly_slice_sse42(lo_row, hi_row, bdir, twiddle(j));
    }
}

/// Whether every raw `u32` lane is zero modulo `p`, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_sse42(_token: archmage::X64V2Token, row: &[u8]) -> bool {
    check_elem_multiple("mersenne31::is_zero_sse42", row.len(), 4);
    let p = _mm_set1_epi32(P);
    let (lanes, tail) = row.as_chunks::<16>();
    for lane in lanes {
        let value = min_chain_sse42(_mm_loadu_si128(lane), p);
        if _mm_testz_si128(value, value) == 0 {
            return false;
        }
    }
    tail_is_zero(tail)
}

/// Whether corresponding raw lanes are equal modulo `p`, SSE4.2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_sse42(_token: archmage::X64V2Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "mersenne31::is_equal_sse42",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("mersenne31::is_equal_sse42", left.len(), 4);
    let p = _mm_set1_epi32(P);
    let (left_lanes, left_tail) = left.as_chunks::<16>();
    let (right_lanes, right_tail) = right.as_chunks::<16>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = min_chain_sse42(_mm_loadu_si128(left_lane), p);
        let b = min_chain_sse42(_mm_loadu_si128(right_lane), p);
        if _mm_movemask_epi8(_mm_cmpeq_epi32(a, b)) != 0xFFFF {
            return false;
        }
    }
    tail_is_equal(left_tail, right_tail)
}

/// Canonicalize raw `u32` lanes in place, SSE4.2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_sse42(_token: archmage::X64V2Token, dst: &mut [u8]) {
    check_elem_multiple("mersenne31::canonicalize_assign_sse42", dst.len(), 4);
    let p = _mm_set1_epi32(P);
    let (lanes, tail) = dst.as_chunks_mut::<16>();
    for lane in lanes {
        let value = min_chain_sse42(_mm_loadu_si128(&*lane), p);
        _mm_storeu_si128(lane, value);
    }
    tail_canonicalize_assign(tail);
}
