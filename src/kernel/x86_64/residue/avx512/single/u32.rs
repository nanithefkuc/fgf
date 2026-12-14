//! Four-byte-lane (`u32`) single-row AVX-512 kernels (`X64V4Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::super::{
    add_mod_avx512, combine_halves_avx512, narrow_avx512, normalize_avx512, sub_mod_avx512,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::x86_64::residue::avx2::single::u32 as avx2_u32;
use crate::kernel::x86_64::residue::{U32Params, norm_mu32};
use crate::kernel::x86_64::{
    check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal,
    radix2_dir_to_butterfly,
};

#[archmage::rite(v4)]
fn multiply(a: __m512i, b: __m512i, mu: __m512i, p: __m512i, shift: i32) -> __m512i {
    let e = _mm512_mul_epu32(a, b);
    let o = _mm512_mul_epu32(_mm512_srli_epi64::<32>(a), _mm512_srli_epi64::<32>(b));
    let re = narrow_avx512(e, mu, p, shift);
    let ro = narrow_avx512(o, mu, p, shift);
    _mm512_or_si512(re, _mm512_slli_epi64::<32>(ro))
}

#[archmage::rite(v4)]
#[must_use]
fn shoup64(xc: __m512i, xq: __m512i, p64: __m512i, p_m1: __m512i) -> __m512i {
    let u = _mm512_srli_epi64::<32>(xq);
    let v = _mm512_sub_epi64(xc, _mm512_mul_epu32(u, p64));
    _mm512_mask_sub_epi64(
        v,
        _mm512_cmp_epu64_mask::<{ _MM_CMPINT_NLE }>(v, p_m1),
        v,
        p64,
    )
}

#[archmage::rite(v4)]
#[must_use]
fn mul_shoup_vec(v: __m512i, cv: __m512i, qv: __m512i, p64: __m512i, p_m1: __m512i) -> __m512i {
    let vo = _mm512_shuffle_epi32::<0xB1>(v);
    let re = shoup64(_mm512_mul_epu32(v, cv), _mm512_mul_epu32(v, qv), p64, p_m1);
    let ro = shoup64(
        _mm512_mul_epu32(vo, cv),
        _mm512_mul_epu32(vo, qv),
        p64,
        p_m1,
    );
    combine_halves_avx512(re, ro)
}

#[archmage::rite(v4, import_intrinsics)]
fn butterfly_slice(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, c: u32, q: u32, p: u32) {
    assert!(p > 1 && c < p, "residue::avx512::u32: invalid Shoup pair");
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let cv = _mm512_set1_epi32(c.cast_signed());
    let qv = _mm512_set1_epi32(q.cast_signed());
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<64>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let u = normalize_avx512(_mm512_loadu_si512(&*dl), norm_mu, p32);
        let vh = _mm512_loadu_si512(&*dh);
        let (out_lo, out_hi) = if c == 0 {
            match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => {
                    let v = normalize_avx512(vh, norm_mu, p32);
                    (add_mod_avx512(u, v, p64, p_m1), _mm512_setzero_si512())
                }
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    let v = normalize_avx512(vh, norm_mu, p32);
                    (u, add_mod_avx512(u, v, p64, p_m1))
                }
            }
        } else if c == 1 {
            let v = normalize_avx512(vh, norm_mu, p32);
            match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => {
                    (add_mod_avx512(u, v, p64, p_m1), sub_mod_avx512(u, v, p64))
                }
                ButterflyDir::AdditiveForward => {
                    let s = add_mod_avx512(u, v, p64, p_m1);
                    (s, add_mod_avx512(s, v, p64, p_m1))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_mod_avx512(u, v, p64, p_m1);
                    (add_mod_avx512(u, s, p64, p_m1), s)
                }
            }
        } else {
            match dir {
                ButterflyDir::Dit => {
                    let w = mul_shoup_vec(vh, cv, qv, p64, p_m1);
                    (add_mod_avx512(u, w, p64, p_m1), sub_mod_avx512(u, w, p64))
                }
                ButterflyDir::Dif => {
                    let v = normalize_avx512(vh, norm_mu, p32);
                    let diff = sub_mod_avx512(u, v, p64);
                    (
                        add_mod_avx512(u, v, p64, p_m1),
                        mul_shoup_vec(diff, cv, qv, p64, p_m1),
                    )
                }
                ButterflyDir::AdditiveForward => {
                    let v = normalize_avx512(vh, norm_mu, p32);
                    let w = mul_shoup_vec(v, cv, qv, p64, p_m1);
                    let s = add_mod_avx512(u, w, p64, p_m1);
                    (s, add_mod_avx512(s, v, p64, p_m1))
                }
                ButterflyDir::AdditiveInverse => {
                    let v = normalize_avx512(vh, norm_mu, p32);
                    let s = add_mod_avx512(u, v, p64, p_m1);
                    let w = mul_shoup_vec(s, cv, qv, p64, p_m1);
                    (add_mod_avx512(u, w, p64, p_m1), s)
                }
            }
        };
        _mm512_storeu_si512(dl, out_lo);
        _mm512_storeu_si512(dh, out_hi);
    }
    if !lo_tail.is_empty() {
        avx2_u32::butterfly_slice(lo_tail, hi_tail, dir, c, q, p);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    params: U32Params,
) {
    check_equal(
        "residue::avx512::u32::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx512::u32::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("residue::avx512::u32::mul_elementwise_avx512", dst.len(), 4);
    let p = _mm512_set1_epi64(i64::from(params.p));
    let mu = _mm512_set1_epi64(i64::from(params.barrett_mu));
    let norm_mu = _mm512_set1_epi64(i64::from(params.norm_mu));
    let p32 = _mm512_set1_epi32(params.p.cast_signed());
    let shift = params.shift.cast_signed();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm512_loadu_si512(a_lane);
        let vb = normalize_avx512(_mm512_loadu_si512(b_lane), norm_mu, p32);
        _mm512_storeu_si512(dst_lane, multiply(va, vb, mu, p, shift));
    }
    if !dst_tail.is_empty() {
        avx2_u32::mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail, params);
    }
}

/// `dst[i] *= src[i] (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    params: U32Params,
) {
    check_equal(
        "residue::avx512::u32::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple(
        "residue::avx512::u32::mul_elementwise_assign_avx512",
        dst.len(),
        4,
    );
    let p = _mm512_set1_epi64(i64::from(params.p));
    let mu = _mm512_set1_epi64(i64::from(params.barrett_mu));
    let norm_mu = _mm512_set1_epi64(i64::from(params.norm_mu));
    let p32 = _mm512_set1_epi32(params.p.cast_signed());
    let shift = params.shift.cast_signed();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = _mm512_loadu_si512(&*dst_lane);
        let vs = normalize_avx512(_mm512_loadu_si512(src_lane), norm_mu, p32);
        _mm512_storeu_si512(dst_lane, multiply(vd, vs, mu, p, shift));
    }
    if !dst_tail.is_empty() {
        avx2_u32::mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail, params);
    }
}

/// `dst = c * src (mod p)` via Shoup pair `(c, q)`, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes and `c < p`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    c: u32,
    q: u32,
    p: u32,
) {
    check_equal(
        "residue::avx512::u32::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u32::mul_into_avx512", dst.len(), 4);
    assert!(
        p > 1 && c < p,
        "residue::avx512::u32::mul_into_avx512: invalid Shoup pair"
    );
    let cv = _mm512_set1_epi32(c.cast_signed());
    let qv = _mm512_set1_epi32(q.cast_signed());
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        _mm512_storeu_si512(d, mul_shoup_vec(_mm512_loadu_si512(s), cv, qv, p64, p_m1));
    }
    if !dst_tail.is_empty() {
        avx2_u32::mul_into_avx2(token.v3(), dst_tail, src_tail, c, q, p);
    }
}

/// `dst += c * src (mod p)` via Shoup pair `(c, q)`, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes and `c < p`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    c: u32,
    q: u32,
    p: u32,
) {
    check_equal(
        "residue::avx512::u32::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u32::mul_add_avx512", dst.len(), 4);
    assert!(
        p > 1 && c < p,
        "residue::avx512::u32::mul_add_avx512: invalid Shoup pair"
    );
    let cv = _mm512_set1_epi32(c.cast_signed());
    let qv = _mm512_set1_epi32(q.cast_signed());
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let normed = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        let prod = mul_shoup_vec(_mm512_loadu_si512(s), cv, qv, p64, p_m1);
        _mm512_storeu_si512(d, add_mod_avx512(normed, prod, p64, p_m1));
    }
    if !dst_tail.is_empty() {
        avx2_u32::mul_add_avx2(token.v3(), dst_tail, src_tail, c, q, p);
    }
}

/// `dst *= c (mod p)` via Shoup pair `(c, q)`, AVX-512.
///
/// # Panics
/// Panics if `dst` has a partial lane or `c >= p`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], c: u32, q: u32, p: u32) {
    check_elem_multiple("residue::avx512::u32::mul_assign_avx512", dst.len(), 4);
    assert!(
        p > 1 && c < p,
        "residue::avx512::u32::mul_assign_avx512: invalid Shoup pair"
    );
    let cv = _mm512_set1_epi32(c.cast_signed());
    let qv = _mm512_set1_epi32(q.cast_signed());
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let prod = mul_shoup_vec(_mm512_loadu_si512(&*d), cv, qv, p64, p_m1);
        _mm512_storeu_si512(d, prod);
    }
    if !dst_tail.is_empty() {
        avx2_u32::mul_assign_avx2(token.v3(), dst_tail, c, q, p);
    }
}

/// `dst += src (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u32) {
    check_equal(
        "residue::avx512::u32::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u32::add_assign_avx512", dst.len(), 4);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        let b = normalize_avx512(_mm512_loadu_si512(s), norm_mu, p32);
        _mm512_storeu_si512(d, add_mod_avx512(a, b, p64, p_m1));
    }
    if !dst_tail.is_empty() {
        avx2_u32::add_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst -= src (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u32) {
    check_equal(
        "residue::avx512::u32::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u32::sub_assign_avx512", dst.len(), 4);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        let b = normalize_avx512(_mm512_loadu_si512(s), norm_mu, p32);
        _mm512_storeu_si512(d, sub_mod_avx512(a, b, p64));
    }
    if !dst_tail.is_empty() {
        avx2_u32::sub_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst = a - b (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes.
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8], p: u32) {
    check_equal(
        "residue::avx512::u32::sub_into_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx512::u32::sub_into_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("residue::avx512::u32::sub_into_avx512", dst.len(), 4);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = normalize_avx512(_mm512_loadu_si512(x), norm_mu, p32);
        let vb = normalize_avx512(_mm512_loadu_si512(y), norm_mu, p32);
        _mm512_storeu_si512(d, sub_mod_avx512(va, vb, p64));
    }
    if !dst_tail.is_empty() {
        avx2_u32::sub_into_avx2(token.v3(), dst_tail, a_tail, b_tail, p);
    }
}

/// `dst[i] += value (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics on a partial 4-byte lane.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u32, p: u32) {
    check_elem_multiple(
        "residue::avx512::u32::add_assign_scalar_avx512",
        dst.len(),
        4,
    );
    let c = value % p;
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let svec = _mm512_set1_epi32(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let a = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        _mm512_storeu_si512(d, add_mod_avx512(a, svec, p64, p_m1));
    }
    if !dst_tail.is_empty() {
        avx2_u32::add_assign_scalar_avx2(token.v3(), dst_tail, c, p);
    }
}

/// `dst[i] -= value (mod p)` over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics on a partial 4-byte lane.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u32, p: u32) {
    check_elem_multiple(
        "residue::avx512::u32::sub_assign_scalar_avx512",
        dst.len(),
        4,
    );
    let c = value % p;
    let p64 = _mm512_set1_epi64(i64::from(p));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let svec = _mm512_set1_epi32(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let a = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        _mm512_storeu_si512(d, sub_mod_avx512(a, svec, p64));
    }
    if !dst_tail.is_empty() {
        avx2_u32::sub_assign_scalar_avx2(token.v3(), dst_tail, c, p);
    }
}

/// Elementwise single-pass butterfly over 4-byte lanes, AVX-512.
///
/// # Panics
/// Panics if buffer lengths differ, hold partial lanes, or `c >= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u32,
    q: u32,
    p: u32,
) {
    check_butterfly_pair(
        "residue::avx512::u32::butterfly_assign_avx512",
        low.len(),
        high.len(),
        4,
    );
    butterfly_slice(low, high, dir, c, q, p);
}

/// Row-batched single-pass radix-2 butterfly over 4-byte lanes, AVX-512.
///
/// `twiddle(j)` yields the packed Shoup word `u64::from(c) | (u64::from(q) << 32)`.
///
/// # Panics
/// Panics if geometry is invalid or any twiddle has `c >= p`.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::used_underscore_binding
)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: u32,
) {
    check_butterfly_rows(
        "residue::avx512::u32::butterfly_rows_assign_avx512",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        4,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let word = twiddle(j);
        butterfly_slice(lo_row, hi_row, bdir, word as u32, (word >> 32) as u32, p);
    }
}

/// Whether every 4-byte lane is zero modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial 4-byte lane.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx512(token: archmage::X64V4Token, row: &[u8], p: u32) -> bool {
    check_elem_multiple("residue::avx512::u32::is_zero_avx512", row.len(), 4);
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let zero = _mm512_setzero_si512();
    let (lanes, tail) = row.as_chunks::<64>();
    for lane in lanes {
        let v = normalize_avx512(_mm512_loadu_si512(lane), norm_mu, p32);
        if _mm512_cmpneq_epu32_mask(v, zero) != 0 {
            return false;
        }
    }
    tail.is_empty() || avx2_u32::is_zero_avx2(token.v3(), tail, p)
}

/// Whether corresponding 4-byte lanes are equal modulo `p`, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 4-byte lanes.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx512(token: archmage::X64V4Token, left: &[u8], right: &[u8], p: u32) -> bool {
    check_equal(
        "residue::avx512::u32::is_equal_avx512",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("residue::avx512::u32::is_equal_avx512", left.len(), 4);
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let (left_lanes, left_tail) = left.as_chunks::<64>();
    let (right_lanes, right_tail) = right.as_chunks::<64>();
    for (l, r) in left_lanes.iter().zip(right_lanes) {
        let a = normalize_avx512(_mm512_loadu_si512(l), norm_mu, p32);
        let b = normalize_avx512(_mm512_loadu_si512(r), norm_mu, p32);
        if _mm512_cmpneq_epu32_mask(a, b) != 0 {
            return false;
        }
    }
    left_tail.is_empty() || avx2_u32::is_equal_avx2(token.v3(), left_tail, right_tail, p)
}

/// Canonicalize raw 4-byte lanes in place modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial 4-byte lane.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], p: u32) {
    check_elem_multiple(
        "residue::avx512::u32::canonicalize_assign_avx512",
        dst.len(),
        4,
    );
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let (lanes, tail) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let v = normalize_avx512(_mm512_loadu_si512(&*lane), norm_mu, p32);
        _mm512_storeu_si512(lane, v);
    }
    if !tail.is_empty() {
        avx2_u32::canonicalize_assign_avx2(token.v3(), tail, p);
    }
}
