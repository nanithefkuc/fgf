//! Eight-byte-lane (odd `p`, Montgomery REDC) single-row AVX-512 kernels (`X64V4Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::x86_64::residue::avx2::single::u64 as avx2_u64;
use crate::kernel::x86_64::residue::{check_u64_odd, mont_r_u64, mont_r2_u64, neg_inv_mod2_64};
use crate::kernel::x86_64::{
    check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal,
    radix2_dir_to_butterfly,
};

#[archmage::rite(v4)]
fn gt_epu64(a: __m512i, b: __m512i) -> __m512i {
    let mask = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_NLE }>(a, b);
    _mm512_maskz_set1_epi64(mask, -1)
}

#[archmage::rite(v4)]
fn mul_wide(x: __m512i, y: __m512i) -> (__m512i, __m512i) {
    let x_hi = _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(x)));
    let y_hi = _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(y)));
    let ll = _mm512_mul_epu32(x, y);
    let lh = _mm512_mul_epu32(x, y_hi);
    let hl = _mm512_mul_epu32(x_hi, y);
    let hh = _mm512_mul_epu32(x_hi, y_hi);
    let ll_hi = _mm512_srli_epi64::<32>(ll);
    let t0 = _mm512_add_epi64(hl, ll_hi);
    let t0_lo = _mm512_and_si512(t0, _mm512_set1_epi64(0xFFFF_FFFF));
    let t0_hi = _mm512_srli_epi64::<32>(t0);
    let t1 = _mm512_add_epi64(lh, t0_lo);
    let t2 = _mm512_add_epi64(hh, t0_hi);
    let hi = _mm512_add_epi64(t2, _mm512_srli_epi64::<32>(t1));
    let lo = _mm512_or_si512(
        _mm512_and_si512(ll, _mm512_set1_epi64(0xFFFF_FFFF)),
        _mm512_slli_epi64::<32>(t1),
    );
    (hi, lo)
}

#[archmage::rite(v4)]
fn redc64_lanes(t_hi: __m512i, t_lo: __m512i, ninv: __m512i, p: __m512i, pm1: __m512i) -> __m512i {
    let m = _mm512_mullo_epi64(t_lo, ninv);
    let (mp_hi, mp_lo) = mul_wide(m, p);
    let n_lo = _mm512_add_epi64(t_lo, mp_lo);
    let c_lo = gt_epu64(t_lo, n_lo);
    let hi_sum = _mm512_add_epi64(t_hi, mp_hi);
    let c_a = gt_epu64(t_hi, hi_sum);
    let n_hi = _mm512_sub_epi64(hi_sum, c_lo);
    let c_b = gt_epu64(hi_sum, n_hi);
    let top = _mm512_or_si512(c_a, c_b);
    let mask = _mm512_or_si512(top, gt_epu64(n_hi, pm1));
    _mm512_sub_epi64(n_hi, _mm512_and_si512(mask, p))
}

#[archmage::rite(v4)]
fn addmod64(a: __m512i, b: __m512i, p: __m512i, pm1: __m512i) -> __m512i {
    let sum = _mm512_add_epi64(a, b);
    let borrow = gt_epu64(sum, pm1);
    let wrapped = gt_epu64(a, sum);
    let mask = _mm512_or_si512(borrow, wrapped);
    _mm512_sub_epi64(sum, _mm512_and_si512(mask, p))
}

#[archmage::rite(v4)]
fn submod64(a: __m512i, b: __m512i, p: __m512i) -> __m512i {
    let diff = _mm512_sub_epi64(a, b);
    let borrow = _mm512_cmplt_epu64_mask(a, b);
    _mm512_mask_add_epi64(diff, borrow, diff, p)
}

#[archmage::rite(v4)]
fn normalize64(x: __m512i, mu: __m512i, p: __m512i, pm1: __m512i) -> __m512i {
    let q = mul_wide(x, mu).0;
    let qp_lo = _mm512_mullo_epi64(q, p);
    let r = _mm512_sub_epi64(x, qp_lo);
    let under = gt_epu64(r, pm1);
    _mm512_sub_epi64(r, _mm512_and_si512(under, p))
}

#[allow(clippy::cast_possible_truncation)]
fn norm_mu64(p: u64) -> u64 {
    ((1u128 << 64) / u128::from(p)) as u64
}

#[archmage::rite(v4, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn butterfly_slice(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c_mont: u64,
    r_mont: u64,
    p: u64,
    ninv: u64,
) {
    let ninv_v = _mm512_set1_epi64(ninv.cast_signed());
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm512_set1_epi64(c_mont.cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<64>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let u = normalize64(_mm512_loadu_si512(&*dl), mu_v, p_v, pm1_v);
        let vh = _mm512_loadu_si512(&*dh);
        let (out_lo, out_hi) = if c_mont == 0 {
            match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => {
                    let v = normalize64(vh, mu_v, p_v, pm1_v);
                    (addmod64(u, v, p_v, pm1_v), _mm512_setzero_si512())
                }
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    let v = normalize64(vh, mu_v, p_v, pm1_v);
                    (u, addmod64(u, v, p_v, pm1_v))
                }
            }
        } else if c_mont == r_mont {
            let v = normalize64(vh, mu_v, p_v, pm1_v);
            match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => {
                    (addmod64(u, v, p_v, pm1_v), submod64(u, v, p_v))
                }
                ButterflyDir::AdditiveForward => {
                    let s = addmod64(u, v, p_v, pm1_v);
                    (s, addmod64(s, v, p_v, pm1_v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = addmod64(u, v, p_v, pm1_v);
                    (addmod64(u, s, p_v, pm1_v), s)
                }
            }
        } else {
            match dir {
                ButterflyDir::Dit => {
                    let (t_hi, t_lo) = mul_wide(vh, cm_v);
                    let w = redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v);
                    (addmod64(u, w, p_v, pm1_v), submod64(u, w, p_v))
                }
                ButterflyDir::Dif => {
                    let v = normalize64(vh, mu_v, p_v, pm1_v);
                    let diff = submod64(u, v, p_v);
                    let (t_hi, t_lo) = mul_wide(diff, cm_v);
                    let w = redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v);
                    (addmod64(u, v, p_v, pm1_v), w)
                }
                ButterflyDir::AdditiveForward => {
                    let v = normalize64(vh, mu_v, p_v, pm1_v);
                    let (t_hi, t_lo) = mul_wide(v, cm_v);
                    let w = redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v);
                    let s = addmod64(u, w, p_v, pm1_v);
                    (s, addmod64(s, v, p_v, pm1_v))
                }
                ButterflyDir::AdditiveInverse => {
                    let v = normalize64(vh, mu_v, p_v, pm1_v);
                    let s = addmod64(u, v, p_v, pm1_v);
                    let (t_hi, t_lo) = mul_wide(s, cm_v);
                    let w = redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v);
                    (addmod64(u, w, p_v, pm1_v), s)
                }
            }
        };
        _mm512_storeu_si512(dl, out_lo);
        _mm512_storeu_si512(dh, out_hi);
    }
    if !lo_tail.is_empty() {
        avx2_u64::butterfly_slice(lo_tail, hi_tail, dir, c_mont, r_mont, p, ninv);
    }
}

/// `dst += src (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u64) {
    check_u64_odd(p);
    check_equal(
        "residue::avx512::u64::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u64::add_assign_avx512", dst.len(), 8);
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize64(_mm512_loadu_si512(&*d), mu_v, p_v, pm1_v);
        let b = normalize64(_mm512_loadu_si512(s), mu_v, p_v, pm1_v);
        _mm512_storeu_si512(d, addmod64(a, b, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::add_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst -= src (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u64) {
    check_u64_odd(p);
    check_equal(
        "residue::avx512::u64::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u64::sub_assign_avx512", dst.len(), 8);
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize64(_mm512_loadu_si512(&*d), mu_v, p_v, pm1_v);
        let b = normalize64(_mm512_loadu_si512(s), mu_v, p_v, pm1_v);
        _mm512_storeu_si512(d, submod64(a, b, p_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::sub_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst = a - b (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8], p: u64) {
    check_u64_odd(p);
    check_equal(
        "residue::avx512::u64::sub_into_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx512::u64::sub_into_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("residue::avx512::u64::sub_into_avx512", dst.len(), 8);
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = normalize64(_mm512_loadu_si512(x), mu_v, p_v, pm1_v);
        let vb = normalize64(_mm512_loadu_si512(y), mu_v, p_v, pm1_v);
        _mm512_storeu_si512(d, submod64(va, vb, p_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::sub_into_avx2(token.v3(), dst_tail, a_tail, b_tail, p);
    }
}

/// `dst[i] = REDC64(src[i] * c_mont)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes, `p` is odd >= 3, and `c_mont < p`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    c_mont: u64,
    p: u64,
) {
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx512::u64: c_mont {c_mont} >= p {p}");
    check_equal(
        "residue::avx512::u64::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u64::mul_into_avx512", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let ninv_v = _mm512_set1_epi64(ninv.cast_signed());
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm512_set1_epi64(c_mont.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let (t_hi, t_lo) = mul_wide(_mm512_loadu_si512(s_lane), cm_v);
        _mm512_storeu_si512(d, redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::mul_into_avx2(token.v3(), dst_tail, src_tail, c_mont, p);
    }
}

/// `dst[i] += REDC64(src[i] * c_mont)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes, `p` is odd >= 3, and `c_mont < p`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    c_mont: u64,
    p: u64,
) {
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx512::u64: c_mont {c_mont} >= p {p}");
    check_equal(
        "residue::avx512::u64::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx512::u64::mul_add_avx512", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let ninv_v = _mm512_set1_epi64(ninv.cast_signed());
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm512_set1_epi64(c_mont.cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let normed = normalize64(_mm512_loadu_si512(&*d), mu_v, p_v, pm1_v);
        let (t_hi, t_lo) = mul_wide(_mm512_loadu_si512(s_lane), cm_v);
        let prod = redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v);
        _mm512_storeu_si512(d, addmod64(normed, prod, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::mul_add_avx2(token.v3(), dst_tail, src_tail, c_mont, p);
    }
}

/// `dst[i] = REDC64(dst[i] * c_mont)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless `dst` has whole 8-byte lanes, `p` is odd >= 3, and `c_mont < p`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], c_mont: u64, p: u64) {
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx512::u64: c_mont {c_mont} >= p {p}");
    check_elem_multiple("residue::avx512::u64::mul_assign_avx512", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let ninv_v = _mm512_set1_epi64(ninv.cast_signed());
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm512_set1_epi64(c_mont.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let (t_hi, t_lo) = mul_wide(_mm512_loadu_si512(&*d), cm_v);
        _mm512_storeu_si512(d, redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::mul_assign_avx2(token.v3(), dst_tail, c_mont, p);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: u64,
) {
    check_u64_odd(p);
    check_equal(
        "residue::avx512::u64::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx512::u64::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("residue::avx512::u64::mul_elementwise_avx512", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let r2 = mont_r2_u64(p);
    let ninv_v = _mm512_set1_epi64(ninv.cast_signed());
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let r2_v = _mm512_set1_epi64(r2.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let (xh, xl) = mul_wide(_mm512_loadu_si512(x), r2_v);
        let xm = redc64_lanes(xh, xl, ninv_v, p_v, pm1_v);
        let (ph, pl) = mul_wide(xm, _mm512_loadu_si512(y));
        _mm512_storeu_si512(d, redc64_lanes(ph, pl, ninv_v, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail, p);
    }
}

/// `dst[i] *= src[i] (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    p: u64,
) {
    check_u64_odd(p);
    check_equal(
        "residue::avx512::u64::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple(
        "residue::avx512::u64::mul_elementwise_assign_avx512",
        dst.len(),
        8,
    );
    let ninv = neg_inv_mod2_64(p);
    let r2 = mont_r2_u64(p);
    let ninv_v = _mm512_set1_epi64(ninv.cast_signed());
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let r2_v = _mm512_set1_epi64(r2.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let (dh, dl) = mul_wide(_mm512_loadu_si512(&*d), r2_v);
        let dm = redc64_lanes(dh, dl, ninv_v, p_v, pm1_v);
        let (ph, pl) = mul_wide(dm, _mm512_loadu_si512(s));
        _mm512_storeu_si512(d, redc64_lanes(ph, pl, ninv_v, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst[i] += value (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u64, p: u64) {
    check_u64_odd(p);
    check_elem_multiple(
        "residue::avx512::u64::add_assign_scalar_avx512",
        dst.len(),
        8,
    );
    let c = value % p;
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let svec = _mm512_set1_epi64(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let a = normalize64(_mm512_loadu_si512(&*d), mu_v, p_v, pm1_v);
        _mm512_storeu_si512(d, addmod64(a, svec, p_v, pm1_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::add_assign_scalar_avx2(token.v3(), dst_tail, c, p);
    }
}

/// `dst[i] -= value (mod p)` over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u64, p: u64) {
    check_u64_odd(p);
    check_elem_multiple(
        "residue::avx512::u64::sub_assign_scalar_avx512",
        dst.len(),
        8,
    );
    let c = value % p;
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let svec = _mm512_set1_epi64(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let a = normalize64(_mm512_loadu_si512(&*d), mu_v, p_v, pm1_v);
        _mm512_storeu_si512(d, submod64(a, svec, p_v));
    }
    if !dst_tail.is_empty() {
        avx2_u64::sub_assign_scalar_avx2(token.v3(), dst_tail, c, p);
    }
}

/// Elementwise single-pass butterfly over 8-byte lanes (odd `p`), AVX-512.
///
/// # Panics
/// Panics if buffer lengths differ, hold partial lanes, `p` is even/<3, or `c_mont >= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c_mont: u64,
    p: u64,
) {
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx512::u64: c_mont {c_mont} >= p {p}");
    check_butterfly_pair(
        "residue::avx512::u64::butterfly_assign_avx512",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice(low, high, dir, c_mont, mont_r_u64(p), p, neg_inv_mod2_64(p));
}

/// Row-batched single-pass radix-2 butterfly over 8-byte lanes (odd `p`), AVX-512.
///
/// `twiddle(j)` yields `c * 2^64 mod p`.
///
/// # Panics
/// Panics if geometry is invalid, `p` is even/<3, or any twiddle `>= p`.
#[allow(clippy::too_many_arguments, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: u64,
) {
    check_u64_odd(p);
    check_butterfly_rows(
        "residue::avx512::u64::butterfly_rows_assign_avx512",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        8,
    );
    let r_mont = mont_r_u64(p);
    let ninv = neg_inv_mod2_64(p);
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let c_mont = twiddle(j);
        assert!(c_mont < p, "residue::avx512::u64: c_mont {c_mont} >= p {p}");
        butterfly_slice(lo_row, hi_row, bdir, c_mont, r_mont, p, ninv);
    }
}

/// Whether every 8-byte lane is zero modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx512(token: archmage::X64V4Token, row: &[u8], p: u64) -> bool {
    check_u64_odd(p);
    check_elem_multiple("residue::avx512::u64::is_zero_avx512", row.len(), 8);
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let zero = _mm512_setzero_si512();
    let (lanes, tail) = row.as_chunks::<64>();
    for lane in lanes {
        let v = normalize64(_mm512_loadu_si512(lane), mu_v, p_v, pm1_v);
        if _mm512_cmpneq_epu64_mask(v, zero) != 0 {
            return false;
        }
    }
    tail.is_empty() || avx2_u64::is_zero_avx2(token.v3(), tail, p)
}

/// Whether corresponding 8-byte lanes are equal modulo `p`, AVX-512.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx512(token: archmage::X64V4Token, left: &[u8], right: &[u8], p: u64) -> bool {
    check_u64_odd(p);
    check_equal(
        "residue::avx512::u64::is_equal_avx512",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("residue::avx512::u64::is_equal_avx512", left.len(), 8);
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (left_lanes, left_tail) = left.as_chunks::<64>();
    let (right_lanes, right_tail) = right.as_chunks::<64>();
    for (l, r) in left_lanes.iter().zip(right_lanes) {
        let a = normalize64(_mm512_loadu_si512(l), mu_v, p_v, pm1_v);
        let b = normalize64(_mm512_loadu_si512(r), mu_v, p_v, pm1_v);
        if _mm512_cmpneq_epu64_mask(a, b) != 0 {
            return false;
        }
    }
    left_tail.is_empty() || avx2_u64::is_equal_avx2(token.v3(), left_tail, right_tail, p)
}

/// Canonicalize raw 8-byte lanes in place modulo `p`, AVX-512.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], p: u64) {
    check_u64_odd(p);
    check_elem_multiple(
        "residue::avx512::u64::canonicalize_assign_avx512",
        dst.len(),
        8,
    );
    let p_v = _mm512_set1_epi64(p.cast_signed());
    let pm1_v = _mm512_set1_epi64(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm512_set1_epi64(norm_mu64(p).cast_signed());
    let (lanes, tail) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let v = normalize64(_mm512_loadu_si512(&*lane), mu_v, p_v, pm1_v);
        _mm512_storeu_si512(lane, v);
    }
    if !tail.is_empty() {
        avx2_u64::canonicalize_assign_avx2(token.v3(), tail, p);
    }
}
