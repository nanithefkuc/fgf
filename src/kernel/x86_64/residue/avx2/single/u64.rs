//! Eight-byte-lane (odd `p`, Montgomery REDC) single-row AVX2 kernels (`X64V3Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::x86_64::residue::{
    check_u64_odd, mont_r_u64, mont_r2_u64, neg_inv_mod2_64, tail_u64_add_assign,
    tail_u64_add_scalar, tail_u64_butterfly, tail_u64_canonicalize_assign, tail_u64_is_equal,
    tail_u64_is_zero, tail_u64_mul_add, tail_u64_mul_assign, tail_u64_mul_elementwise,
    tail_u64_mul_elementwise_assign, tail_u64_mul_into, tail_u64_sub_assign, tail_u64_sub_into,
    tail_u64_sub_scalar,
};
use crate::kernel::x86_64::{
    align_spill_slots, check_butterfly_pair, check_butterfly_rows, check_elem_multiple,
    check_equal, radix2_dir_to_butterfly,
};

#[archmage::rite(v3)]
fn gt_epu64(a: __m256i, b: __m256i) -> __m256i {
    let bias = _mm256_set1_epi64x(i64::MIN);
    _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias))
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
    let hi = _mm256_add_epi64(t2, _mm256_srli_epi64::<32>(t1));
    let t1_lo = _mm256_castps_si256(_mm256_moveldup_ps(_mm256_castsi256_ps(t1)));
    let lo = _mm256_blend_epi32::<0b1010_1010>(ll, t1_lo);
    (hi, lo)
}

#[archmage::rite(v3)]
fn redc64_lanes(t_hi: __m256i, t_lo: __m256i, ninv: __m256i, p: __m256i, pm1: __m256i) -> __m256i {
    let m = mul_wide(t_lo, ninv).1;
    let (mp_hi, mp_lo) = mul_wide(m, p);
    let n_lo = _mm256_add_epi64(t_lo, mp_lo);
    let c_lo = gt_epu64(t_lo, n_lo);
    let hi_sum = _mm256_add_epi64(t_hi, mp_hi);
    let c_a = gt_epu64(t_hi, hi_sum);
    let n_hi = _mm256_sub_epi64(hi_sum, c_lo);
    let c_b = gt_epu64(hi_sum, n_hi);
    let top = _mm256_or_si256(c_a, c_b);
    let mask = _mm256_or_si256(top, gt_epu64(n_hi, pm1));
    _mm256_sub_epi64(n_hi, _mm256_and_si256(mask, p))
}

#[archmage::rite(v3)]
fn addmod64(a: __m256i, b: __m256i, p: __m256i, pm1: __m256i) -> __m256i {
    let sum = _mm256_add_epi64(a, b);
    let borrow = gt_epu64(sum, pm1);
    let wrapped = gt_epu64(a, sum);
    let mask = _mm256_or_si256(borrow, wrapped);
    _mm256_sub_epi64(sum, _mm256_and_si256(mask, p))
}

#[archmage::rite(v3)]
fn submod64(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let diff = _mm256_sub_epi64(a, b);
    let borrow = gt_epu64(b, a);
    _mm256_add_epi64(diff, _mm256_and_si256(borrow, p))
}

#[archmage::rite(v3)]
fn normalize64(x: __m256i, mu: __m256i, p: __m256i, pm1: __m256i) -> __m256i {
    let q = mul_wide(x, mu).0;
    let qp_lo = mul_wide(q, p).1;
    let r = _mm256_sub_epi64(x, qp_lo);
    let under = gt_epu64(r, pm1);
    _mm256_sub_epi64(r, _mm256_and_si256(under, p))
}

#[allow(clippy::cast_possible_truncation)]
fn norm_mu64(p: u64) -> u64 {
    ((1u128 << 64) / u128::from(p)) as u64
}

#[archmage::rite(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(in super::super::super) fn butterfly_slice(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c_mont: u64,
    r_mont: u64,
    p: u64,
    ninv: u64,
) {
    let ninv_v = _mm256_set1_epi64x(ninv.cast_signed());
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm256_set1_epi64x(c_mont.cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<32>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let u = normalize64(_mm256_loadu_si256(&*dl), mu_v, p_v, pm1_v);
        let vh = _mm256_loadu_si256(&*dh);
        let (out_lo, out_hi) = if c_mont == 0 {
            match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => {
                    let v = normalize64(vh, mu_v, p_v, pm1_v);
                    (addmod64(u, v, p_v, pm1_v), _mm256_setzero_si256())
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
        _mm256_storeu_si256(dl, out_lo);
        _mm256_storeu_si256(dh, out_hi);
    }
    tail_u64_butterfly(lo_tail, hi_tail, dir, c_mont, r_mont, p, ninv);
}

/// `dst += src (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], p: u64) {
    check_u64_odd(p);
    check_equal(
        "residue::avx2::u64::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx2::u64::add_assign_avx2", dst.len(), 8);
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize64(_mm256_loadu_si256(&*d), mu_v, p_v, pm1_v);
        let b = normalize64(_mm256_loadu_si256(s), mu_v, p_v, pm1_v);
        _mm256_storeu_si256(d, addmod64(a, b, p_v, pm1_v));
    }
    tail_u64_add_assign(dst_tail, src_tail, p);
}

/// `dst -= src (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], p: u64) {
    check_u64_odd(p);
    check_equal(
        "residue::avx2::u64::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx2::u64::sub_assign_avx2", dst.len(), 8);
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize64(_mm256_loadu_si256(&*d), mu_v, p_v, pm1_v);
        let b = normalize64(_mm256_loadu_si256(s), mu_v, p_v, pm1_v);
        _mm256_storeu_si256(d, submod64(a, b, p_v));
    }
    tail_u64_sub_assign(dst_tail, src_tail, p);
}

/// `dst = a - b (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8], p: u64) {
    check_u64_odd(p);
    check_equal(
        "residue::avx2::u64::sub_into_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx2::u64::sub_into_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("residue::avx2::u64::sub_into_avx2", dst.len(), 8);
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = normalize64(_mm256_loadu_si256(x), mu_v, p_v, pm1_v);
        let vb = normalize64(_mm256_loadu_si256(y), mu_v, p_v, pm1_v);
        _mm256_storeu_si256(d, submod64(va, vb, p_v));
    }
    tail_u64_sub_into(dst_tail, a_tail, b_tail, p);
}

/// `dst[i] = REDC64(src[i] * c_mont)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes, `p` is odd >= 3, and `c_mont < p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    c_mont: u64,
    p: u64,
) {
    align_spill_slots();
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx2::u64: c_mont {c_mont} >= p {p}");
    check_equal(
        "residue::avx2::u64::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx2::u64::mul_into_avx2", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let ninv_v = _mm256_set1_epi64x(ninv.cast_signed());
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm256_set1_epi64x(c_mont.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let (t_hi, t_lo) = mul_wide(_mm256_loadu_si256(s_lane), cm_v);
        _mm256_storeu_si256(d, redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v));
    }
    tail_u64_mul_into(dst_tail, src_tail, c_mont, p, ninv);
}

/// `dst[i] += REDC64(src[i] * c_mont)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes, `p` is odd >= 3, and `c_mont < p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], c_mont: u64, p: u64) {
    align_spill_slots();
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx2::u64: c_mont {c_mont} >= p {p}");
    check_equal(
        "residue::avx2::u64::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("residue::avx2::u64::mul_add_avx2", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let ninv_v = _mm256_set1_epi64x(ninv.cast_signed());
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm256_set1_epi64x(c_mont.cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let normed = normalize64(_mm256_loadu_si256(&*d), mu_v, p_v, pm1_v);
        let (t_hi, t_lo) = mul_wide(_mm256_loadu_si256(s_lane), cm_v);
        let prod = redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v);
        _mm256_storeu_si256(d, addmod64(normed, prod, p_v, pm1_v));
    }
    tail_u64_mul_add(dst_tail, src_tail, c_mont, p, ninv);
}

/// `dst[i] = REDC64(dst[i] * c_mont)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless `dst` has whole 8-byte lanes, `p` is odd >= 3, and `c_mont < p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], c_mont: u64, p: u64) {
    align_spill_slots();
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx2::u64: c_mont {c_mont} >= p {p}");
    check_elem_multiple("residue::avx2::u64::mul_assign_avx2", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let ninv_v = _mm256_set1_epi64x(ninv.cast_signed());
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let cm_v = _mm256_set1_epi64x(c_mont.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for d in dst_lanes {
        let (t_hi, t_lo) = mul_wide(_mm256_loadu_si256(&*d), cm_v);
        _mm256_storeu_si256(d, redc64_lanes(t_hi, t_lo, ninv_v, p_v, pm1_v));
    }
    tail_u64_mul_assign(dst_tail, c_mont, p, ninv);
}

/// `dst[i] = a[i] * b[i] (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: u64,
) {
    align_spill_slots();
    check_u64_odd(p);
    check_equal(
        "residue::avx2::u64::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx2::u64::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("residue::avx2::u64::mul_elementwise_avx2", dst.len(), 8);
    let ninv = neg_inv_mod2_64(p);
    let r2 = mont_r2_u64(p);
    let ninv_v = _mm256_set1_epi64x(ninv.cast_signed());
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let r2_v = _mm256_set1_epi64x(r2.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let (xh, xl) = mul_wide(_mm256_loadu_si256(x), r2_v);
        let xm = redc64_lanes(xh, xl, ninv_v, p_v, pm1_v);
        let (ph, pl) = mul_wide(xm, _mm256_loadu_si256(y));
        _mm256_storeu_si256(d, redc64_lanes(ph, pl, ninv_v, p_v, pm1_v));
    }
    tail_u64_mul_elementwise(dst_tail, a_tail, b_tail, r2, p, ninv);
}

/// `dst[i] *= src[i] (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    p: u64,
) {
    align_spill_slots();
    check_u64_odd(p);
    check_equal(
        "residue::avx2::u64::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple(
        "residue::avx2::u64::mul_elementwise_assign_avx2",
        dst.len(),
        8,
    );
    let ninv = neg_inv_mod2_64(p);
    let r2 = mont_r2_u64(p);
    let ninv_v = _mm256_set1_epi64x(ninv.cast_signed());
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let r2_v = _mm256_set1_epi64x(r2.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let (dh, dl) = mul_wide(_mm256_loadu_si256(&*d), r2_v);
        let dm = redc64_lanes(dh, dl, ninv_v, p_v, pm1_v);
        let (ph, pl) = mul_wide(dm, _mm256_loadu_si256(s));
        _mm256_storeu_si256(d, redc64_lanes(ph, pl, ninv_v, p_v, pm1_v));
    }
    tail_u64_mul_elementwise_assign(dst_tail, src_tail, r2, p, ninv);
}

/// `dst[i] += value (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u64, p: u64) {
    check_u64_odd(p);
    check_elem_multiple("residue::avx2::u64::add_assign_scalar_avx2", dst.len(), 8);
    let c = value % p;
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let svec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for d in dst_lanes {
        let a = normalize64(_mm256_loadu_si256(&*d), mu_v, p_v, pm1_v);
        _mm256_storeu_si256(d, addmod64(a, svec, p_v, pm1_v));
    }
    tail_u64_add_scalar(dst_tail, c, p);
}

/// `dst[i] -= value (mod p)` over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u64, p: u64) {
    check_u64_odd(p);
    check_elem_multiple("residue::avx2::u64::sub_assign_scalar_avx2", dst.len(), 8);
    let c = value % p;
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let svec = _mm256_set1_epi64x(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for d in dst_lanes {
        let a = normalize64(_mm256_loadu_si256(&*d), mu_v, p_v, pm1_v);
        _mm256_storeu_si256(d, submod64(a, svec, p_v));
    }
    tail_u64_sub_scalar(dst_tail, c, p);
}

/// Elementwise single-pass butterfly over 8-byte lanes (odd `p`), AVX2.
///
/// # Panics
/// Panics if buffer lengths differ, hold partial lanes, `p` is even/<3, or `c_mont >= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c_mont: u64,
    p: u64,
) {
    align_spill_slots();
    check_u64_odd(p);
    assert!(c_mont < p, "residue::avx2::u64: c_mont {c_mont} >= p {p}");
    check_butterfly_pair(
        "residue::avx2::u64::butterfly_assign_avx2",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice(low, high, dir, c_mont, mont_r_u64(p), p, neg_inv_mod2_64(p));
}

/// Row-batched single-pass radix-2 butterfly over 8-byte lanes (odd `p`), AVX2.
///
/// `twiddle(j)` yields `c * 2^64 mod p`.
///
/// # Panics
/// Panics if geometry is invalid, `p` is even/<3, or any twiddle `>= p`.
#[allow(clippy::too_many_arguments, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: u64,
) {
    align_spill_slots();
    check_u64_odd(p);
    check_butterfly_rows(
        "residue::avx2::u64::butterfly_rows_assign_avx2",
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
        assert!(c_mont < p, "residue::avx2::u64: c_mont {c_mont} >= p {p}");
        butterfly_slice(lo_row, hi_row, bdir, c_mont, r_mont, p, ninv);
    }
}

/// Whether every 8-byte lane is zero modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx2(_token: archmage::X64V3Token, row: &[u8], p: u64) -> bool {
    check_u64_odd(p);
    check_elem_multiple("residue::avx2::u64::is_zero_avx2", row.len(), 8);
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (lanes, tail) = row.as_chunks::<32>();
    for lane in lanes {
        let v = normalize64(_mm256_loadu_si256(lane), mu_v, p_v, pm1_v);
        if _mm256_testz_si256(v, v) == 0 {
            return false;
        }
    }
    tail_u64_is_zero(tail, p)
}

/// Whether corresponding 8-byte lanes are equal modulo `p`, AVX2.
///
/// # Panics
/// Panics unless buffers match in length with whole 8-byte lanes and `p` is odd >= 3.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx2(_token: archmage::X64V3Token, left: &[u8], right: &[u8], p: u64) -> bool {
    check_u64_odd(p);
    check_equal(
        "residue::avx2::u64::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("residue::avx2::u64::is_equal_avx2", left.len(), 8);
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (left_lanes, left_tail) = left.as_chunks::<32>();
    let (right_lanes, right_tail) = right.as_chunks::<32>();
    for (l, r) in left_lanes.iter().zip(right_lanes) {
        let a = normalize64(_mm256_loadu_si256(l), mu_v, p_v, pm1_v);
        let b = normalize64(_mm256_loadu_si256(r), mu_v, p_v, pm1_v);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi64(a, b)) != -1 {
            return false;
        }
    }
    tail_u64_is_equal(left_tail, right_tail, p)
}

/// Canonicalize raw 8-byte lanes in place modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial 8-byte lane or even/small `p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], p: u64) {
    check_u64_odd(p);
    check_elem_multiple("residue::avx2::u64::canonicalize_assign_avx2", dst.len(), 8);
    let p_v = _mm256_set1_epi64x(p.cast_signed());
    let pm1_v = _mm256_set1_epi64x(p.wrapping_sub(1).cast_signed());
    let mu_v = _mm256_set1_epi64x(norm_mu64(p).cast_signed());
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let v = normalize64(_mm256_loadu_si256(&*lane), mu_v, p_v, pm1_v);
        _mm256_storeu_si256(lane, v);
    }
    tail_u64_canonicalize_assign(tail, p);
}
