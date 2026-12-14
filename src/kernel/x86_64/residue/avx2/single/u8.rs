//! Byte-lane (`P <= 127`) single-row AVX2 kernels (`X64V3Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::x86_64::residue::{
    check_u8_modulus, tables_u8, tail_u8_add_assign, tail_u8_add_scalar, tail_u8_butterfly,
    tail_u8_canonicalize_assign, tail_u8_is_equal, tail_u8_is_zero, tail_u8_mul_add,
    tail_u8_mul_assign, tail_u8_mul_elementwise, tail_u8_mul_elementwise_assign, tail_u8_mul_into,
    tail_u8_sub_assign, tail_u8_sub_into, tail_u8_sub_scalar,
};
use crate::kernel::x86_64::{
    check_butterfly_pair, check_butterfly_rows, check_equal, radix2_dir_to_butterfly,
};

#[archmage::rite(v3)]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn mu_vec8(p: u8) -> (__m256i, __m256i, __m256i) {
    let cp = _mm256_set1_epi8(p.cast_signed());
    let cp16 = _mm256_set1_epi16(i16::from(p));
    let mu = _mm256_set1_epi16(((256u32 / u32::from(p)) as u16).cast_signed());
    (cp, cp16, mu)
}

/// Normalize 32 arbitrary bytes modulo `P <= 127`.
#[archmage::rite(v3)]
fn canon8(x: __m256i, mu16: __m256i, cp16: __m256i) -> __m256i {
    let lo = _mm256_and_si256(x, _mm256_set1_epi16(0x00FF));
    let hi = _mm256_srli_epi16::<8>(x);
    let q_lo = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(lo, mu16));
    let q_hi = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(hi, mu16));
    let r_lo = _mm256_sub_epi16(lo, _mm256_mullo_epi16(q_lo, cp16));
    let r_hi = _mm256_sub_epi16(hi, _mm256_mullo_epi16(q_hi, cp16));
    let c_lo = _mm256_min_epu16(r_lo, _mm256_sub_epi16(r_lo, cp16));
    let c_hi = _mm256_min_epu16(r_hi, _mm256_sub_epi16(r_hi, cp16));
    _mm256_or_si256(c_lo, _mm256_slli_epi16::<8>(c_hi))
}

#[archmage::rite(v3)]
fn add8(a: __m256i, b: __m256i, cp: __m256i) -> __m256i {
    let s = _mm256_add_epi8(a, b);
    _mm256_min_epu8(s, _mm256_sub_epi8(s, cp))
}

#[archmage::rite(v3)]
fn sub8(a: __m256i, b: __m256i, cp: __m256i) -> __m256i {
    let d = _mm256_sub_epi8(a, b);
    _mm256_min_epu8(d, _mm256_add_epi8(d, cp))
}

#[archmage::rite(v3)]
fn mul_nibble8(v: __m256i, lo_v: __m256i, hi_v: __m256i, mask0f: __m256i, cp: __m256i) -> __m256i {
    let rlo = _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v, mask0f));
    let rhi = _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask0f));
    let s = _mm256_add_epi8(rlo, rhi);
    _mm256_min_epu8(s, _mm256_sub_epi8(s, cp))
}

#[archmage::rite(v3)]
fn mul_elem8(a: __m256i, b: __m256i, mu_elem: __m256i, cp16: __m256i) -> __m256i {
    let m = _mm256_set1_epi16(0x00FF);
    let a_lo = _mm256_and_si256(a, m);
    let b_lo = _mm256_and_si256(b, m);
    let a_hi = _mm256_srli_epi16::<8>(a);
    let b_hi = _mm256_srli_epi16::<8>(b);
    let p_lo = _mm256_mullo_epi16(a_lo, b_lo);
    let p_hi = _mm256_mullo_epi16(a_hi, b_hi);
    let q_lo = _mm256_mulhi_epu16(p_lo, mu_elem);
    let q_hi = _mm256_mulhi_epu16(p_hi, mu_elem);
    let r_lo = _mm256_sub_epi16(p_lo, _mm256_mullo_epi16(q_lo, cp16));
    let r_hi = _mm256_sub_epi16(p_hi, _mm256_mullo_epi16(q_hi, cp16));
    let c_lo = _mm256_min_epu16(r_lo, _mm256_sub_epi16(r_lo, cp16));
    let c_hi = _mm256_min_epu16(r_hi, _mm256_sub_epi16(r_hi, cp16));
    _mm256_or_si256(c_lo, _mm256_slli_epi16::<8>(c_hi))
}

#[archmage::rite(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(in super::super::super) fn butterfly_slice(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u8,
    p: u8,
) {
    let w = c % p;
    let (cp, cp16, mu) = mu_vec8(p);
    let mask0f = _mm256_set1_epi8(0x0F);
    let (lo_t, hi_t) = tables_u8(w, p);
    let lo_v = _mm256_loadu_si256(&lo_t);
    let hi_v = _mm256_loadu_si256(&hi_t);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<32>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let u = canon8(_mm256_loadu_si256(&*dl), mu, cp16);
        let v_raw = _mm256_loadu_si256(&*dh);
        let (out_lo, out_hi) = if w == 0 {
            match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => {
                    let v = canon8(v_raw, mu, cp16);
                    (add8(u, v, cp), _mm256_setzero_si256())
                }
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    let v = canon8(v_raw, mu, cp16);
                    (u, add8(u, v, cp))
                }
            }
        } else if w == 1 {
            let v = canon8(v_raw, mu, cp16);
            match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add8(u, v, cp), sub8(u, v, cp)),
                ButterflyDir::AdditiveForward => {
                    let s = add8(u, v, cp);
                    (s, add8(s, v, cp))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add8(u, v, cp);
                    (add8(u, s, cp), s)
                }
            }
        } else {
            match dir {
                ButterflyDir::Dit => {
                    let prod = mul_nibble8(v_raw, lo_v, hi_v, mask0f, cp);
                    (add8(u, prod, cp), sub8(u, prod, cp))
                }
                ButterflyDir::Dif => {
                    let v = canon8(v_raw, mu, cp16);
                    let diff = sub8(u, v, cp);
                    (add8(u, v, cp), mul_nibble8(diff, lo_v, hi_v, mask0f, cp))
                }
                ButterflyDir::AdditiveForward => {
                    let v = canon8(v_raw, mu, cp16);
                    let s = add8(u, mul_nibble8(v, lo_v, hi_v, mask0f, cp), cp);
                    (s, add8(s, v, cp))
                }
                ButterflyDir::AdditiveInverse => {
                    let v = canon8(v_raw, mu, cp16);
                    let s = add8(u, v, cp);
                    (add8(u, mul_nibble8(s, lo_v, hi_v, mask0f, cp), cp), s)
                }
            }
        };
        _mm256_storeu_si256(dl, out_lo);
        _mm256_storeu_si256(dh, out_hi);
    }
    tail_u8_butterfly(lo_tail, hi_tail, dir, w, p);
}

/// `dst += src (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = canon8(_mm256_loadu_si256(&*d), mu, cp16);
        let b = canon8(_mm256_loadu_si256(s), mu, cp16);
        _mm256_storeu_si256(d, add8(a, b, cp));
    }
    tail_u8_add_assign(dst_tail, src_tail, p);
}

/// `dst -= src (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = canon8(_mm256_loadu_si256(&*d), mu, cp16);
        let b = canon8(_mm256_loadu_si256(s), mu, cp16);
        _mm256_storeu_si256(d, sub8(a, b, cp));
    }
    tail_u8_sub_assign(dst_tail, src_tail, p);
}

/// `dst = a - b (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8], p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::sub_into_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx2::u8::sub_into_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon8(_mm256_loadu_si256(x), mu, cp16);
        let vb = canon8(_mm256_loadu_si256(y), mu, cp16);
        _mm256_storeu_si256(d, sub8(va, vb, cp));
    }
    tail_u8_sub_into(dst_tail, a_tail, b_tail, p);
}

/// `dst = c * src (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], c: u8, p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (lo, hi) = tables_u8(c, p);
    let lo_v = _mm256_loadu_si256(&lo);
    let hi_v = _mm256_loadu_si256(&hi);
    let mask0f = _mm256_set1_epi8(0x0F);
    let cp = _mm256_set1_epi8(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let v = _mm256_loadu_si256(s);
        _mm256_storeu_si256(d, mul_nibble8(v, lo_v, hi_v, mask0f, cp));
    }
    tail_u8_mul_into(dst_tail, src_tail, c, p);
}

/// `dst += c * src (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8], c: u8, p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (lo, hi) = tables_u8(c, p);
    let lo_v = _mm256_loadu_si256(&lo);
    let hi_v = _mm256_loadu_si256(&hi);
    let mask0f = _mm256_set1_epi8(0x0F);
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let normed = canon8(_mm256_loadu_si256(&*d), mu, cp16);
        let prod = mul_nibble8(_mm256_loadu_si256(s), lo_v, hi_v, mask0f, cp);
        _mm256_storeu_si256(d, add8(normed, prod, cp));
    }
    tail_u8_mul_add(dst_tail, src_tail, c, p);
}

/// `dst *= c (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], c: u8, p: u8) {
    check_u8_modulus(p);
    let (lo, hi) = tables_u8(c, p);
    let lo_v = _mm256_loadu_si256(&lo);
    let hi_v = _mm256_loadu_si256(&hi);
    let mask0f = _mm256_set1_epi8(0x0F);
    let cp = _mm256_set1_epi8(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for d in dst_lanes {
        let v = _mm256_loadu_si256(&*d);
        _mm256_storeu_si256(d, mul_nibble8(v, lo_v, hi_v, mask0f, cp));
    }
    tail_u8_mul_assign(dst_tail, c, p);
}

/// `dst[i] = a[i] * b[i] (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::cast_possible_truncation, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: u8,
) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx2::u8::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    let (_, cp16, mu) = mu_vec8(p);
    let mu_elem = _mm256_set1_epi16(((65536u32 / u32::from(p)) as u16).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon8(_mm256_loadu_si256(x), mu, cp16);
        let vb = canon8(_mm256_loadu_si256(y), mu, cp16);
        _mm256_storeu_si256(d, mul_elem8(va, vb, mu_elem, cp16));
    }
    tail_u8_mul_elementwise(dst_tail, a_tail, b_tail, p);
}

/// `dst[i] *= src[i] (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::cast_possible_truncation, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    p: u8,
) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (_, cp16, mu) = mu_vec8(p);
    let mu_elem = _mm256_set1_epi16(((65536u32 / u32::from(p)) as u16).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = canon8(_mm256_loadu_si256(&*d), mu, cp16);
        let vs = canon8(_mm256_loadu_si256(s), mu, cp16);
        _mm256_storeu_si256(d, mul_elem8(vd, vs, mu_elem, cp16));
    }
    tail_u8_mul_elementwise_assign(dst_tail, src_tail, p);
}

/// `dst[i] += value (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u8, p: u8) {
    check_u8_modulus(p);
    let c = value % p;
    let (cp, cp16, mu) = mu_vec8(p);
    let svec = _mm256_set1_epi8(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for d in dst_lanes {
        let a = canon8(_mm256_loadu_si256(&*d), mu, cp16);
        _mm256_storeu_si256(d, add8(a, svec, cp));
    }
    tail_u8_add_scalar(dst_tail, c, p);
}

/// `dst[i] -= value (mod p)` over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u8, p: u8) {
    check_u8_modulus(p);
    let c = value % p;
    let (cp, cp16, mu) = mu_vec8(p);
    let svec = _mm256_set1_epi8(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for d in dst_lanes {
        let a = canon8(_mm256_loadu_si256(&*d), mu, cp16);
        _mm256_storeu_si256(d, sub8(a, svec, cp));
    }
    tail_u8_sub_scalar(dst_tail, c, p);
}

/// Elementwise single-pass butterfly over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if buffer lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u8,
    p: u8,
) {
    check_u8_modulus(p);
    check_butterfly_pair(
        "residue::avx2::u8::butterfly_assign_avx2",
        low.len(),
        high.len(),
        1,
    );
    butterfly_slice(low, high, dir, c, p);
}

/// Row-batched single-pass radix-2 butterfly over byte lanes (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if geometry is invalid or `p` is outside `2..=127`.
#[allow(clippy::too_many_arguments, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u8,
    p: u8,
) {
    check_u8_modulus(p);
    check_butterfly_rows(
        "residue::avx2::u8::butterfly_rows_assign_avx2",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        1,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice(lo_row, hi_row, bdir, twiddle(j), p);
    }
}

/// Whether every byte lane is zero modulo `p` (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx2(_token: archmage::X64V3Token, row: &[u8], p: u8) -> bool {
    check_u8_modulus(p);
    let (_, cp16, mu) = mu_vec8(p);
    let (lanes, tail) = row.as_chunks::<32>();
    for lane in lanes {
        let v = canon8(_mm256_loadu_si256(lane), mu, cp16);
        if _mm256_testz_si256(v, v) == 0 {
            return false;
        }
    }
    tail_u8_is_zero(tail, p)
}

/// Whether corresponding byte lanes are equal modulo `p` (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx2(_token: archmage::X64V3Token, left: &[u8], right: &[u8], p: u8) -> bool {
    check_u8_modulus(p);
    check_equal(
        "residue::avx2::u8::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    let (_, cp16, mu) = mu_vec8(p);
    let (left_lanes, left_tail) = left.as_chunks::<32>();
    let (right_lanes, right_tail) = right.as_chunks::<32>();
    for (l, r) in left_lanes.iter().zip(right_lanes) {
        let a = canon8(_mm256_loadu_si256(l), mu, cp16);
        let b = canon8(_mm256_loadu_si256(r), mu, cp16);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) != -1 {
            return false;
        }
    }
    tail_u8_is_equal(left_tail, right_tail, p)
}

/// Canonicalize raw byte lanes in place modulo `p` (`p <= 127`), AVX2.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], p: u8) {
    check_u8_modulus(p);
    let (_, cp16, mu) = mu_vec8(p);
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let v = canon8(_mm256_loadu_si256(&*lane), mu, cp16);
        _mm256_storeu_si256(lane, v);
    }
    tail_u8_canonicalize_assign(tail, p);
}
