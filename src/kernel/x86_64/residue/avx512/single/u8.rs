//! Byte-lane (`P <= 127`) single-row AVX-512 kernels (`X64V4Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::x86_64::residue::avx2::single::u8 as avx2_u8;
use crate::kernel::x86_64::residue::check_u8_modulus;
use crate::kernel::x86_64::{
    check_butterfly_pair, check_butterfly_rows, check_equal, radix2_dir_to_butterfly,
};

#[archmage::rite(v4)]
fn table_residues(products: __m512i, reciprocal: __m512i, modulus: __m512i) -> __m128i {
    let quotient = _mm512_srli_epi32::<16>(_mm512_mullo_epi32(products, reciprocal));
    let residue = _mm512_sub_epi32(products, _mm512_mullo_epi32(quotient, modulus));
    let canonical = _mm512_min_epu32(residue, _mm512_sub_epi32(residue, modulus));
    _mm512_cvtepi32_epi8(canonical)
}

#[archmage::rite(v4)]
fn tables_v4(c: u8, p: u8) -> (__m512i, __m512i) {
    let cred = c % p;
    let indices = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let modulus = _mm512_set1_epi32(i32::from(p));
    let reciprocal = _mm512_set1_epi32(65536 / i32::from(p));
    let low = _mm512_mullo_epi32(indices, _mm512_set1_epi32(i32::from(cred)));
    let high = _mm512_slli_epi32::<4>(low);
    (
        _mm512_broadcast_i32x4(table_residues(low, reciprocal, modulus)),
        _mm512_broadcast_i32x4(table_residues(high, reciprocal, modulus)),
    )
}

#[archmage::rite(v4)]
#[allow(clippy::cast_possible_truncation)]
fn mu_vec8(p: u8) -> (__m512i, __m512i, __m512i) {
    let cp = _mm512_set1_epi8(p.cast_signed());
    let cp16 = _mm512_set1_epi16(i16::from(p));
    let mu = _mm512_set1_epi16(((256u32 / u32::from(p)) as u16).cast_signed());
    (cp, cp16, mu)
}

#[archmage::rite(v4)]
fn canon8(x: __m512i, mu16: __m512i, cp16: __m512i) -> __m512i {
    let lo = _mm512_and_si512(x, _mm512_set1_epi16(0x00FF));
    let hi = _mm512_srli_epi16::<8>(x);
    let q_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(lo, mu16));
    let q_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(hi, mu16));
    let r_lo = _mm512_sub_epi16(lo, _mm512_mullo_epi16(q_lo, cp16));
    let r_hi = _mm512_sub_epi16(hi, _mm512_mullo_epi16(q_hi, cp16));
    let c_lo = _mm512_min_epu16(r_lo, _mm512_sub_epi16(r_lo, cp16));
    let c_hi = _mm512_min_epu16(r_hi, _mm512_sub_epi16(r_hi, cp16));
    _mm512_or_si512(c_lo, _mm512_slli_epi16::<8>(c_hi))
}

#[archmage::rite(v4)]
fn add8(a: __m512i, b: __m512i, cp: __m512i) -> __m512i {
    let s = _mm512_add_epi8(a, b);
    _mm512_min_epu8(s, _mm512_sub_epi8(s, cp))
}

#[archmage::rite(v4)]
fn sub8(a: __m512i, b: __m512i, cp: __m512i) -> __m512i {
    let d = _mm512_sub_epi8(a, b);
    _mm512_min_epu8(d, _mm512_add_epi8(d, cp))
}

#[archmage::rite(v4)]
fn mul_nibble8(v: __m512i, lo_v: __m512i, hi_v: __m512i, mask0f: __m512i, cp: __m512i) -> __m512i {
    let rlo = _mm512_shuffle_epi8(lo_v, _mm512_and_si512(v, mask0f));
    let rhi = _mm512_shuffle_epi8(hi_v, _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask0f));
    let s = _mm512_add_epi8(rlo, rhi);
    _mm512_min_epu8(s, _mm512_sub_epi8(s, cp))
}

#[archmage::rite(v4)]
fn mul_elem8(a: __m512i, b: __m512i, mu_elem: __m512i, cp16: __m512i) -> __m512i {
    let m = _mm512_set1_epi16(0x00FF);
    let a_lo = _mm512_and_si512(a, m);
    let b_lo = _mm512_and_si512(b, m);
    let a_hi = _mm512_srli_epi16::<8>(a);
    let b_hi = _mm512_srli_epi16::<8>(b);
    let p_lo = _mm512_mullo_epi16(a_lo, b_lo);
    let p_hi = _mm512_mullo_epi16(a_hi, b_hi);
    let q_lo = _mm512_mulhi_epu16(p_lo, mu_elem);
    let q_hi = _mm512_mulhi_epu16(p_hi, mu_elem);
    let r_lo = _mm512_sub_epi16(p_lo, _mm512_mullo_epi16(q_lo, cp16));
    let r_hi = _mm512_sub_epi16(p_hi, _mm512_mullo_epi16(q_hi, cp16));
    let c_lo = _mm512_min_epu16(r_lo, _mm512_sub_epi16(r_lo, cp16));
    let c_hi = _mm512_min_epu16(r_hi, _mm512_sub_epi16(r_hi, cp16));
    _mm512_or_si512(c_lo, _mm512_slli_epi16::<8>(c_hi))
}

#[archmage::rite(v4, import_intrinsics)]
fn butterfly_slice(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, c: u8, p: u8) {
    let w = c % p;
    let (cp, cp16, mu) = mu_vec8(p);
    let mask0f = _mm512_set1_epi8(0x0F);
    let (lo_v, hi_v) = tables_v4(w, p);
    let (lo_lanes, lo_tail) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_tail) = high.as_chunks_mut::<64>();
    for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes.iter_mut()) {
        let u = canon8(_mm512_loadu_si512(&*dl), mu, cp16);
        let v_raw = _mm512_loadu_si512(&*dh);
        let (out_lo, out_hi) = if w == 0 {
            match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => {
                    let v = canon8(v_raw, mu, cp16);
                    (add8(u, v, cp), _mm512_setzero_si512())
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
        _mm512_storeu_si512(dl, out_lo);
        _mm512_storeu_si512(dh, out_hi);
    }
    if !lo_tail.is_empty() {
        avx2_u8::butterfly_slice(lo_tail, hi_tail, dir, w, p);
    }
}

/// `dst += src (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = canon8(_mm512_loadu_si512(&*d), mu, cp16);
        let b = canon8(_mm512_loadu_si512(s), mu, cp16);
        _mm512_storeu_si512(d, add8(a, b, cp));
    }
    if !dst_tail.is_empty() {
        avx2_u8::add_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst -= src (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = canon8(_mm512_loadu_si512(&*d), mu, cp16);
        let b = canon8(_mm512_loadu_si512(s), mu, cp16);
        _mm512_storeu_si512(d, sub8(a, b, cp));
    }
    if !dst_tail.is_empty() {
        avx2_u8::sub_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst = a - b (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn sub_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8], p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::sub_into_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx512::u8::sub_into_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon8(_mm512_loadu_si512(x), mu, cp16);
        let vb = canon8(_mm512_loadu_si512(y), mu, cp16);
        _mm512_storeu_si512(d, sub8(va, vb, cp));
    }
    if !dst_tail.is_empty() {
        avx2_u8::sub_into_avx2(token.v3(), dst_tail, a_tail, b_tail, p);
    }
}

/// `dst = c * src (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], c: u8, p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (lo_v, hi_v) = tables_v4(c, p);
    let mask0f = _mm512_set1_epi8(0x0F);
    let cp = _mm512_set1_epi8(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        _mm512_storeu_si512(
            d,
            mul_nibble8(_mm512_loadu_si512(s), lo_v, hi_v, mask0f, cp),
        );
    }
    if !dst_tail.is_empty() {
        avx2_u8::mul_into_avx2(token.v3(), dst_tail, src_tail, c, p);
    }
}

/// `dst += c * src (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], c: u8, p: u8) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (lo_v, hi_v) = tables_v4(c, p);
    let mask0f = _mm512_set1_epi8(0x0F);
    let (cp, cp16, mu) = mu_vec8(p);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let normed = canon8(_mm512_loadu_si512(&*d), mu, cp16);
        let prod = mul_nibble8(_mm512_loadu_si512(s), lo_v, hi_v, mask0f, cp);
        _mm512_storeu_si512(d, add8(normed, prod, cp));
    }
    if !dst_tail.is_empty() {
        avx2_u8::mul_add_avx2(token.v3(), dst_tail, src_tail, c, p);
    }
}

/// `dst *= c (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], c: u8, p: u8) {
    check_u8_modulus(p);
    let (lo_v, hi_v) = tables_v4(c, p);
    let mask0f = _mm512_set1_epi8(0x0F);
    let cp = _mm512_set1_epi8(p.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        _mm512_storeu_si512(
            d,
            mul_nibble8(_mm512_loadu_si512(&*d), lo_v, hi_v, mask0f, cp),
        );
    }
    if !dst_tail.is_empty() {
        avx2_u8::mul_assign_avx2(token.v3(), dst_tail, c, p);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::cast_possible_truncation)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    p: u8,
) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "residue::avx512::u8::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    let (_, cp16, mu) = mu_vec8(p);
    let mu_elem = _mm512_set1_epi16(((65536u32 / u32::from(p)) as u16).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = canon8(_mm512_loadu_si512(x), mu, cp16);
        let vb = canon8(_mm512_loadu_si512(y), mu, cp16);
        _mm512_storeu_si512(d, mul_elem8(va, vb, mu_elem, cp16));
    }
    if !dst_tail.is_empty() {
        avx2_u8::mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail, p);
    }
}

/// `dst[i] *= src[i] (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[allow(clippy::cast_possible_truncation)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    p: u8,
) {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    let (_, cp16, mu) = mu_vec8(p);
    let mu_elem = _mm512_set1_epi16(((65536u32 / u32::from(p)) as u16).cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = canon8(_mm512_loadu_si512(&*d), mu, cp16);
        let vs = canon8(_mm512_loadu_si512(s), mu, cp16);
        _mm512_storeu_si512(d, mul_elem8(vd, vs, mu_elem, cp16));
    }
    if !dst_tail.is_empty() {
        avx2_u8::mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail, p);
    }
}

/// `dst[i] += value (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u8, p: u8) {
    check_u8_modulus(p);
    let c = value % p;
    let (cp, cp16, mu) = mu_vec8(p);
    let svec = _mm512_set1_epi8(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let a = canon8(_mm512_loadu_si512(&*d), mu, cp16);
        _mm512_storeu_si512(d, add8(a, svec, cp));
    }
    if !dst_tail.is_empty() {
        avx2_u8::add_assign_scalar_avx2(token.v3(), dst_tail, c, p);
    }
}

/// `dst[i] -= value (mod p)` over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u8, p: u8) {
    check_u8_modulus(p);
    let c = value % p;
    let (cp, cp16, mu) = mu_vec8(p);
    let svec = _mm512_set1_epi8(c.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes {
        let a = canon8(_mm512_loadu_si512(&*d), mu, cp16);
        _mm512_storeu_si512(d, sub8(a, svec, cp));
    }
    if !dst_tail.is_empty() {
        avx2_u8::sub_assign_scalar_avx2(token.v3(), dst_tail, c, p);
    }
}

/// Elementwise single-pass butterfly over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if buffer lengths differ or `p` is outside `2..=127`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u8,
    p: u8,
) {
    check_u8_modulus(p);
    check_butterfly_pair(
        "residue::avx512::u8::butterfly_assign_avx512",
        low.len(),
        high.len(),
        1,
    );
    butterfly_slice(low, high, dir, c, p);
}

/// Row-batched single-pass radix-2 butterfly over byte lanes (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if geometry is invalid or `p` is outside `2..=127`.
#[allow(clippy::too_many_arguments, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4Token,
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
        "residue::avx512::u8::butterfly_rows_assign_avx512",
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

/// Whether every byte lane is zero modulo `p` (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn is_zero_avx512(token: archmage::X64V4Token, row: &[u8], p: u8) -> bool {
    check_u8_modulus(p);
    let (_, cp16, mu) = mu_vec8(p);
    let zero = _mm512_setzero_si512();
    let (lanes, tail) = row.as_chunks::<64>();
    for lane in lanes {
        let v = canon8(_mm512_loadu_si512(lane), mu, cp16);
        if _mm512_cmpneq_epu8_mask(v, zero) != 0 {
            return false;
        }
    }
    tail.is_empty() || avx2_u8::is_zero_avx2(token.v3(), tail, p)
}

/// Whether corresponding byte lanes are equal modulo `p` (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if lengths differ or `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn is_equal_avx512(token: archmage::X64V4Token, left: &[u8], right: &[u8], p: u8) -> bool {
    check_u8_modulus(p);
    check_equal(
        "residue::avx512::u8::is_equal_avx512",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    let (_, cp16, mu) = mu_vec8(p);
    let (left_lanes, left_tail) = left.as_chunks::<64>();
    let (right_lanes, right_tail) = right.as_chunks::<64>();
    for (l, r) in left_lanes.iter().zip(right_lanes) {
        let a = canon8(_mm512_loadu_si512(l), mu, cp16);
        let b = canon8(_mm512_loadu_si512(r), mu, cp16);
        if _mm512_cmpneq_epu8_mask(a, b) != 0 {
            return false;
        }
    }
    left_tail.is_empty() || avx2_u8::is_equal_avx2(token.v3(), left_tail, right_tail, p)
}

/// Canonicalize raw byte lanes in place modulo `p` (`p <= 127`), AVX-512.
///
/// # Panics
/// Panics if `p` is outside `2..=127`.
#[archmage::arcane(import_intrinsics)]
pub fn canonicalize_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], p: u8) {
    check_u8_modulus(p);
    let (_, cp16, mu) = mu_vec8(p);
    let (lanes, tail) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let v = canon8(_mm512_loadu_si512(&*lane), mu, cp16);
        _mm512_storeu_si512(lane, v);
    }
    if !tail.is_empty() {
        avx2_u8::canonicalize_assign_avx2(token.v3(), tail, p);
    }
}
