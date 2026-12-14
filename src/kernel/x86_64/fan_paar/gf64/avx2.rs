//! Fan–Paar GF(2^64) AVX2 kernels over 32-byte lanes.

use super::super::super::gf32::load_mask;
use super::super::super::gf64::SWAP4;
use super::super::super::{
    align_spill_slots, check_butterfly_pair, check_butterfly_rows, radix2_dir_to_butterfly,
};
use super::super::gf32::avx2::{FanPaar32LanesAvx2, fan_paar32_lanes_avx2, scale_fan_paar32_avx2};
use crate::binary::FanPaar64;
use crate::field::Elem;
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::fallback;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

struct Lanes {
    a: FanPaar32LanesAvx2,
    b: FanPaar32LanesAvx2,
    c: FanPaar32LanesAvx2,
    even: __m256i,
    swap4: __m256i,
}

#[archmage::rite(v3)]
fn lanes(coeff: Elem<FanPaar64>) -> Lanes {
    let [c0, c1] = coeff.to_components();
    let a_coeff = c0;
    let b_coeff = c0 + c1.mul_alpha();
    let c_coeff = c1;
    Lanes {
        a: fan_paar32_lanes_avx2(a_coeff),
        b: fan_paar32_lanes_avx2(b_coeff),
        c: fan_paar32_lanes_avx2(c_coeff),
        even: _mm256_set1_epi64x(i64::from_ne_bytes(0x0000_0000_ffff_ffffu64.to_ne_bytes())),
        swap4: load_mask(&SWAP4),
    }
}

#[archmage::rite(v3)]
fn scale(x: __m256i, lanes: &Lanes) -> __m256i {
    let xa = scale_fan_paar32_avx2(x, &lanes.a);
    let xb = scale_fan_paar32_avx2(x, &lanes.b);
    let same = _mm256_xor_si256(
        _mm256_and_si256(xa, lanes.even),
        _mm256_andnot_si256(lanes.even, xb),
    );
    let cross = scale_fan_paar32_avx2(_mm256_shuffle_epi8(x, lanes.swap4), &lanes.c);
    _mm256_xor_si256(same, cross)
}

/// `dst ^= coeff * src` (Fan–Paar GF(2^64), AVX2).
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeff: Elem<FanPaar64>,
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf64::mul_add_avx2: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(8),
        "fan_paar::gf64::mul_add_avx2: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    align_spill_slots();
    let l = lanes(coeff);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let d = _mm256_loadu_si256(&*dst_lane);
        let r = scale(x, &l);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, r));
    }
    fallback::mul_row::<FanPaar64, true>(dst_tail, coeff, src_tail);
}

/// `dst = coeff * dst` (Fan–Paar GF(2^64), AVX2).
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: Elem<FanPaar64>) {
    assert!(
        dst.len().is_multiple_of(8),
        "fan_paar::gf64::mul_assign_avx2: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    align_spill_slots();
    let l = lanes(coeff);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes.iter_mut() {
        let x = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, scale(x, &l));
    }
    fallback::mul_assign::<FanPaar64>(dst_tail, coeff);
}

/// `dst = coeff * src` (Fan–Paar GF(2^64), AVX2), fused.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeff: Elem<FanPaar64>,
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf64::mul_into_avx2: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(8),
        "fan_paar::gf64::mul_into_avx2: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    align_spill_slots();
    let l = lanes(coeff);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        _mm256_storeu_si256(dst_lane, scale(x, &l));
    }
    fallback::mul_row::<FanPaar64, false>(dst_tail, coeff, src_tail);
}

#[archmage::rite(v3, import_intrinsics)]
fn butterfly_slice_avx2(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: Elem<FanPaar64>,
) {
    if coeff.to_raw() == 0 {
        match dir {
            ButterflyDir::Dit => high.copy_from_slice(low),
            ButterflyDir::Dif => {
                let zero = _mm256_setzero_si256();
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(&*dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dl, _mm256_xor_si256(a, b));
                    _mm256_storeu_si256(dh, zero);
                }
                fallback::butterfly_assign::<FanPaar64>(lo_rest, hi_rest, dir, coeff);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(&*dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dh, _mm256_xor_si256(a, b));
                }
                fallback::butterfly_assign::<FanPaar64>(lo_rest, hi_rest, dir, coeff);
            }
        }
        return;
    }

    align_spill_slots();
    let l = lanes(coeff);
    let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out = _mm256_xor_si256(a, scale(b, &l));
                _mm256_storeu_si256(dl, out);
                _mm256_storeu_si256(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let diff = _mm256_xor_si256(a, b);
                _mm256_storeu_si256(dl, diff);
                _mm256_storeu_si256(dh, scale(diff, &l));
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_lo = _mm256_xor_si256(a, scale(b, &l));
                _mm256_storeu_si256(dl, out_lo);
                _mm256_storeu_si256(dh, _mm256_xor_si256(out_lo, b));
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_hi = _mm256_xor_si256(a, b);
                _mm256_storeu_si256(dl, _mm256_xor_si256(a, scale(out_hi, &l)));
                _mm256_storeu_si256(dh, out_hi);
            }
        }
    }
    fallback::butterfly_assign::<FanPaar64>(lo_rest, hi_rest, dir, coeff);
}

/// Fused single-pass butterfly over `(low, high)` in Fan–Paar GF(2^64), AVX2.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: Elem<FanPaar64>,
) {
    check_butterfly_pair(
        "fan_paar::gf64::butterfly_assign_avx2",
        low.len(),
        high.len(),
        8,
    );
    butterfly_slice_avx2(low, high, dir, coeff);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in Fan–Paar GF(2^64), AVX2.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 8, `low.len() != high.len()`,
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
    twiddle: impl Fn(usize) -> Elem<FanPaar64>,
) {
    check_butterfly_rows(
        "fan_paar::gf64::butterfly_rows_assign_avx2",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        8,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice_avx2(lo_row, hi_row, bdir, twiddle(j));
    }
}
