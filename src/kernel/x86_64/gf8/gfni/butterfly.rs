//! Fused single-pass register-resident GF(2^8) butterfly kernels over GFNI 32-byte lanes.

use super::super::super::{check_butterfly_pair, check_butterfly_rows, radix2_dir_to_butterfly};
use super::super::{Prepared, tail_butterfly_nibble};
use super::{bfactor_gfni, bfactor_gfni_half, bmul_gfni, bmul_gfni_half};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

/// Single-pass 32-byte GFNI butterfly body over equal-length slices.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86_64::gf8) fn butterfly_slice_gfni<const NATIVE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: Prepared,
) {
    if coeff.is_zero() {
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
                let zero16 = _mm_setzero_si128();
                let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
                let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
                for (dl, dh) in lo16.iter_mut().zip(hi16) {
                    let a = _mm_loadu_si128(&*dl);
                    let b = _mm_loadu_si128(&*dh);
                    _mm_storeu_si128(dl, _mm_xor_si128(a, b));
                    _mm_storeu_si128(dh, zero16);
                }
                for (a, b) in lo_tail.iter_mut().zip(hi_tail) {
                    *a ^= *b;
                    *b = 0;
                }
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dh, _mm256_xor_si256(a, b));
                }
                let (lo16, lo_tail) = lo_rest.as_chunks::<16>();
                let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
                for (dl, dh) in lo16.iter().zip(hi16) {
                    let a = _mm_loadu_si128(dl);
                    let b = _mm_loadu_si128(&*dh);
                    _mm_storeu_si128(dh, _mm_xor_si128(a, b));
                }
                for (&a, b) in lo_tail.iter().zip(hi_tail) {
                    *b ^= a;
                }
            }
        }
        return;
    }

    let factor = bfactor_gfni::<NATIVE>(coeff);
    let factor_half = bfactor_gfni_half::<NATIVE>(coeff);
    let (lo_tiles, lo_mid) = low.as_chunks_mut::<64>();
    let (hi_tiles, hi_mid) = high.as_chunks_mut::<64>();

    match dir {
        ButterflyDir::Dit => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<32>();
                let (dh, _) = ht.as_chunks_mut::<32>();
                let a0 = _mm256_loadu_si256(&dl[0]);
                let a1 = _mm256_loadu_si256(&dl[1]);
                let b0 = _mm256_loadu_si256(&dh[0]);
                let b1 = _mm256_loadu_si256(&dh[1]);
                let o0 = _mm256_xor_si256(a0, bmul_gfni::<NATIVE>(b0, factor));
                let o1 = _mm256_xor_si256(a1, bmul_gfni::<NATIVE>(b1, factor));
                _mm256_storeu_si256(&mut dl[0], o0);
                _mm256_storeu_si256(&mut dl[1], o1);
                _mm256_storeu_si256(&mut dh[0], o0);
                _mm256_storeu_si256(&mut dh[1], o1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<32>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<32>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out = _mm256_xor_si256(a, bmul_gfni::<NATIVE>(b, factor));
                _mm256_storeu_si256(dl, out);
                _mm256_storeu_si256(dh, out);
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let out = _mm_xor_si128(a, bmul_gfni_half::<NATIVE>(b, factor_half));
                _mm_storeu_si128(dl, out);
                _mm_storeu_si128(dh, out);
            }
            tail_butterfly_nibble(lo_tail, hi_tail, dir, coeff.table);
        }
        ButterflyDir::Dif => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<32>();
                let (dh, _) = ht.as_chunks_mut::<32>();
                let a0 = _mm256_loadu_si256(&dl[0]);
                let a1 = _mm256_loadu_si256(&dl[1]);
                let b0 = _mm256_loadu_si256(&dh[0]);
                let b1 = _mm256_loadu_si256(&dh[1]);
                let d0 = _mm256_xor_si256(a0, b0);
                let d1 = _mm256_xor_si256(a1, b1);
                let h0 = bmul_gfni::<NATIVE>(d0, factor);
                let h1 = bmul_gfni::<NATIVE>(d1, factor);
                _mm256_storeu_si256(&mut dl[0], d0);
                _mm256_storeu_si256(&mut dl[1], d1);
                _mm256_storeu_si256(&mut dh[0], h0);
                _mm256_storeu_si256(&mut dh[1], h1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<32>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<32>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let diff = _mm256_xor_si256(a, b);
                _mm256_storeu_si256(dl, diff);
                _mm256_storeu_si256(dh, bmul_gfni::<NATIVE>(diff, factor));
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let diff = _mm_xor_si128(a, b);
                _mm_storeu_si128(dl, diff);
                _mm_storeu_si128(dh, bmul_gfni_half::<NATIVE>(diff, factor_half));
            }
            tail_butterfly_nibble(lo_tail, hi_tail, dir, coeff.table);
        }
        ButterflyDir::AdditiveForward => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<32>();
                let (dh, _) = ht.as_chunks_mut::<32>();
                let a0 = _mm256_loadu_si256(&dl[0]);
                let a1 = _mm256_loadu_si256(&dl[1]);
                let b0 = _mm256_loadu_si256(&dh[0]);
                let b1 = _mm256_loadu_si256(&dh[1]);
                let l0 = _mm256_xor_si256(a0, bmul_gfni::<NATIVE>(b0, factor));
                let l1 = _mm256_xor_si256(a1, bmul_gfni::<NATIVE>(b1, factor));
                let h0 = _mm256_xor_si256(l0, b0);
                let h1 = _mm256_xor_si256(l1, b1);
                _mm256_storeu_si256(&mut dl[0], l0);
                _mm256_storeu_si256(&mut dl[1], l1);
                _mm256_storeu_si256(&mut dh[0], h0);
                _mm256_storeu_si256(&mut dh[1], h1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<32>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<32>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_lo = _mm256_xor_si256(a, bmul_gfni::<NATIVE>(b, factor));
                _mm256_storeu_si256(dl, out_lo);
                _mm256_storeu_si256(dh, _mm256_xor_si256(out_lo, b));
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let out_lo = _mm_xor_si128(a, bmul_gfni_half::<NATIVE>(b, factor_half));
                _mm_storeu_si128(dl, out_lo);
                _mm_storeu_si128(dh, _mm_xor_si128(out_lo, b));
            }
            tail_butterfly_nibble(lo_tail, hi_tail, dir, coeff.table);
        }
        ButterflyDir::AdditiveInverse => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<32>();
                let (dh, _) = ht.as_chunks_mut::<32>();
                let a0 = _mm256_loadu_si256(&dl[0]);
                let a1 = _mm256_loadu_si256(&dl[1]);
                let b0 = _mm256_loadu_si256(&dh[0]);
                let b1 = _mm256_loadu_si256(&dh[1]);
                let h0 = _mm256_xor_si256(a0, b0);
                let h1 = _mm256_xor_si256(a1, b1);
                let l0 = _mm256_xor_si256(a0, bmul_gfni::<NATIVE>(h0, factor));
                let l1 = _mm256_xor_si256(a1, bmul_gfni::<NATIVE>(h1, factor));
                _mm256_storeu_si256(&mut dl[0], l0);
                _mm256_storeu_si256(&mut dl[1], l1);
                _mm256_storeu_si256(&mut dh[0], h0);
                _mm256_storeu_si256(&mut dh[1], h1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<32>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<32>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_hi = _mm256_xor_si256(a, b);
                _mm256_storeu_si256(dl, _mm256_xor_si256(a, bmul_gfni::<NATIVE>(out_hi, factor)));
                _mm256_storeu_si256(dh, out_hi);
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let out_hi = _mm_xor_si128(a, b);
                _mm_storeu_si128(
                    dl,
                    _mm_xor_si128(a, bmul_gfni_half::<NATIVE>(out_hi, factor_half)),
                );
                _mm_storeu_si128(dh, out_hi);
            }
            tail_butterfly_nibble(lo_tail, hi_tail, dir, coeff.table);
        }
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^8), GFNI.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: Prepared,
) {
    check_butterfly_pair("gf8::butterfly_assign_gfni", low.len(), high.len(), 1);
    butterfly_slice_gfni::<NATIVE>(low, high, dir, coeff);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^8), GFNI.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> Prepared,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_gfni",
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
        butterfly_slice_gfni::<NATIVE>(lo_row, hi_row, bdir, twiddle(j));
    }
}
