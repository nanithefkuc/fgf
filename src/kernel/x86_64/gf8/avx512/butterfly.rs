//! Fused single-pass register-resident GF(2^8) butterfly kernels over AVX-512 64-byte lanes.

use super::super::super::{check_butterfly_pair, check_butterfly_rows, radix2_dir_to_butterfly};
use super::super::Prepared;
use super::super::gfni::butterfly_slice_gfni;
use super::{bfactor_avx512, bmul_avx512};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

/// Single-pass 64-byte AVX-512 butterfly body over equal-length slices.
#[archmage::rite(v4x, import_intrinsics)]
fn butterfly_slice_avx512(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, coeff: Prepared) {
    if coeff.is_zero() {
        match dir {
            ButterflyDir::Dit => high.copy_from_slice(low),
            ButterflyDir::Dif => {
                let zero = _mm512_setzero_si512();
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<64>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<64>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm512_loadu_si512(&*dl);
                    let b = _mm512_loadu_si512(&*dh);
                    _mm512_storeu_si512(dl, _mm512_xor_si512(a, b));
                    _mm512_storeu_si512(dh, zero);
                }
                butterfly_slice_gfni::<false>(lo_rest, hi_rest, dir, coeff);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<64>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<64>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm512_loadu_si512(&*dl);
                    let b = _mm512_loadu_si512(&*dh);
                    _mm512_storeu_si512(dh, _mm512_xor_si512(a, b));
                }
                butterfly_slice_gfni::<false>(lo_rest, hi_rest, dir, coeff);
            }
        }
        return;
    }

    let factor = bfactor_avx512(coeff.affine);
    let (lo_tiles, lo_mid) = low.as_chunks_mut::<128>();
    let (hi_tiles, hi_mid) = high.as_chunks_mut::<128>();

    match dir {
        ButterflyDir::Dit => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<64>();
                let (dh, _) = ht.as_chunks_mut::<64>();
                let a0 = _mm512_loadu_si512(&dl[0]);
                let a1 = _mm512_loadu_si512(&dl[1]);
                let b0 = _mm512_loadu_si512(&dh[0]);
                let b1 = _mm512_loadu_si512(&dh[1]);
                let o0 = _mm512_xor_si512(a0, bmul_avx512(b0, factor));
                let o1 = _mm512_xor_si512(a1, bmul_avx512(b1, factor));
                _mm512_storeu_si512(&mut dl[0], o0);
                _mm512_storeu_si512(&mut dl[1], o1);
                _mm512_storeu_si512(&mut dh[0], o0);
                _mm512_storeu_si512(&mut dh[1], o1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<64>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<64>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let out = _mm512_xor_si512(a, bmul_avx512(b, factor));
                _mm512_storeu_si512(dl, out);
                _mm512_storeu_si512(dh, out);
            }
            butterfly_slice_gfni::<false>(lo_rest, hi_rest, dir, coeff);
        }
        ButterflyDir::Dif => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<64>();
                let (dh, _) = ht.as_chunks_mut::<64>();
                let a0 = _mm512_loadu_si512(&dl[0]);
                let a1 = _mm512_loadu_si512(&dl[1]);
                let b0 = _mm512_loadu_si512(&dh[0]);
                let b1 = _mm512_loadu_si512(&dh[1]);
                let d0 = _mm512_xor_si512(a0, b0);
                let d1 = _mm512_xor_si512(a1, b1);
                let h0 = bmul_avx512(d0, factor);
                let h1 = bmul_avx512(d1, factor);
                _mm512_storeu_si512(&mut dl[0], d0);
                _mm512_storeu_si512(&mut dl[1], d1);
                _mm512_storeu_si512(&mut dh[0], h0);
                _mm512_storeu_si512(&mut dh[1], h1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<64>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<64>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let diff = _mm512_xor_si512(a, b);
                _mm512_storeu_si512(dl, diff);
                _mm512_storeu_si512(dh, bmul_avx512(diff, factor));
            }
            butterfly_slice_gfni::<false>(lo_rest, hi_rest, dir, coeff);
        }
        ButterflyDir::AdditiveForward => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<64>();
                let (dh, _) = ht.as_chunks_mut::<64>();
                let a0 = _mm512_loadu_si512(&dl[0]);
                let a1 = _mm512_loadu_si512(&dl[1]);
                let b0 = _mm512_loadu_si512(&dh[0]);
                let b1 = _mm512_loadu_si512(&dh[1]);
                let l0 = _mm512_xor_si512(a0, bmul_avx512(b0, factor));
                let l1 = _mm512_xor_si512(a1, bmul_avx512(b1, factor));
                let h0 = _mm512_xor_si512(l0, b0);
                let h1 = _mm512_xor_si512(l1, b1);
                _mm512_storeu_si512(&mut dl[0], l0);
                _mm512_storeu_si512(&mut dl[1], l1);
                _mm512_storeu_si512(&mut dh[0], h0);
                _mm512_storeu_si512(&mut dh[1], h1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<64>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<64>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let out_lo = _mm512_xor_si512(a, bmul_avx512(b, factor));
                _mm512_storeu_si512(dl, out_lo);
                _mm512_storeu_si512(dh, _mm512_xor_si512(out_lo, b));
            }
            butterfly_slice_gfni::<false>(lo_rest, hi_rest, dir, coeff);
        }
        ButterflyDir::AdditiveInverse => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<64>();
                let (dh, _) = ht.as_chunks_mut::<64>();
                let a0 = _mm512_loadu_si512(&dl[0]);
                let a1 = _mm512_loadu_si512(&dl[1]);
                let b0 = _mm512_loadu_si512(&dh[0]);
                let b1 = _mm512_loadu_si512(&dh[1]);
                let h0 = _mm512_xor_si512(a0, b0);
                let h1 = _mm512_xor_si512(a1, b1);
                let l0 = _mm512_xor_si512(a0, bmul_avx512(h0, factor));
                let l1 = _mm512_xor_si512(a1, bmul_avx512(h1, factor));
                _mm512_storeu_si512(&mut dl[0], l0);
                _mm512_storeu_si512(&mut dl[1], l1);
                _mm512_storeu_si512(&mut dh[0], h0);
                _mm512_storeu_si512(&mut dh[1], h1);
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<64>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<64>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let out_hi = _mm512_xor_si512(a, b);
                _mm512_storeu_si512(dl, _mm512_xor_si512(a, bmul_avx512(out_hi, factor)));
                _mm512_storeu_si512(dh, out_hi);
            }
            butterfly_slice_gfni::<false>(lo_rest, hi_rest, dir, coeff);
        }
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^8), AVX-512.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: Prepared,
) {
    check_butterfly_pair("gf8::butterfly_assign_avx512", low.len(), high.len(), 1);
    butterfly_slice_avx512(low, high, dir, coeff);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^8), AVX-512.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> Prepared,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_avx512",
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
        butterfly_slice_avx512(lo_row, hi_row, bdir, twiddle(j));
    }
}
