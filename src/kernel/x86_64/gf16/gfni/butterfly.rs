//! Fused single-pass register-resident GF(2^16) butterfly kernels over GFNI 32-byte lanes.

use super::super::super::{check_butterfly_pair, check_butterfly_rows, radix2_dir_to_butterfly};
use super::super::{broadcast_words, swap_mask_avx2};
use super::scale_gfni;
use super::single::scale_half;
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::tables::TowerCoeff;

/// Sub-16-byte staged SSE butterfly tail using exact GFNI base multiplies.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn butterfly_tail_gfni(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, coeff: TowerCoeff) {
    let n = low.len();
    debug_assert_eq!(n, high.len());
    debug_assert!(n < 16);
    let mut lo_buf = [0u8; 16];
    let mut hi_buf = [0u8; 16];
    lo_buf[..n].copy_from_slice(low);
    hi_buf[..n].copy_from_slice(high);

    let (same_word, cross_word) = broadcast_words(coeff);
    let same = _mm256_castsi256_si128(_mm256_set1_epi16(same_word));
    let cross = _mm256_castsi256_si128(_mm256_set1_epi16(cross_word));
    let swap = _mm256_castsi256_si128(swap_mask_avx2());

    let a = _mm_loadu_si128(&lo_buf);
    let b = _mm_loadu_si128(&hi_buf);
    let (out_lo, out_hi) = match dir {
        ButterflyDir::Dit => {
            let p = scale_half(b, _mm_shuffle_epi8(b, swap), same, cross);
            let out = _mm_xor_si128(a, p);
            (out, out)
        }
        ButterflyDir::Dif => {
            let diff = _mm_xor_si128(a, b);
            let p = scale_half(diff, _mm_shuffle_epi8(diff, swap), same, cross);
            (diff, p)
        }
        ButterflyDir::AdditiveForward => {
            let p = scale_half(b, _mm_shuffle_epi8(b, swap), same, cross);
            let lo = _mm_xor_si128(a, p);
            let hi = _mm_xor_si128(lo, b);
            (lo, hi)
        }
        ButterflyDir::AdditiveInverse => {
            let hi = _mm_xor_si128(a, b);
            let p = scale_half(hi, _mm_shuffle_epi8(hi, swap), same, cross);
            let lo = _mm_xor_si128(a, p);
            (lo, hi)
        }
    };
    _mm_storeu_si128(&mut lo_buf, out_lo);
    _mm_storeu_si128(&mut hi_buf, out_hi);
    low.copy_from_slice(&lo_buf[..n]);
    high.copy_from_slice(&hi_buf[..n]);
}

/// Single-pass 32-byte GFNI butterfly body over GF(2^16) tower elements.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86_64::gf16) fn butterfly_slice_gfni(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: TowerCoeff,
) {
    if coeff.coeff == 0 {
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

    let (same_word, cross_word) = broadcast_words(coeff);
    let same = _mm256_set1_epi16(same_word);
    let cross = _mm256_set1_epi16(cross_word);
    let swap = swap_mask_avx2();
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(same),
        _mm256_castsi256_si128(cross),
        _mm256_castsi256_si128(swap),
    );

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
                let o0 = _mm256_xor_si256(
                    a0,
                    scale_gfni(b0, _mm256_shuffle_epi8(b0, swap), same, cross),
                );
                let o1 = _mm256_xor_si256(
                    a1,
                    scale_gfni(b1, _mm256_shuffle_epi8(b1, swap), same, cross),
                );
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
                let out =
                    _mm256_xor_si256(a, scale_gfni(b, _mm256_shuffle_epi8(b, swap), same, cross));
                _mm256_storeu_si256(dl, out);
                _mm256_storeu_si256(dh, out);
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let out = _mm_xor_si128(
                    a,
                    scale_half(b, _mm_shuffle_epi8(b, swap_half), same_half, cross_half),
                );
                _mm_storeu_si128(dl, out);
                _mm_storeu_si128(dh, out);
            }
            if !lo_tail.is_empty() {
                let tail: fn(&mut [u8], &mut [u8], ButterflyDir, TowerCoeff) = butterfly_tail_gfni;
                core::hint::black_box(tail)(lo_tail, hi_tail, dir, coeff);
            }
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
                let h0 = scale_gfni(d0, _mm256_shuffle_epi8(d0, swap), same, cross);
                let h1 = scale_gfni(d1, _mm256_shuffle_epi8(d1, swap), same, cross);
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
                _mm256_storeu_si256(
                    dh,
                    scale_gfni(diff, _mm256_shuffle_epi8(diff, swap), same, cross),
                );
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let diff = _mm_xor_si128(a, b);
                _mm_storeu_si128(dl, diff);
                _mm_storeu_si128(
                    dh,
                    scale_half(
                        diff,
                        _mm_shuffle_epi8(diff, swap_half),
                        same_half,
                        cross_half,
                    ),
                );
            }
            if !lo_tail.is_empty() {
                let tail: fn(&mut [u8], &mut [u8], ButterflyDir, TowerCoeff) = butterfly_tail_gfni;
                core::hint::black_box(tail)(lo_tail, hi_tail, dir, coeff);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (lt, ht) in lo_tiles.iter_mut().zip(hi_tiles) {
                let (dl, _) = lt.as_chunks_mut::<32>();
                let (dh, _) = ht.as_chunks_mut::<32>();
                let a0 = _mm256_loadu_si256(&dl[0]);
                let a1 = _mm256_loadu_si256(&dl[1]);
                let b0 = _mm256_loadu_si256(&dh[0]);
                let b1 = _mm256_loadu_si256(&dh[1]);
                let l0 = _mm256_xor_si256(
                    a0,
                    scale_gfni(b0, _mm256_shuffle_epi8(b0, swap), same, cross),
                );
                let l1 = _mm256_xor_si256(
                    a1,
                    scale_gfni(b1, _mm256_shuffle_epi8(b1, swap), same, cross),
                );
                _mm256_storeu_si256(&mut dl[0], l0);
                _mm256_storeu_si256(&mut dl[1], l1);
                _mm256_storeu_si256(&mut dh[0], _mm256_xor_si256(l0, b0));
                _mm256_storeu_si256(&mut dh[1], _mm256_xor_si256(l1, b1));
            }
            let (lo_lanes, lo_rest) = lo_mid.as_chunks_mut::<32>();
            let (hi_lanes, hi_rest) = hi_mid.as_chunks_mut::<32>();
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_lo =
                    _mm256_xor_si256(a, scale_gfni(b, _mm256_shuffle_epi8(b, swap), same, cross));
                _mm256_storeu_si256(dl, out_lo);
                _mm256_storeu_si256(dh, _mm256_xor_si256(out_lo, b));
            }
            let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
            let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
            for (dl, dh) in lo16.iter_mut().zip(hi16) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let out_lo = _mm_xor_si128(
                    a,
                    scale_half(b, _mm_shuffle_epi8(b, swap_half), same_half, cross_half),
                );
                _mm_storeu_si128(dl, out_lo);
                _mm_storeu_si128(dh, _mm_xor_si128(out_lo, b));
            }
            if !lo_tail.is_empty() {
                let tail: fn(&mut [u8], &mut [u8], ButterflyDir, TowerCoeff) = butterfly_tail_gfni;
                core::hint::black_box(tail)(lo_tail, hi_tail, dir, coeff);
            }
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
                let l0 = _mm256_xor_si256(
                    a0,
                    scale_gfni(h0, _mm256_shuffle_epi8(h0, swap), same, cross),
                );
                let l1 = _mm256_xor_si256(
                    a1,
                    scale_gfni(h1, _mm256_shuffle_epi8(h1, swap), same, cross),
                );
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
                _mm256_storeu_si256(
                    dl,
                    _mm256_xor_si256(
                        a,
                        scale_gfni(out_hi, _mm256_shuffle_epi8(out_hi, swap), same, cross),
                    ),
                );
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
                    _mm_xor_si128(
                        a,
                        scale_half(
                            out_hi,
                            _mm_shuffle_epi8(out_hi, swap_half),
                            same_half,
                            cross_half,
                        ),
                    ),
                );
                _mm_storeu_si128(dh, out_hi);
            }
            if !lo_tail.is_empty() {
                let tail: fn(&mut [u8], &mut [u8], ButterflyDir, TowerCoeff) = butterfly_tail_gfni;
                core::hint::black_box(tail)(lo_tail, hi_tail, dir, coeff);
            }
        }
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^16), GFNI.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: TowerCoeff,
) {
    check_butterfly_pair("gf16::butterfly_assign_gfni", low.len(), high.len(), 2);
    butterfly_slice_gfni(low, high, dir, coeff);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^16), GFNI.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 2, `low.len() != high.len()`,
/// or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> TowerCoeff,
) {
    check_butterfly_rows(
        "gf16::butterfly_rows_assign_gfni",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        2,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice_gfni(lo_row, hi_row, bdir, twiddle(j));
    }
}
