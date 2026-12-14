//! GFNI tower kernels over GF(2^64) 32-byte lanes.

use super::super::gf32::{REV4, SWAP1, SWAP2, load_mask};
use super::super::{check_butterfly_pair, check_butterfly_rows, radix2_dir_to_butterfly};
use super::{REV8, SWAP1_4, SWAP2_4, SWAP4};
use crate::binary::Rijndael64;
use crate::field::Elem;
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::fallback;
use crate::kernel::tables::gf64_tiles_raw;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[archmage::rite(v3)]
fn set1_tile(tile: u64) -> __m256i {
    _mm256_set1_epi64x(i64::from_ne_bytes(tile.to_ne_bytes()))
}

#[archmage::rite(v3_gfni_crypto)]
fn scale(x: __m256i, lane: &Lane) -> __m256i {
    _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(x, lane.same_a),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s1), lane.cross_a),
            ),
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s2), lane.same_b),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.rev4), lane.cross_b),
            ),
        ),
        _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s4), lane.same_c),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s1_4), lane.cross_c),
            ),
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s2_4), lane.same_d),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.rev8), lane.cross_d),
            ),
        ),
    )
}

struct Lane {
    same_a: __m256i,
    cross_a: __m256i,
    same_b: __m256i,
    cross_b: __m256i,
    same_c: __m256i,
    cross_c: __m256i,
    same_d: __m256i,
    cross_d: __m256i,
    s1: __m256i,
    s2: __m256i,
    rev4: __m256i,
    s4: __m256i,
    s1_4: __m256i,
    s2_4: __m256i,
    rev8: __m256i,
}

#[archmage::rite(v3_gfni_crypto)]
fn lane(tiles: [u64; 8]) -> Lane {
    Lane {
        same_a: set1_tile(tiles[0]),
        cross_a: set1_tile(tiles[1]),
        same_b: set1_tile(tiles[2]),
        cross_b: set1_tile(tiles[3]),
        same_c: set1_tile(tiles[4]),
        cross_c: set1_tile(tiles[5]),
        same_d: set1_tile(tiles[6]),
        cross_d: set1_tile(tiles[7]),
        s1: load_mask(&SWAP1),
        s2: load_mask(&SWAP2),
        rev4: load_mask(&REV4),
        s4: load_mask(&SWAP4),
        s1_4: load_mask(&SWAP1_4),
        s2_4: load_mask(&SWAP2_4),
        rev8: load_mask(&REV8),
    }
}

/// `dst ^= coeff * src` with `GF2P8MULB` over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael64>,
    tiles: [u64; 8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf64::mul_add_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(8),
        "gf64::mul_add_gfni: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let r = scale(x, &l);
        let d = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, r));
    }
    fallback::mul_row::<Rijndael64, true>(dst_tail, coeff, src_tail);
}

/// `dst = coeff * dst` with `GF2P8MULB` over 32-byte lanes.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael64>,
    tiles: [u64; 8],
) {
    assert!(
        dst.len().is_multiple_of(8),
        "gf64::mul_assign_gfni: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in lanes.iter_mut() {
        let x = _mm256_loadu_si256(&*dst_lane);
        let r = scale(x, &l);
        _mm256_storeu_si256(dst_lane, r);
    }
    fallback::mul_assign::<Rijndael64>(dst_tail, coeff);
}

/// `dst = coeff * src` with `GF2P8MULB` over 32-byte lanes, out of place.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael64>,
    tiles: [u64; 8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf64::mul_into_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(8),
        "gf64::mul_into_gfni: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let r = scale(x, &l);
        _mm256_storeu_si256(dst_lane, r);
    }
    fallback::mul_row::<Rijndael64, false>(dst_tail, coeff, src_tail);
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn butterfly_slice_gfni(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: Elem<Rijndael64>,
    tiles: [u64; 8],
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
                fallback::butterfly_assign::<Rijndael64>(lo_rest, hi_rest, dir, coeff);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(&*dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dh, _mm256_xor_si256(a, b));
                }
                fallback::butterfly_assign::<Rijndael64>(lo_rest, hi_rest, dir, coeff);
            }
        }
        return;
    }

    let l = lane(tiles);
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
    fallback::butterfly_assign::<Rijndael64>(lo_rest, hi_rest, dir, coeff);
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^64), GFNI.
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
    coeff: Elem<Rijndael64>,
    tiles: [u64; 8],
) {
    check_butterfly_pair("gf64::butterfly_assign_gfni", low.len(), high.len(), 8);
    butterfly_slice_gfni(low, high, dir, coeff, tiles);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^64), GFNI.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 8, `low.len() != high.len()`,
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
    twiddle: impl Fn(usize) -> Elem<Rijndael64>,
) {
    check_butterfly_rows(
        "gf64::butterfly_rows_assign_gfni",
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
        let coeff = twiddle(j);
        let tiles = gf64_tiles_raw(coeff.to_raw());
        butterfly_slice_gfni(lo_row, hi_row, bdir, coeff, tiles);
    }
}
