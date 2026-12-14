//! Single-buffer GF(2^16) GFNI kernels over 32-byte lanes.

use super::super::super::{PREFETCH_AHEAD, nt_split, prefetch_dst, prefetch_tile, store_avx2};
use super::super::{broadcast_words, check_elements, swap_mask_avx2};
use super::scale_gfni;
use crate::kernel::routing::HALF_LANE_PEEL_MIN;
use crate::kernel::tables::TowerCoeff;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `coeff * src` for one 16-byte lane, the SSE-width [`scale_gfni`].
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn scale_half(src: __m128i, swapped: __m128i, same: __m128i, cross: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_gf2p8mul_epi8(src, same),
        _mm_gf2p8mul_epi8(swapped, cross),
    )
}

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn scale_one(word: u16, coeff: TowerCoeff) -> u16 {
    let (same_word, cross_word) = broadcast_words(coeff);
    let same_half = _mm256_castsi256_si128(_mm256_set1_epi16(same_word));
    let cross_half = _mm256_castsi256_si128(_mm256_set1_epi16(cross_word));
    let swap_half = _mm256_castsi256_si128(swap_mask_avx2());
    let x = _mm_set_epi16(0, 0, 0, 0, 0, 0, 0, word as i16);
    let product = scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half);
    _mm_cvtsi128_si64(product).cast_unsigned() as u16
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn scale_tail(
    bytes: &[u8],
    same_half: __m128i,
    cross_half: __m128i,
    swap_half: __m128i,
) -> [u8; 16] {
    let mut staged = [0u8; 16];
    staged[..bytes.len()].copy_from_slice(bytes);
    let x = _mm_loadu_si128(&staged);
    let product = scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half);
    let mut out = [0u8; 16];
    _mm_storeu_si128(&mut out, product);
    out
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn mul_add_tail(dst: &mut [u8], coeff: TowerCoeff, src: &[u8]) {
    let (same_word, cross_word) = broadcast_words(coeff);
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(_mm256_set1_epi16(same_word)),
        _mm256_castsi256_si128(_mm256_set1_epi16(cross_word)),
        _mm256_castsi256_si128(swap_mask_avx2()),
    );
    let scaled = scale_tail(src, same_half, cross_half, swap_half);
    for (d, &s) in dst.iter_mut().zip(&scaled[..src.len()]) {
        *d ^= s;
    }
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn mul_assign_tail(dst: &mut [u8], coeff: TowerCoeff) {
    let (same_word, cross_word) = broadcast_words(coeff);
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(_mm256_set1_epi16(same_word)),
        _mm256_castsi256_si128(_mm256_set1_epi16(cross_word)),
        _mm256_castsi256_si128(swap_mask_avx2()),
    );
    let scaled = scale_tail(dst, same_half, cross_half, swap_half);
    dst.copy_from_slice(&scaled[..dst.len()]);
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn mul_into_tail(dst: &mut [u8], coeff: TowerCoeff, src: &[u8]) {
    let (same_word, cross_word) = broadcast_words(coeff);
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(_mm256_set1_epi16(same_word)),
        _mm256_castsi256_si128(_mm256_set1_epi16(cross_word)),
        _mm256_castsi256_si128(swap_mask_avx2()),
    );
    let scaled = scale_tail(src, same_half, cross_half, swap_half);
    dst.copy_from_slice(&scaled[..dst.len()]);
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
    coeff: TowerCoeff,
    src: &[u8],
) {
    check_elements("gf16::mul_add_gfni", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_add_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if !dst.is_empty() && dst.len() <= 2 {
        let product = scale_one(u16::from_le_bytes([src[0], src[1]]), coeff);
        let [p0, p1] = product.to_le_bytes();
        dst[0] ^= p0;
        dst[1] ^= p1;
        return;
    }
    if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        let (same_word, cross_word) = broadcast_words(coeff);
        let (same_half, cross_half, swap_half) = (
            _mm256_castsi256_si128(_mm256_set1_epi16(same_word)),
            _mm256_castsi256_si128(_mm256_set1_epi16(cross_word)),
            _mm256_castsi256_si128(swap_mask_avx2()),
        );
        let x = _mm_loadu_si128(&src[..16].as_chunks::<16>().0[0]);
        let p = scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half);
        let d16 = &mut dst[..16].as_chunks_mut::<16>().0[0];
        let d = _mm_loadu_si128(d16);
        _mm_storeu_si128(d16, _mm_xor_si128(d, p));
        mul_add_impl(&mut dst[16..], coeff, &src[16..]);
    } else {
        mul_add_impl(dst, coeff, src);
    }
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn mul_add_impl(dst: &mut [u8], coeff: TowerCoeff, src: &[u8]) {
    let (same_word, cross_word) = broadcast_words(coeff);
    let same = _mm256_set1_epi16(same_word);
    let cross = _mm256_set1_epi16(cross_word);
    let swap = swap_mask_avx2();
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(same),
        _mm256_castsi256_si128(cross),
        _mm256_castsi256_si128(swap),
    );

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let x = _mm256_loadu_si256(src_lane);
            let p = scale_gfni(x, _mm256_shuffle_epi8(x, swap), same, cross);
            let d = _mm256_loadu_si256(&*dst_lane);
            _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, p));
        }
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let p = scale_gfni(x, _mm256_shuffle_epi8(x, swap), same, cross);
        let d = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, p));
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm_loadu_si128(src_lane);
        let p = scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half);
        let d = _mm_loadu_si128(&*dst_lane);
        _mm_storeu_si128(dst_lane, _mm_xor_si128(d, p));
    }
    if !src_tail.is_empty() {
        let tail: fn(&mut [u8], TowerCoeff, &[u8]) = mul_add_tail;
        core::hint::black_box(tail)(dst_tail, coeff, src_tail);
    }
}

/// `dst = coeff * dst` with `GF2P8MULB` over 32-byte lanes.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_gfni(_token: archmage::X64V3GfniCryptoToken, dst: &mut [u8], coeff: TowerCoeff) {
    check_elements("gf16::mul_assign_gfni", dst.len());
    if !dst.is_empty() && dst.len() <= 2 {
        let product = scale_one(u16::from_le_bytes([dst[0], dst[1]]), coeff);
        let [p0, p1] = product.to_le_bytes();
        dst[0] = p0;
        dst[1] = p1;
        return;
    }
    if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        let (same_word, cross_word) = broadcast_words(coeff);
        let (same_half, cross_half, swap_half) = (
            _mm256_castsi256_si128(_mm256_set1_epi16(same_word)),
            _mm256_castsi256_si128(_mm256_set1_epi16(cross_word)),
            _mm256_castsi256_si128(swap_mask_avx2()),
        );
        let d16 = &mut dst[..16].as_chunks_mut::<16>().0[0];
        let x = _mm_loadu_si128(d16);
        let p = scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half);
        _mm_storeu_si128(d16, p);
        mul_assign_impl(&mut dst[16..], coeff);
    } else {
        mul_assign_impl(dst, coeff);
    }
}

#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn mul_assign_impl(dst: &mut [u8], coeff: TowerCoeff) {
    let (same_word, cross_word) = broadcast_words(coeff);
    let same = _mm256_set1_epi16(same_word);
    let cross = _mm256_set1_epi16(cross_word);
    let swap = swap_mask_avx2();
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(same),
        _mm256_castsi256_si128(cross),
        _mm256_castsi256_si128(swap),
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let x = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(
            dst_lane,
            scale_gfni(x, _mm256_shuffle_epi8(x, swap), same, cross),
        );
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for dst_lane in dst_lanes {
        let x = _mm_loadu_si128(&*dst_lane);
        _mm_storeu_si128(
            dst_lane,
            scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half),
        );
    }
    if !dst_tail.is_empty() {
        let tail: fn(&mut [u8], TowerCoeff) = mul_assign_tail;
        core::hint::black_box(tail)(dst_tail, coeff);
    }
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
    coeff: TowerCoeff,
    src: &[u8],
) {
    check_elements("gf16::mul_into_gfni", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_into_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if !dst.is_empty() && dst.len() <= 2 {
        let product = scale_one(u16::from_le_bytes([src[0], src[1]]), coeff);
        let [p0, p1] = product.to_le_bytes();
        dst[0] = p0;
        dst[1] = p1;
        return;
    }
    if let Some(peel) = nt_split(dst, 2) {
        let (head, body) = dst.split_at_mut(peel);
        let (src_head, src_body) = src.split_at(peel);
        mul_into_impl::<false>(head, coeff, src_head);
        mul_into_impl::<true>(body, coeff, src_body);
        _mm_sfence();
    } else {
        let head = if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
            16
        } else {
            0
        };
        if head != 0 {
            let (dst_head, dst) = dst.split_at_mut(head);
            let (src_head, src) = src.split_at(head);
            mul_into_impl::<false>(dst_head, coeff, src_head);
            mul_into_impl::<false>(dst, coeff, src);
        } else {
            mul_into_impl::<false>(dst, coeff, src);
        }
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
pub(super) fn mul_into_impl<const NT: bool>(dst: &mut [u8], coeff: TowerCoeff, src: &[u8]) {
    let (same_word, cross_word) = broadcast_words(coeff);
    let same = _mm256_set1_epi16(same_word);
    let cross = _mm256_set1_epi16(cross_word);
    let swap = swap_mask_avx2();

    let prefetch = prefetch_dst(dst, NT);
    let tiles = dst.len() / 128 * 128;
    let (mut dst_rest_tiles, dst_rest) = dst.split_at_mut(tiles);
    let (mut src_rest_tiles, src_rest) = src.split_at(tiles);
    while !dst_rest_tiles.is_empty() {
        if prefetch && dst_rest_tiles.len() >= PREFETCH_AHEAD + 128 {
            prefetch_tile(&dst_rest_tiles[PREFETCH_AHEAD..]);
        }
        let (dst_tile, dst_next) = dst_rest_tiles.split_at_mut(128);
        let (src_tile, src_next) = src_rest_tiles.split_at(128);
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let x = _mm256_loadu_si256(src_lane);
            let p = scale_gfni(x, _mm256_shuffle_epi8(x, swap), same, cross);
            // SAFETY:
            // MEMORY VALIDITY & ALIGNMENT
            // SINCE: `dst_lane` is a live 32-byte slice of `dst`, and `NT` bodies start
            //        on a 32-byte boundary via `nt_split` and advance by 32-byte lanes.
            // THUS: `store_avx2::<NT>` writes safely inside `dst`.
            unsafe { store_avx2::<NT>(dst_lane.as_mut_ptr(), p) };
        }
        dst_rest_tiles = dst_next;
        src_rest_tiles = src_next;
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let p = scale_gfni(x, _mm256_shuffle_epi8(x, swap), same, cross);
        _mm256_storeu_si256(dst_lane, p);
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    let (same_half, cross_half, swap_half) = (
        _mm256_castsi256_si128(same),
        _mm256_castsi256_si128(cross),
        _mm256_castsi256_si128(swap),
    );
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm_loadu_si128(src_lane);
        let p = scale_half(x, _mm_shuffle_epi8(x, swap_half), same_half, cross_half);
        _mm_storeu_si128(dst_lane, p);
    }
    if !src_tail.is_empty() {
        let tail: fn(&mut [u8], TowerCoeff, &[u8]) = mul_into_tail;
        core::hint::black_box(tail)(dst_tail, coeff, src_tail);
    }
}
