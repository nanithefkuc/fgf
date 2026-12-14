//! AVX-512 byte kernels over 64-byte lanes.

use super::avx2::{xor_avx2, xor_into_avx2};
use crate::kernel::routing::XOR_PEEL_MIN;

/// `dst ^= src` using 64-byte AVX-512 lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::arcane(import_intrinsics)]
pub fn xor_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "xor_avx512: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    let head = if dst.len() < XOR_PEEL_MIN {
        0
    } else {
        dst.as_ptr().align_offset(64).min(dst.len())
    };
    let (dst_head, dst) = dst.split_at_mut(head);
    let (src_head, src) = src.split_at(head);
    if head > 0 {
        xor_avx2(token.v3(), dst_head, src_head);
    }

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<256>();
    let (src_tiles, src_rest) = src.as_chunks::<256>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<64>();
        let (src_lanes, _) = src_tile.as_chunks::<64>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = _mm512_loadu_si512(&*dst_lane);
            let s = _mm512_loadu_si512(src_lane);
            _mm512_storeu_si512(dst_lane, _mm512_xor_si512(d, s));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = _mm512_loadu_si512(&*dst_lane);
        let s = _mm512_loadu_si512(src_lane);
        _mm512_storeu_si512(dst_lane, _mm512_xor_si512(d, s));
    }
    if !dst_tail.is_empty() {
        xor_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst = a ^ b` using 64-byte AVX-512 lanes in a single pass.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::arcane(import_intrinsics)]
pub fn xor_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    let head = if dst.len() < XOR_PEEL_MIN {
        0
    } else {
        dst.as_ptr().align_offset(64).min(dst.len())
    };
    let (dst_head, dst) = dst.split_at_mut(head);
    let (a_head, a) = a.split_at(head);
    let (b_head, b) = b.split_at(head);
    if head > 0 {
        xor_into_avx2(token.v3(), dst_head, a_head, b_head);
    }

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<256>();
    let (a_tiles, a_rest) = a.as_chunks::<256>();
    let (b_tiles, b_rest) = b.as_chunks::<256>();
    for ((dt, at), bt) in dst_tiles.iter_mut().zip(a_tiles).zip(b_tiles) {
        let (dl, _) = dt.as_chunks_mut::<64>();
        let (al, _) = at.as_chunks::<64>();
        let (bl, _) = bt.as_chunks::<64>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            _mm512_storeu_si512(
                d,
                _mm512_xor_si512(_mm512_loadu_si512(x), _mm512_loadu_si512(y)),
            );
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a_rest.as_chunks::<64>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<64>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        _mm512_storeu_si512(
            d,
            _mm512_xor_si512(_mm512_loadu_si512(x), _mm512_loadu_si512(y)),
        );
    }
    if !dst_tail.is_empty() {
        xor_into_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// Number of set bits in `buf`, using 64-byte `VPOPCNTQ` lanes.
#[allow(clippy::cast_sign_loss, clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn count_ones_avx512(_token: archmage::X64V4xToken, buf: &[u8]) -> u64 {
    let (tiles, rest) = buf.as_chunks::<256>();
    let mut acc = [_mm512_setzero_si512(); 4];
    for tile in tiles {
        let (lanes, _) = tile.as_chunks::<64>();
        for (slot, lane) in acc.iter_mut().zip(lanes) {
            *slot = _mm512_add_epi64(*slot, _mm512_popcnt_epi64(_mm512_loadu_si512(lane)));
        }
    }
    let (lanes, tail) = rest.as_chunks::<64>();
    for lane in lanes {
        acc[0] = _mm512_add_epi64(acc[0], _mm512_popcnt_epi64(_mm512_loadu_si512(lane)));
    }
    let sum = _mm512_add_epi64(
        _mm512_add_epi64(acc[0], acc[1]),
        _mm512_add_epi64(acc[2], acc[3]),
    );
    let vector = _mm512_reduce_add_epi64(sum) as u64;
    vector
        + tail
            .iter()
            .map(|byte| u64::from(byte.count_ones()))
            .sum::<u64>()
}
