//! AVX2 byte kernels over 32-byte lanes.

use crate::kernel::routing::HALF_LANE_PEEL_MIN;
use crate::kernel::scalar;

/// `dst ^= src` using 32-byte AVX2 lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        let (dst16, _) = dst[..16].as_chunks_mut::<16>();
        let (src16, _) = src[..16].as_chunks::<16>();
        let d = _mm_loadu_si128(&dst16[0]);
        let s = _mm_loadu_si128(&src16[0]);
        _mm_storeu_si128(&mut dst16[0], _mm_xor_si128(d, s));
        xor_impl(&mut dst[16..], &src[16..]);
    } else {
        xor_impl(dst, src);
    }
}

#[archmage::rite(v3, import_intrinsics)]
fn xor_impl(dst: &mut [u8], src: &[u8]) {
    let (dst_tiles, dst_tail) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_tail) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = _mm256_loadu_si256(&*dst_lane);
            let s = _mm256_loadu_si256(src_lane);
            _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, s));
        }
    }

    let (dst_lanes, dst_tail) = dst_tail.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_tail.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = _mm256_loadu_si256(&*dst_lane);
        let s = _mm256_loadu_si256(src_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, s));
    }

    let (dst_lanes, dst_tail) = dst_tail.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_tail.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = _mm_loadu_si128(&*dst_lane);
        let s = _mm_loadu_si128(src_lane);
        _mm_storeu_si128(dst_lane, _mm_xor_si128(d, s));
    }
    scalar::xor(dst_tail, src_tail);
}

/// `dst = a ^ b` using 32-byte AVX2 lanes in a single pass.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        let (dst16, _) = dst[..16].as_chunks_mut::<16>();
        let (a16, _) = a[..16].as_chunks::<16>();
        let (b16, _) = b[..16].as_chunks::<16>();
        _mm_storeu_si128(
            &mut dst16[0],
            _mm_xor_si128(_mm_loadu_si128(&a16[0]), _mm_loadu_si128(&b16[0])),
        );
        xor_into_impl(&mut dst[16..], &a[16..], &b[16..]);
    } else {
        xor_into_impl(dst, a, b);
    }
}

#[archmage::rite(v3, import_intrinsics)]
fn xor_into_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (a_tiles, a_rest) = a.as_chunks::<128>();
    let (b_tiles, b_rest) = b.as_chunks::<128>();
    for ((dt, at), bt) in dst_tiles.iter_mut().zip(a_tiles).zip(b_tiles) {
        let (dl, _) = dt.as_chunks_mut::<32>();
        let (al, _) = at.as_chunks::<32>();
        let (bl, _) = bt.as_chunks::<32>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            _mm256_storeu_si256(
                d,
                _mm256_xor_si256(_mm256_loadu_si256(x), _mm256_loadu_si256(y)),
            );
        }
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a_rest.as_chunks::<32>();
    let (b_lanes, b_rest) = b_rest.as_chunks::<32>();
    for ((d, x), y) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        _mm256_storeu_si256(
            d,
            _mm256_xor_si256(_mm256_loadu_si256(x), _mm256_loadu_si256(y)),
        );
    }
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for ((d, x), y) in dst16.iter_mut().zip(a16).zip(b16) {
        _mm_storeu_si128(d, _mm_xor_si128(_mm_loadu_si128(x), _mm_loadu_si128(y)));
    }
    scalar::sub_into_xor(dst_tail, a_tail, b_tail);
}

/// `dst ^= sum(srcs[i])` holding the destination in registers across the
/// whole source list.
///
/// # Panics
/// Panics if any offset plus `dst.len()` exceeds the region length. Every
/// offset is checked, with overflow-safe arithmetic, before any destination
/// byte is written.
#[archmage::arcane(import_intrinsics)]
pub fn xor_gather_avx2(
    token: archmage::X64V3Token,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("xor_gather_avx2: offset + length overflows");
        assert!(
            end <= region.len(),
            "xor_gather_avx2: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    let whole = dst.len() & !31;
    let tail = dst.len() - whole;
    if whole == 0 || whole > 8 * 32 || tail != 0 {
        for &start in offsets {
            let start = start as usize;
            xor_avx2(token, dst, &region[start..start + live]);
        }
        return;
    }
    let (dst_lanes, _) = dst.as_chunks_mut::<32>();
    for (lane, dst_lane) in dst_lanes.iter_mut().enumerate() {
        let mut acc = _mm256_loadu_si256(&*dst_lane);
        for &start in offsets {
            let base = start as usize + lane * 32;
            let src_lane = region[base..base + 32].first_chunk().unwrap();
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256(src_lane));
        }
        _mm256_storeu_si256(dst_lane, acc);
    }
}

/// `dst[i] ^= value_bytes[i % value_bytes.len()]` over 32-byte AVX2 lanes.
///
/// # Panics
/// Panics if `value_bytes` is empty or longer than 16 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_broadcast_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value_bytes: &[u8]) {
    assert!(
        !value_bytes.is_empty() && value_bytes.len() <= 16,
        "xor_broadcast_avx2: value is {} bytes, expected 1..=16",
        value_bytes.len(),
    );
    if !32usize.is_multiple_of(value_bytes.len()) {
        scalar::xor_broadcast_bytes(dst, value_bytes);
        return;
    }
    let mut pattern = [0u8; 32];
    for (byte, slot) in pattern.iter_mut().zip(value_bytes.iter().cycle()) {
        *byte = *slot;
    }
    let broadcast = _mm256_loadu_si256(&pattern);
    let broadcast16 = _mm256_castsi256_si128(broadcast);

    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for lane in dst_lanes {
        let d = _mm256_loadu_si256(&*lane);
        _mm256_storeu_si256(lane, _mm256_xor_si256(d, broadcast));
    }
    let (dst_lanes, dst_tail) = dst_tail.as_chunks_mut::<16>();
    for lane in dst_lanes {
        let d = _mm_loadu_si128(&*lane);
        _mm_storeu_si128(lane, _mm_xor_si128(d, broadcast16));
    }
    scalar::xor_broadcast_bytes(dst_tail, value_bytes);
}
