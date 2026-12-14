//! Field-independent byte kernels for `aarch64` NEON.

use crate::kernel::scalar;

/// `dst ^= src` using 16-byte NEON lanes (4x unrolled).
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    xor_impl(dst, src);
}

#[archmage::rite(neon, import_intrinsics)]
fn xor_impl(dst: &mut [u8], src: &[u8]) {
    let (dst_tiles, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_tail) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = vld1q_u8(&*dst_lane);
            let s = vld1q_u8(src_lane);
            vst1q_u8(dst_lane, veorq_u8(d, s));
        }
    }

    let (dst_lanes, dst_tail) = dst_tail.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_tail.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = vld1q_u8(&*dst_lane);
        let s = vld1q_u8(src_lane);
        vst1q_u8(dst_lane, veorq_u8(d, s));
    }
    scalar::xor(dst_tail, src_tail);
}

/// `dst = a ^ b` using 16-byte NEON lanes in a single pass.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_into_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    xor_into_impl(dst, a, b);
}

#[archmage::rite(neon, import_intrinsics)]
fn xor_into_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_tiles, a_rest) = a.as_chunks::<64>();
    let (b_tiles, b_rest) = b.as_chunks::<64>();
    for ((dt, at), bt) in dst_tiles.iter_mut().zip(a_tiles).zip(b_tiles) {
        let (dl, _) = dt.as_chunks_mut::<16>();
        let (al, _) = at.as_chunks::<16>();
        let (bl, _) = bt.as_chunks::<16>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            vst1q_u8(d, veorq_u8(vld1q_u8(x), vld1q_u8(y)));
        }
    }

    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for ((d, x), y) in dst16.iter_mut().zip(a16).zip(b16) {
        vst1q_u8(d, veorq_u8(vld1q_u8(x), vld1q_u8(y)));
    }
    scalar::sub_into_xor(dst_tail, a_tail, b_tail);
}

/// `dst ^= sum(srcs[i])` holding 16-byte NEON lanes in registers across the
/// source list when `dst.len() <= 256`.
///
/// # Panics
/// Panics if any offset plus `dst.len()` overflows or exceeds `region.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_gather_neon(
    _token: archmage::NeonToken,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("xor_gather_neon: offset + length overflows");
        assert!(
            end <= region.len(),
            "xor_gather_neon: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    let whole = live & !15;
    if whole == 0 || whole > 16 * 16 {
        for &start in offsets {
            let start = start as usize;
            xor_impl(dst, &region[start..start + live]);
        }
        return;
    }
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for (lane, dst_lane) in dst_lanes.iter_mut().enumerate() {
        let mut acc = vld1q_u8(&*dst_lane);
        for &start in offsets {
            let base = start as usize + lane * 16;
            let src_lane = region[base..base + 16].first_chunk::<16>().unwrap();
            acc = veorq_u8(acc, vld1q_u8(src_lane));
        }
        vst1q_u8(dst_lane, acc);
    }
    if !dst_tail.is_empty() {
        for &start in offsets {
            let base = start as usize + whole;
            scalar::xor(dst_tail, &region[base..base + dst_tail.len()]);
        }
    }
}

/// `dst[i] ^= value_bytes[i % value_bytes.len()]` over 16-byte NEON lanes.
///
/// # Panics
/// Panics if `value_bytes` is empty or longer than 16 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn xor_broadcast_neon(_token: archmage::NeonToken, dst: &mut [u8], value_bytes: &[u8]) {
    assert!(
        !value_bytes.is_empty() && value_bytes.len() <= 16,
        "xor_broadcast_neon: value is {} bytes, expected 1..=16",
        value_bytes.len(),
    );
    if !16usize.is_multiple_of(value_bytes.len()) {
        scalar::xor_broadcast_bytes(dst, value_bytes);
        return;
    }
    let mut pattern = [0u8; 16];
    for (byte, slot) in pattern.iter_mut().zip(value_bytes.iter().cycle()) {
        *byte = *slot;
    }
    let pat = vld1q_u8(&pattern);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<64>();
    for tile in dst_tiles {
        let (lanes, _) = tile.as_chunks_mut::<16>();
        for lane in lanes {
            let d = vld1q_u8(&*lane);
            vst1q_u8(lane, veorq_u8(d, pat));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    for lane in dst_lanes {
        let d = vld1q_u8(&*lane);
        vst1q_u8(lane, veorq_u8(d, pat));
    }
    if !dst_tail.is_empty() {
        scalar::xor(dst_tail, &pattern[..dst_tail.len()]);
    }
}
