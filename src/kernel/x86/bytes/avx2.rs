//! AVX2 byte kernels over 32-byte lanes.

use crate::kernel::bytes::{xor_gather_offsets_scalar, xor_gather_slices_scalar};
use crate::kernel::routing::HALF_LANE_PEEL_MIN;
use crate::kernel::scalar;

/// `dst ^= src` using 32-byte AVX2 lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_avx2(token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    xor_avx2_validated(token, dst, src);
}

/// `dst ^= src` using 32-byte AVX2 lanes for equal-length slices.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_avx2_validated(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    // A destination 16 bytes into a 32-byte lane splits every store across
    // cache lines; one 16-byte head aligns the whole remaining body. The
    // floor is HALF_LANE_PEEL_MIN. The aligned path passes its slices
    // through untouched so the peel check is its only cost.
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

/// The `xor_avx2` lanes over the slices the entry hands them: 128-byte
/// tiles, single 32-byte lanes, a 16-byte step, then the scalar tail.
#[archmage::attune(v3, import_intrinsics)]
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
        let d = _mm256_loadu_si256(dst_lane);
        let s = _mm256_loadu_si256(src_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, s));
    }

    let (dst_lanes, dst_tail) = dst_tail.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_tail.as_chunks::<16>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = _mm_loadu_si128(dst_lane);
        let s = _mm_loadu_si128(src_lane);
        _mm_storeu_si128(dst_lane, _mm_xor_si128(d, s));
    }
    scalar::xor(dst_tail, src_tail);
}

/// Accumulates offset-addressed sources, validating every source before write.
///
/// # Panics
/// Panics if any offset plus `dst.len()` overflows or exceeds `region.len()`.
/// Every source is validated before any destination byte is written.
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_gather_avx2(
    token: archmage::X64V3Token,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    for &start in offsets {
        assert!(
            (start as usize)
                .checked_add(dst.len())
                .is_some_and(|end| end <= region.len()),
            "xor_gather_avx2: offset + length exceeds region",
        );
    }
    xor_gather_avx2_validated(token, region, dst, offsets);
}

/// The caller has validated every source window against the full destination.
/// Fixed compile-time tiles keep every accumulator live in YMM/XMM registers
/// without spilling a `[__m256i; 8]` array to the stack.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_gather_avx2_validated(
    _token: archmage::X64V3Token,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    if dst.is_empty() || offsets.is_empty() {
        return;
    }
    let (tiles, mut rest) = dst.as_chunks_mut::<256>();
    let mut base = 0;
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        let mut a1 = _mm256_loadu_si256(&d[1]);
        let mut a2 = _mm256_loadu_si256(&d[2]);
        let mut a3 = _mm256_loadu_si256(&d[3]);
        let mut a4 = _mm256_loadu_si256(&d[4]);
        let mut a5 = _mm256_loadu_si256(&d[5]);
        let mut a6 = _mm256_loadu_si256(&d[6]);
        let mut a7 = _mm256_loadu_si256(&d[7]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 256].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(&s[1]));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(&s[2]));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(&s[3]));
            a4 = _mm256_xor_si256(a4, _mm256_loadu_si256(&s[4]));
            a5 = _mm256_xor_si256(a5, _mm256_loadu_si256(&s[5]));
            a6 = _mm256_xor_si256(a6, _mm256_loadu_si256(&s[6]));
            a7 = _mm256_xor_si256(a7, _mm256_loadu_si256(&s[7]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        _mm256_storeu_si256(&mut d[1], a1);
        _mm256_storeu_si256(&mut d[2], a2);
        _mm256_storeu_si256(&mut d[3], a3);
        _mm256_storeu_si256(&mut d[4], a4);
        _mm256_storeu_si256(&mut d[5], a5);
        _mm256_storeu_si256(&mut d[6], a6);
        _mm256_storeu_si256(&mut d[7], a7);
        base += 256;
    }
    if rest.len() >= 128 {
        let (tile, after) = rest.split_at_mut(128);
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        let mut a1 = _mm256_loadu_si256(&d[1]);
        let mut a2 = _mm256_loadu_si256(&d[2]);
        let mut a3 = _mm256_loadu_si256(&d[3]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 128].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(&s[1]));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(&s[2]));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(&s[3]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        _mm256_storeu_si256(&mut d[1], a1);
        _mm256_storeu_si256(&mut d[2], a2);
        _mm256_storeu_si256(&mut d[3], a3);
        base += 128;
        rest = after;
    }
    if rest.len() >= 64 {
        let (tile, after) = rest.split_at_mut(64);
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        let mut a1 = _mm256_loadu_si256(&d[1]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 64].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(&s[1]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        _mm256_storeu_si256(&mut d[1], a1);
        base += 64;
        rest = after;
    }
    if rest.len() >= 32 {
        let (tile, after) = rest.split_at_mut(32);
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 32].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        base += 32;
        rest = after;
    }
    if rest.len() >= 16 {
        let (tile, after) = rest.split_at_mut(16);
        let (d, _) = tile.as_chunks_mut::<16>();
        let mut a0 = _mm_loadu_si128(&d[0]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 16].as_chunks::<16>();
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(&s[0]));
        }
        _mm_storeu_si128(&mut d[0], a0);
        base += 16;
        rest = after;
    }
    if !rest.is_empty() {
        xor_gather_offsets_scalar(region, rest, offsets, base);
    }
}

/// Slice-addressed counterpart of [`xor_gather_avx2_validated`].
///
/// The caller has validated every source slice matches `dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_gather_slices_avx2_validated(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    srcs: &[&[u8]],
) {
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    let (tiles, mut rest) = dst.as_chunks_mut::<256>();
    let mut base = 0;
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        let mut a1 = _mm256_loadu_si256(&d[1]);
        let mut a2 = _mm256_loadu_si256(&d[2]);
        let mut a3 = _mm256_loadu_si256(&d[3]);
        let mut a4 = _mm256_loadu_si256(&d[4]);
        let mut a5 = _mm256_loadu_si256(&d[5]);
        let mut a6 = _mm256_loadu_si256(&d[6]);
        let mut a7 = _mm256_loadu_si256(&d[7]);
        for &src in srcs {
            let (s, _) = src[base..base + 256].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(&s[1]));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(&s[2]));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(&s[3]));
            a4 = _mm256_xor_si256(a4, _mm256_loadu_si256(&s[4]));
            a5 = _mm256_xor_si256(a5, _mm256_loadu_si256(&s[5]));
            a6 = _mm256_xor_si256(a6, _mm256_loadu_si256(&s[6]));
            a7 = _mm256_xor_si256(a7, _mm256_loadu_si256(&s[7]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        _mm256_storeu_si256(&mut d[1], a1);
        _mm256_storeu_si256(&mut d[2], a2);
        _mm256_storeu_si256(&mut d[3], a3);
        _mm256_storeu_si256(&mut d[4], a4);
        _mm256_storeu_si256(&mut d[5], a5);
        _mm256_storeu_si256(&mut d[6], a6);
        _mm256_storeu_si256(&mut d[7], a7);
        base += 256;
    }
    if rest.len() >= 128 {
        let (tile, after) = rest.split_at_mut(128);
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        let mut a1 = _mm256_loadu_si256(&d[1]);
        let mut a2 = _mm256_loadu_si256(&d[2]);
        let mut a3 = _mm256_loadu_si256(&d[3]);
        for &src in srcs {
            let (s, _) = src[base..base + 128].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(&s[1]));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(&s[2]));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(&s[3]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        _mm256_storeu_si256(&mut d[1], a1);
        _mm256_storeu_si256(&mut d[2], a2);
        _mm256_storeu_si256(&mut d[3], a3);
        base += 128;
        rest = after;
    }
    if rest.len() >= 64 {
        let (tile, after) = rest.split_at_mut(64);
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        let mut a1 = _mm256_loadu_si256(&d[1]);
        for &src in srcs {
            let (s, _) = src[base..base + 64].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(&s[1]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        _mm256_storeu_si256(&mut d[1], a1);
        base += 64;
        rest = after;
    }
    if rest.len() >= 32 {
        let (tile, after) = rest.split_at_mut(32);
        let (d, _) = tile.as_chunks_mut::<32>();
        let mut a0 = _mm256_loadu_si256(&d[0]);
        for &src in srcs {
            let (s, _) = src[base..base + 32].as_chunks::<32>();
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(&s[0]));
        }
        _mm256_storeu_si256(&mut d[0], a0);
        base += 32;
        rest = after;
    }
    if rest.len() >= 16 {
        let (tile, after) = rest.split_at_mut(16);
        let (d, _) = tile.as_chunks_mut::<16>();
        let mut a0 = _mm_loadu_si128(&d[0]);
        for &src in srcs {
            let (s, _) = src[base..base + 16].as_chunks::<16>();
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(&s[0]));
        }
        _mm_storeu_si128(&mut d[0], a0);
        base += 16;
        rest = after;
    }
    if !rest.is_empty() {
        xor_gather_slices_scalar(rest, srcs, base);
    }
}

/// `dst[i] ^= value_bytes[i % value_bytes.len()]` for every byte — one
/// element broadcast across every lane, the binary fields'
/// `add_assign_scalar`.
///
/// `value_bytes` holds one element's little-endian encoding, 1 to 16 bytes.
/// One 32-byte pattern cycled from it is built on the stack, loaded once,
/// and exclusive-ORed into the destination through the lane walk of
/// [`xor_avx2`].
/// Every lane boundary is a multiple of the element width, so the pattern's
/// phase matches the destination's element phase throughout. Value widths
/// that do not divide the lane fall back to the portable byte-cyclic form.
///
/// # Panics
/// Panics if `value_bytes` is empty or longer than 16 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_broadcast_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value_bytes: &[u8]) {
    assert!(
        !value_bytes.is_empty() && value_bytes.len() <= 16,
        "xor_broadcast_avx2: value is {} bytes, expected 1..=16",
        value_bytes.len(),
    );
    // A lane-wide pattern repeats only if the value divides it; other widths
    // fall to the portable byte-cyclic form rather than misalign the phase.
    if 32 % value_bytes.len() != 0 {
        scalar::xor_broadcast_bytes(dst, value_bytes);
        return;
    }
    let mut pattern = [0u8; 32];
    for (byte, slot) in pattern.iter_mut().zip(value_bytes.iter().cycle()) {
        *byte = *slot;
    }
    let broadcast = _mm256_loadu_si256(&pattern);
    // The low half is the same cyclic pattern at phase zero, which is what
    // every 16-byte lane below needs: lanes start on 32-byte boundaries.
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
