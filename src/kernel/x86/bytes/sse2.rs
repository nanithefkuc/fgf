//! SSE2 byte kernels over 16-byte lanes.

use crate::kernel::bytes::{xor_gather_offsets_scalar, xor_gather_slices_scalar};
use crate::kernel::scalar;

/// `dst ^= src` using 16-byte SSE2 lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_sse2(token: archmage::X64V1Token, dst: &mut [u8], src: &[u8]) {
    xor_sse2_validated(token, dst, src);
}

/// `dst ^= src` using 16-byte SSE2 lanes for equal-length slices.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_sse2_validated(_token: archmage::X64V1Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let (dst_tiles, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_tiles, src_tail) = src.as_chunks::<64>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<16>();
        let (src_lanes, _) = src_tile.as_chunks::<16>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = _mm_loadu_si128(&*dst_lane);
            let s = _mm_loadu_si128(src_lane);
            _mm_storeu_si128(dst_lane, _mm_xor_si128(d, s));
        }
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

/// Offset-addressed register-blocked XOR gather over 16-byte SSE2 lanes.
///
/// The caller has validated every source window against `dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_gather_sse2_validated(
    _token: archmage::X64V1Token,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    if dst.is_empty() || offsets.is_empty() {
        return;
    }
    let (tiles, mut rest) = dst.as_chunks_mut::<64>();
    let mut base = 0;
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<16>();
        let mut a0 = _mm_loadu_si128(&d[0]);
        let mut a1 = _mm_loadu_si128(&d[1]);
        let mut a2 = _mm_loadu_si128(&d[2]);
        let mut a3 = _mm_loadu_si128(&d[3]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 64].as_chunks::<16>();
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(&s[0]));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(&s[1]));
            a2 = _mm_xor_si128(a2, _mm_loadu_si128(&s[2]));
            a3 = _mm_xor_si128(a3, _mm_loadu_si128(&s[3]));
        }
        _mm_storeu_si128(&mut d[0], a0);
        _mm_storeu_si128(&mut d[1], a1);
        _mm_storeu_si128(&mut d[2], a2);
        _mm_storeu_si128(&mut d[3], a3);
        base += 64;
    }
    if rest.len() >= 32 {
        let (tile, after) = rest.split_at_mut(32);
        let (d, _) = tile.as_chunks_mut::<16>();
        let mut a0 = _mm_loadu_si128(&d[0]);
        let mut a1 = _mm_loadu_si128(&d[1]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 32].as_chunks::<16>();
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(&s[0]));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(&s[1]));
        }
        _mm_storeu_si128(&mut d[0], a0);
        _mm_storeu_si128(&mut d[1], a1);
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

/// Slice-addressed counterpart of [`xor_gather_sse2_validated`].
///
/// The caller has validated every source slice matches `dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_gather_slices_sse2_validated(
    _token: archmage::X64V1Token,
    dst: &mut [u8],
    srcs: &[&[u8]],
) {
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    let (tiles, mut rest) = dst.as_chunks_mut::<64>();
    let mut base = 0;
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<16>();
        let mut a0 = _mm_loadu_si128(&d[0]);
        let mut a1 = _mm_loadu_si128(&d[1]);
        let mut a2 = _mm_loadu_si128(&d[2]);
        let mut a3 = _mm_loadu_si128(&d[3]);
        for &src in srcs {
            let (s, _) = src[base..base + 64].as_chunks::<16>();
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(&s[0]));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(&s[1]));
            a2 = _mm_xor_si128(a2, _mm_loadu_si128(&s[2]));
            a3 = _mm_xor_si128(a3, _mm_loadu_si128(&s[3]));
        }
        _mm_storeu_si128(&mut d[0], a0);
        _mm_storeu_si128(&mut d[1], a1);
        _mm_storeu_si128(&mut d[2], a2);
        _mm_storeu_si128(&mut d[3], a3);
        base += 64;
    }
    if rest.len() >= 32 {
        let (tile, after) = rest.split_at_mut(32);
        let (d, _) = tile.as_chunks_mut::<16>();
        let mut a0 = _mm_loadu_si128(&d[0]);
        let mut a1 = _mm_loadu_si128(&d[1]);
        for &src in srcs {
            let (s, _) = src[base..base + 32].as_chunks::<16>();
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(&s[0]));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(&s[1]));
        }
        _mm_storeu_si128(&mut d[0], a0);
        _mm_storeu_si128(&mut d[1], a1);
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

/// [`xor_broadcast_avx2`](super::xor_broadcast_avx2) over 16-byte SSE2 lanes, for the `V2` tier.
///
/// # Panics
/// Panics if `value_bytes` is empty or longer than 16 bytes.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_broadcast_sse2(_token: archmage::X64V1Token, dst: &mut [u8], value_bytes: &[u8]) {
    assert!(
        !value_bytes.is_empty() && value_bytes.len() <= 16,
        "xor_broadcast_sse2: value is {} bytes, expected 1..=16",
        value_bytes.len(),
    );
    // A lane-wide pattern repeats only if the value divides it; other widths
    // fall to the portable byte-cyclic form rather than misalign the phase.
    if 16 % value_bytes.len() != 0 {
        scalar::xor_broadcast_bytes(dst, value_bytes);
        return;
    }
    let mut pattern = [0u8; 16];
    for (byte, slot) in pattern.iter_mut().zip(value_bytes.iter().cycle()) {
        *byte = *slot;
    }
    let broadcast = _mm_loadu_si128(&pattern);

    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<16>();
    for lane in dst_lanes {
        let d = _mm_loadu_si128(&*lane);
        _mm_storeu_si128(lane, _mm_xor_si128(d, broadcast));
    }
    scalar::xor_broadcast_bytes(dst_tail, value_bytes);
}
