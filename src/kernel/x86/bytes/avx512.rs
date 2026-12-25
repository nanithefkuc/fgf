//! AVX-512 byte kernels over 64-byte lanes.
//!
//! Complete 64-byte lanes run here; the XOR remainder descends through the
//! AVX2 entry and the population-count remainder through a scalar count.

use crate::kernel::bytes::{xor_gather_offsets_scalar, xor_gather_slices_scalar};
use crate::kernel::routing::XOR_PEEL_MIN;

/// Non-overlapping register-only `dst ^= src` for sub-64-byte slices.
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn xor_sub64_avx512(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert!(dst.len() < 64);
    let (d32, dst) = dst.as_chunks_mut::<32>();
    let (s32, src) = src.as_chunks::<32>();
    if let (Some(d), Some(s)) = (d32.first_mut(), s32.first()) {
        let r = _mm256_xor_si256(_mm256_loadu_si256(&*d), _mm256_loadu_si256(s));
        _mm256_storeu_si256(d, r);
    }
    let (d16, dst) = dst.as_chunks_mut::<16>();
    let (s16, src) = src.as_chunks::<16>();
    if let (Some(d), Some(s)) = (d16.first_mut(), s16.first()) {
        let r = _mm_xor_si128(_mm_loadu_si128(&*d), _mm_loadu_si128(s));
        _mm_storeu_si128(d, r);
    }
    let (d8, dst) = dst.as_chunks_mut::<8>();
    let (s8, src) = src.as_chunks::<8>();
    if let (Some(d), Some(s)) = (d8.first_mut(), s8.first()) {
        *d = (u64::from_ne_bytes(*d) ^ u64::from_ne_bytes(*s)).to_ne_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    let (s4, src) = src.as_chunks::<4>();
    if let (Some(d), Some(s)) = (d4.first_mut(), s4.first()) {
        *d = (u32::from_ne_bytes(*d) ^ u32::from_ne_bytes(*s)).to_ne_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    let (s2, src) = src.as_chunks::<2>();
    if let (Some(d), Some(s)) = (d2.first_mut(), s2.first()) {
        *d = (u16::from_ne_bytes(*d) ^ u16::from_ne_bytes(*s)).to_ne_bytes();
    }
    if let (Some(d), Some(s)) = (dst.first_mut(), src.first()) {
        *d ^= *s;
    }
}

/// `dst ^= src` using 64-byte AVX-512 lanes.
///
/// Sub-64-byte slices, head peels (from `XOR_PEEL_MIN` bytes), and trailing
/// remainders use non-overlapping register-only `32 -> 16 -> 8 -> 4 -> 2 -> 1`
/// XOR without stack staging or overlapping masked stores.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    xor_avx512_validated(token, dst, src);
}

/// `dst ^= src` using 64-byte AVX-512 lanes for equal-length slices.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_avx512_validated(_token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "xor_avx512: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    let orig_len = dst.len();
    if orig_len == 0 {
        return;
    }
    if orig_len < 64 {
        xor_sub64_avx512(dst, src);
        return;
    }
    let head = if orig_len < XOR_PEEL_MIN {
        0
    } else {
        let align = dst.as_ptr().align_offset(64);
        if align == usize::MAX || align >= orig_len {
            0
        } else {
            align
        }
    };
    let (dst_head, body_dst) = dst.split_at_mut(head);
    let (src_head, body_src) = src.split_at(head);
    if !dst_head.is_empty() {
        xor_sub64_avx512(dst_head, src_head);
    }

    let (dst_tiles, dst_rest) = body_dst.as_chunks_mut::<256>();
    let (src_tiles, src_rest) = body_src.as_chunks::<256>();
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
        xor_sub64_avx512(dst_tail, src_tail);
    }
}

/// Accumulates offset-addressed sources, validating every source before write.
///
/// # Panics
/// Panics if any offset plus `dst.len()` overflows or exceeds `region.len()`.
/// Every source is validated before any destination byte is written.
#[archmage::attune(wrap, import_intrinsics)]
pub fn xor_gather_avx512(
    token: archmage::X64V4Token,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    for &start in offsets {
        assert!(
            (start as usize)
                .checked_add(dst.len())
                .is_some_and(|end| end <= region.len()),
            "xor_gather_avx512: offset + length exceeds region",
        );
    }
    xor_gather_avx512_validated(token, region, dst, offsets);
}

/// The caller has validated every source window against the full destination.
/// Fixed compile-time tiles keep every accumulator live in ZMM/YMM/XMM
/// registers without spilling a `[__m512i; 4]` array to the stack.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_gather_avx512_validated(
    _token: archmage::X64V4Token,
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    if dst.is_empty() || offsets.is_empty() {
        return;
    }
    let (tiles, mut rest) = dst.as_chunks_mut::<512>();
    let mut base = 0;
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        let mut a1 = _mm512_loadu_si512(&d[1]);
        let mut a2 = _mm512_loadu_si512(&d[2]);
        let mut a3 = _mm512_loadu_si512(&d[3]);
        let mut a4 = _mm512_loadu_si512(&d[4]);
        let mut a5 = _mm512_loadu_si512(&d[5]);
        let mut a6 = _mm512_loadu_si512(&d[6]);
        let mut a7 = _mm512_loadu_si512(&d[7]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 512].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(&s[1]));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(&s[2]));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(&s[3]));
            a4 = _mm512_xor_si512(a4, _mm512_loadu_si512(&s[4]));
            a5 = _mm512_xor_si512(a5, _mm512_loadu_si512(&s[5]));
            a6 = _mm512_xor_si512(a6, _mm512_loadu_si512(&s[6]));
            a7 = _mm512_xor_si512(a7, _mm512_loadu_si512(&s[7]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
        _mm512_storeu_si512(&mut d[1], a1);
        _mm512_storeu_si512(&mut d[2], a2);
        _mm512_storeu_si512(&mut d[3], a3);
        _mm512_storeu_si512(&mut d[4], a4);
        _mm512_storeu_si512(&mut d[5], a5);
        _mm512_storeu_si512(&mut d[6], a6);
        _mm512_storeu_si512(&mut d[7], a7);
        base += 512;
    }
    if rest.len() >= 256 {
        let (tile, after) = rest.split_at_mut(256);
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        let mut a1 = _mm512_loadu_si512(&d[1]);
        let mut a2 = _mm512_loadu_si512(&d[2]);
        let mut a3 = _mm512_loadu_si512(&d[3]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 256].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(&s[1]));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(&s[2]));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(&s[3]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
        _mm512_storeu_si512(&mut d[1], a1);
        _mm512_storeu_si512(&mut d[2], a2);
        _mm512_storeu_si512(&mut d[3], a3);
        base += 256;
        rest = after;
    }
    if rest.len() >= 128 {
        let (tile, after) = rest.split_at_mut(128);
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        let mut a1 = _mm512_loadu_si512(&d[1]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 128].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(&s[1]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
        _mm512_storeu_si512(&mut d[1], a1);
        base += 128;
        rest = after;
    }
    if rest.len() >= 64 {
        let (tile, after) = rest.split_at_mut(64);
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        for &start in offsets {
            let off = start as usize + base;
            let (s, _) = region[off..off + 64].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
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

/// Slice-addressed counterpart of [`xor_gather_avx512_validated`].
///
/// The caller has validated every source slice matches `dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_gather_slices_avx512_validated(
    _token: archmage::X64V4Token,
    dst: &mut [u8],
    srcs: &[&[u8]],
) {
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    let (tiles, mut rest) = dst.as_chunks_mut::<512>();
    let mut base = 0;
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        let mut a1 = _mm512_loadu_si512(&d[1]);
        let mut a2 = _mm512_loadu_si512(&d[2]);
        let mut a3 = _mm512_loadu_si512(&d[3]);
        let mut a4 = _mm512_loadu_si512(&d[4]);
        let mut a5 = _mm512_loadu_si512(&d[5]);
        let mut a6 = _mm512_loadu_si512(&d[6]);
        let mut a7 = _mm512_loadu_si512(&d[7]);
        for &src in srcs {
            let (s, _) = src[base..base + 512].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(&s[1]));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(&s[2]));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(&s[3]));
            a4 = _mm512_xor_si512(a4, _mm512_loadu_si512(&s[4]));
            a5 = _mm512_xor_si512(a5, _mm512_loadu_si512(&s[5]));
            a6 = _mm512_xor_si512(a6, _mm512_loadu_si512(&s[6]));
            a7 = _mm512_xor_si512(a7, _mm512_loadu_si512(&s[7]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
        _mm512_storeu_si512(&mut d[1], a1);
        _mm512_storeu_si512(&mut d[2], a2);
        _mm512_storeu_si512(&mut d[3], a3);
        _mm512_storeu_si512(&mut d[4], a4);
        _mm512_storeu_si512(&mut d[5], a5);
        _mm512_storeu_si512(&mut d[6], a6);
        _mm512_storeu_si512(&mut d[7], a7);
        base += 512;
    }
    if rest.len() >= 256 {
        let (tile, after) = rest.split_at_mut(256);
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        let mut a1 = _mm512_loadu_si512(&d[1]);
        let mut a2 = _mm512_loadu_si512(&d[2]);
        let mut a3 = _mm512_loadu_si512(&d[3]);
        for &src in srcs {
            let (s, _) = src[base..base + 256].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(&s[1]));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(&s[2]));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(&s[3]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
        _mm512_storeu_si512(&mut d[1], a1);
        _mm512_storeu_si512(&mut d[2], a2);
        _mm512_storeu_si512(&mut d[3], a3);
        base += 256;
        rest = after;
    }
    if rest.len() >= 128 {
        let (tile, after) = rest.split_at_mut(128);
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        let mut a1 = _mm512_loadu_si512(&d[1]);
        for &src in srcs {
            let (s, _) = src[base..base + 128].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(&s[1]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
        _mm512_storeu_si512(&mut d[1], a1);
        base += 128;
        rest = after;
    }
    if rest.len() >= 64 {
        let (tile, after) = rest.split_at_mut(64);
        let (d, _) = tile.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&d[0]);
        for &src in srcs {
            let (s, _) = src[base..base + 64].as_chunks::<64>();
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(&s[0]));
        }
        _mm512_storeu_si512(&mut d[0], a0);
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

/// Number of set bits in `buf`, using 64-byte `VPOPCNTQ` lanes.
///
/// Four independent accumulators cover the instruction latency; each 64-bit
/// lane sums per-word counts, which no buffer can overflow.
#[allow(clippy::cast_sign_loss, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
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
    // Every lane holds a count of at most `8 * buf.len()` bits: non-negative.
    let vector = _mm512_reduce_add_epi64(sum) as u64;
    vector
        + tail
            .iter()
            .map(|byte| u64::from(byte.count_ones()))
            .sum::<u64>()
}

/// `dst = a & b` over 64-byte AVX-512 lanes (512-byte tiles -> 64 -> AVX2 tail).
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn and_into_avx512(token: archmage::X64V4xToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert!(
        dst.len() == a.len() && a.len() == b.len(),
        "and_into_avx512: length mismatch ({}, {}, {})",
        dst.len(),
        a.len(),
        b.len(),
    );
    let (d_tiles, d_rest) = dst.as_chunks_mut::<512>();
    let (a_tiles, a_rest) = a.as_chunks::<512>();
    let (b_tiles, b_rest) = b.as_chunks::<512>();
    for ((dt, at), bt) in d_tiles.iter_mut().zip(a_tiles).zip(b_tiles) {
        let (dl, _) = dt.as_chunks_mut::<64>();
        let (al, _) = at.as_chunks::<64>();
        let (bl, _) = bt.as_chunks::<64>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let r = _mm512_and_si512(_mm512_loadu_si512(x), _mm512_loadu_si512(y));
            _mm512_storeu_si512(d, r);
        }
    }
    let (d_lanes, d_rest) = d_rest.as_chunks_mut::<64>();
    let (a_lanes, a_rest) = a_rest.as_chunks::<64>();
    let (b_lanes, b_rest) = b_rest.as_chunks::<64>();
    for ((d, x), y) in d_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let r = _mm512_and_si512(_mm512_loadu_si512(x), _mm512_loadu_si512(y));
        _mm512_storeu_si512(d, r);
    }
    if !d_rest.is_empty() {
        super::avx2::and_into_avx2(token.v3(), d_rest, a_rest, b_rest);
    }
}

/// `dst &= src` over 64-byte AVX-512 lanes (512-byte tiles -> 64 -> AVX2 tail).
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn and_assign_avx512(token: archmage::X64V4xToken, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "and_assign_avx512: length mismatch");
    let (d_tiles, d_rest) = dst.as_chunks_mut::<512>();
    let (s_tiles, s_rest) = src.as_chunks::<512>();
    for (dt, st) in d_tiles.iter_mut().zip(s_tiles) {
        let (dl, _) = dt.as_chunks_mut::<64>();
        let (sl, _) = st.as_chunks::<64>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let r = _mm512_and_si512(_mm512_loadu_si512(&*d), _mm512_loadu_si512(s));
            _mm512_storeu_si512(d, r);
        }
    }
    let (d_lanes, d_rest) = d_rest.as_chunks_mut::<64>();
    let (s_lanes, s_rest) = s_rest.as_chunks::<64>();
    for (d, s) in d_lanes.iter_mut().zip(s_lanes) {
        let r = _mm512_and_si512(_mm512_loadu_si512(&*d), _mm512_loadu_si512(s));
        _mm512_storeu_si512(d, r);
    }
    if !d_rest.is_empty() {
        super::avx2::and_assign_avx2(token.v3(), d_rest, s_rest);
    }
}

/// `dst &= !mask` over 64-byte AVX-512 lanes (512-byte tiles -> 64 -> AVX2 tail).
///
/// Intel's `_mm512_andnot_si512(a, b)` computes `(!a) & b`, so the mask is
/// passed as the first operand.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn andnot_assign_avx512(token: archmage::X64V4xToken, dst: &mut [u8], mask: &[u8]) {
    assert_eq!(
        dst.len(),
        mask.len(),
        "andnot_assign_avx512: length mismatch"
    );
    let (d_tiles, d_rest) = dst.as_chunks_mut::<512>();
    let (m_tiles, m_rest) = mask.as_chunks::<512>();
    for (dt, mt) in d_tiles.iter_mut().zip(m_tiles) {
        let (dl, _) = dt.as_chunks_mut::<64>();
        let (ml, _) = mt.as_chunks::<64>();
        for (d, m) in dl.iter_mut().zip(ml) {
            let r = _mm512_andnot_si512(_mm512_loadu_si512(m), _mm512_loadu_si512(&*d));
            _mm512_storeu_si512(d, r);
        }
    }
    let (d_lanes, d_rest) = d_rest.as_chunks_mut::<64>();
    let (m_lanes, m_rest) = m_rest.as_chunks::<64>();
    for (d, m) in d_lanes.iter_mut().zip(m_lanes) {
        let r = _mm512_andnot_si512(_mm512_loadu_si512(m), _mm512_loadu_si512(&*d));
        _mm512_storeu_si512(d, r);
    }
    if !d_rest.is_empty() {
        super::avx2::andnot_assign_avx2(token.v3(), d_rest, m_rest);
    }
}

/// Parity (`0` or `1`) of the GF(2) inner product over equal byte slices
/// using 64-byte AVX-512 lanes and four independent XOR accumulators,
/// descending to [`super::avx2::parity_avx2`] for remainders below 64 bytes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn parity_avx512(token: archmage::X64V4xToken, a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "parity_avx512: length mismatch");
    let (a_tiles, a_rest) = a.as_chunks::<512>();
    let (b_tiles, b_rest) = b.as_chunks::<512>();
    let mut acc = [_mm512_setzero_si512(); 4];
    for (at, bt) in a_tiles.iter().zip(b_tiles) {
        let (al, _) = at.as_chunks::<64>();
        let (bl, _) = bt.as_chunks::<64>();
        for lane in 0..4 {
            let p0 = _mm512_and_si512(_mm512_loadu_si512(&al[lane]), _mm512_loadu_si512(&bl[lane]));
            let p1 = _mm512_and_si512(
                _mm512_loadu_si512(&al[lane + 4]),
                _mm512_loadu_si512(&bl[lane + 4]),
            );
            acc[lane] = _mm512_xor_si512(acc[lane], _mm512_xor_si512(p0, p1));
        }
    }
    let (a_lanes, a_rest) = a_rest.as_chunks::<64>();
    let (b_lanes, b_rest) = b_rest.as_chunks::<64>();
    for (al, bl) in a_lanes.iter().zip(b_lanes) {
        acc[0] = _mm512_xor_si512(
            acc[0],
            _mm512_and_si512(_mm512_loadu_si512(al), _mm512_loadu_si512(bl)),
        );
    }
    let folded512 = _mm512_xor_si512(
        _mm512_xor_si512(acc[0], acc[1]),
        _mm512_xor_si512(acc[2], acc[3]),
    );
    let folded256 = _mm256_xor_si256(
        _mm512_castsi512_si256(folded512),
        _mm512_extracti64x4_epi64::<1>(folded512),
    );
    let folded128 = _mm_xor_si128(
        _mm256_castsi256_si128(folded256),
        _mm256_extracti128_si256::<1>(folded256),
    );
    let folded64 = _mm_xor_si128(folded128, _mm_unpackhi_epi64(folded128, folded128));
    let mut parity = _mm_cvtsi128_si64(folded64).cast_unsigned().count_ones() & 1;
    if !a_rest.is_empty() {
        parity ^= super::avx2::parity_avx2(token.v3(), a_rest, b_rest);
    }
    parity
}

/// Packs one byte per element into bit-packed GF(2) (LSB-first, nonzero -> 1)
/// using `_mm512_test_epi8_mask`, descending to [`super::avx2::pack_avx2`]
/// for remainders below 64 bytes.
///
/// # Panics
/// Panics if `dst.len() < src.len().div_ceil(8)`.
#[archmage::attune(wrap, import_intrinsics)]
pub fn pack_avx512(token: archmage::X64V4xToken, dst: &mut [u8], src: &[u8]) {
    let needed = src.len().div_ceil(8);
    assert!(
        dst.len() >= needed,
        "pack_avx512: dst of {} bytes is smaller than required {needed} bytes",
        dst.len(),
    );
    let (src64, src_rest) = src.as_chunks::<64>();
    let (dst_prefix, dst_rest) = dst.split_at_mut(src64.len() * 8);
    let (dst8, _) = dst_prefix.as_chunks_mut::<8>();
    for (d, s) in dst8.iter_mut().zip(src64) {
        let v = _mm512_loadu_si512(s);
        let mask: u64 = _mm512_test_epi8_mask(v, v);
        *d = mask.to_le_bytes();
    }
    if !src_rest.is_empty() {
        super::avx2::pack_avx2(token.v3(), dst_rest, src_rest);
    }
}
