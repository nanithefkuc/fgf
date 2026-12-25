//! AVX2 byte kernels over 32-byte lanes.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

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
    xor_avx2_validated(token, dst, src);
}

/// `dst ^= src` using 32-byte AVX2 lanes for equal-length slices.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_avx2_validated(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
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

/// Carry-save adder over three 256-bit lanes: `a + b + c == 2 * hi + lo`.
#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn csa_avx2(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let u = _mm256_xor_si256(a, b);
    let hi = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    let lo = _mm256_xor_si256(u, c);
    (hi, lo)
}

/// Per-byte population count (`0..=8`) via `VPSHUFB` nibble lookups.
#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn popcnt_u8_avx2(v: __m256i, lut: __m256i, low_mask: __m256i) -> __m256i {
    let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, low_mask));
    let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), low_mask));
    _mm256_add_epi8(lo, hi)
}

/// Number of set bits in `buf`, using Harley–Seal CSA + `VPSHUFB` popcount
/// over 512-byte blocks, `VPSHUFB` accumulation over 32-byte remainders, and
/// scalar `count_ones` for the sub-lane tail.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn count_ones_avx2(_token: archmage::X64V3Token, buf: &[u8]) -> u64 {
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();

    let (blocks, rest) = buf.as_chunks::<512>();
    let mut total = zero;
    let mut ones = zero;
    let mut twos = zero;
    let mut fours = zero;
    let mut eights = zero;

    for block in blocks {
        let (lanes, _) = block.as_chunks::<32>();
        let (twos_a, o) = csa_avx2(
            ones,
            _mm256_loadu_si256(&lanes[0]),
            _mm256_loadu_si256(&lanes[1]),
        );
        let (twos_b, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[2]),
            _mm256_loadu_si256(&lanes[3]),
        );
        let (fours_a, t) = csa_avx2(twos, twos_a, twos_b);

        let (twos_a, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[4]),
            _mm256_loadu_si256(&lanes[5]),
        );
        let (twos_b, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[6]),
            _mm256_loadu_si256(&lanes[7]),
        );
        let (fours_b, t) = csa_avx2(t, twos_a, twos_b);
        let (eights_a, f) = csa_avx2(fours, fours_a, fours_b);

        let (twos_a, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[8]),
            _mm256_loadu_si256(&lanes[9]),
        );
        let (twos_b, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[10]),
            _mm256_loadu_si256(&lanes[11]),
        );
        let (fours_a, t) = csa_avx2(t, twos_a, twos_b);

        let (twos_a, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[12]),
            _mm256_loadu_si256(&lanes[13]),
        );
        let (twos_b, o) = csa_avx2(
            o,
            _mm256_loadu_si256(&lanes[14]),
            _mm256_loadu_si256(&lanes[15]),
        );
        let (fours_b, t) = csa_avx2(t, twos_a, twos_b);
        let (eights_b, f) = csa_avx2(f, fours_a, fours_b);

        let (sixteens, e) = csa_avx2(eights, eights_a, eights_b);
        ones = o;
        twos = t;
        fours = f;
        eights = e;
        let pop = _mm256_sad_epu8(popcnt_u8_avx2(sixteens, lut, low_mask), zero);
        total = _mm256_add_epi64(total, pop);
    }

    total = _mm256_slli_epi64::<4>(total);
    if !blocks.is_empty() {
        let p8 = _mm256_sad_epu8(popcnt_u8_avx2(eights, lut, low_mask), zero);
        let p4 = _mm256_sad_epu8(popcnt_u8_avx2(fours, lut, low_mask), zero);
        let p2 = _mm256_sad_epu8(popcnt_u8_avx2(twos, lut, low_mask), zero);
        let p1 = _mm256_sad_epu8(popcnt_u8_avx2(ones, lut, low_mask), zero);
        total = _mm256_add_epi64(total, _mm256_slli_epi64::<3>(p8));
        total = _mm256_add_epi64(total, _mm256_slli_epi64::<2>(p4));
        total = _mm256_add_epi64(total, _mm256_slli_epi64::<1>(p2));
        total = _mm256_add_epi64(total, p1);
    }

    // `rest.len() < 512`, so at most 15 32-byte lanes: max byte count 15 * 8 = 120 <= 255.
    let (lanes, tail) = rest.as_chunks::<32>();
    if !lanes.is_empty() {
        let mut local = zero;
        for lane in lanes {
            local = _mm256_add_epi8(
                local,
                popcnt_u8_avx2(_mm256_loadu_si256(lane), lut, low_mask),
            );
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(local, zero));
    }

    let sum128 = _mm_add_epi64(
        _mm256_castsi256_si128(total),
        _mm256_extracti128_si256::<1>(total),
    );
    let sum64 = _mm_add_epi64(sum128, _mm_unpackhi_epi64(sum128, sum128));
    let mut count = _mm_cvtsi128_si64(sum64).cast_unsigned();
    let (words, bytes) = tail.as_chunks::<8>();
    for &word in words {
        count += u64::from(u64::from_ne_bytes(word).count_ones());
    }
    for &byte in bytes {
        count += u64::from(byte.count_ones());
    }
    count
}

/// `dst = a & b` over 32-byte AVX2 lanes (256-byte tiles -> 32 -> 16 -> scalar).
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn and_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert!(
        dst.len() == a.len() && a.len() == b.len(),
        "and_into_avx2: length mismatch ({}, {}, {})",
        dst.len(),
        a.len(),
        b.len(),
    );
    let (d_tiles, d_rest) = dst.as_chunks_mut::<256>();
    let (a_tiles, a_rest) = a.as_chunks::<256>();
    let (b_tiles, b_rest) = b.as_chunks::<256>();
    for ((dt, at), bt) in d_tiles.iter_mut().zip(a_tiles).zip(b_tiles) {
        let (dl, _) = dt.as_chunks_mut::<32>();
        let (al, _) = at.as_chunks::<32>();
        let (bl, _) = bt.as_chunks::<32>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let r = _mm256_and_si256(_mm256_loadu_si256(x), _mm256_loadu_si256(y));
            _mm256_storeu_si256(d, r);
        }
    }
    let (d_lanes, d_rest) = d_rest.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a_rest.as_chunks::<32>();
    let (b_lanes, b_rest) = b_rest.as_chunks::<32>();
    for ((d, x), y) in d_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let r = _mm256_and_si256(_mm256_loadu_si256(x), _mm256_loadu_si256(y));
        _mm256_storeu_si256(d, r);
    }
    let (d16, d_tail) = d_rest.as_chunks_mut::<16>();
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for ((d, x), y) in d16.iter_mut().zip(a16).zip(b16) {
        let r = _mm_and_si128(_mm_loadu_si128(x), _mm_loadu_si128(y));
        _mm_storeu_si128(d, r);
    }
    let (dw, d_bytes) = d_tail.as_chunks_mut::<8>();
    let (aw, a_bytes) = a_tail.as_chunks::<8>();
    let (bw, b_bytes) = b_tail.as_chunks::<8>();
    for ((d, &x), &y) in dw.iter_mut().zip(aw).zip(bw) {
        *d = (u64::from_ne_bytes(x) & u64::from_ne_bytes(y)).to_ne_bytes();
    }
    for ((d, &x), &y) in d_bytes.iter_mut().zip(a_bytes).zip(b_bytes) {
        *d = x & y;
    }
}

/// `dst &= src` over 32-byte AVX2 lanes (256-byte tiles -> 32 -> 16 -> scalar).
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn and_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "and_assign_avx2: length mismatch");
    let (d_tiles, d_rest) = dst.as_chunks_mut::<256>();
    let (s_tiles, s_rest) = src.as_chunks::<256>();
    for (dt, st) in d_tiles.iter_mut().zip(s_tiles) {
        let (dl, _) = dt.as_chunks_mut::<32>();
        let (sl, _) = st.as_chunks::<32>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let r = _mm256_and_si256(_mm256_loadu_si256(&*d), _mm256_loadu_si256(s));
            _mm256_storeu_si256(d, r);
        }
    }
    let (d_lanes, d_rest) = d_rest.as_chunks_mut::<32>();
    let (s_lanes, s_rest) = s_rest.as_chunks::<32>();
    for (d, s) in d_lanes.iter_mut().zip(s_lanes) {
        let r = _mm256_and_si256(_mm256_loadu_si256(&*d), _mm256_loadu_si256(s));
        _mm256_storeu_si256(d, r);
    }
    let (d16, d_tail) = d_rest.as_chunks_mut::<16>();
    let (s16, s_tail) = s_rest.as_chunks::<16>();
    for (d, s) in d16.iter_mut().zip(s16) {
        let r = _mm_and_si128(_mm_loadu_si128(&*d), _mm_loadu_si128(s));
        _mm_storeu_si128(d, r);
    }
    let (dw, d_bytes) = d_tail.as_chunks_mut::<8>();
    let (sw, s_bytes) = s_tail.as_chunks::<8>();
    for (d, &s) in dw.iter_mut().zip(sw) {
        *d = (u64::from_ne_bytes(*d) & u64::from_ne_bytes(s)).to_ne_bytes();
    }
    for (d, &s) in d_bytes.iter_mut().zip(s_bytes) {
        *d &= s;
    }
}

/// `dst &= !mask` over 32-byte AVX2 lanes (256-byte tiles -> 32 -> 16 -> scalar).
///
/// Intel's `_mm256_andnot_si256(a, b)` computes `(!a) & b`, so the mask is
/// passed as the first operand.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn andnot_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], mask: &[u8]) {
    assert_eq!(dst.len(), mask.len(), "andnot_assign_avx2: length mismatch");
    let (d_tiles, d_rest) = dst.as_chunks_mut::<256>();
    let (m_tiles, m_rest) = mask.as_chunks::<256>();
    for (dt, mt) in d_tiles.iter_mut().zip(m_tiles) {
        let (dl, _) = dt.as_chunks_mut::<32>();
        let (ml, _) = mt.as_chunks::<32>();
        for (d, m) in dl.iter_mut().zip(ml) {
            let r = _mm256_andnot_si256(_mm256_loadu_si256(m), _mm256_loadu_si256(&*d));
            _mm256_storeu_si256(d, r);
        }
    }
    let (d_lanes, d_rest) = d_rest.as_chunks_mut::<32>();
    let (m_lanes, m_rest) = m_rest.as_chunks::<32>();
    for (d, m) in d_lanes.iter_mut().zip(m_lanes) {
        let r = _mm256_andnot_si256(_mm256_loadu_si256(m), _mm256_loadu_si256(&*d));
        _mm256_storeu_si256(d, r);
    }
    let (d16, d_tail) = d_rest.as_chunks_mut::<16>();
    let (m16, m_tail) = m_rest.as_chunks::<16>();
    for (d, m) in d16.iter_mut().zip(m16) {
        let r = _mm_andnot_si128(_mm_loadu_si128(m), _mm_loadu_si128(&*d));
        _mm_storeu_si128(d, r);
    }
    let (dw, d_bytes) = d_tail.as_chunks_mut::<8>();
    let (mw, m_bytes) = m_tail.as_chunks::<8>();
    for (d, &m) in dw.iter_mut().zip(mw) {
        *d = (u64::from_ne_bytes(*d) & !u64::from_ne_bytes(m)).to_ne_bytes();
    }
    for (d, &m) in d_bytes.iter_mut().zip(m_bytes) {
        *d &= !m;
    }
}

/// Parity (`0` or `1`) of the GF(2) inner product over equal byte slices
/// using 32-byte AVX2 lanes and four independent XOR accumulators.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn parity_avx2(_token: archmage::X64V3Token, a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "parity_avx2: length mismatch");
    let (a_tiles, a_rest) = a.as_chunks::<256>();
    let (b_tiles, b_rest) = b.as_chunks::<256>();
    let mut acc = [_mm256_setzero_si256(); 4];
    for (at, bt) in a_tiles.iter().zip(b_tiles) {
        let (al, _) = at.as_chunks::<32>();
        let (bl, _) = bt.as_chunks::<32>();
        for lane in 0..4 {
            let p0 = _mm256_and_si256(_mm256_loadu_si256(&al[lane]), _mm256_loadu_si256(&bl[lane]));
            let p1 = _mm256_and_si256(
                _mm256_loadu_si256(&al[lane + 4]),
                _mm256_loadu_si256(&bl[lane + 4]),
            );
            acc[lane] = _mm256_xor_si256(acc[lane], _mm256_xor_si256(p0, p1));
        }
    }
    let (a_lanes, a_rest) = a_rest.as_chunks::<32>();
    let (b_lanes, b_rest) = b_rest.as_chunks::<32>();
    for (al, bl) in a_lanes.iter().zip(b_lanes) {
        acc[0] = _mm256_xor_si256(
            acc[0],
            _mm256_and_si256(_mm256_loadu_si256(al), _mm256_loadu_si256(bl)),
        );
    }
    let folded256 = _mm256_xor_si256(
        _mm256_xor_si256(acc[0], acc[1]),
        _mm256_xor_si256(acc[2], acc[3]),
    );
    let mut folded128 = _mm_xor_si128(
        _mm256_castsi256_si128(folded256),
        _mm256_extracti128_si256::<1>(folded256),
    );
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for (al, bl) in a16.iter().zip(b16) {
        folded128 = _mm_xor_si128(
            folded128,
            _mm_and_si128(_mm_loadu_si128(al), _mm_loadu_si128(bl)),
        );
    }
    let folded64 = _mm_xor_si128(folded128, _mm_unpackhi_epi64(folded128, folded128));
    let mut word = _mm_cvtsi128_si64(folded64).cast_unsigned();
    let (aw, a_bytes) = a_tail.as_chunks::<8>();
    let (bw, b_bytes) = b_tail.as_chunks::<8>();
    for (&x, &y) in aw.iter().zip(bw) {
        word ^= u64::from_ne_bytes(x) & u64::from_ne_bytes(y);
    }
    for (shift, (&x, &y)) in a_bytes.iter().zip(b_bytes).enumerate() {
        word ^= u64::from(x & y) << (8 * shift);
    }
    word.count_ones() & 1
}

/// Packs one byte per element into bit-packed GF(2) (LSB-first, nonzero -> 1)
/// using `_mm256_cmpeq_epi8` + inverted `_mm256_movemask_epi8`.
///
/// Writes `src.len().div_ceil(8)` bytes with zero padding in the final byte;
/// trailing bytes of `dst` past that prefix are untouched.
///
/// # Panics
/// Panics if `dst.len() < src.len().div_ceil(8)`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn pack_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    let needed = src.len().div_ceil(8);
    assert!(
        dst.len() >= needed,
        "pack_avx2: dst of {} bytes is smaller than required {needed} bytes",
        dst.len(),
    );
    let zero = _mm256_setzero_si256();
    let zero128 = _mm256_castsi256_si128(zero);

    let (src32, src_rest) = src.as_chunks::<32>();
    let (dst_prefix, dst_rest) = dst.split_at_mut(src32.len() * 4);
    let (dst4, _) = dst_prefix.as_chunks_mut::<4>();
    for (d, s) in dst4.iter_mut().zip(src32) {
        let v = _mm256_loadu_si256(s);
        let eq_zero = _mm256_cmpeq_epi8(v, zero);
        let mask = !_mm256_movemask_epi8(eq_zero).cast_unsigned();
        *d = mask.to_le_bytes();
    }

    let (src16, src_rest) = src_rest.as_chunks::<16>();
    let (dst_prefix, dst_rest) = dst_rest.split_at_mut(src16.len() * 2);
    let (dst2, _) = dst_prefix.as_chunks_mut::<2>();
    for (d, s) in dst2.iter_mut().zip(src16) {
        let v = _mm_loadu_si128(s);
        let eq_zero = _mm_cmpeq_epi8(v, zero128);
        #[allow(clippy::cast_possible_truncation)]
        let mask = (!(_mm_movemask_epi8(eq_zero).cast_unsigned())) as u16;
        *d = mask.to_le_bytes();
    }

    let (src8, src_tail) = src_rest.as_chunks::<8>();
    let (dst_full, dst_tail) = dst_rest.split_at_mut(src8.len());
    for (d, chunk) in dst_full.iter_mut().zip(src8) {
        let mut byte = 0u8;
        for (j, &value) in chunk.iter().enumerate() {
            byte |= u8::from(value != 0) << j;
        }
        *d = byte;
    }
    if !src_tail.is_empty() {
        let mut byte = 0u8;
        for (j, &value) in src_tail.iter().enumerate() {
            byte |= u8::from(value != 0) << j;
        }
        dst_tail[0] = byte;
    }
}
