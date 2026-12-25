//! Bit-packed GF(2) kernels over `&[u8]` buffers.
//!
//! Layout: element `i` is bit `i % 8` (LSB-first) of byte `i / 8`; words are
//! the little-endian `u64` assembly of those bytes, so element `i` is bit
//! `i % 64` of word `i / 64`. Bits past the logical length are padding and
//! are zero on every output.
//!
//! # Backend policy
//!
//! XOR of whole buffers is byte-local and layout-identical to the
//! field-independent dispatched byte XOR, so `xor` here reuses that
//! dispatched kernel — no second arithmetic core for one shape. On `x86_64`
//! with `simd`, whole-buffer `and_into`, `and_assign`, `andnot_assign`,
//! `weight`, `parity`, and `pack` dispatch to safe AVX2 (`V3` /
//! `V3GfniCrypto`) and AVX-512 (`V4x`, under `simd512`) kernels in
//! [`super::x86::bytes`]; other tiers and short remainders execute the
//! portable loops below. The dispatch seam is this module: backend-specific
//! arms attach beside the portable bodies, never in [`crate::ops::bits`].
//!
//! Preconditions (length pairing, `from <= to <= bits`, buffer coverage) are
//! checked by [`crate::ops::bits`]; only `debug_assert`s remain here.

/// `dst ^= src` over whole buffers.
///
/// Reuses the field-independent dispatched byte XOR — bit-packed GF(2)
/// addition over equal-length buffers is byte XOR regardless of packing.
pub(crate) fn xor(dst: &mut [u8], src: &[u8]) {
    super::xor(dst, src);
}

/// `dst = a & b`, elementwise GF(2) multiplication.
pub(crate) fn and_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
    debug_assert!(dst.len() == a.len() && a.len() == b.len());

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if dst.len() >= 16 {
        match super::x86_proof() {
            #[cfg(feature = "simd512")]
            super::X86Proof::V4x(token) => {
                super::x86::bytes::and_into_avx512(token, dst, a, b);
                return;
            }
            super::X86Proof::V3GfniCrypto(token) => {
                super::x86::bytes::and_into_avx2(token.v3(), dst, a, b);
                return;
            }
            super::X86Proof::V3(token) => {
                super::x86::bytes::and_into_avx2(token, dst, a, b);
                return;
            }
            super::X86Proof::V2(_) | super::X86Proof::Scalar => {}
        }
    }

    let mut dst_chunks = dst.chunks_exact_mut(8);
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for ((d, x), y) in dst_chunks
        .by_ref()
        .zip(a_chunks.by_ref())
        .zip(b_chunks.by_ref())
    {
        let mixed =
            u64::from_ne_bytes(x.try_into().unwrap()) & u64::from_ne_bytes(y.try_into().unwrap());
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for ((d, &x), &y) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(a_chunks.remainder())
        .zip(b_chunks.remainder())
    {
        *d = x & y;
    }
}

/// `dst &= src`, in-place elementwise multiplication.
pub(crate) fn and_assign(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if dst.len() >= 16 {
        match super::x86_proof() {
            #[cfg(feature = "simd512")]
            super::X86Proof::V4x(token) => {
                super::x86::bytes::and_assign_avx512(token, dst, src);
                return;
            }
            super::X86Proof::V3GfniCrypto(token) => {
                super::x86::bytes::and_assign_avx2(token.v3(), dst, src);
                return;
            }
            super::X86Proof::V3(token) => {
                super::x86::bytes::and_assign_avx2(token, dst, src);
                return;
            }
            super::X86Proof::V2(_) | super::X86Proof::Scalar => {}
        }
    }

    let mut dst_chunks = dst.chunks_exact_mut(8);
    let mut src_chunks = src.chunks_exact(8);
    for (d, s) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
        let mixed =
            u64::from_ne_bytes(d.try_into().unwrap()) & u64::from_ne_bytes(s.try_into().unwrap());
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for (d, &s) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder())
    {
        *d &= s;
    }
}

/// `dst &= !mask`: clears every bit of `dst` where `mask` has a 1.
pub(crate) fn andnot_assign(dst: &mut [u8], mask: &[u8]) {
    debug_assert_eq!(dst.len(), mask.len());

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if dst.len() >= 16 {
        match super::x86_proof() {
            #[cfg(feature = "simd512")]
            super::X86Proof::V4x(token) => {
                super::x86::bytes::andnot_assign_avx512(token, dst, mask);
                return;
            }
            super::X86Proof::V3GfniCrypto(token) => {
                super::x86::bytes::andnot_assign_avx2(token.v3(), dst, mask);
                return;
            }
            super::X86Proof::V3(token) => {
                super::x86::bytes::andnot_assign_avx2(token, dst, mask);
                return;
            }
            super::X86Proof::V2(_) | super::X86Proof::Scalar => {}
        }
    }

    let mut dst_chunks = dst.chunks_exact_mut(8);
    let mut mask_chunks = mask.chunks_exact(8);
    for (d, m) in dst_chunks.by_ref().zip(mask_chunks.by_ref()) {
        let mixed =
            u64::from_ne_bytes(d.try_into().unwrap()) & !u64::from_ne_bytes(m.try_into().unwrap());
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for (d, &m) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(mask_chunks.remainder())
    {
        *d &= !m;
    }
}

/// The byte window of a bit range `[from, to)`: derived once, applied to
/// many buffer pairs by [`xor_window`]. `end == 0` marks the empty range.
///
/// The window is byte-granular — `start` holds the low-masked `lead` bits,
/// `end - 1` the `trail` bits, and everything between is fully live — so
/// it never runs past a buffer that covers the range, and sub-word ranges
/// (the panel-elimination shape) are one or two masked byte ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    /// First byte of the window.
    pub(crate) start: usize,
    /// One past the last byte of the window; `0` for an empty range.
    pub(crate) end: usize,
    /// Live-bit mask of byte `start`.
    pub(crate) lead: u8,
    /// Live-bit mask of byte `end - 1` (folded into `lead` when the
    /// window is one byte wide).
    pub(crate) trail: u8,
}

/// Derives the [`Window`] of bits `[from, to)`. An empty or inverted range
/// yields the empty window.
pub(crate) fn window(from: usize, to: usize) -> Window {
    if from >= to {
        return Window {
            start: 0,
            end: 0,
            lead: 0,
            trail: 0,
        };
    }
    let start = from / 8;
    let last = (to - 1) / 8;
    let span = to - last * 8; // 1..=8 live bits in the last byte.
    let trail = if span == 8 { 0xFF } else { (1u8 << span) - 1 };
    let mut lead = 0xFFu8 << (from - start * 8);
    if start == last {
        lead &= trail;
    }
    Window {
        start,
        end: last + 1,
        lead,
        trail,
    }
}

/// `dst ^= src` over a derived [`Window`]: the two masked end bytes as
/// scalars, the fully-live interior through the dispatched whole-buffer
/// byte XOR (whose short-buffer path inlines). Both buffers must cover
/// the window — the checked surface guarantees it.
pub(crate) fn xor_window(dst: &mut [u8], src: &[u8], w: &Window) {
    if w.start >= w.end {
        return;
    }
    debug_assert!(w.end <= dst.len() && w.end <= src.len());
    dst[w.start] ^= src[w.start] & w.lead;
    let last = w.end - 1;
    if last > w.start {
        dst[last] ^= src[last] & w.trail;
        let mid = w.start + 1..last;
        if !mid.is_empty() {
            super::xor(&mut dst[mid.clone()], &src[mid]);
        }
    }
}

/// Zeros bits `[from, to)` of `dst`.
///
/// Interior words are fully live and become one bulk fill; only the two
/// end words are masked scalars.
pub(crate) fn clear_range(dst: &mut [u8], from: usize, to: usize) {
    if from >= to {
        return;
    }
    let (first, last) = (from / 64, (to - 1) / 64);
    if first == last {
        read_modify_word(
            dst,
            first,
            mask_between(from - first * 64, to - first * 64),
            false,
        );
        return;
    }
    read_modify_word(dst, first, u64::MAX << (from - first * 64), false);
    dst[(first + 1) * 8..last * 8].fill(0);
    read_modify_word(dst, last, low_mask(to - last * 64), false);
}

/// Sets bits `[from, to)` of `dst` to one.
///
/// Interior words are fully live and become one bulk fill; only the two
/// end words are masked scalars.
pub(crate) fn set_range(dst: &mut [u8], from: usize, to: usize) {
    if from >= to {
        return;
    }
    let (first, last) = (from / 64, (to - 1) / 64);
    if first == last {
        read_modify_word(
            dst,
            first,
            mask_between(from - first * 64, to - first * 64),
            true,
        );
        return;
    }
    read_modify_word(dst, first, u64::MAX << (from - first * 64), true);
    dst[(first + 1) * 8..last * 8].fill(u8::MAX);
    read_modify_word(dst, last, low_mask(to - last * 64), true);
}

/// Copies `len` bits from `src[src_from ..]` into `dst[dst_from ..]`,
/// LSB-first: exactly the copied bits change in `dst`.
///
/// When both offsets share their bit phase the span copies whole bytes;
/// otherwise the byte-aligned interior moves `u64` words through a funnel
/// shift and the edges fall back to byte windows. Reads never pass the
/// bytes the copied source span occupies — bytes at or past `live` read as
/// zero — so source bits outside the copied span, however dirty, never
/// reach `dst`. The caller checks both offsets and `len`; `dst` and `src`
/// must not alias.
#[allow(clippy::cast_possible_truncation)] // the shifted byte window fits one byte
pub(crate) fn copy_range(dst: &mut [u8], dst_from: usize, src: &[u8], src_from: usize, len: usize) {
    if len == 0 {
        return;
    }
    // Byte-rounded against the slice lengths: `8 * len` overflows `usize`
    // on 32-bit targets for a half-gigabyte slice, even for a valid
    // one-bit copy.
    debug_assert!((dst_from + len).div_ceil(8) <= dst.len());
    debug_assert!((src_from + len).div_ceil(8) <= src.len());
    // The copied source span ends at or before this byte; reads stop there.
    let live = (src_from + len).div_ceil(8);
    // Phase difference of the two offsets: constant across the span.
    let shift = src_from.wrapping_sub(dst_from) % 8;
    let delta = src_from.wrapping_sub(dst_from);
    let mut dst_pos = dst_from;
    let mut src_pos = src_from;
    let mut rest = len;

    // Leading partial destination byte, when the range starts mid-byte.
    if !dst_pos.is_multiple_of(8) {
        let take = (8 - dst_pos % 8).min(rest);
        merge_window(dst, dst_pos, src, src_pos, take, live);
        dst_pos += take;
        src_pos += take;
        rest -= take;
    }

    if shift == 0 {
        // Whole destination bytes copy from whole source bytes.
        let bytes = rest / 8;
        let (d, s) = (dst_pos / 8, src_pos / 8);
        dst[d..d + bytes].copy_from_slice(&src[s..s + bytes]);
        dst_pos += bytes * 8;
        src_pos += bytes * 8;
        rest -= bytes * 8;
        if rest > 0 {
            merge_window(dst, dst_pos, src, src_pos, rest, live);
        }
        return;
    }

    // Byte-aligned interior: full destination words through a funnel shift
    // of the two source words around the span. `dst_pos` is byte-aligned
    // here, so the shift is the loop-invariant phase difference.
    while rest >= 64 {
        // One output word needs the eight source bytes at `at` and the low
        // `shift` bits of the carry byte after them: the higher carry
        // bytes shift past the word, and every read byte holds copied-span
        // bits, so no byte at or past `live` is touched.
        let at = dst_pos.wrapping_add(delta) / 8;
        let lo = u64::from_le_bytes(src[at..at + 8].try_into().unwrap());
        let carry = u64::from(src[at + 8]);
        let word = (lo >> shift) | (carry << (64 - shift));
        dst[dst_pos / 8..dst_pos / 8 + 8].copy_from_slice(&word.to_le_bytes());
        dst_pos += 64;
        rest -= 64;
    }
    // Remaining whole destination bytes, one byte window at a time.
    while rest >= 8 {
        let at = dst_pos.wrapping_add(delta);
        dst[dst_pos / 8] = (half_word_at(src, at / 8, live) >> (at % 8)) as u8;
        dst_pos += 8;
        rest -= 8;
    }
    if rest > 0 {
        merge_window(dst, dst_pos, src, dst_pos.wrapping_add(delta), rest, live);
    }
}

/// The little-endian half word at byte `at`, with bytes at or past `live`
/// reading as zero.
#[inline]
fn half_word_at(buf: &[u8], at: usize, live: usize) -> u16 {
    let mut word = 0u16;
    for (shift, &byte) in buf[at..(at + 2).min(live)].iter().enumerate() {
        word |= u16::from(byte) << (8 * shift);
    }
    word
}

/// Merges `take` source bits into the destination byte holding `dst_at`,
/// leaving the byte's other bits untouched. `take <= 8` and the window
/// ends within that byte; `at < live <= buf.len()` at both offsets.
#[inline]
#[allow(clippy::cast_possible_truncation)] // the masked windows fit one byte
fn merge_window(
    dst: &mut [u8],
    dst_at: usize,
    src: &[u8],
    src_at: usize,
    take: usize,
    live: usize,
) {
    debug_assert!(take > 0 && dst_at % 8 + take <= 8);
    let take_mask = low_mask(take) as u8;
    let value = (half_word_at(src, src_at / 8, live) >> (src_at % 8)) as u8 & take_mask;
    let mask = take_mask << (dst_at % 8);
    let byte = &mut dst[dst_at / 8];
    *byte = (*byte & !mask) | (value << (dst_at % 8));
}

/// Hamming weight of the live bits `[0, bits)`.
///
/// On `V4x` the whole words are counted by the 64-byte `VPOPCNTQ` kernel.
/// The portable fold runs eight independent popcount accumulators: a single
/// `total += word.count_ones()` chain pins the loop to `popcnt` latency,
/// while split accumulators keep independent dependency chains. It walks the
/// whole words in fixed 64-byte blocks, one word per accumulator, so the loop
/// body carries no per-word end-of-slice check.
/// Either way the partial last word is masked to its live bits.
///
/// The caller keeps `bits` within `u32::MAX`, so the count fits the return
/// type.
pub(crate) fn weight(buf: &[u8], bits: usize) -> u32 {
    let words = bits / 64;
    let mut total = whole_word_weight(&buf[..words * 8]);
    let rem = bits % 64;
    if rem != 0 {
        total += partial_word(buf, words, low_mask(rem)).count_ones();
    }
    total
}

/// Set bits in `words`, a whole number of 8-byte words.
fn whole_word_weight(words: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match super::x86_proof() {
        // At most `u32::MAX` live bits reach this kernel, so the count fits.
        #[cfg(feature = "simd512")]
        #[allow(clippy::cast_possible_truncation)]
        super::X86Proof::V4x(token) => {
            return super::x86::bytes::count_ones_avx512(token, words) as u32;
        }
        #[allow(clippy::cast_possible_truncation)]
        super::X86Proof::V3GfniCrypto(token) if words.len() >= 32 => {
            return super::x86::bytes::count_ones_avx2(token.v3(), words) as u32;
        }
        #[allow(clippy::cast_possible_truncation)]
        super::X86Proof::V3(token) if words.len() >= 32 => {
            return super::x86::bytes::count_ones_avx2(token, words) as u32;
        }
        _ => {}
    }
    let (blocks, tail) = words.as_chunks::<64>();
    let mut acc = [0u32; 8];
    for block in blocks {
        let (block_words, _) = block.as_chunks::<8>();
        for (lane, &word) in acc.iter_mut().zip(block_words) {
            *lane += u64::from_ne_bytes(word).count_ones();
        }
    }
    let mut total = acc.iter().sum::<u32>();
    let (tail_words, _) = tail.as_chunks::<8>();
    for &word in tail_words {
        total += u64::from_ne_bytes(word).count_ones();
    }
    total
}

/// XORs word `i` of `a & b` into `lanes[i % 8]` for each listed word `i` of
/// two equal fixed-size chunks, written out word by word.
macro_rules! fold_words {
    ($lanes:ident, $a:expr, $b:expr; $($word:literal)*) => {{
        let (a, _) = $a.as_chunks::<8>();
        let (b, _) = $b.as_chunks::<8>();
        $($lanes[$word % 8] ^= u64::from_ne_bytes(a[$word]) & u64::from_ne_bytes(b[$word]);)*
    }};
}

/// Parity of the GF(2) inner product over the live bits: 0 or 1.
///
/// Whole words are walked in fixed 512-byte blocks into eight independent XOR
/// accumulators, folded once at the end. Block bodies are written out word by
/// word so the loop shape stays fixed across LTO and codegen-unit settings,
/// and whole-word tails shorter than one block are handled without a second
/// loop by [`remainder_and_fold`].
pub(crate) fn parity(a: &[u8], b: &[u8], bits: usize) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let whole = bits / 64 * 8;
    let rem = bits % 64;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if whole >= 32 {
        let vec_parity =
            match super::x86_proof() {
                #[cfg(feature = "simd512")]
                super::X86Proof::V4x(token) if whole >= 64 => Some(
                    super::x86::bytes::parity_avx512(token, &a[..whole], &b[..whole]),
                ),
                #[cfg(feature = "simd512")]
                super::X86Proof::V4x(token) => Some(super::x86::bytes::parity_avx2(
                    token.v3(),
                    &a[..whole],
                    &b[..whole],
                )),
                super::X86Proof::V3GfniCrypto(token) => Some(super::x86::bytes::parity_avx2(
                    token.v3(),
                    &a[..whole],
                    &b[..whole],
                )),
                super::X86Proof::V3(token) => Some(super::x86::bytes::parity_avx2(
                    token,
                    &a[..whole],
                    &b[..whole],
                )),
                super::X86Proof::V2(_) | super::X86Proof::Scalar => None,
            };
        if let Some(mut p) = vec_parity {
            if rem != 0 {
                let live = low_mask(rem);
                p ^= (partial_word(a, bits / 64, live) & partial_word(b, bits / 64, live))
                    .count_ones()
                    & 1;
            }
            return p;
        }
    }
    let (blocks_a, rest_a) = a[..whole].as_chunks::<512>();
    let (blocks_b, rest_b) = b[..whole].as_chunks::<512>();
    let mut acc = if blocks_a.is_empty() {
        0
    } else {
        let mut lanes = [0u64; 8];
        for (block_a, block_b) in blocks_a.iter().zip(blocks_b) {
            fold_words!(lanes, block_a, block_b;
                0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
                32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59
                60 61 62 63
            );
        }
        lanes.iter().fold(0, |acc, lane| acc ^ lane)
    };
    if !rest_a.is_empty() {
        acc ^= remainder_and_fold(rest_a, rest_b);
    }
    if rem != 0 {
        let live = low_mask(rem);
        acc ^= partial_word(a, bits / 64, live) & partial_word(b, bits / 64, live);
    }
    acc.count_ones() & 1
}

/// XOR fold of the word ANDs of a whole-word remainder shorter than one
/// 512-byte block.
///
/// Decomposes any whole-word remainder (`0..512` bytes, multiple of 8) into at
/// most one fixed-size step each of 256, 128, 64, 32, 16, and 8 bytes, using
/// its own accumulator array so the main block loop's registers stay separate.
#[inline]
fn remainder_and_fold(mut rest_a: &[u8], mut rest_b: &[u8]) -> u64 {
    let mut lanes = [0u64; 8];
    macro_rules! step {
        ($bytes:literal; $($word:literal)*) => {
            if let (Some((a, more_a)), Some((b, more_b))) = (
                rest_a.split_first_chunk::<$bytes>(),
                rest_b.split_first_chunk::<$bytes>(),
            ) {
                fold_words!(lanes, a, b; $($word)*);
                (rest_a, rest_b) = (more_a, more_b);
            }
        };
    }
    step!(256;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    step!(128; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    step!(64; 0 1 2 3 4 5 6 7);
    step!(32; 0 1 2 3);
    step!(16; 0 1);
    step!(8; 0);
    debug_assert!(rest_a.is_empty() && rest_b.is_empty());
    lanes.iter().fold(0, |acc, lane| acc ^ lane)
}

pub(crate) fn xor_gather(dst: &mut [u8], srcs: &[&[u8]], mut selector: u64) {
    debug_assert!(srcs.len() >= 64 || selector >> srcs.len() == 0);
    while selector != 0 {
        let index = selector.trailing_zeros() as usize;
        xor(dst, srcs[index]);
        selector &= selector - 1;
    }
}

/// Packs one byte per element into bit-packed GF(2): element `i` is one
/// when `src[i]` is nonzero, stored LSB-first in bit `i % 8` of byte
/// `i / 8`.
///
/// Writes every byte of `dst` up to `src.len().div_ceil(8)`; the padding
/// bits of the final written byte are zero. Whole eight-byte groups walk
/// fixed-size chunks so no output write carries a bounds check.
pub(crate) fn pack(dst: &mut [u8], src: &[u8]) {
    debug_assert!(dst.len() >= src.len().div_ceil(8));

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if src.len() >= 16 {
        match super::x86_proof() {
            #[cfg(feature = "simd512")]
            super::X86Proof::V4x(token) => {
                super::x86::bytes::pack_avx512(token, dst, src);
                return;
            }
            super::X86Proof::V3GfniCrypto(token) => {
                super::x86::bytes::pack_avx2(token.v3(), dst, src);
                return;
            }
            super::X86Proof::V3(token) => {
                super::x86::bytes::pack_avx2(token, dst, src);
                return;
            }
            super::X86Proof::V2(_) | super::X86Proof::Scalar => {}
        }
    }

    let (chunks, tail) = src.as_chunks::<8>();
    let (dst_full, dst_rest) = dst.split_at_mut(chunks.len());
    for (d, chunk) in dst_full.iter_mut().zip(chunks) {
        let mut byte = 0u8;
        for (j, &value) in chunk.iter().enumerate() {
            byte |= u8::from(value != 0) << j;
        }
        *d = byte;
    }
    if !tail.is_empty() {
        let mut byte = 0u8;
        for (j, &value) in tail.iter().enumerate() {
            byte |= u8::from(value != 0) << j;
        }
        dst_rest[0] = byte;
    }
}

/// Unpacks bit-packed GF(2) into one byte per element: byte `i` of `dst`
/// is exactly `0` or `1`, read from bit `i % 8` of byte `i / 8` of `src`.
///
/// Reads only the bytes that hold live bits; bits at or past `dst.len()`
/// never reach the output. Whole eight-byte groups walk fixed-size chunks
/// so no output write carries a bounds check.
pub(crate) fn unpack(dst: &mut [u8], src: &[u8]) {
    debug_assert!(src.len() >= dst.len().div_ceil(8));

    let full = dst.len() / 8;
    let (src_full, src_rest) = src.split_at(full);
    let (dst_full, dst_rest) = dst.split_at_mut(full * 8);
    let (dst_chunks, _) = dst_full.as_chunks_mut::<8>();
    for (chunk, &byte) in dst_chunks.iter_mut().zip(src_full) {
        for (j, d) in chunk.iter_mut().enumerate() {
            *d = (byte >> j) & 1;
        }
    }
    if !dst_rest.is_empty() {
        let byte = src_rest[0];
        for (j, d) in dst_rest.iter_mut().enumerate() {
            *d = (byte >> j) & 1;
        }
    }
}

/// Clears (`set == false`) or sets (`set == true`) the live bits of word `w`
/// of `dst`; a word running past the end of the buffer falls back to masked
/// bytes.
#[inline]
fn read_modify_word(dst: &mut [u8], w: usize, live: u64, set: bool) {
    let offset = 8 * w;
    if offset + 8 <= dst.len() {
        let mut d = u64::from_le_bytes(dst[offset..offset + 8].try_into().unwrap());
        d = if set { d | live } else { d & !live };
        dst[offset..offset + 8].copy_from_slice(&d.to_le_bytes());
    } else {
        #[allow(clippy::cast_possible_truncation)] // extracting the low byte
        for b in 0..dst.len() - offset {
            let byte_live = (live >> (8 * b)) as u8;
            if set {
                dst[offset + b] |= byte_live;
            } else {
                dst[offset + b] &= !byte_live;
            }
        }
    }
}

/// The little-endian word at byte offset `8 * start`, assembled from however
/// many bytes remain (fewer than eight near the end of the buffer) and
/// masked to `live`.
fn partial_word(buf: &[u8], start: usize, live: u64) -> u64 {
    let mut word = 0u64;
    for (shift, &byte) in buf[8 * start..].iter().take(8).enumerate() {
        word |= u64::from(byte) << (8 * shift);
    }
    word & live
}

/// The low `n` bits set, `0 <= n <= 64`.
#[inline]
fn low_mask(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

/// Bits `[lo, hi)` set within a single word, `0 <= lo < hi <= 64`.
#[inline]
fn mask_between(lo: usize, hi: usize) -> u64 {
    (u64::MAX << lo) & low_mask(hi)
}
