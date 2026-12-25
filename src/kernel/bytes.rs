//! Field-independent byte XOR operations and backend dispatch.

use super::*;

/// `dst ^= sum(srcs[i])` — a blocked XOR gather over byte offsets into one
/// backing region.
///
/// The field-independent shape of back-substitution: every coefficient is
/// one, so a many-source fold is pure XOR, and the sources are rows of one
/// buffer addressed by their start offsets. Addressing sources by offset
/// rather than slice lets a caller walk an index table without staging fat
/// pointers per source.
///
/// This is the XOR primitive behind the dispatched offset-addressed gather;
/// only fields whose addition is XOR dispatch to it.
///
/// # Panics
/// Panics if any offset plus `dst.len()` falls outside `region`. Every
/// offset is checked, with overflow-safe arithmetic, before any destination
/// byte is written.
#[cfg(test)]
pub(crate) fn xor_gather(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
    // Validate all offsets before any dispatch or write.
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("xor_gather: offset + length overflows");
        assert!(
            end <= region.len(),
            "xor_gather: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    xor_gather_validated(region, dst, offsets);
}

/// Accumulate an offset-addressed remainder using `u64` chunks followed by
/// `4 -> 2 -> 1` word-wide register folds without per-source calls.
#[inline]
pub(super) fn xor_gather_offsets_scalar(
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
    mut base: usize,
) {
    let (words, mut tail) = dst.as_chunks_mut::<8>();
    for word in words {
        let mut accum = u64::from_le_bytes(*word);
        for &start in offsets {
            let off = start as usize + base;
            accum ^= u64::from_le_bytes(*region[off..].first_chunk::<8>().expect("validated"));
        }
        *word = accum.to_le_bytes();
        base += 8;
    }
    if tail.len() >= 4 {
        let (word, rest) = tail.split_at_mut(4);
        let word: &mut [u8; 4] = word.try_into().expect("4-byte chunk");
        let mut accum = u32::from_le_bytes(*word);
        for &start in offsets {
            let off = start as usize + base;
            accum ^= u32::from_le_bytes(*region[off..].first_chunk::<4>().expect("validated"));
        }
        *word = accum.to_le_bytes();
        tail = rest;
        base += 4;
    }
    if tail.len() >= 2 {
        let (word, rest) = tail.split_at_mut(2);
        let word: &mut [u8; 2] = word.try_into().expect("2-byte chunk");
        let mut accum = u16::from_le_bytes(*word);
        for &start in offsets {
            let off = start as usize + base;
            accum ^= u16::from_le_bytes(*region[off..].first_chunk::<2>().expect("validated"));
        }
        *word = accum.to_le_bytes();
        tail = rest;
        base += 2;
    }
    if let Some(byte) = tail.first_mut() {
        let mut accum = *byte;
        for &start in offsets {
            accum ^= region[start as usize + base];
        }
        *byte = accum;
    }
}

/// Accumulate a slice-addressed remainder using `u64` chunks followed by
/// `4 -> 2 -> 1` word-wide register folds without per-source calls.
#[inline]
pub(super) fn xor_gather_slices_scalar(dst: &mut [u8], srcs: &[&[u8]], mut base: usize) {
    let (words, mut tail) = dst.as_chunks_mut::<8>();
    for word in words {
        let mut accum = u64::from_le_bytes(*word);
        for &src in srcs {
            accum ^= u64::from_le_bytes(*src[base..].first_chunk::<8>().expect("validated"));
        }
        *word = accum.to_le_bytes();
        base += 8;
    }
    if tail.len() >= 4 {
        let (word, rest) = tail.split_at_mut(4);
        let word: &mut [u8; 4] = word.try_into().expect("4-byte chunk");
        let mut accum = u32::from_le_bytes(*word);
        for &src in srcs {
            accum ^= u32::from_le_bytes(*src[base..].first_chunk::<4>().expect("validated"));
        }
        *word = accum.to_le_bytes();
        tail = rest;
        base += 4;
    }
    if tail.len() >= 2 {
        let (word, rest) = tail.split_at_mut(2);
        let word: &mut [u8; 2] = word.try_into().expect("2-byte chunk");
        let mut accum = u16::from_le_bytes(*word);
        for &src in srcs {
            accum ^= u16::from_le_bytes(*src[base..].first_chunk::<2>().expect("validated"));
        }
        *word = accum.to_le_bytes();
        tail = rest;
        base += 2;
    }
    if let Some(byte) = tail.first_mut() {
        let mut accum = *byte;
        for &src in srcs {
            accum ^= src[base];
        }
        *byte = accum;
    }
}

/// All source windows have been checked by the operations facade.
#[inline]
pub(crate) fn xor_gather_validated(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
    if dst.is_empty() || offsets.is_empty() {
        return;
    }
    let live = dst.len();
    if live <= routing::XOR_INLINE_MAX {
        xor_gather_offsets_scalar(region, dst, offsets, 0);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match x86_proof() {
        #[cfg(feature = "simd512")]
        X86Proof::V4x(token) => {
            x86::bytes::xor_gather_avx512_validated(token.v4(), region, dst, offsets);
        }
        X86Proof::V3GfniCrypto(token) => {
            x86::bytes::xor_gather_avx2_validated(token.v3(), region, dst, offsets);
        }
        X86Proof::V3(token) => x86::bytes::xor_gather_avx2_validated(token, region, dst, offsets),
        X86Proof::V2(token) => {
            x86::bytes::xor_gather_sse2_validated(token.v1(), region, dst, offsets);
        }
        X86Proof::Scalar => {
            xor_gather_offsets_scalar(region, dst, offsets, 0);
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        xor_gather_offsets_scalar(region, dst, offsets, 0);
    }
}

/// `dst ^= sum(srcs[i])` over slice-addressed sources whose lengths have
/// already been validated to equal `dst.len()`.
#[inline]
pub(crate) fn xor_gather_slices_validated(dst: &mut [u8], srcs: &[&[u8]]) {
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    if dst.len() <= routing::XOR_INLINE_MAX {
        xor_gather_slices_scalar(dst, srcs, 0);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match x86_proof() {
        #[cfg(feature = "simd512")]
        X86Proof::V4x(token) => {
            x86::bytes::xor_gather_slices_avx512_validated(token.v4(), dst, srcs);
        }
        X86Proof::V3GfniCrypto(token) => {
            x86::bytes::xor_gather_slices_avx2_validated(token.v3(), dst, srcs);
        }
        X86Proof::V3(token) => x86::bytes::xor_gather_slices_avx2_validated(token, dst, srcs),
        X86Proof::V2(token) => x86::bytes::xor_gather_slices_sse2_validated(token.v1(), dst, srcs),
        X86Proof::Scalar => {
            xor_gather_slices_scalar(dst, srcs, 0);
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        xor_gather_slices_scalar(dst, srcs, 0);
    }
}

/// `dst ^= src` over raw bytes whose lengths have already been checked.
#[inline]
pub(crate) fn xor_validated(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len(), "fgf::xor: length mismatch");

    if dst.len() <= routing::XOR_INLINE_MAX {
        scalar::xor(dst, src);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match x86_proof() {
        // The length guard sits on the `V4x` arm alone, so every narrower
        // tier reaches its body without testing it.
        #[cfg(feature = "simd512")]
        X86Proof::V4x(token) if dst.len() >= routing::XOR_AVX512_MIN => {
            x86::bytes::xor_avx512_validated(token.v4(), dst, src);
        }
        #[cfg(feature = "simd512")]
        X86Proof::V4x(token) => x86::bytes::xor_avx2_validated(token.v3(), dst, src),
        X86Proof::V3GfniCrypto(token) => x86::bytes::xor_avx2_validated(token.v3(), dst, src),
        X86Proof::V3(token) => x86::bytes::xor_avx2_validated(token, dst, src),
        X86Proof::V2(token) => x86::bytes::xor_sse2_validated(token.v1(), dst, src),
        X86Proof::Scalar => scalar::xor(dst, src),
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    scalar::xor(dst, src);
}

/// `dst ^= src` over raw bytes.
///
/// Field-independent: addition in every binary field is XOR, and XOR of a
/// packed element array is XOR of its bytes regardless of element width.
///
/// # Panics
/// Panics before mutation if the slices differ in length.
#[inline]
pub fn xor(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "fgf::xor: length mismatch");
    xor_validated(dst, src);
}

/// `dst[i] ^= value_bytes[i % value_bytes.len()]` for every byte — one
/// field element broadcast across every lane, the binary fields'
/// `add_assign_scalar`.
///
/// Field-independent: addition in every binary field is XOR, and
/// broadcast addition over a packed element array is the cyclic XOR of
/// the element's little-endian encoding regardless of element width.
/// `value_bytes` holds one element's encoding, 1 to 16 bytes; every lane
/// boundary the vector kernels peel is a multiple of the element width,
/// so the pattern's phase matches the destination's element phase
/// throughout.
///
/// Tier mapping mirrors [`xor`]: the tier each architecture byte
/// kernel runs at is the tier this dispatches to.
///
/// # Panics
/// Panics before mutation if `value_bytes` is empty or longer than 16
/// bytes.
pub fn xor_broadcast(dst: &mut [u8], value_bytes: &[u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match x86_proof() {
        #[cfg(feature = "simd512")]
        X86Proof::V4x(token) => {
            x86::bytes::xor_broadcast_avx2(token.v3(), dst, value_bytes);
        }
        X86Proof::V3GfniCrypto(token) => {
            x86::bytes::xor_broadcast_avx2(token.v3(), dst, value_bytes);
        }
        X86Proof::V3(token) => x86::bytes::xor_broadcast_avx2(token, dst, value_bytes),
        X86Proof::V2(token) => x86::bytes::xor_broadcast_sse2(token.v1(), dst, value_bytes),
        X86Proof::Scalar => scalar::xor_broadcast_bytes(dst, value_bytes),
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    scalar::xor_broadcast_bytes(dst, value_bytes);
}
