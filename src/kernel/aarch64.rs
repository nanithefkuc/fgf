//! `aarch64` capability-token proofs, shared low-level helpers, and SIMD kernels.
//!
//! Resolves an exact [`Proof`] token from [`simdispatch::Backend`] without
//! ordering comparisons (`Backend: Ord`) or bypassing `SIMD_BACKEND`. Every
//! vector kernel entry is an [`archmage`] capability-token function whose
//! first parameter attests the exact ISA tier it executes on.

#[cfg(feature = "simd")]
pub mod binary;
#[cfg(feature = "simd")]
pub mod bytes;
#[cfg(feature = "simd")]
pub mod extension;
#[cfg(feature = "simd")]
pub mod gf8;
#[cfg(feature = "simd")]
pub mod prime;
#[cfg(all(feature = "sve2", target_endian = "little"))]
pub mod sve2;

#[cfg(feature = "simd")]
use archmage::SimdToken as _;
use simdispatch::Backend;

#[cfg(feature = "simd")]
#[inline]
pub(super) const fn radix2_dir_to_butterfly(
    dir: crate::field::dispatch::Radix2Dir,
) -> crate::field::dispatch::ButterflyDir {
    match dir {
        crate::field::dispatch::Radix2Dir::Dit => crate::field::dispatch::ButterflyDir::Dit,
        crate::field::dispatch::Radix2Dir::Dif => crate::field::dispatch::ButterflyDir::Dif,
    }
}

/// Cached `aarch64` capability-token proof resolved from [`simdispatch::Selection`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub enum Proof {
    /// Portable scalar execution (or non-`simd` build).
    Scalar,
    /// Armv8-A NEON (mandatory 128-bit ASIMD).
    #[cfg(feature = "simd")]
    Neon(archmage::NeonToken),
    /// Armv8-A NEON with Cryptography / PMULL64 (`aes`).
    #[cfg(feature = "simd")]
    NeonAes(archmage::NeonAesToken),
    /// Armv9 / Armv8-A SVE2 scalable vector extension (`sve2`, nightly-only).
    #[cfg(all(feature = "sve2", target_endian = "little"))]
    Sve2(simdispatch::arch::aarch64::Sve2Token),
    /// Armv9 / Armv8-A SVE2 with AES / 128-bit PMULL (`sve2-aes`, nightly-only).
    #[cfg(all(feature = "sve2", target_endian = "little"))]
    Sve2Aes(simdispatch::arch::aarch64::Sve2AesToken),
}

impl Proof {
    /// Constructs an exact capability proof for `selected` without ordering
    /// comparisons or re-probing beyond `selected`.
    #[allow(dead_code)]
    #[must_use]
    #[inline]
    pub fn from_backend(selected: Backend) -> Self {
        #[cfg(not(feature = "simd"))]
        {
            let _ = selected;
            Self::Scalar
        }
        #[cfg(feature = "simd")]
        match selected {
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Backend::Sve2Aes => simdispatch::arch::aarch64::Sve2AesToken::summon()
                .map(Self::Sve2Aes)
                .or_else(|| simdispatch::arch::aarch64::Sve2Token::summon().map(Self::Sve2))
                .or_else(|| archmage::NeonAesToken::summon().map(Self::NeonAes))
                .or_else(|| archmage::NeonToken::summon().map(Self::Neon))
                .unwrap_or(Self::Scalar),
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Backend::Sve2 => simdispatch::arch::aarch64::Sve2Token::summon()
                .map(Self::Sve2)
                .or_else(|| archmage::NeonToken::summon().map(Self::Neon))
                .unwrap_or(Self::Scalar),
            Backend::NeonAes => archmage::NeonAesToken::summon()
                .map(Self::NeonAes)
                .or_else(|| archmage::NeonToken::summon().map(Self::Neon))
                .unwrap_or(Self::Scalar),
            Backend::Neon => archmage::NeonToken::summon().map_or(Self::Scalar, Self::Neon),
            _ => Self::Scalar,
        }
    }

    /// Returns the [`Backend`] attested by this cached proof.
    #[allow(dead_code)]
    #[must_use]
    #[inline]
    pub const fn backend(self) -> Backend {
        match self {
            Self::Scalar => Backend::Scalar,
            #[cfg(feature = "simd")]
            Self::Neon(_) => Backend::Neon,
            #[cfg(feature = "simd")]
            Self::NeonAes(_) => Backend::NeonAes,
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Self::Sve2(_) => Backend::Sve2,
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Self::Sve2Aes(_) => Backend::Sve2Aes,
        }
    }

    /// Extracts an attested [`simdispatch::arch::aarch64::Sve2Token`] when SVE2 is enabled.
    #[cfg(all(feature = "sve2", target_endian = "little"))]
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn sve2(self) -> Option<simdispatch::arch::aarch64::Sve2Token> {
        match self {
            Self::Sve2(token) => Some(token),
            Self::Sve2Aes(token) => Some(token.sve2()),
            Self::Neon(_) | Self::NeonAes(_) | Self::Scalar => None,
        }
    }

    /// Extracts an attested [`simdispatch::arch::aarch64::Sve2AesToken`] only when SVE2-AES was
    /// explicitly selected.
    #[cfg(all(feature = "sve2", target_endian = "little"))]
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn sve2_aes(self) -> Option<simdispatch::arch::aarch64::Sve2AesToken> {
        match self {
            Self::Sve2Aes(token) => Some(token),
            Self::Sve2(_) | Self::Neon(_) | Self::NeonAes(_) | Self::Scalar => None,
        }
    }

    /// Extracts an attested [`archmage::NeonToken`] when NEON (or SVE2, which implies NEON on
    /// `AArch64`) is enabled.
    #[cfg(feature = "simd")]
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn neon(self) -> Option<archmage::NeonToken> {
        match self {
            Self::Neon(token) => Some(token),
            Self::NeonAes(token) => Some(token.neon()),
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Self::Sve2(_) | Self::Sve2Aes(_) => archmage::NeonToken::summon(),
            Self::Scalar => None,
        }
    }

    /// Extracts an attested [`archmage::NeonAesToken`] only when an AES-capable tier (`NeonAes`
    /// or `Sve2Aes`) was selected.
    #[cfg(feature = "simd")]
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn neon_aes(self) -> Option<archmage::NeonAesToken> {
        match self {
            Self::NeonAes(token) => Some(token),
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Self::Sve2Aes(_) => archmage::NeonAesToken::summon(),
            #[cfg(all(feature = "sve2", target_endian = "little"))]
            Self::Sve2(_) => None,
            Self::Neon(_) | Self::Scalar => None,
        }
    }
}

/// Asserts two named buffers have equal byte lengths.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn check_equal(
    op: &str,
    left_name: &str,
    left_len: usize,
    right_name: &str,
    right_len: usize,
) {
    assert_eq!(
        left_len, right_len,
        "{op}: {left_name} has {left_len} bytes while {right_name} has {right_len} bytes"
    );
}

/// Asserts `len` is a whole number of `elem_bytes`-byte elements.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn check_elem_multiple(op: &str, len: usize, elem_bytes: usize) {
    assert!(
        len.is_multiple_of(elem_bytes),
        "{op}: buffer of {len} bytes is not a multiple of {elem_bytes}-byte elements"
    );
}

/// Asserts paired butterfly buffers have identical whole-element length.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn check_butterfly_pair(op: &str, lo_len: usize, hi_len: usize, elem_bytes: usize) {
    check_equal(op, "lo", lo_len, "hi", hi_len);
    check_elem_multiple(op, lo_len, elem_bytes);
}

/// Asserts row-batched butterfly geometry: positive whole-element `row_len`
/// and matching `n_rows * row_len` lengths on both `lo` and `hi`.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn check_butterfly_rows(
    op: &str,
    lo_len: usize,
    hi_len: usize,
    row_len: usize,
    n_rows: usize,
    elem_bytes: usize,
) {
    assert!(
        row_len > 0 && row_len.is_multiple_of(elem_bytes),
        "{op}: row_len ({row_len}) must be a positive multiple of {elem_bytes}"
    );
    check_equal(op, "lo", lo_len, "hi", hi_len);
    let expected = n_rows
        .checked_mul(row_len)
        .expect("butterfly_rows_assign: row geometry overflows");
    assert_eq!(
        lo_len, expected,
        "{op}: buffer length {lo_len} does not match {n_rows} rows of {row_len} bytes"
    );
}

/// Asserts gather geometry: `srcs.len() == coeff_count` and every source matches `dst.len()`.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn check_gather(op: &str, dst: &[u8], coeff_count: usize, srcs: &[&[u8]]) {
    assert_eq!(
        coeff_count,
        srcs.len(),
        "{op}: coefficients ({coeff_count}) != sources ({})",
        srcs.len()
    );
    for (idx, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "{op}: dst length {} != source {idx} length {}",
            dst.len(),
            src.len()
        );
    }
}

/// Asserts scattered destination row windows fit within `buf_len` and are pairwise disjoint.
#[cfg(feature = "simd")]
#[allow(dead_code)]
pub(super) fn check_scattered(op: &str, buf_len: usize, row_len: usize, row_starts: &[usize]) {
    for (i, &start_i) in row_starts.iter().enumerate() {
        let end_i = start_i
            .checked_add(row_len)
            .expect("scattered row offset overflows");
        assert!(
            end_i <= buf_len,
            "{op}: row {i} ({start_i}..{end_i}) exceeds buffer length {buf_len}"
        );
        for (j, &start_j) in row_starts.iter().enumerate().skip(i + 1) {
            let end_j = start_j
                .checked_add(row_len)
                .expect("scattered row offset overflows");
            assert!(
                end_i <= start_j || end_j <= start_i,
                "{op}: rows {i} ({start_i}..{end_i}) and {j} ({start_j}..{end_j}) overlap"
            );
        }
    }
}

/// Asserts scattered row offsets fit within `buf_len` and are pairwise disjoint.
#[cfg(feature = "simd")]
#[allow(dead_code)]
pub(super) fn check_scattered_offsets(
    op: &str,
    buf_len: usize,
    row_len: usize,
    offsets: &(impl super::matrix_provider::RowOffsets + ?Sized),
) {
    let nrows = offsets.len();
    for i in 0..nrows {
        let start_i = offsets.row_start(i);
        let end_i = start_i
            .checked_add(row_len)
            .expect("scattered row offset overflows");
        assert!(
            end_i <= buf_len,
            "{op}: row {i} ({start_i}..{end_i}) exceeds buffer length {buf_len}"
        );
        for j in (i + 1)..nrows {
            let start_j = offsets.row_start(j);
            let end_j = start_j
                .checked_add(row_len)
                .expect("scattered row offset overflows");
            assert!(
                end_i <= start_j || end_j <= start_i,
                "{op}: rows {i} ({start_i}..{end_i}) and {j} ({start_j}..{end_j}) overlap"
            );
        }
    }
}

/// Carves `count <= 4` pairwise-disjoint row windows of length `row_len` from `buf`
/// using only safe slice splits, returning them in the caller's slot order.
#[cfg(feature = "simd")]
#[allow(dead_code)]
pub(super) fn split_disjoint_rows_mut<'a, const K: usize>(
    buf: &'a mut [u8],
    row_len: usize,
    starts: &[usize; K],
    count: usize,
) -> [&'a mut [u8]; K] {
    debug_assert!(count <= K);
    let mut slots: [&mut [u8]; K] = core::array::from_fn(|_| &mut [][..]);
    if count == 0 || row_len == 0 {
        return slots;
    }
    let mut order: [usize; K] = core::array::from_fn(|i| i);
    for i in 1..count {
        let mut j = i;
        while j > 0 && starts[order[j - 1]] > starts[order[j]] {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut cursor = 0usize;
    let mut rest = buf;
    for &slot in order.iter().take(count) {
        let start = starts[slot];
        let skip = start - cursor;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (row, next) = after_skip.split_at_mut(row_len);
        slots[slot] = row;
        cursor = start + row_len;
        rest = next;
    }
    slots
}
