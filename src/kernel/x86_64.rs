//! `x86_64` capability-token proofs, shared low-level helpers, and SIMD kernels.
//!
//! Resolves an exact [`Proof`] token from [`simdispatch::Backend`] without
//! ordering comparisons (`Backend: Ord`) or bypassing `SIMD_BACKEND`. Every
//! vector kernel entry is an [`archmage`] capability-token function whose
//! first parameter attests the exact ISA tier it executes on.

#[cfg(feature = "simd")]
pub mod bytes;
#[cfg(feature = "simd")]
pub mod fan_paar;
#[cfg(feature = "simd")]
pub mod gf16;
#[cfg(feature = "simd")]
pub mod gf32;
#[cfg(feature = "simd")]
pub mod gf64;
#[cfg(feature = "simd")]
pub mod gf8;
#[cfg(feature = "simd")]
pub mod goldilocks;
#[cfg(feature = "simd")]
pub mod mersenne31;
#[cfg(feature = "simd")]
pub mod quad_mersenne31;
#[cfg(feature = "simd")]
pub mod residue;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use core::arch::x86_64::*;

#[cfg(feature = "simd")]
use archmage::SimdToken as _;
use simdispatch::Backend;

#[cfg(feature = "simd")]
use super::routing::{ALIGN_PEEL_MIN, NT_STORE_MIN};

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

/// Cached `x86_64` capability-token proof resolved from [`simdispatch::Selection`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub enum Proof {
    /// Portable scalar execution (or non-`simd` build).
    Scalar,
    /// `x86-64-v2` (SSE4.2 / SSSE3).
    #[cfg(feature = "simd")]
    V2(archmage::X64V2Token),
    /// `x86-64-v3` (AVX2).
    #[cfg(feature = "simd")]
    V3(archmage::X64V3Token),
    /// `x86-64-v3` with GFNI + VPCLMULQDQ + VAES.
    #[cfg(feature = "simd")]
    V3GfniCrypto(archmage::X64V3GfniCryptoToken),
    /// `x86-64-v4x` (AVX-512 + VBMI + VPOPCNTDQ + GFNI).
    #[cfg(all(feature = "simd", feature = "simd512"))]
    V4x(archmage::X64V4xToken),
}

impl Proof {
    /// Constructs an exact capability proof for `selected` via `archmage::SimdToken::summon`.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn from_backend(selected: Backend) -> Self {
        #[cfg(feature = "simd")]
        {
            match selected {
                #[cfg(feature = "simd512")]
                Backend::V4x => archmage::X64V4xToken::summon().map_or(Self::Scalar, Self::V4x),
                Backend::V3GfniCrypto => archmage::X64V3GfniCryptoToken::summon()
                    .map_or(Self::Scalar, Self::V3GfniCrypto),
                Backend::V3 => archmage::X64V3Token::summon().map_or(Self::Scalar, Self::V3),
                Backend::V2 => archmage::X64V2Token::summon().map_or(Self::Scalar, Self::V2),
                _ => Self::Scalar,
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            let _ = selected;
            Self::Scalar
        }
    }

    /// Returns the [`Backend`] attested by this cached proof.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub const fn backend(self) -> Backend {
        match self {
            #[cfg(all(feature = "simd", feature = "simd512"))]
            Self::V4x(_) => Backend::V4x,
            #[cfg(feature = "simd")]
            Self::V3GfniCrypto(_) => Backend::V3GfniCrypto,
            #[cfg(feature = "simd")]
            Self::V3(_) => Backend::V3,
            #[cfg(feature = "simd")]
            Self::V2(_) => Backend::V2,
            Self::Scalar => Backend::Scalar,
        }
    }

    /// Extracts an `x86-64-v1` (SSE2) token from any non-scalar proof.
    #[cfg(feature = "simd")]
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn v1(self) -> Option<archmage::X64V1Token> {
        self.v2().map(archmage::X64V2Token::v1)
    }

    /// Extracts an `x86-64-v2` (SSSE3 / SSE4.2) token from any non-scalar proof.
    #[cfg(feature = "simd")]
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn v2(self) -> Option<archmage::X64V2Token> {
        match self {
            #[cfg(feature = "simd512")]
            Self::V4x(t) => Some(t.v4().v3().v2()),
            Self::V3GfniCrypto(t) => Some(t.v3().v2()),
            Self::V3(t) => Some(t.v2()),
            Self::V2(t) => Some(t),
            Self::Scalar => None,
        }
    }

    /// Extracts an `x86-64-v3` (AVX2) token when supported.
    #[cfg(feature = "simd")]
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn v3(self) -> Option<archmage::X64V3Token> {
        match self {
            #[cfg(feature = "simd512")]
            Self::V4x(t) => Some(t.v4().v3()),
            Self::V3GfniCrypto(t) => Some(t.v3()),
            Self::V3(t) => Some(t),
            Self::V2(_) | Self::Scalar => None,
        }
    }

    /// Extracts an `x86-64-v3` GFNI + crypto token when supported.
    #[cfg(feature = "simd")]
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn v3_gfni_crypto(self) -> Option<archmage::X64V3GfniCryptoToken> {
        match self {
            #[cfg(feature = "simd512")]
            Self::V4x(t) => Some(t.v3_gfni_crypto()),
            Self::V3GfniCrypto(t) => Some(t),
            Self::V3(_) | Self::V2(_) | Self::Scalar => None,
        }
    }

    /// Extracts an `x86-64-v4` (AVX-512 base) token when supported.
    #[cfg(all(feature = "simd", feature = "simd512"))]
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn v4(self) -> Option<archmage::X64V4Token> {
        match self {
            Self::V4x(t) => Some(t.v4()),
            _ => None,
        }
    }

    /// Extracts an `x86-64-v4x` (AVX-512 + VBMI + VPOPCNTDQ + GFNI) token when supported.
    #[cfg(all(feature = "simd", feature = "simd512"))]
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn v4x(self) -> Option<archmage::X64V4xToken> {
        match self {
            Self::V4x(t) => Some(t),
            _ => None,
        }
    }
}

/// Smallest destination a fused overwrite prefetches for.
///
/// Below this the destination and its source both sit in L1 and the
/// prefetches are pure overhead; above it the ordinary stores are waiting on
/// the read-for-ownership fetch of a line the loop is about to replace whole.
#[cfg(feature = "simd")]
#[allow(dead_code)]
pub(super) const PREFETCH_MIN: usize = 24 << 10;

/// Bytes ahead of the cursor at which a fused overwrite pulls its destination in.
#[cfg(feature = "simd")]
#[allow(dead_code)]
pub(super) const PREFETCH_AHEAD: usize = 512;

/// Whether a fused overwrite of `dst` should prefetch its destination.
///
/// Non-temporal stores fetch nothing, so a body storing them has nothing to
/// hide and prefetching only competes for bandwidth.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn prefetch_dst(dst: &[u8], non_temporal: bool) -> bool {
    !non_temporal && dst.len() >= PREFETCH_MIN
}

/// Pull one 64-byte line into cache.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[archmage::rite(v1)]
pub(super) fn prefetch_line(target: &u8) {
    _mm_prefetch::<{ _MM_HINT_T0 }>(core::ptr::from_ref(target).cast());
}

/// Pull both lines of the 128-byte tile starting at `target`.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[archmage::rite(v1)]
pub(super) fn prefetch_tile(target: &[u8]) {
    prefetch_line(&target[0]);
    prefetch_line(&target[64]);
}

/// Whether a fused overwrite of `len` bytes should take the streaming path.
#[cfg(all(feature = "simd", feature = "simd512"))]
#[allow(dead_code)]
#[inline]
pub(crate) fn wants_nt_store(len: usize) -> bool {
    len >= NT_STORE_MIN
}

/// Head bytes to store normally so that a non-temporal body starts on a
/// 32-byte boundary, or `None` when this destination should stay temporal.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn nt_split(dst: &[u8], elem_bytes: usize) -> Option<usize> {
    if dst.len() < NT_STORE_MIN {
        return None;
    }
    let peel = dst.as_ptr().align_offset(32);
    (peel != usize::MAX && peel.is_multiple_of(elem_bytes)).then_some(peel)
}

/// Bytes of lead-in that put a row group's vector accesses on a 32-byte
/// boundary, or `0` when the row is too short to repay it.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline]
pub(super) fn peel_to_align(ptr: *const u8, len: usize, elem_bytes: usize) -> usize {
    let head = ptr.align_offset(32);
    if len < ALIGN_PEEL_MIN || head >= len || !head.is_multiple_of(elem_bytes) {
        0
    } else {
        head
    }
}

/// Realign the calling frame to 64 bytes so spilled vector state stays aligned.
#[cfg(feature = "simd")]
#[allow(dead_code)]
#[inline(always)]
pub(super) fn align_spill_slots() {
    let anchor = core::mem::MaybeUninit::<__m512i>::uninit();
    core::hint::black_box(&anchor);
}

/// Store 32 bytes, non-temporally when `NT`.
///
/// # Safety
/// `ptr` must be writable for 32 bytes, and when `NT` it must additionally be
/// 32-byte aligned. A `NT` caller must `_mm_sfence()` before any other thread
/// observes the stores.
#[cfg(feature = "simd")]
#[allow(unsafe_code, dead_code)]
#[archmage::rite(v3)]
pub(super) unsafe fn store_avx2<const NT: bool>(ptr: *mut u8, value: __m256i) {
    // SAFETY:
    // CPU FEATURES
    // SINCE: the `#[archmage::rite(v3)]` context enables AVX2 for this body.
    // THUS: the store intrinsics below satisfy their CPU-feature
    //      precondition.
    //
    // MEMORY VALIDITY
    // SINCE: the `# Safety` contract guarantees `ptr` is writable for 32
    //        bytes.
    // THUS: the store stays within the writable window.
    //
    // ALIGNMENT
    // SINCE: the `# Safety` contract guarantees a 32-byte aligned `ptr` when
    //        `NT`.
    // THUS: the streaming store address is 32-byte aligned.
    unsafe {
        if NT {
            _mm256_stream_si256(ptr.cast(), value);
        } else {
            _mm256_storeu_si256(ptr.cast(), value);
        }
    }
}

/// Store 16 bytes, non-temporally when `NT`.
///
/// # Safety
/// As [`store_avx2`], for 16 bytes and 16-byte alignment.
#[cfg(feature = "simd")]
#[allow(unsafe_code, dead_code)]
#[archmage::rite(v1)]
pub(super) unsafe fn store_sse2<const NT: bool>(ptr: *mut u8, value: __m128i) {
    // SAFETY:
    // CPU FEATURES
    // SINCE: the `#[archmage::rite(v1)]` context enables SSE2 for this body.
    // THUS: the store intrinsics below satisfy their CPU-feature
    //      precondition.
    //
    // MEMORY VALIDITY
    // SINCE: the `# Safety` contract guarantees `ptr` is writable for 16
    //        bytes.
    // THUS: the store stays within the writable window.
    //
    // ALIGNMENT
    // SINCE: the `# Safety` contract guarantees a 16-byte aligned `ptr` when
    //        `NT`.
    // THUS: the streaming store address is 16-byte aligned.
    unsafe {
        if NT {
            _mm_stream_si128(ptr.cast(), value);
        } else {
            _mm_storeu_si128(ptr.cast(), value);
        }
    }
}

/// Asserts two buffer lengths match, naming the operation and operands on failure.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "simd"))]
    #[test]
    fn proof_without_simd_is_always_scalar() {
        for selected in [
            Backend::Scalar,
            Backend::V2,
            Backend::V3,
            Backend::V3GfniCrypto,
            Backend::V4x,
            Backend::Neon,
        ] {
            let proof = Proof::from_backend(selected);
            assert_eq!(proof.backend(), Backend::Scalar);
        }
    }

    #[cfg(feature = "simd")]
    mod simd_tests {
        use super::*;

        #[allow(clippy::used_underscore_binding)]
        #[archmage::arcane]
        fn call_prefetch(_token: archmage::X64V1Token, buf: &[u8]) {
            prefetch_line(&buf[0]);
            prefetch_tile(buf);
        }

        #[test]
        fn proof_from_backend_and_extractors() {
            for selected in [
                Backend::Scalar,
                Backend::V2,
                Backend::V3,
                Backend::V3GfniCrypto,
                Backend::V4x,
                Backend::Neon,
                Backend::NeonAes,
                Backend::Sve2,
                Backend::Sve2Aes,
            ] {
                let proof = Proof::from_backend(selected);
                let actual = proof.backend();
                match selected {
                    Backend::V2 if archmage::X64V2Token::summon().is_some() => {
                        assert_eq!(actual, Backend::V2);
                        assert!(proof.v1().is_some());
                        assert!(proof.v2().is_some());
                        assert!(proof.v3().is_none());
                        assert!(proof.v3_gfni_crypto().is_none());
                    }
                    Backend::V3 if archmage::X64V3Token::summon().is_some() => {
                        assert_eq!(actual, Backend::V3);
                        assert!(proof.v1().is_some());
                        assert!(proof.v2().is_some());
                        assert!(proof.v3().is_some());
                        assert!(proof.v3_gfni_crypto().is_none());
                    }
                    Backend::V3GfniCrypto if archmage::X64V3GfniCryptoToken::summon().is_some() => {
                        assert_eq!(actual, Backend::V3GfniCrypto);
                        assert!(proof.v1().is_some());
                        assert!(proof.v2().is_some());
                        assert!(proof.v3().is_some());
                        assert!(proof.v3_gfni_crypto().is_some());
                    }
                    #[cfg(feature = "simd512")]
                    Backend::V4x if archmage::X64V4xToken::summon().is_some() => {
                        assert_eq!(actual, Backend::V4x);
                        assert!(proof.v1().is_some());
                        assert!(proof.v2().is_some());
                        assert!(proof.v3().is_some());
                        assert!(proof.v3_gfni_crypto().is_some());
                        assert!(proof.v4().is_some());
                        assert!(proof.v4x().is_some());
                    }
                    _ => {
                        assert_eq!(actual, Backend::Scalar);
                        assert!(proof.v1().is_none());
                        assert!(proof.v2().is_none());
                        assert!(proof.v3().is_none());
                        assert!(proof.v3_gfni_crypto().is_none());
                        #[cfg(feature = "simd512")]
                        {
                            assert!(proof.v4().is_none());
                            assert!(proof.v4x().is_none());
                        }
                    }
                }
            }
            #[cfg(feature = "simd512")]
            {
                let scalar = Proof::Scalar;
                assert!(scalar.v4().is_none());
                assert!(scalar.v4x().is_none());
            }
        }

        #[test]
        fn prefetch_nt_split_and_peel_to_align() {
            let large = std::vec![0u8; NT_STORE_MIN + 128];
            assert!(!prefetch_dst(&large[..PREFETCH_MIN - 1], false));
            assert!(prefetch_dst(&large[..PREFETCH_MIN], false));
            assert!(!prefetch_dst(&large, true));

            #[cfg(feature = "simd512")]
            {
                assert!(!wants_nt_store(NT_STORE_MIN - 1));
                assert!(wants_nt_store(NT_STORE_MIN));
            }

            assert_eq!(nt_split(&large[..NT_STORE_MIN - 1], 1), None);

            let off_one = (0..32)
                .find(|&o| large[o..].as_ptr().align_offset(32) == 1)
                .expect("32-byte unaligned offset 1");
            assert_eq!(
                nt_split(&large[off_one..off_one + NT_STORE_MIN], 1),
                Some(1)
            );
            assert_eq!(nt_split(&large[off_one..off_one + NT_STORE_MIN], 4), None);

            let off_four = (0..32)
                .find(|&o| large[o..].as_ptr().align_offset(32) == 4)
                .expect("32-byte unaligned offset 4");
            assert_eq!(
                nt_split(&large[off_four..off_four + NT_STORE_MIN], 4),
                Some(4)
            );

            assert_eq!(peel_to_align(large.as_ptr(), ALIGN_PEEL_MIN - 1, 1), 0);
            assert_eq!(
                peel_to_align(large[off_one..].as_ptr(), ALIGN_PEEL_MIN, 4),
                0
            );
            assert_eq!(
                peel_to_align(large[off_one..].as_ptr(), ALIGN_PEEL_MIN, 1),
                1
            );

            let line_buf = [0u8; 128];
            if let Some(token) = Proof::from_backend(Backend::V2).v1() {
                call_prefetch(token, &line_buf);
            }
        }

        #[test]
        fn check_scattered_and_gather_valid() {
            check_scattered("test", 128, 16, &[0, 64, 16]);
            check_gather("test", &[0u8; 8], 2, &[&[0u8; 8], &[1u8; 8]]);
        }

        #[test]
        #[should_panic(expected = "exceeds buffer length")]
        fn check_scattered_oob_panics() {
            check_scattered("test", 64, 16, &[0, 56]);
        }

        #[test]
        #[should_panic(expected = "overlap")]
        fn check_scattered_overlap_panics() {
            check_scattered("test", 64, 16, &[0, 8]);
        }

        #[test]
        #[should_panic(expected = "overlap")]
        fn check_scattered_reverse_overlap_panics() {
            check_scattered("test", 64, 16, &[16, 8]);
        }

        #[test]
        #[should_panic(expected = "coefficients")]
        fn check_gather_coeff_count_panics() {
            check_gather("test", &[0u8; 8], 3, &[&[0u8; 8]]);
        }

        #[test]
        #[should_panic(expected = "dst length")]
        fn check_gather_src_len_panics() {
            check_gather("test", &[0u8; 8], 1, &[&[0u8; 4]]);
        }
    }
}
