//! `x86_64` SIMD kernels.
//!
//! One submodule per field family, plus `bytes` for the field-independent
//! byte kernels. This module-named file
//! keeps only what the families share:
//! the non-temporal store threshold and its alignment helpers, the frame
//! realignment that keeps vector spill slots aligned, and the two
//! width-parameterized store primitives every `mul_into` kernel calls.
//!
//! Selected entries use [`archmage`] capability tokens and reference-based
//! intrinsics. Unsafe remains only where the borrow checker cannot express
//! offset-addressed rows, uninitialized scratch, or non-temporal stores;
//! each residue item carries a per-item `#[allow(unsafe_code)]` and local
//! SINCE–THUS proofs.
//!
//! Two multiply strategies:
//!
//! - **GFNI.** `GF2P8MULB` multiplies bytes in `GF(2)[x] / 0x11B` across
//!   32 lanes; other byte polynomials use affine coefficient maps or conjugate
//!   elementwise multiplication through their isomorphism onto that field.
//! - **Nibble shuffle.** Without GFNI, `PSHUFB` performs a 16-entry lookup
//!   per lane, so `c * x` becomes two shuffles and an XOR against the
//!   precomputed [`ScaleTable`](crate::field::binary::byte::ScaleTable).

pub mod bytes;
pub mod fan_paar;
pub mod gf16;
pub mod gf32;
pub mod gf64;
pub mod gf8;
pub mod goldilocks;
pub mod mersenne31;
pub mod quad_mersenne31;
pub mod residue;
pub mod small_binary;

#[cfg(test)]
pub(crate) use bytes::xor_gather_avx2;
pub(crate) use bytes::{xor_avx2, xor_sse2};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::routing::{ALIGN_PEEL_MIN, NT_STORE_MIN};

/// Smallest destination a fused overwrite prefetches for.
///
/// Below this the destination and its source both sit in L1 and the
/// prefetches are pure overhead; above it the ordinary stores are waiting on
/// the read-for-ownership fetch of a line the loop is about to replace
/// whole.
pub(super) const PREFETCH_MIN: usize = 24 << 10;

/// Bytes ahead of the cursor at which a fused overwrite pulls its
/// destination in.
pub(super) const PREFETCH_AHEAD: usize = 512;

/// Whether a fused overwrite of `dst` should prefetch its destination.
///
/// Non-temporal stores fetch nothing, so a body storing them has nothing to
/// hide and prefetching only competes for bandwidth.
#[inline]
pub(super) fn prefetch_dst(dst: &[u8], non_temporal: bool) -> bool {
    !non_temporal && dst.len() >= PREFETCH_MIN
}

/// Pull one 64-byte line into cache.
///
/// The hint is `T0` rather than the write-intent form, which measured no
/// better than the unprefetched loop even where the instruction is
/// available. A body must name every line it is about to store:
/// prefetching every second one measures worse than prefetching none.
///
/// No unsafe block: a prefetch names a cache line rather than accessing
/// memory, so the intrinsic is safe inside a feature-enabled context.
#[archmage::attune(v1)]
pub(super) fn prefetch_line(target: &u8) {
    _mm_prefetch::<{ _MM_HINT_T0 }>(core::ptr::from_ref(target).cast());
}

/// Pull both lines of the 128-byte tile starting at `target`.
#[archmage::attune(v1)]
pub(super) fn prefetch_tile(target: &[u8]) {
    prefetch_line(&target[0]);
    prefetch_line(&target[64]);
}

/// Whether a fused overwrite of `len` bytes should take the streaming
/// path: the same threshold [`nt_split`] applies, without committing to a
/// peel. Lets a wider entry defer to the AVX2 streaming body past the point
/// where eviction pays.
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[inline]
pub(crate) fn wants_nt_store(len: usize) -> bool {
    len >= NT_STORE_MIN
}

/// Head bytes to store normally so that a non-temporal body starts on a
/// 32-byte boundary, or `None` when this destination should stay temporal.
///
/// `None` covers a destination too small to repay the eviction, and the case
/// where the alignment peel would not be a whole number of `elem_bytes`
/// elements — a kernel may only split a buffer on an element boundary.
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
///
/// A 32-byte `vmovdqu` at an odd multiple of 32 straddles two cache lines,
/// and a multi-row body issues one load and one store per row per vector: a
/// misaligned destination therefore doubles the line traffic of every access
/// but the shared source load. Peeling at most 31 bytes per row group buys
/// the aligned body for the rest of the pass.
/// Rows of a group sit `row_len` apart, so aligning one aligns them all
/// whenever `row_len` is a multiple of 32 — the usual case. The source is
/// left where it falls: it is one access against many, and only the
/// destination is ours to choose.
///
/// The peel is rounded up to a whole number of `elem_bytes` elements, because
/// a kernel may only split a buffer on an element boundary. For an odd
/// destination pointer in a 2-byte field that is unreachable, and the peel is
/// skipped.
#[inline]
pub(super) fn peel_to_align(ptr: *const u8, len: usize, elem_bytes: usize) -> usize {
    let head = ptr.align_offset(32);
    // `align_offset` reports `usize::MAX` only for an unreachable alignment,
    // which cannot happen for a byte pointer; `head >= len` also covers the
    // degenerate case of a peel longer than the row.
    if len < ALIGN_PEEL_MIN || head >= len || !head.is_multiple_of(elem_bytes) {
        0
    } else {
        head
    }
}

/// Realign the calling frame to 64 bytes, so the vector spill slots of the
/// enclosing kernel keep their natural 32- or 64-byte alignment.
///
/// LLVM aligns a vector spill slot beyond the 16-byte ABI stack alignment only
/// in a frame it already realigns. A kernel whose hot loop reloads spilled
/// table registers would otherwise read them at the caller's stack offset, and
/// every reload from a misaligned slot splits a cache line. The escaped
/// 64-byte-aligned local forces that realignment.
///
/// Always inlined: it acts on the frame of the function that calls it, which
/// must be the function holding the loop.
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
#[allow(unsafe_code)]
#[archmage::attune(v3)]
pub(super) unsafe fn store_avx2<const NT: bool>(ptr: *mut u8, value: __m256i) {
    // SAFETY:
    // CPU FEATURES
    // SINCE: the `#[archmage::attune(v3)]` context enables AVX2 for this body.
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
#[allow(unsafe_code)]
#[archmage::attune(v1)]
pub(super) unsafe fn store_sse2<const NT: bool>(ptr: *mut u8, value: __m128i) {
    // SAFETY:
    // CPU FEATURES
    // SINCE: the `#[archmage::attune(v1)]` context enables SSE2 for this body.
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
