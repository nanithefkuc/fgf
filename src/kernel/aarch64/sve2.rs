//! Optional nightly-only `AArch64` `SVE2` and `SVE2-AES` scalable-vector kernels.
//!
//! All kernels are strictly vector-length-agnostic: live vector length (`svcntb()`)
//! and `svwhilelt_*` predicates are computed dynamically per call on the executing
//! thread and NEVER cached in globals, tokens, or prepared structs.

pub mod binary;
pub mod bytes;
pub mod extension;
pub mod gf8;
pub mod prime;

use simdispatch::arch::aarch64::{
    svbool_t, svcntb, svld1_u8, svld1rq_u8, svptrue_b8, svreinterpret_u8_u32, svreinterpret_u8_u64,
    svreinterpret_u32_u8, svreinterpret_u64_u8, svst1_u8, svuint8_t, svuint32_t, svuint64_t,
};

/// Returns the live SVE vector width in bytes on the executing thread (never cached).
#[allow(clippy::cast_possible_truncation)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) fn cntb() -> usize {
    svcntb() as usize
}

/// Loads up to `svcntb()` bytes from `slice[off..]` under predicate `pg`.
///
/// # Safety
/// Caller must ensure `off < slice.len()` and every active byte lane `k` in `pg`
/// satisfies `off + k < slice.len()`.
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn ld_u8(pg: svbool_t, slice: &[u8], off: usize) -> svuint8_t {
    debug_assert!(off < slice.len());
    // SAFETY: SINCE caller guarantees `off < slice.len()` and `pg` enables only byte
    //         offsets `k` with `off + k < slice.len()`, `slice.as_ptr().add(off)` is
    //         in-bounds of `slice` and 1-byte-aligned for `svld1_u8`.
    // THUS:   every active byte load dereferences initialized memory strictly within `slice`.
    unsafe { svld1_u8(pg, slice.as_ptr().add(off)) }
}

/// Stores up to `svcntb()` bytes into `slice[off..]` under predicate `pg`.
///
/// # Safety
/// Caller must ensure `off < slice.len()` and every active byte lane `k` in `pg`
/// satisfies `off + k < slice.len()`.
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn st_u8(pg: svbool_t, slice: &mut [u8], off: usize, val: svuint8_t) {
    debug_assert!(off < slice.len());
    // SAFETY: SINCE caller guarantees `off < slice.len()` and `pg` enables only byte
    //         offsets `k` with `off + k < slice.len()`, `slice.as_mut_ptr().add(off)`
    //         is in-bounds of `slice` and 1-byte-aligned for `svst1_u8`.
    // THUS:   every active byte store writes strictly within `slice`.
    unsafe { svst1_u8(pg, slice.as_mut_ptr().add(off), val) }
}

/// Stores both butterfly halves `(out_lo, out_hi)` into `(low[off..], high[off..])` under `pg`.
///
/// # Safety
/// Caller must ensure `off < low.len().min(high.len())` and every active byte lane `k` in `pg`
/// satisfies `off + k < low.len().min(high.len())`.
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn st_u8_pair(
    pg: svbool_t,
    low: &mut [u8],
    high: &mut [u8],
    off: usize,
    out_lo: svuint8_t,
    out_hi: svuint8_t,
) {
    // SAFETY: SINCE caller guarantees `off < low.len().min(high.len())` and `pg` enables only
    //         in-bounds byte offsets in both slices, both `st_u8` stores are strictly in-bounds.
    // THUS:   neither butterfly slice is written past its valid bounds.
    unsafe {
        st_u8(pg, low, off, out_lo);
        st_u8(pg, high, off, out_hi);
    }
}

/// Loads up to `svcntb() / 4` unaligned little-endian `u32` lanes from `slice[off..]`.
///
/// # Safety
/// Same bounds requirement as [`ld_u8`].
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn ld_u32(pg8: svbool_t, slice: &[u8], off: usize) -> svuint32_t {
    // SAFETY: SINCE `target_endian = "little"` and caller upholds `ld_u8`'s bounds
    //         preconditions on `pg8`, `svld1_u8` loads little-endian byte lanes with
    //         1-byte alignment and `svreinterpret_u32_u8` views them as `u32`.
    // THUS:   arbitrary unaligned `&[u8]` slices load without alignment UB.
    svreinterpret_u32_u8(unsafe { ld_u8(pg8, slice, off) })
}

/// Stores up to `svcntb() / 4` unaligned little-endian `u32` lanes into `slice[off..]`.
///
/// # Safety
/// Same bounds requirement as [`st_u8`].
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn st_u32(pg8: svbool_t, slice: &mut [u8], off: usize, val: svuint32_t) {
    // SAFETY: SINCE `target_endian = "little"` and caller upholds `st_u8`'s bounds
    //         preconditions on `pg8`, `svst1_u8` writes only the active byte lanes
    //         with 1-byte alignment.
    // THUS:   arbitrary unaligned `&mut [u8]` slices store without alignment UB.
    unsafe { st_u8(pg8, slice, off, svreinterpret_u8_u32(val)) };
}

/// Loads up to `svcntb() / 8` unaligned little-endian `u64` lanes from `slice[off..]`.
///
/// # Safety
/// Same bounds requirement as [`ld_u8`].
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn ld_u64(pg8: svbool_t, slice: &[u8], off: usize) -> svuint64_t {
    // SAFETY: SINCE `target_endian = "little"` and caller upholds `ld_u8`'s bounds
    //         preconditions on `pg8`, `svld1_u8` loads little-endian byte lanes with
    //         1-byte alignment and `svreinterpret_u64_u8` views them as `u64`.
    // THUS:   arbitrary unaligned `&[u8]` slices load without alignment UB.
    svreinterpret_u64_u8(unsafe { ld_u8(pg8, slice, off) })
}

/// Stores up to `svcntb() / 8` unaligned little-endian `u64` lanes into `slice[off..]`.
///
/// # Safety
/// Same bounds requirement as [`st_u8`].
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) unsafe fn st_u64(pg8: svbool_t, slice: &mut [u8], off: usize, val: svuint64_t) {
    // SAFETY: SINCE `target_endian = "little"` and caller upholds `st_u8`'s bounds
    //         preconditions on `pg8`, `svst1_u8` writes only the active byte lanes
    //         with 1-byte alignment.
    // THUS:   arbitrary unaligned `&mut [u8]` slices store without alignment UB.
    unsafe { st_u8(pg8, slice, off, svreinterpret_u8_u64(val)) };
}

/// Loads and replicates a 16-byte array across every 128-bit segment of an SVE register.
#[allow(unsafe_code)]
#[target_feature(enable = "sve")]
#[inline]
pub(super) fn ld1rq_u8_arr(arr: &[u8; 16]) -> svuint8_t {
    // SAFETY: SINCE `arr` is `&[u8; 16]`, all 16 bytes are initialized and 1-byte-aligned,
    //         and `svld1rq_u8` with `svptrue_b8()` reads those exact 16 bytes and
    //         replicates them into every 128-bit quadword of the SVE register.
    // THUS:   the 16-byte load is strictly within `arr`.
    unsafe { svld1rq_u8(svptrue_b8(), arr.as_ptr()) }
}
