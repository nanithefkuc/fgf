//! Field-independent byte XOR kernels for `aarch64` SVE2.

use simdispatch::arch::aarch64::{Sve2Token, sveor_u8_x, svwhilelt_b8_u64};

use super::{cntb, ld_u8, ld1rq_u8_arr, st_u8};
use crate::kernel::scalar;

/// `dst ^= src` using predicated VL-agnostic SVE2 byte loops.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn xor_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "bytes::xor_sve2: length mismatch");
    // SAFETY: SINCE `_token: Sve2Token` attests host `sve2` support and `dst.len() == src.len()`,
    //         entering the `#[target_feature(enable = "sve,sve2")]` worker is sound.
    // THUS:   `xor_impl` executes validly over `dst` and `src`.
    #[allow(unsafe_code)]
    unsafe {
        xor_impl(dst, src);
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn xor_impl(dst: &mut [u8], src: &[u8]) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len` and `pg = svwhilelt_b8_u64(off, len)` activates only
        //         lanes `0..(len - off).min(vl)`, `off + k < len = dst.len() = src.len()`.
        // THUS:   every active load/store stays strictly within `dst` and `src`.
        unsafe {
            let d = ld_u8(pg, dst, off);
            let s = ld_u8(pg, src, off);
            st_u8(pg, dst, off, sveor_u8_x(pg, d, s));
        }
        off += vl;
    }
}

/// `dst = a ^ b` using predicated VL-agnostic SVE2 byte loops.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn xor_into_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert_eq!(dst.len(), a.len(), "bytes::xor_into_sve2: dst/a mismatch");
    assert_eq!(dst.len(), b.len(), "bytes::xor_into_sve2: dst/b mismatch");
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `dst.len() == a.len() == b.len()`,
    //         entering the `#[target_feature(enable = "sve,sve2")]` worker is sound.
    // THUS:   `xor_into_impl` executes validly over `dst`, `a`, and `b`.
    #[allow(unsafe_code)]
    unsafe {
        xor_into_impl(dst, a, b);
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn xor_into_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg` enables
        //         only `0..(len - off).min(vl)`, every lane is in-bounds of all three slices.
        // THUS:   every active load/store stays strictly within `dst`, `a`, and `b`.
        unsafe {
            let av = ld_u8(pg, a, off);
            let bv = ld_u8(pg, b, off);
            st_u8(pg, dst, off, sveor_u8_x(pg, av, bv));
        }
        off += vl;
    }
}

/// `dst ^= sum(region[off..off + dst.len()])` holding predicated SVE2 lanes in registers
/// across the source list when `dst.len() <= 256`, streaming per source above that.
///
/// # Panics
/// Panics if any offset plus `dst.len()` overflows or exceeds `region.len()`.
pub fn xor_gather_sve2(_token: Sve2Token, region: &[u8], dst: &mut [u8], offsets: &[u32]) {
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let end = (start as usize)
            .checked_add(live)
            .expect("xor_gather_sve2: offset + length overflows");
        assert!(
            end <= region.len(),
            "xor_gather_sve2: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    if live == 0 || offsets.is_empty() {
        return;
    }
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and every `start + live <= region.len()`,
    //         entering the `#[target_feature(enable = "sve,sve2")]` worker is sound.
    // THUS:   `xor_gather_impl` accesses only validated slices inside `dst` and `region`.
    #[allow(unsafe_code)]
    unsafe {
        xor_gather_impl(region, dst, offsets);
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn xor_gather_impl(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
    let live = dst.len();
    if live > 256 {
        for &start in offsets {
            xor_impl(dst, &region[start as usize..start as usize + live]);
        }
        return;
    }
    let vl = cntb();
    let mut off = 0usize;
    while off < live {
        let pg = svwhilelt_b8_u64(off as u64, live as u64);
        // SAFETY: SINCE `off < live = dst.len()`, each `start + live <= region.len()`, and
        //         `pg` activates only `0..(live - off).min(vl)`, both `dst[off..]` and
        //         `region[start + off..]` are valid initialized ranges for `ld_u8`/`st_u8`.
        // THUS:   every active load/store stays strictly within `dst` and `region`.
        unsafe {
            let mut acc = ld_u8(pg, dst, off);
            for &start in offsets {
                let s = ld_u8(pg, region, start as usize + off);
                acc = sveor_u8_x(pg, acc, s);
            }
            st_u8(pg, dst, off, acc);
        }
        off += vl;
    }
}

/// `dst[i] ^= value_bytes[i % value_bytes.len()]` using predicated SVE2 loops.
///
/// # Panics
/// Panics if `value_bytes` is empty or longer than 16 bytes.
pub fn xor_broadcast_sve2(_token: Sve2Token, dst: &mut [u8], value_bytes: &[u8]) {
    assert!(
        !value_bytes.is_empty() && value_bytes.len() <= 16,
        "xor_broadcast_sve2: value is {} bytes, expected 1..=16",
        value_bytes.len(),
    );
    if !16usize.is_multiple_of(value_bytes.len()) {
        scalar::xor_broadcast_bytes(dst, value_bytes);
        return;
    }
    let mut pattern = [0u8; 16];
    for (byte, slot) in pattern.iter_mut().zip(value_bytes.iter().cycle()) {
        *byte = *slot;
    }
    // SAFETY: SINCE `_token: Sve2Token` attests `sve2` and `pattern` is an initialized
    //         16-byte stack array, entering `xor_broadcast_impl` is sound.
    // THUS:   the predicated loop operates safely over `dst`.
    #[allow(unsafe_code)]
    unsafe {
        xor_broadcast_impl(dst, &pattern);
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "sve,sve2")]
fn xor_broadcast_impl(dst: &mut [u8], pattern: &[u8; 16]) {
    let pat = ld1rq_u8_arr(pattern);
    let len = dst.len();
    let vl = cntb();
    let mut off = 0usize;
    while off < len {
        let pg = svwhilelt_b8_u64(off as u64, len as u64);
        // SAFETY: SINCE `off < len = dst.len()` and `pg` activates only `0..(len - off).min(vl)`,
        //         `ld_u8` and `st_u8` stay strictly within `dst`.
        // THUS:   every active lane reads and writes initialized memory inside `dst`.
        unsafe {
            let d = ld_u8(pg, dst, off);
            st_u8(pg, dst, off, sveor_u8_x(pg, d, pat));
        }
        off += vl;
    }
}
