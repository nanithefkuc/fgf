//! Many sources into one destination over 64-byte lanes.
//!
//! Mirrors the GFNI gather at 64-byte lanes with `VGF2P8AFFINEQB`: the
//! destination tile stays in registers across every source.

use super::super::check_gather;
use super::{bfactor_avx512, bmul_avx512, brem_avx512, brem_avx512_half};
use crate::kernel::gf8::Coeffs;
use crate::kernel::routing::GATHER_PEEL_MIN;

// ---------------------------------------------------------------------------
// Gather: many sources into one destination.
// ---------------------------------------------------------------------------

/// Many sources into one destination, register-blocked over 256-byte tiles.
///
/// The destination tile stays in registers across every source, so it is
/// read and written once per tile, not once per source.
///
/// # Panics
/// Panics unless `srcs.len() == coeffs.len()` and every source matches `dst`
/// in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gather_avx512(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("mul_add_gather_avx512", dst, coeffs.count(), srcs);
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    // Head bytes run through the single-source seam until the destination
    // is 64-byte aligned; the sources share the destination's alignment in
    // every dispatched shape.
    let head = dst.as_ptr().align_offset(64);
    let head = if head == usize::MAX || head >= dst.len() || dst.len() < GATHER_PEEL_MIN {
        0
    } else {
        head
    };
    if head > 0 {
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            brem_avx512(&mut dst[..head], coeffs.resolved(k), &src[..head]);
        }
    }
    let (dhead, dtile) = dst.split_at_mut(head);
    let _ = dhead;
    gather_tiles(dtile, coeffs, srcs, head);
    let tile = dtile.len() / 256 * 256;
    gather_remainder(&mut dtile[tile..], coeffs, srcs, head + tile);
}

/// The main register-blocked tile loop: four 64-byte accumulators over whole
/// tiles, every source folded in before the destination stores.
#[archmage::attune(v4x, import_intrinsics)]
fn gather_tiles(dst: &mut [u8], coeffs: &(impl Coeffs + ?Sized), srcs: &[&[u8]], base: usize) {
    let mut offset = base;
    for dtile in dst.chunks_exact_mut(256) {
        let (dl, _) = dtile.as_chunks_mut::<64>();
        // `offset + 256 <= dst.len() <= every src.len()` (asserted by the
        // entry), so each accumulator load stays inside `dst`.
        let mut acc = [
            _mm512_loadu_si512(&dl[0]),
            _mm512_loadu_si512(&dl[1]),
            _mm512_loadu_si512(&dl[2]),
            _mm512_loadu_si512(&dl[3]),
        ];
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            let factor = bfactor_avx512(coeffs.affine(k));
            let (sl, _) = src[offset..offset + 256].as_chunks::<64>();
            let x0 = _mm512_loadu_si512(&sl[0]);
            let x1 = _mm512_loadu_si512(&sl[1]);
            let x2 = _mm512_loadu_si512(&sl[2]);
            let x3 = _mm512_loadu_si512(&sl[3]);
            acc[0] = _mm512_xor_si512(acc[0], bmul_avx512(x0, factor));
            acc[1] = _mm512_xor_si512(acc[1], bmul_avx512(x1, factor));
            acc[2] = _mm512_xor_si512(acc[2], bmul_avx512(x2, factor));
            acc[3] = _mm512_xor_si512(acc[3], bmul_avx512(x3, factor));
        }
        _mm512_storeu_si512(&mut dl[0], acc[0]);
        _mm512_storeu_si512(&mut dl[1], acc[1]);
        _mm512_storeu_si512(&mut dl[2], acc[2]);
        _mm512_storeu_si512(&mut dl[3], acc[3]);
        offset += 256;
    }
}

/// Register-blocked gather remainder over what the 256-byte tile loop did not
/// cover: `128 B` (two ZMM), `64 B` (one ZMM), `32 B` (one YMM), `16 B` (one
/// XMM), and a `< 16 B` tail.
#[archmage::attune(v4x, import_intrinsics)]
fn gather_remainder(dst: &mut [u8], coeffs: &(impl Coeffs + ?Sized), srcs: &[&[u8]], tail: usize) {
    if dst.is_empty() {
        return;
    }
    let mut offset = tail;
    let rest = if dst.len() >= 128 {
        let (block, after) = dst.split_at_mut(128);
        let (dl, _) = block.as_chunks_mut::<64>();
        let mut a0 = _mm512_loadu_si512(&dl[0]);
        let mut a1 = _mm512_loadu_si512(&dl[1]);
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            let factor = bfactor_avx512(coeffs.affine(k));
            let (sl, _) = src[offset..offset + 128].as_chunks::<64>();
            let x0 = _mm512_loadu_si512(&sl[0]);
            let x1 = _mm512_loadu_si512(&sl[1]);
            a0 = _mm512_xor_si512(a0, bmul_avx512(x0, factor));
            a1 = _mm512_xor_si512(a1, bmul_avx512(x1, factor));
        }
        _mm512_storeu_si512(&mut dl[0], a0);
        _mm512_storeu_si512(&mut dl[1], a1);
        offset += 128;
        after
    } else {
        dst
    };
    let rest = if rest.len() >= 64 {
        let (lane, after) = rest.split_at_mut(64);
        let d: &mut [u8; 64] = lane.try_into().expect("64-byte lane");
        let mut acc = _mm512_loadu_si512(&*d);
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            let factor = bfactor_avx512(coeffs.affine(k));
            let s: &[u8; 64] = src[offset..offset + 64].try_into().expect("64-byte lane");
            acc = _mm512_xor_si512(acc, bmul_avx512(_mm512_loadu_si512(s), factor));
        }
        _mm512_storeu_si512(d, acc);
        offset += 64;
        after
    } else {
        rest
    };
    let rest = if rest.len() >= 32 {
        let (lane, after) = rest.split_at_mut(32);
        let d: &mut [u8; 32] = lane.try_into().expect("32-byte lane");
        let mut acc = _mm256_loadu_si256(&*d);
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            let factor = _mm256_set1_epi64x(coeffs.affine(k).cast_signed());
            let s: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            acc = _mm256_xor_si256(
                acc,
                _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(s), factor),
            );
        }
        _mm256_storeu_si256(d, acc);
        offset += 32;
        after
    } else {
        rest
    };
    let rest = if rest.len() >= 16 {
        let (lane, after) = rest.split_at_mut(16);
        let d: &mut [u8; 16] = lane.try_into().expect("16-byte lane");
        let mut acc = _mm_loadu_si128(&*d);
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            let factor = _mm_set1_epi64x(coeffs.affine(k).cast_signed());
            let s: &[u8; 16] = src[offset..offset + 16].try_into().expect("16-byte lane");
            acc = _mm_xor_si128(
                acc,
                _mm_gf2p8affine_epi64_epi8::<0>(_mm_loadu_si128(s), factor),
            );
        }
        _mm_storeu_si128(d, acc);
        offset += 16;
        after
    } else {
        rest
    };
    if !rest.is_empty() {
        for (k, &src) in (0..coeffs.count()).zip(srcs) {
            brem_avx512_half(rest, coeffs.resolved(k), &src[offset..]);
        }
    }
}
