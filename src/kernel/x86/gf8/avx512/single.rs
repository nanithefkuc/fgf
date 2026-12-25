//! AVX-512 affine single-buffer GF(2^8) kernels (`VGF2P8AFFINEQB`, 64-byte
//! lanes).
//!
//! Each kernel folds its coefficient in with the const-derived per-8-byte
//! affine map of its polynomial. The immediate is the XOR constant, so `<0>`
//! selects the pure linear map; the factor replicates one 64-bit map qword to
//! all eight 64-bit lanes, one map per 8-byte group.
//!
//! Every entry is a safe [`archmage`] capability-token function over
//! reference-based intrinsics, mirroring the AVX2 affine bodies in
//! [`super::super::gfni`] lane-for-lane at 64 bytes with the same four-chain
//! unroll. Sub-64-byte slices, head peels, and trailing remainders run through
//! non-overlapping register-only `32 -> 16 -> 8 -> 4 -> 2 -> 1` helpers
//! without stack staging.
//!
//! The kernels dispatch on the `V4x` tier under the `simd512` feature and
//! stay reachable through the `internals` facade for differential tests and
//! measurement on AVX-512 hardware. `mul_into` keeps ordinary stores: the
//! streaming-store policy needs its own 64-byte alignment proof and
//! measurement before it lands here.

use super::super::{BodySite, EntryBody};
use super::{bfactor_avx512, bmul_avx512, peel_avx512};
use crate::kernel::gf8::Prepared;

/// Non-overlapping register-only `dst ^= coeff * src` for sub-64-byte slices.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn mul_add_sub64_avx512(dst: &mut [u8], factor: core::arch::x86_64::__m512i, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert!(dst.len() < 64);
    let factor256 = _mm512_castsi512_si256(factor);
    let (d32, dst) = dst.as_chunks_mut::<32>();
    let (s32, src) = src.as_chunks::<32>();
    if let (Some(d), Some(s)) = (d32.first_mut(), s32.first()) {
        let dv = _mm256_loadu_si256(&*d);
        let sv = _mm256_loadu_si256(s);
        let rv = _mm256_xor_si256(dv, _mm256_gf2p8affine_epi64_epi8::<0>(sv, factor256));
        _mm256_storeu_si256(d, rv);
    }
    let factor128 = _mm512_castsi512_si128(factor);
    let (d16, dst) = dst.as_chunks_mut::<16>();
    let (s16, src) = src.as_chunks::<16>();
    if let (Some(d), Some(s)) = (d16.first_mut(), s16.first()) {
        let dv = _mm_loadu_si128(&*d);
        let sv = _mm_loadu_si128(s);
        let rv = _mm_xor_si128(dv, _mm_gf2p8affine_epi64_epi8::<0>(sv, factor128));
        _mm_storeu_si128(d, rv);
    }
    let (d8, dst) = dst.as_chunks_mut::<8>();
    let (s8, src) = src.as_chunks::<8>();
    if let (Some(d), Some(s)) = (d8.first_mut(), s8.first()) {
        let dv = _mm_cvtsi64_si128(i64::from_le_bytes(*d));
        let sv = _mm_cvtsi64_si128(i64::from_le_bytes(*s));
        let rv = _mm_xor_si128(dv, _mm_gf2p8affine_epi64_epi8::<0>(sv, factor128));
        *d = _mm_cvtsi128_si64(rv).to_le_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    let (s4, src) = src.as_chunks::<4>();
    if let (Some(d), Some(s)) = (d4.first_mut(), s4.first()) {
        let dv = _mm_cvtsi32_si128(i32::from_le_bytes(*d));
        let sv = _mm_cvtsi32_si128(i32::from_le_bytes(*s));
        let rv = _mm_xor_si128(dv, _mm_gf2p8affine_epi64_epi8::<0>(sv, factor128));
        *d = _mm_cvtsi128_si32(rv).to_le_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    let (s2, src) = src.as_chunks::<2>();
    if let (Some(d), Some(s)) = (d2.first_mut(), s2.first()) {
        let dv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*d)));
        let sv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*s)));
        let rv = _mm_xor_si128(dv, _mm_gf2p8affine_epi64_epi8::<0>(sv, factor128));
        let [b0, b1, ..] = _mm_cvtsi128_si32(rv).to_le_bytes();
        *d = [b0, b1];
    }
    if let (Some(d), Some(s)) = (dst.first_mut(), src.first()) {
        let sv = _mm_cvtsi32_si128(i32::from(*s));
        let rv = _mm_gf2p8affine_epi64_epi8::<0>(sv, factor128);
        let [b0, ..] = _mm_cvtsi128_si32(rv).to_le_bytes();
        *d ^= b0;
    }
}

/// Non-overlapping register-only `dst = coeff * dst` for sub-64-byte slices.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn mul_assign_sub64_avx512(dst: &mut [u8], factor: core::arch::x86_64::__m512i) {
    debug_assert!(dst.len() < 64);
    let factor256 = _mm512_castsi512_si256(factor);
    let (d32, dst) = dst.as_chunks_mut::<32>();
    if let Some(d) = d32.first_mut() {
        let dv = _mm256_loadu_si256(&*d);
        _mm256_storeu_si256(d, _mm256_gf2p8affine_epi64_epi8::<0>(dv, factor256));
    }
    let factor128 = _mm512_castsi512_si128(factor);
    let (d16, dst) = dst.as_chunks_mut::<16>();
    if let Some(d) = d16.first_mut() {
        let dv = _mm_loadu_si128(&*d);
        _mm_storeu_si128(d, _mm_gf2p8affine_epi64_epi8::<0>(dv, factor128));
    }
    let (d8, dst) = dst.as_chunks_mut::<8>();
    if let Some(d) = d8.first_mut() {
        let dv = _mm_cvtsi64_si128(i64::from_le_bytes(*d));
        *d = _mm_cvtsi128_si64(_mm_gf2p8affine_epi64_epi8::<0>(dv, factor128)).to_le_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    if let Some(d) = d4.first_mut() {
        let dv = _mm_cvtsi32_si128(i32::from_le_bytes(*d));
        *d = _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(dv, factor128)).to_le_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    if let Some(d) = d2.first_mut() {
        let dv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*d)));
        let [b0, b1, ..] =
            _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(dv, factor128)).to_le_bytes();
        *d = [b0, b1];
    }
    if let Some(d) = dst.first_mut() {
        let dv = _mm_cvtsi32_si128(i32::from(*d));
        let [b0, ..] =
            _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(dv, factor128)).to_le_bytes();
        *d = b0;
    }
}

/// Non-overlapping register-only `dst = coeff * src` for sub-64-byte slices.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn mul_into_sub64_avx512(dst: &mut [u8], factor: core::arch::x86_64::__m512i, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert!(dst.len() < 64);
    let factor256 = _mm512_castsi512_si256(factor);
    let (d32, dst) = dst.as_chunks_mut::<32>();
    let (s32, src) = src.as_chunks::<32>();
    if let (Some(d), Some(s)) = (d32.first_mut(), s32.first()) {
        let sv = _mm256_loadu_si256(s);
        _mm256_storeu_si256(d, _mm256_gf2p8affine_epi64_epi8::<0>(sv, factor256));
    }
    let factor128 = _mm512_castsi512_si128(factor);
    let (d16, dst) = dst.as_chunks_mut::<16>();
    let (s16, src) = src.as_chunks::<16>();
    if let (Some(d), Some(s)) = (d16.first_mut(), s16.first()) {
        let sv = _mm_loadu_si128(s);
        _mm_storeu_si128(d, _mm_gf2p8affine_epi64_epi8::<0>(sv, factor128));
    }
    let (d8, dst) = dst.as_chunks_mut::<8>();
    let (s8, src) = src.as_chunks::<8>();
    if let (Some(d), Some(s)) = (d8.first_mut(), s8.first()) {
        let sv = _mm_cvtsi64_si128(i64::from_le_bytes(*s));
        *d = _mm_cvtsi128_si64(_mm_gf2p8affine_epi64_epi8::<0>(sv, factor128)).to_le_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    let (s4, src) = src.as_chunks::<4>();
    if let (Some(d), Some(s)) = (d4.first_mut(), s4.first()) {
        let sv = _mm_cvtsi32_si128(i32::from_le_bytes(*s));
        *d = _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(sv, factor128)).to_le_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    let (s2, src) = src.as_chunks::<2>();
    if let (Some(d), Some(s)) = (d2.first_mut(), s2.first()) {
        let sv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*s)));
        let [b0, b1, ..] =
            _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(sv, factor128)).to_le_bytes();
        *d = [b0, b1];
    }
    if let (Some(d), Some(s)) = (dst.first_mut(), src.first()) {
        let sv = _mm_cvtsi32_si128(i32::from(*s));
        let [b0, ..] =
            _mm_cvtsi128_si32(_mm_gf2p8affine_epi64_epi8::<0>(sv, factor128)).to_le_bytes();
        *d = b0;
    }
}

/// Safe register-only `dst ^= coeff * src` for sub-64-byte slices.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
pub(super) fn mul_add_small_avx512(dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    if dst.is_empty() {
        return;
    }
    mul_add_sub64_avx512(dst, bfactor_avx512(coeff.affine), src);
}

/// `dst ^= coeff * src` using `VGF2P8AFFINEQB` over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4xToken, dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_add_avx512: dst and src differ in length"
    );
    mul_add_avx512_raw(token, dst, coeff.affine, src);
}

/// `dst ^= coeff * src` using `VGF2P8AFFINEQB` over 64-byte lanes from a raw
/// affine map qword.
///
/// Caller guarantees `dst.len() == src.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn mul_add_avx512_raw(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    affine: u64,
    src: &[u8],
) {
    debug_assert_eq!(
        dst.len(),
        src.len(),
        "mul_add_avx512_raw: dst and src differ in length"
    );
    mul_add_avx512_impl::<EntryBody>(dst, affine, src);
}

/// The affine `mul_add` body over equal-length slices, instantiated per
/// [`BodySite`]: [`EntryBody`] for the entry, [`PeelBody`] for the blocked
/// kernels' remainder seam `brem_avx512`.
///
/// Four independent multiply chains per tile cover the multiplier latency,
/// as in the AVX2 form. Sub-64-byte slices, head peels, and trailing
/// remainders use non-overlapping register-only `32 -> 16 -> 8 -> 4 -> 2 -> 1`
/// arithmetic without stack staging or overlapping masked stores.
#[archmage::attune(v4x, import_intrinsics)]
pub(super) fn mul_add_avx512_impl<S: BodySite>(dst: &mut [u8], affine: u64, src: &[u8]) {
    let orig_len = dst.len();
    if orig_len == 0 {
        return;
    }
    let factor = bfactor_avx512(affine);
    if orig_len < 64 {
        mul_add_sub64_avx512(dst, factor, src);
        return;
    }

    let head = peel_avx512(dst.as_ptr(), orig_len);
    let (dst_head, body_dst) = dst.split_at_mut(head);
    let (src_head, body_src) = src.split_at(head);
    if !dst_head.is_empty() {
        mul_add_sub64_avx512(dst_head, factor, src_head);
    }

    // Four independent multiply chains per iteration. A single destination
    // AXPY is latency-bound on `VGF2P8AFFINEQB`, and the unroll is what
    // covers it.
    let (dst_tiles, dst_mid) = body_dst.as_chunks_mut::<256>();
    let (src_tiles, src_mid) = body_src.as_chunks::<256>();
    for (dtile, stile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (d, _) = dtile.as_chunks_mut::<64>();
        let (s, _) = stile.as_chunks::<64>();
        let x0 = _mm512_loadu_si512(&s[0]);
        let x1 = _mm512_loadu_si512(&s[1]);
        let x2 = _mm512_loadu_si512(&s[2]);
        let x3 = _mm512_loadu_si512(&s[3]);
        let d0 = _mm512_loadu_si512(&d[0]);
        let d1 = _mm512_loadu_si512(&d[1]);
        let d2 = _mm512_loadu_si512(&d[2]);
        let d3 = _mm512_loadu_si512(&d[3]);
        let r0 = _mm512_xor_si512(d0, bmul_avx512(x0, factor));
        let r1 = _mm512_xor_si512(d1, bmul_avx512(x1, factor));
        let r2 = _mm512_xor_si512(d2, bmul_avx512(x2, factor));
        let r3 = _mm512_xor_si512(d3, bmul_avx512(x3, factor));
        _mm512_storeu_si512(&mut d[0], r0);
        _mm512_storeu_si512(&mut d[1], r1);
        _mm512_storeu_si512(&mut d[2], r2);
        _mm512_storeu_si512(&mut d[3], r3);
    }

    let (dst_lanes, dst_rest) = dst_mid.as_chunks_mut::<64>();
    let (src_lanes, src_rest) = src_mid.as_chunks::<64>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(slane);
        let d = _mm512_loadu_si512(dlane);
        let r = _mm512_xor_si512(d, bmul_avx512(x, factor));
        _mm512_storeu_si512(dlane, r);
    }

    if !dst_rest.is_empty() {
        mul_add_sub64_avx512(dst_rest, factor, src_rest);
    }
}

/// `dst = coeff * dst` using `VGF2P8AFFINEQB` over 64-byte lanes.
///
/// Sub-64-byte slices, head peels, and trailing remainders use non-overlapping
/// register-only `32 -> 16 -> 8 -> 4 -> 2 -> 1` arithmetic without stack
/// staging or overlapping masked stores.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], coeff: Prepared) {
    let orig_len = dst.len();
    if orig_len == 0 {
        return;
    }
    let factor = bfactor_avx512(coeff.affine);
    if orig_len < 64 {
        mul_assign_sub64_avx512(dst, factor);
        return;
    }
    let head = peel_avx512(dst.as_ptr(), orig_len);
    let (dst_head, body_dst) = dst.split_at_mut(head);
    if !dst_head.is_empty() {
        mul_assign_sub64_avx512(dst_head, factor);
    }

    // Four lanes per tile cut loop overhead against the single-accumulator
    // form.
    let (tiles, rest) = body_dst.as_chunks_mut::<256>();
    for tile in tiles {
        let (d, _) = tile.as_chunks_mut::<64>();
        let d0 = _mm512_loadu_si512(&d[0]);
        let d1 = _mm512_loadu_si512(&d[1]);
        let d2 = _mm512_loadu_si512(&d[2]);
        let d3 = _mm512_loadu_si512(&d[3]);
        _mm512_storeu_si512(&mut d[0], bmul_avx512(d0, factor));
        _mm512_storeu_si512(&mut d[1], bmul_avx512(d1, factor));
        _mm512_storeu_si512(&mut d[2], bmul_avx512(d2, factor));
        _mm512_storeu_si512(&mut d[3], bmul_avx512(d3, factor));
    }
    let (lanes, tail) = rest.as_chunks_mut::<64>();
    for lane in lanes {
        let d = _mm512_loadu_si512(&*lane);
        _mm512_storeu_si512(lane, bmul_avx512(d, factor));
    }

    if !tail.is_empty() {
        mul_assign_sub64_avx512(tail, factor);
    }
}

/// `dst = coeff * src` using `VGF2P8AFFINEQB` over 64-byte lanes.
///
/// Fused out-of-place multiply: one pass, one read of `src` and one write of
/// `dst`, versus the copy-then-scale pair the trait default runs. Sub-64-byte
/// slices use non-overlapping register-only `32 -> 16 -> 8 -> 4 -> 2 -> 1`
/// arithmetic without stack staging; slices of at least 64 bytes use
/// unblended overlapping 64-byte head/tail writes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_into_avx512: dst and src differ in length"
    );
    let orig_len = dst.len();
    if orig_len == 0 {
        return;
    }
    let factor = bfactor_avx512(coeff.affine);
    if orig_len < 64 {
        mul_into_sub64_avx512(dst, factor, src);
        return;
    }
    let head = peel_avx512(dst.as_ptr(), orig_len);
    if head > 0 {
        let s_slice: &[u8; 64] = src[..64].try_into().expect("64-byte head");
        let d_mut: &mut [u8; 64] = (&mut dst[..64]).try_into().expect("64-byte head");
        _mm512_storeu_si512(d_mut, bmul_avx512(_mm512_loadu_si512(s_slice), factor));
    }

    let tail_len = {
        let body_dst = &mut dst[head..];
        let body_src = &src[head..];

        // Four independent multiply chains, as in the AXPY: with no destination
        // read there is even less other work to hide the multiplier latency
        // behind. The cursor walks whole tiles so the prefetch can name the lines
        // ahead of it: one `prefetch_tile` per 128-byte half of the 256-byte
        // tile.
        let prefetch = crate::kernel::x86::prefetch_dst(body_dst, false);
        let tiles = body_dst.len() / 256 * 256;
        let (mut drest, dst_mid) = body_dst.split_at_mut(tiles);
        let (mut srest, src_mid) = body_src.split_at(tiles);
        while !drest.is_empty() {
            if prefetch && drest.len() >= crate::kernel::x86::PREFETCH_AHEAD + 256 {
                crate::kernel::x86::prefetch_tile(&drest[crate::kernel::x86::PREFETCH_AHEAD..]);
                crate::kernel::x86::prefetch_tile(
                    &drest[crate::kernel::x86::PREFETCH_AHEAD + 128..],
                );
            }
            let (dtile, dnext) = drest.split_at_mut(256);
            let (stile, snext) = srest.split_at(256);
            let (d, _) = dtile.as_chunks_mut::<64>();
            let (s, _) = stile.as_chunks::<64>();
            let x0 = _mm512_loadu_si512(&s[0]);
            let x1 = _mm512_loadu_si512(&s[1]);
            let x2 = _mm512_loadu_si512(&s[2]);
            let x3 = _mm512_loadu_si512(&s[3]);
            _mm512_storeu_si512(&mut d[0], bmul_avx512(x0, factor));
            _mm512_storeu_si512(&mut d[1], bmul_avx512(x1, factor));
            _mm512_storeu_si512(&mut d[2], bmul_avx512(x2, factor));
            _mm512_storeu_si512(&mut d[3], bmul_avx512(x3, factor));
            drest = dnext;
            srest = snext;
        }
        let (dst_lanes, dst_rest) = dst_mid.as_chunks_mut::<64>();
        let (src_lanes, src_rest) = src_mid.as_chunks::<64>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let x = _mm512_loadu_si512(slane);
            _mm512_storeu_si512(dlane, bmul_avx512(x, factor));
        }
        let _ = src_rest;
        dst_rest.len()
    };

    if tail_len > 0 {
        let start = orig_len - 64;
        let s_slice: &[u8; 64] = src[start..].try_into().expect("64-byte tail");
        let d_mut: &mut [u8; 64] = (&mut dst[start..]).try_into().expect("64-byte tail");
        _mm512_storeu_si512(d_mut, bmul_avx512(_mm512_loadu_si512(s_slice), factor));
    }
}
