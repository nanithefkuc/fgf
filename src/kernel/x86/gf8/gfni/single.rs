//! Single-buffer GF(2^8) AXPY kernels.
//!
//! `GF2P8MULB` is a native `GF(2)[x] / 0x11B` multiply across 32 byte lanes,
//! so an AES-native coefficient is nothing but a broadcast byte;
//! `VGF2P8AFFINEQB` applies an arbitrary 8x8 GF(2) map per lane and so serves
//! every other encoding. Both are pipelined but not single-cycle, which
//! shapes every loop here: four independent multiply chains stay in flight to
//! cover the latency. The `NATIVE` const selects the instruction at compile
//! time, so each selection monomorphizes to one multiply with the same unroll
//! and the same lane descent.
//!
//! Every entry is a safe [`archmage`] capability-token function over
//! reference-based intrinsics. The fused `mul_into` bodies keep the
//! non-temporal store residue in [`archmage::attune`] helpers, the one unsafe
//! dependency this family retains.

use super::super::{BodySite, EntryBody};
use super::{bfactor_gfni, bmul_gfni, bmul_gfni_half};
use crate::kernel::gf8::Prepared;
use crate::kernel::routing::HALF_LANE_PEEL_MIN;

/// `dst ^= coeff * src` over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gfni<const NATIVE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Prepared,
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_add_gfni: dst and src differ in length"
    );
    let factor_word = if NATIVE {
        u64::from(coeff.byte())
    } else {
        coeff.affine
    };
    mul_add_gfni_raw::<NATIVE>(token, dst, factor_word, src);
}

/// `dst ^= coeff * src` over 32-byte lanes from a raw factor word (`raw` byte
/// when `NATIVE`, affine map qword otherwise).
///
/// Caller guarantees `dst.len() == src.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn mul_add_gfni_raw<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    factor_word: u64,
    src: &[u8],
) {
    debug_assert_eq!(
        dst.len(),
        src.len(),
        "mul_add_gfni_raw: dst and src differ in length"
    );
    // The network-payload half-lane case pays for one narrow head: its
    // remaining AVX2 stores then avoid split cache lines. The aligned path
    // hands its slices to the body untouched.
    if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        let factor_half = _mm256_castsi256_si128(bfactor_gfni_raw::<NATIVE>(factor_word));
        let (d, _) = dst[..16].as_chunks_mut::<16>();
        let (s, _) = src[..16].as_chunks::<16>();
        let x = _mm_loadu_si128(&s[0]);
        let d0 = _mm_loadu_si128(&d[0]);
        _mm_storeu_si128(
            &mut d[0],
            _mm_xor_si128(d0, bmul_gfni_half::<NATIVE>(x, factor_half)),
        );
        mul_add_gfni_impl::<NATIVE, EntryBody>(&mut dst[16..], factor_word, &src[16..]);
    } else {
        mul_add_gfni_impl::<NATIVE, EntryBody>(dst, factor_word, src);
    }
}

/// Broadcast a raw factor word (`raw` byte when `NATIVE`, affine map qword
/// otherwise) into a 256-bit multiply factor.
#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn bfactor_gfni_raw<const NATIVE: bool>(factor_word: u64) -> core::arch::x86_64::__m256i {
    if NATIVE {
        _mm256_set1_epi8(factor_word.to_le_bytes()[0].cast_signed())
    } else {
        _mm256_set1_epi64x(factor_word.cast_signed())
    }
}

/// Register-only `dst ^= coeff * src` for sub-16-byte slices.
#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn mul_add_sub16_gfni<const NATIVE: bool>(
    dst: &mut [u8],
    factor_half: core::arch::x86_64::__m128i,
    src: &[u8],
) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert!(dst.len() < 16);
    let (d8, dst) = dst.as_chunks_mut::<8>();
    let (s8, src) = src.as_chunks::<8>();
    if let (Some(d), Some(s)) = (d8.first_mut(), s8.first()) {
        let dv = _mm_cvtsi64_si128(i64::from_le_bytes(*d));
        let sv = _mm_cvtsi64_si128(i64::from_le_bytes(*s));
        let rv = _mm_xor_si128(dv, bmul_gfni_half::<NATIVE>(sv, factor_half));
        *d = _mm_cvtsi128_si64(rv).to_le_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    let (s4, src) = src.as_chunks::<4>();
    if let (Some(d), Some(s)) = (d4.first_mut(), s4.first()) {
        let dv = _mm_cvtsi32_si128(i32::from_le_bytes(*d));
        let sv = _mm_cvtsi32_si128(i32::from_le_bytes(*s));
        let rv = _mm_xor_si128(dv, bmul_gfni_half::<NATIVE>(sv, factor_half));
        *d = _mm_cvtsi128_si32(rv).to_le_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    let (s2, src) = src.as_chunks::<2>();
    if let (Some(d), Some(s)) = (d2.first_mut(), s2.first()) {
        let dv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*d)));
        let sv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*s)));
        let rv = _mm_xor_si128(dv, bmul_gfni_half::<NATIVE>(sv, factor_half));
        let [b0, b1, ..] = _mm_cvtsi128_si32(rv).to_le_bytes();
        *d = [b0, b1];
    }
    if let (Some(d), Some(s)) = (dst.first_mut(), src.first()) {
        let sv = _mm_cvtsi32_si128(i32::from(*s));
        let rv = bmul_gfni_half::<NATIVE>(sv, factor_half);
        let [b0, ..] = _mm_cvtsi128_si32(rv).to_le_bytes();
        *d ^= b0;
    }
}

/// Register-only `dst = coeff * dst` for sub-16-byte slices.
#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn mul_assign_sub16_gfni<const NATIVE: bool>(
    dst: &mut [u8],
    factor_half: core::arch::x86_64::__m128i,
) {
    debug_assert!(dst.len() < 16);
    let (d8, dst) = dst.as_chunks_mut::<8>();
    if let Some(d) = d8.first_mut() {
        let dv = _mm_cvtsi64_si128(i64::from_le_bytes(*d));
        *d = _mm_cvtsi128_si64(bmul_gfni_half::<NATIVE>(dv, factor_half)).to_le_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    if let Some(d) = d4.first_mut() {
        let dv = _mm_cvtsi32_si128(i32::from_le_bytes(*d));
        *d = _mm_cvtsi128_si32(bmul_gfni_half::<NATIVE>(dv, factor_half)).to_le_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    if let Some(d) = d2.first_mut() {
        let dv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*d)));
        let [b0, b1, ..] =
            _mm_cvtsi128_si32(bmul_gfni_half::<NATIVE>(dv, factor_half)).to_le_bytes();
        *d = [b0, b1];
    }
    if let Some(d) = dst.first_mut() {
        let dv = _mm_cvtsi32_si128(i32::from(*d));
        let [b0, ..] = _mm_cvtsi128_si32(bmul_gfni_half::<NATIVE>(dv, factor_half)).to_le_bytes();
        *d = b0;
    }
}

/// Register-only `dst = coeff * src` for sub-16-byte slices.
#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn mul_into_sub16_gfni<const NATIVE: bool>(
    dst: &mut [u8],
    factor_half: core::arch::x86_64::__m128i,
    src: &[u8],
) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert!(dst.len() < 16);
    let (d8, dst) = dst.as_chunks_mut::<8>();
    let (s8, src) = src.as_chunks::<8>();
    if let (Some(d), Some(s)) = (d8.first_mut(), s8.first()) {
        let sv = _mm_cvtsi64_si128(i64::from_le_bytes(*s));
        *d = _mm_cvtsi128_si64(bmul_gfni_half::<NATIVE>(sv, factor_half)).to_le_bytes();
    }
    let (d4, dst) = dst.as_chunks_mut::<4>();
    let (s4, src) = src.as_chunks::<4>();
    if let (Some(d), Some(s)) = (d4.first_mut(), s4.first()) {
        let sv = _mm_cvtsi32_si128(i32::from_le_bytes(*s));
        *d = _mm_cvtsi128_si32(bmul_gfni_half::<NATIVE>(sv, factor_half)).to_le_bytes();
    }
    let (d2, dst) = dst.as_chunks_mut::<2>();
    let (s2, src) = src.as_chunks::<2>();
    if let (Some(d), Some(s)) = (d2.first_mut(), s2.first()) {
        let sv = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*s)));
        let [b0, b1, ..] =
            _mm_cvtsi128_si32(bmul_gfni_half::<NATIVE>(sv, factor_half)).to_le_bytes();
        *d = [b0, b1];
    }
    if let (Some(d), Some(s)) = (dst.first_mut(), src.first()) {
        let sv = _mm_cvtsi32_si128(i32::from(*s));
        let [b0, ..] = _mm_cvtsi128_si32(bmul_gfni_half::<NATIVE>(sv, factor_half)).to_le_bytes();
        *d = b0;
    }
}

/// The `mul_add` body over equal-length slices, instantiated per [`BodySite`]:
/// [`EntryBody`] for this file's entry, [`super::PeelBody`] for the blocked
/// kernels' remainder seam `brem_gfni` and the 512-bit entries' peels.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86::gf8) fn mul_add_gfni_impl<const NATIVE: bool, S: BodySite>(
    dst: &mut [u8],
    factor_word: u64,
    src: &[u8],
) {
    let factor = bfactor_gfni_raw::<NATIVE>(factor_word);
    let factor_half = _mm256_castsi256_si128(factor);

    // Four independent multiply chains per iteration. A single destination
    // AXPY is latency-bound on the multiply, and the unroll is what covers
    // it.
    let (dst_tiles, dst_mid) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_mid) = src.as_chunks::<128>();
    for (dtile, stile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (d, _) = dtile.as_chunks_mut::<32>();
        let (s, _) = stile.as_chunks::<32>();
        let x0 = _mm256_loadu_si256(&s[0]);
        let x1 = _mm256_loadu_si256(&s[1]);
        let x2 = _mm256_loadu_si256(&s[2]);
        let x3 = _mm256_loadu_si256(&s[3]);
        let d0 = _mm256_loadu_si256(&d[0]);
        let d1 = _mm256_loadu_si256(&d[1]);
        let d2 = _mm256_loadu_si256(&d[2]);
        let d3 = _mm256_loadu_si256(&d[3]);
        let r0 = _mm256_xor_si256(d0, bmul_gfni::<NATIVE>(x0, factor));
        let r1 = _mm256_xor_si256(d1, bmul_gfni::<NATIVE>(x1, factor));
        let r2 = _mm256_xor_si256(d2, bmul_gfni::<NATIVE>(x2, factor));
        let r3 = _mm256_xor_si256(d3, bmul_gfni::<NATIVE>(x3, factor));
        _mm256_storeu_si256(&mut d[0], r0);
        _mm256_storeu_si256(&mut d[1], r1);
        _mm256_storeu_si256(&mut d[2], r2);
        _mm256_storeu_si256(&mut d[3], r3);
    }

    let (dst_lanes, dst_rest) = dst_mid.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src_mid.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(slane);
        let d = _mm256_loadu_si256(dlane);
        let r = _mm256_xor_si256(d, bmul_gfni::<NATIVE>(x, factor));
        _mm256_storeu_si256(dlane, r);
    }
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src16, src_tail) = src_rest.as_chunks::<16>();
    for (d16, s16) in dst16.iter_mut().zip(src16) {
        let x = _mm_loadu_si128(s16);
        let d = _mm_loadu_si128(d16);
        let r = _mm_xor_si128(d, bmul_gfni_half::<NATIVE>(x, factor_half));
        _mm_storeu_si128(d16, r);
    }

    if !dst_tail.is_empty() {
        mul_add_sub16_gfni::<NATIVE>(dst_tail, factor_half, src_tail);
    }
}

/// `dst = coeff * dst` over 32-byte lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Prepared,
) {
    mul_assign_gfni_impl::<NATIVE, EntryBody>(dst, coeff);
}

/// The `mul_assign` body over one slice, instantiated per [`BodySite`]:
/// [`EntryBody`] for this file's entry, [`super::PeelBody`] for the 512-bit
/// entry's alignment peels.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86::gf8) fn mul_assign_gfni_impl<const NATIVE: bool, S: BodySite>(
    dst: &mut [u8],
    coeff: Prepared,
) {
    let factor = bfactor_gfni::<NATIVE>(coeff);
    let factor_half = _mm256_castsi256_si128(factor);
    // The network-payload half-lane case pays for one narrow head: its
    // remaining AVX2 stores then avoid split cache lines.
    let head = if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        16
    } else {
        0
    };
    if head != 0 {
        let (d, _) = dst[..head].as_chunks_mut::<16>();
        let value = bmul_gfni_half::<NATIVE>(_mm_loadu_si128(&d[0]), factor_half);
        _mm_storeu_si128(&mut d[0], value);
    }
    let dst = &mut dst[head..];
    // In-place scaling is store-bound and rare next to the AXPY shapes, so
    // one accumulator is enough; the loads have no dependency to cover.
    let (lanes, rest) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let d = _mm256_loadu_si256(&*lane);
        _mm256_storeu_si256(lane, bmul_gfni::<NATIVE>(d, factor));
    }
    let (sixteens, tail) = rest.as_chunks_mut::<16>();
    for s16 in sixteens {
        let d = _mm_loadu_si128(&*s16);
        _mm_storeu_si128(s16, bmul_gfni_half::<NATIVE>(d, factor_half));
    }

    if !tail.is_empty() {
        mul_assign_sub16_gfni::<NATIVE>(tail, factor_half);
    }
}

/// `dst = coeff * src` over 32-byte lanes.
///
/// Fused out-of-place multiply: one pass, one read of `src` and one write of
/// `dst`, versus the copy-then-scale pair the trait default runs.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Prepared,
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_into_gfni: dst and src differ in length"
    );
    if let Some(peel) = crate::kernel::x86::nt_split(dst, 1) {
        let (head, body) = dst.split_at_mut(peel);
        let (src_head, src_body) = src.split_at(peel);
        mul_into_gfni_impl::<NATIVE, EntryBody, false>(head, coeff, src_head);
        mul_into_gfni_impl::<NATIVE, EntryBody, true>(body, coeff, src_body);
        _mm_sfence();
    } else {
        // Below the streaming threshold a half-lane destination still
        // pays split lines; one narrow head aligns the temporal body.
        let head = if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
            16
        } else {
            0
        };
        if head != 0 {
            let (dst_head, dst) = dst.split_at_mut(head);
            let (src_head, src) = src.split_at(head);
            mul_into_gfni_impl::<NATIVE, EntryBody, false>(dst_head, coeff, src_head);
            mul_into_gfni_impl::<NATIVE, EntryBody, false>(dst, coeff, src);
        } else {
            mul_into_gfni_impl::<NATIVE, EntryBody, false>(dst, coeff, src);
        }
    }
}

/// Fused body over equal-length slices, `NT`-selected tile stores,
/// instantiated per [`BodySite`] like [`Self::mul_add_gfni_impl`].
///
/// Loads and the sub-tile stores are reference-based; only the tile stores
/// run through the crate's streaming-store primitive, which is the residue
/// this body keeps.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
#[allow(unsafe_code)]
pub(in crate::kernel::x86::gf8) fn mul_into_gfni_impl<
    const NATIVE: bool,
    S: BodySite,
    const NT: bool,
>(
    dst: &mut [u8],
    coeff: Prepared,
    src: &[u8],
) {
    let factor = bfactor_gfni::<NATIVE>(coeff);
    let factor_half = _mm256_castsi256_si128(factor);

    // Four independent multiply chains, as in the AXPY: the multiply is
    // pipelined, and with no destination read there is even less other work
    // to hide its latency behind. The cursor walks whole tiles over the
    // remaining destination, which is what lets the prefetch name a line
    // ahead of it without leaving the slice it came from.
    let prefetch = crate::kernel::x86::prefetch_dst(dst, NT);
    let tiles = dst.len() / 128 * 128;
    let (mut drest, dst_mid) = dst.split_at_mut(tiles);
    let (mut srest, src_mid) = src.split_at(tiles);
    while !drest.is_empty() {
        if prefetch && drest.len() >= crate::kernel::x86::PREFETCH_AHEAD + 128 {
            crate::kernel::x86::prefetch_tile(&drest[crate::kernel::x86::PREFETCH_AHEAD..]);
        }
        let (dtile, dnext) = drest.split_at_mut(128);
        let (stile, snext) = srest.split_at(128);
        let (s, _) = stile.as_chunks::<32>();
        let r0 = bmul_gfni::<NATIVE>(_mm256_loadu_si256(&s[0]), factor);
        let r1 = bmul_gfni::<NATIVE>(_mm256_loadu_si256(&s[1]), factor);
        let r2 = bmul_gfni::<NATIVE>(_mm256_loadu_si256(&s[2]), factor);
        let r3 = bmul_gfni::<NATIVE>(_mm256_loadu_si256(&s[3]), factor);
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `dtile` is a 128-byte split of the destination, and the
        //        four stores advance 0, 32, 64 and 96 bytes into it.
        // THUS: every 32-byte store writes inside the destination slice.
        //
        // NON-TEMPORAL STORE ALIGNMENT
        // SINCE: the entry selected `NT` only after `nt_split` peeled the
        //        destination to a 32-byte boundary, and tile stores advance
        //        in 32-byte steps from that boundary.
        // THUS: each streaming store address is 32-byte aligned.
        unsafe {
            let dp = dtile.as_mut_ptr();
            crate::kernel::x86::store_avx2::<NT>(dp, r0);
            crate::kernel::x86::store_avx2::<NT>(dp.add(32), r1);
            crate::kernel::x86::store_avx2::<NT>(dp.add(64), r2);
            crate::kernel::x86::store_avx2::<NT>(dp.add(96), r3);
        }
        drest = dnext;
        srest = snext;
    }
    let (dst_lanes, dst_mid2) = dst_mid.as_chunks_mut::<32>();
    let (src_lanes, src_mid2) = src_mid.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(slane);
        _mm256_storeu_si256(dlane, bmul_gfni::<NATIVE>(x, factor));
    }
    let (dst16, dst_tail) = dst_mid2.as_chunks_mut::<16>();
    let (src16, src_tail) = src_mid2.as_chunks::<16>();
    for (d16, s16) in dst16.iter_mut().zip(src16) {
        let x = _mm_loadu_si128(s16);
        _mm_storeu_si128(d16, bmul_gfni_half::<NATIVE>(x, factor_half));
    }

    if !dst_tail.is_empty() {
        mul_into_sub16_gfni::<NATIVE>(dst_tail, factor_half, src_tail);
    }
}
