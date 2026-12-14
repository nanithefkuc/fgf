//! Single-buffer GF(2^8) AXPY kernels over GFNI 32-byte lanes.

use super::super::super::{PREFETCH_AHEAD, nt_split, prefetch_dst, prefetch_tile, store_avx2};
use super::super::{
    BodySite, EntryBody, Prepared, mul_add_nibble, mul_assign_nibble, mul_into_nibble,
};
use super::{bfactor_gfni, bmul_gfni, bmul_gfni_half};
use crate::kernel::routing::HALF_LANE_PEEL_MIN;

/// `dst ^= coeff * src` over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Prepared,
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_add_gfni: dst and src differ in length"
    );
    if dst.len() >= HALF_LANE_PEEL_MIN && dst.as_ptr().align_offset(32) == 16 {
        let factor_half = _mm256_castsi256_si128(bfactor_gfni::<NATIVE>(coeff));
        let (d, _) = dst[..16].as_chunks_mut::<16>();
        let (s, _) = src[..16].as_chunks::<16>();
        let x = _mm_loadu_si128(&s[0]);
        let d0 = _mm_loadu_si128(&d[0]);
        _mm_storeu_si128(
            &mut d[0],
            _mm_xor_si128(d0, bmul_gfni_half::<NATIVE>(x, factor_half)),
        );
        mul_add_gfni_impl::<NATIVE, EntryBody>(&mut dst[16..], coeff, &src[16..]);
    } else {
        mul_add_gfni_impl::<NATIVE, EntryBody>(dst, coeff, src);
    }
}

/// The `mul_add` body over equal-length slices, instantiated per [`BodySite`].
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86_64::gf8) fn mul_add_gfni_impl<const NATIVE: bool, S: BodySite>(
    dst: &mut [u8],
    coeff: Prepared,
    src: &[u8],
) {
    let factor = bfactor_gfni::<NATIVE>(coeff);
    let factor_half = _mm256_castsi256_si128(factor);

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

    mul_add_nibble(dst_tail, coeff.table, src_tail);
}

/// `dst = coeff * dst` over 32-byte lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_gfni<const NATIVE: bool>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Prepared,
) {
    mul_assign_gfni_impl::<NATIVE, EntryBody>(dst, coeff);
}

/// The `mul_assign` body over one slice, instantiated per [`BodySite`].
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86_64::gf8) fn mul_assign_gfni_impl<const NATIVE: bool, S: BodySite>(
    dst: &mut [u8],
    coeff: Prepared,
) {
    let factor = bfactor_gfni::<NATIVE>(coeff);
    let factor_half = _mm256_castsi256_si128(factor);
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

    mul_assign_nibble(tail, coeff.table);
}

/// `dst = coeff * src` over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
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
    if let Some(peel) = nt_split(dst, 1) {
        let (head, body) = dst.split_at_mut(peel);
        let (src_head, src_body) = src.split_at(peel);
        mul_into_gfni_impl::<NATIVE, EntryBody, false>(head, coeff, src_head);
        mul_into_gfni_impl::<NATIVE, EntryBody, true>(body, coeff, src_body);
        _mm_sfence();
    } else {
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

/// Fused out-of-place body over equal-length slices, `NT`-selected tile stores.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
#[allow(unsafe_code)]
pub(in crate::kernel::x86_64::gf8) fn mul_into_gfni_impl<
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

    let prefetch = prefetch_dst(dst, NT);
    let tiles = dst.len() / 128 * 128;
    let (mut drest, dst_mid) = dst.split_at_mut(tiles);
    let (mut srest, src_mid) = src.split_at(tiles);
    while !drest.is_empty() {
        if prefetch && drest.len() >= PREFETCH_AHEAD + 128 {
            prefetch_tile(&drest[PREFETCH_AHEAD..]);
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
        // SINCE: `dtile` is a 128-byte split of `dst` and stores advance 0, 32, 64, 96 bytes.
        // THUS: every 32-byte store stays inside `dst`.
        //
        // NON-TEMPORAL STORE ALIGNMENT
        // SINCE: `NT` is selected only after `nt_split` peeled `dst` to a 32-byte boundary.
        // THUS: each streaming store address is 32-byte aligned.
        unsafe {
            let dp = dtile.as_mut_ptr();
            store_avx2::<NT>(dp, r0);
            store_avx2::<NT>(dp.add(32), r1);
            store_avx2::<NT>(dp.add(64), r2);
            store_avx2::<NT>(dp.add(96), r3);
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

    mul_into_nibble(dst_tail, coeff.table, src_tail);
}
