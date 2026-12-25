//! GFNI tower kernels over GF(2³²) lanes.

use super::{REV4, SWAP1, SWAP2, hxor_256_to_4, load_mask, reduce_gf32_quad};
use crate::field::Elem;
use crate::field::binary::tower::Rijndael32Field;
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::scalar;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast one 4-byte tile across a 32-byte lane.
#[archmage::attune(v3)]
fn set1_tile(tile: u32) -> __m256i {
    _mm256_set1_epi32(i32::from_ne_bytes(tile.to_ne_bytes()))
}

/// `coeff * src` for one 32-byte lane, given the source and the three
/// precomputed shuffles of it.
///
/// Four byte-wide multiplies: the source under `same_a`, its adjacent-swap
/// under `cross_a`, its half-swap under `same_b`, and the reversed-half-swap
/// under `cross_b`. The shuffles are the caller's job so the body stays a
/// straight line of independent multiplies.
#[archmage::attune(v3_gfni_crypto)]
fn scale(x: __m256i, lane: &Lane) -> __m256i {
    _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(x, lane.same_a),
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s1), lane.cross_a),
        ),
        _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s2), lane.same_b),
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.rev4), lane.cross_b),
        ),
    )
}

/// Broadcast tiles and shuffle masks, materialized once per kernel call.
struct Lane {
    same_a: __m256i,
    cross_a: __m256i,
    same_b: __m256i,
    cross_b: __m256i,
    s1: __m256i,
    s2: __m256i,
    rev4: __m256i,
}

#[archmage::attune(v3_gfni_crypto)]
fn lane(tiles: [u32; 4]) -> Lane {
    Lane {
        same_a: set1_tile(tiles[0]),
        cross_a: set1_tile(tiles[1]),
        same_b: set1_tile(tiles[2]),
        cross_b: set1_tile(tiles[3]),
        s1: load_mask(&SWAP1),
        s2: load_mask(&SWAP2),
        rev4: load_mask(&REV4),
    }
}

/// Precomputed constants for lane-parallel `Rijndael16` and `Rijndael32`
/// elementwise multiplication over 256-bit vectors.
struct ElemMasks256 {
    s1: __m256i,
    s2: __m256i,
    rev4: __m256i,
    even8: __m256i,
    delta16_even: __m256i,
    even16: __m256i,
    d32_0: __m256i,
    d32_1: __m256i,
}

#[archmage::attune(v3_gfni_crypto)]
fn elem_masks_256() -> ElemMasks256 {
    ElemMasks256 {
        s1: load_mask(&SWAP1),
        s2: load_mask(&SWAP2),
        rev4: load_mask(&REV4),
        even8: _mm256_set1_epi16(0x00ff),
        delta16_even: _mm256_set1_epi16(i16::from_ne_bytes([0x20, 0x00])),
        even16: _mm256_set1_epi32(0x0000_ffff),
        // `0x2000 * [z0, z1] = [0x6c*z1, 0x20*(z0 ^ z1)]` in `Rijndael16`
        // (`0x20 * 0x20 = 0x6c` in `GF(2^8)/0x11B`), placed in even `u16` lanes.
        d32_0: _mm256_set1_epi32(i32::from_ne_bytes([0x00, 0x20, 0x00, 0x00])),
        d32_1: _mm256_set1_epi32(i32::from_ne_bytes([0x6c, 0x20, 0x00, 0x00])),
    }
}

/// Lane-parallel `Rijndael16` multiply (`t^2 + t + 0x20`) across 16 pairs.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(in crate::kernel::x86) fn gf16_mul_256(
    x: __m256i,
    y: __m256i,
    s1: __m256i,
    even8: __m256i,
    delta16_even: __m256i,
) -> __m256i {
    let direct = _mm256_gf2p8mul_epi8(x, y);
    let crossed = _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1));
    let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, s1), delta16_even);
    let constant = _mm256_xor_si256(direct, delta_bd);
    let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, s1));
    let extension = _mm256_xor_si256(cross_sum, direct);
    _mm256_xor_si256(
        _mm256_and_si256(constant, even8),
        _mm256_andnot_si256(even8, extension),
    )
}

/// Lane-parallel `Rijndael32` multiply (`v^2 + v + 0x2000`) across 8 pairs.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel::x86) fn gf32_mul_256(
    x: __m256i,
    y: __m256i,
    s1: __m256i,
    s2: __m256i,
    rev4: __m256i,
    even8: __m256i,
    delta16_even: __m256i,
    even16: __m256i,
    d32_0: __m256i,
    d32_1: __m256i,
) -> __m256i {
    let direct = gf16_mul_256(x, y, s1, even8, delta16_even);
    let crossed = gf16_mul_256(x, _mm256_shuffle_epi8(y, s2), s1, even8, delta16_even);
    let delta_bd = _mm256_xor_si256(
        _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, s2), d32_0),
        _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, rev4), d32_1),
    );
    let constant = _mm256_xor_si256(direct, delta_bd);
    let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, s2));
    let extension = _mm256_xor_si256(cross_sum, direct);
    _mm256_xor_si256(
        _mm256_and_si256(constant, even16),
        _mm256_andnot_si256(even16, extension),
    )
}

#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn mul32_vec(x: __m256i, y: __m256i, m: &ElemMasks256) -> __m256i {
    gf32_mul_256(
        x,
        y,
        m.s1,
        m.s2,
        m.rev4,
        m.even8,
        m.delta16_even,
        m.even16,
        m.d32_0,
        m.d32_1,
    )
}

/// `dst ^= coeff * src` with `GF2P8MULB` over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael32Field>,
    tiles: [u32; 4],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf32::mul_add_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(4),
        "gf32::mul_add_gfni: buffer of {} bytes is not a whole number of 4-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let r = scale(x, &l);
        let d = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, r));
    }
    // Every 32-byte lane is a whole number of 4-byte elements, so the tail
    // starts on an element boundary.
    scalar::mul_add::<Rijndael32Field>(dst_tail, coeff, src_tail);
}

/// `dst = coeff * dst` with `GF2P8MULB` over 32-byte lanes.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael32Field>,
    tiles: [u32; 4],
) {
    assert!(
        dst.len().is_multiple_of(4),
        "gf32::mul_assign_gfni: buffer of {} bytes is not a whole number of 4-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in lanes.iter_mut() {
        let x = _mm256_loadu_si256(&*dst_lane);
        let r = scale(x, &l);
        _mm256_storeu_si256(dst_lane, r);
    }
    scalar::mul_assign::<Rijndael32Field>(dst_tail, coeff);
}

/// `dst = coeff * src` with `GF2P8MULB` over 32-byte lanes, out of place.
///
/// Fused form of copy-then-scale: the `mul_add` body without the destination
/// read, one pass.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael32Field>,
    tiles: [u32; 4],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf32::mul_into_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(4),
        "gf32::mul_into_gfni: buffer of {} bytes is not a whole number of 4-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let r = scale(x, &l);
        _mm256_storeu_si256(dst_lane, r);
    }
    // Copy-then-scale the sub-lane tail: the scalar kernel reads `dst` as its
    // own source, so seeding it with `src` first matches the fused body.
    dst_tail.copy_from_slice(src_tail);
    scalar::mul_assign::<Rijndael32Field>(dst_tail, coeff);
}

/// `dst[i] = a[i] * b[i]` over interleaved `Rijndael32` elements using GFNI.
///
/// # Panics
/// Panics unless all three slices share equal whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    check_equal("gf32::mul_elementwise_gfni", "dst", dst.len(), "a", a.len());
    check_equal("gf32::mul_elementwise_gfni", "dst", dst.len(), "b", b.len());
    check_elem_multiple("gf32::mul_elementwise_gfni", dst.len(), 4);
    let m = elem_masks_256();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm256_loadu_si256(a_lane);
        let y = _mm256_loadu_si256(b_lane);
        _mm256_storeu_si256(dst_lane, mul32_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let r = mul32_vec(_mm256_loadu_si256(&x_buf), _mm256_loadu_si256(&y_buf), &m);
        _mm256_storeu_si256(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// `dst[i] *= src[i]` over interleaved `Rijndael32` elements using GFNI.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    src: &[u8],
) {
    check_equal(
        "gf32::mul_elementwise_assign_gfni",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("gf32::mul_elementwise_assign_gfni", dst.len(), 4);
    let m = elem_masks_256();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(&*dst_lane);
        let y = _mm256_loadu_si256(src_lane);
        _mm256_storeu_si256(dst_lane, mul32_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(dst_rest);
        y_buf[..len].copy_from_slice(src_rest);
        let r = mul32_vec(_mm256_loadu_si256(&x_buf), _mm256_loadu_si256(&y_buf), &m);
        _mm256_storeu_si256(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// Inner product `sum(a[i] * b[i])` over interleaved `Rijndael32` elements
/// using GFNI with deferred tower reduction.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_gfni(_token: archmage::X64V3GfniCryptoToken, a: &[u8], b: &[u8]) -> u32 {
    check_equal("gf32::dot_product_gfni", "a", a.len(), "b", b.len());
    check_elem_multiple("gf32::dot_product_gfni", a.len(), 4);
    if a.is_empty() {
        return 0;
    }
    let s1 = load_mask(&SWAP1);
    let s2 = load_mask(&SWAP2);
    let rev4 = load_mask(&REV4);
    let mut acc_id = _mm256_setzero_si256();
    let mut acc_s1 = _mm256_setzero_si256();
    let mut acc_s2 = _mm256_setzero_si256();
    let mut acc_rev4 = _mm256_setzero_si256();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let x = _mm256_loadu_si256(a_lane);
        let y = _mm256_loadu_si256(b_lane);
        acc_id = _mm256_xor_si256(acc_id, _mm256_gf2p8mul_epi8(x, y));
        acc_s1 = _mm256_xor_si256(acc_s1, _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1)));
        acc_s2 = _mm256_xor_si256(acc_s2, _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s2)));
        acc_rev4 = _mm256_xor_si256(
            acc_rev4,
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, rev4)),
        );
    }
    if !a_rest.is_empty() {
        let len = a_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let x = _mm256_loadu_si256(&x_buf);
        let y = _mm256_loadu_si256(&y_buf);
        acc_id = _mm256_xor_si256(acc_id, _mm256_gf2p8mul_epi8(x, y));
        acc_s1 = _mm256_xor_si256(acc_s1, _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1)));
        acc_s2 = _mm256_xor_si256(acc_s2, _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s2)));
        acc_rev4 = _mm256_xor_si256(
            acc_rev4,
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, rev4)),
        );
    }
    reduce_gf32_quad(
        hxor_256_to_4(acc_id),
        hxor_256_to_4(acc_s1),
        hxor_256_to_4(acc_s2),
        hxor_256_to_4(acc_rev4),
    )
    .to_raw()
}
