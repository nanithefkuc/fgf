//! AVX-512 GFNI tower kernels over GF(2³²) lanes (`V4x`).

use super::gfni::{mul_add_gfni, mul_assign_gfni, mul_into_gfni};
use super::{REV4_64, SWAP1_64, SWAP2_64, hxor_512_to_4, load_mask_512, reduce_gf32_quad};
use crate::field::Elem;
use crate::field::binary::tower::Rijndael32Field;
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast one 4-byte tile across a 64-byte lane.
#[archmage::attune(v4x)]
fn set1_tile(tile: u32) -> __m512i {
    _mm512_set1_epi32(i32::from_ne_bytes(tile.to_ne_bytes()))
}

/// Broadcast tiles and shuffle masks, materialized once per kernel call.
struct Lane {
    same_a: __m512i,
    cross_a: __m512i,
    same_b: __m512i,
    cross_b: __m512i,
    s1: __m512i,
    s2: __m512i,
    rev4: __m512i,
}

#[archmage::attune(v4x)]
fn lane(tiles: [u32; 4]) -> Lane {
    Lane {
        same_a: set1_tile(tiles[0]),
        cross_a: set1_tile(tiles[1]),
        same_b: set1_tile(tiles[2]),
        cross_b: set1_tile(tiles[3]),
        s1: load_mask_512(&SWAP1_64),
        s2: load_mask_512(&SWAP2_64),
        rev4: load_mask_512(&REV4_64),
    }
}

/// `coeff * src` for one 64-byte lane.
#[archmage::attune(v4x)]
fn scale(x: __m512i, lane: &Lane) -> __m512i {
    _mm512_xor_si512(
        _mm512_xor_si512(
            _mm512_gf2p8mul_epi8(x, lane.same_a),
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s1), lane.cross_a),
        ),
        _mm512_xor_si512(
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s2), lane.same_b),
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.rev4), lane.cross_b),
        ),
    )
}

/// Precomputed constants for lane-parallel `Rijndael16` and `Rijndael32`
/// elementwise multiplication over 512-bit vectors.
struct ElemMasks512 {
    s1: __m512i,
    s2: __m512i,
    rev4: __m512i,
    even8: __m512i,
    delta16_even: __m512i,
    even16: __m512i,
    d32_0: __m512i,
    d32_1: __m512i,
}

#[archmage::attune(v4x)]
fn elem_masks_512() -> ElemMasks512 {
    ElemMasks512 {
        s1: load_mask_512(&SWAP1_64),
        s2: load_mask_512(&SWAP2_64),
        rev4: load_mask_512(&REV4_64),
        even8: _mm512_set1_epi16(0x00ff),
        delta16_even: _mm512_set1_epi16(i16::from_ne_bytes([0x20, 0x00])),
        even16: _mm512_set1_epi32(0x0000_ffff),
        d32_0: _mm512_set1_epi32(i32::from_ne_bytes([0x00, 0x20, 0x00, 0x00])),
        d32_1: _mm512_set1_epi32(i32::from_ne_bytes([0x6c, 0x20, 0x00, 0x00])),
    }
}

/// Lane-parallel `Rijndael16` multiply (`t^2 + t + 0x20`) across 32 pairs.
#[inline]
#[archmage::attune(v4x)]
pub(in crate::kernel::x86) fn gf16_mul_512(
    x: __m512i,
    y: __m512i,
    s1: __m512i,
    even8: __m512i,
    delta16_even: __m512i,
) -> __m512i {
    let direct = _mm512_gf2p8mul_epi8(x, y);
    let crossed = _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1));
    let delta_bd = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, s1), delta16_even);
    let constant = _mm512_xor_si512(direct, delta_bd);
    let cross_sum = _mm512_xor_si512(crossed, _mm512_shuffle_epi8(crossed, s1));
    let extension = _mm512_xor_si512(cross_sum, direct);
    _mm512_xor_si512(
        _mm512_and_si512(constant, even8),
        _mm512_andnot_si512(even8, extension),
    )
}

/// Lane-parallel `Rijndael32` multiply (`v^2 + v + 0x2000`) across 16 pairs.
#[inline]
#[archmage::attune(v4x)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel::x86) fn gf32_mul_512(
    x: __m512i,
    y: __m512i,
    s1: __m512i,
    s2: __m512i,
    rev4: __m512i,
    even8: __m512i,
    delta16_even: __m512i,
    even16: __m512i,
    d32_0: __m512i,
    d32_1: __m512i,
) -> __m512i {
    let direct = gf16_mul_512(x, y, s1, even8, delta16_even);
    let crossed = gf16_mul_512(x, _mm512_shuffle_epi8(y, s2), s1, even8, delta16_even);
    let delta_bd = _mm512_xor_si512(
        _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, s2), d32_0),
        _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, rev4), d32_1),
    );
    let constant = _mm512_xor_si512(direct, delta_bd);
    let cross_sum = _mm512_xor_si512(crossed, _mm512_shuffle_epi8(crossed, s2));
    let extension = _mm512_xor_si512(cross_sum, direct);
    _mm512_xor_si512(
        _mm512_and_si512(constant, even16),
        _mm512_andnot_si512(even16, extension),
    )
}

#[inline]
#[archmage::attune(v4x)]
fn mul32_vec(x: __m512i, y: __m512i, m: &ElemMasks512) -> __m512i {
    gf32_mul_512(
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

/// `dst ^= coeff * src` with `VGF2P8MULB` over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael32Field>,
    tiles: [u32; 4],
    src: &[u8],
) {
    check_equal("gf32::mul_add_avx512", "dst", dst.len(), "src", src.len());
    check_elem_multiple("gf32::mul_add_avx512", dst.len(), 4);
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(src_lane);
        let r = scale(x, &l);
        let d = _mm512_loadu_si512(&*dst_lane);
        _mm512_storeu_si512(dst_lane, _mm512_xor_si512(d, r));
    }
    if !dst_tail.is_empty() {
        mul_add_gfni(token.v3_gfni_crypto(), dst_tail, coeff, tiles, src_tail);
    }
}

/// `dst = coeff * dst` with `VGF2P8MULB` over 64-byte lanes.
///
/// # Panics
/// Panics on a partial trailing element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael32Field>,
    tiles: [u32; 4],
) {
    check_elem_multiple("gf32::mul_assign_avx512", dst.len(), 4);
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in lanes.iter_mut() {
        let x = _mm512_loadu_si512(&*dst_lane);
        let r = scale(x, &l);
        _mm512_storeu_si512(dst_lane, r);
    }
    if !dst_tail.is_empty() {
        mul_assign_gfni(token.v3_gfni_crypto(), dst_tail, coeff, tiles);
    }
}

/// `dst = coeff * src` with `VGF2P8MULB` over 64-byte lanes, out of place.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeff: Elem<Rijndael32Field>,
    tiles: [u32; 4],
    src: &[u8],
) {
    check_equal("gf32::mul_into_avx512", "dst", dst.len(), "src", src.len());
    check_elem_multiple("gf32::mul_into_avx512", dst.len(), 4);
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(src_lane);
        let r = scale(x, &l);
        _mm512_storeu_si512(dst_lane, r);
    }
    if !dst_tail.is_empty() {
        mul_into_gfni(token.v3_gfni_crypto(), dst_tail, coeff, tiles, src_tail);
    }
}

/// `dst[i] = a[i] * b[i]` over interleaved `Rijndael32` elements, AVX-512 GFNI.
///
/// # Panics
/// Panics unless all three slices share equal whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "gf32::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "gf32::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("gf32::mul_elementwise_avx512", dst.len(), 4);
    let m = elem_masks_512();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm512_loadu_si512(a_lane);
        let y = _mm512_loadu_si512(b_lane);
        _mm512_storeu_si512(dst_lane, mul32_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 64];
        let mut y_buf = [0u8; 64];
        let mut out_buf = [0u8; 64];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let r = mul32_vec(_mm512_loadu_si512(&x_buf), _mm512_loadu_si512(&y_buf), &m);
        _mm512_storeu_si512(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// `dst[i] *= src[i]` over interleaved `Rijndael32` elements, AVX-512 GFNI.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "gf32::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("gf32::mul_elementwise_assign_avx512", dst.len(), 4);
    let m = elem_masks_512();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_rest) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(&*dst_lane);
        let y = _mm512_loadu_si512(src_lane);
        _mm512_storeu_si512(dst_lane, mul32_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 64];
        let mut y_buf = [0u8; 64];
        let mut out_buf = [0u8; 64];
        x_buf[..len].copy_from_slice(dst_rest);
        y_buf[..len].copy_from_slice(src_rest);
        let r = mul32_vec(_mm512_loadu_si512(&x_buf), _mm512_loadu_si512(&y_buf), &m);
        _mm512_storeu_si512(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// Inner product `sum(a[i] * b[i])` over interleaved `Rijndael32` elements,
/// AVX-512 GFNI with deferred tower reduction.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(_token: archmage::X64V4xToken, a: &[u8], b: &[u8]) -> u32 {
    check_equal("gf32::dot_product_avx512", "a", a.len(), "b", b.len());
    check_elem_multiple("gf32::dot_product_avx512", a.len(), 4);
    if a.is_empty() {
        return 0;
    }
    let s1 = load_mask_512(&SWAP1_64);
    let s2 = load_mask_512(&SWAP2_64);
    let rev4 = load_mask_512(&REV4_64);
    let mut acc_id = _mm512_setzero_si512();
    let mut acc_s1 = _mm512_setzero_si512();
    let mut acc_s2 = _mm512_setzero_si512();
    let mut acc_rev4 = _mm512_setzero_si512();
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let x = _mm512_loadu_si512(a_lane);
        let y = _mm512_loadu_si512(b_lane);
        acc_id = _mm512_xor_si512(acc_id, _mm512_gf2p8mul_epi8(x, y));
        acc_s1 = _mm512_xor_si512(acc_s1, _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1)));
        acc_s2 = _mm512_xor_si512(acc_s2, _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s2)));
        acc_rev4 = _mm512_xor_si512(
            acc_rev4,
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, rev4)),
        );
    }
    if !a_rest.is_empty() {
        let len = a_rest.len();
        let mut x_buf = [0u8; 64];
        let mut y_buf = [0u8; 64];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let x = _mm512_loadu_si512(&x_buf);
        let y = _mm512_loadu_si512(&y_buf);
        acc_id = _mm512_xor_si512(acc_id, _mm512_gf2p8mul_epi8(x, y));
        acc_s1 = _mm512_xor_si512(acc_s1, _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1)));
        acc_s2 = _mm512_xor_si512(acc_s2, _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s2)));
        acc_rev4 = _mm512_xor_si512(
            acc_rev4,
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, rev4)),
        );
    }
    reduce_gf32_quad(
        hxor_512_to_4(acc_id),
        hxor_512_to_4(acc_s1),
        hxor_512_to_4(acc_s2),
        hxor_512_to_4(acc_rev4),
    )
    .to_raw()
}
