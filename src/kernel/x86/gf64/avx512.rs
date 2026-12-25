//! AVX-512 GFNI tower kernels over GF(2⁶⁴) lanes (`V4x`).

use super::super::gf32::{REV4_64, SWAP1_64, SWAP2_64, gf32_mul_512, hxor_512_to_8, load_mask_512};
use super::gfni::{mul_add_gfni, mul_assign_gfni, mul_into_gfni};
use super::{REV8_64, SWAP1_4_64, SWAP2_4_64, SWAP4_64, reduce_gf64_oct};
use crate::field::Elem;
use crate::field::binary::tower::{Rijndael32Field, Rijndael64Field};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast one 8-byte tile across a 64-byte lane.
#[archmage::attune(v4x)]
fn set1_tile(tile: u64) -> __m512i {
    _mm512_set1_epi64(i64::from_ne_bytes(tile.to_ne_bytes()))
}

/// Broadcast tiles and shuffle masks, materialized once per kernel call.
struct Lane {
    same_a: __m512i,
    cross_a: __m512i,
    same_b: __m512i,
    cross_b: __m512i,
    same_c: __m512i,
    cross_c: __m512i,
    same_d: __m512i,
    cross_d: __m512i,
    s1: __m512i,
    s2: __m512i,
    rev4: __m512i,
    s4: __m512i,
    s1_4: __m512i,
    s2_4: __m512i,
    rev8: __m512i,
}

#[archmage::attune(v4x)]
fn lane(tiles: [u64; 8]) -> Lane {
    Lane {
        same_a: set1_tile(tiles[0]),
        cross_a: set1_tile(tiles[1]),
        same_b: set1_tile(tiles[2]),
        cross_b: set1_tile(tiles[3]),
        same_c: set1_tile(tiles[4]),
        cross_c: set1_tile(tiles[5]),
        same_d: set1_tile(tiles[6]),
        cross_d: set1_tile(tiles[7]),
        s1: load_mask_512(&SWAP1_64),
        s2: load_mask_512(&SWAP2_64),
        rev4: load_mask_512(&REV4_64),
        s4: load_mask_512(&SWAP4_64),
        s1_4: load_mask_512(&SWAP1_4_64),
        s2_4: load_mask_512(&SWAP2_4_64),
        rev8: load_mask_512(&REV8_64),
    }
}

/// `coeff * src` for one 64-byte lane.
#[archmage::attune(v4x)]
fn scale(x: __m512i, lane: &Lane) -> __m512i {
    _mm512_xor_si512(
        _mm512_xor_si512(
            _mm512_xor_si512(
                _mm512_gf2p8mul_epi8(x, lane.same_a),
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s1), lane.cross_a),
            ),
            _mm512_xor_si512(
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s2), lane.same_b),
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.rev4), lane.cross_b),
            ),
        ),
        _mm512_xor_si512(
            _mm512_xor_si512(
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s4), lane.same_c),
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s1_4), lane.cross_c),
            ),
            _mm512_xor_si512(
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.s2_4), lane.same_d),
                _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(x, lane.rev8), lane.cross_d),
            ),
        ),
    )
}

/// Precomputed constants for lane-parallel `Rijndael64` elementwise
/// multiplication over 512-bit vectors.
struct ElemMasks512 {
    s1: __m512i,
    s2: __m512i,
    rev4: __m512i,
    s4: __m512i,
    s1_4: __m512i,
    s2_4: __m512i,
    rev8: __m512i,
    even8: __m512i,
    delta16_even: __m512i,
    even16: __m512i,
    d32_0: __m512i,
    d32_1: __m512i,
    even32: __m512i,
    d64: [__m512i; 4],
}

#[archmage::attune(v4x)]
fn elem_masks_512() -> ElemMasks512 {
    let tiles = crate::kernel::tables::gf32_tiles(Elem::<Rijndael32Field>::from_raw(0x2000_0000));
    ElemMasks512 {
        s1: load_mask_512(&SWAP1_64),
        s2: load_mask_512(&SWAP2_64),
        rev4: load_mask_512(&REV4_64),
        s4: load_mask_512(&SWAP4_64),
        s1_4: load_mask_512(&SWAP1_4_64),
        s2_4: load_mask_512(&SWAP2_4_64),
        rev8: load_mask_512(&REV8_64),
        even8: _mm512_set1_epi16(0x00ff),
        delta16_even: _mm512_set1_epi16(i16::from_ne_bytes([0x20, 0x00])),
        even16: _mm512_set1_epi32(0x0000_ffff),
        d32_0: _mm512_set1_epi32(i32::from_ne_bytes([0x00, 0x20, 0x00, 0x00])),
        d32_1: _mm512_set1_epi32(i32::from_ne_bytes([0x6c, 0x20, 0x00, 0x00])),
        even32: _mm512_set1_epi64(0x0000_0000_ffff_ffff),
        d64: [
            set1_tile(u64::from(tiles[0])),
            set1_tile(u64::from(tiles[1])),
            set1_tile(u64::from(tiles[2])),
            set1_tile(u64::from(tiles[3])),
        ],
    }
}

/// Lane-parallel `Rijndael64` multiply (`w^2 + w + 0x2000_0000`) across 8 pairs.
#[inline]
#[archmage::attune(v4x)]
fn mul64_vec(x: __m512i, y: __m512i, m: &ElemMasks512) -> __m512i {
    let direct = gf32_mul_512(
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
    );
    let crossed = gf32_mul_512(
        x,
        _mm512_shuffle_epi8(y, m.s4),
        m.s1,
        m.s2,
        m.rev4,
        m.even8,
        m.delta16_even,
        m.even16,
        m.d32_0,
        m.d32_1,
    );
    let delta_bd = _mm512_xor_si512(
        _mm512_xor_si512(
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, m.s4), m.d64[0]),
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, m.s1_4), m.d64[1]),
        ),
        _mm512_xor_si512(
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, m.s2_4), m.d64[2]),
            _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, m.rev8), m.d64[3]),
        ),
    );
    let constant = _mm512_xor_si512(direct, delta_bd);
    let cross_sum = _mm512_xor_si512(crossed, _mm512_shuffle_epi8(crossed, m.s4));
    let extension = _mm512_xor_si512(cross_sum, direct);
    _mm512_xor_si512(
        _mm512_and_si512(constant, m.even32),
        _mm512_andnot_si512(m.even32, extension),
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
    coeff: Elem<Rijndael64Field>,
    tiles: [u64; 8],
    src: &[u8],
) {
    check_equal("gf64::mul_add_avx512", "dst", dst.len(), "src", src.len());
    check_elem_multiple("gf64::mul_add_avx512", dst.len(), 8);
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
    coeff: Elem<Rijndael64Field>,
    tiles: [u64; 8],
) {
    check_elem_multiple("gf64::mul_assign_avx512", dst.len(), 8);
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
    coeff: Elem<Rijndael64Field>,
    tiles: [u64; 8],
    src: &[u8],
) {
    check_equal("gf64::mul_into_avx512", "dst", dst.len(), "src", src.len());
    check_elem_multiple("gf64::mul_into_avx512", dst.len(), 8);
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

/// `dst[i] = a[i] * b[i]` over interleaved `Rijndael64` elements, AVX-512 GFNI.
///
/// # Panics
/// Panics unless all three slices share equal whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "gf64::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "gf64::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("gf64::mul_elementwise_avx512", dst.len(), 8);
    let m = elem_masks_512();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm512_loadu_si512(a_lane);
        let y = _mm512_loadu_si512(b_lane);
        _mm512_storeu_si512(dst_lane, mul64_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 64];
        let mut y_buf = [0u8; 64];
        let mut out_buf = [0u8; 64];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let r = mul64_vec(_mm512_loadu_si512(&x_buf), _mm512_loadu_si512(&y_buf), &m);
        _mm512_storeu_si512(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// `dst[i] *= src[i]` over interleaved `Rijndael64` elements, AVX-512 GFNI.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "gf64::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("gf64::mul_elementwise_assign_avx512", dst.len(), 8);
    let m = elem_masks_512();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_rest) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm512_loadu_si512(&*dst_lane);
        let y = _mm512_loadu_si512(src_lane);
        _mm512_storeu_si512(dst_lane, mul64_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 64];
        let mut y_buf = [0u8; 64];
        let mut out_buf = [0u8; 64];
        x_buf[..len].copy_from_slice(dst_rest);
        y_buf[..len].copy_from_slice(src_rest);
        let r = mul64_vec(_mm512_loadu_si512(&x_buf), _mm512_loadu_si512(&y_buf), &m);
        _mm512_storeu_si512(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// Inner product `sum(a[i] * b[i])` over interleaved `Rijndael64` elements,
/// AVX-512 GFNI with deferred tower reduction.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(_token: archmage::X64V4xToken, a: &[u8], b: &[u8]) -> u64 {
    check_equal("gf64::dot_product_avx512", "a", a.len(), "b", b.len());
    check_elem_multiple("gf64::dot_product_avx512", a.len(), 8);
    if a.is_empty() {
        return 0;
    }
    let s1 = load_mask_512(&SWAP1_64);
    let s2 = load_mask_512(&SWAP2_64);
    let rev4 = load_mask_512(&REV4_64);
    let s4 = load_mask_512(&SWAP4_64);
    let s1_4 = load_mask_512(&SWAP1_4_64);
    let s2_4 = load_mask_512(&SWAP2_4_64);
    let rev8 = load_mask_512(&REV8_64);
    let mut acc = [_mm512_setzero_si512(); 8];
    let (a_lanes, a_rest) = a.as_chunks::<64>();
    let (b_lanes, b_rest) = b.as_chunks::<64>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let x = _mm512_loadu_si512(a_lane);
        let y = _mm512_loadu_si512(b_lane);
        acc[0] = _mm512_xor_si512(acc[0], _mm512_gf2p8mul_epi8(x, y));
        acc[1] = _mm512_xor_si512(acc[1], _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1)));
        acc[2] = _mm512_xor_si512(acc[2], _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s2)));
        acc[3] = _mm512_xor_si512(
            acc[3],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, rev4)),
        );
        acc[4] = _mm512_xor_si512(acc[4], _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s4)));
        acc[5] = _mm512_xor_si512(
            acc[5],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1_4)),
        );
        acc[6] = _mm512_xor_si512(
            acc[6],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s2_4)),
        );
        acc[7] = _mm512_xor_si512(
            acc[7],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, rev8)),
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
        acc[0] = _mm512_xor_si512(acc[0], _mm512_gf2p8mul_epi8(x, y));
        acc[1] = _mm512_xor_si512(acc[1], _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1)));
        acc[2] = _mm512_xor_si512(acc[2], _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s2)));
        acc[3] = _mm512_xor_si512(
            acc[3],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, rev4)),
        );
        acc[4] = _mm512_xor_si512(acc[4], _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s4)));
        acc[5] = _mm512_xor_si512(
            acc[5],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s1_4)),
        );
        acc[6] = _mm512_xor_si512(
            acc[6],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, s2_4)),
        );
        acc[7] = _mm512_xor_si512(
            acc[7],
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, rev8)),
        );
    }
    reduce_gf64_oct(
        hxor_512_to_8(acc[0]),
        hxor_512_to_8(acc[1]),
        hxor_512_to_8(acc[2]),
        hxor_512_to_8(acc[3]),
        hxor_512_to_8(acc[4]),
        hxor_512_to_8(acc[5]),
        hxor_512_to_8(acc[6]),
        hxor_512_to_8(acc[7]),
    )
    .to_raw()
}
