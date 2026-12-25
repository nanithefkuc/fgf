//! GFNI tower kernels over GF(2⁶⁴) lanes.

use super::super::gf32::{REV4, SWAP1, SWAP2, gf32_mul_256, hxor_256_to_8, load_mask};
use super::{REV8, SWAP1_4, SWAP2_4, SWAP4, reduce_gf64_oct};
use crate::field::Elem;
use crate::field::binary::tower::{Rijndael32Field, Rijndael64Field};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::scalar;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast one 8-byte tile across a 32-byte lane.
#[archmage::attune(v3)]
fn set1_tile(tile: u64) -> __m256i {
    _mm256_set1_epi64x(i64::from_ne_bytes(tile.to_ne_bytes()))
}

/// `coeff * src` for one 32-byte lane, given the source and the seven
/// precomputed shuffles of it.
///
/// Eight byte-wide multiplies: the source and its six distinct permutations
/// under the swap group `{SWAP1, SWAP2, REV4, SWAP4}`. The first four terms
/// are one GF(2^32) lane multiply; the last four, over the half-swapped
/// source, are the other.
#[archmage::attune(v3_gfni_crypto)]
fn scale(x: __m256i, lane: &Lane) -> __m256i {
    _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(x, lane.same_a),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s1), lane.cross_a),
            ),
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s2), lane.same_b),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.rev4), lane.cross_b),
            ),
        ),
        _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s4), lane.same_c),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s1_4), lane.cross_c),
            ),
            _mm256_xor_si256(
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.s2_4), lane.same_d),
                _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(x, lane.rev8), lane.cross_d),
            ),
        ),
    )
}

/// Broadcast tiles and shuffle masks, materialized once per kernel call.
struct Lane {
    same_a: __m256i,
    cross_a: __m256i,
    same_b: __m256i,
    cross_b: __m256i,
    same_c: __m256i,
    cross_c: __m256i,
    same_d: __m256i,
    cross_d: __m256i,
    s1: __m256i,
    s2: __m256i,
    rev4: __m256i,
    s4: __m256i,
    s1_4: __m256i,
    s2_4: __m256i,
    rev8: __m256i,
}

#[archmage::attune(v3_gfni_crypto)]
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
        s1: load_mask(&SWAP1),
        s2: load_mask(&SWAP2),
        rev4: load_mask(&REV4),
        s4: load_mask(&SWAP4),
        s1_4: load_mask(&SWAP1_4),
        s2_4: load_mask(&SWAP2_4),
        rev8: load_mask(&REV8),
    }
}

/// Precomputed constants for lane-parallel `Rijndael64` elementwise
/// multiplication over 256-bit vectors.
struct ElemMasks256 {
    s1: __m256i,
    s2: __m256i,
    rev4: __m256i,
    s4: __m256i,
    s1_4: __m256i,
    s2_4: __m256i,
    rev8: __m256i,
    even8: __m256i,
    delta16_even: __m256i,
    even16: __m256i,
    d32_0: __m256i,
    d32_1: __m256i,
    even32: __m256i,
    d64: [__m256i; 4],
}

#[archmage::attune(v3_gfni_crypto)]
fn elem_masks_256() -> ElemMasks256 {
    let tiles = crate::kernel::tables::gf32_tiles(Elem::<Rijndael32Field>::from_raw(0x2000_0000));
    ElemMasks256 {
        s1: load_mask(&SWAP1),
        s2: load_mask(&SWAP2),
        rev4: load_mask(&REV4),
        s4: load_mask(&SWAP4),
        s1_4: load_mask(&SWAP1_4),
        s2_4: load_mask(&SWAP2_4),
        rev8: load_mask(&REV8),
        even8: _mm256_set1_epi16(0x00ff),
        delta16_even: _mm256_set1_epi16(i16::from_ne_bytes([0x20, 0x00])),
        even16: _mm256_set1_epi32(0x0000_ffff),
        d32_0: _mm256_set1_epi32(i32::from_ne_bytes([0x00, 0x20, 0x00, 0x00])),
        d32_1: _mm256_set1_epi32(i32::from_ne_bytes([0x6c, 0x20, 0x00, 0x00])),
        even32: _mm256_set1_epi64x(0x0000_0000_ffff_ffff),
        d64: [
            set1_tile(u64::from(tiles[0])),
            set1_tile(u64::from(tiles[1])),
            set1_tile(u64::from(tiles[2])),
            set1_tile(u64::from(tiles[3])),
        ],
    }
}

/// Lane-parallel `Rijndael64` multiply (`w^2 + w + 0x2000_0000`) across 4 pairs.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn mul64_vec(x: __m256i, y: __m256i, m: &ElemMasks256) -> __m256i {
    let direct = gf32_mul_256(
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
    let crossed = gf32_mul_256(
        x,
        _mm256_shuffle_epi8(y, m.s4),
        m.s1,
        m.s2,
        m.rev4,
        m.even8,
        m.delta16_even,
        m.even16,
        m.d32_0,
        m.d32_1,
    );
    let delta_bd = _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, m.s4), m.d64[0]),
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, m.s1_4), m.d64[1]),
        ),
        _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, m.s2_4), m.d64[2]),
            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, m.rev8), m.d64[3]),
        ),
    );
    let constant = _mm256_xor_si256(direct, delta_bd);
    let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, m.s4));
    let extension = _mm256_xor_si256(cross_sum, direct);
    _mm256_xor_si256(
        _mm256_and_si256(constant, m.even32),
        _mm256_andnot_si256(m.even32, extension),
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
    coeff: Elem<Rijndael64Field>,
    tiles: [u64; 8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf64::mul_add_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(8),
        "gf64::mul_add_gfni: buffer of {} bytes is not a whole number of 8-byte elements",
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
    // Every 32-byte lane is a whole number of 8-byte elements, so the tail
    // starts on an element boundary.
    scalar::mul_add::<Rijndael64Field>(dst_tail, coeff, src_tail);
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
    coeff: Elem<Rijndael64Field>,
    tiles: [u64; 8],
) {
    assert!(
        dst.len().is_multiple_of(8),
        "gf64::mul_assign_gfni: buffer of {} bytes is not a whole number of 8-byte elements",
        dst.len(),
    );
    let l = lane(tiles);
    let (lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in lanes.iter_mut() {
        let x = _mm256_loadu_si256(&*dst_lane);
        let r = scale(x, &l);
        _mm256_storeu_si256(dst_lane, r);
    }
    scalar::mul_assign::<Rijndael64Field>(dst_tail, coeff);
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
    coeff: Elem<Rijndael64Field>,
    tiles: [u64; 8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "gf64::mul_into_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert!(
        dst.len().is_multiple_of(8),
        "gf64::mul_into_gfni: buffer of {} bytes is not a whole number of 8-byte elements",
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
    scalar::mul_assign::<Rijndael64Field>(dst_tail, coeff);
}

/// `dst[i] = a[i] * b[i]` over interleaved `Rijndael64` elements using GFNI.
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
    check_equal("gf64::mul_elementwise_gfni", "dst", dst.len(), "a", a.len());
    check_equal("gf64::mul_elementwise_gfni", "dst", dst.len(), "b", b.len());
    check_elem_multiple("gf64::mul_elementwise_gfni", dst.len(), 8);
    let m = elem_masks_256();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm256_loadu_si256(a_lane);
        let y = _mm256_loadu_si256(b_lane);
        _mm256_storeu_si256(dst_lane, mul64_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let r = mul64_vec(_mm256_loadu_si256(&x_buf), _mm256_loadu_si256(&y_buf), &m);
        _mm256_storeu_si256(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// `dst[i] *= src[i]` over interleaved `Rijndael64` elements using GFNI.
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
        "gf64::mul_elementwise_assign_gfni",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("gf64::mul_elementwise_assign_gfni", dst.len(), 8);
    let m = elem_masks_256();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(&*dst_lane);
        let y = _mm256_loadu_si256(src_lane);
        _mm256_storeu_si256(dst_lane, mul64_vec(x, y, &m));
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(dst_rest);
        y_buf[..len].copy_from_slice(src_rest);
        let r = mul64_vec(_mm256_loadu_si256(&x_buf), _mm256_loadu_si256(&y_buf), &m);
        _mm256_storeu_si256(&mut out_buf, r);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// Inner product `sum(a[i] * b[i])` over interleaved `Rijndael64` elements
/// using GFNI with deferred tower reduction.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_gfni(_token: archmage::X64V3GfniCryptoToken, a: &[u8], b: &[u8]) -> u64 {
    check_equal("gf64::dot_product_gfni", "a", a.len(), "b", b.len());
    check_elem_multiple("gf64::dot_product_gfni", a.len(), 8);
    if a.is_empty() {
        return 0;
    }
    let s1 = load_mask(&SWAP1);
    let s2 = load_mask(&SWAP2);
    let rev4 = load_mask(&REV4);
    let s4 = load_mask(&SWAP4);
    let s1_4 = load_mask(&SWAP1_4);
    let s2_4 = load_mask(&SWAP2_4);
    let rev8 = load_mask(&REV8);
    let mut acc = [_mm256_setzero_si256(); 8];
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let x = _mm256_loadu_si256(a_lane);
        let y = _mm256_loadu_si256(b_lane);
        acc[0] = _mm256_xor_si256(acc[0], _mm256_gf2p8mul_epi8(x, y));
        acc[1] = _mm256_xor_si256(acc[1], _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1)));
        acc[2] = _mm256_xor_si256(acc[2], _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s2)));
        acc[3] = _mm256_xor_si256(
            acc[3],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, rev4)),
        );
        acc[4] = _mm256_xor_si256(acc[4], _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s4)));
        acc[5] = _mm256_xor_si256(
            acc[5],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1_4)),
        );
        acc[6] = _mm256_xor_si256(
            acc[6],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s2_4)),
        );
        acc[7] = _mm256_xor_si256(
            acc[7],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, rev8)),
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
        acc[0] = _mm256_xor_si256(acc[0], _mm256_gf2p8mul_epi8(x, y));
        acc[1] = _mm256_xor_si256(acc[1], _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1)));
        acc[2] = _mm256_xor_si256(acc[2], _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s2)));
        acc[3] = _mm256_xor_si256(
            acc[3],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, rev4)),
        );
        acc[4] = _mm256_xor_si256(acc[4], _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s4)));
        acc[5] = _mm256_xor_si256(
            acc[5],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s1_4)),
        );
        acc[6] = _mm256_xor_si256(
            acc[6],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, s2_4)),
        );
        acc[7] = _mm256_xor_si256(
            acc[7],
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, rev8)),
        );
    }
    reduce_gf64_oct(
        hxor_256_to_8(acc[0]),
        hxor_256_to_8(acc[1]),
        hxor_256_to_8(acc[2]),
        hxor_256_to_8(acc[3]),
        hxor_256_to_8(acc[4]),
        hxor_256_to_8(acc[5]),
        hxor_256_to_8(acc[6]),
        hxor_256_to_8(acc[7]),
    )
    .to_raw()
}
