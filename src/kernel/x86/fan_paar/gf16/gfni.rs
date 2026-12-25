//! GFNI GF(2^16) Fan–Paar tower kernels over 32-byte lanes.
//!
//! The Fan–Paar byte subfield (`FanPaar8`: `GF(2) -> GF(2^2) -> GF(2^4) ->
//! GF(2^8)`) is isomorphic to the AES byte field (`0x11B`). Conjugating by the
//! compile-time `VGF2P8AFFINEQB` matrix pair `(FP_TO_AES_FWD, FP_TO_AES_INV)`
//! turns every Fan–Paar GF(2^16) lane multiply into two `VGF2P8MULB` ops in
//! AES coordinates:
//!
//! - Single-row ops pay one forward affine on `src` and one inverse affine on
//!   the product per lane (4 GFNI ops per 32 bytes instead of 21+ `VPSHUFB` ops).
//! - Gather accumulates in AES coordinates across each group of four sources,
//!   amortizing `FP_TO_AES_INV` over four sources (no `FP_TO_AES_FWD` on `dst`).
//! - Matrix transforms each source once per term block and applies
//!   `FP_TO_AES_INV` once per output row per block, so inner loops run at
//!   native `VGF2P8MULB` rate.
//!
//! Every entry is 100% safe `#[archmage::attune]` code with zero `unsafe`.

use super::super::super::gf16::{broadcast_words, check_elements};
use crate::field::{Elem, Field};
use crate::kernel::Matrix;
use crate::kernel::proven_checks::check_terms;
use crate::kernel::tables::TowerCoeff;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `PSHUFB` control exchanging the two bytes of every 16-bit element.
const SWAP_ADJACENT: [u8; 32] = [
    1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13,
    12, 15, 14,
];

/// Reference multiply in `GF(2^8) / 0x11B`.
const fn aes_mul_const(mut a: u8, b: u8) -> u8 {
    let mut acc = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b >> i) & 1 != 0 {
            acc ^= a;
        }
        let overflow = a & 0x80 != 0;
        a <<= 1;
        if overflow {
            a ^= 0x1b;
        }
        i += 1;
    }
    acc
}

/// Smallest root `r` in `GF(2^8) / 0x11B` of `X^2 + c1 * X + 1 = 0`.
const fn find_quad_root(c1: u8) -> u8 {
    let mut candidate = 2u16;
    while candidate < 256 {
        let r = candidate.to_le_bytes()[0];
        if aes_mul_const(r, r) ^ aes_mul_const(c1, r) ^ 1 == 0 {
            return r;
        }
        candidate += 1;
    }
    panic!("quadratic tower step splits in GF(2^8)")
}

/// `VGF2P8AFFINEQB` matrix qword from the images of basis vectors `1 << k`.
const fn linear_map(columns: [u8; 8]) -> u64 {
    let mut map = 0u64;
    let mut r = 0;
    while r < 8 {
        let mut row = 0u8;
        let mut k = 0;
        while k < 8 {
            row |= ((columns[k] >> (7 - r)) & 1) << k;
            k += 1;
        }
        map |= (row as u64) << (8 * r);
        r += 1;
    }
    map
}

/// Preimage columns of a bijective byte-linear map.
const fn inverse_columns(columns: [u8; 8]) -> [u8; 8] {
    let mut inverse = [0u8; 8];
    let mut basis = 0;
    while basis < 8 {
        let mut candidate = 0u16;
        loop {
            assert!(candidate < 256, "tower isomorphism is bijective");
            let value = candidate.to_le_bytes()[0];
            let mut image = 0u8;
            let mut bit = 0;
            while bit < 8 {
                if (value >> bit) & 1 != 0 {
                    image ^= columns[bit];
                }
                bit += 1;
            }
            if image == 1 << basis {
                inverse[basis] = value;
                break;
            }
            candidate += 1;
        }
        basis += 1;
    }
    inverse
}

/// Applies a `VGF2P8AFFINEQB` matrix qword to a single byte in `const fn`.
#[allow(clippy::cast_possible_truncation)]
pub(super) const fn apply_affine(map: u64, x: u8) -> u8 {
    let mut out = 0u8;
    let mut b = 0u8;
    while b < 8 {
        let row = (map >> (8 * (7 - b))) as u8;
        let parity = (row & x).count_ones() & 1;
        out |= (parity as u8) << b;
        b += 1;
    }
    out
}

/// Tower isomorphism `phi: FanPaar8 -> AES (0x11B)` and its inverse, plus
/// `phi(0x10)` (the `FanPaar16` relation's linear coefficient in AES basis).
struct FpAesIso {
    forward: u64,
    inverse: u64,
    alpha_aes: u8,
}

const fn build_fp_aes_iso() -> FpAesIso {
    // FanPaar2: t1^2 + t1 + 1 = 0 (basis bit 1 = 0x02)
    // FanPaar4: t2^2 + t1*t2 + 1 = 0 (basis bit 2 = 0x04)
    // FanPaar8: t3^2 + t2*t3 + 1 = 0 (basis bit 4 = 0x10)
    let r1 = find_quad_root(1);
    let r2 = find_quad_root(r1);
    let r3 = find_quad_root(r2);
    let mut columns = [0u8; 8];
    let mut b = 0;
    while b < 8 {
        let mut v = 1u8;
        if b & 1 != 0 {
            v = aes_mul_const(v, r1);
        }
        if b & 2 != 0 {
            v = aes_mul_const(v, r2);
        }
        if b & 4 != 0 {
            v = aes_mul_const(v, r3);
        }
        columns[b] = v;
        b += 1;
    }
    FpAesIso {
        forward: linear_map(columns),
        inverse: linear_map(inverse_columns(columns)),
        alpha_aes: r3,
    }
}

const FP_AES_ISO: FpAesIso = build_fp_aes_iso();

/// Forward `VGF2P8AFFINEQB` matrix mapping `FanPaar8` bytes into AES `0x11B`.
pub(super) const FP_TO_AES_FWD: u64 = FP_AES_ISO.forward;

/// Inverse `VGF2P8AFFINEQB` matrix mapping AES `0x11B` bytes back to `FanPaar8`.
pub(super) const FP_TO_AES_INV: u64 = FP_AES_ISO.inverse;

/// Image of the `FanPaar16` relation coefficient `0x10` in AES `0x11B`.
pub(super) const FP_ALPHA_AES: u8 = FP_AES_ISO.alpha_aes;

/// Derive AES-coordinate alternating broadcast factors for a raw `FanPaar16`
/// coefficient.
///
/// In `FanPaar16` (`t^2 + 0x10 * t + 1 = 0`), multiplying `(x0, x1)` by
/// `(c0, c1)` yields `(c0*x0 ^ c1*x1, (c0 ^ 0x10*c1)*x1 ^ c1*x0)`. Mapping
/// `c0, c1` into AES basis via `phi` keeps the exact same formula under
/// `VGF2P8MULB` with `alpha_aes = phi(0x10)`.
#[inline]
#[must_use]
pub const fn fp_tower_coeff(raw: u16) -> TowerCoeff {
    let [c0, c1] = raw.to_le_bytes();
    let a0 = apply_affine(FP_TO_AES_FWD, c0);
    let a1 = apply_affine(FP_TO_AES_FWD, c1);
    let same = u16::from_le_bytes([a0, a0 ^ aes_mul_const(FP_ALPHA_AES, a1)]);
    let cross = u16::from_le_bytes([a1, a1]);
    TowerCoeff {
        coeff: raw,
        same,
        cross,
    }
}

/// Random access to AES-basis `FanPaar16` broadcast pairs for blocked gather
/// and scatter kernels.
pub trait FpCoeffs {
    /// Number of coefficients.
    fn count(&self) -> usize;
    /// AES-basis broadcast pair for coefficient `index`.
    fn compact(&self, index: usize) -> TowerCoeff;
}

impl FpCoeffs for [TowerCoeff] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }
    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        self[index]
    }
}

impl FpCoeffs for [u16] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }
    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        fp_tower_coeff(self[index])
    }
}

impl<F: Field<Raw = u16>> FpCoeffs for [Elem<F>] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }
    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        fp_tower_coeff(self[index].to_raw())
    }
}

#[cfg(feature = "alloc")]
impl<F: Field<Raw = u16>> FpCoeffs for alloc::vec::Vec<Elem<F>> {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }
    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        fp_tower_coeff(self[index].to_raw())
    }
}

impl<F: Field<Raw = u16>, const N: usize> FpCoeffs for [Elem<F>; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }
    #[inline]
    fn compact(&self, index: usize) -> TowerCoeff {
        fp_tower_coeff(self[index].to_raw())
    }
}

/// Replicate a 16-bit broadcast halfword into a 32-bit dword so inner loops
/// emit load-only `vpbroadcastd` instead of port-5 `vpbroadcastw`.
#[inline(always)]
const fn pack_word_d(w: i16) -> i32 {
    let u = w.cast_unsigned() as u32;
    (u | (u << 16)).cast_signed()
}

#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn swap_mask_256() -> __m256i {
    _mm256_loadu_si256(&SWAP_ADJACENT)
}

#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn scale_aes_256(x_aes: __m256i, sw_aes: __m256i, same: __m256i, cross: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_gf2p8mul_epi8(x_aes, same),
        _mm256_gf2p8mul_epi8(sw_aes, cross),
    )
}

#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn scale_aes_128(x_aes: __m128i, sw_aes: __m128i, same: __m128i, cross: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_gf2p8mul_epi8(x_aes, same),
        _mm_gf2p8mul_epi8(sw_aes, cross),
    )
}

/// Multiply a staged sub-16-byte `FanPaar16` slice through one 128-bit GFNI
/// lane multiply; padding stays zero and is never copied out.
#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn scale_tail_128(
    bytes: &[u8],
    fwd: __m128i,
    inv: __m128i,
    swap: __m128i,
    same: __m128i,
    cross: __m128i,
) -> [u8; 16] {
    let mut staged = [0u8; 16];
    staged[..bytes.len()].copy_from_slice(bytes);
    let x_aes = _mm_gf2p8affine_epi64_epi8::<0>(_mm_loadu_si128(&staged), fwd);
    let p_aes = scale_aes_128(x_aes, _mm_shuffle_epi8(x_aes, swap), same, cross);
    let p = _mm_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
    let mut out = [0u8; 16];
    _mm_storeu_si128(&mut out, p);
    out
}

/// `dst ^= coeff * src` over `FanPaar16` using a pre-derived `TowerCoeff`.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn mul_add_gfni_compact(dst: &mut [u8], coeff: TowerCoeff, src: &[u8]) {
    let (same_w, cross_w) = broadcast_words(coeff);
    let same = _mm256_set1_epi16(same_w);
    let cross = _mm256_set1_epi16(cross_w);
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dl, _) = dst_tile.as_chunks_mut::<32>();
        let (sl, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dl.iter_mut().zip(sl) {
            let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(src_lane), fwd);
            let p_aes = scale_aes_256(x_aes, _mm256_shuffle_epi8(x_aes, swap), same, cross);
            let p = _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
            let d = _mm256_loadu_si256(&*dst_lane);
            _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, p));
        }
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(src_lane), fwd);
        let p_aes = scale_aes_256(x_aes, _mm256_shuffle_epi8(x_aes, swap), same, cross);
        let p = _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
        let d = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, p));
    }

    let fwd128 = _mm256_castsi256_si128(fwd);
    let inv128 = _mm256_castsi256_si128(inv);
    let swap128 = _mm256_castsi256_si128(swap);
    let same128 = _mm256_castsi256_si128(same);
    let cross128 = _mm256_castsi256_si128(cross);
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src16, src_tail) = src_rest.as_chunks::<16>();
    if let (Some(dl), Some(sl)) = (dst16.first_mut(), src16.first()) {
        let x_aes = _mm_gf2p8affine_epi64_epi8::<0>(_mm_loadu_si128(sl), fwd128);
        let p_aes = scale_aes_128(x_aes, _mm_shuffle_epi8(x_aes, swap128), same128, cross128);
        let p = _mm_gf2p8affine_epi64_epi8::<0>(p_aes, inv128);
        let d = _mm_loadu_si128(&*dl);
        _mm_storeu_si128(dl, _mm_xor_si128(d, p));
    }
    if !dst_tail.is_empty() {
        let scaled = scale_tail_128(src_tail, fwd128, inv128, swap128, same128, cross128);
        for (d, &s) in dst_tail.iter_mut().zip(&scaled[..src_tail.len()]) {
            *d ^= s;
        }
    }
}

/// `dst ^= coeff * src` over `FanPaar16` using GFNI (32-byte lanes).
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gfni(token: archmage::X64V3GfniCryptoToken, dst: &mut [u8], coeff: u16, src: &[u8]) {
    check_elements("fan_paar::gf16::mul_add_gfni", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf16::mul_add_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if dst.is_empty() || coeff == 0 {
        return;
    }
    if coeff == 1 {
        crate::kernel::x86::bytes::xor_avx2(token.v3(), dst, src);
        return;
    }
    mul_add_gfni_compact(dst, fp_tower_coeff(coeff), src);
}

/// `dst = coeff * dst` over `FanPaar16` using GFNI (32-byte lanes).
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_gfni(_token: archmage::X64V3GfniCryptoToken, dst: &mut [u8], coeff: u16) {
    check_elements("fan_paar::gf16::mul_assign_gfni", dst.len());
    if dst.is_empty() || coeff == 1 {
        return;
    }
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    let (same_w, cross_w) = broadcast_words(fp_tower_coeff(coeff));
    let same = _mm256_set1_epi16(same_w);
    let cross = _mm256_set1_epi16(cross_w);
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dl, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dl {
            let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(&*dst_lane), fwd);
            let p_aes = scale_aes_256(x_aes, _mm256_shuffle_epi8(x_aes, swap), same, cross);
            _mm256_storeu_si256(dst_lane, _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
        }
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(&*dst_lane), fwd);
        let p_aes = scale_aes_256(x_aes, _mm256_shuffle_epi8(x_aes, swap), same, cross);
        _mm256_storeu_si256(dst_lane, _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
    }

    let fwd128 = _mm256_castsi256_si128(fwd);
    let inv128 = _mm256_castsi256_si128(inv);
    let swap128 = _mm256_castsi256_si128(swap);
    let same128 = _mm256_castsi256_si128(same);
    let cross128 = _mm256_castsi256_si128(cross);
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    if let Some(dl) = dst16.first_mut() {
        let x_aes = _mm_gf2p8affine_epi64_epi8::<0>(_mm_loadu_si128(&*dl), fwd128);
        let p_aes = scale_aes_128(x_aes, _mm_shuffle_epi8(x_aes, swap128), same128, cross128);
        _mm_storeu_si128(dl, _mm_gf2p8affine_epi64_epi8::<0>(p_aes, inv128));
    }
    if !dst_tail.is_empty() {
        let scaled = scale_tail_128(dst_tail, fwd128, inv128, swap128, same128, cross128);
        dst_tail.copy_from_slice(&scaled[..dst_tail.len()]);
    }
}

/// `dst = coeff * src` over `FanPaar16` using GFNI (32-byte lanes).
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeff: u16,
    src: &[u8],
) {
    check_elements("fan_paar::gf16::mul_into_gfni", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf16::mul_into_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if dst.is_empty() {
        return;
    }
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let (same_w, cross_w) = broadcast_words(fp_tower_coeff(coeff));
    let same = _mm256_set1_epi16(same_w);
    let cross = _mm256_set1_epi16(cross_w);
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();

    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dl, _) = dst_tile.as_chunks_mut::<32>();
        let (sl, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dl.iter_mut().zip(sl) {
            let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(src_lane), fwd);
            let p_aes = scale_aes_256(x_aes, _mm256_shuffle_epi8(x_aes, swap), same, cross);
            _mm256_storeu_si256(dst_lane, _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
        }
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(src_lane), fwd);
        let p_aes = scale_aes_256(x_aes, _mm256_shuffle_epi8(x_aes, swap), same, cross);
        _mm256_storeu_si256(dst_lane, _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
    }

    let fwd128 = _mm256_castsi256_si128(fwd);
    let inv128 = _mm256_castsi256_si128(inv);
    let swap128 = _mm256_castsi256_si128(swap);
    let same128 = _mm256_castsi256_si128(same);
    let cross128 = _mm256_castsi256_si128(cross);
    let (dst16, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src16, src_tail) = src_rest.as_chunks::<16>();
    if let (Some(dl), Some(sl)) = (dst16.first_mut(), src16.first()) {
        let x_aes = _mm_gf2p8affine_epi64_epi8::<0>(_mm_loadu_si128(sl), fwd128);
        let p_aes = scale_aes_128(x_aes, _mm_shuffle_epi8(x_aes, swap128), same128, cross128);
        _mm_storeu_si128(dl, _mm_gf2p8affine_epi64_epi8::<0>(p_aes, inv128));
    }
    if !dst_tail.is_empty() {
        let scaled = scale_tail_128(src_tail, fwd128, inv128, swap128, same128, cross128);
        dst_tail.copy_from_slice(&scaled[..dst_tail.len()]);
    }
}

/// Safe `N`-row scatter group: transforms `src` once per lane into AES basis
/// and applies all `N` row products before mapping each result back.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn scatter_group_gfni<const N: usize>(
    rows: [&mut [u8]; N],
    row_len: usize,
    coeffs: [TowerCoeff; N],
    src: &[u8],
    fwd: __m256i,
    inv: __m256i,
    swap: __m256i,
) {
    let mut same = [_mm256_setzero_si256(); N];
    let mut cross = [_mm256_setzero_si256(); N];
    for (k, coeff) in coeffs.iter().enumerate() {
        let (same_w, cross_w) = broadcast_words(*coeff);
        same[k] = _mm256_set1_epi16(same_w);
        cross[k] = _mm256_set1_epi16(cross_w);
    }
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    let tail_start = src_lanes.len() * 32;
    for (w, src_lane) in src_lanes.iter().enumerate() {
        let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(src_lane), fwd);
        let sw_aes = _mm256_shuffle_epi8(x_aes, swap);
        let offset = w * 32;
        for k in 0..N {
            let p_aes = scale_aes_256(x_aes, sw_aes, same[k], cross[k]);
            let p = _mm256_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
            let dst_lane: &mut [u8; 32] = (&mut rows[k][offset..offset + 32])
                .try_into()
                .expect("32-byte scatter lane");
            let d = _mm256_loadu_si256(&*dst_lane);
            _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, p));
        }
    }
    if !src_tail.is_empty() {
        for (k, coeff) in coeffs.iter().enumerate() {
            mul_add_gfni_compact(&mut rows[k][tail_start..row_len], *coeff, src_tail);
        }
    }
}

/// `rows[j] ^= coeffs[j] * src` over `FanPaar16` using GFNI (safe, zero `unsafe`).
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.count()` rows of `row_len`
/// even bytes and `row_len == src.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_scatter_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl FpCoeffs + ?Sized),
    src: &[u8],
) {
    check_elements("fan_paar::gf16::mul_add_scatter_gfni", row_len);
    assert_eq!(
        row_len,
        src.len(),
        "fan_paar::gf16::mul_add_scatter_gfni: row_len is {row_len} bytes but src is {} bytes",
        src.len(),
    );
    let count = coeffs.count();
    let used = count
        .checked_mul(row_len)
        .expect("fan_paar::gf16::mul_add_scatter_gfni: row geometry overflows");
    assert!(
        rows.len() >= used,
        "fan_paar::gf16::mul_add_scatter_gfni: rows is {} bytes but {count} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    if row_len == 0 || count == 0 {
        return;
    }
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut j = 0;
    while j + 4 <= count {
        let group_rows: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        let group_coeffs: [TowerCoeff; 4] = core::array::from_fn(|k| coeffs.compact(j + k));
        scatter_group_gfni::<4>(group_rows, row_len, group_coeffs, src, fwd, inv, swap);
        j += 4;
    }
    if j + 2 <= count {
        let group_rows: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        let group_coeffs: [TowerCoeff; 2] = core::array::from_fn(|k| coeffs.compact(j + k));
        scatter_group_gfni::<2>(group_rows, row_len, group_coeffs, src, fwd, inv, swap);
        j += 2;
    }
    if j < count {
        let row = iter.next().expect("checked row span");
        mul_add_gfni_compact(row, coeffs.compact(j), src);
    }
}

/// Fold `N` sources into `dst` in AES basis, applying `FP_TO_AES_INV` once per group.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn gather_group_gfni<const N: usize, const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: [TowerCoeff; N],
    srcs: [&[u8]; N],
    fwd: __m256i,
    inv: __m256i,
    swap: __m256i,
) {
    let mut same = [_mm256_setzero_si256(); N];
    let mut cross = [_mm256_setzero_si256(); N];
    for (k, coeff) in coeffs.iter().enumerate() {
        let (same_w, cross_w) = broadcast_words(*coeff);
        same[k] = _mm256_set1_epi16(same_w);
        cross[k] = _mm256_set1_epi16(cross_w);
    }
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let tail_start = dst_lanes.len() * 32;
    for (w, dst_lane) in dst_lanes.iter_mut().enumerate() {
        let mut acc_aes = _mm256_setzero_si256();
        for (k, &src) in srcs.iter().enumerate() {
            let (src_lanes, _) = src.as_chunks::<32>();
            let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(&src_lanes[w]), fwd);
            let sw_aes = _mm256_shuffle_epi8(x_aes, swap);
            acc_aes = _mm256_xor_si256(acc_aes, scale_aes_256(x_aes, sw_aes, same[k], cross[k]));
        }
        let sum = _mm256_gf2p8affine_epi64_epi8::<0>(acc_aes, inv);
        let out = if OVERWRITE {
            sum
        } else {
            _mm256_xor_si256(_mm256_loadu_si256(&*dst_lane), sum)
        };
        _mm256_storeu_si256(dst_lane, out);
    }
    if !dst_tail.is_empty() {
        if OVERWRITE {
            dst_tail.fill(0);
        }
        for (k, coeff) in coeffs.iter().enumerate() {
            mul_add_gfni_compact(dst_tail, *coeff, &srcs[k][tail_start..]);
        }
    }
}

/// Shared body for `mul_add_gather_gfni` and `mul_into_gather_gfni`.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn gather_dispatch_gfni<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &(impl FpCoeffs + ?Sized),
    srcs: &[&[u8]],
) {
    let count = coeffs.count();
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();
    let mut i = 0;
    let mut first = OVERWRITE;
    while i + 4 <= count {
        let group: [TowerCoeff; 4] = core::array::from_fn(|k| coeffs.compact(i + k));
        let mut sources: [&[u8]; 4] = [&[]; 4];
        sources.copy_from_slice(&srcs[i..i + 4]);
        if first {
            gather_group_gfni::<4, true>(dst, group, sources, fwd, inv, swap);
            first = false;
        } else {
            gather_group_gfni::<4, false>(dst, group, sources, fwd, inv, swap);
        }
        i += 4;
    }
    if i + 2 <= count {
        let group: [TowerCoeff; 2] = core::array::from_fn(|k| coeffs.compact(i + k));
        let mut sources: [&[u8]; 2] = [&[]; 2];
        sources.copy_from_slice(&srcs[i..i + 2]);
        if first {
            gather_group_gfni::<2, true>(dst, group, sources, fwd, inv, swap);
            first = false;
        } else {
            gather_group_gfni::<2, false>(dst, group, sources, fwd, inv, swap);
        }
        i += 2;
    }
    if i < count {
        if first {
            dst.fill(0);
        }
        mul_add_gfni_compact(dst, coeffs.compact(i), srcs[i]);
    }
}

/// `dst ^= sum(coeffs[i] * srcs[i])` over `FanPaar16` using GFNI (4-source groups).
///
/// # Panics
/// Panics unless `coeffs.count() == srcs.len()` and every source matches `dst`
/// in length with an even byte count.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gather_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeffs: &(impl FpCoeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_elements("fan_paar::gf16::mul_add_gather_gfni", dst.len());
    assert_eq!(
        coeffs.count(),
        srcs.len(),
        "fan_paar::gf16::mul_add_gather_gfni: coefficients is {} but sources is {}",
        coeffs.count(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "fan_paar::gf16::mul_add_gather_gfni: dst is {} bytes but source {index} is {} bytes",
            dst.len(),
            src.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    gather_dispatch_gfni::<false>(dst, coeffs, srcs);
}

/// `dst = sum(coeffs[i] * srcs[i])` over `FanPaar16` using GFNI (4-source groups).
///
/// # Panics
/// Panics unless `coeffs.count() == srcs.len()` and every source matches `dst`
/// in length with an even byte count.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gather_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    coeffs: &(impl FpCoeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_elements("fan_paar::gf16::mul_into_gather_gfni", dst.len());
    assert_eq!(
        coeffs.count(),
        srcs.len(),
        "fan_paar::gf16::mul_into_gather_gfni: coefficients is {} but sources is {}",
        coeffs.count(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "fan_paar::gf16::mul_into_gather_gfni: dst is {} bytes but source {index} is {} bytes",
            dst.len(),
            src.len(),
        );
    }
    if dst.is_empty() {
        return;
    }
    if srcs.is_empty() {
        dst.fill(0);
        return;
    }
    gather_dispatch_gfni::<true>(dst, coeffs, srcs);
}

/// Safe `N`-row matrix group over 64-byte (two-lane) tiles, accumulating in
/// AES basis so `FP_TO_AES_FWD` is paid once per source term and
/// `FP_TO_AES_INV` once per destination row per term block.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn matrix_group_gfni<const N: usize, const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    mut rows: [&mut [u8]; N],
    first: usize,
    span: usize,
    terms: &M,
    fwd: __m256i,
    inv: __m256i,
    swap: __m256i,
) {
    const TERM_BLOCK: usize = 32;
    let full = span / 32 * 32;
    let full2 = span / 64 * 64;
    for block_start in (0..terms.len()).step_by(TERM_BLOCK) {
        let block_len = (terms.len() - block_start).min(TERM_BLOCK);
        let overwrite_block = OVERWRITE && block_start == 0;
        let mut words = [[(0i32, 0i32); N]; TERM_BLOCK];
        for (t, row_words) in words.iter_mut().take(block_len).enumerate() {
            for (k, slot) in row_words.iter_mut().enumerate() {
                let (same, cross) = broadcast_words(terms.coefficient(block_start + t, first + k));
                *slot = (pack_word_d(same), pack_word_d(cross));
            }
        }
        for offset in (0..full2).step_by(64) {
            let mut acc0 = [_mm256_setzero_si256(); N];
            let mut acc1 = [_mm256_setzero_si256(); N];
            for (t, row_words) in words.iter().take(block_len).enumerate() {
                let src = terms.source(block_start + t);
                let s0: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
                let s1: &[u8; 32] = src[offset + 32..offset + 64]
                    .try_into()
                    .expect("32-byte lane");
                let x0 = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(s0), fwd);
                let x1 = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(s1), fwd);
                let sw0 = _mm256_shuffle_epi8(x0, swap);
                let sw1 = _mm256_shuffle_epi8(x1, swap);
                for k in 0..N {
                    let (same_d, cross_d) = row_words[k];
                    let same = _mm256_set1_epi32(same_d);
                    let cross = _mm256_set1_epi32(cross_d);
                    acc0[k] = _mm256_xor_si256(acc0[k], scale_aes_256(x0, sw0, same, cross));
                    acc1[k] = _mm256_xor_si256(acc1[k], scale_aes_256(x1, sw1, same, cross));
                }
            }
            for k in 0..N {
                let p0 = _mm256_gf2p8affine_epi64_epi8::<0>(acc0[k], inv);
                let p1 = _mm256_gf2p8affine_epi64_epi8::<0>(acc1[k], inv);
                let d0: &mut [u8; 32] = (&mut rows[k][offset..offset + 32])
                    .try_into()
                    .expect("32-byte lane");
                let out0 = if overwrite_block {
                    p0
                } else {
                    _mm256_xor_si256(_mm256_loadu_si256(&*d0), p0)
                };
                _mm256_storeu_si256(d0, out0);
                let d1: &mut [u8; 32] = (&mut rows[k][offset + 32..offset + 64])
                    .try_into()
                    .expect("32-byte lane");
                let out1 = if overwrite_block {
                    p1
                } else {
                    _mm256_xor_si256(_mm256_loadu_si256(&*d1), p1)
                };
                _mm256_storeu_si256(d1, out1);
            }
        }
        if full2 < full {
            let offset = full2;
            let mut acc = [_mm256_setzero_si256(); N];
            for (t, row_words) in words.iter().take(block_len).enumerate() {
                let src = terms.source(block_start + t);
                let s: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
                let x = _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_loadu_si256(s), fwd);
                let sw = _mm256_shuffle_epi8(x, swap);
                for k in 0..N {
                    let (same_d, cross_d) = row_words[k];
                    acc[k] = _mm256_xor_si256(
                        acc[k],
                        scale_aes_256(x, sw, _mm256_set1_epi32(same_d), _mm256_set1_epi32(cross_d)),
                    );
                }
            }
            for k in 0..N {
                let p = _mm256_gf2p8affine_epi64_epi8::<0>(acc[k], inv);
                let d: &mut [u8; 32] = (&mut rows[k][offset..offset + 32])
                    .try_into()
                    .expect("32-byte lane");
                let out = if overwrite_block {
                    p
                } else {
                    _mm256_xor_si256(_mm256_loadu_si256(&*d), p)
                };
                _mm256_storeu_si256(d, out);
            }
        }
        if full < span {
            for (k, row) in rows.iter_mut().enumerate() {
                let tail = &mut row[full..span];
                if overwrite_block {
                    tail.fill(0);
                }
                for term in block_start..block_start + block_len {
                    mul_add_gfni_compact(
                        tail,
                        terms.coefficient(term, first + k),
                        &terms.source(term)[full..span],
                    );
                }
            }
        }
    }
}

/// Apply every `(coeffs, src)` term to `nrows` contiguous `FanPaar16` rows.
///
/// # Panics
/// Panics unless `rows` holds at least `nrows * row_len` even bytes, every
/// term supplies `nrows` coefficients, and every source is `row_len` bytes.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_gfni<E>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[E], &[u8])],
) where
    for<'a> [(&'a [E], &'a [u8])]: Matrix<TowerCoeff>,
{
    check_elements("fan_paar::gf16::mul_add_matrix_gfni", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("fan_paar::gf16::mul_add_matrix_gfni: row geometry overflows");
    assert!(
        rows.len() >= used,
        "fan_paar::gf16::mul_add_matrix_gfni: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    check_terms("fan_paar::gf16::mul_add_matrix_gfni", row_len, nrows, terms);
    if row_len == 0 || nrows == 0 || terms.is_empty() {
        return;
    }
    mul_add_matrix_gfni_with(token, rows, row_len, nrows, terms);
}

/// Accumulate a `Matrix<TowerCoeff>` provider into contiguous `FanPaar16` rows.
///
/// # Panics
/// Panics if `row_len` is odd, `nrows * row_len` overflows, or `rows` is too short.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_gfni::<false, M>(rows, row_len, nrows, terms);
}

/// Overwrite counterpart of [`mul_add_matrix_gfni_with`].
///
/// # Panics
/// Panics if `row_len` is odd, `nrows * row_len` overflows, or `rows` is too short.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_gfni::<true, M>(rows, row_len, nrows, terms);
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn mul_matrix_contiguous_gfni<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("fan_paar::gf16::mul_matrix_gfni_with", row_len);
    if row_len == 0 || nrows == 0 || (!OVERWRITE && terms.len() == 0) {
        return;
    }
    let used = nrows
        .checked_mul(row_len)
        .expect("fan_paar::gf16::mul_matrix_gfni_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "fan_paar::gf16::mul_matrix_gfni_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    if terms.len() == 0 {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let mut span = row_len;
    for term in 0..terms.len() {
        span = span.min(terms.source(term).len());
    }
    if span == 0 {
        return;
    }
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        matrix_group_gfni::<4, OVERWRITE, M>(group, first, span, terms, fwd, inv, swap);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        matrix_group_gfni::<2, OVERWRITE, M>(group, first, span, terms, fwd, inv, swap);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked row span")];
        matrix_group_gfni::<1, OVERWRITE, M>(group, first, span, terms, fwd, inv, swap);
    }
}

/// Accumulate a `Matrix<TowerCoeff>` provider into independent `FanPaar16` row slices.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_gfni::<false, M>(dsts, terms);
}

/// Overwrite counterpart of [`mul_add_matrix_rows_gfni_with`].
///
/// # Panics
/// Panics unless every destination and source slice shares the same even length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_gfni::<true, M>(dsts, terms);
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn mul_matrix_rows_gfni<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    if dsts.is_empty() {
        return;
    }
    let row_len = dsts[0].len();
    check_elements("fan_paar::gf16::mul_matrix_rows_gfni_with", row_len);
    for dst in dsts.iter() {
        assert_eq!(dst.len(), row_len);
    }
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 {
        return;
    }
    if terms.len() == 0 {
        if OVERWRITE {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
        }
        return;
    }
    let nrows = dsts.len();
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group_gfni::<4, OVERWRITE, M>(
            [r0, r1, r2, r3],
            first,
            row_len,
            terms,
            fwd,
            inv,
            swap,
        );
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group_gfni::<2, OVERWRITE, M>([r0, r1], first, row_len, terms, fwd, inv, swap);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group_gfni::<1, OVERWRITE, M>([r0], first, row_len, terms, fwd, inv, swap);
    }
}

/// Elementwise product of two 32-byte `FanPaar16` vectors in AES coordinates.
///
/// Under `t^2 + alpha_aes * t + 1 = 0`:
/// - `direct = [ac, bd]`
/// - `crossed = [ad, bc]`
/// - even byte = `ac ^ bd`
/// - odd byte = `ad ^ bc ^ alpha_aes * bd`
#[inline]
#[archmage::attune(v3_gfni_crypto)]
fn elem_mul_256(
    x: __m256i,
    y: __m256i,
    fwd: __m256i,
    inv: __m256i,
    swap: __m256i,
    even: __m256i,
    alpha_odd: __m256i,
) -> __m256i {
    let x_aes = _mm256_gf2p8affine_epi64_epi8::<0>(x, fwd);
    let y_aes = _mm256_gf2p8affine_epi64_epi8::<0>(y, fwd);
    let direct = _mm256_gf2p8mul_epi8(x_aes, y_aes);
    let crossed = _mm256_gf2p8mul_epi8(x_aes, _mm256_shuffle_epi8(y_aes, swap));
    let constant = _mm256_xor_si256(direct, _mm256_shuffle_epi8(direct, swap));
    let alpha_bd = _mm256_gf2p8mul_epi8(direct, alpha_odd);
    let extension = _mm256_xor_si256(
        _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap)),
        alpha_bd,
    );
    let prod_aes = _mm256_xor_si256(
        _mm256_and_si256(constant, even),
        _mm256_andnot_si256(even, extension),
    );
    _mm256_gf2p8affine_epi64_epi8::<0>(prod_aes, inv)
}

/// `dst[i] = a[i] * b[i]` over `FanPaar16` using GFNI (32-byte lanes).
///
/// # Panics
/// Panics unless all three slices share the same even byte length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    check_elements("fan_paar::gf16::mul_elementwise_gfni", dst.len());
    assert_eq!(
        dst.len(),
        a.len(),
        "fan_paar::gf16::mul_elementwise_gfni: dst is {} bytes but a is {} bytes",
        dst.len(),
        a.len(),
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "fan_paar::gf16::mul_elementwise_gfni: dst is {} bytes but b is {} bytes",
        dst.len(),
        b.len(),
    );
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();
    let even = _mm256_set1_epi16(0x00ff);
    let alpha_odd = _mm256_set1_epi16(i16::from_ne_bytes([0, FP_ALPHA_AES]));
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dl, al), bl) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let p = elem_mul_256(
            _mm256_loadu_si256(al),
            _mm256_loadu_si256(bl),
            fwd,
            inv,
            swap,
            even,
            alpha_odd,
        );
        _mm256_storeu_si256(dl, p);
    }
    if !dst_tail.is_empty() {
        let len = dst_tail.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(a_tail);
        y_buf[..len].copy_from_slice(b_tail);
        let p = elem_mul_256(
            _mm256_loadu_si256(&x_buf),
            _mm256_loadu_si256(&y_buf),
            fwd,
            inv,
            swap,
            even,
            alpha_odd,
        );
        _mm256_storeu_si256(&mut out_buf, p);
        dst_tail.copy_from_slice(&out_buf[..len]);
    }
}

/// `dst[i] *= src[i]` over `FanPaar16` using GFNI (32-byte lanes).
///
/// # Panics
/// Panics unless both slices share the same even byte length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    src: &[u8],
) {
    check_elements("fan_paar::gf16::mul_elementwise_assign_gfni", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf16::mul_elementwise_assign_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    let fwd = _mm256_set1_epi64x(FP_TO_AES_FWD.cast_signed());
    let inv = _mm256_set1_epi64x(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_256();
    let even = _mm256_set1_epi16(0x00ff);
    let alpha_odd = _mm256_set1_epi16(i16::from_ne_bytes([0, FP_ALPHA_AES]));
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dl, sl) in dst_lanes.iter_mut().zip(src_lanes) {
        let p = elem_mul_256(
            _mm256_loadu_si256(&*dl),
            _mm256_loadu_si256(sl),
            fwd,
            inv,
            swap,
            even,
            alpha_odd,
        );
        _mm256_storeu_si256(dl, p);
    }
    if !dst_tail.is_empty() {
        let len = dst_tail.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(dst_tail);
        y_buf[..len].copy_from_slice(src_tail);
        let p = elem_mul_256(
            _mm256_loadu_si256(&x_buf),
            _mm256_loadu_si256(&y_buf),
            fwd,
            inv,
            swap,
            even,
            alpha_odd,
        );
        _mm256_storeu_si256(&mut out_buf, p);
        dst_tail.copy_from_slice(&out_buf[..len]);
    }
}

/// Scalar-field witness helper reused by tests to double-check `fp_tower_coeff`.
#[cfg(test)]
#[allow(dead_code)]
pub(super) fn _unused_fp16_type(_: Elem<crate::field::binary::tower::FanPaar16Field>) {}
