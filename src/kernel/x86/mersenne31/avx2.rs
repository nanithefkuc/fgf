//! Mersenne31 (`u32` lanes) AVX2 kernels.
//!
//! Eight lanes per vector. `2^31 ≡ 1 (mod p)`, so a multiply folds the
//! 62-bit product with a mask/shift/add and one conditional subtract; the
//! products come from `vpmuludq` on the even and odd 32-bit lanes. Serves
//! the `V3`/`V3GfniCrypto` backends: each entry is a safe capability-token
//! function taking an `X64V3Token` and validating its own geometry.
//!
//! The lane helpers are shared with the `QuadMersenne31` kernels, whose
//! limbs are these lanes.

use super::P;
use super::sse42::{addmod_sse42, hsum_128_mod};
use crate::field::Elem;
use crate::field::mersenne31::{self, Mersenne31};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::{prime, scalar};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Canonicalize arbitrary raw `u32` lanes below `p` in two unconditional
/// subtract-and-min steps. Every lane value fits `0..=2p + 1`
/// (`u32::MAX == 2p + 1`): `min(x, x - p)` lands in `0..=p + 1`, and the
/// second step lands in `0..=p - 1`.
#[archmage::attune(v3)]
pub(in crate::kernel::x86) fn min_chain_avx2(x: __m256i, p: __m256i) -> __m256i {
    let u = _mm256_min_epu32(x, _mm256_sub_epi32(x, p));
    _mm256_min_epu32(u, _mm256_sub_epi32(u, p))
}

/// Reduce multiplication inputs to `0..=p`, retaining redundant zero.
///
/// Lanes without their high bit set already meet `mulmod_avx2`'s range.
/// Other vectors canonicalize before the product, including raw aliases.
#[archmage::attune(v3)]
#[must_use]
fn mul_input(x: __m256i, p: __m256i) -> __m256i {
    if _mm256_movemask_ps(_mm256_castsi256_ps(x)) == 0 {
        x
    } else {
        min_chain_avx2(x, p)
    }
}

/// `a * b (mod p)` over eight 31-bit lanes (`0..=p` in, canonical out).
///
/// Doubled-odd-limb form: `vpmuludq` on the even lanes and on the odd lanes
/// shifted down 31 (doubling them), blend-based recombination, one Mersenne
/// fold and one conditional subtract. Twelve arithmetic ops per vector; the
/// odd-lane gather is a port-5 `movehdup`, not a shift.
#[archmage::attune(v3)]
#[must_use]
pub(in crate::kernel::x86) fn mulmod_avx2(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let a_odd = _mm256_srli_epi64::<31>(a); // odd lanes, doubled
    let b_odd = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(b)));
    let prod_odd_dbl = _mm256_mul_epu32(a_odd, b_odd);
    let prod_evn = _mm256_mul_epu32(a, b);
    let prod_odd_lo = _mm256_slli_epi64::<31>(prod_odd_dbl);
    let prod_evn_hi = _mm256_srli_epi64::<31>(prod_evn);
    let lo_dirty = _mm256_blend_epi32::<0b1010_1010>(prod_evn, prod_odd_lo);
    let hi = _mm256_blend_epi32::<0b1010_1010>(prod_evn_hi, prod_odd_dbl);
    let lo = _mm256_and_si256(lo_dirty, p);
    let t = _mm256_add_epi32(lo, hi); // per dword < 2^32; t = p ⇒ prod ≡ 0
    _mm256_min_epu32(t, _mm256_sub_epi32(t, p))
}

/// `true` when every `u32` lane across all eight vectors is strictly below `p`
/// (`0..=0x7FFF_FFFE`). Redundant zero (`0x7FFF_FFFF == p`) and all higher
/// aliases fail this check and fall back to `min_chain_avx2`, so outputs are
/// always strictly canonical (`0..p`).
#[archmage::attune(v3)]
fn tile_strictly_below_p(vd: [__m256i; 4], vs: [__m256i; 4], p: __m256i) -> bool {
    let max_d = _mm256_max_epu32(
        _mm256_max_epu32(vd[0], vd[1]),
        _mm256_max_epu32(vd[2], vd[3]),
    );
    let max_s = _mm256_max_epu32(
        _mm256_max_epu32(vs[0], vs[1]),
        _mm256_max_epu32(vs[2], vs[3]),
    );
    let max_all = _mm256_max_epu32(max_d, max_s);
    let any_ge = _mm256_cmpeq_epi32(_mm256_min_epu32(max_all, p), p);
    _mm256_movemask_ps(_mm256_castsi256_ps(any_ge)) == 0
}

/// `dst += src (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal and every stored lane is strictly
/// canonical (`0..p`). Each 128-byte tile screens all eight vectors for
/// `lane < p` (rejecting redundant zero `0x7FFF_FFFF` as well as high-bit
/// aliases): clean tiles skip per-vector `min_chain_avx2`, and dirty tiles
/// canonicalize the loaded vectors before summing. Canonical operands sum to
/// at most `2p - 2`, so one final subtract-and-min completes the reduction.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::add_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        let vd = [
            _mm256_loadu_si256(&dst_lanes[0]),
            _mm256_loadu_si256(&dst_lanes[1]),
            _mm256_loadu_si256(&dst_lanes[2]),
            _mm256_loadu_si256(&dst_lanes[3]),
        ];
        let vs = [
            _mm256_loadu_si256(&src_lanes[0]),
            _mm256_loadu_si256(&src_lanes[1]),
            _mm256_loadu_si256(&src_lanes[2]),
            _mm256_loadu_si256(&src_lanes[3]),
        ];
        if tile_strictly_below_p(vd, vs, p) {
            for ((dst_lane, &d), &s) in dst_lanes.iter_mut().zip(vd.iter()).zip(vs.iter()) {
                let sum = _mm256_add_epi32(d, s); // <= 2p - 2
                _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
            }
        } else {
            for ((dst_lane, &d), &s) in dst_lanes.iter_mut().zip(vd.iter()).zip(vs.iter()) {
                let d = min_chain_avx2(d, p);
                let s = min_chain_avx2(s, p);
                let sum = _mm256_add_epi32(d, s); // <= 2p - 2
                _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
            }
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        let sum = _mm256_add_epi32(d, s); // <= 2p - 2
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
    }
    prime::add_assign::<Mersenne31>(dst_tail, src_tail);
}

/// `dst -= src (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal and every stored lane is strictly
/// canonical (`0..p`). Each 128-byte tile screens all eight vectors for
/// `lane < p` (rejecting redundant zero `0x7FFF_FFFF` as well as high-bit
/// aliases): clean tiles skip per-vector `min_chain_avx2`, and dirty tiles
/// canonicalize the loaded vectors before subtracting. The wrapping difference
/// of canonical operands is already canonical after one unsigned min with its
/// `+p` fixup: a nonnegative difference stays below `p`, a negative one wraps
/// and the fixup restores the residue.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::sub_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        let vd = [
            _mm256_loadu_si256(&dst_lanes[0]),
            _mm256_loadu_si256(&dst_lanes[1]),
            _mm256_loadu_si256(&dst_lanes[2]),
            _mm256_loadu_si256(&dst_lanes[3]),
        ];
        let vs = [
            _mm256_loadu_si256(&src_lanes[0]),
            _mm256_loadu_si256(&src_lanes[1]),
            _mm256_loadu_si256(&src_lanes[2]),
            _mm256_loadu_si256(&src_lanes[3]),
        ];
        if tile_strictly_below_p(vd, vs, p) {
            for ((dst_lane, &d), &s) in dst_lanes.iter_mut().zip(vd.iter()).zip(vs.iter()) {
                let diff = _mm256_sub_epi32(d, s); // wraps iff negative
                _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
            }
        } else {
            for ((dst_lane, &d), &s) in dst_lanes.iter_mut().zip(vd.iter()).zip(vs.iter()) {
                let d = min_chain_avx2(d, p);
                let s = min_chain_avx2(s, p);
                let diff = _mm256_sub_epi32(d, s); // wraps iff negative
                _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
            }
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let s = min_chain_avx2(_mm256_loadu_si256(src_lane), p);
        let diff = _mm256_sub_epi32(d, s); // wraps iff negative
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
    }
    prime::sub_assign::<Mersenne31>(dst_tail, src_tail);
}

/// `dst += coeff * src (mod p)`, Mersenne31, AVX2.
///
/// A zero coefficient leaves `dst` untouched, mirroring the portable
/// reference. The source canonicalizes through `mul_input` and the product
/// stays canonical, so the destination needs only the redundant range
/// `0..=p` (retaining redundant zero): `prod + dst <= 2p - 1`, and the
/// single trailing subtract-and-min canonicalizes every raw lane bit
/// pattern. Every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_add_avx2", dst.len(), 4);
    // The coefficient is loop-invariant: reduce the raw word once. Raw
    // (non-canonical) coefficient words stay legal inputs, and the zero
    // check below runs on the value, matching the portable reference.
    let folded = (coeff & crate::field::mersenne31::MODULUS) + (coeff >> 31);
    let c = if folded >= crate::field::mersenne31::MODULUS {
        folded - crate::field::mersenne31::MODULUS
    } else {
        folded
    };
    if c == 0 {
        return;
    }
    let p = _mm256_set1_epi32(P);
    let cred = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let prod = mulmod_avx2(cred, mul_input(_mm256_loadu_si256(src_lane), p), p);
            let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
            let sum = _mm256_add_epi32(d, prod); // <= 2p - 1
            let u = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
            _mm256_storeu_si256(dst_lane, u);
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let prod = mulmod_avx2(cred, mul_input(_mm256_loadu_si256(src_lane), p), p);
        let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        let sum = _mm256_add_epi32(d, prod);
        let u = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
        _mm256_storeu_si256(dst_lane, u);
    }
    prime::mul_add::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(coeff), src_tail);
}

/// `dst *= coeff (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical. `coeff` is canonicalized on
/// entry.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u32) {
    check_elem_multiple("mersenne31::mul_assign_avx2", dst.len(), 4);
    // Reduce the raw word once; the unit check runs on the value, matching
    // the portable reference.
    let folded = (coeff & crate::field::mersenne31::MODULUS) + (coeff >> 31);
    let c = if folded >= crate::field::mersenne31::MODULUS {
        folded - crate::field::mersenne31::MODULUS
    } else {
        folded
    };
    if c == 1 {
        return;
    }
    let p = _mm256_set1_epi32(P);
    let cred = _mm256_set1_epi32(c as i32);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dst_lanes {
            let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
            _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, d, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, d, p));
    }
    prime::mul_assign::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(coeff));
}

/// `dst = coeff * src (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical. `coeff` is canonicalized on
/// entry.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
    check_equal(
        "mersenne31::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_into_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    // The coefficient is loop-invariant: canonicalize the raw broadcast
    // once. Raw (non-canonical) coefficient lanes stay legal inputs.
    let cred = mul_input(_mm256_set1_epi32(coeff as i32), p);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = mul_input(_mm256_loadu_si256(src_lane), p);
            _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, s, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(cred, s, p));
    }
    // Scalar tail.
    for (d, s) in dst_tail.chunks_exact_mut(4).zip(src_tail.chunks_exact(4)) {
        let v = Elem::<Mersenne31>::from_raw(coeff)
            * Elem::<Mersenne31>::from_raw(u32::from_le_bytes(s.try_into().unwrap()));
        d.copy_from_slice(&v.to_raw().to_le_bytes());
    }
}

/// `dst[i] = a[i] * b[i] (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical. Each 128-byte tile ORs its eight
/// input vectors once and runs a single high-bit test: a clean tile skips
/// every per-vector `mul_input` (high-bit-free lanes already meet
/// `mulmod_avx2`'s `0..=p` range), a dirty tile falls back to the
/// per-vector path.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "mersenne31::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (a_tiles, a_rest) = a.as_chunks::<128>();
    let (b_tiles, b_rest) = b.as_chunks::<128>();
    for (dst_tile, (a_tile, b_tile)) in dst_tiles.iter_mut().zip(a_tiles.iter().zip(b_tiles)) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (a_lanes, _) = a_tile.as_chunks::<32>();
        let (b_lanes, _) = b_tile.as_chunks::<32>();
        let va = [
            _mm256_loadu_si256(&a_lanes[0]),
            _mm256_loadu_si256(&a_lanes[1]),
            _mm256_loadu_si256(&a_lanes[2]),
            _mm256_loadu_si256(&a_lanes[3]),
        ];
        let vb = [
            _mm256_loadu_si256(&b_lanes[0]),
            _mm256_loadu_si256(&b_lanes[1]),
            _mm256_loadu_si256(&b_lanes[2]),
            _mm256_loadu_si256(&b_lanes[3]),
        ];
        let tile_or = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(va[0], va[1]), _mm256_or_si256(va[2], va[3])),
            _mm256_or_si256(_mm256_or_si256(vb[0], vb[1]), _mm256_or_si256(vb[2], vb[3])),
        );
        if _mm256_movemask_ps(_mm256_castsi256_ps(tile_or)) == 0 {
            for ((dst_lane, &x), &y) in dst_lanes.iter_mut().zip(va.iter()).zip(vb.iter()) {
                _mm256_storeu_si256(dst_lane, mulmod_avx2(x, y, p));
            }
        } else {
            for ((dst_lane, &x), &y) in dst_lanes.iter_mut().zip(va.iter()).zip(vb.iter()) {
                _mm256_storeu_si256(dst_lane, mulmod_avx2(mul_input(x, p), mul_input(y, p), p));
            }
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a_rest.as_chunks::<32>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = mul_input(_mm256_loadu_si256(a_lane), p);
        let vb = mul_input(_mm256_loadu_si256(b_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(va, vb, p));
    }
    prime::mul_elementwise::<Mersenne31>(dst_tail, a_tail, b_tail);
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal: lanes canonicalize on load,
/// and every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "mersenne31::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("mersenne31::mul_elementwise_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    let (src_tiles, src_rest) = src.as_chunks::<128>();
    for (dst_tile, src_tile) in dst_tiles.iter_mut().zip(src_tiles) {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        let (src_lanes, _) = src_tile.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let vd = mul_input(_mm256_loadu_si256(&*dst_lane), p);
            let vs = mul_input(_mm256_loadu_si256(src_lane), p);
            _mm256_storeu_si256(dst_lane, mulmod_avx2(vd, vs, p));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = mul_input(_mm256_loadu_si256(&*dst_lane), p);
        let vs = mul_input(_mm256_loadu_si256(src_lane), p);
        _mm256_storeu_si256(dst_lane, mulmod_avx2(vd, vs, p));
    }
    scalar::mul_elementwise_assign::<Mersenne31>(dst_tail, src_tail);
}

/// `(a + b) mod p` for canonical `0..p` inputs over eight lanes.
#[inline]
#[archmage::attune(v3)]
pub(super) fn addmod_avx2(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    let sum = _mm256_add_epi32(a, b);
    _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p))
}

/// Inner product `sum(a[i] * b[i]) (mod p)`, Mersenne31, AVX2.
///
/// Every input lane bit pattern is legal; output is canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding, clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx2(_token: archmage::X64V3Token, a: &[u8], b: &[u8]) -> u32 {
    check_equal("mersenne31::dot_product_avx2", "a", a.len(), "b", b.len());
    check_elem_multiple("mersenne31::dot_product_avx2", a.len(), 4);
    let p = _mm256_set1_epi32(P);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let (a_tiles, a_rest) = a.as_chunks::<128>();
    let (b_tiles, b_rest) = b.as_chunks::<128>();
    for (a_tile, b_tile) in a_tiles.iter().zip(b_tiles) {
        let (a_lanes, _) = a_tile.as_chunks::<32>();
        let (b_lanes, _) = b_tile.as_chunks::<32>();
        let va = [
            _mm256_loadu_si256(&a_lanes[0]),
            _mm256_loadu_si256(&a_lanes[1]),
            _mm256_loadu_si256(&a_lanes[2]),
            _mm256_loadu_si256(&a_lanes[3]),
        ];
        let vb = [
            _mm256_loadu_si256(&b_lanes[0]),
            _mm256_loadu_si256(&b_lanes[1]),
            _mm256_loadu_si256(&b_lanes[2]),
            _mm256_loadu_si256(&b_lanes[3]),
        ];
        let tile_or = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(va[0], va[1]), _mm256_or_si256(va[2], va[3])),
            _mm256_or_si256(_mm256_or_si256(vb[0], vb[1]), _mm256_or_si256(vb[2], vb[3])),
        );
        if _mm256_movemask_ps(_mm256_castsi256_ps(tile_or)) == 0 {
            acc0 = addmod_avx2(acc0, mulmod_avx2(va[0], vb[0], p), p);
            acc1 = addmod_avx2(acc1, mulmod_avx2(va[1], vb[1], p), p);
            acc2 = addmod_avx2(acc2, mulmod_avx2(va[2], vb[2], p), p);
            acc3 = addmod_avx2(acc3, mulmod_avx2(va[3], vb[3], p), p);
        } else {
            acc0 = addmod_avx2(
                acc0,
                mulmod_avx2(mul_input(va[0], p), mul_input(vb[0], p), p),
                p,
            );
            acc1 = addmod_avx2(
                acc1,
                mulmod_avx2(mul_input(va[1], p), mul_input(vb[1], p), p),
                p,
            );
            acc2 = addmod_avx2(
                acc2,
                mulmod_avx2(mul_input(va[2], p), mul_input(vb[2], p), p),
                p,
            );
            acc3 = addmod_avx2(
                acc3,
                mulmod_avx2(mul_input(va[3], p), mul_input(vb[3], p), p),
                p,
            );
        }
    }
    let mut acc = addmod_avx2(addmod_avx2(acc0, acc1, p), addmod_avx2(acc2, acc3, p), p);
    let (a_lanes, a_tail) = a_rest.as_chunks::<32>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<32>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let va = mul_input(_mm256_loadu_si256(a_lane), p);
        let vb = mul_input(_mm256_loadu_si256(b_lane), p);
        acc = addmod_avx2(acc, mulmod_avx2(va, vb, p), p);
    }
    let p128 = _mm256_castsi256_si128(p);
    let half = addmod_sse42(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
        p128,
    );
    let vec_sum = hsum_128_mod(half, p128);
    let tail_sum = scalar::dot_product::<Mersenne31>(a_tail, b_tail).to_raw();
    let total = u64::from(vec_sum) + u64::from(tail_sum);
    let p64 = u64::from(mersenne31::MODULUS);
    (if total >= p64 { total - p64 } else { total }) as u32
}

/// `dst[i] += value (mod p)`, Mersenne31, AVX2. The raw `value` word is
/// canonicalized once on entry.
///
/// The destination lanes canonicalize on load; the canonical sum is at
/// most `2p - 2`, so one final subtract-and-min completes it. Every stored
/// lane is canonical.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::add_assign_scalar_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    // The broadcast value is loop-invariant: canonicalize the raw word once.
    let svec = _mm256_set1_epi32(Elem::<Mersenne31>::from_raw(value).to_raw().cast_signed());
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dst_lanes {
            let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
            let sum = _mm256_add_epi32(d, svec); // <= 2p - 2
            _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let sum = _mm256_add_epi32(d, svec); // <= 2p - 2
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p)));
    }
    prime::add_assign_scalar::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(value));
}

/// `dst[i] -= value (mod p)`, Mersenne31, AVX2. The raw `value` word is
/// canonicalized once on entry.
///
/// The destination lanes canonicalize on load; the canonical difference is
/// canonical after one unsigned min with its `+p` fixup, matching
/// [`sub_assign_avx2`].
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u32) {
    check_elem_multiple("mersenne31::sub_assign_scalar_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let svec = _mm256_set1_epi32(Elem::<Mersenne31>::from_raw(value).to_raw().cast_signed());
    let (dst_tiles, dst_rest) = dst.as_chunks_mut::<128>();
    for dst_tile in dst_tiles {
        let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
        for dst_lane in dst_lanes {
            let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
            let diff = _mm256_sub_epi32(d, svec); // wraps iff negative
            _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
        }
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = min_chain_avx2(_mm256_loadu_si256(&*dst_lane), p);
        let diff = _mm256_sub_epi32(d, svec); // wraps iff negative
        _mm256_storeu_si256(dst_lane, _mm256_min_epu32(diff, _mm256_add_epi32(diff, p)));
    }
    prime::sub_assign_scalar::<Mersenne31>(dst_tail, Elem::<Mersenne31>::from_raw(value));
}

/// Whether every raw `u32` lane is zero modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_zero_avx2(_token: archmage::X64V3Token, row: &[u8]) -> bool {
    check_elem_multiple("mersenne31::is_zero_avx2", row.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (lanes, tail) = row.as_chunks::<32>();
    for lane in lanes {
        let value = min_chain_avx2(_mm256_loadu_si256(lane), p);
        if _mm256_testz_si256(value, value) == 0 {
            return false;
        }
    }
    super::sse42::is_zero_sse42(_token.v2(), tail)
}

/// Whether corresponding raw lanes are equal modulo `p`, AVX2.
///
/// # Panics
/// Panics unless both buffers hold the same whole number of lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_equal_avx2(_token: archmage::X64V3Token, left: &[u8], right: &[u8]) -> bool {
    check_equal(
        "mersenne31::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("mersenne31::is_equal_avx2", left.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (left_lanes, left_tail) = left.as_chunks::<32>();
    let (right_lanes, right_tail) = right.as_chunks::<32>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = min_chain_avx2(_mm256_loadu_si256(left_lane), p);
        let b = min_chain_avx2(_mm256_loadu_si256(right_lane), p);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi32(a, b)) != -1 {
            return false;
        }
    }
    super::sse42::is_equal_sse42(_token.v2(), left_tail, right_tail)
}

/// Canonicalize raw `u32` lanes in place, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn canonicalize_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8]) {
    check_elem_multiple("mersenne31::canonicalize_assign_avx2", dst.len(), 4);
    let p = _mm256_set1_epi32(P);
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let value = min_chain_avx2(_mm256_loadu_si256(&*lane), p);
        _mm256_storeu_si256(lane, value);
    }
    super::sse42::canonicalize_assign_sse42(_token.v2(), tail);
}

/// Fused gather accumulation: `dst += sum_t coeffs[t] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every slice has equal
/// whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gather_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    gather_impl_avx2::<false>(dst, coeffs, srcs);
}

/// Fused gather overwrite: `dst = sum_t coeffs[t] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every slice has equal
/// whole-element length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gather_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    gather_impl_avx2::<true>(dst, coeffs, srcs);
}

#[archmage::attune(v3, import_intrinsics)]
fn gather_impl_avx2<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    check_elem_multiple("mersenne31::gather_avx2", dst.len(), 4);
    assert_eq!(coeffs.len(), srcs.len());
    for &src in srcs {
        assert_eq!(src.len(), dst.len());
    }
    if dst.is_empty() {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            dst.fill(0);
        }
        return;
    }
    if !OVERWRITE && coeffs.iter().all(|c| c.to_raw() == 0) {
        return;
    }
    let p = _mm256_set1_epi32(P);
    let full = dst.len() / 32 * 32;
    for offset in (0..full).step_by(32) {
        let mut acc = if OVERWRITE {
            _mm256_setzero_si256()
        } else {
            let lane: &[u8; 32] = dst[offset..offset + 32].try_into().expect("32-byte lane");
            min_chain_avx2(_mm256_loadu_si256(lane), p)
        };
        for (&coeff, &src) in coeffs.iter().zip(srcs) {
            let raw = coeff.to_raw();
            if raw == 0 {
                continue;
            }
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = mul_input(_mm256_loadu_si256(lane), p);
            let prod = if raw == 1 {
                min_chain_avx2(x, p)
            } else {
                mulmod_avx2(x, _mm256_set1_epi32(raw.cast_signed()), p)
            };
            let sum = _mm256_add_epi32(acc, prod);
            acc = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
        }
        let lane: &mut [u8; 32] = (&mut dst[offset..offset + 32])
            .try_into()
            .expect("32-byte lane");
        _mm256_storeu_si256(lane, acc);
    }
    if full < dst.len() {
        let tail = &mut dst[full..];
        if OVERWRITE {
            tail.fill(0);
        }
        for (&coeff, &src) in coeffs.iter().zip(srcs) {
            prime::mul_add::<Mersenne31>(tail, coeff, &src[full..]);
        }
    }
}

/// Fused matrix accumulation into contiguous rows:
/// `rows[j] += sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_avx2(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx2::<false>(rows, row_len, nrows, coeffs, srcs);
}

/// Fused matrix overwrite into contiguous rows:
/// `rows[j] = sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_avx2(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx2::<true>(rows, row_len, nrows, coeffs, srcs);
}

#[archmage::attune(v3, import_intrinsics)]
fn matrix_contiguous_impl_avx2<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    check_elem_multiple("mersenne31::matrix_avx2", row_len, 4);
    let used = nrows
        .checked_mul(row_len)
        .expect("mersenne31::matrix_avx2: row geometry overflows");
    assert!(rows.len() >= used);
    for &src in srcs {
        assert_eq!(src.len(), row_len);
    }
    assert_eq!(coeffs.len(), srcs.len() * nrows);
    if nrows == 0 || row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let p = _mm256_set1_epi32(P);
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<4, OVERWRITE>(group, first, nrows, row_len, coeffs, srcs, p);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<2, OVERWRITE>(group, first, nrows, row_len, coeffs, srcs, p);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked rows")];
        matrix_group_avx2::<1, OVERWRITE>(group, first, nrows, row_len, coeffs, srcs, p);
    }
}

/// Fused matrix accumulation into independent row slices:
/// `dsts[j] += sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_avx2(
    _token: archmage::X64V3Token,
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx2::<false>(dsts, coeffs, srcs);
}

/// Fused matrix overwrite into independent row slices:
/// `dsts[j] = sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX2.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_avx2(
    _token: archmage::X64V3Token,
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx2::<true>(dsts, coeffs, srcs);
}

#[archmage::attune(v3, import_intrinsics)]
fn matrix_rows_impl_avx2<const OVERWRITE: bool>(
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    let row_len = dsts[0].len();
    check_elem_multiple("mersenne31::matrix_rows_avx2", row_len, 4);
    for dst in dsts.iter() {
        assert_eq!(dst.len(), row_len);
    }
    for &src in srcs {
        assert_eq!(src.len(), row_len);
    }
    assert_eq!(coeffs.len(), srcs.len() * nrows);
    if row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
        }
        return;
    }
    let p = _mm256_set1_epi32(P);
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group_avx2::<4, OVERWRITE>([r0, r1, r2, r3], first, nrows, row_len, coeffs, srcs, p);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group_avx2::<2, OVERWRITE>([r0, r1], first, nrows, row_len, coeffs, srcs, p);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group_avx2::<1, OVERWRITE>([r0], first, nrows, row_len, coeffs, srcs, p);
    }
}

#[archmage::attune(v3, import_intrinsics)]
fn matrix_group_avx2<const N: usize, const OVERWRITE: bool>(
    mut rows: [&mut [u8]; N],
    first: usize,
    nrows: usize,
    row_len: usize,
    coeffs: &[Elem<Mersenne31>],
    srcs: &[&[u8]],
    p: __m256i,
) {
    let full = row_len / 32 * 32;
    let active: [bool; N] = if OVERWRITE {
        [true; N]
    } else {
        core::array::from_fn(|k| {
            (0..srcs.len()).any(|t| coeffs[t * nrows + first + k].to_raw() != 0)
        })
    };
    if !OVERWRITE && !active.iter().any(|&a| a) {
        return;
    }
    for offset in (0..full).step_by(32) {
        let mut acc: [__m256i; N] = if OVERWRITE {
            [_mm256_setzero_si256(); N]
        } else {
            core::array::from_fn(|k| {
                if !active[k] {
                    return _mm256_setzero_si256();
                }
                let lane: &[u8; 32] = rows[k][offset..offset + 32]
                    .try_into()
                    .expect("32-byte lane");
                min_chain_avx2(_mm256_loadu_si256(lane), p)
            })
        };
        for (term, &src) in srcs.iter().enumerate() {
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = mul_input(_mm256_loadu_si256(lane), p);
            let base = term * nrows + first;
            for (k, a) in acc.iter_mut().enumerate() {
                let raw = coeffs[base + k].to_raw();
                if raw == 0 {
                    continue;
                }
                let prod = if raw == 1 {
                    min_chain_avx2(x, p)
                } else {
                    mulmod_avx2(x, _mm256_set1_epi32(raw.cast_signed()), p)
                };
                let sum = _mm256_add_epi32(*a, prod);
                *a = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p));
            }
        }
        for (k, (row, value)) in rows.iter_mut().zip(acc).enumerate() {
            if !active[k] {
                continue;
            }
            let lane: &mut [u8; 32] = (&mut row[offset..offset + 32])
                .try_into()
                .expect("32-byte lane");
            _mm256_storeu_si256(lane, value);
        }
    }
    if full < row_len {
        for (k, row) in rows.iter_mut().enumerate() {
            let tail = &mut row[full..];
            if OVERWRITE {
                tail.fill(0);
            }
            for (term, &src) in srcs.iter().enumerate() {
                let coeff = coeffs[term * nrows + first + k];
                prime::mul_add::<Mersenne31>(tail, coeff, &src[full..]);
            }
        }
    }
}
