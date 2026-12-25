//! Goldilocks (`u64` lanes) AVX2 kernels.
//!
//! Four lanes per vector. A 64×64→128 product built from `vpmuludq`
//! 32-bit half-products, then the split-fold reduction (`2^64 ≡ 2^32 − 1`,
//! `2^96 ≡ −1`). Unsigned 64-bit compares are synthesized from `vpcmpgtq`
//! with a sign-bit flip, and whole loop bodies stay in the shifted domain.
//! Serves the `V3`/`V3GfniCrypto` backends: each entry is a safe
//! capability-token function taking an `X64V3Token` and validating its own
//! geometry.

use super::{EPS, P, PM1, TwiddleKind};
use crate::field::goldilocks::Goldilocks;
use crate::field::{Elem, FieldBuffer};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};
use crate::kernel::{prime, scalar};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Unsigned `a > b` over four 64-bit lanes, via a sign-bit flip.
#[archmage::attune(v3)]
fn gt_epu64(a: __m256i, b: __m256i) -> __m256i {
    let bias = _mm256_set1_epi64x(i64::MIN);
    _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias))
}

/// Canonicalize four raw `u64` lanes to `0..p` (one conditional subtract).
#[archmage::attune(v3)]
fn canon(x: __m256i, pcst: __m256i, pm1: __m256i) -> __m256i {
    let ge = gt_epu64(x, pm1);
    _mm256_sub_epi64(x, _mm256_and_si256(ge, pcst))
}

// Shifted-domain helpers. Values XORed with 2^63 let signed `vpcmpgtq`
// emulate unsigned compares; the bias cancels when two shifted values add,
// so intermediate results stay shifted through whole loop bodies. A wrap
// moves a lane by `2^64 == eps (mod p)`: a wrapped subtraction has gained
// it and a wrapped addition has lost it, so the fold corrections subtract
// and add `eps` respectively, via `srli_epi64::<32>` of the all-ones
// compare mask instead of a separate AND with the epsilon.
const SIGN: i64 = i64::MIN;
#[allow(clippy::cast_possible_wrap)]
const SHIFTED_P: i64 = 0x7FFF_FFFF_0000_0001_u64 as i64;

/// Canonicalize shifted lanes in `0..2p` (one conditional subtract),
/// returning shifted lanes in `0..p`.
#[archmage::attune(v3)]
fn canon_s(x_s: __m256i, sp: __m256i, eps: __m256i) -> __m256i {
    // All-ones where x_s < p (already canonical), zero otherwise.
    let mask = _mm256_cmpgt_epi64(sp, x_s);
    // Where not canonical: add 0xFFFFFFFF ≡ -p.
    _mm256_add_epi64(x_s, _mm256_andnot_si256(mask, eps))
}

/// Full 64x64 -> 128 product over four lanes via four `vpmuludq`
/// half-products; the high-limb gathers ride the float-domain shuffle
/// port. Returns `(hi, lo)`.
#[archmage::attune(v3)]
fn mul_wide(x: __m256i, y: __m256i) -> (__m256i, __m256i) {
    let x_hi = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)));
    let y_hi = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(y)));
    let ll = _mm256_mul_epu32(x, y);
    let lh = _mm256_mul_epu32(x, y_hi);
    let hl = _mm256_mul_epu32(x_hi, y);
    let hh = _mm256_mul_epu32(x_hi, y_hi);
    // Big-endian bignum assembly; every partial sum fits by construction.
    let ll_hi = _mm256_srli_epi64::<32>(ll);
    let t0 = _mm256_add_epi64(hl, ll_hi);
    let t0_lo = _mm256_and_si256(t0, _mm256_set1_epi64x(0xFFFF_FFFF));
    let t0_hi = _mm256_srli_epi64::<32>(t0);
    let t1 = _mm256_add_epi64(lh, t0_lo);
    let t2 = _mm256_add_epi64(hh, t0_hi);
    let res_hi = _mm256_add_epi64(t2, _mm256_srli_epi64::<32>(t1));
    let t1_lo = _mm256_castps_si256(_mm256_moveldup_ps(_mm256_castsi256_ps(t1)));
    let res_lo = _mm256_blend_epi32::<0b1010_1010>(ll, t1_lo);
    (res_hi, res_lo)
}

/// Split-fold a 128-bit product into a shifted-domain lane in `0..2p`.
/// The raw `lo` joins shifted through the sign-bit XOR; everything below
/// stays shifted. Exact for every 128-bit pair.
#[archmage::attune(v3)]
fn reduce_wide_s(hi: __m256i, lo: __m256i, eps: __m256i) -> __m256i {
    let lo_s = _mm256_xor_si256(lo, _mm256_set1_epi64x(SIGN));
    let hi_hi = _mm256_srli_epi64::<32>(hi);
    // lo - hi_hi; a lane where this wraps (lo < hi_hi) has gained
    // 2^64 == eps (mod p), so the correction subtracts it back.
    let sub_wrapped = _mm256_sub_epi64(lo_s, hi_hi);
    let sub_mask = _mm256_cmpgt_epi32(sub_wrapped, lo_s);
    let folded_s = _mm256_sub_epi64(sub_wrapped, _mm256_srli_epi64::<32>(sub_mask));
    // + hi_lo * epsilon; `vpmuludq` reads only the low dwords.
    let t1 = _mm256_mul_epu32(hi, eps);
    // lo1 + t1 with carry correction (t1 <= 0xffffffff00000000).
    let add_wrapped = _mm256_add_epi64(folded_s, t1);
    let add_mask = _mm256_cmpgt_epi32(folded_s, add_wrapped);
    _mm256_add_epi64(add_wrapped, _mm256_srli_epi64::<32>(add_mask))
}

/// `a + b (mod p)` over four canonicalized `u64` lanes.
///
/// Every input lane must be canonical (below `p`), and every result lane is.
/// With `q = p - b`, the integer `a - q + p` equals `a + b`. The borrow
/// marks `q > a`, which is `a + b < p`: there `a - q` wraps and the final
/// add of `p` wraps back, leaving exactly `a + b` below `p`. Without the
/// borrow, `q <= a` holds and the direct difference `a - q = a + b - p` is
/// already canonical.
#[archmage::attune(v3)]
fn addmod(a: __m256i, b: __m256i, pcst: __m256i, _pm1: __m256i, _eps: __m256i) -> __m256i {
    let q = _mm256_sub_epi64(pcst, b);
    let borrow = gt_epu64(q, a);
    let d = _mm256_sub_epi64(a, q);
    _mm256_add_epi64(d, _mm256_and_si256(borrow, pcst))
}

/// `a - b (mod p)` over four canonicalized `u64` lanes.
///
/// Every input lane must be canonical (below `p`), and every result lane is.
/// The borrow marks `b > a`; the wrapped `a - b` then carries a spurious
/// `2^64`, which equals `p + eps` over this field, so subtracting `eps`
/// leaves `a - b + p`, below `p` exactly because `b > a`. Without the
/// borrow, `a - b` is a plain difference of lanes below `p` and needs no
/// trailing reduction.
#[archmage::attune(v3)]
fn submod(a: __m256i, b: __m256i, _pcst: __m256i, eps: __m256i) -> __m256i {
    let d = _mm256_sub_epi64(a, b);
    let borrow = gt_epu64(b, a);
    _mm256_sub_epi64(d, _mm256_and_si256(borrow, eps))
}

/// The sub-lane remainder of [`add_assign_avx2`], one scalar modular add
/// per element.
///
/// `#[inline(never)]` keeps the one-to-three-lane remainder out of the
/// vector body: an inlined remainder loop lowers to masked `vpmaskmovq`
/// load/extract/repack sequences that cost more than the scalar adds they
/// replace.
#[inline(never)]
fn add_assign_tail(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let value = Goldilocks::decode(d).add(Goldilocks::decode(s));
        Goldilocks::encode(d, value);
    }
}

/// `a + b (mod p)` over four strictly canonical (`< p`) `u64` lanes in the
/// shifted domain, returning unshifted canonical lanes in `0..p`.
///
/// Shifting both operands cancels on wrap (`2^63 + 2^63 ≡ 0 (mod 2^64)`), so
/// `a_s + b_s` equals the wrapped `a + b`, while `pcst - a_s` holds the shifted
/// `p - a` since `a < p`. Signed `cmpgt(q_s, b_s)` marks `a + b < p`; its
/// complement adds `eps = 2^64 - p`, leaving `a + b - p` in `0..p - 1` even
/// when `a + b` crossed `2^64`.
#[archmage::attune(v3)]
fn addmod_canon_s(a: __m256i, b: __m256i, pcst: __m256i, sign: __m256i, eps: __m256i) -> __m256i {
    let a_s = _mm256_xor_si256(a, sign);
    let b_s = _mm256_xor_si256(b, sign);
    let q_s = _mm256_sub_epi64(pcst, a_s);
    let lt_p = _mm256_cmpgt_epi64(q_s, b_s);
    _mm256_add_epi64(_mm256_add_epi64(a_s, b_s), _mm256_andnot_si256(lt_p, eps))
}

/// `a - b (mod p)` over four strictly canonical (`< p`) `u64` lanes in the
/// shifted domain, returning unshifted canonical lanes in `0..p`.
#[archmage::attune(v3)]
fn submod_canon_s(a: __m256i, b: __m256i, sign: __m256i, eps: __m256i) -> __m256i {
    let a_s = _mm256_xor_si256(a, sign);
    let b_s = _mm256_xor_si256(b, sign);
    let diff = _mm256_sub_epi64(a_s, b_s);
    let borrow = _mm256_cmpgt_epi64(b_s, a_s);
    _mm256_sub_epi64(diff, _mm256_and_si256(borrow, eps))
}

/// `true` when every `u64` lane across all eight vectors has its high dword
/// below `0xFFFF_FFFF`, proving every lane is strictly below `P`
/// (`0xFFFF_FFFF_0000_0001`). Lanes holding `P - 1` or any uncanonical value
/// take the canonicalizing fallback.
#[archmage::attune(v3)]
fn tile_strictly_below_p(vd: [__m256i; 4], vs: [__m256i; 4], all_ones: __m256i) -> bool {
    let max_d = _mm256_max_epu32(
        _mm256_max_epu32(vd[0], vd[1]),
        _mm256_max_epu32(vd[2], vd[3]),
    );
    let max_s = _mm256_max_epu32(
        _mm256_max_epu32(vs[0], vs[1]),
        _mm256_max_epu32(vs[2], vs[3]),
    );
    let max_all = _mm256_max_epu32(max_d, max_s);
    let hi_all_ones = _mm256_cmpeq_epi32(max_all, all_ones);
    (_mm256_movemask_ps(_mm256_castsi256_ps(hi_all_ones)) & 0xAA) == 0
}

/// The sub-lane remainder of [`sub_assign_avx2`], one scalar modular sub
/// per element.
#[inline(never)]
fn sub_assign_tail(dst: &mut [u8], src: &[u8]) {
    prime::sub_assign::<Goldilocks>(dst, src);
}

/// Out-of-line canonicalizing fallback for a 128-byte tile with any high
/// dword equal to `0xFFFF_FFFF`. Keeps `pcst`/`pm1` out of the hot loop.
#[cold]
#[inline(never)]
#[archmage::attune(v3, import_intrinsics)]
fn add_tile_slow(dst_tile: &mut [u8; 128], src_tile: &[u8; 128]) {
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
    let (src_lanes, _) = src_tile.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        let s = canon(_mm256_loadu_si256(src_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, addmod(d, s, pcst, pm1, eps));
    }
}

/// Out-of-line canonicalizing fallback for a 128-byte tile with any high
/// dword equal to `0xFFFF_FFFF`. Keeps `pcst`/`pm1` out of the hot loop.
#[cold]
#[inline(never)]
#[archmage::attune(v3, import_intrinsics)]
fn sub_tile_slow(dst_tile: &mut [u8; 128], src_tile: &[u8; 128]) {
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let (dst_lanes, _) = dst_tile.as_chunks_mut::<32>();
    let (src_lanes, _) = src_tile.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        let s = canon(_mm256_loadu_si256(src_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, submod(d, s, pcst, eps));
    }
}

/// `dst += src (mod p)`, Goldilocks, AVX2.
///
/// Every input lane bit pattern is legal and every stored lane is canonical.
/// Each 128-byte tile runs a single high-dword screen across all four `dst`
/// and four `src` vectors: tiles strictly below `p` skip per-vector `canon`
/// and run the shifted-domain fast path; tiles with any high dword equal to
/// `0xFFFF_FFFF` take the cold out-of-line canonicalizing fallback.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::add_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::add_assign_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let all_ones = _mm256_set1_epi32(-1);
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
        if tile_strictly_below_p(vd, vs, all_ones) {
            for ((dst_lane, &d), &s) in dst_lanes.iter_mut().zip(vd.iter()).zip(vs.iter()) {
                _mm256_storeu_si256(dst_lane, addmod_canon_s(d, s, pcst, sign, eps));
            }
        } else {
            add_tile_slow(dst_tile, src_tile);
        }
    }
    if !dst_rest.is_empty() {
        let pm1 = _mm256_set1_epi64x(PM1);
        let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
        let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
            let s = canon(_mm256_loadu_si256(src_lane), pcst, pm1);
            _mm256_storeu_si256(dst_lane, addmod(d, s, pcst, pm1, eps));
        }
        add_assign_tail(dst_tail, src_tail);
    }
}

/// `dst -= src (mod p)`, Goldilocks, AVX2.
///
/// Every input lane bit pattern is legal and every stored lane is canonical.
/// Each 128-byte tile runs a single high-dword screen across all four `dst`
/// and four `src` vectors: tiles strictly below `p` skip per-vector `canon`
/// and run the shifted-domain fast path; tiles with any high dword equal to
/// `0xFFFF_FFFF` take the cold out-of-line canonicalizing fallback.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::sub_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::sub_assign_avx2", dst.len(), 8);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let all_ones = _mm256_set1_epi32(-1);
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
        if tile_strictly_below_p(vd, vs, all_ones) {
            for ((dst_lane, &d), &s) in dst_lanes.iter_mut().zip(vd.iter()).zip(vs.iter()) {
                _mm256_storeu_si256(dst_lane, submod_canon_s(d, s, sign, eps));
            }
        } else {
            sub_tile_slow(dst_tile, src_tile);
        }
    }
    if !dst_rest.is_empty() {
        let pcst = _mm256_set1_epi64x(P);
        let pm1 = _mm256_set1_epi64x(PM1);
        let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<32>();
        let (src_lanes, src_tail) = src_rest.as_chunks::<32>();
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
            let s = canon(_mm256_loadu_si256(src_lane), pcst, pm1);
            _mm256_storeu_si256(dst_lane, submod(d, s, pcst, eps));
        }
        sub_assign_tail(dst_tail, src_tail);
    }
}

/// `dst += coeff * src (mod p)`, Goldilocks, AVX2.
///
/// A zero coefficient leaves `dst` untouched, mirroring the portable
/// reference. Every other lane is canonicalized on load, so every input
/// lane bit pattern is legal and every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_add_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_add_avx2", dst.len(), 8);
    // Reduce the raw word once; the zero check runs on the value, matching
    // the portable reference.
    let c = {
        let modulus = crate::field::goldilocks::MODULUS;
        if coeff >= modulus {
            coeff - modulus
        } else {
            coeff
        }
    };
    if c == 0 {
        return;
    }
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let cvec = _mm256_set1_epi64x(c as i64);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        // Canonical dst: shifted compare, then an exact unshift (XOR is
        // involutive even across the 2^64 wrap of the shifted domain).
        let d_s = canon_s(
            _mm256_xor_si256(_mm256_loadu_si256(&*dst_lane), sign),
            sp_c,
            eps,
        );
        let d = _mm256_xor_si256(d_s, sign);
        let (hi, lo) = mul_wide(cvec, _mm256_loadu_si256(src_lane));
        let mut red_s = reduce_wide_s(hi, lo, eps);
        let mask = _mm256_cmpgt_epi64(sp_c, red_s);
        red_s = _mm256_add_epi64(red_s, _mm256_andnot_si256(mask, eps));
        // d < p and red < p: shifted add with wrap == -p correction.
        let sum_wrapped = _mm256_add_epi64(d, red_s);
        let carry = _mm256_cmpgt_epi64(red_s, sum_wrapped);
        let sum_s = _mm256_add_epi64(sum_wrapped, _mm256_srli_epi64::<32>(carry));
        let mask = _mm256_cmpgt_epi64(sp_c, sum_s);
        let res = _mm256_xor_si256(
            _mm256_add_epi64(sum_s, _mm256_andnot_si256(mask, eps)),
            sign,
        );
        _mm256_storeu_si256(dst_lane, res);
    }
    prime::mul_add::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(coeff), src_tail);
}

/// `dst *= coeff (mod p)`, Goldilocks, AVX2. `coeff` must be canonical.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u64) {
    check_elem_multiple("goldilocks::mul_assign_avx2", dst.len(), 8);
    // Reduce the raw word once; the unit check runs on the value, matching
    // the portable reference.
    let c = {
        let modulus = crate::field::goldilocks::MODULUS;
        if coeff >= modulus {
            coeff - modulus
        } else {
            coeff
        }
    };
    if c == 1 {
        return;
    }
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let cvec = _mm256_set1_epi64x(c as i64);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let (hi, lo) = mul_wide(cvec, _mm256_loadu_si256(&*dst_lane));
        let res_s = reduce_wide_s(hi, lo, eps);
        let mask = _mm256_cmpgt_epi64(sp_c, res_s);
        let res = _mm256_xor_si256(
            _mm256_add_epi64(res_s, _mm256_andnot_si256(mask, eps)),
            sign,
        );
        _mm256_storeu_si256(dst_lane, res);
    }
    prime::mul_assign::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(coeff));
}

/// `dst[i] = a[i] * b[i] (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx2(_token: archmage::X64V3Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "goldilocks::mul_elementwise_avx2",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_avx2", dst.len(), 8);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_tail) = a.as_chunks::<32>();
    let (b_lanes, b_tail) = b.as_chunks::<32>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let (hi, lo) = mul_wide(_mm256_loadu_si256(a_lane), _mm256_loadu_si256(b_lane));
        let res_s = reduce_wide_s(hi, lo, eps);
        let mask = _mm256_cmpgt_epi64(sp_c, res_s);
        let res = _mm256_xor_si256(
            _mm256_add_epi64(res_s, _mm256_andnot_si256(mask, eps)),
            sign,
        );
        _mm256_storeu_si256(dst_lane, res);
    }
    prime::mul_elementwise::<Goldilocks>(dst_tail, a_tail, b_tail);
}

/// `dst = coeff * src (mod p)`, Goldilocks, AVX2. `coeff` must be canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx2(_token: archmage::X64V3Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_into_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_into_avx2", dst.len(), 8);
    let eps = _mm256_set1_epi64x(EPS);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let cvec = _mm256_set1_epi64x(coeff as i64);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let s = _mm256_loadu_si256(src_lane);
        let (hi, lo) = mul_wide(cvec, s);
        let res_s = reduce_wide_s(hi, lo, eps);
        // One conditional subtract, then back out of the shifted domain.
        let mask = _mm256_cmpgt_epi64(sp_c, res_s);
        let res = _mm256_add_epi64(res_s, _mm256_andnot_si256(mask, eps));
        let res = _mm256_xor_si256(res, _mm256_set1_epi64x(SIGN));
        _mm256_storeu_si256(dst_lane, res);
    }
    // Scalar tail.
    for (d, s) in dst_tail.chunks_exact_mut(8).zip(src_tail.chunks_exact(8)) {
        let v = Elem::<Goldilocks>::from_raw(coeff)
            * Elem::<Goldilocks>::from_raw(u64::from_le_bytes(s.try_into().unwrap()));
        d.copy_from_slice(&v.to_raw().to_le_bytes());
    }
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Goldilocks, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_assign_avx2",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_assign_avx2", dst.len(), 8);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_tail) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let (hi, lo) = mul_wide(_mm256_loadu_si256(&*dst_lane), _mm256_loadu_si256(src_lane));
        let res_s = reduce_wide_s(hi, lo, eps);
        let mask = _mm256_cmpgt_epi64(sp_c, res_s);
        let res = _mm256_xor_si256(
            _mm256_add_epi64(res_s, _mm256_andnot_si256(mask, eps)),
            sign,
        );
        _mm256_storeu_si256(dst_lane, res);
    }
    scalar::mul_elementwise_assign::<Goldilocks>(dst_tail, src_tail);
}

/// `(x * y) mod p` over four `u64` lanes, canonical.
#[inline]
#[archmage::attune(v3)]
fn mulmod_avx2(x: __m256i, y: __m256i, eps: __m256i, sign: __m256i, sp_c: __m256i) -> __m256i {
    let (hi, lo) = mul_wide(x, y);
    let res_s = reduce_wide_s(hi, lo, eps);
    let mask = _mm256_cmpgt_epi64(sp_c, res_s);
    _mm256_xor_si256(
        _mm256_add_epi64(res_s, _mm256_andnot_si256(mask, eps)),
        sign,
    )
}

/// Inner product `sum(a[i] * b[i]) (mod p)`, Goldilocks, AVX2.
///
/// Every input lane bit pattern is legal; output is canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::used_underscore_binding, clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx2(_token: archmage::X64V3Token, a: &[u8], b: &[u8]) -> u64 {
    check_equal("goldilocks::dot_product_avx2", "a", a.len(), "b", b.len());
    check_elem_multiple("goldilocks::dot_product_avx2", a.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let (a_pairs, a_rest) = a.as_chunks::<64>();
    let (b_pairs, b_rest) = b.as_chunks::<64>();
    for (a_pair, b_pair) in a_pairs.iter().zip(b_pairs) {
        let (a_lanes, _) = a_pair.as_chunks::<32>();
        let (b_lanes, _) = b_pair.as_chunks::<32>();
        let p0 = mulmod_avx2(
            _mm256_loadu_si256(&a_lanes[0]),
            _mm256_loadu_si256(&b_lanes[0]),
            eps,
            sign,
            sp_c,
        );
        acc0 = addmod(acc0, p0, pcst, pm1, eps);
        let p1 = mulmod_avx2(
            _mm256_loadu_si256(&a_lanes[1]),
            _mm256_loadu_si256(&b_lanes[1]),
            eps,
            sign,
            sp_c,
        );
        acc1 = addmod(acc1, p1, pcst, pm1, eps);
    }
    let mut acc = addmod(acc0, acc1, pcst, pm1, eps);
    let (a_lanes, a_tail) = a_rest.as_chunks::<32>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<32>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let prod = mulmod_avx2(
            _mm256_loadu_si256(a_lane),
            _mm256_loadu_si256(b_lane),
            eps,
            sign,
            sp_c,
        );
        acc = addmod(acc, prod, pcst, pm1, eps);
    }
    let mut lanes = [0u8; 32];
    _mm256_storeu_si256(&mut lanes, acc);
    let mut sum = 0u128;
    for chunk in lanes.chunks_exact(8) {
        sum += u128::from(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    sum += u128::from(scalar::dot_product::<Goldilocks>(a_tail, b_tail).to_raw());
    (sum % u128::from(crate::field::goldilocks::MODULUS)) as u64
}

/// `dst[i] += value (mod p)`, Goldilocks, AVX2. The raw `value` word is
/// canonicalized once on entry.
///
/// The destination lanes are canonicalized on load; the broadcast value is
/// used as given.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::add_assign_scalar_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    // The broadcast value is loop-invariant: canonicalize the raw word once.
    let svec = _mm256_set1_epi64x(Elem::<Goldilocks>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, addmod(d, svec, pcst, pm1, eps));
    }
    prime::add_assign_scalar::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(value));
}

/// `dst[i] -= value (mod p)`, Goldilocks, AVX2. The raw `value` word is
/// canonicalized once on entry.
///
/// The destination lanes are canonicalized on load; the broadcast value is
/// used as given.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_avx2(_token: archmage::X64V3Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::sub_assign_scalar_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let svec = _mm256_set1_epi64x(Elem::<Goldilocks>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let d = canon(_mm256_loadu_si256(&*dst_lane), pcst, pm1);
        _mm256_storeu_si256(dst_lane, submod(d, svec, pcst, eps));
    }
    prime::sub_assign_scalar::<Goldilocks>(dst_tail, Elem::<Goldilocks>::from_raw(value));
}

/// Whether every raw `u64` lane is zero modulo `p`, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn is_zero_avx2(_token: archmage::X64V3Token, row: &[u8]) -> bool {
    check_elem_multiple("goldilocks::is_zero_avx2", row.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (lanes, tail) = row.as_chunks::<32>();
    for lane in lanes {
        let value = canon(_mm256_loadu_si256(lane), pcst, pm1);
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
        "goldilocks::is_equal_avx2",
        "left",
        left.len(),
        "right",
        right.len(),
    );
    check_elem_multiple("goldilocks::is_equal_avx2", left.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (left_lanes, left_tail) = left.as_chunks::<32>();
    let (right_lanes, right_tail) = right.as_chunks::<32>();
    for (left_lane, right_lane) in left_lanes.iter().zip(right_lanes) {
        let a = canon(_mm256_loadu_si256(left_lane), pcst, pm1);
        let b = canon(_mm256_loadu_si256(right_lane), pcst, pm1);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi64(a, b)) != -1 {
            return false;
        }
    }
    super::sse42::is_equal_sse42(_token.v2(), left_tail, right_tail)
}

/// Canonicalize raw `u64` lanes in place, AVX2.
///
/// # Panics
/// Panics on a partial trailing lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn canonicalize_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8]) {
    check_elem_multiple("goldilocks::canonicalize_assign_avx2", dst.len(), 8);
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let (lanes, tail) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        _mm256_storeu_si256(lane, canon(_mm256_loadu_si256(&*lane), pcst, pm1));
    }
    super::sse42::canonicalize_assign_sse42(_token.v2(), tail);
}

// ---------------------------------------------------------------------------
// Radix-2 DIT butterfly stage
// ---------------------------------------------------------------------------

/// Whole-block butterfly geometry: a positive whole-lane row width, a
/// nonempty twiddle table, and a whole number of `2 * half`-row blocks.
fn check_stage_geometry(name: &str, rows_len: usize, row_width: usize, half: usize) {
    assert!(
        row_width > 0 && row_width.is_multiple_of(8),
        "{name}: row_width is {row_width}, not a positive whole eight-byte lane width"
    );
    assert!(half > 0, "{name}: twiddles is empty");
    let block = half
        .checked_mul(row_width)
        .and_then(|bytes| bytes.checked_mul(2))
        .unwrap_or_else(|| panic!("{name}: the block byte length overflows usize"));
    assert!(
        rows_len.is_multiple_of(block),
        "{name}: rows of {rows_len} bytes is not a whole number of {block}-byte blocks"
    );
}

/// Fused canonical add and subtract over shifted lanes: `u_s` and `w_s`
/// are canonical (below `p`), and `q_s` holds the shifted `p - u` prepared
/// from `u_s`. Returns canonical raw `(u + w, u - w)` over four lanes.
///
/// The shifted biases of `u_s` and `w_s` add to `2^64 ≡ 0 (mod 2^64)`, so
/// their wrapped sum is the raw `u + w`; adding `eps == 2^64 − p` there is
/// the exact `u + w − p` whenever `u + w ≥ p`, whether or not `u + w`
/// crossed `2^64`. A signed compare of shifted lanes is the unsigned
/// compare of the canonical values, so `cmpgt(q_s, w_s)` marks
/// `u + w < p` and its complement puts the `u + w == p` boundary on the
/// corrected side. The wrapped `u_s − w_s` is the raw `u − w`; where it
/// borrows (`w > u`) it carries `2^64 == p + eps`, so subtracting `eps`
/// leaves the canonical `u − w + p`.
#[archmage::attune(v3)]
fn add_sub_s(u_s: __m256i, w_s: __m256i, q_s: __m256i, eps: __m256i) -> (__m256i, __m256i) {
    let sum_mask = _mm256_cmpgt_epi64(q_s, w_s);
    let sum = _mm256_add_epi64(
        _mm256_add_epi64(u_s, w_s),
        _mm256_andnot_si256(sum_mask, eps),
    );
    let d = _mm256_sub_epi64(u_s, w_s);
    let diff = _mm256_sub_epi64(d, _mm256_and_si256(_mm256_cmpgt_epi64(w_s, u_s), eps));
    (sum, diff)
}

/// One butterfly row pair over one 32-byte lane group, AVX2, from the raw
/// low and high vectors and a canonical twiddle broadcast. Returns the
/// canonical `low + tw · high` and `low - tw · high` lane vectors.
///
/// The raw low lane canonicalizes through the shifted compare and the raw
/// high lane joins the split-fold product without normalizing, so every raw
/// lane bit pattern is legal. `p - u` is prepared from the low lane before
/// the product, keeping it off the product's critical path, and the fused
/// add and subtract complete as in [`add_sub_s`]. Both returned vectors
/// are canonical and store directly.
#[archmage::attune(v3)]
#[must_use]
pub(super) fn butterfly_lanes_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    cvec: __m256i,
) -> (__m256i, __m256i) {
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let pcst = _mm256_set1_epi64x(P);
    // Canonical low: shifted compare. The canonical lane stays shifted.
    let u_s = canon_s(_mm256_xor_si256(u_raw, sign), sp_c, eps);
    // `p - u`, shifted, ready before the product.
    let q_s = _mm256_sub_epi64(pcst, u_s);
    // The raw high lane joins the product without normalizing; one
    // conditional subtract canonicalizes the shifted fold.
    let (hi, lo) = mul_wide(cvec, v_raw);
    let w_s = canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps);
    add_sub_s(u_s, w_s, q_s, eps)
}

/// One butterfly row pair over one 32-byte lane group for the unit
/// twiddle: the high lane needs no product, only its canonical form.
/// Returns canonical `(u + v, u - v)` over four lanes.
///
/// Both raw lanes canonicalize through the shifted compare — one
/// conditional subtract covers every raw `u64`, since `2^64 < 2p` — and
/// the fused add and subtract complete as in [`add_sub_s`].
#[archmage::attune(v3)]
#[must_use]
pub(super) fn butterfly_lanes_unit_avx2(u_raw: __m256i, v_raw: __m256i) -> (__m256i, __m256i) {
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let pcst = _mm256_set1_epi64x(P);
    let u_s = canon_s(_mm256_xor_si256(u_raw, sign), sp_c, eps);
    let w_s = canon_s(_mm256_xor_si256(v_raw, sign), sp_c, eps);
    let q_s = _mm256_sub_epi64(pcst, u_s);
    add_sub_s(u_s, w_s, q_s, eps)
}

/// The exact 128-bit `v · 2^k` over four raw lanes, `1 <= k < 64`: the top
/// `k` bits shift into `hi` and the remaining bits shift into `lo`, so the
/// pair holds the product without a multiply. Variable shift counts of
/// `1..63` never saturate.
#[archmage::attune(v3)]
fn shift_wide(v: __m256i, k: u32) -> (__m256i, __m256i) {
    let kvec = _mm256_set1_epi64x(i64::from(k));
    let nkvec = _mm256_set1_epi64x(i64::from(64 - k));
    (_mm256_srlv_epi64(v, nkvec), _mm256_sllv_epi64(v, kvec))
}

/// One butterfly row pair over one 32-byte lane group for a `±2^k`
/// twiddle, `1 <= k < 64`: the product is the exact shift pair, which the
/// split fold reduces like any 128-bit product. Returns the canonical
/// `(low + tw · high, low - tw · high)` lane vectors.
#[archmage::attune(v3)]
#[must_use]
pub(super) fn butterfly_lanes_shift_avx2(
    u_raw: __m256i,
    v_raw: __m256i,
    k: u32,
    negate: bool,
) -> (__m256i, __m256i) {
    let (hi, lo) = shift_wide(v_raw, k);
    let eps = _mm256_set1_epi64x(EPS);
    let sign = _mm256_set1_epi64x(SIGN);
    let sp_c = _mm256_set1_epi64x(SHIFTED_P);
    let pcst = _mm256_set1_epi64x(P);
    let u_s = canon_s(_mm256_xor_si256(u_raw, sign), sp_c, eps);
    let q_s = _mm256_sub_epi64(pcst, u_s);
    let w_s = canon_s(reduce_wide_s(hi, lo, eps), sp_c, eps);
    let (sum, diff) = add_sub_s(u_s, w_s, q_s, eps);
    // `tw = p - 2^k`: the product is the additive inverse of the shifted
    // one, so the sum and difference outputs trade places.
    if negate { (diff, sum) } else { (sum, diff) }
}

/// The portable tail of one butterfly row pair: decode both raw lanes, take
/// the high lane's twiddle product, then add and subtract in the field.
fn tail_butterfly(low: &mut [u8], high: &mut [u8], tw: Elem<Goldilocks>) {
    for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
        let u = Elem::<Goldilocks>::from_raw(u64::from_le_bytes(
            l.try_into().expect("whole eight-byte lane"),
        ));
        let v = Elem::<Goldilocks>::from_raw(u64::from_le_bytes(
            h.try_into().expect("whole eight-byte lane"),
        ));
        let w = v * tw;
        l.copy_from_slice(&(u + w).to_raw().to_le_bytes());
        h.copy_from_slice(&(u - w).to_raw().to_le_bytes());
    }
}

/// One radix-2 DIT butterfly stage over Goldilocks lanes, AVX2.
///
/// `rows` holds whole blocks of `2 * twiddles.len()` contiguous
/// `row_len`-byte rows: `twiddles.len()` low rows followed by
/// `twiddles.len()` high rows. For every block and every `j`, the low row
/// `j` becomes `low[j] + twiddles[j] * high[j]` and the high row `j`
/// becomes `low[j] - twiddles[j] * high[j]`, all modulo `p`. Every row pair
/// runs one fused single-pass body: each vector loads its low and high
/// lanes once, the raw low lane canonicalizes through the shifted-domain
/// compare, the raw high lane joins the split-fold product without
/// normalizing (the widened pair keeps the remainder exact for arbitrary
/// raw lanes, as in [`mul_into_avx2`]), and the canonical add and subtract
/// complete both outputs. Every raw lane bit pattern is legal, and every
/// stored lane is canonical — zero and unit twiddles included. The unit
/// and `±2^k` twiddles skip the product: the unit path canonicalizes both
/// lanes, and the shift path reduces the exact 128-bit shift pair.
///
/// # Panics
///
/// Panics if `row_len` is zero or holds a partial eight-byte lane, if
/// `twiddles` is empty, or if `rows.len()` is not a whole number of
/// `2 * twiddles.len() * row_len`-byte blocks.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn butterfly_dit_stage_avx2(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    twiddles: &[Elem<Goldilocks>],
) {
    check_stage_geometry(
        "goldilocks::avx2::butterfly_dit_stage_avx2",
        rows.len(),
        row_len,
        twiddles.len(),
    );
    let half_bytes = twiddles.len() * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        for ((low, high), &tw) in lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .zip(twiddles)
        {
            // Per-row dispatch: the unit and `±2^k` twiddles skip the
            // product, the generic path keeps it.
            let kind = super::twiddle_kind(tw.to_raw());
            let cvec = _mm256_set1_epi64x(tw.to_raw() as i64);
            let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
            let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
            for (dl, dh) in low_lanes.iter_mut().zip(high_lanes.iter_mut()) {
                let u = _mm256_loadu_si256(&*dl);
                let v = _mm256_loadu_si256(&*dh);
                let (sum, diff) = match kind {
                    TwiddleKind::Unit => butterfly_lanes_unit_avx2(u, v),
                    TwiddleKind::NegUnit => {
                        let (sum, diff) = butterfly_lanes_unit_avx2(u, v);
                        (diff, sum)
                    }
                    TwiddleKind::Shift(k) => butterfly_lanes_shift_avx2(u, v, k, false),
                    TwiddleKind::NegShift(k) => butterfly_lanes_shift_avx2(u, v, k, true),
                    TwiddleKind::Generic => butterfly_lanes_avx2(u, v, cvec),
                };
                _mm256_storeu_si256(dl, sum);
                _mm256_storeu_si256(dh, diff);
            }
            tail_butterfly(low_tail, high_tail, tw);
        }
    }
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
    coeffs: &[Elem<Goldilocks>],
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
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    gather_impl_avx2::<true>(dst, coeffs, srcs);
}

#[archmage::attune(v3, import_intrinsics)]
fn gather_impl_avx2<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    check_elem_multiple("goldilocks::gather_avx2", dst.len(), 8);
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
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let sp = _mm256_set1_epi64x(SHIFTED_P);
    let sign = _mm256_set1_epi64x(SIGN);
    let full = dst.len() / 32 * 32;
    for offset in (0..full).step_by(32) {
        let mut acc = if OVERWRITE {
            _mm256_setzero_si256()
        } else {
            let lane: &[u8; 32] = dst[offset..offset + 32].try_into().expect("32-byte lane");
            canon(_mm256_loadu_si256(lane), pcst, pm1)
        };
        for (&coeff, &src) in coeffs.iter().zip(srcs) {
            let raw = coeff.to_raw();
            if raw == 0 {
                continue;
            }
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = canon(_mm256_loadu_si256(lane), pcst, pm1);
            let prod = if raw == 1 {
                x
            } else {
                let (hi, lo) = mul_wide(x, _mm256_set1_epi64x(raw.cast_signed()));
                let prod_s = canon_s(reduce_wide_s(hi, lo, eps), sp, eps);
                _mm256_xor_si256(prod_s, sign)
            };
            acc = addmod(acc, prod, pcst, pm1, eps);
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
            prime::mul_add::<Goldilocks>(tail, coeff, &src[full..]);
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
    coeffs: &[Elem<Goldilocks>],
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
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx2::<true>(rows, row_len, nrows, coeffs, srcs);
}

#[archmage::attune(v3, import_intrinsics)]
fn matrix_contiguous_impl_avx2<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    check_elem_multiple("goldilocks::matrix_avx2", row_len, 8);
    let used = nrows
        .checked_mul(row_len)
        .expect("goldilocks::matrix_avx2: row geometry overflows");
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
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<4, OVERWRITE>(group, first, nrows, row_len, coeffs, srcs);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] = core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx2::<2, OVERWRITE>(group, first, nrows, row_len, coeffs, srcs);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked rows")];
        matrix_group_avx2::<1, OVERWRITE>(group, first, nrows, row_len, coeffs, srcs);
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
    coeffs: &[Elem<Goldilocks>],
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
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx2::<true>(dsts, coeffs, srcs);
}

#[archmage::attune(v3, import_intrinsics)]
fn matrix_rows_impl_avx2<const OVERWRITE: bool>(
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    let row_len = dsts[0].len();
    check_elem_multiple("goldilocks::matrix_rows_avx2", row_len, 8);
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
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group_avx2::<4, OVERWRITE>([r0, r1, r2, r3], first, nrows, row_len, coeffs, srcs);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group_avx2::<2, OVERWRITE>([r0, r1], first, nrows, row_len, coeffs, srcs);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group_avx2::<1, OVERWRITE>([r0], first, nrows, row_len, coeffs, srcs);
    }
}

#[archmage::attune(v3, import_intrinsics)]
fn matrix_group_avx2<const N: usize, const OVERWRITE: bool>(
    mut rows: [&mut [u8]; N],
    first: usize,
    nrows: usize,
    row_len: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    let pcst = _mm256_set1_epi64x(P);
    let pm1 = _mm256_set1_epi64x(PM1);
    let eps = _mm256_set1_epi64x(EPS);
    let sp = _mm256_set1_epi64x(SHIFTED_P);
    let sign = _mm256_set1_epi64x(SIGN);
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
                canon(_mm256_loadu_si256(lane), pcst, pm1)
            })
        };
        for (term, &src) in srcs.iter().enumerate() {
            let lane: &[u8; 32] = src[offset..offset + 32].try_into().expect("32-byte lane");
            let x = canon(_mm256_loadu_si256(lane), pcst, pm1);
            let base = term * nrows + first;
            for (k, a) in acc.iter_mut().enumerate() {
                let raw = coeffs[base + k].to_raw();
                if raw == 0 {
                    continue;
                }
                let prod = if raw == 1 {
                    x
                } else {
                    let (hi, lo) = mul_wide(x, _mm256_set1_epi64x(raw.cast_signed()));
                    let prod_s = canon_s(reduce_wide_s(hi, lo, eps), sp, eps);
                    _mm256_xor_si256(prod_s, sign)
                };
                *a = addmod(*a, prod, pcst, pm1, eps);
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
                prime::mul_add::<Goldilocks>(tail, coeff, &src[full..]);
            }
        }
    }
}
