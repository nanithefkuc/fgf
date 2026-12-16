//! Goldilocks kernels over 512-bit lanes (`V4x`).
//!
//! Eight 64-bit lanes per vector. The 64×64→128 product is the same four
//! `vpmuludq` half-products as `avx2`, and the split-fold reduction uses
//! the same identities (`2^64 ≡ 2^32 − 1`, `2^96 ≡ −1`). AVX-512F supplies
//! unsigned 64-bit compares into mask registers, so wrap and range
//! corrections are masked adds and subtracts instead of the AVX2 kernels'
//! sign-shifted domain. Every output lane is the canonical residue, so each
//! lane stores the bytes the AVX2 kernel stores. Only AVX-512F instructions
//! are used, so each entry takes `X64V4Token`. Complete 64-byte lanes run
//! here; the remainder descends through the matching AVX2 entry.

use super::{
    EPS, P, TwiddleKind, add_assign_avx2, add_assign_scalar_avx2, dot_product_avx2, mul_add_avx2,
    mul_assign_avx2, mul_elementwise_assign_avx2, mul_elementwise_avx2, mul_into_avx2,
    sub_assign_avx2, sub_assign_scalar_avx2,
};
use crate::field::Elem;
use crate::field::goldilocks::{self, Goldilocks};
use crate::kernel::proven_checks::{check_elem_multiple, check_equal};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Odd 32-bit lanes of a 512-bit vector, as a blend mask.
const ODD_LANES: __mmask16 = 0xAAAA;

/// The lane constants every entry needs.
#[derive(Clone, Copy)]
struct Consts {
    /// The modulus in every lane.
    p: __m512i,
    /// `2^32 − 1 ≡ 2^64` in every lane.
    eps: __m512i,
}

#[archmage::attune(v4)]
fn consts() -> Consts {
    Consts {
        p: _mm512_set1_epi64(P),
        eps: _mm512_set1_epi64(EPS),
    }
}

/// `x mod p` for any 64-bit word: `2^64 < 2p`, so one subtraction suffices.
#[archmage::attune(v4)]
fn canon(x: __m512i, c: Consts) -> __m512i {
    let ge = _mm512_cmpge_epu64_mask(x, c.p);
    _mm512_mask_sub_epi64(x, ge, x, c.p)
}

/// `(a + b) mod p` for canonical `a` and `b`.
#[archmage::attune(v4)]
fn addmod(a: __m512i, b: __m512i, c: Consts) -> __m512i {
    let s = _mm512_add_epi64(a, b);
    // A wrapped lane lost `2^64 ≡ eps`; the corrected lane is already `< p`.
    let carry = _mm512_cmplt_epu64_mask(s, b);
    let s = _mm512_mask_add_epi64(s, carry, s, c.eps);
    canon(s, c)
}

/// `(a − b) mod p` for canonical `a` and `b`.
#[archmage::attune(v4)]
fn submod(a: __m512i, b: __m512i, c: Consts) -> __m512i {
    let d = _mm512_sub_epi64(a, b);
    // A borrowed lane gained `2^64`; subtracting `eps` leaves `a − b + p < p`.
    let borrow = _mm512_cmplt_epu64_mask(a, b);
    _mm512_mask_sub_epi64(d, borrow, d, c.eps)
}

/// The `(hi, lo)` 128-bit halves of `x · y` over eight lanes, from four
/// `vpmuludq` half-products.
#[archmage::attune(v4)]
fn widen(x: __m512i, y: __m512i, c: Consts) -> (__m512i, __m512i) {
    let x_hi = _mm512_srli_epi64::<32>(x);
    let y_hi = _mm512_srli_epi64::<32>(y);
    let ll = _mm512_mul_epu32(x, y);
    let lh = _mm512_mul_epu32(x, y_hi);
    let hl = _mm512_mul_epu32(x_hi, y);
    let hh = _mm512_mul_epu32(x_hi, y_hi);
    // Big-endian bignum assembly; every partial sum fits by construction.
    let t0 = _mm512_add_epi64(hl, _mm512_srli_epi64::<32>(ll));
    let t1 = _mm512_add_epi64(lh, _mm512_and_si512(t0, c.eps));
    let hi = _mm512_add_epi64(
        _mm512_add_epi64(hh, _mm512_srli_epi64::<32>(t0)),
        _mm512_srli_epi64::<32>(t1),
    );
    let lo = _mm512_mask_blend_epi32(ODD_LANES, ll, _mm512_slli_epi64::<32>(t1));
    (hi, lo)
}

/// Split-fold a 128-bit `(hi, lo)` product into a canonical lane: exact
/// for every 128-bit pair, since `2^64 ≡ eps` and `2^96 ≡ −1`.
#[archmage::attune(v4)]
fn fold_wide(hi: __m512i, lo: __m512i, c: Consts) -> __m512i {
    // lo + 2^64 (2^32 hi_hi + hi_lo) ≡ lo − hi_hi + hi_lo · eps.
    let hi_hi = _mm512_srli_epi64::<32>(hi);
    let borrow = _mm512_cmplt_epu64_mask(lo, hi_hi);
    let t = _mm512_sub_epi64(lo, hi_hi);
    // A borrow gained 2^64: subtract eps. `t >= 2^64 − 2^32 + 1` there.
    let t = _mm512_mask_sub_epi64(t, borrow, t, c.eps);
    let m = _mm512_mul_epu32(hi, c.eps);
    let r = _mm512_add_epi64(t, m);
    // A wrap lost 2^64: add eps back. The corrected lane stays below 2^64.
    let carry = _mm512_cmplt_epu64_mask(r, m);
    let r = _mm512_mask_add_epi64(r, carry, r, c.eps);
    canon(r, c)
}

/// `(x · y) mod p` for any 64-bit words, canonical.
#[archmage::attune(v4)]
fn mulmod(x: __m512i, y: __m512i, c: Consts) -> __m512i {
    let (hi, lo) = widen(x, y, c);
    fold_wide(hi, lo, c)
}

/// `dst += src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::add_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::add_assign_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        let s = canon(_mm512_loadu_si512(src_lane), c);
        _mm512_storeu_si512(dst_lane, addmod(d, s, c));
    }
    if !dst_tail.is_empty() {
        add_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst -= src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::sub_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::sub_assign_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        let s = canon(_mm512_loadu_si512(src_lane), c);
        _mm512_storeu_si512(dst_lane, submod(d, s, c));
    }
    if !dst_tail.is_empty() {
        sub_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// `dst += coeff * src (mod p)`, Goldilocks, AVX-512.
///
/// A zero coefficient leaves `dst` untouched, mirroring the portable
/// reference. Every other lane is canonicalized on load, so every input
/// lane bit pattern is legal and every stored lane is canonical.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_add_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_add_avx512", dst.len(), 8);
    // Reduce the raw word once; the zero check runs on the value, matching
    // the portable reference.
    let reduced = {
        let modulus = crate::field::goldilocks::MODULUS;
        if coeff >= modulus {
            coeff - modulus
        } else {
            coeff
        }
    };
    if reduced == 0 {
        return;
    }
    let c = consts();
    let cvec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        let prod = mulmod(cvec, _mm512_loadu_si512(src_lane), c);
        _mm512_storeu_si512(dst_lane, addmod(d, prod, c));
    }
    if !dst_tail.is_empty() {
        mul_add_avx2(token.v3(), dst_tail, coeff, src_tail);
    }
}

/// `dst *= coeff (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u64) {
    check_elem_multiple("goldilocks::mul_assign_avx512", dst.len(), 8);
    // Reduce the raw word once; the unit check runs on the value, matching
    // the portable reference.
    let reduced = {
        let modulus = crate::field::goldilocks::MODULUS;
        if coeff >= modulus {
            coeff - modulus
        } else {
            coeff
        }
    };
    if reduced == 1 {
        return;
    }
    let c = consts();
    let cvec = _mm512_set1_epi64(reduced.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = _mm512_loadu_si512(&*dst_lane);
        _mm512_storeu_si512(dst_lane, mulmod(cvec, d, c));
    }
    if !dst_tail.is_empty() {
        mul_assign_avx2(token.v3(), dst_tail, coeff);
    }
}

/// `dst = coeff * src (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
    check_equal(
        "goldilocks::mul_into_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_into_avx512", dst.len(), 8);
    let c = consts();
    let cvec = _mm512_set1_epi64(coeff.cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        _mm512_storeu_si512(dst_lane, mulmod(cvec, _mm512_loadu_si512(src_lane), c));
    }
    if !dst_tail.is_empty() {
        mul_into_avx2(token.v3(), dst_tail, coeff, src_tail);
    }
}

/// `dst[i] = a[i] * b[i] (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics unless all three buffers match in length (whole lanes).
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(token: archmage::X64V4Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "a",
        a.len(),
    );
    check_equal(
        "goldilocks::mul_elementwise_avx512",
        "dst",
        dst.len(),
        "b",
        b.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let product = mulmod(_mm512_loadu_si512(a_lane), _mm512_loadu_si512(b_lane), c);
        _mm512_storeu_si512(dst_lane, product);
    }
    if !dst_tail.is_empty() {
        mul_elementwise_avx2(token.v3(), dst_tail, a_tail, b_tail);
    }
}

/// `dst[i] = dst[i] * src[i] (mod p)`, Goldilocks, AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(token: archmage::X64V4Token, dst: &mut [u8], src: &[u8]) {
    check_equal(
        "goldilocks::mul_elementwise_assign_avx512",
        "dst",
        dst.len(),
        "src",
        src.len(),
    );
    check_elem_multiple("goldilocks::mul_elementwise_assign_avx512", dst.len(), 8);
    let c = consts();
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let product = mulmod(
            _mm512_loadu_si512(&*dst_lane),
            _mm512_loadu_si512(src_lane),
            c,
        );
        _mm512_storeu_si512(dst_lane, product);
    }
    if !dst_tail.is_empty() {
        mul_elementwise_assign_avx2(token.v3(), dst_tail, src_tail);
    }
}

/// Inner product `sum(a[i] * b[i]) (mod p)`, Goldilocks, AVX-512.
///
/// Every input lane bit pattern is legal; output is canonical `< P`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial lane.
#[allow(clippy::cast_possible_truncation)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(token: archmage::X64V4Token, a: &[u8], b: &[u8]) -> u64 {
    check_equal("goldilocks::dot_product_avx512", "a", a.len(), "b", b.len());
    check_elem_multiple("goldilocks::dot_product_avx512", a.len(), 8);
    if a.len() < 64 {
        return dot_product_avx2(token.v3(), a, b);
    }
    let c = consts();
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let (a_pairs, a_rest) = a.as_chunks::<128>();
    let (b_pairs, b_rest) = b.as_chunks::<128>();
    for (a_pair, b_pair) in a_pairs.iter().zip(b_pairs) {
        let (a_lanes, _) = a_pair.as_chunks::<64>();
        let (b_lanes, _) = b_pair.as_chunks::<64>();
        let p0 = mulmod(
            _mm512_loadu_si512(&a_lanes[0]),
            _mm512_loadu_si512(&b_lanes[0]),
            c,
        );
        acc0 = addmod(acc0, p0, c);
        let p1 = mulmod(
            _mm512_loadu_si512(&a_lanes[1]),
            _mm512_loadu_si512(&b_lanes[1]),
            c,
        );
        acc1 = addmod(acc1, p1, c);
    }
    let mut acc = addmod(acc0, acc1, c);
    let (a_lanes, a_tail) = a_rest.as_chunks::<64>();
    let (b_lanes, b_tail) = b_rest.as_chunks::<64>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let prod = mulmod(_mm512_loadu_si512(a_lane), _mm512_loadu_si512(b_lane), c);
        acc = addmod(acc, prod, c);
    }
    let mut lanes = [0u8; 64];
    _mm512_storeu_si512(&mut lanes, acc);
    let mut sum = 0u128;
    for chunk in lanes.chunks_exact(8) {
        sum += u128::from(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    if !a_tail.is_empty() {
        sum += u128::from(dot_product_avx2(token.v3(), a_tail, b_tail));
    }
    (sum % u128::from(goldilocks::MODULUS)) as u64
}

/// `dst[i] += value (mod p)`, Goldilocks, AVX-512. The raw `value` word is
/// canonicalized once on entry.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::add_assign_scalar_avx512", dst.len(), 8);
    let c = consts();
    let svec = _mm512_set1_epi64(Elem::<Goldilocks>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        _mm512_storeu_si512(dst_lane, addmod(d, svec, c));
    }
    if !dst_tail.is_empty() {
        add_assign_scalar_avx2(token.v3(), dst_tail, value);
    }
}

/// `dst[i] -= value (mod p)`, Goldilocks, AVX-512. The raw `value` word is
/// canonicalized once on entry.
///
/// # Panics
/// Panics on a partial trailing lane.
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_scalar_avx512(token: archmage::X64V4Token, dst: &mut [u8], value: u64) {
    check_elem_multiple("goldilocks::sub_assign_scalar_avx512", dst.len(), 8);
    let c = consts();
    let svec = _mm512_set1_epi64(Elem::<Goldilocks>::from_raw(value).to_raw().cast_signed());
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for dst_lane in dst_lanes {
        let d = canon(_mm512_loadu_si512(&*dst_lane), c);
        _mm512_storeu_si512(dst_lane, submod(d, svec, c));
    }
    if !dst_tail.is_empty() {
        sub_assign_scalar_avx2(token.v3(), dst_tail, value);
    }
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

/// One butterfly row pair over one 64-byte lane group for the unit
/// twiddle: the high lane needs no product, only its canonical form.
/// Returns canonical `(u + v, u - v)` over eight lanes.
///
/// One conditional subtract covers every raw `u64`, since `2^64 < 2p`, and
/// the canonical add and subtract complete both outputs.
#[archmage::attune(v4)]
#[must_use]
fn butterfly_lanes_unit(u_raw: __m512i, v_raw: __m512i, c: Consts) -> (__m512i, __m512i) {
    let u = canon(u_raw, c);
    let w = canon(v_raw, c);
    (addmod(u, w, c), submod(u, w, c))
}

/// One butterfly row pair over one 64-byte lane group for a `±2^k`
/// twiddle, `1 <= k < 64`: the product is the exact 128-bit shift pair,
/// which the split fold reduces like any 128-bit product. Returns the
/// canonical `(low + tw · high, low - tw · high)` lane vectors.
#[archmage::attune(v4)]
#[must_use]
fn butterfly_lanes_shift(
    u_raw: __m512i,
    v_raw: __m512i,
    k: u32,
    negate: bool,
    c: Consts,
) -> (__m512i, __m512i) {
    let kvec = _mm512_set1_epi64(i64::from(k));
    let nkvec = _mm512_set1_epi64(i64::from(64 - k));
    let hi = _mm512_srlv_epi64(v_raw, nkvec);
    let lo = _mm512_sllv_epi64(v_raw, kvec);
    let u = canon(u_raw, c);
    let w = fold_wide(hi, lo, c);
    let sum = addmod(u, w, c);
    let diff = submod(u, w, c);
    // `tw = p - 2^k`: the product is the additive inverse of the shifted
    // one, so the sum and difference outputs trade places.
    if negate { (diff, sum) } else { (sum, diff) }
}

/// One radix-2 DIT butterfly stage over Goldilocks lanes, AVX-512.
///
/// `rows` holds whole blocks of `2 * twiddles.len()` contiguous
/// `row_len`-byte rows: `twiddles.len()` low rows followed by
/// `twiddles.len()` high rows. For every block and every `j`, the low row
/// `j` becomes `low[j] + twiddles[j] * high[j]` and the high row `j`
/// becomes `low[j] - twiddles[j] * high[j]`, all modulo `p`. Eight lanes
/// per vector share the fused single-pass body: each vector loads its low
/// and high lanes once, the raw low lane canonicalizes through the
/// one-subtraction range proof, the raw high lane joins the product without
/// normalizing, and the canonical add and subtract complete both outputs.
/// Every raw lane bit pattern is legal, and every stored lane is canonical
/// — zero and unit twiddles included. The unit and `±2^k` twiddles skip
/// the product: the unit path canonicalizes both lanes, and the shift path
/// reduces the exact 128-bit shift pair. The 32-byte remainder of each row
/// pair runs the matching AVX2 lane pair, and its own sub-lane remainder
/// runs the portable tail.
///
/// # Panics
///
/// Panics if `row_len` is zero or holds a partial eight-byte lane, if
/// `twiddles` is empty, or if `rows.len()` is not a whole number of
/// `2 * twiddles.len() * row_len`-byte blocks.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn butterfly_dit_stage_avx512(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    twiddles: &[Elem<Goldilocks>],
) {
    check_stage_geometry(
        "goldilocks::avx512::butterfly_dit_stage_avx512",
        rows.len(),
        row_len,
        twiddles.len(),
    );
    let c = consts();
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
            let cvec = _mm512_set1_epi64(tw.to_raw().cast_signed());
            let (low_lanes, low_rest) = low.as_chunks_mut::<64>();
            let (high_lanes, high_rest) = high.as_chunks_mut::<64>();
            for (dl, dh) in low_lanes.iter_mut().zip(high_lanes.iter_mut()) {
                let u = _mm512_loadu_si512(&*dl);
                let v = _mm512_loadu_si512(&*dh);
                let (sum, diff) = match kind {
                    TwiddleKind::Unit => butterfly_lanes_unit(u, v, c),
                    TwiddleKind::NegUnit => {
                        let (sum, diff) = butterfly_lanes_unit(u, v, c);
                        (diff, sum)
                    }
                    TwiddleKind::Shift(k) => butterfly_lanes_shift(u, v, k, false, c),
                    TwiddleKind::NegShift(k) => butterfly_lanes_shift(u, v, k, true, c),
                    TwiddleKind::Generic => {
                        let u = canon(u, c);
                        // The raw high lane joins the product without
                        // normalizing.
                        let w = mulmod(cvec, v, c);
                        (addmod(u, w, c), submod(u, w, c))
                    }
                };
                _mm512_storeu_si512(dl, sum);
                _mm512_storeu_si512(dh, diff);
            }
            // The 32-byte remainder runs the matching AVX2 lane pair.
            let (low_32, low_tail) = low_rest.as_chunks_mut::<32>();
            let (high_32, high_tail) = high_rest.as_chunks_mut::<32>();
            if !low_32.is_empty() {
                let cvec = _mm256_set1_epi64x(tw.to_raw().cast_signed());
                for (dl, dh) in low_32.iter_mut().zip(high_32.iter_mut()) {
                    let u = _mm256_loadu_si256(&*dl);
                    let v = _mm256_loadu_si256(&*dh);
                    let (sum, diff) = match kind {
                        TwiddleKind::Unit => super::avx2::butterfly_lanes_unit_avx2(u, v),
                        TwiddleKind::NegUnit => {
                            let (sum, diff) = super::avx2::butterfly_lanes_unit_avx2(u, v);
                            (diff, sum)
                        }
                        TwiddleKind::Shift(k) => {
                            super::avx2::butterfly_lanes_shift_avx2(u, v, k, false)
                        }
                        TwiddleKind::NegShift(k) => {
                            super::avx2::butterfly_lanes_shift_avx2(u, v, k, true)
                        }
                        TwiddleKind::Generic => super::avx2::butterfly_lanes_avx2(u, v, cvec),
                    };
                    _mm256_storeu_si256(dl, sum);
                    _mm256_storeu_si256(dh, diff);
                }
            }
            tail_butterfly(low_tail, high_tail, tw);
        }
    }
}
