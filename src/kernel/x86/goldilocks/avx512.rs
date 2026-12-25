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

// ---------------------------------------------------------------------------
// Multi-row gather and matrix kernels
// ---------------------------------------------------------------------------

const TERM_BLOCK_GATHER: usize = 32;
const TERM_BLOCK_MATRIX: usize = 16;

/// `(x · y) mod p` for arbitrary raw 64-bit `x`, reusing hoisted `x_hi` and
/// broadcast coefficient halves `(y, y_hi)` across output rows.
#[inline]
#[archmage::attune(v4)]
fn mulmod_prepared(x: __m512i, x_hi: __m512i, y: __m512i, y_hi: __m512i, c: Consts) -> __m512i {
    let ll = _mm512_mul_epu32(x, y);
    let lh = _mm512_mul_epu32(x, y_hi);
    let hl = _mm512_mul_epu32(x_hi, y);
    let hh = _mm512_mul_epu32(x_hi, y_hi);
    let t0 = _mm512_add_epi64(hl, _mm512_srli_epi64::<32>(ll));
    let t1 = _mm512_add_epi64(lh, _mm512_and_si512(t0, c.eps));
    let hi = _mm512_add_epi64(
        _mm512_add_epi64(hh, _mm512_srli_epi64::<32>(t0)),
        _mm512_srli_epi64::<32>(t1),
    );
    let lo = _mm512_mask_blend_epi32(ODD_LANES, ll, _mm512_slli_epi64::<32>(t1));
    fold_wide(hi, lo, c)
}

/// Fused gather accumulation: `dst += sum_t coeffs[t] * srcs[t] (mod p)`,
/// AVX-512.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every slice has equal
/// whole-element length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gather_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    gather_impl_avx512::<false>(dst, coeffs, srcs, token);
}

/// Fused gather overwrite: `dst = sum_t coeffs[t] * srcs[t] (mod p)`,
/// AVX-512.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every slice has equal
/// whole-element length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gather_avx512(
    token: archmage::X64V4Token,
    dst: &mut [u8],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    gather_impl_avx512::<true>(dst, coeffs, srcs, token);
}

#[archmage::attune(wrap, import_intrinsics)]
fn gather_impl_avx512<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
    token: archmage::X64V4Token,
) {
    check_elem_multiple("goldilocks::gather_avx512", dst.len(), 8);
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
    if coeffs.iter().all(|c| goldilocks::reduce(c.to_raw()) == 0) {
        if OVERWRITE {
            dst.fill(0);
        }
        return;
    }
    let full = dst.len() / 64 * 64;
    if full > 0 {
        gather_body_avx512::<OVERWRITE>(&mut dst[..full], coeffs, srcs);
    }
    if full < dst.len() {
        let tail = &mut dst[full..];
        if OVERWRITE {
            tail.fill(0);
        }
        let v3 = token.v3();
        for (&coeff, &src) in coeffs.iter().zip(srcs) {
            let raw = goldilocks::reduce(coeff.to_raw());
            if raw != 0 {
                mul_add_avx2(v3, tail, raw, &src[full..]);
            }
        }
    }
}

#[archmage::attune(v4, import_intrinsics)]
#[allow(clippy::too_many_lines)]
fn gather_body_avx512<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    let c = consts();
    let full = dst.len();
    let full4 = full / 256 * 256;
    let mut first_block = true;
    for block in (0..srcs.len()).step_by(TERM_BLOCK_GATHER) {
        let end = (block + TERM_BLOCK_GATHER).min(srcs.len());
        let mut term_raw = [0u64; TERM_BLOCK_GATHER];
        let mut term_cvec = [_mm512_setzero_si512(); TERM_BLOCK_GATHER];
        let mut term_chi = [_mm512_setzero_si512(); TERM_BLOCK_GATHER];
        let mut term_src: [&[u8]; TERM_BLOCK_GATHER] = [&[]; TERM_BLOCK_GATHER];
        let mut active = 0usize;
        for (&coeff, &src) in coeffs[block..end].iter().zip(&srcs[block..end]) {
            let raw = goldilocks::reduce(coeff.to_raw());
            if raw != 0 {
                term_raw[active] = raw;
                term_cvec[active] = _mm512_set1_epi64(raw.cast_signed());
                term_chi[active] = _mm512_set1_epi64((raw >> 32).cast_signed());
                term_src[active] = src;
                active += 1;
            }
        }
        if active == 0 {
            continue;
        }
        let overwrite_block = OVERWRITE && first_block;
        let load_canon = !OVERWRITE && first_block;
        first_block = false;
        for offset in (0..full4).step_by(256) {
            let (mut acc0, mut acc1, mut acc2, mut acc3) = if overwrite_block {
                let z = _mm512_setzero_si512();
                (z, z, z, z)
            } else {
                let (lanes, _) = dst[offset..offset + 256].as_chunks::<64>();
                let a0 = _mm512_loadu_si512(&lanes[0]);
                let a1 = _mm512_loadu_si512(&lanes[1]);
                let a2 = _mm512_loadu_si512(&lanes[2]);
                let a3 = _mm512_loadu_si512(&lanes[3]);
                if load_canon {
                    (canon(a0, c), canon(a1, c), canon(a2, c), canon(a3, c))
                } else {
                    (a0, a1, a2, a3)
                }
            };
            for t in 0..active {
                let raw = term_raw[t];
                let cvec = term_cvec[t];
                let chi = term_chi[t];
                let (lanes, _) = term_src[t][offset..offset + 256].as_chunks::<64>();
                let x0 = _mm512_loadu_si512(&lanes[0]);
                let x1 = _mm512_loadu_si512(&lanes[1]);
                let x2 = _mm512_loadu_si512(&lanes[2]);
                let x3 = _mm512_loadu_si512(&lanes[3]);
                let (p0, p1, p2, p3) = if raw == 1 {
                    (canon(x0, c), canon(x1, c), canon(x2, c), canon(x3, c))
                } else {
                    (
                        mulmod_prepared(x0, _mm512_srli_epi64::<32>(x0), cvec, chi, c),
                        mulmod_prepared(x1, _mm512_srli_epi64::<32>(x1), cvec, chi, c),
                        mulmod_prepared(x2, _mm512_srli_epi64::<32>(x2), cvec, chi, c),
                        mulmod_prepared(x3, _mm512_srli_epi64::<32>(x3), cvec, chi, c),
                    )
                };
                acc0 = addmod(acc0, p0, c);
                acc1 = addmod(acc1, p1, c);
                acc2 = addmod(acc2, p2, c);
                acc3 = addmod(acc3, p3, c);
            }
            let (lanes, _) = dst[offset..offset + 256].as_chunks_mut::<64>();
            _mm512_storeu_si512(&mut lanes[0], acc0);
            _mm512_storeu_si512(&mut lanes[1], acc1);
            _mm512_storeu_si512(&mut lanes[2], acc2);
            _mm512_storeu_si512(&mut lanes[3], acc3);
        }
        for offset in (full4..full).step_by(64) {
            let lane: &[u8; 64] = dst[offset..offset + 64].try_into().expect("64-byte lane");
            let mut acc = if overwrite_block {
                _mm512_setzero_si512()
            } else if load_canon {
                canon(_mm512_loadu_si512(lane), c)
            } else {
                _mm512_loadu_si512(lane)
            };
            for t in 0..active {
                let raw = term_raw[t];
                let s: &[u8; 64] = term_src[t][offset..offset + 64]
                    .try_into()
                    .expect("64-byte lane");
                let x = _mm512_loadu_si512(s);
                let prod = if raw == 1 {
                    canon(x, c)
                } else {
                    mulmod_prepared(x, _mm512_srli_epi64::<32>(x), term_cvec[t], term_chi[t], c)
                };
                acc = addmod(acc, prod, c);
            }
            let lane: &mut [u8; 64] = (&mut dst[offset..offset + 64])
                .try_into()
                .expect("64-byte lane");
            _mm512_storeu_si512(lane, acc);
        }
    }
}

/// Fused matrix accumulation into contiguous rows:
/// `rows[j] += sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_avx512(
    token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx512::<false>(rows, row_len, nrows, coeffs, srcs, token);
}

/// Fused matrix overwrite into contiguous rows:
/// `rows[j] = sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_avx512(
    token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    matrix_contiguous_impl_avx512::<true>(rows, row_len, nrows, coeffs, srcs, token);
}

#[archmage::attune(wrap, import_intrinsics)]
fn matrix_contiguous_impl_avx512<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
    token: archmage::X64V4Token,
) {
    check_elem_multiple("goldilocks::matrix_avx512", row_len, 8);
    let used = nrows
        .checked_mul(row_len)
        .expect("goldilocks::matrix_avx512: row geometry overflows");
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
    let v3 = token.v3();
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let mut group: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx512::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        first += 4;
    }
    if first + 2 <= nrows {
        let mut group: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked rows"));
        matrix_group_avx512::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        first += 2;
    }
    if first < nrows {
        let mut group: [&mut [u8]; 1] = [iter.next().expect("checked rows")];
        matrix_group_avx512::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
    }
}

/// Fused matrix accumulation into independent row slices:
/// `dsts[j] += sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_avx512(
    token: archmage::X64V4Token,
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx512::<false>(dsts, coeffs, srcs, token);
}

/// Fused matrix overwrite into independent row slices:
/// `dsts[j] = sum_t coeffs[t * nrows + j] * srcs[t] (mod p)`, AVX-512.
///
/// # Panics
/// Panics unless geometry matches and all slices share equal whole-element
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_avx512(
    token: archmage::X64V4Token,
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    matrix_rows_impl_avx512::<true>(dsts, coeffs, srcs, token);
}

#[archmage::attune(wrap, import_intrinsics)]
fn matrix_rows_impl_avx512<const OVERWRITE: bool>(
    dsts: &mut [&mut [u8]],
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
    token: archmage::X64V4Token,
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    let row_len = dsts[0].len();
    check_elem_multiple("goldilocks::matrix_rows_avx512", row_len, 8);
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
    let v3 = token.v3();
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        let mut group: [&mut [u8]; 4] = [r0, r1, r2, r3];
        matrix_group_avx512::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<4, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        let mut group: [&mut [u8]; 2] = [r0, r1];
        matrix_group_avx512::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<2, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        let mut group: [&mut [u8]; 1] = [r0];
        matrix_group_avx512::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs);
        matrix_group_tail::<1, OVERWRITE>(&mut group, first, nrows, row_len, coeffs, srcs, v3);
    }
}

fn matrix_group_tail<const N: usize, const OVERWRITE: bool>(
    rows: &mut [&mut [u8]; N],
    first: usize,
    nrows: usize,
    row_len: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
    v3: archmage::X64V3Token,
) {
    let full = row_len / 64 * 64;
    if full >= row_len {
        return;
    }
    for (k, row) in rows.iter_mut().enumerate() {
        let tail = &mut row[full..];
        if OVERWRITE {
            tail.fill(0);
        }
        for (term, &src) in srcs.iter().enumerate() {
            let raw = goldilocks::reduce(coeffs[term * nrows + first + k].to_raw());
            if raw != 0 {
                mul_add_avx2(v3, tail, raw, &src[full..]);
            }
        }
    }
}

#[archmage::attune(v4, import_intrinsics)]
#[allow(clippy::too_many_lines)]
fn matrix_group_avx512<const N: usize, const OVERWRITE: bool>(
    rows: &mut [&mut [u8]; N],
    first: usize,
    nrows: usize,
    row_len: usize,
    coeffs: &[Elem<Goldilocks>],
    srcs: &[&[u8]],
) {
    let full = row_len / 64 * 64;
    if full == 0 {
        return;
    }
    let full2 = row_len / 128 * 128;
    let active_rows: [bool; N] = if OVERWRITE {
        [true; N]
    } else {
        core::array::from_fn(|k| {
            (0..srcs.len()).any(|t| goldilocks::reduce(coeffs[t * nrows + first + k].to_raw()) != 0)
        })
    };
    if !OVERWRITE && !active_rows.iter().any(|&a| a) {
        return;
    }
    let c = consts();
    let mut first_block = true;
    for block in (0..srcs.len()).step_by(TERM_BLOCK_MATRIX) {
        let count = (srcs.len() - block).min(TERM_BLOCK_MATRIX);
        let mut term_raw = [[0u64; N]; TERM_BLOCK_MATRIX];
        let mut term_cvec = [[_mm512_setzero_si512(); N]; TERM_BLOCK_MATRIX];
        let mut term_chi = [[_mm512_setzero_si512(); N]; TERM_BLOCK_MATRIX];
        let mut term_src: [&[u8]; TERM_BLOCK_MATRIX] = [&[]; TERM_BLOCK_MATRIX];
        let mut active_terms = 0usize;
        for (term, &src) in srcs[block..block + count].iter().enumerate() {
            let base = (block + term) * nrows + first;
            let mut any_nz = false;
            let mut raws = [0u64; N];
            let mut cvecs = [_mm512_setzero_si512(); N];
            let mut chis = [_mm512_setzero_si512(); N];
            for k in 0..N {
                let raw = goldilocks::reduce(coeffs[base + k].to_raw());
                if raw != 0 {
                    any_nz = true;
                    raws[k] = raw;
                    cvecs[k] = _mm512_set1_epi64(raw.cast_signed());
                    chis[k] = _mm512_set1_epi64((raw >> 32).cast_signed());
                }
            }
            if any_nz {
                term_raw[active_terms] = raws;
                term_cvec[active_terms] = cvecs;
                term_chi[active_terms] = chis;
                term_src[active_terms] = src;
                active_terms += 1;
            }
        }
        if active_terms == 0 {
            continue;
        }
        let overwrite_block = OVERWRITE && first_block;
        let load_canon = !OVERWRITE && first_block;
        first_block = false;
        for offset in (0..full2).step_by(128) {
            let mut acc0: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    if !active_rows[k] {
                        return _mm512_setzero_si512();
                    }
                    let lane: &[u8; 64] = rows[k][offset..offset + 64]
                        .try_into()
                        .expect("64-byte lane");
                    let v = _mm512_loadu_si512(lane);
                    if load_canon { canon(v, c) } else { v }
                })
            };
            let mut acc1: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    if !active_rows[k] {
                        return _mm512_setzero_si512();
                    }
                    let lane: &[u8; 64] = rows[k][offset + 64..offset + 128]
                        .try_into()
                        .expect("64-byte lane");
                    let v = _mm512_loadu_si512(lane);
                    if load_canon { canon(v, c) } else { v }
                })
            };
            for t in 0..active_terms {
                let (lanes, _) = term_src[t][offset..offset + 128].as_chunks::<64>();
                let x0 = _mm512_loadu_si512(&lanes[0]);
                let x1 = _mm512_loadu_si512(&lanes[1]);
                let x0_hi = _mm512_srli_epi64::<32>(x0);
                let x1_hi = _mm512_srli_epi64::<32>(x1);
                let raws = term_raw[t];
                let cvecs = term_cvec[t];
                let chis = term_chi[t];
                for k in 0..N {
                    let raw = raws[k];
                    if raw == 0 {
                        continue;
                    }
                    let (p0, p1) = if raw == 1 {
                        (canon(x0, c), canon(x1, c))
                    } else {
                        (
                            mulmod_prepared(x0, x0_hi, cvecs[k], chis[k], c),
                            mulmod_prepared(x1, x1_hi, cvecs[k], chis[k], c),
                        )
                    };
                    acc0[k] = addmod(acc0[k], p0, c);
                    acc1[k] = addmod(acc1[k], p1, c);
                }
            }
            for k in 0..N {
                if !active_rows[k] {
                    continue;
                }
                let (s0, s1) = rows[k][offset..offset + 128].split_at_mut(64);
                let l0: &mut [u8; 64] = s0.try_into().expect("64-byte lane");
                let l1: &mut [u8; 64] = s1.try_into().expect("64-byte lane");
                _mm512_storeu_si512(l0, acc0[k]);
                _mm512_storeu_si512(l1, acc1[k]);
            }
        }
        for offset in (full2..full).step_by(64) {
            let mut acc: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    if !active_rows[k] {
                        return _mm512_setzero_si512();
                    }
                    let lane: &[u8; 64] = rows[k][offset..offset + 64]
                        .try_into()
                        .expect("64-byte lane");
                    let v = _mm512_loadu_si512(lane);
                    if load_canon { canon(v, c) } else { v }
                })
            };
            for t in 0..active_terms {
                let s: &[u8; 64] = term_src[t][offset..offset + 64]
                    .try_into()
                    .expect("64-byte lane");
                let x = _mm512_loadu_si512(s);
                let x_hi = _mm512_srli_epi64::<32>(x);
                let raws = term_raw[t];
                let cvecs = term_cvec[t];
                let chis = term_chi[t];
                for k in 0..N {
                    let raw = raws[k];
                    if raw == 0 {
                        continue;
                    }
                    let prod = if raw == 1 {
                        canon(x, c)
                    } else {
                        mulmod_prepared(x, x_hi, cvecs[k], chis[k], c)
                    };
                    acc[k] = addmod(acc[k], prod, c);
                }
            }
            for k in 0..N {
                if !active_rows[k] {
                    continue;
                }
                let lane: &mut [u8; 64] = (&mut rows[k][offset..offset + 64])
                    .try_into()
                    .expect("64-byte lane");
                _mm512_storeu_si512(lane, acc[k]);
            }
        }
    }
    if OVERWRITE && first_block {
        for row in rows.iter_mut() {
            row[..full].fill(0);
        }
    }
}
