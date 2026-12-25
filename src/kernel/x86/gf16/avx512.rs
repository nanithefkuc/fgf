//! AVX-512 GFNI GF(2^16) kernels over 64-byte lanes, under `simd512`.
//!
//! Each lane contains complete two-byte elements. The adjacent-byte exchange
//! and coefficient broadcasts share the tower identity of the narrower GFNI
//! kernels, and remainders descend through them. Matrix tiles borrow disjoint
//! row slices, so the destination geometry needs no raw pointers; the
//! destination is loaded once per block of terms.
//!
//! Every entry is a safe [`archmage`] capability-token function taking an
//! `X64V4xToken`.

use super::gfni;
use super::ssse3::hxor_128_to_pair;
use super::{broadcast_words, check_elements};
use crate::kernel::Matrix;
use crate::kernel::proven_checks::check_terms;
use crate::kernel::routing::MUL_ADD_PEEL_MIN;
use crate::kernel::tables::TowerCoeff;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const SWAP_ADJACENT_AVX512: [u8; 64] = {
    let mut mask = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        mask[i] = super::SWAP_ADJACENT[i % 16];
        i += 1;
    }
    mask
};

#[archmage::attune(v4x, import_intrinsics)]
pub(super) fn swap_mask() -> __m512i {
    _mm512_loadu_si512(&SWAP_ADJACENT_AVX512)
}

#[archmage::attune(v4x)]
pub(super) fn factors(coeff: TowerCoeff) -> (__m512i, __m512i) {
    let (same, cross) = broadcast_words(coeff);
    (_mm512_set1_epi16(same), _mm512_set1_epi16(cross))
}

#[archmage::attune(v4x)]
pub(super) fn scale(x: __m512i, swapped: __m512i, same: __m512i, cross: __m512i) -> __m512i {
    _mm512_xor_si512(
        _mm512_gf2p8mul_epi8(x, same),
        _mm512_gf2p8mul_epi8(swapped, cross),
    )
}

/// Head bytes that put `dst`'s 64-byte accesses on a cache-line boundary,
/// or `0` below [`MUL_ADD_PEEL_MIN`] or when the head would split an element.
#[inline]
fn peel(dst: &[u8]) -> usize {
    let head = dst.as_ptr().align_offset(64);
    if dst.len() < MUL_ADD_PEEL_MIN || head >= dst.len() || !head.is_multiple_of(2) {
        0
    } else {
        head
    }
}

/// Accumulates a scaled source into the destination over GF(2^16).
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4xToken, dst: &mut [u8], coeff: TowerCoeff, src: &[u8]) {
    check_elements("gf16::mul_add_avx512", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_add_avx512: dst and src lengths differ"
    );
    if dst.len() < 64 {
        return gfni::mul_add_gfni(token.v3_gfni_crypto(), dst, coeff, src);
    }
    // The peel fires only from `MUL_ADD_PEEL_MIN` bytes, far above one
    // lane, so the body below always has a whole 64-byte lane left.
    let head = peel(dst);
    let (dst_head, dst) = dst.split_at_mut(head);
    let (src_head, src) = src.split_at(head);
    if head > 0 {
        gfni::mul_add_gfni(token.v3_gfni_crypto(), dst_head, coeff, src_head);
    }
    let (same, cross) = factors(coeff);
    let swap = swap_mask();
    // Four independent multiply chains per 256-byte tile, as in the 32-byte
    // GFNI body: a single destination has no other work to hide the
    // multiplier latency behind.
    let (dtiles, dmid) = dst.as_chunks_mut::<256>();
    let (stiles, smid) = src.as_chunks::<256>();
    for (dtile, stile) in dtiles.iter_mut().zip(stiles) {
        let (d, _) = dtile.as_chunks_mut::<64>();
        let (s, _) = stile.as_chunks::<64>();
        for (dlane, slane) in d.iter_mut().zip(s) {
            let x = _mm512_loadu_si512(slane);
            let old = _mm512_loadu_si512(&*dlane);
            let product = scale(x, _mm512_shuffle_epi8(x, swap), same, cross);
            _mm512_storeu_si512(dlane, _mm512_xor_si512(old, product));
        }
    }
    let (dlanes, drest) = dmid.as_chunks_mut::<64>();
    let (slanes, srest) = smid.as_chunks::<64>();
    for (d, s) in dlanes.iter_mut().zip(slanes) {
        let x = _mm512_loadu_si512(s);
        let old = _mm512_loadu_si512(&*d);
        _mm512_storeu_si512(
            d,
            _mm512_xor_si512(old, scale(x, _mm512_shuffle_epi8(x, swap), same, cross)),
        );
    }
    if !drest.is_empty() {
        gfni::mul_add_gfni(token.v3_gfni_crypto(), drest, coeff, srest);
    }
}

/// Scales the destination in place over GF(2^16).
///
/// # Panics
/// Panics if the destination contains a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4xToken, dst: &mut [u8], coeff: TowerCoeff) {
    check_elements("gf16::mul_assign_avx512", dst.len());
    if dst.len() < 64 {
        return gfni::mul_assign_gfni(token.v3_gfni_crypto(), dst, coeff);
    }
    let (same, cross) = factors(coeff);
    let swap = swap_mask();
    let (lanes, rest) = dst.as_chunks_mut::<64>();
    for lane in lanes {
        let x = _mm512_loadu_si512(&*lane);
        _mm512_storeu_si512(lane, scale(x, _mm512_shuffle_epi8(x, swap), same, cross));
    }
    gfni::mul_assign_gfni(token.v3_gfni_crypto(), rest, coeff);
}

/// Overwrites the destination with a scaled source over GF(2^16).
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeff: TowerCoeff,
    src: &[u8],
) {
    check_elements("gf16::mul_into_avx512", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_into_avx512: dst and src lengths differ"
    );
    if dst.len() < 64 {
        return gfni::mul_into_gfni(token.v3_gfni_crypto(), dst, coeff, src);
    }
    // The peel fires only from `MUL_ADD_PEEL_MIN` bytes, far above one
    // lane, so the body below always has a whole 64-byte lane left.
    let head = peel(dst);
    let (dst_head, dst) = dst.split_at_mut(head);
    let (src_head, src) = src.split_at(head);
    if head > 0 {
        gfni::mul_into_gfni(token.v3_gfni_crypto(), dst_head, coeff, src_head);
    }
    let (same, cross) = factors(coeff);
    let swap = swap_mask();
    let (dlanes, drest) = dst.as_chunks_mut::<64>();
    let (slanes, srest) = src.as_chunks::<64>();
    for (d, s) in dlanes.iter_mut().zip(slanes) {
        let x = _mm512_loadu_si512(s);
        _mm512_storeu_si512(d, scale(x, _mm512_shuffle_epi8(x, swap), same, cross));
    }
    gfni::mul_into_gfni(token.v3_gfni_crypto(), drest, coeff, srest);
}

#[archmage::attune(v4x)]
fn multiply(x: __m512i, y: __m512i, swap: __m512i, even: __m512i, delta: __m512i) -> __m512i {
    let direct = _mm512_gf2p8mul_epi8(x, y);
    let crossed = _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, swap));
    let delta_bd = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(direct, swap), delta);
    let constant = _mm512_xor_si512(direct, delta_bd);
    let extension = _mm512_xor_si512(
        _mm512_xor_si512(crossed, _mm512_shuffle_epi8(crossed, swap)),
        direct,
    );
    _mm512_xor_si512(
        _mm512_and_si512(constant, even),
        _mm512_andnot_si512(even, extension),
    )
}

/// Overwrites the destination with elementwise tower products.
///
/// # Panics
/// Panics unless all buffers have the same complete-element length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    b_raw: u8,
    reduction: u8,
) {
    check_elements("gf16::mul_elementwise_avx512", dst.len());
    assert_eq!(
        dst.len(),
        a.len(),
        "gf16::mul_elementwise_avx512: dst and a lengths differ"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "gf16::mul_elementwise_avx512: dst and b lengths differ"
    );
    if dst.len() < 64 {
        return gfni::mul_elementwise_gfni(token.v3_gfni_crypto(), dst, a, b, b_raw, reduction);
    }
    let swap = swap_mask();
    let even = _mm512_set1_epi16(0x00ff);
    let delta = _mm512_set1_epi16(i16::from_ne_bytes([b_raw, 0]));
    let (dlanes, drest) = dst.as_chunks_mut::<64>();
    let (alanes, arest) = a.as_chunks::<64>();
    let (blanes, brest) = b.as_chunks::<64>();
    for ((d, a), b) in dlanes.iter_mut().zip(alanes).zip(blanes) {
        _mm512_storeu_si512(
            d,
            multiply(
                _mm512_loadu_si512(a),
                _mm512_loadu_si512(b),
                swap,
                even,
                delta,
            ),
        );
    }
    gfni::mul_elementwise_gfni(
        token.v3_gfni_crypto(),
        drest,
        arest,
        brest,
        b_raw,
        reduction,
    );
}

/// Multiplies the destination in place by the elementwise source.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    b_raw: u8,
    reduction: u8,
) {
    check_elements("gf16::mul_elementwise_assign_avx512", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_elementwise_assign_avx512: dst and src lengths differ"
    );
    if dst.len() < 64 {
        return gfni::mul_elementwise_assign_gfni(
            token.v3_gfni_crypto(),
            dst,
            src,
            b_raw,
            reduction,
        );
    }
    let swap = swap_mask();
    let even = _mm512_set1_epi16(0x00ff);
    let delta = _mm512_set1_epi16(i16::from_ne_bytes([b_raw, 0]));
    let (dlanes, drest) = dst.as_chunks_mut::<64>();
    let (slanes, srest) = src.as_chunks::<64>();
    for (d, s) in dlanes.iter_mut().zip(slanes) {
        let x = _mm512_loadu_si512(&*d);
        _mm512_storeu_si512(d, multiply(x, _mm512_loadu_si512(s), swap, even, delta));
    }
    gfni::mul_elementwise_assign_gfni(token.v3_gfni_crypto(), drest, srest, b_raw, reduction);
}

/// Inner product `sum(a[i] * b[i])` over interleaved `GF(2^16)` elements, AVX-512 GFNI.
///
/// Accumulates `[ac, bd]` and `[ad, bc]` separately across 64-byte lanes,
/// folds the `DELTA * bd` reduction once at the end, and delegates any
/// sub-64-byte remainder to [`gfni::dot_product_gfni`].
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(
    token: archmage::X64V4xToken,
    a: &[u8],
    b: &[u8],
    b_raw: u8,
    reduction: u8,
) -> u16 {
    check_elements("gf16::dot_product_avx512", a.len());
    assert_eq!(
        a.len(),
        b.len(),
        "gf16::dot_product_avx512: a and b lengths differ"
    );
    if a.len() < 64 {
        return gfni::dot_product_gfni(token.v3_gfni_crypto(), a, b, b_raw, reduction);
    }
    let swap = swap_mask();
    let mut direct512 = _mm512_setzero_si512();
    let mut crossed512 = _mm512_setzero_si512();
    let (alanes, arest) = a.as_chunks::<64>();
    let (blanes, brest) = b.as_chunks::<64>();
    for (alane, blane) in alanes.iter().zip(blanes) {
        let x = _mm512_loadu_si512(alane);
        let y = _mm512_loadu_si512(blane);
        direct512 = _mm512_xor_si512(direct512, _mm512_gf2p8mul_epi8(x, y));
        crossed512 = _mm512_xor_si512(
            crossed512,
            _mm512_gf2p8mul_epi8(x, _mm512_shuffle_epi8(y, swap)),
        );
    }
    let direct256 = _mm256_xor_si256(
        _mm512_castsi512_si256(direct512),
        _mm512_extracti64x4_epi64::<1>(direct512),
    );
    let crossed256 = _mm256_xor_si256(
        _mm512_castsi512_si256(crossed512),
        _mm512_extracti64x4_epi64::<1>(crossed512),
    );
    let direct128 = _mm_xor_si128(
        _mm256_castsi256_si128(direct256),
        _mm256_extracti128_si256::<1>(direct256),
    );
    let crossed128 = _mm_xor_si128(
        _mm256_castsi256_si128(crossed256),
        _mm256_extracti128_si256::<1>(crossed256),
    );
    let [ac, bd] = hxor_128_to_pair(direct128);
    let [ad, bc] = hxor_128_to_pair(crossed128);
    let delta_bd = gfni::aes_mul_byte(bd, b_raw);
    let mut sum = u16::from_le_bytes([ac ^ delta_bd, ad ^ bc ^ bd]);
    if !arest.is_empty() {
        sum ^= gfni::dot_product_gfni(token.v3_gfni_crypto(), arest, brest, b_raw, reduction);
    }
    sum
}

/// Precompute `(y_same, y_cross)` per 64-byte lane for `y = c + d*u` with
/// `u^2 = u + DELTA`: `y_same = [c, c ^ d]`, `y_cross = [DELTA * d, d]`.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn prep_point_avx512(
    y: __m512i,
    swap: __m512i,
    even: __m512i,
    delta_even: __m512i,
) -> (__m512i, __m512i) {
    let ysw = _mm512_shuffle_epi8(y, swap);
    let ys = _mm512_xor_si512(y, _mm512_andnot_si512(even, ysw));
    let yc = _mm512_xor_si512(
        _mm512_gf2p8mul_epi8(ysw, delta_even),
        _mm512_andnot_si512(even, y),
    );
    (ys, yc)
}

/// One Horner step `acc * y + c` over 64-byte lanes using precomputed
/// `(y_same, y_cross)` and a single `vpternlogd` three-input XOR (`0x96`).
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn horner_step_avx512(
    acc: __m512i,
    ys: __m512i,
    yc: __m512i,
    swap: __m512i,
    c: __m512i,
) -> __m512i {
    let p0 = _mm512_gf2p8mul_epi8(acc, ys);
    let sw = _mm512_shuffle_epi8(acc, swap);
    let p1 = _mm512_gf2p8mul_epi8(sw, yc);
    _mm512_ternarylogic_epi32::<0x96>(p0, p1, c)
}

/// Fused register-resident lane-Horner evaluation over interleaved `GF(2^16)`
/// tower elements using AVX-512 GFNI.
///
/// Unrolls four independent 64-byte accumulators (256 B = 128 elements), then
/// handles `128 B` (two ZMM), `64 B` (one ZMM), and delegates `< 64 B`
/// remainders to [`gfni::horner_lanes_gfni`].
///
/// # Panics
/// Panics unless `dst` and `points` have equal even byte lengths and `coeffs`
/// has an even byte length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn horner_lanes_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    points: &[u8],
    coeffs: &[u8],
    b_raw: u8,
) {
    check_elements("gf16::horner_lanes_avx512", dst.len());
    check_elements("gf16::horner_lanes_avx512", coeffs.len());
    assert_eq!(
        dst.len(),
        points.len(),
        "gf16::horner_lanes_avx512: dst is {} bytes but points is {} bytes",
        dst.len(),
        points.len(),
    );
    if dst.is_empty() {
        return;
    }
    if coeffs.is_empty() {
        dst.fill(0);
        return;
    }
    if dst.len() < 64 {
        gfni::horner_lanes_gfni(token.v3_gfni_crypto(), dst, points, coeffs, b_raw);
        return;
    }
    let swap = swap_mask();
    let even = _mm512_set1_epi16(0x00ff);
    let delta_even = _mm512_set1_epi16(i16::from_ne_bytes([b_raw, 0]));
    let (lower, lead_bytes) = coeffs.split_at(coeffs.len() - 2);
    let (lower_elems, _) = lower.as_chunks::<2>();
    let lead_word = i16::from_le_bytes([lead_bytes[0], lead_bytes[1]]);
    let lead_vec = _mm512_set1_epi16(lead_word);

    let (dst256, dst_rem) = dst.as_chunks_mut::<256>();
    let (pts256, pts_rem) = points.as_chunks::<256>();
    for (d256, p256) in dst256.iter_mut().zip(pts256) {
        let (p, _) = p256.as_chunks::<64>();
        let (ys0, yc0) = prep_point_avx512(_mm512_loadu_si512(&p[0]), swap, even, delta_even);
        let (ys1, yc1) = prep_point_avx512(_mm512_loadu_si512(&p[1]), swap, even, delta_even);
        let (ys2, yc2) = prep_point_avx512(_mm512_loadu_si512(&p[2]), swap, even, delta_even);
        let (ys3, yc3) = prep_point_avx512(_mm512_loadu_si512(&p[3]), swap, even, delta_even);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (lead_vec, lead_vec, lead_vec, lead_vec);
        for &c_bytes in lower_elems.iter().rev() {
            let c_vec = _mm512_set1_epi16(i16::from_le_bytes(c_bytes));
            acc0 = horner_step_avx512(acc0, ys0, yc0, swap, c_vec);
            acc1 = horner_step_avx512(acc1, ys1, yc1, swap, c_vec);
            acc2 = horner_step_avx512(acc2, ys2, yc2, swap, c_vec);
            acc3 = horner_step_avx512(acc3, ys3, yc3, swap, c_vec);
        }
        let (d, _) = d256.as_chunks_mut::<64>();
        _mm512_storeu_si512(&mut d[0], acc0);
        _mm512_storeu_si512(&mut d[1], acc1);
        _mm512_storeu_si512(&mut d[2], acc2);
        _mm512_storeu_si512(&mut d[3], acc3);
    }

    let (dst128, dst_rem) = dst_rem.as_chunks_mut::<128>();
    let (pts128, pts_rem) = pts_rem.as_chunks::<128>();
    for (d128, p128) in dst128.iter_mut().zip(pts128) {
        let (p, _) = p128.as_chunks::<64>();
        let (ys0, yc0) = prep_point_avx512(_mm512_loadu_si512(&p[0]), swap, even, delta_even);
        let (ys1, yc1) = prep_point_avx512(_mm512_loadu_si512(&p[1]), swap, even, delta_even);
        let (mut acc0, mut acc1) = (lead_vec, lead_vec);
        for &c_bytes in lower_elems.iter().rev() {
            let c_vec = _mm512_set1_epi16(i16::from_le_bytes(c_bytes));
            acc0 = horner_step_avx512(acc0, ys0, yc0, swap, c_vec);
            acc1 = horner_step_avx512(acc1, ys1, yc1, swap, c_vec);
        }
        let (d, _) = d128.as_chunks_mut::<64>();
        _mm512_storeu_si512(&mut d[0], acc0);
        _mm512_storeu_si512(&mut d[1], acc1);
    }

    let (dst64, dst_tail) = dst_rem.as_chunks_mut::<64>();
    let (pts64, pts_tail) = pts_rem.as_chunks::<64>();
    for (d64, p64) in dst64.iter_mut().zip(pts64) {
        let (ys, yc) = prep_point_avx512(_mm512_loadu_si512(p64), swap, even, delta_even);
        let mut acc = lead_vec;
        for &c_bytes in lower_elems.iter().rev() {
            let c_vec = _mm512_set1_epi16(i16::from_le_bytes(c_bytes));
            acc = horner_step_avx512(acc, ys, yc, swap, c_vec);
        }
        _mm512_storeu_si512(d64, acc);
    }

    if !dst_tail.is_empty() {
        gfni::horner_lanes_gfni(token.v3_gfni_crypto(), dst_tail, pts_tail, coeffs, b_raw);
    }
}

/// Accumulates every `(coefficients, source)` term into destination rows.
///
/// # Panics
/// Panics if row geometry overflows, a row span exceeds `rows`, or a term
/// does not provide the requested coefficients and source bytes.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_avx512<E>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[E], &[u8])],
) where
    for<'a> [(&'a [E], &'a [u8])]: Matrix<TowerCoeff>,
{
    check_elements("gf16::mul_add_matrix_avx512", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_add_matrix_avx512: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_add_matrix_avx512: rows cannot hold requested rows"
    );
    check_terms("gf16::mul_add_matrix_avx512", row_len, nrows, terms);
    if row_len == 0 || nrows == 0 || terms.is_empty() {
        return;
    }
    mul_add_matrix_avx512_with(token, rows, row_len, nrows, terms);
}

/// Accumulates a borrowed matrix provider into destination rows.
///
/// # Panics
/// Panics if the row length contains a partial element or the requested row
/// span overflows or exceeds `rows`.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_avx512::<false, M>(rows, row_len, nrows, terms, token);
}

/// Overwrite counterpart of [`mul_add_matrix_avx512_with`].
///
/// # Panics
/// Panics if the row length contains a partial element or the requested row
/// span overflows or exceeds `rows`.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_avx512::<true, M>(rows, row_len, nrows, terms, token);
}

#[archmage::attune(v4x, import_intrinsics)]
fn mul_matrix_contiguous_avx512<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
    token: archmage::X64V4xToken,
) {
    check_elements("gf16::mul_matrix_avx512_with", row_len);
    if row_len == 0 || nrows == 0 || (!OVERWRITE && terms.len() == 0) {
        return;
    }
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_matrix_avx512_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_matrix_avx512_with: rows cannot hold requested rows"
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
    if span < 64 {
        if OVERWRITE {
            return gfni::mul_into_matrix_gfni_with(
                token.v3_gfni_crypto(),
                rows,
                row_len,
                nrows,
                terms,
            );
        }
        return gfni::mul_add_matrix_gfni_with(token.v3_gfni_crypto(), rows, row_len, nrows, terms);
    }
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let swap = swap_mask();
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        matrix_group::<4, OVERWRITE, M>(token, group, first, span, terms, swap);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        matrix_group::<2, OVERWRITE, M>(token, group, first, span, terms, swap);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked row span")];
        matrix_group::<1, OVERWRITE, M>(token, group, first, span, terms, swap);
    }
}

/// Many sources accumulated into independent mutable row slices, AVX-512.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_avx512::<false, M>(dsts, terms, token);
}

/// Overwrite counterpart of [`mul_add_matrix_rows_avx512_with`].
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_avx512::<true, M>(dsts, terms, token);
}

#[archmage::attune(v4x, import_intrinsics)]
fn mul_matrix_rows_avx512<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    dsts: &mut [&mut [u8]],
    terms: &M,
    token: archmage::X64V4xToken,
) {
    if dsts.is_empty() {
        return;
    }
    let row_len = dsts[0].len();
    check_elements("gf16::mul_matrix_rows_avx512_with", row_len);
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
    if row_len < 64 {
        if OVERWRITE {
            return gfni::mul_into_matrix_rows_gfni_with(token.v3_gfni_crypto(), dsts, terms);
        }
        return gfni::mul_add_matrix_rows_gfni_with(token.v3_gfni_crypto(), dsts, terms);
    }
    let nrows = dsts.len();
    let swap = swap_mask();
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group::<4, OVERWRITE, M>(token, [r0, r1, r2, r3], first, row_len, terms, swap);
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group::<2, OVERWRITE, M>(token, [r0, r1], first, row_len, terms, swap);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group::<1, OVERWRITE, M>(token, [r0], first, row_len, terms, swap);
    }
}

#[archmage::attune(v4x, import_intrinsics)]
fn matrix_group<const N: usize, const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    mut rows: [&mut [u8]; N],
    first: usize,
    span: usize,
    terms: &M,
    swap: __m512i,
) {
    const TERM_BLOCK: usize = 32;
    let full = span / 64 * 64;
    let full2 = span / 128 * 128;
    for block in (0..terms.len()).step_by(TERM_BLOCK) {
        let count = (terms.len() - block).min(TERM_BLOCK);
        let overwrite_block = OVERWRITE && block == 0;
        let mut factors: [[(__m512i, __m512i); N]; TERM_BLOCK] =
            core::array::from_fn(|_| [(_mm512_setzero_si512(), _mm512_setzero_si512()); N]);
        for (term, group) in factors.iter_mut().enumerate().take(count) {
            for (k, pair) in group.iter_mut().enumerate() {
                let (same, cross) = broadcast_words(terms.coefficient(block + term, first + k));
                *pair = (_mm512_set1_epi16(same), _mm512_set1_epi16(cross));
            }
        }
        for offset in (0..full2).step_by(128) {
            let mut acc0: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    let lane: &[u8; 64] = rows[k][offset..offset + 64]
                        .try_into()
                        .expect("complete destination lane");
                    _mm512_loadu_si512(lane)
                })
            };
            let mut acc1: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    let lane: &[u8; 64] = rows[k][offset + 64..offset + 128]
                        .try_into()
                        .expect("complete destination lane");
                    _mm512_loadu_si512(lane)
                })
            };
            for (term, group) in factors.iter().enumerate().take(count) {
                let src = terms.source(block + term);
                let s0: &[u8; 64] = src[offset..offset + 64]
                    .try_into()
                    .expect("complete source lane");
                let s1: &[u8; 64] = src[offset + 64..offset + 128]
                    .try_into()
                    .expect("complete source lane");
                let x0 = _mm512_loadu_si512(s0);
                let x1 = _mm512_loadu_si512(s1);
                let sw0 = _mm512_shuffle_epi8(x0, swap);
                let sw1 = _mm512_shuffle_epi8(x1, swap);
                for k in 0..N {
                    let (same, cross) = group[k];
                    acc0[k] = _mm512_xor_si512(acc0[k], scale(x0, sw0, same, cross));
                    acc1[k] = _mm512_xor_si512(acc1[k], scale(x1, sw1, same, cross));
                }
            }
            for k in 0..N {
                let (s0, s1) = rows[k][offset..offset + 128].split_at_mut(64);
                let l0: &mut [u8; 64] = s0.try_into().expect("complete destination lane");
                let l1: &mut [u8; 64] = s1.try_into().expect("complete destination lane");
                _mm512_storeu_si512(l0, acc0[k]);
                _mm512_storeu_si512(l1, acc1[k]);
            }
        }
        for offset in (full2..full).step_by(64) {
            let mut acc: [__m512i; N] = if overwrite_block {
                [_mm512_setzero_si512(); N]
            } else {
                core::array::from_fn(|k| {
                    let lane: &[u8; 64] = rows[k][offset..offset + 64]
                        .try_into()
                        .expect("complete destination lane");
                    _mm512_loadu_si512(lane)
                })
            };
            for (term, group) in factors.iter().enumerate().take(count) {
                let source: &[u8; 64] = terms.source(block + term)[offset..offset + 64]
                    .try_into()
                    .expect("complete source lane");
                let x = _mm512_loadu_si512(source);
                let swapped = _mm512_shuffle_epi8(x, swap);
                for (value, &(same, cross)) in acc.iter_mut().zip(group) {
                    *value = _mm512_xor_si512(*value, scale(x, swapped, same, cross));
                }
            }
            for (row, value) in rows.iter_mut().zip(acc) {
                let lane: &mut [u8; 64] = (&mut row[offset..offset + 64])
                    .try_into()
                    .expect("complete destination lane");
                _mm512_storeu_si512(lane, value);
            }
        }
        if full < span {
            for (k, row) in rows.iter_mut().enumerate() {
                if overwrite_block {
                    row[full..span].fill(0);
                }
                for term in block..block + count {
                    gfni::mul_add_gfni(
                        token.v3_gfni_crypto(),
                        &mut row[full..span],
                        terms.coefficient(term, first + k),
                        &terms.source(term)[full..span],
                    );
                }
            }
        }
    }
}
