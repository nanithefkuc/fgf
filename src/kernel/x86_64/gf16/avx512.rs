//! AVX-512 GFNI GF(2^16) kernels over 64-byte lanes, under `simd512`.

use super::super::{
    check_butterfly_pair, check_butterfly_rows, check_scattered_offsets, radix2_dir_to_butterfly,
};
use super::gfni;
use super::{broadcast_words, check_elements, check_terms};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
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

#[archmage::rite(v4x, import_intrinsics)]
pub(super) fn swap_mask() -> __m512i {
    _mm512_loadu_si512(&SWAP_ADJACENT_AVX512)
}

#[archmage::rite(v4x)]
pub(super) fn factors(coeff: TowerCoeff) -> (__m512i, __m512i) {
    let (same, cross) = broadcast_words(coeff);
    (_mm512_set1_epi16(same), _mm512_set1_epi16(cross))
}

#[archmage::rite(v4x)]
pub(super) fn scale(x: __m512i, swapped: __m512i, same: __m512i, cross: __m512i) -> __m512i {
    _mm512_xor_si512(
        _mm512_gf2p8mul_epi8(x, same),
        _mm512_gf2p8mul_epi8(swapped, cross),
    )
}

#[inline]
fn peel(dst: &[u8]) -> usize {
    let head = dst.as_ptr().align_offset(64);
    if dst.len() < MUL_ADD_PEEL_MIN || head >= dst.len() || !head.is_multiple_of(2) {
        0
    } else {
        head
    }
}

/// Accumulates a scaled source into the destination over GF(2^16), AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::arcane(import_intrinsics)]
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
    let head = peel(dst);
    let (dst_head, dst) = dst.split_at_mut(head);
    let (src_head, src) = src.split_at(head);
    if head > 0 {
        gfni::mul_add_gfni(token.v3_gfni_crypto(), dst_head, coeff, src_head);
    }
    let (same, cross) = factors(coeff);
    let swap = swap_mask();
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

/// Scales the destination in place over GF(2^16), AVX-512.
///
/// # Panics
/// Panics if the destination contains a partial element.
#[archmage::arcane(import_intrinsics)]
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

/// Overwrites the destination with a scaled source over GF(2^16), AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::arcane(import_intrinsics)]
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

#[archmage::rite(v4x)]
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

/// Overwrites the destination with elementwise GF(2^16) tower products, AVX-512.
///
/// # Panics
/// Panics unless all buffers have the same complete-element length.
#[archmage::arcane(import_intrinsics)]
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

/// Multiplies the destination in place by the elementwise source over GF(2^16), AVX-512.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::arcane(import_intrinsics)]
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

/// Accumulates every `(coefficients, source)` term into destination rows, AVX-512.
///
/// # Panics
/// Panics if row geometry overflows, a row span exceeds `rows`, or a term shape mismatches.
#[archmage::arcane(import_intrinsics)]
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

/// Accumulates a borrowed matrix provider into contiguous destination rows, AVX-512.
///
/// # Panics
/// Panics if `row_len` is partial or row geometry overflows or exceeds `rows`.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("gf16::mul_add_matrix_avx512_with", row_len);
    if row_len == 0 || nrows == 0 || terms.len() == 0 {
        return;
    }
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_add_matrix_avx512_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_add_matrix_avx512_with: rows cannot hold requested rows"
    );
    let mut span = row_len;
    for term in 0..terms.len() {
        span = span.min(terms.source(term).len());
    }
    if span == 0 {
        return;
    }
    if span < 64 {
        return gfni::mul_add_matrix_gfni_with(token.v3_gfni_crypto(), rows, row_len, nrows, terms);
    }
    // SAFETY: contiguous rows are disjoint `row_len` apart within `rows[..used]`.
    unsafe {
        matrix_walk::<M, false>(
            token,
            rows.as_mut_ptr(),
            |r| r * row_len,
            span,
            nrows,
            terms,
        );
    }
}

/// Overwrites contiguous destination rows with a borrowed matrix provider, AVX-512.
///
/// # Panics
/// Panics if `row_len` is partial, row geometry overflows or exceeds `rows`, or source lengths mismatch.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("gf16::mul_into_matrix_avx512_with", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_into_matrix_avx512_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_into_matrix_avx512_with: rows cannot hold requested rows"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || nrows == 0 {
        return;
    }
    if terms.len() == 0 {
        rows[..used].fill(0);
        return;
    }
    if row_len < 64 {
        return gfni::mul_into_matrix_gfni_with(
            token.v3_gfni_crypto(),
            rows,
            row_len,
            nrows,
            terms,
        );
    }
    // SAFETY: contiguous rows are disjoint `row_len` apart within `rows[..used]`.
    unsafe {
        matrix_walk::<M, true>(
            token,
            rows.as_mut_ptr(),
            |r| r * row_len,
            row_len,
            nrows,
            terms,
        );
    }
}

/// Accumulates a borrowed matrix provider into scattered disjoint destination rows, AVX-512.
///
/// # Panics
/// Panics unless offsets are in bounds and pairwise disjoint, `row_len` is even,
/// and every term source has length `row_len`.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_avx512_with<M: Matrix<TowerCoeff> + ?Sized, O: RowOffsets + ?Sized>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_elements("gf16::mul_add_matrix_at_avx512_with", row_len);
    check_scattered_offsets(
        "gf16::mul_add_matrix_at_avx512",
        dst.len(),
        row_len,
        row_starts,
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || row_starts.len() == 0 || terms.len() == 0 {
        return;
    }
    if row_len < 64 {
        return gfni::mul_add_matrix_at_gfni_with(
            token.v3_gfni_crypto(),
            dst,
            row_len,
            row_starts,
            terms,
        );
    }
    // SAFETY: caller asserted every offset fits in `dst` and rows are pairwise disjoint.
    unsafe {
        matrix_walk::<M, false>(
            token,
            dst.as_mut_ptr(),
            |r| row_starts.row_start(r),
            row_len,
            row_starts.len(),
            terms,
        );
    }
}

/// Overwrites scattered disjoint destination rows with a borrowed matrix provider, AVX-512.
///
/// # Panics
/// Panics unless offsets are in bounds and pairwise disjoint, `row_len` is even,
/// and every term source has length `row_len`.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_avx512_with<M: Matrix<TowerCoeff> + ?Sized, O: RowOffsets + ?Sized>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_elements("gf16::mul_into_matrix_at_avx512_with", row_len);
    check_scattered_offsets(
        "gf16::mul_into_matrix_at_avx512",
        dst.len(),
        row_len,
        row_starts,
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || row_starts.len() == 0 {
        return;
    }
    if terms.len() == 0 {
        for r in 0..row_starts.len() {
            let start = row_starts.row_start(r);
            dst[start..start + row_len].fill(0);
        }
        return;
    }
    if row_len < 64 {
        return gfni::mul_into_matrix_at_gfni_with(
            token.v3_gfni_crypto(),
            dst,
            row_len,
            row_starts,
            terms,
        );
    }
    // SAFETY: caller asserted every offset fits in `dst` and rows are pairwise disjoint.
    unsafe {
        matrix_walk::<M, true>(
            token,
            dst.as_mut_ptr(),
            |r| row_starts.row_start(r),
            row_len,
            row_starts.len(),
            terms,
        );
    }
}

/// Accumulates a borrowed matrix provider into independent mutable destination row slices, AVX-512.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte length.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_rows_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_avx512::<false, M>(dsts, terms, token);
}

/// Overwrites independent mutable destination row slices with a borrowed matrix provider, AVX-512.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte length.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_rows_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_avx512::<true, M>(dsts, terms, token);
}

#[allow(unsafe_code)]
#[archmage::rite(v4x, import_intrinsics)]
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
    let mut first = 0;
    while first + 4 <= nrows {
        let ptrs = core::array::from_fn(|k| dsts[first + k].as_mut_ptr());
        // SAFETY: `dsts` holds pairwise-disjoint rows of `row_len` bytes matching every source.
        unsafe { matrix_group::<4, M, OVERWRITE>(token, ptrs, first, row_len, terms, swap) };
        first += 4;
    }
    if first + 2 <= nrows {
        let ptrs = core::array::from_fn(|k| dsts[first + k].as_mut_ptr());
        // SAFETY: `dsts` holds pairwise-disjoint rows of `row_len` bytes matching every source.
        unsafe { matrix_group::<2, M, OVERWRITE>(token, ptrs, first, row_len, terms, swap) };
        first += 2;
    }
    if first < nrows {
        let ptr = dsts[first].as_mut_ptr();
        // SAFETY: single live row of `row_len` bytes matching every source.
        unsafe { matrix_group::<1, M, OVERWRITE>(token, [ptr], first, row_len, terms, swap) };
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v4x, import_intrinsics)]
unsafe fn matrix_walk<M: Matrix<TowerCoeff> + ?Sized, const OVERWRITE: bool>(
    token: archmage::X64V4xToken,
    base: *mut u8,
    row_offsets: impl Fn(usize) -> usize,
    span: usize,
    nrows: usize,
    terms: &M,
) {
    let swap = swap_mask();
    let mut first = 0;
    while first + 4 <= nrows {
        let ptrs = core::array::from_fn(|k| unsafe { base.add(row_offsets(first + k)) });
        // SAFETY: caller asserted disjoint in-bounds rows spanning `span` bytes.
        unsafe { matrix_group::<4, M, OVERWRITE>(token, ptrs, first, span, terms, swap) };
        first += 4;
    }
    if first + 2 <= nrows {
        let ptrs = core::array::from_fn(|k| unsafe { base.add(row_offsets(first + k)) });
        // SAFETY: caller asserted disjoint in-bounds rows spanning `span` bytes.
        unsafe { matrix_group::<2, M, OVERWRITE>(token, ptrs, first, span, terms, swap) };
        first += 2;
    }
    if first < nrows {
        let ptr = unsafe { base.add(row_offsets(first)) };
        // SAFETY: caller asserted disjoint in-bounds row spanning `span` bytes.
        unsafe { matrix_group::<1, M, OVERWRITE>(token, [ptr], first, span, terms, swap) };
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v4x, import_intrinsics)]
unsafe fn matrix_group<const N: usize, M: Matrix<TowerCoeff> + ?Sized, const OVERWRITE: bool>(
    token: archmage::X64V4xToken,
    rows: [*mut u8; N],
    first: usize,
    span: usize,
    terms: &M,
    swap: __m512i,
) {
    const TERM_BLOCK: usize = 32;
    let full = span / 64 * 64;
    let full2 = span / 128 * 128;
    for block in (0..terms.len()).step_by(TERM_BLOCK) {
        let first_overwrite = OVERWRITE && block == 0;
        let count = (terms.len() - block).min(TERM_BLOCK);
        let mut factors: [[(__m512i, __m512i); N]; TERM_BLOCK] =
            core::array::from_fn(|_| [(_mm512_setzero_si512(), _mm512_setzero_si512()); N]);
        for (term, group) in factors.iter_mut().enumerate().take(count) {
            for (k, pair) in group.iter_mut().enumerate() {
                let (same, cross) = broadcast_words(terms.coefficient(block + term, first + k));
                *pair = (_mm512_set1_epi16(same), _mm512_set1_epi16(cross));
            }
        }
        // Two-lane (128-byte) main loop reusing hoisted factor vectors across both 64-byte lanes.
        for offset in (0..full2).step_by(128) {
            // SAFETY: `offset + 128 <= full2 <= span` across pairwise-disjoint rows.
            unsafe {
                let mut acc0 = [_mm512_setzero_si512(); N];
                let mut acc1 = [_mm512_setzero_si512(); N];
                if !first_overwrite {
                    for k in 0..N {
                        acc0[k] =
                            core::arch::x86_64::_mm512_loadu_si512(rows[k].add(offset).cast());
                        acc1[k] =
                            core::arch::x86_64::_mm512_loadu_si512(rows[k].add(offset + 64).cast());
                    }
                }
                for (term, group) in factors.iter().enumerate().take(count) {
                    let source = terms.source(block + term).as_ptr().add(offset);
                    let x0 = core::arch::x86_64::_mm512_loadu_si512(source.cast());
                    let x1 = core::arch::x86_64::_mm512_loadu_si512(source.add(64).cast());
                    let sw0 = _mm512_shuffle_epi8(x0, swap);
                    let sw1 = _mm512_shuffle_epi8(x1, swap);
                    for k in 0..N {
                        let (same, cross) = group[k];
                        acc0[k] = _mm512_xor_si512(acc0[k], scale(x0, sw0, same, cross));
                        acc1[k] = _mm512_xor_si512(acc1[k], scale(x1, sw1, same, cross));
                    }
                }
                for k in 0..N {
                    core::arch::x86_64::_mm512_storeu_si512(rows[k].add(offset).cast(), acc0[k]);
                    core::arch::x86_64::_mm512_storeu_si512(
                        rows[k].add(offset + 64).cast(),
                        acc1[k],
                    );
                }
            }
        }
        for offset in (full2..full).step_by(64) {
            // SAFETY: `offset + 64 <= full <= span` across pairwise-disjoint rows.
            unsafe {
                let mut acc = [_mm512_setzero_si512(); N];
                if !first_overwrite {
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a = core::arch::x86_64::_mm512_loadu_si512(rows[k].add(offset).cast());
                    }
                }
                for (term, group) in factors.iter().enumerate().take(count) {
                    let source = terms.source(block + term).as_ptr().add(offset);
                    let x = core::arch::x86_64::_mm512_loadu_si512(source.cast());
                    let swapped = _mm512_shuffle_epi8(x, swap);
                    for (value, &(same, cross)) in acc.iter_mut().zip(group) {
                        *value = _mm512_xor_si512(*value, scale(x, swapped, same, cross));
                    }
                }
                for (k, &value) in acc.iter().enumerate() {
                    core::arch::x86_64::_mm512_storeu_si512(rows[k].add(offset).cast(), value);
                }
            }
        }
        if full < span {
            for (k, &row) in rows.iter().enumerate() {
                // SAFETY: `full..span` stays inside disjoint row `k`.
                let tail = unsafe { core::slice::from_raw_parts_mut(row.add(full), span - full) };
                if first_overwrite {
                    gfni::mul_into_gfni(
                        token.v3_gfni_crypto(),
                        tail,
                        terms.coefficient(block, first + k),
                        &terms.source(block)[full..span],
                    );
                    for term in block + 1..block + count {
                        gfni::mul_add_gfni(
                            token.v3_gfni_crypto(),
                            tail,
                            terms.coefficient(term, first + k),
                            &terms.source(term)[full..span],
                        );
                    }
                } else {
                    for term in block..block + count {
                        gfni::mul_add_gfni(
                            token.v3_gfni_crypto(),
                            tail,
                            terms.coefficient(term, first + k),
                            &terms.source(term)[full..span],
                        );
                    }
                }
            }
        }
    }
}

#[archmage::rite(v4x, import_intrinsics)]
fn butterfly_slice_avx512(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, coeff: TowerCoeff) {
    if coeff.coeff == 0 {
        match dir {
            ButterflyDir::Dit => high.copy_from_slice(low),
            ButterflyDir::Dif => {
                let zero = _mm512_setzero_si512();
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<64>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<64>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm512_loadu_si512(&*dl);
                    let b = _mm512_loadu_si512(&*dh);
                    _mm512_storeu_si512(dl, _mm512_xor_si512(a, b));
                    _mm512_storeu_si512(dh, zero);
                }
                gfni::butterfly_slice_gfni(lo_rest, hi_rest, dir, coeff);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<64>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<64>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm512_loadu_si512(&*dl);
                    let b = _mm512_loadu_si512(&*dh);
                    _mm512_storeu_si512(dh, _mm512_xor_si512(a, b));
                }
                gfni::butterfly_slice_gfni(lo_rest, hi_rest, dir, coeff);
            }
        }
        return;
    }

    let (same, cross) = factors(coeff);
    let swap = swap_mask();
    let (lo_lanes, lo_rest) = low.as_chunks_mut::<64>();
    let (hi_lanes, hi_rest) = high.as_chunks_mut::<64>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let out = _mm512_xor_si512(a, scale(b, _mm512_shuffle_epi8(b, swap), same, cross));
                _mm512_storeu_si512(dl, out);
                _mm512_storeu_si512(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let diff = _mm512_xor_si512(a, b);
                _mm512_storeu_si512(dl, diff);
                _mm512_storeu_si512(
                    dh,
                    scale(diff, _mm512_shuffle_epi8(diff, swap), same, cross),
                );
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let out_lo =
                    _mm512_xor_si512(a, scale(b, _mm512_shuffle_epi8(b, swap), same, cross));
                _mm512_storeu_si512(dl, out_lo);
                _mm512_storeu_si512(dh, _mm512_xor_si512(out_lo, b));
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm512_loadu_si512(&*dl);
                let b = _mm512_loadu_si512(&*dh);
                let out_hi = _mm512_xor_si512(a, b);
                _mm512_storeu_si512(
                    dl,
                    _mm512_xor_si512(
                        a,
                        scale(out_hi, _mm512_shuffle_epi8(out_hi, swap), same, cross),
                    ),
                );
                _mm512_storeu_si512(dh, out_hi);
            }
        }
    }
    if !lo_rest.is_empty() {
        gfni::butterfly_slice_gfni(lo_rest, hi_rest, dir, coeff);
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^16), AVX-512.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: TowerCoeff,
) {
    check_butterfly_pair("gf16::butterfly_assign_avx512", low.len(), high.len(), 2);
    butterfly_slice_avx512(low, high, dir, coeff);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^16), AVX-512.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 2, `low.len() != high.len()`,
/// or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> TowerCoeff,
) {
    check_butterfly_rows(
        "gf16::butterfly_rows_assign_avx512",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        2,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_slice_avx512(lo_row, hi_row, bdir, twiddle(j));
    }
}
