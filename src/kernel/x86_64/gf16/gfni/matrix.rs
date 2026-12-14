//! Many sources into many GF(2^16) destination rows using `GF2P8MULB`.

use super::super::super::check_scattered_offsets;
use super::super::{broadcast_words, check_elements, check_terms, swap_mask_avx2};
use super::scale_gfni;
use super::single::{mul_add_gfni, mul_into_gfni};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::TowerCoeff;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const TERM_BLOCK: usize = 32;

#[inline(always)]
const fn pack_word_d(w: i16) -> i32 {
    let u = w.cast_unsigned() as u32;
    (u | (u << 16)).cast_signed()
}

/// Apply every `(coeffs, src)` term to all `nrows` contiguous rows, with `GF2P8MULB`.
///
/// # Panics
/// Panics unless `rows` holds at least `nrows` rows of `row_len` bytes,
/// `row_len` is even, every term supplies `nrows` coefficients, and every source is `row_len` bytes.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_gfni<E>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[E], &[u8])],
) where
    for<'a> [(&'a [E], &'a [u8])]: Matrix<TowerCoeff>,
{
    check_elements("gf16::mul_add_matrix_gfni", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_add_matrix_gfni: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_add_matrix_gfni: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    check_terms("gf16::mul_add_matrix_gfni", row_len, nrows, terms);
    if row_len == 0 || nrows == 0 || terms.is_empty() {
        return;
    }
    mul_add_matrix_gfni_with(token, rows, row_len, nrows, terms);
}

/// Many sources accumulated into many contiguous rows, GFNI backend.
///
/// # Panics
/// Panics when row geometry overflows, `row_len` is partial, or the destination cannot hold the rows.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("gf16::mul_add_matrix_gfni_with", row_len);
    if row_len == 0 || nrows == 0 || terms.len() == 0 {
        return;
    }
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_add_matrix_gfni_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_add_matrix_gfni_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    let mut span = row_len;
    for term in 0..terms.len() {
        span = span.min(terms.source(term).len());
    }
    if span == 0 {
        return;
    }
    // SAFETY: contiguous rows are disjoint `row_len` apart and bounded by `used <= rows.len()`.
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

/// Many sources overwriting many contiguous rows, GFNI backend.
///
/// # Panics
/// Panics when row geometry overflows, `row_len` is partial, or the destination cannot hold the rows.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("gf16::mul_into_matrix_gfni_with", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_into_matrix_gfni_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_into_matrix_gfni_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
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
    // SAFETY: contiguous rows are disjoint `row_len` apart within `rows`.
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

/// Many sources accumulated into scattered disjoint destination rows, GFNI backend.
///
/// # Panics
/// Panics unless offsets are in bounds and pairwise disjoint, `row_len` is even,
/// and every term source has length `row_len`.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_gfni_with<M: Matrix<TowerCoeff> + ?Sized, O: RowOffsets + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_elements("gf16::mul_add_matrix_at_gfni_with", row_len);
    check_scattered_offsets(
        "gf16::mul_add_matrix_at_gfni",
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

/// Many sources overwriting scattered disjoint destination rows, GFNI backend.
///
/// # Panics
/// Panics unless offsets are in bounds and pairwise disjoint, `row_len` is even,
/// and every term source has length `row_len`.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_gfni_with<M: Matrix<TowerCoeff> + ?Sized, O: RowOffsets + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_elements("gf16::mul_into_matrix_at_gfni_with", row_len);
    check_scattered_offsets(
        "gf16::mul_into_matrix_at_gfni",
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

/// Many sources accumulated into independent mutable row slices, GFNI backend.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte length.
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_rows_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_gfni::<false, M>(dsts, terms, token);
}

/// Many sources overwriting independent mutable row slices, GFNI backend.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte length.
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_rows_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_gfni::<true, M>(dsts, terms, token);
}

#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto)]
fn mul_matrix_rows_gfni<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    dsts: &mut [&mut [u8]],
    terms: &M,
    token: archmage::X64V3GfniCryptoToken,
) {
    if dsts.is_empty() {
        return;
    }
    let row_len = dsts[0].len();
    check_elements("gf16::mul_matrix_rows_gfni_with", row_len);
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
    let swap = swap_mask_avx2();
    let mut j = 0;
    while j + 4 <= nrows {
        let ptrs = core::array::from_fn(|k| dsts[j + k].as_mut_ptr());
        // SAFETY: `dsts` holds pairwise-disjoint slices of `row_len` bytes matching every source.
        unsafe { matrix_group::<4, M, OVERWRITE>(token, ptrs, row_len, j, terms, swap) };
        j += 4;
    }
    if j + 2 <= nrows {
        let ptrs = core::array::from_fn(|k| dsts[j + k].as_mut_ptr());
        // SAFETY: `dsts` holds pairwise-disjoint slices of `row_len` bytes matching every source.
        unsafe { matrix_group::<2, M, OVERWRITE>(token, ptrs, row_len, j, terms, swap) };
        j += 2;
    }
    if j < nrows {
        let ptr = dsts[j].as_mut_ptr();
        // SAFETY: single live row of `row_len` bytes matching every source.
        unsafe { matrix_group::<1, M, OVERWRITE>(token, [ptr], row_len, j, terms, swap) };
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
unsafe fn matrix_walk<M: Matrix<TowerCoeff> + ?Sized, const OVERWRITE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    base: *mut u8,
    row_offsets: impl Fn(usize) -> usize,
    span: usize,
    nrows: usize,
    terms: &M,
) {
    let swap = swap_mask_avx2();
    let mut j = 0;
    while j + 4 <= nrows {
        let ptrs = core::array::from_fn(|k| unsafe { base.add(row_offsets(j + k)) });
        // SAFETY: caller asserted disjoint in-bounds rows spanning `span` bytes.
        unsafe { matrix_group::<4, M, OVERWRITE>(token, ptrs, span, j, terms, swap) };
        j += 4;
    }
    if j + 2 <= nrows {
        let ptrs = core::array::from_fn(|k| unsafe { base.add(row_offsets(j + k)) });
        // SAFETY: caller asserted disjoint in-bounds rows spanning `span` bytes.
        unsafe { matrix_group::<2, M, OVERWRITE>(token, ptrs, span, j, terms, swap) };
        j += 2;
    }
    if j < nrows {
        let ptr = unsafe { base.add(row_offsets(j)) };
        // SAFETY: caller asserted disjoint in-bounds row spanning `span` bytes.
        unsafe { matrix_group::<1, M, OVERWRITE>(token, [ptr], span, j, terms, swap) };
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto)]
unsafe fn matrix_group<const N: usize, M: Matrix<TowerCoeff> + ?Sized, const OVERWRITE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    rows: [*mut u8; N],
    span: usize,
    first: usize,
    terms: &M,
    swap: __m256i,
) {
    for block_start in (0..terms.len()).step_by(TERM_BLOCK) {
        let first_overwrite = OVERWRITE && block_start == 0;
        let block_len = (terms.len() - block_start).min(TERM_BLOCK);
        // Pre-pack each 16-bit broadcast word into a 32-bit dword so the inner
        // loop emits load-only `vpbroadcastd` instead of port-5 `vpbroadcastw`.
        let mut words = [[(0i32, 0i32); N]; TERM_BLOCK];
        for (t, row_words) in words.iter_mut().take(block_len).enumerate() {
            for (k, slot) in row_words.iter_mut().enumerate() {
                let (same, cross) = broadcast_words(terms.coefficient(block_start + t, first + k));
                *slot = (pack_word_d(same), pack_word_d(cross));
            }
        }
        let mut offset = 0;
        // Two-lane (64-byte) main loop: each `vpbroadcastd` factor pair serves both 32-byte lanes.
        while offset + 64 <= span {
            // SAFETY: `offset + 64 <= span` across pairwise-disjoint rows and valid term sources.
            unsafe {
                let mut acc0 = [_mm256_setzero_si256(); N];
                let mut acc1 = [_mm256_setzero_si256(); N];
                if !first_overwrite {
                    for k in 0..N {
                        acc0[k] = _mm256_loadu_si256(rows[k].add(offset).cast());
                        acc1[k] = _mm256_loadu_si256(rows[k].add(offset + 32).cast());
                    }
                }
                for (t, row_words) in words.iter().take(block_len).enumerate() {
                    let src_ptr = terms.source(block_start + t).as_ptr();
                    let x0 = _mm256_loadu_si256(src_ptr.add(offset).cast());
                    let x1 = _mm256_loadu_si256(src_ptr.add(offset + 32).cast());
                    let sw0 = _mm256_shuffle_epi8(x0, swap);
                    let sw1 = _mm256_shuffle_epi8(x1, swap);
                    for k in 0..N {
                        let (same_d, cross_d) = row_words[k];
                        let same = _mm256_set1_epi32(same_d);
                        let cross = _mm256_set1_epi32(cross_d);
                        acc0[k] = _mm256_xor_si256(acc0[k], scale_gfni(x0, sw0, same, cross));
                        acc1[k] = _mm256_xor_si256(acc1[k], scale_gfni(x1, sw1, same, cross));
                    }
                }
                for k in 0..N {
                    _mm256_storeu_si256(rows[k].add(offset).cast(), acc0[k]);
                    _mm256_storeu_si256(rows[k].add(offset + 32).cast(), acc1[k]);
                }
            }
            offset += 64;
        }
        while offset + 32 <= span {
            // SAFETY: `offset + 32 <= span` across pairwise-disjoint rows and valid term sources.
            unsafe {
                let mut acc = [_mm256_setzero_si256(); N];
                if !first_overwrite {
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a = _mm256_loadu_si256(rows[k].add(offset).cast());
                    }
                }
                for (t, row_words) in words.iter().take(block_len).enumerate() {
                    let src = terms.source(block_start + t);
                    let x = _mm256_loadu_si256(src.as_ptr().add(offset).cast());
                    let swapped = _mm256_shuffle_epi8(x, swap);
                    for (k, a) in acc.iter_mut().enumerate() {
                        let (same_d, cross_d) = row_words[k];
                        let scaled = scale_gfni(
                            x,
                            swapped,
                            _mm256_set1_epi32(same_d),
                            _mm256_set1_epi32(cross_d),
                        );
                        *a = _mm256_xor_si256(*a, scaled);
                    }
                }
                for (k, &a) in acc.iter().enumerate() {
                    _mm256_storeu_si256(rows[k].add(offset).cast(), a);
                }
            }
            offset += 32;
        }

        if offset < span {
            for (k, &row) in rows.iter().enumerate() {
                // SAFETY: `offset..span` stays inside disjoint row `k`.
                let tail =
                    unsafe { core::slice::from_raw_parts_mut(row.add(offset), span - offset) };
                if first_overwrite {
                    let coeff = terms.coefficient(block_start, first + k);
                    mul_into_gfni(token, tail, coeff, &terms.source(block_start)[offset..span]);
                    for term in block_start + 1..block_start + block_len {
                        let coeff = terms.coefficient(term, first + k);
                        mul_add_gfni(token, tail, coeff, &terms.source(term)[offset..span]);
                    }
                } else {
                    for term in block_start..block_start + block_len {
                        let coeff = terms.coefficient(term, first + k);
                        mul_add_gfni(token, tail, coeff, &terms.source(term)[offset..span]);
                    }
                }
            }
        }
    }
}
