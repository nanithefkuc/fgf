//! Every source into every destination row.
//!
//! A destination tile is loaded into accumulators once (or seeded from zero in
//! overwrite mode), every term of a block is folded in across two 32-byte lanes
//! at a time so each `vpbroadcastd` coefficient load serves 64 bytes, and the
//! tile is stored once. Destination traffic is one read/write (or write-only on
//! the first overwrite block) per tile per block of [`TERM_BLOCK`] terms.

use super::super::{broadcast_words, check_elements, swap_mask_avx2};
use crate::kernel::Matrix;
use crate::kernel::proven_checks::check_terms;
use crate::kernel::tables::TowerCoeff;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::scale_gfni;
use super::single::mul_add_gfni;

/// How many terms the GF(2^16) GFNI matrix kernels fold into a destination
/// tile at once. 32 covers typical `(40, 32)` erasure-coding geometries in a
/// single pass over the destination.
const TERM_BLOCK: usize = 32;

#[inline(always)]
const fn pack_word_d(w: i16) -> i32 {
    let u = w.cast_unsigned() as u32;
    (u | (u << 16)).cast_signed()
}

/// Apply every `(coeffs, src)` term to all `nrows` rows, with `GF2P8MULB`.
///
/// # Panics
/// Panics unless `rows` holds at least `nrows` rows of `row_len` bytes,
/// every term supplies `nrows` coefficients, and every source is `row_len`
/// bytes.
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

/// Many sources into many rows, GFNI backend, over a generic matrix source.
///
/// # Panics
/// Panics when row geometry overflows or the destination cannot hold the
/// requested rows.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_gfni::<false, M>(rows, row_len, nrows, terms, token);
}

/// Overwrite counterpart of [`mul_add_matrix_gfni_with`]: seeds accumulators
/// from zero on the first term block instead of reading pre-zeroed destination
/// memory.
///
/// # Panics
/// Panics when row geometry overflows or the destination cannot hold the
/// requested rows.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_gfni::<true, M>(rows, row_len, nrows, terms, token);
}

#[allow(unsafe_code)]
#[archmage::attune(v3_gfni_crypto)]
fn mul_matrix_contiguous_gfni<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
    token: archmage::X64V3GfniCryptoToken,
) {
    check_elements("gf16::mul_matrix_gfni_with", row_len);
    if row_len == 0 || nrows == 0 || (!OVERWRITE && terms.len() == 0) {
        return;
    }
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_matrix_gfni_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_matrix_gfni_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    if terms.len() == 0 {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let nrows = nrows.min(rows.len() / row_len);
    let mut span = row_len;
    for term in 0..terms.len() {
        span = span.min(terms.source(term).len());
    }
    if nrows == 0 || span == 0 {
        return;
    }
    let base = rows.as_mut_ptr();
    let swap = swap_mask_avx2();
    let mut j = 0;
    while j + 4 <= nrows {
        // SAFETY:
        // CPU FEATURES
        // SINCE: this entrypoint holds an `X64V3GfniCryptoToken` guaranteeing
        //        AVX2 and GFNI.
        // THUS: the callee's CPU-feature precondition holds.
        //
        // MEMORY VALIDITY
        // SINCE: `rows.len() >= nrows * row_len` was asserted above, so the
        //        four rows at `base + (j + k) * row_len` lie inside `rows`,
        //        and `span <= row_len` and `span <= every source length`.
        // THUS: every row and source access in the callee stays in-bounds.
        //
        // ALIASING
        // SINCE: distinct rows sit `row_len` bytes apart with `span <= row_len`.
        // THUS: the four row windows are pairwise disjoint.
        unsafe {
            let ptrs = [
                base.add(j * row_len),
                base.add((j + 1) * row_len),
                base.add((j + 2) * row_len),
                base.add((j + 3) * row_len),
            ];
            matrix_group::<4, OVERWRITE, M>(token, ptrs, span, j, terms, swap);
        }
        j += 4;
    }
    if j + 2 <= nrows {
        // SAFETY:
        // CPU FEATURES / MEMORY VALIDITY / ALIASING
        // SINCE: identical invariants to the four-row group above for rows `j`
        //        and `j + 1`.
        // THUS: all accesses are in-bounds and pairwise disjoint.
        unsafe {
            let ptrs = [base.add(j * row_len), base.add((j + 1) * row_len)];
            matrix_group::<2, OVERWRITE, M>(token, ptrs, span, j, terms, swap);
        }
        j += 2;
    }
    if j < nrows {
        // SAFETY:
        // CPU FEATURES / MEMORY VALIDITY / ALIASING
        // SINCE: identical invariants to the four-row group above for row `j`.
        // THUS: all accesses are in-bounds with no peer row to alias.
        unsafe {
            matrix_group::<1, OVERWRITE, M>(token, [base.add(j * row_len)], span, j, terms, swap);
        }
    }
}

/// Many sources accumulated into independent mutable row slices, GFNI backend.
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_gfni::<false, M>(dsts, terms, token);
}

/// Overwrite counterpart of [`mul_add_matrix_rows_gfni_with`].
///
/// # Panics
/// Panics unless every destination and source slice shares the same even byte
/// length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_gfni_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_gfni::<true, M>(dsts, terms, token);
}

#[allow(unsafe_code)]
#[archmage::attune(v3_gfni_crypto)]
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
        // SAFETY:
        // CPU FEATURES
        // SINCE: `token` is `X64V3GfniCryptoToken`, guaranteeing AVX2 and GFNI.
        // THUS: the callee's CPU-feature precondition holds.
        //
        // MEMORY VALIDITY
        // SINCE: every `dsts[j + k]` and every `terms.source(t)` was asserted
        //        to have length `row_len`.
        // THUS: every access in `0..row_len` stays in-bounds.
        //
        // ALIASING
        // SINCE: `dsts` is `&mut [&mut [u8]]`, so Rust's borrow checker
        //        guarantees all destination slices are pairwise disjoint.
        // THUS: no two row writes conflict.
        unsafe {
            let ptrs = [
                dsts[j].as_mut_ptr(),
                dsts[j + 1].as_mut_ptr(),
                dsts[j + 2].as_mut_ptr(),
                dsts[j + 3].as_mut_ptr(),
            ];
            matrix_group::<4, OVERWRITE, M>(token, ptrs, row_len, j, terms, swap);
        }
        j += 4;
    }
    if j + 2 <= nrows {
        // SAFETY:
        // CPU FEATURES / MEMORY VALIDITY / ALIASING
        // SINCE: identical invariants to the four-row group above for rows `j`
        //        and `j + 1`.
        // THUS: all accesses are in-bounds and pairwise disjoint.
        unsafe {
            let ptrs = [dsts[j].as_mut_ptr(), dsts[j + 1].as_mut_ptr()];
            matrix_group::<2, OVERWRITE, M>(token, ptrs, row_len, j, terms, swap);
        }
        j += 2;
    }
    if j < nrows {
        // SAFETY:
        // CPU FEATURES / MEMORY VALIDITY / ALIASING
        // SINCE: identical invariants to the four-row group above for row `j`.
        // THUS: all accesses are in-bounds with no peer row to alias.
        unsafe {
            matrix_group::<1, OVERWRITE, M>(token, [dsts[j].as_mut_ptr()], row_len, j, terms, swap);
        }
    }
}

/// Fold every term into `N` pairwise-disjoint destination rows.
///
/// # Safety
/// The executing CPU must provide AVX2 and GFNI, each `rows[k]` must be
/// readable and writable for `span` bytes and pairwise disjoint from all other
/// `rows[m]`, every term must supply more than `first + N - 1` coefficients,
/// and `span` must not exceed any term's source length.
#[allow(unsafe_code)]
#[archmage::attune(v3_gfni_crypto)]
unsafe fn matrix_group<const N: usize, const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V3GfniCryptoToken,
    rows: [*mut u8; N],
    span: usize,
    first: usize,
    terms: &M,
    swap: __m256i,
) {
    for block_start in (0..terms.len()).step_by(TERM_BLOCK) {
        let block_len = (terms.len() - block_start).min(TERM_BLOCK);
        let overwrite_block = OVERWRITE && block_start == 0;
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
        // Two-lane (64-byte) main loop: each `vpbroadcastd` factor pair is
        // reused across both 32-byte lanes.
        while offset + 64 <= span {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `offset + 64 <= span`, the function contract bounds every
            //        row and every source by `span` bytes.
            // THUS: both 32-byte loads/stores per row and source stay in-bounds.
            //
            // ALIASING
            // SINCE: the function contract guarantees all `N` rows are pairwise
            //        disjoint.
            // THUS: no row store conflicts with any other live access.
            unsafe {
                let mut acc0 = [_mm256_setzero_si256(); N];
                let mut acc1 = [_mm256_setzero_si256(); N];
                if !overwrite_block {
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
            // SAFETY:
            // MEMORY VALIDITY / ALIASING
            // SINCE: `offset + 32 <= span` and all `N` rows are pairwise
            //        disjoint per the function contract.
            // THUS: each 32-byte load/store stays in-bounds and non-aliasing.
            unsafe {
                let mut acc = [_mm256_setzero_si256(); N];
                if !overwrite_block {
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
                // SAFETY:
                // MEMORY VALIDITY
                // SINCE: `offset..span` is the untouched remainder of row `k`,
                //        starting on an element boundary.
                // THUS: `tail` lies inside row `k` and each source slice lies
                //       inside its source.
                let tail =
                    unsafe { core::slice::from_raw_parts_mut(row.add(offset), span - offset) };
                if overwrite_block {
                    tail.fill(0);
                }
                for term in block_start..block_start + block_len {
                    let coeff = terms.coefficient(term, first + k);
                    mul_add_gfni(token, tail, coeff, &terms.source(term)[offset..span]);
                }
            }
        }
    }
}
