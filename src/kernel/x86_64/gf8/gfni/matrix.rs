//! Many sources into many rows over GFNI 32-byte lanes.

use super::super::super::check_scattered_offsets;
use super::super::rows::{MAX_GROUP_ROWS, group_rows, matrix_group};
use super::super::{ColumnWindow, Prepared, RESOLVE_CHUNK, column_blocked, column_blocks};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};

/// For each `(coeffs, src)` term and each row `j < nrows`, `rows[j] ^= coeffs[j] * src`.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes and every term supplies a `row_len`-byte source.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_gfni_with<const NATIVE: bool, M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_add_matrix_gfni: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if terms.len() == 0 {
        return;
    }
    mul_add_matrix_impl::<NATIVE, M, false>(rows, row_len, nrows, terms);
}

/// [`mul_add_matrix_gfni_with`] with overwrite semantics: `rows[j] = sum_t coeffs[t][j] * src[t]`.
///
/// # Panics
/// As [`mul_add_matrix_gfni_with`].
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_gfni_with<const NATIVE: bool, M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_into_matrix_gfni: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if nrows == 0 || row_len == 0 {
        return;
    }
    if terms.len() == 0 {
        rows[..nrows * row_len].fill(0);
        return;
    }
    mul_add_matrix_impl::<NATIVE, M, true>(rows, row_len, nrows, terms);
}

#[archmage::rite(v3_gfni_crypto)]
fn mul_add_matrix_impl<const NATIVE: bool, M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    if !gfni_column_blocked(nrows, row_len, terms.len()) {
        matrix_block::<NATIVE, M, OVERWRITE>(rows, row_len, 0, row_len, nrows, terms);
        return;
    }
    for (start, len) in column_blocks(row_len, 0) {
        let window = ColumnWindow::new(terms, start, len);
        matrix_block::<NATIVE, _, OVERWRITE>(rows, row_len, start, len, nrows, &window);
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto)]
fn matrix_block<const NATIVE: bool, M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    rows: &mut [u8],
    pitch: usize,
    block_start: usize,
    block_len: usize,
    nrows: usize,
    terms: &M,
) {
    debug_assert!(block_start + block_len <= pitch);
    let base = rows.as_mut_ptr();
    let mut g = 0;
    while g < nrows {
        let width = group_rows(nrows, g, terms.len());
        let mut ptrs = [core::ptr::null_mut::<u8>(); MAX_GROUP_ROWS];
        for (j, slot) in ptrs[..width].iter_mut().enumerate() {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `g + j < nrows`, `block_start + block_len <= pitch`, and `nrows * pitch <= rows.len()`.
            // THUS: each staged pointer addresses an in-bounds block of its row.
            //
            // ALIASING
            // SINCE: distinct rows sit `pitch` apart and each block stays within its row.
            // THUS: the staged row windows are pairwise disjoint.
            *slot = unsafe { base.add((g + j) * pitch + block_start) };
        }
        matrix_group::<NATIVE, M, OVERWRITE>(&ptrs[..width], block_len, g, terms);
        g += width;
    }
}

/// [`mul_add_matrix_gfni_with`] with destination rows at explicit offsets.
///
/// # Panics
/// Panics unless every row window fits in `dst`, the rows are pairwise disjoint,
/// and every term supplies a `row_len`-byte source.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_gfni_with<
    const NATIVE: bool,
    M: Matrix<Prepared> + ?Sized,
    O: RowOffsets + ?Sized,
>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_scattered_offsets("mul_add_matrix_at_gfni", dst.len(), row_len, row_starts);
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if terms.len() == 0 || row_starts.len() == 0 {
        return;
    }
    mul_add_matrix_at_impl::<NATIVE, M, O, false>(dst, row_len, row_starts, terms);
}

/// [`mul_add_matrix_at_gfni_with`] with overwrite semantics.
///
/// # Panics
/// As [`mul_add_matrix_at_gfni_with`], except an empty term list still writes the zeroed sum.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_gfni_with<
    const NATIVE: bool,
    M: Matrix<Prepared> + ?Sized,
    O: RowOffsets + ?Sized,
>(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_scattered_offsets("mul_into_matrix_at_gfni", dst.len(), row_len, row_starts);
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_starts.len() == 0 || row_len == 0 {
        return;
    }
    if terms.len() == 0 {
        for j in 0..row_starts.len() {
            let start = row_starts.row_start(j);
            dst[start..start + row_len].fill(0);
        }
        return;
    }
    mul_add_matrix_at_impl::<NATIVE, M, O, true>(dst, row_len, row_starts, terms);
}

#[archmage::rite(v3_gfni_crypto)]
fn mul_add_matrix_at_impl<
    const NATIVE: bool,
    M: Matrix<Prepared> + ?Sized,
    O: RowOffsets + ?Sized,
    const OVERWRITE: bool,
>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    if !gfni_column_blocked(row_starts.len(), row_len, terms.len()) {
        matrix_at_block::<NATIVE, M, O, OVERWRITE>(dst, row_len, 0, row_len, row_starts, terms);
        return;
    }
    for (start, len) in column_blocks(row_len, 0) {
        let window = ColumnWindow::new(terms, start, len);
        matrix_at_block::<NATIVE, _, O, OVERWRITE>(dst, row_len, start, len, row_starts, &window);
    }
}

fn gfni_column_blocked(nrows: usize, row_len: usize, nterms: usize) -> bool {
    nterms > RESOLVE_CHUNK && column_blocked(nrows, row_len)
}

#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto)]
fn matrix_at_block<
    const NATIVE: bool,
    M: Matrix<Prepared> + ?Sized,
    O: RowOffsets + ?Sized,
    const OVERWRITE: bool,
>(
    dst: &mut [u8],
    row_len: usize,
    block_start: usize,
    block_len: usize,
    row_starts: &O,
    terms: &M,
) {
    debug_assert!(block_start + block_len <= row_len);
    let base = dst.as_mut_ptr();
    let nrows = row_starts.len();
    let mut g = 0;
    while g < nrows {
        let width = group_rows(nrows, g, terms.len());
        let mut ptrs = [core::ptr::null_mut::<u8>(); MAX_GROUP_ROWS];
        for (j, slot) in ptrs[..width].iter_mut().enumerate() {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `row_starts.row_start(g + j) + row_len <= dst.len()` and `block_start + block_len <= row_len`.
            // THUS: each staged pointer addresses an in-bounds block of its row.
            //
            // ALIASING
            // SINCE: the entry asserted pairwise-disjoint row windows.
            // THUS: no row's store conflicts with another row's window.
            *slot = unsafe { base.add(row_starts.row_start(g + j) + block_start) };
        }
        matrix_group::<NATIVE, M, OVERWRITE>(&ptrs[..width], block_len, g, terms);
        g += width;
    }
}

/// [`mul_add_matrix_gfni_with`] into independent mutable row slices.
///
/// The borrow checker guarantees pairwise disjointness of `dsts`, so no
/// runtime overlap check or staging copy is needed.
///
/// # Panics
/// Panics unless every destination and source slice has equal length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_rows_gfni_with<const NATIVE: bool, M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    if dsts.is_empty() || terms.len() == 0 {
        return;
    }
    let row_len = dsts[0].len();
    for dst in dsts.iter() {
        assert_eq!(dst.len(), row_len);
    }
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 {
        return;
    }
    mul_matrix_rows_impl::<NATIVE, M, false>(dsts, row_len, terms);
}

/// Overwrite counterpart of [`mul_add_matrix_rows_gfni_with`].
///
/// # Panics
/// Panics unless every destination and source slice has equal length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_rows_gfni_with<const NATIVE: bool, M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V3GfniCryptoToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    if dsts.is_empty() {
        return;
    }
    let row_len = dsts[0].len();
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
        for dst in dsts.iter_mut() {
            dst.fill(0);
        }
        return;
    }
    mul_matrix_rows_impl::<NATIVE, M, true>(dsts, row_len, terms);
}

#[archmage::rite(v3_gfni_crypto)]
fn mul_matrix_rows_impl<const NATIVE: bool, M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    dsts: &mut [&mut [u8]],
    row_len: usize,
    terms: &M,
) {
    if !gfni_column_blocked(dsts.len(), row_len, terms.len()) {
        matrix_rows_block::<NATIVE, M, OVERWRITE>(dsts, row_len, 0, row_len, terms);
        return;
    }
    for (start, len) in column_blocks(row_len, 0) {
        let window = ColumnWindow::new(terms, start, len);
        matrix_rows_block::<NATIVE, _, OVERWRITE>(dsts, row_len, start, len, &window);
    }
}

/// Independent-slice row-group walk over one column block.
///
/// Residue: stages raw `*mut u8` pointers for each group's slices into the
/// shared `matrix_group` body.
#[allow(unsafe_code)]
#[archmage::rite(v3_gfni_crypto)]
fn matrix_rows_block<const NATIVE: bool, M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    dsts: &mut [&mut [u8]],
    row_len: usize,
    block_start: usize,
    block_len: usize,
    terms: &M,
) {
    debug_assert!(block_start + block_len <= row_len);
    let nrows = dsts.len();
    let mut g = 0;
    while g < nrows {
        let width = group_rows(nrows, g, terms.len());
        let mut ptrs = [core::ptr::null_mut::<u8>(); MAX_GROUP_ROWS];
        for (j, slot) in ptrs[..width].iter_mut().enumerate() {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `dsts[g + j].len() == row_len` was asserted by the entry
            //        and `block_start + block_len <= row_len`.
            // THUS: the staged pointer addresses an in-bounds, whole block of
            //       its destination slice.
            //
            // ALIASING
            // SINCE: `dsts` is `&mut [&mut [u8]]`, so Rust's borrow checker
            //        guarantees all slices are pairwise disjoint.
            // THUS: no row's store conflicts with another row's window.
            *slot = unsafe { dsts[g + j].as_mut_ptr().add(block_start) };
        }
        matrix_group::<NATIVE, M, OVERWRITE>(&ptrs[..width], block_len, g, terms);
        g += width;
    }
}
