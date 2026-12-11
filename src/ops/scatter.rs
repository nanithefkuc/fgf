//! Scatter operations: fan one source out to many rows.
//!
//! The systematic-encode shape: one arriving source is multiplied by one
//! coefficient per destination row and accumulated into it.

use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, FieldBuffer, FieldElem};

use super::geometry::{check_pair, check_width};
use super::single::mul_add;
#[cfg(feature = "alloc")]
use super::single::mul_add_with;

#[cfg(feature = "alloc")]
use super::CoeffVecRef;

/// Fans one source out to many rows: `rows[j] += coeffs[j] * src`.
///
/// `rows` is a flat buffer of `coeffs.len()` contiguous rows, each `row_len`
/// bytes and the same length as `src`. This is the systematic-encode shape:
/// one arriving data symbol updates every parity row.
///
/// A zero-length row with a zero-length source is a valid zero-work shape
/// and a no-op; the structural checks above still apply.
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.len()` rows of `row_len` bytes
/// and `row_len == src.len()`, or on a partial trailing element.
pub fn mul_add_scatter<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    check_pair::<F>("mul_add_scatter", "row_len", row_len, "src", src.len());
    let used = coeffs
        .len()
        .checked_mul(row_len)
        .expect("mul_add_scatter: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_add_scatter: rows is {} bytes but {} rows of {row_len} bytes need {used}",
        rows.len(),
        coeffs.len(),
    );
    if row_len == 0 || coeffs.is_empty() || coeffs.iter().all(|c| c.is_zero()) {
        return;
    }
    F::mul_add_scatter(RawDispatch, &mut rows[..used], row_len, coeffs, src);
}

/// Overwrites many rows from one source: `rows[j] = coeffs[j] * src`.
///
/// The overwrite counterpart of [`mul_add_scatter`]: the previous contents
/// of the rows are ignored, so callers need not zero them. `rows` is a flat
/// buffer of `coeffs.len()` contiguous rows, each `row_len` bytes and the
/// same length as `src`. A zero coefficient fills its row with zero lanes
/// and a unit coefficient copies the source bytes, matching
/// [`mul_into`](crate::ops::mul_into).
///
/// A zero-length row with a zero-length source is a valid zero-work shape
/// and a no-op; the structural checks above still apply.
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.len()` rows of `row_len` bytes
/// and `row_len == src.len()`, or on a partial trailing element.
pub fn mul_into_scatter<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    check_pair::<F>("mul_into_scatter", "row_len", row_len, "src", src.len());
    let used = coeffs
        .len()
        .checked_mul(row_len)
        .expect("mul_into_scatter: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_into_scatter: rows is {} bytes but {} rows of {row_len} bytes need {used}",
        rows.len(),
        coeffs.len(),
    );
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    F::mul_into_scatter(RawDispatch, &mut rows[..used], row_len, coeffs, src);
}

/// Fans one source out to many rows using prepared coefficients.
///
/// Unlike [`mul_add_scatter`], repeated calls do not rebuild backend-specific
/// coefficient tables. The view comes from
/// [`CoeffVec::as_ref`](crate::ops::CoeffVec::as_ref) or, for one column of a
/// coding matrix, [`CoeffMatrix::source`](crate::ops::CoeffMatrix::source).
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.len()` rows of `row_len` bytes
/// and `row_len == src.len()`, or on a partial trailing element.
#[cfg(feature = "alloc")]
pub fn mul_add_scatter_with<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: CoeffVecRef<'_, F>,
    src: &[u8],
) {
    check_pair::<F>("mul_add_scatter_with", "row_len", row_len, "src", src.len());
    let used = coeffs
        .len()
        .checked_mul(row_len)
        .expect("mul_add_scatter_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_add_scatter_with: rows is {} bytes but {} rows of {row_len} bytes need {used}",
        rows.len(),
        coeffs.len(),
    );
    if row_len == 0 || coeffs.values().all(FieldElem::is_zero) {
        return;
    }
    F::mul_add_scatter_plan(
        RawDispatch,
        &mut rows[..used],
        row_len,
        coeffs.values,
        coeffs.prepared,
        src,
    );
}

/// Fans one source out to independent mutable destination rows:
/// `rows[j] += coeffs[j] * src`.
///
/// The row-slice counterpart of [`mul_add_scatter`]: destinations arrive as
/// borrowed mutable slices instead of one contiguous slab, so pooled or
/// scattered rows need no staging buffer, and the borrow checker guarantees
/// they are pairwise disjoint. Every destination must match `src` in length;
/// the whole geometry is validated before any destination byte changes.
///
/// An empty row set is a valid zero-work shape whatever `src` holds, and so
/// is a zero-length source against matching rows; the structural checks
/// still apply. When every coefficient is zero the call returns after
/// validation and leaves the rows untouched, noncanonical bytes included.
/// Per-row dispositions match [`mul_add`](crate::ops::mul_add): a zero
/// coefficient skips its row, a unit coefficient adds the source.
///
/// # Panics
/// Panics unless `rows.len() == coeffs.len()` and every destination is
/// `src.len()` bytes; or on a partial trailing element.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// let mut r0 = [0x10u8];
/// let mut r1 = [0x20u8];
/// let mut r2 = [0x30u8];
/// let coeffs = [Elem::<F>::ONE, Elem::<F>::from_raw(2), Elem::<F>::from_raw(3)];
/// ops::mul_add_scatter_rows::<F>(&mut [&mut r0, &mut r1, &mut r2], &coeffs, &[0x57]);
/// assert_eq!([r0[0], r1[0], r2[0]], [0x47, 0x8E, 0xC9]);
/// ```
pub fn mul_add_scatter_rows<F: FieldBuffer>(
    rows: &mut [&mut [u8]],
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    assert_eq!(
        rows.len(),
        coeffs.len(),
        "mul_add_scatter_rows: {} destination rows but {} coefficients",
        rows.len(),
        coeffs.len(),
    );
    check_width::<F>("mul_add_scatter_rows", "src", src.len());
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row.len(),
            src.len(),
            "mul_add_scatter_rows: destination {index} is {} bytes, expected {}",
            row.len(),
            src.len(),
        );
    }
    if rows.is_empty() || src.is_empty() || coeffs.iter().all(|c| c.is_zero()) {
        return;
    }
    for (row, &coeff) in rows.iter_mut().zip(coeffs) {
        mul_add::<F>(row, coeff, src);
    }
}

/// Fans one source out to independent mutable destination rows using prepared
/// coefficients: `rows[j] += coeffs[j] * src`.
///
/// The prepared counterpart of [`mul_add_scatter_rows`]. The view comes from
/// [`CoeffVec::as_ref`](crate::ops::CoeffVec::as_ref) or
/// [`CoeffMatrix::source`](crate::ops::CoeffMatrix::source), so repeated
/// calls rebuild no backend tables. Geometry validation matches
/// [`mul_add_scatter_rows`], including validation before any write when every
/// coefficient is zero.
///
/// # Panics
/// Panics unless `rows.len() == coeffs.len()` and every destination is
/// `src.len()` bytes; or on a partial trailing element.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// let coeffs = [Elem::<F>::ONE, Elem::<F>::from_raw(2), Elem::<F>::from_raw(3)];
/// let prepared = ops::CoeffVec::<F>::new(&coeffs);
/// let mut r0 = [0x10u8];
/// let mut r1 = [0x20u8];
/// let mut r2 = [0x30u8];
/// ops::mul_add_scatter_rows_with::<F>(
///     &mut [&mut r0, &mut r1, &mut r2],
///     prepared.as_ref(),
///     &[0x57],
/// );
/// assert_eq!([r0[0], r1[0], r2[0]], [0x47, 0x8E, 0xC9]);
/// ```
#[cfg(feature = "alloc")]
pub fn mul_add_scatter_rows_with<F: FieldBuffer>(
    rows: &mut [&mut [u8]],
    coeffs: CoeffVecRef<'_, F>,
    src: &[u8],
) {
    assert_eq!(
        rows.len(),
        coeffs.len(),
        "mul_add_scatter_rows_with: {} destination rows but {} coefficients",
        rows.len(),
        coeffs.len(),
    );
    check_width::<F>("mul_add_scatter_rows_with", "src", src.len());
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row.len(),
            src.len(),
            "mul_add_scatter_rows_with: destination {index} is {} bytes, expected {}",
            row.len(),
            src.len(),
        );
    }
    if rows.is_empty() || src.is_empty() || coeffs.values().all(FieldElem::is_zero) {
        return;
    }
    for (row, coeff) in rows.iter_mut().zip(coeffs.into_coeffs()) {
        mul_add_with::<F>(row, &coeff, src);
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::field::binary::Polynomial;
    use crate::field::binary::poly::AES;
    use crate::field::{Elem as E8, FiniteField};

    /// Zero-work shapes still validate structure: a non-empty source with a
    /// zero row length is a geometry error, not a silent skip.
    #[test]
    #[should_panic(expected = "mul_add_scatter")]
    fn zero_row_length_still_checks_pairing() {
        let coeffs = [E8::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x07); 3];
        let mut rows = [0u8; 8];
        mul_add_scatter::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 0, &coeffs, &[1, 2, 3]);
    }
}
