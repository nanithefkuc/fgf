//! Gather operations: fold many sources into one row.
//!
//! The reconstruction shape: a dot product over sources, unit coefficients
//! for offset-addressed rows of one backing region, explicit coefficients
//! for the offset-addressed weighted form, prepared coefficients for the
//! repeated forms.

use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, FieldBuffer, FieldElem};

use super::geometry::check_width;
use super::single::mul_into;

#[cfg(feature = "alloc")]
use super::CoeffVecRef;
#[cfg(feature = "alloc")]
use super::single::mul_into_with;

/// Folds byte-offset sources out of one backing region into one row, every
/// coefficient implicitly one: `dst += sum(region[off..off + dst.len()])`
/// (field addition; byte XOR only in characteristic two).
///
/// The unit-coefficient gather: sources are rows of one buffer — a solved
/// solution block, a table of packed elements — addressed by their start
/// offsets, so a caller folds an index table without staging a slice per
/// source. The result equals one [`add_assign`](crate::ops::add_assign) per
/// source, in offset order.
/// The `_offsets` in the name: the *sources* are the offset-addressed rows
/// of one backing region; the destination is the single row that comes first.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, or if any
/// offset plus `dst.len()` falls outside `region`. Every offset is checked,
/// with overflow-safe arithmetic, before any destination byte is written.
/// `region` and `dst` borrow disjoint memory by construction, as with every
/// two-slice operation in this crate.
///
/// ```
/// use fgf::{FiniteField, binary::{AES, Polynomial}, ops};
///
/// // Two 2-byte rows in one backing region, folded into `dst`.
/// let region = [0x01u8, 0x02, 0x10, 0x20];
/// let mut dst = [0x40u8, 0x80];
/// ops::add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[0, 2], &region);
/// assert_eq!(dst, [0x51, 0xa2]);
/// ```
#[inline]
pub fn add_gather_offsets<F: FieldBuffer>(dst: &mut [u8], offsets: &[u32], region: &[u8]) {
    check_width::<F>("add_gather_offsets", "dst", dst.len());
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("add_gather_offsets: offset + length overflows");
        assert!(
            end <= region.len(),
            "add_gather_offsets: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    F::add_gather_offsets(RawDispatch, region, dst, offsets);
}

/// Folds byte-offset sources out of one backing region into one row with an
/// explicit coefficient per source:
/// `dst += sum(coeffs[i] * region[off_i..off_i + dst.len()])`.
///
/// The coefficient-bearing counterpart of [`add_gather_offsets`]: the
/// sources are rows of one buffer — a solved solution block, a table of
/// packed elements — addressed by their start offsets, and each carries its
/// own coefficient, so a caller folds a weighted index table without staging
/// a slice per source. Repeated offsets are valid. The result equals one
/// [`mul_add`](crate::ops::mul_add) per offset, in offset order, and equals
/// [`mul_add_gather`] over the staged rows. The `_offsets` in the name: the
/// *sources* are the offset-addressed rows of one backing region; the
/// destination is the single row that comes first.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, if `coeffs` and
/// `offsets` differ in length, or if any offset plus `dst.len()` falls
/// outside `region`. Every offset is checked, with overflow-safe arithmetic,
/// before any destination byte is written. `region` and `dst` borrow
/// disjoint memory by construction, as with every two-slice operation in
/// this crate.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// // Two 2-byte rows in one backing region, weighted and folded.
/// let region = [0x01u8, 0x02, 0x10, 0x20];
/// let coeffs = [Elem::<F>::from_raw(0x02), Elem::<F>::ONE];
/// let mut dst = [0u8; 2];
/// ops::mul_add_gather_offsets::<F>(&mut dst, &coeffs, &[0, 2], &region);
/// assert_eq!(dst, [0x12, 0x24]);
/// ```
pub fn mul_add_gather_offsets<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    offsets: &[u32],
    region: &[u8],
) {
    check_width::<F>("mul_add_gather_offsets", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        offsets.len(),
        "mul_add_gather_offsets: coeffs holds {} coefficients but there are {} offsets",
        coeffs.len(),
        offsets.len(),
    );
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("mul_add_gather_offsets: offset + length overflows");
        assert!(
            end <= region.len(),
            "mul_add_gather_offsets: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    if dst.is_empty() || coeffs.is_empty() || coeffs.iter().all(|c| c.is_zero()) {
        return;
    }
    gather_offsets_chunks::<F, false>(dst, coeffs, offsets, region);
}

/// Overwrites one row with a weighted fold over byte-offset sources of one
/// backing region:
/// `dst = sum(coeffs[i] * region[off_i..off_i + dst.len()])`.
///
/// The overwrite counterpart of [`mul_add_gather_offsets`]: the previous
/// destination is ignored. The result matches [`mul_into_gather`] over the
/// staged rows byte for byte, including that operation's totality and
/// shortcut dispositions: zero sources, an empty coefficient list, or
/// all-zero coefficients fill `dst` with canonical zero lanes, and a single
/// unit coefficient copies the source bytes unchanged. With two or more
/// sources, `[ONE, ZERO]` leaves the first source exactly as
/// [`mul_into_gather`]'s overwrite gather writes it: a byte-preserving unit
/// disposition keeps raw alias lane encodings, a canonicalizing one does
/// not. Use [`canonicalize_assign`](crate::ops::canonicalize_assign) when
/// canonical lanes are required.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, if `coeffs` and
/// `offsets` differ in length, or if any offset plus `dst.len()` falls
/// outside `region`. Every offset is checked, with overflow-safe arithmetic,
/// before any destination byte is written. `region` and `dst` borrow
/// disjoint memory by construction, as with every two-slice operation in
/// this crate.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// // Two 2-byte rows in one backing region; the prior bytes are ignored.
/// let region = [0x01u8, 0x02, 0x10, 0x20];
/// let coeffs = [Elem::<F>::from_raw(0x02), Elem::<F>::ONE];
/// let mut dst = [0xFFu8; 2];
/// ops::mul_into_gather_offsets::<F>(&mut dst, &coeffs, &[0, 2], &region);
/// assert_eq!(dst, [0x12, 0x24]);
/// ```
pub fn mul_into_gather_offsets<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    offsets: &[u32],
    region: &[u8],
) {
    check_width::<F>("mul_into_gather_offsets", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        offsets.len(),
        "mul_into_gather_offsets: coeffs holds {} coefficients but there are {} offsets",
        coeffs.len(),
        offsets.len(),
    );
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("mul_into_gather_offsets: offset + length overflows");
        assert!(
            end <= region.len(),
            "mul_into_gather_offsets: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    if dst.is_empty() || coeffs.is_empty() || coeffs.iter().all(|coeff| coeff.is_zero()) {
        dst.fill(0);
        return;
    }
    if let [coeff] = coeffs {
        mul_into::<F>(
            dst,
            *coeff,
            &region[offsets[0] as usize..offsets[0] as usize + live],
        );
        return;
    }
    gather_offsets_chunks::<F, true>(dst, coeffs, offsets, region);
}

/// Drives the slice gather kernels over the offset-addressed sources in
/// fixed-size chunks.
///
/// Each round stages at most sixteen source windows from `region` into a
/// stack array — no heap traffic — and dispatches them through the field's
/// blocked or per-source gather kernels: the first round through the
/// overwrite gather when `OVERWRITE`, every later round through the
/// accumulate gather over the destination written so far.
fn gather_offsets_chunks<F: FieldBuffer, const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    offsets: &[u32],
    region: &[u8],
) {
    const CHUNK: usize = 16;
    const EMPTY: &[u8] = &[];
    let live = dst.len();
    let mut srcs: [&[u8]; CHUNK] = [EMPTY; CHUNK];
    let mut start = 0;
    while start < coeffs.len() {
        let end = (start + CHUNK).min(coeffs.len());
        for (slot, &offset) in srcs.iter_mut().zip(&offsets[start..end]) {
            *slot = &region[offset as usize..offset as usize + live];
        }
        let chunk = &coeffs[start..end];
        if OVERWRITE && start == 0 {
            F::mul_into_gather(RawDispatch, dst, chunk, &srcs[..end - start]);
        } else {
            F::mul_add_gather(RawDispatch, dst, chunk, &srcs[..end - start]);
        }
        start = end;
    }
}

/// Folds many sources into one row: `dst += sum(coeffs[i] * srcs[i])`.
///
/// The transpose of [`mul_add_scatter`](crate::ops::mul_add_scatter), and the
/// shape that rebuilds a single lost symbol from its survivors. The result
/// equals one [`mul_add`](crate::ops::mul_add) per source.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every source matches
/// `dst` in length, or on a partial trailing element.
pub fn mul_add_gather<F: FieldBuffer>(dst: &mut [u8], coeffs: &[Elem<F>], srcs: &[&[u8]]) {
    check_width::<F>("mul_add_gather", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        srcs.len(),
        "mul_add_gather: coeffs holds {} coefficients but there are {} sources",
        coeffs.len(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "mul_add_gather: source {index} is {} bytes, expected {}",
            src.len(),
            dst.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() || coeffs.iter().all(|c| c.is_zero()) {
        return;
    }
    F::mul_add_gather(RawDispatch, dst, coeffs, srcs);
}

/// Folds many sources into one row using prepared coefficients.
///
/// One coefficient per source. The view comes from
/// [`CoeffVec::as_ref`](crate::ops::CoeffVec::as_ref).
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every source matches `dst`
/// in length, or on a partial trailing element.
#[cfg(feature = "alloc")]
pub fn mul_add_gather_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: CoeffVecRef<'_, F>,
    srcs: &[&[u8]],
) {
    check_width::<F>("mul_add_gather_with", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        srcs.len(),
        "mul_add_gather_with: coeffs holds {} coefficients but there are {} sources",
        coeffs.len(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "mul_add_gather_with: source {index} is {} bytes, expected {}",
            src.len(),
            dst.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() || coeffs.values().all(FieldElem::is_zero) {
        return;
    }
    F::mul_add_gather_plan(RawDispatch, dst, coeffs.values, coeffs.prepared, srcs);
}

/// Overwrites one row with a field dot product:
/// `dst = sum(coeffs[i] * srcs[i])`.
///
/// The overwrite counterpart of [`mul_add_gather`]: the previous destination
/// is ignored. Zero sources or all-zero coefficients fill `dst` with zero;
/// one source is the same operation as [`mul_into`].
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every source matches
/// `dst` in length, or on a partial trailing element.
pub fn mul_into_gather<F: FieldBuffer>(dst: &mut [u8], coeffs: &[Elem<F>], srcs: &[&[u8]]) {
    check_width::<F>("mul_into_gather", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        srcs.len(),
        "mul_into_gather: coeffs holds {} coefficients but there are {} sources",
        coeffs.len(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "mul_into_gather: source {index} is {} bytes, expected {}",
            src.len(),
            dst.len()
        );
    }
    if dst.is_empty() || srcs.is_empty() || coeffs.iter().all(|coeff| coeff.is_zero()) {
        dst.fill(0);
        return;
    }
    if let [coeff] = coeffs {
        mul_into::<F>(dst, *coeff, srcs[0]);
        return;
    }
    F::mul_into_gather(RawDispatch, dst, coeffs, srcs);
}

/// Overwrites one row with a field dot product using prepared coefficients.
///
/// One coefficient per source. The view comes from
/// [`CoeffVec::as_ref`](crate::ops::CoeffVec::as_ref).
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every source matches `dst`
/// in length, or on a partial trailing element.
#[cfg(feature = "alloc")]
pub fn mul_into_gather_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: CoeffVecRef<'_, F>,
    srcs: &[&[u8]],
) {
    check_width::<F>("mul_into_gather_with", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        srcs.len(),
        "mul_into_gather_with: coeffs holds {} coefficients but there are {} sources",
        coeffs.len(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "mul_into_gather_with: source {index} is {} bytes, expected {}",
            src.len(),
            dst.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() || coeffs.values().all(FieldElem::is_zero) {
        dst.fill(0);
        return;
    }
    if coeffs.len() == 1 {
        let coeff = coeffs
            .get(0)
            .expect("single-entry view has one coefficient");
        mul_into_with::<F>(dst, &coeff, srcs[0]);
        return;
    }
    F::mul_into_gather_plan(RawDispatch, dst, coeffs.values, coeffs.prepared, srcs);
}
