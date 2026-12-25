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
#[cfg(feature = "alloc")]
use super::single::mul_sub_with;

/// Validates every offset in a single branchless `max` reduction pass, only
/// walking sequentially to report the exact failing index on a `#[cold]` panic
/// path.
#[inline]
fn check_gather_offsets(op: &str, offsets: &[u32], live: usize, region_len: usize) {
    if offsets.is_empty() {
        return;
    }
    let max_offset = offsets.iter().copied().fold(0u32, u32::max) as usize;
    if region_len
        .checked_sub(live)
        .is_none_or(|max_start| max_offset > max_start)
    {
        fail_gather_offset(op, offsets, live, region_len);
    }
}

/// Reports the first overflowing or out-of-bounds gather offset with the exact
/// legacy message.
#[cold]
#[inline(never)]
fn fail_gather_offset(op: &str, offsets: &[u32], live: usize, region_len: usize) -> ! {
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .unwrap_or_else(|| panic!("{op}: offset + length overflows"));
        assert!(
            end <= region_len,
            "{op}: offset {index} ({start}) + {live} exceeds region of {region_len} bytes",
        );
    }
    unreachable!("invalid gather offset was detected");
}

/// Folds many sources into one row, every coefficient implicitly one:
/// `dst += sum(srcs[i])` (field addition; byte XOR only in characteristic
/// two).
///
/// The unit-coefficient, slice-addressed gather: the sources are rows the
/// caller already holds as slices — a solution block, a table of packed
/// elements — so the fold stages no coefficient per source and no offset
/// table. The result equals one [`add_assign`](crate::ops::add_assign) per
/// source, in source order. Repeated sources are valid and there is no cap
/// on the source count; an empty source list is a no-op.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, or if any
/// source differs in length from `dst`. Every length is checked before any
/// destination byte is written.
///
/// ```
/// use fgf::{FiniteField, binary::{AES, Polynomial}, ops};
///
/// // Two 2-byte rows folded into `dst`, every coefficient implicitly one.
/// let a = [0x01u8, 0x02];
/// let b = [0x10u8, 0x20];
/// let mut dst = [0x40u8, 0x80];
/// ops::add_gather::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[&a, &b]);
/// assert_eq!(dst, [0x51, 0xa2]);
/// ```
#[inline]
pub fn add_gather<F: FieldBuffer>(dst: &mut [u8], srcs: &[&[u8]]) {
    check_width::<F>("add_gather", "dst", dst.len());
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            dst.len(),
            "add_gather: source {index} is {} bytes but dst is {} bytes",
            src.len(),
            dst.len(),
        );
    }
    F::add_gather_slices(RawDispatch, dst, srcs);
}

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
    if offsets.is_empty() {
        return;
    }
    check_gather_offsets("add_gather_offsets", offsets, dst.len(), region.len());
    F::add_gather_offsets(RawDispatch, region, dst, offsets);
}

/// Folds many sources out of one row by subtraction, every coefficient
/// implicitly one: `dst -= sum(srcs[i])`.
///
/// The unit-coefficient, slice-addressed counterpart of [`add_gather`]: in
/// characteristic two subtraction is addition, so this coincides with
/// [`add_gather`] there; in the prime fields it subtracts with a
/// canonicalizing fold per lane and never XORs. The result equals one
/// [`sub_assign`](crate::ops::sub_assign) per source, in source order.
/// Repeated sources are valid and there is no cap on the source count; an
/// empty source list is a no-op.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, or if any
/// source differs in length from `dst`. Every length is checked before any
/// destination byte is written.
///
/// ```
/// use fgf::{ops, prime::Mersenne31};
///
/// // GF(2^31 - 1) with little-endian u32 lanes: 0 - 8 - 3 - 10 wraps to
/// // p - 21, where a byte XOR would give a different pattern entirely.
/// let a = [8u8, 0, 0, 0];
/// let b = [3u8, 0, 0, 0];
/// let c = [10u8, 0, 0, 0];
/// let mut dst = [0u8; 4];
/// ops::sub_gather::<Mersenne31>(&mut dst, &[&a, &b, &c]);
/// assert_eq!(dst, [0xea, 0xff, 0xff, 0x7f]);
/// ```
#[inline]
pub fn sub_gather<F: FieldBuffer>(dst: &mut [u8], srcs: &[&[u8]]) {
    check_width::<F>("sub_gather", "dst", dst.len());
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            dst.len(),
            "sub_gather: source {index} is {} bytes but dst is {} bytes",
            src.len(),
            dst.len(),
        );
    }
    F::sub_gather_slices(RawDispatch, dst, srcs);
}

/// Folds byte-offset sources out of one backing region into one row by
/// subtraction, every coefficient implicitly one:
/// `dst -= sum(region[off..off + dst.len()])`.
///
/// The unit-coefficient, offset-addressed counterpart of
/// [`add_gather_offsets`]: identical to it in characteristic two; in the
/// prime fields it subtracts with a canonicalizing fold per lane and never
/// XORs. The result equals one [`sub_assign`](crate::ops::sub_assign) per
/// offset, in offset order. Repeated offsets are valid and there is no cap
/// on the offset count; an empty offset list is a no-op. The `_offsets` in
/// the name: the *sources* are the offset-addressed rows of one backing
/// region; the destination is the single row that comes first.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, or if any
/// offset plus `dst.len()` falls outside `region`. Every offset is checked,
/// with overflow-safe arithmetic, before any destination byte is written.
/// `region` and `dst` borrow disjoint memory by construction, as with every
/// two-slice operation in this crate.
///
/// ```
/// use fgf::{ops, prime::Mersenne31};
///
/// // Two 4-byte rows in one backing region; dst starts at zero.
/// let region = [8u8, 0, 0, 0, 3, 0, 0, 0];
/// let mut dst = [0u8; 4];
/// ops::sub_gather_offsets::<Mersenne31>(&mut dst, &[0, 4], &region);
/// assert_eq!(dst, [0xf4, 0xff, 0xff, 0x7f]);
/// ```
#[inline]
pub fn sub_gather_offsets<F: FieldBuffer>(dst: &mut [u8], offsets: &[u32], region: &[u8]) {
    check_width::<F>("sub_gather_offsets", "dst", dst.len());
    if offsets.is_empty() {
        return;
    }
    check_gather_offsets("sub_gather_offsets", offsets, dst.len(), region.len());
    F::sub_gather_offsets(RawDispatch, region, dst, offsets);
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

/// Folds byte-offset sources out of one backing region into one row with
/// prepared coefficients:
/// `dst += sum(coeffs[i] * region[off_i..off_i + dst.len()])`.
///
/// The prepared counterpart of [`mul_add_gather_offsets`]: the view comes
/// from [`CoeffVec::as_ref`](crate::ops::CoeffVec::as_ref), and repeated
/// calls consume it through bounded stack windows and sliced views of the
/// prepared table — no heap traffic, no rebuilt backend form, no copied
/// coefficient data. Repeated offsets are valid. The result equals one
/// [`mul_add`](crate::ops::mul_add) per offset, in offset order, and equals
/// [`mul_add_gather_offsets`] over the same elements.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, if `coeffs` and
/// `offsets` differ in length, or if any offset plus `dst.len()` falls
/// outside `region`. Every offset is checked, with overflow-safe arithmetic,
/// before any destination byte is written — including when every
/// coefficient is zero.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// // Two 2-byte rows in one backing region, weighted and folded.
/// let region = [0x01u8, 0x02, 0x10, 0x20];
/// let coeffs = [Elem::<F>::from_raw(0x02), Elem::<F>::ONE];
/// let prepared = ops::CoeffVec::<F>::new(&coeffs);
/// let mut dst = [0u8; 2];
/// ops::mul_add_gather_offsets_with::<F>(&mut dst, prepared.as_ref(), &[0, 2], &region);
/// assert_eq!(dst, [0x12, 0x24]);
/// ```
#[cfg(feature = "alloc")]
pub fn mul_add_gather_offsets_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: CoeffVecRef<'_, F>,
    offsets: &[u32],
    region: &[u8],
) {
    check_width::<F>("mul_add_gather_offsets_with", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        offsets.len(),
        "mul_add_gather_offsets_with: coeffs holds {} coefficients but there are {} offsets",
        coeffs.len(),
        offsets.len(),
    );
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("mul_add_gather_offsets_with: offset + length overflows");
        assert!(
            end <= region.len(),
            "mul_add_gather_offsets_with: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    if dst.is_empty() || coeffs.is_empty() || coeffs.values().all(FieldElem::is_zero) {
        return;
    }
    gather_offsets_plan_chunks::<F>(dst, coeffs, offsets, region);
}

/// Drives the prepared-plan gather over the offset-addressed sources in
/// fixed-size chunks, mirroring [`gather_offsets_chunks`]: each round stages
/// at most sixteen source windows from `region` into a stack array and
/// consumes one sliced window of the prepared view — no heap traffic.
#[cfg(feature = "alloc")]
fn gather_offsets_plan_chunks<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: CoeffVecRef<'_, F>,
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
        let window = coeffs
            .slice(start..end)
            .expect("in-bounds chunk of the prepared view");
        F::mul_add_gather_plan(
            RawDispatch,
            dst,
            window.values,
            window.prepared,
            &srcs[..end - start],
        );
        start = end;
    }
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

/// Folds many sources into one row with subtraction:
/// `dst -= sum(coeffs[i] * srcs[i])`.
///
/// The subtracting counterpart of [`mul_add_gather`]. In characteristic two
/// it is [`mul_add_gather`] itself; in the prime fields each term folds
/// through the accumulating kernel with its elementwise-negated coefficient,
/// resolved in bounded stack chunks — no heap traffic and no stored negated
/// table. The result equals one [`mul_sub`](crate::ops::mul_sub) per source,
/// in source order, and equals [`mul_add_gather`] over the negated
/// coefficients.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every source matches `dst`
/// in length, or on a partial trailing element. The whole geometry is
/// validated before any destination byte is written, including when every
/// coefficient is zero.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// let mut dst = [0x10u8];
/// let coeffs = [Elem::<F>::from_raw(2)];
/// ops::mul_sub_gather::<F>(&mut dst, &coeffs, &[&[0x80]]);
/// assert_eq!(dst, [0x0B]);
/// ```
pub fn mul_sub_gather<F: FieldBuffer>(dst: &mut [u8], coeffs: &[Elem<F>], srcs: &[&[u8]]) {
    check_width::<F>("mul_sub_gather", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        srcs.len(),
        "mul_sub_gather: coeffs holds {} coefficients but there are {} sources",
        coeffs.len(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "mul_sub_gather: source {index} is {} bytes, expected {}",
            src.len(),
            dst.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() || coeffs.iter().all(|c| c.is_zero()) {
        return;
    }
    sub_gather_chunks::<F>(dst, coeffs, srcs);
}

/// Applies the subtracting fold through the accumulating gather kernel in
/// bounded stack chunks: each round negates at most sixteen coefficients
/// into a stack array — element-sized, allocation-free — and folds them with
/// their sources through the field's gather kernel. Chunk boundaries cannot
/// change the result: field accumulation is exact and associative.
fn sub_gather_chunks<F: FieldBuffer>(dst: &mut [u8], coeffs: &[Elem<F>], srcs: &[&[u8]]) {
    const CHUNK: usize = 16;
    let mut start = 0;
    while start < coeffs.len() {
        let end = (start + CHUNK).min(coeffs.len());
        let count = end - start;
        let mut negated: [Elem<F>; CHUNK] = [Elem::<F>::ZERO; CHUNK];
        for (slot, &coeff) in negated[..count].iter_mut().zip(&coeffs[start..end]) {
            *slot = coeff.neg();
        }
        F::mul_add_gather(RawDispatch, dst, &negated[..count], &srcs[start..end]);
        start = end;
    }
}

/// Folds many sources into one row with subtraction using prepared
/// coefficients: `dst -= sum(coeffs[i] * srcs[i])`.
///
/// The result is byte-identical to one [`mul_sub_with`] per source, in source
/// order. In characteristic two this uses the same prepared gather as
/// [`mul_add_gather_with`]. Odd-characteristic fields prepare each negated
/// field value on the stack.
///
/// # Panics
/// Panics unless `coeffs.len() == srcs.len()` and every source matches `dst`
/// in length, or on a partial trailing element.
#[cfg(feature = "alloc")]
pub fn mul_sub_gather_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: CoeffVecRef<'_, F>,
    srcs: &[&[u8]],
) {
    check_width::<F>("mul_sub_gather_with", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        srcs.len(),
        "mul_sub_gather_with: coeffs holds {} coefficients but there are {} sources",
        coeffs.len(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "mul_sub_gather_with: source {index} is {} bytes, expected {}",
            src.len(),
            dst.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() || coeffs.values().all(FieldElem::is_zero) {
        return;
    }
    if <F::Characteristic as crate::prime::PrimeIdentity>::CHARACTERISTIC == 2 {
        F::mul_add_gather_plan(RawDispatch, dst, coeffs.values, coeffs.prepared, srcs);
        return;
    }
    for (coeff, &src) in coeffs.into_coeffs().zip(srcs) {
        mul_sub_with::<F>(dst, &coeff, src);
    }
}

/// Folds byte-offset sources out of one backing region into one row with
/// subtraction:
/// `dst -= sum(coeffs[i] * region[off_i..off_i + dst.len()])`.
///
/// The subtracting counterpart of [`mul_add_gather_offsets`]: the negated
/// coefficients fold through the same chunked offset driver in bounded stack
/// chunks. Repeated offsets are valid. The result equals one
/// [`mul_sub`](crate::ops::mul_sub) per offset, in offset order, and equals
/// [`mul_add_gather_offsets`] over the negated coefficients.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, if `coeffs` and
/// `offsets` differ in length, or if any offset plus `dst.len()` falls
/// outside `region`. Every offset is checked, with overflow-safe arithmetic,
/// before any destination byte is written — including when every
/// coefficient is zero.
///
/// ```
/// use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// // Two 2-byte rows in one backing region; the unit coefficient subtracts.
/// let region = [0x01u8, 0x02, 0x10, 0x20];
/// let coeffs = [Elem::<F>::ONE];
/// let mut dst = [0xFFu8; 2];
/// ops::mul_sub_gather_offsets::<F>(&mut dst, &coeffs, &[0], &region);
/// assert_eq!(dst, [0xFE, 0xFD]);
/// ```
pub fn mul_sub_gather_offsets<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    offsets: &[u32],
    region: &[u8],
) {
    const CHUNK: usize = 16;
    check_width::<F>("mul_sub_gather_offsets", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        offsets.len(),
        "mul_sub_gather_offsets: coeffs holds {} coefficients but there are {} offsets",
        coeffs.len(),
        offsets.len(),
    );
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("mul_sub_gather_offsets: offset + length overflows");
        assert!(
            end <= region.len(),
            "mul_sub_gather_offsets: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    if dst.is_empty() || coeffs.is_empty() || coeffs.iter().all(|c| c.is_zero()) {
        return;
    }
    let mut start = 0;
    while start < coeffs.len() {
        let end = (start + CHUNK).min(coeffs.len());
        let count = end - start;
        let mut negated: [Elem<F>; CHUNK] = [Elem::<F>::ZERO; CHUNK];
        for (slot, &coeff) in negated[..count].iter_mut().zip(&coeffs[start..end]) {
            *slot = coeff.neg();
        }
        gather_offsets_chunks::<F, false>(dst, &negated[..count], &offsets[start..end], region);
        start = end;
    }
}

/// Folds byte-offset sources out of one backing region into one row with
/// subtraction using prepared coefficients:
/// `dst -= sum(coeffs[i] * region[off_i..off_i + dst.len()])`.
///
/// The result is byte-identical to one [`mul_sub_with`] per offset, in offset
/// order. In characteristic two this uses the same prepared gather as
/// [`mul_add_gather_offsets_with`]. Odd-characteristic fields prepare each
/// negated field value on the stack. Repeated offsets are valid.
///
/// # Panics
/// Panics if `dst` is not a whole number of field elements, if `coeffs` and
/// `offsets` differ in length, or if any offset plus `dst.len()` falls
/// outside `region`. Every offset is checked, with overflow-safe arithmetic,
/// before any destination byte is written — including when every
/// coefficient is zero.
#[cfg(feature = "alloc")]
pub fn mul_sub_gather_offsets_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: CoeffVecRef<'_, F>,
    offsets: &[u32],
    region: &[u8],
) {
    check_width::<F>("mul_sub_gather_offsets_with", "dst", dst.len());
    assert_eq!(
        coeffs.len(),
        offsets.len(),
        "mul_sub_gather_offsets_with: coeffs holds {} coefficients but there are {} offsets",
        coeffs.len(),
        offsets.len(),
    );
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("mul_sub_gather_offsets_with: offset + length overflows");
        assert!(
            end <= region.len(),
            "mul_sub_gather_offsets_with: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    if dst.is_empty() || coeffs.is_empty() || coeffs.values().all(FieldElem::is_zero) {
        return;
    }
    if <F::Characteristic as crate::prime::PrimeIdentity>::CHARACTERISTIC == 2 {
        gather_offsets_plan_chunks::<F>(dst, coeffs, offsets, region);
        return;
    }
    for (coeff, &offset) in coeffs.into_coeffs().zip(offsets) {
        let start = offset as usize;
        mul_sub_with::<F>(dst, &coeff, &region[start..start + live]);
    }
}
