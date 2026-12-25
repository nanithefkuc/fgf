//! Batch reciprocal and division rows.
//!
//! The scalar [`FieldElem::inv`](crate::FieldElem::inv) maps zero to
//! zero and [`FieldElem::div`](crate::FieldElem::div) maps a zero
//! divisor to zero; these row forms keep that totality lane by lane.
//! Fields dispatch through their native reciprocal path where one exists
//! (GFNI inversion and direct byte lookup tables in degree-eight binary
//! fields) and fall back to chunked Montgomery batch inversion otherwise.

use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, Field, FieldBuffer, Validate};

use super::geometry::{check_pair, check_width};

/// `dst[i] = 1 / src[i]`, with `1 / 0 == 0`.
///
/// # Panics
///
/// Panics on a length mismatch or a partial trailing element.
pub fn inv_into<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("inv_into", "dst", dst.len(), "src", src.len());
    F::inv_into(RawDispatch, dst, src);
}

/// `dst[i] = 1 / dst[i]`, with `1 / 0 == 0`.
///
/// # Panics
///
/// Panics if `dst` holds a partial trailing element.
pub fn inv_assign<F: FieldBuffer>(dst: &mut [u8]) {
    check_width::<F>("inv_assign", "dst", dst.len());
    F::inv_assign(RawDispatch, dst);
}

/// `dst[i] = a[i] / b[i]`, with `x / 0 == 0`.
///
/// # Panics
///
/// Panics on a length mismatch or a partial trailing element.
pub fn div_elementwise_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_pair::<F>("div_elementwise_into", "dst", dst.len(), "a", a.len());
    check_pair::<F>("div_elementwise_into", "dst", dst.len(), "b", b.len());
    F::div_elementwise_into(RawDispatch, dst, a, b);
}

/// `dst[i] /= src[i]`, with `x / 0 == 0`.
///
/// # Panics
///
/// Panics on a length mismatch or a partial trailing element.
pub fn div_elementwise_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("div_elementwise_assign", "dst", dst.len(), "src", src.len());
    F::div_elementwise_assign(RawDispatch, dst, src);
}

/// `values[i] = 1 / values[i]` for every entry, with `1 / 0 == 0`.
///
/// Uses Montgomery's trick by default: one scalar inversion plus three
/// multiplications per nonzero entry cover the whole batch, while degree-eight
/// binary fields dispatch directly to their table or GFNI reciprocal paths.
/// Zero entries are written as [`Elem::ZERO`] and never poison the shared
/// batch product, so the result matches a per-entry [`FieldElem::inv`](crate::FieldElem::inv) on
/// every input.
///
/// `scratch` is the caller-provided workspace the algorithm needs for its
/// running prefix products. It must hold at least `values.len()` elements;
/// a longer workspace is accepted and only the first `values.len()` slots
/// are written. Nothing allocates, and every entry is generic over
/// [`Field`] alone, so the call runs on every shipped presentation
/// including the scalar-only and padded packed rows.
///
/// # Panics
///
/// Panics when `scratch` holds fewer than `values.len()` elements, naming
/// [`batch_invert_assign_scratch`] and the smaller operand.
///
/// # Examples
///
/// ```
/// use fgf::{Elem, FieldElem, prime::Goldilocks, ops};
///
/// let mut values = [
///     Elem::<Goldilocks>::from_residue(2).expect("below the characteristic"),
///     Elem::<Goldilocks>::ZERO,
///     Elem::<Goldilocks>::from_residue(7).expect("below the characteristic"),
/// ];
/// let mut scratch = [Elem::<Goldilocks>::ZERO; 3];
/// ops::batch_invert_assign_scratch(&mut values, &mut scratch);
/// let two = Elem::<Goldilocks>::from_residue(2).expect("below the characteristic");
/// assert_eq!(values[0].mul(two), Elem::<Goldilocks>::ONE);
/// assert!(values[1].is_zero());
/// ```
pub fn batch_invert_assign_scratch<F: Field>(values: &mut [Elem<F>], scratch: &mut [Elem<F>]) {
    let () = Validate::<F>::OK;
    let count = values.len();
    assert!(
        scratch.len() >= count,
        "batch_invert_assign_scratch: scratch of {} elements is smaller than values of {} elements",
        scratch.len(),
        count
    );
    F::batch_invert_assign_raw(values, scratch);
}

/// `dst[i] = 1 / src[i]` for every entry, with `1 / 0 == 0`.
///
/// The overwrite form of [`batch_invert_assign_scratch`]: the source is
/// untouched, the destination may hold any prior contents, and `dst` and
/// `src` are disjoint by Rust's borrowing rules. `scratch` must hold at
/// least `src.len()` elements; a longer workspace is accepted and only the
/// first `src.len()` slots are written. Nothing allocates.
///
/// # Panics
///
/// Panics when `dst` and `src` differ in length, naming
/// [`batch_invert_into_scratch`] and the operands, or when `scratch` holds
/// fewer than `src.len()` elements.
///
/// # Examples
///
/// ```
/// use fgf::{Elem, FieldElem, prime::Goldilocks, ops};
///
/// let src = [
///     Elem::<Goldilocks>::from_residue(3).expect("below the characteristic"),
///     Elem::<Goldilocks>::ZERO,
///     Elem::<Goldilocks>::from_residue(11).expect("below the characteristic"),
/// ];
/// let mut dst = [Elem::<Goldilocks>::ONE; 3];
/// let mut scratch = [Elem::<Goldilocks>::ZERO; 3];
/// ops::batch_invert_into_scratch(&mut dst, &src, &mut scratch);
/// let three = Elem::<Goldilocks>::from_residue(3).expect("below the characteristic");
/// assert_eq!(dst[0].mul(three), Elem::<Goldilocks>::ONE);
/// assert!(dst[1].is_zero());
/// ```
pub fn batch_invert_into_scratch<F: Field>(
    dst: &mut [Elem<F>],
    src: &[Elem<F>],
    scratch: &mut [Elem<F>],
) {
    let () = Validate::<F>::OK;
    let count = src.len();
    assert!(
        dst.len() == count,
        "batch_invert_into_scratch: dst of {} elements is not equal to src of {} elements",
        dst.len(),
        count
    );
    assert!(
        scratch.len() >= count,
        "batch_invert_into_scratch: scratch of {} elements is smaller than src of {} elements",
        scratch.len(),
        count
    );
    F::batch_invert_into_raw(dst, src, scratch);
}
