//! Single-row operations: field addition and subtraction, coefficient
//! scaling, elementwise products, and broadcast scalar arithmetic.
//!
//! Every entry takes one destination row. Fixed-coefficient and prepared
//! (`_with`) spellings sit beside each other; the coefficient-shortcut
//! behavior (zero fills or skips, one copies or adds) is defined here and
//! reused by the multi-row shapes.

use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, FieldBuffer, FieldElem};

use super::coefficient::PreparedCoefficient;
use super::geometry::{check_pair, check_width};

/// `dst += src`, field addition.
///
/// XOR in characteristic two; a canonical modular fold in the prime fields.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn add_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("add_assign", "dst", dst.len(), "src", src.len());
    F::add_assign(RawDispatch, dst, src);
}

/// Adds pairwise rows: `dst_row[j] += src_row[j]` for every row.
///
/// Both buffers are interpreted as the same number of contiguous
/// `row_len`-byte rows. Semantically identical to [`add_assign`] — row
/// boundaries cannot change elementwise addition. Stating the row geometry
/// lets a backend schedule independent row streams; callers that know it
/// should use this form.
///
/// ```
/// use fgf::{FiniteField, binary::{AES, Polynomial}, ops};
///
/// let src = [0x01u8, 0x02, 0x03, 0x04];
/// let mut dst = [0x10u8, 0x20, 0x30, 0x40];
///
/// // Two rows of two bytes each, added pairwise.
/// ops::add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 2, &src);
/// assert_eq!(dst, [0x11, 0x22, 0x33, 0x44]);
/// ```
///
/// # Panics
/// Panics if `row_len == 0`, if `row_len` is not a whole number of field
/// elements, if the buffers differ in length, or if their length is not a
/// whole number of rows.
#[inline]
pub fn add_assign_rows<F: FieldBuffer>(dst: &mut [u8], row_len: usize, src: &[u8]) {
    assert_ne!(row_len, 0, "add_assign_rows: row_len must be nonzero");
    check_width::<F>("add_assign_rows", "row_len", row_len);
    assert_eq!(
        dst.len(),
        src.len(),
        "add_assign_rows: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert_eq!(
        dst.len() % row_len,
        0,
        "add_assign_rows: dst of {} bytes is not a whole number of {row_len}-byte rows",
        dst.len(),
    );
    F::add_assign_rows(RawDispatch, dst, src, row_len);
}

/// `dst -= src`. Identical to [`add_assign`] in characteristic two.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn sub_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("sub_assign", "dst", dst.len(), "src", src.len());
    F::sub_assign(RawDispatch, dst, src);
}

/// `dst = a - b`, overwriting `dst`.
///
/// Elementwise field subtraction out of place: the prior destination bytes
/// are never read. Accepts the same raw lane encodings as [`sub_assign`]:
/// byte XOR in characteristic two, the canonical modular difference in the
/// prime fields. As in [`sub_assign`], padded binary lanes pass their
/// padding bits through, so feed canonical lanes when the output's padding
/// matters.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
///
/// # Examples
///
/// ```
/// use fgf::{FiniteField, binary::{AES, Polynomial}, ops};
///
/// let a = [0x11u8, 0x22, 0x33, 0x44];
/// let b = [0x01u8, 0x02, 0x03, 0x04];
/// let mut dst = [0xFFu8; 4];
///
/// ops::sub_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &a, &b);
/// assert_eq!(dst, [0x10, 0x20, 0x30, 0x40]);
/// ```
#[inline]
pub fn sub_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_pair::<F>("sub_into", "dst", dst.len(), "a", a.len());
    check_pair::<F>("sub_into", "dst", dst.len(), "b", b.len());
    F::sub_into(RawDispatch, dst, a, b);
}

/// Subtracts pairwise rows: `dst_row[j] -= src_row[j]` for every row.
///
/// The row-geometry counterpart of [`sub_assign`], mirroring
/// [`add_assign_rows`]: both buffers hold the same number of contiguous
/// `row_len`-byte rows. In characteristic two subtraction is addition, so
/// this coincides with [`add_assign_rows`] there; in the prime fields it
/// subtracts with a canonicalizing fold per lane.
///
/// # Panics
/// Panics if `row_len == 0`, if `row_len` is not a whole number of field
/// elements, if the buffers differ in length, or if their length is not a
/// whole number of rows.
#[inline]
pub fn sub_assign_rows<F: FieldBuffer>(dst: &mut [u8], row_len: usize, src: &[u8]) {
    assert_ne!(row_len, 0, "sub_assign_rows: row_len must be nonzero");
    check_width::<F>("sub_assign_rows", "row_len", row_len);
    assert_eq!(
        dst.len(),
        src.len(),
        "sub_assign_rows: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    assert_eq!(
        dst.len() % row_len,
        0,
        "sub_assign_rows: dst of {} bytes is not a whole number of {row_len}-byte rows",
        dst.len(),
    );
    F::sub_assign_rows(RawDispatch, dst, src, row_len);
}

/// `dst += coeff * src`.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_add<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    check_pair::<F>("mul_add", "dst", dst.len(), "src", src.len());
    if coeff.is_zero() {
        return;
    }
    if coeff.is_one() {
        F::add_assign(RawDispatch, dst, src);
        return;
    }
    F::mul_add(RawDispatch, dst, &F::prepare(RawDispatch, coeff), src);
}

/// `dst += coeff * src`, reusing an already-prepared coefficient.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_add_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeff: &impl PreparedCoefficient<F>,
    src: &[u8],
) {
    check_pair::<F>("mul_add_with", "dst", dst.len(), "src", src.len());
    let value = coeff.value();
    if value.is_zero() {
        return;
    }
    if value.is_one() {
        F::add_assign(RawDispatch, dst, src);
        return;
    }
    F::mul_add(RawDispatch, dst, coeff.repr(RawDispatch), src);
}

/// `dst -= coeff * src`.
///
/// The subtracting counterpart of [`mul_add`]: in characteristic two negation
/// is the identity, so this is [`mul_add`] itself; in the prime fields it
/// folds the negated product through the same accumulating kernel, sharing
/// [`mul_add`]'s totality and dispositions — a zero coefficient leaves `dst`
/// untouched, and a unit coefficient subtracts `src` through
/// [`sub_assign`]. Accumulation canonicalizes destination lanes exactly as
/// [`mul_add`] does. The negated coefficient is resolved per call on the
/// stack; no coefficient table is stored or copied.
///
/// ```
/// use fgf::{Elem, ops, prime::Mersenne31};
///
/// // 10 - 3 * 4 = -2, i.e. p - 2 for Mersenne31's p = 2^31 - 1.
/// let mut dst = [0x0Au8, 0, 0, 0];
/// let src = [0x04u8, 0, 0, 0];
/// ops::mul_sub::<Mersenne31>(&mut dst, Elem::<Mersenne31>::from_raw(3), &src);
/// assert_eq!(dst, [0xFD, 0xFF, 0xFF, 0x7F]);
/// ```
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_sub<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    check_pair::<F>("mul_sub", "dst", dst.len(), "src", src.len());
    if coeff.is_zero() {
        return;
    }
    if coeff.is_one() {
        F::sub_assign(RawDispatch, dst, src);
        return;
    }
    F::mul_add(RawDispatch, dst, &F::prepare(RawDispatch, coeff.neg()), src);
}

/// `dst -= coeff * src`, reusing an already-prepared coefficient.
///
/// The subtracting counterpart of [`mul_add_with`], with the same
/// dispositions: a zero coefficient leaves `dst` untouched and a unit
/// coefficient subtracts `src` through [`sub_assign`]. Characteristic-two
/// fields reuse the prepared representation directly. In odd characteristic,
/// each call prepares the negated field value on the stack.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_sub_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeff: &impl PreparedCoefficient<F>,
    src: &[u8],
) {
    check_pair::<F>("mul_sub_with", "dst", dst.len(), "src", src.len());
    let value = coeff.value();
    if value.is_zero() {
        return;
    }
    if value.is_one() {
        F::sub_assign(RawDispatch, dst, src);
        return;
    }
    if <F::Characteristic as crate::prime::PrimeIdentity>::CHARACTERISTIC == 2 {
        F::mul_add(RawDispatch, dst, coeff.repr(RawDispatch), src);
    } else {
        F::mul_add(RawDispatch, dst, &F::prepare(RawDispatch, value.neg()), src);
    }
}

/// `dst = coeff * src`, overwriting `dst`.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_into<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    check_pair::<F>("mul_into", "dst", dst.len(), "src", src.len());
    if coeff.is_zero() {
        dst.fill(0);
        return;
    }
    if coeff.is_one() {
        dst.copy_from_slice(src);
        return;
    }
    F::mul_into(RawDispatch, dst, &F::prepare(RawDispatch, coeff), src);
}

/// `dst = coeff * src`, reusing an already-prepared coefficient.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_into_with<F: FieldBuffer>(
    dst: &mut [u8],
    coeff: &impl PreparedCoefficient<F>,
    src: &[u8],
) {
    check_pair::<F>("mul_into_with", "dst", dst.len(), "src", src.len());
    let value = coeff.value();
    if value.is_zero() {
        dst.fill(0);
        return;
    }
    if value.is_one() {
        dst.copy_from_slice(src);
        return;
    }
    F::mul_into(RawDispatch, dst, coeff.repr(RawDispatch), src);
}

/// `dst *= coeff`, in place.
///
/// # Panics
/// Panics on a partial trailing element.
#[inline]
pub fn mul_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
    check_width::<F>("mul_assign", "dst", dst.len());
    if coeff.is_one() {
        return;
    }
    if coeff.is_zero() {
        dst.fill(0);
        return;
    }
    F::mul_assign(RawDispatch, dst, &F::prepare(RawDispatch, coeff));
}

/// `dst *= coeff`, reusing an already-prepared coefficient.
///
/// # Panics
/// Panics on a partial trailing element.
#[inline]
pub fn mul_assign_with<F: FieldBuffer>(dst: &mut [u8], coeff: &impl PreparedCoefficient<F>) {
    check_width::<F>("mul_assign_with", "dst", dst.len());
    let value = coeff.value();
    if value.is_one() {
        return;
    }
    if value.is_zero() {
        dst.fill(0);
        return;
    }
    F::mul_assign(RawDispatch, dst, coeff.repr(RawDispatch));
}

/// Elementwise product: `dst[i] = a[i] * b[i]`.
///
/// Both operands vary per lane, so there is no coefficient to prepare.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
pub fn mul_elementwise_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_pair::<F>("mul_elementwise_into", "dst", dst.len(), "a", a.len());
    check_pair::<F>("mul_elementwise_into", "dst", dst.len(), "b", b.len());
    F::mul_elementwise(RawDispatch, dst, a, b);
}

/// In-place elementwise product: `dst[i] *= src[i]`.
///
/// The two-slice spelling of [`mul_elementwise_into`]: the destination is also the
/// first operand, so consumers composing lane-parallel Horner steps update
/// their accumulator without a second output buffer.
///
/// # Panics
/// Panics on a length mismatch or a partial trailing element.
#[inline]
pub fn mul_elementwise_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("mul_elementwise_assign", "dst", dst.len(), "src", src.len());
    F::mul_elementwise_assign(RawDispatch, dst, src);
}

/// `dst[i] += value`, one field element broadcast across every lane.
///
/// The value is canonicalized once before dispatch, matching
/// [`mul_add`]'s treatment of its coefficient. Destination lanes holding
/// non-canonical prime-field words are canonicalized on load, exactly as in
/// [`add_assign`].
///
/// # Panics
/// Panics if `dst` holds a partial trailing element.
#[inline]
pub fn add_assign_scalar<F: FieldBuffer>(dst: &mut [u8], value: Elem<F>) {
    check_width::<F>("add_assign_scalar", "dst", dst.len());
    F::add_assign_scalar(RawDispatch, dst, &F::prepare(RawDispatch, value));
}

/// `dst[i] -= value`, one field element broadcast across every lane.
///
/// The value is canonicalized once before dispatch. Destination lanes
/// holding non-canonical prime-field words are canonicalized on load,
/// exactly as in [`sub_assign`].
///
/// # Panics
/// Panics if `dst` holds a partial trailing element.
#[inline]
pub fn sub_assign_scalar<F: FieldBuffer>(dst: &mut [u8], value: Elem<F>) {
    check_width::<F>("sub_assign_scalar", "dst", dst.len());
    F::sub_assign_scalar(RawDispatch, dst, &F::prepare(RawDispatch, value));
}

/// Fused lane-parallel Horner evaluation: evaluates the polynomial with packed
/// little-endian coefficients `coeffs` (low-degree first,
/// `c_0 + c_1*x + ... + c_{d}*x^d`) at every packed point in `points`, writing
/// the results into `dst`.
///
/// Equivalent to repeated `dst = dst * points + c_i` from high degree to low
/// degree, fused so point vectors and accumulators remain register-resident
/// across Horner steps. An empty `coeffs` slice writes canonical zero lanes;
/// empty `dst`/`points` slices are a no-op.
///
/// # Panics
/// Panics unless `dst` and `points` have equal whole-element byte lengths and
/// `coeffs` has a whole-element byte length.
#[inline]
pub fn horner_lanes_into<F: FieldBuffer>(dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
    check_pair::<F>(
        "horner_lanes_into",
        "dst",
        dst.len(),
        "points",
        points.len(),
    );
    check_width::<F>("horner_lanes_into", "coeffs", coeffs.len());
    if dst.is_empty() {
        return;
    }
    F::horner_lanes_into(RawDispatch, dst, points, coeffs);
}
