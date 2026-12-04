//! Additive radix-2 butterflies over characteristic-two fields.
//!
//! One butterfly step rewrites two lanes `(u, v)` held in `(low, high)`
//! around one coefficient. The forward direction mixes the coefficient
//! product of the high lane into the low lane and then crosses the low
//! result into the high lane; the inverse direction undoes the same
//! crossing with the same coefficient. Addition is XOR throughout, so
//! applying the inverse after the forward step with the same coefficient
//! recovers the original `(u, v)` values. The round trip is byte-exact
//! for canonical inputs; on a flat field whose elements do not fill
//! their byte lanes, the entries write canonical lanes for any accepted
//! input, so a noncanonical input lane never leaks its padding bits
//! into the result.
//!
//! Every entry composes the single-row operations — the same
//! [`mul_add`](super::mul_add) a caller writes by hand, with its zero
//! and unit coefficient shortcuts, and the crossing
//! [`add_assign`](super::add_assign) — so each step runs the host
//! backend's vector kernels with no allocation and no scratch beyond
//! what a single-row operation already uses.
//!
//! # Examples
//!
//! The forward step followed by the inverse step round-trips over any
//! coefficient; here over GF(2^8) with the AES polynomial and
//! `c = 0x07`:
//!
//! ```
//! use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
//! type F = FiniteField<2, 8, Polynomial<AES>>;
//!
//! let mut low = [0x53u8];
//! let mut high = [0xCAu8];
//! let (u, v) = (low[0], high[0]);
//! let c = Elem::<F>::from_raw(0x07);
//!
//! ops::butterfly_additive_forward_assign::<F>(&mut low, &mut high, c);
//! assert_ne!(low, [u]);
//! ops::butterfly_additive_inverse_assign::<F>(&mut low, &mut high, c);
//! assert_eq!(low[0], u);
//! assert_eq!(high[0], v);
//! ```
//!
//! A unit coefficient exchanges the lane roles: the forward step maps
//! `(u, v)` to `(u ^ v, u)`. A coefficient prepared once with
//! [`Coeff`](super::Coeff) serves the `_with` entries, and the prepared
//! forward and inverse steps round-trip the same way:
//!
//! ```
//! use fgf::{Elem, FiniteField, binary::{AES, Polynomial}, ops};
//! type F = FiniteField<2, 8, Polynomial<AES>>;
//!
//! let coeff = ops::Coeff::<F>::new(Elem::<F>::from_raw(0x07));
//! let mut low = [0x53u8];
//! let mut high = [0xCAu8];
//!
//! ops::butterfly_additive_forward_assign_with::<F>(&mut low, &mut high, &coeff);
//! assert_eq!(low[0], 0x13); // u ^ c·v over the AES field
//! assert_eq!(high[0], 0xD9);
//!
//! ops::butterfly_additive_inverse_assign_with::<F>(&mut low, &mut high, &coeff);
//! assert_eq!(low[0], 0x53);
//! assert_eq!(high[0], 0xCA);
//! ```

use crate::field::binary::BinaryField;
use crate::field::{Elem, FieldBuffer};

use super::coefficient::PreparedCoefficient;
use super::geometry::check_pair;

/// Forward butterfly step over characteristic two.
///
/// With old lanes `(u, v)` in `(low, high)` and coefficient `c`, the step
/// writes `low ← u + c·v` and then `high ← v + low`, addition being XOR:
///
/// ```text
/// low  ← u ⊕ c·v
/// high ← v ⊕ low
/// ```
///
/// The crossing uses the updated low lane, so the high lane holds
/// `u ⊕ (c + 1)·v` when the step returns. A zero coefficient skips only
/// the product, still crossing: `low ← u`, `high ← v ⊕ u`. A unit
/// coefficient computes the plain cross: `low ← u ⊕ v`, `high ← v ⊕ u ⊕ v
/// = u`. Applying [`butterfly_additive_inverse_assign`] with the same
/// coefficient afterwards recovers the original `(u, v)` values.
///
/// Both output lanes are canonical; on a layout with padding bits a
/// noncanonical input lane is normalized on output. See the
/// [module documentation](crate::ops) for the byte-exactness contract.
///
/// # Panics
/// Panics if the buffers differ in length or hold a partial trailing
/// element; nothing is written before the geometry is checked.
#[inline]
pub fn butterfly_additive_forward_assign<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coeff: Elem<F>,
) {
    check_pair::<F>(
        "butterfly_additive_forward_assign",
        "low",
        low.len(),
        "high",
        high.len(),
    );
    super::mul_add::<F>(low, coeff, high);
    super::add_assign::<F>(high, low);
    canonicalize_lanes::<F>(low, high);
}

/// Forward butterfly step, reusing an already-prepared coefficient.
///
/// Same lanes and result as [`butterfly_additive_forward_assign`]; the
/// coefficient arrives prepared, so repeated calls across many lane
/// pairs resolve the backend form once. Preparation is still hoisted
/// further out with [`Coeff`](super::Coeff): build it once and pass the
/// same `&Coeff` to every call.
///
/// Both output lanes are canonical; on a layout with padding bits a
/// noncanonical input lane is normalized on output. See the
/// [module documentation](crate::ops) for the byte-exactness contract.
///
/// # Panics
/// Panics if the buffers differ in length or hold a partial trailing
/// element; nothing is written before the geometry is checked.
#[inline]
pub fn butterfly_additive_forward_assign_with<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coeff: &impl PreparedCoefficient<F>,
) {
    check_pair::<F>(
        "butterfly_additive_forward_assign_with",
        "low",
        low.len(),
        "high",
        high.len(),
    );
    super::mul_add_with::<F>(low, coeff, high);
    super::add_assign::<F>(high, low);
    canonicalize_lanes::<F>(low, high);
}

/// Inverse butterfly step over characteristic two.
///
/// With old lanes `(u, v)` in `(low, high)` and coefficient `c`, the
/// step writes `high ← v + u` and then `low ← u + c·high`, addition
/// being XOR:
///
/// ```text
/// high ← v ⊕ u
/// low  ← u ⊕ c·high
/// ```
///
/// The crossing uses the updated high lane, so the low lane holds
/// `u ⊕ c·(v ⊕ u)` when the step returns. A zero coefficient skips only
/// the product, still crossing: `high ← v ⊕ u`, `low ← u`. A unit
/// coefficient is its own inverse partner: applying
/// [`butterfly_additive_forward_assign`] with the same coefficient
/// afterwards, or before, recovers the original `(u, v)` values.
///
/// Both output lanes are canonical; on a layout with padding bits a
/// noncanonical input lane is normalized on output. See the
/// [module documentation](crate::ops) for the byte-exactness contract.
///
/// # Panics
/// Panics if the buffers differ in length or hold a partial trailing
/// element; nothing is written before the geometry is checked.
#[inline]
pub fn butterfly_additive_inverse_assign<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coeff: Elem<F>,
) {
    check_pair::<F>(
        "butterfly_additive_inverse_assign",
        "low",
        low.len(),
        "high",
        high.len(),
    );
    super::add_assign::<F>(high, low);
    super::mul_add::<F>(low, coeff, high);
    canonicalize_lanes::<F>(low, high);
}

/// Inverse butterfly step, reusing an already-prepared coefficient.
///
/// Same lanes and result as [`butterfly_additive_inverse_assign`]; the
/// coefficient arrives prepared, so repeated calls across many lane
/// pairs resolve the backend form once.
///
/// Both output lanes are canonical; on a layout with padding bits a
/// noncanonical input lane is normalized on output. See the
/// [module documentation](crate::ops) for the byte-exactness contract.
///
/// # Panics
/// Panics if the buffers differ in length or hold a partial trailing
/// element; nothing is written before the geometry is checked.
#[inline]
pub fn butterfly_additive_inverse_assign_with<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coeff: &impl PreparedCoefficient<F>,
) {
    check_pair::<F>(
        "butterfly_additive_inverse_assign_with",
        "low",
        low.len(),
        "high",
        high.len(),
    );
    super::add_assign::<F>(high, low);
    super::mul_add_with::<F>(low, coeff, high);
    canonicalize_lanes::<F>(low, high);
}

/// Canonicalizes both lanes when the layout pads its byte lanes.
///
/// A no-op on full-width binary fields, where XOR already preserves
/// canonical bytes.
#[inline]
fn canonicalize_lanes<F: FieldBuffer>(low: &mut [u8], high: &mut [u8]) {
    if F::STORAGE_BITS != F::DEGREE {
        super::canonicalize_assign::<F>(low);
        super::canonicalize_assign::<F>(high);
    }
}
