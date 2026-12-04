//! Butterfly steps over paired rows: additive characteristic-two
//! butterflies and multiplicative radix-2 DIT stages over any
//! [`FieldBuffer`](crate::FieldBuffer).
//!
//! The additive butterflies work over characteristic-two fields. One
//! butterfly step rewrites two lanes `(u, v)` held in `(low, high)`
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
//! The additive entries compose the single-row operations — the same
//! [`mul_add`](super::mul_add) a caller writes by hand, with its zero
//! and unit coefficient shortcuts, and the crossing
//! [`add_assign`](super::add_assign) — so each step runs the host
//! backend's vector kernels with no allocation and no scratch beyond
//! what a single-row operation already uses.
//!
//! The multiplicative DIT stages dispatch differently: where the host
//! backend offers a fused stage kernel for the field family, a stage
//! call goes directly to it rather than composing single-row
//! operations. One stage call replaces the separate multiply, add, and
//! subtract over the same rows: each `(low, high, twiddle)` triple
//! becomes `low' = low + twiddle * high` and
//! `high' = low - twiddle * high` in one pass, the shape a
//! multiplicative radix-2 NTT walks once per stage, so the row geometry
//! is stated as blocks instead of separate buffers.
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
use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, FieldBuffer};

use super::coefficient::PreparedCoefficient;
use super::geometry::{check_pair, check_width};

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

/// One radix-2 DIT butterfly stage over paired row groups.
///
/// `rows` holds whole blocks of `2 * half` contiguous `row_len`-byte rows,
/// where `half = twiddles.len()`: `half` low rows followed by `half` high
/// rows. For every block and every `j` in `0..half`, low row `j` becomes
/// `low[j] + twiddles[j] * high[j]` and high row `j` becomes
/// `low[j] - twiddles[j] * high[j]`, all in the field.
///
/// Every raw lane bit pattern [`FieldBuffer::decode`](crate::FieldBuffer::decode)
/// accepts is legal in `rows`, and every written lane is canonical — zero
/// and unit twiddles included, so a stage over raw inputs needs no
/// canonicalization pre-pass. Validation precedes any write: a rejected
/// call leaves `rows` unchanged, and an empty `rows` slice is a valid
/// no-op.
///
/// ```
/// use fgf::{Elem, FiniteField, ops, prime::Residue};
///
/// type F = FiniteField<1_000_000_007, 1, Residue>;
/// // One block of two rows: `low + t * high` and `low - t * high`.
/// let mut rows = [
///     1u8, 0, 0, 0, // low row, one lane
///     3, 0, 0, 0,   // high row
/// ];
/// let twiddles = [Elem::<F>::from_raw(2)];
/// ops::butterfly_dit_stage::<F>(&mut rows, 4, &twiddles);
/// assert_eq!(&rows[..4], &7u32.to_le_bytes()); // 1 + 2 * 3
/// assert_eq!(&rows[4..], &1_000_000_002u32.to_le_bytes()); // 1 - 2 * 3
/// ```
///
/// # Panics
///
/// Panics if `row_len` is zero or not a whole number of field elements, if
/// `twiddles` is empty, if the block byte length `2 * twiddles.len() *
/// row_len` overflows, or if `rows.len()` is not a whole number of blocks.
#[inline]
pub fn butterfly_dit_stage<F: FieldBuffer>(rows: &mut [u8], row_len: usize, twiddles: &[Elem<F>]) {
    check_stage_geometry::<F>("butterfly_dit_stage", rows.len(), row_len, twiddles.len());
    F::butterfly_dit_stage(RawDispatch, rows, row_len, twiddles);
}

/// [`butterfly_dit_stage`](crate::ops::butterfly_dit_stage) over
/// already-prepared coefficients.
///
/// The prepared view carries the host backend's form of each twiddle, so a
/// stage loop over many blocks hoists the per-twiddle preparation out of
/// every call. The geometry, raw-input, and canonicalization contract is
/// the unprepared call's, with `twiddles` naming the prepared form.
///
/// # Panics
///
/// Panics under the same conditions as
/// [`butterfly_dit_stage`](crate::ops::butterfly_dit_stage).
#[cfg(feature = "alloc")]
#[inline]
pub fn butterfly_dit_stage_with<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    twiddles: super::CoeffVecRef<'_, F>,
) {
    check_stage_geometry::<F>(
        "butterfly_dit_stage_with",
        rows.len(),
        row_len,
        twiddles.len(),
    );
    F::butterfly_dit_stage_with(RawDispatch, rows, row_len, twiddles.prepared);
}

/// Asserts the stage geometry: a positive whole-lane row width, a nonempty
/// twiddle table, and a whole number of `2 * half`-row blocks. `op` names
/// the operation in every panic message.
fn check_stage_geometry<F: FieldBuffer>(op: &str, rows_len: usize, row_width: usize, half: usize) {
    assert!(
        row_width > 0,
        "{op}: row_len is 0, but a stage row holds at least one {} element",
        F::NAME
    );
    check_width::<F>(op, "row_len", row_width);
    assert!(
        half > 0,
        "{op}: twiddles is empty, but a stage pairs every block row with one twiddle"
    );
    let block_bytes = half
        .checked_mul(row_width)
        .and_then(|half_bytes| half_bytes.checked_mul(2))
        .unwrap_or_else(|| {
            panic!(
                "{op}: the block byte length of {half} twiddle \
                 rows of {row_width} bytes overflows usize"
            )
        });
    assert!(
        rows_len.is_multiple_of(block_bytes),
        "{op}: rows of {rows_len} bytes is not a whole number of \
         {block_bytes}-byte blocks of {} elements",
        F::NAME
    );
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
