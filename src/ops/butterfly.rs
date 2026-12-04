//! The radix-2 DIT butterfly stage over paired row groups.
//!
//! One stage call replaces the separate multiply, add, and subtract over
//! the same rows: each `(low, high, twiddle)` triple becomes
//! `low' = low + twiddle * high` and
//! `high' = low - twiddle * high` in one pass. This is the shape a
//! multiplicative radix-2 NTT walks once per stage, so the row geometry is
//! stated as blocks instead of separate buffers.

use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, FieldBuffer};

use super::geometry::check_width;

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
