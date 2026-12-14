//! Fused single-pass butterfly operations over paired row buffers.
//!
//! All twelve entries operate in place over two equal-length `&mut [u8]`
//! buffers (`lo` and `hi`), encoding canonical little-endian lanes to both
//! outputs for every accepted input and every twiddle (`0` and `1` included),
//! with zero heap allocation and zero temporary row buffers.
//!
//! - **Multiplicative DIT** (`butterfly_dit_*`):
//!   `(a, b) -> (a + w*b, a - w*b)`
//! - **Multiplicative DIF** (`butterfly_dif_*`):
//!   `(a, b) -> (a + b, w*(a - b))`
//! - **Characteristic-two additive forward** (`butterfly_additive_forward_*`):
//!   `u = a + w*b`, `v = u + b` (`(lo, hi) = (u, v)`)
//! - **Characteristic-two additive inverse** (`butterfly_additive_inverse_*`):
//!   `b = u + v`, `a = u + w*(u + v)` (`(lo, hi) = (a, b)`)
//!
//! # Examples
//!
//! Multiplicative DIT over [`Mersenne31`](crate::prime::Mersenne31) and
//! additive forward/inverse round-trip over [`Aes8`](crate::binary::Aes8):
//!
//! ```
//! use fgf::{Elem, binary::Aes8, ops, prime::Mersenne31};
//!
//! let mut lo = 1u32.to_le_bytes();
//! let mut hi = 3u32.to_le_bytes();
//! let w = Elem::<Mersenne31>::from_raw(2);
//! ops::butterfly_dit_assign::<Mersenne31>(&mut lo, &mut hi, w);
//! assert_eq!(u32::from_le_bytes(lo), 7);          // 1 + 2*3
//! assert_eq!(u32::from_le_bytes(hi), 0x7FFF_FFFA); // 1 - 2*3 mod (2^31 - 1)
//!
//! let mut alo = [0x53u8];
//! let mut ahi = [0xCAu8];
//! let c = Elem::<Aes8>::from_raw(0x07);
//! ops::butterfly_additive_forward_assign::<Aes8>(&mut alo, &mut ahi, c);
//! ops::butterfly_additive_inverse_assign::<Aes8>(&mut alo, &mut ahi, c);
//! assert_eq!(alo, [0x53]);
//! assert_eq!(ahi, [0xCA]);
//! ```

use crate::binary::BinaryField;
use crate::field::dispatch::{ButterflyDir, Radix2Dir, RawDispatch};
use crate::field::{Elem, FieldBuffer};

use super::coefficient::PreparedCoefficient;
use super::geometry::{check_pair, check_width};

/// Multiplicative radix-2 decimation-in-time butterfly over `(lo, hi)`:
/// `(a, b) -> (a + twiddle * b, a - twiddle * b)`.
///
/// Writes canonical lanes to both `lo` and `hi` for every decodable input,
/// including when `twiddle` is zero or one.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_dit_assign<F: FieldBuffer>(lo: &mut [u8], hi: &mut [u8], twiddle: Elem<F>) {
    check_pair::<F>("butterfly_dit_assign", "lo", lo.len(), "hi", hi.len());
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::Dit,
        &F::prepare(RawDispatch, twiddle),
    );
}

/// [`butterfly_dit_assign`] using an already-prepared twiddle coefficient.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_dit_assign_with<F: FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    twiddle: &impl PreparedCoefficient<F>,
) {
    check_pair::<F>("butterfly_dit_assign_with", "lo", lo.len(), "hi", hi.len());
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::Dit,
        twiddle.repr(RawDispatch),
    );
}

/// Row-batched multiplicative DIT butterfly over paired `row_len`-byte rows:
/// for each `j` in `0..twiddles.len()`, pairs `lo[j]` and `hi[j]` with
/// `twiddles[j]`.
///
/// An empty `twiddles` slice with empty `lo`/`hi` and valid nonzero `row_len`
/// is a valid no-op.
///
/// # Panics
/// Panics if `row_len == 0`, if `row_len` is not a whole number of `F` elements,
/// if `lo.len() != hi.len()`, if `twiddles.len() * row_len` overflows `usize`,
/// or if `lo.len() != twiddles.len() * row_len`. Validation runs before any write.
#[inline]
pub fn butterfly_dit_assign_rows<F: FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    row_len: usize,
    twiddles: &[Elem<F>],
) {
    check_rows_geometry::<F>(
        "butterfly_dit_assign_rows",
        lo.len(),
        hi.len(),
        row_len,
        twiddles.len(),
    );
    F::butterfly_rows_assign(RawDispatch, lo, hi, row_len, Radix2Dir::Dit, &twiddles);
}

/// [`butterfly_dit_assign_rows`] using already-prepared twiddle coefficients.
///
/// # Panics
/// Panics under the same geometry preconditions as [`butterfly_dit_assign_rows`].
#[cfg(feature = "alloc")]
#[inline]
pub fn butterfly_dit_assign_rows_with<F: FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    row_len: usize,
    twiddles: super::CoeffVecRef<'_, F>,
) {
    check_rows_geometry::<F>(
        "butterfly_dit_assign_rows_with",
        lo.len(),
        hi.len(),
        row_len,
        twiddles.len(),
    );
    F::butterfly_rows_assign(RawDispatch, lo, hi, row_len, Radix2Dir::Dit, &twiddles);
}

/// Multiplicative radix-2 decimation-in-frequency butterfly over `(lo, hi)`:
/// `(a, b) -> (a + b, twiddle * (a - b))`.
///
/// Writes canonical lanes to both `lo` and `hi` for every decodable input,
/// including when `twiddle` is zero or one.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_dif_assign<F: FieldBuffer>(lo: &mut [u8], hi: &mut [u8], twiddle: Elem<F>) {
    check_pair::<F>("butterfly_dif_assign", "lo", lo.len(), "hi", hi.len());
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::Dif,
        &F::prepare(RawDispatch, twiddle),
    );
}

/// [`butterfly_dif_assign`] using an already-prepared twiddle coefficient.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_dif_assign_with<F: FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    twiddle: &impl PreparedCoefficient<F>,
) {
    check_pair::<F>("butterfly_dif_assign_with", "lo", lo.len(), "hi", hi.len());
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::Dif,
        twiddle.repr(RawDispatch),
    );
}

/// Row-batched multiplicative DIF butterfly over paired `row_len`-byte rows:
/// for each `j` in `0..twiddles.len()`, pairs `lo[j]` and `hi[j]` with
/// `twiddles[j]`.
///
/// An empty `twiddles` slice with empty `lo`/`hi` and valid nonzero `row_len`
/// is a valid no-op.
///
/// # Panics
/// Panics if `row_len == 0`, if `row_len` is not a whole number of `F` elements,
/// if `lo.len() != hi.len()`, if `twiddles.len() * row_len` overflows `usize`,
/// or if `lo.len() != twiddles.len() * row_len`. Validation runs before any write.
#[inline]
pub fn butterfly_dif_assign_rows<F: FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    row_len: usize,
    twiddles: &[Elem<F>],
) {
    check_rows_geometry::<F>(
        "butterfly_dif_assign_rows",
        lo.len(),
        hi.len(),
        row_len,
        twiddles.len(),
    );
    F::butterfly_rows_assign(RawDispatch, lo, hi, row_len, Radix2Dir::Dif, &twiddles);
}

/// [`butterfly_dif_assign_rows`] using already-prepared twiddle coefficients.
///
/// # Panics
/// Panics under the same geometry preconditions as [`butterfly_dif_assign_rows`].
#[cfg(feature = "alloc")]
#[inline]
pub fn butterfly_dif_assign_rows_with<F: FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    row_len: usize,
    twiddles: super::CoeffVecRef<'_, F>,
) {
    check_rows_geometry::<F>(
        "butterfly_dif_assign_rows_with",
        lo.len(),
        hi.len(),
        row_len,
        twiddles.len(),
    );
    F::butterfly_rows_assign(RawDispatch, lo, hi, row_len, Radix2Dir::Dif, &twiddles);
}

/// Forward additive butterfly step over characteristic two:
/// `u = a + twiddle * b`, `v = u + b`, writing `(u, v)` to `(lo, hi)`.
///
/// Both output lanes are canonical; on a layout with padding bits a
/// noncanonical input lane is zero-padded on output.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_additive_forward_assign<F: BinaryField + FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    twiddle: Elem<F>,
) {
    check_pair::<F>(
        "butterfly_additive_forward_assign",
        "lo",
        lo.len(),
        "hi",
        hi.len(),
    );
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::AdditiveForward,
        &F::prepare(RawDispatch, twiddle),
    );
}

/// [`butterfly_additive_forward_assign`] using an already-prepared twiddle coefficient.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_additive_forward_assign_with<F: BinaryField + FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    twiddle: &impl PreparedCoefficient<F>,
) {
    check_pair::<F>(
        "butterfly_additive_forward_assign_with",
        "lo",
        lo.len(),
        "hi",
        hi.len(),
    );
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::AdditiveForward,
        twiddle.repr(RawDispatch),
    );
}

/// Inverse additive butterfly step over characteristic two (paired with the
/// same forward `twiddle`): `b = u + v`, `a = u + twiddle * (u + v)`,
/// writing `(a, b)` to `(lo, hi)`.
///
/// Both output lanes are canonical; on a layout with padding bits a
/// noncanonical input lane is zero-padded on output.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_additive_inverse_assign<F: BinaryField + FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    twiddle: Elem<F>,
) {
    check_pair::<F>(
        "butterfly_additive_inverse_assign",
        "lo",
        lo.len(),
        "hi",
        hi.len(),
    );
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::AdditiveInverse,
        &F::prepare(RawDispatch, twiddle),
    );
}

/// [`butterfly_additive_inverse_assign`] using an already-prepared twiddle coefficient.
///
/// # Panics
/// Panics if `lo` and `hi` differ in length or hold a partial trailing
/// element; nothing is written before geometry validation.
#[inline]
pub fn butterfly_additive_inverse_assign_with<F: BinaryField + FieldBuffer>(
    lo: &mut [u8],
    hi: &mut [u8],
    twiddle: &impl PreparedCoefficient<F>,
) {
    check_pair::<F>(
        "butterfly_additive_inverse_assign_with",
        "lo",
        lo.len(),
        "hi",
        hi.len(),
    );
    F::butterfly_assign(
        RawDispatch,
        lo,
        hi,
        ButterflyDir::AdditiveInverse,
        twiddle.repr(RawDispatch),
    );
}

/// Validates row-batched butterfly geometry before any buffer write.
fn check_rows_geometry<F: FieldBuffer>(
    op: &str,
    lo_len: usize,
    hi_len: usize,
    row_len: usize,
    twiddle_count: usize,
) {
    assert!(
        row_len > 0,
        "{op}: row_len is 0, but a butterfly row holds at least one {} element",
        F::NAME
    );
    check_width::<F>(op, "row_len", row_len);
    check_pair::<F>(op, "lo", lo_len, "hi", hi_len);
    let expected = twiddle_count.checked_mul(row_len).unwrap_or_else(|| {
        panic!("{op}: byte length for {twiddle_count} twiddles of {row_len} bytes overflows usize")
    });
    assert_eq!(
        lo_len,
        expected,
        "{op}: lo and hi of {lo_len} bytes do not match {twiddle_count} rows of {row_len} bytes ({expected} bytes) for {}",
        F::NAME
    );
}
