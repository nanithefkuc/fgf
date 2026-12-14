//! The collapsed dispatch contract behind byte-row operations.
//!
//! [`KernelDispatch`] is the field layer's unified declaration of what an
//! engine provides for one row: prepared coefficient conversion, zero-copy
//! coefficient/matrix/addressing providers ([`Coeffs`], [`Matrix`], [`RowAddr`]),
//! and single/multi-row/butterfly kernels parameterized by `const ACC: bool`
//! or `const SUB: bool`.
//!
//! [`FieldBuffer`] inherits [`KernelDispatch`], while `KernelDispatch` extends
//! nothing back over [`FieldBuffer`]. No `#[cfg]`-gated trait items exist.

use super::{Elem, Field, FieldBuffer};

/// Crate-private zero-sized call proof preventing downstream invocation of
/// raw unchecked dispatch entries.
#[derive(Clone, Copy)]
pub(crate) struct RawDispatch;

/// Direction selector for single-pair [`KernelDispatch::butterfly_assign`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ButterflyDir {
    /// Multiplicative decimation-in-time: `(u + t * v, u - t * v)`.
    Dit,
    /// Multiplicative decimation-in-frequency: `(u + v, t * (u - v))`.
    Dif,
    /// Characteristic-two additive forward: `lo ^= t * hi; hi ^= lo`.
    AdditiveForward,
    /// Characteristic-two additive inverse: `hi ^= lo; lo ^= t * hi`.
    AdditiveInverse,
}

/// Direction selector for staged [`KernelDispatch::butterfly_rows_assign`].
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Radix2Dir {
    /// Decimation-in-time stage.
    Dit,
    /// Decimation-in-frequency stage.
    Dif,
}

/// Zero-copy borrowed coefficient sequence for `scatter`, `gather`, and `butterfly_rows_assign`.
#[allow(dead_code)]
pub(crate) trait Coeffs<F: KernelDispatch> {
    /// Number of coefficients in this sequence.
    fn len(&self) -> usize;

    /// Returns the raw field element at `index`.
    fn value(&self, index: usize) -> Elem<F>;

    /// Borrows the prepared form at `index` if already prepared.
    #[inline]
    fn prepared(&self, _index: usize) -> Option<&F::Prepared> {
        None
    }

    /// Borrows the contiguous prepared slice when backed by prepared coefficients.
    #[inline]
    fn as_prepared_slice(&self) -> Option<&[F::Prepared]> {
        None
    }

    /// Borrows the contiguous element slice when backed by raw elements.
    #[inline]
    fn as_value_slice(&self) -> Option<&[Elem<F>]> {
        None
    }
}

impl<F: KernelDispatch> Coeffs<F> for &[Elem<F>] {
    #[inline]
    fn len(&self) -> usize {
        (*self).len()
    }

    #[inline]
    fn value(&self, index: usize) -> Elem<F> {
        self[index]
    }

    #[inline]
    fn as_value_slice(&self) -> Option<&[Elem<F>]> {
        Some(*self)
    }
}

/// Zero-copy borrowed `(sources × outputs)` coefficient matrix and source rows.
#[allow(dead_code)]
pub(crate) trait Matrix<F: KernelDispatch> {
    /// Number of source rows (`t` in `0..sources`).
    fn sources(&self) -> usize;

    /// Number of destination rows (`j` in `0..outputs`).
    fn outputs(&self) -> usize;

    /// Borrows source row `source` bytes (`row_len` bytes).
    fn source_bytes(&self, source: usize) -> &[u8];

    /// Field coefficient at `(source, output)`.
    fn coeff_value(&self, source: usize, output: usize) -> Elem<F>;

    /// Borrows prepared coefficient at `(source, output)` when available.
    #[inline]
    fn coeff_prepared(&self, _source: usize, _output: usize) -> Option<&F::Prepared> {
        None
    }
}

/// Zero-copy destination row addressing for contiguous or scattered rows.
#[allow(dead_code)]
pub(crate) trait RowAddr {
    /// Total number of destination rows (`j` in `0..len`).
    fn len(&self) -> usize;

    /// Byte offset of destination row `index`.
    fn row_start(&self, index: usize) -> usize;

    /// Contiguous row byte length if rows are tightly packed (`row_start(j) == j * row_len`).
    #[inline]
    fn contiguous_row_len(&self) -> Option<usize> {
        None
    }
}

/// Tightly packed contiguous rows: row `j` starts at `j * row_len`.
#[derive(Clone, Copy)]
pub(crate) struct ContiguousRows {
    pub(crate) count: usize,
    pub(crate) row_len: usize,
}

impl RowAddr for ContiguousRows {
    #[inline]
    fn len(&self) -> usize {
        self.count
    }

    #[inline]
    fn row_start(&self, index: usize) -> usize {
        index * self.row_len
    }

    #[inline]
    fn contiguous_row_len(&self) -> Option<usize> {
        Some(self.row_len)
    }
}

/// Scattered disjoint destination rows addressed by explicit byte starts.
#[derive(Clone, Copy)]
pub(crate) struct ScatteredRows<'a> {
    pub(crate) starts: &'a [usize],
}

impl RowAddr for ScatteredRows<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.starts.len()
    }

    #[inline]
    fn row_start(&self, index: usize) -> usize {
        self.starts[index]
    }
}

/// Zero-copy matrix provider wrapping `&[(&[Elem<F>], &[u8])]`.
#[derive(Clone, Copy)]
pub(crate) struct UnpreparedTerms<'a, F: Field> {
    pub(crate) terms: &'a [(&'a [Elem<F>], &'a [u8])],
}

impl<F: FieldBuffer> Matrix<F> for UnpreparedTerms<'_, F> {
    #[inline]
    fn sources(&self) -> usize {
        self.terms.len()
    }

    #[inline]
    fn outputs(&self) -> usize {
        self.terms.first().map_or(0, |(c, _)| c.len())
    }

    #[inline]
    fn source_bytes(&self, source: usize) -> &[u8] {
        self.terms[source].1
    }

    #[inline]
    fn coeff_value(&self, source: usize, output: usize) -> Elem<F> {
        self.terms[source].0[output]
    }
}

/// The unified per-field kernel dispatch contract.
pub(crate) trait KernelDispatch: Field {
    /// Backend-specific prepared coefficient representation.
    type Prepared: Clone + Send + Sync + core::fmt::Debug;

    /// Resolves `coeff` into this field backend's prepared form.
    fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared;

    /// Recovers the element from a prepared form.
    fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self>;

    /// Reports the serving [`simdispatch::Backend`] for this field.
    fn backend(_proof: RawDispatch) -> simdispatch::Backend;

    /// `dst += src`.
    fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]);

    /// `dst += src` over contiguous `row_len`-byte rows.
    fn add_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], row_len: usize);

    /// `dst -= src`.
    fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]);

    /// `dst = a - b`.
    fn sub_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]);

    /// `dst -= src` over contiguous `row_len`-byte rows.
    fn sub_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], row_len: usize);

    /// `dst += sum(region[off..off + dst.len()])`.
    fn add_gather_offsets(_proof: RawDispatch, region: &[u8], dst: &mut [u8], offsets: &[u32]);

    /// `dst += value` (`SUB == false`) or `dst -= value` (`SUB == true`) per lane.
    fn add_scalar<const SUB: bool>(_proof: RawDispatch, dst: &mut [u8], value: &Self::Prepared);

    /// `dst *= coeff`.
    fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared);

    /// `dst += coeff * src` (`ACC == true`) or `dst = coeff * src` (`ACC == false`).
    fn mul_row<const ACC: bool>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &Self::Prepared,
        src: &[u8],
    );

    /// `rows[j] += coeffs[j] * src` (`ACC == true`) or `rows[j] = coeffs[j] * src` (`ACC == false`).
    fn scatter<const ACC: bool, C: Coeffs<Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    );

    /// `dst += sum(coeffs[i] * srcs[i])` (`ACC == true`) or `dst = ...` (`ACC == false`).
    fn gather<const ACC: bool, C: Coeffs<Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &C,
        srcs: &[&[u8]],
    );

    /// Applies matrix terms into contiguous or scattered destination rows (`ACC == true/false`).
    fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
        _proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    );

    /// Fused matrix accumulation or overwrite (`ACC == true/false`) over independent destination slices.
    ///
    /// `coeffs` is source-major (`coeffs[s * dsts.len() + o]`).
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<const ACC: bool>(
        _proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// Lane-parallel Horner polynomial evaluation: `dst[i] = sum_j coeffs[j] * points[i]^j`.
    fn horner_lanes_into(_proof: RawDispatch, dst: &mut [u8], points: &[u8], coeffs: &[u8]);

    /// `dst[i] = a[i] * b[i]`.
    fn mul_elementwise_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]);

    /// `dst[i] *= src[i]`.
    fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]);

    /// Single-pair butterfly step over `(low, high)` in one pass.
    fn butterfly_assign(
        _proof: RawDispatch,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    );

    /// Staged radix-2 butterfly across paired `(low, high)` rows in one pass.
    fn butterfly_rows_assign<C: Coeffs<Self>>(
        _proof: RawDispatch,
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    );

    /// Returns whether every lane decodes to zero.
    fn is_zero(_proof: RawDispatch, row: &[u8]) -> bool;

    /// Returns whether corresponding lanes decode to equal values.
    fn is_equal(_proof: RawDispatch, left: &[u8], right: &[u8]) -> bool;

    /// Rewrites every lane in place to its canonical byte encoding.
    fn canonicalize_assign(_proof: RawDispatch, dst: &mut [u8]);
}
