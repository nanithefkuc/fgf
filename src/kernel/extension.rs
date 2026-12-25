//! Kernel dispatch for extension rows, routed by storage.
//!
//! One `KernelDispatch` implementation covers every extension row with a
//! byte form; each entry forwards to the row's storage through the field
//! layer's `StorageDispatch` contract. The storage decides the prepared
//! coefficient and the arms a row can reach:
//!
//! - `Packed<u16>`, `Packed<u32>`, and `Packed<u64>` rows run the tower
//!   dispatch in [`super::tower`], whose vector arms serve the rows
//!   structurally equal to a shipped Rijndael or Fan-Paar instance and whose
//!   portable arm serves every other row.
//! - `Packed<u8>` rows matching Fan-Paar use byte-scale tables; other
//!   rows use typed scalar multiplication. Both use XOR addition.
//! - `Components` rows structurally equal to the shipped prime extension run
//!   the QM31 kernels in [`super::quad_mersenne31`]; every other component
//!   row runs the portable [`prime`] path.
//!
//! A row outside the shipped instances reports [`Backend::Scalar`], no
//! vector elementwise capability, and a zero vector-elementwise threshold.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::field::binary::byte::ScaleTable;
use crate::field::binary::tower::FanPaar8Field;
use crate::field::dispatch::{KernelDispatch, RawDispatch};
use crate::field::extension::pinned::{self, Instance};
use crate::field::extension::storage::{StorageBuffer, StorageDispatch, StorageRepr, StorageRow};
use crate::field::extension::{Components, Extension, ExtensionSpec, ExtensionStorage, Packed};
use crate::field::finite_field::FiniteField;
use crate::field::quad_mersenne31::QuadMersenne31;
use crate::field::{Elem, Field, FieldBuffer};
use crate::kernel::tables::fp_scale_table;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::tables::fp_scale_table_entry;
use crate::kernel::{Backend, Gf8Strategy, gf8, gf8_strategy, prime, quad_mersenne31, scalar};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::{x86, x86_v2_token, x86_v3_token};

/// The storage of an extension row over `S`.
type StorageOf<S, const D: usize> = <S as ExtensionSpec<D>>::Storage;

impl<const P: u64, const N: u32, const D: usize, S: ExtensionSpec<D>> KernelDispatch
    for FiniteField<P, N, Extension<S, D>>
where
    S::Storage: StorageBuffer<S::Base, D>,
{
    type Prepared = <StorageOf<S, D> as StorageDispatch<S::Base, D>>::Prepared;

    #[inline]
    fn backend(_proof: RawDispatch) -> Backend {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::backend::<Self>(RawDispatch)
    }

    // Always-inline exposes the storage's preparation entry to the caller, so
    // a constant coefficient's preparation is hoisted out of steady-state row
    // loops instead of re-derived per call. Whether the storage's own body
    // inlines further is that storage's hint.
    #[inline(always)]
    fn prepare(proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::prepare::<Self>(proof, coeff)
    }

    #[inline]
    fn prepared_coeff(proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::prepared_coeff::<Self>(proof, prepared)
    }

    #[inline]
    fn add_assign(proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::add_assign::<Self>(proof, dst, src);
    }

    #[inline]
    fn add_gather_offsets(proof: RawDispatch, region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::add_gather_offsets::<Self>(
            proof, region, dst, offsets,
        );
    }

    #[inline]
    fn add_gather_slices(proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::add_gather_slices::<Self>(
            proof, dst, srcs,
        );
    }

    #[inline]
    fn sub_gather_slices(proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::sub_gather_slices::<Self>(
            proof, dst, srcs,
        );
    }

    #[inline]
    fn sub_gather_offsets(proof: RawDispatch, region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::sub_gather_offsets::<Self>(
            proof, region, dst, offsets,
        );
    }

    #[inline]
    fn sub_assign(proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::sub_assign::<Self>(proof, dst, src);
    }

    #[inline]
    fn sub_into(proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::sub_into::<Self>(proof, dst, a, b);
    }

    #[inline]
    fn add_assign_rows(proof: RawDispatch, dst: &mut [u8], src: &[u8], row_len: usize) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::add_assign_rows::<Self>(
            proof, dst, src, row_len,
        );
    }

    #[inline]
    fn sub_assign_rows(proof: RawDispatch, dst: &mut [u8], src: &[u8], row_len: usize) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::sub_assign_rows::<Self>(
            proof, dst, src, row_len,
        );
    }

    #[inline]
    fn mul_add(proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add::<Self>(proof, dst, coeff, src);
    }

    #[inline]
    fn mul_into(proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into::<Self>(proof, dst, coeff, src);
    }

    #[inline]
    fn mul_assign(proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_assign::<Self>(proof, dst, coeff);
    }

    #[inline]
    fn mul_add_scatter(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<Self>],
        src: &[u8],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_scatter::<Self>(
            proof, rows, row_len, coeffs, src,
        );
    }

    #[inline]
    fn mul_into_scatter(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<Self>],
        src: &[u8],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_scatter::<Self>(
            proof, rows, row_len, coeffs, src,
        );
    }

    #[inline]
    fn mul_add_gather(proof: RawDispatch, dst: &mut [u8], coeffs: &[Elem<Self>], srcs: &[&[u8]]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_gather::<Self>(
            proof, dst, coeffs, srcs,
        );
    }

    #[inline]
    fn mul_into_gather(proof: RawDispatch, dst: &mut [u8], coeffs: &[Elem<Self>], srcs: &[&[u8]]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_gather::<Self>(
            proof, dst, coeffs, srcs,
        );
    }

    #[inline]
    fn mul_add_matrix(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<Self>], &[u8])],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_matrix::<Self>(
            proof, rows, row_len, nrows, terms,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_scatter_with(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Self::Prepared],
        src: &[u8],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_scatter_with::<Self>(
            proof, rows, row_len, coeffs, src,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_scatter_plan(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        src: &[u8],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_scatter_plan::<Self>(
            proof, rows, row_len, values, coeffs, src,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_gather_with(
        proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_gather_with::<Self>(
            proof, dst, coeffs, srcs,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_gather_plan(
        proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_gather_plan::<Self>(
            proof, dst, values, coeffs, srcs,
        );
    }

    #[cfg(any(feature = "alloc", test))]
    #[inline]
    fn mul_into_gather_with(
        proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_gather_with::<Self>(
            proof, dst, coeffs, srcs,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_into_gather_plan(
        proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_gather_plan::<Self>(
            proof, dst, values, coeffs, srcs,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_matrix_plan(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_matrix_plan::<Self>(
            proof, rows, row_len, nrows, values, coeffs, srcs,
        );
    }

    #[inline]
    fn mul_into_matrix(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<Self>], &[u8])],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_matrix::<Self>(
            proof, rows, row_len, nrows, terms,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_into_matrix_plan(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_matrix_plan::<Self>(
            proof, rows, row_len, nrows, values, coeffs, srcs,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_matrix_rows_plan(
        proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_matrix_rows_plan::<Self>(
            proof, dsts, values, coeffs, srcs,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_into_matrix_rows_plan(
        proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_matrix_rows_plan::<Self>(
            proof, dsts, values, coeffs, srcs,
        );
    }

    #[inline]
    fn mul_add_matrix_at(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<Self>], &[u8])],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_matrix_at::<Self>(
            proof, dst, row_len, row_starts, terms,
        );
    }

    #[inline]
    fn mul_add_matrix_at_rows(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<Self>], &[u8])],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_matrix_at_rows::<Self>(
            proof, dst, row_len, row_starts, terms,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_add_matrix_at_plan(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_add_matrix_at_plan::<Self>(
            proof, dst, row_len, row_starts, values, coeffs, srcs,
        );
    }

    #[inline]
    fn mul_into_matrix_at(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<Self>], &[u8])],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_matrix_at::<Self>(
            proof, dst, row_len, row_starts, terms,
        );
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn mul_into_matrix_at_plan(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        values: &[Elem<Self>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_into_matrix_at_plan::<Self>(
            proof, dst, row_len, row_starts, values, coeffs, srcs,
        );
    }

    #[inline]
    fn mul_elementwise(proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_elementwise::<Self>(proof, dst, a, b);
    }

    #[inline]
    fn mul_elementwise_assign(proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::mul_elementwise_assign::<Self>(
            proof, dst, src,
        );
    }

    #[inline]
    fn inv_into(proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::inv_into::<Self>(proof, dst, src);
    }

    #[inline]
    fn inv_assign(proof: RawDispatch, dst: &mut [u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::inv_assign::<Self>(proof, dst);
    }

    #[inline]
    fn div_elementwise_into(proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::div_elementwise_into::<Self>(
            proof, dst, a, b,
        );
    }

    #[inline]
    fn div_elementwise_assign(proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::div_elementwise_assign::<Self>(
            proof, dst, src,
        );
    }

    #[inline]
    fn dot_product(proof: RawDispatch, a: &[u8], b: &[u8]) -> Elem<Self> {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::dot_product::<Self>(proof, a, b)
    }

    #[inline]
    fn horner_lanes_into(proof: RawDispatch, dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::horner_lanes_into::<Self>(
            proof, dst, points, coeffs,
        );
    }

    #[inline]
    fn add_assign_scalar(proof: RawDispatch, dst: &mut [u8], value: &Self::Prepared) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::add_assign_scalar::<Self>(
            proof, dst, value,
        );
    }

    #[inline]
    fn sub_assign_scalar(proof: RawDispatch, dst: &mut [u8], value: &Self::Prepared) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::sub_assign_scalar::<Self>(
            proof, dst, value,
        );
    }

    #[inline]
    fn butterfly_dit_stage(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Elem<Self>],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::butterfly_dit_stage::<Self>(
            proof, rows, row_len, twiddles,
        );
    }

    #[inline]
    #[cfg(feature = "alloc")]
    fn butterfly_dit_stage_with(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Self::Prepared],
    ) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::butterfly_dit_stage_with::<Self>(
            proof, rows, row_len, twiddles,
        );
    }

    #[inline]
    fn is_zero(proof: RawDispatch, row: &[u8]) -> bool {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::is_zero::<Self>(proof, row)
    }

    #[inline]
    fn is_equal(proof: RawDispatch, left: &[u8], right: &[u8]) -> bool {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::is_equal::<Self>(proof, left, right)
    }

    #[inline]
    fn canonicalize_assign(proof: RawDispatch, dst: &mut [u8]) {
        <StorageOf<S, D> as StorageDispatch<S::Base, D>>::canonicalize_assign::<Self>(proof, dst);
    }
}

// ---------------------------------------------------------------------------
// One-byte packed rows
// ---------------------------------------------------------------------------

/// Whether the row has the shipped Fan-Paar byte presentation.
#[inline]
const fn is_fan_paar_byte<F: Field>() -> bool {
    matches!(
        const { pinned::instance(F::DESCRIPTOR) },
        Some(Instance::FanPaar8)
    )
}

/// The strategy used for fixed-coefficient Fan-Paar byte rows.
#[inline]
fn fan_paar_byte_backend() -> Backend {
    match gf8_strategy() {
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        Gf8Strategy::Avx512 => Backend::V3,
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Gf8Strategy::Gfni | Gf8Strategy::Avx2 => Backend::V3,
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Gf8Strategy::Ssse3 => Backend::V2,
        Gf8Strategy::Scalar => Backend::Scalar,
    }
}

/// Raw Fan-Paar byte coefficients resolved against the shared scale bank on
/// access: the `Coeffs` provider the fused multi-row scatter and gather
/// entries receive. A Fan-Paar byte row's raw word is one byte, so every
/// facet reads a single bank entry - no preparation, no allocation.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct FanPaarResolved<'a, F: Field<Raw = u8>>(&'a [Elem<F>]);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F: Field<Raw = u8>> gf8::Coeffs for FanPaarResolved<'_, F> {
    #[inline]
    fn count(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> gf8::Prepared {
        gf8::Prepared::fan_paar(self.0[index].raw)
    }

    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        fp_scale_table_entry(self.0[index].raw)
    }
}

/// Raw Fan-Paar byte terms as a [`Matrix`](crate::kernel::Matrix) of
/// prepared coefficients, resolved on access.
///
/// The public operation has already checked that every term supplies one
/// coefficient per destination row; an out-of-range access still panics
/// through slice indexing.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct FanPaarTerms<'a, F: Field<Raw = u8>>(&'a [(&'a [Elem<F>], &'a [u8])]);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F: Field<Raw = u8>> crate::kernel::Matrix<gf8::Prepared> for FanPaarTerms<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> gf8::Prepared {
        gf8::Prepared::fan_paar(self.0[term].0[row].raw)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.0[term].1
    }
}

/// Raw source-major flat Fan-Paar byte coefficients as a
/// [`Matrix`](crate::kernel::Matrix) of prepared coefficients, resolved on
/// access: the prepared-plan form.
///
/// The flat array is source-major, indexed as `term * nrows + row`: term
/// `t`'s block of `nrows` coefficients precedes term `t + 1`'s.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct FanPaarFlat<'a, F: Field<Raw = u8>> {
    values: &'a [Elem<F>],
    nrows: usize,
    sources: &'a [&'a [u8]],
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F: Field<Raw = u8>> crate::kernel::Matrix<gf8::Prepared> for FanPaarFlat<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        self.sources.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> gf8::Prepared {
        gf8::Prepared::fan_paar(self.values[term * self.nrows + row].raw)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.sources[term]
    }
}

/// Packed byte rows prepare only the raw coefficient, which indexes the
/// static scale bank for Fan-Paar and multiplies directly for other rows.
impl<B: crate::field::BinaryField, const D: usize> StorageDispatch<B, D> for Packed<u8> {
    type Prepared = u8;

    #[inline]
    fn backend<F: StorageRow<B, D, Self>>(_proof: RawDispatch) -> Backend {
        if is_fan_paar_byte::<F>() {
            fan_paar_byte_backend()
        } else {
            Backend::Scalar
        }
    }

    #[inline]
    fn prepare<F: StorageRow<B, D, Self>>(_proof: RawDispatch, coeff: Elem<F>) -> u8 {
        coeff.raw
    }

    #[inline]
    fn prepared_coeff<F: StorageRow<B, D, Self>>(_proof: RawDispatch, prepared: &u8) -> Elem<F> {
        Elem { raw: *prepared }
    }

    #[inline]
    fn add_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        crate::kernel::bytes::xor_validated(dst, src);
    }

    #[inline]
    fn add_gather_offsets<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
    }

    #[inline]
    fn add_gather_slices<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        srcs: &[&[u8]],
    ) {
        crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
    }

    #[inline]
    fn sub_gather_slices<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        srcs: &[&[u8]],
    ) {
        crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
    }

    #[inline]
    fn sub_gather_offsets<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
    }

    #[inline]
    fn sub_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        crate::kernel::bytes::xor_validated(dst, src);
    }

    fn mul_add<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &u8,
        src: &[u8],
    ) {
        if is_fan_paar_byte::<F>() {
            match *coeff {
                0 => return,
                1 => return crate::kernel::xor(dst, src),
                _ => {}
            }
            let table = fp_scale_table(Elem::<FanPaar8Field> { raw: *coeff });
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if dst.len() < crate::kernel::routing::FAN_PAAR_BYTE_SIMD_MIN {
                // A partial SSSE3 lane uses the scalar nibble loop directly.
                return gf8::mul_add_nibble(dst, table, src);
            }
            return match fan_paar_byte_backend() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::V3 => x86::gf8::mul_add_avx2(x86_v3_token(), dst, table, src),
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::V2 => x86::gf8::mul_add_ssse3(x86_v2_token(), dst, table, src),
                _ => gf8::mul_add_nibble(dst, table, src),
            };
        }
        scalar::mul_add::<F>(dst, Elem { raw: *coeff }, src);
    }

    fn mul_into<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &u8,
        src: &[u8],
    ) {
        if is_fan_paar_byte::<F>() {
            let table = fp_scale_table(Elem::<FanPaar8Field> { raw: *coeff });
            return match fan_paar_byte_backend() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::V3 => x86::gf8::mul_into_avx2(x86_v3_token(), dst, table, src),
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::V2 => x86::gf8::mul_into_ssse3(x86_v2_token(), dst, table, src),
                _ => gf8::mul_into_nibble(dst, table, src),
            };
        }
        dst.copy_from_slice(src);
        scalar::mul_assign::<F>(dst, Elem { raw: *coeff });
    }

    fn mul_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], coeff: &u8) {
        if is_fan_paar_byte::<F>() {
            let table = fp_scale_table(Elem::<FanPaar8Field> { raw: *coeff });
            return match fan_paar_byte_backend() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::V3 => x86::gf8::mul_assign_avx2(x86_v3_token(), dst, table),
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::V2 => x86::gf8::mul_assign_ssse3(x86_v2_token(), dst, table),
                _ => gf8::mul_assign_nibble(dst, table),
            };
        }
        scalar::mul_assign::<F>(dst, Elem { raw: *coeff });
    }

    fn mul_add_scatter<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<F>],
        src: &[u8],
    ) {
        if is_fan_paar_byte::<F>() {
            // An all-zero coefficient set contributes nothing, and the fused
            // multi-row kernels would otherwise still read the source and
            // rewrite every destination row.
            if coeffs.iter().all(|c| c.raw == 0) {
                return;
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                return match fan_paar_byte_backend() {
                    Backend::V3 => x86::gf8::mul_add_scatter_avx2(
                        x86_v3_token(),
                        rows,
                        row_len,
                        &FanPaarResolved(coeffs),
                        src,
                    ),
                    Backend::V2 => x86::gf8::mul_add_scatter_ssse3(
                        x86_v2_token(),
                        rows,
                        row_len,
                        &FanPaarResolved(coeffs),
                        src,
                    ),
                    _ => {
                        for (row, coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
                            F::mul_add(RawDispatch, row, &coeff.raw, src);
                        }
                    }
                };
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                for (row, coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
                    F::mul_add(RawDispatch, row, &coeff.raw, src);
                }
                return;
            }
        }
        scalar::mul_add_scatter::<F>(rows, row_len, coeffs, src);
    }

    fn mul_add_gather<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Elem<F>],
        srcs: &[&[u8]],
    ) {
        if is_fan_paar_byte::<F>() {
            // As in the scatter arm: an all-zero coefficient set must leave
            // the destination untouched instead of running the fused kernel.
            if coeffs.iter().all(|c| c.raw == 0) {
                return;
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                return match fan_paar_byte_backend() {
                    Backend::V3 => x86::gf8::mul_add_gather_avx2_validated(
                        x86_v3_token(),
                        dst,
                        &FanPaarResolved(coeffs),
                        srcs,
                    ),
                    Backend::V2 => x86::gf8::mul_add_gather_ssse3(
                        x86_v2_token(),
                        dst,
                        &FanPaarResolved(coeffs),
                        srcs,
                    ),
                    _ => {
                        for (coeff, &src) in coeffs.iter().zip(srcs) {
                            F::mul_add(RawDispatch, dst, &coeff.raw, src);
                        }
                    }
                };
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                for (coeff, &src) in coeffs.iter().zip(srcs) {
                    F::mul_add(RawDispatch, dst, &coeff.raw, src);
                }
                return;
            }
        }
        scalar::mul_add_gather::<F>(dst, coeffs, srcs);
    }

    fn mul_add_matrix<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<F>], &[u8])],
    ) {
        if is_fan_paar_byte::<F>() {
            // An all-zero matrix contributes nothing; the fused kernels would
            // otherwise still read every source and rewrite every row.
            if terms
                .iter()
                .all(|(coeffs, _)| coeffs.iter().all(|c| c.raw == 0))
            {
                return;
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                return match fan_paar_byte_backend() {
                    Backend::V3 => x86::gf8::mul_add_matrix_avx2_with(
                        x86_v3_token(),
                        rows,
                        row_len,
                        nrows,
                        &FanPaarTerms(terms),
                    ),
                    Backend::V2 => x86::gf8::mul_add_matrix_ssse3_with(
                        x86_v2_token(),
                        rows,
                        row_len,
                        nrows,
                        &FanPaarTerms(terms),
                    ),
                    _ => {
                        for &(coeffs, src) in terms {
                            for (row, coeff) in
                                rows.chunks_exact_mut(row_len).take(nrows).zip(coeffs)
                            {
                                F::mul_add(RawDispatch, row, &coeff.raw, src);
                            }
                        }
                    }
                };
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                for &(coeffs, src) in terms {
                    for (row, coeff) in rows.chunks_exact_mut(row_len).take(nrows).zip(coeffs) {
                        F::mul_add(RawDispatch, row, &coeff.raw, src);
                    }
                }
                return;
            }
        }
        scalar::mul_add_matrix::<F>(rows, row_len, nrows, terms);
    }

    fn mul_elementwise<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        a: &[u8],
        b: &[u8],
    ) {
        scalar::mul_elementwise::<F>(dst, a, b);
    }

    fn inv_into<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        if is_fan_paar_byte::<F>() {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = crate::field::binary::tower::fanpaar8_inv(s);
            }
            return;
        }
        crate::kernel::fallback::inv_into::<F>(dst, src);
    }

    fn inv_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8]) {
        if is_fan_paar_byte::<F>() {
            for d in dst.iter_mut() {
                *d = crate::field::binary::tower::fanpaar8_inv(*d);
            }
            return;
        }
        crate::kernel::fallback::inv_assign::<F>(dst);
    }

    fn div_elementwise_into<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        a: &[u8],
        b: &[u8],
    ) {
        if is_fan_paar_byte::<F>() {
            const DIV_CHUNK_BYTES: usize = 4096;
            for ((d_chunk, a_chunk), b_chunk) in dst
                .chunks_mut(DIV_CHUNK_BYTES)
                .zip(a.chunks(DIV_CHUNK_BYTES))
                .zip(b.chunks(DIV_CHUNK_BYTES))
            {
                for (d, &b_byte) in d_chunk.iter_mut().zip(b_chunk) {
                    *d = crate::field::binary::tower::fanpaar8_inv(b_byte);
                }
                Self::mul_elementwise_assign::<F>(RawDispatch, d_chunk, a_chunk);
            }
            return;
        }
        crate::kernel::fallback::div_elementwise_into::<F>(dst, a, b);
    }

    fn div_elementwise_assign<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        src: &[u8],
    ) {
        if is_fan_paar_byte::<F>() {
            const DIV_CHUNK_BYTES: usize = 4096;
            let mut tmp = [0u8; DIV_CHUNK_BYTES];
            for (d_chunk, s_chunk) in dst
                .chunks_mut(DIV_CHUNK_BYTES)
                .zip(src.chunks(DIV_CHUNK_BYTES))
            {
                let n = s_chunk.len();
                for (t, &s_byte) in tmp[..n].iter_mut().zip(s_chunk) {
                    *t = crate::field::binary::tower::fanpaar8_inv(s_byte);
                }
                Self::mul_elementwise_assign::<F>(RawDispatch, d_chunk, &tmp[..n]);
            }
            return;
        }
        crate::kernel::fallback::div_elementwise_assign::<F>(dst, src);
    }

    #[cfg(feature = "alloc")]
    fn mul_add_scatter_plan<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        values: &[Elem<F>],
        coeffs: &[u8],
        src: &[u8],
    ) {
        if is_fan_paar_byte::<F>() {
            // The prepared byte is the raw coefficient, so the plan runs the
            // same fused route as the raw form, whose all-zero guard applies.
            return Self::mul_add_scatter(RawDispatch, rows, row_len, values, src);
        }
        crate::kernel::fallback::mul_add_scatter_plan::<F>(rows, row_len, values, coeffs, src);
    }

    #[cfg(feature = "alloc")]
    fn mul_add_gather_plan<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<F>],
        coeffs: &[u8],
        srcs: &[&[u8]],
    ) {
        if is_fan_paar_byte::<F>() {
            // The prepared values are the raw coefficients, so the plan runs
            // the same fused route as the raw form, whose all-zero guard applies.
            return Self::mul_add_gather(RawDispatch, dst, values, srcs);
        }
        crate::kernel::fallback::mul_add_gather_plan::<F>(dst, values, coeffs, srcs);
    }

    #[cfg(feature = "alloc")]
    fn mul_add_matrix_plan<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<F>],
        coeffs: &[u8],
        srcs: &[&[u8]],
    ) {
        if is_fan_paar_byte::<F>() {
            // An all-zero flat matrix contributes nothing; the fused kernels
            // would otherwise still read every source and rewrite every row.
            if values.iter().all(|c| c.raw == 0) {
                return;
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let terms = FanPaarFlat {
                    values,
                    nrows,
                    sources: srcs,
                };
                return match fan_paar_byte_backend() {
                    Backend::V3 => x86::gf8::mul_add_matrix_avx2_with(
                        x86_v3_token(),
                        rows,
                        row_len,
                        nrows,
                        &terms,
                    ),
                    Backend::V2 => x86::gf8::mul_add_matrix_ssse3_with(
                        x86_v2_token(),
                        rows,
                        row_len,
                        nrows,
                        &terms,
                    ),
                    _ => crate::kernel::fallback::mul_add_matrix_plan::<F>(
                        rows, row_len, nrows, values, coeffs, srcs,
                    ),
                };
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                crate::kernel::fallback::mul_add_matrix_plan::<F>(
                    rows, row_len, nrows, values, coeffs, srcs,
                );
                return;
            }
        }
        crate::kernel::fallback::mul_add_matrix_plan::<F>(
            rows, row_len, nrows, values, coeffs, srcs,
        );
    }

    fallback_defaults!(
        storage: mul_elementwise_assign, add_assign_scalar, sub_assign_scalar,
        is_zero, is_equal, canonicalize_assign,
        butterfly_dit_stage, butterfly_dit_stage_with, dot_product,
    );
}

// ---------------------------------------------------------------------------
// Component rows
// ---------------------------------------------------------------------------

/// Whether the row is the shipped prime extension, whose QM31 kernels it
/// runs.
#[inline]
const fn is_quad_mersenne<F: Field>() -> bool {
    matches!(
        const { pinned::instance(F::DESCRIPTOR) },
        Some(Instance::QuadMersenne31)
    )
}

/// The QM31 element of a component row structurally equal to the shipped
/// prime extension, through its instance word.
#[inline]
fn quad<B: Field, const D: usize>(
    raw: <Components as ExtensionStorage<B, D>>::Raw,
) -> Elem<QuadMersenne31> {
    let word = <Components as StorageRepr<B, D>>::to_pinned_word(raw);
    // Splitting the instance word into its limbs: the truncation is the
    // operation.
    #[allow(clippy::cast_possible_truncation)]
    let limbs = [word as u32, (word >> 32) as u32];
    Elem { raw: limbs }
}

/// The portable [`prime`] path, or the QM31 kernels for the shipped prime
/// extension. The prepared coefficient is the raw component array.
impl<B: FieldBuffer, const D: usize> StorageDispatch<B, D> for Components {
    type Prepared = [B::Raw; D];

    #[inline]
    fn backend<F: StorageRow<B, D, Self>>(_proof: RawDispatch) -> Backend {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::backend_report();
        }
        Backend::Scalar
    }

    #[inline]
    fn prepare<F: StorageRow<B, D, Self>>(_proof: RawDispatch, coeff: Elem<F>) -> [B::Raw; D] {
        coeff.raw
    }

    #[inline]
    fn prepared_coeff<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        prepared: &[B::Raw; D],
    ) -> Elem<F> {
        Elem { raw: *prepared }
    }

    fn add_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::add_assign(dst, src);
        }
        prime::add_assign::<F>(dst, src);
    }

    fn sub_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::sub_assign(dst, src);
        }
        prime::sub_assign::<F>(dst, src);
    }

    fn mul_add<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &[B::Raw; D],
        src: &[u8],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::mul_add(dst, quad::<B, D>(*coeff), src);
        }
        prime::mul_add::<F>(dst, Elem { raw: *coeff }, src);
    }

    /// One pass: decode, multiply, encode, never reading the old
    /// destination.
    fn mul_into<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &[B::Raw; D],
        src: &[u8],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::mul_into(dst, quad::<B, D>(*coeff), src);
        }
        prime::mul_into::<F>(dst, Elem { raw: *coeff }, src);
    }

    fn mul_assign<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &[B::Raw; D],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::mul_assign(dst, quad::<B, D>(*coeff));
        }
        prime::mul_assign::<F>(dst, Elem { raw: *coeff });
    }

    fn mul_add_scatter<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<F>],
        src: &[u8],
    ) {
        if is_quad_mersenne::<F>() {
            for (row, coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
                quad_mersenne31::mul_add(row, quad::<B, D>(coeff.raw), src);
            }
            return;
        }
        prime::mul_add_scatter::<F>(rows, row_len, coeffs, src);
    }

    fn mul_add_gather<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Elem<F>],
        srcs: &[&[u8]],
    ) {
        if is_quad_mersenne::<F>() {
            for (coeff, &src) in coeffs.iter().zip(srcs) {
                quad_mersenne31::mul_add(dst, quad::<B, D>(coeff.raw), src);
            }
            return;
        }
        prime::mul_add_gather::<F>(dst, coeffs, srcs);
    }

    fn mul_add_matrix<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<F>], &[u8])],
    ) {
        if is_quad_mersenne::<F>() {
            for &(coeffs, src) in terms {
                for (row, coeff) in rows.chunks_exact_mut(row_len).take(nrows).zip(coeffs) {
                    quad_mersenne31::mul_add(row, quad::<B, D>(coeff.raw), src);
                }
            }
            return;
        }
        prime::mul_add_matrix::<F>(rows, row_len, nrows, terms);
    }

    fn mul_elementwise<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        a: &[u8],
        b: &[u8],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::mul_elementwise(dst, a, b);
        }
        prime::mul_elementwise::<F>(dst, a, b);
    }

    fn mul_elementwise_assign<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        src: &[u8],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::mul_elementwise_assign(dst, src);
        }
        scalar::mul_elementwise_assign::<F>(dst, src);
    }

    fn dot_product<F: StorageRow<B, D, Self>>(_proof: RawDispatch, a: &[u8], b: &[u8]) -> Elem<F> {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if is_quad_mersenne::<F>() && a.len() >= crate::kernel::routing::QUAD_VECTOR_MUL_MIN_BYTES {
            let mut bytes = [0u8; 8];
            QuadMersenne31::encode(&mut bytes, quad_mersenne31::dot_product(a, b));
            return F::decode(&bytes);
        }
        scalar::dot_product::<F>(a, b)
    }

    /// Modular broadcast addition. The explicit override keeps every
    /// characteristic, two included, off the binary XOR default: a
    /// component row's lanes are base encodings.
    fn add_assign_scalar<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        value: &[B::Raw; D],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::add_assign_scalar(dst, quad::<B, D>(*value));
        }
        prime::add_assign_scalar::<F>(dst, Elem { raw: *value });
    }

    /// Modular broadcast subtraction, for the same reason.
    fn sub_assign_scalar<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        value: &[B::Raw; D],
    ) {
        if is_quad_mersenne::<F>() {
            return quad_mersenne31::sub_assign_scalar(dst, quad::<B, D>(*value));
        }
        prime::sub_assign_scalar::<F>(dst, Elem { raw: *value });
    }

    fn is_zero<F: StorageRow<B, D, Self>>(_proof: RawDispatch, row: &[u8]) -> bool {
        if is_quad_mersenne::<F>() {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            match crate::kernel::quad_mersenne_add_token() {
                #[cfg(feature = "simd512")]
                crate::kernel::QuadMersenneAddToken::V4(token) => {
                    return crate::kernel::x86::mersenne31::is_zero_avx2(token.v3(), row);
                }
                crate::kernel::QuadMersenneAddToken::V3(token) => {
                    return crate::kernel::x86::mersenne31::is_zero_avx2(token, row);
                }
                crate::kernel::QuadMersenneAddToken::V2(token) => {
                    return crate::kernel::x86::mersenne31::is_zero_sse42(token, row);
                }
                crate::kernel::QuadMersenneAddToken::Scalar => {}
            }
        }
        crate::kernel::fallback::is_zero::<F>(row)
    }

    fn is_equal<F: StorageRow<B, D, Self>>(_proof: RawDispatch, left: &[u8], right: &[u8]) -> bool {
        if is_quad_mersenne::<F>() {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            match crate::kernel::quad_mersenne_add_token() {
                #[cfg(feature = "simd512")]
                crate::kernel::QuadMersenneAddToken::V4(token) => {
                    return crate::kernel::x86::mersenne31::is_equal_avx2(token.v3(), left, right);
                }
                crate::kernel::QuadMersenneAddToken::V3(token) => {
                    return crate::kernel::x86::mersenne31::is_equal_avx2(token, left, right);
                }
                crate::kernel::QuadMersenneAddToken::V2(token) => {
                    return crate::kernel::x86::mersenne31::is_equal_sse42(token, left, right);
                }
                crate::kernel::QuadMersenneAddToken::Scalar => {}
            }
        }
        crate::kernel::fallback::is_equal::<F>(left, right)
    }

    fn canonicalize_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8]) {
        if is_quad_mersenne::<F>() {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            match crate::kernel::quad_mersenne_add_token() {
                #[cfg(feature = "simd512")]
                crate::kernel::QuadMersenneAddToken::V4(token) => {
                    return crate::kernel::x86::mersenne31::canonicalize_assign_avx2(
                        token.v3(),
                        dst,
                    );
                }
                crate::kernel::QuadMersenneAddToken::V3(token) => {
                    return crate::kernel::x86::mersenne31::canonicalize_assign_avx2(token, dst);
                }
                crate::kernel::QuadMersenneAddToken::V2(token) => {
                    return crate::kernel::x86::mersenne31::canonicalize_assign_sse42(token, dst);
                }
                crate::kernel::QuadMersenneAddToken::Scalar => {}
            }
        }
        crate::kernel::fallback::canonicalize_assign::<F>(dst);
    }

    /// One radix-2 DIT butterfly stage. A structurally matched QM31 row at
    /// or above the stage floors in [`crate::kernel::routing`] runs the
    /// fused single-pass stage kernels, an AVX-512 host's shorter rows
    /// keeping the AVX2 kernel, with the row's raw words supplying the
    /// canonical `(re, im)` twiddle limbs in place; every other shape and
    /// every other component row runs the portable stage body.
    fn butterfly_dit_stage<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Elem<F>],
    ) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if is_quad_mersenne::<F>() && !rows.is_empty() && !twiddles.is_empty() {
            match crate::kernel::routing::butterfly_backend(row_len) {
                #[cfg(feature = "simd512")]
                crate::kernel::ResidueStrategy::Avx512 => {
                    x86::quad_mersenne31::butterfly_dit_stage_avx512(
                        crate::kernel::x86_v4_token(),
                        rows,
                        row_len,
                        twiddles.len(),
                        |j| quad::<B, D>(twiddles[j].raw).to_raw(),
                    );
                    return;
                }
                crate::kernel::ResidueStrategy::Avx2 => {
                    x86::quad_mersenne31::butterfly_dit_stage_avx2(
                        crate::kernel::x86_v3_token(),
                        rows,
                        row_len,
                        twiddles.len(),
                        |j| quad::<B, D>(twiddles[j].raw).to_raw(),
                    );
                    return;
                }
                crate::kernel::ResidueStrategy::Scalar => {}
            }
        }
        crate::kernel::fallback::butterfly_dit_stage::<F>(rows, row_len, twiddles);
    }

    /// [`butterfly_dit_stage`](Self::butterfly_dit_stage) over
    /// already-prepared coefficients. A structurally matched QM31 row's
    /// prepared coefficient is its `(re, im)` limb pair, which the fused
    /// kernels consume directly at the vector floors.
    #[cfg(feature = "alloc")]
    fn butterfly_dit_stage_with<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Self::Prepared],
    ) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if is_quad_mersenne::<F>() && !rows.is_empty() && !twiddles.is_empty() {
            match crate::kernel::routing::butterfly_backend(row_len) {
                #[cfg(feature = "simd512")]
                crate::kernel::ResidueStrategy::Avx512 => {
                    x86::quad_mersenne31::butterfly_dit_stage_avx512(
                        crate::kernel::x86_v4_token(),
                        rows,
                        row_len,
                        twiddles.len(),
                        |j| quad::<B, D>(twiddles[j]).to_raw(),
                    );
                    return;
                }
                crate::kernel::ResidueStrategy::Avx2 => {
                    x86::quad_mersenne31::butterfly_dit_stage_avx2(
                        crate::kernel::x86_v3_token(),
                        rows,
                        row_len,
                        twiddles.len(),
                        |j| quad::<B, D>(twiddles[j]).to_raw(),
                    );
                    return;
                }
                crate::kernel::ResidueStrategy::Scalar => {}
            }
        }
        crate::kernel::fallback::butterfly_dit_stage_with::<F>(rows, row_len, twiddles);
    }

    fallback_defaults!(
        storage: add_gather_offsets, mul_add_scatter_plan, mul_add_gather_plan,
        mul_add_matrix_plan,
    );
}
