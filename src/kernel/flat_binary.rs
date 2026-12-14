//! Flat binary-field kernel engine (`Polynomial<S, W>` for degrees `2..=64`,
//! `Normal<S, u8>`, and `Cantor<S, u8>`).
//!
//! - Degree `<= 8` (`u8`): uses associated-const nibble banks from
//!   [`crate::kernel::tables`] (`Poly8Bank`, `Normal8Bank`, `Cantor8Bank`).
//! - Degree `9..=16` (`u16`): uses inline lazy 4×16 nibble lookup tables under
//!   `cfg(feature = "std")`, falling back to portable carry-less multiplication
//!   when `std` is disabled.
//! - Degree `17..=64` (`u32`, `u64`): uses portable 4-bit-window carry-less
//!   polynomial multiplication and modular reduction.
//!
//! All operations on padded degrees (`STORAGE_BITS < BYTES * 8`, i.e. degrees
//! not in `{8, 16, 32, 64}`) mask padding bits on decode/input and write zero
//! padding bits on output (Req 35).

use crate::__private::{BinaryCantorSpec, BinaryNormalSpec, BinaryPolySpec};
use crate::binary::{Cantor, Normal, Polynomial};
use crate::field::Elem;
use crate::field::Field;
use crate::field::binary_family::{apply_basis_u8, gf2_poly_mul_mod, low_mask};
use crate::field::dispatch::{ButterflyDir, Coeffs, KernelDispatch, Matrix, Radix2Dir, RowAddr};
#[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
use crate::kernel::aarch64::sve2::{binary as arm_sve2_bin, gf8 as arm_sve2_gf8};
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use crate::kernel::aarch64::{binary as arm_bin, gf8 as arm_gf8};
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
use crate::kernel::matrix_provider::{AddrOffsets, Matrix as KernelMatrix};
use crate::kernel::tables::{
    AES_POLY, Cantor8Bank, Isomorphism, Normal8Bank, Poly8Bank, ScaleTable, isomorphism_to_aes_poly,
};
#[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
use crate::kernel::x86_64::nt_split;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::x86_64::{Proof, gf8 as x86_gf8};
use crate::kernel::{Backend, bytes, fallback};

#[cfg(feature = "std")]
use crate::kernel::tables::Poly16Tables;

/// Prepared coefficient for degree `<= 8` flat binary representations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BytePrepared {
    pub(crate) table: &'static ScaleTable,
    #[allow(dead_code)]
    pub(crate) affine: u64,
}

/// Prepared coefficient for degree `9..=16` flat polynomial representations.
#[derive(Clone, Debug)]
pub(crate) struct Poly16Prepared {
    pub(crate) coeff: u16,
    #[cfg(feature = "std")]
    pub(crate) tables: std::sync::OnceLock<Poly16Tables>,
}

/// Prepared coefficient for degree `17..=64` flat polynomial representations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WordPrepared<W>(pub(crate) W);

mod sealed {
    pub trait Sealed {}
}

/// Private dispatch bridge for flat binary fields (`Polynomial`, `Normal`, `Cantor`).
pub(crate) trait FlatBinary: Field + Sized + sealed::Sealed {
    type Prepared: Clone + Send + Sync + core::fmt::Debug;

    fn prepare(coeff: Elem<Self>) -> Self::Prepared;
    fn prepared_coeff(prepared: &Self::Prepared) -> Elem<Self>;
    fn backend() -> Backend;

    fn add_assign(dst: &mut [u8], src: &[u8]);
    fn sub_into(dst: &mut [u8], a: &[u8], b: &[u8]);
    fn add_gather_offsets(region: &[u8], dst: &mut [u8], offsets: &[u32]);
    fn add_scalar(dst: &mut [u8], value: &Self::Prepared);
    fn mul_assign(dst: &mut [u8], coeff: &Self::Prepared);
    fn mul_row<const ACC: bool>(dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]);
    fn scatter<const ACC: bool, C: Coeffs<Self>>(
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) where
        Self: KernelDispatch<Prepared = <Self as FlatBinary>::Prepared>;
    fn gather<const ACC: bool, C: Coeffs<Self>>(dst: &mut [u8], coeffs: &C, srcs: &[&[u8]])
    where
        Self: KernelDispatch<Prepared = <Self as FlatBinary>::Prepared>;
    fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) where
        Self: KernelDispatch<Prepared = <Self as FlatBinary>::Prepared>;
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<const ACC: bool>(
        dsts: &mut [&mut [u8]],
        coeffs: &[<Self as FlatBinary>::Prepared],
        srcs: &[&[u8]],
    ) where
        Self: KernelDispatch<Prepared = <Self as FlatBinary>::Prepared>;
    fn horner_lanes_into(dst: &mut [u8], points: &[u8], coeffs: &[u8]);
    fn mul_elementwise_into(dst: &mut [u8], a: &[u8], b: &[u8]);
    fn mul_elementwise_assign(dst: &mut [u8], src: &[u8]);
    fn butterfly_assign(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    );
    fn butterfly_rows_assign<C: Coeffs<Self>>(
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) where
        Self: KernelDispatch<Prepared = <Self as FlatBinary>::Prepared>;
    fn is_zero(row: &[u8]) -> bool;
    fn is_equal(left: &[u8], right: &[u8]) -> bool;
    fn canonicalize_assign(dst: &mut [u8]);
}

// ---------------------------------------------------------------------------
// Shared masked-lane XOR / copy / comparison helpers
// ---------------------------------------------------------------------------

#[inline]
const fn repeat_mask_bytes<const B: usize>(mask_le: [u8; B]) -> u64 {
    let mut out = [0u8; 8];
    let mut i = 0;
    while i < 8 {
        out[i] = mask_le[i % B];
        i += 1;
    }
    u64::from_ne_bytes(out)
}

#[inline]
fn masked_xor_assign<const B: usize>(dst: &mut [u8], src: &[u8], mask_le: [u8; B]) {
    let mask64 = repeat_mask_bytes(mask_le);
    let mut d_chunks = dst.chunks_exact_mut(8);
    let mut s_chunks = src.chunks_exact(8);
    for (d, s) in d_chunks.by_ref().zip(s_chunks.by_ref()) {
        let mixed = (u64::from_ne_bytes(d.try_into().unwrap())
            ^ u64::from_ne_bytes(s.try_into().unwrap()))
            & mask64;
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for (i, (d, &s)) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
        .enumerate()
    {
        *d = (*d ^ s) & mask_le[i % B];
    }
}

#[inline]
fn masked_xor_into<const B: usize>(dst: &mut [u8], a: &[u8], b: &[u8], mask_le: [u8; B]) {
    let mask64 = repeat_mask_bytes(mask_le);
    let mut d_chunks = dst.chunks_exact_mut(8);
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for ((d, x), y) in d_chunks
        .by_ref()
        .zip(a_chunks.by_ref())
        .zip(b_chunks.by_ref())
    {
        let mixed = (u64::from_ne_bytes(x.try_into().unwrap())
            ^ u64::from_ne_bytes(y.try_into().unwrap()))
            & mask64;
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for (i, ((d, &x), &y)) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(a_chunks.remainder())
        .zip(b_chunks.remainder())
        .enumerate()
    {
        *d = (x ^ y) & mask_le[i % B];
    }
}

#[inline]
fn masked_copy_into<const B: usize>(dst: &mut [u8], src: &[u8], mask_le: [u8; B]) {
    let mask64 = repeat_mask_bytes(mask_le);
    let mut d_chunks = dst.chunks_exact_mut(8);
    let mut s_chunks = src.chunks_exact(8);
    for (d, s) in d_chunks.by_ref().zip(s_chunks.by_ref()) {
        let masked = u64::from_ne_bytes(s.try_into().unwrap()) & mask64;
        d.copy_from_slice(&masked.to_ne_bytes());
    }
    for (i, (d, &s)) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
        .enumerate()
    {
        *d = s & mask_le[i % B];
    }
}

#[inline]
fn masked_canonicalize_assign<const B: usize>(dst: &mut [u8], mask_le: [u8; B]) {
    let mask64 = repeat_mask_bytes(mask_le);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for d in d_chunks.by_ref() {
        let masked = u64::from_ne_bytes(d.try_into().unwrap()) & mask64;
        d.copy_from_slice(&masked.to_ne_bytes());
    }
    for (i, d) in d_chunks.into_remainder().iter_mut().enumerate() {
        *d &= mask_le[i % B];
    }
}

#[inline]
fn masked_xor_broadcast<const B: usize>(dst: &mut [u8], val_le: [u8; B], mask_le: [u8; B]) {
    let mask64 = repeat_mask_bytes(mask_le);
    let val64 = repeat_mask_bytes(val_le);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for d in d_chunks.by_ref() {
        let mixed = (u64::from_ne_bytes(d.try_into().unwrap()) ^ val64) & mask64;
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for (i, d) in d_chunks.into_remainder().iter_mut().enumerate() {
        *d = (*d ^ val_le[i % B]) & mask_le[i % B];
    }
}

#[inline]
fn masked_is_zero<const B: usize>(row: &[u8], mask_le: [u8; B]) -> bool {
    let mask64 = repeat_mask_bytes(mask_le);
    let mut chunks = row.chunks_exact(8);
    for chunk in chunks.by_ref() {
        if (u64::from_ne_bytes(chunk.try_into().unwrap()) & mask64) != 0 {
            return false;
        }
    }
    chunks
        .remainder()
        .iter()
        .enumerate()
        .all(|(i, &b)| (b & mask_le[i % B]) == 0)
}

#[inline]
fn masked_is_equal<const B: usize>(left: &[u8], right: &[u8], mask_le: [u8; B]) -> bool {
    let mask64 = repeat_mask_bytes(mask_le);
    let mut l_chunks = left.chunks_exact(8);
    let mut r_chunks = right.chunks_exact(8);
    for (l, r) in l_chunks.by_ref().zip(r_chunks.by_ref()) {
        if ((u64::from_ne_bytes(l.try_into().unwrap()) ^ u64::from_ne_bytes(r.try_into().unwrap()))
            & mask64)
            != 0
        {
            return false;
        }
    }
    l_chunks
        .remainder()
        .iter()
        .zip(r_chunks.remainder())
        .enumerate()
        .all(|(i, (&l, &r))| ((l ^ r) & mask_le[i % B]) == 0)
}

#[inline]
fn broadcast_xor_bytes<const B: usize>(dst: &mut [u8], val_le: [u8; B]) {
    if dst.len() > super::routing::XOR_INLINE_MAX {
        bytes::xor_broadcast(dst, &val_le);
        return;
    }
    let val64 = repeat_mask_bytes(val_le);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for d in d_chunks.by_ref() {
        let mixed = u64::from_ne_bytes(d.try_into().unwrap()) ^ val64;
        d.copy_from_slice(&mixed.to_ne_bytes());
    }
    for (i, d) in d_chunks.into_remainder().iter_mut().enumerate() {
        *d ^= val_le[i % B];
    }
}

#[inline]
fn shared_scatter<
    F: FlatBinary + KernelDispatch<Prepared = <F as FlatBinary>::Prepared>,
    const ACC: bool,
    C: Coeffs<F>,
>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &C,
    src: &[u8],
) {
    for (j, row) in rows
        .chunks_exact_mut(row_len)
        .take(coeffs.len())
        .enumerate()
    {
        if let Some(prep) = coeffs.prepared(j) {
            <F as FlatBinary>::mul_row::<ACC>(row, prep, src);
        } else {
            let prep = <F as FlatBinary>::prepare(coeffs.value(j));
            <F as FlatBinary>::mul_row::<ACC>(row, &prep, src);
        }
    }
}

#[inline]
fn shared_gather<
    F: FlatBinary + KernelDispatch<Prepared = <F as FlatBinary>::Prepared>,
    const ACC: bool,
    C: Coeffs<F>,
>(
    dst: &mut [u8],
    coeffs: &C,
    srcs: &[&[u8]],
) {
    if !ACC && coeffs.len() == 0 {
        dst.fill(0);
        return;
    }
    let start = if ACC {
        0
    } else {
        if let Some(prep) = coeffs.prepared(0) {
            <F as FlatBinary>::mul_row::<false>(dst, prep, srcs[0]);
        } else {
            let prep = <F as FlatBinary>::prepare(coeffs.value(0));
            <F as FlatBinary>::mul_row::<false>(dst, &prep, srcs[0]);
        }
        1
    };
    for (i, &src) in srcs.iter().enumerate().skip(start) {
        if let Some(prep) = coeffs.prepared(i) {
            <F as FlatBinary>::mul_row::<true>(dst, prep, src);
        } else {
            let prep = <F as FlatBinary>::prepare(coeffs.value(i));
            <F as FlatBinary>::mul_row::<true>(dst, &prep, src);
        }
    }
}

#[inline]
fn shared_matrix<
    F: FlatBinary + KernelDispatch<Prepared = <F as FlatBinary>::Prepared>,
    const ACC: bool,
    M: Matrix<F>,
    R: RowAddr,
>(
    dst: &mut [u8],
    row_len: usize,
    addr: &R,
    matrix: &M,
) {
    let nrows = addr.len();
    let nsrcs = matrix.sources();
    if nrows == 0 || row_len == 0 {
        return;
    }
    if nsrcs == 0 {
        if !ACC {
            for j in 0..nrows {
                let start = addr.row_start(j);
                dst[start..start + row_len].fill(0);
            }
        }
        return;
    }
    if !ACC {
        let src0 = matrix.source_bytes(0);
        for j in 0..nrows {
            let start = addr.row_start(j);
            let row = &mut dst[start..start + row_len];
            if let Some(prep) = matrix.coeff_prepared(0, j) {
                <F as FlatBinary>::mul_row::<false>(row, prep, src0);
            } else {
                let prep = <F as FlatBinary>::prepare(matrix.coeff_value(0, j));
                <F as FlatBinary>::mul_row::<false>(row, &prep, src0);
            }
        }
    }
    for s in usize::from(!ACC)..nsrcs {
        let src = matrix.source_bytes(s);
        for j in 0..nrows {
            let start = addr.row_start(j);
            let row = &mut dst[start..start + row_len];
            if let Some(prep) = matrix.coeff_prepared(s, j) {
                <F as FlatBinary>::mul_row::<true>(row, prep, src);
            } else {
                let prep = <F as FlatBinary>::prepare(matrix.coeff_value(s, j));
                <F as FlatBinary>::mul_row::<true>(row, &prep, src);
            }
        }
    }
}

#[inline]
fn shared_butterfly_rows<
    F: FlatBinary + KernelDispatch<Prepared = <F as FlatBinary>::Prepared>,
    C: Coeffs<F>,
>(
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    dir: Radix2Dir,
    twiddles: &C,
) {
    let bdir = match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    };
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        if let Some(prep) = twiddles.prepared(j) {
            <F as FlatBinary>::butterfly_assign(lo_row, hi_row, bdir, prep);
        } else {
            let prep = <F as FlatBinary>::prepare(twiddles.value(j));
            <F as FlatBinary>::butterfly_assign(lo_row, hi_row, bdir, &prep);
        }
    }
}

// ---------------------------------------------------------------------------
// Degree <= 8 (`Polynomial<S, u8>`, `Normal<S, u8>`, `Cantor<S, u8>`)
// ---------------------------------------------------------------------------

trait ByteBankProvider {
    const DEGREE: u32;
    const ONE_RAW: u8;
    #[allow(dead_code)]
    const IS_POLY: bool;
    #[allow(dead_code)]
    const POLY_SIMD: bool;
    #[allow(dead_code)]
    const AES_NATIVE: bool;
    #[allow(dead_code)]
    const POLY_RED: u8;
    #[allow(dead_code)]
    const AES_ISO: Isomorphism;
    const SCALE: &'static [ScaleTable; 256];
    const AFFINE: &'static [u64; 256];
}

#[allow(clippy::cast_possible_truncation)]
impl<S: BinaryPolySpec<u8>> ByteBankProvider for Polynomial<S, u8> {
    const DEGREE: u32 = S::DEGREE;
    const ONE_RAW: u8 = 1;
    const IS_POLY: bool = true;
    const POLY_SIMD: bool = S::DEGREE == 8;
    const AES_NATIVE: bool = S::DEGREE == 8 && S::POLY == AES_POLY;
    const POLY_RED: u8 = (S::POLY & 0xFF) as u8;
    const AES_ISO: Isomorphism = if S::DEGREE == 8 {
        isomorphism_to_aes_poly(S::POLY)
    } else {
        Isomorphism {
            forward: 0,
            inverse: 0,
        }
    };
    const SCALE: &'static [ScaleTable; 256] = Poly8Bank::<S>::SCALE;
    const AFFINE: &'static [u64; 256] = Poly8Bank::<S>::AFFINE;
}

impl<S: BinaryNormalSpec<u8>> ByteBankProvider for Normal<S, u8> {
    const DEGREE: u32 = S::DEGREE;
    const ONE_RAW: u8 = apply_basis_u8(S::FROM_BASE, 1);
    const IS_POLY: bool = false;
    const POLY_SIMD: bool = false;
    const AES_NATIVE: bool = false;
    const POLY_RED: u8 = 0;
    const AES_ISO: Isomorphism = Isomorphism {
        forward: 0,
        inverse: 0,
    };
    const SCALE: &'static [ScaleTable; 256] = Normal8Bank::<S>::SCALE;
    const AFFINE: &'static [u64; 256] = Normal8Bank::<S>::AFFINE;
}

impl<S: BinaryCantorSpec<u8>> ByteBankProvider for Cantor<S, u8> {
    const DEGREE: u32 = S::DEGREE;
    const ONE_RAW: u8 = apply_basis_u8(S::FROM_BASE, 1);
    const IS_POLY: bool = false;
    const POLY_SIMD: bool = false;
    const AES_NATIVE: bool = false;
    const POLY_RED: u8 = 0;
    const AES_ISO: Isomorphism = Isomorphism {
        forward: 0,
        inverse: 0,
    };
    const SCALE: &'static [ScaleTable; 256] = Cantor8Bank::<S>::SCALE;
    const AFFINE: &'static [u64; 256] = Cantor8Bank::<S>::AFFINE;
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Poly8CoeffsAdapter<'a, F: Field, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> x86_gf8::Coeffs for Poly8CoeffsAdapter<'_, F, C>
where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> x86_gf8::Prepared {
        if let Some(p) = self.coeffs.prepared(index) {
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        } else {
            let p = <F as FlatBinary>::prepare(self.coeffs.value(index));
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        }
    }

    #[inline]
    fn byte(&self, index: usize) -> u8 {
        if let Some(p) = self.coeffs.prepared(index) {
            p.table.coeff
        } else {
            <F as FlatBinary>::prepare(self.coeffs.value(index))
                .table
                .coeff
        }
    }

    #[inline]
    fn affine(&self, index: usize) -> u64 {
        if let Some(p) = self.coeffs.prepared(index) {
            p.affine
        } else {
            <F as FlatBinary>::prepare(self.coeffs.value(index)).affine
        }
    }

    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        if let Some(p) = self.coeffs.prepared(index) {
            p.table
        } else {
            <F as FlatBinary>::prepare(self.coeffs.value(index)).table
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Poly8ScatterMatrix<'a, F: Field, C> {
    coeffs: &'a C,
    src: &'a [u8],
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<x86_gf8::Prepared> for Poly8ScatterMatrix<'_, F, C>
where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        1
    }

    #[inline]
    fn coefficient(&self, _term: usize, row: usize) -> x86_gf8::Prepared {
        if let Some(p) = self.coeffs.prepared(row) {
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        } else {
            let p = <F as FlatBinary>::prepare(self.coeffs.value(row));
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        }
    }

    #[inline]
    fn source(&self, _term: usize) -> &[u8] {
        self.src
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Poly8GatherMatrix<'a, F: Field, C> {
    coeffs: &'a C,
    srcs: &'a [&'a [u8]],
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<x86_gf8::Prepared> for Poly8GatherMatrix<'_, F, C>
where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, _row: usize) -> x86_gf8::Prepared {
        if let Some(p) = self.coeffs.prepared(term) {
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        } else {
            let p = <F as FlatBinary>::prepare(self.coeffs.value(term));
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Poly8MatrixAdapter<'a, F: Field, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, M> KernelMatrix<x86_gf8::Prepared> for Poly8MatrixAdapter<'_, F, M>
where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> x86_gf8::Prepared {
        if let Some(p) = self.matrix.coeff_prepared(term, row) {
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        } else {
            let p = <F as FlatBinary>::prepare(self.matrix.coeff_value(term, row));
            x86_gf8::Prepared::from_raw(p.table, p.affine)
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Poly8PreparedRowsMatrix<'a> {
    coeffs: &'a [BytePrepared],
    nrows: usize,
    srcs: &'a [&'a [u8]],
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl KernelMatrix<x86_gf8::Prepared> for Poly8PreparedRowsMatrix<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> x86_gf8::Prepared {
        let p = self.coeffs[term * self.nrows + row];
        x86_gf8::Prepared::from_raw(p.table, p.affine)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmPoly8CoeffsAdapter<'a, F: Field, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, C> arm_gf8::Coeffs for ArmPoly8CoeffsAdapter<'_, F, C>
where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> arm_gf8::Prepared {
        if let Some(p) = self.coeffs.prepared(index) {
            arm_gf8::Prepared::from_table(p.table)
        } else {
            let p = <F as FlatBinary>::prepare(self.coeffs.value(index));
            arm_gf8::Prepared::from_table(p.table)
        }
    }

    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        if let Some(p) = self.coeffs.prepared(index) {
            p.table
        } else {
            <F as FlatBinary>::prepare(self.coeffs.value(index)).table
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmPoly8MatrixAdapter<'a, F: Field, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, M> KernelMatrix<arm_gf8::Prepared> for ArmPoly8MatrixAdapter<'_, F, M>
where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> arm_gf8::Prepared {
        if let Some(p) = self.matrix.coeff_prepared(term, row) {
            arm_gf8::Prepared::from_table(p.table)
        } else {
            let p = <F as FlatBinary>::prepare(self.matrix.coeff_value(term, row));
            arm_gf8::Prepared::from_table(p.table)
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_poly8_mul_row_sve2<P: ByteBankProvider, const ACC: bool>(
    token: simdispatch::arch::aarch64::Sve2Token,
    dst: &mut [u8],
    coeff: &BytePrepared,
    src: &[u8],
) {
    if ACC {
        if const { P::DEGREE == 8 } {
            arm_sve2_gf8::mul_add_sve2(token, dst, coeff.table, src);
        } else {
            let mask = low_mask(P::DEGREE) as u8;
            arm_sve2_gf8::mul_add_masked_sve2(token, dst, coeff.table, src, mask);
        }
    } else {
        arm_sve2_gf8::mul_into_sve2(token, dst, coeff.table, src);
    }
}

#[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_poly8_scatter_sve2<F, const ACC: bool, C>(
    token: simdispatch::arch::aarch64::Sve2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &C,
    src: &[u8],
) where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    let adapter = ArmPoly8CoeffsAdapter {
        coeffs,
        _marker: core::marker::PhantomData,
    };
    if ACC {
        if const { <F as ByteBankProvider>::DEGREE == 8 } {
            arm_sve2_gf8::mul_add_scatter_sve2(token, rows, row_len, &adapter, src);
        } else {
            let mask = low_mask(<F as ByteBankProvider>::DEGREE) as u8;
            arm_sve2_gf8::mul_add_scatter_masked_sve2(token, rows, row_len, &adapter, src, mask);
        }
    } else {
        arm_sve2_gf8::mul_into_scatter_sve2(token, rows, row_len, &adapter, src);
    }
}

#[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_poly8_gather_sve2<F, const ACC: bool, C>(
    token: simdispatch::arch::aarch64::Sve2Token,
    dst: &mut [u8],
    coeffs: &C,
    srcs: &[&[u8]],
) where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    if coeffs.len() == 0 {
        if !ACC {
            dst.fill(0);
        } else if const { <F as ByteBankProvider>::DEGREE < 8 } {
            <F as FlatBinary>::canonicalize_assign(dst);
        }
        return;
    }
    let adapter = ArmPoly8CoeffsAdapter {
        coeffs,
        _marker: core::marker::PhantomData,
    };
    if const { <F as ByteBankProvider>::DEGREE == 8 } {
        if ACC {
            arm_sve2_gf8::mul_add_gather_sve2(token, dst, &adapter, srcs);
        } else {
            arm_sve2_gf8::mul_into_gather_sve2(token, dst, &adapter, srcs);
        }
        return;
    }
    let mask = low_mask(<F as ByteBankProvider>::DEGREE) as u8;
    if ACC {
        arm_sve2_gf8::mul_add_gather_masked_sve2(token, dst, &adapter, srcs, mask);
    } else {
        arm_sve2_gf8::mul_into_gather_masked_sve2(token, dst, &adapter, srcs, mask);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_poly8_mul_row<P: ByteBankProvider, const ACC: bool>(
    token: archmage::NeonToken,
    dst: &mut [u8],
    coeff: &BytePrepared,
    src: &[u8],
) {
    if ACC {
        if const { P::DEGREE == 8 } {
            arm_gf8::mul_add_neon(token, dst, coeff.table, src);
        } else {
            let mask = low_mask(P::DEGREE) as u8;
            arm_gf8::mul_add_masked_neon(token, dst, coeff.table, src, mask);
        }
    } else {
        arm_gf8::mul_into_neon(token, dst, coeff.table, src);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_poly8_scatter<F, const ACC: bool, C>(
    token: archmage::NeonToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &C,
    src: &[u8],
) where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    let adapter = ArmPoly8CoeffsAdapter {
        coeffs,
        _marker: core::marker::PhantomData,
    };
    if ACC {
        if const { <F as ByteBankProvider>::DEGREE == 8 } {
            arm_gf8::mul_add_scatter_neon(token, rows, row_len, &adapter, src);
        } else {
            let mask = low_mask(<F as ByteBankProvider>::DEGREE) as u8;
            arm_gf8::mul_add_scatter_masked_neon(token, rows, row_len, &adapter, src, mask);
        }
    } else {
        arm_gf8::mul_into_scatter_neon(token, rows, row_len, &adapter, src);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_poly8_gather<F, const ACC: bool, C>(
    token: archmage::NeonToken,
    dst: &mut [u8],
    coeffs: &C,
    srcs: &[&[u8]],
) where
    F: FlatBinary<Prepared = BytePrepared>
        + KernelDispatch<Prepared = BytePrepared>
        + ByteBankProvider,
    C: Coeffs<F>,
{
    if coeffs.len() == 0 {
        if !ACC {
            dst.fill(0);
        } else if const { <F as ByteBankProvider>::DEGREE < 8 } {
            <F as FlatBinary>::canonicalize_assign(dst);
        }
        return;
    }
    let adapter = ArmPoly8CoeffsAdapter {
        coeffs,
        _marker: core::marker::PhantomData,
    };
    if const { <F as ByteBankProvider>::DEGREE == 8 } {
        if ACC {
            arm_gf8::mul_add_gather_neon(token, dst, &adapter, srcs);
        } else {
            arm_gf8::mul_into_gather_neon(token, dst, &adapter, srcs);
        }
        return;
    }
    let mask = low_mask(<F as ByteBankProvider>::DEGREE) as u8;
    if ACC {
        arm_gf8::mul_add_gather_masked_neon(token, dst, &adapter, srcs, mask);
    } else {
        arm_gf8::mul_into_gather_masked_neon(token, dst, &adapter, srcs, mask);
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn byte_mul_table(table: &ScaleTable, s: u8) -> u8 {
    table.lo[usize::from(s & 0x0F)] ^ table.hi[usize::from(s >> 4)]
}

#[inline]
fn char2_zero_step<T: Copy + core::ops::BitXor<Output = T>>(
    u: T,
    v: T,
    zero: T,
    dir: ButterflyDir,
) -> (T, T) {
    match dir {
        ButterflyDir::Dit => (u, u),
        ButterflyDir::Dif => (u ^ v, zero),
        ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, u ^ v),
    }
}

#[inline]
fn char2_unit_step<T: Copy + core::ops::BitXor<Output = T>>(
    u: T,
    v: T,
    dir: ButterflyDir,
) -> (T, T) {
    match dir {
        ButterflyDir::Dit | ButterflyDir::Dif => {
            let sum = u ^ v;
            (sum, sum)
        }
        ButterflyDir::AdditiveForward => (u ^ v, u),
        ButterflyDir::AdditiveInverse => (v, u ^ v),
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn byte_butterfly<P: ByteBankProvider>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: &BytePrepared,
) {
    let mask = low_mask(P::DEGREE) as u8;
    let c = twiddle.table.coeff;
    if c == 0 {
        for (l, h) in low.iter_mut().zip(high.iter_mut()) {
            let (u_out, v_out) = char2_zero_step(*l & mask, *h & mask, 0u8, dir);
            *l = u_out;
            *h = v_out;
        }
        return;
    }
    if c == P::ONE_RAW {
        for (l, h) in low.iter_mut().zip(high.iter_mut()) {
            let (u_out, v_out) = char2_unit_step(*l & mask, *h & mask, dir);
            *l = u_out;
            *h = v_out;
        }
        return;
    }
    let table = twiddle.table;
    for (l, h) in low.iter_mut().zip(high.iter_mut()) {
        let u = *l & mask;
        let v = *h & mask;
        let (u_out, v_out) = match dir {
            ButterflyDir::Dit => {
                let sum = u ^ byte_mul_table(table, v);
                (sum, sum)
            }
            ButterflyDir::Dif => {
                let sum = u ^ v;
                (sum, byte_mul_table(table, sum))
            }
            ButterflyDir::AdditiveForward => {
                let lo = u ^ byte_mul_table(table, v);
                (lo, v ^ lo)
            }
            ButterflyDir::AdditiveInverse => {
                let hi = v ^ u;
                (u ^ byte_mul_table(table, hi), hi)
            }
        };
        *l = u_out;
        *h = v_out;
    }
}

macro_rules! impl_byte_flat_binary {
    ($ty:ty, $spec:ident) => {
        impl<S: $spec<u8>> sealed::Sealed for $ty {}

        impl<S: $spec<u8>> FlatBinary for $ty {
            type Prepared = BytePrepared;

            #[inline]
            fn prepare(coeff: Elem<Self>) -> Self::Prepared {
                let raw = usize::from(coeff.internal());
                BytePrepared {
                    table: &Self::SCALE[raw],
                    affine: Self::AFFINE[raw],
                }
            }

            #[inline]
            fn prepared_coeff(prepared: &Self::Prepared) -> Elem<Self> {
                Elem::<Self>::from_internal(prepared.table.coeff)
            }

            #[inline]
            fn backend() -> Backend {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD {
                    return crate::kernel::proof().backend();
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    let proof = crate::kernel::proof();
                    if proof.neon().is_some() {
                        return proof.backend();
                    }
                }
                Backend::Scalar
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn add_assign(dst: &mut [u8], src: &[u8]) {
                if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                    bytes::xor(dst, src);
                } else {
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    masked_xor_assign(dst, src, [mask]);
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
                if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                    bytes::sub_into_xor(dst, a, b);
                } else {
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    masked_xor_into(dst, a, b, [mask]);
                }
            }

            #[inline]
            fn add_gather_offsets(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
                if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                    bytes::xor_gather(region, dst, offsets);
                } else {
                    let live = dst.len();
                    for &start in offsets {
                        <Self as FlatBinary>::add_assign(
                            dst,
                            &region[start as usize..start as usize + live],
                        );
                    }
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn add_scalar(dst: &mut [u8], value: &Self::Prepared) {
                let c = value.table.coeff;
                if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                    if c != 0 {
                        broadcast_xor_bytes(dst, [c]);
                    }
                } else {
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    masked_xor_broadcast(dst, [c], [mask]);
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn mul_assign(dst: &mut [u8], coeff: &Self::Prepared) {
                let c = coeff.table.coeff;
                if c == Self::ONE_RAW {
                    if <Self as ByteBankProvider>::DEGREE != 8 {
                        <Self as FlatBinary>::canonicalize_assign(dst);
                    }
                    return;
                }
                if c == 0 {
                    dst.fill(0);
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !dst.is_empty() {
                    let p = x86_gf8::Prepared::from_raw(coeff.table, coeff.affine);
                    match crate::kernel::proof() {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            if !<Self as ByteBankProvider>::AES_NATIVE
                                && dst.len() >= super::routing::GF8_NIBBLE_MUL_ASSIGN_MIN
                            {
                                return x86_gf8::mul_assign_avx2(t.v3(), dst, coeff.table);
                            }
                            return x86_gf8::mul_assign_avx512(t, dst, p);
                        }
                        Proof::V3GfniCrypto(t) => {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::mul_assign_gfni::<true>(t, dst, p);
                            }
                            if dst.len() >= super::routing::GF8_NIBBLE_MUL_ASSIGN_MIN {
                                return x86_gf8::mul_assign_avx2(t.v3(), dst, coeff.table);
                            }
                            return x86_gf8::mul_assign_gfni::<false>(t, dst, p);
                        }
                        Proof::V3(t) => return x86_gf8::mul_assign_avx2(t, dst, coeff.table),
                        Proof::V2(t) => return x86_gf8::mul_assign_ssse3(t, dst, coeff.table),
                        Proof::Scalar => {}
                    }
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if !dst.is_empty() {
                    #[cfg(all(feature = "sve2", target_endian = "little"))]
                    if let Some(t) = crate::kernel::proof().sve2() {
                        return arm_sve2_gf8::mul_assign_sve2(t, dst, coeff.table);
                    }
                    if let Some(t) = crate::kernel::proof().neon() {
                        return arm_gf8::mul_assign_neon(t, dst, coeff.table);
                    }
                }
                let table = coeff.table;
                for d in dst.iter_mut() {
                    *d = byte_mul_table(table, *d);
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
            fn mul_row<const ACC: bool>(dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
                let c = coeff.table.coeff;
                if c == 0 {
                    if !ACC {
                        dst.fill(0);
                    }
                    return;
                }
                if c == Self::ONE_RAW {
                    if ACC {
                        <Self as FlatBinary>::add_assign(dst, src);
                    } else if <Self as ByteBankProvider>::DEGREE == 8 {
                        dst.copy_from_slice(src);
                    } else {
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        masked_copy_into(dst, src, [mask]);
                    }
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !dst.is_empty() {
                    let p = x86_gf8::Prepared::from_raw(coeff.table, coeff.affine);
                    match crate::kernel::proof() {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            if ACC {
                                return x86_gf8::mul_add_avx512(t, dst, p, src);
                            }
                            if nt_split(dst, 1).is_some() {
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    return x86_gf8::mul_into_gfni::<true>(
                                        t.v3_gfni_crypto(),
                                        dst,
                                        p,
                                        src,
                                    );
                                }
                                return x86_gf8::mul_into_gfni::<false>(
                                    t.v3_gfni_crypto(),
                                    dst,
                                    p,
                                    src,
                                );
                            }
                            return x86_gf8::mul_into_avx512(t, dst, p, src);
                        }
                        Proof::V3GfniCrypto(t) => {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                if ACC {
                                    return x86_gf8::mul_add_gfni::<true>(t, dst, p, src);
                                }
                                return x86_gf8::mul_into_gfni::<true>(t, dst, p, src);
                            }
                            if ACC {
                                return x86_gf8::mul_add_gfni::<false>(t, dst, p, src);
                            }
                            return x86_gf8::mul_into_gfni::<false>(t, dst, p, src);
                        }
                        Proof::V3(t) => {
                            if ACC {
                                return x86_gf8::mul_add_avx2(t, dst, coeff.table, src);
                            }
                            return x86_gf8::mul_into_avx2(t, dst, coeff.table, src);
                        }
                        Proof::V2(t) => {
                            if ACC {
                                return x86_gf8::mul_add_ssse3(t, dst, coeff.table, src);
                            }
                            return x86_gf8::mul_into_ssse3(t, dst, coeff.table, src);
                        }
                        Proof::Scalar => {}
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if !dst.is_empty()
                    && let Some(t) = crate::kernel::proof().sve2()
                {
                    return arm_poly8_mul_row_sve2::<Self, ACC>(t, dst, coeff, src);
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if !dst.is_empty()
                    && let Some(t) = crate::kernel::proof().neon()
                {
                    return arm_poly8_mul_row::<Self, ACC>(t, dst, coeff, src);
                }
                let table = coeff.table;
                if ACC {
                    if <Self as ByteBankProvider>::DEGREE == 8 {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d ^= byte_mul_table(table, s);
                        }
                    } else {
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = (*d & mask) ^ byte_mul_table(table, s);
                        }
                    }
                } else {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = byte_mul_table(table, s);
                    }
                }
            }

            #[inline]
            #[allow(clippy::too_many_lines)]
            fn scatter<const ACC: bool, C: Coeffs<Self>>(
                rows: &mut [u8],
                row_len: usize,
                coeffs: &C,
                src: &[u8],
            ) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && coeffs.len() > 0 && row_len > 0 {
                    let proof = crate::kernel::proof();
                    if ACC {
                        let adapter = Poly8CoeffsAdapter {
                            coeffs,
                            _marker: core::marker::PhantomData,
                        };
                        match proof {
                            #[cfg(feature = "simd512")]
                            Proof::V4x(t) => {
                                return x86_gf8::mul_add_scatter_avx512(
                                    t, rows, row_len, &adapter, src,
                                );
                            }
                            Proof::V3GfniCrypto(t) => {
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    return x86_gf8::mul_add_scatter_gfni::<true>(
                                        t, rows, row_len, &adapter, src,
                                    );
                                }
                                return x86_gf8::mul_add_scatter_gfni::<false>(
                                    t, rows, row_len, &adapter, src,
                                );
                            }
                            Proof::V3(t) => {
                                return x86_gf8::mul_add_scatter_avx2(
                                    t, rows, row_len, &adapter, src,
                                );
                            }
                            Proof::V2(t) => {
                                return x86_gf8::mul_add_scatter_ssse3(
                                    t, rows, row_len, &adapter, src,
                                );
                            }
                            Proof::Scalar => {}
                        }
                    } else {
                        let terms = Poly8ScatterMatrix {
                            coeffs,
                            src,
                            _marker: core::marker::PhantomData,
                        };
                        match proof {
                            #[cfg(feature = "simd512")]
                            Proof::V4x(t) => {
                                return x86_gf8::mul_into_matrix_avx512_with(
                                    t,
                                    rows,
                                    row_len,
                                    coeffs.len(),
                                    &terms,
                                );
                            }
                            Proof::V3GfniCrypto(t) => {
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    return x86_gf8::mul_into_matrix_gfni_with::<true, _>(
                                        t,
                                        rows,
                                        row_len,
                                        coeffs.len(),
                                        &terms,
                                    );
                                }
                                return x86_gf8::mul_into_matrix_gfni_with::<false, _>(
                                    t,
                                    rows,
                                    row_len,
                                    coeffs.len(),
                                    &terms,
                                );
                            }
                            Proof::V3(t) => {
                                return x86_gf8::mul_into_matrix_avx2_with(
                                    t,
                                    rows,
                                    row_len,
                                    coeffs.len(),
                                    &terms,
                                );
                            }
                            Proof::V2(t) => {
                                return x86_gf8::mul_into_matrix_ssse3_with(
                                    t,
                                    rows,
                                    row_len,
                                    coeffs.len(),
                                    &terms,
                                );
                            }
                            Proof::Scalar => {}
                        }
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if coeffs.len() > 0
                    && row_len > 0
                    && let Some(t) = crate::kernel::proof().sve2()
                {
                    return arm_poly8_scatter_sve2::<Self, ACC, C>(t, rows, row_len, coeffs, src);
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if coeffs.len() > 0
                    && row_len > 0
                    && let Some(t) = crate::kernel::proof().neon()
                {
                    return arm_poly8_scatter::<Self, ACC, C>(t, rows, row_len, coeffs, src);
                }
                shared_scatter::<Self, ACC, C>(rows, row_len, coeffs, src);
            }

            #[inline]
            fn gather<const ACC: bool, C: Coeffs<Self>>(
                dst: &mut [u8],
                coeffs: &C,
                srcs: &[&[u8]],
            ) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !dst.is_empty() {
                    if coeffs.len() == 0 {
                        if !ACC {
                            dst.fill(0);
                        }
                        return;
                    }
                    let proof = crate::kernel::proof();
                    if ACC {
                        let adapter = Poly8CoeffsAdapter {
                            coeffs,
                            _marker: core::marker::PhantomData,
                        };
                        match proof {
                            #[cfg(feature = "simd512")]
                            Proof::V4x(t) => {
                                return x86_gf8::mul_add_gather_avx512(t, dst, &adapter, srcs);
                            }
                            Proof::V3GfniCrypto(t) => {
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    return x86_gf8::mul_add_gather_gfni::<true>(
                                        t, dst, &adapter, srcs,
                                    );
                                }
                                return x86_gf8::mul_add_gather_gfni::<false>(
                                    t, dst, &adapter, srcs,
                                );
                            }
                            Proof::V3(t) => {
                                return x86_gf8::mul_add_gather_avx2(t, dst, &adapter, srcs);
                            }
                            Proof::V2(t) => {
                                return x86_gf8::mul_add_gather_ssse3(t, dst, &adapter, srcs);
                            }
                            Proof::Scalar => {}
                        }
                    } else {
                        let row_len = dst.len();
                        let terms = Poly8GatherMatrix {
                            coeffs,
                            srcs,
                            _marker: core::marker::PhantomData,
                        };
                        match proof {
                            #[cfg(feature = "simd512")]
                            Proof::V4x(t) => {
                                return x86_gf8::mul_into_matrix_avx512_with(
                                    t, dst, row_len, 1, &terms,
                                );
                            }
                            Proof::V3GfniCrypto(t) => {
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    return x86_gf8::mul_into_matrix_gfni_with::<true, _>(
                                        t, dst, row_len, 1, &terms,
                                    );
                                }
                                return x86_gf8::mul_into_matrix_gfni_with::<false, _>(
                                    t, dst, row_len, 1, &terms,
                                );
                            }
                            Proof::V3(t) => {
                                return x86_gf8::mul_into_matrix_avx2_with(
                                    t, dst, row_len, 1, &terms,
                                );
                            }
                            Proof::V2(t) => {
                                return x86_gf8::mul_into_matrix_ssse3_with(
                                    t, dst, row_len, 1, &terms,
                                );
                            }
                            Proof::Scalar => {}
                        }
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if !dst.is_empty()
                    && let Some(t) = crate::kernel::proof().sve2()
                {
                    return arm_poly8_gather_sve2::<Self, ACC, C>(t, dst, coeffs, srcs);
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if !dst.is_empty()
                    && let Some(t) = crate::kernel::proof().neon()
                {
                    return arm_poly8_gather::<Self, ACC, C>(t, dst, coeffs, srcs);
                }
                shared_gather::<Self, ACC, C>(dst, coeffs, srcs);
            }

            #[inline]
            #[allow(clippy::too_many_lines)]
            fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
                dst: &mut [u8],
                row_len: usize,
                addr: &R,
                matrix: &M,
            ) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && addr.len() > 0 && row_len > 0 {
                    let nrows = addr.len();
                    let terms = Poly8MatrixAdapter {
                        matrix,
                        _marker: core::marker::PhantomData,
                    };
                    let proof = crate::kernel::proof();
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    x86_gf8::mul_add_matrix_avx512_with(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_avx512_with(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    x86_gf8::mul_add_matrix_at_avx512_with(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_at_avx512_with(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                }
                            }
                            return;
                        }
                        Proof::V3GfniCrypto(t) => {
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    if ACC {
                                        x86_gf8::mul_add_matrix_gfni_with::<true, _>(
                                            t, dst, c_len, nrows, &terms,
                                        );
                                    } else {
                                        x86_gf8::mul_into_matrix_gfni_with::<true, _>(
                                            t, dst, c_len, nrows, &terms,
                                        );
                                    }
                                } else if ACC {
                                    x86_gf8::mul_add_matrix_gfni_with::<false, _>(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_gfni_with::<false, _>(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if <Self as ByteBankProvider>::AES_NATIVE {
                                    if ACC {
                                        x86_gf8::mul_add_matrix_at_gfni_with::<true, _, _>(
                                            t, dst, row_len, &offsets, &terms,
                                        );
                                    } else {
                                        x86_gf8::mul_into_matrix_at_gfni_with::<true, _, _>(
                                            t, dst, row_len, &offsets, &terms,
                                        );
                                    }
                                } else if ACC {
                                    x86_gf8::mul_add_matrix_at_gfni_with::<false, _, _>(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_at_gfni_with::<false, _, _>(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                }
                            }
                            return;
                        }
                        Proof::V3(t) => {
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    x86_gf8::mul_add_matrix_avx2_with(t, dst, c_len, nrows, &terms);
                                } else {
                                    x86_gf8::mul_into_matrix_avx2_with(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    x86_gf8::mul_add_matrix_at_avx2_with(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_at_avx2_with(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                }
                            }
                            return;
                        }
                        Proof::V2(t) => {
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    x86_gf8::mul_add_matrix_ssse3_with(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_ssse3_with(
                                        t, dst, c_len, nrows, &terms,
                                    );
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    x86_gf8::mul_add_matrix_at_ssse3_with(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_at_ssse3_with(
                                        t, dst, row_len, &offsets, &terms,
                                    );
                                }
                            }
                            return;
                        }
                        Proof::Scalar => {}
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if addr.len() > 0 && row_len > 0 {
                    if let Some(t) = crate::kernel::proof().sve2() {
                        let terms = ArmPoly8MatrixAdapter {
                            matrix,
                            _marker: core::marker::PhantomData,
                        };
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    arm_sve2_gf8::mul_add_matrix_sve2_with(t, dst, c_len, &terms);
                                } else {
                                    arm_sve2_gf8::mul_into_matrix_sve2_with(t, dst, c_len, &terms);
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    arm_sve2_gf8::mul_add_matrix_at_sve2_with(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                } else {
                                    arm_sve2_gf8::mul_into_matrix_at_sve2_with(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                }
                            }
                        } else {
                            #[allow(clippy::cast_possible_truncation)]
                            let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    arm_sve2_gf8::mul_matrix_masked_sve2_with::<_, false>(
                                        t, dst, c_len, &terms, mask,
                                    );
                                } else {
                                    arm_sve2_gf8::mul_matrix_masked_sve2_with::<_, true>(
                                        t, dst, c_len, &terms, mask,
                                    );
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    arm_sve2_gf8::mul_matrix_at_masked_sve2_with::<_, _, false>(
                                        t, dst, &offsets, row_len, &terms, mask,
                                    );
                                } else {
                                    arm_sve2_gf8::mul_matrix_at_masked_sve2_with::<_, _, true>(
                                        t, dst, &offsets, row_len, &terms, mask,
                                    );
                                }
                            }
                        }
                        return;
                    }
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if addr.len() > 0 && row_len > 0 {
                    if let Some(t) = crate::kernel::proof().neon() {
                        let terms = ArmPoly8MatrixAdapter {
                            matrix,
                            _marker: core::marker::PhantomData,
                        };
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    arm_gf8::mul_add_matrix_neon_with(t, dst, c_len, &terms);
                                } else {
                                    arm_gf8::mul_into_matrix_neon_with(t, dst, c_len, &terms);
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    arm_gf8::mul_add_matrix_at_neon_with(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                } else {
                                    arm_gf8::mul_into_matrix_at_neon_with(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                }
                            }
                        } else {
                            #[allow(clippy::cast_possible_truncation)]
                            let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                            if let Some(c_len) = addr.contiguous_row_len() {
                                if ACC {
                                    arm_gf8::mul_matrix_masked_neon_with::<_, false>(
                                        t, dst, c_len, &terms, mask,
                                    );
                                } else {
                                    arm_gf8::mul_matrix_masked_neon_with::<_, true>(
                                        t, dst, c_len, &terms, mask,
                                    );
                                }
                            } else {
                                let offsets = AddrOffsets(addr);
                                if ACC {
                                    arm_gf8::mul_matrix_at_masked_neon_with::<_, _, false>(
                                        t, dst, &offsets, row_len, &terms, mask,
                                    );
                                } else {
                                    arm_gf8::mul_matrix_at_masked_neon_with::<_, _, true>(
                                        t, dst, &offsets, row_len, &terms, mask,
                                    );
                                }
                            }
                        }
                        return;
                    }
                }
                shared_matrix::<Self, ACC, M, R>(dst, row_len, addr, matrix);
            }

            #[inline]
            #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
            fn matrix_rows_plan<const ACC: bool>(
                dsts: &mut [&mut [u8]],
                coeffs: &[<Self as FlatBinary>::Prepared],
                srcs: &[&[u8]],
            ) {
                if dsts.is_empty() || dsts[0].is_empty() {
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD {
                    let terms = Poly8PreparedRowsMatrix {
                        coeffs,
                        nrows: dsts.len(),
                        srcs,
                    };
                    let proof = crate::kernel::proof();
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            if ACC {
                                x86_gf8::mul_add_matrix_rows_avx512_with(t, dsts, &terms);
                            } else {
                                x86_gf8::mul_into_matrix_rows_avx512_with(t, dsts, &terms);
                            }
                            return;
                        }
                        Proof::V3GfniCrypto(t) => {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                if ACC {
                                    x86_gf8::mul_add_matrix_rows_gfni_with::<true, _>(
                                        t, dsts, &terms,
                                    );
                                } else {
                                    x86_gf8::mul_into_matrix_rows_gfni_with::<true, _>(
                                        t, dsts, &terms,
                                    );
                                }
                            } else if ACC {
                                x86_gf8::mul_add_matrix_rows_gfni_with::<false, _>(t, dsts, &terms);
                            } else {
                                x86_gf8::mul_into_matrix_rows_gfni_with::<false, _>(
                                    t, dsts, &terms,
                                );
                            }
                            return;
                        }
                        _ => {}
                    }
                }
                fallback::matrix_rows_plan::<Self, ACC>(dsts, coeffs, srcs);
            }

            #[inline]
            fn horner_lanes_into(dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !dst.is_empty() {
                    if let Some(t) = crate::kernel::proof().v3_gfni_crypto() {
                        if <Self as ByteBankProvider>::AES_NATIVE {
                            return x86_gf8::horner_lanes_gfni::<true>(
                                t,
                                <Self as ByteBankProvider>::AES_ISO,
                                dst,
                                points,
                                coeffs,
                            );
                        }
                        return x86_gf8::horner_lanes_gfni::<false>(
                            t,
                            <Self as ByteBankProvider>::AES_ISO,
                            dst,
                            points,
                            coeffs,
                        );
                    }
                }
                fallback::horner_lanes_into::<Self>(dst, points, coeffs);
            }

            #[inline]
            #[allow(clippy::collapsible_if)]
            fn mul_elementwise_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !dst.is_empty() {
                    let red = <Self as ByteBankProvider>::POLY_RED;
                    let iso = <Self as ByteBankProvider>::AES_ISO;
                    let proof = crate::kernel::proof();
                    #[cfg(feature = "simd512")]
                    if let Proof::V4x(t) = proof {
                        if dst.len() >= 64 {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::mul_elementwise_avx512::<true>(
                                    t, iso, red, dst, a, b,
                                );
                            }
                            return x86_gf8::mul_elementwise_avx512::<false>(
                                t, iso, red, dst, a, b,
                            );
                        }
                    }
                    if dst.len() >= 16 {
                        if let Some(t) = proof.v3_gfni_crypto() {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::mul_elementwise_gfni::<true>(
                                    t, iso, red, dst, a, b,
                                );
                            }
                            return x86_gf8::mul_elementwise_gfni::<false>(t, iso, red, dst, a, b);
                        }
                    }
                    if dst.len() >= 32 {
                        if let Some(t) = proof.v3() {
                            return x86_gf8::mul_elementwise_avx2(t, red, dst, a, b);
                        }
                    }
                    if dst.len() >= 16 {
                        if let Some(t) = proof.v2() {
                            return x86_gf8::mul_elementwise_ssse3(t, red, dst, a, b);
                        }
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if <Self as ByteBankProvider>::IS_POLY && !dst.is_empty() {
                    if let Some(t) = crate::kernel::proof().sve2() {
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            return arm_sve2_gf8::mul_elementwise_sve2(
                                t,
                                <Self as ByteBankProvider>::POLY_RED,
                                dst,
                                a,
                                b,
                            );
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        let red = <Self as ByteBankProvider>::POLY_RED & mask;
                        return arm_sve2_gf8::mul_elementwise_masked_sve2(
                            t,
                            <Self as ByteBankProvider>::DEGREE,
                            red,
                            mask,
                            dst,
                            a,
                            b,
                        );
                    }
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if <Self as ByteBankProvider>::IS_POLY && !dst.is_empty() {
                    if let Some(t) = crate::kernel::proof().neon() {
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            return arm_gf8::mul_elementwise_neon(
                                t,
                                <Self as ByteBankProvider>::POLY_RED,
                                dst,
                                a,
                                b,
                            );
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        let red = <Self as ByteBankProvider>::POLY_RED & mask;
                        return arm_gf8::mul_elementwise_masked_neon(
                            t,
                            <Self as ByteBankProvider>::DEGREE,
                            red,
                            mask,
                            dst,
                            a,
                            b,
                        );
                    }
                }
                let bank = Self::SCALE;
                for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
                    *d = byte_mul_table(&bank[usize::from(x)], y);
                }
            }

            #[inline]
            #[allow(clippy::collapsible_if)]
            fn mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !dst.is_empty() {
                    let red = <Self as ByteBankProvider>::POLY_RED;
                    let iso = <Self as ByteBankProvider>::AES_ISO;
                    let proof = crate::kernel::proof();
                    #[cfg(feature = "simd512")]
                    if let Proof::V4x(t) = proof {
                        if dst.len() >= 64 {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::mul_elementwise_assign_avx512::<true>(
                                    t, iso, red, dst, src,
                                );
                            }
                            return x86_gf8::mul_elementwise_assign_avx512::<false>(
                                t, iso, red, dst, src,
                            );
                        }
                    }
                    if dst.len() >= 16 {
                        if let Some(t) = proof.v3_gfni_crypto() {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::mul_elementwise_assign_gfni::<true>(
                                    t, iso, red, dst, src,
                                );
                            }
                            return x86_gf8::mul_elementwise_assign_gfni::<false>(
                                t, iso, red, dst, src,
                            );
                        }
                    }
                    if dst.len() >= 32 {
                        if let Some(t) = proof.v3() {
                            return x86_gf8::mul_elementwise_assign_avx2(t, red, dst, src);
                        }
                    }
                    if dst.len() >= 16 {
                        if let Some(t) = proof.v2() {
                            return x86_gf8::mul_elementwise_assign_ssse3(t, red, dst, src);
                        }
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if <Self as ByteBankProvider>::IS_POLY && !dst.is_empty() {
                    if let Some(t) = crate::kernel::proof().sve2() {
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            return arm_sve2_gf8::mul_elementwise_assign_sve2(
                                t,
                                <Self as ByteBankProvider>::POLY_RED,
                                dst,
                                src,
                            );
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        let red = <Self as ByteBankProvider>::POLY_RED & mask;
                        return arm_sve2_gf8::mul_elementwise_assign_masked_sve2(
                            t,
                            <Self as ByteBankProvider>::DEGREE,
                            red,
                            mask,
                            dst,
                            src,
                        );
                    }
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if <Self as ByteBankProvider>::IS_POLY && !dst.is_empty() {
                    if let Some(t) = crate::kernel::proof().neon() {
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            return arm_gf8::mul_elementwise_assign_neon(
                                t,
                                <Self as ByteBankProvider>::POLY_RED,
                                dst,
                                src,
                            );
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        let red = <Self as ByteBankProvider>::POLY_RED & mask;
                        return arm_gf8::mul_elementwise_assign_masked_neon(
                            t,
                            <Self as ByteBankProvider>::DEGREE,
                            red,
                            mask,
                            dst,
                            src,
                        );
                    }
                }
                let bank = Self::SCALE;
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = byte_mul_table(&bank[usize::from(*d)], s);
                }
            }

            #[inline]
            #[allow(clippy::collapsible_if)]
            fn butterfly_assign(
                low: &mut [u8],
                high: &mut [u8],
                dir: ButterflyDir,
                twiddle: &Self::Prepared,
            ) {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD && !low.is_empty() {
                    let p = x86_gf8::Prepared::from_raw(twiddle.table, twiddle.affine);
                    let proof = crate::kernel::proof();
                    #[cfg(feature = "simd512")]
                    if let Proof::V4x(t) = proof {
                        if low.len() >= 64 {
                            return x86_gf8::butterfly_assign_avx512(t, low, high, dir, p);
                        }
                    }
                    if low.len() >= 16 {
                        if let Some(t) = proof.v3_gfni_crypto() {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::butterfly_assign_gfni::<true>(
                                    t, low, high, dir, p,
                                );
                            }
                            return x86_gf8::butterfly_assign_gfni::<false>(t, low, high, dir, p);
                        }
                    }
                    if low.len() >= 32 {
                        if let Some(t) = proof.v3() {
                            return x86_gf8::butterfly_assign_avx2(
                                t,
                                low,
                                high,
                                dir,
                                twiddle.table,
                            );
                        }
                    }
                    if low.len() >= 16 {
                        if let Some(t) = proof.v2() {
                            return x86_gf8::butterfly_assign_ssse3(
                                t,
                                low,
                                high,
                                dir,
                                twiddle.table,
                            );
                        }
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if !low.is_empty() {
                    if let Some(t) = crate::kernel::proof().sve2() {
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            return arm_sve2_gf8::butterfly_assign_sve2(
                                t,
                                low,
                                high,
                                dir,
                                twiddle.table,
                            );
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        return arm_sve2_gf8::butterfly_assign_masked_sve2(
                            t,
                            low,
                            high,
                            dir,
                            twiddle.table,
                            mask,
                        );
                    }
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if !low.is_empty() {
                    if let Some(t) = crate::kernel::proof().neon() {
                        if twiddle.table.coeff == Self::ONE_RAW {
                            byte_butterfly::<Self>(low, high, dir, twiddle);
                            return;
                        }
                        if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                            return arm_gf8::butterfly_assign_neon(
                                t,
                                low,
                                high,
                                dir,
                                twiddle.table,
                            );
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                        return arm_gf8::butterfly_assign_masked_neon(
                            t,
                            low,
                            high,
                            dir,
                            twiddle.table,
                            mask,
                        );
                    }
                }
                byte_butterfly::<Self>(low, high, dir, twiddle);
            }

            #[inline]
            #[allow(clippy::collapsible_if)]
            fn butterfly_rows_assign<C: Coeffs<Self>>(
                low: &mut [u8],
                high: &mut [u8],
                row_len: usize,
                dir: Radix2Dir,
                twiddles: &C,
            ) {
                if low.is_empty() || row_len == 0 {
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if <Self as ByteBankProvider>::POLY_SIMD {
                    let n_rows = low.len() / row_len;
                    let proof = crate::kernel::proof();
                    let get_prep = |j: usize| -> x86_gf8::Prepared {
                        if let Some(p) = twiddles.prepared(j) {
                            x86_gf8::Prepared::from_raw(p.table, p.affine)
                        } else {
                            let raw = usize::from(twiddles.value(j).internal());
                            x86_gf8::Prepared::from_raw(&Self::SCALE[raw], Self::AFFINE[raw])
                        }
                    };
                    let get_table = |j: usize| -> &'static ScaleTable {
                        if let Some(p) = twiddles.prepared(j) {
                            p.table
                        } else {
                            &Self::SCALE[usize::from(twiddles.value(j).internal())]
                        }
                    };
                    #[cfg(feature = "simd512")]
                    if let Proof::V4x(t) = proof {
                        if row_len >= 64 {
                            return x86_gf8::butterfly_rows_assign_avx512(
                                t, low, high, row_len, n_rows, dir, get_prep,
                            );
                        }
                    }
                    if row_len >= 16 {
                        if let Some(t) = proof.v3_gfni_crypto() {
                            if <Self as ByteBankProvider>::AES_NATIVE {
                                return x86_gf8::butterfly_rows_assign_gfni::<true>(
                                    t, low, high, row_len, n_rows, dir, get_prep,
                                );
                            }
                            return x86_gf8::butterfly_rows_assign_gfni::<false>(
                                t, low, high, row_len, n_rows, dir, get_prep,
                            );
                        }
                    }
                    if row_len >= 32 {
                        if let Some(t) = proof.v3() {
                            return x86_gf8::butterfly_rows_assign_avx2(
                                t, low, high, row_len, n_rows, dir, get_table,
                            );
                        }
                    }
                    if row_len >= 16 {
                        if let Some(t) = proof.v2() {
                            return x86_gf8::butterfly_rows_assign_ssse3(
                                t, low, high, row_len, n_rows, dir, get_table,
                            );
                        }
                    }
                }
                #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                if let Some(t) = crate::kernel::proof().sve2() {
                    let n_rows = low.len() / row_len;
                    let get_table = |j: usize| -> &'static ScaleTable {
                        if let Some(p) = twiddles.prepared(j) {
                            p.table
                        } else {
                            &Self::SCALE[usize::from(twiddles.value(j).internal())]
                        }
                    };
                    if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                        return arm_sve2_gf8::butterfly_rows_assign_sve2(
                            t, low, high, row_len, n_rows, dir, get_table,
                        );
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    return arm_sve2_gf8::butterfly_rows_assign_masked_sve2(
                        t, low, high, row_len, n_rows, dir, get_table, mask,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if let Some(t) = crate::kernel::proof().neon() {
                    let n_rows = low.len() / row_len;
                    let get_table = |j: usize| -> &'static ScaleTable {
                        if let Some(p) = twiddles.prepared(j) {
                            p.table
                        } else {
                            &Self::SCALE[usize::from(twiddles.value(j).internal())]
                        }
                    };
                    if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                        return arm_gf8::butterfly_rows_assign_neon(
                            t, low, high, row_len, n_rows, dir, get_table,
                        );
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    return arm_gf8::butterfly_rows_assign_masked_neon(
                        t, low, high, row_len, n_rows, dir, get_table, mask,
                    );
                }
                shared_butterfly_rows::<Self, C>(low, high, row_len, dir, twiddles);
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn is_zero(row: &[u8]) -> bool {
                if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                    row.iter().all(|&b| b == 0)
                } else {
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    masked_is_zero(row, [mask])
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn is_equal(left: &[u8], right: &[u8]) -> bool {
                if const { <Self as ByteBankProvider>::DEGREE == 8 } {
                    left == right
                } else {
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    masked_is_equal(left, right, [mask])
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn canonicalize_assign(dst: &mut [u8]) {
                if const { <Self as ByteBankProvider>::DEGREE != 8 } {
                    let mask = low_mask(<Self as ByteBankProvider>::DEGREE) as u8;
                    masked_canonicalize_assign(dst, [mask]);
                }
            }
        }
    };
}

impl_byte_flat_binary!(Polynomial<S, u8>, BinaryPolySpec);
impl_byte_flat_binary!(Normal<S, u8>, BinaryNormalSpec);
impl_byte_flat_binary!(Cantor<S, u8>, BinaryCantorSpec);

// ---------------------------------------------------------------------------
// Degree 9..=16 (`Polynomial<S, u16>`)
// ---------------------------------------------------------------------------

#[cfg(not(feature = "std"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn poly16_mul_with<S: BinaryPolySpec<u16>>(x: u16, prep: &Poly16Prepared) -> u16 {
    let mask = low_mask(S::DEGREE) as u16;
    gf2_poly_mul_mod(u64::from(x & mask), u64::from(prep.coeff), S::POLY) as u16
}

#[cfg(feature = "std")]
#[inline]
fn poly16_tables_for<S: BinaryPolySpec<u16>>(prep: &Poly16Prepared) -> &Poly16Tables {
    prep.tables
        .get_or_init(|| Poly16Tables::build(prep.coeff, S::DEGREE, S::POLY))
}

impl<S: BinaryPolySpec<u16>> sealed::Sealed for Polynomial<S, u16> {}

impl<S: BinaryPolySpec<u16>> FlatBinary for Polynomial<S, u16> {
    type Prepared = Poly16Prepared;

    #[inline]
    fn prepare(coeff: Elem<Self>) -> Self::Prepared {
        Poly16Prepared {
            coeff: coeff.internal(),
            #[cfg(feature = "std")]
            tables: std::sync::OnceLock::new(),
        }
    }

    #[inline]
    fn prepared_coeff(prepared: &Self::Prepared) -> Elem<Self> {
        Elem::<Self>::from_internal(prepared.coeff)
    }

    #[inline]
    fn backend() -> Backend {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if crate::kernel::proof().sve2_aes().is_some() {
            return Backend::Sve2Aes;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if crate::kernel::proof().neon_aes().is_some() {
            return Backend::NeonAes;
        }
        Backend::Scalar
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn add_assign(dst: &mut [u8], src: &[u8]) {
        if const { S::DEGREE == 16 } {
            bytes::xor(dst, src);
        } else {
            let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
            masked_xor_assign(dst, src, mask);
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        if const { S::DEGREE == 16 } {
            bytes::sub_into_xor(dst, a, b);
        } else {
            let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
            masked_xor_into(dst, a, b, mask);
        }
    }

    #[inline]
    fn add_gather_offsets(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        if const { S::DEGREE == 16 } {
            bytes::xor_gather(region, dst, offsets);
        } else {
            let live = dst.len();
            for &start in offsets {
                <Self as FlatBinary>::add_assign(
                    dst,
                    &region[start as usize..start as usize + live],
                );
            }
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn add_scalar(dst: &mut [u8], value: &Self::Prepared) {
        let c = value.coeff;
        if const { S::DEGREE == 16 } {
            if c != 0 {
                broadcast_xor_bytes(dst, c.to_le_bytes());
            }
        } else {
            let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
            masked_xor_broadcast(dst, c.to_le_bytes(), mask);
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_assign(dst: &mut [u8], coeff: &Self::Prepared) {
        if coeff.coeff == 1 {
            if const { S::DEGREE != 16 } {
                <Self as FlatBinary>::canonicalize_assign(dst);
            }
            return;
        }
        if coeff.coeff == 0 {
            dst.fill(0);
            return;
        }
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_assign_poly_sve2_aes::<2>(
                t,
                dst,
                u64::from(coeff.coeff),
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_assign_poly_neon_aes::<2>(
                t,
                dst,
                u64::from(coeff.coeff),
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(feature = "std")]
        {
            let tables = poly16_tables_for::<S>(coeff);
            for d in dst.chunks_exact_mut(2) {
                let x = u16::from_le_bytes(d.try_into().unwrap());
                d.copy_from_slice(&tables.mul(x).to_le_bytes());
            }
        }
        #[cfg(not(feature = "std"))]
        {
            for d in dst.chunks_exact_mut(2) {
                let x = u16::from_le_bytes(d.try_into().unwrap());
                d.copy_from_slice(&poly16_mul_with::<S>(x, coeff).to_le_bytes());
            }
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_row<const ACC: bool>(dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        if coeff.coeff == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if coeff.coeff == 1 {
            if ACC {
                <Self as FlatBinary>::add_assign(dst, src);
            } else if const { S::DEGREE == 16 } {
                dst.copy_from_slice(src);
            } else {
                let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
                masked_copy_into(dst, src, mask);
            }
            return;
        }
        let mask = low_mask(S::DEGREE) as u16;
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_row_poly_sve2_aes::<2, ACC>(
                t,
                dst,
                u64::from(coeff.coeff),
                src,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_row_poly_neon_aes::<2, ACC>(
                t,
                dst,
                u64::from(coeff.coeff),
                src,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(feature = "std")]
        {
            let tables = poly16_tables_for::<S>(coeff);
            for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
                let prod = tables.mul(u16::from_le_bytes(s.try_into().unwrap()));
                let out = if ACC {
                    (u16::from_le_bytes(d.try_into().unwrap()) & mask) ^ prod
                } else {
                    prod
                };
                d.copy_from_slice(&out.to_le_bytes());
            }
        }
        #[cfg(not(feature = "std"))]
        {
            for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
                let prod = poly16_mul_with::<S>(u16::from_le_bytes(s.try_into().unwrap()), coeff);
                let out = if ACC {
                    (u16::from_le_bytes(d.try_into().unwrap()) & mask) ^ prod
                } else {
                    prod
                };
                d.copy_from_slice(&out.to_le_bytes());
            }
        }
    }

    #[inline]
    fn scatter<const ACC: bool, C: Coeffs<Self>>(
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) {
        shared_scatter::<Self, ACC, C>(rows, row_len, coeffs, src);
    }

    #[inline]
    fn gather<const ACC: bool, C: Coeffs<Self>>(dst: &mut [u8], coeffs: &C, srcs: &[&[u8]]) {
        shared_gather::<Self, ACC, C>(dst, coeffs, srcs);
    }

    #[inline]
    fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) {
        shared_matrix::<Self, ACC, M, R>(dst, row_len, addr, matrix);
    }

    #[inline]
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<const ACC: bool>(
        dsts: &mut [&mut [u8]],
        coeffs: &[<Self as FlatBinary>::Prepared],
        srcs: &[&[u8]],
    ) {
        fallback::matrix_rows_plan::<Self, ACC>(dsts, coeffs, srcs);
    }

    #[inline]
    fn horner_lanes_into(dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
        fallback::horner_lanes_into::<Self>(dst, points, coeffs);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_elementwise_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_elementwise_into_poly_sve2_aes::<2>(
                t,
                dst,
                a,
                b,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_elementwise_into_poly_neon_aes::<2>(
                t,
                dst,
                a,
                b,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u16;
        for ((d, x), y) in dst
            .chunks_exact_mut(2)
            .zip(a.chunks_exact(2))
            .zip(b.chunks_exact(2))
        {
            let xv = u64::from(u16::from_le_bytes(x.try_into().unwrap()) & mask);
            let yv = u64::from(u16::from_le_bytes(y.try_into().unwrap()) & mask);
            let prod = gf2_poly_mul_mod(xv, yv, S::POLY) as u16;
            d.copy_from_slice(&prod.to_le_bytes());
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_elementwise_assign_poly_sve2_aes::<2>(
                t,
                dst,
                src,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_elementwise_assign_poly_neon_aes::<2>(
                t,
                dst,
                src,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u16;
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let dv = u64::from(u16::from_le_bytes(d.try_into().unwrap()) & mask);
            let sv = u64::from(u16::from_le_bytes(s.try_into().unwrap()) & mask);
            let prod = gf2_poly_mul_mod(dv, sv, S::POLY) as u16;
            d.copy_from_slice(&prod.to_le_bytes());
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn butterfly_assign(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    ) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::butterfly_assign_poly_sve2_aes::<2>(
                t,
                low,
                high,
                dir,
                u64::from(twiddle.coeff),
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::butterfly_assign_poly_neon_aes::<2>(
                t,
                low,
                high,
                dir,
                u64::from(twiddle.coeff),
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u16;
        let c = twiddle.coeff;
        if c == 0 {
            for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
                let u = u16::from_le_bytes(l.try_into().unwrap()) & mask;
                let v = u16::from_le_bytes(h.try_into().unwrap()) & mask;
                let (u_out, v_out) = char2_zero_step(u, v, 0u16, dir);
                l.copy_from_slice(&u_out.to_le_bytes());
                h.copy_from_slice(&v_out.to_le_bytes());
            }
            return;
        }
        if c == 1 {
            for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
                let u = u16::from_le_bytes(l.try_into().unwrap()) & mask;
                let v = u16::from_le_bytes(h.try_into().unwrap()) & mask;
                let (u_out, v_out) = char2_unit_step(u, v, dir);
                l.copy_from_slice(&u_out.to_le_bytes());
                h.copy_from_slice(&v_out.to_le_bytes());
            }
            return;
        }
        #[cfg(feature = "std")]
        let tables = poly16_tables_for::<S>(twiddle);
        for (l, h) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)) {
            let u = u16::from_le_bytes(l.try_into().unwrap()) & mask;
            let v = u16::from_le_bytes(h.try_into().unwrap()) & mask;
            let mul = |x: u16| -> u16 {
                #[cfg(feature = "std")]
                {
                    tables.mul(x)
                }
                #[cfg(not(feature = "std"))]
                {
                    gf2_poly_mul_mod(u64::from(x), u64::from(c), S::POLY) as u16
                }
            };
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit => {
                    let sum = u ^ mul(v);
                    (sum, sum)
                }
                ButterflyDir::Dif => {
                    let sum = u ^ v;
                    (sum, mul(sum))
                }
                ButterflyDir::AdditiveForward => {
                    let lo = u ^ mul(v);
                    (lo, v ^ lo)
                }
                ButterflyDir::AdditiveInverse => {
                    let hi = v ^ u;
                    (u ^ mul(hi), hi)
                }
            };
            l.copy_from_slice(&u_out.to_le_bytes());
            h.copy_from_slice(&v_out.to_le_bytes());
        }
    }

    #[inline]
    fn butterfly_rows_assign<C: Coeffs<Self>>(
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if !low.is_empty()
            && row_len > 0
            && let Some(t) = crate::kernel::proof().sve2_aes()
        {
            let n_rows = low.len() / row_len;
            return arm_sve2_bin::butterfly_rows_assign_poly_sve2_aes::<2>(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| {
                    if let Some(p) = twiddles.prepared(j) {
                        u64::from(p.coeff)
                    } else {
                        u64::from(twiddles.value(j).internal())
                    }
                },
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if !low.is_empty()
            && row_len > 0
            && let Some(t) = crate::kernel::proof().neon_aes()
        {
            let n_rows = low.len() / row_len;
            return arm_bin::butterfly_rows_assign_poly_neon_aes::<2>(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| {
                    if let Some(p) = twiddles.prepared(j) {
                        u64::from(p.coeff)
                    } else {
                        u64::from(twiddles.value(j).internal())
                    }
                },
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        shared_butterfly_rows::<Self, C>(low, high, row_len, dir, twiddles);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn is_zero(row: &[u8]) -> bool {
        if const { S::DEGREE == 16 } {
            row.iter().all(|&b| b == 0)
        } else {
            let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
            masked_is_zero(row, mask)
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn is_equal(left: &[u8], right: &[u8]) -> bool {
        if const { S::DEGREE == 16 } {
            left == right
        } else {
            let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
            masked_is_equal(left, right, mask)
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn canonicalize_assign(dst: &mut [u8]) {
        if const { S::DEGREE != 16 } {
            let mask = (low_mask(S::DEGREE) as u16).to_le_bytes();
            masked_canonicalize_assign(dst, mask);
        }
    }
}

// ---------------------------------------------------------------------------
// Degree 17..=64 (`Polynomial<S, u32>`, `Polynomial<S, u64>`)
// ---------------------------------------------------------------------------

#[inline]
fn build_clmul_lut64(coeff: u32) -> [u64; 16] {
    let c = u64::from(coeff);
    let mut lut = [0u64; 16];
    lut[1] = c;
    lut[2] = c << 1;
    lut[3] = lut[2] ^ lut[1];
    lut[4] = c << 2;
    lut[5] = lut[4] ^ lut[1];
    lut[6] = lut[4] ^ lut[2];
    lut[7] = lut[4] ^ lut[3];
    lut[8] = c << 3;
    let mut i = 9;
    while i < 16 {
        lut[i] = lut[8] ^ lut[i - 8];
        i += 1;
    }
    lut
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn clmul32_mul_mod(lut: &[u64; 16], x: u32, poly: u128) -> u32 {
    let mut prod = lut[(x & 0xF) as usize]
        ^ (lut[((x >> 4) & 0xF) as usize] << 4)
        ^ (lut[((x >> 8) & 0xF) as usize] << 8)
        ^ (lut[((x >> 12) & 0xF) as usize] << 12)
        ^ (lut[((x >> 16) & 0xF) as usize] << 16)
        ^ (lut[((x >> 20) & 0xF) as usize] << 20)
        ^ (lut[((x >> 24) & 0xF) as usize] << 24)
        ^ (lut[((x >> 28) & 0xF) as usize] << 28);
    let poly64 = poly as u64;
    let poly_deg = poly64.ilog2();
    while prod != 0 {
        let cur_deg = prod.ilog2();
        if cur_deg < poly_deg {
            break;
        }
        prod ^= poly64 << (cur_deg - poly_deg);
    }
    prod as u32
}

#[inline]
fn build_clmul_lut128(coeff: u64) -> [u128; 16] {
    let c = u128::from(coeff);
    let mut lut = [0u128; 16];
    lut[1] = c;
    lut[2] = c << 1;
    lut[3] = lut[2] ^ lut[1];
    lut[4] = c << 2;
    lut[5] = lut[4] ^ lut[1];
    lut[6] = lut[4] ^ lut[2];
    lut[7] = lut[4] ^ lut[3];
    lut[8] = c << 3;
    let mut i = 9;
    while i < 16 {
        lut[i] = lut[8] ^ lut[i - 8];
        i += 1;
    }
    lut
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn clmul64_mul_mod(lut: &[u128; 16], x: u64, poly: u128) -> u64 {
    let mut prod = lut[(x & 0xF) as usize]
        ^ (lut[((x >> 4) & 0xF) as usize] << 4)
        ^ (lut[((x >> 8) & 0xF) as usize] << 8)
        ^ (lut[((x >> 12) & 0xF) as usize] << 12)
        ^ (lut[((x >> 16) & 0xF) as usize] << 16)
        ^ (lut[((x >> 20) & 0xF) as usize] << 20)
        ^ (lut[((x >> 24) & 0xF) as usize] << 24)
        ^ (lut[((x >> 28) & 0xF) as usize] << 28)
        ^ (lut[((x >> 32) & 0xF) as usize] << 32)
        ^ (lut[((x >> 36) & 0xF) as usize] << 36)
        ^ (lut[((x >> 40) & 0xF) as usize] << 40)
        ^ (lut[((x >> 44) & 0xF) as usize] << 44)
        ^ (lut[((x >> 48) & 0xF) as usize] << 48)
        ^ (lut[((x >> 52) & 0xF) as usize] << 52)
        ^ (lut[((x >> 56) & 0xF) as usize] << 56)
        ^ (lut[((x >> 60) & 0xF) as usize] << 60);
    let poly_deg = poly.ilog2();
    while prod != 0 {
        let cur_deg = prod.ilog2();
        if cur_deg < poly_deg {
            break;
        }
        prod ^= poly << (cur_deg - poly_deg);
    }
    prod as u64
}

impl<S: BinaryPolySpec<u32>> sealed::Sealed for Polynomial<S, u32> {}

impl<S: BinaryPolySpec<u32>> FlatBinary for Polynomial<S, u32> {
    type Prepared = WordPrepared<u32>;

    #[inline]
    fn prepare(coeff: Elem<Self>) -> Self::Prepared {
        WordPrepared(coeff.internal())
    }

    #[inline]
    fn prepared_coeff(prepared: &Self::Prepared) -> Elem<Self> {
        Elem::<Self>::from_internal(prepared.0)
    }

    #[inline]
    fn backend() -> Backend {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if crate::kernel::proof().sve2_aes().is_some() {
            return Backend::Sve2Aes;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if crate::kernel::proof().neon_aes().is_some() {
            return Backend::NeonAes;
        }
        Backend::Scalar
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn add_assign(dst: &mut [u8], src: &[u8]) {
        if const { S::DEGREE == 32 } {
            bytes::xor(dst, src);
        } else {
            let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
            masked_xor_assign(dst, src, mask);
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        if const { S::DEGREE == 32 } {
            bytes::sub_into_xor(dst, a, b);
        } else {
            let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
            masked_xor_into(dst, a, b, mask);
        }
    }

    #[inline]
    fn add_gather_offsets(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        if const { S::DEGREE == 32 } {
            bytes::xor_gather(region, dst, offsets);
        } else {
            let live = dst.len();
            for &start in offsets {
                <Self as FlatBinary>::add_assign(
                    dst,
                    &region[start as usize..start as usize + live],
                );
            }
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn add_scalar(dst: &mut [u8], value: &Self::Prepared) {
        let c = value.0;
        if const { S::DEGREE == 32 } {
            if c != 0 {
                broadcast_xor_bytes(dst, c.to_le_bytes());
            }
        } else {
            let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
            masked_xor_broadcast(dst, c.to_le_bytes(), mask);
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_assign(dst: &mut [u8], coeff: &Self::Prepared) {
        if coeff.0 == 1 {
            if const { S::DEGREE != 32 } {
                <Self as FlatBinary>::canonicalize_assign(dst);
            }
            return;
        }
        if coeff.0 == 0 {
            dst.fill(0);
            return;
        }
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_assign_poly_sve2_aes::<4>(
                t,
                dst,
                u64::from(coeff.0),
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_assign_poly_neon_aes::<4>(
                t,
                dst,
                u64::from(coeff.0),
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u32;
        let lut = build_clmul_lut64(coeff.0);
        for d in dst.chunks_exact_mut(4) {
            let x = u32::from_le_bytes(d.try_into().unwrap()) & mask;
            d.copy_from_slice(&clmul32_mul_mod(&lut, x, S::POLY).to_le_bytes());
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_row<const ACC: bool>(dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        if coeff.0 == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if coeff.0 == 1 {
            if ACC {
                <Self as FlatBinary>::add_assign(dst, src);
            } else if const { S::DEGREE == 32 } {
                dst.copy_from_slice(src);
            } else {
                let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
                masked_copy_into(dst, src, mask);
            }
            return;
        }
        let mask = low_mask(S::DEGREE) as u32;
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_row_poly_sve2_aes::<4, ACC>(
                t,
                dst,
                u64::from(coeff.0),
                src,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_row_poly_neon_aes::<4, ACC>(
                t,
                dst,
                u64::from(coeff.0),
                src,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let lut = build_clmul_lut64(coeff.0);
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let x = u32::from_le_bytes(s.try_into().unwrap()) & mask;
            let prod = clmul32_mul_mod(&lut, x, S::POLY);
            let out = if ACC {
                (u32::from_le_bytes(d.try_into().unwrap()) & mask) ^ prod
            } else {
                prod
            };
            d.copy_from_slice(&out.to_le_bytes());
        }
    }

    #[inline]
    fn scatter<const ACC: bool, C: Coeffs<Self>>(
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) {
        shared_scatter::<Self, ACC, C>(rows, row_len, coeffs, src);
    }

    #[inline]
    fn gather<const ACC: bool, C: Coeffs<Self>>(dst: &mut [u8], coeffs: &C, srcs: &[&[u8]]) {
        shared_gather::<Self, ACC, C>(dst, coeffs, srcs);
    }

    #[inline]
    fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) {
        shared_matrix::<Self, ACC, M, R>(dst, row_len, addr, matrix);
    }

    #[inline]
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<const ACC: bool>(
        dsts: &mut [&mut [u8]],
        coeffs: &[<Self as FlatBinary>::Prepared],
        srcs: &[&[u8]],
    ) {
        fallback::matrix_rows_plan::<Self, ACC>(dsts, coeffs, srcs);
    }

    #[inline]
    fn horner_lanes_into(dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
        fallback::horner_lanes_into::<Self>(dst, points, coeffs);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_elementwise_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_elementwise_into_poly_sve2_aes::<4>(
                t,
                dst,
                a,
                b,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_elementwise_into_poly_neon_aes::<4>(
                t,
                dst,
                a,
                b,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u32;
        for ((d, x), y) in dst
            .chunks_exact_mut(4)
            .zip(a.chunks_exact(4))
            .zip(b.chunks_exact(4))
        {
            let xv = u64::from(u32::from_le_bytes(x.try_into().unwrap()) & mask);
            let yv = u64::from(u32::from_le_bytes(y.try_into().unwrap()) & mask);
            let prod = gf2_poly_mul_mod(xv, yv, S::POLY) as u32;
            d.copy_from_slice(&prod.to_le_bytes());
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_elementwise_assign_poly_sve2_aes::<4>(
                t,
                dst,
                src,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_elementwise_assign_poly_neon_aes::<4>(
                t,
                dst,
                src,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u32;
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let dv = u64::from(u32::from_le_bytes(d.try_into().unwrap()) & mask);
            let sv = u64::from(u32::from_le_bytes(s.try_into().unwrap()) & mask);
            let prod = gf2_poly_mul_mod(dv, sv, S::POLY) as u32;
            d.copy_from_slice(&prod.to_le_bytes());
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn butterfly_assign(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    ) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::butterfly_assign_poly_sve2_aes::<4>(
                t,
                low,
                high,
                dir,
                u64::from(twiddle.0),
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::butterfly_assign_poly_neon_aes::<4>(
                t,
                low,
                high,
                dir,
                u64::from(twiddle.0),
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE) as u32;
        let c = twiddle.0;
        if c == 0 {
            for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
                let u = u32::from_le_bytes(l.try_into().unwrap()) & mask;
                let v = u32::from_le_bytes(h.try_into().unwrap()) & mask;
                let (u_out, v_out) = match dir {
                    ButterflyDir::Dit => (u, u),
                    ButterflyDir::Dif => (u ^ v, 0),
                    ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, u ^ v),
                };
                l.copy_from_slice(&u_out.to_le_bytes());
                h.copy_from_slice(&v_out.to_le_bytes());
            }
            return;
        }
        if c == 1 {
            for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
                let u = u32::from_le_bytes(l.try_into().unwrap()) & mask;
                let v = u32::from_le_bytes(h.try_into().unwrap()) & mask;
                let (u_out, v_out) = char2_unit_step(u, v, dir);
                l.copy_from_slice(&u_out.to_le_bytes());
                h.copy_from_slice(&v_out.to_le_bytes());
            }
            return;
        }
        let lut = build_clmul_lut64(c);
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = u32::from_le_bytes(l.try_into().unwrap()) & mask;
            let v = u32::from_le_bytes(h.try_into().unwrap()) & mask;
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit => {
                    let sum = u ^ clmul32_mul_mod(&lut, v, S::POLY);
                    (sum, sum)
                }
                ButterflyDir::Dif => {
                    let sum = u ^ v;
                    (sum, clmul32_mul_mod(&lut, sum, S::POLY))
                }
                ButterflyDir::AdditiveForward => {
                    let lo = u ^ clmul32_mul_mod(&lut, v, S::POLY);
                    (lo, v ^ lo)
                }
                ButterflyDir::AdditiveInverse => {
                    let hi = v ^ u;
                    (u ^ clmul32_mul_mod(&lut, hi, S::POLY), hi)
                }
            };
            l.copy_from_slice(&u_out.to_le_bytes());
            h.copy_from_slice(&v_out.to_le_bytes());
        }
    }

    #[inline]
    fn butterfly_rows_assign<C: Coeffs<Self>>(
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if !low.is_empty()
            && row_len > 0
            && let Some(t) = crate::kernel::proof().sve2_aes()
        {
            let n_rows = low.len() / row_len;
            return arm_sve2_bin::butterfly_rows_assign_poly_sve2_aes::<4>(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| {
                    if let Some(p) = twiddles.prepared(j) {
                        u64::from(p.0)
                    } else {
                        u64::from(twiddles.value(j).internal())
                    }
                },
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if !low.is_empty()
            && row_len > 0
            && let Some(t) = crate::kernel::proof().neon_aes()
        {
            let n_rows = low.len() / row_len;
            return arm_bin::butterfly_rows_assign_poly_neon_aes::<4>(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| {
                    if let Some(p) = twiddles.prepared(j) {
                        u64::from(p.0)
                    } else {
                        u64::from(twiddles.value(j).internal())
                    }
                },
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        shared_butterfly_rows::<Self, C>(low, high, row_len, dir, twiddles);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn is_zero(row: &[u8]) -> bool {
        if const { S::DEGREE == 32 } {
            row.iter().all(|&b| b == 0)
        } else {
            let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
            masked_is_zero(row, mask)
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn is_equal(left: &[u8], right: &[u8]) -> bool {
        if const { S::DEGREE == 32 } {
            left == right
        } else {
            let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
            masked_is_equal(left, right, mask)
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn canonicalize_assign(dst: &mut [u8]) {
        if const { S::DEGREE != 32 } {
            let mask = (low_mask(S::DEGREE) as u32).to_le_bytes();
            masked_canonicalize_assign(dst, mask);
        }
    }
}

impl<S: BinaryPolySpec<u64>> sealed::Sealed for Polynomial<S, u64> {}

impl<S: BinaryPolySpec<u64>> FlatBinary for Polynomial<S, u64> {
    type Prepared = WordPrepared<u64>;

    #[inline]
    fn prepare(coeff: Elem<Self>) -> Self::Prepared {
        WordPrepared(coeff.internal())
    }

    #[inline]
    fn prepared_coeff(prepared: &Self::Prepared) -> Elem<Self> {
        Elem::<Self>::from_internal(prepared.0)
    }

    #[inline]
    fn backend() -> Backend {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if crate::kernel::proof().sve2_aes().is_some() {
            return Backend::Sve2Aes;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if crate::kernel::proof().neon_aes().is_some() {
            return Backend::NeonAes;
        }
        Backend::Scalar
    }

    #[inline]
    fn add_assign(dst: &mut [u8], src: &[u8]) {
        if const { S::DEGREE == 64 } {
            bytes::xor(dst, src);
        } else {
            let mask = low_mask(S::DEGREE).to_le_bytes();
            masked_xor_assign(dst, src, mask);
        }
    }

    #[inline]
    fn sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        if const { S::DEGREE == 64 } {
            bytes::sub_into_xor(dst, a, b);
        } else {
            let mask = low_mask(S::DEGREE).to_le_bytes();
            masked_xor_into(dst, a, b, mask);
        }
    }

    #[inline]
    fn add_gather_offsets(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        if const { S::DEGREE == 64 } {
            bytes::xor_gather(region, dst, offsets);
        } else {
            let live = dst.len();
            for &start in offsets {
                <Self as FlatBinary>::add_assign(
                    dst,
                    &region[start as usize..start as usize + live],
                );
            }
        }
    }

    #[inline]
    fn add_scalar(dst: &mut [u8], value: &Self::Prepared) {
        let c = value.0;
        if const { S::DEGREE == 64 } {
            if c != 0 {
                broadcast_xor_bytes(dst, c.to_le_bytes());
            }
        } else {
            let mask = low_mask(S::DEGREE).to_le_bytes();
            masked_xor_broadcast(dst, c.to_le_bytes(), mask);
        }
    }

    #[inline]
    fn mul_assign(dst: &mut [u8], coeff: &Self::Prepared) {
        if coeff.0 == 1 {
            if const { S::DEGREE != 64 } {
                <Self as FlatBinary>::canonicalize_assign(dst);
            }
            return;
        }
        if coeff.0 == 0 {
            dst.fill(0);
            return;
        }
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_assign_poly_sve2_aes::<8>(
                t,
                dst,
                coeff.0,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_assign_poly_neon_aes::<8>(
                t,
                dst,
                coeff.0,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE);
        let lut = build_clmul_lut128(coeff.0);
        for d in dst.chunks_exact_mut(8) {
            let x = u64::from_le_bytes(d.try_into().unwrap()) & mask;
            d.copy_from_slice(&clmul64_mul_mod(&lut, x, S::POLY).to_le_bytes());
        }
    }

    #[inline]
    fn mul_row<const ACC: bool>(dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        if coeff.0 == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if coeff.0 == 1 {
            if ACC {
                <Self as FlatBinary>::add_assign(dst, src);
            } else if const { S::DEGREE == 64 } {
                dst.copy_from_slice(src);
            } else {
                let mask = low_mask(S::DEGREE).to_le_bytes();
                masked_copy_into(dst, src, mask);
            }
            return;
        }
        let mask = low_mask(S::DEGREE);
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_row_poly_sve2_aes::<8, ACC>(
                t,
                dst,
                coeff.0,
                src,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_row_poly_neon_aes::<8, ACC>(
                t,
                dst,
                coeff.0,
                src,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let lut = build_clmul_lut128(coeff.0);
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let x = u64::from_le_bytes(s.try_into().unwrap()) & mask;
            let prod = clmul64_mul_mod(&lut, x, S::POLY);
            let out = if ACC {
                (u64::from_le_bytes(d.try_into().unwrap()) & mask) ^ prod
            } else {
                prod
            };
            d.copy_from_slice(&out.to_le_bytes());
        }
    }

    #[inline]
    fn scatter<const ACC: bool, C: Coeffs<Self>>(
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) {
        shared_scatter::<Self, ACC, C>(rows, row_len, coeffs, src);
    }

    #[inline]
    fn gather<const ACC: bool, C: Coeffs<Self>>(dst: &mut [u8], coeffs: &C, srcs: &[&[u8]]) {
        shared_gather::<Self, ACC, C>(dst, coeffs, srcs);
    }

    #[inline]
    fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) {
        shared_matrix::<Self, ACC, M, R>(dst, row_len, addr, matrix);
    }

    #[inline]
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<const ACC: bool>(
        dsts: &mut [&mut [u8]],
        coeffs: &[<Self as FlatBinary>::Prepared],
        srcs: &[&[u8]],
    ) {
        fallback::matrix_rows_plan::<Self, ACC>(dsts, coeffs, srcs);
    }

    #[inline]
    fn horner_lanes_into(dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
        fallback::horner_lanes_into::<Self>(dst, points, coeffs);
    }

    #[inline]
    fn mul_elementwise_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_elementwise_into_poly_sve2_aes::<8>(
                t,
                dst,
                a,
                b,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_elementwise_into_poly_neon_aes::<8>(
                t,
                dst,
                a,
                b,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE);
        for ((d, x), y) in dst
            .chunks_exact_mut(8)
            .zip(a.chunks_exact(8))
            .zip(b.chunks_exact(8))
        {
            let xv = u64::from_le_bytes(x.try_into().unwrap()) & mask;
            let yv = u64::from_le_bytes(y.try_into().unwrap()) & mask;
            let prod = gf2_poly_mul_mod(xv, yv, S::POLY);
            d.copy_from_slice(&prod.to_le_bytes());
        }
    }

    #[inline]
    fn mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::mul_elementwise_assign_poly_sve2_aes::<8>(
                t,
                dst,
                src,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::mul_elementwise_assign_poly_neon_aes::<8>(
                t,
                dst,
                src,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE);
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let dv = u64::from_le_bytes(d.try_into().unwrap()) & mask;
            let sv = u64::from_le_bytes(s.try_into().unwrap()) & mask;
            let prod = gf2_poly_mul_mod(dv, sv, S::POLY);
            d.copy_from_slice(&prod.to_le_bytes());
        }
    }

    #[inline]
    fn butterfly_assign(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    ) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if let Some(t) = crate::kernel::proof().sve2_aes() {
            return arm_sve2_bin::butterfly_assign_poly_sve2_aes::<8>(
                t,
                low,
                high,
                dir,
                twiddle.0,
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if let Some(t) = crate::kernel::proof().neon_aes() {
            return arm_bin::butterfly_assign_poly_neon_aes::<8>(
                t,
                low,
                high,
                dir,
                twiddle.0,
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        let mask = low_mask(S::DEGREE);
        let c = twiddle.0;
        if c == 0 {
            for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
                let u = u64::from_le_bytes(l.try_into().unwrap()) & mask;
                let v = u64::from_le_bytes(h.try_into().unwrap()) & mask;
                let (u_out, v_out) = match dir {
                    ButterflyDir::Dit => (u, u),
                    ButterflyDir::Dif => (u ^ v, 0),
                    ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, u ^ v),
                };
                l.copy_from_slice(&u_out.to_le_bytes());
                h.copy_from_slice(&v_out.to_le_bytes());
            }
            return;
        }
        if c == 1 {
            for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
                let u = u64::from_le_bytes(l.try_into().unwrap()) & mask;
                let v = u64::from_le_bytes(h.try_into().unwrap()) & mask;
                let (u_out, v_out) = char2_unit_step(u, v, dir);
                l.copy_from_slice(&u_out.to_le_bytes());
                h.copy_from_slice(&v_out.to_le_bytes());
            }
            return;
        }
        let lut = build_clmul_lut128(c);
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = u64::from_le_bytes(l.try_into().unwrap()) & mask;
            let v = u64::from_le_bytes(h.try_into().unwrap()) & mask;
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit => {
                    let sum = u ^ clmul64_mul_mod(&lut, v, S::POLY);
                    (sum, sum)
                }
                ButterflyDir::Dif => {
                    let sum = u ^ v;
                    (sum, clmul64_mul_mod(&lut, sum, S::POLY))
                }
                ButterflyDir::AdditiveForward => {
                    let lo = u ^ clmul64_mul_mod(&lut, v, S::POLY);
                    (lo, v ^ lo)
                }
                ButterflyDir::AdditiveInverse => {
                    let hi = v ^ u;
                    (u ^ clmul64_mul_mod(&lut, hi, S::POLY), hi)
                }
            };
            l.copy_from_slice(&u_out.to_le_bytes());
            h.copy_from_slice(&v_out.to_le_bytes());
        }
    }

    #[inline]
    fn butterfly_rows_assign<C: Coeffs<Self>>(
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) {
        #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
        if !low.is_empty()
            && row_len > 0
            && let Some(t) = crate::kernel::proof().sve2_aes()
        {
            let n_rows = low.len() / row_len;
            return arm_sve2_bin::butterfly_rows_assign_poly_sve2_aes::<8>(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| {
                    if let Some(p) = twiddles.prepared(j) {
                        p.0
                    } else {
                        twiddles.value(j).internal()
                    }
                },
                const { &arm_sve2_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if !low.is_empty()
            && row_len > 0
            && let Some(t) = crate::kernel::proof().neon_aes()
        {
            let n_rows = low.len() / row_len;
            return arm_bin::butterfly_rows_assign_poly_neon_aes::<8>(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| {
                    if let Some(p) = twiddles.prepared(j) {
                        p.0
                    } else {
                        twiddles.value(j).internal()
                    }
                },
                const { &arm_bin::PolyBarrett::new(S::DEGREE, S::POLY) },
            );
        }
        shared_butterfly_rows::<Self, C>(low, high, row_len, dir, twiddles);
    }

    #[inline]
    fn is_zero(row: &[u8]) -> bool {
        if const { S::DEGREE == 64 } {
            row.iter().all(|&b| b == 0)
        } else {
            let mask = low_mask(S::DEGREE).to_le_bytes();
            masked_is_zero(row, mask)
        }
    }

    #[inline]
    fn is_equal(left: &[u8], right: &[u8]) -> bool {
        if const { S::DEGREE == 64 } {
            left == right
        } else {
            let mask = low_mask(S::DEGREE).to_le_bytes();
            masked_is_equal(left, right, mask)
        }
    }

    #[inline]
    fn canonicalize_assign(dst: &mut [u8]) {
        if const { S::DEGREE != 64 } {
            let mask = low_mask(S::DEGREE).to_le_bytes();
            masked_canonicalize_assign(dst, mask);
        }
    }
}
