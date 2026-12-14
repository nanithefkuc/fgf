//! GF(2^8) kernels for `x86_64`.
//!
//! Submodules split on instruction set; the larger two split again on fan
//! shape. The private family-level `rows` module holds row-group execution
//! shared by the GFNI contiguous and scattered matrix walks; each body retains
//! its concrete GFNI context.
//! - `ssse3` and `avx2` hold the nibble-shuffle kernels (`PSHUFB` against a `ScaleTable`),
//! - `gfni` holds `GF2P8MULB`/`VGF2P8AFFINEQB` kernels at 32-byte lanes, and
//! - `avx512` holds the same multiplies at 64-byte lanes under `simd512`.
//!
//! Coefficients arrive representation-erased — nibble tables, affine map
//! qwords, or [`Prepared`] — and no kernel is generic over a field
//! representation.

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod gfni;
mod rows;
mod ssse3;

use crate::field::dispatch::ButterflyDir;
use crate::kernel::matrix_provider::Matrix;
use crate::kernel::tables::{NibbleTable, ScaleTable, ZERO_TABLE};

#[allow(unused_imports)]
pub(crate) use avx2::multiply_vectors_avx2;
#[allow(unused_imports)]
pub(crate) use ssse3::multiply_vectors_ssse3;

pub use avx2::{
    butterfly_assign_avx2, butterfly_rows_assign_avx2, mul_add_avx2, mul_add_gather_avx2,
    mul_add_matrix_at_avx2_with, mul_add_matrix_avx2_with, mul_add_scatter_avx2, mul_assign_avx2,
    mul_elementwise_assign_avx2, mul_elementwise_avx2, mul_into_avx2, mul_into_matrix_at_avx2_with,
    mul_into_matrix_avx2_with,
};
#[cfg(feature = "simd512")]
pub use avx512::{
    butterfly_assign_avx512, butterfly_rows_assign_avx512, mul_add_avx512, mul_add_gather_avx512,
    mul_add_matrix_at_avx512_with, mul_add_matrix_avx512_with, mul_add_matrix_rows_avx512_with,
    mul_add_scatter_avx512, mul_assign_avx512, mul_elementwise_assign_avx512,
    mul_elementwise_avx512, mul_into_avx512, mul_into_matrix_at_avx512_with,
    mul_into_matrix_avx512_with, mul_into_matrix_rows_avx512_with,
};
pub use gfni::{
    butterfly_assign_gfni, butterfly_rows_assign_gfni, horner_lanes_gfni, mul_add_gather_gfni,
    mul_add_gfni, mul_add_matrix_at_gfni_with, mul_add_matrix_gfni_with,
    mul_add_matrix_rows_gfni_with, mul_add_scatter_gfni, mul_assign_gfni,
    mul_elementwise_assign_gfni, mul_elementwise_gfni, mul_into_gfni, mul_into_matrix_at_gfni_with,
    mul_into_matrix_gfni_with, mul_into_matrix_rows_gfni_with,
};
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use rows::MATRIX_PREFETCH_MIN;
pub use ssse3::{
    butterfly_assign_ssse3, butterfly_rows_assign_ssse3, mul_add_gather_ssse3,
    mul_add_matrix_at_ssse3_with, mul_add_matrix_ssse3_with, mul_add_scatter_ssse3, mul_add_ssse3,
    mul_assign_ssse3, mul_elementwise_assign_ssse3, mul_elementwise_ssse3,
    mul_into_matrix_at_ssse3_with, mul_into_matrix_ssse3_with, mul_into_ssse3,
};

/// Representation-erased GF(2^8) multiplier state for `x86_64` kernels.
///
/// Carries both the nibble lookup tables (consumed by SSSE3, AVX2, and scalar
/// tails) and the 8x8 GF(2) affine matrix qword (consumed by GFNI and AVX-512).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    /// Nibble multiplication table pair (`lo`, `hi`) for `PSHUFB` and scalar tails.
    pub table: &'static ScaleTable,
    /// `VGF2P8AFFINEQB` matrix qword encoding multiplication by this coefficient.
    pub affine: u64,
}

impl Prepared {
    /// Constructs a prepared GF(2^8) coefficient from a nibble table and affine map qword.
    #[inline]
    #[must_use]
    pub const fn from_raw(table: &'static ScaleTable, affine: u64) -> Self {
        Self { table, affine }
    }

    /// Resolves a Fan-Paar byte coefficient against the shared scale bank.
    #[inline]
    #[must_use]
    pub fn fan_paar(raw: u8) -> Self {
        Self {
            table: crate::kernel::tables::fp_scale_table_entry(raw),
            affine: 0,
        }
    }

    /// Raw coefficient byte encoded in this prepared coefficient.
    #[inline]
    #[must_use]
    pub const fn byte(self) -> u8 {
        self.table.coeff
    }

    /// Prepared representation of additive zero.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            table: &ZERO_TABLE,
            affine: 0,
        }
    }

    /// Returns `true` if this coefficient is zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.table.coeff == 0
    }
}

/// Random access to prepared GF(2^8) coefficients for scatter and gather entries.
pub trait Coeffs {
    /// Number of coefficients in this sequence.
    fn count(&self) -> usize;

    /// Returns the prepared coefficient at `index`.
    fn resolved(&self, index: usize) -> Prepared;

    /// Returns the raw coefficient byte at `index`.
    #[inline]
    fn byte(&self, index: usize) -> u8 {
        self.resolved(index).byte()
    }

    /// Returns the `VGF2P8AFFINEQB` matrix qword at `index`.
    #[inline]
    fn affine(&self, index: usize) -> u64 {
        self.resolved(index).affine
    }

    /// Returns the nibble scale table at `index`.
    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        self.resolved(index).table
    }
}

impl Coeffs for [Prepared] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

#[cfg(feature = "alloc")]
impl Coeffs for alloc::vec::Vec<Prepared> {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

impl<const N: usize> Coeffs for [Prepared; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

/// `dst ^= coeff * src` via split-nibble lookup.
#[inline]
pub(crate) fn mul_add_nibble(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let (lo, hi) = table.halves();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= lo[(s & 0x0f) as usize] ^ hi[(s >> 4) as usize];
    }
}

/// `dst = coeff * dst` via split-nibble lookup.
#[inline]
pub(crate) fn mul_assign_nibble(dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    for d in dst.iter_mut() {
        *d = lo[(*d & 0x0f) as usize] ^ hi[(*d >> 4) as usize];
    }
}

/// `dst = coeff * src` via split-nibble lookup.
#[inline]
pub(crate) fn mul_into_nibble(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let (lo, hi) = table.halves();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = lo[(s & 0x0f) as usize] ^ hi[(s >> 4) as usize];
    }
}

/// Single-pass scalar char-2 butterfly tail via split-nibble lookup.
#[inline]
pub(crate) fn tail_butterfly_nibble(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
) {
    debug_assert_eq!(low.len(), high.len());
    let (lo_tbl, hi_tbl) = table.halves();
    let mul = |x: u8| lo_tbl[(x & 0x0f) as usize] ^ hi_tbl[(x >> 4) as usize];
    match dir {
        ButterflyDir::Dit => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let out = *a ^ mul(*b);
                *a = out;
                *b = out;
            }
        }
        ButterflyDir::Dif => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let diff = *a ^ *b;
                *a = diff;
                *b = mul(diff);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let out_lo = *a ^ mul(*b);
                let out_hi = *b ^ out_lo;
                *a = out_lo;
                *b = out_hi;
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let out_hi = *b ^ *a;
                *a ^= mul(out_hi);
                *b = out_hi;
            }
        }
    }
}

/// Sealed instantiation selector for the shared GF(2^8) single-row bodies.
pub(in crate::kernel::x86_64::gf8) trait BodySite:
    body_site::Sealed
{
}

/// Selector for a public entry's own body.
pub(in crate::kernel::x86_64::gf8) struct EntryBody;

/// Selector for a peel, remainder, or blocked-kernel seam body.
pub(in crate::kernel::x86_64::gf8) struct PeelBody;

impl BodySite for EntryBody {}
impl BodySite for PeelBody {}

mod body_site {
    pub trait Sealed {}
    impl Sealed for super::EntryBody {}
    impl Sealed for super::PeelBody {}
}

/// How many terms a matrix row group resolves into one stack array before its tile loops run.
pub(crate) const RESOLVE_CHUNK: usize = 32;

/// Column-block length of the blocked matrix walks.
pub(crate) const MATRIX_COLUMN_BLOCK: usize = 4096;

/// Whether a matrix walk over `nrows` rows of `row_len` bytes runs in column blocks.
fn column_blocked(nrows: usize, row_len: usize) -> bool {
    (nrows == 3 || nrows > 4) && row_len > 2 * MATRIX_COLUMN_BLOCK
}

/// Column blocks `(start, len)` tiling `0..row_len` in order.
fn column_blocks(row_len: usize, head: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut start = 0;
    let mut end = if head == 0 { MATRIX_COLUMN_BLOCK } else { head };
    core::iter::from_fn(move || {
        if start >= row_len {
            return None;
        }
        let stop = end.min(row_len);
        let block = (start, stop - start);
        start = stop;
        end = stop.saturating_add(MATRIX_COLUMN_BLOCK);
        Some(block)
    })
}

/// One column window of a matrix source.
struct ColumnWindow<'a, M: ?Sized> {
    inner: &'a M,
    start: usize,
    len: usize,
}

impl<'a, M: ?Sized> ColumnWindow<'a, M> {
    fn new(inner: &'a M, start: usize, len: usize) -> Self {
        Self { inner, start, len }
    }
}

impl<C, M: Matrix<C> + ?Sized> Matrix<C> for ColumnWindow<'_, M> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> C {
        self.inner.coefficient(term, row)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        &self.inner.source(term)[self.start..self.start + self.len]
    }
}
