//! GF(2^8) kernels for x86 and `x86_64`.
//!
//! Submodules split on instruction set; the larger two split again on fan
//! shape. The private family-level `rows` module holds row-group execution
//! shared by the GFNI contiguous and scattered matrix walks; each body retains
//! its concrete GFNI context.
//! `ssse3` and `avx2` hold the nibble-shuffle kernels, `gfni` the
//! `GF2P8MULB`/`VGF2P8AFFINEQB` kernels at 32-byte lanes, and `avx512` the
//! same multiplies at 64-byte lanes under `simd512`. The caller's resolved
//! [`Backend`](crate::kernel::Backend) selects among them. Coefficients
//! arrive representation-erased — nibble tables, affine map qwords, or the
//! whole [`Prepared`](crate::kernel::gf8::Prepared) form — and no kernel is
//! generic over a field representation.
//!
//! - **GFNI.** `GF2P8MULB` is a native `GF(2)[x] / 0x11B` multiply across
//!   byte lanes, so an AES coefficient is nothing but a broadcast byte; every
//!   other polynomial folds its coefficient in through `VGF2P8AFFINEQB`.
//! - **Nibble shuffle (AVX2, SSSE3).** With no byte-wide multiply, `c * x`
//!   splits into `c * (x & 0xf) ^ c * (x & 0xf0)`, two `PSHUFB` lookups
//!   against a [`ScaleTable`](crate::field::binary::byte::ScaleTable).
//!
//! Buffer lengths are arbitrary, so x86 kernels descend through narrower SIMD
//! lanes before handing only the sub-XMM remainder to the scalar nibble
//! kernels in `crate::kernel::gf8`.
//!
//! Every public entry is a safe [`archmage`] capability-token function taking
//! the exact token its instructions require and asserting its own buffer
//! geometry before the loops run. This file holds the geometry checks every
//! instruction set shares, and the column blocking the `gfni` and `avx512`
//! matrix walks share.

use crate::kernel::Matrix;

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod gfni;
mod rows;
mod ssse3;

pub(crate) use avx2::{mul_add_gather_avx2_validated, multiply_vectors_avx2};
pub(super) use ssse3::hxor_128_to_u8;
pub(crate) use ssse3::multiply_vectors_ssse3;

#[cfg(any(test, feature = "internals"))]
pub use avx2::mul_add_gather_avx2;
pub use avx2::{
    dot_product_avx2, mul_add_avx2, mul_add_matrix_avx2_with, mul_add_scatter_avx2,
    mul_assign_avx2, mul_elementwise_assign_avx2, mul_elementwise_avx2, mul_into_avx2,
};
#[cfg(all(feature = "simd512", any(test, feature = "internals")))]
pub use avx512::mul_add_avx512;
#[cfg(feature = "simd512")]
pub(crate) use avx512::mul_add_avx512_raw;
#[cfg(feature = "simd512")]
pub use avx512::{
    div_elementwise_assign_avx512, div_elementwise_into_avx512, dot_product_avx512,
    inv_assign_avx512, inv_into_avx512, mul_add_gather_avx512, mul_add_matrix_at_avx512_with,
    mul_add_matrix_avx512_with, mul_add_matrix_rows_avx512_with, mul_add_scatter_avx512,
    mul_assign_avx512, mul_elementwise_assign_avx512, mul_elementwise_avx512, mul_into_avx512,
    mul_into_matrix_at_avx512_with, mul_into_matrix_avx512_with, mul_into_matrix_rows_avx512_with,
};
#[cfg(any(test, feature = "internals"))]
pub use gfni::mul_add_gfni;
#[cfg(feature = "simd")]
pub(crate) use gfni::mul_add_gfni_raw;
pub use gfni::{
    div_elementwise_assign_gfni, div_elementwise_into_gfni, dot_product_gfni, horner_lanes_gfni,
    inv_assign_gfni, inv_into_gfni, mul_add_gather_gfni, mul_add_matrix_at_gfni_with,
    mul_add_matrix_gfni_with, mul_add_matrix_rows_gfni_with, mul_add_scatter_gfni, mul_assign_gfni,
    mul_elementwise_assign_gfni, mul_elementwise_gfni, mul_into_gfni, mul_into_matrix_at_gfni_with,
    mul_into_matrix_gfni_with, mul_into_matrix_rows_gfni_with,
};
#[cfg(test)]
pub(crate) use rows::MATRIX_PREFETCH_MIN;
pub use ssse3::{
    dot_product_ssse3, mul_add_gather_ssse3, mul_add_matrix_ssse3_with, mul_add_scatter_ssse3,
    mul_add_ssse3, mul_assign_ssse3, mul_elementwise_assign_ssse3, mul_elementwise_ssse3,
    mul_into_ssse3,
};

/// The sealed instantiation selectors of the shared GF(2^8) single-row
/// bodies.
///
/// A body generic over its selector instantiates once per selector. Every
/// public single-row entry names [`EntryBody`], so its body instantiation has
/// that entry as its only caller and folds into it — no call boundary, one
/// `vzeroupper` — while the alignment peels, tail remainders, and
/// blocked-kernel remainder seams name [`PeelBody`] and keep one shared
/// out-of-line instantiation. The selectors are zero-sized markers: no
/// representation, polynomial, or per-call value crosses into a body.
pub(in crate::kernel::x86::gf8) trait BodySite:
    body_site::Sealed
{
}

/// The selector of a public entry's own body; see [`BodySite`].
pub(in crate::kernel::x86::gf8) struct EntryBody;

/// The selector of a peel, remainder, or blocked-kernel seam body; see
/// [`BodySite`].
pub(in crate::kernel::x86::gf8) struct PeelBody;

impl BodySite for EntryBody {}
impl BodySite for PeelBody {}

/// Seal of [`BodySite`](super::BodySite) to this module's two markers.
mod body_site {
    pub trait Sealed {}
    impl Sealed for super::EntryBody {}
    impl Sealed for super::PeelBody {}
}

/// How many terms a matrix row group resolves into one stack array before
/// its tile loops run.
///
/// Resolving a coefficient costs one map (or byte) read per term per row, so
/// doing it per group instead of per tile removes the per-(tile, term)
/// coefficient load, its slice bounds check, and the term pointer walk from
/// the loop the multiplier runs in. The chunk bounds the scratch array
/// (`32 * 4 * 8` bytes at the widest group); term counts above it split into
/// further passes, each of which re-reads the destination it accumulates
/// into, so the chunk is sized to keep the erasure widths that matter
/// (`k <= 32`) in a single pass.
pub(crate) const RESOLVE_CHUNK: usize = 32;

/// Geometry contract shared by the gather entries: one coefficient per
/// source, and every source exactly as long as the destination.
fn check_gather(name: &str, dst: &[u8], coeffs: usize, srcs: &[&[u8]]) {
    assert_eq!(coeffs, srcs.len(), "{name}: one coefficient per source");
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            dst.len(),
            "{name}: source {index} does not match the destination length"
        );
    }
}

/// Scattered-row geometry shared by the `_at` entries: every row in bounds and
/// pairwise disjoint.
fn check_scattered(name: &str, dst_len: usize, row_len: usize, row_starts: &[usize]) {
    for (j, &start) in row_starts.iter().enumerate() {
        let end = start
            .checked_add(row_len)
            .unwrap_or_else(|| panic!("{name}: row offset plus length overflows"));
        assert!(
            end <= dst_len,
            "{name}: row {j} spans {start}..{end} but dst is {dst_len} bytes"
        );
    }
    for (a, &sa) in row_starts.iter().enumerate() {
        for &sb in &row_starts[a + 1..] {
            let (lo, hi) = if sa <= sb { (sa, sb) } else { (sb, sa) };
            assert!(
                hi - lo >= row_len,
                "{name}: rows at {sa} and {sb} overlap for {row_len}-byte rows"
            );
        }
    }
}

/// Column-block length of the blocked matrix walks.
///
/// A matrix walk that runs more than one row group runs every group over one
/// column block before moving to the next, which bounds the source working
/// set between groups to one block per term, so later groups re-read sources
/// the first group just loaded. It is a whole number of 64-byte lanes, so
/// blocks that follow an aligned head start on a lane boundary. Its value and
/// the [`column_blocked`] trigger are measured parameters.
pub(crate) const MATRIX_COLUMN_BLOCK: usize = 4096;

/// Whether a matrix walk over `nrows` rows of `row_len` bytes runs in column
/// blocks: only when it runs more than one row group (any count but one, two,
/// or four rows under the four-two-one grouping) and the rows span more than
/// two blocks.
fn column_blocked(nrows: usize, row_len: usize) -> bool {
    (nrows == 3 || nrows > 4) && row_len > 2 * MATRIX_COLUMN_BLOCK
}

/// The column blocks `(start, len)` that tile `0..row_len` in order: a
/// leading `0..head` block when `head` is nonzero, then
/// [`MATRIX_COLUMN_BLOCK`]-byte blocks, the last taking whatever remains.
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

/// One column window of a matrix source: every term's source restricted to
/// `start..start + len`; coefficients pass through.
struct ColumnWindow<'a, M: ?Sized> {
    /// The full-row matrix source.
    inner: &'a M,
    /// First column of the window.
    start: usize,
    /// Window length in bytes.
    len: usize,
}

impl<'a, M: ?Sized> ColumnWindow<'a, M> {
    /// The `start..start + len` window of `inner`.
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
