//! Differential tests for `fgf 5.0` `x86_64` kernel entries (`bytes::xor_into_*`,
//! `butterfly_*`, `sub_into_*`, AVX-512 comparisons/canonicalization, delayed
//! residue matrices, and `residue` single-row `u8`/`u32`/`u64` lanes).
//!
//! Every test invokes concrete kernel entrypoints through [`super::tier_gate::run_entry`]
//! against [`crate::kernel::fallback`] or independent `u128 % p` oracles, straddling
//! lane/tile/scalar tails and exercising both canonical and non-canonical aliases.

mod binary_and_bytes;
mod m31_and_gld;
mod qm31;
mod residue;

use alloc::vec;
use alloc::vec::Vec;

use crate::field::dispatch::{ButterflyDir, Radix2Dir};

pub(super) const ALL_BUTTERFLY_DIRS: [ButterflyDir; 4] = [
    ButterflyDir::Dit,
    ButterflyDir::Dif,
    ButterflyDir::AdditiveForward,
    ButterflyDir::AdditiveInverse,
];

pub(super) const ALL_RADIX2_DIRS: [Radix2Dir; 2] = [Radix2Dir::Dit, Radix2Dir::Dif];

/// Converts a radix-2 butterfly direction into the corresponding general butterfly mode.
pub(super) const fn radix2_to_butterfly_dir(dir: Radix2Dir) -> ButterflyDir {
    match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    }
}

/// Deterministic byte stream with non-trivial multi-byte entropy for differential buffers.
pub(super) fn seeded_bytes(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let word = (seed ^ (seed >> 29)).to_le_bytes();
        let take = chunk.len();
        chunk.copy_from_slice(&word[..take]);
    }
    out
}

/// Owned lifetime-free matrix provider for differential tests of generic `Matrix<C>` entries.
pub(super) struct OwnedMatrix<C> {
    pub(super) nrows: usize,
    pub(super) coeffs: Vec<C>,
    pub(super) srcs: Vec<Vec<u8>>,
}

impl<C: Clone> crate::kernel::matrix_provider::Matrix<C> for OwnedMatrix<C> {
    fn len(&self) -> usize {
        self.srcs.len()
    }

    fn coefficient(&self, term: usize, row: usize) -> C {
        self.coeffs[term * self.nrows + row].clone()
    }

    fn source(&self, term: usize) -> &[u8] {
        &self.srcs[term]
    }
}

/// Allocates a scattered destination buffer padded by sentinel gaps and returns
/// non-monotonic row start offsets covering `nrows` rows of `row_len` bytes.
pub(super) fn scattered_row_buf(
    nrows: usize,
    row_len: usize,
    pad: usize,
    seed: u64,
) -> (Vec<u8>, Vec<usize>) {
    let stride = row_len + pad;
    let buf_len = if nrows == 0 { 0 } else { nrows * stride + pad };
    let buf = seeded_bytes(buf_len, seed);
    let mut offsets: Vec<usize> = (0..nrows).map(|r| pad / 2 + r * stride).collect();
    if offsets.len() >= 3 {
        offsets.swap(0, nrows - 1);
    }
    (buf, offsets)
}
