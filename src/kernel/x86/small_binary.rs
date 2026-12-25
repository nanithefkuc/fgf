//! Small binary field (`GF(4)`, `GF(8)`, `GF(16)`) `x86_64` kernels.
//!
//! Submodules split on instruction set: `ssse3` (`X64V2Token`, 16-byte lanes),
//! `avx2` (`X64V3Token`, 32-byte lanes), and `avx512` (`X64V4xToken`, 64-byte
//! lanes under `simd512`). Every entry is 100% safe `#[archmage::attune]` code
//! with zero `unsafe`.
//!
//! # Canonicalization contract
//!
//! Padded single-byte lanes (`N ∈ {2, 3, 4}`) may carry nonzero bits above
//! `mask = (1 << N) - 1`. Every kernel masks source bytes with `mask` before
//! indexing `PSHUFB`. Accumulating kernels mask destination bytes on
//! nontrivial terms (`coeff != 0 && coeff != one`). Exact `0` and `one`
//! coefficients in scatter, gather, and matrix entries preserve raw-byte
//! semantics in term order.

use crate::kernel::flat_binary::{
    div_elementwise_assign_lut, div_elementwise_lut, dot_product_lut, gather_lut, matrix_row_lut,
    mul_add_lut, mul_assign_lut, mul_elementwise_assign_lut, mul_elementwise_lut, mul_into_lut,
    scatter_row_lut,
};

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod ssse3;

pub use avx2::{
    div_elementwise_assign_avx2, div_elementwise_into_avx2, dot_product_avx2, inv_assign_avx2,
    inv_into_avx2, mul_add_avx2, mul_add_gather_avx2, mul_add_matrix_avx2, mul_add_scatter_avx2,
    mul_assign_avx2, mul_elementwise_assign_avx2, mul_elementwise_avx2, mul_into_avx2,
    mul_into_gather_avx2, mul_into_matrix_avx2, mul_into_scatter_avx2,
};
#[cfg(feature = "simd512")]
pub use avx512::{
    div_elementwise_assign_avx512, div_elementwise_into_avx512, dot_product_avx512,
    inv_assign_avx512, inv_into_avx512, mul_add_avx512, mul_add_gather_avx512,
    mul_add_matrix_avx512, mul_add_scatter_avx512, mul_assign_avx512,
    mul_elementwise_assign_avx512, mul_elementwise_avx512, mul_into_avx512, mul_into_gather_avx512,
    mul_into_matrix_avx512, mul_into_scatter_avx512,
};
pub use ssse3::{
    div_elementwise_assign_ssse3, div_elementwise_into_ssse3, dot_product_ssse3, inv_assign_ssse3,
    inv_into_ssse3, mul_add_gather_ssse3, mul_add_matrix_ssse3, mul_add_scatter_ssse3,
    mul_add_ssse3, mul_assign_ssse3, mul_elementwise_assign_ssse3, mul_elementwise_ssse3,
    mul_into_gather_ssse3, mul_into_matrix_ssse3, mul_into_scatter_ssse3, mul_into_ssse3,
};

/// Assert gather lengths match before touching `dst`.
pub(super) fn check_gather_args(name: &str, dst_len: usize, coeffs_len: usize, srcs: &[&[u8]]) {
    assert_eq!(
        coeffs_len,
        srcs.len(),
        "{name}: coeffs holds {coeffs_len} entries for {} sources",
        srcs.len()
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            dst_len,
            "{name}: source {index} is {} bytes, expected {dst_len}",
            src.len()
        );
    }
}

/// Assert scatter geometry before touching `rows`.
pub(super) fn check_scatter_args(
    name: &str,
    buf_len: usize,
    row_len: usize,
    coeffs_len: usize,
    src_len: usize,
) {
    assert_eq!(
        row_len, src_len,
        "{name}: row_len {row_len} differs from src len {src_len}"
    );
    assert!(
        coeffs_len
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= buf_len),
        "{name}: rows buffer does not hold {coeffs_len} rows of {row_len} bytes"
    );
}

/// Assert matrix geometry before touching `rows`.
pub(super) fn check_matrix_args(
    name: &str,
    buf_len: usize,
    row_len: usize,
    nrows: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= buf_len),
        "{name}: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    assert_eq!(
        coeff_rows.len(),
        srcs.len(),
        "{name}: coeff_rows has {} entries for {} sources",
        coeff_rows.len(),
        srcs.len()
    );
    for (term, (&coeffs, &src)) in coeff_rows.iter().zip(srcs).enumerate() {
        assert_eq!(
            coeffs.len(),
            nrows,
            "{name}: term {term} supplies {} coefficients for {nrows} rows",
            coeffs.len()
        );
        assert_eq!(
            src.len(),
            row_len,
            "{name}: source {term} is {} bytes, expected {row_len}",
            src.len()
        );
    }
}

/// Split `buf` into 4 contiguous `row_len`-byte mutable slices.
#[inline]
pub(super) fn split_rows_mut_4(buf: &mut [u8], row_len: usize) -> [&mut [u8]; 4] {
    let (r0, rest) = buf.split_at_mut(row_len);
    let (r1, rest) = rest.split_at_mut(row_len);
    let (r2, r3) = rest.split_at_mut(row_len);
    [r0, r1, r2, r3]
}
