//! Fan–Paar GF(2^16) kernels, split by instruction set.

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod gfni;
mod ssse3;

pub use avx2::{mul_add_avx2, mul_assign_avx2, mul_into_avx2};
#[cfg(feature = "simd512")]
pub use avx512::{
    mul_add_avx512, mul_add_gather_avx512, mul_add_matrix_avx512_with,
    mul_add_matrix_rows_avx512_with, mul_add_scatter_avx512, mul_assign_avx512,
    mul_elementwise_assign_avx512, mul_elementwise_avx512, mul_into_avx512, mul_into_gather_avx512,
    mul_into_matrix_avx512_with, mul_into_matrix_rows_avx512_with,
};
#[cfg(feature = "internals")]
pub use gfni::{FpCoeffs, mul_add_matrix_gfni};
pub use gfni::{
    fp_tower_coeff, mul_add_gather_gfni, mul_add_gfni, mul_add_matrix_gfni_with,
    mul_add_matrix_rows_gfni_with, mul_add_scatter_gfni, mul_assign_gfni,
    mul_elementwise_assign_gfni, mul_elementwise_gfni, mul_into_gather_gfni, mul_into_gfni,
    mul_into_matrix_gfni_with, mul_into_matrix_rows_gfni_with,
};
pub use ssse3::{mul_add_ssse3, mul_assign_ssse3, mul_into_ssse3};
