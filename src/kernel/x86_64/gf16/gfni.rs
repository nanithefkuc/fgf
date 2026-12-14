//! GFNI GF(2^16) kernels over 32-byte lanes.

mod butterfly;
mod elementwise;
mod gather;
mod matrix;
mod scatter;
mod single;

#[cfg(feature = "simd512")]
pub(super) use butterfly::butterfly_slice_gfni;
pub use butterfly::{butterfly_assign_gfni, butterfly_rows_assign_gfni};
pub use elementwise::{horner_lanes_gfni, mul_elementwise_assign_gfni, mul_elementwise_gfni};
pub use gather::mul_add_gather_gfni;
pub use matrix::{
    mul_add_matrix_at_gfni_with, mul_add_matrix_gfni, mul_add_matrix_gfni_with,
    mul_add_matrix_rows_gfni_with, mul_into_matrix_at_gfni_with, mul_into_matrix_gfni_with,
    mul_into_matrix_rows_gfni_with,
};
pub use scatter::mul_add_scatter_gfni;
pub use single::{mul_add_gfni, mul_assign_gfni, mul_into_gfni};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `coeff * src` for one 32-byte lane, given the source and its adjacent-exchanged self.
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn scale_gfni(src: __m256i, swapped: __m256i, same: __m256i, cross: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_gf2p8mul_epi8(src, same),
        _mm256_gf2p8mul_epi8(swapped, cross),
    )
}
