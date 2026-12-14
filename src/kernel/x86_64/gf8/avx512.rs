//! AVX-512 GF(2^8) kernels over 64-byte lanes, under `simd512`.

mod butterfly;
mod elementwise;
mod gather;
mod matrix;
mod scatter;
mod single;

pub use butterfly::{butterfly_assign_avx512, butterfly_rows_assign_avx512};
pub use elementwise::{mul_elementwise_assign_avx512, mul_elementwise_avx512};
pub use gather::mul_add_gather_avx512;
pub use matrix::{
    mul_add_matrix_at_avx512_with, mul_add_matrix_avx512_with, mul_add_matrix_rows_avx512_with,
    mul_into_matrix_at_avx512_with, mul_into_matrix_avx512_with, mul_into_matrix_rows_avx512_with,
};
pub use scatter::mul_add_scatter_avx512;
pub use single::{mul_add_avx512, mul_assign_avx512, mul_into_avx512};

use super::{PeelBody, Prepared};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast a coefficient affine map into a 512-bit multiply factor.
#[inline]
#[archmage::rite(v4x, import_intrinsics)]
pub(super) fn bfactor_avx512(map: u64) -> __m512i {
    _mm512_set1_epi64(map.cast_signed())
}

/// `map * x` over a 512-bit lane: `VGF2P8AFFINEQB` with zero XOR constant.
#[inline]
#[archmage::rite(v4x, import_intrinsics)]
pub(super) fn bmul_avx512(x: __m512i, factor: __m512i) -> __m512i {
    _mm512_gf2p8affine_epi64_epi8::<0>(x, factor)
}

/// Single-row remainder AXPY over 64-byte lanes, descending to GFNI/nibble.
#[archmage::rite(v4x, import_intrinsics)]
pub(super) fn brem_avx512(dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    single::mul_add_avx512_impl::<PeelBody>(dst, coeff, src);
}

/// Sub-lane remainder below one 64-byte lane: 32/16-byte affine bodies and nibble tail.
#[inline]
#[archmage::rite(v4x, import_intrinsics)]
pub(super) fn brem_avx512_half(dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    super::gfni::mul_add_gfni_impl::<false, PeelBody>(dst, coeff, src);
}

/// Bytes of lead-in that align 64-byte accesses on a cache-line boundary.
#[inline]
pub(super) fn peel_avx512(ptr: *const u8, len: usize) -> usize {
    let head = ptr.align_offset(64);
    if head == usize::MAX || head >= len {
        0
    } else {
        head
    }
}
