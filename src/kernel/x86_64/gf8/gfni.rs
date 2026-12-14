//! GFNI GF(2^8) kernels over 32-byte lanes.
//!
//! `GF2P8MULB` multiplies natively in `GF(2)[x] / 0x11B`; `VGF2P8AFFINEQB`
//! applies an arbitrary 8x8 GF(2) map per byte lane.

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
    mul_add_matrix_at_gfni_with, mul_add_matrix_gfni_with, mul_add_matrix_rows_gfni_with,
    mul_into_matrix_at_gfni_with, mul_into_matrix_gfni_with, mul_into_matrix_rows_gfni_with,
};
pub use scatter::mul_add_scatter_gfni;
pub use single::{mul_add_gfni, mul_assign_gfni, mul_into_gfni};
#[cfg(feature = "simd512")]
pub(super) use single::{mul_add_gfni_impl, mul_assign_gfni_impl, mul_into_gfni_impl};

use super::{PeelBody, Prepared};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast a coefficient into a 256-bit multiply factor.
#[inline]
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn bfactor_gfni<const NATIVE: bool>(coeff: Prepared) -> __m256i {
    if NATIVE {
        _mm256_set1_epi8(coeff.byte().cast_signed())
    } else {
        _mm256_set1_epi64x(coeff.affine.cast_signed())
    }
}

/// Broadcast a coefficient into a 128-bit multiply factor.
#[inline]
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn bfactor_gfni_half<const NATIVE: bool>(coeff: Prepared) -> __m128i {
    if NATIVE {
        _mm_set1_epi8(coeff.byte().cast_signed())
    } else {
        _mm_set1_epi64x(coeff.affine.cast_signed())
    }
}

/// `coeff * x` over a 256-bit lane, one instruction.
#[inline]
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn bmul_gfni<const NATIVE: bool>(x: __m256i, factor: __m256i) -> __m256i {
    if NATIVE {
        _mm256_gf2p8mul_epi8(x, factor)
    } else {
        _mm256_gf2p8affine_epi64_epi8::<0>(x, factor)
    }
}

/// `coeff * x` over a 128-bit lane, one instruction.
#[inline]
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn bmul_gfni_half<const NATIVE: bool>(x: __m128i, factor: __m128i) -> __m128i {
    if NATIVE {
        _mm_gf2p8mul_epi8(x, factor)
    } else {
        _mm_gf2p8affine_epi64_epi8::<0>(x, factor)
    }
}

/// Single-row remainder AXPY (`dst ^= coeff * src`) across 32/16-byte GFNI and nibble tail.
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn brem_gfni<const NATIVE: bool>(dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    single::mul_add_gfni_impl::<NATIVE, PeelBody>(dst, coeff, src);
}

/// Resolved multiply factor word (`u64`) for tile loops.
#[inline]
pub(super) fn factor_word_gfni<const NATIVE: bool>(coeff: Prepared) -> u64 {
    if NATIVE {
        u64::from_ne_bytes([coeff.byte(); 8])
    } else {
        coeff.affine
    }
}

/// Broadcast a resolved factor word into a 256-bit multiply factor.
#[inline]
#[archmage::rite(v3_gfni_crypto)]
pub(super) fn wfactor_gfni<const NATIVE: bool>(word: u64) -> __m256i {
    let _ = NATIVE;
    _mm256_set1_epi64x(word.cast_signed())
}
