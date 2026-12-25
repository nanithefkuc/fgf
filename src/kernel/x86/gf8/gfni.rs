//! GFNI GF(2^8) kernels over 32-byte lanes.
//!
//! `GF2P8MULB` is a native `GF(2)[x] / 0x11B` multiply, so an AES-native
//! coefficient is a broadcast byte; `VGF2P8AFFINEQB` applies an arbitrary
//! 8x8 GF(2) map per lane and so multiplies under every other encoding. Both
//! are pipelined but not single-cycle, which shapes every loop: the
//! single-buffer AXPY keeps four multiply chains in flight, and the blocked
//! kernels hold a destination tile in registers so the multiplier, not
//! memory, is the limit.
//!
//! Submodules split on fan shape: `single`, `scatter`, `gather`, `matrix` over
//! the family-level register-blocked row-group bodies, and `elementwise`. Every
//! entry takes an `X64V3GfniCryptoToken`.
//!
//! This file holds the seam the blocked shapes share. The coefficient is the
//! representation-erased [`Prepared`] — its affine map qword under the affine
//! multiply, its raw byte under the native one — and the bodies are generic
//! over nothing but `NATIVE`, the native-versus-affine selection the dispatch
//! layer resolves from the representation's `AES_NATIVE` constant. Each value
//! monomorphizes to one multiply with the same unroll and the same lane
//! descent.

mod elementwise;
mod gather;
mod matrix;
mod recip;
mod scatter;
mod single;

#[cfg(feature = "simd512")]
pub(super) use elementwise::inverse_byte;
pub use elementwise::{
    dot_product_gfni, horner_lanes_gfni, mul_elementwise_assign_gfni, mul_elementwise_gfni,
};
pub use gather::mul_add_gather_gfni;
pub use matrix::{
    mul_add_matrix_at_gfni_with, mul_add_matrix_gfni_with, mul_add_matrix_rows_gfni_with,
    mul_into_matrix_at_gfni_with, mul_into_matrix_gfni_with, mul_into_matrix_rows_gfni_with,
};
pub use recip::{
    div_elementwise_assign_gfni, div_elementwise_into_gfni, inv_assign_gfni, inv_into_gfni,
};
pub use scatter::mul_add_scatter_gfni;
#[cfg(any(test, feature = "internals"))]
pub use single::mul_add_gfni;
pub(crate) use single::mul_add_gfni_raw;
pub use single::{mul_assign_gfni, mul_into_gfni};

use super::PeelBody;
use crate::kernel::gf8::Prepared;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Broadcast a coefficient into a 256-bit multiply factor.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(super) fn bfactor_gfni<const NATIVE: bool>(coeff: Prepared) -> __m256i {
    if NATIVE {
        _mm256_set1_epi8(coeff.byte().cast_signed())
    } else {
        _mm256_set1_epi64x(coeff.affine.cast_signed())
    }
}

/// Broadcast a coefficient into a 128-bit multiply factor.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(super) fn bfactor_gfni_half<const NATIVE: bool>(coeff: Prepared) -> __m128i {
    if NATIVE {
        _mm_set1_epi8(coeff.byte().cast_signed())
    } else {
        _mm_set1_epi64x(coeff.affine.cast_signed())
    }
}

/// `coeff * x` over a 256-bit lane, one instruction.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(super) fn bmul_gfni<const NATIVE: bool>(x: __m256i, factor: __m256i) -> __m256i {
    if NATIVE {
        _mm256_gf2p8mul_epi8(x, factor)
    } else {
        _mm256_gf2p8affine_epi64_epi8::<0>(x, factor)
    }
}

/// `coeff * x` over a 128-bit lane, one instruction.
#[inline]
#[archmage::attune(v3_gfni_crypto)]
pub(super) fn bmul_gfni_half<const NATIVE: bool>(x: __m128i, factor: __m128i) -> __m128i {
    if NATIVE {
        _mm_gf2p8mul_epi8(x, factor)
    } else {
        _mm_gf2p8affine_epi64_epi8::<0>(x, factor)
    }
}

/// Single-row remainder AXPY (`dst ^= coeff * src`) for this field: whole
/// 32/16-byte lanes on the one-instruction multiply, sub-XMM tail on the
/// nibble bank.
///
/// Runs in the row-group bodies' matching feature context, so it calls the
/// shared `#[attune]` multiply body directly rather than the token-bearing
/// entry.
#[archmage::attune(v3_gfni_crypto)]
pub(super) fn brem_gfni<const NATIVE: bool>(dst: &mut [u8], coeff: Prepared, src: &[u8]) {
    let word = if NATIVE {
        u64::from(coeff.byte())
    } else {
        coeff.affine
    };
    single::mul_add_gfni_impl::<NATIVE, PeelBody>(dst, word, src);
}

/// The multiply factor of one coefficient, as a word the tile loop can
/// broadcast without touching a table: the `VGF2P8AFFINEQB` map on the affine
/// multiply, the raw coefficient byte on the native `GF2P8MULB` one.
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
#[archmage::attune(v3_gfni_crypto)]
pub(super) fn wfactor_gfni<const NATIVE: bool>(word: u64) -> __m256i {
    let _ = NATIVE;
    _mm256_set1_epi64x(word.cast_signed())
}
