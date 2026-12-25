//! `QuadMersenne31` (`(re, im)` Mersenne31 limb pairs) kernels for `x86_64`.
//!
//! Each file is one instruction set: `avx512` under `simd512`, `avx2`, and
//! `sse42`. They share the limb arithmetic of the [`super::mersenne31`] x86
//! kernels, at `(re, im)` limb pairs.

use crate::field::mersenne31;

/// The per-row twiddle class the DIT butterfly fast paths dispatch on.
///
/// `1` needs no product; `±i` is a limb swap and a `p − x` negate; every
/// other canonical twiddle, zero included, runs the generic deferred
/// complex product.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TwiddleKind {
    /// `tw == 1 + 0i`.
    Unit,
    /// `tw == i`, the imaginary unit.
    PosI,
    /// `tw == −i`.
    NegI,
    /// Every other canonical twiddle, including zero.
    Generic,
}

/// Classify one canonical QM31 twiddle for the butterfly fast paths.
pub(super) fn twiddle_kind(tw: [u32; 2]) -> TwiddleKind {
    const NEG_I: u32 = mersenne31::MODULUS - 1;
    match tw {
        [1, 0] => TwiddleKind::Unit,
        [0, 1] => TwiddleKind::PosI,
        [0, NEG_I] => TwiddleKind::NegI,
        _ => TwiddleKind::Generic,
    }
}

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod sse42;

pub use avx2::{
    add_assign_avx2, add_assign_scalar_avx2, butterfly_dit_stage_avx2, dot_product_avx2,
    mul_add_avx2, mul_assign_avx2, mul_elementwise_assign_avx2, mul_elementwise_avx2,
    mul_into_avx2, sub_assign_avx2, sub_assign_scalar_avx2,
};
#[cfg(feature = "simd512")]
pub use avx512::{
    add_assign_avx512, add_assign_scalar_avx512, butterfly_dit_stage_avx512, dot_product_avx512,
    mul_add_avx512, mul_elementwise_avx512, mul_into_avx512, sub_assign_avx512,
    sub_assign_scalar_avx512,
};
pub use sse42::{
    add_assign_scalar_sse42, add_assign_sse42, sub_assign_scalar_sse42, sub_assign_sse42,
};
