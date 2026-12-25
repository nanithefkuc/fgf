//! Field-independent byte kernels for `x86_64`.
//!
//! XOR is the additive operation of every binary field in the crate, so it
//! reads no field layout and needs no coefficient; the population count
//! behind bit-packed GF(2) weights is the other byte operation. Each file is
//! one instruction set: `avx512` under `simd512`, `avx2`, and `sse2`. Every
//! entry is a safe [`archmage`] capability-token function over
//! reference-based intrinsics.

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod sse2;

pub use avx2::{
    and_assign_avx2, and_into_avx2, andnot_assign_avx2, count_ones_avx2, pack_avx2, parity_avx2,
    xor_broadcast_avx2,
};
#[cfg(any(test, feature = "internals"))]
pub use avx2::{xor_avx2, xor_gather_avx2};
pub(crate) use avx2::{
    xor_avx2_validated, xor_gather_avx2_validated, xor_gather_slices_avx2_validated,
};
#[cfg(feature = "simd512")]
pub use avx512::{
    and_assign_avx512, and_into_avx512, andnot_assign_avx512, count_ones_avx512, pack_avx512,
    parity_avx512,
};
#[cfg(all(feature = "simd512", any(test, feature = "internals")))]
pub use avx512::{xor_avx512, xor_gather_avx512};
#[cfg(feature = "simd512")]
pub(crate) use avx512::{
    xor_avx512_validated, xor_gather_avx512_validated, xor_gather_slices_avx512_validated,
};
pub use sse2::xor_broadcast_sse2;
#[cfg(any(test, feature = "internals"))]
pub use sse2::xor_sse2;
pub(crate) use sse2::{
    xor_gather_slices_sse2_validated, xor_gather_sse2_validated, xor_sse2_validated,
};
