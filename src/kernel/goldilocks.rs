//! GF(2^64 − 2^32 + 1) kernel dispatch.
//!
//! Prime-field arithmetic over 64-bit lanes. On x86 with AVX-512 (`V4x`,
//! under `simd512`) or AVX2 (`V3`) the multiply uses 32-bit-half `vpmuludq`
//! splitting and the Goldilocks split-fold (`2^64 ≡ 2^32 − 1`); SSE4.1
//! (`V2`) runs the same construction at half width. Rows at or above the
//! stage floors in [`crate::kernel::routing`] also run one fused radix-2
//! DIT butterfly stage on those tiers. Every other target runs
//! the portable [`crate::kernel::prime`] path, so the backend query
//! reports `Scalar` there. The prepared form is the canonical lane word,
//! broadcast by the kernels on entry.
//!
//! The contract implementation is the shared prime-lane generator in
//! [`crate::kernel`], which matches the cached prime strategy once per call
//! and names this module's kernels; the field's own arithmetic, lane width,
//! and fallback loops stay here.

use crate::field::goldilocks::Goldilocks;

// The shared generator's fallback arms resolve `Elem` at this expansion
// site.
use crate::field::Elem;

prime_dispatch!(Goldilocks, goldilocks, u64, goldilocks);

/// One radix-2 DIT butterfly stage over paired row groups.
///
/// Rows at or above the stage floors in [`crate::kernel::routing`] run the
/// fused single-pass stage kernels — the AVX-512 kernel under `simd512` on
/// an `Avx512` host, a shorter vector-tier row keeping the AVX2 kernel —
/// and every other shape runs the portable stage body. The prepared form
/// shares the route: the field's prepared coefficient is the canonical
/// lane word the kernels consume directly.
pub(crate) fn butterfly_dit_stage(rows: &mut [u8], row_len: usize, twiddles: &[Elem<Goldilocks>]) {
    if rows.is_empty() {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if !twiddles.is_empty() {
        match crate::kernel::routing::butterfly_backend(row_len) {
            #[cfg(feature = "simd512")]
            crate::kernel::ResidueStrategy::Avx512 => {
                crate::kernel::x86::goldilocks::butterfly_dit_stage_avx512(
                    crate::kernel::x86_v4_token(),
                    rows,
                    row_len,
                    twiddles,
                );
                return;
            }
            crate::kernel::ResidueStrategy::Avx2 => {
                crate::kernel::x86::goldilocks::butterfly_dit_stage_avx2(
                    crate::kernel::x86_v3_token(),
                    rows,
                    row_len,
                    twiddles,
                );
                return;
            }
            crate::kernel::ResidueStrategy::Scalar => {}
        }
    }
    crate::kernel::fallback::butterfly_dit_stage::<Goldilocks>(rows, row_len, twiddles);
}

/// [`butterfly_dit_stage`] over already-prepared coefficients.
///
/// The prepared coefficient is the canonical lane word, so the prepared
/// form shares the unprepared route outright.
#[cfg(feature = "alloc")]
pub(crate) fn butterfly_dit_stage_with(
    rows: &mut [u8],
    row_len: usize,
    twiddles: &[Elem<Goldilocks>],
) {
    butterfly_dit_stage(rows, row_len, twiddles);
}
