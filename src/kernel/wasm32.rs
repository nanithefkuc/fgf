//! `wasm32` capability-token proofs and kernel entrypoint.
//!
//! Resolves an exact [`Proof`] token from [`simdispatch::Backend`] without
//! ordering comparisons (`Backend: Ord`) or bypassing `SIMD_BACKEND`.

use simdispatch::Backend;

/// Cached `wasm32` capability-token proof resolved from [`simdispatch::Selection`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Proof {
    /// Portable scalar execution.
    Scalar,
}

impl Proof {
    /// Constructs an exact capability proof for `selected`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn from_backend(_selected: Backend) -> Self {
        Self::Scalar
    }

    /// Returns the [`Backend`] attested by this cached proof.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn backend(self) -> Backend {
        match self {
            Self::Scalar => Backend::Scalar,
        }
    }
}
