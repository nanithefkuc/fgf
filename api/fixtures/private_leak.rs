//! Feature-equality fixture: `__private` is skipped, while a leaked root item fails.

/// Present with and without the feature; a stable-path set must keep it.
pub fn stable_probe() {}

/// Present only with the feature; even `#[doc(hidden)]` root items must fail.
#[cfg(feature = "internals")]
#[doc(hidden)]
pub fn leaked_root() {}

#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod __private {
    /// Reachable only through the macro-expansion support module.
    pub trait Spec {}
}
