//! Feature-equality fixture: adding `internals` and `__private` keeps stable paths equal.

/// Present with and without the feature; a stable-path set must keep it.
pub fn stable_probe() {}

#[cfg(feature = "internals")]
pub mod internals {
    /// Reachable only through the unstable facade.
    pub fn kernel() {}
}

#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod __private {
    /// Reachable only through the macro-expansion support module.
    pub trait Spec {}
}
