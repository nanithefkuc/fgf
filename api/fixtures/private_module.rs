//! Expansion-module exclusion fixture: `internals` and `__private` are skipped.

pub struct Stable;

mod hidden {
    pub struct Inner;
}

#[doc(hidden)]
pub mod __private {
    pub use core::marker::PhantomData;
    pub use super::Stable;
    pub use super::hidden::*;
    pub trait Spec {}
}

pub mod internals {
    pub use super::Stable;
}
