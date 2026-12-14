//! Non-excluded `#[doc(hidden)]` items and modules still count toward one-path checks.

pub struct Stable;

#[doc(hidden)]
pub mod __private {
    pub use super::Stable;
    pub trait Spec {}
}

#[doc(hidden)]
pub mod __other {
    pub use super::Stable;
}

#[doc(hidden)]
pub use Stable as LeakedRoot;
