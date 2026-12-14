//! Expansion-module exclusion fixture: root `use` re-export named `__private` is skipped.

pub struct Stable;

mod hidden {
    pub mod support {
        pub use super::super::Stable;
        pub trait Spec {}
    }
}

#[doc(hidden)]
pub use hidden::support as __private;
