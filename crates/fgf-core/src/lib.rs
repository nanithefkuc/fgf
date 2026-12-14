//! Internal validation and reference oracle crate for `fgf`.
//!
//! `fgf-core` is an internal implementation detail of `fgf` with no public
//! stability guarantee. Its API may change or be removed without notice.

#![no_std]
#![doc(hidden)]
#![deny(unsafe_code)]
#![deny(missing_docs)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::module_name_repetitions,
    clippy::must_use_candidate
)]

pub mod descriptor;
pub mod eval;
pub mod fingerprint;
pub mod group;
pub mod irreducibility;
pub mod limb;
pub mod primality;

pub use descriptor::{MAX_DEGREE, MAX_NODES};
pub use limb::{MAX_ORDER_BITS, MAX_ORDER_LIMBS, MAX_PRIME_BITS, MAX_PRIME_LIMBS};
