//! Field maps ([`Embedding`], [`Isomorphism`], [`Compose`]) between compatible
//! characteristic fields.
//!
//! # Security
//!
//! Map construction, coordinate decomposition, and evaluation are
//! **variable-time** and **unsuitable for secret or cryptographic data**.
//!
//! # Generator and Root-of-Unity Orientation
//!
//! Canonical and caller-supplied maps are ring homomorphisms fixing the prime
//! subfield. In general, embeddings and isomorphisms do **not** preserve
//! [`HasGenerator`](crate::HasGenerator) or
//! [`HasTwoAdicRoot`](crate::HasTwoAdicRoot) orientations (nor map a source
//! generator to a target generator or root of unity), except where explicitly
//! frozen by shipped-field fixtures.

pub use crate::field::embedding::{Compose, Embedding, ImageError, Isomorphism};
