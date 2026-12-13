//! Consolidated integration test suite.
//!
//! Keeping the feature-uniform integration modules in a single test binary
//! avoids repeating generic finite-field monomorphization and linking across
//! separate executables. Tests that require `internals`, a custom
//! `#[global_allocator]`, or standalone 32-bit release compilation stay in
//! their own binaries (`internals`, `zero_alloc`, `gather_validation`).

#[path = "../../src/kernel/tests/fixtures.rs"]
mod fixtures;

mod algebra;
mod binary_bases;
mod binary_sqrt;
mod bits;
mod embedding;
mod extension;
mod goldilocks_wrap;
mod named_rows;
mod ops;
mod prepared_markers;
mod prime_fields;
mod relations;
mod residue;
mod residue_index;
mod residue_ops;
mod tower_forward;
