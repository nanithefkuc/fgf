//! Consolidated integration test suite.
//!
//! Keeping the feature-uniform integration modules in a single test binary
//! avoids repeating generic finite-field monomorphization and linking across
//! separate executables. Tests that require `internals`, standalone stack
//! budgets, Miri unsafe checks, AArch64 target suites, or standalone 32-bit
//! release compilation stay in their own binaries (`internals`, `zero_alloc`,
//! `consumers`, `gather_validation`, `v5_alloc_and_stack`, `v5_field_slice`,
//! `v5_miri_firewall`, `v5_aarch64_neon`, `v5_aarch64_sve2`).

#![allow(missing_docs)]
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

#[path = "../../src/kernel/tests/fixtures.rs"]
mod fixtures;

#[path = "../common/zero_alloc.rs"]
mod counting_alloc;

mod algebra;
mod binary_bases;
mod bits;
mod embedding;
mod extension;
mod goldilocks_wrap;
mod named_rows;
#[cfg(feature = "alloc")]
mod ops;
mod prepared_markers;
mod prime_fields;
mod relations;
mod residue;
mod residue_index;
mod residue_ops;
mod tower_forward;

mod v5_field_model;
mod v5_integers;
mod v5_kernel_engine;
#[deny(long_running_const_eval)]
#[deny(unnameable_types)]
mod v5_macros;
#[deny(unsafe_code)]
#[deny(long_running_const_eval)]
mod v5_map_laws;
#[deny(long_running_const_eval)]
mod v5_maps;
mod v5_ops;
#[deny(unsafe_code)]
#[deny(long_running_const_eval)]
mod v5_oracle_differential;
mod v5_x86_kernels;
