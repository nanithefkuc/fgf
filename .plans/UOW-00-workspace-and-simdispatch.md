# UOW-00: Workspace Scaffolding, `simdispatch 1.0` Pin & Build/CI Baseline

**Spec coverage:** Requirements 1, 2, 4, 14 (inventory exclusion hook)
**Depends on:** None (external prerequisite: `simdispatch 1.0` landed & green)
**Blocks:** `UOW-01`, `UOW-02` (and transitively all later units)

## Goal

Convert the single-package repository into the three-package `fgf 5` Cargo workspace (`fgf-core`, `fgf-macros`, `fgf`), upgrade to `simdispatch 1.0`, and adapt the repository build/check scripts so every `just` gate works cleanly across the workspace from day one.

## Deliverables

1. **Workspace layout (Req 1, 2):**
   - Root `Cargo.toml` becomes a Cargo workspace (with `fgf` remaining either root package or cleanly structured in `crates/fgf-core`, `crates/fgf-macros`, and root `fgf` — keeping `fgf` at root avoids breaking existing paths in `justfile`, `crate.just`, `tests/`, `examples/`, `benches/`, and `api/`).
   - Add member `crates/fgf-core`:
     - `version = "5.0.0-alpha.0"`, `edition = "2024"`, `rust-version = "1.93"`, `license = "MIT"`.
     - `#![no_std]`, zero runtime dependencies, `#![doc(hidden)]` crate root with explicit no-stability disclaimer (Req 3).
   - Add member `crates/fgf-macros`:
     - `proc-macro = true`, exact version `"=5.0.0-alpha.0"` path dependency on `fgf-core`.
     - Dependencies strictly limited to `fgf-core`, `proc-macro2`, `syn`, `quote` (Req 2).
   - Root `fgf` package:
     - Depends on `fgf-macros` by in-repo path with exact version (`version = "=5.0.0-alpha.0", path = "crates/fgf-macros"`).
     - `dev-dependencies` adds `fgf-core` by in-repo path with exact version (for differential oracle tests only — NEVER in `[dependencies]`, enforcing Req 3).
     - Preserve `fgf` feature graph (`default = ["std", "simd"]`, `alloc`, `std`, `simd`, `simd512`, `internals`, plus optional nightly `sve2` stubbed or added in `UOW-10`).
2. **`simdispatch 1.0` integration (Req 4):**
   - Bump `simdispatch` dependency from `=0.3.0` to `1.0` (exact or locked pin consistent with repo policy).
   - Remove any internal reliance on `PartialOrd`/`Ord` on `simdispatch::Backend` (replace with explicit `match` / capability-token dispatch in `src/kernel.rs` and `src/kernel/routing.rs`).
   - Ensure `simdispatch::Backend` re-export contains non-streaming tiers only (no SME).
3. **Tooling & script baseline:**
   - Verify `justfile` (do not edit — vendored) interacts cleanly with workspace Cargo commands (`cargo test -p fgf`, `cargo doc -p fgf`, etc.) and update `crate.just` where workspace flags (`--workspace` vs `-p fgf`) are needed for:
     - `features`, `features-alloc`, `cross-check`, `lint`, `doc`, `package-check`.
     - `fgf-core` `no_std` compilation check across `x86_64`, `aarch64`, `wasm32`.
   - Prepare `api/surface.py` to recognize and skip the crate's single `#[doc(hidden)]` macro-expansion support module alongside `internals` (Req 14), with a unit test in `api/test_surface.py`.
   - Confirm MSRV `1.93` builds all three workspace members with no nightly features, no const traits, no array-typed const generics, and no `generic_const_exprs` (Req 4).

## Acceptance Criteria

- `cargo metadata --no-deps` reports exactly `fgf`, `fgf-core`, `fgf-macros` with matching versions and exact path deps.
- `fgf` `[dependencies]` does NOT contain `fgf-core`; `fgf-core` has zero dependencies; `fgf-macros` depends solely on `fgf-core`, `proc-macro2`, `syn`, `quote`.
- `cargo check --workspace` and `cargo check -p fgf-core --target wasm32-unknown-unknown` succeed on MSRV 1.93.
- `api/test_surface.py` passes with the new `#[doc(hidden)]` expansion-module exclusion fixture.
- No references to `Backend: Ord` remain in `src/`, `tests/`, `examples/`, or `benches/`.

## Risks & Notes

- Keeping `fgf` as the root package (`[package]` + `[workspace]` in root `Cargo.toml`) minimizes churn to the vendored `justfile` (which runs `cargo` commands from repo root without `-p fgf` in several recipes). Verify every vendored `justfile` recipe against root-package-plus-members layout before finalizing.
- `cargo package` for `fgf-macros` and `fgf` requires publishing `fgf-core` → `fgf-macros` → `fgf` in topological order; note this in `crate.just`'s `package-check` recipe.
