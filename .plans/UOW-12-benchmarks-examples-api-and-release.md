# UOW-12: Benchmarks, Examples, API Surface Inventory, Docs & Release Acceptance

**Spec coverage:** Requirements 1, 4, 8, 14, 33, 52, 53 (plus 5.x compatibility policy & Locked Decision A5)
**Depends on:** `UOW-10a`, `UOW-10`, `UOW-11` *(plus external published `simdispatch 1.0`, registry-compatible `zlimb`, and native Orange Pi 6 (CIX P1) verification)*
**Blocks:** `fgf 5.0.0` release

## Goal

Migrate every example, benchmark harness, API/coverage script, and documentation artifact to the `fgf 5.0` surface, regenerate and audit the v5 API inventory across all targets and feature sets, and execute the full `just validate` + `just release-accept` + multi-crate packaging gate.

## Deliverables

1. **Examples migration (`examples/`, Req 53 — Review #12):**
   - Port all 13 educational examples (`backend_report`, `basis_maps`, `binary_syndrome`, `custom_extensions`, `embeddings`, `extension_fields`, `field_arithmetic`, `generic_prime`, `packed_no_alloc`, `peel_probe`, `prime_vectors`, `shard_recovery`, `streaming_encode`) to `fgf 5.0`:
     - Use nominal shipped fields, `fgf::field!`, `fgf::elem!`, `FieldSlice<F>` expressions, `maps::Compose`, `ops::butterfly_*`, and `Nat`/`Uint`.
   - Keep `peel_probe` (which requires `std` + `alloc` as a timing diagnostic) **excluded** from the `alloc`-without-`std` `just examples` subset, and keep `backend_report` in its dedicated backend-reporting/acceptance checks.
   - Ensure `just examples` passes across default features, `alloc` without `std` (excluding `peel_probe`), and the allocation-free subset with `--no-default-features`.
2. **Benchmarks, workspace selection & surface tooling migration (`benches/`, `benchmarks/`, `api/`, `crate.just` — Review #11 & #12):**
   - Update `benches/kernels.rs`, `benches/operations/`, `benches/surfaces/`, `benches/field_maps.rs`, `benches/prime_ntt.rs`, `benches/compare.rs`, and `benches/compare/` packages to the v5 API (including new fused butterfly panels, `FieldSlice` parity checks, wide-prime panels, and updated `benches/call_sites.json` / `benches/surface_manifest.json` / `benches/coverage_exceptions.json`).
   - Update `benches/bench_pair.py` (`stage_snapshot_directory`, `overlay_snapshot`, `cargo_metadata` checks) for **multi-crate workspace staging** preserving each arm's library sources and member crates (`crates/fgf-core`, `crates/fgf-macros`), enforcing valid paired-benchmark rules (matched adapter harness or within-`v5` baseline).
   - Keep the three `benches/compare/*` packages (`gf8`, `gf16`, `prime`) isolated from root workspace resolution via root `[workspace.exclude]` (or standalone `[workspace]` tables), verifying `just comparisons-check` passes independently.
   - Update `api/kernel_registry.py` and `api/test_kernel_registry.py` for `src/kernel/x86_64/` paths and collapsed `KernelDispatch` / butterfly entries.
   - Update `crate.just`:
     - Add explicit `test-workspace` coverage so `fgf`, `fgf-core`, and `fgf-macros` are all tested explicitly alongside root-package `just` gates.
     - Fix `cross-check` to build explicit stable features (`cargo check --target ... --no-default-features --features {{API_STABLE_FEATURES}},internals --lib` plus `--no-default-features` / default) on `aarch64-unknown-linux-gnu` and `wasm32-unknown-unknown`, keeping nightly `sve2` in the separate `test-aarch64-sve2` QEMU job (plus stable `test-aarch64-neon` QEMU job).
     - Fix `_api-generate`, `api-semver`, and `api-semver-release` metadata queries to select `fgf` explicitly (`.packages[] | select(.name == "{{CRATE}}")`, never `.packages[0]`), and account explicitly for experimental off-default `sve2` in the `API_STABLE_FEATURES` check so `sve2` never enters the stable inventory.
     - Update `COV_IGNORE_GFNI`, `COV_IGNORE_AVX512`, `COV_IGNORE_DISPATCH` (and any documented AArch64 ISA exclusions) to match `src/kernel/x86_64/...` / `src/kernel/aarch64/...` with documented justifications in `AGENTS.md`.
     - Verify `just benchmark-check` and `just comparisons-check` pass.
3. **API inventory regeneration & one-path audit (`api/inventory/`, `api/metadata.txt`, Req 14, 53):**
   - Verify `api/surface.py` skips ONLY `internals` and the single `#[doc(hidden)]` macro-expansion module, enforcing one canonical path per stable item across `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, and `wasm32-unknown-unknown` in all four feature configurations (`portable`, `alloc`, `default`, `all`).
   - Audit that ZERO removed 4.x items (SPEC-019 §Removed from the 4.x surface) remain anywhere in the generated inventory, and every normative 5.0 item from SPEC-019 §Interface is present at its exact canonical module path.
   - Run `just api-update` inside the authorized v5 API change to commit the clean `5.0` `api/inventory/` and `api/metadata.txt`, then confirm `just api` passes cleanly.
   - **Publication-prep dependency & workspace reconciliation (A5, Review #12):**
     - Pin `simdispatch` to published `1.0` in `Cargo.toml` and `Cargo.lock`.
     - Replace the development git dependency on `zlimb` with a published registry-compatible pin if retained.
     - Reconcile the shared runtime dependency allowlist (`just deps` / umbrella `tooling/justfile` `EXTERNAL` / `ECOSYSTEM`) across the three-crate workspace while keeping `justfile` synced verbatim from the umbrella.
     - Verify all three packaged archives (`fgf-core` → `fgf-macros` → `fgf`) **together** in an isolated local registry/unpacked staging build (`package-check`) and update `msrv-locked` — never relying on `--no-verify` or separate dry runs that cannot resolve unpublished workspace dependencies.
4. **Documentation & repository guidelines (`AGENTS.md`, `README.md`, `CHANGELOG.md`, `UNSAFE.md`):**
   - Update `AGENTS.md`:
     - Replace the 4.x stable public surface table, E0–E4 error classification table, and "Frozen for 4.x" guarantees with the 5.0 contract from `SPEC-019` (including the 5.x compatibility policy, unsafe residue class **T**, `fgf-core`/`fgf-macros`/`fgf` workspace rules, and updated `COV_IGNORE` justifications).
   - Update `README.md` with 5.0 quickstart examples (`field!`, `elem!`, `FieldSlice`, `ops::butterfly_*`, `maps`, variable-time disclaimer).
   - Update `CHANGELOG.md` with complete 5.0.0 migration notes covering every addition, change, and 4.x removal.
   - Update rustdoc across all modules so `just doc` and `just doc-stable` pass with zero warnings (`#![deny(missing_docs)]`, zero broken intra-doc links).
5. **Final release acceptance sweep (Req 52, 53, A5):**
   - Run the complete gate suite:
     - `just validate` (correctness + >= 95% merged coverage gate) and `just test-workspace` (`fgf`, `fgf-core`, `fgf-macros`)
     - `just release-accept` (GFNI + class **T** + hostile-spec Miri, feature matrix, MSRV 1.93 accept, stable `cross-check`, `doc-stable`, three-crate `package-check`, `examples`, `benchmark-check`, 32-bit gather validation, `api-semver-release`)
     - `just api` and `just kernel-registry-check` and `just comparisons-check`
     - Native x86_64 ISA acceptance (`just isa-accept`), AArch64 QEMU verification (`test-aarch64-neon` across `neon_aes`/`neon`/`scalar`, and nightly `test-aarch64-sve2` across VL `128`/`256`/`512`), and **native Orange Pi 6 (CIX P1) hardware verification** (observed CPU capabilities, core placement, serving tier, direct differentials, and paired native benchmarks before any AArch64 performance claims).
     - Multi-crate `cargo package` / `cargo publish --dry-run` verification verifying `.plans/`, `.lucid/`, `tests/`, and `benches/compare/` never enter tarballs and all three archives build cleanly together.

## Acceptance Criteria

- All `just` release gates (`validate`, `test-workspace`, `release-accept`, `api`, `doc`, `doc-stable`, `lint`, `examples`, `benchmark-check`, `comparisons-check`, `kernel-registry-check`, `test-aarch64-neon`, `test-aarch64-sve2`) pass green with zero warnings.
- Native Orange Pi 6 (CIX P1) verification receipt is recorded with explicit CPU capability probe, core pinning, serving arm verification, direct differentials, and paired native benchmarks.
- `api/inventory/` matches `SPEC-019` §Interface 1:1 across all 3 targets and 4 stable feature sets (with experimental `sve2` excluded from stable surface), and `stable-paths-equal` passes between `--all-features` and maximal stable features.
- `simdispatch 1.0` and registry-compatible `zlimb` (if retained) are resolved, `just deps` allowlist is reconciled via the umbrella `justfile`, and all three packages (`fgf-core`, `fgf-macros`, `fgf`) have synchronized exact versions, clean `include` allowlists, and pass unified isolated archive verification.
- `AGENTS.md`, `README.md`, `CHANGELOG.md`, `BENCHMARKS.md`, and rustdoc accurately reflect the 5.0 contract and 5.x compatibility policy.

## Risks & Notes

- **Vendored `justfile` invariant:** Never edit `justfile` directly in this crate (per `AGENTS.md`); place crate-specific recipe adjustments strictly in `crate.just`, and synchronize any shared `EXTERNAL` / `ECOSYSTEM` allowlist changes from the umbrella `tooling/justfile`.
- **Three-crate `cargo package` verification:** Because `fgf-macros` depends on `fgf-core` by exact version and `fgf` depends on `fgf-macros` by exact version, verifying `cargo package` locally before `fgf-core 5.0.0` is on crates.io requires unified local staging / local registry verification of all three unpacked crates together (NOT `--no-verify`, which skips isolated compilation). Document the exact topological release sequence (`fgf-core` → `fgf-macros` → `fgf`) clearly in `CHANGELOG.md` / `CONTRIBUTING.md`.
