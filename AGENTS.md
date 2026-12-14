# AGENTS.md — `fgf`

Crate-local operating guide for `fgf 5.0`. Public behavior belongs in rustdoc
and `README.md`; measurements belong in git-ignored `bench-records/` captures;
user-visible changes belong in `CHANGELOG.md`.

- **Unsafe residue ledger:** `UNSAFE.md`
- **Benchmark harness & paired-measurement manual:** `benches/README.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

---

## Tooling Quick Start

Run `just --list` for the recipe surface; heavy multi-step logic lives in
`scripts/`:

- `just doctor` — verify required tools, MSRV (`1.93`), nightly Miri, and `ETALE_CORE`.
- `just test [ARGS]` / `just test tiers` — host tests (`nextest` + doc tests), or every tier in `v4x v3_gfni_crypto v3 v2 scalar`.
- `just validate` — full PR gate (`lint`, `deps`, `workspace`, `doc`, default/doctests, `coverage` >=95%).
- `just validate <check>` — single gate (`lint`, `doc`, `doc-stable`, `deps`, `workspace`, `features`, `features-internals`, `miri`, `miri-gfni`, `miri-v5`, `coverage`, `coverage-html`, `coverage-native`, `api`, `api-semver`, `registry`, `msrv`, `examples`, `cross`, `aarch64-neon`, `aarch64-sve2`, `comparisons`, `gather32`, `benchmarks`, `benchmarks-native`, `package`, `package-api`, `publish-dry`, `isa <TIER>`, `release`).
- `just bench <mode> [ARGS]` — benchmark entry point (`just bench help`; always core-pinned).
- `just api-update` — rewrite committed `api/` inventory (only inside an explicitly authorized API change).

Normal `cargo` commands are fine for fast inner-loop work. MSRV is **1.93**
(`--features sve2` requires nightly Rust).

---

## Closed Public Module Surface (A1–A10)

Every stable item has exactly one canonical export path behind facade modules.
The module set below is closed for the whole 5.x major version:

| Module | Holds | Items |
| --- | --- | --- |
| `fgf` | Field-independent type model, macros, integers, and process query | `field!`, `elem!`, `Elem`, `Field`, `FieldElem`, `FieldBuffer`, `HasGenerator`, `HasTwoAdicRoot`, `RangeError`, `Nat`, `Integer`, `Uint` (`zlimb::Uint`), `Backend` (`simdispatch::Backend`), `backend`, `backend_for` |
| `fgf::prime` | Odd-prime family wrapper and shipped primes | `Prime`, `PrimeField`, `Mersenne31`, `Goldilocks` |
| `fgf::binary` | Characteristic-two presentations and shipped binary fields | `Polynomial`, `Normal`, `Cantor`, `BinaryField`, `Gf1`, `Aes8`, `Rs8`, `Rijndael16`, `Rijndael32`, `Rijndael64`, `FanPaar2`, `FanPaar4`, `FanPaar8`, `FanPaar16`, `FanPaar32`, `FanPaar64` |
| `fgf::extension` | Algebraic extensions and shipped odd-characteristic extensions | `Extension`, `ExtensionField`, `QuadMersenne31` |
| `fgf::maps` | Maps between fields | `Embedding`, `Isomorphism`, `Compose`, `ImageError` |
| `fgf::ops` | Bulk operations over byte lanes, typed slices, butterflies, and prepared operands | row ops (`mul_*`, `add_assign*`, `sub_*`, `add_gather_offsets`, `dot_product`, `is_zero`, `is_equal`, `canonicalize_*`, `pack*`, `unpack*`, `mul_elementwise_*`, `div_elementwise_*`, `inv_*`, `horner_lanes_into`), 12 butterfly ops (`butterfly_dit_assign*`, `butterfly_dif_assign*`, `butterfly_additive_*`), prepared forms (`Coeff`, `CoeffVec`, `CoeffMatrix`, `CoeffRef`, `CoeffVecRef`, `PreparedCoefficient`), multi-row matrix ops (`mul_add_matrix_rows_with`, `mul_into_matrix_rows_with`), typed view & lazy expressions (`FieldSlice`, `ChunksExact`, `ChunksExactMut`, `Expr`, `Combination`, `CombineWith`, `Scaled`, `PreparedScaled`, `NegSlice`, `ElementwiseMul`, `ElementwiseDiv`, `Difference`) |
| `fgf::ops::bits` | Bulk operations over bit-packed GF(2) | `bytes_for`, `xor_assign`, `xor_range`, `XorRange`, `xor_range_with`, `xor_gather`, `and_into`, `and_assign`, `andnot_assign`, `clear_range`, `copy_range_into`, `set_range`, `weight`, `is_zero`, `dot_product`, `pack_bytes_into`, `unpack_bytes_into` |
| `fgf::internals` | Feature-gated, visibility-only (`internals = []`), no compatibility promise | kernels, ISA capability tokens, proofs, tiers, thresholds, tables, descriptors, `ButterflyDir`, `matrix_provider`, raw-lane helpers |

### Workspace crates & dependency discipline

| Crate | Path | Role & boundaries |
| --- | --- | --- |
| `fgf-core` | `crates/fgf-core/` | `#![no_std]`, `#![deny(unsafe_code)]`, zero runtime dependencies; descriptor/fingerprint encoding, multi-limb integer helpers, deterministic primality (Baillie-PSW / Lucas), irreducibility checks, group factorization, E0 reference evaluators. `#![doc(hidden)]`. |
| `fgf-macros` | `crates/fgf-macros/` | Proc-macro backend (`field_impl!`, `elem_impl!`) for `fgf::field!` and `fgf::elem!`; depends on `fgf-core`, `proc-macro2`, `quote`, `syn`. |
| `fgf` | `.` | Root public library crate; topological publish order is `fgf-core` -> `fgf-macros` -> `fgf`. |

- **Placement rules (first match):** type model/macros/integers/query -> root; shipped presentation/field -> `binary` (char 2), `prime` (odd prime), `extension` (other); map -> `maps`; bulk op -> `ops::bits` (bit-packed) else `ops`; prepared state/views follow their op's module; kernels/tiers/thresholds/tables/descriptors -> `internals`.
- **Rules A1–A10:** One canonical public path per stable item (`api/surface.py --mode enforce`); facade modules contain only docs/re-exports/private-mod links (`internals` visibility-only); closed module set; external re-exports limited strictly to `simdispatch::Backend` and `zlimb::Uint`; every stable public trait is sealed (`Field`, `FieldElem`, `FieldBuffer`, `HasGenerator`, `HasTwoAdicRoot`, `PrimeField`, `BinaryField`, `ExtensionField`, `Integer`, `PreparedCoefficient`, `Expr`, `CombineWith`); `FieldBuffer` is the sole stable bound for byte-lane `ops` (`Field::Raw: Send + Sync`, `STORAGE_BITS` is metadata only); concrete `Elem` types may provide inherent `const fn` counterparts (with `const_pow(Nat<'_>)` so `FieldElem::pow` is never shadowed).
- **Downward layering & `simdispatch`:** `facades -> ops/maps -> engine -> field implementation`. Keep `simdispatch = "=0.3.0"` pinned and never use `PartialOrd`/`Ord` on `simdispatch::Backend`. `SIMD_BACKEND` is a process-startup downgrade-only request.
- **API & SemVer gates (`scripts/api.sh`):** covers `portable`, `alloc`, `default`, and `API_STABLE_FEATURES` (`alloc,std,simd,simd512`; excluding `internals` and off-default experimental nightly `sve2`) across `x86_64`, `aarch64`, and `wasm32`. Only edit `api/` via `just api-update` inside an explicitly authorized API change.

---

## Error Classification (E0–E4)

Changing any row is a breaking API change under A6:

| Check | Class | Primary evidence |
| --- | --- | --- |
| `field!` / `elem!` syntax, prime `2`, invalid primality cert, binary deg `> 64`, Cantor non-power-of-two, bad generator / two-adic root proof | E0 | `tests/compile_fail/field_macro_e0_*.rs`, `tests/integration/v5_macros.rs` |
| Characteristic prime & in range (`Uint<2>..=Uint<16>`, up to 1024 bits); `1 <= N <= 64`, order `< 2^4096` | E1 | `tests/compile_fail/{constructor_p0,constructor_mr_composite,identity_p4,uint_invalid_limbs,extension_degree_*,binary_degree_*,extension_cardinality_overflow}.rs` |
| Forged binary or extension spec validity (`POLY`/basis irreducibility/bijectivity, capacity, base char/degree, descriptor `<= 8` nodes) | E1 | `tests/compile_fail/{binary_*,extension_*,forged_*}.rs` |
| Shipped & `field!` `GENERATOR` / `TWO_ADIC_ROOT` orders | E0 / E1 | `tests/compile_fail/field_macro_e0_bad_*.rs`, `tests/consumers.rs`, `tests/integration/algebra.rs` |
| `Embedding` (`src_deg \| dst_deg`, unequal) & `Isomorphism` (equal deg) | E1 | `tests/compile_fail/{embedding_*,isomorphism_*,map_field_before_degree}.rs` |
| Canonical map existence (`Embedding::new`, `Isomorphism::new`) | E2 | `tests/integration/relations.rs`, `tests/integration/embedding.rs` |
| Row geometry, lengths, offsets, overlap, coefficient counts, `FieldSlice` bounds/expressions | E3 | `tests/integration/ops.rs`, `tests/integration/bits.rs`, `tests/gather_validation.rs`, `tests/integration/v5_ops.rs`, `tests/v5_field_slice.rs` |
| Residue or integer conversion range | E4 (`RangeError`) | `tests/integration/residue.rs`, `tests/integration/named_rows.rs`, `tests/compile_fail/range_error_*.rs` |
| Generator-image validation & map composition incompatibility | E4 (`ImageError`) | `tests/integration/relations.rs`, `tests/integration/v5_maps.rs`, `tests/compile_fail/image_error_*.rs` |
| Partial restriction, prime readout, roots of unity, integer narrowing/subtraction | E4 (`Option`) | `tests/integration/embedding.rs`, `tests/integration/residue_index.rs`, `tests/integration/v5_integers.rs` |

---

## Domain Invariants (Frozen for 5.x)

1. Stable module paths, macros (`field!`, `elem!`), sealed traits, signatures, `const`-callability, `no_std` / `alloc` / default / `simd512` feature edges, positive auto-traits (`Send`/`Sync`/`Unpin`), and zero steady-state allocation guarantees (`v5_alloc_and_stack`, `zero_alloc`). Experimental nightly `--features sve2` stays outside 5.0 stability and SemVer guarantees.
2. Nominal family wrappers (`Prime<S, W>`, `Gf1`, `Polynomial<S, W>`, `Normal<S, W>`, `Cantor<S, W>`, `Extension<S, D>`), unified `Elem<F>`, `Nat<'_>`, `Integer`, `Uint<L>`. `STORAGE_BITS` is metadata only; `Gf1` `components` extensions pack `1/2/4/8` (`D <= 8 -> 1`, `9..=16 -> 2`, `17..=32 -> 4`, `33..=64 -> 8`, or `D.div_ceil(8)` above 64).
3. Capacity limits: 1024-bit odd primes (`Uint<16>`), degree `<= 64`, order `< 2^4096`, `<= 8` descriptor nodes.
4. Total scalar arithmetic: `inv(0) == 0`, `x / 0 == 0`, `0^0 == 1`; `Eq`/`Hash`/`Ord` compare canonical mathematical presentation coordinates. Non-constant-time.
5. Encodings: fixed-width little-endian `BYTES`; `ops::bits` LSB-first with caller-maintained zero padding; polynomial-basis literal coordinates in `field!`/`elem!` vs field-basis `from_raw`/`to_raw`.
6. Validation-before-write across all geometry-checked bulk ops, slices, and butterflies; canonical outputs from `canonicalize_*`, `butterfly_*`, and scalar ops; exact bytes from `FieldSlice::copy_from`; value equality in `is_zero` / `is_equal` / `FieldSlice` `PartialEq`.

---

## SIMD, Tests, Coverage Scopes & AArch64 Acceptance

- **x86-64 tiers:** `v4x v3_gfni_crypto v3 v2 scalar` (`v4x` requires `simd512`; layout `src/kernel/x86_64/`). Safe scalar arithmetic is the differential oracle.
- **Test binaries (`tests/`):** `integration` (`tests/integration/main.rs`), `internals`, `zero_alloc`, `consumers`, `gather_validation`, `v5_alloc_and_stack`, `v5_field_slice`, `v5_miri_firewall`, `v5_aarch64_neon`, `v5_aarch64_sve2`. Direct kernel tests pass concrete fn items to `run_entry` for `just validate registry` / `isa`.
- **Coverage gate scopes (`scripts/common.sh`, >=95% gate):**
  - Excluded structurally (`COV_REPORT_DISPATCH`): `kernel/{flat_binary,extension,prime}.rs` (generic field-type by tier dispatch whose upper-ISA arms cannot all execute on one host and whose per-instantiation branches distort `llvm-cov` line totals).
  - Diagnostic groups (`cover_groups` in `scripts/coverage.sh`): `COV_REPORT_GFNI` (`x86_64/gf8/{gfni*,rows}.rs`, `x86_64/gf16/gfni*.rs`, `x86_64/{gf32,gf64}/gfni.rs`) and `COV_REPORT_AVX512` (`x86_64/bytes/avx512.rs`, `x86_64/gf8/avx512*.rs`, `x86_64/gf16/avx512.rs`, `x86_64/{goldilocks,mersenne31,quad_mersenne31}/avx512.rs`, `x86_64/residue/avx512*.rs`, `internals/butterfly_avx512.rs`).
  - **Two scopes:** `full-isa` (default; CI `merge`/`native`; requires native `v4x` or SDE shards) and `gfni-native` (local `FGF_COVERAGE_SCOPE=gfni-native`; requires native `v3_gfni_crypto`, gates GFNI, excludes AVX-512 + dispatch). Fails closed on host mismatch; never switches scope silently.
- **AArch64 NEON (`UOW-10a`) & optional nightly SVE2 (`UOW-10`):**
  - Stable NEON / NEON-AES kernels live in `src/kernel/aarch64/` with zero `unsafe` blocks (`just validate aarch64-neon` under QEMU).
  - Nightly SVE2 / SVE2-AES (`--features sve2`) kernels live under `src/kernel/aarch64/sve2/` (`just validate aarch64-sve2` sweeps VL 128/256/512 + `neon_aes`/`neon`/`scalar` under QEMU).
  - **Orange Pi 6 (CIX P1) hardware acceptance (required before native AArch64 performance claims or release acceptance):** (1) record live kernel/CPU info, OS HWCAP flags, and `svcntb()` VL; (2) set `ETALE_CORE` on the measured cluster with `performance` governor; (3) run `backend_report` (stable `API_STABLE_FEATURES` + nightly `sve2`) and downgrade sweeps; (4) pass `v5_aarch64_neon` and `v5_aarch64_sve2` directly against live hardware VL; (5) capture core-pinned `fgf-pair/7` measurements (`just bench pair`).
