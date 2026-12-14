# fgf 5.0 Development Plan

Normative specification: [SPEC-019.md](../.lucid/specifications/SPEC-019.md) (`fgf 5.0 front-end and back-end design`, last updated `2026-12-12T05:30:00Z`).

Baseline branch: `v5` at `c9237ea` (v4.x codebase bumped to `5.0.0-alpha.0` with `API_MAJOR := '5'`).

## Overview

`fgf 5.0` transforms the single-crate const-generic 4.x library into a three-package repository (`fgf-core`, `fgf-macros`, `fgf`) built around nominal macro-declared fields, arbitrary-width `Uint<L>`/`Nat<'a>` integers, allocation-free coherent field maps with normative relative coordinates, a typed zero-allocation `FieldSlice<F>` expression surface, fused radix-2/additive butterfly primitives, and a collapsed arch-symmetric kernel dispatch engine.

## External Prerequisite

- **`simdispatch 1.0`** (Req 4): Must land and be green before `fgf 5.0` finalizes its dependency pin:
  - Public `PartialOrd` / `Ord` removed from `simdispatch::Backend`.
  - `feature = "sve"` and `simdispatch::arch` explicitly outside 1.0 SemVer.
  - `Backend` scoped to non-streaming tiers only (SME is never a `Backend` variant).

During early development, `UOW-00` may stage against an unreleased `simdispatch` path/prerelease (or pinned `=0.3.0` while keeping `Backend` free of `PartialOrd`/`Ord`) and a git dependency on `zlimb`. However, publication of `fgf 5.0.0` (`UOW-12`) is hard-gated on:

- Published `simdispatch 1.0`.
- Registry-compatible `zlimb` resolution if retained, plus reconciliation of the shared runtime dependency allowlist (`just deps`) across the three-package workspace.
- Actual AArch64 **NEON/NEON-AES** (`UOW-10a`, stable MSRV 1.93) and **SVE2/SVE2-AES** (`UOW-10`, off-default nightly-only) kernels implemented and verified on native hardware (**Orange Pi 6 (CIX P1)** — treated strictly as a verification target, never claiming unmeasured execution or inferring `Sve2Aes` from `Sve2` or board name).
- Explicit workspace test coverage (`fgf`, `fgf-core`, `fgf-macros`), independent `benches/compare/*` workspace exclusions/`default-members` hygiene, and verified three-crate packaging (`fgf-core` → `fgf-macros` → `fgf`).

## Units of Work

| ID | Title | Primary Packages | Depends On | File |
| --- | --- | --- | --- | --- |
| `UOW-00` | Workspace Scaffolding, `simdispatch 1.0` Pin & Build/CI Baseline | workspace, `crate.just`, `api/` | — | [UOW-00-workspace-and-simdispatch.md](UOW-00-workspace-and-simdispatch.md) |
| `UOW-01` | `fgf-core`: Const Limb Math, Validators, Fingerprints & Reference Oracle | `fgf-core` | `UOW-00` | [UOW-01-fgf-core-math-and-validators.md](UOW-01-fgf-core-math-and-validators.md) |
| `UOW-02` | Integer & Natural Number Foundation (`Uint<L>`, `Nat<'a>`, `Integer`) | `fgf` | `UOW-00` | [UOW-02-integer-foundation.md](UOW-02-integer-foundation.md) |
| `UOW-03` | Nominal Field Model, Core Traits, Families & Scalar Arithmetic | `fgf` | `UOW-02` | [UOW-03-field-model-and-families.md](UOW-03-field-model-and-families.md) |
| `UOW-04` | `fgf-macros`: `field!`, `elem!`, Size-Cap Calibration & Shipped Fields | `fgf-macros`, `fgf` | `UOW-01`, `UOW-03` | [UOW-04-fgf-macros-and-shipped-fields.md](UOW-04-fgf-macros-and-shipped-fields.md) |
| `UOW-05` | Field Maps (`Embedding`, `Isomorphism`, `Compose`) & Relative Coordinates | `fgf` | `UOW-03`, `UOW-04` | [UOW-05-maps-and-relative-coordinates.md](UOW-05-maps-and-relative-coordinates.md) |
| `UOW-06` | Unified `KernelDispatch`, Arch-Symmetric Layout & Portable Engines | `fgf` | `UOW-03`, `UOW-04` | [UOW-06-kernel-dispatch-and-arch-layout.md](UOW-06-kernel-dispatch-and-arch-layout.md) |
| `UOW-07` | x86_64 Kernel Migration & Fused Butterfly Kernels (DIT, DIF, Additive) | `fgf` | `UOW-06` | [UOW-07-x86-64-kernels-and-butterflies.md](UOW-07-x86-64-kernels-and-butterflies.md) |
| `UOW-08` | `ops` Refinements, `ops::bits`, Uncapped Batch Inversion & `CoeffVecRef::slice` | `fgf` | `UOW-06` *(acceptance also needs `UOW-07`)* | [UOW-08-ops-refinements-bits-and-batch-inv.md](UOW-08-ops-refinements-bits-and-batch-inv.md) |
| `UOW-09` | `FieldSlice<F>` Typed Buffer View & Zero-Allocation Expression Operators | `fgf` | `UOW-06`, `UOW-08` | [UOW-09-field-slice-and-expressions.md](UOW-09-field-slice-and-expressions.md) |
| `UOW-10a` | AArch64 `NEON` / `NEON-AES` Kernels (MSRV 1.93 Stable) | `fgf` | `UOW-06`, `UOW-07` | [UOW-10a-aarch64-neon.md](UOW-10a-aarch64-neon.md) |
| `UOW-10` | Optional Nightly AArch64 `SVE2` / `SVE2-AES` Kernels | `fgf` | `UOW-06`, `UOW-07` | [UOW-10-aarch64-sve2-experimental.md](UOW-10-aarch64-sve2-experimental.md) |
| `UOW-11` | Verification Suite: Oracle Differentials, Miri, Alloc/Stack & Map Laws | `fgf`, `fgf-core`, `fgf-macros` | `UOW-04`, `UOW-05`, `UOW-07`, `UOW-08`, `UOW-09`, `UOW-10a`, `UOW-10` | [UOW-11-verification-miri-alloc-and-oracle.md](UOW-11-verification-miri-alloc-and-oracle.md) |
| `UOW-12` | Benchmarks, Examples, API Surface Inventory, Docs & Release Acceptance | workspace | `UOW-10a`, `UOW-10`, `UOW-11` | [UOW-12-benchmarks-examples-api-and-release.md](UOW-12-benchmarks-examples-api-and-release.md) |

## Dependency Graph & Parallelism

```mermaid
flowchart TD
    U00["UOW-00: Workspace & simdispatch 1.0"]
    U01["UOW-01: fgf-core Math & Validators"]
    U02["UOW-02: Uint / Nat / Integer"]
    U03["UOW-03: Field Model & Families"]
    U04["UOW-04: fgf-macros & Shipped Fields"]
    U05["UOW-05: Maps & Relative Coords"]
    U06["UOW-06: KernelDispatch & Arch Layout"]
    U07["UOW-07: x86_64 Kernels & Butterflies"]
    U08["UOW-08: ops Refinements & Batch Inv"]
    U09["UOW-09: FieldSlice & Expressions"]
    U10a["UOW-10a: AArch64 NEON / NEON-AES (Stable)"]
    U10["UOW-10: AArch64 SVE2 (Nightly Off-Default)"]
    U11["UOW-11: Verification, Miri & Laws"]
    U12["UOW-12: Benches, Examples, API & Release"]

    U00 --> U01
    U00 --> U02
    U02 --> U03
    U01 --> U04
    U03 --> U04
    U03 --> U05
    U04 --> U05
    U03 --> U06
    U04 --> U06
    U06 --> U07
    U06 --> U08
    U07 -. "acceptance (CoeffVecRef::slice + butterfly_dit_assign_rows_with)" .-> U08
    U06 --> U09
    U08 --> U09
    U06 --> U10a
    U07 --> U10a
    U06 --> U10
    U07 --> U10
    U04 --> U11
    U05 --> U11
    U07 --> U11
    U08 --> U11
    U09 --> U11
    U10a --> U11
    U10 --> U11
    U10a --> U12
    U10 --> U12
    U11 --> U12
```

### Parallel Execution Waves

1. **Wave 1 (Foundation):** `UOW-00`
2. **Wave 2 (Core Math & Integers):** `UOW-01` ∥ `UOW-02`
3. **Wave 3 (Type Model):** `UOW-03` (starts as soon as `UOW-02` lands; `UOW-01` continues in parallel)
4. **Wave 4 (Macro & Shipped Fields):** `UOW-04`
5. **Wave 5 (Maps & Engine Backbone):** `UOW-05` ∥ `UOW-06` *(core algorithms in both can start against synthetic specs while `UOW-04` finishes)*
6. **Wave 6 (Kernels, Ops & Views):** `UOW-07` ∥ `UOW-08` → `UOW-09` *(with `UOW-08` acceptance for `CoeffVecRef::slice` + `butterfly_dit_assign_rows_with` gated on `UOW-07`)*, plus `UOW-10a` ∥ `UOW-10` (after `UOW-07` defines butterfly hooks)
7. **Wave 7 (Acceptance):** `UOW-11` → `UOW-12` *(including native Orange Pi 6 (CIX P1) verification before publication)*

## Locked Maintainer Decisions (Pre-Freeze Resolutions)

Per [review.md](review.md) and maintainer sign-off, the following 5 decisions are locked prior to freezing 5.x compatibility:

- **A1 (`Gf1` `storage = components` wire width — Review #2):** `Extension<S, D>` with `Base = binary::Gf1` and `storage = components` uses the **narrowest unsigned word** (`u8` / `u16` / `u32` / `u64` → `1` / `2` / `4` / `8` bytes: `D <= 8 -> 1`, `9..=16 -> 2`, `17..=32 -> 4`, `33..=64 -> 8`), matching `storage = packed` and flat `Polynomial<S, W>` (`BUFFER_BYTES` and `descriptor.rs` must match this narrowest-word contract rather than `D.div_ceil(8)`).
- **A2 (Normal/Cantor literals — Review #4):** Basis seeds (`normal(E)` / `cantor(SEED)`), `elem!`, `generator`, and extension `relation` coefficients ALL take **polynomial-basis coordinate words** (so `elem!(N8, 1) == Elem::<N8>::ONE`). `Elem::from_raw` and `Elem::to_raw` remain in the field's own raw basis (`Elem::<N8>::ONE.to_raw() == 0xff` in an 8-bit normal basis). Document this distinctly per construct and pin divergent-coordinate and nested literal examples (`UOW-04`).
- **A3 (`STORAGE_BITS` provenance — Review #1):** Separate **physical geometry** (`size_of::<Elem<F>>`, alignment, `FieldBuffer::BYTES`, slice/pointer bounds, and all `unsafe` proofs — strictly derived from library-owned family/word/storage types, NEVER from a spec constant) from **validated mathematical metadata** (`Field::DEGREE`, `FieldBuffer::STORAGE_BITS` — const-checked against library-owned storage capacity and fingerprints, never trusted by any `unsafe` block). Prove zero UB under forged inconsistent `S::DEGREE` / word / table specs in Miri (`UOW-03`, `UOW-11`).
- **A4 (Shipped `const` API & `ops` deduplication — Review #5):**
  1. **Const exponentiation:** Keep `const_pow(self, exponent: Nat<'_>)` on leaf fields and shipped towers (`QuadMersenne31`, `Rijndael*`, `FanPaar*`), removing 4.x `pow(u128)` so concrete `x.pow(...)` never shadows `FieldElem::pow`.
  2. **Shipped `sqrt` removed:** Remove 4.x inherent `sqrt` on shipped binary towers (characteristic-2 runtime replacement: `x.frobenius(F::DEGREE - 1)`).
  3. **`butterfly_dit_stage*` removed:** Confirm removal of 4.x `ops::butterfly_dit_stage` and `ops::butterfly_dit_stage_with` (stage scheduling lives in `butterfly-fft`).
  4. **In-place scratch batch inversion consolidated:** Remove both 4.x `ops::batch_invert_assign_scratch` and `ops::batch_invert_into_scratch`; keep **only** `ops::inv_assign_scratch<F: Field>(dst: &mut [Elem<F>], scratch: &mut [Elem<F>])`.
- **A5 (Release scope, AArch64 kernels & publication prep — Review #12):**
  1. `fgf 5.0.0` includes actual AArch64 **NEON / NEON-AES** (`UOW-10a`, stable MSRV 1.93) and **SVE2 / SVE2-AES** (`UOW-10`, off-default nightly-only) kernels verified by direct differentials, serving-arm evidence, applicable unsafe checks, QEMU multi-VL (`128`/`256`/`512`) tests, and native hardware verification on an **Orange Pi 6 (CIX P1)** before publication. Treat Orange Pi 6 (CIX P1) strictly as a verification target; never claim unmeasured execution or infer `Sve2Aes` from `Sve2` or board name.
  2. Keep `zlimb` git dep during active development; publication prep (`UOW-12`) resolves `simdispatch 1.0`, registry-compatible `zlimb`, shared dependency allowlist (`just deps`), workspace `default-members` / standalone `benches/compare/*` exclusions, stable vs nightly cross-check jobs, and full three-crate archive verification.
- **Launch 5.0 size-cap calibration (Closed):** `LAUNCH_MAX_PRIME_BITS = 512`, `LAUNCH_MAX_ORDER_BITS = 4096`, `LAUNCH_MAX_DEGREE = 64`, `LAUNCH_MAX_NODES = 8`, `GENERATOR_FACTOR_WORK_BUDGET = 1_000_000`; empirically verified in [UOW-04-calibration-notes.md](UOW-04-calibration-notes.md).

## Requirement Traceability Matrix (`SPEC-019`)

| Requirements | Summary | Owner UOW(s) |
| --- | --- | --- |
| Req 1–4 | Three-package workspace, dependency discipline, `fgf-core` oracle boundary, MSRV, `simdispatch 1.0` | `UOW-00`, `UOW-01`, `UOW-12` |
| Req 5–8 | Nominal fields, sealed families, identity distinctions, 15 shipped fields matching 4.x fixtures | `UOW-03`, `UOW-04` |
| Req 9–17 | `field!` validation/spans, tiered primality + Lucas upgrade, `$crate` facade, const-asserts/fingerprints, const-eval budget, no-UB spec firewall, launch size caps, determinism, `elem!` | `UOW-01`, `UOW-04`, `UOW-11` |
| Req 18–26 | Private `Elem<F>` storage, `Ord`, operators + by-ref impls, `FieldElem` cleanup, leaf `const fn` / `const_*`, `Field` surface, `Uint<L>`/`Nat<'a>`/`Integer`, `Display`, variable-time docs | `UOW-02`, `UOW-03`, `UOW-11` |
| Req 27–31 | `HasGenerator`, `HasTwoAdicRoot`, `frobenius`/`trace`/`norm`/`from_nat_mod_char`, family traits, `FieldBuffer` | `UOW-01`, `UOW-03`, `UOW-04` |
| Req 32–33 | `maps::{Embedding, Isomorphism, Compose, ImageError}`, canonical coherence, normative relative coordinates, E0–E4 error table | `UOW-05`, `UOW-11` |
| Req 34–36, 41–42 | Byte lanes, masked flat binary `2..=64` & packed extensions, uncapped batch inv + `inv_assign_scratch`, `ops::bits::dot_product`, `CoeffVecRef::slice` | `UOW-03`, `UOW-06`, `UOW-08` |
| Req 37–40 | `FieldSlice<F>` (unsafe class **T**), expression operator table, `Combination<F, N>` (`N <= 8`), no `FieldVec` | `UOW-09`, `UOW-11` |
| Req 43–47 | 12 fused butterfly functions (DIT, DIF, additive), canonical output, <= 2 `KernelDispatch` butterfly hooks, single-pass scalar & register-resident vector kernels | `UOW-06`, `UOW-07`, `UOW-11` |
| Req 48–51 | Collapsed `KernelDispatch`, arch-symmetric layout, cached `Selection`/`Proof`, `Prime<S,W>` `classify(MODULUS)` + `PrimeWord`, wide-prime engine, flat binary `2..=64` engines | `UOW-06`, `UOW-07` |
| Req 52 | AArch64 `NEON`/`NEON-AES` (`UOW-10a`) & optional nightly `SVE2`/`SVE2-AES` (`UOW-10`) kernels + QEMU VL 128/256/512 + Orange Pi 6 (CIX P1) native verification | `UOW-10a`, `UOW-10`, `UOW-11`, `UOW-12` |
| Req 53 | Release acceptance: differentials, external fixtures, routing checks, Miri (incl. class **T** & forged spec), counting-allocator + stack bounds, map laws, consumer tests, 4.x fixtures | `UOW-11`, `UOW-12` |
| Req 54–60 | Deferred to `5.x` (not implemented in `5.0`, kept cleanly additive) | Out of 5.0 scope (see below) |

## Explicitly Deferred to 5.x (Do Not Implement in 5.0)

Per `SPEC-019` Requirements 54–60 (and locked decision A5 moving AArch64 NEON/NEON-AES into `UOW-10a`), these items are out of scope for `5.0`, though `5.0` design invariants preserve additive compatibility for them:

- **Req 54:** `sqrt()`, `is_square()`, binary quadratic solver / `half_trace` (note: `HasTwoAdicRoot` already provides the odd-char QNR; canonical root rule frozen as `min(r, -r)` in `to_index` order; 4.x shipped binary `sqrt` methods are removed per A4 with characteristic-2 replacement `x.frobenius(F::DEGREE - 1)`).
- **Req 55:** Bulk `Embedding::embed_into` / `trace_into` over byte rows.
- **Req 56:** Remaining unmeasured non-x86/wide vector kernels (`Wasm128`, wide-prime/PCLMUL) — arch-symmetric module layout lands in `UOW-06`, AArch64 `NEON`/`NEON-AES` lands in `UOW-10a`, AArch64 `SVE2`/`SVE2-AES` lands in `UOW-10`, and remaining targets land in `5.x` with paired native measurements.
- **Req 57:** `no_std` compile-time SIMD (`simd` decoupled from `std`).
- **Req 58:** Raising `field!` launch size caps up to or beyond the 1024-bit / 4096-bit design ceiling.
- **Req 59:** Typed `ops::bits` wrapper view.
- **Req 60:** Out-of-place `_into` Stockham butterflies, radix-4 butterflies, and any `mul_into(ONE)` canonicalization tightening.
