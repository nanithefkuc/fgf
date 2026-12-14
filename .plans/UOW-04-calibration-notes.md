# UOW-04 Launch 5.0 Size-Cap Calibration Notes

## Objective

Determine the largest power-of-two prime width (within `fgf-core`'s 1024-bit ceiling) and field order width (within `fgf-core`'s 4096-bit ceiling) that:
1. Expand and validate cleanly in unoptimized (`opt-level = 0`) macro/dev builds.
2. Evaluate compile-time constants (`Validate::<F>::OK`, `fgf::elem!`, `Elem::inv()` on difficult binary-GCD operands, and `Elem::const_pow(...)` up to full-width exponents) on MSRV `rustc 1.93` (`1.93.0` / `1.93.1`) and current `stable` (`1.99.1`) under **`#![deny(long_running_const_eval)]`** with **zero** `#[allow(long_running_const_eval)]` suppressions.

## Environment & Reproducible Methodology

- **Host CPU (`lscpu`):** `x86_64`, `Intel(R) Core(TM) Ultra 7 258V` (family 6, model 189, stepping 1; 8 cores, 1 thread/core, max 4800 MHz; L1d 320 KiB, L1i 512 KiB, L2 14 MiB, L3 12 MiB).
- **Toolchains:**
  - MSRV baseline: `rustc 1.93.0 (254b59607 2026-01-19)` (`cargo +1.93.0 build`), with spot-checks on `rustc 1.93.1 (01f6ddf75 2026-02-11)` (`cargo +1.93 build`).
  - Stable: `rustc 1.99.1 (58cf8f9c3 2026-10-13)` (`cargo +stable build`).
- **Compiler Flags & Profile:** `[profile.dev] opt-level = 0`, `CARGO_INCREMENTAL=0`, `#![deny(long_running_const_eval)]`.
- **Two-Layer Separation (Expansion/Validation vs. Downstream Compilation):**
  1. **Direct `fgf-core` validation (`opt-level = 0`):** A standalone binary depending directly on `crates/fgf-core` (`opt-level = 0`, matching Cargo's unoptimized `proc-macro` build profile for `fgf-macros`) directly times `classify_primality`, `verify_lucas_with_deterministic_factors`, `factor_order_minus_one`, `validate_binary_poly`, and `validate_extension_node`.
  2. **Downstream `consumer` compilation (`opt-level = 0`, pre-warmed deps):** A standalone `consumer` library crate depending on the View's `fgf` (`5.0.0-alpha.0`) pre-warms `fgf`/`fgf-macros`/`fgf-core`, then measures fresh rebuilds of `consumer/src/lib.rs` (changing a trailing `pub const _PROBE_NONCE: u128` per run with `CARGO_INCREMENTAL=0` so neither Cargo nor rustc's incremental query cache reuses prior const-eval results). Empty baseline (`01_empty`: `#![deny(long_running_const_eval)] pub fn noop() {}`) is `0.033s` (`1.93.0`) / `0.031s` (`1.99.1`), isolating `rustc` startup + empty crate emission.

---

## 1. Direct `fgf-core` Validation Latency (`opt-level = 0`)

| Check | Exact Input | Iters | Observed Mean (`ms/call`) | Result |
|---|---|---:|---:|---|
| 64-bit boundary prime | `p64 = 2^64 - 59` (`0xffffffffffffffc5`) | 1000 | `0.003` | `Deterministic` |
| 65-bit boundary prime (2 limbs) | `p65 = 2^64 + 13` (`0x1000000000000000d`) | 200 | `0.216` | `Deterministic` |
| Max 13-base deterministic prime | `0x2be6951adc5b22410a555` (`< 3_317_044_064_679_887_385_961_981`) | 100 | `0.347` | `Deterministic` |
| 128-bit boundary prime | `p128 = 2^128 - 159` (`0xffffffffffffffffffffffffffffff61`) | 100 | `0.648` | `Probable` |
| 129-bit boundary prime (3 limbs) | `p129 = 2^128 + 51` (`0x100000000000000000000000000000033`) | 50 | `0.516` | `Probable` |
| 256-bit boundary prime | `p256 = 2^256 - 189` (`0xffff...ff43`) | 20 | `2.062` | `Probable` |
| 257-bit boundary prime (5 limbs) | `p257 = 2^256 + 297` (`0x1000...0129`) | 20 | `1.502` | `Probable` |
| 512-bit boundary prime | `p512 = 2^512 - 569` (`0xffff...fdc7`) | 10 | `10.038` | `Probable` |
| 513-bit boundary prime (9 limbs) | `p513 = 2^512 + 75` (`0x1000...004b`) | 10 | `6.201` | `Probable` |
| 1024-bit ceiling prime | `p1024 = 2^1024 - 105` (`0xffff...ff97`) | 5 | `55.585` | `Probable` |
| 512-bit Lucas proof (8 factors) | `p_lucas` (`2^2 * q1..q6 * q7 + 1`, `g = 2`, all `q_i < 2^81`) | 5 | `15.562` | `Ok(Proven)` |
| Trial division near budget (64b) | `near64 = 0x800000027d57f20f` (`p - 1 = 2 * 2_999_999 * q`, step `999_999` / `1_000_000`) | 3 | `19.784` | `Ok` (3 factors) |
| Trial division near budget (512b) | `near512` (`p - 1 = 2 * 2_999_999 * q`, step `999_999` / `1_000_000`) | 3 | `53.517` | `Ok` (3 factors) |
| Trial division over budget (512b) | `over512` (`p - 1 = 2 * 3_000_017 * q`, hits `1_000_000` step cap) | 3 | `47.507` | `Err(FactorBudgetExceeded)` |
| Dense `GF(2^64)` binary Rabin | `0x16bbc936b28bba951` (35 nonzero bits) | 50 | `0.019` | `Ok(())` |
| Dense `P512 -> E2 -> E8` Rabin | `P512`, `t^2 + 1`, `u^4 + ...` (8 nonzero `< P512` coords, 4096b order) | 1 | `399.3` *(343.8 init)* | `Ok(())` |
| Dense `P64^64` Rabin (no descent) | `P64 = 2^64 - 59`, degree 64 with 64 nonzero random coeffs | 1 | `4430.7` *(3779.2 init)* | `Ok(())` |
| Dense `P64 -> E2 -> E64` Rabin | `P64`, `t^2 + 2`, `D = 32` with 64 nonzero `F_p` coords | 1 | `4048.3` *(3489.3 init)* | `Ok(())` |

---

## 2. Downstream Consumer Compilation & `long_running_const_eval` Outcomes

*(3 fresh builds per case except multi-second dense / lint-fail cases at 1 rep; reported times are medians in seconds under `[profile.dev] opt-level = 0`, `CARGO_INCREMENTAL=0`, `#![deny(long_running_const_eval)]`.)*

### 2A. Limb Boundaries, Difficult Inversions, All-Ones `const_pow`, Trial Division & 1024-Bit Ceiling

| Case | Consumer Input | `rustc 1.93.0` | `rustc 1.99.1` (stable) | `long_running_const_eval` / Outcome |
|---|---|---:|---:|---|
| `01_empty` | `pub fn noop() {}` (baseline) | `0.033s` | `0.031s` | **PASS** |
| `02a_p64_field` | `field! { pub F = prime(2^64 - 59); }` | `0.032s` | `0.037s` | **PASS** |
| `02b_p64_full` | `+ elem!(F, 1).inv() + elem!(F, 5).const_pow(u64::MAX)` | `0.040s` | `0.038s` | **PASS** |
| `03_p65_full` | `prime(2^64 + 13)` (`Uint<2>`) `+ inv(1) + const_pow(2^128 - 1)` | `0.076s` | `0.073s` | **PASS** |
| `04_det13_max` | `prime(0x2be6951adc5b22410a555)` `+ inv(1) + const_pow(GROUP_ORDER)` | `0.064s` | `0.056s` | **PASS** |
| `05a_p128_field` | `field! { pub F = prime(2^128 - 159, probable_prime = true); }` | `0.035s` | `0.038s` | **PASS** |
| `05b_p128_full` | `+ inv(1) + const_pow(2^128 - 1)` (`Uint<2>::MAX`) | `0.083s` | `0.085s` | **PASS** |
| `06_p129_full` | `prime(2^128 + 51)` (`Uint<3>`) `+ inv(1) + const_pow(2^192 - 1)` | `0.135s` | `0.144s` | **PASS** |
| `07a_p256_field` | `field! { pub F = prime(2^256 - 189, probable_prime = true); }` | `0.041s` | `0.037s` | **PASS** |
| `07b_p256_full` | `+ inv(1) + const_pow(2^256 - 1)` (`Uint<4>::MAX`) | `0.255s` | `0.279s` | **PASS** |
| `08_p257_full` | `prime(2^256 + 297)` (`Uint<5>`) `+ inv(1) + const_pow(2^320 - 1)` | `0.422s` | `0.434s` | **PASS** |
| `09_p512_field_only` | `field! { pub F = prime(2^512 - 569, probable_prime = true); }` | `0.051s` | `0.045s` | **PASS** |
| `10_p512_inv_diff` | `P512`: `inv(1)` *(510 GCD iters)*, `inv(-2)` *(510 iters)*, `inv(c_hard)` *(387 iters)* | `0.446s` | `0.429s` | **PASS** |
| `27_p512_pow_p_m1` | `P512`: `inv(1) + elem!(F, 5).const_pow(F::GROUP_ORDER)` | `1.210s` *(1.93.1: `1.254s`)* | `1.494s` | **PASS** |
| `11_p512_pow_all1_512` | `P512`: `inv(1) + elem!(F, 5).const_pow(2^512 - 1)` (`Uint<8>::MAX`, all 512 bits `1`) | `1.362s` | `1.447s` | **PASS** |
| `12_p512_pow_all1_1024` | `P512`: `elem!(F, 5).const_pow(2^1024 - 1)` (`Uint<16>::MAX` exponent) | `2.019s` | `2.335s` | **FAIL (`long_running_const_eval`)** |
| `13_p512_lucas_proven` | `p_lucas` (`512`-bit, `generator = 2`, 8 deterministic factors) | `0.129s` | `0.123s` | **PASS** |
| `14_near_budget_512` | `near512` (`generator = 5`, no factors, succeeds at `999,999` / `1,000,000` steps) | `0.142s` | `0.152s` | **PASS** |
| `15_over_budget_512` | `over512` (`generator = 2`, no factors, hits `1,000,000` step cap) | `0.085s` | `0.074s` | **Clean E0 (`FactorBudgetExceeded`)** |
| `16_p513_rejected_e0` | `prime(2^512 + 75, probable_prime = true)` | `0.035s` | `0.035s` | **Clean E0 (launch cap `512` bits)** |
| `17_p1024_spec_only` | `2^1024 - 105` via `__private::PrimeSpec<Uint<16>>` + `Validate` | `0.042s` | `0.039s` | **PASS** |
| `18_p1024_inv_diff` | `CalP1024` (`Uint<16>`): `from_raw(1).inv()` | `0.552s` | `0.579s` | **PASS** |
| `19_p1024_pow64_all1` | `CalP1024`: `inv(1) + const_pow(u64::MAX)` (64-bit all-ones) | `1.102s` | `1.166s` | **PASS** |
| `29_p1024_pow_512_all1` | `CalP1024`: `const_pow(2^512 - 1)` (`Uint<8>::MAX`) | `1.968s` *(1.93.1: `2.310s`)* | `2.333s` | **FAIL (`long_running_const_eval`)** |
| `28_p1024_pow_p_m1` | `CalP1024`: `const_pow(CalP1024::GROUP_ORDER)` (`p - 1`) | `1.962s` *(1.93.1: `2.227s`)* | `2.281s` | **FAIL (`long_running_const_eval`)** |
| `20_p1024_pow1024_all1` | `CalP1024`: `const_pow(2^1024 - 1)` (`Uint<16>::MAX`) | `2.009s` | `2.285s` | **FAIL (`long_running_const_eval`)** |

*Note on 1024-bit failures:* Not every 1024-bit operation fails const-eval — `Validate::<CalP1024>::OK`, difficult 1024-bit `inv()`, and `const_pow(u64::MAX)` all pass — whereas full-width `const_pow(p - 1)` and `>= 512`-bit all-ones exponents trip `long_running_const_eval` on both `rustc 1.93` and `rustc 1.99.1`.

### 2B. Extensions, Degree-64 Towers, `GF(2^64)` & Multi-Declaration Block

*(Extension rows measure `field!` structural/irreducibility validation and `fgf::elem!` construction; arbitrary declared extensions do not expose `const_pow` or const `inv`, which are provided only on leaf fields and shipped towers.)*

| Case | Consumer Input | Order Bits / Metadata | `rustc 1.93.0` | `rustc 1.99.1` (stable) | Outcome |
|---|---|---|---:|---:|---|
| `21_p512_8_tower_4096` | `P512 -> E2([1, 0]) -> E4([[-1, -2], 0]) -> E8([[0, [-1, 0]], 0])` + `elem!` | `4096` order bits (`E8::ORDER.bits()`) | `0.227s` | `0.233s` | **PASS** |
| `22_p512_dense_e2_e8` | `P512 -> E2([1, 0]) -> E8` (`D = 4` over `E2`, 8 random `< P512` coords) + `elem!` | `4096` order bits (full Rabin over `E2`) | `0.502s` | `0.514s` | **PASS** |
| `23_p64_64_dense` | `P64 = 2^64 - 59`, `E64` with 64 nonzero random coeffs + `elem!` | `4096` order bits (deg-64 Rabin, no descent) | `3.595s` | `4.113s` | **PASS** |
| `24_p64_e2_e64_dense` | `P64 -> E2([2, 0]) -> E64` (`D = 32` over `E2`, 64 nonzero `F_p` coords) + `elem!` | `4096` order bits (deg-32 Rabin over `E2`) | `3.788s` | `3.590s` | **PASS** |
| `25_gf2_64_dense` | `G64 = binary(0x16bbc936b28bba951)` (35 bits) + `elem!` + `inv()` + `const_pow(u64::MAX)` + const asserts | `DEGREE = 64`; `ORDER = 2^64` (**65 bits**); `GROUP_ORDER = 2^64 - 1` (**64 bits**) | `0.077s` *(1.93.1: `0.081s`)* | `0.076s` | **PASS** |
| `26_multi_decl_12` | Single `field!` with 12 decls (`P64`, `P65`, `P128`, `P256`, `P512`, `P512_2`, `P512_4`, `P512_8`, `Poly64`, `Norm8`, `Cant8`, `Gf1Comp5`) + `inv` + `elem!` + `const_pow` | Mixed widths up to `4096` order bits | `0.398s` | `0.392s` | **PASS** |

*Note on `GF(2^64)` bit counts:* `G64::DEGREE` is `64`, `G64::ORDER` (`2^64`) requires **65 bits** (`G64::ORDER.bits() == 65`), while the largest canonical index and `G64::GROUP_ORDER` (`2^64 - 1 = u64::MAX`, typed via `Field::Int = u64`) require **64 bits** (`Nat::from_u64(G64::GROUP_ORDER).bits() == 64`).

---

## Findings & Locked Launch 5.0 Policy Constants (`crates/fgf-macros/src/caps.rs`)

1. **Prime width cap (`LAUNCH_MAX_PRIME_BITS = 512`):** At 512 bits (`Uint<8>`), `field!` validation (including 8-factor Lucas proof and 999,999-step near-budget trial division), difficult 510-step `inv(1)`, `const_pow(p - 1)`, and max-width all-ones `const_pow(2^512 - 1)` all pass `#![deny(long_running_const_eval)]` on both `rustc 1.93` and `rustc 1.99.1` (`1.21–1.49s` total consumer build). At 1024 bits (`Uint<16>`), `const_pow(2^512 - 1)`, `const_pow(p - 1)`, and `const_pow(2^1024 - 1)` all trip `long_running_const_eval`.
2. **Order & degree caps (`LAUNCH_MAX_ORDER_BITS = 4096`, `LAUNCH_MAX_DEGREE = 64`, `LAUNCH_MAX_NODES = 8`):** 4096-bit order towers (`P512_8`, dense `P512 -> E2 -> E8`, dense `P64^64`, dense `P64 -> E2 -> E64`) expand, validate, and compile cleanly without `long_running_const_eval` suppressions (with ~3.6–4.1s dominated by `opt-level = 0` `fgf-core` Rabin evaluation inside `fgf-macros` when degree-64 polynomials bypass subfield descent).
3. **Locked constants:**
   - `LAUNCH_MAX_PRIME_BITS = 512`
   - `LAUNCH_MAX_ORDER_BITS = 4096`
   - `LAUNCH_MAX_DEGREE = 64`
   - `LAUNCH_MAX_NODES = 8`
   - `GENERATOR_FACTOR_WORK_BUDGET = 1_000_000` (`fgf_core::group::DEFAULT_FACTOR_WORK_BUDGET`)

Runtime and structural ceilings in `fgf-core` and `src/private.rs` remain at 1024-bit prime / 4096-bit order (`MAX_PRIME_LIMBS = 16`, `MAX_ORDER_LIMBS = 64`) so raising `LAUNCH_MAX_PRIME_BITS` in a minor `5.x` release remains additive.
