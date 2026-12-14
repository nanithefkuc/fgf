# UOW-07: x86_64 Kernel Migration & Fused Butterfly Kernels (DIT, DIF, Additive)

**Spec coverage:** Requirements 43, 44, 45, 46, 47, 49, 50, 51
**Depends on:** `UOW-06`
**Blocks:** `UOW-08` *(acceptance for `CoeffVecRef::slice` + `butterfly_dit_assign_rows_with`)*, `UOW-10a`, `UOW-10`, `UOW-11`

## Goal

Migrate every existing x86_64 vector kernel (SSE2, SSSE3, SSE4.2, AVX2, GFNI, AVX-512) onto the collapsed `KernelDispatch` / `src/kernel/x86_64/` architecture, implement the 12 public `ops::butterfly_*` functions, and add register-resident fused vector butterfly kernels using shared `#[rite]` helpers.

## Deliverables

1. **x86_64 kernel migration (`src/kernel/x86_64/`, Req 48, 49, 50):**
   - Port all existing x86_64 kernel modules (`bytes`, `gf8`, `gf16`, `gf32`, `gf64`, `fan_paar`, `mersenne31`, `goldilocks`, `quad_mersenne31`, `residue`) to:
     - The unified `KernelDispatch` `const ACC: bool` + `Coeffs`/`Matrix`/`RowAddr` providers.
     - The new nominal field types (`Prime<S, W>` via `classify(MODULUS)` + `PrimeWord`, `Polynomial<S, W>`, `Extension<S, D>`).
     - The single cached `x86_64::Proof` token enum (no `Backend: Ord` comparisons, no `SIMD_BACKEND` bypass).
   - Ensure `Mersenne31`, `Goldilocks`, `QuadMersenne31` (and user-declared equivalents with identical algebraic presentation) hit the exact same SIMD tiers as 4.x. Any performance comparison claim MUST satisfy valid paired-benchmark rules (**Review #11**):
     - Either build an explicit matched cross-major adapter harness (`4.x` vs `5.0`) using equivalent byte inputs, independently checked outputs, and comparable coefficient-preparation cost, OR establish a clean pre-optimization `v5` baseline and scope throughput claims strictly to that within-`v5` comparison (never overlaying a `v5` manifest/bench directly onto `4.x`).
     - Update `benches/bench_pair.py` (`stage_snapshot_directory`, `overlay_snapshot`, `cargo_metadata` dependency checks) to preserve each arm's library sources and workspace member crates (`crates/fgf-core`, `crates/fgf-macros`) during snapshot staging.
2. **Public fused butterfly surface (`src/ops/butterfly.rs`, `src/ops.rs`, Req 43–46):**
   - Implement all 12 normative functions with destination-first arguments `(lo, hi, twiddle)` / `(lo, hi, row_len, twiddles)`:
     - `F: FieldBuffer`:
       - `butterfly_dit_assign`, `butterfly_dit_assign_with`, `butterfly_dit_assign_rows`, `butterfly_dit_assign_rows_with` (`#[cfg(feature = "alloc")]`)
       - `butterfly_dif_assign`, `butterfly_dif_assign_with`, `butterfly_dif_assign_rows`, `butterfly_dif_assign_rows_with` (`#[cfg(feature = "alloc")]`)
     - `F: BinaryField + FieldBuffer`:
       - `butterfly_additive_forward_assign`, `butterfly_additive_forward_assign_with`
       - `butterfly_additive_inverse_assign`, `butterfly_additive_inverse_assign_with`
   - Exact normative per-lane definitions (no implicit normalization):
     - DIT: `(a, b) -> (a + w*b, a - w*b)`
     - DIF: `(a, b) -> (a + b, w*(a - b))`
     - Additive forward (char 2): `u = a + w*b`, `v = u + b`
     - Additive inverse (char 2, same forward `w`): `b = u + v`, `a = u + w*(u + v)`
   - Geometry & precondition validation (E3, panic before mutation naming the operation, Req 44):
     - Unequal `lo.len()` / `hi.len()`, partial lanes (`len % F::BYTES != 0`), `row_len == 0`, `row_len % F::BYTES != 0`, `lo.len() != twiddles.len() * row_len`, multiplication overflow (`twiddles.len().checked_mul(row_len)`).
     - Empty inputs (`lo.is_empty() && hi.is_empty()`, and `twiddles.is_empty()` for `_rows` with valid nonzero `row_len`) are no-ops.
   - **Canonical output invariant (Req 45):** Every butterfly writes canonical lanes to both `lo` and `hi` for EVERY decodable input and EVERY twiddle including `w == 0` and `w == 1`, with zero byte-preserving exceptions, zero heap allocation, and zero temporary row buffers.
   - **Reconciliation closed (Locked Decision A4):** Remove 4.x `ops::butterfly_dit_stage` and `ops::butterfly_dit_stage_with` completely (Req 46 keeps stage loops in `butterfly-fft`).
3. **Register-resident x86_64 fused vector butterfly kernels (Req 45, 47):**
   - Implement single-pass register-resident vector butterfly kernels (load `lo`/`hi`, compute using shared `#[rite]` multiply/add/sub helpers, store `lo`/`hi`, handle tails via single-pass scalar loop) across the vectorized field families:
     - Prime folds: `Mersenne31` (SSE4.2 / AVX2 / AVX-512), `Goldilocks` (SSE4.2 / AVX2 / AVX-512), `QuadMersenne31` (SSE4.2 / AVX2 / AVX-512), generic `Residue` `u8`/`u32`/`u64` (AVX2 / AVX-512).
     - Binary fields: `GF(2^8)` (SSSE3 / AVX2 / GFNI / AVX-512), `GF(2^16)` / `Rijndael16` / `FanPaar16` (SSSE3 / AVX2 / GFNI / AVX-512), `GF(2^32)` / `GF(2^64)` (GFNI / FanPaar AVX2).
   - Special care for trivial twiddles `w == 0` and `w == 1`: must still canonicalize both `lo` and `hi` (e.g., for `Mersenne31` alias `0x7FFF_FFFF` or `Goldilocks` alias `>= p` or masked binary padding bits)!
   - Expose direct token-bearing butterfly entries under `internals` (for differential testing and benchmarking) and update `api/kernel_registry.py` / `benches/call_sites.json` as appropriate.

## Acceptance Criteria

- Every x86_64 tier (`v4x`, `v3_gfni_crypto`, `v3`, `v2`, `scalar`) passes direct-kernel vs scalar differential tests for all 12 butterfly operations and all migrated bulk ops across:
  - lengths `0`, `1`, sub-vector, exact vector, unroll boundaries, and unaligned/tail lengths;
  - non-canonical alias inputs (`p`, `u32::MAX`, `u64::MAX`, dirty padding bits);
  - trivial twiddles `w = 0`, `w = 1`, `w = -1`, and random twiddles;
  - `_rows` with `0`, `1`, `2`, `3`, `7`, `16` rows and varying `row_len`.
- Additive forward followed by additive inverse with the same twiddle recovers canonical `(a, b)` for all binary fields (including masked degrees).
- DIT and DIF formulas match mathematical definitions over all prime and binary fields (including `char == 2` where `a - x == a + x`).
- `just test-tiers` passes on the host's supported tiers; `just unsafe-check-gfni` (Miri) passes on GFNI owned-unsafe paths.

## Risks & Notes

- **Canonicalization under `w == 0` and `w == 1` (Req 45):** This is a classic bug trap when reusing `mul_add` shortcuts! For instance, in DIT with `w == 0`, `(a, b) -> (canonical(a), canonical(a))` — `hi` is overwritten with canonical `a`, NOT left untouched; in DIF with `w == 0`, `(a, b) -> (canonical(a + b), 0)`; in additive forward with `w == 0`, `(a, b) -> (canonical(a), canonical(a + b))`. Write explicit unit tests for `w == 0` and `w == 1` with aliased inputs on every single vector tier!
- **Shared `#[rite]` helpers (Req 47):** Factor vector multiply/add/sub primitives cleanly as `#[rite]` functions so single-row ops and butterflies share one audited instruction sequence per ISA.
