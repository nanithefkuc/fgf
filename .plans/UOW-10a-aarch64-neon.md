# UOW-10a: AArch64 `NEON` / `NEON-AES` Kernels (MSRV 1.93 Stable)

**Spec coverage:** Requirements 4, 45, 47, 49, 50, 51, 52 *(Locked Decision A5)*
**Depends on:** `UOW-06`, `UOW-07`
**Blocks:** `UOW-11`, `UOW-12`

## Goal

Implement active, stable (MSRV 1.93) AArch64 `NEON` (`Backend::Neon`) and `NEON-AES` (`Backend::NeonAes`) vector kernels under `src/kernel/aarch64/` using `archmage::{NeonToken, NeonAesToken}`, covering unpadded byte XOR, binary nibble-shuffle / carry-less multiplication (`vqtbl1q_u8`, `vmull_p64`), prime folds (`Mersenne31`, `Goldilocks`, `QuadMersenne31`), and single-pass canonical fused butterflies — verified under QEMU across `neon_aes`/`neon`/`scalar` and natively on an **Orange Pi 6 (CIX P1)** before publication.

## Deliverables

1. **Stable MSRV 1.93 dispatch integration (`src/kernel.rs`, `src/kernel/aarch64.rs`, Req 4, 49):**
   - Advertise `Backend::Neon` and `Backend::NeonAes` in `FGF_TIERS` under `#[cfg(all(feature = "simd", target_arch = "aarch64"))]`.
   - Extend `kernel::aarch64::Proof` to carry `Neon(NeonToken)` and `NeonAes(NeonAesToken)` resolved via explicit `match` from `simdispatch::Selection` (never `Backend: Ord`, never bypassing `SIMD_BACKEND` downgrade overrides, and never inferring `NeonAes` from `Neon` or a board name).
   - Maintain identical stable public API surface across `x86_64`, `aarch64`, and `wasm32`, compiling cleanly on stable MSRV `1.93` under `--no-default-features`, default, `--features alloc`, `--features simd512`, and `--features internals` (explicitly NOT gated on nightly).
   - Expose direct token-bearing AArch64 kernel entries under `internals` (when `feature = "internals"` on `aarch64`) for direct differential testing and native benchmarking.
2. **AArch64 `NEON` / `NEON-AES` kernel implementations (`src/kernel/aarch64/`, Req 35, 45, 47, 50, 51):**
   - **Bytes & unpadded XOR / `add_gather_offsets` (`NeonToken`):** 128-bit `veorq_u8` main loops with scalar tails. Strictly respect recursive `UnpaddedBinary` classification (`UOW-06`) so masked flat binary fields (`24`/`48`-bit and non-word degrees), `Normal`/`Cantor` where applicable, `Gf1` component widths outside `{8, 16, 32, 64}`, and interior-padded component extensions (e.g., `extension(GF(32), [1, 1])`) NEVER dispatch into unmasked `veorq_u8`.
   - **Binary fields (`GF(2^8)`, `GF(2^16)`, `GF(2^32)`, `GF(2^64)` — `Polynomial`, `Aes8`, `Rs8`, `Rijndael*`, `FanPaar*`):**
     - `NEON` (`NeonToken`): 16-byte `vqtbl1q_u8` nibble-shuffle multiplication/accumulate/scatter/gather/matrix/butterfly kernels.
     - `NEON-AES` (`NeonAesToken`): 64-bit carry-less `vmull_p64` polynomial multiplication kernels (for `GF(2^16)` / `GF(2^32)` / `GF(2^64)` and tower reductions) paired with `veorq_u8` / `vqtbl1q_u8` single-pass operations.
   - **Prime & extension folds (`Mersenne31`, `Goldilocks`, `QuadMersenne31`, user-declared equivalents):**
     - NEON 128-bit vector add/sub/mul/accumulate/scatter/gather/matrix/butterfly kernels using `classify(MODULUS)` / structural descriptor routing identically to `x86_64`.
   - **Single-pass canonical butterflies (`Req 45, 47`):**
     - Register-resident single-pass `butterfly_assign` (DIT, DIF, additive forward, additive inverse) and `butterfly_rows_assign` (DIT, DIF) writing canonical outputs on EVERY input (including non-canonical aliases and dirty padding bits) and EVERY twiddle including `w == 0` and `w == 1`.
   - Document and justify any owned `unsafe` NEON/NEON-AES blocks (or `#[arcane]`/`#[rite]` token bounds) with explicit `SINCE–THUS` safety proofs, and register any AArch64-gated coverage exclusions in `crate.just` + `AGENTS.md` if needed.
3. **QEMU verification & Orange Pi 6 (CIX P1) native hardware acceptance (A5, Review #12):**
   - **QEMU AArch64 tier sweep:** Add a stable `crate.just` recipe (e.g., `just test-aarch64-neon`) running `aarch64-unknown-linux-gnu` tests under `qemu-aarch64` across:
     - `neon_aes` (default / `SIMD_BACKEND=neon_aes`)
     - `SIMD_BACKEND=neon`
     - `SIMD_BACKEND=scalar`
     exercising direct-kernel vs scalar differential equality across length boundaries (`0..=512` bytes, unaligned tails), non-canonical prime aliases, masked binary / interior-padded lanes, and all 12 butterfly operations (`w = 0`, `w = 1`, `-1`, random).
   - **Orange Pi 6 (CIX P1) native hardware acceptance (required before `5.0.0` release):**
     - Treat the Orange Pi 6 (CIX P1) strictly as a **verification target** — never claim unmeasured execution or infer hardware capabilities from the board name.
     - Record exact observed CPU features (from `/proc/cpuinfo` / `archmage` runtime probe) separately for `NeonToken` and `NeonAesToken`.
     - Pin benchmark and native acceptance runs to an explicit verified core (`taskset -c ...` / `FEC_GOLDEN_CORE`), recording the exact core cluster/type and clock configuration.
     - Verify exact serving arm (`backend()`, `backend_for::<F>()`, and `backend_report` across `neon_aes`, `neon`, `scalar`) for every field family.
     - Execute full direct-kernel differentials, `UOW-11` verification tests, and applicable unsafe checks natively on the Orange Pi 6.
     - Run paired native benchmarks on the Orange Pi 6 **before** adding any AArch64 throughput claims to `BENCHMARKS.md`.

## Acceptance Criteria

- Stable MSRV `1.93` `cargo check --target aarch64-unknown-linux-gnu` passes across `--no-default-features`, default, `--features alloc`, `--features simd512`, and `--features internals` (and `--no-default-features --features alloc,std,simd,simd512,internals`).
- `qemu-aarch64` test runs pass direct-kernel vs scalar differentials and `SIMD_BACKEND` downgrade tests across `neon_aes`, `neon`, and `scalar` (including masked/interior-padded binary safety and `w = 0`/`w = 1` canonical butterflies).
- Native Orange Pi 6 (CIX P1) verification receipt records observed CPU features, pinned core ID/cluster, serving-arm evidence (`neon_aes`, `neon`, `scalar`), direct differentials, and paired benchmark measurements before `UOW-12` publication.

## Risks & Notes

- **`NeonToken` vs `NeonAesToken` capability separation:** Do NOT assume `NeonAes` / `pmull` exists merely because `aarch64` or `Neon` is present, and ensure `SIMD_BACKEND=neon` cleanly downgrades `NeonAes` systems to `Neon` without executing `vmull_p64`.
- **Safe `archmage` intrinsics vs owned `unsafe`:** Prefer safe `archmage` `#[arcane]` / `#[rite]` wrappers wherever `archmage 0.9.33` provides safe NEON/PMULL intrinsics on MSRV 1.93, and register any unavoidable `unsafe` blocks under the crate's unsafe-residue and Miri rules.
