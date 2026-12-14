# UOW-10: Optional Nightly AArch64 `SVE2` / `SVE2-AES` Kernels

**Spec coverage:** Requirements 4, 52 *(Locked Decision A5)*
**Depends on:** `UOW-06`, `UOW-07`
**Blocks:** `UOW-11`, `UOW-12` *(verification integration & native release acceptance)*

## Goal

Implement the optional, off-default, nightly-only AArch64 `SVE2` / `SVE2-AES` kernel module behind `src/kernel/aarch64/`, caching capability tokens (never live vector length), using predicated loops and tails, and verified solely by direct scalar equality under QEMU at vector lengths 128, 256, and 512 bits.

## Deliverables

1. **Feature gating & SemVer boundary (Req 4, 52):**
   - Add off-default nightly-only Cargo feature (e.g., `sve2`, forwarding `simdispatch/sve` — explicitly excluded from default features, `API_STABLE_FEATURES`, and 5.0 SemVer guarantees, matching Req 4).
   - Ensure enabling or disabling `sve2` never alters the stable public API surface on any target (`x86_64`, `aarch64`, `wasm32`).
   - Never expose SME as a `Backend` variant (Req 4).
2. **AArch64 `SVE2` / `SVE2-AES` kernels (`src/kernel/aarch64/`, Req 49, 52):**
   - Cache `Sve2` / `Sve2Aes` capability tokens separately inside `kernel::aarch64::Proof` — **NEVER** infer `Sve2Aes` from `Sve2` or from a board name, and **NEVER** cache the live vector length (`cntb`/`cntw`/`cntd` / `Backend::lane_bytes_on_host`), since SVE VL can vary per thread, core, or process.
   - Implement predicated vector loops (`svwhilelt_*`) covering both main loop and tail in a single vector-length-agnostic pass for target operations (bytes XOR / `add_gather_offsets`, binary `GF(2^8)` / `GF(2^16)` / `GF(2^32)` / `GF(2^64)` using SVE2 `PMULL` / `TBL` / SVE2-AES where applicable, and prime `Mersenne31` / `Goldilocks` / canonical butterflies, respecting recursive `UnpaddedBinary` safety).
   - Respect `SIMD_BACKEND` downgrade overrides cleanly via `simdispatch::Selection` (including downgrading from `sve2_aes` → `sve2` → `neon_aes` → `neon` → `scalar` when `UOW-10a` NEON tiers are compiled).
3. **QEMU multi-VL verification & Orange Pi 6 (CIX P1) native verification (Req 52, A5):**
   - **QEMU multi-VL harness (`crate.just`):** Dedicated nightly recipe (`just test-aarch64-sve2`) running the direct-kernel vs scalar equality suite under `qemu-aarch64` at:
     - `sve128=on` (VL = 128 bits)
     - `sve256=on` (VL = 256 bits)
     - `sve512=on` (VL = 512 bits)
     logging the live VL observed in **each test process** (not from the cached dispatch proof), testing lengths `0..=512` bytes, unaligned tails, non-canonical aliases, masked binary padding, and all predicated edge cases. QEMU verification makes **zero performance claims** (B7, Req 52).
   - **Orange Pi 6 (CIX P1) native hardware verification criteria (before publication):**
     - Treat the Orange Pi 6 (CIX P1) strictly as a **verification target** — never assume SVE2, SVE2-AES, or a vector length from the board name, and never claim unmeasured execution.
     - Explicitly probe and record observed CPU features (`sve2` vs `sve2-aes`), live per-process VL, core placement (`taskset -c ...` / heterogeneous cluster), and actual serving tier (`backend()`, `backend_for::<F>()`, `SIMD_BACKEND` downgrades).
     - Run direct-kernel vs scalar differentials and applicable unsafe checks natively on all SVE2/SVE2-AES tiers attested by the host CPU; exclude SVE2 from `BENCHMARKS.md` unless paired native measurements on that verified host back every claim.

## Acceptance Criteria

- Default builds and `--features alloc,std,simd,simd512` compile on stable MSRV 1.93 with zero nightly features required.
- Nightly AArch64 build with `--features sve2` compiles cleanly and passes direct scalar-equality tests under QEMU at VL 128, VL 256, and VL 512, logging distinct live VL per process.
- Native Orange Pi 6 (CIX P1) verification receipt records observed CPU capability flags (`sve2` / `sve2-aes` checked independently), pinned core placement, serving tier, and direct differential results across all hardware-attested tiers.
- Code audit confirms zero cached VL globals, zero `Sve2 -> Sve2Aes` inference, and zero SME references.
- `api/surface.py` confirms `sve2` introduces zero stable API items.

## Risks & Notes

- Because `sve2` is nightly-only and off-default, keep it completely isolated under `#[cfg(all(target_arch = "aarch64", feature = "sve2"))]` so MSRV 1.93 builds, `just api`, and `just validate` on stable never touch nightly SVE intrinsics.
- If `archmage` / `std::arch::aarch64` SVE2 intrinsics require `#[target_feature(enable = "sve2")]` + `unsafe`, register any owned-unsafe SVE2 blocks explicitly with `SINCE–THUS` safety proofs.
