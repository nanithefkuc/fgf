# UOW-06: Unified `KernelDispatch`, Arch-Symmetric Layout & Portable Engines

**Spec coverage:** Requirements 34, 35, 47, 48, 49, 50, 51
**Depends on:** `UOW-03`, `UOW-04`
**Blocks:** `UOW-07`, `UOW-08`, `UOW-09`, `UOW-10`

## Goal

Collapse `KernelDispatch` into its unified 5.0 contract, reorganize `src/kernel/` into the arch-symmetric layout with one cached `Selection` and arch-gated capability-token `Proof` enum, wire `Prime<S, W>` classification & `PrimeWord` routing, and complete the portable scalar byte engines for wide primes (`Uint<L>`) and masked flat binary fields (`2..=64`).

## Deliverables

1. **Collapsed `KernelDispatch` contract (`src/field/dispatch.rs`, Req 47, 48):**
   - Remove all duplicated `_with`/`_plan` and `#[cfg(feature = "alloc")]`-gated trait methods from `KernelDispatch`.
   - Adopt the unified shape (matching SPEC-019 Interface §Private dispatch contract):
     - `prepare`, `prepared_coeff`, `backend`
     - `add_assign`, `sub_assign`, `add_gather_offsets`, `add_scalar<const SUB: bool>`
     - `mul_assign`, `mul_row<const ACC: bool>`
     - `scatter<const ACC: bool, C: Coeffs<Self>>`
     - `gather<const ACC: bool, C: Coeffs<Self>>`
     - `matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>`
     - `elementwise<const ACC: bool>`
     - At most two butterfly hooks: `butterfly_assign(..., shape: ButterflyShape, twiddle: Broadcast<'_, Self::Prepared>)` and `butterfly_rows_assign<C: Coeffs<Self>>(..., shape: Radix2, twiddles: &C)` (Req 47).
   - Zero-copy `Coeffs`, `Matrix`, and `RowAddr` internal provider traits: `Matrix` providers MUST borrow prepared payloads or compact operands rather than copying wide tables per access (Req 48).
   - Keep `sub_into` cleanly supported (either via `sub_into` hook or unified `add_sub_into` — verify zero regression vs 4.x fused single-pass `sub_into` kernels).
2. **Arch-symmetric layout & single cached `Selection`/`Proof` (Req 49):**
   - Reorganize `src/kernel/`:
     - Move `src/kernel/x86/` → `src/kernel/x86_64/`.
     - Create `src/kernel/aarch64/` and `src/kernel/wasm32/` (holding their arch-gated `Proof` enums and portable/target hooks, ready for `UOW-10a` NEON/NEON-AES, `UOW-10` SVE2/SVE2-AES, and 5.x Wasm128).
     - Move `matrix_provider` outside x86-only `#[cfg]` gates so every target compiles and shares the same provider abstractions.
   - One cached `simdispatch::Selection` over compiled tiers only (P9) and one cached arch-gated capability-token `Proof` enum.
   - Audit every dispatch & fallback path so NO fallback bypasses `SIMD_BACKEND` and NO code infers capability from `Backend` ordering instead of an exact token proof (Req 4, 49).
3. **`Prime<S, W>` classification, `PrimeWord` routing & wide-prime byte engine (Req 50):**
   - Select specialized folds (Mersenne31, Goldilocks) strictly via `const fn classify(S::MODULUS)` inside `fgf` — NEVER from a spec-supplied strategy tag.
   - Route generic residue kernels through a private `PrimeWord` trait on `W` (`u8`, `u16`, `u32`, `u64`, `Uint<L>`).
   - Wide primes (`Uint<L>`, `L >= 2`):
     - Montgomery-form `Prepared` coefficient.
     - Complete portable scalar byte engine covering every `KernelDispatch` entry (including single-pass `butterfly_assign` / `butterfly_rows_assign`, `add_scalar`, `scatter`, `gather`, `matrix`, `elementwise`, canonicalizing decode/encode).
4. **Flat binary (`2..=64`) & packed/component binary extension engines (Req 35, 51):**
   - Flat binary `Polynomial<S, W>` (`2..=64`):
     - Degree `<= 8`: associated-const nibble/affine banks (supporting masked padding for degrees `2..=7` and full byte for degree `8`).
     - Degree `9..=16`: lazy tables behind `cfg(feature = "std")` (with portable fallback when `no_std`).
     - Degree `17..=64`: portable carry-less multiplication (no unmeasured vectorization).
   - **Masked binary lane safety & recursive `UnpaddedBinary` classification (Req 35 — Review #3):**
     - Audit `add_assign`, `sub_assign`, `add_gather_offsets`, `mul_row`, `butterfly_*` across every characteristic-2 layout with padding bits, classifying unmasked-XOR eligibility **recursively** (never via `degree % 8 == 0` alone, and never trusting `D * B::BYTES * 8` on component extensions):
       - Flat `Polynomial` / `Basis` is unpadded **only** for full machine word widths `degree ∈ {8, 16, 32, 64}` (`24`- and `48`-bit bases occupy `4` / `8` wire bytes and MUST stay masked).
       - `Extension` with `storage = packed` is unpadded **only** when `total_degree == storage_width ∈ {8, 16, 32, 64}`.
       - `Extension` with `storage = components` over `Gf1` is unpadded **only** when `D ∈ {8, 16, 32, 64}` (matching **A1** wire widths `1/2/4/8` bytes).
       - `Extension` with `storage = components` over any other `Base` is unpadded **only** when `Base` itself is recursively unpadded — preserving interior padding detection (`extension(GF(32), [1, 1])` over `binary(0x25)` has `BYTES = 2`, `STORAGE_BITS = 10`, with 3 interior padding bits in byte 0 and 3 high padding bits in byte 1; `[0xe0, 0xe0]` decodes to `ZERO`).
     - Ensure masked binary lanes (including `24`-/`48`-bit bases, interior-padded component extensions, and nested extensions) NEVER pass uncanonicalized inputs through raw unmasked byte XOR without masking/sanitizing padding bits, and always zero all padding bits on canonicalizing outputs (`canonicalize_*`, `butterfly_*`, `encode`).
5. **Single-pass scalar butterfly fallback (Req 45, 47):**
   - Implement the engine's fallback `butterfly_assign` (DIT, DIF, additive forward, additive inverse) and `butterfly_rows_assign` (DIT, DIF) as a single-pass scalar decode-compute-encode loop (NEVER multi-pass `mul_into` + `add` + `sub`), always writing canonical lanes to both `lo` and `hi` including for `w == 0` and `w == 1`.

## Acceptance Criteria

- `cargo check --no-default-features`, `--features alloc`, `--all-features`, and cross-checks for `aarch64-unknown-linux-gnu` and `wasm32-unknown-unknown` compile cleanly with zero x86-specific leaks.
- `KernelDispatch` has zero `#[cfg(...)]` trait items and at most 2 butterfly methods.
- All `ops` entries work end-to-end on the scalar tier (`SIMD_BACKEND=scalar`) across: Mersenne31, Goldilocks, `u8`/`u16`/`u32`/`u64` generic primes, `Uint<2>` (128-bit) and `Uint<4>` (256-bit) wide primes, flat binary degrees `2, 5, 8, 12, 16, 24, 32, 48, 64`, normal/Cantor degree `2, 4, 8`, `Gf1`-base component extension, packed binary extensions, and odd-prime towers.
- Masked-lane tests feeding dirty padding bits into `add_assign`, `sub_assign`, `add_gather_offsets`, ordinary `ops`, `canonicalize_*`, and butterflies confirm zero padding leaks across: flat/packed/component degrees `24` and `48`, separate per-component dirty padding in `extension(GF(32), [1, 1])` (`[0xe0, 0xe0]` decoding to zero), and nested component extensions over masked bases (checking decoded values for ordinary `ops` and exact canonical bytes for butterflies/`canonicalize_*`).
- `Prime` `classify(MODULUS)` test confirms a user-declared `field! { MyM31 = prime(0x7FFF_FFFF); }` routes to the Mersenne31 kernel family identically to shipped `Mersenne31` (Req 7, 50).

## Risks & Notes

- **`src/internals.rs` visibility facade:** Moving `kernel/x86` → `kernel/x86_64` will affect `internals` re-exports, `api/kernel_registry.py`, and `crate.just` `COV_IGNORE_*` regexes. Coordinate path updates carefully with `UOW-07` and `UOW-12`.
- **Zero-copy `Matrix` provider ergonomics:** Verify that both `&[Elem<F>]` (unprepared) and `CoeffMatrix<F>` (prepared, behind `alloc`) implement `Matrix<F>` cleanly without copying nibble/affine tables or Montgomery buffers per element/row access.
