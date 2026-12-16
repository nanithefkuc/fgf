# AGENTS.md — `fgf`

Crate-local operating guide for `fgf` (shared ecosystem rules live in root
`AGENTS.md` and `RULES.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Benchmark harness & paired-measurement manual:** `benches/README.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

---

## Tooling Quick Start

Run all commands on a remote compute node (`U1`); run `just --list` for the
exact surface:

- `just doctor` — verify required tools, MSRV (`1.93`), nightly Miri, and `ETALE_CORE`.
- `just test [ARGS]` / `just test tiers` — host tests, or every tier in `v4x v3_gfni_crypto v3 v2 scalar`.
- `just validate` — full PR gate (`lint`, `deps`, `doc`, default/doctests, `coverage` ≥95%).
- `just validate <check>` — single gate (`lint`, `doc`, `doc-stable`, `deps`, `features`, `features-internals`, `miri`, `coverage`, `coverage-native`, `api`, `api-semver`, `registry`, `msrv`, `examples`, `cross`, `comparisons`, `gather32`, `benchmarks`, `benchmarks-native`, `package`, `package-api`, `publish-dry`, `isa <TIER>`, `release`).
- `just bench <mode> [ARGS]` — benchmark entry point (`just bench help`; always run under `etale-bench`).
- `just api-update` — rewrite `api/` inventory (only inside an explicitly authorized API change).
- `just release-preflight <X.Y.Z> [BASE]` — advisory audit of `release:*` Issues and open PRs (`U9`).

Normal `cargo` commands are fine for fast inner-loop work.

---

## Closed Public Module Surface (`A1`, `A2`)

Every stable item has exactly one canonical export path behind facade modules.
The module set below is closed for 4.x:

| Module | Holds |
| --- | --- |
| `fgf` | Type model & process query: `FiniteField`, `FiniteFieldRepr`, `Elem`, `Field`, `FieldElem`, `FieldBuffer`, `HasGenerator`, `RangeError`, `Backend` (`simdispatch::Backend`), `backend`, `backend_for` |
| `fgf::prime` | Degree-one fields: `Residue`, `Mersenne31`, `MersenneFold`, `Goldilocks`, `GoldilocksFold`, `PrimeField`, `PrimeIdentity`, `PrimeCharacteristic`, `is_prime` |
| `fgf::binary` | Char-2 presentations: `Polynomial`, `AES`, `RS`, `Normal`, `Cantor`, `BinaryRepr`, `BinaryField`, `BinaryDegree`, `Rijndael{16,32,64}`, `FanPaar{2,4,8,16,32,64}` |
| `fgf::extension` | User-defined & odd-char extensions: `Extension`, `ExtensionSpec`, `ExtensionField`, `ExtensionStorage`, `Relation`, `Components`, `Packed`, `PackedPadded`, `PackedWord`, `QuadMersenne31`, `ComplexMersenne31` |
| `fgf::maps` | Field maps: `Embedding`, `Isomorphism`, `Postcompose`, `ImageError` |
| `fgf::ops` | Byte-lane bulk ops, `butterfly_additive_*`, `butterfly_dit_stage[_with]`, `Coeff*`, `PreparedCoefficient` |
| `fgf::ops::bits` | Bit-packed GF(2) ops (`bytes_for`, `xor_*`, `and*`, `*_range*`, `weight`, `is_zero`, `dot_product`, `pack/unpack_bytes_into`) |
| `fgf::internals` | Feature-gated, visibility-only (`internals = []`), no stability promise: kernels, tiers, thresholds, tables, descriptors, raw helpers |

**Placement rules (first match):**
1. Field-independent type model or process query → crate root.
2. Shipped presentation/field → `binary` (char 2), `prime` (degree 1), else `extension`.
3. Type/trait required by user `ExtensionSpec` → `extension`.
4. Map between fields → `maps`.
5. Bulk op → `ops::bits` (bit-packed) else `ops`; prepared state/views follow their op's module.
6. Kernels, tiers, thresholds, tables, descriptors → `internals`.
7. Otherwise → stop and ask the maintainer.

**Surface constraints:**
- `FieldBuffer` is the sole stable bound for byte-lane `ops`; `Field::Raw` is `Send + Sync`.
- Every public trait is sealed except `ExtensionSpec`.
- `Backend` is the sole external re-export; no backend facts leak beyond `backend()`, `backend_for()`, and `Backend`.
- Concrete `Elem` families may provide inherent `const fn` counterparts of `FieldElem`, `ExtensionField::{from,to}_components`, and `BinaryField::sqrt` with identical names/semantics.
- Internal dependencies point strictly downward: `facades → ops/maps → engine → field implementation`.

---

## Error Classification (`A3`)

Changing any row is a breaking API change:

| Check | Class |
| --- | --- |
| Characteristic prime & in range; `1 ≤ N ≤ 64`; field order `< 2^128` | `E1` (const assert) |
| Binary irreducible poly / valid normal or Cantor basis | `E1` (const assert) |
| Extension base/char/degree/relation/storage/descriptor validity | `E1` (const assert) |
| Shipped `GENERATOR` full multiplicative order | `E1` (const assert) |
| `Embedding` (`src_deg \| dst_deg`, unequal) & `Isomorphism` (equal deg) | `E1` (const assert) |
| Canonical map existence (`Embedding::new`, `Isomorphism::new`) | `E2` (runtime panic) |
| Row geometry, lengths, offsets, overlap, coefficient counts | `E3` (runtime panic) |
| Residue or index out of range | `E4` (`Result<_, RangeError>`) |
| Supplied generator-image count or transported relations | `E4` (`Result<_, ImageError>`) |
| Partial restriction, prime-subfield readout, collection lookups | `E4` (`Option`) |

---

## Domain Invariants (Frozen for 4.x)

- **Total scalar arithmetic:** `inv(0) == 0`, `x / 0 == 0`, `0^0 == 1`; `Eq`/`Hash`/`Ord` use canonical storage (`Ord` = presentation order).
- **Frozen encodings:** Fixed-width little-endian lanes (`BYTES`); bit-packed LSB-first with caller-maintained zero padding; AES `0x11B`, RS `0x11D`, shipped tower/normal/Cantor bases, and `GENERATOR` values.
- **Validation before write:** Gather/matrix/butterfly ops validate full geometry before mutating any destination byte.
- **Major-version coupling:** A breaking `simdispatch` bump changes `fgf::Backend` and requires a major `fgf` release.

---

## SIMD, Tests & Coverage Exclusions

- **Tiers:** `v4x v3_gfni_crypto v3 v2 scalar` (`v4x` requires `simd512`). Safe scalar behavior is the differential oracle.
- **x86 layout:** `src/kernel/x86/<family>/<isa>.rs` (split into `<isa>/<shape>.rs` only when large; Fan–Paar splits width then ISA; residue single-row splits `u8`/`u32`/`u64`).
- **Tests:** Keep deterministic fixtures (`src/kernel/tests/fixtures.rs`); GF(2^16) byte lengths must be even; direct kernel tests pass a concrete fn item to `run_entry` for `just validate registry` / `isa` receipts.
- **Coverage gate scopes (`scripts/common.sh`, ≥95% gate):** only the dispatch modules (`kernel/gf8.rs`, `kernel/tower.rs`) are excluded — structurally: `llvm-cov` scores generic functions by their best single instantiation (1596/1958 = 81.51% even with every tier executing under SDE), pending an unfiltered-lcov audit. GFNI and AVX-512 files are gated; this supersedes the ISA-list part of PR #160. On 4.x the archmage-macros ≤0.9.31 brace-span defect (fixed upstream in 0.9.32) leaves those groups mapping only wrapper scaffolding (374 lines) and thins the other archmage-wrapped kernels, including the AVX2/SSSE3/SSE4.2 files; real kernel lines arrive with archmage ≥0.9.32 (v5).
  - **Scopes:** `full-isa` (default; CI `merge`/`native`; requires native `v4x`) and `gfni-native` (hosts executing GFNI but not AVX-512; provisioned via `FGF_COVERAGE_SCOPE=gfni-native`; gates GFNI, excludes AVX-512 + dispatch). The probe requires the host's native tier to equal the scope tier exactly and fails closed — it never switches scope silently, and unqualified hosts get no local 95% result.
