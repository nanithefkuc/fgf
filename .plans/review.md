# fgf 5.0 implementation plan review

Scope: [development plan](README.md), UOW-00 through UOW-12, and the [launch calibration notes](UOW-04-calibration-notes.md). This is a static review of the plans against the 5.0 design, the 4.x API inventory, and selected implementation and test files. Source observations describe work in progress, not a completed implementation audit. No builds, measurements or kernel executions form part of this review.

**Resolve the wire layout, literal coordinates and shipped const API before freezing 5.x compatibility.** The architecture does not need a redesign. Several acceptance criteria need stronger fixtures or a clearer distinction between what a check measures and what it claims.

## Release context

Publication is not imminent. The maintainer expects published `simdispatch 1.0`, actual NEON and SVE2 kernels, and native hardware verification before release. The Git dependency on `zlimb` is acceptable during development; registry resolution belongs to publication preparation, not the current implementation queue.

The planned native host is an [Orange Pi 6 with a CIX P1](http://www.orangepi.org/html/hardWare/computerAndMicrocontrollers/details/Orange-Pi-6.html). Treat it as a target for verification, not evidence that any particular kernel or vector length has run.

That release intent differs from the [deferred work list](README.md#L114) and [UOW-10](UOW-10-aarch64-sve2-experimental.md#L13), which defer NEON and treat SVE2 as optional, nightly-only and QEMU-verified. Make the native deliverables and their acceptance criteria explicit before UOW-12. Requiring native verification does not by itself require enabling SVE2 by default or stabilizing its API.

## Decisions before API and wire freeze

### 1. Separate physical geometry from mathematical width

[UOW-03, lines 30–33](UOW-03-field-model-and-families.md#L30) requires `STORAGE_BITS` and all unsafe proofs to derive from library-owned types, never from a spec constant. `Polynomial<Spec3, u8>` and `Polynomial<Spec7, u8>` have the same physical word and byte width but different active bit counts. The word alone cannot supply both answers.

`src/field/binary_family.rs:894,1493` takes `STORAGE_BITS` directly from `S::DEGREE`. This conflicts with the stated provenance rule; it does not by itself demonstrate undefined behavior.

- To retain the rule, select a sealed library-owned width marker and check its agreement with the declaration.
- Alternatively, explicitly revise the rule to allow validated mathematical metadata while deriving physical size, alignment, pointer bounds and all unsafe preconditions independently of that metadata.
- Exercise forged specs with inconsistent degree, word and tables. A fingerprint detects accidental mismatch, not hostile input.

### 2. Specify the exact byte width of components directly over `Gf1`

[UOW-03, line 45](UOW-03-field-model-and-families.md#L45) says “narrowest masked little-endian byte lane.” Two plausible interpretations differ on the wire:

| Absolute degree | Narrowest `u8/u16/u32/u64` word | `ceil(D / 8)` |
| ---: | ---: | ---: |
| 12 | 2 bytes | 2 bytes |
| 17 | 4 bytes | 3 bytes |
| 24 | 4 bytes | 3 bytes |
| 33 | 8 bytes | 5 bytes |
| 48 | 8 bytes | 6 bytes |

Both `src/field/extension_family.rs:116–119` and `crates/fgf-core/src/descriptor.rs:787–793` use the byte ceiling. Runtime–oracle agreement therefore cannot decide the contract. Prefer the narrowest-word rule for consistency with packed binary extensions, or explicitly specify the compact byte exception. Freeze independent byte fixtures at 17, 24, 33 and 48, including dirty high bits, two adjacent lanes and a nested component extension. A width change alters every following lane offset.

### 3. Audit interior padding, not just high bits of the whole lane

[UOW-06, lines 44–46](UOW-06-kernel-dispatch-and-arch-layout.md#L44) uses `STORAGE_BITS < BYTES * 8` to identify masked fields. That misses component storage over a masked base:

```rust
fgf::field! {
    B = binary(0x25);
    E = extension(B, [1, 1]);
}
```

`B` is GF(32). The quadratic `X² + X + 1` is irreducible over it: a root would have order 3, but 3 does not divide 31. `E` stores two five-bit components in two bytes. The component layout reports 16 storage bits (`src/field/extension_family.rs:122–125`), yet both bytes contain three padding bits. `[0xe0, 0xe0]` decodes to zero.

Classify unmasked XOR eligibility recursively. Exercise dirty padding in each component separately and in nested extensions. Check decoded values for ordinary arithmetic and exact canonical bytes where required, especially butterflies and explicit canonicalization. Also include packed degrees 24 and 48: byte alignment does not imply a full machine word.

### 4. Disambiguate normal and Cantor literals

[UOW-04, lines 23–26](UOW-04-fgf-macros-and-shipped-fields.md#L23) describes literals in the field's own basis but also mentions polynomial coordinates for `normal(E)` and `cantor(SEED)`. Are polynomial coordinates only for the basis parameters, or also for every element literal?

In a normal basis of degree eight, the sum of all conjugates is the nonzero trace of the normal element, hence one. The raw normal coordinates of one are `0xff`; polynomial coordinates are `0x01`. A literal `1` cannot mean both coordinate words.

The implementation interprets element literals as polynomial words and converts them (`src/private.rs:1603,1630`, `crates/fgf-macros/src/validate.rs:1297–1307`, `tests/v5_macros.rs:358–361`). Document the choice separately for basis seeds, `elem!`, generators, relation coefficients and `from_raw`/`to_raw`. Pin an example where the two coordinate systems differ, including a nested literal.

### 5. Enumerate the shipped tower const API exceptions

[UOW-03, lines 48 and 64](UOW-03-field-model-and-families.md#L48) and [UOW-04, line 54](UOW-04-fgf-macros-and-shipped-fields.md#L54) promise the 4.x inherent const surface. The [4.x inventory](../api/inventory/default-x86_64-unknown-linux-gnu.txt#L1430) includes `pow(self, u128)` and `sqrt(self)` on shipped binary towers. `QuadMersenne31` also has `pow(self, u128)` at line 1602.

- Retaining `pow(u128)` shadows the new generic `pow(impl Into<Nat<'a>>)` on concrete types. Preserve the const capability under `const_pow` and document the source migration.
- Decide whether the existing shipped `sqrt` methods survive as exceptions to deferring a general square-root API. If removed, list the removal and the characteristic-two runtime replacement `x.frobenius(F::DEGREE - 1)`.
- Check both concrete and generic calls with a borrowed wide exponent, not just `pow(3)`. An unsuffixed literal can compile against the wrong signature.

The [open API questions](README.md#L90) about `batch_invert_*_scratch` and `butterfly_dit_stage*` also need explicit decisions. Avoid duplicate spellings for typed in-place inversion; decide the out-of-place operation separately. Keeping stage scheduling in `butterfly-fft` favors removing the stage helpers.

## Mathematical fixtures and calibration

### 6. Replace both impossible wide-lane examples

[UOW-08, line 41](UOW-08-ops-refinements-bits-and-batch-inv.md#L41) proposes two examples for `BYTES > 512`. Neither fits the order ceiling:

| Minimal raw word × degree | Lower bound on characteristic | Consequence |
| --- | --- | --- |
| 64 bytes × 16 | `p > 2^448` | `p^16 > 2^7168` |
| 16 bytes × 64 | `p > 2^64` | `p^64 > 2^4096` |

The requirement is achievable through word padding. `tests/v5_ops.rs:109–118` already provides a good replacement: `p = 2^64 + 51`, degree 54 and `54 × 16 = 864` bytes. Degree 63 over that prime would occupy 1008 bytes while still fitting the order cap, given a verified irreducible presentation. Size scratch by actual element layout, not by the bit length of the field order.

### 7. Keep the launch calibration reproducible

The [calibration notes](UOW-04-calibration-notes.md#L14) support 512 characteristic bits and 4096 order bits as candidate limits. They report a full-width `const_pow(p - 1)` failure at 1024 bits, not a failure of every 1024-bit operation. The extension rows mostly measure declaration and literal construction, not const extension inversion or exponentiation; those are not promised for arbitrary declared towers.

Record the exact consumer inputs, compiler flags, host, timings and lint outcome. Include an all-one maximum-width exponent, difficult inversion operands, moduli near limb boundaries, expensive successful primality and irreducibility checks, and trial division near the work limit. Check several declarations together. Keep expansion timing distinct from total downstream compilation time.

Correct the GF(2^64) row: the degree is 64, the order `2^64` needs **65 bits**, and the largest index and group order `2^64 - 1` need 64. This is a useful test of the distinction between `Field::ORDER` and `Field::Int`.

### 8. Test a non-aligned relative tower and a twisted inclusion

The [UOW-05 basis formula](UOW-05-maps-and-relative-coordinates.md#L44) is correct. The successive compositum degrees are `lcm(m, n_i)`; their ratios telescope to the relative degree. A stronger fixture uses source degree 4 and target tower degrees `1 → 6 → 24`. Neither the source nor the degree-six intermediate field contains the other.

- Relative radices: `lcm(4, 6) / 4 = 3`, then `lcm(4, 24) / 12 = 2`.
- For presentation generators `α, β`, the expected order is `1, α, α², β, αβ, α²β`.
- Supply verified images through `from_images` if canonical coverage is absent. Check the actual six basis values, not just round trips: matching permutations in both conversions can hide a bug.

Exact agreement with `to_components` holds for the structural inclusion. For an inclusion precomposed with an automorphism `σ`, the basis in the target stays fixed but source coordinates change by `σ⁻¹`. For example, conjugating `i` to `-i` in GF(9) changes the source coordinate of the structurally included `i` to `-i`. Test that distinction alongside composition by image transport.

## Rust examples and safety arguments

| Plan | Observation and recommendation |
| --- | --- |
| [UOW-02:28](UOW-02-integer-foundation.md#L28) | `From<u64> for Nat<'static>` does not provide `From<u64>` for an arbitrary caller-chosen lifetime. Use `impl From<u64> for Nat<'_>`, as in `src/int/nat.rs:331`. |
| [UOW-04:66](UOW-04-fgf-macros-and-shipped-fields.md#L66) | A proc macro cannot resolve arbitrary imported field types. Ordinary trait methods are not const-callable on the MSRV. Use associated metadata and inherent const helpers selected by the concrete type. |
| [UOW-05:16](UOW-05-maps-and-relative-coordinates.md#L16) | Treat `S::CHARACTERISTIC == T::CHARACTERISTIC` as pseudocode. Use a const numeric comparison rather than a non-const `PartialEq` call, and evaluate it before degree checks. |
| [UOW-09:24](UOW-09-field-slice-and-expressions.md#L24) | `PhantomData<fn() -> F>` is [covariant, not invariant](https://doc.rust-lang.org/nomicon/phantom-data.html#table-of-phantomdata-patterns). The transparent layout is appropriate. Prove metadata, alignment, lifetime, byte validity and exclusive mutable reborrow without assuming invariance. |
| [UOW-09:28](UOW-09-field-slice-and-expressions.md#L28) | `ops::is_equal` panics on unequal lengths. Slice equality should return false first, as in `src/ops/slice.rs:319–326`. Preserve this distinction in tests. |
| [UOW-09:56–69](UOW-09-field-slice-and-expressions.md#L56) | `#[must_use]` warns on discarded expressions; it does not forbid binding one for later use. Test a discarded expression under `deny(unused_must_use)`. Use `*dst -= &coeff * src` in the negative test so the intended missing operator is what fails. |
| [UOW-09:74](UOW-09-field-slice-and-expressions.md#L74) | A blanket foreign `Mul` impl for `&P` has an uncovered parameter before the local right-hand type. Implement the supported concrete coefficient types. |

## Verification and release planning

### 9. Separate compile-time rejection from executable tests

[UOW-11, lines 23–26 and 47–52](UOW-11-verification-miri-alloc-and-oracle.md#L23) groups fundamentally different checks together.

- **Compile-fail:** invalid declarations and spans, const assertion failures, mismatched shipped bases, removed APIs, prohibited operators and trait bounds.
- **Miri:** forged specs that pass structural checks but contain hostile mathematical data. A spec rejected at compile time never reaches Miri. Miri checks executed paths; it does not prove the universal safety claim.
- **Runtime:** E3 panics before mutation and E4 `Result`/`Option` outcomes. Check untouched output with sentinels, including errors late in an offset table.

### 10. Distinguish stack limits, object sizes and measured peaks

[UOW-11, lines 31–34 and 59](UOW-11-verification-miri-alloc-and-oracle.md#L31) asks for measured high-water marks. A successful small-stack thread is a useful budget check; `size_of` measures one object's footprint. Neither reports the observed peak of the call chain. `tests/v5_alloc_and_stack.rs:816–883` illustrates both checks. Retain them, but separately record peak usage or report only the tested bound, with target, profile and workload.

### 11. Define a valid performance comparison

[UOW-07:18](UOW-07-x86-64-kernels-and-butterflies.md#L18) asks for no regression against 4.x. Matching ISA tiers and passing correctness tests do not establish that claim. The paired runner overlays one benchmark and manifest on both arms. A v5 manifest requires crates missing from 4.x, and the public APIs differ. Directory snapshot staging also omits workspace members needed by metadata resolution (`benches/bench_pair.py:1745–1788,1954–1970,4843–4855`).

For a cross-major claim, design a matched harness with explicit adapters, equivalent inputs, independently checked results and comparable preparation costs. Otherwise establish a compatible v5 baseline before optimization and limit claims to that comparison. Preserve each arm's library sources when staging workspace metadata.

### 12. Make the dependency graph reflect acceptance dependencies

- **UOW-07 → UOW-08 acceptance:** `CoeffVecRef::slice` integration uses `butterfly_dit_assign_rows_with`. Implementation can proceed in parallel; that acceptance check needs both.
- **Native ARM work → UOW-11 → UOW-12:** require direct differentials, serving-arm evidence and applicable unsafe checks for the actual NEON and SVE2 kernels before release. Keep QEMU VL 128/256/512 for correctness. Record the live VL in each test process, not in the cached dispatch proof. Record native CPU capabilities, core placement and serving tier separately; do not infer SVE2-AES from SVE2 or from a board name.
- **Stable vs nightly:** `crate.just:322–324` cross-checks AArch64 with `--all-features`. A nightly-only SVE2 feature conflicts with that stable invocation. Use explicit stable features and a separate nightly job. Select the `fgf` package by name in the metadata audit at `crate.just:1061–1066` and account for experimental features explicitly.
- **Workspace:** root-package Cargo commands do not automatically test all members. Cover the core and macro crates explicitly. Keep the three `benches/compare/` packages independent through workspace exclusions or standalone workspace roots. See [Cargo workspace selection](https://doc.rust-lang.org/cargo/reference/workspaces.html#the-default-members-field).
- **Examples:** `peel_probe` requires `std` and is a diagnostic. Do not put it in the alloc-only example list. Keep `backend_report` in an explicit backend check.
- **Publication only:** reconcile the shared dependency allowlist with the workspace, arrange a registry-compatible `zlimb` dependency if retained, and verify the three archives together. Separate dry runs do not publish dependencies for later runs; `--no-verify` is not an isolated build. See [Cargo dependency locations](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#multiple-locations).

## Mathematical conclusions

No correction is indicated for the strict 13-base Miller–Rabin endpoint, the Lucas exact-order criterion with completely proven factors, the two-adic root derivation, or the LCM relative-basis formula. The DIT, DIF and additive equations are consistent. In characteristic two ordinary DIT has equal outputs and is not invertible; only the additive forward/inverse pair promises the stated round trip. A maximal two-power root in odd characteristic is a nonsquare because raising it to half the group order gives `-1`.

The declaration block in the design is represented in `tests/v5_macros.rs:26–39`. The principal example corrections concern representation, attainable size limits and Rust method resolution, not the underlying butterfly or field-map algebra.
