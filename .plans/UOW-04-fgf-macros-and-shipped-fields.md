# UOW-04: `fgf-macros` — `field!`, `elem!`, Size-Cap Calibration & Shipped Fields

**Spec coverage:** Requirements 5, 7–17, 22, 26–28
**Depends on:** `UOW-01`, `UOW-03`
**Blocks:** `UOW-05`, `UOW-06`, `UOW-11`

## Goal

Implement the `fgf-macros` proc-macro crate and `fgf` `macro_rules!` facades (`fgf::field!` and `fgf::elem!`), empirically calibrate and lock the `5.0` launch size caps, and re-declare all 15 shipped fields through `field!` (plus the internal degree-1 `Gf1` form) matching every 4.x frozen fixture.

## Deliverables

1. **`macro_rules!` facades in `fgf` (Req 11, 17, 25, 26):**
   - `fgf::field!` and `fgf::elem!` exported at the crate root, forwarding `$crate` into the `fgf-macros` proc-macros so renamed dependencies (`use my_fgf as ...` or Cargo package rename `fgf_renamed = { package = "fgf", ... }`) compile cleanly.
   - Variable-time disclaimer documented directly on `fgf::field!` (Req 26).
2. **`fgf::field!` grammar, validation & code generation (Req 7, 9–16, 27, 28):**
   - Parse block of one or more declarations with pass-through doc comments, attributes, and visibility (`pub`, `pub(crate)`, private, etc.):
     - `Vis Name = prime(<modulus>, <options...>);`
     - `Vis Name = binary(<poly>, <options...>);`
     - `Vis Name = extension(<Base>, [<relation...>], <options...>);`
     - Internal `fgf`-only form for degree-1 `binary::Gf1` (Req 8).
   - Options: `name = "..."`, `storage = components | packed`, `basis = normal(E) | cantor(SEED)`, `generator = <element>`, `two_adic_root = <element>`, `group_order_factors = [...]`, `probable_prime = true`, and reserved `certificate = ...` (rejected cleanly with span in 5.0).
   - Element literal parser matching Interface §Declaration and literal grammar (with explicit **A2** basis rules per construct):
     - Prime: integer literal in `0..p`, or `-k` for `1 <= k < p` meaning `p - k`.
     - Flat `Polynomial` binary degree `N`: integer literal in `0..2^N` (polynomial-basis coordinate word).
     - `Normal` / `Cantor` binary degree `N` (**Locked Decision A2**):
       - **Basis parameters** (`basis = normal(E)` / `basis = cantor(SEED)`): **polynomial-basis** coordinate words (`0..2^N`).
       - **`fgf::elem!(F, lit)`**, **`generator = lit`**, and **extension `relation` coefficients** over a `Normal`/`Cantor` base: **polynomial-basis** coordinate words (converted to raw `Normal`/`Cantor` basis storage via `from_base`).
       - **`Elem::from_raw` / `Elem::to_raw` / `FieldBuffer` lanes:** stay in the field's **own raw basis** (`Normal`/`Cantor` coordinate words).
       - **Divergent-basis & nested fixtures pinned:** In a degree-8 normal basis `N8`, `elem!(N8, 1) == Elem::<N8>::ONE` whereas `Elem::<N8>::ONE.to_raw() == 0xff` and `Elem::<N8>::from_raw(1) != Elem::<N8>::ONE`; in a nested extension `ExtN8 = extension(N8, [1, 0])`, `elem!(ExtN8, [1, 0x03])` interprets both coordinates in polynomial basis (`[Elem::<N8>::ONE, elem!(N8, 0x03)]`, distinct from `from_raw([1, 0x03])`).
     - Extension degree `D`: bracketed list of `D` base-element literals, constant term first; bare `0` is the sole scalar shorthand (reject bare nonzero scalar over base degree > 1).
   - Span-accurate E0 rejection for every condition in Req 9:
     - `prime(2)` rejected naming `binary::Gf1` (Req 7).
     - Primality failure / missing `probable_prime = true` above 13-base bound without valid Lucas proof (Req 10).
     - Reducible polynomial/relation; flat binary degree outside `2..=64`; invalid normal/Cantor basis or non-power-of-two Cantor degree (explicit message); degree mismatch; inadmissible storage (including packed odd extensions); invalid/non-primitive `generator`; invalid `two_adic_root` or mismatch with `generator`; bad `group_order_factors`; size cap exceeded; base neither in same `field!` block nor shipped (reject foreign base paths in 5.0).
   - Auto-derivation rules (Req 27, 28):
     - `HasGenerator` emitted iff `generator = ...` stated and verified (no generator search).
     - `HasTwoAdicRoot` emitted when `TWO_ADICITY == 1` (auto-derived `-ONE`; reject explicit `!= -ONE`), when `HasGenerator` is emitted with `s >= 1` (derived `GENERATOR^((ORDER-1)/2^s)`; require agreement if both stated), or when `s >= 2` and verified `two_adic_root` is stated. Never emitted when `TWO_ADICITY == 0`.
   - Codegen hygiene (Req 11, 12, 14, 16):
     - Emit each spec type inside a private module carrying `#[allow(unnameable_types)]` so each declaration introduces exactly one visible name (`type Name = ...`) and compiles cleanly under `#![deny(missing_docs)]`.
     - Emit all derived constants (Montgomery params, basis matrices, relation tables, descriptor, fingerprint, generator/root literals) as literals.
     - Emit real Rust type-equality assertion against shipped base when a declaration names a shipped base (Req 12).
     - Accept user declarations whose algebraic presentation matches a shipped field (other than `Gf1`) as distinct nominal types (Req 7).
     - Completely deterministic; zero file/env/RNG reads (Req 16).
3. **`fgf::elem!(FieldType, <literal>)` macro (Req 17):**
   - Constructs `const Elem<FieldType>` values for any field, including declared extension towers without inherent `const fn` surfaces.
   - Reuses the exact element-literal grammar of `field!`, parsing nested brackets/negatives/hex/decimal and emitting const-validated construction via `$crate::__private` helpers (evaluating cleanly in `const` items without `#[allow(long_running_const_eval)]`).
4. **Launch 5.0 size-cap calibration (Req 13, 15):**
   - Policy constants live in `fgf-macros` (and mirrored in `fgf-core` / docs), never derived from integer widths.
   - Build adversarial benchmark fixtures at candidate power-of-two widths up to the design ceiling (1024-bit prime `L <= 16`, 4096-bit order, abs degree 64, <= 8 descriptor nodes):
     - Measure `opt-level = 0` macro expansion time (`fgf-macros` unoptimized).
     - Verify MSRV `1.93` const-evaluation of declaration validation, `inv`, and `pow` (bounded-width exponents up to cap) compiles with **zero** `#[allow(long_running_const_eval)]`.
   - Set launch `5.0` policy constants to the highest verified power-of-two widths and record the measurements in `.plans/` / commit notes.
5. **Shipped fields re-declaration (Req 8, 22):**
   - Declare all 15 shipped fields inside `fgf` using `field!` (and internal degree-1 form for `Gf1`), each explicitly stating its 4.x `NAME` and generator:
     - `prime`: `Mersenne31`, `Goldilocks`
     - `binary`: `Gf1`, `Aes8`, `Rs8`, `Rijndael16`, `Rijndael32`, `Rijndael64`, `FanPaar2`, `FanPaar4`, `FanPaar8`, `FanPaar16`, `FanPaar32`, `FanPaar64`
     - `extension`: `QuadMersenne31`
   - Preserve 4.x inherent `const fn` surfaces on shipped towers (`QuadMersenne31`, `Rijndael16/32/64`, `FanPaar2/4/8/16/32/64`), exact `NAME`, bytes, generators, basis conventions, `Display`, and forward NTT root orientation, applying **Locked Decision A4**:
     - Keep `const_pow(self, exponent: Nat<'_>)` on leaf fields and shipped towers (removing 4.x `pow(u128)` so `FieldElem::pow` is never shadowed; document source migration `x.pow(k)` → `x.const_pow(Nat::from_u64(k))` in `const` contexts).
     - Remove 4.x shipped binary `sqrt` methods (`Rijndael*`, `FanPaar*`), documenting the characteristic-2 runtime replacement `x.frobenius(F::DEGREE - 1)`.

## Acceptance Criteria

- Every shipped field compiles via `field!` and passes 4.x frozen fixtures for `NAME`, `GENERATOR`, `TWO_ADIC_ROOT`, `from_raw`/`to_raw`, `encode`/`decode`, `Display`, and arithmetic.
- UI / `trybuild` (or existing `compile_fail` harness) tests confirm every E0 rejection condition in Req 9 produces a clean error pointing at the offending token span.
- Renamed-dependency integration test confirms `field!` and `elem!` work when `fgf` is imported under an alias without `fgf` in scope.
- `#![deny(missing_docs)]` consumer test confirms `field!` declarations require docs on the declared alias and trigger no `unnameable_types` or missing-docs warnings on generated internals.
- Declarations at the calibrated launch size caps compile on MSRV 1.93 with zero `#[allow(long_running_const_eval)]`.

## Risks & Notes

- **Unresolved `elem!` field type metadata:** Remember `elem!(FieldType, [[1, 2], 0, 0])` is invoked on a type path `FieldType` — a proc macro cannot resolve arbitrary foreign/imported type aliases, and ordinary trait methods are not const-callable on MSRV 1.93. Therefore `fgf::elem!` lowers the literal syntax tree into a `const` expression selecting associated metadata (`__private::FieldLit::{CHECK_VALID, Marker}`, `__private::ExtLitBase::LitBase`) and inherent `const fn` helpers on `__private::ElemLitBuilder<FieldType, Marker>` (`scalar(&[...], negative)` and `ext(&tree, [...])`) resolved by concrete type, ensuring full compile-time validation of range, negative Prime literals `-k`, Normal/Cantor polynomial-to-basis conversion, extension nesting depth, and component counts for *any* `FieldType` including imported types.
- **Same-block vs shipped base resolution in `field!`:** When `extension(Base, ...)` references `Mersenne31` or `binary::Aes8`, `field!` must recognize shipped names (or canonical aliases), load their exact algebraic presentation in `fgf-macros`, AND emit a real Rust type-equality assertion against `$crate::<mod>::<Shipped>` (Req 12) so shadowing a shipped name in user scope cannot silently mismatch!
