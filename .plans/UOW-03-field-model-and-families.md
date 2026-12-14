# UOW-03: Nominal Field Model, Core Traits, Families & Scalar Arithmetic

**Spec coverage:** Requirements 5–8, 12, 14, 18–23, 26–31, 34, 35, 50
**Depends on:** `UOW-02`
**Blocks:** `UOW-04`, `UOW-05`, `UOW-06`

## Goal

Replace the 4.x const-generic `FiniteField<P, N, R>` type model with the 5.0 nominal family architecture, sealed core & family traits, private-storage `Elem<F>` with Rust arithmetic operators (including by-reference variants), complete wide-prime and masked-binary scalar arithmetic, and the `#[doc(hidden)]` no-UB spec-trait contract.

## Deliverables

1. **Core traits & `Elem<F>` (Req 5, 6, 18–23, 27–31):**
   - `Field` (sealed): supertraits `Copy + Eq + Ord + Hash + Debug + Default + Send + Sync + 'static`; associated items `type Raw`, `type Int: Integer`, `type Prime: prime::PrimeField`, `const NAME: &'static str`, `const CHARACTERISTIC: Nat<'static>`, `const DEGREE: u32`, `const ORDER: Nat<'static>`, `const GROUP_ORDER: Self::Int`, `const TWO_ADICITY: u32`.
   - `FieldBuffer: Field` (sealed): `#[diagnostic::on_unimplemented(note = "GF(2) buffers are bit-packed: use fgf::ops::bits")]`, `BYTES`, `STORAGE_BITS`, `decode`, `encode`. Implemented for every family/storage **except** `binary::Gf1`.
   - `HasGenerator: Field` (sealed): `Elem::<F>::GENERATOR` and `Elem::<F>::root_of_unity(n: u64) -> Option<Self>` (`None` for `n == 0` or `n ∤ (ORDER - 1)`, `Some(ONE)` for `n == 1`, `GENERATOR^((ORDER - 1) / n)` otherwise).
   - `HasTwoAdicRoot: Field` (sealed): `Elem::<F>::TWO_ADIC_ROOT` and `Elem::<F>::two_adic_root(log_n: u32) -> Option<Self>` (squaring down from `TWO_ADIC_ROOT`).
   - `FieldElem` (sealed): exact supertraits from Interface §Element and capability surface (including `Add`, `Sub`, `Mul`, `Div`, `Neg`, `*Assign`, `Sum`, `Product`; NO by-ref supertraits; NO duplicate `add`/`sub`/`mul`/`div`/`neg` methods). Methods: `ZERO`, `ONE`, `from_raw`, `to_raw`, `square`, `inv`, `pow`, `is_zero`, `is_one`, `from_residue`, `to_residue`, `from_nat_mod_char`, `from_index`, `to_index`, `frobenius`, `trace`, `norm`.
   - `Elem<F>`:
     - Private storage (`F::Storage`), independent of canonical `F::Raw`.
     - Value-based `PartialEq`, `Eq`, `Hash`, and numeric `Ord` agreeing with `to_index()` (MSB / most-significant coordinate first, Req 18).
     - Owned AND by-reference operator impls (`&Elem op &Elem`, `Elem op &Elem`, `&Elem op Elem`, plus `*Assign<&Elem>` as appropriate — Req 19).
     - Remove generic inherent `Elem::<F>::to_raw`; keep `inv(0) == 0`, `x / 0 == 0`, `0^0 == 1` documented on `Div` and `inv` (Req 21).
     - Disallow `^` (pow), `!` (inv), `Elem * u64`, `Elem<Ext> * Elem<Base>`.
2. **Family traits (Req 30, Interface §Family traits):**
   - `prime::PrimeField: Field<Prime = Self>` (sealed; implemented by all `Prime<S, W>` AND `binary::Gf1`).
   - `binary::BinaryField: Field<Prime = crate::binary::Gf1>` (sealed; implemented by `Gf1`, `Polynomial`, `Normal`, `Cantor`, and every `Extension` over a `BinaryField` base).
   - `extension::ExtensionField<const D: usize>: Field` (sealed; `type Base: Field<Prime = Self::Prime>`, `from_components`, `to_components`).
   - Remove `BinaryDegree<N>`, `FiniteField`, `FiniteFieldRepr`, `PrimeCharacteristic`, `PrimeIdentity`, `Residue`, `MersenneFold`, `GoldilocksFold`, `reduce`, `reduce_wide`, `is_prime`, `AES`, `RS`, `BinaryRepr`, `ExtensionSpec`, `Relation`, `Components`, `Packed`, `PackedPadded`, `PackedWord`, `ExtensionStorage`, `ComplexMersenne31`.
3. **Private `#[doc(hidden)]` expansion module & no-UB spec firewall (Req 12, 14 — Locked Decision A3):**
   - Single `#[doc(hidden)] pub mod __private` exporting the spec traits (`PrimeSpec`, `BinaryPolySpec`, `BinaryNormalSpec`, `BinaryCantorSpec`, `ExtensionSpec`, `GeneratorSpec`, `TwoAdicRootSpec`) and const-validation helpers.
   - **Separated provenance invariant (A3, Req 14):**
     - **Physical geometry** (`size_of::<Elem<F>>`, alignment, `FieldBuffer::BYTES`, slice/pointer bounds, and every `unsafe` precondition/proof) MUST derive **exclusively** from `fgf`-owned family/word/storage types (`Prime<S, W>`, `Polynomial<S, W>`, `Normal<S, u8>`, `Cantor<S, u8>`, `Extension<S, D>` and their private storage markers), NEVER from a spec trait constant.
     - **Validated mathematical metadata** (`Field::DEGREE`, `FieldBuffer::STORAGE_BITS`) MAY reflect spec constants (`S::DEGREE` / tower metadata) after compile-time const validation against library-owned word/storage capacity and fingerprints, and MUST NEVER be trusted by any `unsafe` block or memory/pointer bounds calculation.
   - Const-validation guard evaluated on first use: checks `S::DEGREE` against word/family bounds (`2 <= S::DEGREE <= W::BITS` for `Polynomial<S, W>`, `{2, 4, 8}` for `Normal`/`Cantor`), reduction constants match modulus, raw word matches Req 23, `DEGREE == Base::DEGREE * D`, and fingerprint matches (Req 12).
4. **Five nominal field families & scalar arithmetic (Req 7, 22, 26, 34, 35, 50):**
   - `prime::Prime<S, W>` (odd primes only; `W ∈ {u8, u16, u32, u64, Uint<L> (L >= 2)}`):
     - `const fn classify(MODULUS)` inside `fgf` selects Mersenne31 fold, Goldilocks fold, or generic residue/Montgomery fold — NEVER from a spec tag (Req 50).
     - Dedicated `Uint<2>` two-limb (`u128` / wide-word) arithmetic body + fixed-limb Montgomery bodies for `L >= 3` (Req 50).
     - Single non-exponentiation inversion body (binary extended GCD / safegcd) shared between `const fn inv` and runtime `inv`, fitting within MSRV const-eval budget (Req 13, 22).
     - Allocation-free canonical decimal `Display` at every width (Req 26).
     - Full inherent `const fn` surface (`from_raw`, `to_raw`, `to_residue`, `to_index`, `canonical`, `is_zero`, `is_one`, `add`, `sub`, `neg`, `mul`, `square`, `inv`, `div`, `from_bytes`/`to_bytes` for primitive `W`, plus `const_pow`, `const_from_residue`, `const_from_index`, Req 22).
   - `binary::Gf1` (internal degree-1 binary family/type): `PrimeField + BinaryField`, NOT `FieldBuffer`, full inherent `const fn` surface.
   - `binary::Polynomial<S, W>` (degrees `2..=64`; `W ∈ {u8, u16, u32, u64}`): narrowest word, masked decode / zero-padded encode little-endian byte lane (Req 35), hex-padded `Display` (Req 26), full inherent `const fn` surface + `const_*` methods, non-exponentiation `inv`.
   - `binary::Normal<S, u8>` and `binary::Cantor<S, u8>` (degrees `2, 4, 8`): basis arithmetic, masked byte lanes, inherent `const fn` surface.
   - `extension::Extension<S, const D: usize>`:
     - Supports `storage = components` (`Field::Raw = [B::Raw; D]`, constant term first) and `storage = packed` for binary extensions (narrowest masked little-endian unsigned word `1/2/4/8` bytes, Req 35):
       - **Directly over `Base = binary::Gf1` (`storage = components`, Locked Decision A1):** Buffer encoding packs the `D` coordinate bits LSB-first into the **narrowest unsigned word byte width** (`u8`/`u16`/`u32`/`u64` → `1`/`2`/`4`/`8` bytes: `D <= 8 -> 1`, `9..=16 -> 2`, `17..=32 -> 4`, `33..=64 -> 8`), matching `storage = packed` and flat `Polynomial<S, W>`, with `STORAGE_BITS = D` and unused high bits masked/zeroed. *(Reconcile `extension_family.rs` and `fgf-core::descriptor` from `D.div_ceil(8)` to this narrowest-word contract and pin wire fixtures at degrees 17, 24, 33, and 48 including dirty high bits, two adjacent lanes, and a nested component extension.)*
       - **Interior padding semantics (`storage = components` over masked `Base`):** `FieldBuffer::BYTES = D * B::BYTES`, while `FieldBuffer::STORAGE_BITS = D * B::STORAGE_BITS` (NOT `D * B::BYTES * 8`). For example, `extension(GF(32), [1, 1])` over `binary(0x25)` (`B::BYTES = 1`, `B::STORAGE_BITS = 5`) has `BYTES = 2` and `STORAGE_BITS = 10` with 3 interior padding bits in byte 0 and 3 high padding bits in byte 1 (`[0xe0, 0xe0]` decodes to zero).
     - Recursive `[c0, c1, ...]` `Display` for declared towers (and 4.x `Display` for shipped towers, Req 26).
     - `frobenius`, `trace`, `norm`, `from_nat_mod_char` implemented across all families (Req 29).
     - Const `ZERO` and `ONE` on generic declared extensions; shipped towers (`QuadMersenne31`, `Rijndael*`, `FanPaar*`) retain their 4.x inherent `const fn` arithmetic/conversion surface with **A4** resolutions applied: keep `const_pow(self, exponent: Nat<'_>)` (removing 4.x `pow(u128)` to eliminate shadowing of `FieldElem::pow`) and **remove** 4.x shipped binary `sqrt` methods (characteristic-2 runtime replacement: `x.frobenius(F::DEGREE - 1)`).
5. **Variable-time documentation (Req 26):**
   - Document clearly on crate root (`src/lib.rs`) that arithmetic is variable-time and unsuitable for secret data.

## Acceptance Criteria

- Synthetic unit-test specs for every family (small prime, Mersenne31-class, Goldilocks-class, 128-bit `Uint<2>` prime, 256-bit `Uint<4>` prime, degree-2/8/12/32/64 binary polynomials, normal/Cantor degree 2/4/8, `Gf1`-base component extension, packed binary extension, odd-prime tower) pass field axioms, `Ord == to_index`, canonicalization, `frobenius`/`trace`/`norm`, and `Display`.
- Inherent `const fn` methods on leaf fields evaluate in `const` items without `#[allow(long_running_const_eval)]`.
- Concrete-type method calls (`x.pow(3)`, `x.pow(wide_exp)` with borrowed wide exponents, `Elem::<F>::from_index(7)`, `Elem::<F>::from_residue(1)`) resolve unambiguously and match generic `<E: FieldElem>` calls (no shadowing by inherent `const_pow` or other `const_*` methods, Req 22).
- `extension(GF(32), [1, 1])` reports `BYTES = 2`, `STORAGE_BITS = 10`, decodes `[0xe0, 0xe0]` to `ZERO`, and `Gf1` component extensions at degrees `17, 24, 33, 48` use `4, 4, 8, 8` wire bytes with dirty-bit masking and nested-extension fixtures passing.
- `binary::Gf1` fails `FieldBuffer` bound with the exact diagnostic note.
- `Display` on 256-bit+ prime allocates 0 bytes (verified with counting allocator or `#![no_std]` test).

## Risks & Notes

- **Const-eval budget on wide prime `inv` and `pow` (Req 13, 22):** Benchmark `const fn` inversion (binary extended GCD vs divstep/safegcd) and `const_pow` at `L = 2, 4, 8, 16` under MSRV 1.93 early during `UOW-03` so `UOW-04`'s cap calibration has clean headroom.
- **No-UB firewall design:** Keep all `unsafe` (if any) out of `src/field/`; verify that even if a downstream crate implements the `#[doc(hidden)]` spec traits with forged inconsistent `S::DEGREE`, word `W`, zero modulus, or mismatched table bytes, `Prime<S, W>`, `Polynomial<S, W>`, `Normal<S, u8>`, `Cantor<S, u8>`, and `Extension<S, D>` can only panic or return wrong mathematical values — never violate memory bounds or trigger UB (verified under Miri in `UOW-11`).
- **4.x `Rijndael*` / `FanPaar*` / `QuadMersenne31` inherent `const fn` surface (Req 22, Locked Decision A4):** Audit the exact 4.x inherent `const fn` methods on shipped towers (`tests/consumers.rs`, `api/inventory/`) before deleting old modules: keep `const_pow(Nat)` (replacing 4.x `pow(u128)`), remove shipped binary `sqrt` (replacement `x.frobenius(F::DEGREE - 1)`), and preserve `from_raw`/`to_raw`/`from_bytes`/`to_bytes`/`from_components`/`to_components`/`mul_alpha`/`I`/`conjugate`/`norm`/field ops.
