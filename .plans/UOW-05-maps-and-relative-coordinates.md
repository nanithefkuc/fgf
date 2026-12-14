# UOW-05: Field Maps (`Embedding`, `Isomorphism`, `Compose`) & Normative Relative Coordinates

**Spec coverage:** Requirements 28 (embedding root note), 32, 33
**Depends on:** `UOW-03`, `UOW-04`
**Blocks:** `UOW-11`

## Goal

Re-architect `fgf::maps` to match `SPEC-019` Interface §Maps: `Field`-only bounds with E1 numeric characteristic checks, fallible `canonical() -> Option<Self>`, unified `.then(&rhs)` composition via sealed `Compose`, `!Copy` `&self` API, allocation-free bounded-stack execution across arbitrary-width prime/binary/tower fields (even when `S::Prime` and `T::Prime` are distinct nominal Rust types), canonical triangle coherence, and the normative relative coordinate basis.

## Deliverables

1. **Public surface & error model (`src/maps.rs`, `src/field/embedding.rs`, Req 32, 33):**
   - `Embedding<S: Field, T: Field>` and `Isomorphism<S: Field, T: Field>`:
     - Bound endpoints on `Field` alone — NEVER require `T::Prime = S::Prime` as Rust types.
     - Const-assert equal numeric characteristic (`S::CHARACTERISTIC == T::CHARACTERISTIC` — pseudocode for a `const fn` numeric limb comparison helper rather than a non-const `PartialEq` trait call on MSRV 1.93) **before** the degree divisibility / equality assertion (E1, Req 32).
     - `Clone + Debug + Send + Sync` (explicitly **NOT `Copy`**, given wide-element sizes); all application methods take `&self`.
   - `ImageError`: `#[derive(Clone, Copy, Debug, PartialEq, Eq)] #[non_exhaustive] pub enum ImageError { WrongCount { expected: usize, actual: usize }, InvalidRelation { level: usize } }`.
   - Constructors & introspection:
     - `canonical() -> Option<Self>` (E4, replacing panicking `new()`).
     - `Isomorphism::<F, F>::identity() -> Self`.
     - `from_images(images: &[Elem<T>]) -> Result<Self, ImageError>`.
     - `to_images(&self) -> &[Elem<T>]`.
     - `image_count() -> usize` and `source_generator(level: usize) -> Elem<S>` (replacing `generator_count` / `generator` to avoid collision with `HasGenerator`).
   - Unified composition (`Compose<Rhs>` sealed trait, replacing `Postcompose` and `Isomorphism::then_embedding`):
     - `Embedding<S, T>.then(&Embedding<T, U>) -> Embedding<S, U>`
     - `Embedding<S, T>.then(&Isomorphism<T, U>) -> Embedding<S, U>`
     - `Isomorphism<S, T>.then(&Embedding<T, U>) -> Embedding<S, U>`
     - `Isomorphism<S, T>.then(&Isomorphism<T, U>) -> Isomorphism<S, U>`
   - Document explicitly that embeddings do not preserve generator or root-of-unity orientations in general, except where frozen by shipped-field fixtures (Req 28).
2. **Allocation-free, cross-nominal-prime map engine (Req 32):**
   - Eliminate all assumptions that `S::Prime` and `T::Prime` are the same Rust type (transport prime-subfield coordinates via canonical `Nat`/limb values or `from_nat_mod_char` / `to_residue` rather than assuming `Elem<S::Prime> == Elem<T::Prime>`).
   - Ensure map construction, cloning, evaluation (`embed`/`apply`/`unapply`), `contains`, `restrict`, `frobenius`, `trace`, `norm`, and coordinate conversions are completely allocation-free with bounded stack usage across all admitted widths (no normative internal scratch type exposed; measure max stack depth for wide fields in `UOW-11`).
   - Support arbitrary-width primes (`Uint<L>`) in map descriptors, Horner evaluation, and relation checking (removing 4.x's `u128` descriptor limitations).
3. **Canonical coherence (Req 32):**
   - Preserve all 4.x frozen reference-ladder images and structural inclusions (`Aes8`, `Rs8`, `Rijndael*`, `FanPaar*`, `Mersenne31`/`QuadMersenne31`, `Gf1`, etc.).
   - Support canonical structural isomorphisms between independently declared fields sharing the same algebraic presentation (e.g., user-declared `MyM31` ↔ `Mersenne31`, or two independently declared equal-modulus wide primes, Req 7 & 32).
   - Guarantee:
     - Every covered canonical triangle ($\iota_{S,U} = \iota_{T,U} \circ \iota_{S,T}$, including mixed `Embedding`/`Isomorphism` triangles) commutes.
     - Canonical self-isomorphism equals `Isomorphism::identity()`.
     - Inverse of canonical isomorphism equals the reverse canonical isomorphism.
     - Caller-supplied maps compose by actual image transport (never reselecting a canonical shortcut).
     - Composition is extensionally associative.
4. **Normative relative coordinate basis (Req 32):**
   - For target presentation tower $T_0 = \mathbb{F}_p \subset T_1 \subset \cdots \subset T_k = T$ with presentation generators $\alpha_1, \dots, \alpha_k$ of absolute degrees $n_i$, and source absolute degree $m$, define $r_i = \operatorname{lcm}(m, n_i) / \operatorname{lcm}(m, n_{i-1})$.
   - Ordered relative basis of $T$ over $\iota(S)$: $\{\prod_{i=1}^k \alpha_i^{e_i} \mid 0 \le e_i < r_i\}$ with innermost exponent varying fastest (`basis_element(0) == ONE`; structural direct extensions agree identically with `to_components`/`from_components`).
   - Expose on `Embedding<S, T>`:
     - `relative_degree(&self) -> u32`
     - `basis_element(&self, index: usize) -> Elem<T>` (E3 panic if `index >= relative_degree()`)
     - `to_coordinates_into(&self, dst: &mut [Elem<S>], x: Elem<T>)` (E3 panic before mutation if `dst.len() != relative_degree()`)
     - `from_coordinates(&self, coords: &[Elem<S>]) -> Elem<T>` (E3 panic if `coords.len() != relative_degree()`)
     - Relative `frobenius(&self, x: Elem<T>) -> Elem<T>`, `trace(&self, x: Elem<T>) -> Elem<S>`, `norm(&self, x: Elem<T>) -> Elem<S>`.
   - Verify basis & coordinate outputs are strictly independent of backend/storage/optimization and identical after reconstructing an embedding via `Embedding::from_images(e.to_images())`.

## Acceptance Criteria

- All 4.x frozen map & reference-ladder fixtures pass through `canonical()` and `from_images()`.
- Independently declared equal-modulus primes (`field! { A = prime(p); B = prime(p); }`) construct canonical `Isomorphism<A, B>`, and extensions over `A` embed/isomorph into extensions over `B` without `T::Prime = S::Prime`.
- Normative relative coordinate tests verify:
  - `basis_element(0) == ONE` and exact ordering on multi-level towers where `gcd(m, n_i) > 1` (e.g., degree-4 embedded into degree-16/degree-12 towers).
  - **Non-aligned relative tower fixture (`GF(2^4)` into `1 → 6 → 24`):** Source degree $m = 4$ into a two-step tower of absolute degrees $1 \to 6 \to 24$ (neither `GF(2^4)` nor `GF(2^6)` contains the other; relative radices $r_1 = \operatorname{lcm}(4, 6)/4 = 3$, $r_2 = \operatorname{lcm}(4, 24)/12 = 2$), supplying verified images via `from_images` if canonical coverage is absent and checking all six exact `basis_element(0..6)` values `[1, α, α², β, αβ, α²β]` (not merely round-trips, which can hide matching permutations).
  - **Twisted automorphism inclusion fixture (`σ: i -> -i` in `GF(9)` into `GF(81)`):** Precompose `GF(9)` conjugation $\sigma: i \mapsto -i$ with structural inclusion `GF(9) -> GF(81)` (`sigma.then(&canon_emb)`); verify composition by image transport, fixed target basis (`1, t`), and that source coordinates change by $\sigma^{-1}$ (the structurally included `i` has source coordinate `-i`, whereas direct `to_components` agreement holds only for the untwisted structural inclusion).
  - Structural direct extensions match `ExtensionField::{to_components, from_components}` element-for-element.
  - `to_coordinates_into` / `from_coordinates` mutual round-trip, $\iota(S)$-linearity, E3 panic-before-mutation on wrong slice length, and invariance under `from_images(e.to_images())`.
- Compile-fail tests verify:
  - Characteristic mismatch fails at E1 before degree checks.
  - `Embedding` and `Isomorphism` are `!Copy`.
  - `Postcompose`, `Embedding::new`, `Isomorphism::new`, `Isomorphism::then_embedding` no longer exist.

## Risks & Notes

- **Stack usage for wide-field coordinate decomposition (`to_coordinates_into`):** Storing a full $r \times r$ matrix of 1024-bit `Elem<S>` on the stack could blow stack limits if `r` is large (e.g. $r = 64$ over a wide prime — though 4096-bit field order caps $p^n < 2^{4096}$, so when $p$ is 512-bit, $n \le 8$, keeping $r \le 8$!). Make sure coordinate decomposition uses trace-dual bases or bounded-size stack buffers sized by `MAX_DEGREE` / field order constraints and measure actual stack high-water marks in `UOW-11` (Req 53).
- **Non-canonical automorphism twists:** When composing a caller-supplied non-canonical map `f` with `g`, ensure `f.then(&g)` always transports `f.to_images()` through `g` and NEVER short-circuits by checking whether `(S, U)` has a canonical map.
