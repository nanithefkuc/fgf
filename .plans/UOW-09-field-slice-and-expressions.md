# UOW-09: `FieldSlice<F>` Typed Buffer View & Zero-Allocation Expression Operators

**Spec coverage:** Requirements 37, 38, 39, 40, 46
**Depends on:** `UOW-06`, `UOW-08`
**Blocks:** `UOW-11`

## Goal

Implement the non-owning dynamically sized `fgf::ops::FieldSlice<F: FieldBuffer>` view (with audited unsafe residue class **T**) and its zero-allocation, zero-intermediate lazy expression and operator-overload surface covering the exact operator table in `SPEC-019` Interface §Buffer view and operator table.

## Deliverables

1. **`FieldSlice<F: FieldBuffer>` DST (`src/ops/slice.rs`, exported from `fgf::ops`, Req 37, 40, 46):**
   - Exact layout:
     ```rust
     #[repr(transparent)]
     pub struct FieldSlice<F: FieldBuffer> {
         field: core::marker::PhantomData<fn() -> F>,
         bytes: [u8],
     }
     ```
   - Construction & views:
     - `from_bytes(bytes: &[u8]) -> &Self` and `from_bytes_mut(bytes: &mut [u8]) -> &mut Self` — validate whole-lane geometry (`bytes.len() % F::BYTES == 0`, E3 panic naming operation) and perform the single layout-transparent slice pointer cast.
     - Document this cast as **unsafe residue class T** (layout-transparent slice reborrow) with a formal **SINCE–THUS** soundness proof covering the five explicit safety obligations: (1) `#[repr(transparent)]` guarantees identical layout and size to `[u8]`; (2) alignment `1` holds unconditionally; (3) fat-pointer metadata encodes the exact validated whole-lane byte length (`bytes.len() % F::BYTES == 0`); (4) the underlying `[u8]` slice is initialized and valid for the tied input borrow lifetime; and (5) `from_bytes_mut` preserves exclusive `&mut` aliasing (`PhantomData<fn() -> F>` is a **covariant**, non-owning ZST — *not* invariant — adding no drop or ownership hazard since `F: 'static`). Register class **T** in `AGENTS.md` / `UNSAFE.md` / Miri harness.
     - Methods (all lengths/indices in **elements**, Req 37): `as_bytes`, `as_bytes_mut`, `len`, `is_empty`, `decode_at`, `encode_at`, `split_at`, `split_at_mut`, `chunks_exact`, `chunks_exact_mut`, `copy_from`, `set(&mut self, expr: impl Expr<F>)`.
     - Indexing: `Index<Range<usize>>`, `IndexMut<Range<usize>>` (in elements; validate bounds cleanly; consider whether `RangeFrom`/`RangeTo`/`RangeFull` are desired or strictly `Range<usize>` per Interface — check Interface line 328: "`Index<Range<usize>>`, `IndexMut<Range<usize>>`").
     - Trait contracts:
       - `PartialEq` / `Eq` returns `false` on unequal slice lengths and otherwise compares by **decoded field value** via `ops::is_equal`, NOT raw bytes (Req 37) — preserving the explicit distinction from `ops::is_equal`, which panics (E3) on unequal lengths.
       - **MUST NOT** implement `Deref<Target = [u8]>`, `DerefMut`, or `Hash` (Req 37).
       - **MUST NOT** duplicate butterfly methods (Req 46) and **MUST NOT** ship an owned allocating `FieldVec<F>` (Req 40).
       - `Debug`, `Send`, `Sync` auto-traits verified (since `PhantomData<fn() -> F>` is `Send + Sync` unconditionally).
2. **Zero-allocation lazy expression types & `Expr<F>` trait (`src/ops/expr.rs`, Req 38, 39):**
   - Sealed `Expr<F: FieldBuffer>` trait (all lazy expression structs marked `#[must_use]`, Req 39).
   - Bare `&FieldSlice<F>` MUST NOT implement `Expr<F>` (byte-preserving copy uses `dst.copy_from(src)`, Req 38).
   - Exact operator table (every expression lowers 1:1 to one existing `ops` entry with zero allocation and zero materialized intermediates):
     - In-place on `FieldSlice<F>`:
       - `*dst += src` / `*dst -= src` → `ops::add_assign` / `ops::sub_assign`
       - `*dst += c` / `*dst -= c` (`c: Elem<F>`) → `ops::add_assign_scalar` / `ops::sub_assign_scalar`
       - `*dst *= c` / `*dst *= &coeff` → `ops::mul_assign` / `ops::mul_assign_with`
       - `*dst /= c` → `ops::mul_assign(c.inv())`
       - `*dst *= src` / `*dst /= src` → `ops::mul_elementwise_assign` / `ops::div_elementwise_assign`
       - `*dst += c * src` / `*dst += &coeff * src` → `ops::mul_add` / `ops::mul_add_with`
       - `*dst -= c * src` → `ops::mul_add(-c)`
       - `*dst += comb` / `*dst -= comb` (`Combination<'_, F, N>`, `N <= 8`) → `ops::mul_add_gather` (negating inline coeffs for `-=`)
     - Out-of-place via `dst.set(expr)`:
       - `dst.set(-a)` → `ops::mul_into(-Elem::ONE, a)`
       - `dst.set(a - b)` → `ops::sub_into`
       - `dst.set(a + b)` → `ops::mul_into_gather` (or dedicated single-pass add path)
       - `dst.set(c * src)` / `dst.set(&coeff * src)` → `ops::mul_into` / `ops::mul_into_with`
       - `dst.set(a * b)` / `dst.set(a / b)` → `ops::mul_elementwise_into` / `ops::div_elementwise_into`
       - `dst.set(comb)` (e.g., `dst.set(a + c * b)`, `dst.set(c1 * a - c2 * b + d)`) → `ops::mul_into_gather`
   - **`Combination<'a, F, const N: usize>` (Req 39):**
     - Macro-generated `Add` / `Sub` impls for `N = 2..=8` combining `&FieldSlice<F>`, `Scaled<'a, F>` (`c * src`), and `Combination<'a, F, K>` (without exceeding 8 terms).
     - Attempting `N > 8` fails to compile with a `#[diagnostic::on_unimplemented]` note pointing to `ops::mul_add_gather`.
     - Coefficient-first scaling (`c * src`, `&coeff * src`) only (matching N3); `src * c` rejected.
     - Explicitly disallowed (must remain compile errors): `*dst -= &coeff * src` (using `*dst` so missing `SubAssign<PreparedScaled>` is what fails), `Combination` over `&Coeff<F>`, bare `dst.set(src)`, discarded lazy expressions (`a + b;`, `c * a;`, `a - b;`) under `#![deny(unused_must_use)]` (note `#[must_use]` warns on discarded expressions without forbidding `let expr = a + b;` before `.set(expr)`), and `FieldSlice<Gf1>`.

## Acceptance Criteria

- Every row of the Interface §Buffer view and operator table has positive functional tests confirming exact agreement with the corresponding `ops::*` entry and 0 heap allocations (counting-allocator verified).
- Value-based `PartialEq`/`Eq` test confirms two `FieldSlice<F>` views holding different non-canonical byte encodings of equal elements compare equal (`==`), and confirms `FieldSlice::eq` returns `false` on unequal lengths while `ops::is_equal` panics (E3).
- Miri tests pass on `FieldSlice` covering: empty slice, unaligned backing buffer (offset +1 byte inside larger buffer), disjoint `split_at_mut` reborrows, mutation through `IndexMut` / `encode_at` / operators, and sub-slice borrowing (Req 37).
- Compile-fail tests confirm rejection of:
  - `FieldSlice<binary::Gf1>` (with `FieldBuffer` note)
  - `Deref<Target = [u8]>` and `Hash` on `FieldSlice`
  - `dst.set(src)` (bare slice does not implement `Expr`)
  - `*dst -= &coeff * src`
  - Discarded lazy expressions (`a + b;`, `c * a;`, `a - b;`) under `#![deny(unused_must_use)]`
  - `Combination` over `&Coeff<F>`
  - `Combination` with 9 terms (producing the `#[diagnostic::on_unimplemented]` note pointing to `ops::mul_add_gather`)
  - `src * c` (wrong operand order).

## Risks & Notes

- **Trait coherence for `c * src` (`Mul<&'a FieldSlice<F>>`):** A blanket foreign `Mul<&'a FieldSlice<F>> for &'b P` has an uncovered type parameter `P` before the local right-hand type and violates coherence. Implement `Mul<&'a FieldSlice<F>>` concretely for the supported coefficient types (`Elem<F>`, `&'b Coeff<F>`, and `CoeffRef<'b, F>` / `&'b CoeffRef<'c, F>` behind `alloc`).
- **Exact public type exports in `fgf::ops`:** Keep helper expression types cleanly named and minimal under `fgf::ops` (e.g. `FieldSlice`, `Expr`, `Combination`, and any minimal named expression structs required by public trait bounds) and verify every exported item adheres to API rules A1 (one path per item) and A9 (sealed traits).
