# UOW-08: `ops` Refinements, `ops::bits`, Uncapped Batch Inversion & `CoeffVecRef::slice`

**Spec coverage:** Requirements 34, 35, 36, 38 (canonicalization docs), 41, 42
**Depends on:** `UOW-06` *(acceptance for `CoeffVecRef::slice` + `butterfly_dit_assign_rows_with` also depends on `UOW-07`)*
**Blocks:** `UOW-09`, `UOW-11`

## Goal

Complete the non-butterfly `fgf::ops` and `fgf::ops::bits` refinements for 5.0: remove the 512-byte stack scratch cap on batch inversion/division, add `ops::inv_assign_scratch`, add fallible sub-range slicing to `CoeffVecRef`, update `ops::bits::dot_product` to return `Elem<binary::Gf1>`, and align `ops` canonicalization documentation and invariants with Requirement 38.

## Deliverables

1. **Uncapped batch inversion & division (`src/ops/recip.rs`, Req 36):**
   - Remove the fixed 512-byte `SCRATCH_BYTES` cap from `ops::inv_into`, `ops::inv_assign`, `ops::div_elementwise_into`, and `ops::div_elementwise_assign` so EVERY admitted element width (including word-padded `Components` extensions whose `F::BYTES > 512` within the 4096-bit order cap) executes without panicking. Size stack/chunk scratch by actual element layout (`F::BYTES` / `size_of::<Elem<F>>()`), **never** by the bit length of `Field::ORDER`.
   - Algorithm design (zero heap allocation, bounded stack):
     - Size Montgomery prefix scratch in **elements** (e.g. small fixed element chunk `K` or adaptive chunk count bounded to avoid excessive stack frames for wide `Elem<F>` — measure stack frame in `UOW-11` per Req 53!).
     - For `inv_assign` / `div_elementwise_assign`: read each lane (into local `Elem<F>`) **before** overwriting it in the backward pass, eliminating the `SCRATCH_BYTES` byte-copy buffer completely!
     - Preserve totality (`inv(0) == 0`, `x / 0 == 0`) and canonical output encoding.
   - Add `pub fn inv_assign_scratch<F: Field>(dst: &mut [Elem<F>], scratch: &mut [Elem<F>])` (Req 36):
     - Bounded on `F: Field` (not `FieldBuffer`), working on typed `Elem<F>` slices (including `binary::Gf1`!).
     - Validate `scratch.len() >= dst.len()` **before** any writes (E3 panic naming the operation).
     - Preserve `inv(0) == 0`; empty `dst` is a no-op.
   - **Reconciliation closed (Locked Decision A4):** Remove both 4.x `ops::batch_invert_assign_scratch` and `ops::batch_invert_into_scratch` completely (including from `src/ops.rs`, `src/ops/recip.rs`, and all tests/docs); keep **only** `ops::inv_assign_scratch`.
2. **`CoeffVecRef::slice` (`src/ops/coefficient.rs`, Req 42):**
   - Add `pub fn slice<R>(&self, range: R) -> Option<CoeffVecRef<'a, F>>` (or `Range<usize>` / `RangeBounds<usize>` — check lifetime `'a` so callers get `CoeffVecRef<'a, F>` borrowing the underlying slice, not tied to `&self`!).
   - Returns `None` on out-of-bounds or inverted ranges (E4, never panics), enabling callers (e.g. `butterfly-fft`) to slice stage/run windows from one `CoeffVec<F>` with zero reallocation.
   - Verify `CoeffVecRef` works seamlessly with `butterfly_*_rows_with`, `mul_*_scatter_with`, `mul_*_gather_with`.
3. **`ops::bits` updates (`src/ops/bits.rs`, `src/ops/bits/*.rs`, Req 41):**
   - Keep `ops::bits` as free functions over bit-packed LSB-first `&[u8]` with explicit bit lengths and caller-maintained zero padding.
   - Update `ops::bits::dot_product` to return `Elem<binary::Gf1>` (replacing 4.x `FiniteField<2, 1, Residue>`).
   - Verify all `ops::bits` functions (`bytes_for`, `xor_assign`, `xor_range`, `XorRange`, `xor_range_with`, `xor_gather`, `and_into`, `and_assign`, `andnot_assign`, `clear_range`, `copy_range_into`, `set_range`, `weight`, `is_zero`, `dot_product`, `pack_bytes_into`, `unpack_bytes_into`) preserve exact 4.x contracts and E3 preconditions.
4. **Canonicalization & validation-before-write audit (`src/ops/*.rs`, Req 34, 35, 38):**
   - Update `src/ops.rs` rustdoc to reflect Requirement 38's 5.0 contract:
     - Ordinary `ops` guarantee value-exact results on all decodable inputs and canonical output lanes whenever inputs are canonical.
     - Exact output bytes on non-canonical inputs are explicitly unspecified (permitting `5.x` tuning of shortcuts such as `mul_into(ONE)` without breaking changes).
     - Callers needing guaranteed canonicalization use `ops::canonicalize_assign` / `ops::canonicalize_into` or `butterfly_*`; callers needing byte-preserving copy use `copy_from_slice` / `FieldSlice::copy_from`.
   - Confirm `ops::pack` / `unpack` / `is_zero` / `is_equal` / `canonicalize_*` / `dot_product` work across all 5.0 families including wide primes (`Uint<L>`) and masked binary lanes (`2..=64`, packed extensions, `Gf1`-base `components` extensions).

## Acceptance Criteria

- Batch inversion & elementwise division tests succeed on word-padded `Components` extensions with `F::BYTES > 512` that satisfy the 4096-bit order cap — specifically over `p = 2^64 + 51` (`Uint<2>`, `16` bytes/limb) at degree `54` (`54 * 16 = 864` bytes) and degree `63` (`63 * 16 = 1008` bytes, given a verified irreducible presentation) — with zero heap allocation and zero panics, including mixed zero/nonzero lanes and aliased/non-canonical inputs (verifying scratch sizing follows actual element layout `F::BYTES` rather than `ORDER` bit length).
- `inv_assign_scratch` passes on `binary::Gf1`, prime fields, and wide extensions (`864`/`1008` B); panics without mutating `dst` when `scratch.len() < dst.len()`; compile-fail / surface tests verify `batch_invert_assign_scratch` and `batch_invert_into_scratch` are removed.
- `CoeffVecRef::slice` preserves original lifetime `'a`, handles empty/full/sub-slices, returns `None` on out-of-bounds/inverted ranges, and integrates with `UOW-07`'s `butterfly_dit_assign_rows_with`.
- `ops::bits::dot_product` returns `Elem<binary::Gf1>` and passes existing `tests/bits.rs` suite.
- `test-gather-validation-32` (32-bit overflow-check-disabled gather validation regression) continues to pass.

## Risks & Notes

- **Stack frame size for wide-element `inv_assign` / `div_elementwise_assign`:** If `CHUNK_ELEMS` were fixed at 64 and `Elem<F>` is 512 bytes (4096-bit order), `[Elem<F>; 64]` would take 32 KiB on the stack. Cap the stack array dynamically in const-generic/per-type fashion or choose a smaller chunk size (e.g., `CHUNK_ELEMS = 8` or `16`, or `const fn` chunk selection based on `size_of::<Elem<F>>()` via a tiny fixed-size `MaybeUninit` / `Elem` loop) so stack usage stays well within a safe budget (e.g., `<= 8–16 KiB`) even at maximum element width while keeping narrow fields (`<= 8` bytes) fast! Verify with the stack-usage test in `UOW-11`.
