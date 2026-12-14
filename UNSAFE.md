# `fgf` Unsafe Residue Ledger

Every `unsafe` item surviving the safe Archmage conversion ladder is enumerated
below. Each item must carry a per-item `#[allow(unsafe_code)]` (never module-
or crate-level) and an adjacent `SINCE–THUS` safety proof.

CPU capability tokens prove instruction availability; they do not prove
bounds, initialization, alignment, or aliasing. Surviving residue is restricted
to five audited classes: layout-transparent `FieldSlice` slice reborrows
(**T**), offset-addressed / independent-slice disjoint rows, uninitialized
scratch (`MaybeUninit` prefix staging), aligned/non-temporal stores, and C ABI /
architecture-specific SIMD intrinsics. All stable `src/kernel/aarch64/` NEON and
NEON-AES kernels contain zero `unsafe` blocks.

| Where | Why unsafe remains |
| --- | --- |
| `src/ops/slice.rs`: `FieldSlice::from_bytes`, `FieldSlice::from_bytes_mut` | Class **T**: `#[repr(transparent)]` layout-transparent `[u8]`-to-`FieldSlice<F>` shared and mutable slice reborrows after validating `bytes.len().is_multiple_of(F::BYTES)`. Verified under Miri (`v5_miri_firewall`, `v5_field_slice`). |
| `src/kernel/x86_64.rs`: `store_avx2`, `store_sse2` | Raw-pointer vector stores; callers prove writable windows, and streaming stores require 32-byte or 16-byte alignment plus an `_mm_sfence()` before cross-thread observation. |
| `src/kernel/x86_64/gf16/ssse3.rs`: `mul_add_scatter_ssse3`, `scatter_rows`, `mul_add_matrix_ssse3_with`, `mul_into_matrix_ssse3_with`, `mul_add_matrix_at_ssse3_with`, `mul_into_matrix_at_ssse3_with`, `matrix_rows` | Offset-addressed disjoint row windows inside one destination allocation; safe Rust cannot represent simultaneous disjoint sub-slices at runtime offsets. |
| `src/kernel/x86_64/gf16/avx2.rs`: `mul_into_impl`, `mul_add_scatter_avx2`, `scatter_rows`, `matrix_avx2_impl` | Overwrite lane uses aligned streaming stores (peeled & fenced by caller); scatter and scattered matrix batch update offset-addressed disjoint rows in one flat buffer. |
| `src/kernel/x86_64/gf16/gfni/single.rs`: `mul_into_impl` | Overwrite lane uses raw-pointer streaming stores after alignment peel and before caller fence. |
| `src/kernel/x86_64/gf16/gfni/scatter.rs`: `mul_add_scatter_gfni`, `scatter_group` | Offset-addressed disjoint row windows inside one borrowed flat buffer. |
| `src/kernel/x86_64/gf16/gfni/matrix.rs`: `mul_add_matrix_gfni_with`, `mul_into_matrix_gfni_with`, `mul_add_matrix_at_gfni_with`, `mul_into_matrix_at_gfni_with`, `mul_matrix_rows_gfni`, `matrix_walk`, `matrix_group` | Grouped contiguous, scattered-offset, or independent-slice (`&mut [&mut [u8]]` for `mul_{add,into}_matrix_rows_gfni_with`) disjoint row windows staged into the shared raw-pointer group body. |
| `src/kernel/x86_64/gf16/avx512.rs`: `mul_add_matrix_avx512_with`, `mul_into_matrix_avx512_with`, `mul_add_matrix_at_avx512_with`, `mul_into_matrix_at_avx512_with`, `mul_add_matrix_rows_avx512_with`, `mul_into_matrix_rows_avx512_with`, `mul_matrix_rows_avx512`, `matrix_walk`, `matrix_group` | 64-byte (`V4x` under `simd512`) contiguous, scattered-offset, or independent-slice (`&mut [&mut [u8]]`) disjoint row groups staged into the shared raw-pointer group body. |
| `src/kernel/x86_64/gf8/ssse3.rs`: `mul_into_ssse3_impl`, `mul_add_scatter_ssse3`, `matrix_ssse3_impl` | Overwrite loop uses raw vector/streaming stores (peeled & fenced); scatter and matrix batch write to offset-addressed or independent-slice disjoint row windows. |
| `src/kernel/x86_64/gf8/avx2.rs`: `mul_into_impl`, `mul_add_scatter_avx2`, `matrix_avx2_impl`, `matrix_tiles`, `matrix_vector` | Same as `src/kernel/x86_64/gf8/ssse3.rs`, at 32-byte lanes. |
| `src/kernel/x86_64/gf8/gfni/single.rs`: `mul_into_gfni_impl` | Overwrite body writes vector tiles through raw pointers; non-temporal branch relies on alignment peel and final fence. |
| `src/kernel/x86_64/gf8/gfni/scatter.rs`: `mul_add_scatter_impl`, `scatter_rows4`, `scatter_rows2`, `scatter_span` | Offset-addressed disjoint row windows inside one destination allocation. |
| `src/kernel/x86_64/gf8/gfni/matrix.rs`: `matrix_block`, `matrix_at_block`, `matrix_rows_block` | Checked offset-addressed or independent-slice (`&mut [&mut [u8]]`) disjoint row windows advanced to an in-bounds column block. |
| `src/kernel/x86_64/gf8/rows.rs`: `rows_body`, `rows_resolved`, `matrix_tail` | Offset-addressed / independent-slice row pointers; `rows_resolved` additionally stages only the written prefix (`0..taken`) of `MaybeUninit` coefficient/source arrays before reinterpreting. |
| `src/kernel/x86_64/gf8/avx512/scatter.rs`: `mul_add_scatter_impl`, `scatter_rows4`, `scatter_rows2`, `scatter_span` | 64-byte scatter groups over offset-addressed disjoint rows inside one destination allocation (`V4x` under `simd512`). |
| `src/kernel/x86_64/gf8/avx512/matrix.rs`: `matrix_block`, `matrix_rows1`, `rows_tile4`, `rows_lane4`, `rows_tile2`, `rows_lane2`, `rows_tile1`, `rows_lane1`, `rows_resolved`, `rows_body`, `matrix_tail`, `matrix_at_block`, `matrix_rows_block` | 64-byte (`V4x` under `simd512`) matrix groups over offset-addressed or independent-slice disjoint rows plus `MaybeUninit` prefix staging in `rows_resolved`. |
| `src/kernel/aarch64/sve2.rs`, `src/kernel/aarch64/sve2/{bytes,binary,gf8,prime,extension}.rs` | Experimental nightly-only (`--features sve2`) `core::arch::aarch64` SVE/SVE2/SVE2-AES scalable-vector intrinsics guarded by runtime `SveToken` / `Sve2Token` / `Sve2AesToken` capability tokens and checked buffer/offset bounds (`SINCE–THUS` proofs). |
| `benches/compare/gf16/src/native.rs`, `benches/compare/gf8/src/main.rs`, `benches/operations.rs` | Benchmark-only C ABI bindings (GF-Complete, Leopard, Intel ISA-L, klauspost Go c-archive) and page-aligned `GlobalAlloc` bench harness (excluded from packaged crate). |
| `tests/common/zero_alloc.rs`, `tests/v5_alloc_and_stack.rs` | Test-only `GlobalAlloc` wrappers used to assert zero steady-state heap allocation (excluded from packaged crate). |
