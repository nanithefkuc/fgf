# `fgf` Unsafe Residue Ledger

Every `unsafe` item surviving the safe Archmage conversion ladder (`RULES.md`
`K1`) is enumerated below. Each item must carry a per-item
`#[allow(unsafe_code)]` (never module- or crate-level) and an adjacent
`SINCE–THUS` proof (see the `unsafe-rust` skill).

CPU capability tokens prove instruction availability; they do not prove
bounds, initialization, alignment, or aliasing. Surviving residue is restricted
to four classes: offset-addressed disjoint rows, uninitialized scratch,
aligned/non-temporal stores, and C ABI / provider callbacks.

| Where | Why unsafe remains |
| --- | --- |
| `kernel/x86.rs`: `store_avx2`, `store_sse2` | Raw-pointer vector stores; callers prove writable windows, and streaming stores require 32-byte or 16-byte alignment plus a fence before cross-thread observation. |
| `kernel/x86/gf16/ssse3.rs`: `mul_add_scatter_ssse3`, `scatter_rows`, `mul_add_matrix_ssse3_with`, `matrix_rows` | Offset-addressed disjoint row windows inside one destination allocation; safe Rust cannot represent simultaneous disjoint sub-slices at runtime offsets. |
| `kernel/x86/gf16/avx2.rs`: `mul_into_impl`, `mul_add_scatter_avx2`, `scatter_rows` | Overwrite lane uses aligned streaming stores (peeled & fenced by caller); scatter updates offset-addressed disjoint rows in one flat buffer. |
| `kernel/x86/gf16/gfni/single.rs`: `mul_into_impl` | Overwrite lane uses raw-pointer streaming stores after alignment peel and before caller fence. |
| `kernel/x86/gf16/gfni/scatter.rs`: `mul_add_scatter_gfni`, `scatter_group` | Offset-addressed disjoint row windows inside one borrowed flat buffer. |
| `kernel/x86/gf16/gfni/matrix.rs`: `mul_matrix_contiguous_gfni`, `mul_matrix_rows_gfni`, `matrix_group` | Grouped contiguous or independent-slice (`&mut [&mut [u8]]`) disjoint row windows staged into the shared raw-pointer group body. |
| `kernel/x86/gf8/ssse3.rs`: `mul_into_ssse3_impl`, `mul_add_scatter_ssse3`, `mul_add_matrix_ssse3_with` | Overwrite loop uses raw vector / streaming stores (peeled & fenced); scatter and matrix batch writes to offset-addressed disjoint row windows. |
| `kernel/x86/gf8/avx2.rs`: `mul_into_impl`, `mul_add_scatter_avx2`, `mul_add_matrix_avx2_with`, `matrix_tiles`, `matrix_vector` | Same as `kernel/x86/gf8/ssse3.rs`, at 32-byte lanes. |
| `kernel/x86/gf8/gfni/single.rs`: `mul_into_gfni_impl` | Overwrite body writes vector tiles through raw pointers; non-temporal branch relies on alignment peel and final fence. |
| `kernel/x86/gf8/gfni/scatter.rs`: `mul_add_scatter_impl`, `scatter_rows4`, `scatter_rows2`, `scatter_span` | Offset-addressed disjoint row windows inside one destination allocation. |
| `kernel/x86/gf8/gfni/matrix.rs`: `matrix_block`, `matrix_at_block`, `matrix_rows_block` | Checked offset-addressed or independent-slice (`&mut [&mut [u8]]`) disjoint row windows advanced to an in-bounds column block. |
| `kernel/x86/gf8/rows.rs`: `rows_body`, `rows_resolved`, `matrix_tail` | Offset-addressed row pointers; `rows_resolved` additionally stages only the written prefix (`0..taken`) of `MaybeUninit` coefficient/source arrays before reinterpreting. |
| `kernel/x86/gf8/avx512/scatter.rs`: `mul_add_scatter_impl`, `scatter_rows4`, `scatter_rows2`, `scatter_span` | 64-byte scatter groups over offset-addressed disjoint rows inside one destination allocation (`V4x` under `simd512`). |
| `kernel/x86/gf8/avx512/matrix.rs`: `matrix_block`, `matrix_rows1`, `rows_tile4`, `rows_lane4`, `rows_tile2`, `rows_lane2`, `rows_tile1`, `rows_lane1`, `rows_resolved`, `rows_body`, `matrix_tail`, `matrix_at_block`, `matrix_rows_block` | 64-byte matrix groups over offset-addressed or independent-slice disjoint rows plus `MaybeUninit` prefix staging in `rows_resolved` (`V4x` under `simd512`). |
| `benches/compare/gf16/src/native.rs`: FFI decls, `Native::new`, `complete_mul`, `leopard_mul`, `complete_region`, `complete_assign`, `leopard_region`, `Drop` | Benchmark-only C ABI wrappers for GF-Complete and Leopard; require uniquely owned context, initialized tables, retained capability token, and checked buffer geometry. |
