# Operation suffixes

Read destination behavior, row shape, preparation, and addressing separately.
For example, `mul_add_matrix_with` accumulates matrix results using prepared
coefficients. Suffixes do not imply every combination exists.

## What happens to the destination?

| Suffix | Meaning | Example |
| --- | --- | --- |
| `_into` | Writes the result without using the destination's previous contents. No pre-zeroing is needed. | `mul_into`: `dst = c * src` |
| `_assign` | Uses the old destination as an operand and replaces it with the result. | `mul_assign`: `dst = c * old_dst` |
| `_add` | Adds the result to the destination's previous contents. | `mul_add`: `dst = old_dst + c * src` |

Start accumulation at zero for a new sum, or at an existing value for an update.
Addition folds this into the verb: `add_assign` adds a source; `add_gather`
adds slice-addressed sources; `add_gather_offsets` adds sources addressed in
one region. Subtraction mirrors addition: `sub_into` writes `a - b` without
reading the destination, `sub_assign` subtracts a source, `sub_assign_rows`
subtracts pairwise rows (identical to addition in characteristic two), and
`sub_gather` and `sub_gather_offsets` subtract gathered sources — a field
subtraction that is never a byte XOR in odd characteristic. The scaled forms
mirror it too: `mul_sub` writes `dst -= c * src`, `mul_sub_with` reuses a
prepared coefficient, and `mul_sub_gather`, `mul_sub_gather_offsets`, and
their `_with` counterparts subtract weighted gathers. In odd characteristic
the negation is real work the subtracting forms do per call — there is no
stored negated preparation to reuse — while characteristic two needs no
negation at all because subtraction is addition.

```rust
use fgf::{Elem, FiniteField, ops};
use fgf::binary::{AES, Polynomial};

type F = FiniteField<2, 8, Polynomial<AES>>;
let source = [1u8, 2, 3];
let coefficient = Elem::<F>::from_raw(2);
let mut overwritten = [0xa5u8; 3];
ops::mul_into::<F>(&mut overwritten, coefficient, &source);
assert_eq!(overwritten, [2, 4, 6]);
let mut accumulated = [1u8; 3];
ops::mul_add::<F>(&mut accumulated, coefficient, &source);
assert_eq!(accumulated, [3, 5, 7]);
let mut scaled = source;
ops::mul_assign::<F>(&mut scaled, coefficient);
assert_eq!(scaled, overwritten);
```

These are field equations, not integer equations. In this binary field, adding one means XOR with one. In a prime field, addition is modular integer addition.

## What does `_with` reuse?

`_with` borrows reusable preparation without changing destination behavior.
`mul_into_with` overwrites; `mul_add_with` accumulates. Preparation does not
skip validation or imply allocation-free construction.

[Prepared coefficients](Prepared-coefficients) covers coefficient, vector,
and matrix ownership. Bit operations use the same convention:
`ops::bits::xor_range_with` borrows an `XorRange` with cached masks. The
bit-packed scatter follows the same naming rules: `bits::xor_scatter_rows`
fans one source over borrowed disjoint rows, and `bits::xor_scatter_at`
addresses windows of one buffer by destination offsets.

## Which rows does the call address?

`_at` means destination rows are addressed by explicit offsets within a mutable region, instead of being consecutive rows. In byte-lane `ops`, offsets are measured in bytes and are `usize` values — destination addressing can reach any buffer size. Destination spans must fit, begin on lane boundaries relative to the region, and be disjoint; overlaps are rejected as contract enforcement, checked before any write, not because overlapping writes would be unsound. Bytes outside those spans are not outputs of the call.

`_offsets` names offset-addressed sources instead. For example, `add_gather_offsets`, `mul_add_gather_offsets`, `mul_into_gather_offsets`, `mul_sub_gather_offsets`, and their prepared `_with` counterparts gather sources from a shared immutable region into one destination. Source offsets are `u32` values, capping where a source window may start at 4 GiB into the region. It does not change destination addressing. [Linear operations and row geometry](Linear-operations-and-row-geometry) includes an `_at` example with untouched frame bytes.

The shape words answer a different question:

| Shape | Source and output relationship |
| --- | --- |
| `scatter` | One source contributes to several outputs. |
| `gather` | Several sources contribute to one output. |
| `matrix` | Several sources contribute to several outputs; the matrix need not be square. |
| `elementwise` | Each position combines the corresponding elements of two buffers. |

`mul_add_matrix_with` takes destination, row length, prepared matrix, then
sources. `mul_add_matrix_at` instead takes destination offsets and ordinary
coefficient terms; `mul_add_matrix_at_with` takes offsets, prepared matrix,
then sources. `mul_into_matrix_at` and `mul_into_matrix_at_with` are the
overwrite counterparts: the named rows need no zeroing first.
`mul_into_scatter` is the overwrite counterpart of `mul_add_scatter`: each
row is `coeffs[j] * src` with prior contents ignored.

Borrowed-row pools use the `_rows` suffix: destinations arrive as independent
mutable slices — `add_assign_rows`, `sub_assign_rows`,
`mul_add_scatter_rows`, `mul_add_scatter_rows_with`, and
`bits::xor_scatter_rows`. The borrow checker guarantees the rows are
pairwise disjoint, so no runtime overlap check and no staging buffer apply;
every destination still validates against the source geometry before any
write.

## Allocation

`_to_vec` allocates output; `pack` instead fills caller-owned storage.
`pack_to_vec` packs elements into a new byte vector and `unpack_to_vec`
decodes bytes into a new element vector. `unpack` instead fills
caller-owned element storage.
`_with` means reusable prepared state; `_scratch` borrows caller-owned
temporary workspace (`ops::batch_invert_assign_scratch`,
`ops::batch_invert_into_scratch`).

Use [row geometry](Linear-operations-and-row-geometry) to select the call and
the [ops reference](https://docs.rs/fgf/4.0.0/fgf/ops/index.html) for exact sizes,
empty-input behavior, and errors. Names are not a substitute for the contract:
`pack` overwrites its destination without an `_into` suffix.
