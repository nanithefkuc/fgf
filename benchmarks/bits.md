# Packed `GF(2)` Bits

Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Whole-buffer ops count `1×L`; `xor_gather` counts the 3 active sources selected by bitmask `0x15` (`3×L`); range ops count `ceil((hi − lo) / 8)`.

![Packed GF(2) XOR](charts/bits-xor.svg)

## Scaling by Buffer Size (aligned, `GiB/s`)

| Buffer | `xor_assign` | `dot_product` |
| ---: | ---: | ---: |
| 16 B | 4.46 / 6.99 | - |
| 64 B | 9.91 / 14.0† | 8.02 / 16.0 |
| 128 B | 18.8 / 29.4† | - |
| 256 B | 37.5† / 48.7† | 21.9 / 44.2 |
| 512 B | - | 34.0 / 66.4 |
| 4 KiB | 127 / 126 | 42.2 / 95.7 |
| 64 KiB | 41.3 / 63.3 | 32.2 / 58.9 |

## Bitwise, Range, Weight & Gather (aligned, `GiB/s`)

| Operation | 4 KiB | 64 KiB |
| --- | ---: | ---: |
| `xor_assign` | 127 / 126 | 41.3 / 63.3 |
| `and_assign` | 30.9 / 68.5 | - |
| `and_into` | 29.6 / 65.4 | 21.8 / 48.7 |
| `andnot_assign` | 29.9 / 66.7 | - |
| `xor_range` | 57.0 / 55.6 | 40.4 / 44.4 |
| `xor_range` (prep) | 69.1 / 60.4 | - |
| `clear_range` | 77.5 / 133 | - |
| `set_range` | 77.5 / 133 | - |
| `weight` | 135 / 13.4 | 127 / 13.6 |
| `xor_gather` (3/8 active) | 116 / 120 | 41.6 / 63.6 |

> Full per-run timings, additional buffer sizes, alignments, and unsupported/fallback variants live in `benchmarks/audit/` (see [Finding Any Exact Number](../BENCHMARKS.md#finding-any-exact-number-full-dataset)).
