# Prime & Extension Fields

Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Throughput is logical work `1×L` (`GiB/s`, higher is better).

![Prime mul_add 4 KiB](charts/prime-mul-add.svg)

## Core Operations (4 KiB, aligned, `GiB/s`)

| Field | `add_assign` | `sub_assign` | `mul_into` | `mul_add` | `mul_assign` | `elem_mul` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mersenne31 | 31.124 / 36.896 | 31.084 / 37.818 | 33.287 / 31.904 | 23.924 / 23.631 | 30.261 / 32.410 | 27.841 / 28.171 |
| Goldilocks | 37.306 / 21.896 | 47.184 / 24.973 | 11.805 / 11.323 | 9.629 / 8.154 | 11.805 / 11.633 | 11.201 / 11.117 |
| QuadMersenne31 | 21.981 / 37.970 | 22.063 / 37.976 | 17.270 / 17.240 | 12.308 / 12.559 | 10.361 / 17.362 | 16.313 / 17.820 |
| GF(101) | 2.931 / 4.988 | 2.850 / 4.817 | 39.063 / 46.031 | 13.163 / 15.726 | 39.141 / 45.835 | 1.919 / 3.429 |
| GF(251) | 0.588 / 1.088 | 12.407 / 22.266 | 2.263 / 3.724 | 0.464 / 0.799 | 2.263 / 3.715 | 6.051 / 10.040 |
| GF(10^9 + 7) | 16.410 / 17.041 | 18.172 / 19.735 | 12.379 / 14.243 | 8.675 / 9.132 | 12.523 / 14.479 | 5.794 / 5.997 |
| GF(2^64 - 59) | 5.222 / 10.767 | 6.708 / 11.644† | 6.315 / 5.627 | 5.344 / 4.674 | 6.349 / 5.645 | 1.580 / 4.622 |
| GF(7^2) components | 0.203 / 0.452 | 0.195 / 0.448 | 0.114 / 0.286 | 0.080 / 0.173 | 0.106 / 0.252 | 0.121 / 0.250 |

## Buffer-Size Scaling (`mul_add`, aligned, unprepared, `GiB/s`)

| Field | 64 B | 4 KiB | 64 KiB |
| --- | ---: | ---: | ---: |
| Mersenne31 | 6.857† / 11.628 | 23.924 / 23.631 | 24.216 / 24.329 |
| Goldilocks | 6.221 / 6.391 | 9.629 / 8.154 | 9.757 / 8.163 |
| QuadMersenne31 | 5.753† / 8.956 | 12.308 / 12.559 | 12.441 / 12.600 |
| GF(101) | 5.462 / 5.506 | 13.163 / 15.726 | 13.123 / 16.241 |
| GF(251) | 0.464 / 0.792 | 0.464 / 0.799 | 0.464 / 0.802 |
| GF(10^9 + 7) | 4.496 / 6.449 | 8.675 / 9.132 | 8.812 / 9.206 |
| GF(2^64 - 59) | 3.539 / 2.570 | 5.344 / 4.674 | 5.412 / 4.609 |
| GF(7^2) components | 0.079 / 0.169 | 0.080 / 0.173 | 0.084 / 0.176 |

## Batch Inversion & Division (4 KiB, aligned, `GiB/s`)

| Field | `inv_into` | `inv_assign` | `div_elementwise_into` | `div_elementwise_assign` |
| --- | ---: | ---: | ---: | ---: |
| Mersenne31 | 0.210 / 0.440 | 0.210 / 0.439 | 0.184 / 0.380 | 0.183 / 0.377 |

> Full per-run timings, additional buffer sizes, alignments, and unsupported/fallback variants live in `benchmarks/audit/` (see [Finding Any Exact Number](../BENCHMARKS.md#finding-any-exact-number-full-dataset)).
