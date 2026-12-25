# Multi-Row Kernels

Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). `add_assign_rows` and `scatter` report `R × L` (`GiB/s`), `gather` reports `K × L` (`GiB/s`), and `matrix` reports `R × K × L` (`MAC GiB/s`).

![Matrix 8x8](charts/matrix-8x8.svg)

## Across All Fields (4 KiB rows, aligned)

| Field | `add_rows` (8, GiB/s) | `scatter` (8, GiB/s) | `gather` (8, GiB/s) | `matrix` MAC (8×8, GiB/s) | `matrix_into` MAC (8×8, GiB/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GF(2^8) AES (0x11B) | 41.421 / 63.255 | 95.019 / 113.02 | 123.67 / 116.85 | 163.26 / 172.69 | 159.14 / 189.36 |
| GF(2^8) RS (0x11D) | 41.388 / 63.288 | 94.353 / 109.14 | 130.63 / 115.73 | 159.95 / 171.48 | 158.87 / 191.19 |
| GF(2^16) Rijndael | 41.386 / 63.312 | 44.037 / 69.176 | 41.400 / 75.692 | 69.376 / 84.022 | 69.974 / 88.642 |
| GF(2^16) Fan-Paar | 41.409 / 63.295 | 10.374 / 16.280 | 10.365 / 16.305 | 10.359 / 16.339 | 10.254 / 16.158 |
| GF(2^16) packed over RS | 41.403 / 63.305 | 0.207 / 0.422 | 0.206 / 0.421 | 0.205 / 0.421 | 0.207 / 0.426 |
| GF(2^16) custom over AES | 41.394 / 63.277 | 0.226 / 0.463 | 0.226 / 0.461 | 0.226 / 0.461 | 0.226 / 0.463 |
| GF(2^32) Rijndael | 41.391 / 63.281 | 19.931 / 33.554 | 19.826 / 33.566 | 20.053 / 33.730 | 19.693 / 33.043 |
| GF(2^64) Rijndael | 41.411 / 63.293 | 10.077 / 16.199 | 10.070 / 16.186 | 10.097 / 16.236 | 9.972 / 16.098 |
| GF(101) | 2.941 / 5.001 | 13.052 / 15.685 | 13.125 / 15.663 | 13.093 / 15.699 | 12.824 / 15.572 |
| GF(251) | 0.583 / 1.132 | 0.460 / 0.789 | 0.459 / 0.787 | 0.461 / 0.800 | 0.462 / 0.800 |
| GF(10^9 + 7) | 16.519 / 16.794 | 8.672 / 9.193 | 8.657 / 9.203 | 8.671 / 9.159 | 8.616 / 9.101 |
| GF(2^64 - 59) | 5.272 / 10.989 | 5.341 / 4.667 | 5.341 / 4.659 | 5.343 / 4.671 | 5.315 / 4.658 |
| Mersenne31 | 31.178 / 37.544 | 23.523 / 23.393 | 8.265 / 16.057 | 12.544 / 21.865 | 12.794 / 22.456 |
| Goldilocks | 37.468 / 21.845 | 9.540 / 8.073 | 3.338 / 6.185 | 4.274 / 7.480 | 4.140 / 7.450 |
| QuadMersenne31 | 22.155 / 37.626 | 12.127 / 12.478 | 12.104 / 12.495 | 12.088 / 12.507 | 11.917 / 12.406 |
| GF(7^2) components | 0.203 / 0.455 | 0.082 / 0.178 | 0.080 / 0.172 | 0.081 / 0.173 | 0.080 / 0.171 |

## Matrix Shape & Size Highlights (`mul_add_matrix`, aligned, `MAC GiB/s`)

| Shape & Row Size | GF(2^8) RS (0x11D) | GF(2^16) Rijndael |
| --- | ---: | ---: |
| 2×4 (4 KiB) | 146 / 170 | 57.4 / 72.5 |
| 8×8 (4 KiB) | 160 / 171 | 69.4 / 84.0 |
| 8×8 (64 KiB) | 155 / 177 | 76.8 / 78.6 |
| 8×32 (4 KiB) | 167 / 162† | 76.8 / 85.1 |

> Full per-run timings, additional buffer sizes, alignments, and unsupported/fallback variants live in `benchmarks/audit/` (see [Finding Any Exact Number](../BENCHMARKS.md#finding-any-exact-number-full-dataset)).
