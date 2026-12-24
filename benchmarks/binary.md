# Binary Fields

Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Throughput is logical work `1×L` (`GiB/s`, higher is better).

![Binary mul_add 4 KiB](charts/binary-mul-add.svg)

## Core Operations (4 KiB, aligned, `GiB/s`)

| Field | `add_assign` | `mul_into` | `mul_add` | `mul_add` (prep) | `mul_assign` | `elem_mul` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GF(2^8) AES (0x11B) | 128.81 / 124.87 | 124.12 / 164.09 | 99.144 / 100.06 | 99.250 / 101.27 | 131.78 / 171.11 | 90.143 / 103.76 |
| GF(2^8) RS (0x11D) | 128.69 / 125.87 | 123.98 / 162.59 | 98.702 / 101.28† | 98.752 / 99.306† | 131.70 / 170.30 | 42.903 / 65.534 |
| GF(2^16) Rijndael | 126.37 / 127.29 | 58.322 / 77.430 | 60.009 / 60.477 | 62.884 / 64.616 | 63.085 / 76.968 | 34.076 / 33.744 |
| GF(2^16) Fan-Paar | 126.52 / 127.34 | 10.708 / 16.816 | 10.204 / 16.089 | 10.388 / 16.427 | 10.834 / 16.699 | 0.562 / 1.074 |
| GF(2^16) packed over RS | 126.56 / 127.34 | 0.215 / 0.444 | 0.207 / 0.421 | 0.207 / 0.421 | 0.216 / 0.442 | 0.213 / 0.419 |
| GF(2^16) custom over AES | 126.51 / 125.21 | 0.240 / 0.484 | 0.227 / 0.462 | 0.392 / 0.771 | 0.240 / 0.485 | 0.234 / 0.464 |
| GF(2^32) Rijndael | 130.99 / 126.23 | 19.874 / 33.552 | 18.122 / 31.025 | 20.295 / 34.161 | 21.399 / 35.137 | 0.149 / 0.299 |
| GF(2^32) Fan-Paar | - | 3.986 / 6.251 | 3.905 / 6.131 | - | 3.991 / 6.255 | - |
| GF(2^64) Rijndael | 126.52 / 127.16 | 8.864 / 14.451 | 8.625 / 14.264 | 10.181 / 16.233 | 8.949 / 14.647 | 0.077 / 0.149 |
| GF(2^64) Fan-Paar | - | 1.021 / 1.447 | 1.005 / 1.446 | - | 1.021 / 1.446 | - |

## Buffer-Size Scaling (`mul_add`, aligned, unprepared, `GiB/s`)

| Field | 64 B | 4 KiB | 64 KiB |
| --- | ---: | ---: | ---: |
| GF(2^8) AES (0x11B) | 8.445 / 15.52 | 99.14 / 100.1 | 41.26 / 62.55 |
| GF(2^8) RS (0x11D) | 7.749 / 14.71 | 98.70 / 101.3† | 41.24 / 62.66 |
| GF(2^16) Rijndael | 4.409 / 6.576 | 60.01 / 60.48 | 41.11 / 54.48 |
| GF(2^16) Fan-Paar | 2.244 / 4.902 | 10.20 / 16.09 | 10.83 / 16.62 |
| GF(2^16) packed over RS | 0.205 / 0.409 | 0.207 / 0.421 | 0.206 / 0.418 |
| GF(2^16) custom over AES | 0.224 / 0.445 | 0.227 / 0.462 | 0.226 / 0.458 |
| GF(2^32) Rijndael | 2.104 / 3.856 | 18.12 / 31.03 | 20.89 / 34.03 |
| GF(2^64) Rijndael | 0.763 / 1.543 | 8.625 / 14.26 | 10.29 / 16.20 |

## `GF(2^8)` Short-Row Latency (`mul_add`, aligned, `ns/op`)

Lower `ns/op` is better.

![GF8 short rows](charts/gf8-short-rows.svg)

| Row | AES (unprep) | AES (prep) | RS (unprep) | RS (prep) |
| ---: | ---: | ---: | ---: | ---: |
| 64 B | 7.06 / 3.84 | 6.71 / 3.41 | 7.69 / 4.05 | 7.12 / 3.63 |
| 128 B | 8.36 / 4.48 | 8.02 / 4.27 | 8.70 / 4.48 | 8.03 / 4.27 |
| 256 B | 10.1 / 5.55 | 9.71 / 5.33 | 10.0 / 5.34 | 9.70 / 5.12 |
| 512 B | 13.7 / 7.89 | 13.4 / 7.46 | 13.7 / 7.25 | 13.4 / 6.83 |
| 1 KiB | 20.4 / 12.2 | 20.1 / 11.8 | 20.4 / 11.4 | 20.1 / 11.3 |
| 2047 B | 45.1 / 27.5 | 44.6 / 27.1 | 44.9 / 25.5 | 44.5 / 25.1 |
| 2 KiB | 22.6 / 20.7 | 23.1 / 20.3 | 22.4 / 20.0 | 22.3 / 20.0 |
| 2049 B | 23.1 / 21.4 | 22.8 / 21.0 | 23.2 / 20.3 | 22.8 / 20.3 |
| 4 KiB | 38.5 / 38.1 | 38.4 / 37.7 | 38.6 / 37.7† | 38.6 / 38.4† |

## Batch Inversion & Division (4 KiB, aligned, `GiB/s`)

| Field | `inv_into` | `inv_assign` | `div_elementwise_into` | `div_elementwise_assign` |
| --- | ---: | ---: | ---: | ---: |
| GF(2^8) AES (0x11B) | 0.062 / 0.103 | 0.061 / 0.107 | 0.056 / 0.094 | 0.055 / 0.093 |

> Full per-run timings, additional buffer sizes, alignments, and unsupported/fallback variants live in `benchmarks/audit/` (see [Finding Any Exact Number](../BENCHMARKS.md#finding-any-exact-number-full-dataset)).
