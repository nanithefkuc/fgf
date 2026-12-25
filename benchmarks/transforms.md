# Dot Products, Butterflies & Horner

Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Throughput in `GiB/s` (higher is better).

![Dot Product 4 KiB](charts/dot-product.svg)

## Vector Dot Products (aligned, unprepared, `1×L`, `GiB/s`)

| Field | 64 B | 4 KiB | 64 KiB |
| --- | ---: | ---: | ---: |
| GF(2^8) AES (0x11B) | - | 88.938 / 68.636 | - |
| GF(2^8) RS (0x11D) | - | 56.506 / 57.614 | - |
| GF(2^16) Rijndael | - | 68.252 / 52.944 | - |
| GF(2^16) Fan-Paar | - | 0.617 / 1.159 | - |
| GF(2^16) packed over RS | - | 0.230 / 0.473 | - |
| GF(2^16) custom over AES | - | 0.255 / 0.514 | - |
| GF(2^32) Rijndael | - | 0.148 / 0.298 | - |
| GF(2^64) Rijndael | - | 0.077 / 0.149 | - |
| GF(101) | - | 0.306 / 0.622 | - |
| GF(251) | - | 0.321 / 0.821 | - |
| GF(10^9 + 7) | - | 5.412 / 4.964 | - |
| GF(2^64 - 59) | - | 1.066 / 3.266 | - |
| Mersenne31 | - | 20.199 / 23.232 | - |
| Goldilocks | - | 9.329 / 8.694 | - |
| QuadMersenne31 | 2.329 / 4.996 | 11.457 / 14.316 | - |
| GF(7^2) components | - | 0.091 / 0.193 | - |
| GF(2) packed bits | 8.019 / 15.969 | 42.226 / 95.692 | 32.150 / 58.935 |

## Multiplicative DIT Butterfly Stages (`16×8` blocks, `2×half×blocks×L`, `GiB/s`)

| Field | Mode | 16 B | 32 B | 64 B | 4 KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Goldilocks | unprepared | 2.475 / 5.102 | 6.742 / 12.74 | 13.92† / 14.25 | 13.36 / 16.02 |
| Goldilocks | prepared | 2.475 / 5.104 | 6.738 / 12.64 | 14.61 / 14.24 | 13.36 / 16.02 |
| QuadMersenne31 | unprepared | 1.160 / 2.258 | 6.524 / 15.50 | 12.56† / 18.54 | 14.79 / 22.05 |
| QuadMersenne31 | prepared | 1.162 / 2.258 | 6.715 / 15.51 | 12.61† / 18.54 | 14.79 / 22.05 |
| GF(10^9 + 7) | unprepared | 0.758 / 1.584 | 7.345 / 13.59 | 14.80 / 14.60 | 16.09 / 15.87 |
| GF(10^9 + 7) | prepared | 1.786 / 3.938 | 7.605 / 14.03 | 15.53 / 14.86 | 16.11 / 15.87 |

### Selected Additional NTT/DIT Fields (prepared, `GiB/s`)

Highlights from the 33-field DIT sweep (`audit/surfaces-4.5.1.json` holds the rest, including `GF(0xfff00001)`):

| Field | Total Stage Size | fgf (GiB/s) |
| --- | ---: | ---: |
| Mersenne31 | 1 KiB | 2.322 / 3.842 |
| GF(65537) | 1 KiB | 14.66 / 15.12 |
| GF(0xfff00001) 128 B | 2 KiB | 15.87 / 15.45 |
| GF(2^32 - 5) | 1 KiB | 14.76 / 15.12 |
| GF(2^64 - 59) | 1 KiB | 1.021 / 1.957 |
| GF(2^8) AES (0x11B) | 1 KiB | 1.161 / 2.451† |
| GF(2^16) Rijndael | 1 KiB | 0.580 / 1.207 |

## Additive Butterflies (`2×L`, `GiB/s`)

| Field | Forward | Forward (prep) | Inverse | Inverse (prep) |
| --- | ---: | ---: | ---: | ---: |
| GF(2^16) custom Cantor | 0.449 / 0.907 | 0.449 / 0.907 | 0.449 / 0.906 | 0.449 / 0.906 |
| GF(2^16) custom normal | 0.450 / 0.896 | 0.450 / 0.895 | 0.450 / 0.893 | 0.450 / 0.893 |
| GF(2^16) custom over AES | 0.450 / 0.906 | 0.450 / 0.907 | 0.449 / 0.906 | 0.450 / 0.905 |
| GF(2^16) packed over RS | 0.449 / 0.906 | 0.449 / 0.906 | 0.449 / 0.905 | 0.449 / 0.906 |
| GF(2^16) Fan-Paar | 16.07 / 26.22 | 16.08 / 26.22 | 16.07 / 26.22 | 16.08 / 26.23 |
| GF(2^16) Rijndael | 32.98 / 53.72 | 32.99 / 53.67 | 33.00 / 53.71 | 32.99 / 53.71 |
| GF(2^32) Fan-Paar | 7.006 / 11.28 | 7.014 / 11.27 | 7.013 / 11.26 | 7.004 / 11.28 |
| GF(2^32) Rijndael | 23.89 / 41.70 | 23.64 / 41.81 | 23.65 / 41.55 | 23.38 / 41.84 |
| GF(2^64) Fan-Paar | 1.962† / 2.834 | 1.912 / 2.839 | 1.913 / 2.842 | 1.865† / 2.834 |
| GF(2^64) Rijndael | 15.68 / 25.88 | 15.71 / 25.95 | 15.68 / 25.86 | 15.72 / 25.89 |
| GF(2^8) AES (0x11B) | 34.97 / 58.96 | 34.96 / 58.87 | 34.94 / 58.84 | 34.96 / 58.82 |
| GF(2^8) Cantor | 1.244 / 2.735 | 1.246 / 2.738 | 1.246 / 2.735 | 1.246 / 2.735 |
| GF(2^8) Fan-Paar | 27.50 / 48.38 | 27.50 / 48.37 | 27.48 / 48.39 | 27.48 / 48.37 |
| GF(2^8) normal | 1.244 / 2.736 | 1.246 / 2.734 | 1.244 / 2.734 | 1.245 / 2.735 |
| GF(2^8) RS (0x11D) | 34.95 / 58.68 | 34.96 / 58.64 | 34.93 / 58.71 | 34.93 / 58.70 |

## Horner Evaluation (`1×L`, `GiB/s`)

| Field | Points | fgf (GiB/s) |
| --- | ---: | ---: |
| GF(2^16) Rijndael | 4 KiB | 0.842 / 1.310 |
| GF(2^8) AES (0x11B) | 4 KiB | 4.153 / 8.162 |

> Full per-run timings, additional buffer sizes, alignments, and unsupported/fallback variants live in `benchmarks/audit/` (see [Finding Any Exact Number](../BENCHMARKS.md#finding-any-exact-number-full-dataset)).
