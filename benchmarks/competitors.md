# Competitors

All numbers come from **same-process comparisons** on identical buffers.
Within each host, the fastest implementation is **bolded** when it leads the runner-up by >5%, neither of the top two is flagged `†`, and the self-control check stays within ±3%.

## GF(2^8) (`0x11D`): vs Intel ISA-L & `klauspost/reedsolomon` (`Source GiB/s`)

![GF8 Competitors](charts/competitors-gf8.svg)

| Operation | Row | Sources | Outputs | fgf | ISA-L | klauspost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dst = c * src` | 64 KiB | 1 | 1 | **40.1** / **62.0** | 17.5† / 43.7 | 33.6 / 54.4 |
| `dst ^= c * src` | 64 KiB | 1 | 1 | 40.9 / 62.1 | 41.2 / 62.5 | 29.1 / 47.3 |
| `dst = sum(c[i] * src[i])` | 4 KiB | 16 | 1 | **88.9** / 97.9 | 82.8 / 99.4 | 28.5† / 48.6 |
| `dst = sum(c[i] * src[i])` | 16 KiB | 16 | 1 | **96.8** / 93.8 | 74.9 / 90.9 | 35.5 / 55.0 |
| `systematic encode` | 4 KiB | 10 | 2 | **76.3** / 74.0 | 65.5 / 70.7 | 53.5 / 72.4 |
| `systematic encode` | 16 KiB | 10 | 2 | **81.8** / 80.7 | 52.9 / 66.1 | 67.2 / 82.0 |
| `systematic encode` | 64 KiB | 10 | 2 | **83.9** / 75.8 | 53.8 / 65.3 | 73.0 / 82.7† |
| `systematic encode` | 4 KiB | 10 | 4 | **39.8** / **45.7** | 35.6 / 42.1 | 31.8 / 43.0 |
| `systematic encode` | 16 KiB | 10 | 4 | **42.8** / 48.8 | 36.4 / 37.9 | 38.6 / 48.0 |
| `systematic encode` | 64 KiB | 10 | 4 | **43.4** / 48.2 | 35.5 / 32.7 | 40.3 / 44.8† |
| `systematic encode` | 4 KiB | 10 | 6 | **26.9** / 31.6 | 24.5 / 29.8 | 22.5 / 30.1 |
| `systematic encode` | 16 KiB | 10 | 6 | **27.1** / 33.2 | 24.9 / 29.1 | 25.7 / 32.7 |
| `systematic encode` | 64 KiB | 10 | 6 | 27.1 / **32.6** | 23.9 / 23.1 | 26.5 / 29.5 |

## GF(2^16): vs GF-Complete, `reed-solomon-erasure`, `reed-solomon-simd` & Leopard-RS 1.x

![GF16 Competitors](charts/competitors-gf16.svg)

### Key Workloads (`fixed` coefficients, `Source GiB/s`)

| Operation | Row | Sources | Outputs | fgf | GF-Complete | reed-solomon-erasure | reed-solomon-simd | Leopard-RS 1.x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mul_add` | 4 KiB | 1 | 1 | 54.6† / **54.3** | 5.28 / 9.95 | 1.05 / 2.38† | - / - | 20.9 / 35.2 |
| `mul_add` | 64 KiB | 1 | 1 | **40.6** / **53.5** | 7.78 / 13.0 | 1.06 / 2.41 | - / - | 20.9 / 36.3 |
| `mul_add` | 1 MiB | 1 | 1 | 16.7† / 25.5 | 7.55 / 13.2 | 1.06 / 2.25† | - / - | 17.7 / 26.4 |
| `mul_into` | 4 KiB | 1 | 1 | **48.0** / **67.7** | 5.58 / 10.6 | 1.17 / 2.65 | - / - | 23.0 / 37.3 |
| `mul_into` | 64 KiB | 1 | 1 | **35.7** / **60.7** | 8.49 / 14.1 | 1.17 / 2.65 | - / - | 24.0 / 41.0 |
| `mul_into` | 1 MiB | 1 | 1 | 18.4† / 25.9 | 8.27 / 14.4 | 1.16 / 2.64 | - / - | 18.4 / **30.6** |
| `mul_assign` | 4 KiB | 1 | 1 | **56.8** / **66.6** | 5.62 / 10.5 | - / - | 23.6 / 38.3 | - / - |
| `mul_assign` | 64 KiB | 1 | 1 | **50.9** / **72.5** | 8.50 / 14.1 | - / - | 23.9 / 41.3 | - / - |
| `mul_assign` | 1 MiB | 1 | 1 | **49.9** / 46.4† | 8.82 / 14.4 | - / - | 24.0 / 40.6 | - / - |
| `mul_add_gather_with` | 4 KiB | 16 | 1 | **40.9** / **71.6** | 5.21 / 9.98 | 1.03 / 2.36† | - / - | 19.8 / 34.0 |
| `mul_add_gather_with` | 64 KiB | 16 | 1 | **43.5** / **78.0** | 7.75 / 12.9 | 1.06 / 2.40 | - / - | 20.7 / 36.0 |
| `mul_into_gather_with` | 4 KiB | 16 | 1 | **59.3** / **56.5** | 5.23 / 9.88 | 1.06 / 2.38† | - / - | 19.9 / 34.3 |
| `mul_into_gather_with` | 64 KiB | 16 | 1 | 37.2† / **53.0** | 7.78 / 13.0 | 1.06 / 2.41 | - / - | 20.8 / 36.8 |
| `mul_add_matrix_with` | 4 KiB | 10 | 2 | **32.01** / **36.66** | 2.606 / 4.953 | 0.529 / 1.185 | - / - | 10.41 / 17.15 |
| `mul_add_matrix_with` | 64 KiB | 10 | 2 | **36.28** / **33.75** | 3.890 / 6.487 | 0.530 / 1.201† | - / - | 10.50 / 18.30 |
| `mul_add_matrix_with` | 4 KiB | 10 | 4 | **17.45** / **21.23** | 1.309 / 2.493 | 0.264 / 0.578† | - / - | 5.291 / 8.570 |
| `mul_add_matrix_with` | 64 KiB | 10 | 4 | **19.84** / **20.85** | 1.946 / 3.236 | 0.265 / 0.600† | - / - | 5.232 / 9.161 |
| `mul_add_matrix_with` | 4 KiB | 10 | 6 | **11.33** / **12.92** | 0.874 / 1.666 | 0.177 / 0.392 | - / - | 3.559 / 5.727 |
| `mul_add_matrix_with` | 64 KiB | 10 | 6 | **12.79** / **13.06** | 1.297 / 2.158 | 0.177 / 0.400 | - / - | 3.491 / 6.011 |

> All 58 `fixed` and `cycling16` geometries (`64 B` to `8 MiB`) are stored in `benchmarks/audit/competitors-4.5.1.json`.

### GF(2^16) Presentations Overview (`Source GiB/s`)

`fgf` accelerates `GF(2^16)` via its SIMD tower presentations (Rijndael and Fan-Paar); generic quadratic extensions and flat degree-16 polynomials use portable fallback kernels (`<0.01 GiB/s`, roughly 0.2–1.3 MiB/s). Medians of 3–5 independent runs per host (Willow Cove 3×, Golden Cove 5×).

| Presentation | `mul_add` (64 KiB) | `mul_into` (64 KiB) | `mul_assign` (64 KiB) | gather 16→1 (4 KiB) | matrix 10→4 (4 KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GF(2^16) Rijndael (SIMD) | 40.541 / 53.447 | 35.887 / 60.851 | 51.056 / 72.323 | 40.943 / 71.431 | 17.538 / 21.401 |
| GF(2^16) Fan-Paar (SIMD) | 10.810 / 16.592 | 11.363 / 17.294 | 11.366 / 17.293 | 10.269 / 16.285 | 2.582 / 4.062 |
| GF(2^16) Cantor base | 0.222 / 0.454 | 0.238 / 0.478 | 0.240 / 0.481 | 0.222 / 0.453 | 0.056 / 0.114 |
| GF(2^16) Normal base | 0.222 / 0.453 | 0.238 / 0.477 | 0.240 / 0.481 | 0.222 / 0.454 | 0.056 / 0.114 |
| GF(2^16) RS quadratic | 0.200 / 0.415 | 0.216 / 0.438 | 0.217 / 0.438 | 0.200 / 0.416 | 0.050 / 0.105 |
| GF(2^16) Flat 0x1002D (fallback) | <0.01† / <0.01 | <0.01 / <0.01 | <0.01 / <0.01 | <0.01 / <0.01 | <0.01 / <0.01 |
| GF(2^16) Flat 0x1100B (fallback) | <0.01 / <0.01 | <0.01 / <0.01 | <0.01 / <0.01 | <0.01 / <0.01 | <0.01 / <0.01 |
| *Ref: Leopard-RS 1.x* | 20.927 / 36.397 | 24.039 / 41.051 | - / - | 19.782 / 34.006 | 5.272 / 8.571 |
| *Ref: reed-solomon-simd* | - / - | - / - | 23.926 / 41.279 | - / - | - / - |
| *Ref: GF-Complete* | 7.835 / 13.064 | 8.552 / 14.122 | 8.560 / 14.115 | 5.800 / 9.980 | 1.459 / 2.493 |

> Setup latencies (`prepare_*`), `scalar_mul`, and basis-conversion timings are retained in `benchmarks/audit/competitors-4.5.1.json`.

## Prime & Extension Fields: vs Plonky3 0.7.0

Built with `-C target-cpu=native`. Packing widths: Mersenne31 = 16, Goldilocks = 8, QuadMersenne31 = 16. Bulk rates report `1×64 KiB` (`GiB/s`).

![Prime Competitors](charts/competitors-prime.svg)

### Bulk (`GiB/s`)

| Field | Operation | Row | fgf | Plonky3 |
| --- | --- | ---: | ---: | ---: |
| Mersenne31 | `dst += c * src` | 64 KiB | 24.0 / 24.1 | 24.9 / **27.4** |
| Mersenne31 | `dst += v` | 64 KiB | 49.2 / 58.3 | 51.5 / **73.3** |
| Mersenne31 | `dst -= v` | 64 KiB | 49.2 / 58.2 | 51.5 / **73.2** |
| Mersenne31 | `dst = a * b` | 64 KiB | 27.8 / 29.3 | **29.9** / **33.2** |
| Mersenne31 | `dst = c * src` | 64 KiB | **35.2** / 33.1 | 32.7 / **35.0** |
| Goldilocks | `dst += c * src` | 64 KiB | 9.85 / 8.14 | **11.3** / **9.80** |
| Goldilocks | `dst += v` | 64 KiB | 48.7 / 39.1 | **51.4** / **71.2** |
| Goldilocks | `dst -= v` | 64 KiB | 51.5 / 38.8 | 51.4 / **71.4** |
| Goldilocks | `dst = a * b` | 64 KiB | 11.9 / 11.2 | **13.4** / **12.7** |
| Goldilocks | `dst = c * src` | 64 KiB | 12.5 / 11.4 | **13.7** / **13.0** |
| QuadMersenne31 | `dst += c * src` | 64 KiB | 13.3 / 12.5 | 13.5 / **15.2** |
| QuadMersenne31 | `dst += v` | 64 KiB | 34.1 / 58.3 | **51.5** / **73.3** |
| QuadMersenne31 | `dst -= v` | 64 KiB | 33.9 / 58.3 | **51.5** / **73.4** |
| QuadMersenne31 | `dst = a * b` | 64 KiB | **17.4** / **18.2** | 12.0 / 12.4 |
| QuadMersenne31 | `dst = c * src` | 64 KiB | **18.8** / 17.5 | 15.3 / 17.3 |

### Scalar Indexed Multiply-Accumulate Loop (`ns/op`)

| Field | Workload | fgf | Plonky3 |
| --- | --- | ---: | ---: |
| Mersenne31 | `scalar a * b` | 4.999 / 1.924 | **2.013** / **0.821** |
| Goldilocks | `scalar a * b` | 3.70 / 1.69 | **2.56** / **1.13** |
| QuadMersenne31 | `scalar a * b` | **4.37** / **2.18** | 6.97 / 3.03 |
