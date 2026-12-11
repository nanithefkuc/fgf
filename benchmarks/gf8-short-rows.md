# GF(2^8) short-row AXPY

## Provenance

| Microarchitecture | CPU | Native tier | OS | Rust | Base revision |
| --- | --- | --- | --- | --- | --- |
| Willow Cove | Intel Core i5-1135G7 | v4x | Linux 7.2.7-arch1-1 | rustc 1.100.1 (20ddd0171 2026-11-25) | `fa167e3f357be604b940384fe68de351ecd5dcb4` |

Candidate: the short-row dispatch fix in this change. Source hashes, binary hashes,
harness hashes, oracle outputs, placements, controls, and all process samples are
retained in the [audit record](gf8-short-rows.json).

## Public API measurements

Operation: `ops::mul_add` or `ops::mul_add_with`, except the final unchanged
`ops::bits::xor_assign` control. Native-tier arms both resolve v4x; the GFNI
reference runs the candidate binary with `SIMD_BACKEND=v3_gfni_crypto`.
Lower latency is better. Negative change means lower latency. Change is the
median paired-run ratio, not a ratio of the displayed session medians.

![Short-row latency comparison](charts/gf8-short-rows.svg)

| Field | Row bytes | Preparation | Offset mod 64 | Before (ns/op) | After (ns/op) | GFNI reference (ns/op) | Paired change (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| gf8-aes | 128 | unprepared | 0 | 8.880 | 8.397 | 8.705 | -5.3 |
| gf8-aes | 128 | prepared | 0 | 8.528 | 8.043 | 8.361 | -5.7 |
| gf8-aes | 128 | unprepared | 1 | 24.056 | 8.595 | 8.736 | -64.3 |
| gf8-aes | 128 | prepared | 1 | 23.567 | 8.044 | 8.363 | -65.9 |
| gf8-aes | 128 | unprepared | 16 | 10.906 | 8.396 | 8.708 | -22.9 |
| gf8-aes | 128 | prepared | 16 | 10.318 | 8.047 | 8.363 | -22.0 |
| gf8-aes | 128 | unprepared | 32 | 10.311 | 8.395 | 8.706 | -18.6 |
| gf8-aes | 128 | prepared | 32 | 9.663 | 8.048 | 8.362 | -16.7 |
| gf8-aes | 128 | unprepared | 48 | 11.008 | 8.397 | 8.705 | -23.7 |
| gf8-aes | 128 | prepared | 48 | 10.708 | 8.077 | 8.367 | -24.6 |
| gf8-aes | 128 | unprepared | 63 | 25.022 | 8.400 | 8.711 | -66.4 |
| gf8-aes | 128 | prepared | 63 | 24.433 | 8.045 | 8.363 | -67.0 |
| gf8-aes | 256 | unprepared | 0 | 10.145 | 10.121 | 10.408 | -0.2 |
| gf8-aes | 256 | prepared | 0 | 9.546 | 9.791 | 10.053 | +2.5 |
| gf8-aes | 256 | unprepared | 1 | 24.807 | 10.272 | 10.553 | -58.6 |
| gf8-aes | 256 | prepared | 1 | 25.057 | 9.991 | 10.251 | -60.1 |
| gf8-aes | 256 | unprepared | 16 | 11.973 | 10.125 | 10.416 | -15.4 |
| gf8-aes | 256 | prepared | 16 | 11.901 | 9.793 | 10.068 | -17.7 |
| gf8-aes | 256 | unprepared | 32 | 11.696 | 10.193 | 10.502 | -12.9 |
| gf8-aes | 256 | prepared | 32 | 11.396 | 9.813 | 10.053 | -13.9 |
| gf8-aes | 256 | unprepared | 48 | 12.126 | 10.133 | 10.424 | -16.7 |
| gf8-aes | 256 | prepared | 48 | 12.170 | 9.793 | 10.064 | -19.5 |
| gf8-aes | 256 | unprepared | 63 | 25.547 | 10.400 | 10.600 | -59.3 |
| gf8-aes | 256 | prepared | 63 | 25.194 | 9.883 | 10.133 | -60.8 |
| gf8-aes | 512 | unprepared | 0 | 12.087 | 13.735 | 14.044 | +13.6 |
| gf8-aes | 512 | prepared | 0 | 11.477 | 13.470 | 13.727 | +17.3 |
| gf8-aes | 512 | unprepared | 1 | 26.918 | 14.503 | 14.571 | -46.1 |
| gf8-aes | 512 | prepared | 1 | 26.915 | 13.823 | 14.282 | -48.4 |
| gf8-aes | 512 | unprepared | 16 | 13.956 | 14.129 | 14.227 | +1.2 |
| gf8-aes | 512 | prepared | 16 | 14.550 | 13.756 | 14.126 | -5.6 |
| gf8-aes | 512 | unprepared | 32 | 13.452 | 13.979 | 14.236 | +3.9 |
| gf8-aes | 512 | prepared | 32 | 14.133 | 13.467 | 13.743 | -4.7 |
| gf8-aes | 512 | unprepared | 48 | 13.893 | 13.919 | 14.116 | +0.3 |
| gf8-aes | 512 | prepared | 48 | 15.009 | 13.719 | 13.860 | -8.6 |
| gf8-aes | 512 | unprepared | 63 | 27.141 | 14.596 | 14.749 | -46.3 |
| gf8-aes | 512 | prepared | 63 | 28.026 | 13.780 | 14.172 | -50.8 |
| gf8-aes | 1024 | unprepared | 0 | 15.135 | 20.460 | 20.756 | +35.2 |
| gf8-aes | 1024 | prepared | 0 | 14.649 | 20.144 | 20.421 | +37.5 |
| gf8-aes | 1024 | unprepared | 1 | 32.710 | 22.611 | 23.140 | -30.9 |
| gf8-aes | 1024 | prepared | 1 | 32.932 | 22.498 | 22.993 | -31.6 |
| gf8-aes | 1024 | unprepared | 16 | 20.562 | 21.597 | 21.775 | +5.0 |
| gf8-aes | 1024 | prepared | 16 | 21.106 | 21.705 | 21.617 | +2.8 |
| gf8-aes | 1024 | unprepared | 32 | 20.047 | 20.500 | 20.796 | +2.5 |
| gf8-aes | 1024 | prepared | 32 | 20.648 | 20.086 | 20.397 | -2.7 |
| gf8-aes | 1024 | unprepared | 48 | 20.690 | 21.214 | 21.403 | +2.8 |
| gf8-aes | 1024 | prepared | 48 | 21.119 | 21.412 | 21.419 | +1.4 |
| gf8-aes | 1024 | unprepared | 63 | 32.455 | 22.640 | 23.064 | -30.2 |
| gf8-aes | 1024 | prepared | 63 | 32.636 | 23.183 | 23.170 | -29.0 |
| gf8-aes | 2047 | unprepared | 0 | 35.823 | 46.595 | 47.171 | +30.0 |
| gf8-aes | 2047 | prepared | 0 | 35.342 | 46.442 | 46.816 | +31.4 |
| gf8-aes | 2047 | unprepared | 1 | 46.512 | 50.160 | 50.240 | +7.8 |
| gf8-aes | 2047 | prepared | 1 | 46.981 | 50.705 | 50.824 | +8.0 |
| gf8-aes | 2047 | unprepared | 16 | 45.077 | 50.199 | 50.409 | +11.4 |
| gf8-aes | 2047 | prepared | 16 | 45.442 | 51.499 | 51.008 | +13.4 |
| gf8-aes | 2047 | unprepared | 32 | 45.434 | 46.270 | 46.519 | +1.8 |
| gf8-aes | 2047 | prepared | 32 | 45.466 | 45.965 | 46.200 | +1.1 |
| gf8-aes | 2047 | unprepared | 48 | 45.988 | 50.140 | 50.243 | +9.0 |
| gf8-aes | 2047 | prepared | 48 | 44.885 | 49.043 | 49.281 | +9.3 |
| gf8-aes | 2047 | unprepared | 63 | 45.148 | 50.117 | 50.168 | +11.0 |
| gf8-aes | 2047 | prepared | 63 | 46.386 | 53.579 | 52.694 | +15.5 |
| gf8-aes | 2048 | unprepared | 0 | 23.731 | 24.154 | 36.629 | +1.8 |
| gf8-aes | 2048 | prepared | 0 | 22.548 | 23.714 | 36.507 | +5.2 |
| gf8-aes | 2048 | unprepared | 1 | 46.504 | 47.322 | 43.203 | +1.8 |
| gf8-aes | 2048 | prepared | 1 | 46.631 | 47.637 | 42.807 | +2.2 |
| gf8-aes | 2048 | unprepared | 16 | 34.478 | 34.640 | 41.012 | +0.4 |
| gf8-aes | 2048 | prepared | 16 | 35.873 | 35.185 | 41.002 | -1.9 |
| gf8-aes | 2048 | unprepared | 32 | 34.148 | 34.636 | 36.281 | +2.2 |
| gf8-aes | 2048 | prepared | 32 | 35.325 | 35.221 | 36.203 | +0.1 |
| gf8-aes | 2048 | unprepared | 48 | 34.515 | 35.289 | 39.921 | +2.0 |
| gf8-aes | 2048 | prepared | 48 | 35.825 | 36.459 | 39.905 | +1.8 |
| gf8-aes | 2048 | unprepared | 63 | 46.390 | 47.069 | 42.863 | +1.4 |
| gf8-aes | 2048 | prepared | 63 | 46.813 | 47.420 | 43.322 | +1.4 |
| gf8-aes | 2049 | unprepared | 0 | 24.220 | 24.737 | 37.287 | +2.2 |
| gf8-aes | 2049 | prepared | 0 | 23.656 | 24.371 | 36.942 | +3.0 |
| gf8-aes | 2049 | unprepared | 1 | 47.183 | 47.889 | 43.455 | +1.5 |
| gf8-aes | 2049 | prepared | 1 | 47.061 | 48.030 | 43.225 | +2.1 |
| gf8-aes | 2049 | unprepared | 16 | 34.826 | 35.486 | 41.529 | +2.1 |
| gf8-aes | 2049 | prepared | 16 | 35.601 | 35.727 | 41.111 | +0.4 |
| gf8-aes | 2049 | unprepared | 32 | 34.576 | 35.540 | 37.034 | +2.9 |
| gf8-aes | 2049 | prepared | 32 | 35.295 | 35.649 | 36.752 | +0.8 |
| gf8-aes | 2049 | unprepared | 48 | 35.467 | 36.294 | 40.681 | +2.3 |
| gf8-aes | 2049 | prepared | 48 | 36.482 | 36.553 | 40.378 | +0.2 |
| gf8-aes | 2049 | unprepared | 63 | 33.658 | 33.950 | 42.991 | +0.8 |
| gf8-aes | 2049 | prepared | 63 | 34.209 | 34.462 | 43.660 | +0.7 |
| gf8-rs | 128 | unprepared | 0 | 8.884 | 8.751 | 9.055 | -1.5 |
| gf8-rs | 128 | prepared | 0 | 8.530 | 8.077 | 8.382 | -5.5 |
| gf8-rs | 128 | unprepared | 1 | 24.069 | 8.755 | 9.045 | -63.6 |
| gf8-rs | 128 | prepared | 1 | 23.619 | 8.072 | 8.384 | -65.8 |
| gf8-rs | 128 | unprepared | 16 | 10.907 | 8.704 | 9.035 | -20.1 |
| gf8-rs | 128 | prepared | 16 | 10.312 | 8.070 | 8.388 | -21.8 |
| gf8-rs | 128 | unprepared | 32 | 10.167 | 8.705 | 9.079 | -14.4 |
| gf8-rs | 128 | prepared | 32 | 9.674 | 8.076 | 8.381 | -16.6 |
| gf8-rs | 128 | unprepared | 48 | 11.035 | 8.729 | 9.069 | -20.9 |
| gf8-rs | 128 | prepared | 48 | 10.669 | 8.070 | 8.383 | -24.5 |
| gf8-rs | 128 | unprepared | 63 | 25.012 | 8.710 | 9.055 | -65.1 |
| gf8-rs | 128 | prepared | 63 | 24.445 | 8.074 | 8.383 | -66.9 |
| gf8-rs | 256 | unprepared | 0 | 10.152 | 10.186 | 10.423 | +0.4 |
| gf8-rs | 256 | prepared | 0 | 9.549 | 9.768 | 10.043 | +2.3 |
| gf8-rs | 256 | unprepared | 1 | 24.869 | 10.527 | 10.652 | -57.7 |
| gf8-rs | 256 | prepared | 1 | 24.631 | 9.809 | 10.069 | -60.1 |
| gf8-rs | 256 | unprepared | 16 | 11.900 | 10.263 | 10.494 | -13.8 |
| gf8-rs | 256 | prepared | 16 | 11.865 | 9.799 | 10.049 | -17.4 |
| gf8-rs | 256 | unprepared | 32 | 11.680 | 10.222 | 10.467 | -12.8 |
| gf8-rs | 256 | prepared | 32 | 11.365 | 9.768 | 10.037 | -14.1 |
| gf8-rs | 256 | unprepared | 48 | 12.093 | 10.201 | 10.424 | -15.9 |
| gf8-rs | 256 | prepared | 48 | 12.083 | 9.755 | 10.045 | -19.4 |
| gf8-rs | 256 | unprepared | 63 | 25.525 | 10.280 | 10.544 | -59.7 |
| gf8-rs | 256 | prepared | 63 | 25.807 | 9.801 | 10.080 | -62.0 |
| gf8-rs | 512 | unprepared | 0 | 12.047 | 13.718 | 14.044 | +14.0 |
| gf8-rs | 512 | prepared | 0 | 11.473 | 13.376 | 13.704 | +16.6 |
| gf8-rs | 512 | unprepared | 1 | 27.255 | 14.069 | 14.248 | -48.4 |
| gf8-rs | 512 | prepared | 1 | 26.572 | 13.646 | 13.752 | -48.6 |
| gf8-rs | 512 | unprepared | 16 | 13.853 | 14.095 | 14.453 | +1.6 |
| gf8-rs | 512 | prepared | 16 | 14.446 | 13.511 | 13.757 | -6.5 |
| gf8-rs | 512 | unprepared | 32 | 13.497 | 13.719 | 14.046 | +1.6 |
| gf8-rs | 512 | prepared | 32 | 14.165 | 13.377 | 13.705 | -5.6 |
| gf8-rs | 512 | unprepared | 48 | 13.840 | 14.092 | 14.408 | +1.7 |
| gf8-rs | 512 | prepared | 48 | 14.957 | 13.503 | 13.779 | -9.9 |
| gf8-rs | 512 | unprepared | 63 | 27.139 | 13.942 | 14.212 | -48.7 |
| gf8-rs | 512 | prepared | 63 | 27.528 | 13.468 | 13.839 | -51.1 |
| gf8-rs | 1024 | unprepared | 0 | 15.133 | 20.401 | 20.725 | +34.9 |
| gf8-rs | 1024 | prepared | 0 | 14.642 | 20.059 | 20.388 | +37.0 |
| gf8-rs | 1024 | unprepared | 1 | 32.938 | 22.578 | 22.884 | -31.4 |
| gf8-rs | 1024 | prepared | 1 | 32.906 | 22.391 | 22.911 | -32.0 |
| gf8-rs | 1024 | unprepared | 16 | 20.477 | 22.140 | 22.170 | +8.1 |
| gf8-rs | 1024 | prepared | 16 | 21.203 | 21.503 | 21.571 | +1.5 |
| gf8-rs | 1024 | unprepared | 32 | 20.084 | 20.399 | 20.729 | +1.6 |
| gf8-rs | 1024 | prepared | 32 | 20.667 | 20.059 | 20.389 | -2.9 |
| gf8-rs | 1024 | unprepared | 48 | 20.326 | 21.542 | 21.664 | +5.8 |
| gf8-rs | 1024 | prepared | 48 | 21.075 | 21.237 | 21.218 | +0.7 |
| gf8-rs | 1024 | unprepared | 63 | 31.919 | 22.266 | 22.281 | -30.1 |
| gf8-rs | 1024 | prepared | 63 | 31.633 | 21.755 | 21.857 | -31.2 |
| gf8-rs | 2047 | unprepared | 0 | 35.632 | 46.678 | 46.884 | +31.0 |
| gf8-rs | 2047 | prepared | 0 | 35.212 | 46.241 | 46.582 | +31.3 |
| gf8-rs | 2047 | unprepared | 1 | 46.420 | 50.669 | 50.298 | +9.1 |
| gf8-rs | 2047 | prepared | 1 | 47.116 | 50.367 | 51.626 | +7.0 |
| gf8-rs | 2047 | unprepared | 16 | 44.949 | 49.372 | 49.480 | +9.8 |
| gf8-rs | 2047 | prepared | 16 | 44.746 | 49.605 | 49.059 | +10.8 |
| gf8-rs | 2047 | unprepared | 32 | 45.149 | 46.362 | 46.550 | +2.7 |
| gf8-rs | 2047 | prepared | 32 | 44.936 | 45.829 | 46.054 | +2.0 |
| gf8-rs | 2047 | unprepared | 48 | 45.704 | 48.548 | 48.733 | +6.2 |
| gf8-rs | 2047 | prepared | 48 | 45.977 | 48.927 | 49.201 | +6.4 |
| gf8-rs | 2047 | unprepared | 63 | 45.112 | 49.836 | 49.948 | +10.4 |
| gf8-rs | 2047 | prepared | 63 | 45.044 | 49.465 | 49.669 | +9.8 |
| gf8-rs | 2048 | unprepared | 0 | 23.760 | 24.137 | 35.854 | +1.6 |
| gf8-rs | 2048 | prepared | 0 | 22.717 | 23.774 | 35.511 | +4.7 |
| gf8-rs | 2048 | unprepared | 1 | 46.425 | 47.210 | 43.348 | +1.7 |
| gf8-rs | 2048 | prepared | 1 | 47.886 | 48.946 | 43.188 | +2.3 |
| gf8-rs | 2048 | unprepared | 16 | 34.415 | 34.953 | 39.905 | +1.5 |
| gf8-rs | 2048 | prepared | 16 | 35.949 | 35.727 | 39.963 | -0.6 |
| gf8-rs | 2048 | unprepared | 32 | 34.164 | 34.842 | 36.122 | +2.0 |
| gf8-rs | 2048 | prepared | 32 | 34.985 | 35.379 | 35.936 | +1.2 |
| gf8-rs | 2048 | unprepared | 48 | 34.619 | 35.500 | 38.616 | +2.5 |
| gf8-rs | 2048 | prepared | 48 | 35.864 | 36.113 | 38.399 | +0.7 |
| gf8-rs | 2048 | unprepared | 63 | 46.800 | 47.817 | 43.588 | +2.2 |
| gf8-rs | 2048 | prepared | 63 | 45.990 | 46.991 | 44.267 | +2.2 |
| gf8-rs | 2049 | unprepared | 0 | 24.269 | 24.881 | 37.138 | +2.5 |
| gf8-rs | 2049 | prepared | 0 | 23.664 | 24.521 | 36.768 | +3.6 |
| gf8-rs | 2049 | unprepared | 1 | 47.010 | 47.608 | 43.717 | +1.3 |
| gf8-rs | 2049 | prepared | 1 | 47.059 | 48.195 | 43.795 | +2.5 |
| gf8-rs | 2049 | unprepared | 16 | 35.787 | 36.110 | 40.371 | +0.8 |
| gf8-rs | 2049 | prepared | 16 | 35.534 | 35.481 | 40.094 | -0.1 |
| gf8-rs | 2049 | unprepared | 32 | 34.698 | 35.743 | 36.772 | +2.8 |
| gf8-rs | 2049 | prepared | 32 | 35.970 | 36.769 | 36.473 | +1.6 |
| gf8-rs | 2049 | unprepared | 48 | 35.578 | 36.258 | 39.085 | +1.5 |
| gf8-rs | 2049 | prepared | 48 | 36.071 | 36.445 | 39.143 | +1.1 |
| gf8-rs | 2049 | unprepared | 63 | 33.525 | 33.978 | 43.736 | +1.4 |
| gf8-rs | 2049 | prepared | 63 | 34.191 | 34.722 | 44.460 | +1.2 |
| gf8-aes | 4096 | unprepared | 0 | 40.844 | 41.222 | 71.355 | +0.9 |
| gf8-aes | 4096 | prepared | 0 | 40.543 | 40.968 | 70.663 | +1.0 |
| gf8-aes | 65536 | unprepared | 0 | 1483.214 | 1483.026 | 1636.875 | -0.0 |
| gf8-aes | 65536 | prepared | 0 | 1482.387 | 1482.915 | 1636.846 | +0.0 |
| gf8-rs | 4096 | unprepared | 0 | 40.885 | 41.395 | 69.446 | +1.2 |
| gf8-rs | 4096 | prepared | 0 | 40.616 | 41.128 | 68.811 | +1.3 |
| gf8-rs | 65536 | unprepared | 0 | 1483.280 | 1483.257 | 1613.187 | -0.0 |
| gf8-rs | 65536 | prepared | 0 | 1482.670 | 1482.583 | 1613.993 | -0.0 |
| gf2-bits | 4096 | unprepared | 0 | 38.699 | 38.700 | 60.874 | +0.0 |

## Measurement details and limits

- Same-session, alternating before/after process order; native execution under an exclusive benchmark CPU lock on one pinned core; ASLR disabled with `setarch -R`.
- 3 paired runs, each with 4 destination/source page-placement strata; one round per cell and process. Session values are medians of per-run placement medians; observed spreads remain in the audit record.
- Existing operations-harness sampler: warmed inputs, adaptive inner batches, and sample medians. Allocation and coefficient preparation stay outside timing. Nontrivial coefficients are generated independently for each cell, so different geometries are not a coefficient-controlled crossover experiment.
- Both arms and the GFNI reference match the independent oracle for every selected cell. Each timed process brackets its cells with the unchanged byte-XOR control; the selection also includes an unchanged public bit-XOR cell.
- The conservative cutoff covers misaligned rows but can give up AVX-512 gains on aligned rows below it. Those cases are retained, not excluded.
- Diagnostic evidence only: no calibrated confidence bound, universal non-regression claim, competitor comparison, or downstream interpolation/encoding timing. Other microarchitectures were not measured. Existing competitor measurements are linked from the benchmark index.

## Reproduction

Build the base revision in a separate checkout and this candidate with the same
`Cargo.toml`, `Cargo.lock`, and `benches/` snapshot from this change. Use separate
`CARGO_TARGET_DIR` directories for the two checkouts to avoid stale artifact reuse.
In each:

```sh
RUSTFLAGS='-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=6' \
  cargo bench --features simd512 --bench operations --no-run
```

Write the audit record's `cells` array as a newline-delimited selection file.
With the exclusive benchmark lock held, invoke each operations binary as follows:

```sh
SIMD_BACKEND=v4x taskset -c "$ETALE_CORE" setarch "$(uname -m)" -R \
  ./operations --check --cells cells.txt
SIMD_BACKEND=v4x taskset -c "$ETALE_CORE" setarch "$(uname -m)" -R \
  ./operations --time --rounds 1 --cells cells.txt
```

Repeat the check and timing with the candidate binary and
`SIMD_BACKEND=v3_gfni_crypto` for the reference. Use the record's `placements`
as `FGF_PLACEMENT_DST` / `FGF_PLACEMENT_SRC`, alternate base/candidate order
within each run and stratum, then execute the reference. Keep all `ROUND`,
`CONTROL`, backend, and placement records. The audit record describes the aggregation.

Regenerate or verify this table and chart from the checked-in audit record:

```sh
python3 benches/publish_gf8_short_rows.py
python3 benches/publish_gf8_short_rows.py --verify
```
