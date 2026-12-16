# Vector dot product

## Provenance

| Microarchitecture | CPU | Native tier | OS | Rust | Base revision |
| --- | --- | --- | --- | --- | --- |
| Willow Cove | Intel Core i5-1135G7 | v4x | Linux 7.2.7-arch1-1 | rustc 1.100.1 (20ddd0171 2026-11-25) | `1de49d1b2bac9f9e68468ab9ff3b7a6aadb69c87` |
| Golden Cove | Intel Core i7-12700K | v3_gfni_crypto | Linux 7.2.6-1-cachyos | rustc 1.100.1 (20ddd0171 2026-11-25) | `1de49d1b2bac9f9e68468ab9ff3b7a6aadb69c87` |

Candidate: safe x86 SIMD kernels for `ops::dot_product` added for
[#234](https://github.com/nanithefkuc/fgf/issues/234). Source hashes, binary hashes,
harness hashes, oracle outputs, placements, controls, and all process samples are
retained in the [audit record](dot-product.json).

## Public API measurements

Host order: `Willow Cove / Golden Cove` (`v4x / v3_gfni_crypto`). Operations:
`ops::dot_product` for byte-lane fields and `ops::bits::dot_product` for
bit-packed GF(2) buffers (`gf2-bits`), plus unchanged `ops::add_assign` and
`ops::bits::xor_assign` controls. The `Willow Cove v3_gfni_crypto` column runs the
candidate binary with `SIMD_BACKEND=v3_gfni_crypto`. Lower `ns/op` is better; negative
paired change means lower latency. Change is the median paired-run ratio per host,
not a ratio of displayed session medians.

![Vector dot product throughput comparison](charts/dot-product.svg)

| Field | Operation | Shape | Before (ns/op) | After (ns/op) | Willow Cove v3_gfni_crypto (ns/op) | Paired change (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| gf8-aes | dot_product | 4096 B | 6274.379 / 3200.127 | 43.769 / 55.494 | 115.675 | -99.3 / -98.3 |
| gf8-rs | dot_product | 4096 B | 6262.735 / 3228.350 | 69.174 / 66.243 | 130.361 | -98.9 / -97.9 |
| gf16-rijndael | dot_product | 4096 B | 13640.500 / 6463.000 | 59.150 / 72.371 | 134.166 | -99.6 / -98.9 |
| fanpaar16 | dot_product | 4096 B | 6185.383 / 3294.060 | 6184.617 / 3293.464 | 6185.150 | -0.0 / -0.0 |
| gf32-rijndael | dot_product | 4096 B | 25833.000 / 12805.562 | 25841.500 / 12799.375 | 25847.500 | -0.0 / -0.0 |
| gf64-rijndael | dot_product | 4096 B | 49584.333 / 25568.750 | 49585.333 / 25575.500 | 49602.292 | -0.1 / +0.1 |
| residue-101 | dot_product | 4096 B | 12313.844 / 6132.382 | 12401.250 / 6132.054 | 12397.679 | +0.7 / +0.0 |
| residue-251 | dot_product | 4096 B | 11891.111 / 4644.182 | 11892.111 / 4644.671 | 11894.000 | +0.0 / +0.0 |
| residue-1000000007 | dot_product | 4096 B | 3404.875 / 1536.592 | 706.374 / 768.435 | 1426.917 | -79.3 / -50.0 |
| residue-18446744073709551557 | dot_product | 4096 B | 3518.259 / 1198.982 | 3578.810 / 1168.250 | 3578.534 | +1.7 / -2.6 |
| m31 | dot_product | 4096 B | 7039.033 / 2628.349 | 190.800 / 164.315 | 273.110 | -97.3 / -93.7 |
| goldilocks | dot_product | 4096 B | 2325.902 / 1013.146 | 410.958 / 438.823 | 750.645 | -82.3 / -56.7 |
| qm31 | dot_product | 4096 B | 5025.450 / 2398.342 | 333.176 / 266.438 | 445.906 | -93.4 / -88.9 |
| packed-rs16 | dot_product | 4096 B | 16621.583 / 8078.659 | 16611.333 / 8078.750 | 16610.250 | -0.1 / +0.0 |
| components-gf49 | dot_product | 4096 B | 41882.333 / 19800.900 | 41883.167 / 19803.750 | 41883.333 | +0.0 / +0.0 |
| custom-rijndael16 | dot_product | 4096 B | 14941.375 / 7419.792 | 14957.958 / 7419.938 | 14934.750 | +0.1 / +0.0 |
| qm31 | dot_product | 24 B | 30.646 / 14.276 | 29.731 / 13.788 | 29.756 | -3.0 / -3.5 |
| gf2-bits | dot_product | 64 B | 7.467 / 3.733 | 7.471 / 3.733 | 7.506 | -0.0 / -0.0 |
| gf2-bits | dot_product | 256 B | 11.129 / 5.390 | 11.108 / 5.390 | 10.953 | -0.2 / +0.0 |
| gf2-bits | dot_product | 504 B | 17.471 / 7.860 | 17.515 / 7.852 | 18.123 | -1.0 / -0.0 |
| gf2-bits | dot_product | 512 B | 14.669 / 7.184 | 14.529 / 7.184 | 14.570 | -1.0 / +0.0 |
| gf2-bits | dot_product | 768 B | 23.014 / 10.238 | 22.800 / 10.237 | 22.970 | -0.6 / -0.0 |
| gf2-bits | dot_product | 523 B | 18.657 / 9.465 | 18.605 / 9.465 | 18.782 | -0.0 / -0.0 |
| gf2-bits | dot_product | 4096 B | 91.540 / 39.903 | 91.496 / 39.901 | 91.576 | -0.0 / -0.0 |
| gf2-bits | dot_product | 65536 B | 1908.965 / 1035.424 | 1905.346 / 1035.024 | 1907.126 | -0.2 / -0.0 |
| qm31 | dot_product | 16 B | 21.182 / 9.589 | 20.465 / 9.291 | 20.411 | -3.4 / -3.1 |
| qm31 | dot_product | 32 B | 40.853 / 18.780 | 25.814 / 10.008 | 21.874 | -36.7 / -46.7 |
| qm31 | dot_product | 48 B | 60.455 / 28.033 | 44.144 / 19.934 | 42.010 | -26.9 / -28.9 |
| qm31 | dot_product | 64 B | 80.076 / 37.189 | 25.744 / 11.955 | 26.027 | -67.8 / -67.9 |
| gf8-aes | add_assign | 4096 B | 30.605 / 30.113 | 30.957 / 30.562 | 59.339 | +1.1 / +1.5 |
| gf2-bits | xor_assign | 4096 B | 31.722 / 30.176 | 31.925 / 30.226 | 59.119 | +0.3 / +0.2 |

## Measurement details and limits

- Same-session, alternating before/after process order on each host under an exclusive benchmark CPU lock on one pinned core (`ETALE_CORE=3` on Willow Cove, `ETALE_CORE=8` on Golden Cove); ASLR disabled with `setarch -R`.
- 3 paired runs per host, each covering 8 `page-sparse/1` destination/source/stack placement strata; one round per cell and process. Session values are medians of per-run placement medians; observed spreads remain in the audit record.
- Existing operations-harness sampler: warmed inputs, adaptive inner batches, and sample medians. Allocation and fixture setup stay outside timing.
- Both hosts and all measured arms produce identical oracle SHA-256 digests for every cell. Each timed process brackets its cells with the byte-XOR drift control, and every selection includes unchanged `gf8-aes/add_assign` and `gf2-bits/xor_assign` public controls plus `gf2-bits/dot_product`.
- On QuadMersenne31, short slices below `QUAD_VECTOR_MUL_MIN_BYTES` (32 bytes, e.g. `16x1x1` and `24x1x1`) remain on the inline scalar path, preventing short-row regression while vectorizing slices from 32 bytes upward.
- Diagnostic paired evidence only: no calibrated confidence bound, universal non-regression claim, or downstream polynomial/codec timing. Other microarchitectures were not measured.

## Reproduction

Build the base revision (`1de49d1b`) overlaid with this candidate's `Cargo.toml`,
`Cargo.lock`, and `benches/` in one checkout, and build this candidate in another,
using separate `CARGO_TARGET_DIR` paths:

```sh
RUSTFLAGS='-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=6' \
  cargo bench --features simd512 --bench operations --no-run
```

Write `cells` from `benchmarks/dot-product.json` into `cells.txt`. Under an exclusive
benchmark CPU lock on one pinned core (`etale-bench`), verify digests and run
`page-sparse/1` paired strata (`benches/placement.py` with `setarch -R`) via:

```sh
./operations --check --cells cells.txt
./operations --time --rounds 1 --cells cells.txt
```

Regenerate or verify this table and chart from the checked-in audit record:

```sh
python3 benches/publish_dot_product.py
python3 benches/publish_dot_product.py --verify
```
