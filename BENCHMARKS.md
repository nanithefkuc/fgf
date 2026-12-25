# Benchmarks (`fgf` v4.5.1)

## How to Read These Results

- Every numeric cell lists **Willow Cove / Golden Cove** (`-` means unmeasured or unsupported on that CPU).
- Units appear in column headers: higher `GiB/s` is better; lower `ns/op` is better.
- Single-threaded, core-pinned runs with ASLR disabled; medians of 5 independent runs per host (3–5 for the `GF(2^16)` presentation matrix).
- `†` flags measurements whose `(max − min) / median` exceeds 5% (and `0.25 ns`).

## Headline Highlights (4 KiB, aligned)

| Field | `mul_add` (GiB/s) | `mul_into` (GiB/s) | `dot_product` (GiB/s) | 8×8 matrix (MAC GiB/s) |
| --- | ---: | ---: | ---: | ---: |
| GF(2^8) AES (0x11B) | 99.1 / 100 | 124 / 164 | 88.9 / 68.6 | 163 / 173 |
| GF(2^8) RS (0x11D) | 98.7 / 101† | 124 / 163 | 56.5 / 57.6 | 160 / 171 |
| GF(2^16) Rijndael | 60.0 / 60.5 | 58.3 / 77.4 | 68.3 / 52.9 | 69.4 / 84.0 |
| Mersenne31 | 23.9 / 23.6 | 33.3 / 31.9 | 20.2 / 23.2 | 12.5 / 21.9 |
| Goldilocks | 9.63 / 8.15 | 11.8 / 11.3 | 9.33 / 8.69 | 4.27 / 7.48 |
| QuadMersenne31 | 12.3 / 12.6 | 17.3 / 17.2 | 11.5 / 14.3 | 12.1 / 12.5 |

## Pages

| Page | What You Will Find |
| --- | --- |
| [binary.md](benchmarks/binary.md) | `GF(2^8)`–`GF(2^64)` core ops, size scaling, `GF(2^8)` short-row latency chart & inversion |
| [prime.md](benchmarks/prime.md) | Mersenne31, Goldilocks, QuadMersenne31, general prime residues, `GF(7^2)` & inversion |
| [multi-row.md](benchmarks/multi-row.md) | `add_rows`, scatter, gather, and 8×8 matrix kernels across all 16 major fields |
| [transforms.md](benchmarks/transforms.md) | Dot products, DIT stages (incl. NTT primes like `GF(0xfff00001)`), additive butterflies & Horner |
| [bits.md](benchmarks/bits.md) | Packed `GF(2)` XOR scaling, bitwise ops, bit ranges, popcount weight & gather |
| [scalar-and-setup.md](benchmarks/scalar-and-setup.md) | Scalar `FieldElem` ops, coefficient/matrix preparation & isomorphism/map setup |
| [tiers.md](benchmarks/tiers.md) | Same-binary scaling across `v4x`, `v3_gfni_crypto`, `v3`, `v2` & `scalar` |
| [competitors.md](benchmarks/competitors.md) | Same-process comparisons vs ISA-L, klauspost, GF-Complete, reed-solomon-erasure/simd, Leopard-RS 1.x & Plonky3 |

## Finding Any Exact Number (Full Dataset)

The Markdown pages and SVGs highlight the main fields and representative sizes. **Every** measured field, buffer size, alignment, and per-run timing is stored as JSON in `benchmarks/audit/` (`fields.json`, `hosts.json`, `campaign-4.5.1.json`, `inventories-4.5.1.json`, `operations-4.5.1.json`, `surfaces-4.5.1.json`, `tiers-4.5.1.json`, `competitors-4.5.1.json`).

```bash
# Check every measurement mentioning a field or op (e.g. fff00001 or gf8-aes/mul_add):
python3 -c "
import json, sys
q = sys.argv[1]
inv = json.load(open('benchmarks/audit/inventories-4.5.1.json'))
ops = json.load(open('benchmarks/audit/operations-4.5.1.json'))['hosts']
srf = json.load(open('benchmarks/audit/surfaces-4.5.1.json'))['hosts']
print('ops:', [e['id'] for e in inv['operations'] if q in e['id']])
print('surfaces:', [e['case'] for e in inv['surfaces'] if q in e['case'] or q in e.get('field','')])
" fff00001
```

To verify every table and SVG offline against the JSON data, run `python3 benches/publish.py --verify`.

## Test Machines & Methodology

| Microarchitecture | CPU Model | Native SIMD Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Tiger Lake (Willow Cove) | Intel Core i5-1135G7 | `v4x` | Linux 7.2.7-arch1-1 | rustc 1.100.1 (20ddd0171 2026-11-25) | `v4.5.1` (`a95f10f`) |
| Alder Lake P-core (Golden Cove) | Intel Core i7-12700K | `v3_gfni_crypto` | Linux 7.2.6-1-cachyos | rustc 1.100.1 (20ddd0171 2026-11-25) | `v4.5.1` (`a95f10f`) |
| ARMv9-A (aarch64) | - | `scalar (portable in 4.x)` | - | - | - (NEON/SVE2 host unreachable during measurement) |

- **Throughput accounting:** single-row ops count `1×L`, `add_assign_rows`/scatter count `R×L`, gather counts `K×L`, matrix counts `R×K×L` (`MAC GiB/s`), additive butterflies count `2×L`, DIT stages count `2×half×blocks×L`, packed `GF(2)` `xor_gather` counts the 3 active sources, and bit ranges count `ceil((hi − lo) / 8)`. Erasure-codec competitor tables report `Source GiB/s` (`K×L`).
- **Competitor scope:** `GF(2^8)` compares against Intel ISA-L and `klauspost/reedsolomon`; `GF(2^16)` against GF-Complete, `reed-solomon-erasure`, `reed-solomon-simd`, and Leopard-RS 1.x; prime/extension fields against Plonky3. Additional libraries are not included in this release.

## Measurements with >5% Spread (`†`)

45 displayed measurements exceeded the 5% (`>0.25 ns`) run-to-run spread screen:

| Host | Variant / Arm | Field | Operation | Geometry | Spread |
| --- | --- | --- | --- | --- | --- |
| Golden Cove | `fgf` | GF(2^16) | `mul_assign` | 1 MiB 1→1 | spread 14.9% (19640.5..22771.1 ns) |
| Golden Cove | `klauspost` | GF(2^8) 0x11D | `systematic encode` | 64 KiB 10→2 | spread 5.8% (7239.2..7669.0 ns) |
| Golden Cove | `klauspost` | GF(2^8) 0x11D | `systematic encode` | 64 KiB 10→4 | spread 5.1% (13001.1..13696.8 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_add` | 1 MiB 1→1 | spread 9.5% (434077.0..475328.0 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_add` | 4 KiB 1→1 | spread 11.7% (1604.6..1792.4 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_add_gather_with` | 4 KiB 16→1 | spread 12.2% (25716.8..28864.2 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_add_matrix_with` | 4 KiB 10→4 | spread 5.1% (64297.0..67634.0 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_add_matrix_with` | 64 KiB 10→2 | spread 12.6% (508130.0..572412.0 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_add_matrix_with` | 64 KiB 10→4 | spread 5.3% (1016098.0..1069971.0 ns) |
| Golden Cove | `reed-solomon-erasure` | GF(2^16) | `mul_into_gather_with` | 4 KiB 16→1 | spread 10.6% (25602.8..28308.8 ns) |
| Golden Cove | `v2` | GF(2) packed bits | `xor_assign` | 4096x1x1 | spread 24.9% (42.9..54.2 ns) |
| Golden Cove | `v2` | GF(2) packed bits | `xor_gather` | 4096x1x8 | spread 11.4% (133.8..151.0 ns) |
| Golden Cove | `v2` | GF(2^8) RS (0x11D) | `mul_add_matrix` | 4096x8x8 | spread 16.6% (9443.4..11013.1 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2) packed bits | `xor_assign` | 128x1x1 | spread 31.6% (3.4..4.7 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2) packed bits | `xor_assign` | 256x1x1 | spread 13.1% (4.5..5.1 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2) packed bits | `xor_assign` | 64x1x1 | spread 20.0% (3.6..4.5 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^16) Fan-Paar | `coefficient matrix preparation` | 0 | spread 63.1% (15.0..24.5 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^16) Rijndael | `coeff vector preparation` | 0 | spread 7.2% (45.0..48.4 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^16) Rijndael | `dot_product` | 4096x1x1 | spread 5.7% (71.9..76.0 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^16) Rijndael | `mul_add` | 4096x1x1 | spread 15.6% (53.6..63.4 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^64 - 59) | `sub_assign` | 4096x1x1 | spread 21.9% (260.7..332.5 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^8) AES (0x11B) | `butterfly-dit-stage-prepared` | 1024 | spread 14.5% (372.5..428.8 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^8) AES (0x11B) | `coeff vector preparation` | 0 | spread 8.3% (13.4..14.5 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^8) RS (0x11D) | `mul_add` | 4096x1x1 | spread 10.2% (37.6..41.5 ns) |
| Golden Cove | `v3_gfni_crypto` | GF(2^8) RS (0x11D) | `mul_add_matrix` | 4096x8x32 | spread 9.3% (5523.4..6087.5 ns) |

*(20 more flagged entries are retained in `benchmarks/audit/`.)*
