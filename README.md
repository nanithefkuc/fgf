> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# fgf — Faster Galois Fields

`fgf` provides finite-field arithmetic and fast bulk operations over packed
byte buffers and bit-packed GF(2) vectors. It is the arithmetic layer beneath
erasure codes, proof systems, and other workloads that repeatedly scale,
combine, butterfly, and reconstruct rows of field elements. It is not a codec:
it does not build coding matrices, manage shards, or implement a recovery
protocol.

## One model for every field

Every finite field `F` implements `Field` and uses one scalar element type,
`Elem<F>`. Shipped nominal fields and user-declared fields (via `fgf::field!`)
share the same trait model and bulk byte-lane operations (`FieldBuffer` and
`ops`):

| Module | Covers |
| --- | --- |
| `fgf::prime` | Odd-prime fields `Prime<S, W>` up to 1024 bits; shipped `Mersenne31`, `Goldilocks` |
| `fgf::binary` | Characteristic-two fields `Polynomial`, `Normal`, `Cantor`, bit-level `Gf1`, byte fields `Aes8` (`0x11B`) and `Rs8` (`0x11D`), `Rijndael{16,32,64}`, `FanPaar{2,4,8,16,32,64}` |
| `fgf::extension` | Algebraic extensions `Extension<S, D>` up to absolute degree 64 and order `2^4096`; shipped `QuadMersenne31` |
| `fgf::maps` | Embeddings, isomorphisms, and composition (`Embedding`, `Isomorphism`, `Compose`) between compatible-characteristic fields |

## Usage

```toml
[dependencies]
fgf = "5.0.0-alpha.0"
```

Declare custom fields with `fgf::field!` or import shipped nominal fields, then
construct validated elements with `fgf::elem!` or `Elem::<F>::from_raw`:

```rust
use fgf::{Elem, FieldElem, binary::Aes8, elem, field};

field! {
    /// Prime field GF(17) and quadratic extension GF(17)[t]/(t^2 + 3).
    pub F17 = prime(17, generator = 3);
    pub F17_2 = extension(F17, [3, 0]);
}

fn main() {
    const X: Elem<F17> = elem!(F17, 7);
    assert_eq!(X.mul(X).to_raw(), 15);
    assert_eq!(elem!(Aes8, 0x53) * elem!(Aes8, 0xca), Elem::<Aes8>::ONE);

    let a = elem!(F17_2, [2, 5]);
    assert_eq!(a * a.inv(), Elem::<F17_2>::ONE);
}
```

`ops` operates directly on packed little-endian byte buffers (`&[u8]` / `&mut [u8]`)
or typed element-indexed views via `ops::FieldSlice<F>`, while `ops::bits`
operates on bit-packed GF(2) buffers:

```rust
use fgf::{
    binary::Aes8, elem,
    ops::{self, FieldSlice},
};

fn main() {
    let src = [0x01u8, 0x02, 0x03, 0x04];
    let mut dst = [0u8; 4];

    // Row AXPY over plain byte buffers: dst += 0x03 * src.
    ops::mul_add::<Aes8>(&mut dst, elem!(Aes8, 0x03), &src);
    assert_eq!(dst, [0x03, 0x06, 0x05, 0x0c]);

    // Typed element-indexed slice expression lowering to single-pass ops.
    let s = FieldSlice::<Aes8>::from_bytes(&src);
    let d = FieldSlice::<Aes8>::from_bytes_mut(&mut dst);
    *d += elem!(Aes8, 0x03) * s;
    assert_eq!(d.decode_at(0), elem!(Aes8, 0));
}
```

Beyond single-row arithmetic, `ops` also provides fused coefficient-slice
evaluation (`horner_lanes_into`) and independent destination-row matrix
multiplication (`mul_add_matrix_rows_with`, `mul_into_matrix_rows_with`).

The [`examples/`](https://github.com/nanithefkuc/fgf/tree/main/examples)
directory contains self-contained programs covering field arithmetic, shard
recovery, streaming encoding, GF(2) syndromes, extension fields, embeddings,
custom extensions and basis maps, prime-field vectors, and packed `no_std`
operations:

```sh
cargo run --example shard_recovery
```

The API reference is on [docs.rs](https://docs.rs/fgf); release history and
4.x-to-5.0 migration notes live in
[`CHANGELOG.md`](https://github.com/nanithefkuc/fgf/blob/main/CHANGELOG.md).

## Features

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | yes | runtime backend detection and lazily-built shared lookup tables; implies `alloc` |
| `simd` | yes | runtime-dispatched SIMD kernels; implies `std` |
| `alloc` | via `std` | prepared coefficient collections (`CoeffVec`, `CoeffMatrix`), prepared `_with` row forms backed by heap collections, and `pack_to_vec` / `unpack_to_vec` |
| `simd512` | no | AVX-512 kernels on x86-64 (`v4x`); implies `simd` |
| `sve2` | no | **experimental, nightly-only** `AArch64` SVE2 / SVE2-AES kernels (outside the stable 5.0 API surface and `SemVer` guarantees); implies `simd` |
| `internals` | no | direct access to internal kernels, tables, and backend proofs; unstable, no compatibility guarantee |

With `default-features = false`, `fgf` is `no_std` (allocation-free) and runs
the portable implementation.

## Platforms

- **x86-64:** runtime-dispatched `v2` (SSSE3/SSE4.2), `v3` (AVX2),
  `v3_gfni_crypto` (GFNI), and `v4x` (AVX-512 with `simd512`).
- **`AArch64` (little-endian):** runtime-dispatched `neon` and `neon_aes`
  (NEON-AES / PMULL) on stable Rust (MSRV 1.93), plus optional nightly-only
  `sve2` / `sve2_aes` behind `--features sve2`. `AArch64` kernels are functionally
  verified across NEON, NEON-AES, and QEMU SVE2 vector lengths (128, 256, and
  512 bits); native `AArch64` hardware acceptance on Orange Pi 6 (CIX P1) is
  required prior to publication or native performance claims.
- **Other targets:** 32-bit x86, `wasm32`, and other targets compile and run
  the portable scalar implementation, including with default features.

`fgf::backend()` reports the process-wide backend selection and
`fgf::backend_for::<F>()` reports the resolved backend for field `F`. Setting
`SIMD_BACKEND` (for example `SIMD_BACKEND=scalar`) at process startup requests
a downgrade-only ceiling; unsupported requests are ignored.

## Safety

- **Not constant-time.** Table lookups, conversions, map evaluation, and bulk
  kernels are variable-time and leak timing. Do not use `fgf` with secret
  elements, keys, nonces, or witness scalars.
- **Checked geometry and total division.** Public operations validate buffer
  lengths, offsets, coordinates, and disjointness before mutating destinations
  and panic on precondition violations. Inversion and division are total
  (`inv(0) == 0`, `x / 0 == 0`, `0^0 == 1`).
- **Audited unsafe boundary.** The crate enforces `#![deny(unsafe_code)]`;
  narrow item-scoped `#[allow(unsafe_code)]` sites carry `SINCE–THUS` safety
  proofs limited to audited layout-transparent `FieldSlice` slice reborrows and
  architecture SIMD kernels (enumerated in
  [`UNSAFE.md`](https://github.com/nanithefkuc/fgf/blob/main/UNSAFE.md)).

## Building

The minimum supported Rust version is **1.93** (`sve2` requires nightly Rust).

```sh
cargo build
cargo test --no-default-features --features alloc,std,simd,simd512
```

The repository uses standalone [`just`](https://github.com/casey/just) tooling
backed by `scripts/`: `just test` runs the host test suite, `just validate` runs
lint, docs, doctests, workspace tests, dependency policy, and ≥95% line coverage
(`just validate workspace`, `just validate miri`, `just validate msrv`,
`just validate aarch64-neon`, and `just validate aarch64-sve2` run individual
gates), and `just bench help` documents benchmark workflows.

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/fgf/blob/main/LICENSE).
