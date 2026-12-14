//! Downstream consumer matrix over the public API.
//!
//! Compiles and runs exactly what a downstream crate can see from outside:
//! every shipped row through the generic [`Field`] surface, the degree-one
//! rows through [`PrimeField`], every wire-format row through
//! [`FieldBuffer`], every dispatchable row through the same bound, const
//! constructors and arithmetic in real const contexts, unsuffixed integer
//! literals / generic-vs-concrete resolution parity, and generic code
//! whose raw word type is a primitive. Compile-fail counterparts live in
//! `tests/compile_fail/` and run through `just compile-fail`.

// Toolchain-drift lint (not in the MSRV); see `src/lib.rs`.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1,
    Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::{ExtensionField, QuadMersenne31};
use fgf::maps::{Embedding, ImageError, Isomorphism};
#[cfg(feature = "alloc")]
use fgf::ops;
use fgf::prime::{Goldilocks, Mersenne31, PrimeField};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Integer, Nat, RangeError, Uint};

fgf::field! {
    /// Narrow odd prime GF(7).
    pub Residue7 = prime(7, generator = 3);
    /// 32-bit prime GF(1_000_000_007).
    pub ResiduePrime = prime(1_000_000_007, generator = 5);
    /// 64-bit prime close to 2^64.
    pub ResidueWide = prime(0xFFFF_FFFF_FFFF_FFC5);
    /// 16-bit prime GF(257).
    pub Residue257 = prime(257, generator = 3);
    /// BabyBear prime.
    pub BabyBearPrime = prime(0x7800_0001);
    /// KoalaBear prime.
    pub KoalaBearPrime = prime(0x7F00_0001);

    /// Small polynomial binary rows.
    pub Poly2 = binary(0x7, generator = 0x2);
    pub Poly4 = binary(0x13, generator = 0x2);
    /// Normal and Cantor basis rows at degrees 2, 4, and 8.
    pub Norm2 = binary(0x7, basis = normal(0x2));
    pub Cant2 = binary(0x7, basis = cantor(0x2));
    pub Norm4 = binary(0x13, basis = normal(0x8));
    pub Cant4 = binary(0x13, basis = cantor(0xE));
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));

    /// Downstream custom extension over `Aes8` with the Rijndael relation `t^2 + t + 0x20`.
    pub CustomGf16 = extension(Aes8, [0x20, 1], storage = packed, name = "custom GF(2^16)");
    /// GF(49) as `t^2 - 3` over GF(7).
    pub Gf49Row = extension(Residue7, [4, 0], name = "GF(49)");
    /// GF(7^4) as `t^2 - (1 + t)` over GF(49).
    pub NestedComponentRow = extension(Gf49Row, [[1, 1], 0], name = "GF(7^4) over GF(7^2)");
    /// Goldilocks squared as `t^2 - 7`.
    pub GoldilocksSquare = extension(Goldilocks, [0xFFFF_FFFE_FFFF_FFFA, 0], name = "GF(g^2)");
    /// Mersenne31 cubed as `t^3 - 5`.
    pub MersenneCube = extension(Mersenne31, [0x7FFF_FFFA, 0, 0], name = "GF((2^31 - 1)^3)");
    /// BabyBear to the fourth as `t^4 - 11`.
    pub BabyBearFourth = extension(BabyBearPrime, [0x77FF_FFF6, 0, 0, 0], name = "BabyBear^4");
    /// KoalaBear to the fourth as `t^4 - 3`.
    pub KoalaBearFourth = extension(KoalaBearPrime, [0x7EFF_FFFE, 0, 0, 0], name = "KoalaBear^4");
    /// Custom GF(p^2) as `t^2 + 1` over Mersenne31.
    pub CustomComplexMersenne = extension(Mersenne31, [1, 0], name = "custom GF(p^2)");
    /// `t^2 - (2 + i)` over `CustomComplexMersenne`.
    pub OverCustomMersenne = extension(CustomComplexMersenne, [[0x7FFF_FFFD, 0x7FFF_FFFE], 0], name = "GF(p^4) over custom");
    /// `t^2 - (2 + i)` over the shipped `QuadMersenne31` row.
    pub OverQuadMersenne = extension(QuadMersenne31, [[0x7FFF_FFFD, 0x7FFF_FFFE], 0], name = "GF(((2^31 - 1)^2)^2)");
    /// The largest `u64` prime squared as `t^2 - 2`.
    pub WidePrimeSquare = extension(ResidueWide, [0xFFFF_FFFF_FFFF_FFC3, 0], name = "GF(p^2) at the widest prime");
    /// A cubic `t^3 + t + 1` over the AES byte field.
    pub AesCubic = extension(Aes8, [1, 1, 0], storage = packed, name = "GF(2^24)");
    /// `x^13 + x^4 + x^3 + x + 1` over GF(2).
    pub Degree13 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], storage = packed, name = "GF(2^13)");
    /// GF(8) as `x^3 + x + 1` over GF(2).
    pub Gf8Cubic = extension(Gf1, [1, 1, 0], storage = packed, name = "GF(8)");
    /// `t^2 + alpha*t + 1` over `Gf8Cubic`.
    pub Gf64OverGf8 = extension(Gf8Cubic, [[1, 0, 0], [0, 1, 0]], storage = packed, name = "GF(64)");
    /// `t^2 + 0x01*t + 0x01` (word_one = poly 0x20) over the AES normal basis.
    pub OverNormal = extension(Norm8, [0x20, 0x20], storage = packed, name = "GF(2^16) over normal");
    /// `t^2 + 0xFF*t + 3` (`0xFF` -> poly `0xC5`, `3` -> poly `0xBD`) over the AES Cantor basis.
    pub OverCantor = extension(Cant8, [0xBD, 0xC5], storage = packed, name = "GF(2^16) over cantor");
    /// `t^2 + t + 1` over GF(2) using bit-packed component storage.
    pub Gf4OverGf2 = extension(Gf1, [1, 1], name = "GF(4) components over GF(2)");
}

type Gf16 = Rijndael16;
type Gf32 = Rijndael32;
type Gf64 = Rijndael64;
type FanPaar2Row = FanPaar2;
type FanPaar4Row = FanPaar4;
type FanPaar8Row = FanPaar8;
type FanPaar16Row = FanPaar16;
type FanPaar32Row = FanPaar32;
type FanPaar64Row = FanPaar64;

/// Every byte-buffer row at degree eight and above, each driven through
/// both the buffer and the packed-operation surface.
#[cfg(feature = "alloc")]
macro_rules! byte_rows {
    ($check:ident) => {
        byte_rows!(@each $check;
            Aes8 => 0x53,
            Rs8 => 0x53,
            Norm8 => 0x53,
            Cant8 => 0x53,
            FanPaar8Row => 0xAB,
            FanPaar16Row => 0x0108,
            FanPaar32Row => 0x5555_5555,
            FanPaar64Row => 0x00C0_FFEE,
            Gf16 => 0x1B70,
            Gf32 => 0x0F0F_0F0F,
            Gf64 => 0xFFFF_0000_0000_FFFF,
            CustomGf16 => 0x0108,
        );
    };
    (@each $check:ident; $($row:ty => $raw:expr,)*) => {
        $($check::<$row>(Elem::<$row>::from_raw($raw));)*
    };
}

/// Drive the generic `Field` surface end to end: identities, arithmetic,
/// inversion totality, and exponentiation, all through the trait.
fn exercise_field<F: Field>(x: F::Raw, y: F::Raw) {
    let zero = Elem::<F>::ZERO;
    let one = Elem::<F>::ONE;
    let left = Elem::<F>::from_raw(x);
    let right = Elem::<F>::from_raw(y);

    assert!(zero.is_zero());
    assert!(one.is_one());
    assert_eq!(left * one, left);
    assert_eq!(left + zero, left);
    let same = left;
    assert_eq!(left - same, zero);
    assert_eq!(left + (-left), zero);
    assert_eq!(left * right, right * left);
    assert_eq!(left * right.inv(), left / right);
    assert_eq!(left.pow(0), one);
    // The total conventions hold for every element produced here.
    assert_eq!(zero.inv(), zero);
    assert_eq!(left / zero, zero);
    // Default is the additive identity.
    assert_eq!(Elem::<F>::default(), zero);
}

/// Degree-one rows: the `PrimeField` marker rides on the `Field` surface.
fn exercise_prime_field<F: PrimeField>() {
    assert_eq!(<F as Field>::DEGREE, 1);
    let one = Elem::<F>::ONE;
    let base = Elem::<F>::from_raw(one.to_raw());
    assert_eq!(base, one);
    exercise_field::<F>(one.to_raw(), one.to_raw());
}

/// Wire-format rows: encode and decode round-trip canonically, and an
/// all-zero lane decodes to the additive identity.
#[cfg(feature = "alloc")]
fn exercise_buffer<F: FieldBuffer>(value: Elem<F>) {
    let mut bytes = vec![0u8; F::BYTES];
    F::encode(&mut bytes, value);
    assert_eq!(F::decode(&bytes), value);
    let zero = vec![0u8; F::BYTES];
    assert!(F::decode(&zero).is_zero());
    assert!(F::STORAGE_BITS >= 1 && F::STORAGE_BITS <= (8 * F::BYTES) as u32);
}

/// Dispatchable rows: one packed operation per row through `ops`, plus the
/// backend report every consumer can query.
#[cfg(feature = "alloc")]
fn exercise_kernels<F: FieldBuffer>(coeff: Elem<F>) {
    let len = 8 * F::BYTES;
    let mut src = vec![0u8; len];
    F::encode(&mut src[..F::BYTES], coeff);
    let mut dst = vec![0u8; len];
    ops::mul_add::<F>(&mut dst, coeff, &src);
    let mut want = vec![0u8; len];
    for (d, s) in want
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) + (F::decode(s) * coeff));
    }
    assert_eq!(dst, want, "{}", <F as Field>::NAME);
    // The prepared form carries its coefficient through.
    let prepared = ops::Coeff::<F>::new(coeff);
    assert_eq!(prepared.value(), coeff);
    let _ = fgf::backend_for::<F>();
}

/// Decode a flat byte buffer into its lanes.
#[cfg(feature = "alloc")]
fn lane_values<F: FieldBuffer>(bytes: &[u8]) -> Vec<Elem<F>> {
    bytes.chunks_exact(F::BYTES).map(F::decode).collect()
}

/// Encode a lane sequence into a flat byte buffer.
#[cfg(feature = "alloc")]
fn lane_bytes<F: FieldBuffer>(lanes: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; lanes.len() * F::BYTES];
    for (lane, &value) in out.chunks_exact_mut(F::BYTES).zip(lanes) {
        F::encode(lane, value);
    }
    out
}

/// One unary lane oracle.
#[cfg(feature = "alloc")]
fn unary_oracle<F: FieldBuffer>(x: &[u8], f: impl Fn(Elem<F>) -> Elem<F>) -> Vec<u8> {
    let values: Vec<Elem<F>> = lane_values::<F>(x).into_iter().map(f).collect();
    lane_bytes::<F>(&values)
}

/// One binary lane oracle.
#[cfg(feature = "alloc")]
fn binary_oracle<F: FieldBuffer>(
    x: &[u8],
    y: &[u8],
    f: impl Fn(Elem<F>, Elem<F>) -> Elem<F>,
) -> Vec<u8> {
    let left = lane_values::<F>(x);
    let right = lane_values::<F>(y);
    let values: Vec<Elem<F>> = left.into_iter().zip(right).map(|(a, b)| f(a, b)).collect();
    lane_bytes::<F>(&values)
}

/// `rows[j] += sum_t coeffs[t][j] * src[t]` over contiguous rows, with the
/// destinations seeded from `base`.
#[cfg(feature = "alloc")]
fn matrix_oracle<F: FieldBuffer>(
    base: &[u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[Elem<F>], &[u8])],
    overwrite: bool,
) -> Vec<u8> {
    let lanes_per_row = row_len / F::BYTES;
    let mut values = lane_values::<F>(base);
    for (row, row_values) in values
        .chunks_exact_mut(lanes_per_row)
        .enumerate()
        .take(nrows)
    {
        for (column, lane) in row_values.iter_mut().enumerate() {
            let mut acc = if overwrite { Elem::<F>::ZERO } else { *lane };
            for &(coeffs, src) in terms {
                let source = lane_values::<F>(src);
                acc += coeffs[row] * source[column];
            }
            *lane = acc;
        }
    }
    lane_bytes::<F>(&values)
}

/// `dst[row_starts[j]..][..row_len] += sum_t coeffs[t][j] * src[t]`, with the
/// whole destination seeded from `base`.
#[cfg(feature = "alloc")]
fn scattered_oracle<F: FieldBuffer>(
    base: &[u8],
    row_len: usize,
    row_starts: &[usize],
    terms: &[(&[Elem<F>], &[u8])],
    overwrite: bool,
) -> Vec<u8> {
    let lanes_per_row = row_len / F::BYTES;
    let mut values = lane_values::<F>(base);
    for (row, &start) in row_starts.iter().enumerate() {
        let first = start / F::BYTES;
        for column in 0..lanes_per_row {
            let mut acc = if overwrite {
                Elem::<F>::ZERO
            } else {
                values[first + column]
            };
            for &(coeffs, src) in terms {
                let source = lane_values::<F>(src);
                acc += coeffs[row] * source[column];
            }
            values[first + column] = acc;
        }
    }
    lane_bytes::<F>(&values)
}

/// Every stable byte operation and prepared coefficient type reachable from
/// `F: FieldBuffer` alone, each against an independently encoded lane oracle.
#[cfg(feature = "alloc")]
fn exercise_byte_operations<F: FieldBuffer>(a: Elem<F>, b: Elem<F>) {
    let zero = Elem::<F>::ZERO;
    let one = Elem::<F>::ONE;
    let width = F::BYTES;
    let base = [a, b, a + b, a * b, one];
    let row = lane_bytes::<F>(&base);
    let other = lane_bytes::<F>(&[b, a, a - b, one, zero]);
    let add = |x: Elem<F>, y: Elem<F>| x + y;
    let sub = |x: Elem<F>, y: Elem<F>| x - y;
    let mul = |x: Elem<F>, y: Elem<F>| x * y;
    let div = |x: Elem<F>, y: Elem<F>| x / y;

    // Elementwise add and subtract, flat and row-addressed.
    let mut dst = row.clone();
    ops::add_assign::<F>(&mut dst, &other);
    assert_eq!(dst, binary_oracle::<F>(&row, &other, add), "add_assign");
    let mut dst = row.clone();
    ops::add_assign_rows::<F>(&mut dst, width, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, add),
        "add_assign_rows"
    );
    let mut dst = row.clone();
    ops::sub_assign::<F>(&mut dst, &other);
    assert_eq!(dst, binary_oracle::<F>(&row, &other, sub), "sub_assign");
    let mut dst = row.clone();
    ops::sub_assign_rows::<F>(&mut dst, width, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, sub),
        "sub_assign_rows"
    );

    // Scalar broadcast.
    let mut dst = row.clone();
    ops::add_assign_scalar::<F>(&mut dst, b);
    assert_eq!(dst, unary_oracle::<F>(&row, |x| x + b), "add_assign_scalar");
    let mut dst = row.clone();
    ops::sub_assign_scalar::<F>(&mut dst, b);
    assert_eq!(dst, unary_oracle::<F>(&row, |x| x - b), "sub_assign_scalar");

    // Offset gather over one backing region.
    let region = [row.clone(), other.clone()].concat();
    let mut dst = row.clone();
    ops::add_gather_offsets::<F>(&mut dst, &[0, row.len() as u32], &region);
    let mut want = row.clone();
    for source in [&row, &other] {
        want = binary_oracle::<F>(&want, source, add);
    }
    assert_eq!(dst, want, "add_gather_offsets");

    // Single-coefficient multiply shapes and their prepared forms.
    let mut dst = row.clone();
    ops::mul_add::<F>(&mut dst, a, &other);
    let scaled_other = unary_oracle::<F>(&other, |x| a * x);
    assert_eq!(dst, binary_oracle::<F>(&row, &scaled_other, add), "mul_add");
    let mut dst = row.clone();
    ops::mul_add::<F>(&mut dst, zero, &other);
    assert_eq!(dst, row, "mul_add with a zero coefficient");
    let mut dst = row.clone();
    ops::mul_add::<F>(&mut dst, one, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, add),
        "mul_add with the unit coefficient"
    );
    let mut dst = row.clone();
    ops::mul_assign::<F>(&mut dst, a);
    assert_eq!(dst, unary_oracle::<F>(&row, |x| x * a), "mul_assign");
    let mut dst = row.clone();
    ops::mul_assign::<F>(&mut dst, one);
    assert_eq!(dst, row, "mul_assign with the unit coefficient");
    let mut dst = vec![0xFFu8; row.len()];
    ops::mul_into::<F>(&mut dst, a, &other);
    assert_eq!(dst, scaled_other, "mul_into");
    let mut dst = vec![0xFFu8; row.len()];
    ops::mul_into::<F>(&mut dst, zero, &other);
    assert_eq!(
        dst,
        vec![0u8; row.len()],
        "mul_into with a zero coefficient"
    );

    let mut dst = row.clone();
    ops::mul_elementwise_into::<F>(&mut dst, &row, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, mul),
        "mul_elementwise"
    );
    let mut dst = row.clone();
    ops::mul_elementwise_assign::<F>(&mut dst, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, mul),
        "mul_elementwise_assign"
    );

    // Scatter: one source into several contiguous rows.
    let row_len = 2 * width;
    let scatter_coeffs = [a, b, one];
    let scatter_base = lane_bytes::<F>(&[a, b, a, b, a, b]);
    let scatter_src = lane_bytes::<F>(&[a, b]);
    let mut rows = scatter_base.clone();
    ops::mul_add_scatter::<F>(&mut rows, row_len, &scatter_coeffs, &scatter_src);
    let mut want = scatter_base.clone();
    for (index, &coeff) in scatter_coeffs.iter().enumerate() {
        let start = index * row_len;
        let scaled = unary_oracle::<F>(&scatter_src, |x| coeff * x);
        let updated = binary_oracle::<F>(&want[start..start + row_len], &scaled, add);
        want[start..start + row_len].copy_from_slice(&updated);
    }
    assert_eq!(rows, want, "mul_add_scatter");
    let mut rows = scatter_base.clone();
    ops::mul_into_scatter::<F>(&mut rows, row_len, &scatter_coeffs, &scatter_src);
    let mut want = scatter_base.clone();
    for (index, &coeff) in scatter_coeffs.iter().enumerate() {
        let start = index * row_len;
        want[start..start + row_len]
            .copy_from_slice(&unary_oracle::<F>(&scatter_src, |x| coeff * x));
    }
    assert_eq!(rows, want, "mul_into_scatter");

    // Gather: several sources into one destination.
    let gather_coeffs = [a, b];
    let gather_srcs: [&[u8]; 2] = [&row, &other];
    let mut dst = row.clone();
    ops::mul_add_gather::<F>(&mut dst, &gather_coeffs, &gather_srcs);
    let mut want = row.clone();
    for (&coeff, source) in gather_coeffs.iter().zip(&gather_srcs) {
        let scaled = unary_oracle::<F>(source, |x| coeff * x);
        want = binary_oracle::<F>(&want, &scaled, add);
    }
    assert_eq!(dst, want, "mul_add_gather");
    let mut dst = vec![0xFFu8; row.len()];
    ops::mul_into_gather::<F>(&mut dst, &gather_coeffs, &gather_srcs);
    let mut want = vec![0u8; row.len()];
    for (&coeff, source) in gather_coeffs.iter().zip(&gather_srcs) {
        let scaled = unary_oracle::<F>(source, |x| coeff * x);
        want = binary_oracle::<F>(&want, &scaled, add);
    }
    assert_eq!(dst, want, "mul_into_gather");

    // Matrix: several terms into several contiguous rows.
    let nrows = 2;
    let matrix_row_len = 2 * width;
    let coeffs0 = [a, b];
    let coeffs1 = [one, a];
    let src0 = lane_bytes::<F>(&[a, b]);
    let src1 = lane_bytes::<F>(&[b, one]);
    let terms: [(&[Elem<F>], &[u8]); 2] =
        [(&coeffs0, src0.as_slice()), (&coeffs1, src1.as_slice())];
    let matrix_base = lane_bytes::<F>(&[a, b, a, b]);
    let mut rows = matrix_base.clone();
    ops::mul_add_matrix::<F>(&mut rows, matrix_row_len, nrows, &terms);
    assert_eq!(
        rows,
        matrix_oracle::<F>(&matrix_base, matrix_row_len, nrows, &terms, false),
        "mul_add_matrix"
    );
    let mut rows = matrix_base.clone();
    ops::mul_into_matrix::<F>(&mut rows, matrix_row_len, nrows, &terms);
    assert_eq!(
        rows,
        matrix_oracle::<F>(&matrix_base, matrix_row_len, nrows, &terms, true),
        "mul_into_matrix"
    );

    // Scattered matrix: the same arithmetic into offset-addressed rows,
    // leaving the rest of the destination untouched.
    let row_starts = [0usize, 3 * width, 6 * width];
    let scattered_row_len = 2 * width;
    let scattered_coeffs: [&[Elem<F>]; 2] = [&[a, b, one], &[one, a, b]];
    let scattered_terms: [(&[Elem<F>], &[u8]); 2] = [
        (scattered_coeffs[0], src0.as_slice()),
        (scattered_coeffs[1], src1.as_slice()),
    ];
    let scattered_base = lane_bytes::<F>(&[a, b, one, a, b, one, a, b, one, a]);
    let mut dst = scattered_base.clone();
    ops::mul_add_matrix_at::<F>(&mut dst, scattered_row_len, &row_starts, &scattered_terms);
    assert_eq!(
        dst,
        scattered_oracle::<F>(
            &scattered_base,
            scattered_row_len,
            &row_starts,
            &scattered_terms,
            false
        ),
        "mul_add_matrix_at"
    );
    let mut dst = scattered_base.clone();
    ops::mul_into_matrix_at::<F>(&mut dst, scattered_row_len, &row_starts, &scattered_terms);
    assert_eq!(
        dst,
        scattered_oracle::<F>(
            &scattered_base,
            scattered_row_len,
            &row_starts,
            &scattered_terms,
            true
        ),
        "mul_into_matrix_at"
    );

    // Reciprocals and elementwise division.
    let mut dst = vec![0u8; row.len()];
    ops::inv_into::<F>(&mut dst, &row);
    assert_eq!(dst, unary_oracle::<F>(&row, |x| x.inv()), "inv_into");
    let mut dst = row.clone();
    ops::inv_assign::<F>(&mut dst);
    assert_eq!(dst, unary_oracle::<F>(&row, |x| x.inv()), "inv_assign");
    let mut dst = vec![0u8; row.len()];
    ops::div_elementwise_into::<F>(&mut dst, &row, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, div),
        "div_elementwise"
    );
    let mut dst = row.clone();
    ops::div_elementwise_assign::<F>(&mut dst, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &other, div),
        "div_elementwise_assign"
    );

    // Dot product folds the same elementwise products.
    let expected_dot = lane_values::<F>(&row)
        .into_iter()
        .zip(lane_values::<F>(&other))
        .fold(zero, |acc, (x, y)| acc + (x * y));
    assert_eq!(
        ops::dot_product::<F>(&row, &other),
        expected_dot,
        "dot_product"
    );

    // Packing round-trips the encoded lanes.
    let packed = lane_bytes::<F>(&base);
    let mut got = vec![0u8; packed.len()];
    ops::pack::<F>(&mut got, &base);
    assert_eq!(got, packed, "pack");
    let mut back = vec![zero; base.len()];
    ops::unpack::<F>(&mut back, &packed);
    assert_eq!(back, base, "unpack");

    // Prepared single-coefficient forms.
    let prepared = ops::Coeff::<F>::new(a);
    assert_eq!(prepared.value(), a);
    let mut dst = row.clone();
    ops::mul_add_with::<F>(&mut dst, &prepared, &other);
    assert_eq!(
        dst,
        binary_oracle::<F>(&row, &scaled_other, add),
        "mul_add_with"
    );
    let mut dst = row.clone();
    ops::mul_assign_with::<F>(&mut dst, &prepared);
    assert_eq!(dst, unary_oracle::<F>(&row, |x| a * x), "mul_assign_with");
    let mut dst = vec![0u8; row.len()];
    ops::mul_into_with::<F>(&mut dst, &prepared, &other);
    assert_eq!(dst, scaled_other, "mul_into_with");

    // Prepared collections require the library allocation feature.
    {
        let prepared_vec = ops::CoeffVec::<F>::new(&scatter_coeffs);
        assert_eq!(prepared_vec.len(), scatter_coeffs.len());
        assert!(!prepared_vec.is_empty());
        assert_eq!(prepared_vec.get(1).expect("in range").value(), b);
        assert_eq!(
            prepared_vec.values().collect::<Vec<_>>(),
            scatter_coeffs.to_vec()
        );
        let view = prepared_vec.as_ref();
        assert_eq!(view.len(), scatter_coeffs.len());
        assert!(!view.is_empty());
        assert_eq!(view.get(0).expect("in range").value(), a);
        let mut rows = scatter_base.clone();
        ops::mul_add_scatter_with::<F>(&mut rows, row_len, view, &scatter_src);
        let mut want = scatter_base.clone();
        for (index, &coeff) in scatter_coeffs.iter().enumerate() {
            let start = index * row_len;
            let scaled = unary_oracle::<F>(&scatter_src, |x| coeff * x);
            let updated = binary_oracle::<F>(&want[start..start + row_len], &scaled, add);
            want[start..start + row_len].copy_from_slice(&updated);
        }
        assert_eq!(rows, want, "mul_add_scatter_with");

        let gather_view = ops::CoeffVec::<F>::new(&gather_coeffs);
        let mut dst = row.clone();
        ops::mul_add_gather_with::<F>(&mut dst, gather_view.as_ref(), &gather_srcs);
        let mut want = row.clone();
        for (&coeff, source) in gather_coeffs.iter().zip(&gather_srcs) {
            let scaled = unary_oracle::<F>(source, |x| coeff * x);
            want = binary_oracle::<F>(&want, &scaled, add);
        }
        assert_eq!(dst, want, "mul_add_gather_with");
        let mut dst = vec![0xFFu8; row.len()];
        ops::mul_into_gather_with::<F>(&mut dst, gather_view.as_ref(), &gather_srcs);
        let mut want = vec![0u8; row.len()];
        for (&coeff, source) in gather_coeffs.iter().zip(&gather_srcs) {
            let scaled = unary_oracle::<F>(source, |x| coeff * x);
            want = binary_oracle::<F>(&want, &scaled, add);
        }
        assert_eq!(dst, want, "mul_into_gather_with");

        // Prepared matrix over the flat source-major coefficients.
        let terms_sources: [&[u8]; 2] = [src0.as_slice(), src1.as_slice()];
        let matrix = ops::CoeffMatrix::<F>::from_source_major(2, nrows, &[a, b, one, a]);
        assert_eq!(matrix.source_count(), 2);
        assert_eq!(matrix.output_count(), nrows);
        assert_eq!(matrix.len(), 4);
        assert!(!matrix.is_empty());
        assert_eq!(matrix.get_at(1, 0).expect("in range").value(), one);
        assert_eq!(
            matrix
                .source(1)
                .expect("in range")
                .values()
                .collect::<Vec<_>>(),
            vec![one, a]
        );
        assert_eq!(matrix.to_source_major(), vec![a, b, one, a]);
        let mut rows = matrix_base.clone();
        ops::mul_add_matrix_with::<F>(&mut rows, matrix_row_len, &matrix, &terms_sources);
        assert_eq!(
            rows,
            matrix_oracle::<F>(&matrix_base, matrix_row_len, nrows, &terms, false),
            "mul_add_matrix_with"
        );
        let mut rows = matrix_base.clone();
        ops::mul_into_matrix_with::<F>(&mut rows, matrix_row_len, &matrix, &terms_sources);
        assert_eq!(
            rows,
            matrix_oracle::<F>(&matrix_base, matrix_row_len, nrows, &terms, true),
            "mul_into_matrix_with"
        );

        let scattered_matrix =
            ops::CoeffMatrix::<F>::from_source_major(2, 3, &[a, b, one, one, a, b]);
        let mut dst = scattered_base.clone();
        ops::mul_add_matrix_at_with::<F>(
            &mut dst,
            scattered_row_len,
            &row_starts,
            &scattered_matrix,
            &terms_sources,
        );
        assert_eq!(
            dst,
            scattered_oracle::<F>(
                &scattered_base,
                scattered_row_len,
                &row_starts,
                &scattered_terms,
                false
            ),
            "mul_add_matrix_at_with"
        );
        let mut dst = scattered_base.clone();
        ops::mul_into_matrix_at_with::<F>(
            &mut dst,
            scattered_row_len,
            &row_starts,
            &scattered_matrix,
            &terms_sources,
        );
        assert_eq!(
            dst,
            scattered_oracle::<F>(
                &scattered_base,
                scattered_row_len,
                &row_starts,
                &scattered_terms,
                true
            ),
            "mul_into_matrix_at_with"
        );

        // The allocating packing forms.
        assert_eq!(ops::pack_to_vec::<F>(&base), packed, "pack_to_vec");
        assert_eq!(ops::unpack_to_vec::<F>(&packed), base, "unpack_to_vec");
    }

    // Empty and zero-work shapes preserve their documented conventions.
    ops::add_assign::<F>(&mut [], &[]);
    ops::add_assign_rows::<F>(&mut [], width, &[]);
    ops::sub_assign::<F>(&mut [], &[]);
    ops::sub_assign_rows::<F>(&mut [], width, &[]);
    ops::add_assign_scalar::<F>(&mut [], a);
    ops::sub_assign_scalar::<F>(&mut [], a);
    ops::add_gather_offsets::<F>(&mut [], &[], &[]);
    ops::mul_add::<F>(&mut [], a, &[]);
    ops::mul_assign::<F>(&mut [], a);
    ops::mul_into::<F>(&mut [], a, &[]);
    ops::mul_elementwise_into::<F>(&mut [], &[], &[]);
    ops::mul_elementwise_assign::<F>(&mut [], &[]);
    ops::mul_add_scatter::<F>(&mut [], 0, &[], &[]);
    ops::mul_into_scatter::<F>(&mut [], 0, &[], &[]);
    ops::mul_add_gather::<F>(&mut [], &[], &[]);
    ops::mul_into_gather::<F>(&mut [], &[], &[]);
    ops::mul_add_matrix::<F>(&mut [], width, 0, &[]);
    ops::mul_into_matrix::<F>(&mut [], width, 0, &[]);
    ops::mul_add_matrix_at::<F>(&mut [], width, &[], &[]);
    ops::mul_into_matrix_at::<F>(&mut [], width, &[], &[]);
    ops::inv_into::<F>(&mut [], &[]);
    ops::inv_assign::<F>(&mut []);
    ops::div_elementwise_into::<F>(&mut [], &[], &[]);
    ops::div_elementwise_assign::<F>(&mut [], &[]);
    assert_eq!(ops::dot_product::<F>(&[], &[]), zero, "empty dot product");
    ops::pack::<F>(&mut [], &[]);
    ops::unpack::<F>(&mut [], &[]);
    assert!(ops::pack_to_vec::<F>(&[]).is_empty());
    assert!(ops::unpack_to_vec::<F>(&[]).is_empty());
    let empty = ops::CoeffVec::<F>::new(&[]);
    assert!(empty.is_empty());
    assert!(empty.as_ref().is_empty());
    let empty = ops::CoeffMatrix::<F>::from_source_major(0, 0, &[]);
    assert!(empty.is_empty());
    assert_eq!(empty.source_count(), 0);
    assert_eq!(empty.output_count(), 0);
}

#[cfg(feature = "alloc")]
#[test]
fn field_buffer_alone_reaches_every_byte_operation() {
    exercise_byte_operations::<Aes8>(Elem::<Aes8>::from_raw(0x53), Elem::<Aes8>::from_raw(0xCA));
    exercise_byte_operations::<Rs8>(Elem::<Rs8>::from_raw(0x53), Elem::<Rs8>::from_raw(0xCA));
    exercise_byte_operations::<Norm8>(Elem::<Norm8>::from_raw(0x53), Elem::<Norm8>::from_raw(0xCA));
    exercise_byte_operations::<Cant8>(Elem::<Cant8>::from_raw(0x53), Elem::<Cant8>::from_raw(0xCA));
    exercise_byte_operations::<Mersenne31>(
        Elem::<Mersenne31>::from_raw(7),
        Elem::<Mersenne31>::from_raw(11),
    );
    exercise_byte_operations::<Goldilocks>(
        Elem::<Goldilocks>::from_raw(7),
        Elem::<Goldilocks>::from_raw(11),
    );
    exercise_byte_operations::<Residue7>(
        Elem::<Residue7>::from_residue(3).expect("in range"),
        Elem::<Residue7>::from_residue(5).expect("in range"),
    );
    exercise_byte_operations::<ResidueWide>(
        Elem::<ResidueWide>::from_raw(u64::MAX),
        Elem::<ResidueWide>::from_raw(1 << 63),
    );
    // Custom component storage over a custom component base.
    exercise_byte_operations::<Gf49Row>(
        Elem::<Gf49Row>::from_raw([3, 5]),
        Elem::<Gf49Row>::from_raw([6, 2]),
    );
    exercise_byte_operations::<NestedComponentRow>(
        Elem::<NestedComponentRow>::from_raw([[1, 2], [3, 4]]),
        Elem::<NestedComponentRow>::from_raw([[5, 6], [7, 8]]),
    );
    // Every supported packed word width.
    exercise_byte_operations::<FanPaar8Row>(
        Elem::<FanPaar8Row>::from_raw(0xAB),
        Elem::<FanPaar8Row>::from_raw(0xCD),
    );
    exercise_byte_operations::<CustomGf16>(
        Elem::<CustomGf16>::from_raw(0x1B70),
        Elem::<CustomGf16>::from_raw(0x0108),
    );
    exercise_byte_operations::<Gf32>(
        Elem::<Gf32>::from_raw(0x5555_5555),
        Elem::<Gf32>::from_raw(0x0F0F_0F0F),
    );
    exercise_byte_operations::<Gf64>(
        Elem::<Gf64>::from_raw(0x0123_4567_89AB_CDEF),
        Elem::<Gf64>::from_raw(0xFFFF_0000_0000_FFFF),
    );
}

#[test]
fn every_field_row_drives_the_generic_surface() {
    // Binary polynomial presentations at degrees one, two, four, eight.
    exercise_field::<Gf1>(0, 1);
    exercise_field::<Gf1>(1, 1);
    exercise_field::<Poly2>(0x2, 0x1);
    exercise_field::<Poly4>(0x9, 0x5);
    exercise_field::<Aes8>(0x53, 0xCA);
    exercise_field::<Rs8>(0xFF, 0x01);
    // Ordered bases at degrees two, four, and eight.
    exercise_field::<Norm2>(0x1, 0x2);
    exercise_field::<Cant2>(0x1, 0x3);
    exercise_field::<Norm4>(0x7, 0x3);
    exercise_field::<Cant4>(0x7, 0x3);
    exercise_field::<Norm8>(0x53, 0x01);
    exercise_field::<Cant8>(0x53, 0xCA);
    // Shipped Fan-Paar rows at every degree, and the Rijndael rows.
    exercise_field::<FanPaar2Row>(0x2, 0x3);
    exercise_field::<FanPaar4Row>(0x9, 0x5);
    exercise_field::<FanPaar8Row>(0xAB, 0xCD);
    exercise_field::<FanPaar16Row>(0x0108, 0x1B70);
    exercise_field::<FanPaar32Row>(0x5555_5555, 0x0F0F_0F0F);
    exercise_field::<FanPaar64Row>(0x0123_4567_89AB_CDEF, 7);
    exercise_field::<Gf16>(0x0108, 0x1B70);
    exercise_field::<Gf32>(0x5555_5555, 0x0F0F_0F0F);
    exercise_field::<Gf64>(0x0123_4567_89AB_CDEF, 0xFFFF_0000_0000_FFFF);
    // A downstream extension specification over a shipped byte field.
    exercise_field::<CustomGf16>(0x0108, 0x1B70);
    // Named prime rows and the quadratic extension.
    exercise_field::<Mersenne31>(0x5555_5555, 0x71C7_1C71);
    exercise_field::<Goldilocks>(0xFFFF_FFFF_0000_0000, 7);
    exercise_field::<QuadMersenne31>([0x5555_5555, 0x1234_5678], [0x7FFF_FFFF, 0x7FFF_FFFF]);
    // Residue rows across the characteristic range.
    exercise_field::<Residue7>(5, 6);
    exercise_field::<ResiduePrime>(123_456_789, 987_654_321);
    exercise_field::<ResidueWide>(u64::MAX, 1 << 63);
}

#[test]
fn degree_one_rows_are_prime_fields() {
    exercise_prime_field::<Gf1>();
    exercise_prime_field::<Residue7>();
    exercise_prime_field::<ResiduePrime>();
    exercise_prime_field::<ResidueWide>();
    exercise_prime_field::<Mersenne31>();
    exercise_prime_field::<Goldilocks>();
}

#[test]
fn binary_rows_keep_fixed_raw_words_under_generic_presentations() {
    // Generic over byte-width binary fields: `F: BinaryField<Raw = u8> + FieldBuffer`
    // supplies scalar arithmetic, byte encoding, and the `u8` raw word.
    fn exercise_byte_row<F: BinaryField<Raw = u8> + FieldBuffer>(x: u8, y: u8) -> u8 {
        exercise_field::<F>(x, y);
        #[cfg(feature = "alloc")]
        exercise_byte_operations::<F>(Elem::<F>::from_raw(x), Elem::<F>::from_raw(y));
        let zero: u8 = Elem::<F>::ZERO.to_raw();
        assert_eq!(zero, 0);
        let left = Elem::<F>::from_raw(x);
        let right = Elem::<F>::from_raw(y);
        if !right.is_zero() {
            assert_eq!((left * right) * right.inv(), left);
        }
        #[cfg(feature = "alloc")]
        exercise_buffer::<F>(left * right);
        Elem::<F>::ONE.to_raw()
    }
    fn degree_one<F: BinaryField<Raw = u8>>() -> u8 {
        Elem::<F>::ONE.to_raw()
    }
    fn label<F: BinaryField>() -> &'static str {
        F::NAME
    }
    assert_eq!(exercise_byte_row::<Aes8>(0x53, 0xca), 1);
    assert_eq!(exercise_byte_row::<Norm8>(0x53, 0xca), 0xFF);
    assert_eq!(exercise_byte_row::<Cant8>(0x53, 0xca), 1);
    assert_eq!(degree_one::<Gf1>(), 1);
    assert_eq!(Elem::<Gf1>::ONE.to_raw(), 1u8);
    assert_eq!(label::<Aes8>(), "GF(2^8)/0x11B");
    assert!(label::<Cant4>().contains("cantor"));
}

#[cfg(feature = "alloc")]
#[test]
fn wire_format_rows_round_trip() {
    exercise_buffer::<Mersenne31>(Elem::<Mersenne31>::from_raw(0x5555_5555));
    exercise_buffer::<Goldilocks>(Elem::<Goldilocks>::from_raw(7));
    let quad = Elem::<QuadMersenne31>::from_raw([3, 5]);
    exercise_buffer::<QuadMersenne31>(quad);
    byte_rows!(exercise_buffer);
    exercise_buffer::<Residue7>(Elem::<Residue7>::from_residue(6).expect("in range"));
    exercise_buffer::<ResiduePrime>(Elem::<ResiduePrime>::from_raw(123_456_789));
    exercise_buffer::<ResidueWide>(Elem::<ResidueWide>::from_raw(u64::MAX));
}

#[cfg(feature = "alloc")]
#[test]
fn dispatchable_rows_drive_packed_operations() {
    exercise_kernels::<Mersenne31>(Elem::<Mersenne31>::from_raw(7));
    exercise_kernels::<Goldilocks>(Elem::<Goldilocks>::from_raw(7));
    exercise_kernels::<QuadMersenne31>(Elem::<QuadMersenne31>::from_raw([13, 17]));
    byte_rows!(exercise_kernels);
    exercise_kernels::<Residue7>(Elem::<Residue7>::from_residue(3).expect("in range"));
    exercise_kernels::<ResiduePrime>(Elem::<ResiduePrime>::from_raw(123_456_789));
    exercise_kernels::<ResidueWide>(Elem::<ResidueWide>::from_raw(u64::MAX));
}

// ---------------------------------------------------------------------------
// Map constructors from generic and concrete consumers
// ---------------------------------------------------------------------------

/// Generic construction through the public `Field` bound alone: both
/// constructors return `Option<Self>`, and every method works
/// without naming a private proof.
fn exercise_map_constructors<S: Field, T: Field>(value: Elem<S>) -> (Elem<S>, bool) {
    let embedding = Embedding::<S, T>::canonical().expect("canonical embedding exists");
    let lifted = embedding.embed(value);
    let isomorphism = Isomorphism::<S, S>::canonical().expect("canonical isomorphism exists");
    let cycled = isomorphism.unapply(isomorphism.apply(value));
    let identity_composed = isomorphism.then(&isomorphism);
    assert_eq!(identity_composed.apply(value), value);
    (cycled, embedding.contains(lifted))
}

#[test]
fn map_constructors_return_self_from_generic_and_concrete_code() {
    let (cycled, member) = exercise_map_constructors::<Aes8, Gf16>(Elem::<Aes8>::from_raw(0x53));
    assert_eq!(cycled, Elem::<Aes8>::from_raw(0x53));
    assert!(member);
    // Concrete consumers spell the constructed types directly.
    let map: Embedding<Aes8, Gf16> = Embedding::canonical().expect("canonical embedding");
    assert_eq!(map.relative_degree(), 2);
    let iso: Isomorphism<Gf16, Gf16> = Isomorphism::canonical().expect("canonical isomorphism");
    assert_eq!(iso.inverse().inverse().to_images(), iso.to_images());
    let composed = map.then(&iso);
    assert_eq!(
        composed.embed(Elem::<Aes8>::from_raw(0x53)),
        map.embed(Elem::<Aes8>::from_raw(0x53))
    );
    // The image constructor's error type arrives from real data.
    assert!(matches!(
        Embedding::<Aes8, Gf16>::from_images(&[]),
        Err(ImageError::WrongCount { .. })
    ));
}

// Const evaluation of the constructors, arithmetic, and conversions: these
// items are computed during compilation of this test binary.
const RESIDUE_SEVEN_INVERSE: Elem<Residue7> = Elem::<Residue7>::from_raw(2).inv();
const _: () = assert!(RESIDUE_SEVEN_INVERSE.to_raw() == 4);

const RESIDUE_WIDE_SUM: Elem<ResidueWide> =
    Elem::<ResidueWide>::from_raw(u64::MAX).add(Elem::<ResidueWide>::from_raw(1));
const _: () = assert!(RESIDUE_WIDE_SUM.to_raw() == 59);

const RESIDUE_REJECTED: bool = Elem::<Residue7>::const_from_residue(Nat::from_u64(7)).is_err();
const RESIDUE_ACCEPTED: bool = Elem::<Residue7>::const_from_residue(Nat::from_u64(3)).is_ok();
const _: () = assert!(RESIDUE_REJECTED);
const _: () = assert!(RESIDUE_ACCEPTED);

const NAMED_FIELD_INVERSE: Elem<Mersenne31> = Elem::<Mersenne31>::from_raw(2).inv();
const _: () = assert!(NAMED_FIELD_INVERSE.to_raw() == 0x4000_0000);

const FAMILY_ADD: Elem<Residue7> = Elem::<Residue7>::from_raw(6).add(Elem::<Residue7>::from_raw(6));
const _: () = assert!(FAMILY_ADD.to_raw() == 5);

const BINARY_RESIDUE: Option<u8> = match Elem::<Gf1>::const_from_residue(Nat::from_u64(1)) {
    Ok(value) => value.add(value).add(value).to_residue(),
    Err(_) => None,
};
const _: () = assert!(matches!(BINARY_RESIDUE, Some(1)));

#[test]
fn const_contexts_evaluate() {
    // Runtime reads of the compile-time values above. The rejected and
    // accepted conversion results are compile-time checked already.
    assert_eq!(RESIDUE_SEVEN_INVERSE.to_residue(), Some(4));
    assert_eq!(RESIDUE_WIDE_SUM.to_residue(), Some(59));
    assert_eq!(NAMED_FIELD_INVERSE.to_raw(), 0x4000_0000);
    assert_eq!(FAMILY_ADD.to_residue(), Some(5));
}

/// Every shipped binary extension instance with two nonzero raw words.
macro_rules! shipped_binary_instances {
    ($mac:ident) => {
        $mac!(RIJNDAEL16_CONST, Gf16, 0x1B70, 0x0108);
        $mac!(RIJNDAEL32_CONST, Gf32, 0x5555_5555, 0x0F0F_0F0F);
        $mac!(
            RIJNDAEL64_CONST,
            Gf64,
            0x0123_4567_89AB_CDEF,
            0xFFFF_0000_0000_FFFF
        );
        $mac!(FAN_PAAR2_CONST, FanPaar2Row, 0x2, 0x3);
        $mac!(FAN_PAAR4_CONST, FanPaar4Row, 0x9, 0x5);
        $mac!(FAN_PAAR8_CONST, FanPaar8Row, 0xAB, 0xCD);
        $mac!(FAN_PAAR16_CONST, FanPaar16Row, 0x0108, 0x1B70);
        $mac!(FAN_PAAR32_CONST, FanPaar32Row, 0x5555_5555, 0x0F0F_0F0F);
        $mac!(FAN_PAAR64_CONST, FanPaar64Row, 0x0123_4567_89AB_CDEF, 7);
    };
}

/// The inherent const surface of one shipped binary instance, evaluated
/// during compilation: a combined value, the field identities, the byte
/// round trip, and the generator's order.
macro_rules! const_binary_surface {
    ($name:ident, $row:ty, $x:expr, $y:expr) => {
        const $name: Elem<$row> = Elem::<$row>::from_raw($x)
            .mul(Elem::<$row>::from_raw($y))
            .inv()
            .const_pow(Nat::from_u64(3));
        const _: () = {
            let x = Elem::<$row>::from_raw($x);
            let y = Elem::<$row>::from_raw($y);
            assert!(x.mul(x.inv()).is_one());
            assert!(x.div(y).mul(y).to_raw() == x.to_raw());
            assert!(x.add(y).sub(y).to_raw() == x.to_raw());
            assert!(x.neg().add(x).is_zero());
            assert!(x.square().to_raw() == x.mul(x).to_raw());
            assert!(x.canonical().to_raw() == x.to_raw());
            assert!(Elem::<$row>::from_bytes(x.to_bytes()).to_raw() == x.to_raw());
            assert!(
                $name
                    .const_pow(Nat::from_u64(3))
                    .mul(x.mul(y).const_pow(Nat::from_u64(9)))
                    .is_one()
            );
            let generator = Elem::<$row>::GENERATOR;
            let order_m1: u64 = if <$row as Field>::DEGREE == 64 {
                u64::MAX
            } else {
                (1u64 << <$row as Field>::DEGREE) - 1
            };
            assert!(generator.const_pow(Nat::from_u64(order_m1)).is_one());
            assert!(!generator.const_pow(Nat::from_u64(order_m1 / 3)).is_one());
        };
    };
}

shipped_binary_instances!(const_binary_surface);

/// `mul_alpha` multiplies by the level indeterminate: component one set,
/// the word `1 << (N / 2)`.
const _: () = {
    let x8 = Elem::<FanPaar8Row>::from_raw(0xAB);
    assert!(x8.mul_alpha().to_raw() == x8.mul(Elem::<FanPaar8Row>::from_raw(0x10)).to_raw());
    let x16 = Elem::<FanPaar16Row>::from_raw(0x1B70);
    assert!(x16.mul_alpha().to_raw() == x16.mul(Elem::<FanPaar16Row>::from_raw(0x100)).to_raw());
    let x32 = Elem::<FanPaar32Row>::from_raw(0x5555_5555);
    assert!(x32.mul_alpha().to_raw() == x32.mul(Elem::<FanPaar32Row>::from_raw(0x1_0000)).to_raw());
};

/// The wide component form: component zero is the constant term, component
/// one the indeterminate, and the split round-trips.
macro_rules! const_components {
    ($($row:ty, $half:literal;)*) => {$(
        const _: () = {
            type Base = <$row as ExtensionField<2>>::Base;
            let one = Elem::<$row>::from_components([Elem::<Base>::ONE, Elem::<Base>::ZERO]);
            assert!(one.is_one());
            let t = Elem::<$row>::from_components([Elem::<Base>::ZERO, Elem::<Base>::ONE]);
            assert!(t.to_raw() == 1 << $half);
            let x = Elem::<$row>::GENERATOR;
            let [low, high] = x.to_components();
            assert!(Elem::<$row>::from_components([low, high]).to_raw() == x.to_raw());
            assert!(Elem::<$row>::from_components([low, Elem::<Base>::ZERO])
                .add(t.mul(Elem::<$row>::from_components([high, Elem::<Base>::ZERO])))
                .to_raw()
                == x.to_raw());
        };
    )*};
}

const_components!(
    Gf16, 8;
    Gf32, 16;
    Gf64, 32;
    FanPaar16Row, 8;
    FanPaar32Row, 16;
    FanPaar64Row, 32;
);

const QUAD_CONST: Elem<QuadMersenne31> = Elem::<QuadMersenne31>::from_raw([3, 5])
    .mul(Elem::<QuadMersenne31>::from_raw([0x7FFF_FFFE, 12]))
    .inv()
    .const_pow(Nat::from_u64(3));
const _: () = {
    type Q = QuadMersenne31;
    let x = Elem::<Q>::from_raw([3, 5]);
    let y = Elem::<Q>::from_raw([0x7FFF_FFFE, 12]);
    assert!(x.mul(x.inv()).is_one());
    assert!(x.div(y).mul(y).to_raw()[0] == 3 && x.div(y).mul(y).to_raw()[1] == 5);
    assert!(x.add(y).sub(y).to_raw()[1] == 5);
    assert!(x.neg().add(x).is_zero());
    assert!(x.square().to_raw()[0] == x.mul(x).to_raw()[0]);
    assert!(x.canonical().to_raw()[1] == 5);
    assert!(Elem::<Q>::from_bytes(x.to_bytes()).to_raw()[1] == 5);
    assert!(
        QUAD_CONST
            .const_pow(Nat::from_u64(3))
            .mul(x.mul(y).const_pow(Nat::from_u64(9)))
            .is_one()
    );
    // `i^2 = -1`, the conjugate flips the imaginary limb, and the norm is
    // `re^2 + im^2` both directly and as `x * conj(x)`.
    assert!(Elem::<Q>::I.mul(Elem::<Q>::I).add(Elem::<Q>::ONE).is_zero());
    let conjugate = x.conjugate();
    assert!(conjugate.to_raw()[0] == 3 && conjugate.to_raw()[1] == 0x7FFF_FFFF - 5);
    assert!(x.norm().to_raw() == 34);
    let [re, im] = x.mul(conjugate).to_components();
    assert!(re.to_raw() == 34 && im.to_raw() == 0);
    let [re, im] = x.to_components();
    assert!(Elem::<Q>::from_components([re, im]).to_raw()[1] == 5);
    let generator = Elem::<Q>::GENERATOR;
    assert!(
        generator
            .const_pow(Nat::from_u64(0x3FFF_FFFF_0000_0000))
            .is_one()
    );
};

#[test]
fn shipped_instance_const_surface_matches_the_trait_surface() {
    // The compile-time values above, recomputed through the generic trait
    // surface at runtime.
    macro_rules! check {
        ($name:ident, $row:ty, $x:expr, $y:expr) => {
            let x = <Elem<$row> as FieldElem>::from_raw($x);
            let y = <Elem<$row> as FieldElem>::from_raw($y);
            assert_eq!(
                $name,
                FieldElem::pow(FieldElem::inv(x * y), 3),
                "{}",
                <$row as Field>::NAME
            );
        };
    }
    shipped_binary_instances!(check);
    check!(QUAD_CONST, QuadMersenne31, [3, 5], [0x7FFF_FFFE, 12]);
}

/// A raw word is shared with and returned from a worker using only the
/// public `Field` bound, proving both `Sync` and `Send`.
#[cfg(feature = "std")]
fn raw_word_is_thread_safe<F: Field>(value: F::Raw) -> F::Raw {
    std::thread::scope(|scope| scope.spawn(|| value).join().expect("thread"))
}

/// Prepared values carry the same `Send + Sync` guarantee the dispatch
/// contract states for the backend representation.
#[cfg(feature = "std")]
fn prepared_is_thread_safe<F: FieldBuffer>(coeff: Elem<F>) {
    let prepared = ops::Coeff::<F>::new(coeff);
    let shared =
        std::thread::scope(|scope| scope.spawn(|| prepared.value()).join().expect("thread"));
    assert_eq!(shared, coeff);
    let moved = std::thread::spawn(move || prepared.value())
        .join()
        .expect("thread");
    assert_eq!(moved, coeff);
}

#[cfg(feature = "std")]
#[test]
fn raw_and_prepared_words_are_thread_safe() {
    assert_eq!(raw_word_is_thread_safe::<Aes8>(0x53), 0x53);
    assert_eq!(raw_word_is_thread_safe::<Mersenne31>(7), 7);
    assert_eq!(
        raw_word_is_thread_safe::<Gf64>(0x0123_4567_89AB_CDEF),
        0x0123_4567_89AB_CDEF
    );
    assert_eq!(raw_word_is_thread_safe::<QuadMersenne31>([3, 5]), [3, 5]);
    prepared_is_thread_safe::<Mersenne31>(Elem::<Mersenne31>::from_raw(7));
    prepared_is_thread_safe::<Gf64>(Elem::<Gf64>::from_raw(0x0123_4567_89AB_CDEF));
}

#[test]
fn raw_words_are_primitives_of_fixed_width() {
    // Generic code driving raw words as primitives instantiates for every
    // fixed-width row, extension storage included.
    fn xor_raws<F: Field>(a: F::Raw, b: F::Raw) -> F::Raw
    where
        F::Raw: core::ops::BitXor<Output = F::Raw>,
    {
        a ^ b
    }
    assert_eq!(xor_raws::<Aes8>(0xF0, 0x0F), 0xFF);
    assert_eq!(xor_raws::<Gf16>(0x00FF, 0x0F0F), 0x0FF0);
    assert_eq!(xor_raws::<Gf32>(1, 3), 2);
    assert_eq!(xor_raws::<Gf64>(1, 3), 2);
    assert_eq!(xor_raws::<Mersenne31>(0xF0, 0x0F), 0xFF);
    assert_eq!(xor_raws::<Goldilocks>(1, 3), 2);
    assert_eq!(xor_raws::<Residue7>(1, 3), 2);
    assert_eq!(xor_raws::<Residue257>(1, 3), 2);
    assert_eq!(xor_raws::<ResiduePrime>(1, 3), 2);
    assert_eq!(xor_raws::<ResidueWide>(1, 3), 2);

    // Narrowest primitive raw widths, pinned per row.
    const fn width<F: Field>() -> usize {
        size_of::<F::Raw>()
    }
    assert_eq!(width::<Gf1>(), 1);
    assert_eq!(width::<Poly2>(), 1);
    assert_eq!(width::<Poly4>(), 1);
    assert_eq!(width::<Aes8>(), 1);
    assert_eq!(width::<Gf16>(), 2);
    assert_eq!(width::<Gf32>(), 4);
    assert_eq!(width::<Gf64>(), 8);
    assert_eq!(width::<Mersenne31>(), 4);
    assert_eq!(width::<Goldilocks>(), 8);
    assert_eq!(width::<QuadMersenne31>(), 8);
    assert_eq!(width::<Residue7>(), 1);
    assert_eq!(width::<Residue257>(), 2);
    assert_eq!(width::<ResiduePrime>(), 4);
    assert_eq!(width::<ResidueWide>(), 8);
}

#[test]
fn family_generic_code_requires_the_capability() {
    fn doubled<F: Field>(value: Elem<F>) -> Elem<F> {
        value + value
    }
    assert_eq!(doubled(Elem::<Residue7>::from_raw(3)).to_raw(), 6);
    assert_eq!(doubled(Elem::<Gf1>::ONE).to_raw(), 0);
    // u64::MAX reduces to 58; doubling gives 116, still canonical.
    assert_eq!(
        doubled(Elem::<ResidueWide>::from_raw(u64::MAX)).to_raw(),
        116
    );
    assert_eq!(doubled(Elem::<Aes8>::from_raw(0x53)).to_raw(), 0);
}

#[test]
fn residue_conversions_are_uniform_across_presentations() {
    fn same_type<F: Field>(elem: Elem<F>) -> Elem<F> {
        elem
    }
    let a = Elem::<Residue7>::from_raw(5);
    assert_eq!(same_type(a), a);
    assert_eq!(
        a.to_residue(),
        Elem::<Residue7>::from_residue(5)
            .ok()
            .map(Elem::<Residue7>::to_raw)
    );
    let err: RangeError = Elem::<Residue7>::from_residue(7).unwrap_err();
    let _ = err;
}

// ---------------------------------------------------------------------------
// Generic extension rows over every base shape
// ---------------------------------------------------------------------------

/// A generic extension field: `ExtensionField<D> + FieldBuffer` alone reaches
/// component construction and every byte operation.
#[cfg(feature = "alloc")]
fn exercise_generic_extension<F, const D: usize>(base: Elem<F::Base>)
where
    F: ExtensionField<D> + FieldBuffer,
{
    let components = [base; D];
    let value = <F as ExtensionField<D>>::from_components(components);
    let other = value + Elem::<F>::ONE;
    exercise_byte_operations::<F>(value, other);
}

/// Product, inverse, and component round trip shared by every extension row.
fn exercise_extension<F: ExtensionField<D>, const D: usize>(value: Elem<F>, other: Elem<F>) {
    let zero = Elem::<F>::ZERO;
    let one = Elem::<F>::ONE;
    assert_eq!(value * one, value);
    assert_eq!(value * other, other * value);
    assert_eq!(value * value, value.pow(2));
    assert_eq!(value * value.inv(), one);
    assert_eq!(zero.inv(), zero);
    assert_eq!(
        value * (other + one),
        (value * other) + value,
        "{}",
        <F as Field>::NAME
    );
    let components = <F as ExtensionField<D>>::to_components(value);
    assert_eq!(
        <F as ExtensionField<D>>::from_components(components),
        value,
        "{}",
        <F as Field>::NAME
    );
}

/// The indeterminate `t` of an extension row: component one.
fn indeterminate<F: ExtensionField<D>, const D: usize>() -> Elem<F> {
    let mut components = <F as ExtensionField<D>>::to_components(Elem::<F>::ZERO);
    components[1] = Elem::<F::Base>::ONE;
    <F as ExtensionField<D>>::from_components(components)
}

#[test]
fn extension_rows_exercise_arithmetic_and_relations() {
    // Odd characteristic, component storage.
    exercise_extension::<Gf49Row, 2>(
        Elem::<Gf49Row>::from_raw([3, 5]),
        Elem::<Gf49Row>::from_raw([6, 2]),
    );
    let t = indeterminate::<Gf49Row, 2>();
    assert_eq!(t * t, Elem::<Gf49Row>::from_raw([3, 0]));

    exercise_extension::<GoldilocksSquare, 2>(
        Elem::<GoldilocksSquare>::from_raw([0xFFFF_FFFF_0000_0001 - 3, 0x0123_4567_89AB_CDEF]),
        Elem::<GoldilocksSquare>::from_raw([7, 9]),
    );
    let t = indeterminate::<GoldilocksSquare, 2>();
    assert_eq!(t * t, Elem::<GoldilocksSquare>::from_raw([7, 0]));

    exercise_extension::<MersenneCube, 3>(
        Elem::<MersenneCube>::from_raw([5, 9, 2]),
        Elem::<MersenneCube>::from_raw([0x7FFF_FFFE, 1, 0x4000_0000]),
    );
    let t = indeterminate::<MersenneCube, 3>();
    assert_eq!(t * t * t, Elem::<MersenneCube>::from_raw([5, 0, 0]));

    exercise_extension::<BabyBearFourth, 4>(
        Elem::<BabyBearFourth>::from_raw([5, 9, 2, 11]),
        Elem::<BabyBearFourth>::from_raw([1, 2, 3, 4]),
    );
    let t = indeterminate::<BabyBearFourth, 4>();
    assert_eq!(t.pow(4), Elem::<BabyBearFourth>::from_raw([11, 0, 0, 0]));

    exercise_extension::<KoalaBearFourth, 4>(
        Elem::<KoalaBearFourth>::from_raw([1, 2, 3, 4]),
        Elem::<KoalaBearFourth>::from_raw([0x7F00_0000, 7, 7, 7]),
    );
    let t = indeterminate::<KoalaBearFourth, 4>();
    assert_eq!(t.pow(4), Elem::<KoalaBearFourth>::from_raw([3, 0, 0, 0]));

    exercise_extension::<OverCustomMersenne, 2>(
        Elem::<OverCustomMersenne>::from_raw([[1, 2], [3, 4]]),
        Elem::<OverCustomMersenne>::from_raw([[0x7FFF_FFFE, 0], [12, 0x4000_0000]]),
    );
    let t = indeterminate::<OverCustomMersenne, 2>();
    // `t^2 = 2 + i` in base components.
    assert_eq!(
        t * t,
        Elem::<OverCustomMersenne>::from_raw([[2, 1], [0, 0]])
    );
    // The base row inverts through its own relation: `i^2 + 1 = 0`.
    let i = indeterminate::<CustomComplexMersenne, 2>();
    assert_eq!(
        i * i,
        Elem::<CustomComplexMersenne>::from_raw([0x7FFF_FFFE, 0])
    );

    // Over the shipped QuadMersenne31: `t^2 = 2 + i` in the base's own
    // limbs, and the byte form concatenates the base encodings.
    exercise_extension::<OverQuadMersenne, 2>(
        Elem::<OverQuadMersenne>::from_raw([[1, 2], [3, 4]]),
        Elem::<OverQuadMersenne>::from_raw([[0x7FFF_FFFE, 0], [12, 0x4000_0000]]),
    );
    let t = indeterminate::<OverQuadMersenne, 2>();
    assert_eq!(t * t, Elem::<OverQuadMersenne>::from_raw([[2, 1], [0, 0]]));
    assert_eq!(<OverQuadMersenne as FieldBuffer>::BYTES, 16);
    let mut bytes = [0u8; 16];
    FieldBuffer::encode(&mut bytes, t * t);
    assert_eq!(
        FieldBuffer::decode(&bytes),
        Elem::<OverQuadMersenne>::from_raw([[2, 1], [0, 0]])
    );
    assert_eq!(&bytes[..4], &2u32.to_le_bytes());
    assert_eq!(&bytes[4..8], &1u32.to_le_bytes());
    assert_eq!(&bytes[8..], &[0u8; 8]);

    exercise_extension::<WidePrimeSquare, 2>(
        Elem::<WidePrimeSquare>::from_raw([7, 9]),
        Elem::<WidePrimeSquare>::from_raw([0xFFFF_FFFF_FFFF_FFC4, 0xFFFF_FFFF_FFFF_FFC3]),
    );
    let t = indeterminate::<WidePrimeSquare, 2>();
    assert_eq!(t * t, Elem::<WidePrimeSquare>::from_raw([2, 0]));

    // Characteristic two.
    exercise_extension::<AesCubic, 3>(
        Elem::<AesCubic>::from_raw(0x00AB_CDEF),
        Elem::<AesCubic>::from_raw(0x1200_0034),
    );
    let t = indeterminate::<AesCubic, 3>();
    // `t^3 + t + 1 = 0`: the indeterminate occupies bits `[8, 16)`.
    assert!((t * t * t + t + Elem::<AesCubic>::ONE).is_zero());

    exercise_extension::<Degree13, 13>(
        Elem::<Degree13>::from_raw(0x1234),
        Elem::<Degree13>::from_raw(0x1B53),
    );
    let t = indeterminate::<Degree13, 13>();
    // `x^13 + x^4 + x^3 + x + 1 = 0`.
    assert!((t.pow(13) + t.pow(4) + t.pow(3) + t + Elem::<Degree13>::ONE).is_zero());

    exercise_extension::<Gf8Cubic, 3>(
        Elem::<Gf8Cubic>::from_raw(0x5),
        Elem::<Gf8Cubic>::from_raw(0x3),
    );
    let t = indeterminate::<Gf8Cubic, 3>();
    assert!((t * t * t + t + Elem::<Gf8Cubic>::ONE).is_zero());

    exercise_extension::<Gf64OverGf8, 2>(
        Elem::<Gf64OverGf8>::from_raw(0x2A),
        Elem::<Gf64OverGf8>::from_raw(0x15),
    );
    let t = indeterminate::<Gf64OverGf8, 2>();
    // `t^2 + alpha*t + 1 = 0` with `alpha` the base indeterminate (word 2).
    assert!((t * t + t * Elem::<Gf64OverGf8>::from_raw(0x02) + Elem::<Gf64OverGf8>::ONE).is_zero());

    // Ordered-basis bases: the identity is the basis identity word, and
    // arithmetic runs through the basis.
    exercise_extension::<OverNormal, 2>(
        Elem::<OverNormal>::from_raw(0x1B70),
        Elem::<OverNormal>::from_raw(0x0108),
    );
    assert_eq!(
        Elem::<OverNormal>::ONE.to_raw(),
        <OverNormal as ExtensionField<2>>::from_components([
            Elem::<Norm8>::ONE,
            Elem::<Norm8>::ZERO,
        ])
        .to_raw()
    );
    let t = indeterminate::<OverNormal, 2>();
    // `t^2 + word_one * t + word_one = 0` where raw `0x01` in `Norm8` is poly `0x20`.
    let word_one = Elem::<OverNormal>::from_raw(0x0001);
    assert!((t * t + t * word_one + word_one).is_zero());

    exercise_extension::<OverCantor, 2>(
        Elem::<OverCantor>::from_raw(0x1B70),
        Elem::<OverCantor>::from_raw(0x0108),
    );
    assert_eq!(
        Elem::<OverCantor>::ONE.to_raw(),
        <OverCantor as ExtensionField<2>>::from_components([
            Elem::<Cant8>::ONE,
            Elem::<Cant8>::ZERO,
        ])
        .to_raw()
    );
    let t = indeterminate::<OverCantor, 2>();
    // `t^2 + 0xFF*t + 3 = 0` in `Cant8` coordinates.
    assert!(
        (t * t + t * Elem::<OverCantor>::from_raw(0x00FF) + Elem::<OverCantor>::from_raw(0x0003))
            .is_zero()
    );

    // Component-packed GF(4) over GF(2): bit-packed 1-byte wire form, also a `BinaryField`.
    exercise_extension::<Gf4OverGf2, 2>(
        Elem::<Gf4OverGf2>::from_raw([1, 0]),
        Elem::<Gf4OverGf2>::from_raw([0, 1]),
    );
    let t = indeterminate::<Gf4OverGf2, 2>();
    assert!((t * t + t + Elem::<Gf4OverGf2>::ONE).is_zero());
    assert_eq!(<Gf4OverGf2 as FieldBuffer>::BYTES, 1);
    assert_eq!(<Gf4OverGf2 as FieldBuffer>::STORAGE_BITS, 2);
    let mut bytes = [0u8; 1];
    FieldBuffer::encode(&mut bytes, Elem::<Gf4OverGf2>::from_raw([1, 1]));
    assert_eq!(
        FieldBuffer::decode(&bytes),
        Elem::<Gf4OverGf2>::from_raw([1, 1])
    );
    assert_eq!(bytes[0], 0b11);
}

#[cfg(feature = "alloc")]
#[test]
fn generic_extension_rows_reach_every_byte_operation() {
    exercise_generic_extension::<Gf49Row, 2>(Elem::<Residue7>::from_raw(3));
    exercise_generic_extension::<NestedComponentRow, 2>(Elem::<Gf49Row>::from_raw([3, 5]));
    exercise_generic_extension::<CustomComplexMersenne, 2>(Elem::<Mersenne31>::from_raw(7));
    exercise_generic_extension::<OverCustomMersenne, 2>(Elem::<CustomComplexMersenne>::from_raw([
        3, 5,
    ]));
}

#[test]
fn characteristic_two_extension_rows_join_the_binary_capability() {
    // The padded GF(8) and GF(64) rows convert through their coordinate
    // words: component `i` at the bits `[i*B, (i+1)*B)`.
    fn coordinate_word<F: BinaryField>(value: Elem<F>) -> u64 {
        value.to_index().as_nat().limb(0)
    }
    let t = indeterminate::<Gf8Cubic, 3>();
    assert_eq!(coordinate_word(t), 0b010);
    assert_eq!(
        Elem::<Gf8Cubic>::from_index(0b010).map(coordinate_word),
        Ok(0b010)
    );
    assert!(Elem::<Gf8Cubic>::from_index(1 << 3).is_err());
    let u = indeterminate::<Gf64OverGf8, 2>();
    assert_eq!(coordinate_word(u), 0b001_000);
    assert!(Elem::<Gf64OverGf8>::from_index(1 << 6).is_err());
    // The wide rows report their full words.
    assert_eq!(
        coordinate_word(Elem::<OverNormal>::from_raw(0x1B70)),
        0x1B70
    );
    assert_eq!(
        Elem::<OverCantor>::from_index(0x00FF).map(|v| v.to_raw()),
        Ok(0x00FF)
    );
    fn degree<F: BinaryField>(_: Elem<F>) -> u32 {
        F::DEGREE
    }
    assert_eq!(degree(Elem::<Gf8Cubic>::from_raw(0x5)), 3);
    assert_eq!(degree(Elem::<Gf64OverGf8>::from_raw(0x2A)), 6);
    assert_eq!(degree(Elem::<Degree13>::from_raw(0x1234)), 13);
    assert_eq!(degree(Elem::<AesCubic>::from_raw(0x00AB_CDEF)), 24);
    assert_eq!(degree(Elem::<OverNormal>::from_raw(0x1B70)), 16);
}

/// Requirement 22 & 24: unsuffixed integer literals resolve unambiguously
/// on generic and concrete receivers (`pow`, `from_index`, `from_residue`,
/// `from_nat_mod_char`), and generic trait dispatch agrees identically with
/// inherent `const fn` counterparts.
#[test]
fn unsuffixed_literals_and_method_resolution_parity() {
    fn check_generic<F: Field>(x: Elem<F>, y: Elem<F>) {
        // Unsuffixed integer literals on generic `F: Field`.
        let p = x.pow(3);
        assert_eq!(p, x * x * x);
        // Borrowed wide exponents (`&Uint<2>`, `Nat::from_limbs`, `Nat::from_u128`) on generic `F: Field`.
        let exp_u2 = Uint::<2>::from_u128((1u128 << 65) + 5);
        let limbs_exp: [u64; 2] = [5, 2];
        let nat_u128 = Nat::from_u128((1u128 << 65) + 5);
        assert_eq!(x.pow(&exp_u2), x.pow(nat_u128));
        assert_eq!(x.pow(Nat::from_limbs(&limbs_exp)), x.pow(&exp_u2));
        assert_eq!(x.pow(&Uint::<2>::from_u128(3)), p);
        let idx7 = Elem::<F>::from_index(7);
        if let Ok(e7) = idx7 {
            assert_eq!(e7.to_index().as_nat().limb(0), 7);
        }
        let r1 = Elem::<F>::from_residue(1).expect("1 < p");
        assert_eq!(r1, Elem::<F>::ONE);
        let m5 = Elem::<F>::from_nat_mod_char(5);
        assert_eq!(m5, Elem::<F>::from_nat_mod_char(Nat::from_u64(5)));
        let _ = (x + y, x - y, x * y, x / y, -x, x.square(), x.inv());
    }

    macro_rules! check_concrete_parity {
        ($field:ty, $x:expr, $y:expr) => {{
            let x = Elem::<$field>::from_raw($x);
            let y = Elem::<$field>::from_raw($y);
            check_generic::<$field>(x, y);

            // Unsuffixed literals directly on concrete `Elem<F>`.
            assert_eq!(x.pow(3), x.mul(x).mul(x));
            // Borrowed wide exponents directly on concrete `Elem<F>` alongside `const_pow`
            // (verifies inherent `const_pow` never shadows `FieldElem::pow`).
            let exp_u2 = Uint::<2>::from_u128((1u128 << 65) + 5);
            let limbs_exp: [u64; 2] = [5, 2];
            assert_eq!(x.pow(&exp_u2), <Elem<$field> as FieldElem>::pow(x, &exp_u2));
            assert_eq!(x.pow(&exp_u2), x.const_pow(Nat::from(&exp_u2)));
            assert_eq!(
                x.pow(Nat::from_limbs(&limbs_exp)),
                x.const_pow(Nat::from_limbs(&limbs_exp))
            );
            assert_eq!(
                x.pow(Nat::from_u128((1u128 << 65) + 5)),
                x.const_pow(Nat::from_u128((1u128 << 65) + 5))
            );
            assert_eq!(
                Elem::<$field>::from_residue(1).unwrap(),
                Elem::<$field>::ONE
            );
            assert_eq!(
                Elem::<$field>::from_nat_mod_char(5),
                <Elem<$field> as FieldElem>::from_nat_mod_char(5)
            );
            assert_eq!(
                Elem::<$field>::from_index(1).unwrap(),
                <Elem<$field> as FieldElem>::from_index(1).unwrap()
            );

            // Inherent const vs trait dispatch parity.
            assert_eq!(x.add(y), <Elem<$field> as core::ops::Add>::add(x, y));
            assert_eq!(x.sub(y), <Elem<$field> as core::ops::Sub>::sub(x, y));
            assert_eq!(x.neg(), <Elem<$field> as core::ops::Neg>::neg(x));
            assert_eq!(x.mul(y), <Elem<$field> as core::ops::Mul>::mul(x, y));
            assert_eq!(x.div(y), <Elem<$field> as core::ops::Div>::div(x, y));
            assert_eq!(x.square(), <Elem<$field> as FieldElem>::square(x));
            assert_eq!(x.inv(), <Elem<$field> as FieldElem>::inv(x));
            assert_eq!(
                x.const_pow(Nat::from_u64(3)),
                <Elem<$field> as FieldElem>::pow(x, 3)
            );
            assert_eq!(x.is_zero(), <Elem<$field> as FieldElem>::is_zero(x));
            assert_eq!(x.is_one(), <Elem<$field> as FieldElem>::is_one(x));
            assert_eq!(x.to_raw(), <Elem<$field> as FieldElem>::to_raw(x));
            assert_eq!(x.to_index(), <Elem<$field> as FieldElem>::to_index(x));
            assert_eq!(x.to_residue(), <Elem<$field> as FieldElem>::to_residue(x));
        }};
    }

    check_concrete_parity!(Mersenne31, 0x1234_5678, 0x7FFF_FFFE);
    check_concrete_parity!(Goldilocks, 0x1234_5678_9ABC_DEF0, 0xFFFF_FFFF_0000_0000);
    check_concrete_parity!(Residue7, 3, 5);
    check_concrete_parity!(ResidueWide, u64::MAX, 1 << 63);
    check_concrete_parity!(Gf1, 1, 0);
    check_concrete_parity!(Aes8, 0x53, 0xCA);
    check_concrete_parity!(Rs8, 0x53, 0xCA);
    check_concrete_parity!(Rijndael16, 0x1B70, 0x0108);
    check_concrete_parity!(Rijndael32, 0x5555_5555, 0x0F0F_0F0F);
    check_concrete_parity!(Rijndael64, 0x0123_4567_89AB_CDEF, 0xFFFF_0000_0000_FFFF);
    check_concrete_parity!(FanPaar16, 0x1B70, 0x0108);
    check_concrete_parity!(FanPaar32, 0x5555_5555, 0x0F0F_0F0F);
    check_concrete_parity!(FanPaar64, 0x0123_4567_89AB_CDEF, 7);
    check_concrete_parity!(QuadMersenne31, [3, 5], [0x7FFF_FFFE, 12]);
}

#[path = "compile_pass/extension_dense_relations.rs"]
mod extension_dense_relations;

#[test]
fn dense_extension_relations_validate_under_default_lints() {
    extension_dense_relations::exercise();
}

#[path = "compile_pass/binary_degree64.rs"]
mod binary_degree64;

#[test]
fn binary_degree64_relations_support_bulk_arithmetic() {
    binary_degree64::exercise();
}
