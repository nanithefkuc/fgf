// Toolchain-drift lint (not in the MSRV); see `src/lib.rs`.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
use fgf::binary::{AES, BinaryField, RS};
use fgf::binary::{Cantor, FanPaar2, FanPaar4, Normal, Polynomial};
use fgf::binary::{Rijndael16, Rijndael64};
use fgf::extension::{Components, Extension, ExtensionSpec, Packed, QuadMersenne31, Relation};
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField, ops};

type Gf16 = fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;
type Gf32 = fgf::FiniteField<2, 32, fgf::extension::Extension<fgf::binary::Rijndael32, 2>>;
type Gf64 = fgf::FiniteField<2, 64, fgf::extension::Extension<fgf::binary::Rijndael64, 2>>;
type Flat4 = FiniteField<2, 4, Polynomial<0x13>>;
type Flat12 = FiniteField<2, 12, Polynomial<0x1009>>;
type Flat13 = FiniteField<2, 13, Polynomial<0x201B>>;
type Flat24 = FiniteField<2, 24, Polynomial<{ (1u128 << 24) | 0x1B }>>;
type Flat32 = FiniteField<2, 32, Polynomial<{ (1u128 << 32) | 0xC5 }>>;
type Flat64 = FiniteField<2, 64, Polynomial<{ (1u128 << 64) | 0x1B }>>;
type Flat2 = FiniteField<2, 2, Polynomial<0x7>>;
type Flat16 = FiniteField<2, 16, Polynomial<{ (1 << 16) | 0x2D }>>;

type FanPaar8Field = fgf::FiniteField<2, 8, fgf::extension::Extension<fgf::binary::FanPaar8, 2>>;
type FanPaar16Field = fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::FanPaar16, 2>>;
type FanPaar32Field = fgf::FiniteField<2, 32, fgf::extension::Extension<fgf::binary::FanPaar32, 2>>;
type FanPaar64Field = fgf::FiniteField<2, 64, fgf::extension::Extension<fgf::binary::FanPaar64, 2>>;

type ResidueU8 = FiniteField<101, 1, Residue>;
type ResidueU16 = FiniteField<65_521, 1, Residue>;
type ResidueU32 = FiniteField<1_000_000_007, 1, Residue>;
type ResidueU64 = FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>;
type MersenneResidue = FiniteField<0x7fff_ffff, 1, Residue>;
type GoldilocksResidue = FiniteField<0xffff_ffff_0000_0001, 1, Residue>;

#[derive(Clone, Copy)]
struct GoldilocksSquaredSpec;
impl ExtensionSpec<2> for GoldilocksSquaredSpec {
    type Base = Goldilocks;
    type Storage = Components;
    const NAME: &'static str = "GF(goldilocks^2)";
    const RELATION: Relation = Relation::from_coordinates(&[7, 0]);
}
type GoldilocksSquared = FiniteField<0xFFFF_FFFF_0000_0001, 2, Extension<GoldilocksSquaredSpec, 2>>;

use crate::fixtures::noise_odd_seed as noise;

macro_rules! each_field {
    ($helper:ident, $($field:ty),+ $(,)?) => { $( $helper::<$field>(); )+ };
}

macro_rules! every_gf8_field {
    ($sweep:ident) => {
        $sweep::<AES>();
        $sweep::<RS>();
        $sweep::<0x12D>();
        $sweep::<0x187>();
    };
}

// Sweep shapes

#[cfg(not(miri))]
const LENGTHS: [usize; 12] = [0, 2, 8, 16, 18, 32, 34, 64, 66, 128, 254, 1024];
#[cfg(miri)]
const LENGTHS: [usize; 4] = [0, 2, 8, 18];

#[cfg(not(miri))]
const SINGLE_ROW_ELEMS: [usize; 17] =
    [0, 1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 1024];
#[cfg(miri)]
const SINGLE_ROW_ELEMS: [usize; 5] = [0, 1, 2, 8, 17];

#[cfg(not(miri))]
const RL_ELEMS: [usize; 6] = [1, 16, 33, 64, 100, 512];
#[cfg(miri)]
const RL_ELEMS: [usize; 2] = [1, 33];

#[cfg(not(miri))]
const MATRIX_NROWS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];
#[cfg(miri)]
const MATRIX_NROWS: [usize; 3] = [1, 2, 5];
#[cfg(not(miri))]
const MATRIX_NTERMS: [usize; 4] = [0, 1, 2, 5];
#[cfg(miri)]
const MATRIX_NTERMS: [usize; 3] = [0, 1, 2];

#[cfg(not(miri))]
const SCATTER_NROWS: [usize; 8] = [1, 2, 3, 4, 5, 7, 8, 9];
#[cfg(miri)]
const SCATTER_NROWS: [usize; 3] = [1, 4, 9];

#[cfg(not(miri))]
const ROW_LEN_ELEMS: [usize; 12] = [3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 1024];
#[cfg(miri)]
const ROW_LEN_ELEMS: [usize; 4] = [3, 8, 9, 16];

#[cfg(not(miri))]
const ROW_COUNTS: [usize; 9] = [0, 1, 2, 3, 4, 5, 7, 8, 9];
#[cfg(miri)]
const ROW_COUNTS: [usize; 4] = [0, 1, 4, 5];

#[cfg(not(miri))]
const GATHER_DST_BYTES: [usize; 9] = [0, 8, 16, 31, 32, 64, 96, 256, 320];
#[cfg(miri)]
const GATHER_DST_BYTES: [usize; 4] = [0, 8, 10, 32];

#[cfg(not(miri))]
const FALLBACK_ELEMS: [usize; 14] = [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4103];
#[cfg(miri)]
const FALLBACK_ELEMS: [usize; 4] = [1, 15, 17, 33];

#[cfg(not(miri))]
const FALLBACK_ROW_ELEMS: [usize; 7] = [1, 15, 16, 17, 63, 64, 65];
#[cfg(miri)]
const FALLBACK_ROW_ELEMS: [usize; 3] = [1, 15, 17];

const BULK_DOT_ELEMS: [usize; 8] = [0, 1, 2, 3, 17, 33, 257, 1025];
const INV_DIV_ELEMS: [usize; 9] = [0, 1, 2, 3, 17, 63, 64, 65, 257];
const ALIAS_LANES: [usize; 8] = [1, 7, 8, 9, 16, 17, 64, 65];

#[cfg(not(miri))]
const M31_LENS: [usize; 12] = [0, 4, 8, 16, 20, 32, 36, 64, 68, 128, 256, 1020];
#[cfg(miri)]
const M31_LENS: [usize; 4] = [0, 4, 20, 36];
#[cfg(not(miri))]
const GLD_LENS: [usize; 11] = [0, 8, 16, 24, 32, 40, 64, 72, 128, 256, 1024];
#[cfg(miri)]
const GLD_LENS: [usize; 5] = [0, 8, 16, 24, 40];
#[cfg(not(miri))]
const QM_LENS: [usize; 12] = [0, 8, 16, 24, 32, 40, 64, 72, 128, 256, 512, 1016];
#[cfg(miri)]
const QM_LENS: [usize; 5] = [0, 8, 16, 24, 40];

const GF8_MIRI_COEFFS: [u8; 4] = [0x00, 0x01, 0x53, 0xFF];

// Shared oracles and helpers

fn oracle_mul_add<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d).add(F::decode(s).mul(coeff)));
    }
}

fn oracle_mul_into<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(s).mul(coeff));
    }
}

fn oracle_mul_into_scatter<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
        oracle_mul_into::<F>(row, coeff, src);
    }
}

fn oracle_add_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d).add(F::decode(s)));
    }
}

fn oracle_sub_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d).sub(F::decode(s)));
    }
}

fn oracle_mul_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d).mul(coeff));
    }
}

fn oracle_mul_elementwise<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x).mul(F::decode(y)));
    }
}

fn oracle_sub_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x).sub(F::decode(y)));
    }
}

fn oracle_add_scalar<F: FieldBuffer>(dst: &mut [u8], value: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d).add(value));
    }
}

fn oracle_sub_scalar<F: FieldBuffer>(dst: &mut [u8], value: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d).sub(value));
    }
}

fn oracle_add_assign_rows<F: FieldBuffer>(dst: &mut [u8], row_len: usize, src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(row_len).zip(src.chunks_exact(row_len)) {
        for (de, se) in d.chunks_exact_mut(F::BYTES).zip(s.chunks_exact(F::BYTES)) {
            F::encode(de, F::decode(de).add(F::decode(se)));
        }
    }
}

fn oracle_sub_assign_rows<F: FieldBuffer>(dst: &mut [u8], row_len: usize, src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(row_len).zip(src.chunks_exact(row_len)) {
        for (de, se) in d.chunks_exact_mut(F::BYTES).zip(s.chunks_exact(F::BYTES)) {
            F::encode(de, F::decode(de).sub(F::decode(se)));
        }
    }
}

fn oracle_add_gather_offsets<F: FieldBuffer>(dst: &mut [u8], region: &[u8], offsets: &[u32]) {
    let live = dst.len();
    for &start in offsets {
        let start = start as usize;
        for (de, se) in dst
            .chunks_exact_mut(F::BYTES)
            .zip(region[start..start + live].chunks_exact(F::BYTES))
        {
            F::encode(de, F::decode(de).add(F::decode(se)));
        }
    }
}

fn oracle_dot_product<F: FieldBuffer>(a: &[u8], b: &[u8]) -> Elem<F> {
    let mut acc = Elem::<F>::ZERO;
    for (x, y) in a.chunks_exact(F::BYTES).zip(b.chunks_exact(F::BYTES)) {
        acc = acc.add(F::decode(x).mul(F::decode(y)));
    }
    acc
}

fn oracle_inv_into<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(s).inv());
    }
}

fn oracle_div_elementwise<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x).div(F::decode(y)));
    }
}

fn canon<F: FieldBuffer>(buf: &mut [u8]) {
    let zero = vec![0u8; buf.len()];
    oracle_add_assign::<F>(buf, &zero);
}

fn pattern_elem<F: FieldBuffer>(byte: u8) -> Elem<F> {
    let mut bytes = [0u8; 8];
    bytes.fill(byte);
    F::decode(&bytes[..F::BYTES])
}

fn sweep_coeff<F: FieldBuffer>(k: u64, seed: u64) -> Elem<F> {
    match k {
        0 => Elem::<F>::ZERO,
        1 => Elem::<F>::ONE,
        _ => {
            let span = F::ORDER - 3;
            if span == 0 {
                return Elem::<F>::ONE;
            }
            let index =
                2 + (u128::from(seed) ^ u128::from(k).wrapping_mul(0x9E37_79B9_7F4A_7C15)) % span;
            Elem::<F>::from_index(index).expect("index below the order")
        }
    }
}

fn sweep_coeffs<F: FieldBuffer>(count: usize, seed: u64) -> Vec<Elem<F>> {
    (0..count as u64 + 2)
        .map(|k| sweep_coeff::<F>(k, seed))
        .collect()
}

fn seed_for<F: FieldBuffer>(base: u64) -> u64 {
    base.wrapping_mul(0x1000_003B)
        .wrapping_add(F::NAME.as_bytes().iter().fold(0u64, |acc, b| {
            acc.wrapping_mul(0x0001_F35D).wrapping_add(u64::from(*b))
        }))
}

fn rejects_untouched(dst: &[u8], needle: &str, op: impl FnOnce(&mut [u8])) {
    let mut got = dst.to_vec();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op(&mut got)));
    let payload = outcome.expect_err("invalid geometry must panic");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default();
    assert!(
        message.contains(needle),
        "`{needle}` missing from panic: {message}"
    );
    assert_eq!(got, dst, "{needle}: destination untouched");
}

fn m31(v: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(v)
}
fn gld(v: u64) -> Elem<Goldilocks> {
    Elem::<Goldilocks>::from_raw(v)
}
fn qm(re: u32, im: u32) -> Elem<QuadMersenne31> {
    Elem::<QuadMersenne31>::from_raw([re, im])
}

// Single-row operations: mul_add, mul_into, mul_assign, add/sub assign,
// elementwise products, and broadcast add/sub scalar

fn check_single_row_ops<F: FieldBuffer>(len: usize, coeffs: &[Elem<F>], seed: u64) {
    let tag = F::NAME;
    let mut src = noise(len, seed);
    canon::<F>(&mut src);
    for lane in src.chunks_exact_mut(F::BYTES).skip(1).step_by(3) {
        lane.fill(0);
    }
    let mut dst0 = noise(len, seed + 1);
    canon::<F>(&mut dst0);
    let mut other = noise(len, seed + 2);
    canon::<F>(&mut other);

    // add_assign / sub_assign, plus their round trip.
    let mut got = dst0.clone();
    let mut want = dst0.clone();
    ops::add_assign::<F>(&mut got, &src);
    oracle_add_assign::<F>(&mut want, &src);
    assert_eq!(got, want, "{tag}: add_assign at {len}");

    let mut got = dst0.clone();
    let mut want = dst0.clone();
    ops::sub_assign::<F>(&mut got, &src);
    oracle_sub_assign::<F>(&mut want, &src);
    assert_eq!(got, want, "{tag}: sub_assign at {len}");

    let mut rt = dst0.clone();
    ops::add_assign::<F>(&mut rt, &src);
    ops::sub_assign::<F>(&mut rt, &src);
    assert_eq!(rt, dst0, "{tag}: add then sub restores the addend at {len}");

    // mul_elementwise: both operands vary per lane; then the in-place form.
    let mut got = vec![0u8; len];
    let mut want = vec![0u8; len];
    ops::mul_elementwise_into::<F>(&mut got, &src, &other);
    oracle_mul_elementwise::<F>(&mut want, &src, &other);
    assert_eq!(got, want, "{tag}: mul_elementwise at {len}");

    let mut got = dst0.clone();
    ops::mul_elementwise_assign::<F>(&mut got, &src);
    let mut want = vec![0u8; len];
    oracle_mul_elementwise::<F>(&mut want, &dst0, &src);
    assert_eq!(got, want, "{tag}: mul_elementwise_assign at {len}");

    assert_eq!(
        ops::dot_product::<F>(&src, &other),
        oracle_dot_product::<F>(&src, &other),
        "{tag}: dot_product at {len}"
    );

    for &coeff in coeffs {
        // Accumulate, raw and prepared.
        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::mul_add::<F>(&mut got, coeff, &src);
        oracle_mul_add::<F>(&mut want, coeff, &src);
        assert_eq!(got, want, "{tag}: mul_add at {len} coeff {coeff:?}");
        let prepared = ops::Coeff::<F>::new(coeff);
        let mut got = dst0.clone();
        ops::mul_add_with::<F>(&mut got, &prepared, &src);
        assert_eq!(got, want, "{tag}: mul_add_with at {len} coeff {coeff:?}");

        // Overwrite and in-place scale agree with zero + coeff * src.
        let mut want = vec![0u8; len];
        oracle_mul_add::<F>(&mut want, coeff, &src);
        let mut into = vec![0xaa; len];
        ops::mul_into::<F>(&mut into, coeff, &src);
        let mut assign = src.clone();
        ops::mul_assign::<F>(&mut assign, coeff);
        assert_eq!(into, want, "{tag}: mul_into at {len} coeff {coeff:?}");
        assert_eq!(assign, want, "{tag}: mul_assign at {len} coeff {coeff:?}");
        let prepared = ops::Coeff::<F>::new(coeff);
        let mut got = vec![0xff; len];
        ops::mul_into_with::<F>(&mut got, &prepared, &src);
        assert_eq!(got, want, "{tag}: mul_into_with at {len} coeff {coeff:?}");
        let mut got = dst0.clone();
        ops::mul_assign_with::<F>(&mut got, &prepared);
        let mut want = dst0.clone();
        oracle_mul_assign::<F>(&mut want, coeff);
        assert_eq!(got, want, "{tag}: mul_assign_with at {len} coeff {coeff:?}");

        // Broadcast add/sub scalar.
        let mut got = dst0.clone();
        ops::add_assign_scalar::<F>(&mut got, coeff);
        let mut want = dst0.clone();
        oracle_add_scalar::<F>(&mut want, coeff);
        assert_eq!(
            got, want,
            "{tag}: add_assign_scalar at {len} coeff {coeff:?}"
        );

        let mut got = dst0.clone();
        ops::sub_assign_scalar::<F>(&mut got, coeff);
        let mut want = dst0.clone();
        oracle_sub_scalar::<F>(&mut want, coeff);
        assert_eq!(
            got, want,
            "{tag}: sub_assign_scalar at {len} coeff {coeff:?}"
        );
    }
}

fn sweep_single_row_ops<F: FieldBuffer>(ncoeffs: usize, seed: u64) {
    let coeffs = sweep_coeffs::<F>(ncoeffs, seed_for::<F>(seed));
    for &elems in &SINGLE_ROW_ELEMS {
        check_single_row_ops::<F>(
            elems * F::BYTES,
            &coeffs,
            seed_for::<F>(seed) ^ elems as u64,
        );
    }
}

#[test]
fn gf8_row_ops_match_oracle() {
    // The full 256-value coefficient sweep for each flat GF(2^8) field: the
    // nibble tables, the zero/unit shortcuts, and the extreme values at
    // every lane-boundary length.
    fn row_ops_for<const POLY: u128>() {
        for len in LENGTHS {
            let src = noise(len, 0xa1);
            for raw in 0..=u8::MAX {
                if cfg!(miri) && !GF8_MIRI_COEFFS.contains(&raw) {
                    continue;
                }
                let coeff = Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(raw);
                let mut got = noise(len, 0xb2);
                let mut want = got.clone();
                ops::mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, coeff, &src);
                oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, &src);
                assert_eq!(got, want, "mul_add len {len}, coeff {coeff:?}");

                let mut want = vec![0u8; len];
                oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, &src);
                let mut into = vec![0xaa; len];
                ops::mul_into::<FiniteField<2, 8, Polynomial<POLY>>>(&mut into, coeff, &src);
                let mut assign = src.clone();
                ops::mul_assign::<FiniteField<2, 8, Polynomial<POLY>>>(&mut assign, coeff);
                assert_eq!(into, want, "mul_into len {len} coeff {coeff:?}");
                assert_eq!(assign, want, "mul_assign len {len} coeff {coeff:?}");
            }
        }
    }
    every_gf8_field!(row_ops_for);
}

#[test]
fn gf8_mul_add_alignment_and_crossover() {
    fn check<const POLY: u128>() {
        // Lane, tile, and v4x routing boundaries, including the reported
        // short row. Every destination cache-line offset is represented.
        #[cfg(not(miri))]
        let lengths = [
            0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
            1023, 1024, 1025, 2047, 2048, 2049,
        ];
        #[cfg(miri)]
        let lengths = [0, 1, 15, 16, 17, 31, 32, 33];
        for len in lengths {
            for offset in 0..64 {
                let src = noise(len + 128, 0x2201);
                let src_start = src.as_ptr().align_offset(64) + (offset * 17 + 13) % 64;
                let src = &src[src_start..src_start + len];
                let initial = noise(len + 128, 0x2203);
                for raw in [0, 1, 0x53, 0xff] {
                    let coeff = Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(raw);
                    let prepared = ops::Coeff::<FiniteField<2, 8, Polynomial<POLY>>>::new(coeff);
                    for use_prepared in [false, true] {
                        let mut got = initial.clone();
                        let start = got.as_ptr().align_offset(64) + offset;
                        let mut want = got.clone();
                        oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(
                            &mut want[start..start + len],
                            coeff,
                            src,
                        );
                        if use_prepared {
                            ops::mul_add_with::<FiniteField<2, 8, Polynomial<POLY>>>(
                                &mut got[start..start + len],
                                &prepared,
                                src,
                            );
                        } else {
                            ops::mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(
                                &mut got[start..start + len],
                                coeff,
                                src,
                            );
                        }
                        assert_eq!(
                            got, want,
                            "poly {POLY:#x}, len {len}, offset {offset}, coeff {raw}, prepared {use_prepared}"
                        );
                    }
                }
            }
        }
    }
    every_gf8_field!(check);
}

#[test]
fn tower_row_ops_match_oracle() {
    sweep_single_row_ops::<Gf16>(8, 0x2101);
    sweep_single_row_ops::<Gf32>(6, 0x2102);
    sweep_single_row_ops::<Gf64>(6, 0x2103);
    sweep_single_row_ops::<FanPaar8Field>(6, 0x2104);
    sweep_single_row_ops::<FanPaar16Field>(6, 0x2105);
    sweep_single_row_ops::<FanPaar32Field>(6, 0x2106);
    sweep_single_row_ops::<FanPaar64Field>(6, 0x2107);
    // Flat polynomial rows of every storage width, including padded degrees
    // whose lanes carry noncanonical high bits through the raw operations.
    sweep_single_row_ops::<Flat16>(6, 0x2108);
    sweep_single_row_ops::<Flat32>(6, 0x2109);
    sweep_single_row_ops::<Flat64>(6, 0x210a);
}

#[test]
fn prime_row_ops_match_oracle() {
    // Non-canonical representatives exercise the reduction paths alongside
    // the zero/one short-circuits; under Miri only the contract-sensitive
    // ones run.
    #[cfg(not(miri))]
    let m31_coeffs = [
        m31(0),
        m31(1),
        m31(2),
        m31(7),
        m31(0x5555_5555),
        m31(0x7FFF_FFFE),
        m31(0x7FFF_FFFF), // non-canonical zero
        m31(0xFFFF_FFFF), // non-canonical one
    ];
    #[cfg(miri)]
    let m31_coeffs = [m31(0), m31(1), m31(0x5555_5555), m31(0xFFFF_FFFF)];
    for &len in &M31_LENS {
        check_single_row_ops::<Mersenne31>(len, &m31_coeffs, 0x210b);
    }

    // Goldilocks: the modular-fold path duplicates Mersenne31's with a
    // wider lane.
    let gld_coeffs = [
        gld(0),
        gld(1),
        gld(2),
        gld(7),
        gld(0x5555_5555_5555_5555),
        gld(0xFFFF_FFFF_0000_0000),
        gld(0xFFFF_FFFF_0000_0001), // non-canonical zero
        gld(u64::MAX),              // non-canonical
    ];
    for &len in &GLD_LENS {
        check_single_row_ops::<Goldilocks>(len, &gld_coeffs, 0x210c);
    }

    // QuadMersenne31.
    let qm_coeffs = [
        qm(0, 0),
        qm(1, 0),
        qm(0, 1), // i
        qm(2, 7),
        qm(0x5555_5555, 0x1234_5678),
        qm(0x7FFF_FFFE, 0x7FFF_FFFF), // non-canonical zero in im
        qm(0xFFFF_FFFF, 0x8000_0000), // non-canonical limbs
    ];
    for &len in &QM_LENS {
        check_single_row_ops::<QuadMersenne31>(len, &qm_coeffs, 0x210d);
    }
}

#[test]
fn shortcut_dispositions() {
    let src = noise(300, 0xe5);
    let original = noise(300, 0xf6);
    let mut buffer = original.clone();
    let c8 = Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x8d);
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(&mut buffer, c8, &src);
    assert_ne!(buffer, original, "coefficient had no effect");
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(&mut buffer, c8, &src);
    assert_eq!(buffer, original);
    let mut buffer = original.clone();
    let c = Elem::<Gf16>::from_raw(0x57a3);
    ops::mul_assign::<Gf16>(&mut buffer, c);
    ops::mul_assign::<Gf16>(&mut buffer, c.inv());
    assert_eq!(buffer, original);

    type F = FiniteField<2, 8, Polynomial<AES>>;
    let len = 96;
    let src = noise(len, 0xf0);
    let original = noise(len, 0x0f);
    let mut buffer = original.clone();
    ops::mul_add::<F>(&mut buffer, Elem::<F>::ZERO, &src);
    assert_eq!(buffer, original, "zero coefficient must be a no-op");
    let mut buffer = original.clone();
    ops::mul_add::<F>(&mut buffer, Elem::<F>::ONE, &src);
    let want: Vec<u8> = original.iter().zip(&src).map(|(a, b)| a ^ b).collect();
    assert_eq!(buffer, want, "unit coefficient must be plain XOR");
    let mut buffer = original.clone();
    ops::mul_assign::<Gf16>(&mut buffer, Elem::<Gf16>::ZERO);
    assert!(buffer.iter().all(|&b| b == 0), "scaling by zero must clear");
}

// Scatter, gather, and matrix: every multi-row shape agrees with repeated
// single-row operations. Blocking is an optimization, not a semantic.

fn row_coeff<F: FieldBuffer>(j: usize, seed: u64) -> Elem<F> {
    sweep_coeff::<F>(j as u64, seed_for::<F>(seed))
}

fn check_scatter_forms<F: FieldBuffer>(row_lens: &[usize], seed: u64) {
    let s = seed_for::<F>(seed);
    for &row_len in row_lens {
        for &nrows in &SCATTER_NROWS {
            let mut src = noise(row_len, s ^ row_len as u64);
            canon::<F>(&mut src);
            let coeffs: Vec<Elem<F>> = (0..nrows).map(|j| row_coeff::<F>(j, seed)).collect();

            let mut got = noise(row_len * nrows, s.wrapping_add(1));
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                oracle_mul_add::<F>(row, coeff, &src);
            }
            assert_eq!(got, want, "scatter row_len {row_len}, nrows {nrows}");

            let mut got = noise(row_len * nrows, s.wrapping_add(2));
            let mut want = got.clone();
            ops::mul_into_scatter::<F>(&mut got, row_len, &coeffs, &src);
            oracle_mul_into_scatter::<F>(&mut want, row_len, &coeffs, &src);
            assert_eq!(
                got, want,
                "mul_into_scatter row_len {row_len}, nrows {nrows}"
            );
        }
    }
}

#[test]
fn scatter_matches_repeated_mul_add() {
    const GF8_LENS: [usize; 9] = [1, 15, 16, 31, 32, 33, 64, 129, 512];
    const TOWER_LENS: [usize; 8] = [2, 16, 30, 32, 34, 64, 130, 512];
    fn gf8<const POLY: u128>() {
        check_scatter_forms::<FiniteField<2, 8, Polynomial<POLY>>>(&GF8_LENS, 0x2201);
    }
    every_gf8_field!(gf8);
    check_scatter_forms::<Gf16>(&TOWER_LENS, 0x2202);
    check_scatter_forms::<Gf32>(&[4, 64, 512], 0x2203);
    check_scatter_forms::<Gf64>(&[8, 64, 512], 0x2204);
    check_scatter_forms::<FanPaar8Field>(&GF8_LENS, 0x2205);
    check_scatter_forms::<FanPaar16Field>(&TOWER_LENS, 0x2206);
    check_scatter_forms::<Mersenne31>(&[16, 64, 128], 0x2207);
    check_scatter_forms::<Goldilocks>(&[24, 64, 128], 0x2208);
}

#[test]
fn mul_into_scatter_shortcuts_and_empty() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let row_len = 32;
    let src = noise(row_len, 0x1234);
    let coeffs = [Elem::<F>::ZERO, Elem::<F>::ONE, Elem::<F>::from_raw(0x53)];
    let mut got = vec![0xa5u8; row_len * coeffs.len()];
    let mut want = vec![0xa5u8; row_len * coeffs.len()];
    ops::mul_into_scatter::<F>(&mut got, row_len, &coeffs, &src);
    oracle_mul_into_scatter::<F>(&mut want, row_len, &coeffs, &src);
    assert_eq!(got, want);
    assert_eq!(&got[..row_len], &vec![0u8; row_len]);
    assert_eq!(&got[row_len..2 * row_len], &src);

    let coeffs = [Elem::<F>::from_raw(0x53); 3];
    let mut rows = [0xa5u8; 8];
    ops::mul_into_scatter::<F>(&mut rows, 0, &coeffs, &[]);
    assert_eq!(rows, [0xa5; 8]);
    let mut empty: [u8; 0] = [];
    ops::mul_into_scatter::<F>(&mut empty, 8, &[], &[0u8; 8]);
}

#[test]
#[should_panic]
fn mul_into_scatter_rejects_wrong_row_count() {
    let mut rows = [0u8; 30];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 4];
    ops::mul_into_scatter::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 8, &coeffs, &[0u8; 8]);
}

fn check_matrix<F: FieldBuffer>(seed: u64) {
    for &rl_elems in &RL_ELEMS {
        let row_len = rl_elems * F::BYTES;
        for &nrows in &MATRIX_NROWS {
            for &nterms in &MATRIX_NTERMS {
                let s = seed_for::<F>(seed);
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| {
                        let mut src = noise(row_len, s + 0x100 + t as u64);
                        canon::<F>(&mut src);
                        src
                    })
                    .collect();
                let coeff_sets: Vec<Vec<Elem<F>>> = (0..nterms)
                    .map(|t| {
                        (0..nrows)
                            .map(|j| row_coeff::<F>(t * 31 + j, seed + t as u64))
                            .collect()
                    })
                    .collect();
                let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();

                let mut got = noise(row_len * nrows, s.wrapping_add(2));
                canon::<F>(&mut got);
                let mut want = got.clone();
                ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                        oracle_mul_add::<F>(row, coeff, src);
                    }
                }
                assert_eq!(
                    got, want,
                    "matrix rl={row_len} nrows={nrows} nterms={nterms}"
                );
            }
        }
    }
}

#[test]
fn matrix_matches_repeated_scatter() {
    fn gf8<const POLY: u128>() {
        check_matrix::<FiniteField<2, 8, Polynomial<POLY>>>(0x2301);
    }
    every_gf8_field!(gf8);
    check_matrix::<Gf16>(0x2302);
    check_matrix::<Gf32>(0x2303);
    check_matrix::<Gf64>(0x2304);
    check_matrix::<FanPaar8Field>(0x2305);
    check_matrix::<FanPaar16Field>(0x2306);
    check_matrix::<Mersenne31>(0x2307);

    type F = FiniteField<2, 8, Polynomial<AES>>;
    let row_len = 64;
    let mut buffer = noise(row_len * 8, 0xcc);
    let untouched = buffer[row_len * 3..].to_vec();
    let src = noise(row_len, 0xdd);
    let coeffs = [
        Elem::<F>::from_raw(2),
        Elem::<F>::from_raw(3),
        Elem::<F>::from_raw(4),
    ];
    ops::mul_add_matrix::<F>(&mut buffer, row_len, 3, &[(&coeffs, &src)]);
    assert_eq!(&buffer[row_len * 3..], &untouched[..]);
}

#[cfg(feature = "alloc")]
fn check_matrix_wide_term_counts<F: FieldBuffer>(seed: u64) {
    for &rl_elems in &[16usize, 33] {
        let row_len = rl_elems * F::BYTES;
        for &nrows in &[1usize, 4] {
            for &nterms in &[32usize, 65] {
                let s = seed_for::<F>(seed);
                // One noise stream for every (term, row) coefficient: seeding
                // per term from adjacent seeds repeats coefficient bytes,
                // and repeated coefficients cancel in a characteristic-two
                // sum, which can hide a dropped pass.
                let coefficients = noise(nterms * nrows * F::BYTES, s + 0x200);
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| {
                        let mut src = noise(row_len, s + 0x100 + t as u64 * 0x9e37);
                        canon::<F>(&mut src);
                        src
                    })
                    .collect();
                let coeff_sets: Vec<Vec<Elem<F>>> = coefficients
                    .chunks_exact(nrows * F::BYTES)
                    .map(|row| row.chunks_exact(F::BYTES).map(F::decode).collect())
                    .collect();
                let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();

                let mut sum = vec![0u8; row_len * nrows];
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in sum.chunks_exact_mut(row_len).zip(coeffs) {
                        oracle_mul_add::<F>(row, coeff, src);
                    }
                }

                let mut got = noise(row_len * nrows, s + 0x300);
                ops::mul_into_matrix::<F>(&mut got, row_len, nrows, &terms);
                assert_eq!(
                    got,
                    sum.as_slice(),
                    "overwrite rl={row_len} nrows={nrows} nterms={nterms}"
                );

                // Accumulate: the destination's prior bytes stay in the sum.
                // Both characteristic-two fields add by XOR.
                let mut prior = noise(row_len * nrows, s + 0x400);
                canon::<F>(&mut prior);
                let mut want = prior.clone();
                for (out, &added) in want.iter_mut().zip(&sum) {
                    *out ^= added;
                }
                let mut got = prior;
                ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
                assert_eq!(
                    got,
                    want.as_slice(),
                    "accumulate rl={row_len} nrows={nrows} nterms={nterms}"
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "alloc")]
fn matrix_handles_term_counts_past_the_resolve_chunk() {
    check_matrix_wide_term_counts::<FiniteField<2, 8, Polynomial<AES>>>(0x2501);
    check_matrix_wide_term_counts::<Gf16>(0x2502);
}

// mul_add_matrix_at: scattered reconstruction

fn check_matrix_scattered_oracle<F: FieldBuffer>(seed: u64) {
    let b = F::BYTES;
    let special = [<Elem<F> as FieldElem>::ZERO, <Elem<F> as FieldElem>::ONE];
    for &rl_elems in &[1usize, 16, 33] {
        let row_len = rl_elems * b;
        for &nrows in &[1usize, 3] {
            let nterms = 3;
            let s = seed_for::<F>(seed);
            let sources: Vec<Vec<u8>> = (0..nterms)
                .map(|t| {
                    let mut src = noise(row_len, s + 0x100 + t as u64);
                    canon::<F>(&mut src);
                    src
                })
                .collect();
            let mut coefficient_bytes = noise(nterms * nrows * b, s + 0x200);
            canon::<F>(&mut coefficient_bytes);
            let mut coefficients: Vec<Elem<F>> =
                coefficient_bytes.chunks_exact(b).map(F::decode).collect();
            coefficients[0] = special[1];
            if coefficients.len() > 1 {
                coefficients[1] = special[0];
            }
            let terms: Vec<(&[Elem<F>], &[u8])> = coefficients
                .chunks_exact(nrows)
                .zip(&sources)
                .map(|(c, s)| (c, s.as_slice()))
                .collect();

            let stride = row_len + 3 * b;
            let mut dst = noise(stride * nrows, s + 0x300);
            canon::<F>(&mut dst);
            #[cfg(feature = "alloc")]
            let initial = dst.clone();
            let row_starts: Vec<usize> = (0..nrows).rev().map(|j| j * stride).collect();
            let mut want = dst.clone();
            for &(coeffs, src) in &terms {
                for (&start, &coeff) in row_starts.iter().zip(coeffs) {
                    oracle_mul_add::<F>(&mut want[start..start + row_len], coeff, src);
                }
            }
            ops::mul_add_matrix_at::<F>(&mut dst, row_len, &row_starts, &terms);
            assert_eq!(dst, want, "rl={row_len} nrows={nrows}");

            #[cfg(feature = "alloc")]
            {
                let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                let matrix = ops::CoeffMatrix::<F>::from_source_major(nterms, nrows, &coefficients);
                let mut prepared = initial;
                ops::mul_add_matrix_at_with::<F>(
                    &mut prepared,
                    row_len,
                    &row_starts,
                    &matrix,
                    &src_refs,
                );
                assert_eq!(prepared, want, "prepared rl={row_len} nrows={nrows}");

                // Overwrite from a noisy base equals zeroed accumulation.
                let mut zeroed = vec![0u8; stride * nrows];
                canon::<F>(&mut zeroed);
                ops::mul_add_matrix_at::<F>(&mut zeroed, row_len, &row_starts, &terms);
                let mut overwrote = noise(stride * nrows, s + 0x400);
                canon::<F>(&mut overwrote);
                ops::mul_into_matrix_at::<F>(&mut overwrote, row_len, &row_starts, &terms);
                for &start in &row_starts {
                    assert_eq!(
                        &overwrote[start..start + row_len],
                        &zeroed[start..start + row_len],
                        "overwrite rl={row_len} nrows={nrows}"
                    );
                }
                let mut planned = noise(stride * nrows, s + 0x500);
                canon::<F>(&mut planned);
                ops::mul_into_matrix_at_with::<F>(
                    &mut planned,
                    row_len,
                    &row_starts,
                    &matrix,
                    &src_refs,
                );
                for &start in &row_starts {
                    assert_eq!(
                        &planned[start..start + row_len],
                        &zeroed[start..start + row_len],
                        "prepared overwrite rl={row_len} nrows={nrows}"
                    );
                }
            }
        }
    }
}

#[test]
fn matrix_scattered_matches_oracle_on_every_field() {
    check_matrix_scattered_oracle::<FiniteField<2, 8, Polynomial<AES>>>(0x2701);
    check_matrix_scattered_oracle::<FiniteField<2, 8, Polynomial<RS>>>(0x2702);
    check_matrix_scattered_oracle::<Gf16>(0x2703);
    check_matrix_scattered_oracle::<Gf32>(0x2704);
    check_matrix_scattered_oracle::<Gf64>(0x2705);
    check_matrix_scattered_oracle::<FanPaar8Field>(0x2706);
    check_matrix_scattered_oracle::<FanPaar16Field>(0x2707);
    check_matrix_scattered_oracle::<FanPaar32Field>(0x2708);
    check_matrix_scattered_oracle::<FanPaar64Field>(0x2709);
    check_matrix_scattered_oracle::<Mersenne31>(0x270a);
    check_matrix_scattered_oracle::<Goldilocks>(0x270b);
    check_matrix_scattered_oracle::<QuadMersenne31>(0x270c);
    check_matrix_scattered_oracle::<Flat16>(0x270d);
    check_matrix_scattered_oracle::<Flat32>(0x270e);
    check_matrix_scattered_oracle::<Flat64>(0x270f);
}

// Gather: fold many sources into one row

fn check_gather<F: FieldBuffer>(len: usize, seed: u64) {
    let len = (len / F::BYTES) * F::BYTES;
    let s = seed_for::<F>(seed);
    let coeffs = sweep_coeffs::<F>(4, s);
    let sources: Vec<Vec<u8>> = (0..coeffs.len())
        .map(|i| {
            let mut src = noise(len, s + 0x300 + i as u64);
            canon::<F>(&mut src);
            src
        })
        .collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    let mut got = noise(len, s.wrapping_add(1));
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::mul_add_gather::<F>(&mut got, &coeffs, &refs);
    for (&coeff, &src) in coeffs.iter().zip(&refs) {
        oracle_mul_add::<F>(&mut want, coeff, src);
    }
    assert_eq!(got, want, "gather");

    // Overwrite: a dirty destination equals the accumulate form from zero.
    let mut want = vec![0u8; len];
    for (&coeff, &src) in coeffs.iter().zip(&refs) {
        oracle_mul_add::<F>(&mut want, coeff, src);
    }
    let mut got = noise(len, s.wrapping_add(2));
    ops::mul_into_gather::<F>(&mut got, &coeffs, &refs);
    assert_eq!(got, want, "mul_into_gather overwrites");
}

#[test]
fn gather_matches_summed_mul_add() {
    fn gf8<const POLY: u128>() {
        check_gather::<FiniteField<2, 8, Polynomial<POLY>>>(300, 0x2a01);
    }
    every_gf8_field!(gf8);
    check_gather::<Gf16>(300, 0x2a02);
    check_gather::<Gf32>(300, 0x2a03);
    check_gather::<Gf64>(300, 0x2a04);
    check_gather::<FanPaar8Field>(300, 0x2a05);
    check_gather::<FanPaar16Field>(300, 0x2a06);
    check_gather::<Mersenne31>(300, 0x2a07);
    check_gather::<Goldilocks>(300, 0x2a08);
}

#[test]
fn empty_and_zero_mul_into_gathers_zero_the_destination() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let mut empty_terms = noise(32, 0x377);
    ops::mul_into_gather::<F>(&mut empty_terms, &[], &[]);
    assert!(empty_terms.iter().all(|&value| value == 0));

    let sources = [noise(32, 0x378), noise(32, 0x379)];
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut zero_coefficients = noise(32, 0x37a);
    ops::mul_into_gather::<F>(&mut zero_coefficients, &[Elem::<F>::ZERO; 2], &refs);
    assert!(zero_coefficients.iter().all(|&value| value == 0));
}

// Unit-coefficient gathers: add_gather, sub_gather, and sub_gather_offsets,
// folded over the same geometry as the offset-addressed add_gather_offsets.

/// 70 sources: more than the 64 a `u64` selector can name, so the fold is
/// exercised past the `bits::xor_gather` selector cap.
const UNIT_GATHER_SRCS: usize = 70;

fn oracle_add_gather<F: FieldBuffer>(dst: &mut [u8], srcs: &[&[u8]]) {
    for &src in srcs {
        oracle_add_assign::<F>(dst, src);
    }
}

fn oracle_sub_gather<F: FieldBuffer>(dst: &mut [u8], srcs: &[&[u8]]) {
    for &src in srcs {
        oracle_sub_assign::<F>(dst, src);
    }
}

fn oracle_sub_gather_offsets<F: FieldBuffer>(dst: &mut [u8], region: &[u8], offsets: &[u32]) {
    let live = dst.len();
    for &start in offsets {
        let start = start as usize;
        for (de, se) in dst
            .chunks_exact_mut(F::BYTES)
            .zip(region[start..start + live].chunks_exact(F::BYTES))
        {
            F::encode(de, F::decode(de).sub(F::decode(se)));
        }
    }
}

fn check_unit_gathers<F: FieldBuffer>(len: usize, seed: u64) {
    let len = (len / F::BYTES) * F::BYTES;
    let s = seed_for::<F>(seed);
    let sources: Vec<Vec<u8>> = (0..UNIT_GATHER_SRCS)
        .map(|i| {
            let mut src = noise(len, s + 0x700 + i as u64);
            canon::<F>(&mut src);
            src
        })
        .collect();
    // Repeated sources are valid: fold the first half a second time.
    let mut refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    refs.extend_from_within(..UNIT_GATHER_SRCS / 2);

    // Slice-addressed forms: add_gather and sub_gather in source order.
    let mut got = noise(len, s.wrapping_add(1));
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::add_gather::<F>(&mut got, &refs);
    oracle_add_gather::<F>(&mut want, &refs);
    assert_eq!(got, want, "add_gather len={len}");

    let mut got = noise(len, s.wrapping_add(2));
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::sub_gather::<F>(&mut got, &refs);
    oracle_sub_gather::<F>(&mut want, &refs);
    assert_eq!(got, want, "sub_gather len={len}");

    // Offset-addressed forms over one region: the same rows at their
    // starts, duplicate offsets included.
    let region: Vec<u8> = sources.concat();
    let mut offsets: Vec<u32> = (0..UNIT_GATHER_SRCS).map(|i| (i * len) as u32).collect();
    offsets.extend((0..UNIT_GATHER_SRCS / 2).map(|i| (i * len) as u32));

    let mut got = noise(len, s.wrapping_add(3));
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
    oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
    assert_eq!(got, want, "add_gather_offsets len={len}");

    let mut got = noise(len, s.wrapping_add(4));
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::sub_gather_offsets::<F>(&mut got, &offsets, &region);
    oracle_sub_gather_offsets::<F>(&mut want, &region, &offsets);
    assert_eq!(got, want, "sub_gather_offsets len={len}");

    // The slice and offset forms agree on the same rows.
    let mut slice_sum = vec![0u8; len];
    ops::add_gather::<F>(&mut slice_sum, &refs);
    let mut offset_sum = vec![0u8; len];
    ops::add_gather_offsets::<F>(&mut offset_sum, &offsets, &region);
    assert_eq!(slice_sum, offset_sum, "slice/offset add_gather len={len}");
    let mut slice_diff = vec![0u8; len];
    ops::sub_gather::<F>(&mut slice_diff, &refs);
    let mut offset_diff = vec![0u8; len];
    ops::sub_gather_offsets::<F>(&mut offset_diff, &offsets, &region);
    assert_eq!(slice_diff, offset_diff, "slice/offset sub_gather len={len}");
}

#[test]
fn unit_gathers_match_oracles_on_every_field() {
    fn gf8<const POLY: u128>() {
        check_unit_gathers::<FiniteField<2, 8, Polynomial<POLY>>>(320, 0x2c01);
    }
    every_gf8_field!(gf8);
    check_unit_gathers::<Gf16>(320, 0x2c02);
    check_unit_gathers::<Gf32>(320, 0x2c03);
    check_unit_gathers::<Gf64>(320, 0x2c04);
    check_unit_gathers::<FanPaar64Field>(320, 0x2c05);
    check_unit_gathers::<Mersenne31>(320, 0x2c06);
    check_unit_gathers::<Goldilocks>(320, 0x2c07);
    check_unit_gathers::<QuadMersenne31>(320, 0x2c08);
    check_unit_gathers::<ResidueU64>(320, 0x2c09);
    // Wide lanes: 16-byte rows over a Components-storage extension.
    check_unit_gathers::<GoldilocksSquared>(320, 0x2c0a);
}

#[test]
fn unit_gathers_cover_empty_ragged_and_over_vector_width_rows() {
    // 0 (no-op), 16, 320 (past the 256-byte wide-XOR threshold), and 322
    // (ragged: rounded down per lane width, odd against 64-byte tiles).
    for &len in &[0usize, 16, 320, 322] {
        check_unit_gathers::<FiniteField<2, 8, Polynomial<AES>>>(len, 0x2c10 + len as u64);
        check_unit_gathers::<Goldilocks>(len, 0x2c20 + len as u64);
        check_unit_gathers::<GoldilocksSquared>(len, 0x2c30 + len as u64);
        check_unit_gathers::<ResidueU64>(len, 0x2c40 + len as u64);
    }
}

#[test]
fn unit_gathers_with_no_sources_are_no_ops() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let region = noise(64, 0x2c50);
    let mut dst = noise(32, 0x2c51);
    let before = dst.clone();
    ops::add_gather::<F>(&mut dst, &[]);
    ops::sub_gather::<F>(&mut dst, &[]);
    ops::add_gather_offsets::<F>(&mut dst, &[], &region);
    ops::sub_gather_offsets::<F>(&mut dst, &[], &region);
    assert_eq!(dst, before, "an empty source list contributes nothing");

    // Zero-length rows: every source is empty, every fold is a no-op.
    let mut empty = noise(0, 0x2c52);
    let empty_srcs: [&[u8]; 2] = [&[], &[]];
    ops::add_gather::<F>(&mut empty, &empty_srcs);
    let one_empty: [&[u8]; 1] = [&[]];
    ops::sub_gather::<F>(&mut empty, &one_empty);
    ops::sub_gather_offsets::<F>(&mut empty, &[0, 0], &[]);
}

#[test]
fn unit_gathers_subtract_in_odd_characteristic_not_xor() {
    // Goldilocks: 0 - 1 - 1 wraps to p - 2, while a byte XOR fold of the
    // same lanes would give 0. The oracle comparison alone would not catch
    // a kernel that XORed instead of subtracted, so pin the wrapped value.
    type F = Goldilocks;
    let mut one = vec![0u8; F::BYTES];
    F::encode(&mut one, Elem::<F>::from_raw(1));
    let mut wrapped = vec![0u8; F::BYTES];
    F::encode(&mut wrapped, Elem::<F>::from_raw(0xFFFF_FFFF_0000_0001 - 2));

    let mut difference = vec![0u8; F::BYTES];
    ops::sub_gather::<F>(&mut difference, &[&one, &one]);
    assert_eq!(difference, wrapped, "0 - 1 - 1 mod p");

    let mut sum = vec![0u8; F::BYTES];
    ops::add_gather::<F>(&mut sum, &[&one, &one]);
    let mut two = vec![0u8; F::BYTES];
    F::encode(&mut two, Elem::<F>::from_raw(2));
    assert_eq!(sum, two, "0 + 1 + 1");

    // The offset form subtracts identically.
    let region = [one.clone(), one].concat();
    let mut got = vec![0u8; F::BYTES];
    ops::sub_gather_offsets::<F>(&mut got, &[0, F::BYTES as u32], &region);
    assert_eq!(got, wrapped, "sub_gather_offsets subtracts");
}

#[test]
fn unit_gathers_canonicalize_noncanonical_prime_lanes() {
    // Goldilocks: raw lanes at or above the modulus are aliases a decode
    // accepts — 0xFFFF_FFFF_0000_0001 is the noncanonical zero, u64::MAX is
    // an alias one modulus up. The fold output is canonical, like the
    // single-source kernels.
    type F = Goldilocks;
    let source: Vec<u8> = [0xFFFF_FFFF_0000_0001u64, u64::MAX]
        .map(|w| w.to_le_bytes())
        .concat();

    let mut got = vec![0u8; source.len()];
    ops::sub_gather::<F>(&mut got, &[&source]);
    let mut want = vec![0u8; source.len()];
    oracle_sub_assign::<F>(&mut want, &source);
    assert_eq!(got, want, "sub_gather canonicalizes raw lanes");

    let mut got = vec![0u8; source.len()];
    ops::add_gather::<F>(&mut got, &[&source, &source]);
    let mut want = vec![0u8; source.len()];
    oracle_add_gather::<F>(&mut want, &[&source, &source]);
    assert_eq!(got, want, "add_gather canonicalizes raw lanes");
}

// Round trip: the reason this library exists

#[test]
fn erasure_round_trip_gf8() {
    let k = 6usize;
    let m = 3usize;
    // Miri interprets every scalar op; keep the round-trip rows small there.
    let row_len = if cfg!(miri) { 64 } else { 1024 };

    let data: Vec<u8> = noise(k * row_len, 0x5150);

    // parity[j] = sum_i coeff(i, j) * data[i], coeff(i, j) = g^((i+1)*(j+1)).
    let coeff = |i: usize, j: usize| {
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::GENERATOR.pow(((i + 1) * (j + 1)) as u128)
    };

    let mut parity = vec![0u8; m * row_len];
    for i in 0..k {
        let coeffs: Vec<_> = (0..m).map(|j| coeff(i, j)).collect();
        ops::mul_add_scatter::<FiniteField<2, 8, Polynomial<AES>>>(
            &mut parity,
            row_len,
            &coeffs,
            &data[i * row_len..(i + 1) * row_len],
        );
    }

    // Erase data rows 1 and 4. Subtract every surviving data row from the
    // first two parity rows, leaving a 2x2 system in the lost rows.
    let lost = [1usize, 4];
    let mut residual = parity[..2 * row_len].to_vec();
    for i in (0..k).filter(|i| !lost.contains(i)) {
        let coeffs = [coeff(i, 0), coeff(i, 1)];
        ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
            &mut residual,
            row_len,
            2,
            &[(&coeffs, &data[i * row_len..(i + 1) * row_len])],
        );
    }

    // residual[j] = a_j * x + b_j * y, where x, y are the lost rows.
    let (a0, b0) = (coeff(lost[0], 0), coeff(lost[1], 0));
    let (a1, b1) = (coeff(lost[0], 1), coeff(lost[1], 1));
    let det = a0.mul(b1).add(a1.mul(b0));
    assert_ne!(
        det,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::ZERO,
        "chosen submatrix is singular"
    );
    let det_inv = det.inv();

    // Cramer's rule, characteristic two so signs vanish.
    let (r0, r1) = residual.split_at(row_len);
    let mut x = vec![0u8; row_len];
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut x,
        &[b1.mul(det_inv), b0.mul(det_inv)],
        &[r0, r1],
    );
    let mut y = vec![0u8; row_len];
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut y,
        &[a1.mul(det_inv), a0.mul(det_inv)],
        &[r0, r1],
    );

    assert_eq!(x, data[lost[0] * row_len..(lost[0] + 1) * row_len], "row 1");
    assert_eq!(y, data[lost[1] * row_len..(lost[1] + 1) * row_len], "row 4");
}

// Prime-field multi-row shapes and an erasure recovery the binary fields
// never do: a subtraction

fn check_prime_shapes<F: FieldBuffer>(row_len: usize, coeffs: &[Elem<F>]) {
    let nsrc = coeffs.len();
    let srcs: Vec<Vec<u8>> = (0..nsrc)
        .map(|i| {
            let mut s = noise(row_len, 0x100 + i as u64);
            canon::<F>(&mut s);
            s
        })
        .collect();
    let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();

    // gather: dst += sum(coeffs[i] * srcs[i]).
    {
        let mut got = noise(row_len, 0x55);
        canon::<F>(&mut got);
        let mut want = got.clone();
        ops::mul_add_gather::<F>(&mut got, coeffs, &src_refs);
        for (&c, s) in coeffs.iter().zip(&src_refs) {
            oracle_mul_add::<F>(&mut want, c, s);
        }
        assert_eq!(got, want, "gather");
    }

    // mul_into_gather: overwrite dst = sum(coeffs[i] * srcs[i]).
    {
        let mut got = noise(row_len, 0x55);
        let mut want = vec![0u8; row_len];
        ops::mul_into_gather::<F>(&mut got, coeffs, &src_refs);
        for (&c, s) in coeffs.iter().zip(&src_refs) {
            oracle_mul_add::<F>(&mut want, c, s);
        }
        assert_eq!(got, want, "mul_into_gather");
    }

    // scatter: one source into many rows.
    {
        let mut got = noise(row_len * nsrc, 0x66);
        canon::<F>(&mut got);
        let mut want = got.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, coeffs, &srcs[0]);
        for (row, &c) in want.chunks_exact_mut(row_len).zip(coeffs) {
            oracle_mul_add::<F>(row, c, &srcs[0]);
        }
        assert_eq!(got, want, "scatter");
    }

    // matrix: many sources into many rows.
    {
        let nrows = nsrc;
        let terms: Vec<(&[Elem<F>], &[u8])> = src_refs.iter().map(|s| (coeffs, *s)).collect();
        let mut got = noise(row_len * nrows, 0x77);
        canon::<F>(&mut got);
        let mut want = got.clone();
        ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
        for &(cs, s) in &terms {
            for (row, &c) in want.chunks_exact_mut(row_len).take(nrows).zip(cs) {
                oracle_mul_add::<F>(row, c, s);
            }
        }
        assert_eq!(got, want, "matrix");
    }
}

fn check_prime_recovery<F: FieldBuffer>(row_len: usize, a: Elem<F>, b: Elem<F>) {
    // parity = a*x + b*y; recover x = (parity - b*y) / a.
    let x = noise(row_len, 0x11);
    let y = noise(row_len, 0x22);
    let mut parity = vec![0u8; row_len];
    oracle_mul_add::<F>(&mut parity, a, &x);
    oracle_mul_add::<F>(&mut parity, b, &y);

    let mut recovered = parity.clone();
    let mut by = vec![0u8; row_len];
    ops::mul_into::<F>(&mut by, b, &y);
    ops::sub_assign::<F>(&mut recovered, &by); // parity - b*y == a*x
    ops::mul_assign::<F>(&mut recovered, a.inv()); // / a

    let mut want = x.to_vec();
    canon::<F>(&mut want);
    assert_eq!(recovered, want, "erasure recovery over GF(p)");
}

#[test]
fn mersenne31_shapes_and_recovery_match_oracle() {
    let coeffs = [m31(1), m31(2), m31(7), m31(0x5555_5555), m31(0x7FFF_FFFE)];
    check_prime_shapes::<Mersenne31>(64, &coeffs);
    check_prime_shapes::<Mersenne31>(20, &coeffs);
    check_prime_recovery::<Mersenne31>(64, m31(3), m31(0x1234_5678));
}

#[test]
fn quad_mersenne31_shapes_and_recovery_match_oracle() {
    let coeffs = [
        qm(1, 0),
        qm(0, 1),
        qm(2, 7),
        qm(0x5555_5555, 0x1234_5678),
        qm(3, 2),
    ];
    check_prime_shapes::<QuadMersenne31>(64, &coeffs);
    check_prime_shapes::<QuadMersenne31>(24, &coeffs);
    // Recovery needs two independent coefficients with a nonzero determinant;
    // (3+i) and (5+2i) qualify.
    check_prime_recovery::<QuadMersenne31>(64, qm(3, 1), qm(5, 2));
}

#[cfg_attr(miri, ignore)]
#[test]
fn goldilocks_shapes_and_recovery_match_oracle() {
    let coeffs = [
        gld(1),
        gld(2),
        gld(7),
        gld(0x5555_5555_5555_5555),
        gld(0xFFFF_FFFF_0000_0000),
    ];
    check_prime_shapes::<Goldilocks>(64, &coeffs);
    check_prime_shapes::<Goldilocks>(24, &coeffs);
    check_prime_recovery::<Goldilocks>(64, gld(3), gld(0x1234_5678_9abc_def0));
}

// sub_into: dst = a - b

fn check_sub_into<F: FieldBuffer>(seed: u64) {
    let s = seed_for::<F>(seed);
    for &n in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 100] {
        let len = n * F::BYTES;
        // Canonical fixtures: a padded binary lane's padding bits pass
        // through the XOR unchanged, exactly as in `sub_assign`, so both
        // operands canonicalize before the field difference is taken.
        let mut a = noise(len, s);
        let mut b = noise(len, s + 1);
        ops::canonicalize_assign::<F>(&mut a);
        ops::canonicalize_assign::<F>(&mut b);

        let mut got = vec![0xAAu8; len];
        ops::sub_into::<F>(&mut got, &a, &b);
        let mut want = vec![0u8; len];
        oracle_sub_into::<F>(&mut want, &a, &b);
        assert_eq!(got, want, "sub_into overwrites a dirty dst at {n} elements");
    }
}

#[test]
fn sub_into_matches_field_difference_on_every_field() {
    // Element counts straddle every SIMD lane boundary and tail width.
    check_sub_into::<FiniteField<2, 8, Polynomial<AES>>>(0x2b01);
    check_sub_into::<Gf16>(0x2b02);
    check_sub_into::<FanPaar16Field>(0x2b03);
    check_sub_into::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(0x2b04);
    check_sub_into::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(0x2b05);
    check_sub_into::<Flat24>(0x2b06);
    check_sub_into::<Flat64>(0x2b07);
    check_sub_into::<Mersenne31>(0x2b08);
    check_sub_into::<Goldilocks>(0x2b09);
    check_sub_into::<QuadMersenne31>(0x2b0a);
    check_sub_into::<ResidueU8>(0x2b0b);
    check_sub_into::<ResidueU16>(0x2b0c);
    check_sub_into::<ResidueU32>(0x2b0d);
    check_sub_into::<ResidueU64>(0x2b0e);
}

#[test]
fn sub_into_canonicalizes_noncanonical_prime_lanes() {
    let m31_a: Vec<u8> = [0xFFFF_FFFFu32, 0x7FFF_FFFF, 3, 0]
        .map(|w| w.to_le_bytes())
        .concat();
    let m31_b: Vec<u8> = [0x7FFF_FFFFu32, 0x8000_0000, 1, 0xFFFF_FFFD]
        .map(|w| w.to_le_bytes())
        .concat();
    let mut got = vec![0u8; m31_a.len()];
    ops::sub_into::<Mersenne31>(&mut got, &m31_a, &m31_b);
    let mut want = vec![0u8; m31_a.len()];
    oracle_sub_into::<Mersenne31>(&mut want, &m31_a, &m31_b);
    assert_eq!(got, want, "Mersenne31 sub_into canonicalizes raw lanes");

    let gld_a: Vec<u8> = [
        u64::MAX,
        0xFFFF_FFFF_0000_0000u64,
        0xFFFF_FFFF_0000_0001, // non-canonical zero
        7,
    ]
    .map(|w| w.to_le_bytes())
    .concat();
    let gld_b: Vec<u8> = [1, 0x7FFF_FFFF_FFFF_FFFFu64, 0x8000_0000_0000_0000, 2]
        .map(|w| w.to_le_bytes())
        .concat();
    let mut got = vec![0u8; gld_a.len()];
    ops::sub_into::<Goldilocks>(&mut got, &gld_a, &gld_b);
    let mut want = vec![0u8; gld_a.len()];
    oracle_sub_into::<Goldilocks>(&mut want, &gld_a, &gld_b);
    assert_eq!(got, want, "Goldilocks sub_into canonicalizes raw lanes");
}

// Broadcast add/sub scalar equals filling a broadcast buffer: the
// definitional identity, at the broadcast kernels' lane boundaries

fn check_broadcast_scalar_matches_filled_add<F: FieldBuffer>(lens: &[usize], values: &[Elem<F>]) {
    for &len in lens {
        let base = noise(len, u64::from(F::STORAGE_BITS));
        let mut broadcast = vec![0u8; len];
        for &v in values {
            let mut encoded = [0u8; 8];
            F::encode(&mut encoded[..F::BYTES], v);
            for lane in broadcast.chunks_exact_mut(F::BYTES) {
                lane.copy_from_slice(&encoded[..F::BYTES]);
            }

            let mut got = base.clone();
            ops::add_assign_scalar::<F>(&mut got, v);
            let mut want = base.clone();
            ops::add_assign::<F>(&mut want, &broadcast);
            assert_eq!(got, want, "add_assign_scalar at {len} bytes");

            let mut got = base.clone();
            ops::sub_assign_scalar::<F>(&mut got, v);
            let mut want = base.clone();
            ops::sub_assign::<F>(&mut want, &broadcast);
            assert_eq!(got, want, "sub_assign_scalar at {len} bytes");
        }
    }
}

macro_rules! broadcast_table {
    ($($field:ty => [$($lens:expr),+] => $raw:expr;)+) => {$(
        check_broadcast_scalar_matches_filled_add::<$field>(
            &[$($lens),+],
            &[
                Elem::<$field>::from_raw(0),
                Elem::<$field>::from_raw(1),
                Elem::<$field>::from_raw($raw),
            ],
        );
    )+};
}

#[test]
fn broadcast_scalar_matches_filled_add_assign() {
    broadcast_table! {
        FiniteField<2, 8, Polynomial<AES>> => [1, 15, 16, 17, 31, 32, 33, 49, 257] => 0x53;
        FiniteField<2, 8, Polynomial<RS>> => [1, 15, 16, 17, 31, 32, 33, 49, 257] => 0x53;
        Gf16 => [2, 14, 16, 18, 30, 32, 34, 50, 258] => 0x53a7;
        Flat12 => [2, 14, 16, 18, 30, 32, 34, 50, 258] => 0x53A;
        Flat13 => [2, 14, 16, 18, 30, 32, 34, 50, 258] => 0x1A5B;
        Flat24 => [4, 16, 20, 32, 36, 48, 52, 64, 260] => 0x00A5_5A12;
        Flat64 => [8, 16, 24, 32, 40, 48, 56, 64, 264] => 0xa55a_1234_dead_beef;
    }
}

// The whole public surface per dispatched field at one geometry

fn check_wide_field_ops<F: FieldBuffer>(coeffs: &[Elem<F>]) {
    let row_len = F::BYTES * 17;
    let s = seed_for::<F>(0x3000);
    let mut src0 = noise(row_len, s);
    let mut src1 = noise(row_len, s + 1);
    canon::<F>(&mut src0);
    canon::<F>(&mut src1);

    let mut got = noise(row_len, s + 2);
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::mul_add::<F>(&mut got, coeffs[1], &src0);
    oracle_mul_add::<F>(&mut want, coeffs[1], &src0);
    assert_eq!(got, want, "mul_add");

    let mut into = vec![0u8; row_len];
    ops::mul_into::<F>(&mut into, coeffs[2], &src0);
    let mut assign = src0.clone();
    ops::mul_assign::<F>(&mut assign, coeffs[2]);
    assert_eq!(into, assign, "mul_into/mul_assign");

    let mut elementwise = vec![0u8; row_len];
    ops::mul_elementwise_into::<F>(&mut elementwise, &src0, &src1);
    for ((got, a), b) in elementwise
        .chunks_exact(F::BYTES)
        .zip(src0.chunks_exact(F::BYTES))
        .zip(src1.chunks_exact(F::BYTES))
    {
        assert_eq!(F::decode(got), F::decode(a).mul(F::decode(b)));
    }

    let mut scatter = noise(row_len * coeffs.len(), s + 3);
    canon::<F>(&mut scatter);
    let mut scatter_want = scatter.clone();
    ops::mul_add_scatter::<F>(&mut scatter, row_len, coeffs, &src0);
    for (row, &coeff) in scatter_want.chunks_exact_mut(row_len).zip(coeffs) {
        oracle_mul_add::<F>(row, coeff, &src0);
    }
    assert_eq!(scatter, scatter_want, "scatter");

    let sources = [&src0[..], &src1[..]];
    let gather_coeffs = [coeffs[0], coeffs[2]];
    let mut gather = noise(row_len, s + 4);
    canon::<F>(&mut gather);
    let mut gather_want = gather.clone();
    ops::mul_add_gather::<F>(&mut gather, &gather_coeffs, &sources);
    for (&coeff, src) in gather_coeffs.iter().zip(sources) {
        oracle_mul_add::<F>(&mut gather_want, coeff, src);
    }
    assert_eq!(gather, gather_want, "gather");

    let reverse = [coeffs[2], coeffs[1], coeffs[0]];
    let terms = [(&coeffs[..3], &src0[..]), (&reverse[..], &src1[..])];
    let mut matrix = noise(row_len * 3, s + 5);
    canon::<F>(&mut matrix);
    let mut matrix_want = matrix.clone();
    ops::mul_add_matrix::<F>(&mut matrix, row_len, 3, &terms);
    for &(term_coeffs, src) in &terms {
        for (row, &coeff) in matrix_want.chunks_exact_mut(row_len).zip(term_coeffs) {
            oracle_mul_add::<F>(row, coeff, src);
        }
    }
    assert_eq!(matrix, matrix_want, "matrix");
}

#[test]
fn dispatched_field_public_ops_match_oracle() {
    fn spread<F: FieldBuffer>(seed: u64) -> Vec<Elem<F>> {
        sweep_coeffs::<F>(3, seed)
    }
    check_wide_field_ops::<Gf32>(&spread::<Gf32>(0x3001));
    check_wide_field_ops::<Gf64>(&spread::<Gf64>(0x3002));
    check_wide_field_ops::<FanPaar8Field>(&spread::<FanPaar8Field>(0x3003));
    check_wide_field_ops::<FanPaar16Field>(&spread::<FanPaar16Field>(0x3004));
    check_wide_field_ops::<FanPaar32Field>(&spread::<FanPaar32Field>(0x3005));
    check_wide_field_ops::<FanPaar64Field>(&spread::<FanPaar64Field>(0x3006));
    check_wide_field_ops::<Flat16>(&spread::<Flat16>(0x3007));
    check_wide_field_ops::<Flat32>(&spread::<Flat32>(0x3008));
    check_wide_field_ops::<Flat64>(&spread::<Flat64>(0x3009));

    fn wide_gf8<const POLY: u128>() {
        check_wide_field_ops::<FiniteField<2, 8, Polynomial<POLY>>>(&[
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::ZERO,
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::ONE,
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(0x53),
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(0xff),
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(0x02),
        ]);
    }
    every_gf8_field!(wide_gf8);
}

// Custom extension rows and the scalar-fallback classes

#[derive(Clone, Copy)]
struct Custom8Spec;
impl ExtensionSpec<2> for Custom8Spec {
    type Base = FiniteField<2, 4, Polynomial<0x13>>;
    type Storage = Packed<u8>;
    const NAME: &'static str = "custom GF(2^8) extension";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 4, Polynomial<0x13>>>(&[0x8, 0x1]);
}
type Custom8Row = FiniteField<2, 8, Extension<Custom8Spec, 2>>;

#[derive(Clone, Copy)]
struct Custom16Spec;
impl ExtensionSpec<2> for Custom16Spec {
    type Base = FiniteField<2, 8, Polynomial<RS>>;
    type Storage = Packed<u16>;
    const NAME: &'static str = "custom GF(2^16) extension";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 8, Polynomial<RS>>>(&[0x80, 0x2]);
}
type Custom16Row = FiniteField<2, 16, Extension<Custom16Spec, 2>>;

#[derive(Clone, Copy)]
struct Custom32Spec;
impl ExtensionSpec<2> for Custom32Spec {
    type Base = Gf16;
    type Storage = Packed<u32>;
    const NAME: &'static str = "custom GF(2^32) extension";
    const RELATION: Relation = Relation::from_binary_words::<Gf16>(&[0x2001, 0x0001]);
}
type Custom32Row = FiniteField<2, 32, Extension<Custom32Spec, 2>>;

#[derive(Clone, Copy)]
struct Custom64Spec;
impl ExtensionSpec<2> for Custom64Spec {
    type Base = Gf32;
    type Storage = Packed<u64>;
    const NAME: &'static str = "custom GF(2^64) extension";
    const RELATION: Relation = Relation::from_binary_words::<Gf32>(&[0x2ada_7f36, 0x0000_0001]);
}
type Custom64Row = FiniteField<2, 64, Extension<Custom64Spec, 2>>;

#[derive(Clone, Copy)]
struct NormalBase16Spec;
impl ExtensionSpec<2> for NormalBase16Spec {
    type Base = FiniteField<2, 8, Normal<0x11B, 0x20>>;
    type Storage = Packed<u16>;
    const NAME: &'static str = "custom normal-base GF(2^16) extension";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(&[0x1, 0xFF]);
}
type NormalBase16Row = FiniteField<2, 16, Extension<NormalBase16Spec, 2>>;

#[derive(Clone, Copy)]
struct SameRijndael16Spec;
impl ExtensionSpec<2> for SameRijndael16Spec {
    type Base = FiniteField<2, 8, Polynomial<AES>>;
    type Storage = Packed<u16>;
    const NAME: &'static str = "rijndael-shaped custom GF(2^16) extension";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 8, Polynomial<AES>>>(&[0x20, 0x01]);
}

#[test]
fn backend_reports_match_family_routes() {
    use fgf::{Backend, backend, backend_for};

    let process = backend();
    if cfg!(not(feature = "simd")) {
        assert!(matches!(process, Backend::Scalar), "simd is compiled out");
    }

    macro_rules! queries {
        ($($field:ty),+ $(,)?) => {$(
            let per_field = backend_for::<$field>();
            // `Backend` order is descending capability (stronger sorts less),
            // so a field's backend is always at or below the process one.
            assert!(
                per_field >= process,
                concat!(stringify!($field), ": field backend exceeds the process backend")
            );
        )+};
    }
    queries!(
        FiniteField<2, 8, Polynomial<AES>>,
        FiniteField<2, 8, Polynomial<RS>>,
        FiniteField<2, 8, Normal<0x11B, 0x20>>,
        FiniteField<2, 8, Cantor<0x11B, 0x20>>,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
    );

    let x86_tier = matches!(
        process,
        Backend::V4x | Backend::V3GfniCrypto | Backend::V3 | Backend::V2
    );
    let gfni = matches!(process, Backend::V4x | Backend::V3GfniCrypto);

    macro_rules! scalar_fallback {
        ($($field:ty),+ $(,)?) => {$(
            assert_eq!(
                backend_for::<$field>(),
                Backend::Scalar,
                concat!(stringify!($field), " must report the scalar fallback"),
            );
        )+};
    }
    scalar_fallback!(
        FiniteField<2, 8, Normal<0x11B, 0x20>>,
        FiniteField<2, 8, Cantor<0x11B, 0x20>>,
        Custom8Row,
        Custom16Row,
        Custom32Row,
        Custom64Row,
        NormalBase16Row,
        Flat12,
        Flat13,
        Flat24,
        Flat64,
    );

    // Small binary flat rows (`N ∈ {2, 3, 4}`) use `PSHUFB` across AVX-512,
    // AVX2 (serving both `V3` and `V3GfniCrypto`), and SSSE3.
    let small_binary = match process {
        Backend::V4x => Backend::V4x,
        Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
        Backend::V2 => Backend::V2,
        _ => Backend::Scalar,
    };
    assert_eq!(backend_for::<Flat2>(), small_binary);
    assert_eq!(
        backend_for::<FiniteField<2, 3, Polynomial<0xB>>>(),
        small_binary
    );
    assert_eq!(backend_for::<Flat4>(), small_binary);
    assert_eq!(
        backend_for::<FiniteField<2, 2, Normal<0x7, 2>>>(),
        small_binary
    );
    assert_eq!(
        backend_for::<FiniteField<2, 4, Cantor<0x13, 8>>>(),
        small_binary
    );

    // Fan–Paar towers and polynomial byte fields follow the process backend
    // on the x86 tiers their kernels serve; other targets run the portable
    // scalar bodies.
    let tier_or_scalar = |served: bool| if served { process } else { Backend::Scalar };
    assert_eq!(
        backend_for::<FiniteField<2, 8, Polynomial<AES>>>(),
        tier_or_scalar(x86_tier)
    );
    assert_eq!(
        backend_for::<FiniteField<2, 8, Polynomial<RS>>>(),
        tier_or_scalar(x86_tier)
    );

    // Rijndael towers: byte-multiply kernels on GFNI x86, nibble kernels on
    // the shuffle tiers. GF(2^16) alone carries vector elementwise (the
    // vector formulas fold the relation's linear term, which the Rijndael
    // relation pins to the base identity).
    assert_eq!(backend_for::<Gf16>(), tier_or_scalar(x86_tier));
    assert_eq!(
        backend_for::<Gf32>(),
        if gfni { process } else { Backend::Scalar }
    );
    assert_eq!(
        backend_for::<Gf64>(),
        if gfni { process } else { Backend::Scalar }
    );
    assert_eq!(
        backend_for::<FanPaar8Field>(),
        match process {
            Backend::V4x | Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
            Backend::V2 => Backend::V2,
            _ => Backend::Scalar,
        },
    );

    assert_eq!(backend_for::<FanPaar16Field>(), tier_or_scalar(x86_tier));
    assert_eq!(
        backend_for::<FanPaar32Field>(),
        tier_or_scalar(gfni || process == Backend::V3)
    );
    assert_eq!(
        backend_for::<FanPaar64Field>(),
        tier_or_scalar(gfni || process == Backend::V3)
    );

    // Prime families: integer-lane kernels map the process tier.
    let prime = match process {
        Backend::V4x => Backend::V4x,
        Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
        Backend::V2 => Backend::V2,
        _ => Backend::Scalar,
    };
    assert_eq!(backend_for::<Mersenne31>(), prime);
    assert_eq!(backend_for::<Goldilocks>(), prime);
    assert_eq!(backend_for::<QuadMersenne31>(), prime);
}

// Prepared coefficients: contents, cloning, and construction

#[test]
#[cfg(feature = "alloc")]
fn prepared_collection_contents() {
    let coeffs = [
        Elem::<Gf16>::from_raw(0x0102),
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(0xbeef),
    ];

    let coeff = ops::Coeff::<Gf16>::new(coeffs[0]);
    assert_eq!(coeff.value(), coeffs[0]);

    let vector = ops::CoeffVec::<Gf16>::new(&coeffs);
    assert_eq!(vector.len(), 3);
    assert!(!vector.is_empty());
    assert_eq!(vector.values().collect::<Vec<_>>(), coeffs);
    assert_eq!(
        vector.coeffs().map(|c| c.value()).collect::<Vec<_>>(),
        coeffs
    );
    assert_eq!(vector.get(1).map(|c| c.value()), Some(coeffs[1]));
    assert!(vector.get(3).is_none());

    let empty = ops::CoeffVec::<Gf16>::new(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.get(0).is_none());

    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(
        2,
        3,
        &[
            coeffs[0], coeffs[1], coeffs[2], coeffs[2], coeffs[1], coeffs[0],
        ],
    );
    assert_eq!((matrix.source_count(), matrix.output_count()), (2, 3));
    assert_eq!(matrix.len(), 6);
    assert!(!matrix.is_empty());
    assert!(matrix.get_at(2, 0).is_none());
    assert_eq!(matrix.get_at(1, 2).map(|c| c.value()), Some(coeffs[0]));
    assert!(matrix.get_at(0, 3).is_none(), "output out of bounds");

    // A matrix coefficient drives the scalar AXPY exactly like its value.
    let coeff = matrix.get_at(1, 2).expect("coefficient exists");
    let src = noise(258, 0x358);
    let mut got = noise(src.len(), 0x359);
    let mut want = got.clone();
    ops::mul_add_with::<Gf16>(&mut got, &coeff, &src);
    ops::mul_add::<Gf16>(&mut want, coeffs[0], &src);
    assert_eq!(got, want);

    // A zero-output matrix answers every in-bounds source with an empty view.
    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(3, 0, &[]);
    assert!(matrix.is_empty());
    for source in 0..3 {
        let view = matrix.source(source).expect("source in bounds");
        assert!(view.is_empty(), "source {source}");
        assert!(view.get(0).is_none());
    }
    assert!(matrix.source(3).is_none());
    let matrix =
        ops::CoeffMatrix::<Gf16>::from_source_major(1, 2, &[Elem::<Gf16>::ONE, Elem::<Gf16>::ZERO]);
    let view = matrix.source(0).expect("source in bounds");
    assert!(!view.is_empty());
    assert_eq!(view.len(), 2);

    // pack/unpack round trip; empty input decodes to an empty vector.
    let elems = [
        Elem::<Gf16>::ZERO,
        Elem::<Gf16>::ONE,
        Elem::<Gf16>::from_raw(0x0108),
        Elem::<Gf16>::from_raw(0xffff),
    ];
    let bytes = ops::pack_to_vec::<Gf16>(&elems);
    assert_eq!(bytes.len(), elems.len() * Gf16::BYTES);
    let mut decoded = [Elem::<Gf16>::ZERO; 4];
    ops::unpack::<Gf16>(&mut decoded, &bytes);
    assert_eq!(decoded, elems);
    let mut repacked = [0u8; 8];
    ops::pack::<Gf16>(&mut repacked, &decoded);
    assert_eq!(repacked.as_slice(), bytes);
    assert_eq!(ops::unpack_to_vec::<Gf16>(&bytes), elems);
    let empty: Vec<Elem<Gf16>> = ops::unpack_to_vec::<Gf16>(&[]);
    assert!(empty.is_empty());
}

#[test]
#[cfg(feature = "alloc")]
fn prepared_clones_outlive_their_originals() {
    let row_len = 70;
    let values = [
        Elem::<Gf16>::from_raw(0x9ace),
        Elem::<Gf16>::from_raw(1),
        Elem::<Gf16>::from_raw(0x0100),
        Elem::<Gf16>::from_raw(0xfffe),
    ];
    let srcs = [noise(row_len, 0x3a1), noise(row_len, 0x3a2)];
    let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();

    let coeff = {
        let original = ops::Coeff::<Gf16>::new(values[0]);
        original.clone()
    };
    assert_eq!(coeff.value(), values[0]);
    let mut got = noise(row_len, 0x3a3);
    let mut want = got.clone();
    ops::mul_add_with(&mut got, &coeff, &srcs[0]);
    ops::mul_add::<Gf16>(&mut want, values[0], &srcs[0]);
    assert_eq!(got, want, "cloned Coeff");

    let original = ops::CoeffVec::<Gf16>::new(&values[..2]);
    let vector = original.clone();
    drop(original);
    assert_eq!(vector.values().collect::<Vec<_>>(), values[..2]);
    let mut got = noise(row_len * 2, 0x3a4);
    let mut want = got.clone();
    ops::mul_add_scatter_with(&mut got, row_len, vector.as_ref(), &srcs[1]);
    ops::mul_add_scatter::<Gf16>(&mut want, row_len, &values[..2], &srcs[1]);
    assert_eq!(got, want, "cloned CoeffVec");

    let original = ops::CoeffMatrix::<Gf16>::from_source_major(2, 2, &values);
    let matrix = original.clone();
    drop(original);
    assert_eq!((matrix.source_count(), matrix.output_count()), (2, 2));
    let mut got = noise(row_len * 2, 0x3a5);
    let mut want = got.clone();
    ops::mul_add_matrix_with(&mut got, row_len, &matrix, &src_refs);
    let terms = [(&values[..2], src_refs[0]), (&values[2..], src_refs[1])];
    ops::mul_add_matrix::<Gf16>(&mut want, row_len, 2, &terms);
    assert_eq!(got, want, "cloned CoeffMatrix");
}

#[test]
#[cfg(feature = "alloc")]
fn prepared_collections_drive_all_multi_row_shapes() {
    let row_len = 66;
    let coeffs = [
        Elem::<Gf16>::from_raw(0x0108),
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(0xabcd),
    ];
    let vector = ops::CoeffVec::<Gf16>::new(&coeffs);
    let src = noise(row_len, 0x360);

    let mut scatter = noise(row_len * coeffs.len(), 0x361);
    let mut scatter_want = scatter.clone();
    ops::mul_add_scatter_with(&mut scatter, row_len, vector.as_ref(), &src);
    ops::mul_add_scatter::<Gf16>(&mut scatter_want, row_len, &coeffs, &src);
    assert_eq!(scatter, scatter_want);

    let sources = [
        noise(row_len, 0x362),
        noise(row_len, 0x363),
        noise(row_len, 0x364),
    ];
    let source_refs = sources.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let mut gather = noise(row_len, 0x365);
    let mut gather_want = gather.clone();
    ops::mul_add_gather_with(&mut gather, vector.as_ref(), &source_refs);
    ops::mul_add_gather::<Gf16>(&mut gather_want, &coeffs, &source_refs);
    assert_eq!(gather, gather_want);

    let matrix_values = [
        Elem::<Gf16>::from_raw(1),
        Elem::<Gf16>::from_raw(0x0108),
        Elem::<Gf16>::from_raw(2),
        Elem::<Gf16>::from_raw(3),
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(0xffff),
    ];
    let coding = ops::CoeffMatrix::<Gf16>::from_source_major(2, 3, &matrix_values);
    let matrix_sources = [&sources[0][..], &sources[1][..]];
    let raw_terms = [
        (&matrix_values[..3], matrix_sources[0]),
        (&matrix_values[3..], matrix_sources[1]),
    ];
    let mut matrix = noise(row_len * 3, 0x366);
    let mut matrix_want = matrix.clone();
    ops::mul_add_matrix_with(&mut matrix, row_len, &coding, &matrix_sources);
    ops::mul_add_matrix::<Gf16>(&mut matrix_want, row_len, 3, &raw_terms);
    assert_eq!(matrix, matrix_want);

    assert_eq!(
        coding.get_at(1, 2).map(|coeff| coeff.value()),
        Some(matrix_values[5])
    );
    assert_eq!(
        coding
            .source(1)
            .expect("source exists")
            .into_coeffs()
            .map(|coeff| coeff.value())
            .collect::<Vec<_>>(),
        matrix_values[3..],
    );
}

#[test]
#[cfg(feature = "alloc")]
fn single_source_matrix_overwrites_rows() {
    // One source against seven output rows — the 4+2+1 group walk at work.
    type F = FiniteField<2, 8, Polynomial<RS>>;
    let row_len = 96;
    let coeffs: Vec<Elem<F>> = (0..7)
        .map(|r| Elem::<F>::from_raw(2 + ((r * 37 + 11) % 254) as u8))
        .collect();
    let matrix = ops::CoeffMatrix::<F>::from_source_major(1, coeffs.len(), &coeffs);
    let src = noise(row_len, 0x8f1);
    let srcs = [src.as_slice()];

    let mut got = noise(row_len * coeffs.len(), 0x8f2);
    ops::mul_into_matrix_with::<F>(&mut got, row_len, &matrix, &srcs);
    for (row, &coeff) in coeffs.iter().enumerate() {
        let mut want = vec![0u8; row_len];
        for (byte, &value) in want.iter_mut().zip(&src) {
            *byte = coeff.mul(Elem::<F>::from_raw(value)).to_raw();
        }
        assert_eq!(
            &got[row * row_len..(row + 1) * row_len],
            want.as_slice(),
            "row {row}"
        );
    }
}

#[cfg(feature = "alloc")]
fn assert_blocked_prepared_shapes<F: FieldBuffer>(row_len: usize, seed: u64) {
    const NROWS: usize = 5;
    const NTERMS: usize = 9;

    let coefficient_bytes = noise(NROWS * NTERMS * F::BYTES, seed);
    let mut values = coefficient_bytes
        .chunks_exact(F::BYTES)
        .map(F::decode)
        .collect::<Vec<_>>();
    values[0] = Elem::<F>::ZERO;
    values[1] = Elem::<F>::ONE;

    let vector = ops::CoeffVec::<F>::new(&values[..NROWS]);
    let src = noise(row_len, seed + 1);
    let mut scatter = noise(row_len * NROWS, seed + 2);
    let mut scatter_want = scatter.clone();
    ops::mul_add_scatter_with(&mut scatter, row_len, vector.as_ref(), &src);
    ops::mul_add_scatter::<F>(&mut scatter_want, row_len, &values[..NROWS], &src);
    assert_eq!(scatter, scatter_want);

    let gather_sources = (0..NROWS)
        .map(|index| noise(row_len, seed + 10 + index as u64))
        .collect::<Vec<_>>();
    let gather_refs = gather_sources.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let mut gather = noise(row_len, seed + 20);
    let mut gather_want = gather.clone();
    ops::mul_add_gather_with(&mut gather, vector.as_ref(), &gather_refs);
    ops::mul_add_gather::<F>(&mut gather_want, &values[..NROWS], &gather_refs);
    assert_eq!(gather, gather_want);

    let coding = ops::CoeffMatrix::<F>::from_source_major(NTERMS, NROWS, &values);
    let matrix_sources = (0..NTERMS)
        .map(|index| noise(row_len, seed + 30 + index as u64))
        .collect::<Vec<_>>();
    let matrix_refs = matrix_sources.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let raw_terms = values
        .chunks_exact(NROWS)
        .zip(matrix_refs.iter().copied())
        .collect::<Vec<_>>();
    let mut matrix = noise(row_len * NROWS, seed + 40);
    let mut matrix_want = matrix.clone();
    ops::mul_add_matrix_with(&mut matrix, row_len, &coding, &matrix_refs);
    ops::mul_add_matrix::<F>(&mut matrix_want, row_len, NROWS, &raw_terms);
    assert_eq!(matrix, matrix_want);

    // Overwrite: a noise-seeded destination must be replaced, not folded in.
    let mut overwritten = noise(row_len * NROWS, seed + 50);
    let mut overwritten_want = noise(row_len * NROWS, seed + 51);
    ops::mul_into_matrix_with(&mut overwritten, row_len, &coding, &matrix_refs);
    ops::mul_into_matrix::<F>(&mut overwritten_want, row_len, NROWS, &raw_terms);
    assert_eq!(overwritten, overwritten_want);
}

#[test]
#[cfg(feature = "alloc")]
fn blocked_prepared_shapes_match_raw_operations_across_group_boundaries() {
    assert_blocked_prepared_shapes::<FiniteField<2, 8, Polynomial<AES>>>(79, 0x370);
    assert_blocked_prepared_shapes::<Gf16>(78, 0x380);
    // Past two 256-byte tiles, one 64-byte lane, and a sub-lane ladder.
    assert_blocked_prepared_shapes::<FiniteField<2, 8, Polynomial<AES>>>(591, 0x390);
    assert_blocked_prepared_shapes::<FiniteField<2, 8, Polynomial<RS>>>(591, 0x3a0);
    // The spelled-out polynomials: prepared scatter, gather, and matrix
    // through the same group boundaries.
    assert_blocked_prepared_shapes::<FiniteField<2, 8, Polynomial<0x12D>>>(591, 0x3b0);
    assert_blocked_prepared_shapes::<FiniteField<2, 8, Polynomial<0x187>>>(591, 0x3c0);
    // Flat polynomial rows of each storage width, including padded degrees
    // whose lanes carry noncanonical high bits through the raw operations.
    assert_blocked_prepared_shapes::<Flat4>(591, 0x3d0);
    assert_blocked_prepared_shapes::<Flat12>(590, 0x3e0);
    assert_blocked_prepared_shapes::<Flat13>(590, 0x3f0);
    assert_blocked_prepared_shapes::<Flat24>(588, 0x400);
    assert_blocked_prepared_shapes::<Flat64>(592, 0x410);
    assert_blocked_prepared_shapes::<FanPaar8Field>(79, 0x420);
}

#[test]
fn prepared_coefficients_match_one_shot_operations() {
    fn prepared_gf8<const POLY: u128>() {
        let src8 = noise(258, 0x350);
        for coeff in
            [0u8, 1, 2, 0x53, 0xff].map(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw)
        {
            let prepared = ops::Coeff::<FiniteField<2, 8, Polynomial<POLY>>>::new(coeff);

            let mut got = noise(src8.len(), 0x351);
            let mut want = got.clone();
            ops::mul_add_with::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, &prepared, &src8);
            ops::mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, &src8);
            assert_eq!(got, want, "GF8 prepared AXPY for {coeff:?}");

            let mut got = vec![0; src8.len()];
            let mut want = vec![0; src8.len()];
            ops::mul_into_with::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, &prepared, &src8);
            ops::mul_into::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, &src8);
            assert_eq!(got, want, "GF8 prepared scale for {coeff:?}");
        }
    }
    every_gf8_field!(prepared_gf8);

    let src16 = noise(258, 0x352);
    for coeff in [0u16, 1, 2, 0x0108, 0xffff].map(Elem::<Gf16>::from_raw) {
        let prepared = ops::Coeff::<Gf16>::new(coeff);
        assert_eq!(prepared.value(), coeff);

        let mut got = noise(src16.len(), 0x353);
        let mut want = got.clone();
        ops::mul_add_with(&mut got, &prepared, &src16);
        ops::mul_add::<Gf16>(&mut want, coeff, &src16);
        assert_eq!(got, want, "GF16 prepared AXPY for {coeff:?}");

        let mut got = src16.clone();
        let mut want = src16.clone();
        ops::mul_assign_with(&mut got, &prepared);
        ops::mul_assign::<Gf16>(&mut want, coeff);
        assert_eq!(got, want, "GF16 prepared in-place scale for {coeff:?}");
    }

    // Two flat fields prepared from identical raw bytes must drive kernels to
    // their own field's products, not collapse into each other.
    let len = 192;
    let src = noise(len, 0x601);
    for raw in [0x53u8, 0x8d, 0xff] {
        let elem_12d = Elem::<FiniteField<2, 8, Polynomial<0x12D>>>::from_raw(raw);
        let elem_187 = Elem::<FiniteField<2, 8, Polynomial<0x187>>>::from_raw(raw);
        let prepared_12d = ops::Coeff::<FiniteField<2, 8, Polynomial<0x12D>>>::new(elem_12d);
        let prepared_187 = ops::Coeff::<FiniteField<2, 8, Polynomial<0x187>>>::new(elem_187);
        let seed_12d = noise(len, 0x602);
        let seed_187 = noise(len, 0x602);
        let mut got_12d = seed_12d.clone();
        let mut got_187 = seed_187.clone();
        ops::mul_add_with::<FiniteField<2, 8, Polynomial<0x12D>>>(
            &mut got_12d,
            &prepared_12d,
            &src,
        );
        ops::mul_add_with::<FiniteField<2, 8, Polynomial<0x187>>>(
            &mut got_187,
            &prepared_187,
            &src,
        );
        let mut want_12d = seed_12d;
        oracle_mul_add::<FiniteField<2, 8, Polynomial<0x12D>>>(&mut want_12d, elem_12d, &src);
        let mut want_187 = seed_187;
        oracle_mul_add::<FiniteField<2, 8, Polynomial<0x187>>>(&mut want_187, elem_187, &src);
        assert_eq!(got_12d, want_12d, "0x12D prepared AXPY for {raw:#04x}");
        assert_eq!(got_187, want_187, "0x187 prepared AXPY for {raw:#04x}");
        assert_ne!(
            got_12d, got_187,
            "identical raw bytes collapsed across polynomials"
        );
    }
}

#[test]
#[cfg(feature = "alloc")]
fn prepared_variants_match_one_shot_operations() {
    fn run<F: FieldBuffer>(srcs: Vec<Vec<u8>>, coeffs: Vec<Elem<F>>) {
        let row_len = 8 * F::BYTES;
        // Kernel arithmetic is contracted over canonical inputs for the prime
        // fields (raw-lane totality is scalar-algebra territory), and this
        // sweep compares kernel paths against each other.
        let seed = || {
            let mut b = noise(2 * row_len, 0xa0);
            canon::<F>(&mut b);
            b
        };
        let fresh = |seed_id: u64| {
            let mut b = noise(row_len, seed_id);
            canon::<F>(&mut b);
            b
        };
        let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
        let [c0, c1, c2, ..] = coeffs[..] else {
            unreachable!("three coefficients")
        };

        // Scatter: one source into as many rows as the vector has coefficients.
        let mut one_shot = seed();
        let mut planned = one_shot.clone();
        ops::mul_add_scatter::<F>(&mut one_shot, row_len, &coeffs[..2], &srcs[0]);
        let scatter_coeffs = ops::CoeffVec::<F>::new(&coeffs[..2]);
        ops::mul_add_scatter_with::<F>(&mut planned, row_len, scatter_coeffs.as_ref(), &srcs[0]);
        assert_eq!(one_shot, planned, "scatter");

        // Gather: many sources into one row.
        let vector = ops::CoeffVec::<F>::new(&coeffs);
        let mut one_shot = fresh(0xa1);
        let mut planned = one_shot.clone();
        ops::mul_add_gather::<F>(&mut one_shot, &coeffs, &refs);
        ops::mul_add_gather_with::<F>(&mut planned, vector.as_ref(), &refs);
        assert_eq!(one_shot, planned, "gather");

        // Dot product: overwrite one row.
        let mut one_shot = fresh(0xa2);
        let mut planned = one_shot.clone();
        ops::mul_into_gather::<F>(&mut one_shot, &coeffs, &refs);
        ops::mul_into_gather_with::<F>(&mut planned, vector.as_ref(), &refs);
        assert_eq!(one_shot, planned, "dot product");

        // Matrix: two terms into two rows, accumulating.
        let terms = &[
            (coeffs[..2].as_ref(), srcs[0].as_slice()),
            (coeffs[1..3].as_ref(), srcs[2].as_slice()),
        ];
        let mut one_shot = seed();
        let mut planned = one_shot.clone();
        ops::mul_add_matrix::<F>(&mut one_shot, row_len, 2, terms);
        let flat = [coeffs[0], coeffs[1], coeffs[1], coeffs[2]];
        let matrix = ops::CoeffMatrix::<F>::from_source_major(2, 2, &flat);
        ops::mul_add_matrix_with::<F>(
            &mut planned,
            row_len,
            &matrix,
            &[srcs[0].as_slice(), srcs[2].as_slice()],
        );
        assert_eq!(one_shot, planned, "matrix");

        // Overwrite matrix: fresh rows from zero.
        let mut one_shot = vec![0u8; 2 * row_len];
        let mut planned = one_shot.clone();
        ops::mul_into_matrix::<F>(&mut one_shot, row_len, 2, terms);
        ops::mul_into_matrix_with::<F>(
            &mut planned,
            row_len,
            &matrix,
            &[srcs[0].as_slice(), srcs[2].as_slice()],
        );
        assert_eq!(one_shot, planned, "dot product matrix");

        // Single-coefficient prepared form through a borrowed `CoeffRef`.
        let mut one_shot = fresh(0xa4);
        let mut from_coeff_ref = one_shot.clone();
        ops::mul_add::<F>(&mut one_shot, c2, &srcs[1]);
        let borrowed = vector.get(2).expect("three coefficients");
        ops::mul_add_with::<F>(&mut from_coeff_ref, &borrowed, &srcs[1]);
        assert_eq!(one_shot, from_coeff_ref, "mul_add_with through CoeffRef");
        let _ = (c0, c1);
    }

    macro_rules! check {
        ($field:ty, $raw0:expr, $raw1:expr, $raw2:expr) => {{
            let row_len = 8 * <$field as FieldBuffer>::BYTES;
            let srcs: Vec<Vec<u8>> = (0..3).map(|i| noise(row_len, 0x90 + i)).collect();
            run::<$field>(
                srcs,
                vec![
                    Elem::<$field>::from_raw($raw0),
                    Elem::<$field>::from_raw($raw1),
                    Elem::<$field>::from_raw($raw2),
                ],
            );
        }};
    }
    check!(FiniteField<2, 8, Polynomial<AES>>, 0, 1, 0x8d);
    check!(FiniteField<2, 8, Polynomial<RS>>, 0, 1, 0x53);
    check!(Gf16, 0, 1, 0x0a5a);
    check!(Gf32, 0, 1, 0x0a5a_1234);
    check!(Gf64, 0, 1, 0x0a5a_1234_dead_beef);
    check!(FanPaar8Field, 0, 1, 0x8d);
    check!(FanPaar16Field, 0, 1, 0xa55a);
    check!(FanPaar32Field, 0, 1, 0xa55a_1234);
    check!(FanPaar64Field, 0, 1, 0xa55a_1234_dead_beef);
    check!(Mersenne31, 0, 1, 0x1234_5678);
    check!(Goldilocks, 0, 1, 0x1234_5678_9abc_def0);
    check!(QuadMersenne31, [0, 0], [1, 0], [0x1234_5678, 0x9abc_def0]);
}

#[test]
#[cfg(feature = "alloc")]
fn matrix_source_drives_scatter_directly() {
    const SOURCES: usize = 3;
    const OUTPUTS: usize = 5;
    const ROW_LEN: usize = 96;
    let flat: Vec<Elem<Gf16>> = (0..SOURCES * OUTPUTS)
        .map(|i| Elem::<Gf16>::from_raw((i as u16).wrapping_mul(511).wrapping_add(3)))
        .collect();
    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(SOURCES, OUTPUTS, &flat);
    let src = noise(ROW_LEN, 0x8d0);

    for source in 0..SOURCES {
        let view = matrix.source(source).expect("source in bounds");
        let mut from_matrix = noise(ROW_LEN * OUTPUTS, 0x8d1 + source as u64);
        ops::mul_add_scatter_with::<Gf16>(&mut from_matrix, ROW_LEN, view, &src);

        let standalone =
            ops::CoeffVec::<Gf16>::new(&flat[source * OUTPUTS..(source + 1) * OUTPUTS]);
        let mut from_vector = noise(ROW_LEN * OUTPUTS, 0x8d1 + source as u64);
        ops::mul_add_scatter_with::<Gf16>(&mut from_vector, ROW_LEN, standalone.as_ref(), &src);
        assert_eq!(from_matrix, from_vector, "source {source}");
    }
}

// Zero and empty degenerate shapes

#[test]
fn empty_buffers_are_no_ops() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let mut empty: [u8; 0] = [];
    ops::mul_add::<F>(&mut empty, Elem::<F>::from_raw(7), &[]);
    ops::mul_assign::<Gf16>(&mut empty, Elem::<Gf16>::from_raw(7));
    ops::mul_into::<F>(&mut empty, Elem::<F>::ZERO, &[]);
    ops::mul_add_scatter::<F>(&mut empty, 0, &[], &[]);
    ops::mul_into_scatter::<F>(&mut empty, 8, &[], &[0u8; 8]);
    ops::mul_add_matrix::<F>(&mut empty, 8, 0, &[]);
    ops::mul_into_matrix::<F>(&mut empty, 8, 0, &[]);
    ops::mul_add_gather::<F>(&mut empty, &[], &[]);
    ops::mul_into_gather::<F>(&mut empty, &[], &[]);
    ops::mul_add_matrix_at::<F>(&mut empty, 8, &[], &[]);
    ops::mul_into_matrix_at::<F>(&mut empty, 8, &[], &[]);
    ops::sub_into::<F>(&mut empty, &[], &[]);
    ops::sub_into::<Mersenne31>(&mut empty, &[], &[]);
    ops::sub_into::<ResidueU64>(&mut empty, &[], &[]);
    ops::add_assign_rows::<F>(&mut empty, 16, &[]);
    ops::add_assign_rows::<Gf16>(&mut empty, 2, &[]);
    ops::sub_assign_rows::<F>(&mut empty, 16, &[]);
    ops::sub_assign_rows::<Mersenne31>(&mut empty, 4, &[]);
    ops::mul_elementwise_assign::<F>(&mut empty, &[]);
    ops::mul_elementwise_assign::<Goldilocks>(&mut empty, &[]);
    ops::add_assign_scalar::<F>(&mut empty, Elem::<F>::from_raw(7));
    ops::sub_assign_scalar::<Gf16>(&mut empty, Elem::<Gf16>::from_raw(7));
    ops::add_assign_scalar::<Mersenne31>(&mut empty, m31(0));
    let region = [0x11u8; 16];
    ops::add_gather_offsets::<F>(&mut empty, &[0, 8], &region);
    ops::mul_add_gather_offsets::<F>(&mut empty, &[Elem::<F>::ONE; 2], &[0, 8], &region);
    ops::mul_into_gather_offsets::<F>(&mut empty, &[Elem::<F>::ONE; 2], &[0, 8], &region);
    let mut got = noise(8, 0x7a2);
    let mut want = got.clone();
    ops::mul_add_gather_offsets::<F>(&mut got, &[], &[], &region);
    ops::mul_add_gather::<F>(&mut want, &[], &[]);
    assert_eq!(got, want);
    ops::mul_into_gather_offsets::<F>(&mut got, &[], &[], &region);
    ops::mul_into_gather::<F>(&mut want, &[], &[]);
    assert_eq!(got, want);
    assert!(got.iter().all(|&byte| byte == 0));
    assert_eq!(fgf::backend_for::<Flat12>(), fgf::Backend::Scalar);
    assert_eq!(fgf::backend_for::<Flat13>(), fgf::Backend::Scalar);
    assert_eq!(fgf::backend_for::<Flat64>(), fgf::Backend::Scalar);
    assert!(ops::is_zero::<Flat12>(&[]));
    assert!(ops::is_equal::<Flat13>(&[], &[]));
    ops::canonicalize_assign::<Flat24>(&mut []);
    ops::mul_add::<Flat64>(&mut [], Elem::<Flat64>::ONE, &[]);
    ops::mul_into::<Flat12>(&mut [], Elem::<Flat12>::ZERO, &[]);
}

#[test]
#[cfg(feature = "alloc")]
fn zero_and_empty_inputs_are_well_defined() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let srcs: Vec<Vec<u8>> = [noise(8, 0x31), noise(8, 0x32)].to_vec();
    let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
    let zero_vector = ops::CoeffVec::<F>::new(&[Elem::<F>::from_raw(0); 2]);

    let mut rows = noise(16, 0x33);
    let before = rows.clone();
    ops::mul_add_scatter_with(&mut rows, 8, zero_vector.as_ref(), &srcs[0]);
    assert_eq!(rows, before, "all-zero scatter vector is a no-op");

    let mut dst = noise(8, 0x34);
    let before = dst.clone();
    ops::mul_add_gather::<F>(&mut dst, &[Elem::<F>::from_raw(0); 2], &refs);
    assert_eq!(dst, before, "all-zero gather is a no-op");
    ops::mul_add_gather_with(&mut dst, zero_vector.as_ref(), &refs);
    assert_eq!(dst, before, "all-zero gather vector is a no-op");

    // Overwrite shapes zero the destination instead.
    let mut dst = noise(8, 0x35);
    ops::mul_into_gather_with(&mut dst, zero_vector.as_ref(), &refs);
    assert_eq!(dst, vec![0; 8], "all-zero dot product vector fills zero");

    // Empty inputs.
    let mut dst = noise(8, 0x36);
    let empty_vector = ops::CoeffVec::<F>::new(&[]);
    ops::mul_into_gather_with(&mut dst, empty_vector.as_ref(), &[]);
    assert_eq!(dst, vec![0; 8], "empty vector fills zero");

    let mut rows = noise(16, 0x37);
    let before = rows.clone();
    ops::mul_add_matrix::<F>(&mut rows, 8, 2, &[]);
    assert_eq!(rows, before, "no terms is a no-op");
    ops::mul_add_matrix::<F>(&mut rows, 8, 0, &[(&[], &srcs[0])]);
    assert_eq!(rows, before, "zero rows is a no-op");
    ops::mul_add_matrix_with(
        &mut rows,
        8,
        &ops::CoeffMatrix::<F>::from_source_major(1, 0, &[]),
        &[&srcs[0]],
    );
    assert_eq!(rows, before, "zero-output matrix is a no-op");
    ops::mul_add_matrix_with(
        &mut rows,
        8,
        &ops::CoeffMatrix::<F>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(rows, before, "empty-source matrix is a no-op");

    let mut overwritten = vec![1u8; 16];
    ops::mul_into_matrix::<F>(&mut overwritten, 8, 0, &[(&[], &srcs[0])]);
    ops::mul_into_matrix::<F>(&mut overwritten, 8, 2, &[]);
    assert_eq!(overwritten, vec![0; 16], "empty terms zero the rows");
    ops::mul_into_matrix_with(
        &mut overwritten,
        8,
        &ops::CoeffMatrix::<F>::from_source_major(0, 0, &[]),
        &[],
    );
    assert_eq!(overwritten, vec![0; 16], "zero-row matrix keeps bytes");
    let mut seeded = vec![1u8; 16];
    ops::mul_into_matrix_with(
        &mut seeded,
        8,
        &ops::CoeffMatrix::<F>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(seeded, vec![0; 16], "empty-source matrix zeros the rows");

    // Scattered reconstruction with nothing to do.
    ops::mul_add_matrix_at::<F>(&mut rows, 8, &[0, 8], &[]);
    ops::mul_add_matrix_at::<F>(&mut rows, 8, &[], &[(&[], &srcs[0])]);
    ops::mul_add_matrix_at_with(
        &mut rows,
        8,
        &[0, 8],
        &ops::CoeffMatrix::<F>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(rows, before, "empty-source scattered matrix is a no-op");

    // Scattered overwrite with no terms zeros the named rows and leaves the
    // gaps alone.
    let mut frame = noise(24, 0x38);
    let gap = frame[8..16].to_vec();
    ops::mul_into_matrix_at::<F>(&mut frame, 8, &[0, 16], &[]);
    assert_eq!(&frame[0..8], &[0; 8], "empty terms zero named row 0");
    assert_eq!(&frame[16..24], &[0; 8], "empty terms zero named row 1");
    assert_eq!(&frame[8..16], gap.as_slice(), "empty terms leave the gap");
    let mut planned = noise(24, 0x39);
    let frame_gap = planned[8..16].to_vec();
    ops::mul_into_matrix_at_with(
        &mut planned,
        8,
        &[0, 16],
        &ops::CoeffMatrix::<F>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(
        &planned[0..8],
        &[0; 8],
        "empty-source matrix zeros named row 0"
    );
    assert_eq!(
        &planned[16..24],
        &[0; 8],
        "empty-source matrix zeros named row 1"
    );
    assert_eq!(
        &planned[8..16],
        frame_gap.as_slice(),
        "empty-source matrix leaves the gap"
    );
}

#[test]
#[cfg(feature = "alloc")]
fn single_term_mul_into_gathers_match_mul_into() {
    let src = noise(12, 0x41);
    let coeff = Elem::<Gf16>::from_raw(0x0a5a);
    let mut dotted = noise(12, 0x42);
    ops::mul_into_gather::<Gf16>(&mut dotted, &[coeff], &[&src]);
    let mut scaled = [0u8; 12];
    ops::mul_into::<Gf16>(&mut scaled, coeff, &src);
    assert_eq!(dotted, scaled);

    let mut planned = noise(12, 0x43);
    let single = ops::CoeffVec::<Gf16>::new(&[coeff]);
    ops::mul_into_gather_with::<Gf16>(&mut planned, single.as_ref(), &[&src]);
    assert_eq!(planned, scaled);
}

#[cfg(not(miri))]
#[test]
fn gf8_reed_solomon_large_buffer_mul_assign_matches_oracle() {
    type F = FiniteField<2, 8, Polynomial<RS>>;
    for len in [65_536 - 8, 65_536 + 7] {
        let mut got = noise(len, 0x62);
        let mut want = got.clone();
        ops::mul_assign::<F>(&mut got, Elem::<F>::from_raw(0x53));
        oracle_mul_assign::<F>(&mut want, Elem::<F>::from_raw(0x53));
        assert_eq!(got, want, "in-place scale at {len} bytes");
    }
}

// Geometry validation: every rejection panics and leaves the destination
// byte-identical

#[test]
fn single_buffer_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let dst = [0u8; 8];
    rejects_untouched(&dst, "mul_add", |d| {
        ops::mul_add::<F>(d, Elem::<F>::from_raw(2), &[0u8; 4]);
    });
    rejects_untouched(&dst, "mul_add", |d| {
        ops::mul_add::<Gf16>(d, Elem::<Gf16>::from_raw(2), &[0u8; 7]);
    });
    rejects_untouched(&[0u8; 7], "mul_add", |d| {
        ops::mul_add::<Gf16>(d, Elem::<Gf16>::from_raw(2), &[0u8; 7]);
    });
    rejects_untouched(&[0u8; 6], "add_assign_scalar", |d| {
        ops::add_assign_scalar::<Goldilocks>(d, gld(1));
    });
    rejects_untouched(&dst, "sub_into", |d| {
        ops::sub_into::<F>(d, &[0u8; 8], &[0u8; 9]);
    });
}

#[test]
fn scatter_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let coeffs = [Elem::<F>::from_raw(1); 2];
    let rows = [0u8; 15];
    rejects_untouched(&rows, "mul_add_scatter", |d| {
        ops::mul_add_scatter::<F>(d, 8, &coeffs, &[0u8; 8]);
    });
    // `mul_into_scatter_rejects_wrong_row_count` pins the same rejection with
    // `#[should_panic]`.
    rejects_untouched(&[0u8; 16], "mul_into_scatter", |d| {
        ops::mul_into_scatter::<F>(d, 7, &coeffs, &[0u8; 8]);
    });
    #[cfg(feature = "alloc")]
    {
        let vector = ops::CoeffVec::<F>::new(&coeffs);
        rejects_untouched(&rows, "mul_add_scatter_with", |d| {
            ops::mul_add_scatter_with(d, 8, vector.as_ref(), &[0u8; 8]);
        });
    }
}

#[test]
fn gather_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let coeffs = [Elem::<F>::from_raw(1), Elem::<F>::from_raw(2)];
    let src = [0u8; 8];
    let short = [0u8; 7];
    let dst = vec![0u8; 8];
    rejects_untouched(&dst, "mul_add_gather", |d| {
        ops::mul_add_gather::<F>(d, &coeffs, &[&src]);
    });
    rejects_untouched(&dst, "mul_add_gather", |d| {
        ops::mul_add_gather::<F>(d, &[Elem::<F>::from_raw(1)], &[&short]);
    });
    rejects_untouched(&dst, "mul_into_gather", |d| {
        ops::mul_into_gather::<F>(d, &coeffs, &[&src]);
    });
    rejects_untouched(&dst, "mul_into_gather", |d| {
        ops::mul_into_gather::<F>(d, &[Elem::<F>::from_raw(2)], &[&short]);
    });
    #[cfg(feature = "alloc")]
    {
        let vector = ops::CoeffVec::<F>::new(&coeffs);
        rejects_untouched(&dst, "mul_add_gather_with", |d| {
            ops::mul_add_gather_with(d, vector.as_ref(), &[&src]);
        });
        rejects_untouched(&dst, "mul_add_gather_with", |d| {
            ops::mul_add_gather_with(d, vector.as_ref(), &[&short]);
        });
        rejects_untouched(&dst, "mul_into_gather_with", |d| {
            ops::mul_into_gather_with(d, vector.as_ref(), &[&src]);
        });
        rejects_untouched(&dst, "mul_into_gather_with", |d| {
            let long = [0u8; 9];
            ops::mul_into_gather_with(d, vector.as_ref(), &[&src, &long]);
        });
    }
}

#[test]
fn matrix_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let coeffs = [Elem::<F>::from_raw(1); 2];
    let good = (coeffs.as_slice(), [0u8; 8].as_slice());
    let short_src = (coeffs.as_slice(), [0u8; 7].as_slice());
    let one_coeff = (&coeffs[..1], [0u8; 8].as_slice());
    let rows = [0u8; 16];
    let short_rows = [0u8; 15];

    // mul_add_matrix: short rows, wrong term coefficient count, short source.
    rejects_untouched(&short_rows, "mul_add_matrix", |d| {
        ops::mul_add_matrix::<F>(d, 8, 2, &[good]);
    });
    rejects_untouched(&rows, "mul_add_matrix", |d| {
        ops::mul_add_matrix::<F>(d, 8, 2, &[one_coeff]);
    });
    rejects_untouched(&rows, "mul_add_matrix", |d| {
        ops::mul_add_matrix::<F>(d, 8, 2, &[short_src]);
    });

    // mul_into_matrix: the same three rejections.
    rejects_untouched(&short_rows, "mul_into_matrix", |d| {
        ops::mul_into_matrix::<F>(d, 8, 2, &[good]);
    });
    rejects_untouched(&rows, "mul_into_matrix", |d| {
        ops::mul_into_matrix::<F>(d, 8, 2, &[one_coeff]);
    });
    rejects_untouched(&rows, "mul_into_matrix", |d| {
        ops::mul_into_matrix::<F>(d, 8, 2, &[short_src]);
    });

    #[cfg(feature = "alloc")]
    {
        let matrix = ops::CoeffMatrix::<F>::from_source_major(1, 2, &coeffs);
        rejects_untouched(&short_rows, "mul_add_matrix_with", |d| {
            ops::mul_add_matrix_with(d, 8, &matrix, &[&[0u8; 8]]);
        });
        rejects_untouched(&rows, "mul_add_matrix_with", |d| {
            ops::mul_add_matrix_with(d, 8, &matrix, &[&[0u8; 7]]);
        });
        rejects_untouched(&short_rows, "mul_into_matrix_with", |d| {
            ops::mul_into_matrix_with(d, 8, &matrix, &[&[0u8; 8]]);
        });
        rejects_untouched(&rows, "mul_into_matrix_with", |d| {
            ops::mul_into_matrix_with(d, 8, &matrix, &[&[0u8; 7]]);
        });
        // A prepared matrix whose dimensions disagree with the source list.
        let four_coeffs = [Elem::<F>::from_raw(1); 4];
        let two_by_two = ops::CoeffMatrix::<F>::from_source_major(2, 2, &four_coeffs);
        rejects_untouched(&rows, "mul_add_matrix_with", |d| {
            ops::mul_add_matrix_with(d, 8, &two_by_two, &[&[0u8; 8]]);
        });
        rejects_untouched(&rows, "mul_into_matrix_with", |d| {
            ops::mul_into_matrix_with(d, 8, &two_by_two, &[&[0u8; 8]]);
        });
        // One source expected, two supplied.
        rejects_untouched(&rows, "mul_into_matrix_with", |d| {
            ops::mul_into_matrix_with(d, 8, &matrix, &[&[0u8; 8][..], &[0u8; 8][..]]);
        });
    }
}

#[test]
#[should_panic]
fn matrix_scattered_rejects_overlapping_rows() {
    let mut dst = [0u8; 64];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    // Second row starts 8 bytes into the first 16-byte row.
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 8],
        &[(&coeffs, &[0u8; 16])],
    );
}

#[test]
fn scattered_matrix_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let coeffs = [Elem::<F>::from_raw(1); 2];
    let good = (coeffs.as_slice(), [0u8; 16].as_slice());
    let one_coeff = (&coeffs[..1], [0u8; 8].as_slice());
    let short_src = (coeffs.as_slice(), [0u8; 7].as_slice());
    let dst16 = [0u8; 16];

    // mul_add_matrix_at: out-of-bounds rows, misaligned GF(2^16) starts,
    // wrong term coefficient counts, short sources.
    rejects_untouched(&[0u8; 12], "mul_add_matrix_at", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8], &[good]);
    });
    let coeffs16 = [<Elem<Gf16> as FieldElem>::ONE; 2];
    rejects_untouched(&[0u8; 32], "mul_add_matrix_at", |d| {
        ops::mul_add_matrix_at::<Gf16>(d, 8, &[0, 13], &[(&coeffs16, &[0u8; 8])]);
    });
    rejects_untouched(&dst16, "mul_add_matrix_at", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8], &[one_coeff]);
    });
    rejects_untouched(&dst16, "mul_add_matrix_at", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8], &[short_src]);
    });

    // mul_into_matrix_at: overlap, out-of-bounds, wrong coefficient count.
    rejects_untouched(&[0u8; 64], "mul_into_matrix_at", |d| {
        ops::mul_into_matrix_at::<F>(d, 16, &[0, 8], &[good]);
    });
    rejects_untouched(&[0u8; 32], "mul_into_matrix_at", |d| {
        ops::mul_into_matrix_at::<F>(d, 16, &[0, 24], &[good]);
    });
    rejects_untouched(&[0u8; 64], "mul_into_matrix_at", |d| {
        ops::mul_into_matrix_at::<F>(d, 16, &[0, 16, 32], &[good]);
    });

    #[cfg(feature = "alloc")]
    {
        let matrix = ops::CoeffMatrix::<F>::from_source_major(1, 2, &coeffs);
        // One source, three outputs: the output count disagrees with the two
        // scattered rows the prepared overwrite names.
        let wide = ops::CoeffMatrix::<F>::from_source_major(
            1,
            3,
            &[
                Elem::<F>::from_raw(1),
                Elem::<F>::from_raw(2),
                Elem::<F>::from_raw(3),
            ],
        );
        rejects_untouched(&[0u8; 64], "mul_add_matrix_at_with", |d| {
            ops::mul_add_matrix_at_with(d, 16, &[0, 8], &matrix, &[&[0u8; 16][..]]);
        });
        rejects_untouched(&[0u8; 64], "mul_add_matrix_at_with", |d| {
            ops::mul_add_matrix_at_with(
                d,
                16,
                &[0, 16],
                &matrix,
                &[&[0u8; 16][..], &[0u8; 16][..]],
            );
        });
        rejects_untouched(&[0u8; 64], "mul_into_matrix_at_with", |d| {
            ops::mul_into_matrix_at_with(d, 16, &[0, 16], &wide, &[&[0u8; 16][..]]);
        });
    }
}

#[test]
fn packing_and_construction_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let dst = [0u8; 2];
    rejects_untouched(&dst, "pack", |d| {
        ops::pack::<F>(
            d,
            &[
                Elem::<F>::from_raw(1),
                Elem::<F>::from_raw(2),
                Elem::<F>::from_raw(3),
            ],
        );
    });
    #[cfg(feature = "alloc")]
    {
        rejects_untouched(&[0u8; 0], "CoeffMatrix::from_source_major", |_s| {
            let _ = ops::CoeffMatrix::<F>::from_source_major(
                usize::MAX,
                2,
                &[Elem::<F>::from_raw(1); 3],
            );
        });
    }
}

#[test]
#[should_panic(expected = "unpack:")]
fn unpack_rejects_source_mismatch() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let mut out = [Elem::<F>::from_raw(0); 3];
    ops::unpack::<F>(&mut out, &[0u8; 2]);
}

#[test]
#[should_panic]
#[cfg(feature = "alloc")]
fn coeff_matrix_rejects_wrong_coefficient_count() {
    let _ = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        2,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 3],
    );
}

#[test]
fn fallback_geometry_rejects_before_writing() {
    type Normal8 = FiniteField<2, 8, Normal<0x11B, 0x20>>;
    rejects_untouched(&[0u8; 4], "mul_add", |d| {
        ops::mul_add::<Normal8>(d, pattern_elem(0x53), &[0u8; 8]);
    });
    rejects_untouched(&[0u8; 3], "mul_assign", |d| {
        ops::mul_assign::<Custom16Row>(d, pattern_elem(0x53));
    });
    let coeffs: Vec<Elem<Custom16Row>> =
        (0..2).map(|_| pattern_elem::<Custom16Row>(0x53)).collect();
    rejects_untouched(&[0u8; 2], "mul_add_scatter", |d| {
        ops::mul_add_scatter::<Custom16Row>(d, 2, &coeffs, &[0u8; 2]);
    });
    rejects_untouched(&[0u8; 3], "mul_add_matrix", |d| {
        let coeffs = [pattern_elem::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(0x53); 2];
        ops::mul_add_matrix::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(
            d,
            1,
            3,
            &[(&coeffs, &[0u8; 1])],
        );
    });
    rejects_untouched(&[0u8; 12], "mul_add_matrix_at", |d| {
        let coeffs = [pattern_elem::<Custom32Row>(0x53); 2];
        ops::mul_add_matrix_at::<Custom32Row>(d, 8, &[0, 4], &[(&coeffs, &[0u8; 8])]);
    });
    rejects_untouched(&[0u8; 10], "add_assign_rows", |d| {
        ops::add_assign_rows::<Normal8>(d, 4, &[0u8; 10]);
    });
    #[cfg(feature = "alloc")]
    {
        let elems = [pattern_elem::<Normal8>(0x53); 4];
        let matrix = ops::CoeffMatrix::<Normal8>::from_source_major(2, 2, &elems);
        let srcs: [&[u8]; 3] = [&[0u8; 2], &[0u8; 2], &[0u8; 2]];
        rejects_untouched(&[0u8; 4], "mul_into_matrix_with", |d| {
            ops::mul_into_matrix_with::<Normal8>(d, 2, &matrix, &srcs);
        });
    }
}

#[test]
#[should_panic(expected = "unpack:")]
fn fallback_unpack_rejects_source_mismatch() {
    let mut out = [Elem::<Custom32Row>::ZERO; 4];
    ops::unpack::<Custom32Row>(&mut out, &[0u8; 3]);
}

// add_assign_rows / sub_assign_rows: row-interleaved addition

fn check_assign_rows<F: FieldBuffer, const SUB: bool>(seed: u64) {
    for &elems in &ROW_LEN_ELEMS {
        let row_len = elems * F::BYTES;
        for &rows in &ROW_COUNTS {
            let len = rows * row_len;
            let mut src = noise(len, seed_for::<F>(seed) ^ row_len as u64);
            let mut got = noise(len, seed_for::<F>(seed).wrapping_add(0x515) ^ rows as u64);
            canon::<F>(&mut src);
            canon::<F>(&mut got);
            let mut want = got.clone();
            if SUB {
                ops::sub_assign_rows::<F>(&mut got, row_len, &src);
                oracle_sub_assign_rows::<F>(&mut want, row_len, &src);
            } else {
                ops::add_assign_rows::<F>(&mut got, row_len, &src);
                oracle_add_assign_rows::<F>(&mut want, row_len, &src);
            }
            assert_eq!(
                got, want,
                "row_len {row_len} ({elems} elements), rows {rows}",
            );
        }
    }
}

#[test]
fn assign_rows_match_oracle() {
    fn gf8<const POLY: u128>() {
        check_assign_rows::<FiniteField<2, 8, Polynomial<POLY>>, false>(0x1001);
    }
    every_gf8_field!(gf8);
    check_assign_rows::<Flat16, false>(0x1011);
    check_assign_rows::<Flat32, false>(0x1012);
    check_assign_rows::<Flat64, false>(0x1013);
    check_assign_rows::<Gf16, false>(0x2002);
    check_assign_rows::<Gf64, false>(0x3003);
    check_assign_rows::<FanPaar8Field, false>(0x4004);
    check_assign_rows::<Mersenne31, false>(0x5005);
    check_assign_rows::<FiniteField<2, 8, Polynomial<AES>>, true>(0x1101);
    check_assign_rows::<Gf16, true>(0x2202);
    check_assign_rows::<Flat16, true>(0x2211);
    check_assign_rows::<Flat64, true>(0x2213);
    check_assign_rows::<Mersenne31, true>(0x5505);
}

#[test]
fn add_assign_rows_extreme_patterns_match_oracle() {
    fn patterns<F: FieldBuffer>(fill: u8) {
        let row_len = 32 * F::BYTES;
        let rows = 5;
        let len = row_len * rows;
        let src = vec![fill; len];
        let mut got = vec![fill; len];
        let mut want = vec![fill; len];
        ops::add_assign_rows::<F>(&mut got, row_len, &src);
        oracle_add_assign_rows::<F>(&mut want, row_len, &src);
        assert_eq!(got, want, "fill {fill:#04x}");
    }
    patterns::<FiniteField<2, 8, Polynomial<AES>>>(0x00);
    patterns::<FiniteField<2, 8, Polynomial<AES>>>(0xff);
    patterns::<Gf16>(0x00);
    patterns::<Gf16>(0xff);
    patterns::<Mersenne31>(0x00);
    patterns::<Mersenne31>(0x7f);
}

#[test]
fn sub_assign_rows_round_trips() {
    for &elems in &[1usize, 9, 33] {
        let row_len = elems;
        let len = 5 * row_len;
        let src = noise(len, 0x5a5a);
        let dst = noise(len, 0xa5a5);
        let mut sub = dst.clone();
        let mut add = dst.clone();
        ops::sub_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut sub, row_len, &src);
        ops::add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut add, row_len, &src);
        assert_eq!(sub, add, "row_len {row_len}");
    }
    for &elems in &[1usize, 9, 33] {
        let row_len = elems * Mersenne31::BYTES;
        let len = 4 * row_len;
        // Kernel arithmetic is contracted over canonical lanes; canonicalize
        // the noise first so the sub-then-add round trip is exact.
        let mut src = noise(len, 0x7171);
        canon::<Mersenne31>(&mut src);
        let mut dst0 = noise(len, 0x8181);
        canon::<Mersenne31>(&mut dst0);
        let mut buffer = dst0.clone();
        ops::sub_assign_rows::<Mersenne31>(&mut buffer, row_len, &src);
        ops::add_assign_rows::<Mersenne31>(&mut buffer, row_len, &src);
        assert_eq!(buffer, dst0, "row_len {row_len}");
    }
}

#[cfg(not(miri))]
#[test]
fn gf16_add_assign_rows_wide_rows_match_oracle() {
    for &row_len in &[1024usize, 65_536] {
        for &rows in &[4usize, 7] {
            let len = rows * row_len;
            let src = noise(len, 0x6006 ^ row_len as u64);
            let mut got = noise(len, 0x6007 ^ rows as u64);
            let mut want = got.clone();
            ops::add_assign_rows::<Gf16>(&mut got, row_len, &src);
            oracle_add_assign_rows::<Gf16>(&mut want, row_len, &src);
            assert_eq!(got, want, "wide row_len {row_len}, rows {rows}");
        }
    }
}

#[test]
fn assign_rows_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let dst = [0u8; 8];
    rejects_untouched(&dst, "add_assign_rows", |d| {
        ops::add_assign_rows::<F>(d, 0, &[0u8; 8]);
    });
    // Three bytes is not a whole number of two-byte GF(2^16) elements.
    rejects_untouched(&[0u8; 6], "add_assign_rows", |d| {
        ops::add_assign_rows::<Gf16>(d, 3, &[0u8; 6]);
    });
    rejects_untouched(&[0u8; 6], "add_assign_rows", |d| {
        ops::add_assign_rows::<F>(d, 2, &[0u8; 4]);
    });
    // Ten bytes into four-byte rows leaves a two-byte remainder.
    rejects_untouched(&[0u8; 10], "add_assign_rows", |d| {
        ops::add_assign_rows::<F>(d, 4, &[0u8; 10]);
    });
    rejects_untouched(&dst, "sub_assign_rows", |d| {
        ops::sub_assign_rows::<F>(d, 0, &[0u8; 8]);
    });
    rejects_untouched(&[0u8; 6], "sub_assign_rows", |d| {
        ops::sub_assign_rows::<Gf16>(d, 3, &[0u8; 6]);
    });
    rejects_untouched(&[0u8; 6], "sub_assign_rows", |d| {
        ops::sub_assign_rows::<F>(d, 2, &[0u8; 4]);
    });
    rejects_untouched(&[0u8; 10], "sub_assign_rows", |d| {
        ops::sub_assign_rows::<F>(d, 4, &[0u8; 10]);
    });
}

// add_gather_offsets and the coefficient-bearing offset gathers

fn check_add_gather<F: FieldBuffer>(seed: u64) {
    for &live in &GATHER_DST_BYTES {
        if !live.is_multiple_of(F::BYTES) {
            continue;
        }
        // A region of five rows the size of `dst`, so offsets can repeat,
        // overlap, and hit the last row exactly.
        let region = noise(live * 5, seed_for::<F>(seed) ^ live as u64);
        let offset_sets: [&[u32]; 6] = [
            &[],
            &[0],
            &[live as u32],
            &[4 * live as u32],
            &[0, 2 * live as u32, 0],
            &[
                0,
                live as u32,
                2 * live as u32,
                3 * live as u32,
                4 * live as u32,
                live as u32,
            ],
        ];
        for (set, &offsets) in offset_sets.iter().enumerate() {
            let mut got = noise(live, seed_for::<F>(seed).wrapping_add(0xa9a) ^ set as u64);
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::add_gather_offsets::<F>(&mut got, offsets, &region);
            oracle_add_gather_offsets::<F>(&mut want, &region, offsets);
            assert_eq!(got, want, "len {live}, set {set}");
        }
        // A small byte stride creates genuinely overlapping source windows.
        // Keep it to byte and two-byte fields: prime-field lanes are specified
        // as canonical packed elements, and an arbitrary byte shift can split
        // one lane across source elements.
        if F::BYTES <= 2 && live >= 4 {
            let offsets = [0, 2, 0];
            let mut got = noise(live, seed_for::<F>(seed).wrapping_add(0x123));
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
            oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
            assert_eq!(got, want, "len {live}, partial overlap");
        }
    }
}

#[test]
fn add_gather_matches_oracle() {
    fn gf8<const POLY: u128>() {
        check_add_gather::<FiniteField<2, 8, Polynomial<POLY>>>(0x7101);
    }
    every_gf8_field!(gf8);
    check_add_gather::<Gf16>(0x7303);
    check_add_gather::<Flat16>(0x7311);
    check_add_gather::<Flat32>(0x7312);
    check_add_gather::<Flat64>(0x7313);
    check_add_gather::<Gf64>(0x7404);
    check_add_gather::<FanPaar8Field>(0x7505);
    // The prime fields fold modularly, not by XOR: their addition must stay
    // exact through the defaulted semantic path.
    check_add_gather::<Mersenne31>(0x7606);

    let region = vec![0xffu8; 128];
    let offsets = [0u32, 0, 64, 64, 0];
    let mut got = vec![0xffu8; 64];
    let mut want = got.clone();
    ops::add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut got, &offsets, &region);
    oracle_add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut want, &region, &offsets);
    assert_eq!(got, want);
}

#[test]
fn add_gather_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let region = [0u8; 80];
    let dst = [0u8; 40];
    rejects_untouched(&dst, "add_gather_offsets", |d| {
        ops::add_gather_offsets::<F>(d, &[0, 48], &region);
    });
}

fn check_mul_gather_offsets_matches_staged_for<F: FieldBuffer>(seed: u64) {
    const SOURCE_COUNTS: [usize; 4] = [0, 1, 5, 41];
    for &live in &GATHER_DST_BYTES {
        if !live.is_multiple_of(F::BYTES) {
            continue;
        }
        // Six rows the size of `dst`, so offsets repeat, overlap, and hit
        // the last row exactly.
        let mut region = noise(live * 6, seed_for::<F>(seed) ^ live as u64);
        canon::<F>(&mut region);
        for &count in &SOURCE_COUNTS {
            let coeffs: Vec<Elem<F>> = (0..count)
                .map(|i| row_coeff::<F>(i, seed + i as u64))
                .collect();
            let offsets: Vec<u32> = (0..count).map(|i| ((i % 6) * live) as u32).collect();
            let refs: Vec<&[u8]> = offsets
                .iter()
                .map(|&start| &region[start as usize..start as usize + live])
                .collect();

            // Accumulation into a dirty-but-canonical destination.
            let mut got = noise(live, seed_for::<F>(seed).wrapping_add(0xb1b) ^ count as u64);
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::mul_add_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
            ops::mul_add_gather::<F>(&mut want, &coeffs, &refs);
            assert_eq!(got, want, "add, {live} bytes, {count} sources");

            // Overwrite ignores the prior destination.
            ops::mul_into_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
            ops::mul_into_gather::<F>(&mut want, &coeffs, &refs);
            assert_eq!(got, want, "into, {live} bytes, {count} sources");
        }
    }
}

#[test]
fn mul_gather_offsets_match_staged_gathers() {
    fn gf8<const POLY: u128>() {
        check_mul_gather_offsets_matches_staged_for::<FiniteField<2, 8, Polynomial<POLY>>>(0x7701);
    }
    every_gf8_field!(gf8);
    check_mul_gather_offsets_matches_staged_for::<Gf16>(0x7703);
    check_mul_gather_offsets_matches_staged_for::<FanPaar16Field>(0x7704);
    // The prime fields fold modularly, not by XOR: their offset gathers must
    // stay exact through the defaulted semantic path.
    check_mul_gather_offsets_matches_staged_for::<Mersenne31>(0x7705);
    check_mul_gather_offsets_matches_staged_for::<Goldilocks>(0x7706);
    check_mul_gather_offsets_matches_staged_for::<QuadMersenne31>(0x7707);
    check_mul_gather_offsets_matches_staged_for::<ResidueU32>(0x7708);
}

#[test]
fn mul_gather_offsets_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let region = [0u8; 64];
    let dst = [0u8; 8];
    rejects_untouched(&dst, "mul_add_gather_offsets", |d| {
        ops::mul_add_gather_offsets::<F>(d, &[Elem::<F>::ONE; 2], &[0], &region);
    });
    rejects_untouched(&dst, "mul_into_gather_offsets", |d| {
        ops::mul_into_gather_offsets::<F>(d, &[Elem::<F>::ONE], &[0, 8], &region);
    });
    rejects_untouched(&[0u8; 3], "mul_add_gather_offsets: dst of 3 bytes", |d| {
        ops::mul_add_gather_offsets::<Gf16>(d, &[Elem::<Gf16>::ONE], &[0], &region);
    });
    rejects_untouched(
        &dst,
        "mul_add_gather_offsets: offset 1 (60) + 8 exceeds region",
        |d| {
            ops::mul_add_gather_offsets::<F>(d, &[Elem::<F>::ONE; 2], &[0, 60], &region);
        },
    );
    rejects_untouched(&dst, "mul_into_gather_offsets: offset", |d| {
        ops::mul_into_gather_offsets::<F>(d, &[Elem::<F>::ONE], &[u32::MAX], &region);
    });
}

// Ordered-basis and scalar-fallback bulk operations

fn fallback_single_row_matches_scalar_for<F: FieldBuffer>() {
    sweep_single_row_ops::<F>(6, 0x1700);

    // Row-interleaved addition and the unit gather over offset-addressed
    // sources take the defaulted semantic path too.
    let len = 9 * F::BYTES;
    let mut src = noise(len, 0x1818);
    canon::<F>(&mut src);
    let mut got = noise(len, 0x1919);
    canon::<F>(&mut got);
    let mut want = got.clone();
    ops::add_assign_rows::<F>(&mut got, 3 * F::BYTES, &src);
    oracle_add_assign_rows::<F>(&mut want, 3 * F::BYTES, &src);
    assert_eq!(got, want, "add_assign_rows");
    let region = noise(len * 3, 0x1a1a);
    let offsets = [0u32, len as u32, 2 * len as u32, len as u32];
    let mut want = got.clone();
    oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
    ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
    assert_eq!(got, want, "add_gather_offsets");

    // Pack/unpack round trip: canonical coordinates are fixed points.
    for &elems in &FALLBACK_ELEMS {
        let len = elems * F::BYTES;
        let src = noise(len, 0x1717 ^ elems as u64);
        let mut elems_out = vec![Elem::<F>::ZERO; elems];
        ops::unpack::<F>(&mut elems_out, &src);
        let mut repacked = vec![0u8; len];
        ops::pack::<F>(&mut repacked, &elems_out);
        assert_eq!(repacked, src, "pack/unpack round trip at {elems}");
    }
}

fn fallback_multi_row_matches_scalar_for<F: FieldBuffer>() {
    let raws = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        pattern_elem::<F>(0x53),
        pattern_elem::<F>(0xA7),
        pattern_elem::<F>(0xFF),
    ];
    for &row_elems in &FALLBACK_ROW_ELEMS {
        let row_len = row_elems * F::BYTES;
        let src = noise(row_len, 0x5151 ^ row_elems as u64);
        let coeffs: Vec<Elem<F>> = raws.to_vec();
        let nrows = coeffs.len();

        // Scatter: one source fans out to `nrows` contiguous rows.
        let mut want = noise(nrows * row_len, 0x6161);
        for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
            oracle_mul_add::<F>(row, coeff, &src);
        }
        let mut got = noise(nrows * row_len, 0x6161);
        ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
        assert_eq!(got, want, "scatter at {row_elems} elements");
        #[cfg(feature = "alloc")]
        {
            let vector = ops::CoeffVec::<F>::new(&coeffs);
            let mut got = noise(nrows * row_len, 0x6161);
            ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
            assert_eq!(got, want, "prepared scatter at {row_elems}");
        }

        // Gather: many sources fold into one row.
        let sources: Vec<Vec<u8>> = (0..nrows)
            .map(|index| noise(row_len, 0x7171 + index as u64))
            .collect();
        let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let mut want = noise(row_len, 0x7272);
        for (&coeff, &source) in coeffs.iter().zip(&refs) {
            oracle_mul_add::<F>(&mut want, coeff, source);
        }
        let mut got = noise(row_len, 0x7272);
        ops::mul_add_gather::<F>(&mut got, &coeffs, &refs);
        assert_eq!(got, want, "gather at {row_elems}");
        #[cfg(feature = "alloc")]
        {
            let vector = ops::CoeffVec::<F>::new(&coeffs);
            let mut got = noise(row_len, 0x7272);
            ops::mul_add_gather_with::<F>(&mut got, vector.as_ref(), &refs);
            assert_eq!(got, want, "prepared gather at {row_elems}");

            // Overwrite gathers start from garbage and match the accumulate
            // form from zero.
            let mut want = vec![0u8; row_len];
            for (&coeff, &source) in coeffs.iter().zip(&refs) {
                oracle_mul_add::<F>(&mut want, coeff, source);
            }
            let mut got = vec![0xFFu8; row_len];
            ops::mul_into_gather::<F>(&mut got, &coeffs, &refs);
            assert_eq!(got, want, "into_gather at {row_elems}");
            let mut got = vec![0xFFu8; row_len];
            ops::mul_into_gather_with::<F>(&mut got, vector.as_ref(), &refs);
            assert_eq!(got, want, "prepared into_gather at {row_elems}");
        }

        // Matrix and overwrite matrix: two terms of `nrows` coefficients.
        let terms: Vec<(Vec<Elem<F>>, Vec<u8>)> = (0..2)
            .map(|term| {
                (
                    (0..nrows)
                        .map(|row| raws[(term + row) % raws.len()])
                        .collect(),
                    noise(row_len, 0x8181 + term as u64),
                )
            })
            .collect();
        let term_refs: Vec<(&[Elem<F>], &[u8])> = terms
            .iter()
            .map(|(coeffs, src)| (coeffs.as_slice(), src.as_slice()))
            .collect();
        let mut want = noise(nrows * row_len, 0x8282);
        for &(cs, source) in &term_refs {
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(cs) {
                oracle_mul_add::<F>(row, coeff, source);
            }
        }
        let mut got = noise(nrows * row_len, 0x8282);
        ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &term_refs);
        assert_eq!(got, want, "matrix at {row_elems}");

        let mut want_zero = vec![0u8; nrows * row_len];
        for &(cs, source) in &term_refs {
            for (row, &coeff) in want_zero.chunks_exact_mut(row_len).zip(cs) {
                oracle_mul_add::<F>(row, coeff, source);
            }
        }
        let mut got = vec![0xFFu8; nrows * row_len];
        ops::mul_into_matrix::<F>(&mut got, row_len, nrows, &term_refs);
        assert_eq!(got, want_zero, "into_matrix at {row_elems}");
        #[cfg(feature = "alloc")]
        {
            let flat: Vec<Elem<F>> = terms
                .iter()
                .flat_map(|(cs, _)| cs.iter().copied())
                .collect();
            let matrix = ops::CoeffMatrix::<F>::from_source_major(2, nrows, &flat);
            let matrix_refs: Vec<&[u8]> = terms.iter().map(|(_, src)| src.as_slice()).collect();
            let mut got = noise(nrows * row_len, 0x8282);
            ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &matrix_refs);
            assert_eq!(got, want, "prepared matrix at {row_elems}");
            let mut got = vec![0xFFu8; nrows * row_len];
            ops::mul_into_matrix_with::<F>(&mut got, row_len, &matrix, &matrix_refs);
            assert_eq!(got, want_zero, "prepared into_matrix at {row_elems}");
        }

        // Scattered rows: contiguous (aligned) and one-element-gapped
        // (misaligned) starts, plus one out-of-order row pairing.
        for &(gap, shuffle) in &[(0usize, false), (F::BYTES, false), (F::BYTES, true)] {
            let stride = row_len + gap;
            let mut starts: Vec<usize> = (0..nrows).map(|row| row * stride).collect();
            if shuffle {
                starts.swap(0, nrows - 1);
            }
            let mut want = vec![0u8; nrows * stride];
            for &(cs, source) in &term_refs {
                for (&start, &coeff) in starts.iter().zip(cs) {
                    oracle_mul_add::<F>(&mut want[start..start + row_len], coeff, source);
                }
            }
            let mut got = vec![0u8; nrows * stride];
            ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &term_refs);
            assert_eq!(
                got, want,
                "matrix_at (gap {gap}, shuffled {shuffle}) at {row_elems}",
            );
        }
    }
}

#[test]
fn fallback_classes_bulk_match_scalar() {
    fallback_single_row_matches_scalar_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
    fallback_multi_row_matches_scalar_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
    fallback_single_row_matches_scalar_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
    fallback_multi_row_matches_scalar_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
    fallback_single_row_matches_scalar_for::<Custom8Row>();
    fallback_multi_row_matches_scalar_for::<Custom8Row>();
    fallback_single_row_matches_scalar_for::<Custom16Row>();
    fallback_multi_row_matches_scalar_for::<Custom16Row>();
    fallback_single_row_matches_scalar_for::<Custom32Row>();
    fallback_multi_row_matches_scalar_for::<Custom32Row>();
    fallback_single_row_matches_scalar_for::<Custom64Row>();
    fallback_multi_row_matches_scalar_for::<Custom64Row>();
    fallback_single_row_matches_scalar_for::<NormalBase16Row>();
    fallback_multi_row_matches_scalar_for::<NormalBase16Row>();
}

#[test]
fn structural_route_matches_pinned_and_custom_route_matches_oracle() {
    type Same16 = FiniteField<2, 16, Extension<SameRijndael16Spec, 2>>;
    type Custom16 = Custom16Row;

    // Deterministic raw words: boundary values and a spread over both bytes.
    let words = [0u16, 1, 0x53, 0xa7, 0x00ff, 0x0100, 0xbeef, 0xffff];
    for &a in &words {
        for &b in &words {
            let (x, y) = (Elem::<Same16>::from_raw(a), Elem::<Same16>::from_raw(b));
            // Field arithmetic follows the pinned Rijndael16 route.
            let pinned = Elem::<Gf16>::from_raw(a).mul(Elem::<Gf16>::from_raw(b));
            assert_eq!(
                FieldElem::mul(x, y).to_raw(),
                pinned.to_raw(),
                "same-structure mul {a:#x} * {b:#x}"
            );
            assert_eq!(
                FieldElem::square(x).to_raw(),
                Elem::<Gf16>::from_raw(a).square().to_raw(),
                "same-structure square {a:#x}"
            );
        }
    }

    // Dispatched buffers: the same-structure row produces the pinned
    // field's bytes; the custom row produces its own oracle bytes.
    for &len in LENGTHS.iter() {
        let src = noise(len, 0x53a7);
        for byte in [0u8, 1, 0x53, 0xa7] {
            let coeff = pattern_elem::<Same16>(byte);
            let mut got = noise(len, 0xb2);
            let mut pinned = got.clone();
            ops::mul_add::<Same16>(&mut got, coeff, &src);
            ops::mul_add::<Gf16>(&mut pinned, pattern_elem::<Gf16>(byte), &src);
            assert_eq!(
                got, pinned,
                "same-structure mul_add len {len} byte {byte:#x}"
            );

            let coeff = pattern_elem::<Custom16>(byte);
            let mut got = noise(len, 0xb2);
            let mut want = got.clone();
            ops::mul_add::<Custom16>(&mut got, coeff, &src);
            oracle_mul_add::<Custom16>(&mut want, coeff, &src);
            assert_eq!(got, want, "custom mul_add len {len} byte {byte:#x}");
        }
    }
}

// bulk_dot_product: byte-lane inner product over two packed rows

fn check_bulk_dot_product<F: FieldBuffer>() {
    let seed = seed_for::<F>(0xD07);
    for &n in &BULK_DOT_ELEMS {
        let len = n * F::BYTES;
        let a = noise(len, seed);
        let b = noise(len, seed + 0x100);
        let got = ops::dot_product::<F>(&a, &b);
        let want = oracle_dot_product::<F>(&a, &b);
        assert_eq!(got, want, "dot at {n} elements");
        // Commutativity and self-product (norm) come free from the same
        // oracle on swapped and aliased inputs.
        assert_eq!(
            ops::dot_product::<F>(&b, &a),
            want,
            "dot commutes at {n} elements"
        );
        assert_eq!(
            ops::dot_product::<F>(&a, &a),
            oracle_dot_product::<F>(&a, &a),
            "self dot at {n} elements"
        );
    }
}

#[test]
fn bulk_dot_product_matches_scalar_fold_on_every_family() {
    each_field!(
        check_bulk_dot_product,
        FiniteField<2, 8, Polynomial<AES>>,
        FiniteField<2, 8, Polynomial<RS>>,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        FiniteField<1_000_000_007, 1, Residue>,
        FiniteField<127, 1, Residue>,
        FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>,
        Flat4,
        Flat12,
        Flat13,
        Flat24,
        Flat64,
    );
}

#[test]
fn bulk_dot_product_empty_and_alias_dispositions() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    assert_eq!(ops::dot_product::<F>(&[], &[]), Elem::<F>::ZERO);
    assert_eq!(
        ops::dot_product::<Mersenne31>(&[], &[]),
        Elem::<Mersenne31>::ZERO
    );
    assert_eq!(
        ops::dot_product::<Goldilocks>(&[], &[]),
        Elem::<Goldilocks>::ZERO
    );
    // Over AES, 0x53 * 0xca is 0x01 (the AES test-vector product).
    assert_eq!(
        ops::dot_product::<F>(&[0x53], &[0xca]),
        Elem::<F>::from_raw(0x01)
    );
    assert_eq!(
        ops::dot_product::<F>(&[0u8; 4], &noise(4, 0xd10)),
        Elem::<F>::ZERO
    );
    let alias = [0xFFu8, 0xFF, 0xFF, 0xFF];
    let unit = [0x01u8, 0x00, 0x00, 0x00];
    let got = ops::dot_product::<Mersenne31>(&alias, &unit);
    let want = oracle_dot_product::<Mersenne31>(&alias, &unit);
    assert_eq!(got, want, "m31 alias lane folds like the scalar field");
    assert_eq!(got, m31(1), "0xFFFF_FFFF decodes to one");
    let g_alias = u64::MAX.to_le_bytes();
    let g_unit = 1u64.to_le_bytes();
    assert_eq!(
        ops::dot_product::<Goldilocks>(&g_alias, &g_unit),
        oracle_dot_product::<Goldilocks>(&g_alias, &g_unit),
        "goldilocks alias lane folds like the scalar field"
    );
    rejects_untouched(&[0u8; 0], "dot_product", |_d| {
        let _ = ops::dot_product::<F>(&[0u8; 4], &[0u8; 3]);
    });
    rejects_untouched(&[0u8; 0], "dot_product", |_d| {
        let _ = ops::dot_product::<Gf16>(&[0u8; 3], &[0u8; 3]);
    });
}

// inv/div rows: batch reciprocal and elementwise division

fn check_inv_div_rows<F: FieldBuffer>() {
    let seed = seed_for::<F>(0x1D1);
    for &n in &INV_DIV_ELEMS {
        let len = n * F::BYTES;
        let s = seed_for::<F>(seed);
        let src = noise(len, s);
        let num = noise(len, s + 0x100);
        // Interleave zeros so zero lanes are always in the mix: every
        // seventh lane of the divisor is zero, every eleventh of the
        // inversion source is zero.
        let mut sparse_src = src.clone();
        for (i, lane) in sparse_src.chunks_exact_mut(F::BYTES).enumerate() {
            if i % 11 == 7 {
                lane.fill(0);
            }
        }
        let mut sparse_den = num.clone();
        for (i, lane) in sparse_den.chunks_exact_mut(F::BYTES).enumerate() {
            if i % 7 == 3 {
                lane.fill(0);
            }
        }

        // inv_into matches the per-element oracle.
        let mut got = vec![0u8; len];
        let mut want = vec![0u8; len];
        ops::inv_into::<F>(&mut got, &sparse_src);
        oracle_inv_into::<F>(&mut want, &sparse_src);
        assert_eq!(got, want, "inv_into at {n} elements");

        // inv_assign matches the oracle on the same buffer.
        let mut got = sparse_src.clone();
        ops::inv_assign::<F>(&mut got);
        assert_eq!(got, want, "inv_assign at {n} elements");

        // div_elementwise matches the per-element oracle, in both forms.
        let mut got = vec![0u8; len];
        ops::div_elementwise_into::<F>(&mut got, &src, &sparse_den);
        let mut want = vec![0u8; len];
        oracle_div_elementwise::<F>(&mut want, &src, &sparse_den);
        assert_eq!(got, want, "div_elementwise at {n} elements");

        let mut got = src.clone();
        ops::div_elementwise_assign::<F>(&mut got, &sparse_den);
        assert_eq!(got, want, "div_elementwise_assign at {n} elements");

        // Involution up to canonicalization: inv(inv(x)) == x where
        // x != 0, but raw alias lanes come back canonical. Compare
        // against the scalar oracle's own round trip.
        let mut once = vec![0u8; len];
        let mut twice = vec![0u8; len];
        ops::inv_into::<F>(&mut once, &sparse_src);
        ops::inv_into::<F>(&mut twice, &once);
        let mut oracle_once = vec![0u8; len];
        let mut oracle_twice = vec![0u8; len];
        oracle_inv_into::<F>(&mut oracle_once, &sparse_src);
        oracle_inv_into::<F>(&mut oracle_twice, &oracle_once);
        assert_eq!(twice, oracle_twice, "inv involution at {n} elements");
    }
}

#[test]
fn inv_div_rows_match_scalar_oracle_on_every_family() {
    each_field!(
        check_inv_div_rows,
        FiniteField<2, 8, Polynomial<AES>>,
        FiniteField<2, 8, Polynomial<RS>>,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        FiniteField<1_000_000_007, 1, Residue>,
        FiniteField<127, 1, Residue>,
        FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>,
        GoldilocksSquared,
        Flat4,
        Flat12,
        Flat13,
        Flat24,
        Flat32,
        Flat64,
    );

    // An all-zero batch: inversion writes zero in every lane, division by an
    // all-zero divisor is all zero.
    type Aes = FiniteField<2, 8, Polynomial<AES>>;
    for len in [0usize, 1, 64, 65, 128] {
        let zeros = vec![0u8; len];
        let ones = vec![1u8; len];
        let mut got = vec![0xA5u8; len];
        ops::inv_into::<Aes>(&mut got, &zeros);
        assert_eq!(got, zeros, "all-zero inv_into at {len} bytes");
        let mut got = vec![0xA5u8; len];
        ops::div_elementwise_into::<Aes>(&mut got, &ones, &zeros);
        assert_eq!(got, zeros, "divide by all-zero at {len} bytes");
    }
    let zeros31 = vec![0u8; 64];
    let mut got = vec![0xA5u8; 64];
    ops::inv_into::<Mersenne31>(&mut got, &zeros31);
    assert_eq!(got, zeros31, "m31 all-zero inv_into");
    let mut got = vec![0xA5u8; 64];
    ops::div_elementwise_into::<Mersenne31>(&mut got, &zeros31, &zeros31);
    assert_eq!(got, zeros31, "m31 zero over zero");

    // Non-canonical lanes fold exactly as the scalar field does.
    let alias = [0xFFu8, 0xFF, 0xFF, 0xFF]; // == 1 mod 2^31 - 1
    let mut got = [0u8; 4];
    let mut want = [0u8; 4];
    ops::inv_into::<Mersenne31>(&mut got, &alias);
    oracle_inv_into::<Mersenne31>(&mut want, &alias);
    assert_eq!(got, want, "m31 alias inv folds like the scalar field");
    assert_eq!(got, [0x01, 0x00, 0x00, 0x00], "inv(1) == 1");
    let mut got = [0u8; 4];
    let mut want = [0u8; 4];
    ops::div_elementwise_into::<Mersenne31>(&mut got, &alias, &alias);
    oracle_div_elementwise::<Mersenne31>(&mut want, &alias, &alias);
    assert_eq!(got, want, "m31 alias div folds like the scalar field");
    assert_eq!(got, [0x01, 0x00, 0x00, 0x00], "1 / 1 == 1");
}

#[test]
fn inv_div_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    let dst = [0u8; 4];
    rejects_untouched(&dst, "inv_into", |d| {
        ops::inv_into::<F>(d, &[0u8; 3]);
    });
    rejects_untouched(&[0u8; 3], "inv_assign", |d| {
        ops::inv_assign::<Gf16>(d);
    });
    rejects_untouched(&dst, "div_elementwise_into", |d| {
        ops::div_elementwise_into::<F>(d, &[0u8; 4], &[0u8; 3]);
    });
    rejects_untouched(&dst, "div_elementwise_assign", |d| {
        ops::div_elementwise_assign::<F>(d, &[0u8; 5]);
    });
}

#[test]
fn canonicalize_geometry_rejects_before_writing() {
    let partial = [0xA5u8; 6];
    rejects_untouched(&partial, "canonicalize_into", |d| {
        ops::canonicalize_into::<MersenneResidue>(d, &[0x12; 6]);
    });
    rejects_untouched(&[0xA5u8; 8], "canonicalize_into", |d| {
        ops::canonicalize_into::<MersenneResidue>(d, &[0x12; 4]);
    });
}

// Zero and unit coefficients over noncanonical destination bytes

fn check_zero_accumulation_preserves_destination<F: FieldBuffer>() {
    let zero = Elem::<F>::ZERO;
    for lanes in ALIAS_LANES {
        let row_len = lanes * F::BYTES;
        let nrows = 3;
        let src = noise(row_len, 0x5a00 ^ lanes as u64);
        let srcs = [src.as_slice(), src.as_slice()];
        let zeros = [zero; 3];
        let terms = [(zeros.as_slice(), src.as_slice()), (&zeros[..], &src[..])];
        let untouched = vec![0xffu8; nrows * row_len];
        let label = |op: &str| format!("{}: {op} at {lanes} lanes", F::NAME);

        let mut got = untouched[..row_len].to_vec();
        ops::mul_add::<F>(&mut got, zero, &src);
        assert_eq!(got, untouched[..row_len], "{}", label("mul_add"));
        ops::mul_add_gather::<F>(&mut got, &zeros[..2], &srcs);
        assert_eq!(got, untouched[..row_len], "{}", label("mul_add_gather"));

        let mut got = untouched.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, &zeros, &src);
        assert_eq!(got, untouched, "{}", label("mul_add_scatter"));
        ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
        assert_eq!(got, untouched, "{}", label("mul_add_matrix"));
        let starts = [2 * row_len, 0, row_len];
        ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &terms);
        assert_eq!(got, untouched, "{}", label("mul_add_matrix_at"));

        #[cfg(feature = "alloc")]
        {
            let vector = ops::CoeffVec::<F>::new(&zeros);
            ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
            assert_eq!(got, untouched, "{}", label("mul_add_scatter_with"));
            let pair = ops::CoeffVec::<F>::new(&zeros[..2]);
            ops::mul_add_gather_with::<F>(&mut got[..row_len], pair.as_ref(), &srcs);
            assert_eq!(got, untouched, "{}", label("mul_add_gather_with"));
            let matrix = ops::CoeffMatrix::<F>::from_source_major(2, nrows, &[zero; 6]);
            ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &srcs);
            assert_eq!(got, untouched, "{}", label("mul_add_matrix_with"));
            ops::mul_add_matrix_at_with::<F>(&mut got, row_len, &starts, &matrix, &srcs);
            assert_eq!(got, untouched, "{}", label("mul_add_matrix_at_with"));
        }
    }
}

#[test]
fn zero_accumulation_preserves_noncanonical_destination_bytes() {
    each_field!(
        check_zero_accumulation_preserves_destination,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        MersenneResidue,
        GoldilocksResidue,
        FiniteField<101, 1, Residue>,
        FiniteField<2, 1, Residue>,
        FiniteField<2, 8, Polynomial<AES>>,
    );
    check_zero_rows_preserve_destination::<Mersenne31>(Elem::<Mersenne31>::from_raw(0x1234_5678));
    check_zero_rows_preserve_destination::<Goldilocks>(Elem::<Goldilocks>::from_raw(
        0x1234_5678_9abc_def0,
    ));
    let two = Elem::<QuadMersenne31>::ONE.add(Elem::ONE);
    check_zero_rows_preserve_destination::<QuadMersenne31>(two);
    check_zero_rows_preserve_destination::<MersenneResidue>(Elem::<MersenneResidue>::from_raw(3));
    check_zero_rows_preserve_destination::<GoldilocksResidue>(Elem::<GoldilocksResidue>::from_raw(
        3,
    ));
    type Small = FiniteField<101, 1, Residue>;
    check_zero_rows_preserve_destination::<Small>(Elem::<Small>::from_raw(3));
}

fn check_zero_rows_preserve_destination<F: FieldBuffer>(general: Elem<F>) {
    let (zero, one) = (Elem::<F>::ZERO, Elem::<F>::ONE);
    for lanes in ALIAS_LANES {
        let row_len = lanes * F::BYTES;
        let mut src = noise(row_len, 0x5b00 ^ lanes as u64);
        src[..F::BYTES].fill(0xff);
        let mut rows = noise(4 * row_len, 0x5c00 ^ lanes as u64);
        rows[..row_len].fill(0xff);
        rows[3 * row_len..].fill(0xff);
        let mut want = rows.clone();
        oracle_mul_add::<F>(&mut want[row_len..2 * row_len], one, &src);
        oracle_mul_add::<F>(&mut want[2 * row_len..3 * row_len], general, &src);
        let coeffs = [zero, one, general, zero];
        let label = |op: &str| format!("{}: {op} at {lanes} lanes", F::NAME);

        let mut got = rows.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
        assert_eq!(got, want, "{}", label("mul_add_scatter"));
        let mut got = rows.clone();
        ops::mul_add_matrix::<F>(&mut got, row_len, 4, &[(&coeffs, &src)]);
        assert_eq!(got, want, "{}", label("mul_add_matrix"));

        #[cfg(feature = "alloc")]
        {
            let mut got = rows.clone();
            let vector = ops::CoeffVec::<F>::new(&coeffs);
            ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
            assert_eq!(got, want, "{}", label("mul_add_scatter_with"));
            let mut got = rows.clone();
            let matrix = ops::CoeffMatrix::<F>::from_source_major(1, 4, &coeffs);
            ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &[&src]);
            assert_eq!(got, want, "{}", label("mul_add_matrix_with"));
        }

        // Scattered rows, out of order, with untouched gaps at `row_len` and
        // `3 * row_len`; zero rows and gaps hold noncanonical bytes.
        let starts = [4 * row_len, 0, 2 * row_len, 5 * row_len];
        let mut frame = noise(6 * row_len, 0x5d00 ^ lanes as u64);
        frame[row_len..2 * row_len].fill(0xff);
        frame[3 * row_len..].fill(0xff);
        let mut want = frame.clone();
        oracle_mul_add::<F>(&mut want[..row_len], one, &src);
        oracle_mul_add::<F>(&mut want[2 * row_len..3 * row_len], general, &src);
        let mut got = frame.clone();
        ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &[(&coeffs, &src)]);
        assert_eq!(got, want, "{}", label("mul_add_matrix_at"));
        #[cfg(feature = "alloc")]
        {
            let mut got = frame.clone();
            let matrix = ops::CoeffMatrix::<F>::from_source_major(1, 4, &coeffs);
            ops::mul_add_matrix_at_with::<F>(&mut got, row_len, &starts, &matrix, &[&src]);
            assert_eq!(got, want, "{}", label("mul_add_matrix_at_with"));
        }
    }
}

#[test]
fn zero_coefficient_matrices_still_validate_geometry() {
    type F = Mersenne31;
    let zero = [Elem::<F>::ZERO; 3];
    let src = [0xffu8; 8];
    let dst = vec![0xffu8; 24];
    let good = (zero.as_slice(), src.as_slice());

    rejects_untouched(&dst[..23], "mul_add_matrix: rows is 23 bytes", |d| {
        ops::mul_add_matrix::<F>(d, 8, 3, &[good]);
    });
    rejects_untouched(&dst, "mul_add_matrix: term supplies 2 coefficients", |d| {
        ops::mul_add_matrix::<F>(d, 8, 3, &[good, (&zero[..2], &src)]);
    });
    rejects_untouched(&dst, "overlap", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8, 12], &[good]);
    });
    rejects_untouched(
        &dst,
        "mul_add_matrix_at: term supplies 2 coefficients",
        |d| {
            ops::mul_add_matrix_at::<F>(d, 8, &[0, 8, 16], &[good, (&zero[..2], &src)]);
        },
    );
}

fn check_unit_overwrite_scatter_copies_source<F: FieldBuffer>() {
    let coeffs = [Elem::<F>::ZERO, Elem::<F>::ONE];
    for lanes in ALIAS_LANES {
        let row_len = lanes * F::BYTES;
        let src = vec![0xffu8; row_len];
        let mut rows = vec![0xa5u8; 3 * row_len];
        ops::mul_into_scatter::<F>(&mut rows, row_len, &coeffs, &src);
        let label = format!("{}: mul_into_scatter at {lanes} lanes", F::NAME);
        assert!(
            rows[..row_len].iter().all(|&byte| byte == 0),
            "{label}: zero row"
        );
        assert_eq!(&rows[row_len..2 * row_len], &src[..], "{label}: unit row");
        assert!(
            rows[2 * row_len..].iter().all(|&byte| byte == 0xa5),
            "{label}: tail"
        );
    }
}

#[test]
fn unit_overwrite_scatter_preserves_noncanonical_source_bytes() {
    each_field!(
        check_unit_overwrite_scatter_copies_source,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        FiniteField<101, 1, Residue>,
        FiniteField<2, 1, Residue>,
        MersenneResidue,
        GoldilocksResidue,
    );
}

fn check_padded_flat_lanes<F: FieldBuffer>(seed: u64) {
    let tag = F::NAME;
    assert!(
        F::DEGREE < F::STORAGE_BITS,
        "{tag}: a padded row has bits above its degree"
    );
    let lanes = 9usize;
    let len = lanes * F::BYTES;
    let values: Vec<Elem<F>> = (0..lanes)
        .map(|i| {
            let index = (i as u128 * 7 + 3) % (1u128 << F::DEGREE);
            Elem::<F>::from_index(index).expect("index below the order")
        })
        .collect();
    let mut canonical = vec![0u8; len];
    ops::pack::<F>(&mut canonical, &values);

    let pad_bits = F::STORAGE_BITS - F::DEGREE;
    let pad_mask: u8 = if pad_bits >= 8 {
        0xFF
    } else {
        0xFFu8 << (8 - pad_bits)
    };
    assert_ne!(pad_mask, 0, "{tag}: padded rows carry padding bits");

    let mut dirty = canonical.clone();
    for lane in dirty.chunks_exact_mut(F::BYTES) {
        lane[F::BYTES - 1] |= pad_mask;
    }
    assert!(ops::is_equal::<F>(&dirty, &canonical), "{tag}: equality");
    assert!(!ops::is_zero::<F>(&dirty), "{tag}: nonzero lanes");
    let mut fixed = dirty.clone();
    ops::canonicalize_assign::<F>(&mut fixed);
    assert_eq!(fixed, canonical, "{tag}: canonicalize");

    let mut padding = vec![0u8; len];
    for lane in padding.chunks_exact_mut(F::BYTES) {
        lane[F::BYTES - 1] = pad_mask;
    }
    assert!(ops::is_zero::<F>(&padding), "{tag}: padding is zero");
    let mut padding_fixed = padding.clone();
    ops::canonicalize_assign::<F>(&mut padding_fixed);
    assert!(
        ops::is_zero::<F>(&padding_fixed),
        "{tag}: padding canonicalizes to zero"
    );

    let dst = noise(len, seed);
    let src = noise(len, seed + 1);
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ZERO, &src);
    assert_eq!(got, dst, "{tag}: zero coefficient");

    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ONE, &src);
    let mut want = dst.clone();
    for (d, s) in want.iter_mut().zip(&src) {
        *d ^= s;
    }
    assert_eq!(got, want, "{tag}: unit coefficient");

    let coeff = values[1];
    assert!(!coeff.is_zero() && !coeff.is_one(), "{tag}: nontrivial");
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, coeff, &src);
    let mut want = dst.clone();
    oracle_mul_add::<F>(&mut want, coeff, &src);
    assert_eq!(got, want, "{tag}: nontrivial coefficient");

    let mut got = vec![0xA5u8; len];
    ops::mul_into::<F>(&mut got, Elem::<F>::ZERO, &src);
    assert!(got.iter().all(|&byte| byte == 0), "{tag}: mul_into zero");
    let mut got = vec![0xA5u8; len];
    ops::mul_into::<F>(&mut got, Elem::<F>::ONE, &src);
    assert_eq!(got, src, "{tag}: mul_into unit copies");
    let mut got = vec![0xA5u8; len];
    ops::mul_into::<F>(&mut got, coeff, &src);
    let mut want = vec![0u8; len];
    for (d, s) in want
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(s).mul(coeff));
    }
    assert_eq!(got, want, "{tag}: mul_into canonical");
}

#[test]
fn flat_padded_lanes_mask_padding_bits() {
    check_padded_flat_lanes::<Flat2>(0x8101);
    check_padded_flat_lanes::<Flat4>(0x8102);
    check_padded_flat_lanes::<Flat12>(0x8103);
    check_padded_flat_lanes::<Flat13>(0x8104);
    check_padded_flat_lanes::<Flat24>(0x8105);
}

fn check_canonicalize_into<F: FieldBuffer>(seed: u64) {
    for (case, lanes) in [0usize, 1, 7, 8, 9, 31, 33, 67].into_iter().enumerate() {
        let len = lanes * F::BYTES;
        let mut src = noise(len, seed_for::<F>(seed) ^ case as u64);
        if lanes > 0 {
            let value = Elem::<F>::from_index(1).expect("index below the order");
            F::encode(&mut src[..F::BYTES], value);
        }
        let original = src.clone();
        let mut want = src.clone();
        ops::canonicalize_assign::<F>(&mut want);
        let mut got = vec![0xA5u8; len];
        ops::canonicalize_into::<F>(&mut got, &src);
        assert_eq!(got, want, "lanes={lanes}");
        for (got_lane, src_lane) in got.chunks_exact(F::BYTES).zip(src.chunks_exact(F::BYTES)) {
            let mut lane = vec![0u8; F::BYTES];
            F::encode(&mut lane, F::decode(src_lane));
            assert_eq!(got_lane, lane, "lanes={lanes}");
        }
        assert_eq!(src, original, "src changed at lanes={lanes}");
    }
}

#[test]
fn canonicalize_into_matches_copy_then_canonicalize_across_families() {
    check_canonicalize_into::<Flat12>(0x9101);
    check_canonicalize_into::<Flat13>(0x9102);
    check_canonicalize_into::<Flat24>(0x9103);
    check_canonicalize_into::<Gf16>(0x9104);
    check_canonicalize_into::<FanPaar8Field>(0x9105);
    check_canonicalize_into::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(0x9106);
    check_canonicalize_into::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(0x9107);
    check_canonicalize_into::<FiniteField<7, 1, Residue>>(0x9108);
    check_canonicalize_into::<MersenneResidue>(0x9109);
    check_canonicalize_into::<Mersenne31>(0x910a);
    check_canonicalize_into::<Goldilocks>(0x910b);
    check_canonicalize_into::<QuadMersenne31>(0x910c);
    check_canonicalize_into::<GoldilocksSquared>(0x910d);
    check_canonicalize_into::<Custom16Row>(0x910e);
}

#[test]
fn canonicalize_into_reduces_goldilocks_aliases() {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const ALIASES: [u64; 3] = [P, P + 1, u64::MAX];

    fn check<F: FieldBuffer>(words: usize) {
        assert_eq!(F::BYTES, 8 * words, "long-lane width");
        for &lanes in &[1usize, 7, 8, 9, 31, 33] {
            let len = lanes * F::BYTES;
            let mut src = noise(len, 0x910f ^ lanes as u64);
            let injected = [0usize, lanes / 2, lanes - 1];
            for (round, &lane) in injected.iter().enumerate() {
                let alias = ALIASES[round].to_le_bytes();
                for word in src[lane * F::BYTES..(lane + 1) * F::BYTES].chunks_exact_mut(8) {
                    word.copy_from_slice(&alias);
                }
            }
            let original = src.clone();
            let mut got = vec![0xA5u8; len];
            ops::canonicalize_into::<F>(&mut got, &src);
            for (index, (got_lane, src_lane)) in got
                .chunks_exact(F::BYTES)
                .zip(src.chunks_exact(F::BYTES))
                .enumerate()
            {
                let mut want = vec![0u8; F::BYTES];
                F::encode(&mut want, F::decode(src_lane));
                assert_eq!(got_lane, want, "lanes={lanes} at lane {index}");
                if injected.contains(&index) {
                    assert_ne!(got_lane, src_lane, "alias at lane {index} is raw");
                }
            }
            assert_eq!(src, original, "src changed at lanes={lanes}");
        }
    }
    check::<Goldilocks>(1);
    check::<GoldilocksSquared>(2);
}

#[test]
fn flat_padded_lanes_canonicalize_into_a_separate_row() {
    fn check<F: FieldBuffer>() {
        assert!(
            F::DEGREE < F::STORAGE_BITS,
            "a padded row has bits above its degree"
        );
        let lanes = 9usize;
        let len = lanes * F::BYTES;
        let pad_bits = F::STORAGE_BITS - F::DEGREE;
        let pad_mask: u8 = if pad_bits >= 8 {
            0xFF
        } else {
            0xFFu8 << (8 - pad_bits)
        };

        let mut padding = vec![0u8; len];
        for lane in padding.chunks_exact_mut(F::BYTES) {
            lane[F::BYTES - 1] = pad_mask;
        }
        assert!(ops::is_zero::<F>(&padding), "padding is zero");
        let mut got = vec![0xA5u8; len];
        ops::canonicalize_into::<F>(&mut got, &padding);
        assert!(got.iter().all(|&byte| byte == 0), "padding zeroes");

        let values: Vec<Elem<F>> = (0..lanes)
            .map(|i| {
                let index = (i as u128 * 7 + 3) % (1u128 << F::DEGREE);
                Elem::<F>::from_index(index).expect("index below the order")
            })
            .collect();
        let mut canonical = vec![0u8; len];
        ops::pack::<F>(&mut canonical, &values);
        let mut got = vec![0u8; len];
        ops::canonicalize_into::<F>(&mut got, &canonical);
        assert_eq!(got, canonical, "canonical rows copy unchanged");
    }
    check::<Flat2>();
    check::<Flat4>();
    check::<Flat12>();
    check::<Flat13>();
    check::<Flat24>();
    check::<FiniteField<2, 2, Normal<0x7, 2>>>();
    check::<FiniteField<2, 4, Normal<0x13, 8>>>();
    check::<FiniteField<2, 2, Cantor<0x7, 2>>>();
    check::<FiniteField<2, 4, Cantor<0x13, 8>>>();
}

// batch_invert: scratch-based batch reciprocal over `Field`

fn batch_values<F: Field>(count: usize, seed: u64) -> Vec<Elem<F>> {
    (0..count)
        .map(|index| {
            if index % 5 == 4 {
                Elem::<F>::ZERO
            } else {
                let span = F::ORDER - 1;
                let lane = ((index as u128).wrapping_mul(seed as u128).wrapping_add(7) % span) + 1;
                Elem::<F>::from_index(lane).expect("index below the order")
            }
        })
        .collect()
}

fn check_batch_invert<F: Field>(tag: &str, src: &[Elem<F>]) {
    let dirty = Elem::<F>::from_index(F::ORDER - 1).expect("order above one");
    assert!(!dirty.is_zero(), "{tag}: the dirty fill is nonzero");

    // In place: dirty scratch and trailing oversized slots must not leak.
    let mut got = src.to_vec();
    let mut scratch = vec![dirty; src.len() + 3];
    ops::batch_invert_assign_scratch(&mut got, &mut scratch);
    for (index, (want, got)) in src.iter().zip(&got).enumerate() {
        assert_eq!(*got, want.inv(), "{tag}: assign entry {index}");
    }
    assert!(
        scratch[src.len()..].iter().all(|slot| *slot == dirty),
        "{tag}: assign scratch past the count changed"
    );

    // Overwrite: dirty destination, dirty scratch, source untouched.
    let mut got = vec![dirty; src.len()];
    let mut scratch = vec![dirty; src.len() + 3];
    ops::batch_invert_into_scratch(&mut got, src, &mut scratch);
    for (index, (want, got)) in src.iter().zip(&got).enumerate() {
        assert_eq!(*got, want.inv(), "{tag}: into entry {index}");
    }
    assert!(
        scratch[src.len()..].iter().all(|slot| *slot == dirty),
        "{tag}: into scratch past the count changed"
    );
}

fn check_batch_invert_geometry<F: Field>(tag: &str) {
    // Empty, singleton zero and nonzero, all-zero, and scattered zeros.
    check_batch_invert::<F>(tag, &[]);
    check_batch_invert::<F>(tag, &[Elem::<F>::ZERO]);
    check_batch_invert::<F>(&format!("{tag} one"), &batch_values::<F>(1, 0x51));
    let zeros = vec![Elem::<F>::ZERO; 7];
    check_batch_invert::<F>(tag, &zeros);
    for &count in &[2usize, 3, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128] {
        let tag = format!("{tag} {count}");
        check_batch_invert::<F>(&tag, &batch_values::<F>(count, 0x52 + count as u64));
    }
}

#[test]
fn batch_invert_scratch_matches_the_scalar_oracle() {
    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    type Rs8 = FiniteField<2, 8, Polynomial<RS>>;
    type Normal8 = FiniteField<2, 8, Normal<AES, 0x20>>;
    type Cantor8 = FiniteField<2, 8, Cantor<AES, 0x20>>;
    type FanPaar8Tower = FiniteField<2, 8, Extension<fgf::binary::FanPaar8, 2>>;
    type Residue101 = FiniteField<101, 1>;
    type Rijndael16Tower = FiniteField<2, 16, Extension<Rijndael16, 2>>;
    type Rijndael64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;
    type FanPaar2Tower = FiniteField<2, 2, Extension<FanPaar2, 2>>;
    type FanPaar4Tower = FiniteField<2, 4, Extension<FanPaar4, 2>>;
    type Flat3 = FiniteField<2, 3, Polynomial<0xB>>;
    type Normal4 = FiniteField<2, 2, Normal<0x7, 2>>;
    type Cantor16 = FiniteField<2, 4, Cantor<0x13, 8>>;

    check_batch_invert_geometry::<Flat2>("flat2");
    check_batch_invert_geometry::<Normal4>("normal4");
    check_batch_invert_geometry::<Flat3>("flat3");
    check_batch_invert_geometry::<Flat4>("flat4");
    check_batch_invert_geometry::<Cantor16>("cantor16");
    check_batch_invert_geometry::<Aes8>("aes8");
    check_batch_invert_geometry::<Rs8>("rs8");
    check_batch_invert_geometry::<Normal8>("normal8");
    check_batch_invert_geometry::<Cantor8>("cantor8");
    check_batch_invert_geometry::<FanPaar8Tower>("fanpaar8");
    check_batch_invert_geometry::<Residue101>("residue101");
    check_batch_invert_geometry::<Rijndael16Tower>("rijndael16");
    check_batch_invert_geometry::<Rijndael64Tower>("rijndael64");
    check_batch_invert_geometry::<FanPaar2Tower>("fanpaar2");
    check_batch_invert_geometry::<FanPaar4Tower>("fanpaar4");
    check_batch_invert_geometry::<Mersenne31>("m31");
    check_batch_invert_geometry::<Goldilocks>("goldilocks");
    check_batch_invert_geometry::<QuadMersenne31>("qm31");
}

#[test]
fn small_binary_recip_and_div_match_scalar_oracle() {
    type Poly4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Normal4 = FiniteField<2, 2, Normal<0x7, 2>>;
    type Cantor4 = FiniteField<2, 2, Cantor<0x7, 2>>;
    type Poly8 = FiniteField<2, 3, Polynomial<0xB>>;
    type Poly16 = FiniteField<2, 4, Polynomial<0x13>>;
    type Normal16 = FiniteField<2, 4, Normal<0x13, 8>>;
    type Cantor16 = FiniteField<2, 4, Cantor<0x13, 8>>;

    fn check<F: FieldBuffer>(tag: &str) {
        let lens = [
            0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256,
        ];
        for &len in &lens {
            let src: Vec<u8> = (0..len)
                .map(|i| {
                    if len == 256 {
                        i as u8
                    } else {
                        ((i.wrapping_mul(37) ^ (i >> 2)).wrapping_add(0xC0)) as u8
                    }
                })
                .collect();
            let rhs: Vec<u8> = (0..len)
                .map(|i| {
                    if i % 7 == 0 {
                        0xF0
                    } else {
                        (i.wrapping_mul(53).wrapping_add(0x81)) as u8
                    }
                })
                .collect();

            let mut want_inv = vec![0u8; len];
            oracle_inv_into::<F>(&mut want_inv, &src);
            let mut got = vec![0xA5u8; len];
            ops::inv_into::<F>(&mut got, &src);
            assert_eq!(got, want_inv, "{tag} inv_into len {len}");

            let mut got_assign = src.clone();
            ops::inv_assign::<F>(&mut got_assign);
            assert_eq!(got_assign, want_inv, "{tag} inv_assign len {len}");

            let mut want_div = vec![0u8; len];
            oracle_div_elementwise::<F>(&mut want_div, &src, &rhs);
            let mut got_div = vec![0x5Au8; len];
            ops::div_elementwise_into::<F>(&mut got_div, &src, &rhs);
            assert_eq!(got_div, want_div, "{tag} div_elementwise_into len {len}");

            let mut got_div_assign = src.clone();
            ops::div_elementwise_assign::<F>(&mut got_div_assign, &rhs);
            assert_eq!(
                got_div_assign, want_div,
                "{tag} div_elementwise_assign len {len}"
            );
        }
    }

    check::<Poly4>("poly4");
    check::<Normal4>("normal4");
    check::<Cantor4>("cantor4");
    check::<Poly8>("poly8");
    check::<Poly16>("poly16");
    check::<Normal16>("normal16");
    check::<Cantor16>("cantor16");
}

#[test]
fn small_binary_ops_match_scalar_oracle() {
    type Poly4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Normal4 = FiniteField<2, 2, Normal<0x7, 2>>;
    type Poly8 = FiniteField<2, 3, Polynomial<0xB>>;
    type Poly16 = FiniteField<2, 4, Polynomial<0x13>>;
    type Cantor16 = FiniteField<2, 4, Cantor<0x13, 8>>;

    fn check<F: FieldBuffer>(tag: &str) {
        let mask = (F::ORDER - 1) as u8;
        let one = Elem::<F>::ONE;
        let zero = Elem::<F>::ZERO;
        let mut coeffs = vec![zero, one];
        for raw in 1..F::ORDER {
            let elem = F::decode(&[raw as u8]);
            if elem != one {
                coeffs.push(elem);
                if coeffs.len() >= 5 {
                    break;
                }
            }
        }
        let raw_byte = |b: &mut [u8], elem: Elem<F>| {
            F::encode(b, elem);
        };
        let mut one_bytes = [0u8; 1];
        raw_byte(&mut one_bytes, one);
        let one_raw = one_bytes[0];
        let to_raw = |elem: Elem<F>| {
            let mut buf = [0u8; 1];
            F::encode(&mut buf, elem);
            buf[0]
        };
        let oracle_mul_add_small = |dst: &mut [u8], coeff: Elem<F>, src: &[u8]| {
            let c_raw = to_raw(coeff);
            if c_raw == 0 {
                return;
            }
            if c_raw == one_raw {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d ^= s;
                }
                return;
            }
            for (d, &s) in dst.iter_mut().zip(src) {
                let prod = to_raw(F::decode(&[s & mask]).mul(coeff));
                *d = (*d & mask) ^ prod;
            }
        };
        let oracle_mul_into_small = |dst: &mut [u8], coeff: Elem<F>, src: &[u8]| {
            let c_raw = to_raw(coeff);
            if c_raw == 0 {
                dst.fill(0);
                return;
            }
            if c_raw == one_raw {
                dst.copy_from_slice(src);
                return;
            }
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = to_raw(F::decode(&[s & mask]).mul(coeff));
            }
        };
        let oracle_mul_assign_small = |dst: &mut [u8], coeff: Elem<F>| {
            let c_raw = to_raw(coeff);
            if c_raw == one_raw {
                return;
            }
            if c_raw == 0 {
                dst.fill(0);
                return;
            }
            for d in dst.iter_mut() {
                *d = to_raw(F::decode(&[*d & mask]).mul(coeff));
            }
        };

        #[cfg(not(miri))]
        let lens = [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131];
        #[cfg(miri)]
        let lens = [0usize, 1, 15, 16, 17, 33];

        for &len in &lens {
            let a: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(37) ^ (i >> 2)).wrapping_add(0xC0) as u8)
                .collect();
            let b: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(53) ^ (i >> 1)).wrapping_add(0x90) as u8)
                .collect();

            // add_assign / sub_assign / add_gather_offsets
            let mut got_add = a.clone();
            let mut want_add = a.clone();
            ops::add_assign::<F>(&mut got_add, &b);
            for (d, &s) in want_add.iter_mut().zip(&b) {
                *d ^= s;
            }
            assert_eq!(got_add, want_add, "{tag} add_assign len {len}");

            let mut got_sub = a.clone();
            ops::sub_assign::<F>(&mut got_sub, &b);
            assert_eq!(got_sub, want_add, "{tag} sub_assign len {len}");

            if len > 0 {
                let mut region = a.clone();
                region.extend_from_slice(&b);
                let offsets = [0u32, len as u32];
                let mut got_go = a.clone();
                ops::add_gather_offsets::<F>(&mut got_go, &offsets, &region);
                let mut want_go = a.clone();
                for (d, &s) in want_go.iter_mut().zip(&b) {
                    *d ^= s;
                }
                for (d, &s) in want_go.iter_mut().zip(&a) {
                    *d ^= s;
                }
                assert_eq!(got_go, want_go, "{tag} add_gather_offsets len {len}");
            }

            // mul_add / mul_into / mul_assign
            for &coeff in &coeffs {
                let mut got_ma = a.clone();
                let mut want_ma = a.clone();
                ops::mul_add::<F>(&mut got_ma, coeff, &b);
                oracle_mul_add_small(&mut want_ma, coeff, &b);
                assert_eq!(got_ma, want_ma, "{tag} mul_add len {len}");

                let mut got_mi = vec![0x5Au8; len];
                let mut want_mi = vec![0x5Au8; len];
                ops::mul_into::<F>(&mut got_mi, coeff, &b);
                oracle_mul_into_small(&mut want_mi, coeff, &b);
                assert_eq!(got_mi, want_mi, "{tag} mul_into len {len}");

                let mut got_mas = a.clone();
                let mut want_mas = a.clone();
                ops::mul_assign::<F>(&mut got_mas, coeff);
                oracle_mul_assign_small(&mut want_mas, coeff);
                assert_eq!(got_mas, want_mas, "{tag} mul_assign len {len}");
            }

            // mul_elementwise / mul_elementwise_assign / dot_product
            let mut want_me = vec![0u8; len];
            let mut want_dot = zero;
            for ((d, &x), &y) in want_me.iter_mut().zip(&a).zip(&b) {
                let prod = F::decode(&[x & mask]).mul(F::decode(&[y & mask]));
                *d = to_raw(prod);
                want_dot = want_dot.add(prod);
            }
            let mut got_me = vec![0xA5u8; len];
            ops::mul_elementwise_into::<F>(&mut got_me, &a, &b);
            assert_eq!(got_me, want_me, "{tag} mul_elementwise_into len {len}");

            let mut got_mea = a.clone();
            ops::mul_elementwise_assign::<F>(&mut got_mea, &b);
            assert_eq!(got_mea, want_me, "{tag} mul_elementwise_assign len {len}");

            assert_eq!(
                ops::dot_product::<F>(&a, &b),
                want_dot,
                "{tag} dot_product len {len}"
            );
        }

        // scatter / gather / matrix covering empty, single, ROW_GROUP=4, and TERM_CHUNK=16 boundaries
        let row_lens = [0usize, 1, 17, 65];
        for &row_len in &row_lens {
            let src: Vec<u8> = (0..row_len)
                .map(|i| (i.wrapping_mul(41).wrapping_add(0xC3)) as u8)
                .collect();
            let scatter_coeffs: Vec<Elem<F>> = (0..18).map(|i| coeffs[i % coeffs.len()]).collect();

            // Empty scatter
            let mut empty_rows: Vec<u8> = Vec::new();
            ops::mul_add_scatter::<F>(&mut empty_rows, row_len, &[], &src);
            ops::mul_into_scatter::<F>(&mut empty_rows, row_len, &[], &src);

            let mut rows_add = vec![0xE5u8; scatter_coeffs.len() * row_len];
            let mut want_rows_add = rows_add.clone();
            ops::mul_add_scatter::<F>(&mut rows_add, row_len, &scatter_coeffs, &src);
            for (row, &c) in want_rows_add
                .chunks_mut(row_len.max(1))
                .zip(&scatter_coeffs)
            {
                if row_len > 0 {
                    oracle_mul_add_small(row, c, &src);
                }
            }
            assert_eq!(
                rows_add, want_rows_add,
                "{tag} mul_add_scatter rl {row_len}"
            );

            let mut rows_into = vec![0x7Du8; scatter_coeffs.len() * row_len];
            let mut want_rows_into = rows_into.clone();
            ops::mul_into_scatter::<F>(&mut rows_into, row_len, &scatter_coeffs, &src);
            for (row, &c) in want_rows_into
                .chunks_mut(row_len.max(1))
                .zip(&scatter_coeffs)
            {
                if row_len > 0 {
                    oracle_mul_into_small(row, c, &src);
                }
            }
            assert_eq!(
                rows_into, want_rows_into,
                "{tag} mul_into_scatter rl {row_len}"
            );

            // Gather (0, 1, and 18 terms)
            let mut g_add_empty = vec![0xD2u8; row_len];
            let mut g_into_empty = vec![0xD2u8; row_len];
            ops::mul_add_gather::<F>(&mut g_add_empty, &[], &[]);
            ops::mul_into_gather::<F>(&mut g_into_empty, &[], &[]);
            assert_eq!(g_add_empty, vec![0xD2u8; row_len]);
            assert_eq!(g_into_empty, vec![0u8; row_len]);

            let src_vecs: Vec<Vec<u8>> = (0..18)
                .map(|t| {
                    (0..row_len)
                        .map(|i| (i.wrapping_mul(19 + t).wrapping_add(0xA0 + t)) as u8)
                        .collect()
                })
                .collect();
            let src_refs: Vec<&[u8]> = src_vecs.iter().map(Vec::as_slice).collect();
            for &nterms in &[1usize, 18] {
                let mut g_add = vec![0xF3u8; row_len];
                let mut want_g_add = g_add.clone();
                ops::mul_add_gather::<F>(
                    &mut g_add,
                    &scatter_coeffs[..nterms],
                    &src_refs[..nterms],
                );
                for (&c, &s) in scatter_coeffs[..nterms].iter().zip(&src_refs[..nterms]) {
                    oracle_mul_add_small(&mut want_g_add, c, s);
                }
                assert_eq!(
                    g_add, want_g_add,
                    "{tag} mul_add_gather rl {row_len} terms {nterms}"
                );

                let mut g_into = vec![0x4Bu8; row_len];
                let mut want_g_into = vec![0u8; row_len];
                ops::mul_into_gather::<F>(
                    &mut g_into,
                    &scatter_coeffs[..nterms],
                    &src_refs[..nterms],
                );
                for (&c, &s) in scatter_coeffs[..nterms].iter().zip(&src_refs[..nterms]) {
                    oracle_mul_add_small(&mut want_g_into, c, s);
                }
                assert_eq!(
                    g_into, want_g_into,
                    "{tag} mul_into_gather rl {row_len} terms {nterms}"
                );
            }

            // Matrix (0 rows, 0 terms, and 5 rows x 18 terms)
            let mut m_empty: Vec<u8> = Vec::new();
            ops::mul_add_matrix::<F>(&mut m_empty, row_len, 0, &[]);
            ops::mul_into_matrix::<F>(&mut m_empty, row_len, 0, &[]);

            let nrows = 5usize;
            let mut m_add_empty = vec![0xC1u8; nrows * row_len];
            let mut m_into_empty = vec![0xC1u8; nrows * row_len];
            ops::mul_add_matrix::<F>(&mut m_add_empty, row_len, nrows, &[]);
            ops::mul_into_matrix::<F>(&mut m_into_empty, row_len, nrows, &[]);
            assert_eq!(m_add_empty, vec![0xC1u8; nrows * row_len]);
            assert_eq!(m_into_empty, vec![0u8; nrows * row_len]);

            let coeff_cols: Vec<Vec<Elem<F>>> = (0..18)
                .map(|t| (0..nrows).map(|r| coeffs[(t + r) % coeffs.len()]).collect())
                .collect();
            let terms: Vec<(&[Elem<F>], &[u8])> = coeff_cols
                .iter()
                .zip(&src_refs)
                .map(|(cs, &s)| (cs.as_slice(), s))
                .collect();

            let mut m_add = vec![0xB7u8; nrows * row_len];
            let mut want_m_add = m_add.clone();
            ops::mul_add_matrix::<F>(&mut m_add, row_len, nrows, &terms);
            for (r, row) in want_m_add
                .chunks_mut(row_len.max(1))
                .take(nrows)
                .enumerate()
            {
                if row_len > 0 {
                    for &(cs, s) in &terms {
                        oracle_mul_add_small(row, cs[r], s);
                    }
                }
            }
            assert_eq!(m_add, want_m_add, "{tag} mul_add_matrix rl {row_len}");

            let mut m_into = vec![0x69u8; nrows * row_len];
            let mut want_m_into = vec![0u8; nrows * row_len];
            ops::mul_into_matrix::<F>(&mut m_into, row_len, nrows, &terms);
            for (r, row) in want_m_into
                .chunks_mut(row_len.max(1))
                .take(nrows)
                .enumerate()
            {
                if row_len > 0 {
                    for &(cs, s) in &terms {
                        oracle_mul_add_small(row, cs[r], s);
                    }
                }
            }
            assert_eq!(m_into, want_m_into, "{tag} mul_into_matrix rl {row_len}");
        }
    }

    check::<Poly4>("poly4");
    check::<Normal4>("normal4");
    check::<Poly8>("poly8");
    check::<Poly16>("poly16");
    check::<Cantor16>("cantor16");
}

#[test]
fn gf8_recip_and_div_match_scalar_oracle() {
    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    type Rs8 = FiniteField<2, 8, Polynomial<RS>>;
    type Normal8 = FiniteField<2, 8, Normal<AES, 0x20>>;
    type Cantor8 = FiniteField<2, 8, Cantor<AES, 0x20>>;
    type FanPaar8Tower = FiniteField<2, 8, Extension<fgf::binary::FanPaar8, 2>>;
    type Residue101 = FiniteField<101, 1>;

    fn check<F: FieldBuffer>(tag: &str) {
        let lens = [
            0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256, 4096, 4097, 8193,
        ];
        for &len in &lens {
            let src: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(17) ^ i >> 3) % (F::ORDER.min(256) as usize)) as u8)
                .collect();
            let rhs: Vec<u8> = (0..len)
                .map(|i| {
                    if i % 11 == 0 {
                        0
                    } else {
                        ((i.wrapping_mul(29).wrapping_add(3)) % (F::ORDER.min(256) as usize)) as u8
                    }
                })
                .collect();

            let mut want_inv = vec![0u8; len];
            oracle_inv_into::<F>(&mut want_inv, &src);
            let mut got = vec![0xA5u8; len];
            ops::inv_into::<F>(&mut got, &src);
            assert_eq!(got, want_inv, "{tag} inv_into len {len}");

            let mut got_assign = src.clone();
            ops::inv_assign::<F>(&mut got_assign);
            assert_eq!(got_assign, want_inv, "{tag} inv_assign len {len}");

            let mut want_div = vec![0u8; len];
            oracle_div_elementwise::<F>(&mut want_div, &src, &rhs);
            let mut got_div = vec![0x5Au8; len];
            ops::div_elementwise_into::<F>(&mut got_div, &src, &rhs);
            assert_eq!(got_div, want_div, "{tag} div_elementwise_into len {len}");

            let mut got_div_assign = src.clone();
            ops::div_elementwise_assign::<F>(&mut got_div_assign, &rhs);
            assert_eq!(
                got_div_assign, want_div,
                "{tag} div_elementwise_assign len {len}"
            );
        }
        // Exhaustive 0..=255 sweep for byte-wide fields.
        if F::ORDER == 256 {
            let all: Vec<u8> = (0..=255u8).collect();
            let mut want = vec![0u8; 256];
            oracle_inv_into::<F>(&mut want, &all);
            let mut got = vec![0u8; 256];
            ops::inv_into::<F>(&mut got, &all);
            assert_eq!(got, want, "{tag} inv_into exhaustive");
            let mut got_div = vec![0u8; 256];
            let zeros = vec![0u8; 256];
            ops::div_elementwise_into::<F>(&mut got_div, &all, &zeros);
            assert_eq!(got_div, zeros, "{tag} div by zero");
        }
    }

    check::<Aes8>("aes8");
    check::<Rs8>("rs8");
    check::<Normal8>("normal8");
    check::<Cantor8>("cantor8");
    check::<FanPaar8Tower>("fanpaar8");
    check::<Residue101>("residue101");
}

#[test]
#[should_panic(expected = "batch_invert_assign_scratch: scratch")]
fn batch_invert_assign_scratch_rejects_a_short_scratch() {
    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    let mut values = [Elem::<Aes8>::ONE; 2];
    let mut scratch = [Elem::<Aes8>::ZERO; 1];
    ops::batch_invert_assign_scratch(&mut values, &mut scratch);
}

#[test]
#[should_panic(expected = "batch_invert_into_scratch: dst")]
fn batch_invert_into_scratch_rejects_a_length_mismatch() {
    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    let src = [Elem::<Aes8>::ONE; 2];
    let mut dst = [Elem::<Aes8>::ONE; 1];
    let mut scratch = [Elem::<Aes8>::ZERO; 2];
    ops::batch_invert_into_scratch(&mut dst, &src, &mut scratch);
}

#[test]
#[should_panic(expected = "batch_invert_into_scratch: scratch")]
fn batch_invert_into_scratch_rejects_a_short_scratch() {
    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    let src = [Elem::<Aes8>::ONE; 2];
    let mut dst = [Elem::<Aes8>::ONE; 2];
    let mut scratch = [Elem::<Aes8>::ZERO; 1];
    ops::batch_invert_into_scratch(&mut dst, &src, &mut scratch);
}

// Additive butterflies over binary fields, and the DIT stage

fn oracle_butterfly_forward<F: FieldBuffer>(low: &mut [u8], high: &mut [u8], coeff: Elem<F>) {
    for (l, h) in low
        .chunks_exact_mut(F::BYTES)
        .zip(high.chunks_exact_mut(F::BYTES))
    {
        let (u, v) = (F::decode(l), F::decode(h));
        let crossed = u.add(v.mul(coeff));
        F::encode(l, crossed);
        F::encode(h, v.add(crossed));
    }
}

fn oracle_butterfly_inverse<F: FieldBuffer>(low: &mut [u8], high: &mut [u8], coeff: Elem<F>) {
    for (l, h) in low
        .chunks_exact_mut(F::BYTES)
        .zip(high.chunks_exact_mut(F::BYTES))
    {
        let (u, v) = (F::decode(l), F::decode(h));
        let crossed = v.add(u);
        F::encode(h, crossed);
        F::encode(l, u.add(crossed.mul(coeff)));
    }
}

fn canonical_butterfly_lanes<F: FieldBuffer>(lanes: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; lanes * F::BYTES];
    let mut state = u128::from(seed);
    for lane in out.chunks_exact_mut(F::BYTES) {
        let value =
            <Elem<F> as FieldElem>::from_index(state % F::ORDER).expect("index below the order");
        F::encode(lane, value);
        state = state.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(1);
    }
    out
}

fn butterfly_differential_for<F: BinaryField + FieldBuffer>() {
    let tag = F::NAME;
    let coeffs = [
        <Elem<F> as FieldElem>::ZERO,
        <Elem<F> as FieldElem>::ONE,
        <Elem<F> as FieldElem>::from_index(F::ORDER / 2).expect("half the order is a valid index"),
    ];
    for len in LENGTHS {
        if !len.is_multiple_of(F::BYTES) {
            continue;
        }
        let lanes = len / F::BYTES;
        let low = canonical_butterfly_lanes::<F>(lanes, 0x71);
        let high = canonical_butterfly_lanes::<F>(lanes, 0x72);
        for coeff in coeffs {
            let prepared = ops::Coeff::<F>::new(coeff);

            let mut forward = (low.clone(), high.clone());
            ops::butterfly_additive_forward_assign::<F>(&mut forward.0, &mut forward.1, coeff);
            let mut want = (low.clone(), high.clone());
            oracle_butterfly_forward::<F>(&mut want.0, &mut want.1, coeff);
            assert_eq!(
                forward, want,
                "{tag}: forward lanes len {len} coeff {coeff:?}"
            );

            let mut forward_prepared = (low.clone(), high.clone());
            ops::butterfly_additive_forward_assign_with::<F>(
                &mut forward_prepared.0,
                &mut forward_prepared.1,
                &prepared,
            );
            assert_eq!(
                forward_prepared, forward,
                "{tag}: prepared forward len {len}"
            );

            ops::butterfly_additive_inverse_assign::<F>(&mut forward.0, &mut forward.1, coeff);
            assert_eq!(
                forward.0, low,
                "{tag}: forward-inverse round trip len {len}"
            );
            assert_eq!(
                forward.1, high,
                "{tag}: forward-inverse round trip len {len}"
            );

            let mut inverse = (low.clone(), high.clone());
            ops::butterfly_additive_inverse_assign::<F>(&mut inverse.0, &mut inverse.1, coeff);
            let mut want = (low.clone(), high.clone());
            oracle_butterfly_inverse::<F>(&mut want.0, &mut want.1, coeff);
            assert_eq!(
                inverse, want,
                "{tag}: inverse lanes len {len} coeff {coeff:?}"
            );

            let mut inverse_prepared = (low.clone(), high.clone());
            ops::butterfly_additive_inverse_assign_with::<F>(
                &mut inverse_prepared.0,
                &mut inverse_prepared.1,
                &prepared,
            );
            assert_eq!(
                inverse_prepared, inverse,
                "{tag}: prepared inverse len {len}"
            );

            ops::butterfly_additive_forward_assign::<F>(&mut inverse.0, &mut inverse.1, coeff);
            assert_eq!(
                inverse.0, low,
                "{tag}: inverse-forward round trip len {len}"
            );
            assert_eq!(
                inverse.1, high,
                "{tag}: inverse-forward round trip len {len}"
            );
        }
    }
}

#[test]
fn butterfly_matches_the_oracle_on_every_binary_family() {
    butterfly_differential_for::<FiniteField<2, 8, Polynomial<AES>>>();
    butterfly_differential_for::<FiniteField<2, 8, Polynomial<RS>>>();
    butterfly_differential_for::<Gf16>();
    butterfly_differential_for::<Gf32>();
    butterfly_differential_for::<Gf64>();
    butterfly_differential_for::<FanPaar8Field>();
    butterfly_differential_for::<FanPaar16Field>();
    butterfly_differential_for::<Flat2>();
    butterfly_differential_for::<Flat16>();
    butterfly_differential_for::<FiniteField<2, 2, Normal<0x7, 2>>>();
    butterfly_differential_for::<FiniteField<2, 4, Cantor<0x13, 8>>>();
    butterfly_differential_for::<Custom8Row>();
    butterfly_differential_for::<Custom32Row>();
}

#[test]
fn butterfly_geometry_rejects_before_writing() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
    rejects_untouched(&[0u8; 8], "butterfly_additive_forward_assign: low", |d| {
        let (mut low, mut high) = (d.to_vec(), vec![0u8; 9]);
        ops::butterfly_additive_forward_assign::<F>(&mut low, &mut high, Elem::<F>::ZERO);
    });
    rejects_untouched(&[0u8; 1], "butterfly_additive_inverse_assign: low", |d| {
        let mut low = d.to_vec();
        let mut high = d.to_vec();
        ops::butterfly_additive_inverse_assign::<Gf16>(
            &mut low,
            &mut high,
            <Elem<Gf16> as FieldElem>::ZERO,
        );
    });
    #[cfg(feature = "alloc")]
    {
        rejects_untouched(
            &[0u8; 4],
            "butterfly_additive_forward_assign_with: low",
            |d| {
                let (mut low, mut high) = (d.to_vec(), vec![0u8; 8]);
                let prepared = ops::Coeff::<Gf16>::new(<Elem<Gf16> as FieldElem>::ZERO);
                ops::butterfly_additive_forward_assign_with::<Gf16>(&mut low, &mut high, &prepared);
            },
        );
        rejects_untouched(
            &[0u8; 1],
            "butterfly_additive_inverse_assign_with: low",
            |d| {
                let (mut low, mut high) = (d.to_vec(), vec![0u8; 1]);
                let prepared = ops::Coeff::<Gf16>::new(<Elem<Gf16> as FieldElem>::ZERO);
                ops::butterfly_additive_inverse_assign_with::<Gf16>(&mut low, &mut high, &prepared);
            },
        );
    }
}

#[test]
fn butterfly_writes_canonical_lanes_over_the_padded_flat_field() {
    // GF(4)/0x7 stores one element in a byte with six padding bits. A
    // padded input lane must not leak its padding into either output
    // lane, on any entry: with `c = 0`, `low = [0x81]` (element 1 with
    // padding) and `high = [0x02]` (element 2), the forward step is
    // `(1, 2 ^ 1) = ([0x01], [0x03])`.
    let mut low = [0x81u8];
    let mut high = [0x02u8];
    ops::butterfly_additive_forward_assign::<Flat2>(
        &mut low,
        &mut high,
        <Elem<Flat2> as FieldElem>::ZERO,
    );
    assert_eq!(low, [0x01]);
    assert_eq!(high, [0x03]);

    let mut low = [0x81u8];
    let mut high = [0x02u8];
    let prepared = ops::Coeff::<Flat2>::new(<Elem<Flat2> as FieldElem>::ZERO);
    ops::butterfly_additive_forward_assign_with::<Flat2>(&mut low, &mut high, &prepared);
    assert_eq!(low, [0x01]);
    assert_eq!(high, [0x03]);

    // The inverse step crosses first: `high ← 2 ^ 1`, `low ← 1`.
    let mut low = [0x81u8];
    let mut high = [0x02u8];
    ops::butterfly_additive_inverse_assign::<Flat2>(
        &mut low,
        &mut high,
        <Elem<Flat2> as FieldElem>::ZERO,
    );
    assert_eq!(low, [0x01]);
    assert_eq!(high, [0x03]);

    let mut low = [0x81u8];
    let mut high = [0x02u8];
    ops::butterfly_additive_inverse_assign_with::<Flat2>(&mut low, &mut high, &prepared);
    assert_eq!(low, [0x01]);
    assert_eq!(high, [0x03]);
}

// butterfly_dit_stage

fn prime_lane_words(p: u64) -> Vec<u64> {
    vec![
        0,
        1,
        p - 1,
        p,
        p + 1,
        p.wrapping_mul(2),
        u64::from(u32::MAX),
        u64::MAX,
        7,
        123_456_789,
    ]
}

fn packed_raw_lanes<F: FieldBuffer>(lanes: usize, words: &[u64]) -> Vec<u8> {
    let mut rows = Vec::with_capacity(lanes * F::BYTES);
    for k in 0..lanes {
        let bytes = words[k % words.len()].to_le_bytes();
        rows.extend_from_slice(&bytes[..F::BYTES]);
    }
    rows
}

fn butterfly_expectation<F: FieldBuffer>(
    rows: &[u8],
    row_len: usize,
    twiddles: &[Elem<F>],
) -> Vec<u8> {
    let half = twiddles.len();
    let half_bytes = half * row_len;
    let mut want = rows.to_vec();
    for block in want.chunks_exact_mut(2 * half_bytes) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        for ((low, high), &t) in lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .zip(twiddles)
        {
            for (l, h) in low
                .chunks_exact_mut(F::BYTES)
                .zip(high.chunks_exact_mut(F::BYTES))
            {
                let u = F::decode(l);
                let v = F::decode(h);
                let w = v.mul(t);
                F::encode(l, u.add(w));
                F::encode(h, u.sub(w));
            }
        }
    }
    want
}

fn butterfly_twiddles<F: FieldBuffer>(half: usize) -> Vec<Elem<F>> {
    (0..half)
        .map(|j| {
            let index = match j % 6 {
                0 => 0u128,
                1 => 1,
                2 => F::ORDER / 3,
                3 => F::ORDER - 1,
                4 => F::ORDER / 2,
                _ => (7 * (j as u128 + 1)) % F::ORDER,
            };
            Elem::<F>::from_index(index % F::ORDER)
                .unwrap_or_else(|_| Elem::<F>::from_index(1).expect("one is in range"))
        })
        .collect()
}

#[test]
fn butterfly_dit_stage_matches_scalar_oracle() {
    const BLOCKS: usize = 2;
    fn run<F: FieldBuffer>(label: &str, raw_words: Option<Vec<u64>>) {
        let elem_bytes = F::BYTES;
        for &row_elems in &[1usize, 2, 3, 4, 5, 8, 9, 16, 17] {
            let row_len = row_elems * elem_bytes;
            for &half in &[1usize, 2, 4] {
                let twiddles = butterfly_twiddles::<F>(half);
                let block_elems = 2 * half * row_elems;
                let rows = match &raw_words {
                    Some(words) => packed_raw_lanes::<F>(BLOCKS * block_elems, words),
                    None => noise(BLOCKS * block_elems * elem_bytes, 0x51),
                };
                let want = butterfly_expectation::<F>(&rows, row_len, &twiddles);
                let mut got = rows.clone();
                ops::butterfly_dit_stage::<F>(&mut got, row_len, &twiddles);
                assert_eq!(got, want, "{label}: stage row_len {row_len} half {half}");
            }
        }
    }

    run::<FiniteField<2, 8, Polynomial<AES>>>("gf8/aes", Some(vec![u64::MAX]));
    run::<Gf16>("gf16/rijndael", Some(vec![u64::MAX]));
    run::<Mersenne31>("m31", Some(prime_lane_words(0x7FFF_FFFF)));
    run::<Goldilocks>("goldilocks", Some(prime_lane_words(0xFFFF_FFFF_0000_0001)));
    run::<FiniteField<0xFFF0_0001, 1>>("gf-fff00001", Some(prime_lane_words(0xFFF0_0001)));
    run::<FiniteField<1_000_000_007, 1>>("gf-1e9p7", Some(prime_lane_words(1_000_000_007)));
    run::<FiniteField<65_537, 1>>("gf-65537", Some(prime_lane_words(65_537)));
    run::<FiniteField<251, 1>>("gf-251", Some(prime_lane_words(251)));
    run::<QuadMersenne31>("qm31", Some(prime_lane_words(0x7FFF_FFFF)));
}

#[test]
fn butterfly_dit_stage_accepts_empty_rows() {
    fn run<F: FieldBuffer>(row_len: usize) {
        let twiddles = butterfly_twiddles::<F>(2);
        let mut rows: Vec<u8> = Vec::new();
        ops::butterfly_dit_stage::<F>(&mut rows, row_len, &twiddles);
        assert!(rows.is_empty());
    }
    run::<FiniteField<2, 8, Polynomial<AES>>>(8);
    run::<FiniteField<1_000_000_007, 1>>(4);
    run::<QuadMersenne31>(8);
}

#[cfg(feature = "alloc")]
#[test]
fn butterfly_dit_stage_with_matches_unprepared() {
    const BLOCKS: usize = 2;
    fn run<F: FieldBuffer>(row_len: usize, half: usize) {
        let elems = BLOCKS * 2 * half * (row_len / F::BYTES);
        let rows = noise(elems * F::BYTES, 0x77);
        let twiddles = butterfly_twiddles::<F>(half);
        let mut want = rows.clone();
        ops::butterfly_dit_stage::<F>(&mut want, row_len, &twiddles);

        let vector = ops::CoeffVec::<F>::new(&twiddles);
        let mut got = rows.clone();
        ops::butterfly_dit_stage_with::<F>(&mut got, row_len, vector.as_ref());
        assert_eq!(got, want);

        // One window of a longer prepared table drives the same stage. The
        // window's neighbours are reversed copies, so a stage driven by the
        // table's head cannot reproduce the window's coefficients.
        let mut longer: Vec<Elem<F>> = butterfly_twiddles::<F>(3 * half);
        longer[half..2 * half].copy_from_slice(&twiddles);
        longer[..half].reverse();
        longer[2 * half..].reverse();
        let table = ops::CoeffVec::<F>::new(&longer);
        let window = table
            .as_ref()
            .slice(half..2 * half)
            .expect("window is in bounds");
        let window_coeffs: Vec<Elem<F>> = window.into_coeffs().map(|coeff| coeff.value()).collect();
        assert_eq!(
            window_coeffs, twiddles,
            "the window holds the stage twiddles"
        );
        let mut sliced = rows.clone();
        ops::butterfly_dit_stage_with::<F>(&mut sliced, row_len, window);
        assert_eq!(sliced, want);
        assert!(table.as_ref().slice(half..longer.len() + 1).is_none());
    }
    run::<FiniteField<2, 8, Polynomial<AES>>>(64, 2);
    run::<FiniteField<1_000_000_007, 1>>(64, 4);
    run::<Goldilocks>(64, 2);
    run::<QuadMersenne31>(64, 2);
    run::<FiniteField<2, 16, Extension<fgf::binary::Rijndael16, 2>>>(64, 2);
}

#[cfg(feature = "alloc")]
#[test]
fn butterfly_dit_stage_routes_four_byte_edges() {
    type F = FiniteField<0xFFF0_0001, 1>;
    for &row_len in &[32usize, 36, 60, 64] {
        for &half in &[1usize, 32, 33] {
            let twiddles = butterfly_twiddles::<F>(half);
            let lanes = 2 * 2 * half * (row_len / 4);
            let rows = noise(lanes * 4, 0x9C);
            let want = butterfly_expectation::<F>(&rows, row_len, &twiddles);
            let mut got = rows.clone();
            ops::butterfly_dit_stage::<F>(&mut got, row_len, &twiddles);
            assert_eq!(got, want, "unprepared stage row_len {row_len} half {half}");
            let vector = ops::CoeffVec::<F>::new(&twiddles);
            let mut got = rows;
            ops::butterfly_dit_stage_with::<F>(&mut got, row_len, vector.as_ref());
            assert_eq!(got, want, "prepared stage row_len {row_len} half {half}");
        }
    }
}

#[test]
fn butterfly_dit_stage_rejects_geometry_without_writing() {
    type F = FiniteField<1_000_000_007, 1>;
    let rows_before = vec![0x5Au8; 32];
    let twiddles = butterfly_twiddles::<F>(3);
    let cases: [(usize, usize, &str); 5] = [
        (0, 2, "row_len is 0"),
        (3, 2, "not a whole number"),
        (4, 0, "twiddles is empty"),
        (4, 3, "not a whole number of"),
        (usize::MAX - 3, 3, "overflows usize"),
    ];
    for (row_len, half, fragment) in cases {
        let twiddles: &[Elem<F>] = if half == 0 { &[] } else { &twiddles[..half] };
        let mut rows = rows_before.clone();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dit_stage::<F>(&mut rows, row_len, twiddles);
        }));
        let payload = outcome.expect_err("bad geometry must reject");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        assert!(message.contains(fragment), "{fragment}: {message}");
        assert_eq!(rows, rows_before, "rows changed on rejected geometry");
    }
    #[cfg(feature = "alloc")]
    rejects_untouched(
        &[0u8; 0],
        "butterfly_dit_stage_with: twiddles is empty",
        |d| {
            let vector = ops::CoeffVec::<F>::new(&[]);
            ops::butterfly_dit_stage_with::<F>(d, 4, vector.as_ref());
        },
    );
}

#[cfg(feature = "alloc")]
fn check_matrix_rows_matches_contiguous<F: FieldBuffer>() {
    for &(nsrcs, nrows, elems) in &[(4, 3, 17), (16, 4, 64), (32, 8, 97)] {
        let row_len = elems * F::BYTES;
        let srcs_owned: Vec<Vec<u8>> = (0..nsrcs)
            .map(|s| noise(row_len, 0x9100 ^ (s as u64) ^ (nrows as u64) << 16))
            .collect();
        let srcs: Vec<&[u8]> = srcs_owned.iter().map(Vec::as_slice).collect();
        let coeff_bytes = noise(nsrcs * nrows * F::BYTES, 0x9200 ^ (nsrcs as u64));
        let coeffs: Vec<Elem<F>> = coeff_bytes.chunks_exact(F::BYTES).map(F::decode).collect();
        let matrix = ops::CoeffMatrix::<F>::from_source_major(nsrcs, nrows, &coeffs);

        let mut want_into = vec![0xA5u8; nrows * row_len];
        ops::mul_into_matrix_with::<F>(&mut want_into, row_len, &matrix, &srcs);

        let mut got_rows: Vec<Vec<u8>> = (0..nrows).map(|_| vec![0xA5u8; row_len]).collect();
        {
            let mut dsts: Vec<&mut [u8]> = got_rows.iter_mut().map(Vec::as_mut_slice).collect();
            ops::mul_into_matrix_rows_with::<F>(&mut dsts, &matrix, &srcs);
        }
        for (r, row) in got_rows.iter().enumerate() {
            assert!(
                ops::is_equal::<F>(row, &want_into[r * row_len..(r + 1) * row_len]),
                "{}: mul_into_matrix_rows_with mismatch at row {r} ({nsrcs}x{nrows}, {elems} elems)",
                F::NAME
            );
        }

        let mut want_add = noise(nrows * row_len, 0x9300 ^ (elems as u64));
        let mut got_add_rows: Vec<Vec<u8>> =
            want_add.chunks_exact(row_len).map(|c| c.to_vec()).collect();
        ops::mul_add_matrix_with::<F>(&mut want_add, row_len, &matrix, &srcs);
        {
            let mut dsts: Vec<&mut [u8]> = got_add_rows.iter_mut().map(Vec::as_mut_slice).collect();
            ops::mul_add_matrix_rows_with::<F>(&mut dsts, &matrix, &srcs);
        }
        for (r, row) in got_add_rows.iter().enumerate() {
            assert!(
                ops::is_equal::<F>(row, &want_add[r * row_len..(r + 1) * row_len]),
                "{}: mul_add_matrix_rows_with mismatch at row {r} ({nsrcs}x{nrows}, {elems} elems)",
                F::NAME
            );
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn matrix_rows_with_matches_contiguous_across_families() {
    check_matrix_rows_matches_contiguous::<FiniteField<2, 8, Polynomial<AES>>>();
    check_matrix_rows_matches_contiguous::<FiniteField<2, 8, Polynomial<RS>>>();
    check_matrix_rows_matches_contiguous::<FiniteField<2, 16, Extension<Rijndael16, 2>>>();
    check_matrix_rows_matches_contiguous::<Mersenne31>();
    check_matrix_rows_matches_contiguous::<Goldilocks>();
}

fn check_horner_lanes_matches_scalar<F: FieldBuffer>() {
    for &npts in &[
        0usize, 1, 7, 15, 16, 17, 31, 32, 33, 61, 63, 64, 65, 95, 96, 123, 127, 128, 129, 255, 256,
        257, 1023, 1025,
    ] {
        for &ncoeffs in &[0usize, 1, 2, 3, 4, 5, 17, 61, 65] {
            let pts_bytes = noise(npts * F::BYTES, 0xA100 ^ (npts as u64));
            let coeff_bytes = noise(ncoeffs * F::BYTES, 0xA200 ^ (ncoeffs as u64));
            let mut got = vec![0x5Au8; npts * F::BYTES];
            ops::horner_lanes_into::<F>(&mut got, &pts_bytes, &coeff_bytes);

            let coeffs: Vec<Elem<F>> = coeff_bytes.chunks_exact(F::BYTES).map(F::decode).collect();
            for (i, (g_lane, p_lane)) in got
                .chunks_exact(F::BYTES)
                .zip(pts_bytes.chunks_exact(F::BYTES))
                .enumerate()
            {
                let x = F::decode(p_lane);
                let mut acc = Elem::<F>::ZERO;
                for &c in coeffs.iter().rev() {
                    acc = acc.mul(x).add(c);
                }
                assert_eq!(
                    F::decode(g_lane),
                    acc,
                    "{}: horner_lanes_into mismatch at point {i} (npts={npts}, ncoeffs={ncoeffs})",
                    F::NAME
                );
            }
        }
    }
}

#[test]
fn horner_lanes_into_matches_scalar_across_families() {
    check_horner_lanes_matches_scalar::<FiniteField<2, 8, Polynomial<AES>>>();
    check_horner_lanes_matches_scalar::<FiniteField<2, 8, Polynomial<RS>>>();
    check_horner_lanes_matches_scalar::<FiniteField<2, 16, Extension<Rijndael16, 2>>>();
    check_horner_lanes_matches_scalar::<Mersenne31>();
    check_horner_lanes_matches_scalar::<Goldilocks>();
}

#[test]
fn gf8_gather_255_sources_and_chunk_tiers_match_scalar() {
    type Gf256 = FiniteField<2, 8, Polynomial<RS>>;
    type Aes256 = FiniteField<2, 8, Polynomial<AES>>;

    fn check<F: FieldBuffer>(seed: u64) {
        let lens: &[usize] = if cfg!(miri) {
            &[0, 1, 15, 16, 32, 48, 64]
        } else {
            &[
                0, 1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 224, 240,
                255, 256, 257, 290,
            ]
        };
        let counts: &[usize] = if cfg!(miri) {
            &[16, 17, 64, 65]
        } else {
            &[15, 16, 17, 63, 64, 65, 255, 256, 257, 300]
        };
        for &len in lens {
            let nrows_region = 8usize;
            let region = noise(len * nrows_region, seed ^ len as u64);
            for &count in counts {
                let coeffs: Vec<Elem<F>> = (0..count)
                    .map(|i| row_coeff::<F>(i, seed.wrapping_add(i as u64 * 17)))
                    .collect();
                let offsets: Vec<u32> = (0..count)
                    .map(|i| ((i % nrows_region) * len) as u32)
                    .collect();
                let refs: Vec<&[u8]> = offsets
                    .iter()
                    .map(|&off| &region[off as usize..off as usize + len])
                    .collect();

                let init = noise(len, seed ^ 0x55AA ^ count as u64);
                let mut want_add = init.clone();
                let mut want_into = vec![0u8; len];
                for (&c, &s) in coeffs.iter().zip(&refs) {
                    oracle_mul_add::<F>(&mut want_add, c, s);
                    oracle_mul_add::<F>(&mut want_into, c, s);
                }

                let mut got = init.clone();
                ops::mul_add_gather::<F>(&mut got, &coeffs, &refs);
                assert_eq!(
                    got,
                    want_add,
                    "{}: mul_add_gather {len}B x {count}",
                    F::NAME
                );

                let mut got = vec![0xA5u8; len];
                ops::mul_into_gather::<F>(&mut got, &coeffs, &refs);
                assert_eq!(
                    got,
                    want_into,
                    "{}: mul_into_gather {len}B x {count}",
                    F::NAME
                );

                let mut got = init.clone();
                ops::mul_add_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
                assert_eq!(
                    got,
                    want_add,
                    "{}: mul_add_gather_offsets {len}B x {count}",
                    F::NAME
                );

                let mut got = vec![0xA5u8; len];
                ops::mul_into_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
                assert_eq!(
                    got,
                    want_into,
                    "{}: mul_into_gather_offsets {len}B x {count}",
                    F::NAME
                );

                #[cfg(feature = "alloc")]
                {
                    let prepared = ops::CoeffVec::<F>::new(&coeffs);
                    let mut got = init;
                    ops::mul_add_gather_offsets_with::<F>(
                        &mut got,
                        prepared.as_ref(),
                        &offsets,
                        &region,
                    );
                    assert_eq!(
                        got,
                        want_add,
                        "{}: mul_add_gather_offsets_with {len}B x {count}",
                        F::NAME
                    );
                }
            }
        }
    }

    check::<Gf256>(0xF243_0001);
    check::<Aes256>(0xF243_0002);
}

fn check_dot_product_sweep<F: FieldBuffer>(counts: &[usize], seed: u64) {
    assert_eq!(
        ops::dot_product::<F>(&[], &[]),
        Elem::<F>::ZERO,
        "{}: empty dot_product",
        F::NAME
    );
    for &count in counts {
        let len = count * F::BYTES;
        let a = noise(len, seed ^ (count as u64).wrapping_mul(0x9e37));
        let b = noise(len, seed ^ (count as u64).wrapping_mul(0xbf58));
        assert_eq!(
            ops::dot_product::<F>(&a, &b),
            oracle_dot_product::<F>(&a, &b),
            "{}: dot_product count {count}",
            F::NAME
        );
    }
}

#[test]
fn dot_product_matches_oracle_across_representations() {
    #[cfg(not(miri))]
    let counts = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127,
        128, 129, 255, 256, 257, 1024,
    ];
    #[cfg(miri)]
    let counts = [0, 1, 2, 3, 4, 15, 16, 17, 33, 65];
    check_dot_product_sweep::<FiniteField<2, 8, Polynomial<AES>>>(&counts, 0xd001);
    check_dot_product_sweep::<FiniteField<2, 8, Polynomial<RS>>>(&counts, 0xd002);
    check_dot_product_sweep::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(&counts, 0xd003);
    check_dot_product_sweep::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(&counts, 0xd004);
    check_dot_product_sweep::<Gf16>(&counts, 0xd005);
    check_dot_product_sweep::<Mersenne31>(&counts, 0xd006);
    check_dot_product_sweep::<Goldilocks>(&counts, 0xd007);
    check_dot_product_sweep::<QuadMersenne31>(&counts, 0xd008);
    check_dot_product_sweep::<ResidueU32>(&counts, 0xd009);
    check_dot_product_sweep::<Flat4>(&counts, 0xd00a);

    // Gf1 bit-level inner product.
    for &bits in &[0usize, 1, 7, 64, 65, 523] {
        let byte_len = bits.div_ceil(8);
        let a = noise(byte_len, 0xd101 ^ bits as u64);
        let b = noise(byte_len, 0xd102 ^ bits as u64);
        let mut want = 0u8;
        for bit in 0..bits {
            let av = (a[bit / 8] >> (bit % 8)) & 1;
            let bv = (b[bit / 8] >> (bit % 8)) & 1;
            want ^= av & bv;
        }
        assert_eq!(
            ops::bits::dot_product(&a, &b, bits).to_raw(),
            want,
            "gf1 bits {bits}"
        );
    }
}
