//! Vector kernel semantics, against an independent elementwise oracle.
//!
//! These run on whatever backend the host selected, so on a GFNI machine they
//! exercise GFNI. `SIMD_BACKEND=scalar cargo test` reruns the same assertions
//! against the portable path; the per-backend differential sweep that covers
//! every backend in one process lives in the crate's unit tests.

extern crate alloc;
use alloc::{
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

use core::ops::{Add, Div, Mul, Sub};
use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Rijndael16,
    Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat, Uint, ops};

use crate::fixtures::noise_odd_seed as noise;

fgf::field! {
    /// Flat polynomial rows outside the frozen small degrees, one per storage
    /// width and one padded degree per width.
    pub Flat2 = binary(0x7);
    pub Flat4 = binary(0x13);
    pub Flat12 = binary(0x1009);
    pub Flat13 = binary(0x201B);
    pub Flat16 = binary(0x1_002D);
    pub Flat24 = binary(0x1_00001B);
    pub Flat32 = binary(0x1_0000_00C5);
    pub Flat64 = binary(0x1_0000_0000_0000_001B);

    /// Alternative GF(2^8) polynomials.
    pub Poly12D = binary(0x12D);
    pub Poly187 = binary(0x187);

    /// Normal and Cantor basis rows at degrees 2, 4, and 8.
    pub Norm2 = binary(0x7, basis = normal(2));
    pub Norm4 = binary(0x13, basis = normal(8));
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant2 = binary(0x7, basis = cantor(2));
    pub Cant4 = binary(0x13, basis = cantor(8));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));

    /// Generic prime fields across all raw widths.
    pub Residue3 = prime(3);
    pub Residue7 = prime(7);
    pub ResidueU8 = prime(101);
    pub Residue127 = prime(127);
    pub Residue251 = prime(251);
    pub ResidueU16 = prime(65_521);
    pub Residue65537 = prime(65_537);
    pub ResidueU32 = prime(1_000_000_007);
    pub ResidueFff00001 = prime(0xFFF0_0001);
    pub MersenneResidue = prime(0x7FFF_FFFF);
    pub GoldilocksResidue = prime(0xFFFF_FFFF_0000_0001);
    pub ResidueU64 = prime(0xFFFF_FFFF_FFFF_FFC5);

    /// Custom extension rows and the scalar-fallback classes.
    pub Custom8Row = extension(Flat4, [0x8, 0x1], storage = packed, name = "custom GF(2^8) extension");
    pub Custom16Row = extension(Rs8, [0x80, 0x2], storage = packed, name = "custom GF(2^16) extension");
    pub Custom32Row = extension(Rijndael16, [[0x01, 0x20], [0x01, 0x00]], storage = packed, name = "custom GF(2^32) extension");
    pub Custom64Row = extension(Rijndael32, [[[0x36, 0x7f], [0xda, 0x2a]], [[0x01, 0x00], 0]], storage = packed, name = "custom GF(2^64) extension");
    pub NormalBase16Row = extension(Norm8, [0x20, 0x01], storage = packed, name = "custom normal-base GF(2^16) extension");
    pub Same16 = extension(Aes8, [0x20, 0x01], storage = packed, name = "rijndael-shaped custom GF(2^16) extension");
    pub GoldilocksSquared = extension(Goldilocks, [7, 0], name = "GF(goldilocks^2)");
}

type Gf16 = Rijndael16;
type Gf32 = Rijndael32;
type Gf64 = Rijndael64;
type FanPaar8Field = FanPaar8;
type FanPaar16Field = FanPaar16;
type FanPaar32Field = FanPaar32;
type FanPaar64Field = FanPaar64;

fn nat_u128(n: Nat<'_>) -> u128 {
    u128::from(n.limb(0)) | (u128::from(n.limb(1)) << 64)
}

fn from_idx_u128<F: Field>(index: u128) -> Result<Elem<F>, fgf::RangeError> {
    if let Ok(small) = u64::try_from(index) {
        Elem::<F>::from_index(small)
    } else {
        let wide = Uint::<2>::from_u128(index);
        Elem::<F>::from_index(&wide)
    }
}

macro_rules! each_field {
    ($helper:ident, $($field:ty),+ $(,)?) => { $( $helper::<$field>(); )+ };
}

macro_rules! every_gf8_field {
    ($sweep:ident) => {
        $sweep::<Aes8>();
        $sweep::<Rs8>();
        // Data Matrix and the CCSDS Reed–Solomon field: irreducible
        // polynomials beyond the two shipped conventions.
        $sweep::<Poly12D>();
        $sweep::<Poly187>();
    };
}

// ---------------------------------------------------------------------------
// Sweep shapes & independent elementwise oracles
// ---------------------------------------------------------------------------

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
const SCATTER_NROWS: [usize; 6] = [1, 2, 3, 4, 6, 8];
#[cfg(miri)]
const SCATTER_NROWS: [usize; 3] = [1, 2, 6];
#[cfg(not(miri))]
const SCATTER_NTERMS: [usize; 3] = [1, 2, 5];
#[cfg(miri)]
const SCATTER_NTERMS: [usize; 2] = [1, 2];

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
            let span = nat_u128(F::ORDER) - 3;
            if span == 0 {
                return Elem::<F>::ONE;
            }
            let index =
                2 + (u128::from(seed) ^ u128::from(k).wrapping_mul(0x9E37_79B9_7F4A_7C15)) % span;
            from_idx_u128::<F>(index).expect("index below the order")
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
        .or_else(|| payload.downcast_ref::<&str>().map(ToString::to_string))
        .unwrap_or_default();
    assert!(
        message.contains(needle),
        "expected `{needle}` in `{message}`"
    );
    assert_eq!(got, dst, "{needle}: destination touched");
}

// ---------------------------------------------------------------------------
// Single-row sweeps: GF(2^8), GF(2^16), towers, primes, broadcast scalar
// ---------------------------------------------------------------------------

fn check_single_row_ops<F: FieldBuffer>(len: usize, coeffs: &[Elem<F>], seed: u64) {
    let tag = F::NAME;
    let mut src = noise(len, seed ^ 0xA1);
    canon::<F>(&mut src);
    for lane in src.chunks_exact_mut(F::BYTES).skip(1).step_by(3) {
        lane.fill(0);
    }
    let mut dst0 = noise(len, seed ^ 0xB2);
    canon::<F>(&mut dst0);

    // add_assign / sub_assign and their round trip.
    {
        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::add_assign::<F>(&mut got, &src);
        oracle_add_assign::<F>(&mut want, &src);
        assert_eq!(got, want, "{tag}: add_assign len {len}");

        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::sub_assign::<F>(&mut got, &src);
        oracle_sub_assign::<F>(&mut want, &src);
        assert_eq!(got, want, "{tag}: sub_assign len {len}");

        let mut rt = dst0.clone();
        ops::add_assign::<F>(&mut rt, &src);
        ops::sub_assign::<F>(&mut rt, &src);
        assert_eq!(rt, dst0, "{tag}: add then sub restores len {len}");
    }

    // Elementwise products.
    {
        let mut b = noise(len, seed ^ 0xC3);
        canon::<F>(&mut b);
        let mut got = vec![0u8; len];
        let mut want = vec![0u8; len];
        ops::mul_elementwise_into::<F>(&mut got, &src, &b);
        oracle_mul_elementwise::<F>(&mut want, &src, &b);
        assert_eq!(got, want, "{tag}: mul_elementwise_into len {len}");

        let mut got = dst0.clone();
        let mut want = vec![0u8; len];
        ops::mul_elementwise_assign::<F>(&mut got, &src);
        oracle_mul_elementwise::<F>(&mut want, &dst0, &src);
        assert_eq!(got, want, "{tag}: mul_elementwise_assign len {len}");
    }

    for &coeff in coeffs {
        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::mul_add::<F>(&mut got, coeff, &src);
        oracle_mul_add::<F>(&mut want, coeff, &src);
        assert_eq!(got, want, "{tag}: mul_add at {len} coeff {coeff:?}");

        let prepared = ops::Coeff::<F>::new(coeff);
        let mut got = dst0.clone();
        ops::mul_add_with::<F>(&mut got, &prepared, &src);
        assert_eq!(got, want, "{tag}: mul_add_with at {len} coeff {coeff:?}");

        let mut want = vec![0u8; len];
        oracle_mul_into::<F>(&mut want, coeff, &src);
        let mut into = vec![0xaa; len];
        ops::mul_into::<F>(&mut into, coeff, &src);
        let mut assign = src.clone();
        ops::mul_assign::<F>(&mut assign, coeff);
        assert_eq!(into, want, "{tag}: mul_into at {len} coeff {coeff:?}");
        assert_eq!(assign, want, "{tag}: mul_assign at {len} coeff {coeff:?}");

        let mut got = vec![0xff; len];
        ops::mul_into_with::<F>(&mut got, &prepared, &src);
        assert_eq!(got, want, "{tag}: mul_into_with at {len} coeff {coeff:?}");

        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::mul_assign_with::<F>(&mut got, &prepared);
        oracle_mul_assign::<F>(&mut want, coeff);
        assert_eq!(got, want, "{tag}: mul_assign_with at {len} coeff {coeff:?}");

        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::add_assign_scalar::<F>(&mut got, coeff);
        oracle_add_scalar::<F>(&mut want, coeff);
        assert_eq!(
            got, want,
            "{tag}: add_assign_scalar at {len} coeff {coeff:?}"
        );

        let mut got = dst0.clone();
        let mut want = dst0.clone();
        ops::sub_assign_scalar::<F>(&mut got, coeff);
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
    fn row_ops_for<F: BinaryField<Raw = u8> + FieldBuffer>() {
        for len in LENGTHS {
            let src = noise(len, 0xa1);
            for raw in 0..=u8::MAX {
                if cfg!(miri) && !GF8_MIRI_COEFFS.contains(&raw) {
                    continue;
                }
                let coeff = Elem::<F>::from_raw(raw);
                let mut got = noise(len, 0xb2);
                let mut want = got.clone();
                ops::mul_add::<F>(&mut got, coeff, &src);
                oracle_mul_add::<F>(&mut want, coeff, &src);
                assert_eq!(got, want, "mul_add len {len}, coeff {coeff:?}");

                let mut want = vec![0u8; len];
                oracle_mul_add::<F>(&mut want, coeff, &src);
                let mut into = vec![0xaa; len];
                ops::mul_into::<F>(&mut into, coeff, &src);
                let mut assign = src.clone();
                ops::mul_assign::<F>(&mut assign, coeff);
                assert_eq!(into, want, "mul_into len {len} coeff {coeff:?}");
                assert_eq!(assign, want, "mul_assign len {len} coeff {coeff:?}");
            }
        }
    }
    every_gf8_field!(row_ops_for);

    // Dual-plane sweep for GF(2^16): both bytes plus mixed words.
    let gf16_coeffs: Vec<_> = (0..256u16)
        .map(Elem::<Gf16>::from_raw)
        .chain((0..256u16).map(|i| Elem::<Gf16>::from_raw(i << 8)))
        .chain([0x0108, 0x1234, 0xbeef, 0xffff].map(Elem::<Gf16>::from_raw))
        .collect();
    for len in LENGTHS {
        let src = noise(len, 0xc3);
        for &coeff in &gf16_coeffs {
            if cfg!(miri) && !matches!(coeff.to_raw(), 0 | 1 | 0x0108 | 0xffff) {
                continue;
            }
            let mut got = noise(len, 0xd4);
            let mut want = got.clone();
            ops::mul_add::<Gf16>(&mut got, coeff, &src);
            oracle_mul_add::<Gf16>(&mut want, coeff, &src);
            assert_eq!(got, want, "GF16 mul_add len {len}, coeff {coeff:?}");
        }
    }
}

#[test]
fn gf8_mul_add_alignment_and_crossover() {
    fn check<F: BinaryField<Raw = u8> + FieldBuffer>() {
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
                    let coeff = Elem::<F>::from_raw(raw);
                    let prepared = ops::Coeff::<F>::new(coeff);
                    for use_prepared in [false, true] {
                        let mut got = initial.clone();
                        let start = got.as_ptr().align_offset(64) + offset;
                        let mut want = got.clone();
                        oracle_mul_add::<F>(&mut want[start..start + len], coeff, src);
                        if use_prepared {
                            ops::mul_add_with::<F>(&mut got[start..start + len], &prepared, src);
                        } else {
                            ops::mul_add::<F>(&mut got[start..start + len], coeff, src);
                        }
                        assert_eq!(
                            got,
                            want,
                            "{}: len {len}, offset {offset}, coeff {raw}, prepared {use_prepared}",
                            F::NAME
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
    sweep_single_row_ops::<Flat16>(6, 0x2108);
    sweep_single_row_ops::<Flat32>(6, 0x2109);
    sweep_single_row_ops::<Flat64>(6, 0x210a);
}

#[test]
fn prime_row_ops_match_oracle() {
    #[cfg(not(miri))]
    let m31_coeffs = [
        Elem::<Mersenne31>::from_raw(0),
        Elem::<Mersenne31>::from_raw(1),
        Elem::<Mersenne31>::from_raw(2),
        Elem::<Mersenne31>::from_raw(7),
        Elem::<Mersenne31>::from_raw(0x5555_5555),
        Elem::<Mersenne31>::from_raw(0x7FFF_FFFE),
        Elem::<Mersenne31>::from_raw(0x7FFF_FFFF),
        Elem::<Mersenne31>::from_raw(0xFFFF_FFFF),
    ];
    #[cfg(miri)]
    let m31_coeffs = [
        Elem::<Mersenne31>::from_raw(0),
        Elem::<Mersenne31>::from_raw(1),
        Elem::<Mersenne31>::from_raw(0x5555_5555),
        Elem::<Mersenne31>::from_raw(0xFFFF_FFFF),
    ];
    for &len in &M31_LENS {
        check_single_row_ops::<Mersenne31>(len, &m31_coeffs, 0x210b);
    }

    let gld_coeffs = [
        Elem::<Goldilocks>::from_raw(0),
        Elem::<Goldilocks>::from_raw(1),
        Elem::<Goldilocks>::from_raw(2),
        Elem::<Goldilocks>::from_raw(7),
        Elem::<Goldilocks>::from_raw(0x5555_5555_5555_5555),
        Elem::<Goldilocks>::from_raw(0xFFFF_FFFF_0000_0000),
        Elem::<Goldilocks>::from_raw(0xFFFF_FFFF_0000_0001),
        Elem::<Goldilocks>::from_raw(u64::MAX),
    ];
    for &len in &GLD_LENS {
        check_single_row_ops::<Goldilocks>(len, &gld_coeffs, 0x210c);
    }

    let qm_coeffs = [
        Elem::<QuadMersenne31>::from_raw([0, 0]),
        Elem::<QuadMersenne31>::from_raw([1, 0]),
        Elem::<QuadMersenne31>::from_raw([0, 1]),
        Elem::<QuadMersenne31>::from_raw([2, 7]),
        Elem::<QuadMersenne31>::from_raw([0x5555_5555, 0x1234_5678]),
        Elem::<QuadMersenne31>::from_raw([0x7FFF_FFFE, 0x7FFF_FFFF]),
        Elem::<QuadMersenne31>::from_raw([0xFFFF_FFFF, 0x8000_0000]),
    ];
    for &len in &QM_LENS {
        check_single_row_ops::<QuadMersenne31>(len, &qm_coeffs, 0x210d);
    }
}

#[test]
fn arithmetic_laws_cancel_round_trip() {
    // Characteristic two: self-cancellation, scaling by inverse, add/sub XOR.
    let src = noise(512, 0xe5);
    let original = noise(512, 0xf6);

    let mut buffer = original.clone();
    ops::mul_add::<Aes8>(&mut buffer, Elem::<Aes8>::from_raw(0x8d), &src);
    assert_ne!(buffer, original, "coefficient had no effect");
    ops::mul_add::<Aes8>(&mut buffer, Elem::<Aes8>::from_raw(0x8d), &src);
    assert_eq!(buffer, original);

    let mut buffer = original.clone();
    ops::mul_add::<Gf16>(&mut buffer, Elem::<Gf16>::from_raw(0x9ace), &src);
    assert_ne!(buffer, original);
    ops::mul_add::<Gf16>(&mut buffer, Elem::<Gf16>::from_raw(0x9ace), &src);
    assert_eq!(buffer, original);

    let mut buffer = original.clone();
    let c8 = Elem::<Aes8>::from_raw(0x57);
    ops::mul_assign::<Aes8>(&mut buffer, c8);
    ops::mul_assign::<Aes8>(&mut buffer, c8.inv());
    assert_eq!(buffer, original);

    let mut buffer = original.clone();
    let c16 = Elem::<Gf16>::from_raw(0x57a3);
    ops::mul_assign::<Gf16>(&mut buffer, c16);
    ops::mul_assign::<Gf16>(&mut buffer, c16.inv());
    assert_eq!(buffer, original);

    for len in LENGTHS {
        let s = noise(len, 0x44);
        let orig = noise(len, 0x55);
        let mut buf = orig.clone();
        ops::add_assign::<Aes8>(&mut buf, &s);
        let want: Vec<u8> = orig.iter().zip(&s).map(|(a, b)| a ^ b).collect();
        assert_eq!(buf, want, "len {len}");
        ops::sub_assign::<Aes8>(&mut buf, &s);
        assert_eq!(buf, orig, "len {len}");
    }
}

#[test]
fn gf8_reed_solomon_large_buffer_mul_assign_matches_oracle() {
    let len = if cfg!(miri) { 64 } else { 16 * 1024 + 37 };
    let src = noise(len, 0x9001);
    let coeff = Elem::<Rs8>::from_raw(0xa5);
    let mut got = src.clone();
    ops::mul_assign::<Rs8>(&mut got, coeff);
    let mut want = src;
    oracle_mul_assign::<Rs8>(&mut want, coeff);
    assert_eq!(got, want);
}

#[test]
fn erasure_round_trip_gf8() {
    let k = 6usize;
    let m = 3usize;
    let row_len = if cfg!(miri) { 64 } else { 1024 };
    let data: Vec<u8> = noise(k * row_len, 0x5150);
    let coeff = |i: usize, j: usize| Elem::<Aes8>::GENERATOR.pow(((i + 1) * (j + 1)) as u64);

    let mut parity = vec![0u8; m * row_len];
    for i in 0..k {
        let coeffs: Vec<_> = (0..m).map(|j| coeff(i, j)).collect();
        ops::mul_add_scatter::<Aes8>(
            &mut parity,
            row_len,
            &coeffs,
            &data[i * row_len..(i + 1) * row_len],
        );
    }

    let lost = [1usize, 4];
    let mut residual = parity[..2 * row_len].to_vec();
    for i in (0..k).filter(|i| !lost.contains(i)) {
        let coeffs = [coeff(i, 0), coeff(i, 1)];
        ops::mul_add_matrix::<Aes8>(
            &mut residual,
            row_len,
            2,
            &[(&coeffs, &data[i * row_len..(i + 1) * row_len])],
        );
    }

    let (a0, b0) = (coeff(lost[0], 0), coeff(lost[1], 0));
    let (a1, b1) = (coeff(lost[0], 1), coeff(lost[1], 1));
    let det = a0.mul(b1).add(a1.mul(b0));
    assert_ne!(det, Elem::<Aes8>::ZERO, "chosen submatrix is singular");
    let det_inv = det.inv();

    let (r0, r1) = residual.split_at(row_len);
    let mut x = vec![0u8; row_len];
    ops::mul_add_gather::<Aes8>(&mut x, &[b1.mul(det_inv), b0.mul(det_inv)], &[r0, r1]);
    let mut y = vec![0u8; row_len];
    ops::mul_add_gather::<Aes8>(&mut y, &[a1.mul(det_inv), a0.mul(det_inv)], &[r0, r1]);

    assert_eq!(x, data[lost[0] * row_len..(lost[0] + 1) * row_len], "row 1");
    assert_eq!(y, data[lost[1] * row_len..(lost[1] + 1) * row_len], "row 4");
}

// ---------------------------------------------------------------------------
// Scatter, gather, matrix, and scattered-matrix shapes
// ---------------------------------------------------------------------------

fn check_scatter<F: FieldBuffer>(row_lens: &[usize], seed: u64) {
    let s = seed_for::<F>(seed);
    for &row_len in row_lens {
        for &nrows in &SCATTER_NROWS {
            let mut src = noise(row_len, s ^ row_len as u64);
            canon::<F>(&mut src);
            let coeffs: Vec<Elem<F>> = (0..nrows)
                .map(|j| sweep_coeff::<F>(j as u64, s ^ nrows as u64))
                .collect();

            let mut got = noise(row_len * nrows, s ^ 0x77);
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                oracle_mul_add::<F>(row, coeff, &src);
            }
            assert_eq!(
                got,
                want,
                "{}: mul_add_scatter rl={row_len} nrows={nrows}",
                F::NAME
            );

            let mut got = noise(row_len * nrows, s ^ 0x78);
            let mut want = vec![0u8; row_len * nrows];
            ops::mul_into_scatter::<F>(&mut got, row_len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                oracle_mul_into::<F>(row, coeff, &src);
            }
            assert_eq!(
                got,
                want,
                "{}: mul_into_scatter rl={row_len} nrows={nrows}",
                F::NAME
            );
        }
    }
}

#[test]
fn scatter_matches_repeated_mul_add() {
    fn check_gf8<F: BinaryField<Raw = u8> + FieldBuffer>() {
        check_scatter::<F>(&[1, 15, 16, 31, 32, 33, 64, 129, 512], 0x101);
    }
    every_gf8_field!(check_gf8);
    check_scatter::<Gf16>(&[2, 16, 30, 32, 34, 64, 130, 512], 0x102);
    check_scatter::<Mersenne31>(&[4, 32, 64, 128], 0x103);
}

#[test]
fn gather_matches_summed_mul_add() {
    fn check<F: FieldBuffer>(len: usize, coeffs: &[Elem<F>], seed: u64) {
        let sources: Vec<Vec<u8>> = (0..coeffs.len())
            .map(|i| noise(len, seed + i as u64))
            .collect();
        let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

        let mut initial = noise(len, seed ^ 0xee);
        canon::<F>(&mut initial);
        let mut got = initial.clone();
        let mut want = initial.clone();
        ops::mul_add_gather::<F>(&mut got, coeffs, &refs);
        for (&coeff, &src) in coeffs.iter().zip(&refs) {
            oracle_mul_add::<F>(&mut want, coeff, src);
        }
        assert_eq!(got, want, "{}: mul_add_gather", F::NAME);

        let mut zeroed = vec![0u8; len];
        for (&coeff, &src) in coeffs.iter().zip(&refs) {
            oracle_mul_add::<F>(&mut zeroed, coeff, src);
        }
        let mut into = initial.clone();
        ops::mul_into_gather::<F>(&mut into, coeffs, &refs);
        assert_eq!(into, zeroed, "{}: mul_into_gather", F::NAME);

        let vector = ops::CoeffVec::<F>::new(coeffs);
        let mut prepared = initial;
        ops::mul_into_gather_with::<F>(&mut prepared, vector.as_ref(), &refs);
        assert_eq!(prepared, zeroed, "{}: mul_into_gather_with", F::NAME);
    }

    fn check_gf8<F: BinaryField<Raw = u8> + FieldBuffer>() {
        let coeffs = [0u8, 1, 0x53, 0xff, 2, 0x1d].map(Elem::<F>::from_raw);
        check::<F>(300, &coeffs, 0x300);
    }
    every_gf8_field!(check_gf8);

    let gf16_coeffs =
        [0u16, 1, 0x0108, 0xffff, 2, 0x1d, 0x2000, 0xabcd, 0x0100].map(Elem::<Gf16>::from_raw);
    check::<Gf16>(300, &gf16_coeffs, 0x340);
    check::<Gf16>(66, &gf16_coeffs[..3], 0x371);
}

#[test]
fn matrix_matches_repeated_scatter() {
    fn check<F: FieldBuffer>(row_lens: &[usize], seed: u64) {
        let s = seed_for::<F>(seed);
        for &row_len in row_lens {
            for &nrows in &[1usize, 2, 3, 4, 6, 8] {
                for &nterms in &[1usize, 2, 5] {
                    let sources: Vec<Vec<u8>> = (0..nterms)
                        .map(|t| noise(row_len, s + 0x100 + t as u64))
                        .collect();
                    let coeff_sets: Vec<Vec<Elem<F>>> = (0..nterms)
                        .map(|t| {
                            noise(nrows * F::BYTES, s + 0x200 + t as u64)
                                .chunks_exact(F::BYTES)
                                .map(F::decode)
                                .collect()
                        })
                        .collect();
                    let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                        .iter()
                        .zip(&sources)
                        .map(|(c, src)| (c.as_slice(), src.as_slice()))
                        .collect();

                    let mut got = noise(row_len * nrows, s ^ 0xaa);
                    let mut want = got.clone();
                    ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
                    for &(coeffs, src) in &terms {
                        for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                            oracle_mul_add::<F>(row, coeff, src);
                        }
                    }
                    assert_eq!(
                        got,
                        want,
                        "{}: rl={row_len} nrows={nrows} nterms={nterms}",
                        F::NAME
                    );
                }
            }
        }
    }

    fn check_gf8<F: BinaryField<Raw = u8> + FieldBuffer>() {
        check::<F>(&RL_ELEMS, 0x401);
    }
    every_gf8_field!(check_gf8);
    check::<Gf16>(&[2, 16, 34, 64, 100, 512], 0x402);

    // `rows` may be longer than `nrows * row_len`; the surplus is not ours.
    let row_len = 64;
    let mut buffer = noise(row_len * 8, 0xcc);
    let untouched = buffer[row_len * 3..].to_vec();
    let src = noise(row_len, 0xdd);
    let coeffs = [2u8, 3, 4].map(Elem::<Aes8>::from_raw);
    ops::mul_add_matrix::<Aes8>(&mut buffer, row_len, 3, &[(&coeffs, &src)]);
    assert_eq!(&buffer[row_len * 3..], &untouched[..]);
}

fn check_mul_into_matrix<F: FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    for &rl_elems in &RL_ELEMS {
        let row_len = rl_elems * b;
        for &nrows in &MATRIX_NROWS {
            for &nterms in &MATRIX_NTERMS {
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, seed + 0x100 + t as u64))
                    .collect();
                let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                let coeff_sets: Vec<Vec<Elem<F>>> = (0..nterms)
                    .map(|t| {
                        noise(nrows * b, seed + 0x200 + t as u64)
                            .chunks_exact(b)
                            .map(F::decode)
                            .collect()
                    })
                    .collect();
                let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();

                let mut want = vec![0u8; row_len * nrows];
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                        oracle_mul_add::<F>(row, coeff, src);
                    }
                }

                let mut got = noise(row_len * (nrows + 1), seed + 0x300);
                let surplus = got[row_len * nrows..].to_vec();
                ops::mul_into_matrix::<F>(&mut got, row_len, nrows, &terms);
                assert_eq!(
                    &got[..row_len * nrows],
                    want.as_slice(),
                    "{tag}: overwrite rl={row_len} nrows={nrows} nterms={nterms}"
                );
                assert_eq!(
                    &got[row_len * nrows..],
                    surplus.as_slice(),
                    "{tag}: overwrite touched surplus rl={row_len} nrows={nrows} nterms={nterms}"
                );

                if nterms > 0 {
                    let flat: Vec<Elem<F>> =
                        coeff_sets.iter().flat_map(|c| c.iter().copied()).collect();
                    let matrix = ops::CoeffMatrix::<F>::from_source_major(nterms, nrows, &flat);
                    let mut prepared = noise(row_len * nrows, seed + 0x500);
                    ops::mul_into_matrix_with::<F>(&mut prepared, row_len, &matrix, &src_refs);
                    assert_eq!(
                        prepared, want,
                        "{tag}: prepared rl={row_len} nrows={nrows} nterms={nterms}"
                    );
                }
            }
        }
    }
}

#[test]
fn gf8_mul_into_matrix_overwrites() {
    check_mul_into_matrix::<Aes8>("gf8-aes", 0x7a1);
    check_mul_into_matrix::<Rs8>("gf8-rs", 0x7a2);
    check_mul_into_matrix::<Poly12D>("gf8-0x12d", 0x7a4);
    check_mul_into_matrix::<Poly187>("gf8-0x187", 0x7a5);
}

#[test]
fn gf16_mul_into_matrix_overwrites() {
    // Exact name kept as a Miri target (`MIRI_GFNI` in `scripts/common.sh`).
    check_mul_into_matrix::<Gf16>("gf16", 0x7a3);
}

fn check_matrix_wide_term_counts<F: FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    for &rl_elems in &[16usize, 33, 100] {
        let row_len = rl_elems * b;
        for &nrows in &[1usize, 2, 4, 6] {
            for &nterms in &[31usize, 32, 33, 64, 65] {
                let coefficients = noise(nterms * nrows * b, seed + 0x200);
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, seed + 0x100 + t as u64 * 0x9e37))
                    .collect();
                let coeff_sets: Vec<Vec<Elem<F>>> = coefficients
                    .chunks_exact(nrows * b)
                    .map(|row| row.chunks_exact(b).map(F::decode).collect())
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

                let mut got = noise(row_len * nrows, seed + 0x300);
                ops::mul_into_matrix::<F>(&mut got, row_len, nrows, &terms);
                assert_eq!(
                    got,
                    sum.as_slice(),
                    "{tag}: overwrite rl={row_len} nrows={nrows} nterms={nterms}"
                );

                let prior = noise(row_len * nrows, seed + 0x400);
                let mut want = prior.clone();
                for (out, &added) in want.iter_mut().zip(&sum) {
                    *out ^= added;
                }
                let mut got = prior;
                ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
                assert_eq!(
                    got,
                    want.as_slice(),
                    "{tag}: accumulate rl={row_len} nrows={nrows} nterms={nterms}"
                );
            }
        }
    }
}

#[test]
fn gf8_matrix_handles_term_counts_past_the_resolve_chunk() {
    check_matrix_wide_term_counts::<Aes8>("gf8-aes", 0x8b1);
    check_matrix_wide_term_counts::<Rs8>("gf8-rs", 0x8b2);
    check_matrix_wide_term_counts::<Gf16>("gf16", 0x8b3);
}

fn check_matrix_scattered<F: FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    for &rl_elems in &RL_ELEMS {
        let row_len = rl_elems * b;
        for &nrows in &SCATTER_NROWS {
            for &nterms in &SCATTER_NTERMS {
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, seed + 0x100 + t as u64))
                    .collect();
                let coeff_sets: Vec<Vec<Elem<F>>> = (0..nterms)
                    .map(|t| {
                        noise(nrows * b, seed + 0x200 + t as u64)
                            .chunks_exact(b)
                            .map(F::decode)
                            .collect()
                    })
                    .collect();
                let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();

                let init = noise(row_len * nrows, seed + 0x300);
                let mut want = init.clone();
                ops::mul_add_matrix::<F>(&mut want, row_len, nrows, &terms);

                let gap = b * 7;
                let stride = row_len + gap;
                let mut dst = noise(stride * nrows, seed + 0x400);
                let row_starts: Vec<usize> = (0..nrows).map(|j| j * stride).collect();
                for j in 0..nrows {
                    dst[row_starts[j]..row_starts[j] + row_len]
                        .copy_from_slice(&init[j * row_len..(j + 1) * row_len]);
                }
                let before = dst.clone();

                ops::mul_add_matrix_at::<F>(&mut dst, row_len, &row_starts, &terms);

                for j in 0..nrows {
                    assert_eq!(
                        &dst[row_starts[j]..row_starts[j] + row_len],
                        &want[j * row_len..(j + 1) * row_len],
                        "{tag}: row {j} rl={row_len} nrows={nrows} nterms={nterms}"
                    );
                    let g = row_starts[j] + row_len;
                    assert_eq!(
                        &dst[g..g + gap],
                        &before[g..g + gap],
                        "{tag}: gap after row {j} was modified"
                    );
                }
            }
        }
    }
}

#[test]
fn gf8_matrix_scattered_matches_contiguous() {
    // Exact name kept as a Miri target (`MIRI_GFNI` in `scripts/common.sh`).
    check_matrix_scattered::<Aes8>("gf8-aes", 0x5ca7);
    check_matrix_scattered::<Rs8>("gf8-rs", 0x8d5c);
}

#[test]
fn gf16_matrix_scattered_matches_contiguous() {
    check_matrix_scattered::<Gf16>("gf16", 0x5ca8);
}

fn check_matrix_scattered_oracle<F: FieldBuffer>(seed: u64) {
    let b = F::BYTES;
    let special = [Elem::<F>::ZERO, Elem::<F>::ONE];
    let s = seed_for::<F>(seed);
    for &rl_elems in &[1usize, 16, 33] {
        let row_len = rl_elems * b;
        for &nrows in &[1usize, 3] {
            let nterms = 3;
            let sources: Vec<Vec<u8>> = (0..nterms)
                .map(|t| {
                    let mut src = noise(row_len, s + 0x100 + t as u64);
                    canon::<F>(&mut src);
                    src
                })
                .collect();
            let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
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
            let matrix = ops::CoeffMatrix::<F>::from_source_major(nterms, nrows, &coefficients);

            let stride = row_len + 3 * b;
            let row_starts: Vec<usize> = (0..nrows).rev().map(|j| j * stride).collect();
            let mut dst = noise(stride * nrows, s + 0x300);
            canon::<F>(&mut dst);
            let initial = dst.clone();
            let mut want = dst.clone();
            for &(coeffs, src) in &terms {
                for (&start, &coeff) in row_starts.iter().zip(coeffs) {
                    oracle_mul_add::<F>(&mut want[start..start + row_len], coeff, src);
                }
            }
            ops::mul_add_matrix_at::<F>(&mut dst, row_len, &row_starts, &terms);
            assert_eq!(dst, want, "{}: raw rl={row_len} nrows={nrows}", F::NAME);

            let mut prepared = initial;
            ops::mul_add_matrix_at_with::<F>(
                &mut prepared,
                row_len,
                &row_starts,
                &matrix,
                &src_refs,
            );
            assert_eq!(
                prepared,
                want,
                "{}: prepared rl={row_len} nrows={nrows}",
                F::NAME
            );

            let mut zeroed = vec![0u8; stride * nrows];
            canon::<F>(&mut zeroed);
            ops::mul_add_matrix_at::<F>(&mut zeroed, row_len, &row_starts, &terms);

            let mut overwrote = noise(stride * nrows, s + 0x400);
            canon::<F>(&mut overwrote);
            ops::mul_into_matrix_at::<F>(&mut overwrote, row_len, &row_starts, &terms);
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
                    &overwrote[start..start + row_len],
                    &zeroed[start..start + row_len],
                    "{}: overwrite rl={row_len} nrows={nrows}",
                    F::NAME
                );
                assert_eq!(
                    &planned[start..start + row_len],
                    &zeroed[start..start + row_len],
                    "{}: prepared overwrite rl={row_len} nrows={nrows}",
                    F::NAME
                );
            }
        }
    }
}

#[test]
fn matrix_scattered_matches_oracle_on_every_field() {
    macro_rules! check_all {
        ($($field:ty),+ $(,)?) => { $( check_matrix_scattered_oracle::<$field>(0x5d01); )+ };
    }
    check_all!(
        Aes8,
        Rs8,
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
        Flat16,
        Flat32,
        Flat64,
    );
}

#[test]
fn gf8_and_gf16_matrix_scattered_prepared_match_raw() {
    fn check<F: FieldBuffer>(tag: &str, seed: u64) {
        let b = F::BYTES;
        for &rl_elems in &RL_ELEMS {
            let row_len = rl_elems * b;
            for &nrows in &SCATTER_NROWS {
                for &nterms in &SCATTER_NTERMS {
                    let sources: Vec<Vec<u8>> = (0..nterms)
                        .map(|t| noise(row_len, seed + 0x100 + t as u64))
                        .collect();
                    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                    let coeff_sets: Vec<Vec<Elem<F>>> = (0..nterms)
                        .map(|t| {
                            noise(nrows * b, seed + 0x200 + t as u64)
                                .chunks_exact(b)
                                .map(F::decode)
                                .collect()
                        })
                        .collect();
                    let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                        .iter()
                        .zip(&sources)
                        .map(|(c, s)| (c.as_slice(), s.as_slice()))
                        .collect();
                    let flat: Vec<Elem<F>> =
                        coeff_sets.iter().flat_map(|c| c.iter().copied()).collect();
                    let matrix = ops::CoeffMatrix::<F>::from_source_major(nterms, nrows, &flat);

                    let gap = b * 5;
                    let stride = row_len + gap;
                    let row_starts: Vec<usize> = (0..nrows).map(|j| j * stride).collect();
                    let init = noise(stride * nrows, seed + 0x300);
                    let mut raw = init.clone();
                    ops::mul_add_matrix_at::<F>(&mut raw, row_len, &row_starts, &terms);
                    let mut prepared = init;
                    ops::mul_add_matrix_at_with::<F>(
                        &mut prepared,
                        row_len,
                        &row_starts,
                        &matrix,
                        &src_refs,
                    );
                    assert_eq!(
                        prepared, raw,
                        "{tag}: prepared rl={row_len} nrows={nrows} nterms={nterms}"
                    );

                    let mut want = vec![0u8; stride * nrows];
                    ops::mul_add_matrix_at::<F>(&mut want, row_len, &row_starts, &terms);
                    let mut got = noise(stride * nrows, seed + 0x400);
                    let before = got.clone();
                    ops::mul_into_matrix_at::<F>(&mut got, row_len, &row_starts, &terms);
                    let mut planned = noise(stride * nrows, seed + 0x500);
                    ops::mul_into_matrix_at_with::<F>(
                        &mut planned,
                        row_len,
                        &row_starts,
                        &matrix,
                        &src_refs,
                    );
                    for &s in &row_starts[..nrows] {
                        assert_eq!(&got[s..s + row_len], &want[s..s + row_len]);
                        assert_eq!(&planned[s..s + row_len], &got[s..s + row_len]);
                        assert_eq!(
                            &got[s + row_len..s + row_len + gap],
                            &before[s + row_len..s + row_len + gap]
                        );
                    }
                }
            }
        }
    }
    check::<Aes8>("gf8-aes", 0x5e01);
    check::<Rs8>("gf8-rs", 0x5e02);
    check::<Gf16>("gf16", 0x5e03);
}

#[test]
fn matrix_scattered_pairs_coefficients_to_out_of_order_rows() {
    let row_len = 64;
    let src = noise(row_len, 0x11);
    let coeffs = [2u8, 9, 200].map(Elem::<Aes8>::from_raw);
    let row_starts = [2 * row_len, row_len, 0usize];
    let mut dst = vec![0u8; 3 * row_len];
    ops::mul_add_matrix_at::<Aes8>(&mut dst, row_len, &row_starts, &[(&coeffs, &src)]);
    for (j, &start) in row_starts.iter().enumerate() {
        let mut want = vec![0u8; row_len];
        oracle_mul_add::<Aes8>(&mut want, coeffs[j], &src);
        assert_eq!(&dst[start..start + row_len], &want[..], "row {j}");
    }
}

// ---------------------------------------------------------------------------
// Prime shapes & recovery; Fan-Paar & dispatched field multi-row sweeps
// ---------------------------------------------------------------------------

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

    {
        let mut got = noise(row_len, 0x55);
        let mut want = got.clone();
        ops::mul_add_gather::<F>(&mut got, coeffs, &src_refs);
        for (&c, s) in coeffs.iter().zip(&src_refs) {
            oracle_mul_add::<F>(&mut want, c, s);
        }
        assert_eq!(got, want, "gather");
    }

    {
        let mut got = noise(row_len, 0x55);
        let mut want = vec![0u8; row_len];
        ops::mul_into_gather::<F>(&mut got, coeffs, &src_refs);
        for (&c, s) in coeffs.iter().zip(&src_refs) {
            oracle_mul_add::<F>(&mut want, c, s);
        }
        assert_eq!(got, want, "mul_into_gather");
    }

    {
        let mut got = noise(row_len * nsrc, 0x66);
        let mut want = got.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, coeffs, &srcs[0]);
        for (row, &c) in want.chunks_exact_mut(row_len).zip(coeffs) {
            oracle_mul_add::<F>(row, c, &srcs[0]);
        }
        assert_eq!(got, want, "scatter");
    }

    {
        let nrows = nsrc;
        let terms: Vec<(&[Elem<F>], &[u8])> = src_refs.iter().map(|s| (coeffs, *s)).collect();
        let mut got = noise(row_len * nrows, 0x77);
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
    let x = noise(row_len, 0x11);
    let y = noise(row_len, 0x22);
    let mut parity = vec![0u8; row_len];
    oracle_mul_add::<F>(&mut parity, a, &x);
    oracle_mul_add::<F>(&mut parity, b, &y);

    let mut recovered = parity;
    let mut by = vec![0u8; row_len];
    ops::mul_into::<F>(&mut by, b, &y);
    ops::sub_assign::<F>(&mut recovered, &by);
    ops::mul_assign::<F>(&mut recovered, a.inv());

    let mut want = x;
    canon::<F>(&mut want);
    assert_eq!(recovered, want, "erasure recovery over GF(p)");
}

#[test]
fn mersenne31_shapes_and_recovery_match_oracle() {
    let coeffs = [1u32, 2, 7, 0x5555_5555, 0x7FFF_FFFE].map(Elem::<Mersenne31>::from_raw);
    let shape_coeffs = if cfg!(miri) {
        &coeffs[..2]
    } else {
        &coeffs[..]
    };
    check_prime_shapes::<Mersenne31>(64, shape_coeffs);
    check_prime_shapes::<Mersenne31>(20, shape_coeffs);
    check_prime_recovery::<Mersenne31>(
        64,
        Elem::<Mersenne31>::from_raw(3),
        Elem::<Mersenne31>::from_raw(0x1234_5678),
    );
}

#[test]
fn quad_mersenne31_shapes_and_recovery_match_oracle() {
    let coeffs = [
        [1, 0],
        [0, 1],
        [2, 7],
        [0x5555_5555, 0x1234_5678],
        [0x7FFF_FFFE, 0x7FFF_FFFF],
    ]
    .map(Elem::<QuadMersenne31>::from_raw);
    check_prime_shapes::<QuadMersenne31>(64, &coeffs);
    check_prime_shapes::<QuadMersenne31>(24, &coeffs);
    check_prime_recovery::<QuadMersenne31>(
        64,
        Elem::<QuadMersenne31>::from_raw([3, 1]),
        Elem::<QuadMersenne31>::from_raw([5, 2]),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn goldilocks_shapes_and_recovery_match_oracle() {
    let coeffs = [1, 2, 7, 0x5555_5555_5555_5555, 0xFFFF_FFFF_0000_0000u64]
        .map(Elem::<Goldilocks>::from_raw);
    check_prime_shapes::<Goldilocks>(64, &coeffs);
    check_prime_shapes::<Goldilocks>(24, &coeffs);
    check_prime_recovery::<Goldilocks>(
        64,
        Elem::<Goldilocks>::from_raw(3),
        Elem::<Goldilocks>::from_raw(0x1234_5678_9abc_def0),
    );
}

fn check_sub_into<F: FieldBuffer>() {
    const LENS: [usize; 12] = [0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 100];
    let s = seed_for::<F>(0x2b01);
    for &n in &LENS {
        let len = n * F::BYTES;
        let mut a = noise(len, s ^ 0x7a00);
        let mut b = noise(len, s ^ 0x7b00);
        ops::canonicalize_assign::<F>(&mut a);
        ops::canonicalize_assign::<F>(&mut b);

        let mut got = vec![0xAAu8; len];
        ops::sub_into::<F>(&mut got, &a, &b);
        let mut want = vec![0u8; len];
        oracle_sub_into::<F>(&mut want, &a, &b);
        assert_eq!(
            got,
            want,
            "{}: sub_into overwrites dirty dst at {n} elems",
            F::NAME
        );
    }
}

#[test]
fn sub_into_matches_field_difference_on_every_field() {
    each_field!(
        check_sub_into,
        Aes8,
        Gf16,
        FanPaar16Field,
        Norm8,
        Cant8,
        Flat24,
        Flat64,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        ResidueU8,
        ResidueU16,
        ResidueU32,
        ResidueU64,
    );
}

#[test]
fn sub_into_canonicalizes_noncanonical_prime_lanes() {
    let m31_a: Vec<u8> = [0xFFFF_FFFFu32, 0x7FFF_FFFF, 3, 0]
        .map(u32::to_le_bytes)
        .concat();
    let m31_b: Vec<u8> = [0x7FFF_FFFFu32, 0x8000_0000, 1, 0xFFFF_FFFD]
        .map(u32::to_le_bytes)
        .concat();
    let mut got = vec![0u8; m31_a.len()];
    let mut want = vec![0u8; m31_a.len()];
    ops::sub_into::<Mersenne31>(&mut got, &m31_a, &m31_b);
    oracle_sub_into::<Mersenne31>(&mut want, &m31_a, &m31_b);
    assert_eq!(got, want, "Mersenne31 sub_into canonicalizes raw lanes");

    let gld_a: Vec<u8> = [u64::MAX, 0xFFFF_FFFF_0000_0000u64, 0xFFFF_FFFF_0000_0001, 7]
        .map(u64::to_le_bytes)
        .concat();
    let gld_b: Vec<u8> = [1, 0x7FFF_FFFF_FFFF_FFFFu64, 0x8000_0000_0000_0000, 2]
        .map(u64::to_le_bytes)
        .concat();
    let mut got = vec![0u8; gld_a.len()];
    let mut want = vec![0u8; gld_a.len()];
    ops::sub_into::<Goldilocks>(&mut got, &gld_a, &gld_b);
    oracle_sub_into::<Goldilocks>(&mut want, &gld_a, &gld_b);
    assert_eq!(got, want, "Goldilocks sub_into canonicalizes raw lanes");
}

fn check_broadcast_scalar_matches_filled_add<F: FieldBuffer>(lens: &[usize], values: &[Elem<F>]) {
    for &len in lens {
        let base = noise(len, 0x7400 + u64::from(F::DEGREE));
        let mut broadcast = vec![0u8; len];
        for &v in values {
            let mut encoded = [0u8; 8];
            F::encode(&mut encoded[..F::BYTES], v);
            for lane in broadcast.chunks_exact_mut(F::BYTES) {
                lane.copy_from_slice(&encoded[..F::BYTES]);
            }

            let mut got = base.clone();
            let mut want = base.clone();
            ops::add_assign_scalar::<F>(&mut got, v);
            ops::add_assign::<F>(&mut want, &broadcast);
            assert_eq!(got, want, "{} add_assign_scalar at {len} bytes", F::NAME);

            let mut got = base.clone();
            let mut want = base.clone();
            ops::sub_assign_scalar::<F>(&mut got, v);
            ops::sub_assign::<F>(&mut want, &broadcast);
            assert_eq!(got, want, "{} sub_assign_scalar at {len} bytes", F::NAME);
        }
    }
}

#[test]
fn broadcast_scalar_matches_filled_add_assign() {
    macro_rules! table {
        ($(($field:ty, $lens:expr, $vals:expr)),+ $(,)?) => { $(
            check_broadcast_scalar_matches_filled_add::<$field>(
                &$lens,
                &$vals.map(|v| pattern_elem::<$field>(0) + Elem::<$field>::from_raw(v)),
            );
        )+ };
    }
    let _ = pattern_elem::<Aes8>;
    table!(
        (Aes8, [1, 15, 16, 17, 31, 32, 33, 49, 257], [0u8, 1, 0x53]),
        (Rs8, [1, 15, 16, 17, 31, 32, 33, 49, 257], [0u8, 1, 0x53]),
        (
            Gf16,
            [2, 14, 16, 18, 30, 32, 34, 50, 258],
            [0u16, 1, 0x53a7]
        ),
        (
            Flat12,
            [2, 14, 16, 18, 30, 32, 34, 50, 258],
            [0u16, 1, 0x53A]
        ),
        (
            Flat13,
            [2, 14, 16, 18, 30, 32, 34, 50, 258],
            [0u16, 1, 0x1A5B]
        ),
        (
            Flat24,
            [4, 16, 20, 32, 36, 48, 52, 64, 260],
            [0u32, 1, 0x00A5_5A12]
        ),
        (
            Flat64,
            [8, 16, 24, 32, 40, 48, 56, 64, 264],
            [0u64, 1, 0xa55a_1234_dead_beef]
        ),
    );
}

fn check_wide_field_ops<F: FieldBuffer>(coeffs: &[Elem<F>]) {
    let row_len = F::BYTES * 17;
    let src0 = noise(row_len, 0x3200 + u64::from(F::DEGREE));
    let src1 = noise(row_len, 0x6400 + u64::from(F::DEGREE));

    let mut got = noise(row_len, 0x1010);
    let mut want = got.clone();
    ops::mul_add::<F>(&mut got, coeffs[1], &src0);
    oracle_mul_add::<F>(&mut want, coeffs[1], &src0);
    assert_eq!(got, want, "{} mul_add", F::NAME);

    let mut into = vec![0u8; row_len];
    ops::mul_into::<F>(&mut into, coeffs[2], &src0);
    let mut assign = src0.clone();
    ops::mul_assign::<F>(&mut assign, coeffs[2]);
    assert_eq!(into, assign, "{} mul_into/mul_assign", F::NAME);

    let mut elementwise = vec![0u8; row_len];
    ops::mul_elementwise_into::<F>(&mut elementwise, &src0, &src1);
    for ((got, a), b) in elementwise
        .chunks_exact(F::BYTES)
        .zip(src0.chunks_exact(F::BYTES))
        .zip(src1.chunks_exact(F::BYTES))
    {
        assert_eq!(F::decode(got), F::decode(a) * F::decode(b));
    }

    let mut scatter = noise(row_len * coeffs.len(), 0x2020);
    let mut scatter_want = scatter.clone();
    ops::mul_add_scatter::<F>(&mut scatter, row_len, coeffs, &src0);
    for (row, &coeff) in scatter_want.chunks_exact_mut(row_len).zip(coeffs) {
        oracle_mul_add::<F>(row, coeff, &src0);
    }
    assert_eq!(scatter, scatter_want, "{} scatter", F::NAME);

    let sources = [&src0[..], &src1[..]];
    let gather_coeffs = [coeffs[0], coeffs[2]];
    let mut gather = noise(row_len, 0x3030);
    let mut gather_want = gather.clone();
    ops::mul_add_gather::<F>(&mut gather, &gather_coeffs, &sources);
    for (&coeff, src) in gather_coeffs.iter().zip(sources) {
        oracle_mul_add::<F>(&mut gather_want, coeff, src);
    }
    assert_eq!(gather, gather_want, "{} gather", F::NAME);

    let reverse = [coeffs[2], coeffs[1], coeffs[0]];
    let terms = [(&coeffs[..3], &src0[..]), (&reverse[..], &src1[..])];
    let mut matrix = noise(row_len * 3, 0x4040);
    let mut matrix_want = matrix.clone();
    ops::mul_add_matrix::<F>(&mut matrix, row_len, 3, &terms);
    for &(term_coeffs, src) in &terms {
        for (row, &coeff) in matrix_want.chunks_exact_mut(row_len).zip(term_coeffs) {
            oracle_mul_add::<F>(row, coeff, src);
        }
    }
    assert_eq!(matrix, matrix_want, "{} matrix", F::NAME);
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

    fn wide_gf8<F: BinaryField<Raw = u8> + FieldBuffer>() {
        check_wide_field_ops::<F>(&[0u8, 1, 0x53, 0xff, 0x02].map(Elem::<F>::from_raw));
    }
    every_gf8_field!(wide_gf8);
}

#[test]
fn fan_paar_multi_row_and_lane_boundary_ops_match_oracle() {
    for coeff in [0u8, 1, 0xa5] {
        let c = Elem::<FanPaar8Field>::from_raw(coeff);
        for lanes in [1, 15, 16, 17, 31, 32, 33] {
            let src = noise(lanes, 0x3591);
            let mut dst = noise(lanes, 0x5fa9);
            let mut want = dst.clone();
            oracle_mul_add::<FanPaar8Field>(&mut want, c, &src);
            ops::mul_add::<FanPaar8Field>(&mut dst, c, &src);
            assert_eq!(dst, want, "FanPaar8: {lanes} lanes");
        }
    }
    for coeff in [0u16, 1, 0xa55a] {
        let c = Elem::<FanPaar16Field>::from_raw(coeff);
        for lanes in [1, 15, 16, 17, 31, 32, 33] {
            let len = lanes * 2;
            let src = noise(len, 0x3591);
            let mut dst = noise(len, 0x5fa9);
            let mut want = dst.clone();
            oracle_mul_add::<FanPaar16Field>(&mut want, c, &src);
            ops::mul_add::<FanPaar16Field>(&mut dst, c, &src);
            assert_eq!(dst, want, "FanPaar16: {lanes} lanes");
        }
    }

    const FP8_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let coeff_at = |j: usize| Elem::<FanPaar8Field>::from_raw(FP8_COEFFS[j % FP8_COEFFS.len()]);
    for &len in &[1usize, 16, 17, 32, 33, 64, 65, 128, 129] {
        let src = noise(len, 0x5f11);
        for &nrows in &[1usize, 3, 8, 9, 13] {
            let coeffs: Vec<Elem<FanPaar8Field>> = (0..nrows).map(coeff_at).collect();
            let initial_rows = noise(len * nrows, 0x5f12);
            let mut rows = initial_rows.clone();
            let mut want = initial_rows.clone();
            ops::mul_add_scatter::<FanPaar8Field>(&mut rows, len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(len).zip(&coeffs) {
                oracle_mul_add::<FanPaar8Field>(row, coeff, &src);
            }
            assert_eq!(rows, want, "FanPaar8 scatter: len {len} nrows {nrows}");
            let vector = ops::CoeffVec::<FanPaar8Field>::new(&coeffs);
            let mut plan_rows = initial_rows;
            ops::mul_add_scatter_with::<FanPaar8Field>(&mut plan_rows, len, vector.as_ref(), &src);
            assert_eq!(plan_rows, want);
        }
        for &nterms in &[0usize, 1, 2, 3, 4, 8, 9, 17] {
            let sources: Vec<Vec<u8>> =
                (0..nterms).map(|t| noise(len, 0x5f13 + t as u64)).collect();
            let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
            let coeffs: Vec<Elem<FanPaar8Field>> = (0..nterms).map(coeff_at).collect();
            let initial = noise(len, 0x5f14);
            let mut dst = initial.clone();
            let mut want = initial.clone();
            ops::mul_add_gather::<FanPaar8Field>(&mut dst, &coeffs, &srcs);
            for (&coeff, &src) in coeffs.iter().zip(&srcs) {
                oracle_mul_add::<FanPaar8Field>(&mut want, coeff, src);
            }
            assert_eq!(dst, want, "FanPaar8 gather: len {len} nterms {nterms}");
            if nterms > 0 {
                let vector = ops::CoeffVec::<FanPaar8Field>::new(&coeffs);
                let mut plan_dst = initial;
                ops::mul_add_gather_with::<FanPaar8Field>(&mut plan_dst, vector.as_ref(), &srcs);
                assert_eq!(plan_dst, want);
            }
        }
        for &nrows in &[1usize, 2, 4, 8, 9] {
            for &nterms in &[1usize, 2, 3, 8, 9] {
                let sources: Vec<Vec<u8>> =
                    (0..nterms).map(|t| noise(len, 0x5f15 + t as u64)).collect();
                let coeff_sets: Vec<Vec<Elem<FanPaar8Field>>> = (0..nterms)
                    .map(|t| (0..nrows).map(|j| coeff_at(t * 7 + j)).collect())
                    .collect();
                let terms: Vec<(&[Elem<FanPaar8Field>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();
                let initial_rows = noise(len * nrows, 0x5f16);
                let mut rows = initial_rows.clone();
                let mut want = initial_rows.clone();
                ops::mul_add_matrix::<FanPaar8Field>(&mut rows, len, nrows, &terms);
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(len).zip(coeffs) {
                        oracle_mul_add::<FanPaar8Field>(row, coeff, src);
                    }
                }
                assert_eq!(
                    rows, want,
                    "FanPaar8 matrix: len {len} nrows {nrows} nterms {nterms}"
                );
                let flat: Vec<Elem<FanPaar8Field>> =
                    coeff_sets.iter().flat_map(|c| c.iter().copied()).collect();
                let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                let matrix =
                    ops::CoeffMatrix::<FanPaar8Field>::from_source_major(nterms, nrows, &flat);
                let mut plan_rows = initial_rows;
                ops::mul_add_matrix_with::<FanPaar8Field>(&mut plan_rows, len, &matrix, &src_refs);
                assert_eq!(plan_rows, want);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Backend queries & prepared-coefficient plumbing
// ---------------------------------------------------------------------------

#[test]
fn backend_reports_match_family_routes() {
    use fgf::{Backend, backend, backend_for};

    let process = backend();
    if cfg!(not(feature = "simd")) {
        assert!(matches!(process, Backend::Scalar), "simd is compiled out");
    }

    fn backend_level(b: Backend) -> u8 {
        match b {
            Backend::Scalar => 0,
            Backend::V2 | Backend::Neon => 1,
            Backend::V3 | Backend::NeonAes => 2,
            Backend::V3GfniCrypto | Backend::Sve2 => 3,
            Backend::V4x | Backend::Sve2Aes => 4,
            _ => 0,
        }
    }

    macro_rules! queries {
        ($($field:ty),+ $(,)?) => {$(
            let per_field = backend_for::<$field>();
            assert!(
                backend_level(per_field) <= backend_level(process),
                concat!(stringify!($field), ": field backend exceeds the process backend")
            );
        )+};
    }
    queries!(
        Aes8,
        Rs8,
        Norm8,
        Cant8,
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
    let aarch64_tier = matches!(
        process,
        Backend::Neon | Backend::NeonAes | Backend::Sve2 | Backend::Sve2Aes
    );
    let aarch64_aes = matches!(process, Backend::NeonAes | Backend::Sve2Aes);

    for (name, got) in [
        ("Custom8Row", backend_for::<Custom8Row>()),
        ("Custom16Row", backend_for::<Custom16Row>()),
        ("Custom32Row", backend_for::<Custom32Row>()),
        ("Custom64Row", backend_for::<Custom64Row>()),
        ("NormalBase16Row", backend_for::<NormalBase16Row>()),
    ] {
        assert_eq!(
            got,
            Backend::Scalar,
            "{name} must report the scalar fallback"
        );
    }

    let tier_or_scalar = |served: bool| if served { process } else { Backend::Scalar };
    assert_eq!(backend_for::<Norm8>(), tier_or_scalar(aarch64_tier));
    assert_eq!(backend_for::<Cant8>(), tier_or_scalar(aarch64_tier));
    assert_eq!(backend_for::<Flat4>(), tier_or_scalar(aarch64_tier));
    assert_eq!(backend_for::<Flat12>(), tier_or_scalar(aarch64_aes));
    assert_eq!(backend_for::<Flat13>(), tier_or_scalar(aarch64_aes));
    assert_eq!(backend_for::<Flat24>(), tier_or_scalar(aarch64_aes));
    assert_eq!(backend_for::<Flat64>(), tier_or_scalar(aarch64_aes));

    assert_eq!(
        backend_for::<Aes8>(),
        tier_or_scalar(x86_tier || aarch64_tier)
    );
    assert_eq!(
        backend_for::<Rs8>(),
        tier_or_scalar(x86_tier || aarch64_tier)
    );
    assert_eq!(
        backend_for::<Gf16>(),
        tier_or_scalar(x86_tier || aarch64_tier)
    );
    assert_eq!(backend_for::<Gf32>(), tier_or_scalar(gfni || aarch64_tier));
    assert_eq!(backend_for::<Gf64>(), tier_or_scalar(gfni || aarch64_tier));
    assert_eq!(
        backend_for::<FanPaar8Field>(),
        if aarch64_tier {
            process
        } else {
            match process {
                Backend::V4x | Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
                Backend::V2 => Backend::V2,
                _ => Backend::Scalar,
            }
        }
    );
    assert_eq!(
        backend_for::<FanPaar16Field>(),
        tier_or_scalar(x86_tier || aarch64_tier)
    );
    assert_eq!(
        backend_for::<FanPaar32Field>(),
        tier_or_scalar(gfni || process == Backend::V3 || aarch64_tier)
    );
    assert_eq!(
        backend_for::<FanPaar64Field>(),
        tier_or_scalar(gfni || process == Backend::V3 || aarch64_tier)
    );

    let prime = if aarch64_tier {
        process
    } else {
        match process {
            Backend::V4x => Backend::V4x,
            Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
            Backend::V2 => Backend::V2,
            _ => Backend::Scalar,
        }
    };
    assert_eq!(backend_for::<Mersenne31>(), prime);
    assert_eq!(backend_for::<Goldilocks>(), prime);
    assert_eq!(backend_for::<QuadMersenne31>(), prime);
}

#[test]
fn flat_rows_report_scalar_and_accept_empty_rows() {
    let expected_wide = if cfg!(all(feature = "simd", target_arch = "aarch64"))
        && matches!(
            fgf::backend(),
            fgf::Backend::NeonAes | fgf::Backend::Sve2Aes
        ) {
        fgf::backend()
    } else {
        fgf::Backend::Scalar
    };
    assert_eq!(fgf::backend_for::<Flat12>(), expected_wide);
    assert_eq!(fgf::backend_for::<Flat13>(), expected_wide);
    assert_eq!(fgf::backend_for::<Flat64>(), expected_wide);
    assert!(ops::is_zero::<Flat12>(&[]));
    assert!(ops::is_equal::<Flat13>(&[], &[]));
    ops::canonicalize_assign::<Flat24>(&mut []);
    ops::mul_add::<Flat64>(&mut [], Elem::<Flat64>::ONE, &[]);
    ops::mul_into::<Flat12>(&mut [], Elem::<Flat12>::ZERO, &[]);
}

#[test]
fn prepared_collection_contents_and_clones() {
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

    let matrix_vals = [
        coeffs[0], coeffs[1], coeffs[2], coeffs[2], coeffs[1], coeffs[0],
    ];
    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(2, 3, &matrix_vals);
    assert_eq!((matrix.source_count(), matrix.output_count()), (2, 3));
    assert_eq!(matrix.len(), 6);
    assert!(!matrix.is_empty());
    assert_eq!(matrix.to_source_major(), matrix_vals);
    assert!(matrix.get_at(2, 0).is_none());
    assert_eq!(matrix.get_at(1, 2).map(|c| c.value()), Some(coeffs[0]));
    assert!(matrix.get_at(0, 3).is_none());

    let coeff_clone = coeff;
    assert_eq!(coeff_clone.value(), coeffs[0]);

    let matrix_zero = ops::CoeffMatrix::<Gf16>::from_source_major(3, 0, &[]);
    assert!(matrix_zero.is_empty());
    for source in 0..3 {
        let view = matrix_zero.source(source).expect("source in bounds");
        assert!(view.is_empty());
        assert!(view.get(0).is_none());
    }
    assert!(matrix_zero.source(3).is_none());

    // pack/unpack helpers round trip.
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
    for len in [0usize, 1, 7, 64] {
        let row = noise(len * Flat13::BYTES, 0x7705 ^ len as u64);
        let mut want = vec![Elem::<Flat13>::ZERO; len];
        ops::unpack::<Flat13>(&mut want, &row);
        assert_eq!(ops::unpack_to_vec::<Flat13>(&row), want);
    }

    // Matrix source view drives scatter directly.
    let row_len = 66;
    let src = noise(row_len, 0x3b1);
    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(2, 2, &matrix_vals[..4]);
    let view = matrix.source(1).expect("source 1 in bounds");
    let mut got = noise(row_len * 2, 0x3b2);
    let mut want = got.clone();
    ops::mul_add_scatter_with(&mut got, row_len, view, &src);
    ops::mul_add_scatter::<Gf16>(&mut want, row_len, &matrix_vals[2..4], &src);
    assert_eq!(got, want);
}

#[test]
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
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut gather = noise(row_len, 0x365);
    let mut gather_want = gather.clone();
    ops::mul_add_gather_with(&mut gather, vector.as_ref(), &source_refs);
    ops::mul_add_gather::<Gf16>(&mut gather_want, &coeffs, &source_refs);
    assert_eq!(gather, gather_want);

    let matrix_values = [1u16, 0x0108, 2, 3, 0, 0xffff].map(Elem::<Gf16>::from_raw);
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

    // Identical raw bytes in distinct polynomials do not collapse.
    let src8 = noise(192, 0x601);
    for raw in [0x53u8, 0x8d, 0xff] {
        let p1 = ops::Coeff::<Poly12D>::new(Elem::<Poly12D>::from_raw(raw));
        let p2 = ops::Coeff::<Poly187>::new(Elem::<Poly187>::from_raw(raw));
        let mut g1 = noise(192, 0x602);
        let mut g2 = g1.clone();
        ops::mul_add_with::<Poly12D>(&mut g1, &p1, &src8);
        ops::mul_add_with::<Poly187>(&mut g2, &p2, &src8);
        assert_ne!(g1, g2);
    }

    // One source against 7 outputs exercises 4+2+1 blocking in Rs8.
    let coeffs7: Vec<Elem<Rs8>> = (0..7)
        .map(|r| Elem::<Rs8>::from_raw(2 + ((r * 37 + 11) % 254) as u8))
        .collect();
    let m7 = ops::CoeffMatrix::<Rs8>::from_source_major(1, 7, &coeffs7);
    let src7 = noise(96, 0x8f1);
    let mut got7 = noise(96 * 7, 0x8f2);
    ops::mul_into_matrix_with::<Rs8>(&mut got7, 96, &m7, &[src7.as_slice()]);
    for (row, &c) in coeffs7.iter().enumerate() {
        let mut want7 = vec![0u8; 96];
        oracle_mul_into::<Rs8>(&mut want7, c, &src7);
        assert_eq!(&got7[row * 96..(row + 1) * 96], want7.as_slice());
    }
}

fn assert_blocked_prepared_shapes<F: FieldBuffer>(row_len: usize, seed: u64) {
    const NROWS: usize = 5;
    const NTERMS: usize = 9;
    let coefficient_bytes = noise(NROWS * NTERMS * F::BYTES, seed);
    let mut values: Vec<Elem<F>> = coefficient_bytes
        .chunks_exact(F::BYTES)
        .map(F::decode)
        .collect();
    values[0] = Elem::<F>::ZERO;
    values[1] = Elem::<F>::ONE;

    let vector = ops::CoeffVec::<F>::new(&values[..NROWS]);
    let src = noise(row_len, seed + 1);
    let mut scatter = noise(row_len * NROWS, seed + 2);
    let mut scatter_want = scatter.clone();
    ops::mul_add_scatter_with(&mut scatter, row_len, vector.as_ref(), &src);
    ops::mul_add_scatter::<F>(&mut scatter_want, row_len, &values[..NROWS], &src);
    assert_eq!(scatter, scatter_want);

    let gather_sources: Vec<Vec<u8>> = (0..NROWS)
        .map(|i| noise(row_len, seed + 10 + i as u64))
        .collect();
    let gather_refs: Vec<&[u8]> = gather_sources.iter().map(Vec::as_slice).collect();
    let mut gather = noise(row_len, seed + 20);
    let mut gather_want = gather.clone();
    ops::mul_add_gather_with(&mut gather, vector.as_ref(), &gather_refs);
    ops::mul_add_gather::<F>(&mut gather_want, &values[..NROWS], &gather_refs);
    assert_eq!(gather, gather_want);

    let coding = ops::CoeffMatrix::<F>::from_source_major(NTERMS, NROWS, &values);
    let matrix_sources: Vec<Vec<u8>> = (0..NTERMS)
        .map(|i| noise(row_len, seed + 30 + i as u64))
        .collect();
    let matrix_refs: Vec<&[u8]> = matrix_sources.iter().map(Vec::as_slice).collect();
    let raw_terms: Vec<(&[Elem<F>], &[u8])> = values
        .chunks_exact(NROWS)
        .zip(matrix_refs.iter().copied())
        .collect();
    let mut matrix = noise(row_len * NROWS, seed + 40);
    let mut matrix_want = matrix.clone();
    ops::mul_add_matrix_with(&mut matrix, row_len, &coding, &matrix_refs);
    ops::mul_add_matrix::<F>(&mut matrix_want, row_len, NROWS, &raw_terms);
    assert_eq!(matrix, matrix_want);

    let mut overwritten = noise(row_len * NROWS, seed + 50);
    let mut overwritten_want = noise(row_len * NROWS, seed + 51);
    ops::mul_into_matrix_with(&mut overwritten, row_len, &coding, &matrix_refs);
    ops::mul_into_matrix::<F>(&mut overwritten_want, row_len, NROWS, &raw_terms);
    assert_eq!(overwritten, overwritten_want);
}

#[test]
fn blocked_prepared_shapes_match_raw_operations_across_group_boundaries() {
    assert_blocked_prepared_shapes::<Aes8>(79, 0x370);
    assert_blocked_prepared_shapes::<Gf16>(78, 0x380);
    assert_blocked_prepared_shapes::<Aes8>(591, 0x390);
    assert_blocked_prepared_shapes::<Rs8>(591, 0x3a0);
    assert_blocked_prepared_shapes::<Poly12D>(591, 0x3b0);
    assert_blocked_prepared_shapes::<Poly187>(591, 0x3c0);
    assert_blocked_prepared_shapes::<Flat4>(591, 0x3d0);
    assert_blocked_prepared_shapes::<Flat12>(590, 0x3e0);
    assert_blocked_prepared_shapes::<Flat13>(590, 0x3f0);
    assert_blocked_prepared_shapes::<Flat24>(588, 0x400);
    assert_blocked_prepared_shapes::<Flat64>(592, 0x410);
}

#[test]
fn zero_and_empty_inputs_are_well_defined() {
    let mut empty: [u8; 0] = [];
    ops::mul_add::<Aes8>(&mut empty, Elem::<Aes8>::from_raw(5), &[]);
    ops::mul_into::<Aes8>(&mut empty, Elem::<Aes8>::from_raw(5), &[]);
    ops::mul_assign::<Aes8>(&mut empty, Elem::<Aes8>::from_raw(5));
    ops::add_assign::<Aes8>(&mut empty, &[]);
    ops::sub_assign::<Aes8>(&mut empty, &[]);
    ops::mul_elementwise_into::<Aes8>(&mut empty, &[], &[]);
    ops::mul_elementwise_assign::<Aes8>(&mut empty, &[]);
    ops::add_assign_scalar::<Aes8>(&mut empty, Elem::<Aes8>::from_raw(7));
    ops::sub_assign_scalar::<Gf16>(&mut empty, Elem::<Gf16>::from_raw(7));
    ops::mul_elementwise_assign::<Goldilocks>(&mut empty, &[]);
    ops::add_assign_scalar::<Mersenne31>(&mut empty, Elem::<Mersenne31>::from_raw(0));
    ops::sub_into::<Aes8>(&mut [], &[], &[]);
    ops::sub_into::<Mersenne31>(&mut [], &[], &[]);
    ops::sub_into::<ResidueU64>(&mut [], &[], &[]);
    ops::mul_add_scatter::<Aes8>(&mut empty, 0, &[Elem::<Aes8>::from_raw(3)], &[]);
    ops::mul_add_gather::<Aes8>(&mut empty, &[], &[]);
    ops::mul_into_scatter::<Aes8>(&mut [0xa5; 8], 0, &[Elem::<Aes8>::from_raw(0x53); 3], &[]);

    let mut dst = noise(96, 0x4a0);
    ops::mul_into_gather::<Aes8>(&mut dst, &[], &[]);
    assert!(dst.iter().all(|&b| b == 0));

    let mut dst = noise(96, 0x4a1);
    let sources = [noise(96, 0x4a2), noise(96, 0x4a3)];
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    ops::mul_into_gather::<Gf16>(&mut dst, &[Elem::<Gf16>::ZERO; 2], &refs);
    assert!(dst.iter().all(|&b| b == 0));

    let len = 96;
    let src = noise(len, 0xf0);
    let original = noise(len, 0x0f);
    let mut buffer = original.clone();
    ops::mul_add::<Aes8>(&mut buffer, Elem::<Aes8>::ZERO, &src);
    assert_eq!(buffer, original);
    let mut buffer = original.clone();
    ops::mul_add::<Aes8>(&mut buffer, Elem::<Aes8>::ONE, &src);
    let want: Vec<u8> = original.iter().zip(&src).map(|(a, b)| a ^ b).collect();
    assert_eq!(buffer, want);
    let mut buffer = original;
    ops::mul_assign::<Gf16>(&mut buffer, Elem::<Gf16>::ZERO);
    assert!(buffer.iter().all(|&b| b == 0));
}

// ---------------------------------------------------------------------------
// Consolidated geometry validation (panics without mutating dst)
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "mul_add_matrix_at:")]
fn matrix_scattered_rejects_overlapping_rows() {
    let mut dst = [0u8; 64];
    let coeffs = [Elem::<Aes8>::from_raw(1); 2];
    ops::mul_add_matrix_at::<Aes8>(&mut dst, 16, &[0, 8], &[(&coeffs, &[0u8; 16])]);
}

#[test]
#[should_panic]
fn mul_into_scatter_rejects_wrong_row_count() {
    let mut rows = [0u8; 30];
    let coeffs = [Elem::<Aes8>::from_raw(1); 4];
    ops::mul_into_scatter::<Aes8>(&mut rows, 8, &coeffs, &[0u8; 8]);
}

#[test]
fn geometry_validation_rejects_before_writing() {
    let c8 = Elem::<Aes8>::from_raw(2);
    let c8s = [Elem::<Aes8>::from_raw(1); 2];
    let good8 = [0u8; 8];
    let short8 = [0u8; 4];

    // Single-buffer geometry
    rejects_untouched(&[0u8; 8], "mul_add:", |d| {
        ops::mul_add::<Aes8>(d, c8, &[0u8; 4])
    });
    rejects_untouched(&[0u8; 3], "mul_add:", |d| {
        ops::mul_add::<Gf16>(d, Elem::<Gf16>::ONE, &[0u8; 3]);
    });
    rejects_untouched(&[0u8; 8], "mul_elementwise_into:", |d| {
        ops::mul_elementwise_into::<Aes8>(d, &[0u8; 7], &[0u8; 8]);
    });
    rejects_untouched(&[0u8; 8], "mul_elementwise_into:", |d| {
        ops::mul_elementwise_into::<Aes8>(d, &[0u8; 8], &[0u8; 7]);
    });
    rejects_untouched(&[0u8; 8], "mul_elementwise_assign:", |d| {
        ops::mul_elementwise_assign::<Aes8>(d, &[0u8; 7]);
    });
    rejects_untouched(&[0u8; 6], "add_assign_scalar:", |d| {
        ops::add_assign_scalar::<Goldilocks>(d, Elem::<Goldilocks>::ONE);
    });
    rejects_untouched(&[0u8; 8], "sub_into:", |d| {
        ops::sub_into::<Aes8>(d, &[0u8; 7], &[0u8; 8]);
    });
    rejects_untouched(&[0u8; 8], "sub_into:", |d| {
        ops::sub_into::<Aes8>(d, &[0u8; 8], &[0u8; 9]);
    });
    rejects_untouched(&[0u8; 6], "sub_into:", |d| {
        ops::sub_into::<Goldilocks>(d, &[0u8; 6], &[0u8; 6]);
    });

    // Scatter / gather / matrix / scattered matrix
    rejects_untouched(&[0u8; 30], "mul_add_scatter:", |d| {
        ops::mul_add_scatter::<Aes8>(d, 8, &[Elem::<Aes8>::ONE; 4], &good8);
    });
    rejects_untouched(&[0u8; 16], "mul_into_scatter:", |d| {
        ops::mul_into_scatter::<Aes8>(d, 7, &c8s, &good8);
    });
    rejects_untouched(&good8, "mul_into_gather:", |d| {
        ops::mul_into_gather::<Aes8>(d, &[c8, Elem::<Aes8>::from_raw(3)], &[&good8]);
    });
    rejects_untouched(&good8, "mul_into_gather:", |d| {
        ops::mul_into_gather::<Aes8>(d, &[c8], &[&[0u8; 7]]);
    });
    rejects_untouched(&[0u8; 16], "mul_add_gather:", |d| {
        ops::mul_add_gather::<Aes8>(d, &[c8], &[&good8, &good8]);
    });
    rejects_untouched(&good8, "mul_add_gather:", |d| {
        ops::mul_add_gather::<Aes8>(d, &[c8], &[&[0u8; 7]]);
    });

    let v2 = ops::CoeffVec::<Aes8>::new(&c8s);
    rejects_untouched(&[0u8; 12], "mul_add_scatter_with:", |d| {
        ops::mul_add_scatter_with::<Aes8>(d, 8, v2.as_ref(), &good8);
    });
    rejects_untouched(&good8, "mul_add_gather_with:", |d| {
        ops::mul_add_gather_with::<Aes8>(d, v2.as_ref(), &[&good8]);
    });
    rejects_untouched(&good8, "mul_add_gather_with:", |d| {
        ops::mul_add_gather_with::<Aes8>(d, v2.as_ref(), &[&good8, &short8]);
    });
    rejects_untouched(&good8, "mul_into_gather_with:", |d| {
        ops::mul_into_gather_with::<Aes8>(d, v2.as_ref(), &[&good8]);
    });
    rejects_untouched(&good8, "mul_into_gather_with:", |d| {
        ops::mul_into_gather_with::<Aes8>(d, v2.as_ref(), &[&good8, &short8]);
    });

    rejects_untouched(&[0u8; 20], "mul_add_matrix:", |d| {
        ops::mul_add_matrix::<Aes8>(d, 8, 3, &[(&[c8; 3], &good8)]);
    });
    rejects_untouched(&[0u8; 24], "mul_add_matrix:", |d| {
        ops::mul_add_matrix::<Aes8>(d, 8, 3, &[(&c8s, &good8)]);
    });
    rejects_untouched(&[0u8; 24], "mul_add_matrix:", |d| {
        ops::mul_add_matrix::<Aes8>(d, 8, 3, &[(&[c8; 3], &short8)]);
    });
    rejects_untouched(&[0u8; 20], "mul_into_matrix:", |d| {
        ops::mul_into_matrix::<Aes8>(d, 8, 3, &[(&[c8; 3], &good8)]);
    });
    rejects_untouched(&[0u8; 24], "mul_into_matrix:", |d| {
        ops::mul_into_matrix::<Aes8>(d, 8, 3, &[(&c8s, &good8)]);
    });
    rejects_untouched(&[0u8; 24], "mul_into_matrix:", |d| {
        ops::mul_into_matrix::<Aes8>(d, 8, 3, &[(&[c8; 3], &short8)]);
    });

    let m12 = ops::CoeffMatrix::<Aes8>::from_source_major(1, 2, &c8s);
    rejects_untouched(&[0u8; 12], "mul_add_matrix_with:", |d| {
        ops::mul_add_matrix_with::<Aes8>(d, 8, &m12, &[&good8]);
    });
    rejects_untouched(&[0u8; 16], "mul_add_matrix_with:", |d| {
        ops::mul_add_matrix_with::<Aes8>(d, 8, &m12, &[&good8, &good8]);
    });
    rejects_untouched(&[0u8; 16], "mul_add_matrix_with:", |d| {
        ops::mul_add_matrix_with::<Aes8>(d, 8, &m12, &[&short8]);
    });
    rejects_untouched(&[0u8; 12], "mul_into_matrix_with:", |d| {
        ops::mul_into_matrix_with::<Aes8>(d, 8, &m12, &[&good8]);
    });
    rejects_untouched(&[0u8; 16], "mul_into_matrix_with:", |d| {
        ops::mul_into_matrix_with::<Aes8>(d, 8, &m12, &[&good8, &good8]);
    });
    rejects_untouched(&[0u8; 16], "mul_into_matrix_with:", |d| {
        ops::mul_into_matrix_with::<Aes8>(d, 8, &m12, &[&short8]);
    });

    // Scattered matrix geometry
    let good16 = [0u8; 16];
    let short16 = [0u8; 8];
    rejects_untouched(&[0u8; 32], "mul_add_matrix_at:", |d| {
        ops::mul_add_matrix_at::<Aes8>(d, 16, &[0, 24], &[(&c8s, &good16)]);
    });
    rejects_untouched(&[0u8; 32], "mul_add_matrix_at:", |d| {
        ops::mul_add_matrix_at::<Gf16>(d, 16, &[0, 17], &[(&[Elem::<Gf16>::ONE; 2], &good16)]);
    });
    rejects_untouched(&[0u8; 64], "mul_add_matrix_at:", |d| {
        ops::mul_add_matrix_at::<Aes8>(d, 16, &[0, 16, 32], &[(&c8s, &good16)]);
    });
    rejects_untouched(&[0u8; 32], "mul_add_matrix_at:", |d| {
        ops::mul_add_matrix_at::<Aes8>(d, 16, &[0, 16], &[(&c8s, &short16)]);
    });
    rejects_untouched(&[0u8; 64], "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Aes8>(d, 16, &[0, 8], &[(&c8s, &good16)]);
    });
    rejects_untouched(&[0u8; 32], "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Aes8>(d, 16, &[0, 24], &[(&c8s, &good16)]);
    });
    rejects_untouched(&[0u8; 64], "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Aes8>(d, 16, &[0, 16, 32], &[(&c8s, &good16)]);
    });
    rejects_untouched(&[0u8; 64], "mul_add_matrix_at_with:", |d| {
        ops::mul_add_matrix_at_with::<Aes8>(d, 16, &[0, 8], &m12, &[&good16]);
    });
    rejects_untouched(&[0u8; 64], "mul_add_matrix_at_with:", |d| {
        ops::mul_add_matrix_at_with::<Aes8>(d, 16, &[0, 16], &m12, &[&good16, &good16]);
    });
    let wide = ops::CoeffMatrix::<Aes8>::from_source_major(1, 3, &[Elem::<Aes8>::ONE; 3]);
    rejects_untouched(&[0u8; 64], "mul_into_matrix_at_with:", |d| {
        ops::mul_into_matrix_at_with::<Aes8>(d, 16, &[0, 16], &wide, &[&good16]);
    });

    // Packing & construction
    rejects_untouched(&[0u8; 2], "pack:", |d| {
        ops::pack::<Aes8>(d, &[Elem::<Aes8>::ONE; 3]);
    });
    rejects_untouched(&[0u8; 0], "CoeffMatrix::from_source_major", |_| {
        let _ = ops::CoeffMatrix::<Aes8>::from_source_major(usize::MAX, 2, &[Elem::<Aes8>::ONE; 3]);
    });
}

#[test]
#[should_panic(expected = "unpack:")]
fn unpack_rejects_source_mismatch() {
    let mut out = [Elem::<Aes8>::ZERO; 3];
    ops::unpack::<Aes8>(&mut out, &[0u8; 2]);
}

#[test]
#[should_panic(expected = "unpack_to_vec:")]
fn unpack_to_vec_rejects_partial_trailing_element() {
    let _ = ops::unpack_to_vec::<Gf16>(&[0u8; 3]);
}

#[test]
fn fallback_geometry_rejects_before_writing() {
    rejects_untouched(&[0u8; 4], "mul_add:", |d| {
        ops::mul_add::<Norm8>(d, pattern_elem(0x53), &[0u8; 8]);
    });
    rejects_untouched(&[0u8; 3], "mul_assign:", |d| {
        ops::mul_assign::<Custom16Row>(d, pattern_elem(0x53));
    });
    rejects_untouched(&[0u8; 6], "mul_add_scatter:", |d| {
        ops::mul_add_scatter::<Custom16Row>(
            d,
            2,
            &[pattern_elem::<Custom16Row>(0x53); 4],
            &[0u8; 2],
        );
    });
    rejects_untouched(&[0u8; 3], "mul_add_matrix:", |d| {
        let coeffs = [pattern_elem::<Cant8>(0x53); 2];
        ops::mul_add_matrix::<Cant8>(d, 1, 3, &[(&coeffs, &[0u8; 1])]);
    });
    rejects_untouched(&[0u8; 12], "mul_add_matrix_at:", |d| {
        let coeffs = [pattern_elem::<Custom32Row>(0x53); 2];
        ops::mul_add_matrix_at::<Custom32Row>(d, 8, &[0, 4], &[(&coeffs, &[0u8; 8])]);
    });
    rejects_untouched(&[0u8; 10], "add_assign_rows:", |d| {
        ops::add_assign_rows::<Norm8>(d, 4, &[0u8; 10]);
    });
    let elems = [pattern_elem::<Norm8>(0x53); 4];
    let matrix = ops::CoeffMatrix::<Norm8>::from_source_major(2, 2, &elems);
    let srcs: [&[u8]; 3] = [&[0u8; 2], &[0u8; 2], &[0u8; 2]];
    rejects_untouched(&[0u8; 4], "mul_into_matrix_with:", |d| {
        ops::mul_into_matrix_with::<Norm8>(d, 2, &matrix, &srcs);
    });
}

#[test]
#[should_panic(expected = "unpack:")]
fn fallback_unpack_rejects_source_mismatch() {
    let mut out = [Elem::<Custom32Row>::ZERO; 4];
    ops::unpack::<Custom32Row>(&mut out, &[0u8; 3]);
}

// ---------------------------------------------------------------------------
// add_assign_rows / sub_assign_rows
// ---------------------------------------------------------------------------

fn check_assign_rows<F: FieldBuffer, const SUB: bool>(seed: u64) {
    let s = seed_for::<F>(seed);
    for &elems in &ROW_LEN_ELEMS {
        let row_len = elems * F::BYTES;
        for &rows in &ROW_COUNTS {
            let len = rows * row_len;
            let mut src = noise(len, s ^ row_len as u64);
            let mut got = noise(len, s.wrapping_add(0x515) ^ rows as u64);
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
            assert_eq!(got, want, "{}: rl={row_len} rows={rows}", F::NAME);
        }
    }
}

#[test]
fn assign_rows_match_oracle() {
    fn gf8<F: BinaryField<Raw = u8> + FieldBuffer>() {
        check_assign_rows::<F, false>(0x1001);
    }
    every_gf8_field!(gf8);
    check_assign_rows::<Flat16, false>(0x1011);
    check_assign_rows::<Flat32, false>(0x1012);
    check_assign_rows::<Flat64, false>(0x1013);
    check_assign_rows::<Gf16, false>(0x2002);
    check_assign_rows::<Gf64, false>(0x3003);
    check_assign_rows::<FanPaar8Field, false>(0x4004);
    check_assign_rows::<Mersenne31, false>(0x5005);

    check_assign_rows::<Aes8, true>(0x1101);
    check_assign_rows::<Gf16, true>(0x2202);
    check_assign_rows::<Flat16, true>(0x2211);
    check_assign_rows::<Flat64, true>(0x2213);
    check_assign_rows::<Mersenne31, true>(0x5505);

    // Extreme fill patterns
    for (fill, check_m31) in [(0x00u8, true), (0xffu8, false)] {
        let len = 32 * 5;
        let src8 = vec![fill; len];
        let mut got8 = src8.clone();
        let mut want8 = src8.clone();
        ops::add_assign_rows::<Aes8>(&mut got8, 32, &src8);
        oracle_add_assign_rows::<Aes8>(&mut want8, 32, &src8);
        assert_eq!(got8, want8);
        let src16 = vec![fill; len * 2];
        let mut got16 = src16.clone();
        let mut want16 = src16.clone();
        ops::add_assign_rows::<Gf16>(&mut got16, 64, &src16);
        oracle_add_assign_rows::<Gf16>(&mut want16, 64, &src16);
        assert_eq!(got16, want16);
        if check_m31 {
            let src31 = vec![0x7f; len * 4];
            let mut got31 = src31.clone();
            let mut want31 = src31.clone();
            ops::add_assign_rows::<Mersenne31>(&mut got31, 128, &src31);
            oracle_add_assign_rows::<Mersenne31>(&mut want31, 128, &src31);
            assert_eq!(got31, want31);
        }
    }

    // Round trip & wide rows
    for &elems in &[1usize, 9, 33] {
        let len = 5 * elems;
        let src = noise(len, 0x5a5a);
        let dst = noise(len, 0xa5a5);
        let mut buf = dst.clone();
        ops::add_assign_rows::<Aes8>(&mut buf, elems, &src);
        ops::sub_assign_rows::<Aes8>(&mut buf, elems, &src);
        assert_eq!(buf, dst);
    }
    let big_len = 5 * 512;
    let src = noise(big_len, 0x9999);
    let mut got = noise(big_len, 0xaaaa);
    let mut want = got.clone();
    ops::add_assign_rows::<Gf16>(&mut got, 512, &src);
    oracle_add_assign_rows::<Gf16>(&mut want, 512, &src);
    assert_eq!(got, want);
}

#[test]
fn assign_rows_geometry_rejects_before_writing() {
    rejects_untouched(&[0u8; 16], "add_assign_rows:", |d| {
        ops::add_assign_rows::<Aes8>(d, 0, &[0u8; 16]);
    });
    rejects_untouched(&[0u8; 12], "add_assign_rows:", |d| {
        ops::add_assign_rows::<Gf16>(d, 3, &[0u8; 12]);
    });
    rejects_untouched(&[0u8; 16], "add_assign_rows:", |d| {
        ops::add_assign_rows::<Aes8>(d, 8, &[0u8; 8]);
    });
    rejects_untouched(&[0u8; 20], "add_assign_rows:", |d| {
        ops::add_assign_rows::<Aes8>(d, 8, &[0u8; 20]);
    });
    rejects_untouched(&[0u8; 20], "sub_assign_rows:", |d| {
        ops::sub_assign_rows::<Mersenne31>(d, 8, &[0u8; 20]);
    });
    let mut empty: [u8; 0] = [];
    ops::add_assign_rows::<Aes8>(&mut empty, 16, &[]);
    ops::sub_assign_rows::<Mersenne31>(&mut empty, 4, &[]);
}

// ---------------------------------------------------------------------------
// add_gather_offsets & mul_*_gather_offsets
// ---------------------------------------------------------------------------

fn check_add_gather<F: FieldBuffer>(seed: u64) {
    let s = seed_for::<F>(seed);
    for &live in &GATHER_DST_BYTES {
        if !live.is_multiple_of(F::BYTES) {
            continue;
        }
        let region = noise(live * 5, s ^ live as u64);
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
            let mut got = noise(live, s.wrapping_add(0xa9a) ^ set as u64);
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::add_gather_offsets::<F>(&mut got, offsets, &region);
            oracle_add_gather_offsets::<F>(&mut want, &region, offsets);
            assert_eq!(got, want, "{}: len {live}, set {set}", F::NAME);
        }
        if F::BYTES <= 2 && live >= 4 {
            let offsets = [0, 2, 0];
            let mut got = noise(live, s.wrapping_add(0x123));
            canon::<F>(&mut got);
            let mut want = got.clone();
            ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
            oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
            assert_eq!(got, want, "{}: len {live}, partial overlap", F::NAME);
        }
    }
}

#[test]
fn add_gather_matches_oracle() {
    check_add_gather::<Aes8>(0x7101);
    check_add_gather::<Rs8>(0x7202);
    check_add_gather::<Gf16>(0x7303);
    check_add_gather::<Flat16>(0x7311);
    check_add_gather::<Flat32>(0x7312);
    check_add_gather::<Flat64>(0x7313);
    check_add_gather::<Gf64>(0x7404);
    check_add_gather::<FanPaar8Field>(0x7505);
    check_add_gather::<Mersenne31>(0x7606);

    let region = vec![0xffu8; 128];
    let offsets = [0u32, 0, 64, 64, 0];
    let mut got = vec![0xffu8; 64];
    let mut want = got.clone();
    ops::add_gather_offsets::<Aes8>(&mut got, &offsets, &region);
    oracle_add_gather_offsets::<Aes8>(&mut want, &region, &offsets);
    assert_eq!(got, want);
}

#[test]
fn add_gather_geometry_rejects_before_writing() {
    let region = [0u8; 80];
    rejects_untouched(&[0u8; 40], "add_gather_offsets:", |d| {
        ops::add_gather_offsets::<Aes8>(d, &[0, 48], &region);
    });
    let mut empty: [u8; 0] = [];
    ops::add_gather_offsets::<Aes8>(&mut empty, &[0, 8], &region);
}

fn check_mul_gather_offsets_matches_staged_for<F: FieldBuffer>(seed: u64) {
    const SOURCE_COUNTS: [usize; 4] = [0, 1, 5, 41];
    let s = seed_for::<F>(seed);
    for &live in &GATHER_DST_BYTES {
        if !live.is_multiple_of(F::BYTES) {
            continue;
        }
        let region = noise(live * 6, s ^ live as u64);
        for &count in &SOURCE_COUNTS {
            let coeffs: Vec<Elem<F>> = (0..count)
                .map(|i| match i % 4 {
                    0 => Elem::<F>::ZERO,
                    1 => Elem::<F>::ONE,
                    _ => pattern_elem::<F>((0x11u8).wrapping_mul(i as u8 + 1)),
                })
                .collect();
            let offsets: Vec<u32> = (0..count).map(|i| ((i % 6) * live) as u32).collect();
            let refs: Vec<&[u8]> = offsets
                .iter()
                .map(|&start| &region[start as usize..start as usize + live])
                .collect();

            let mut got = noise(live, s.wrapping_add(0xb1b) ^ count as u64);
            let mut want = got.clone();
            ops::mul_add_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
            ops::mul_add_gather::<F>(&mut want, &coeffs, &refs);
            assert_eq!(got, want, "{}: add {live}B {count} srcs", F::NAME);

            ops::mul_into_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
            ops::mul_into_gather::<F>(&mut want, &coeffs, &refs);
            assert_eq!(got, want, "{}: into {live}B {count} srcs", F::NAME);
        }
    }
}

#[test]
fn mul_gather_offsets_match_staged_gathers() {
    each_field!(
        check_mul_gather_offsets_matches_staged_for_default,
        Aes8,
        Rs8,
        Gf16,
        FanPaar16Field,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        ResidueU32,
    );

    // Noncanonical prime lanes flow identically through offset & staged gathers.
    let region = vec![0xFFu8; 24];
    let offsets = [0u32, 8];
    let mut got = vec![0xFFu8; 8];
    let mut want = got.clone();
    ops::mul_add_gather_offsets::<Mersenne31>(
        &mut got,
        &[Elem::<Mersenne31>::ZERO; 2],
        &offsets,
        &region,
    );
    assert_eq!(got, vec![0xFFu8; 8]);
    let coeffs = [Elem::<Mersenne31>::ONE; 2];
    ops::mul_add_gather_offsets::<Mersenne31>(&mut got, &coeffs, &offsets, &region);
    ops::mul_add_gather::<Mersenne31>(&mut want, &coeffs, &[&region[0..8], &region[8..16]]);
    assert_eq!(got, want);

    let mut into = noise(8, 0x7a1);
    ops::mul_into_gather_offsets::<Mersenne31>(
        &mut into,
        &[Elem::<Mersenne31>::ONE],
        &[0],
        &region,
    );
    assert_eq!(into, region[..8]);

    let reg64 = vec![0xFFu8; 32];
    let mut got64 = vec![0xFFu8; 16];
    let mut want64 = got64.clone();
    let c64 = [Elem::<Goldilocks>::ZERO, Elem::<Goldilocks>::ONE];
    ops::mul_add_gather_offsets::<Goldilocks>(&mut got64, &c64, &[0, 16], &reg64);
    ops::mul_add_gather::<Goldilocks>(&mut want64, &c64, &[&reg64[0..16], &reg64[16..32]]);
    assert_eq!(got64, want64);
}

fn check_mul_gather_offsets_matches_staged_for_default<F: FieldBuffer>() {
    check_mul_gather_offsets_matches_staged_for::<F>(0x7700);
}

#[test]
fn mul_gather_offsets_geometry_rejects_before_writing() {
    let region = [0u8; 64];
    let dst = [0u8; 8];
    rejects_untouched(&dst, "mul_add_gather_offsets:", |d| {
        ops::mul_add_gather_offsets::<Aes8>(d, &[Elem::<Aes8>::ONE; 2], &[0], &region);
    });
    rejects_untouched(&dst, "mul_into_gather_offsets:", |d| {
        ops::mul_into_gather_offsets::<Aes8>(d, &[Elem::<Aes8>::ONE], &[0, 8], &region);
    });
    rejects_untouched(&[0u8; 3], "mul_add_gather_offsets: dst of 3 bytes", |d| {
        ops::mul_add_gather_offsets::<Gf16>(d, &[Elem::<Gf16>::ONE], &[0], &region);
    });
    rejects_untouched(
        &dst,
        "mul_add_gather_offsets: offset 1 (60) + 8 exceeds region",
        |d| {
            ops::mul_add_gather_offsets::<Aes8>(d, &[Elem::<Aes8>::ONE; 2], &[0, 60], &region);
        },
    );
    rejects_untouched(&dst, "mul_into_gather_offsets: offset", |d| {
        ops::mul_into_gather_offsets::<Aes8>(d, &[Elem::<Aes8>::ONE], &[u32::MAX], &region);
    });
    let mut empty: [u8; 0] = [];
    ops::mul_add_gather_offsets::<Aes8>(&mut empty, &[Elem::<Aes8>::ONE; 2], &[0, 8], &region);
    ops::mul_into_gather_offsets::<Aes8>(&mut empty, &[Elem::<Aes8>::ONE; 2], &[0, 8], &region);
    let mut cleared = [0xAAu8; 16];
    ops::mul_into_gather_offsets::<Aes8>(&mut cleared, &[], &[], &region);
    assert!(cleared.iter().all(|&b| b == 0));
}

// ---------------------------------------------------------------------------
// Scalar fallback classes (normal/Cantor bases, custom extensions, Same16)
// ---------------------------------------------------------------------------

fn fallback_single_row_matches_scalar_for<F: FieldBuffer>() {
    let coeffs = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        pattern_elem::<F>(0x53),
        pattern_elem::<F>(0xA7),
    ];
    for &elems in &FALLBACK_ELEMS {
        let len = elems * F::BYTES;
        let src = noise(len, 0x1717 ^ elems as u64);
        let dst = noise(len, 0x2828 ^ elems as u64);
        let b = noise(len, 0x3939 ^ elems as u64);
        for &coeff in &coeffs {
            let prepared = ops::Coeff::<F>::new(coeff);
            let mut want = dst.clone();
            oracle_mul_add::<F>(&mut want, coeff, &src);
            let mut got = dst.clone();
            ops::mul_add::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "{}: mul_add at {elems}", F::NAME);
            let mut got = dst.clone();
            ops::mul_add_with::<F>(&mut got, &prepared, &src);
            assert_eq!(got, want, "{}: mul_add_with at {elems}", F::NAME);

            let mut want = vec![0u8; len];
            oracle_mul_into::<F>(&mut want, coeff, &src);
            let mut got = vec![0xFFu8; len];
            ops::mul_into::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "{}: mul_into at {elems}", F::NAME);
            let mut got = vec![0xFFu8; len];
            ops::mul_into_with::<F>(&mut got, &prepared, &src);
            assert_eq!(got, want, "{}: mul_into_with at {elems}", F::NAME);

            let mut want = dst.clone();
            oracle_mul_assign::<F>(&mut want, coeff);
            let mut got = dst.clone();
            ops::mul_assign::<F>(&mut got, coeff);
            assert_eq!(got, want, "{}: mul_assign at {elems}", F::NAME);
            let mut got = dst.clone();
            ops::mul_assign_with::<F>(&mut got, &prepared);
            assert_eq!(got, want, "{}: mul_assign_with at {elems}", F::NAME);
        }

        let mut want = dst.clone();
        oracle_add_assign::<F>(&mut want, &src);
        let mut got = dst.clone();
        ops::add_assign::<F>(&mut got, &src);
        assert_eq!(got, want);

        let mut want = dst.clone();
        oracle_sub_assign::<F>(&mut want, &src);
        let mut got = dst.clone();
        ops::sub_assign::<F>(&mut got, &src);
        assert_eq!(got, want);

        let mut want = vec![0u8; len];
        oracle_mul_elementwise::<F>(&mut want, &src, &b);
        let mut got = vec![0u8; len];
        ops::mul_elementwise_into::<F>(&mut got, &src, &b);
        assert_eq!(got, want);
        let mut got = src.clone();
        ops::mul_elementwise_assign::<F>(&mut got, &b);
        assert_eq!(got, want);

        for &value in &[Elem::<F>::ZERO, Elem::<F>::ONE, pattern_elem::<F>(0x5C)] {
            let mut want = dst.clone();
            oracle_add_scalar::<F>(&mut want, value);
            let mut got = dst.clone();
            ops::add_assign_scalar::<F>(&mut got, value);
            assert_eq!(got, want);

            let mut want = dst.clone();
            oracle_sub_scalar::<F>(&mut want, value);
            let mut got = dst.clone();
            ops::sub_assign_scalar::<F>(&mut got, value);
            assert_eq!(got, want);
        }

        if len.is_multiple_of(3 * F::BYTES) {
            let row_len = 3 * F::BYTES;
            let mut want = dst.clone();
            oracle_add_assign_rows::<F>(&mut want, row_len, &src);
            let mut got = dst.clone();
            ops::add_assign_rows::<F>(&mut got, row_len, &src);
            assert_eq!(got, want);
        }
        let region = noise(len * 3, 0x4a4a ^ elems as u64);
        let offsets = [0u32, len as u32, 2 * len as u32, len as u32];
        let mut want = dst.clone();
        oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
        let mut got = dst.clone();
        ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
        assert_eq!(got, want);

        let mut elems_out = vec![Elem::<F>::ZERO; elems];
        ops::unpack::<F>(&mut elems_out, &src);
        let mut repacked = vec![0u8; len];
        ops::pack::<F>(&mut repacked, &elems_out);
        assert_eq!(repacked, src);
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
        let vector = ops::CoeffVec::<F>::new(&coeffs);

        let mut want = noise(nrows * row_len, 0x6161);
        for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
            oracle_mul_add::<F>(row, coeff, &src);
        }
        let mut got = noise(nrows * row_len, 0x6161);
        ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
        assert_eq!(got, want);
        let mut got = noise(nrows * row_len, 0x6161);
        ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
        assert_eq!(got, want);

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
        assert_eq!(got, want);
        let mut got = noise(row_len, 0x7272);
        ops::mul_add_gather_with::<F>(&mut got, vector.as_ref(), &refs);
        assert_eq!(got, want);

        let mut want_into = vec![0u8; row_len];
        for (&coeff, &source) in coeffs.iter().zip(&refs) {
            oracle_mul_add::<F>(&mut want_into, coeff, source);
        }
        let mut got = vec![0xFFu8; row_len];
        ops::mul_into_gather::<F>(&mut got, &coeffs, &refs);
        assert_eq!(got, want_into);
        let mut got = vec![0xFFu8; row_len];
        ops::mul_into_gather_with::<F>(&mut got, vector.as_ref(), &refs);
        assert_eq!(got, want_into);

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
            .map(|(cs, s)| (cs.as_slice(), s.as_slice()))
            .collect();
        let mut want = noise(nrows * row_len, 0x8282);
        for &(cs, source) in &term_refs {
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(cs) {
                oracle_mul_add::<F>(row, coeff, source);
            }
        }
        let mut got = noise(nrows * row_len, 0x8282);
        ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &term_refs);
        assert_eq!(got, want);

        let mut want_zero = vec![0u8; nrows * row_len];
        for &(cs, source) in &term_refs {
            for (row, &coeff) in want_zero.chunks_exact_mut(row_len).zip(cs) {
                oracle_mul_add::<F>(row, coeff, source);
            }
        }
        let mut got = vec![0xFFu8; nrows * row_len];
        ops::mul_into_matrix::<F>(&mut got, row_len, nrows, &term_refs);
        assert_eq!(got, want_zero);

        let flat: Vec<Elem<F>> = terms
            .iter()
            .flat_map(|(cs, _)| cs.iter().copied())
            .collect();
        let matrix = ops::CoeffMatrix::<F>::from_source_major(2, nrows, &flat);
        let matrix_refs: Vec<&[u8]> = terms.iter().map(|(_, src)| src.as_slice()).collect();
        let mut got = noise(nrows * row_len, 0x8282);
        ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &matrix_refs);
        assert_eq!(got, want);
        let mut got = vec![0xFFu8; nrows * row_len];
        ops::mul_into_matrix_with::<F>(&mut got, row_len, &matrix, &matrix_refs);
        assert_eq!(got, want_zero);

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
            assert_eq!(got, want);
        }
    }
}

#[test]
fn fallback_classes_bulk_match_scalar() {
    macro_rules! both {
        ($($field:ty),+ $(,)?) => { $(
            fallback_single_row_matches_scalar_for::<$field>();
            fallback_multi_row_matches_scalar_for::<$field>();
        )+ };
    }
    both!(
        Norm8,
        Cant8,
        Custom8Row,
        Custom16Row,
        Custom32Row,
        Custom64Row,
        NormalBase16Row,
    );
}

#[test]
fn structural_route_matches_pinned_and_custom_route_matches_oracle() {
    let words = [0u16, 1, 0x53, 0xa7, 0x00ff, 0x0100, 0xbeef, 0xffff];
    for &a in &words {
        for &b in &words {
            let (x, y) = (Elem::<Same16>::from_raw(a), Elem::<Same16>::from_raw(b));
            let pinned = Elem::<Gf16>::from_raw(a).mul(Elem::<Gf16>::from_raw(b));
            assert_eq!((x * y).to_raw(), pinned.to_raw());
            assert_eq!(
                FieldElem::square(x).to_raw(),
                Elem::<Gf16>::from_raw(a).square().to_raw()
            );
        }
    }

    for &len in &LENGTHS {
        let src = noise(len, 0x53a7);
        for byte in [0u8, 1, 0x53, 0xa7] {
            let coeff = pattern_elem::<Same16>(byte);
            let mut got = noise(len, 0xb2);
            let mut pinned = got.clone();
            ops::mul_add::<Same16>(&mut got, coeff, &src);
            ops::mul_add::<Gf16>(&mut pinned, pattern_elem::<Gf16>(byte), &src);
            assert_eq!(got, pinned);

            let coeff = pattern_elem::<Custom16Row>(byte);
            let mut got = noise(len, 0xb2);
            let mut want = got.clone();
            ops::mul_add::<Custom16Row>(&mut got, coeff, &src);
            oracle_mul_add::<Custom16Row>(&mut want, coeff, &src);
            assert_eq!(got, want);
        }
    }
}

// ---------------------------------------------------------------------------
// dot_product, inv_into/assign, div_elementwise_into/assign, inv_assign_scratch
// ---------------------------------------------------------------------------

fn check_bulk_dot_product<F: FieldBuffer>() {
    let seed = seed_for::<F>(0xD07);
    for &n in &BULK_DOT_ELEMS {
        let len = n * F::BYTES;
        let a = noise(len, seed);
        let b = noise(len, seed + 0x100);
        let got = ops::dot_product::<F>(&a, &b);
        let want = oracle_dot_product::<F>(&a, &b);
        assert_eq!(got, want, "{}: dot at {n}", F::NAME);
        assert_eq!(ops::dot_product::<F>(&b, &a), want);
        assert_eq!(
            ops::dot_product::<F>(&a, &a),
            oracle_dot_product::<F>(&a, &a)
        );
    }
}

#[test]
fn bulk_dot_product_matches_scalar_fold_on_every_family() {
    each_field!(
        check_bulk_dot_product,
        Aes8,
        Rs8,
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
        ResidueU32,
        Residue127,
        ResidueU64,
        Flat4,
        Flat12,
        Flat13,
        Flat24,
        Flat64,
    );
}

#[test]
fn bulk_dot_product_empty_alias_and_dispositions() {
    assert_eq!(ops::dot_product::<Aes8>(&[], &[]), Elem::<Aes8>::ZERO);
    assert_eq!(
        ops::dot_product::<Mersenne31>(&[], &[]),
        Elem::<Mersenne31>::ZERO
    );
    assert_eq!(
        ops::dot_product::<Goldilocks>(&[], &[]),
        Elem::<Goldilocks>::ZERO
    );
    assert_eq!(
        ops::dot_product::<Aes8>(&[0x53], &[0xca]),
        Elem::<Aes8>::from_raw(0x01)
    );
    assert_eq!(
        ops::dot_product::<Aes8>(&[0u8; 4], &noise(4, 0xd10)),
        Elem::<Aes8>::ZERO
    );

    let alias = [0xFFu8; 4];
    let unit = [1u8, 0, 0, 0];
    let got = ops::dot_product::<Mersenne31>(&alias, &unit);
    assert_eq!(got, oracle_dot_product::<Mersenne31>(&alias, &unit));
    assert_eq!(got, Elem::<Mersenne31>::from_raw(1));

    let g_alias = u64::MAX.to_le_bytes();
    let g_unit = 1u64.to_le_bytes();
    assert_eq!(
        ops::dot_product::<Goldilocks>(&g_alias, &g_unit),
        oracle_dot_product::<Goldilocks>(&g_alias, &g_unit)
    );
}

#[test]
#[should_panic(expected = "dot_product:")]
fn bulk_dot_product_rejects_length_mismatch() {
    let _ = ops::dot_product::<Aes8>(&[0u8; 4], &[0u8; 3]);
}

#[test]
#[should_panic(expected = "dot_product:")]
fn bulk_dot_product_rejects_partial_trailing_element() {
    let _ = ops::dot_product::<Gf16>(&[0u8; 3], &[0u8; 3]);
}

fn check_inv_div_rows<F: FieldBuffer>() {
    let seed = seed_for::<F>(0xE01);
    for &n in &INV_DIV_ELEMS {
        let len = n * F::BYTES;
        let src = noise(len, seed);
        let num = noise(len, seed + 0x100);
        let mut sparse_src = src.clone();
        for (i, lane) in sparse_src.chunks_exact_mut(F::BYTES).enumerate() {
            if i % 11 == 7 {
                lane.fill(0);
            }
        }
        let mut sparse_den = num;
        for (i, lane) in sparse_den.chunks_exact_mut(F::BYTES).enumerate() {
            if i % 7 == 3 {
                lane.fill(0);
            }
        }

        let mut got = vec![0u8; len];
        let mut want = vec![0u8; len];
        ops::inv_into::<F>(&mut got, &sparse_src);
        oracle_inv_into::<F>(&mut want, &sparse_src);
        assert_eq!(got, want, "{}: inv_into at {n}", F::NAME);

        let mut got = sparse_src.clone();
        ops::inv_assign::<F>(&mut got);
        assert_eq!(got, want, "{}: inv_assign at {n}", F::NAME);

        let mut got = vec![0u8; len];
        let mut want = vec![0u8; len];
        ops::div_elementwise_into::<F>(&mut got, &src, &sparse_den);
        oracle_div_elementwise::<F>(&mut want, &src, &sparse_den);
        assert_eq!(got, want, "{}: div_into at {n}", F::NAME);

        let mut got = src.clone();
        ops::div_elementwise_assign::<F>(&mut got, &sparse_den);
        assert_eq!(got, want, "{}: div_assign at {n}", F::NAME);

        let mut once = vec![0u8; len];
        let mut twice = vec![0u8; len];
        ops::inv_into::<F>(&mut once, &sparse_src);
        ops::inv_into::<F>(&mut twice, &once);
        let mut oracle_once = vec![0u8; len];
        let mut oracle_twice = vec![0u8; len];
        oracle_inv_into::<F>(&mut oracle_once, &sparse_src);
        oracle_inv_into::<F>(&mut oracle_twice, &oracle_once);
        assert_eq!(twice, oracle_twice, "{}: involution at {n}", F::NAME);
    }
}

#[test]
fn inv_div_rows_match_scalar_oracle_on_every_family() {
    each_field!(
        check_inv_div_rows,
        Aes8,
        Rs8,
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
        ResidueU32,
        Residue127,
        ResidueU64,
        GoldilocksSquared,
        Flat4,
        Flat12,
        Flat13,
        Flat24,
        Flat32,
        Flat64,
    );

    for len in [0usize, 1, 64, 65, 128] {
        let zeros = vec![0u8; len];
        let ones = vec![1u8; len];
        let mut got = vec![0xA5u8; len];
        ops::inv_into::<Aes8>(&mut got, &zeros);
        assert_eq!(got, zeros);
        let mut got = vec![0xA5u8; len];
        ops::div_elementwise_into::<Aes8>(&mut got, &ones, &zeros);
        assert_eq!(got, zeros);
    }
    let zeros31 = vec![0u8; 64];
    let mut got = vec![0xA5u8; 64];
    ops::inv_into::<Mersenne31>(&mut got, &zeros31);
    assert_eq!(got, zeros31);
    let mut got = vec![0xA5u8; 64];
    ops::div_elementwise_into::<Mersenne31>(&mut got, &zeros31, &zeros31);
    assert_eq!(got, zeros31);

    let alias = [0xFFu8; 4];
    let mut got = [0u8; 4];
    let mut want = [0u8; 4];
    ops::inv_into::<Mersenne31>(&mut got, &alias);
    oracle_inv_into::<Mersenne31>(&mut want, &alias);
    assert_eq!(got, want);
    assert_eq!(got, [1, 0, 0, 0]);
    ops::div_elementwise_into::<Mersenne31>(&mut got, &alias, &alias);
    oracle_div_elementwise::<Mersenne31>(&mut want, &alias, &alias);
    assert_eq!(got, want);
    assert_eq!(got, [1, 0, 0, 0]);
}

#[test]
fn inv_div_and_canonicalize_geometry_reject_before_writing() {
    rejects_untouched(&[0u8; 4], "inv_into:", |d| {
        ops::inv_into::<Aes8>(d, &[0u8; 3])
    });
    rejects_untouched(&[0u8; 3], "inv_assign:", ops::inv_assign::<Gf16>);
    rejects_untouched(&[0u8; 4], "div_elementwise_into:", |d| {
        ops::div_elementwise_into::<Aes8>(d, &[0u8; 4], &[0u8; 3]);
    });
    rejects_untouched(&[0u8; 4], "div_elementwise_assign:", |d| {
        ops::div_elementwise_assign::<Aes8>(d, &[0u8; 5]);
    });
    rejects_untouched(&[0xA5u8; 6], "canonicalize_into", |d| {
        ops::canonicalize_into::<MersenneResidue>(d, &[0x12; 6]);
    });
    rejects_untouched(&[0xA5u8; 8], "canonicalize_into", |d| {
        ops::canonicalize_into::<MersenneResidue>(d, &[0x12; 4]);
    });
}

fn batch_values<F: Field>(count: usize, seed: u64) -> Vec<Elem<F>> {
    (0..count)
        .map(|index| {
            if index % 5 == 4 {
                Elem::<F>::ZERO
            } else {
                let span = nat_u128(F::ORDER) - 1;
                let lane = ((index as u128).wrapping_mul(seed as u128).wrapping_add(7) % span) + 1;
                from_idx_u128::<F>(lane).expect("index below the order")
            }
        })
        .collect()
}

fn check_inv_assign_scratch<F: Field>(tag: &str, src: &[Elem<F>]) {
    let dirty = from_idx_u128::<F>(nat_u128(F::ORDER) - 1).expect("order above one");
    assert!(!dirty.is_zero(), "{tag}: dirty fill is nonzero");
    let mut got = src.to_vec();
    let mut scratch = vec![dirty; src.len() + 3];
    ops::inv_assign_scratch(&mut got, &mut scratch);
    for (index, (want, got)) in src.iter().zip(&got).enumerate() {
        assert_eq!(*got, want.inv(), "{tag}: assign entry {index}");
    }
    assert!(scratch[src.len()..].iter().all(|slot| *slot == dirty));
}

fn check_inv_assign_scratch_geometry<F: Field>(tag: &str) {
    check_inv_assign_scratch::<F>(tag, &[]);
    check_inv_assign_scratch::<F>(tag, &[Elem::<F>::ZERO]);
    check_inv_assign_scratch::<F>(tag, &batch_values::<F>(1, 0x51));
    check_inv_assign_scratch::<F>(tag, &[Elem::<F>::ZERO; 7]);
    for &count in &[2usize, 3, 8, 17, 33] {
        check_inv_assign_scratch::<F>(
            &format!("{tag} {count}"),
            &batch_values::<F>(count, 0x52 + count as u64),
        );
    }
}

#[test]
fn inv_assign_scratch_matches_scalar_oracle_across_families() {
    check_inv_assign_scratch_geometry::<Aes8>("aes8");
    check_inv_assign_scratch_geometry::<Rijndael16>("rijndael16");
    check_inv_assign_scratch_geometry::<Rijndael64>("rijndael64");
    check_inv_assign_scratch_geometry::<FanPaar2>("fanpaar2");
    check_inv_assign_scratch_geometry::<FanPaar4>("fanpaar4");
    check_inv_assign_scratch_geometry::<Mersenne31>("m31");
    check_inv_assign_scratch_geometry::<Goldilocks>("goldilocks");
    check_inv_assign_scratch_geometry::<QuadMersenne31>("qm31");
}

#[test]
fn inv_assign_scratch_rejects_a_short_scratch_without_mutation() {
    let original = [Elem::<Aes8>::from_raw(0x53), Elem::<Aes8>::from_raw(0xCA)];
    let sentinel_scratch = [Elem::<Aes8>::ONE];
    let mut values = original;
    let mut scratch = sentinel_scratch;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ops::inv_assign_scratch(&mut values, &mut scratch);
    }));
    let err = outcome.expect_err("short scratch must panic");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        msg.contains("inv_assign_scratch: scratch"),
        "unexpected panic: {msg}"
    );
    assert_eq!(values, original);
    assert_eq!(scratch, sentinel_scratch);
}

// ---------------------------------------------------------------------------
// Zero/unit coefficients over noncanonical bytes, padded lanes, canonicalize_into
// ---------------------------------------------------------------------------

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

        let mut got = untouched[..row_len].to_vec();
        ops::mul_add::<F>(&mut got, zero, &src);
        assert_eq!(got, untouched[..row_len]);
        ops::mul_add_with::<F>(&mut got, &ops::Coeff::new(zero), &src);
        assert_eq!(got, untouched[..row_len]);
        ops::mul_add_gather::<F>(&mut got, &zeros[..2], &srcs);
        assert_eq!(got, untouched[..row_len]);

        let mut got = untouched.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, &zeros, &src);
        assert_eq!(got, untouched);
        ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
        assert_eq!(got, untouched);
        let starts = [2 * row_len, 0, row_len];
        ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &terms);
        assert_eq!(got, untouched);

        let vector = ops::CoeffVec::<F>::new(&zeros);
        ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
        assert_eq!(got, untouched);
        let pair = ops::CoeffVec::<F>::new(&zeros[..2]);
        ops::mul_add_gather_with::<F>(&mut got[..row_len], pair.as_ref(), &srcs);
        assert_eq!(got, untouched);
        let matrix = ops::CoeffMatrix::<F>::from_source_major(2, nrows, &[zero; 6]);
        ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &srcs);
        assert_eq!(got, untouched);
        ops::mul_add_matrix_at_with::<F>(&mut got, row_len, &starts, &matrix, &srcs);
        assert_eq!(got, untouched);
    }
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

        let mut got = rows.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
        assert_eq!(got, want);
        let mut got = rows.clone();
        ops::mul_add_matrix::<F>(&mut got, row_len, 4, &[(&coeffs, &src)]);
        assert_eq!(got, want);

        let mut got = rows.clone();
        let vector = ops::CoeffVec::<F>::new(&coeffs);
        ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
        assert_eq!(got, want);
        let mut got = rows;
        let matrix = ops::CoeffMatrix::<F>::from_source_major(1, 4, &coeffs);
        ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &[&src]);
        assert_eq!(got, want);

        let starts = [4 * row_len, 0, 2 * row_len, 5 * row_len];
        let mut frame = noise(6 * row_len, 0x5d00 ^ lanes as u64);
        frame[row_len..2 * row_len].fill(0xff);
        frame[3 * row_len..].fill(0xff);
        let mut want = frame.clone();
        oracle_mul_add::<F>(&mut want[..row_len], one, &src);
        oracle_mul_add::<F>(&mut want[2 * row_len..3 * row_len], general, &src);
        let mut got = frame.clone();
        ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &[(&coeffs, &src)]);
        assert_eq!(got, want);
        let mut got = frame;
        ops::mul_add_matrix_at_with::<F>(&mut got, row_len, &starts, &matrix, &[&src]);
        assert_eq!(got, want);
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
        ResidueU8,
        Residue3,
        Aes8,
    );

    check_zero_rows_preserve_destination::<Mersenne31>(Elem::<Mersenne31>::from_raw(0x1234_5678));
    check_zero_rows_preserve_destination::<Goldilocks>(Elem::<Goldilocks>::from_raw(
        0x1234_5678_9abc_def0,
    ));
    let two = Elem::<QuadMersenne31>::ONE + Elem::<QuadMersenne31>::ONE;
    check_zero_rows_preserve_destination::<QuadMersenne31>(two);
    check_zero_rows_preserve_destination::<MersenneResidue>(Elem::<MersenneResidue>::from_raw(3));
    check_zero_rows_preserve_destination::<GoldilocksResidue>(Elem::<GoldilocksResidue>::from_raw(
        3,
    ));
    check_zero_rows_preserve_destination::<ResidueU8>(Elem::<ResidueU8>::from_raw(3));
}

#[test]
fn zero_coefficient_matrices_still_validate_geometry() {
    type F = Mersenne31;
    let zero = [Elem::<F>::ZERO; 3];
    let src = [0xffu8; 8];
    let short = [0xffu8; 4];
    let dst = vec![0xffu8; 24];
    let good = (zero.as_slice(), src.as_slice());

    rejects_untouched(&dst[..23], "mul_add_matrix: rows is 23 bytes", |d| {
        ops::mul_add_matrix::<F>(d, 8, 3, &[good]);
    });
    rejects_untouched(&dst, "mul_add_matrix: term supplies 2 coefficients", |d| {
        ops::mul_add_matrix::<F>(d, 8, 3, &[good, (&zero[..2], &src)]);
    });
    rejects_untouched(&dst, "mul_add_matrix: source is 4 bytes", |d| {
        ops::mul_add_matrix::<F>(d, 8, 3, &[good, (&zero, &short)]);
    });
    rejects_untouched(&dst, "mul_add_matrix_at: row", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8, 20], &[good]);
    });
    rejects_untouched(&dst, "is not a whole number", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8, 14], &[good]);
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
    rejects_untouched(&dst, "mul_add_matrix_at: source is 4 bytes", |d| {
        ops::mul_add_matrix_at::<F>(d, 8, &[0, 8, 16], &[good, (&zero, &short)]);
    });
}

fn check_unit_overwrite_scatter_copies_source<F: FieldBuffer>() {
    let coeffs = [Elem::<F>::ZERO, Elem::<F>::ONE];
    for lanes in ALIAS_LANES {
        let row_len = lanes * F::BYTES;
        let src = vec![0xffu8; row_len];
        let mut rows = vec![0xa5u8; 3 * row_len];
        ops::mul_into_scatter::<F>(&mut rows, row_len, &coeffs, &src);
        assert!(rows[..row_len].iter().all(|&b| b == 0));
        assert_eq!(&rows[row_len..2 * row_len], &src[..]);
        assert!(rows[2 * row_len..].iter().all(|&b| b == 0xa5));
    }
}

#[test]
fn unit_overwrite_scatter_preserves_noncanonical_source_bytes() {
    each_field!(
        check_unit_overwrite_scatter_copies_source,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        ResidueU8,
        Residue3,
        MersenneResidue,
        GoldilocksResidue,
    );
}

fn check_padded_flat_lanes<F: FieldBuffer>(seed: u64) {
    let s = seed_for::<F>(seed);
    assert!(F::DEGREE < (F::BYTES as u32) * 8);
    let lanes = 9usize;
    let len = lanes * F::BYTES;
    let values: Vec<Elem<F>> = (0..lanes)
        .map(|i| {
            from_idx_u128::<F>((i as u128 * 7 + 3) % (1u128 << F::DEGREE))
                .expect("index below order")
        })
        .collect();
    let mut canonical = vec![0u8; len];
    ops::pack::<F>(&mut canonical, &values);

    let pad_bits = (F::BYTES as u32) * 8 - F::DEGREE;
    let pad_mask: u8 = if pad_bits >= 8 {
        0xFF
    } else {
        0xFFu8 << (8 - pad_bits)
    };
    let mut dirty = canonical.clone();
    for lane in dirty.chunks_exact_mut(F::BYTES) {
        lane[F::BYTES - 1] |= pad_mask;
    }
    assert!(ops::is_equal::<F>(&dirty, &canonical));
    assert!(!ops::is_zero::<F>(&dirty));
    let mut fixed = dirty;
    ops::canonicalize_assign::<F>(&mut fixed);
    assert_eq!(fixed, canonical);

    let mut padding = vec![0u8; len];
    for lane in padding.chunks_exact_mut(F::BYTES) {
        lane[F::BYTES - 1] = pad_mask;
    }
    assert!(ops::is_zero::<F>(&padding));
    let mut padding_fixed = padding.clone();
    ops::canonicalize_assign::<F>(&mut padding_fixed);
    assert!(ops::is_zero::<F>(&padding_fixed));
    let mut padding_into = vec![0xA5u8; len];
    ops::canonicalize_into::<F>(&mut padding_into, &padding);
    assert!(padding_into.iter().all(|&b| b == 0));

    let dst = noise(len, s);
    let src = noise(len, s + 1);
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ZERO, &src);
    assert_eq!(got, dst);
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ONE, &src);
    let mut want = dst.clone();
    oracle_mul_add::<F>(&mut want, Elem::<F>::ONE, &src);
    assert!(ops::is_equal::<F>(&got, &want));

    let coeff = values[1];
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, coeff, &src);
    let mut want = dst;
    oracle_mul_add::<F>(&mut want, coeff, &src);
    assert_eq!(got, want);

    let mut got = vec![0xA5u8; len];
    ops::mul_into::<F>(&mut got, Elem::<F>::ZERO, &src);
    assert!(got.iter().all(|&b| b == 0));
    ops::mul_into::<F>(&mut got, Elem::<F>::ONE, &src);
    assert_eq!(got, src);
    ops::mul_into::<F>(&mut got, coeff, &src);
    let mut want = vec![0u8; len];
    oracle_mul_into::<F>(&mut want, coeff, &src);
    assert_eq!(got, want);

    // Value-level multi-row & prepared checks over canonical padded rows.
    let mut src_canonical = noise(len, s + 2);
    ops::canonicalize_assign::<F>(&mut src_canonical);
    let mut rows = [canonical.as_slice(); 3].concat();
    let mut rows_want = rows.clone();
    ops::mul_add_scatter::<F>(&mut rows, len, &values[..3], &src_canonical);
    for (row, &c) in rows_want.chunks_exact_mut(len).zip(&values[..3]) {
        oracle_mul_add::<F>(row, c, &src_canonical);
    }
    assert_eq!(rows, rows_want);

    let mut got = canonical.clone();
    let mut want = canonical.clone();
    let prepared = ops::Coeff::<F>::new(values[1]);
    ops::mul_add_with::<F>(&mut got, &prepared, &src_canonical);
    oracle_mul_add::<F>(&mut want, values[1], &src_canonical);
    assert_eq!(got, want);

    let mut got = vec![0u8; len];
    ops::canonicalize_into::<F>(&mut got, &canonical);
    assert_eq!(got, canonical);
}

#[test]
fn flat_padded_lanes_mask_padding_bits() {
    check_padded_flat_lanes::<Flat2>(0x8101);
    check_padded_flat_lanes::<Flat4>(0x8102);
    check_padded_flat_lanes::<Flat12>(0x8103);
    check_padded_flat_lanes::<Flat13>(0x8104);
    check_padded_flat_lanes::<Flat24>(0x8105);
    for (label, exec) in [
        ("Norm2", check_padded_flat_lanes::<Norm2> as fn(u64)),
        ("Norm4", check_padded_flat_lanes::<Norm4>),
        ("Cant2", check_padded_flat_lanes::<Cant2>),
        ("Cant4", check_padded_flat_lanes::<Cant4>),
    ] {
        let _ = label;
        exec(0x8106);
    }
}

fn check_canonicalize_into<F: FieldBuffer>() {
    let seed = seed_for::<F>(0x9100);
    for (case, lanes) in [0usize, 1, 7, 8, 9, 31, 33, 67].into_iter().enumerate() {
        let len = lanes * F::BYTES;
        let mut src = noise(len, seed ^ case as u64);
        if lanes > 0 {
            let value = from_idx_u128::<F>(1).expect("index below the order");
            F::encode(&mut src[..F::BYTES], value);
        }
        let original = src.clone();
        let mut want = src.clone();
        ops::canonicalize_assign::<F>(&mut want);
        let mut got = vec![0xA5u8; len];
        ops::canonicalize_into::<F>(&mut got, &src);
        assert_eq!(got, want, "{}: lanes={lanes}", F::NAME);
        for (got_lane, src_lane) in got.chunks_exact(F::BYTES).zip(src.chunks_exact(F::BYTES)) {
            let mut lane = vec![0u8; F::BYTES];
            F::encode(&mut lane, F::decode(src_lane));
            assert_eq!(got_lane, lane);
        }
        assert_eq!(src, original);
    }
}

#[test]
fn canonicalize_into_matches_copy_then_canonicalize_across_families() {
    each_field!(
        check_canonicalize_into,
        Flat12,
        Flat13,
        Flat24,
        Gf16,
        FanPaar8Field,
        Norm8,
        Cant8,
        Residue7,
        MersenneResidue,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        GoldilocksSquared,
        Custom16Row,
    );
}

#[test]
fn canonicalize_into_reduces_goldilocks_aliases() {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const ALIASES: [u64; 3] = [P, P + 1, u64::MAX];

    fn check<F: FieldBuffer>(words: usize) {
        assert_eq!(F::BYTES, 8 * words);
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
                assert_eq!(got_lane, want);
                if injected.contains(&index) {
                    assert_ne!(got_lane, src_lane);
                }
            }
            assert_eq!(src, original);
        }
    }
    check::<Goldilocks>(1);
    check::<GoldilocksSquared>(2);
}

// ---------------------------------------------------------------------------
// Additive & multiplicative butterflies (5.0 paired lo/hi API)
// ---------------------------------------------------------------------------

fn oracle_butterfly_forward<F: FieldBuffer>(low: &mut [u8], high: &mut [u8], coeff: Elem<F>) {
    for (l, h) in low
        .chunks_exact_mut(F::BYTES)
        .zip(high.chunks_exact_mut(F::BYTES))
    {
        let (u, v) = (F::decode(l), F::decode(h));
        let crossed = u + (v * coeff);
        F::encode(l, crossed);
        F::encode(h, v + crossed);
    }
}

fn oracle_butterfly_inverse<F: FieldBuffer>(low: &mut [u8], high: &mut [u8], coeff: Elem<F>) {
    for (l, h) in low
        .chunks_exact_mut(F::BYTES)
        .zip(high.chunks_exact_mut(F::BYTES))
    {
        let (u, v) = (F::decode(l), F::decode(h));
        let crossed = v + u;
        F::encode(h, crossed);
        F::encode(l, u + (crossed * coeff));
    }
}

fn canonical_butterfly_lanes<F: FieldBuffer>(lanes: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; lanes * F::BYTES];
    let mut state = u128::from(seed);
    for lane in out.chunks_exact_mut(F::BYTES) {
        let value = from_idx_u128::<F>(state % nat_u128(F::ORDER)).expect("index below the order");
        F::encode(lane, value);
        state = state.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(1);
    }
    out
}

fn butterfly_differential_for<F: BinaryField + FieldBuffer>() {
    let coeffs = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        from_idx_u128::<F>(nat_u128(F::ORDER) / 2).expect("half the order is a valid index"),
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
            assert_eq!(forward, want, "{}: forward len {len}", F::NAME);

            let mut forward_prepared = (low.clone(), high.clone());
            ops::butterfly_additive_forward_assign_with::<F>(
                &mut forward_prepared.0,
                &mut forward_prepared.1,
                &prepared,
            );
            assert_eq!(forward_prepared, forward);

            ops::butterfly_additive_inverse_assign::<F>(&mut forward.0, &mut forward.1, coeff);
            assert_eq!(forward, (low.clone(), high.clone()));

            let mut inverse = (low.clone(), high.clone());
            ops::butterfly_additive_inverse_assign::<F>(&mut inverse.0, &mut inverse.1, coeff);
            let mut want = (low.clone(), high.clone());
            oracle_butterfly_inverse::<F>(&mut want.0, &mut want.1, coeff);
            assert_eq!(inverse, want, "{}: inverse len {len}", F::NAME);

            let mut inverse_prepared = (low.clone(), high.clone());
            ops::butterfly_additive_inverse_assign_with::<F>(
                &mut inverse_prepared.0,
                &mut inverse_prepared.1,
                &prepared,
            );
            assert_eq!(inverse_prepared, inverse);

            ops::butterfly_additive_forward_assign::<F>(&mut inverse.0, &mut inverse.1, coeff);
            assert_eq!(inverse, (low.clone(), high.clone()));
        }
    }
}

#[test]
fn butterfly_matches_the_oracle_on_every_binary_family() {
    each_field!(
        butterfly_differential_for,
        Aes8,
        Rs8,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        Flat2,
        Flat16,
        Norm2,
        Cant4,
        Custom8Row,
        Custom32Row,
    );
}

#[test]
fn butterfly_geometry_and_padding_contracts() {
    // Padded flat field masks padding bits across all 4 additive entries.
    for with_prepared in [false, true] {
        let mut low = [0x81u8];
        let mut high = [0x02u8];
        let prepared = ops::Coeff::<Flat2>::new(Elem::<Flat2>::ZERO);
        if with_prepared {
            ops::butterfly_additive_forward_assign_with::<Flat2>(&mut low, &mut high, &prepared);
        } else {
            ops::butterfly_additive_forward_assign::<Flat2>(
                &mut low,
                &mut high,
                Elem::<Flat2>::ZERO,
            );
        }
        assert_eq!((low, high), ([0x01], [0x03]));

        let mut low = [0x81u8];
        let mut high = [0x02u8];
        if with_prepared {
            ops::butterfly_additive_inverse_assign_with::<Flat2>(&mut low, &mut high, &prepared);
        } else {
            ops::butterfly_additive_inverse_assign::<Flat2>(
                &mut low,
                &mut high,
                Elem::<Flat2>::ZERO,
            );
        }
        assert_eq!((low, high), ([0x01], [0x03]));
    }

    rejects_untouched(&[0u8; 8], "butterfly_additive_forward_assign: lo", |d| {
        ops::butterfly_additive_forward_assign::<Aes8>(d, &mut [0u8; 9], Elem::<Aes8>::ZERO);
    });
    rejects_untouched(&[0u8; 1], "butterfly_additive_inverse_assign: lo", |d| {
        ops::butterfly_additive_inverse_assign::<Gf16>(d, &mut [0u8; 1], Elem::<Gf16>::ZERO);
    });
    let prepared = ops::Coeff::<Gf16>::new(Elem::<Gf16>::ZERO);
    rejects_untouched(
        &[0u8; 4],
        "butterfly_additive_forward_assign_with: lo",
        |d| {
            ops::butterfly_additive_forward_assign_with::<Gf16>(d, &mut [0u8; 8], &prepared);
        },
    );
    rejects_untouched(
        &[0u8; 1],
        "butterfly_additive_inverse_assign_with: lo",
        |d| {
            ops::butterfly_additive_inverse_assign_with::<Gf16>(d, &mut [0u8; 1], &prepared);
        },
    );
}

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
        rows.extend_from_slice(&words[k % words.len()].to_le_bytes()[..F::BYTES]);
    }
    rows
}

fn run_dit_stage<F: FieldBuffer>(rows: &mut [u8], row_len: usize, twiddles: &[Elem<F>]) {
    let half_bytes = twiddles.len() * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lo, hi) = block.split_at_mut(half_bytes);
        ops::butterfly_dit_assign_rows::<F>(lo, hi, row_len, twiddles);
    }
}

fn run_dit_stage_with<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    twiddles: ops::CoeffVecRef<'_, F>,
) {
    let half_bytes = twiddles.len() * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lo, hi) = block.split_at_mut(half_bytes);
        ops::butterfly_dit_assign_rows_with::<F>(lo, hi, row_len, twiddles);
    }
}

fn butterfly_expectation<F: FieldBuffer>(
    rows: &[u8],
    row_len: usize,
    twiddles: &[Elem<F>],
) -> Vec<u8> {
    let half_bytes = twiddles.len() * row_len;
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
                let w = v * t;
                F::encode(l, u + w);
                F::encode(h, u - w);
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
                2 => nat_u128(F::ORDER) / 3,
                3 => nat_u128(F::ORDER) - 1,
                4 => nat_u128(F::ORDER) / 2,
                _ => (7 * (j as u128 + 1)) % nat_u128(F::ORDER),
            };
            from_idx_u128::<F>(index % nat_u128(F::ORDER))
                .unwrap_or_else(|_| from_idx_u128::<F>(1).expect("one is in range"))
        })
        .collect()
}

#[test]
fn butterfly_dit_stage_matches_scalar_oracle() {
    const BLOCKS: usize = 2;
    fn run<F: FieldBuffer>(raw_words: Option<Vec<u64>>) {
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
                let mut got = rows;
                run_dit_stage::<F>(&mut got, row_len, &twiddles);
                assert_eq!(got, want, "{}: stage rl={row_len} half={half}", F::NAME);
            }
        }
    }

    run::<Aes8>(Some(vec![u64::MAX]));
    run::<Gf16>(Some(vec![u64::MAX]));
    run::<Mersenne31>(Some(prime_lane_words(0x7FFF_FFFF)));
    run::<Goldilocks>(Some(prime_lane_words(0xFFFF_FFFF_0000_0001)));
    run::<ResidueFff00001>(Some(prime_lane_words(0xFFF0_0001)));
    run::<ResidueU32>(Some(prime_lane_words(1_000_000_007)));
    run::<Residue65537>(Some(prime_lane_words(65_537)));
    run::<Residue251>(Some(prime_lane_words(251)));
    run::<QuadMersenne31>(Some(prime_lane_words(0x7FFF_FFFF)));

    // Zero and unit twiddles canonicalize raw lanes.
    let raw = packed_raw_lanes::<ResidueU32>(8, &prime_lane_words(1_000_000_007));
    for raw_twiddle in [0u32, 1] {
        let twiddles = [Elem::<ResidueU32>::from_raw(raw_twiddle)];
        let mut got = raw.clone();
        run_dit_stage::<ResidueU32>(&mut got, 4, &twiddles);
        for lane in got.chunks_exact(4) {
            let stored = u32::from_le_bytes(lane.try_into().unwrap());
            assert!(stored < 1_000_000_007);
        }
        assert_eq!(got, butterfly_expectation::<ResidueU32>(&raw, 4, &twiddles));
    }
}

#[test]
fn butterfly_dit_stage_with_empty_and_edges() {
    let mut lo: Vec<u8> = Vec::new();
    let mut hi: Vec<u8> = Vec::new();
    ops::butterfly_dit_assign_rows::<Aes8>(&mut lo, &mut hi, 8, &[]);
    assert!(lo.is_empty() && hi.is_empty());
    let mut lo: Vec<u8> = Vec::new();
    let mut hi: Vec<u8> = Vec::new();
    ops::butterfly_dit_assign_rows::<ResidueU32>(&mut lo, &mut hi, 4, &[]);
    ops::butterfly_dit_assign_rows::<QuadMersenne31>(&mut lo, &mut hi, 8, &[]);

    fn run<F: FieldBuffer>(row_len: usize, half: usize) {
        let elems = 2 * 2 * half * (row_len / F::BYTES);
        let rows = noise(elems * F::BYTES, 0x77);
        let twiddles = butterfly_twiddles::<F>(half);
        let mut want = rows.clone();
        run_dit_stage::<F>(&mut want, row_len, &twiddles);

        let vector = ops::CoeffVec::<F>::new(&twiddles);
        let mut got = rows.clone();
        run_dit_stage_with::<F>(&mut got, row_len, vector.as_ref());
        assert_eq!(got, want);

        let mut longer: Vec<Elem<F>> = butterfly_twiddles::<F>(3 * half);
        longer[half..2 * half].copy_from_slice(&twiddles);
        longer[..half].reverse();
        longer[2 * half..].reverse();
        let table = ops::CoeffVec::<F>::new(&longer);
        let window = table
            .as_ref()
            .slice(half..2 * half)
            .expect("window in bounds");
        let window_coeffs: Vec<Elem<F>> = window.into_coeffs().map(|c| c.value()).collect();
        assert_eq!(window_coeffs, twiddles);
        let mut sliced = rows;
        run_dit_stage_with::<F>(&mut sliced, row_len, window);
        assert_eq!(sliced, want);
        assert!(table.as_ref().slice(half..longer.len() + 1).is_none());
    }
    run::<Aes8>(64, 2);
    run::<ResidueU32>(64, 4);
    run::<Goldilocks>(64, 2);
    run::<QuadMersenne31>(64, 2);
    run::<Gf16>(64, 2);

    // 4-byte SIMD stage floor routing edges on GF(0xFFF00001).
    for &row_len in &[32usize, 36, 60, 64] {
        for &half in &[1usize, 32, 33] {
            let twiddles = butterfly_twiddles::<ResidueFff00001>(half);
            let lanes = 2 * 2 * half * (row_len / 4);
            let rows = noise(lanes * 4, 0x9C);
            let want = butterfly_expectation::<ResidueFff00001>(&rows, row_len, &twiddles);
            let mut got = rows.clone();
            run_dit_stage::<ResidueFff00001>(&mut got, row_len, &twiddles);
            assert_eq!(got, want);
            let vector = ops::CoeffVec::<ResidueFff00001>::new(&twiddles);
            let mut got = rows;
            run_dit_stage_with::<ResidueFff00001>(&mut got, row_len, vector.as_ref());
            assert_eq!(got, want);
        }
    }
}

#[test]
fn butterfly_dit_stage_rejects_geometry_without_writing() {
    type F = ResidueU32;
    let lo_before = vec![0x5Au8; 16];
    let hi_before = vec![0xA5u8; 16];
    let twiddles = butterfly_twiddles::<F>(3);
    let cases: [(usize, usize, &str); 4] = [
        (0, 2, "row_len is 0"),
        (3, 2, "not a whole number"),
        (4, 0, "do not match 0 rows"),
        (4, 3, "do not match 3 rows"),
    ];
    for (row_len, half, fragment) in cases {
        let twiddles: &[Elem<F>] = if half == 0 { &[] } else { &twiddles[..half] };
        let mut lo = lo_before.clone();
        let mut hi = hi_before.clone();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dit_assign_rows::<F>(&mut lo, &mut hi, row_len, twiddles);
        }));
        let payload = outcome.expect_err("bad geometry must reject");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(ToString::to_string))
            .unwrap_or_default();
        assert!(message.contains(fragment), "{fragment}: {message}");
        assert_eq!(lo, lo_before);
        assert_eq!(hi, hi_before);
    }

    rejects_untouched(
        &[0u8; 12],
        "butterfly_dit_assign_rows: row_len of 3 bytes is not a whole number",
        |d| {
            ops::butterfly_dit_assign_rows::<Gf16>(d, &mut [0u8; 12], 3, &[Elem::<Gf16>::ONE]);
        },
    );
    rejects_untouched(
        &[0u8; 8],
        "butterfly_dit_assign_rows: lo and hi of 8 bytes do not match 0 rows",
        |d| {
            ops::butterfly_dit_assign_rows::<Aes8>(d, &mut [0u8; 8], 8, &[]);
        },
    );
    rejects_untouched(
        &[0u8; 4],
        "butterfly_dit_assign_rows: lo and hi of 4 bytes do not match 2 rows of 4 bytes (8 bytes)",
        |d| {
            ops::butterfly_dit_assign_rows::<F>(d, &mut [0u8; 4], 4, &[Elem::<F>::ONE; 2]);
        },
    );
    rejects_untouched(&[0u8; 0], "overflows usize", |d| {
        ops::butterfly_dit_assign_rows::<F>(d, &mut [], usize::MAX - 3, &[Elem::<F>::ONE; 4]);
    });
    rejects_untouched(
        &[0u8; 4],
        "butterfly_dit_assign_rows_with: lo and hi of 4 bytes do not match 0 rows",
        |d| {
            let vector = ops::CoeffVec::<F>::new(&[]);
            ops::butterfly_dit_assign_rows_with::<F>(d, &mut [0u8; 4], 4, vector.as_ref());
        },
    );
}

// ---------------------------------------------------------------------------
// Wave B: matrix_rows_with + horner_lanes_into
// ---------------------------------------------------------------------------

fn check_matrix_rows_matches_contiguous<F: FieldBuffer>() {
    for &(nsrcs, nrows, elems) in &[(4, 3, 17), (16, 4, 64), (32, 8, 97)] {
        let row_len = elems * F::BYTES;
        let srcs_owned: Vec<Vec<u8>> = (0..nsrcs)
            .map(|s| noise(row_len, 0x9100 ^ (s as u64) ^ ((nrows as u64) << 16)))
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
            want_add.chunks_exact(row_len).map(<[u8]>::to_vec).collect();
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

#[test]
fn matrix_rows_with_matches_contiguous_across_families() {
    each_field!(
        check_matrix_rows_matches_contiguous,
        Aes8,
        Rs8,
        Gf16,
        Mersenne31,
        Goldilocks,
    );
}

fn check_horner_lanes_matches_scalar<F: FieldBuffer>() {
    for &npts in &[0usize, 1, 7, 16, 31, 32, 61, 64, 123, 255] {
        for &ncoeffs in &[0usize, 1, 2, 17, 65] {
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
    each_field!(
        check_horner_lanes_matches_scalar,
        Aes8,
        Rs8,
        Gf16,
        Mersenne31,
        Goldilocks,
    );
}

#[test]
#[should_panic(expected = "horner_lanes_into")]
fn horner_lanes_into_rejects_mismatched_lengths() {
    let mut dst = [0u8; 8];
    ops::horner_lanes_into::<Aes8>(&mut dst, &[0u8; 7], &[0u8; 4]);
}

#[test]
#[should_panic(expected = "horner_lanes_into")]
fn horner_lanes_into_rejects_partial_coeffs() {
    let mut dst = [0u8; 8];
    ops::horner_lanes_into::<Gf16>(&mut dst, &[0u8; 8], &[0u8; 3]);
}

#[test]
#[should_panic(expected = "mul_add_matrix_rows_with")]
fn matrix_rows_with_rejects_non_uniform_rows() {
    let matrix = ops::CoeffMatrix::<Aes8>::from_source_major(1, 2, &[Elem::<Aes8>::ONE; 2]);
    let mut r0 = [0u8; 8];
    let mut r1 = [0u8; 7];
    let mut dsts: [&mut [u8]; 2] = [&mut r0, &mut r1];
    ops::mul_add_matrix_rows_with::<Aes8>(&mut dsts, &matrix, &[&[0u8; 8]]);
}

#[test]
#[should_panic(expected = "mul_into_matrix_rows_with")]
fn matrix_rows_into_with_rejects_dst_count_mismatch() {
    let matrix = ops::CoeffMatrix::<Aes8>::from_source_major(1, 2, &[Elem::<Aes8>::ONE; 2]);
    let mut r0 = [0u8; 8];
    let mut dsts: [&mut [u8]; 1] = [&mut r0];
    ops::mul_into_matrix_rows_with::<Aes8>(&mut dsts, &matrix, &[&[0u8; 8]]);
}

#[test]
fn matrix_rows_with_edge_and_panic_validation() {
    // 1. nrows == 0 with non-empty srcs (exercises `else if let Some(first) = srcs.first()`).
    let zero_out = ops::CoeffMatrix::<Mersenne31>::from_source_major(1, 0, &[]);
    let src8 = [1u8; 8];
    let mut empty_dsts: [&mut [u8]; 0] = [];
    ops::mul_add_matrix_rows_with::<Mersenne31>(&mut empty_dsts, &zero_out, &[&src8]);
    ops::mul_into_matrix_rows_with::<Mersenne31>(&mut empty_dsts, &zero_out, &[&src8]);

    // 2. nrows == 0 and srcs.is_empty() (exercises `else { 0 }`).
    let zero_both = ops::CoeffMatrix::<Mersenne31>::from_source_major(0, 0, &[]);
    ops::mul_add_matrix_rows_with::<Mersenne31>(&mut empty_dsts, &zero_both, &[]);
    ops::mul_into_matrix_rows_with::<Mersenne31>(&mut empty_dsts, &zero_both, &[]);

    // 3. row_len == 0 with non-empty dsts and srcs.
    let one_two =
        ops::CoeffMatrix::<Mersenne31>::from_source_major(1, 2, &[Elem::<Mersenne31>::ONE; 2]);
    let mut empty_r0 = [];
    let mut empty_r1 = [];
    let mut zero_len_dsts: [&mut [u8]; 2] = [&mut empty_r0, &mut empty_r1];
    ops::mul_add_matrix_rows_with::<Mersenne31>(&mut zero_len_dsts, &one_two, &[&[]]);
    ops::mul_into_matrix_rows_with::<Mersenne31>(&mut zero_len_dsts, &one_two, &[&[]]);

    // 4. srcs.is_empty(): accumulate is a no-op (preserves non-canonical bytes); overwrite zeroes.
    let zero_src = ops::CoeffMatrix::<Mersenne31>::from_source_major(0, 2, &[]);
    let noncanon = [0xFFu8; 8];
    let mut r0 = noncanon;
    let mut r1 = [0xA5u8; 8];
    {
        let mut dsts: [&mut [u8]; 2] = [&mut r0, &mut r1];
        ops::mul_add_matrix_rows_with::<Mersenne31>(&mut dsts, &zero_src, &[]);
    }
    assert_eq!(r0, noncanon);
    assert_eq!(r1, [0xA5u8; 8]);
    {
        let mut dsts: [&mut [u8]; 2] = [&mut r0, &mut r1];
        ops::mul_into_matrix_rows_with::<Mersenne31>(&mut dsts, &zero_src, &[]);
    }
    assert_eq!(r0, [0u8; 8]);
    assert_eq!(r1, [0u8; 8]);

    // 5. Validation-before-write panics across both matrix_rows_with variants.
    let assert_rows_panic = |expected: &str, op: &mut dyn FnMut(&mut [&mut [u8]])| {
        let mut d0 = [0x3Cu8; 8];
        let mut d1 = [0x7Eu8; 8];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dsts: [&mut [u8]; 2] = [&mut d0, &mut d1];
            op(&mut dsts);
        }));
        let payload = res.expect_err("expected panic on invalid matrix_rows_with geometry");
        let msg = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(ToString::to_string))
            .unwrap_or_default();
        assert!(msg.contains(expected), "expected `{expected}` in `{msg}`");
        assert_eq!(d0, [0x3Cu8; 8], "{expected}: dst 0 mutated");
        assert_eq!(d1, [0x7Eu8; 8], "{expected}: dst 1 mutated");
    };

    let m12 =
        ops::CoeffMatrix::<Mersenne31>::from_source_major(1, 2, &[Elem::<Mersenne31>::ONE; 2]);
    let m13 =
        ops::CoeffMatrix::<Mersenne31>::from_source_major(1, 3, &[Elem::<Mersenne31>::ONE; 3]);

    // dsts.len() != output_count()
    assert_rows_panic("mul_add_matrix_rows_with:", &mut |dsts| {
        ops::mul_add_matrix_rows_with::<Mersenne31>(dsts, &m13, &[&src8]);
    });
    assert_rows_panic("mul_into_matrix_rows_with:", &mut |dsts| {
        ops::mul_into_matrix_rows_with::<Mersenne31>(dsts, &m13, &[&src8]);
    });

    // srcs.len() != source_count()
    assert_rows_panic("mul_add_matrix_rows_with:", &mut |dsts| {
        ops::mul_add_matrix_rows_with::<Mersenne31>(dsts, &m12, &[&src8, &src8]);
    });
    assert_rows_panic("mul_into_matrix_rows_with:", &mut |dsts| {
        ops::mul_into_matrix_rows_with::<Mersenne31>(dsts, &m12, &[&src8, &src8]);
    });

    // src[i].len() mismatch
    let short4 = [1u8; 4];
    assert_rows_panic("mul_add_matrix_rows_with:", &mut |dsts| {
        ops::mul_add_matrix_rows_with::<Mersenne31>(dsts, &m12, &[&short4]);
    });
    assert_rows_panic("mul_into_matrix_rows_with:", &mut |dsts| {
        ops::mul_into_matrix_rows_with::<Mersenne31>(dsts, &m12, &[&short4]);
    });

    // dst[1].len() mismatch
    let mut r_ok = [0x11u8; 8];
    let mut r_short = [0x22u8; 4];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut dsts: [&mut [u8]; 2] = [&mut r_ok, &mut r_short];
        ops::mul_into_matrix_rows_with::<Mersenne31>(&mut dsts, &m12, &[&src8]);
    }));
    assert!(res.is_err());
    assert_eq!(r_ok, [0x11u8; 8]);
    assert_eq!(r_short, [0x22u8; 4]);

    // Unaligned row_len for 4-byte field
    let mut r_un0 = [0x44u8; 6];
    let mut r_un1 = [0x55u8; 6];
    let src6 = [1u8; 6];
    let res_add = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut dsts: [&mut [u8]; 2] = [&mut r_un0, &mut r_un1];
        ops::mul_add_matrix_rows_with::<Mersenne31>(&mut dsts, &m12, &[&src6]);
    }));
    assert!(res_add.is_err());
    assert_eq!(r_un0, [0x44u8; 6]);
    assert_eq!(r_un1, [0x55u8; 6]);
    let res_into = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut dsts: [&mut [u8]; 2] = [&mut r_un0, &mut r_un1];
        ops::mul_into_matrix_rows_with::<Mersenne31>(&mut dsts, &m12, &[&src6]);
    }));
    assert!(res_into.is_err());
    assert_eq!(r_un0, [0x44u8; 6]);
    assert_eq!(r_un1, [0x55u8; 6]);
}

#[test]
fn matrix_at_edge_and_panic_validation() {
    let sentinel = [0x7Au8; 48];
    let src8 = [1u8; 8];
    let zero2 = [Elem::<Mersenne31>::ZERO; 2];
    let one2 = [Elem::<Mersenne31>::ONE; 2];
    let mat_zero_src = ops::CoeffMatrix::<Mersenne31>::from_source_major(0, 2, &[]);
    let mat_zero_out = ops::CoeffMatrix::<Mersenne31>::from_source_major(1, 0, &[]);
    let mat12 = ops::CoeffMatrix::<Mersenne31>::from_source_major(1, 2, &one2);

    // 1. Empty row_starts -> untouched no-op across all four variants.
    let mut dst = sentinel;
    ops::mul_add_matrix_at::<Mersenne31>(&mut dst, 8, &[], &[(&[], &src8)]);
    ops::mul_add_matrix_at_with::<Mersenne31>(&mut dst, 8, &[], &mat_zero_out, &[&src8]);
    ops::mul_into_matrix_at::<Mersenne31>(&mut dst, 8, &[], &[(&[], &src8)]);
    ops::mul_into_matrix_at_with::<Mersenne31>(&mut dst, 8, &[], &mat_zero_out, &[&src8]);
    assert_eq!(dst, sentinel);

    // 2. row_len == 0 -> untouched no-op across all four variants (including duplicate starts!).
    ops::mul_add_matrix_at::<Mersenne31>(&mut dst, 0, &[0, 0], &[(&one2, &[])]);
    ops::mul_add_matrix_at_with::<Mersenne31>(&mut dst, 0, &[0, 4], &mat12, &[&[]]);
    ops::mul_into_matrix_at::<Mersenne31>(&mut dst, 0, &[0, 4], &[(&one2, &[])]);
    ops::mul_into_matrix_at_with::<Mersenne31>(&mut dst, 0, &[0, 4], &mat12, &[&[]]);
    assert_eq!(dst, sentinel);

    // 3. Empty terms / srcs & all-zero coeffs.
    ops::mul_add_matrix_at::<Mersenne31>(&mut dst, 8, &[0, 24], &[]);
    ops::mul_add_matrix_at::<Mersenne31>(&mut dst, 8, &[0, 24], &[(&zero2, &src8)]);
    ops::mul_add_matrix_at_with::<Mersenne31>(&mut dst, 8, &[0, 24], &mat_zero_src, &[]);
    assert_eq!(dst, sentinel);

    let mut dst_into_empty = sentinel;
    ops::mul_into_matrix_at::<Mersenne31>(&mut dst_into_empty, 8, &[4, 24], &[]);
    let mut want_zeroed = sentinel;
    want_zeroed[4..12].fill(0);
    want_zeroed[24..32].fill(0);
    assert_eq!(dst_into_empty, want_zeroed);

    let mut dst_into_empty_with = sentinel;
    ops::mul_into_matrix_at_with::<Mersenne31>(
        &mut dst_into_empty_with,
        8,
        &[4, 24],
        &mat_zero_src,
        &[],
    );
    assert_eq!(dst_into_empty_with, want_zeroed);

    // 4. Geometry mismatch panics (including reverse-order overlap sa > sb, unaligned row_len,
    // wrong term/matrix counts, OOB, and unaligned starts).
    rejects_untouched(&sentinel, "mul_add_matrix_at:", |d| {
        ops::mul_add_matrix_at::<Mersenne31>(d, 8, &[16, 12], &[(&one2, &src8)]);
    });
    rejects_untouched(&sentinel, "mul_add_matrix_at:", |d| {
        ops::mul_add_matrix_at::<Mersenne31>(d, 6, &[0, 8], &[(&one2, &[0u8; 6])]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Mersenne31>(d, 8, &[0, 2], &[(&one2, &src8)]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Mersenne31>(d, 6, &[0, 8], &[(&one2, &[0u8; 6])]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Mersenne31>(
            d,
            8,
            &[0, 16],
            &[(&[Elem::<Mersenne31>::ONE], &src8)],
        );
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at:", |d| {
        ops::mul_into_matrix_at::<Mersenne31>(d, 8, &[0, 16], &[(&one2, &[0u8; 4])]);
    });
    rejects_untouched(&sentinel, "mul_add_matrix_at_with:", |d| {
        ops::mul_add_matrix_at_with::<Mersenne31>(d, 8, &[0, 2], &mat12, &[&src8]);
    });
    rejects_untouched(&sentinel, "mul_add_matrix_at_with:", |d| {
        ops::mul_add_matrix_at_with::<Mersenne31>(d, 8, &[0, 44], &mat12, &[&src8]);
    });
    rejects_untouched(&sentinel, "mul_add_matrix_at_with:", |d| {
        ops::mul_add_matrix_at_with::<Mersenne31>(d, 8, &[0, 16, 32], &mat12, &[&src8]);
    });
    rejects_untouched(&sentinel, "mul_add_matrix_at_with:", |d| {
        ops::mul_add_matrix_at_with::<Mersenne31>(d, 8, &[0, 16], &mat12, &[&[0u8; 4]]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at_with:", |d| {
        ops::mul_into_matrix_at_with::<Mersenne31>(d, 8, &[0, 2], &mat12, &[&src8]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at_with:", |d| {
        ops::mul_into_matrix_at_with::<Mersenne31>(d, 8, &[0, 44], &mat12, &[&src8]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at_with:", |d| {
        ops::mul_into_matrix_at_with::<Mersenne31>(d, 8, &[0, 16], &mat12, &[&src8, &src8]);
    });
    rejects_untouched(&sentinel, "mul_into_matrix_at_with:", |d| {
        ops::mul_into_matrix_at_with::<Mersenne31>(d, 8, &[0, 16], &mat12, &[&[0u8; 4]]);
    });
}
