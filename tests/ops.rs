//! Vector kernel semantics, against an independent elementwise oracle.
//!
//! These run on whatever backend the host selected, so on a GFNI machine they
//! exercise GFNI. `SIMD_BACKEND=scalar cargo test` reruns the same assertions
//! against the portable path; the per-backend differential sweep that covers
//! every backend in one process lives in the crate's unit tests.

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
/// Flat polynomial rows outside the frozen small degrees, one per storage
/// width and one padded degree per width.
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

/// Generic residue fields, one per raw lane width (u8, u16, u32, u64).
type ResidueU8 = FiniteField<101, 1, Residue>;
type ResidueU16 = FiniteField<65_521, 1, Residue>;
type ResidueU32 = FiniteField<1_000_000_007, 1, Residue>;
type ResidueU64 = FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>;

#[path = "../src/kernel/tests/fixtures.rs"]
mod fixtures;

use fixtures::noise_odd_seed as noise;

/// Elementwise `dst ^= coeff * src`, straight from the field definition.
fn oracle_mul_add<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        let value = F::decode(d).add(F::decode(s).mul(coeff));
        F::encode(d, value);
    }
}

/// Lengths chosen to straddle every lane boundary in the crate: below one
/// lane, exactly one, one plus a byte, and several unroll tiles plus an odd
/// tail. GF(2^16) needs even lengths, so all of these are even.
///
/// Under Miri the sweep truncates to the boundary cases: the interpreter
/// executes every scalar op itself, so full-length rows only multiply the
/// runtime; aliasing and overflow bugs appear at length 2 just as at 1024.
#[cfg(not(miri))]
const LENGTHS: [usize; 12] = [0, 2, 8, 16, 18, 32, 34, 64, 66, 128, 254, 1024];
#[cfg(miri)]
const LENGTHS: [usize; 4] = [0, 2, 8, 18];

/// Row lengths in elements for the dot-product/matrix sweeps: one element,
/// whole lanes, an unaligned tile, and a long row. Truncated under Miri to
/// the same boundary cases (see `LENGTHS`).
#[cfg(not(miri))]
const RL_ELEMS: [usize; 6] = [1, 16, 33, 64, 100, 512];
#[cfg(miri)]
const RL_ELEMS: [usize; 2] = [1, 33];

/// Contiguous-matrix row and term counts. The scalar loops have no row-group
/// logic, so under Miri one multi-row shape past the four-row walk with the
/// empty, single, and multi term cases covers every control path.
#[cfg(not(miri))]
const MATRIX_NROWS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];
#[cfg(miri)]
const MATRIX_NROWS: [usize; 3] = [1, 2, 5];
#[cfg(not(miri))]
const MATRIX_NTERMS: [usize; 4] = [0, 1, 2, 5];
#[cfg(miri)]
const MATRIX_NTERMS: [usize; 3] = [0, 1, 2];

/// Scattered-matrix row and term counts, truncated under Miri on the same terms.
#[cfg(not(miri))]
const SCATTER_NROWS: [usize; 6] = [1, 2, 3, 4, 6, 8];
#[cfg(miri)]
const SCATTER_NROWS: [usize; 3] = [1, 2, 6];
#[cfg(not(miri))]
const SCATTER_NTERMS: [usize; 3] = [1, 2, 5];
#[cfg(miri)]
const SCATTER_NTERMS: [usize; 2] = [1, 2];

// ---------------------------------------------------------------------------
// mul_add
// ---------------------------------------------------------------------------

/// Run one kernel sweep on every flat field: the two named conventions and
/// two further irreducible polynomials spelled directly.
macro_rules! every_gf8_field {
    ($sweep:ident) => {
        $sweep::<AES>();
        $sweep::<RS>();
        // Data Matrix and the CCSDS Reed–Solomon field: irreducible
        // polynomials no named constant covers.
        $sweep::<0x12D>();
        $sweep::<0x187>();
    };
}

/// Coefficient representatives for the Miri sweep: the zero/one
/// short-circuits, one ordinary value, and the extreme value. The full
/// 256-value sweep keeps running in ordinary tests.
const GF8_MIRI_COEFFS: [u8; 4] = [0x00, 0x01, 0x53, 0xFF];

fn gf8_mul_add_matches_oracle_for<const POLY: u128>() {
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
            assert_eq!(got, want, "len {len}, coeff {coeff:?}");
        }
    }
}

#[test]
fn gf8_mul_add_matches_oracle() {
    every_gf8_field!(gf8_mul_add_matches_oracle_for);
}

#[test]
fn gf16_mul_add_matches_oracle() {
    // Sweep both component planes independently plus a spray of mixed values.
    let coeffs: Vec<_> = (0..256u16)
        .map(Elem::<Gf16>::from_raw)
        .chain((0..256u16).map(|i| Elem::<Gf16>::from_raw(i << 8)))
        .chain([0x0108, 0x1234, 0xbeef, 0xffff].map(Elem::<Gf16>::from_raw))
        .collect();

    for len in LENGTHS {
        let src = noise(len, 0xc3);
        for &coeff in &coeffs {
            let mut got = noise(len, 0xd4);
            let mut want = got.clone();
            ops::mul_add::<Gf16>(&mut got, coeff, &src);
            oracle_mul_add::<Gf16>(&mut want, coeff, &src);
            assert_eq!(got, want, "len {len}, coeff {coeff:?}");
        }
    }
}

#[test]
fn mul_add_is_its_own_inverse() {
    // Characteristic two: applying the same term twice cancels it.
    let src = noise(300, 0xe5);
    let original = noise(300, 0xf6);

    let mut buffer = original.clone();
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut buffer,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x8d),
        &src,
    );
    assert_ne!(buffer, original, "coefficient had no effect");
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut buffer,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x8d),
        &src,
    );
    assert_eq!(buffer, original);

    let mut buffer = original.clone();
    ops::mul_add::<Gf16>(&mut buffer, Elem::<Gf16>::from_raw(0x9ace), &src);
    assert_ne!(buffer, original, "coefficient had no effect");
    ops::mul_add::<Gf16>(&mut buffer, Elem::<Gf16>::from_raw(0x9ace), &src);
    assert_eq!(buffer, original);
}

// ---------------------------------------------------------------------------
// mul_into / mul_assign
// ---------------------------------------------------------------------------

fn gf8_mul_into_and_mul_assign_agree_for<const POLY: u128>() {
    for len in LENGTHS {
        let src = noise(len, 0x11);
        for coeff in (0..=u8::MAX).map(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw) {
            let mut into = vec![0xaa; len];
            ops::mul_into::<FiniteField<2, 8, Polynomial<POLY>>>(&mut into, coeff, &src);

            let mut assign = src.clone();
            ops::mul_assign::<FiniteField<2, 8, Polynomial<POLY>>>(&mut assign, coeff);

            let mut want = vec![0u8; len];
            oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, &src);

            assert_eq!(into, want, "mul_into len {len} coeff {coeff:?}");
            assert_eq!(assign, want, "mul_assign len {len} coeff {coeff:?}");
        }
    }
}

#[test]
fn gf8_mul_into_and_mul_assign_agree() {
    every_gf8_field!(gf8_mul_into_and_mul_assign_agree_for);
}

#[test]
fn gf16_mul_into_and_mul_assign_agree() {
    let coeffs =
        [0u16, 1, 0x0100, 0x0108, 0x00ff, 0xff00, 0x1234, 0xffff].map(Elem::<Gf16>::from_raw);
    for len in LENGTHS {
        let src = noise(len, 0x22);
        for coeff in coeffs {
            let mut into = vec![0xaa; len];
            ops::mul_into::<Gf16>(&mut into, coeff, &src);

            let mut assign = src.clone();
            ops::mul_assign::<Gf16>(&mut assign, coeff);

            let mut want = vec![0u8; len];
            oracle_mul_add::<Gf16>(&mut want, coeff, &src);

            assert_eq!(into, want, "mul_into len {len} coeff {coeff:?}");
            assert_eq!(assign, want, "mul_assign len {len} coeff {coeff:?}");
        }
    }
}

#[test]
fn scaling_by_a_coefficient_then_its_inverse_is_identity() {
    let original = noise(512, 0x33);

    let mut buffer = original.clone();
    let c = Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x57);
    ops::mul_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut buffer, c);
    ops::mul_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut buffer, c.inv());
    assert_eq!(buffer, original);

    let mut buffer = original.clone();
    let c = Elem::<Gf16>::from_raw(0x57a3);
    ops::mul_assign::<Gf16>(&mut buffer, c);
    ops::mul_assign::<Gf16>(&mut buffer, c.inv());
    assert_eq!(buffer, original);
}

// ---------------------------------------------------------------------------
// add_assign
// ---------------------------------------------------------------------------

#[test]
fn add_assign_is_xor_and_self_cancels() {
    for len in LENGTHS {
        let src = noise(len, 0x44);
        let original = noise(len, 0x55);

        let mut buffer = original.clone();
        ops::add_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut buffer, &src);
        let want: Vec<u8> = original.iter().zip(&src).map(|(a, b)| a ^ b).collect();
        assert_eq!(buffer, want, "len {len}");

        ops::sub_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut buffer, &src);
        assert_eq!(buffer, original, "len {len}");
    }
}

// ---------------------------------------------------------------------------
// scatter / gather / matrix
// ---------------------------------------------------------------------------

/// Every multi-row shape must agree with repeated single-row `mul_add`.
/// That is the whole contract: blocking is an optimization, not a semantic.
fn gf8_scatter_matches_repeated_mul_add_for<const POLY: u128>() {
    for row_len in [1usize, 15, 16, 31, 32, 33, 64, 129, 512] {
        for nrows in [1usize, 2, 3, 4, 5, 7, 8, 9] {
            let src = noise(row_len, 0x66);
            let coeffs: Vec<_> = (0..nrows)
                .map(|j| {
                    Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(
                        (j as u8).wrapping_mul(37),
                    )
                })
                .collect();

            let mut got = noise(row_len * nrows, 0x77);
            let mut want = got.clone();

            ops::mul_add_scatter::<FiniteField<2, 8, Polynomial<POLY>>>(
                &mut got, row_len, &coeffs, &src,
            );
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(row, coeff, &src);
            }
            assert_eq!(got, want, "row_len {row_len}, nrows {nrows}");
        }
    }
}

#[test]
fn gf8_scatter_matches_repeated_mul_add() {
    every_gf8_field!(gf8_scatter_matches_repeated_mul_add_for);
}

#[test]
fn gf16_scatter_matches_repeated_mul_add() {
    for row_len in [2usize, 16, 30, 32, 34, 64, 130, 512] {
        for nrows in [1usize, 2, 3, 4, 5, 7, 8, 9] {
            let src = noise(row_len, 0x88);
            let coeffs: Vec<_> = (0..nrows)
                .map(|j| Elem::<Gf16>::from_raw((j as u16).wrapping_mul(9871)))
                .collect();

            let mut got = noise(row_len * nrows, 0x99);
            let mut want = got.clone();

            ops::mul_add_scatter::<Gf16>(&mut got, row_len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                oracle_mul_add::<Gf16>(row, coeff, &src);
            }
            assert_eq!(got, want, "row_len {row_len}, nrows {nrows}");
        }
    }
}

/// Independent overwrite-scatter oracle: per-row `coeff * src` through the
/// field-value API. Deliberately never touches `mul_into` or
/// `mul_into_scatter`.
fn oracle_mul_into_scatter<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
        for (d, s) in row
            .chunks_exact_mut(F::BYTES)
            .zip(src.chunks_exact(F::BYTES))
        {
            F::encode(d, F::decode(s).mul(coeff));
        }
    }
}

fn check_mul_into_scatter_gf8<const POLY: u128>() {
    for row_len in [1usize, 15, 16, 31, 32, 33, 64, 129, 512] {
        for nrows in [1usize, 2, 3, 4, 5, 7, 8, 9] {
            let src = noise(row_len, 0x661);
            let coeffs: Vec<Elem<FiniteField<2, 8, Polynomial<POLY>>>> = (0..nrows)
                .map(|j| {
                    Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(
                        (j as u8).wrapping_mul(37).wrapping_add(1),
                    )
                })
                .collect();
            let mut got = noise(row_len * nrows, 0x771);
            let mut want = got.clone();
            ops::mul_into_scatter::<FiniteField<2, 8, Polynomial<POLY>>>(
                &mut got, row_len, &coeffs, &src,
            );
            oracle_mul_into_scatter::<FiniteField<2, 8, Polynomial<POLY>>>(
                &mut want, row_len, &coeffs, &src,
            );
            assert_eq!(got, want, "row_len {row_len}, nrows {nrows}");
        }
    }
}

#[test]
fn gf8_mul_into_scatter_matches_oracle() {
    every_gf8_field!(check_mul_into_scatter_gf8);
}

#[test]
fn gf16_mul_into_scatter_matches_oracle() {
    for row_len in [2usize, 16, 30, 32, 34, 64, 130, 512] {
        for nrows in [1usize, 2, 3, 4, 5, 7, 8, 9] {
            let src = noise(row_len, 0x881);
            let coeffs: Vec<Elem<Gf16>> = (0..nrows)
                .map(|j| Elem::<Gf16>::from_raw((j as u16).wrapping_mul(9871).wrapping_add(1)))
                .collect();
            let mut got = noise(row_len * nrows, 0x991);
            let mut want = got.clone();
            ops::mul_into_scatter::<Gf16>(&mut got, row_len, &coeffs, &src);
            oracle_mul_into_scatter::<Gf16>(&mut want, row_len, &coeffs, &src);
            assert_eq!(got, want, "row_len {row_len}, nrows {nrows}");
        }
    }
}

/// Mersenne31 overwrite scatter against the same oracle: canonical lanes out.
#[test]
fn mersenne31_mul_into_scatter_matches_oracle() {
    for row_len in [4usize, 32, 64, 128] {
        for nrows in [1usize, 2, 3, 5, 8] {
            let src = noise(row_len, 0x8a81);
            let coeffs: Vec<Elem<Mersenne31>> = (0..nrows)
                .map(|j| {
                    Elem::<Mersenne31>::from_raw((j as u32).wrapping_mul(7919).wrapping_add(3))
                })
                .collect();
            let mut got = noise(row_len * nrows, 0x8a82);
            let mut want = got.clone();
            ops::mul_into_scatter::<Mersenne31>(&mut got, row_len, &coeffs, &src);
            oracle_mul_into_scatter::<Mersenne31>(&mut want, row_len, &coeffs, &src);
            assert_eq!(got, want, "row_len {row_len}, nrows {nrows}");
        }
    }
}

/// Overwrite ignores prior contents: seeding with `0xa5` still yields the
/// oracle bytes, and zero/unit coefficients take the fill/copy path.
#[test]
fn mul_into_scatter_overwrites_and_handles_zero_one() {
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
}

/// A zero-length row with a zero-length source is a no-op; the structural
/// checks still apply.
#[test]
fn mul_into_scatter_accepts_empty_inputs() {
    type F = FiniteField<2, 8, Polynomial<AES>>;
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

#[test]
#[should_panic]
fn mul_into_scatter_rejects_source_length_mismatch() {
    let mut rows = [0u8; 16];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_into_scatter::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 7, &coeffs, &[0u8; 8]);
}

// Term geometry nests the unified element spelling; the slices stay slices.
#[allow(clippy::type_complexity)]
fn gf8_matrix_matches_repeated_scatter_for<const POLY: u128>() {
    for row_len in RL_ELEMS {
        for nrows in [1usize, 2, 3, 4, 6, 8] {
            for nterms in [1usize, 2, 5] {
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, 0x100 + t as u64))
                    .collect();
                let coeff_sets: Vec<Vec<Elem<FiniteField<2, 8, Polynomial<POLY>>>>> = (0..nterms)
                    .map(|t| {
                        (0..nrows)
                            .map(|j| {
                                Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(
                                    ((t * 31 + j * 17) as u8).wrapping_add(1),
                                )
                            })
                            .collect()
                    })
                    .collect();
                let terms: Vec<(&[Elem<FiniteField<2, 8, Polynomial<POLY>>>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();

                let mut got = noise(row_len * nrows, 0xaa);
                let mut want = got.clone();

                ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<POLY>>>(
                    &mut got, row_len, nrows, &terms,
                );
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                        oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(row, coeff, src);
                    }
                }
                assert_eq!(
                    got, want,
                    "row_len {row_len}, nrows {nrows}, terms {nterms}"
                );
            }
        }
    }
}

#[test]
fn gf8_matrix_matches_repeated_scatter() {
    every_gf8_field!(gf8_matrix_matches_repeated_scatter_for);
}

#[test]
fn gf16_matrix_matches_repeated_scatter() {
    for row_len in [2usize, 16, 34, 64, 100, 512] {
        for nrows in [1usize, 2, 3, 4, 6, 8] {
            for nterms in [1usize, 2, 5] {
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, 0x200 + t as u64))
                    .collect();
                let coeff_sets: Vec<Vec<Elem<Gf16>>> = (0..nterms)
                    .map(|t| {
                        (0..nrows)
                            .map(|j| {
                                Elem::<Gf16>::from_raw(
                                    ((t * 7919 + j * 613) as u16).wrapping_add(1),
                                )
                            })
                            .collect()
                    })
                    .collect();
                let terms: Vec<(&[Elem<Gf16>], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();

                let mut got = noise(row_len * nrows, 0xbb);
                let mut want = got.clone();

                ops::mul_add_matrix::<Gf16>(&mut got, row_len, nrows, &terms);
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                        oracle_mul_add::<Gf16>(row, coeff, src);
                    }
                }
                assert_eq!(
                    got, want,
                    "row_len {row_len}, nrows {nrows}, terms {nterms}"
                );
            }
        }
    }
}

/// The overwrite matrix ignores prior destination bytes, matches the zeroed
/// accumulate over the same terms, leaves surplus rows untouched, and agrees
/// with its prepared matrix form.
fn check_mul_into_matrix<F: fgf::FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    for &rl_elems in &RL_ELEMS {
        let row_len = rl_elems * b;
        for &nrows in &MATRIX_NROWS {
            for &nterms in &MATRIX_NTERMS {
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, seed + 0x100 + t as u64))
                    .collect();
                #[cfg(feature = "alloc")]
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

                // Oracle: zero, then accumulate every term.
                let mut want = vec![0u8; row_len * nrows];
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                        oracle_mul_add::<F>(row, coeff, src);
                    }
                }

                // One extra row of nonzero noise proves overwrite ignores the
                // prior destination and never touches surplus rows.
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

                // The prepared matrix form must match the one-shot overwrite.
                #[cfg(feature = "alloc")]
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
    check_mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0x7a1);
    check_mul_into_matrix::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0x7a2);
    check_mul_into_matrix::<FiniteField<2, 8, Polynomial<0x12D>>>("gf8-0x12d", 0x7a4);
    check_mul_into_matrix::<FiniteField<2, 8, Polynomial<0x187>>>("gf8-0x187", 0x7a5);
}

#[test]
fn gf16_mul_into_matrix_overwrites() {
    check_mul_into_matrix::<Gf16>("gf16", 0x7a3);
}

/// Term counts above the kernel's per-group resolve chunk fold in several
/// passes, so the seam between passes must neither drop a term nor re-seed
/// the destination: the overwrite form must still ignore prior bytes and the
/// accumulate form must still add to them.
fn check_matrix_wide_term_counts<F: fgf::FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    for &rl_elems in &[16usize, 33, 100] {
        let row_len = rl_elems * b;
        for &nrows in &[1usize, 2, 4, 6] {
            for &nterms in &[31usize, 32, 33, 64, 65] {
                // One noise stream for every (term, row) coefficient: seeding
                // per term from adjacent seeds repeats coefficient bytes,
                // and repeated coefficients cancel in a characteristic-two
                // sum, which can hide a dropped pass.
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

                // Accumulate: the destination's prior bytes stay in the sum.
                let prior = noise(row_len * nrows, seed + 0x400);
                let mut want = prior.clone();
                for (out, &added) in want.iter_mut().zip(&sum) {
                    // Both fields are characteristic two, so accumulate is XOR.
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
    check_matrix_wide_term_counts::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0x8b1);
    check_matrix_wide_term_counts::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0x8b2);
}

// ---------------------------------------------------------------------------
// mul_add_matrix_at
// ---------------------------------------------------------------------------

/// Scattered reconstruction must equal the contiguous matrix kernel gathered
/// back into place, and must not touch the gaps between rows. The contiguous
/// kernel is independently validated above, so this pins the scattered path to
/// it across lane/tile boundaries, row-group sizes, and term counts.
fn check_matrix_scattered<F: fgf::FieldBuffer>(tag: &str, seed: u64) {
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

                // Contiguous reference over the same initial row bytes.
                let init = noise(row_len * nrows, seed + 0x300);
                let mut want = init.clone();
                ops::mul_add_matrix::<F>(&mut want, row_len, nrows, &terms);

                // Scattered destination: each row separated by an
                // element-aligned gap, seeded with the contiguous row bytes.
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
    check_matrix_scattered::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0x5ca7);
    check_matrix_scattered::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0x8d5c);
}

#[test]
fn gf16_matrix_scattered_matches_contiguous() {
    check_matrix_scattered::<Gf16>("gf16", 0x5ca8);
}

/// Scattered reconstruction on every field against the elementwise oracle,
/// with canonical inputs and coefficients that include zero and one: the
/// field's own addition, not XOR, must combine each term into its row.
fn check_matrix_scattered_oracle<F: FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    let special = [
        <Elem<F> as fgf::FieldElem>::ZERO,
        <Elem<F> as fgf::FieldElem>::ONE,
    ];
    for &rl_elems in &[1usize, 16, 33] {
        let row_len = rl_elems * b;
        for &nrows in &[1usize, 3] {
            let nterms = 3;
            let sources: Vec<Vec<u8>> = (0..nterms)
                .map(|t| {
                    let mut src = noise(row_len, seed + 0x100 + t as u64);
                    canon::<F>(&mut src);
                    src
                })
                .collect();
            let mut coefficient_bytes = noise(nterms * nrows * b, seed + 0x200);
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
            let mut dst = noise(stride * nrows, seed + 0x300);
            canon::<F>(&mut dst);
            let row_starts: Vec<usize> = (0..nrows).rev().map(|j| j * stride).collect();
            let mut want = dst.clone();
            for &(coeffs, src) in &terms {
                for (&start, &coeff) in row_starts.iter().zip(coeffs) {
                    oracle_mul_add::<F>(&mut want[start..start + row_len], coeff, src);
                }
            }
            ops::mul_add_matrix_at::<F>(&mut dst, row_len, &row_starts, &terms);
            assert_eq!(dst, want, "{tag}: rl={row_len} nrows={nrows}");
        }
    }
}

#[test]
fn matrix_scattered_matches_oracle_on_every_field() {
    check_matrix_scattered_oracle::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0x5d01);
    check_matrix_scattered_oracle::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0x5d02);
    check_matrix_scattered_oracle::<Gf16>("gf16", 0x5d03);
    check_matrix_scattered_oracle::<Gf32>("gf32", 0x5d04);
    check_matrix_scattered_oracle::<Gf64>("gf64", 0x5d05);
    check_matrix_scattered_oracle::<FanPaar8Field>("fan_paar8", 0x5d06);
    check_matrix_scattered_oracle::<FanPaar16Field>("fan_paar16", 0x5d07);
    check_matrix_scattered_oracle::<FanPaar32Field>("fan_paar32", 0x5d08);
    check_matrix_scattered_oracle::<FanPaar64Field>("fan_paar64", 0x5d09);
    check_matrix_scattered_oracle::<Mersenne31>("mersenne31", 0x5d0a);
    check_matrix_scattered_oracle::<Goldilocks>("goldilocks", 0x5d0b);
    check_matrix_scattered_oracle::<QuadMersenne31>("quad_mersenne31", 0x5d0c);
    check_matrix_scattered_oracle::<Flat16>("flat16", 0x5d0e);
    check_matrix_scattered_oracle::<Flat32>("flat32", 0x5d10);
    check_matrix_scattered_oracle::<Flat64>("flat64", 0x5d11);
}

/// Scattered prepared accumulation matches the raw-term form, and scattered
/// overwrite matches zeroed accumulation, across the blocked byte fields.
#[cfg(feature = "alloc")]
fn check_matrix_scattered_prepared_overwrite<F: fgf::FieldBuffer>(tag: &str, seed: u64) {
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

                // Gapped scattered rows seeded with noise: accumulation must
                // match the raw-term form exactly, gaps untouched.
                let gap = b * 5;
                let stride = row_len + gap;
                let row_starts: Vec<usize> = (0..nrows).map(|j| j * stride).collect();
                let init = noise(stride * nrows, seed + 0x300);
                let mut raw = init.clone();
                ops::mul_add_matrix_at::<F>(&mut raw, row_len, &row_starts, &terms);
                let mut prepared = init.clone();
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

                // Overwrite from noise must equal zeroed accumulation, and the
                // prepared overwrite must equal the raw overwrite.
                let mut want = vec![0u8; stride * nrows];
                ops::mul_add_matrix_at::<F>(&mut want, row_len, &row_starts, &terms);
                let mut got = noise(stride * nrows, seed + 0x400);
                let before = got.clone();
                ops::mul_into_matrix_at::<F>(&mut got, row_len, &row_starts, &terms);
                for j in 0..nrows {
                    assert_eq!(
                        &got[row_starts[j]..row_starts[j] + row_len],
                        &want[row_starts[j]..row_starts[j] + row_len],
                        "{tag}: overwrite rl={row_len} nrows={nrows} nterms={nterms} row {j}"
                    );
                    let g = row_starts[j] + row_len;
                    assert_eq!(
                        &got[g..g + gap],
                        &before[g..g + gap],
                        "{tag}: overwrite touched gap {j}"
                    );
                }
                let mut planned = noise(stride * nrows, seed + 0x500);
                ops::mul_into_matrix_at_with::<F>(
                    &mut planned,
                    row_len,
                    &row_starts,
                    &matrix,
                    &src_refs,
                );
                for j in 0..nrows {
                    assert_eq!(
                        &planned[row_starts[j]..row_starts[j] + row_len],
                        &got[row_starts[j]..row_starts[j] + row_len],
                        "{tag}: prepared overwrite rl={row_len} nrows={nrows} nterms={nterms} row {j}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn gf8_matrix_scattered_prepared_matches_raw() {
    check_matrix_scattered_prepared_overwrite::<FiniteField<2, 8, Polynomial<AES>>>(
        "gf8-aes", 0x5e01,
    );
    check_matrix_scattered_prepared_overwrite::<FiniteField<2, 8, Polynomial<RS>>>(
        "gf8-rs", 0x5e02,
    );
}

#[cfg(feature = "alloc")]
#[test]
fn gf16_matrix_scattered_prepared_matches_raw() {
    check_matrix_scattered_prepared_overwrite::<Gf16>("gf16", 0x5e03);
}

/// Scattered prepared and overwrite forms on every field against the
/// elementwise oracle, with zero and one coefficients in the mix.
#[cfg(feature = "alloc")]
fn check_matrix_scattered_at_with_oracle<F: FieldBuffer>(tag: &str, seed: u64) {
    let b = F::BYTES;
    let special = [
        <Elem<F> as fgf::FieldElem>::ZERO,
        <Elem<F> as fgf::FieldElem>::ONE,
    ];
    for &rl_elems in &[1usize, 16, 33] {
        let row_len = rl_elems * b;
        for &nrows in &[1usize, 3] {
            let nterms = 3;
            let sources: Vec<Vec<u8>> = (0..nterms)
                .map(|t| {
                    let mut src = noise(row_len, seed + 0x100 + t as u64);
                    canon::<F>(&mut src);
                    src
                })
                .collect();
            let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
            let mut coefficient_bytes = noise(nterms * nrows * b, seed + 0x200);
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
            let mut base = noise(stride * nrows, seed + 0x300);
            canon::<F>(&mut base);
            let mut want = base.clone();
            for &(coeffs, src) in &terms {
                for (&start, &coeff) in row_starts.iter().zip(coeffs) {
                    oracle_mul_add::<F>(&mut want[start..start + row_len], coeff, src);
                }
            }
            let mut prepared = base.clone();
            ops::mul_add_matrix_at_with::<F>(
                &mut prepared,
                row_len,
                &row_starts,
                &matrix,
                &src_refs,
            );
            assert_eq!(prepared, want, "{tag}: prepared rl={row_len} nrows={nrows}");

            // Overwrite from a noisy base equals zeroed accumulation.
            let mut zeroed = vec![0u8; stride * nrows];
            canon::<F>(&mut zeroed);
            ops::mul_add_matrix_at::<F>(&mut zeroed, row_len, &row_starts, &terms);
            let mut overwrote = noise(stride * nrows, seed + 0x400);
            canon::<F>(&mut overwrote);
            ops::mul_into_matrix_at::<F>(&mut overwrote, row_len, &row_starts, &terms);
            for &start in &row_starts {
                assert_eq!(
                    &overwrote[start..start + row_len],
                    &zeroed[start..start + row_len],
                    "{tag}: overwrite rl={row_len} nrows={nrows}"
                );
            }
            let mut planned = noise(stride * nrows, seed + 0x500);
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
                    "{tag}: prepared overwrite rl={row_len} nrows={nrows}"
                );
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn matrix_scattered_with_matches_oracle_on_every_field() {
    check_matrix_scattered_at_with_oracle::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0x5e11);
    check_matrix_scattered_at_with_oracle::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0x5e12);
    check_matrix_scattered_at_with_oracle::<Gf16>("gf16", 0x5e13);
    check_matrix_scattered_at_with_oracle::<Gf32>("gf32", 0x5e14);
    check_matrix_scattered_at_with_oracle::<Gf64>("gf64", 0x5e15);
    check_matrix_scattered_at_with_oracle::<FanPaar8Field>("fan_paar8", 0x5e16);
    check_matrix_scattered_at_with_oracle::<FanPaar16Field>("fan_paar16", 0x5e17);
    check_matrix_scattered_at_with_oracle::<FanPaar32Field>("fan_paar32", 0x5e18);
    check_matrix_scattered_at_with_oracle::<FanPaar64Field>("fan_paar64", 0x5e19);
    check_matrix_scattered_at_with_oracle::<Mersenne31>("mersenne31", 0x5e1a);
    check_matrix_scattered_at_with_oracle::<Goldilocks>("goldilocks", 0x5e1b);
    check_matrix_scattered_at_with_oracle::<QuadMersenne31>("quad_mersenne31", 0x5e1c);
    check_matrix_scattered_at_with_oracle::<Flat16>("flat16", 0x5e1e);
    check_matrix_scattered_at_with_oracle::<Flat32>("flat32", 0x5e20);
    check_matrix_scattered_at_with_oracle::<Flat64>("flat64", 0x5e21);
}

#[test]
fn matrix_scattered_pairs_coefficients_to_out_of_order_rows() {
    // Row offsets need not be monotonic: coefficient `j` binds to
    // `row_starts[j]`, whatever order the offsets appear in.
    let row_len = 64;
    let src = noise(row_len, 0x11);
    let coeffs = [
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(9),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(200),
    ];
    // Three rows placed high-to-low, so offset order is the reverse of index
    // order.
    let row_starts = [2 * row_len, row_len, 0usize];
    let mut dst = vec![0u8; 3 * row_len];
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        row_len,
        &row_starts,
        &[(&coeffs, &src)],
    );

    for (j, &start) in row_starts.iter().enumerate() {
        let mut want = vec![0u8; row_len];
        oracle_mul_add::<FiniteField<2, 8, Polynomial<AES>>>(&mut want, coeffs[j], &src);
        assert_eq!(&dst[start..start + row_len], &want[..], "row {j}");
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
#[should_panic]
fn matrix_scattered_rejects_out_of_bounds_row() {
    let mut dst = [0u8; 32];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 24],
        &[(&coeffs, &[0u8; 16])],
    );
}

#[test]
#[should_panic]
fn matrix_scattered_rejects_wrong_coefficient_count() {
    let mut dst = [0u8; 64];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 16, 32],
        &[(&coeffs, &[0u8; 16])],
    );
}

#[test]
#[should_panic]
fn matrix_into_scattered_rejects_overlapping_rows() {
    let mut dst = [0u8; 64];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_into_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 8],
        &[(&coeffs, &[0u8; 16])],
    );
}

#[test]
#[should_panic]
fn matrix_into_scattered_rejects_out_of_bounds_row() {
    let mut dst = [0u8; 32];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_into_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 24],
        &[(&coeffs, &[0u8; 16])],
    );
}

#[test]
#[should_panic]
fn matrix_into_scattered_rejects_wrong_coefficient_count() {
    let mut dst = [0u8; 64];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_into_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 16, 32],
        &[(&coeffs, &[0u8; 16])],
    );
}

#[cfg(feature = "alloc")]
#[test]
#[should_panic]
fn matrix_scattered_with_rejects_overlapping_rows() {
    let mut dst = [0u8; 64];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
    );
    ops::mul_add_matrix_at_with::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 8],
        &matrix,
        &[&[0u8; 16][..]],
    );
}

#[cfg(feature = "alloc")]
#[test]
#[should_panic]
fn matrix_scattered_with_rejects_source_count_mismatch() {
    let mut dst = [0u8; 64];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
    );
    ops::mul_add_matrix_at_with::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 16],
        &matrix,
        &[&[0u8; 16][..], &[0u8; 16][..]],
    );
}

#[cfg(feature = "alloc")]
#[test]
#[should_panic]
fn matrix_scattered_with_rejects_output_count_mismatch() {
    let mut dst = [0u8; 64];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        3,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 3],
    );
    ops::mul_into_matrix_at_with::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        16,
        &[0, 16],
        &matrix,
        &[&[0u8; 16][..]],
    );
}

#[test]
fn matrix_leaves_rows_beyond_nrows_untouched() {
    // `rows` may be longer than `nrows * row_len`; the surplus is not ours.
    let row_len = 64;
    let mut buffer = noise(row_len * 8, 0xcc);
    let untouched = buffer[row_len * 3..].to_vec();

    let src = noise(row_len, 0xdd);
    let coeffs = [
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(3),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(4),
    ];
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut buffer,
        row_len,
        3,
        &[(&coeffs, &src)],
    );

    assert_eq!(&buffer[row_len * 3..], &untouched[..]);
}

fn gather_matches_summed_mul_add_for<const POLY: u128>() {
    let len = 300;
    let sources: Vec<Vec<u8>> = (0..6).map(|i| noise(len, 0x300 + i)).collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    // Include zero and one to exercise the short-circuits.
    let coeffs =
        [0u8, 1, 0x53, 0xff, 2, 0x1d].map(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw);

    let mut got = noise(len, 0xee);
    let mut want = got.clone();

    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, &coeffs, &refs);
    for (&coeff, &src) in coeffs.iter().zip(&refs) {
        oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, src);
    }
    assert_eq!(got, want);
}

#[test]
fn gather_matches_summed_mul_add() {
    every_gf8_field!(gather_matches_summed_mul_add_for);
}

#[test]
fn gf16_gather_matches_summed_mul_add() {
    let len = 300;
    let sources: Vec<Vec<u8>> = (0..9).map(|i| noise(len, 0x340 + i)).collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let coeffs =
        [0u16, 1, 0x0108, 0xffff, 2, 0x1d, 0x2000, 0xabcd, 0x0100].map(Elem::<Gf16>::from_raw);
    let mut got = noise(len, 0xef);
    let mut want = got.clone();
    ops::mul_add_gather::<Gf16>(&mut got, &coeffs, &refs);
    for (&coeff, &src) in coeffs.iter().zip(&refs) {
        oracle_mul_add::<Gf16>(&mut want, coeff, src);
    }
    assert_eq!(got, want);
}

fn mul_into_gather_overwrites_and_matches_gather_from_zero_for<const POLY: u128>() {
    let len = 96;
    let sources: Vec<Vec<u8>> = (0..6).map(|i| noise(len, 0x348 + i)).collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let coeffs =
        [0u8, 1, 0x53, 0xff, 2, 0x1d].map(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw);

    let mut want = vec![0; len];
    for (&coeff, &src) in coeffs.iter().zip(&refs) {
        oracle_mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(&mut want, coeff, src);
    }

    let initial = noise(len, 0x34f);
    let mut got = initial.clone();
    ops::mul_into_gather::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, &coeffs, &refs);
    assert_eq!(got, want);

    let mut accumulated = initial.clone();
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<POLY>>>(&mut accumulated, &coeffs, &refs);
    for (value, &prefix) in accumulated.iter_mut().zip(&initial) {
        *value ^= prefix;
    }
    assert_eq!(accumulated, want);
}

#[test]
fn mul_into_gather_overwrites_and_matches_gather_from_zero() {
    every_gf8_field!(mul_into_gather_overwrites_and_matches_gather_from_zero_for);
}

#[test]
#[cfg(feature = "alloc")]
fn prepared_mul_into_gather_matches_one_shot_over_gf16() {
    let len = 66;
    let sources = [noise(len, 0x371), noise(len, 0x372), noise(len, 0x373)];
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let coeffs = [
        Elem::<Gf16>::from_raw(0x0108),
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(0xabcd),
    ];
    let vector = ops::CoeffVec::<Gf16>::new(&coeffs);

    let mut one_shot = noise(len, 0x374);
    let mut prepared = noise(len, 0x375);
    ops::mul_into_gather::<Gf16>(&mut one_shot, &coeffs, &refs);
    ops::mul_into_gather_with::<Gf16>(&mut prepared, vector.as_ref(), &refs);
    assert_eq!(prepared, one_shot);

    let mut single = noise(len, 0x376);
    let mut scaled = vec![0; len];
    ops::mul_into_gather::<Gf16>(&mut single, &coeffs[..1], &refs[..1]);
    ops::mul_into::<Gf16>(&mut scaled, coeffs[0], refs[0]);
    assert_eq!(single, scaled);
}

#[test]
fn empty_and_zero_mul_into_gathers_zero_the_destination() {
    let mut empty_terms = noise(32, 0x377);
    ops::mul_into_gather::<FiniteField<2, 8, Polynomial<AES>>>(&mut empty_terms, &[], &[]);
    assert!(empty_terms.iter().all(|&value| value == 0));

    let sources = [noise(32, 0x378), noise(32, 0x379)];
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut zero_coefficients = noise(32, 0x37a);
    ops::mul_into_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut zero_coefficients,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::ZERO; 2],
        &refs,
    );
    assert!(zero_coefficients.iter().all(|&value| value == 0));
}

fn prepared_coefficients_match_one_shot_for_gf8<const POLY: u128>() {
    let src8 = noise(258, 0x350);
    for coeff in [0u8, 1, 2, 0x53, 0xff].map(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw)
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

/// Prepared coefficients keep their polynomial: two flat fields prepared
/// from identical raw bytes must drive kernels to their own field's
/// products, and the two results must not collapse into each other.
#[test]
fn prepared_coefficient_identity_survives_identical_raw_coefficients() {
    let len = 192;
    let src = noise(len, 0x601);
    for raw in [0x53u8, 0x8d, 0xff] {
        let elem_12d = Elem::<FiniteField<2, 8, Polynomial<0x12D>>>::from_raw(raw);
        let elem_187 = Elem::<FiniteField<2, 8, Polynomial<0x187>>>::from_raw(raw);
        let prepared_12d = ops::Coeff::<FiniteField<2, 8, Polynomial<0x12D>>>::new(elem_12d);
        let prepared_187 = ops::Coeff::<FiniteField<2, 8, Polynomial<0x187>>>::new(elem_187);

        // Same seed, so both outputs start from identical bytes and any
        // difference is the coefficient's polynomial at work.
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
            "identical raw coefficient bytes collapsed across polynomials"
        );
    }
}

#[test]
fn prepared_coefficients_match_one_shot_operations() {
    every_gf8_field!(prepared_coefficients_match_one_shot_for_gf8);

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
}

#[test]
#[cfg(feature = "alloc")]
fn coeff_matrix_preserves_shape_and_reuses_entries() {
    let values = [
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(1),
        Elem::<Gf16>::from_raw(0x0108),
        Elem::<Gf16>::from_raw(0xffff),
        Elem::<Gf16>::from_raw(0x2000),
        Elem::<Gf16>::from_raw(0xabcd),
    ];
    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(2, 3, &values);
    assert_eq!((matrix.source_count(), matrix.output_count()), (2, 3));
    assert_eq!(matrix.len(), values.len());
    assert!(!matrix.is_empty());
    assert_eq!(matrix.to_source_major(), values);
    assert!(matrix.get_at(2, 0).is_none());

    let coeff = matrix.get_at(0, 2).expect("coefficient exists");
    let src = noise(258, 0x358);
    let mut got = noise(src.len(), 0x359);
    let mut want = got.clone();
    ops::mul_add_with::<Gf16>(&mut got, &coeff, &src);
    ops::mul_add::<Gf16>(&mut want, values[2], &src);
    assert_eq!(got, want);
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
    let row_len = 96;
    let coeffs: Vec<Elem<FiniteField<2, 8, Polynomial<RS>>>> = (0..7)
        .map(|r| {
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(2 + ((r * 37 + 11) % 254) as u8)
        })
        .collect();
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<RS>>>::from_source_major(
        1,
        coeffs.len(),
        &coeffs,
    );
    let src = noise(row_len, 0x8f1);
    let srcs = [src.as_slice()];

    let mut got = noise(row_len * coeffs.len(), 0x8f2);
    ops::mul_into_matrix_with::<FiniteField<2, 8, Polynomial<RS>>>(
        &mut got, row_len, &matrix, &srcs,
    );
    for (row, &coeff) in coeffs.iter().enumerate() {
        let mut want = vec![0u8; row_len];
        for (byte, &value) in want.iter_mut().zip(&src) {
            *byte = coeff
                .mul(Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(value))
                .to_raw();
        }
        assert_eq!(
            &got[row * row_len..(row + 1) * row_len],
            want.as_slice(),
            "row {row}"
        );
    }
}

#[cfg(feature = "alloc")]
fn assert_blocked_prepared_shapes<F: fgf::FieldBuffer>(row_len: usize, seed: u64) {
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
}

#[test]
#[cfg(feature = "alloc")]
fn packed_element_helpers_round_trip() {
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
}

#[test]
#[cfg(feature = "alloc")]
fn unpack_to_vec_round_trips_pack_to_vec() {
    let elems = [
        Elem::<Gf16>::ZERO,
        Elem::<Gf16>::ONE,
        Elem::<Gf16>::from_raw(0x0108),
        Elem::<Gf16>::from_raw(0xffff),
    ];
    let bytes = ops::pack_to_vec::<Gf16>(&elems);
    let decoded = ops::unpack_to_vec::<Gf16>(&bytes);
    assert_eq!(decoded, elems);
    // Empty input decodes to an empty vector, not an error.
    let empty: Vec<Elem<Gf16>> = ops::unpack_to_vec::<Gf16>(&[]);
    assert!(empty.is_empty());
}

#[test]
#[cfg(feature = "alloc")]
fn unpack_to_vec_matches_unpack_on_every_field() {
    fn check<F: FieldBuffer>(seed: u64) {
        for &elems in &[0usize, 1, 7, 64] {
            let bytes = noise(elems * F::BYTES, seed ^ elems as u64);
            let mut want = vec![Elem::<F>::ZERO; elems];
            ops::unpack::<F>(&mut want, &bytes);
            let got = ops::unpack_to_vec::<F>(&bytes);
            assert_eq!(got, want, "{}: {elems} elements", F::NAME);
        }
    }
    check::<FiniteField<2, 8, Polynomial<AES>>>(0x7701);
    check::<Gf16>(0x7702);
    check::<Mersenne31>(0x7703);
    check::<Flat12>(0x7704);
    check::<Flat13>(0x7705);
    check::<Flat64>(0x7706);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "unpack_to_vec:")]
fn unpack_to_vec_rejects_partial_trailing_element() {
    let _ = ops::unpack_to_vec::<Gf16>(&[0u8; 3]);
}

fn elementwise_products_match_field_arithmetic_for_gf8<const POLY: u128>() {
    for len in LENGTHS {
        let a = noise(len, 0x354);
        let b = noise(len, 0x355);
        let mut got = vec![0; len];
        let mut want = vec![0; len];
        ops::mul_elementwise_into::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, &a, &b);
        for ((d, &x), &y) in want.iter_mut().zip(&a).zip(&b) {
            *d = Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(x)
                .mul(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(y))
                .to_raw();
        }
        assert_eq!(got, want, "GF8 elementwise len {len}");
    }
}

#[test]
fn elementwise_products_match_field_arithmetic() {
    every_gf8_field!(elementwise_products_match_field_arithmetic_for_gf8);

    // The two-byte leg duplicates the chunking shape above with different lane
    // arithmetic; it runs in ordinary tests but stays out of Miri.
    if !cfg!(miri) {
        for len in LENGTHS.into_iter().filter(|len| len % 2 == 0) {
            let a = noise(len, 0x356);
            let b = noise(len, 0x357);
            let mut got = vec![0; len];
            let mut want = vec![0; len];
            ops::mul_elementwise_into::<Gf16>(&mut got, &a, &b);
            for ((d, x), y) in want
                .chunks_exact_mut(2)
                .zip(a.chunks_exact(2))
                .zip(b.chunks_exact(2))
            {
                d.copy_from_slice(
                    &Elem::<Gf16>::from_bytes([x[0], x[1]])
                        .mul(Elem::<Gf16>::from_bytes([y[0], y[1]]))
                        .to_bytes(),
                );
            }
            assert_eq!(got, want, "GF16 elementwise len {len}");
        }
    }
}

fn elementwise_assign_products_match_field_arithmetic_for_gf8<const POLY: u128>() {
    for len in LENGTHS {
        let a = noise(len, 0x358);
        let b = noise(len, 0x359);

        let mut got = a.clone();
        ops::mul_elementwise_assign::<FiniteField<2, 8, Polynomial<POLY>>>(&mut got, &b);
        for ((d, &x), &y) in got.iter().zip(&a).zip(&b) {
            let want = Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(x).mul(Elem::<
                FiniteField<2, 8, Polynomial<POLY>>,
            >::from_raw(
                y
            ));
            assert_eq!(*d, want.to_raw(), "GF8 elementwise assign len {len}");
        }
    }
}

#[test]
fn elementwise_assign_products_match_field_arithmetic() {
    every_gf8_field!(elementwise_assign_products_match_field_arithmetic_for_gf8);
}

#[test]
fn zero_and_one_coefficients_behave() {
    let len = 96;
    let src = noise(len, 0xf0);
    let original = noise(len, 0x0f);

    let mut buffer = original.clone();
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut buffer,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::ZERO,
        &src,
    );
    assert_eq!(buffer, original, "zero coefficient must be a no-op");

    let mut buffer = original.clone();
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut buffer,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE,
        &src,
    );
    let want: Vec<u8> = original.iter().zip(&src).map(|(a, b)| a ^ b).collect();
    assert_eq!(buffer, want, "unit coefficient must be plain XOR");

    let mut buffer = original.clone();
    ops::mul_assign::<Gf16>(&mut buffer, Elem::<Gf16>::ZERO);
    assert!(buffer.iter().all(|&b| b == 0), "scaling by zero must clear");
}

// ---------------------------------------------------------------------------
// Round trip: the reason this library exists
// ---------------------------------------------------------------------------

/// Encode with a Vandermonde-style parity matrix, then solve a 2x2 system to
/// recover two erased rows. Exercises scatter, matrix, gather, and scalar
/// inversion together, and fails loudly if any of them disagree.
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

#[test]
#[should_panic(expected = "mul_into_gather:")]
fn mul_into_gather_rejects_mismatched_source_count() {
    let mut dst = [0u8; 8];
    ops::mul_into_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(3),
        ],
        &[&[0u8; 8]],
    );
}

#[test]
#[should_panic(expected = "mul_into_gather:")]
fn mul_into_gather_rejects_wrong_source_length() {
    let mut dst = [0u8; 8];
    ops::mul_into_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2)],
        &[&[0u8; 7]],
    );
}

// ---------------------------------------------------------------------------
// Geometry validation
// ---------------------------------------------------------------------------

#[test]
#[should_panic]
fn mul_add_rejects_length_mismatch() {
    let mut dst = [0u8; 8];
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        &[0u8; 4],
    );
}

#[test]
#[should_panic]
fn gf16_rejects_odd_length() {
    let mut dst = [0u8; 7];
    ops::mul_add::<Gf16>(&mut dst, Elem::<Gf16>::from_raw(2), &[0u8; 7]);
}

#[test]
#[should_panic]
fn scatter_rejects_wrong_row_count() {
    let mut rows = [0u8; 30];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 4];
    ops::mul_add_scatter::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 8, &coeffs, &[0u8; 8]);
}

#[test]
#[should_panic]
fn matrix_rejects_wrong_coefficient_count() {
    let mut rows = [0u8; 32];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        4,
        &[(&coeffs, &[0u8; 8])],
    );
}

#[test]
#[should_panic(expected = "mul_into_matrix:")]
fn mul_into_matrix_rejects_wrong_coefficient_count() {
    let mut rows = [0u8; 32];
    let coeffs = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2];
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        4,
        &[(&coeffs, &[0u8; 8])],
    );
}

#[cfg(feature = "alloc")]
#[test]
#[should_panic]
fn mul_into_matrix_with_rejects_wrong_matrix_dimensions() {
    let mut rows = [0u8; 32];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
    );
    let sources = [&[0u8; 8][..], &[0u8; 8][..]];
    ops::mul_into_matrix_with::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows, 8, &matrix, &sources,
    );
}

#[test]
fn empty_buffers_are_no_ops() {
    let mut empty: [u8; 0] = [];
    ops::mul_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut empty,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(7),
        &[],
    );
    ops::mul_assign::<Gf16>(&mut empty, Elem::<Gf16>::from_raw(7));
    ops::mul_add_scatter::<FiniteField<2, 8, Polynomial<AES>>>(&mut empty, 0, &[], &[]);
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(&mut empty, 8, 0, &[]);
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(&mut empty, 8, 0, &[]);
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(&mut empty, &[], &[]);
}

#[test]
fn fan_paar_mul_add_matches_oracle_at_lane_boundaries() {
    fn check<F: FieldBuffer>(coeff: Elem<F>) {
        for lanes in [1, 15, 16, 17, 31, 32, 33] {
            let len = lanes * F::BYTES;
            let src = noise(len, 0x3591);
            let mut dst = noise(len, 0x5fa9);
            let mut want = dst.clone();
            oracle_mul_add::<F>(&mut want, coeff, &src);
            ops::mul_add::<F>(&mut dst, coeff, &src);
            assert_eq!(dst, want, "{}: {lanes} lanes", F::NAME);
        }
    }

    for coeff in [0, 1, 0xa5] {
        check::<FanPaar8Field>(Elem::<FanPaar8Field>::from_raw(coeff));
    }
    for coeff in [0, 1, 0xa55a] {
        check::<FanPaar16Field>(Elem::<FanPaar16Field>::from_raw(coeff));
    }
}

fn check_wide_field_ops<F: fgf::FieldBuffer>(coeffs: &[Elem<F>]) {
    let row_len = F::BYTES * 17;
    let src0 = noise(row_len, 0x3200 + u64::from(F::STORAGE_BITS));
    let src1 = noise(row_len, 0x6400 + u64::from(F::STORAGE_BITS));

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
        assert_eq!(F::decode(got), F::decode(a).mul(F::decode(b)));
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
fn tier3_field_public_ops_match_oracle() {
    check_wide_field_ops::<Gf32>(&[
        Elem::<Gf32>::ZERO,
        Elem::<Gf32>::ONE,
        Elem::<Gf32>::from_raw(0xdead_beef),
    ]);
    check_wide_field_ops::<Gf64>(&[
        Elem::<Gf64>::ZERO,
        Elem::<Gf64>::ONE,
        Elem::<Gf64>::from_raw(0x0123_4567_89ab_cdef),
    ]);
    check_wide_field_ops::<FanPaar8Field>(&[
        Elem::<FanPaar8Field>::ZERO,
        Elem::<FanPaar8Field>::ONE,
        Elem::<FanPaar8Field>::from_raw(0xa5),
    ]);
    check_wide_field_ops::<FanPaar16Field>(&[
        Elem::<FanPaar16Field>::ZERO,
        Elem::<FanPaar16Field>::ONE,
        Elem::<FanPaar16Field>::from_raw(0xa55a),
    ]);
    check_wide_field_ops::<FanPaar32Field>(&[
        Elem::<FanPaar32Field>::ZERO,
        Elem::<FanPaar32Field>::ONE,
        Elem::<FanPaar32Field>::from_raw(0xa55a_1234),
    ]);
    check_wide_field_ops::<FanPaar64Field>(&[
        Elem::<FanPaar64Field>::ZERO,
        Elem::<FanPaar64Field>::ONE,
        Elem::<FanPaar64Field>::from_raw(0xa55a_1234_dead_beef),
    ]);
}

#[test]
fn gf8_public_ops_match_oracle() {
    // The full public surface of each flat field at one representative
    // geometry: every multi-row shape against the oracle. The exhaustive
    // single-buffer sweeps live in the per-operation tests above.
    fn wide_ops<const POLY: u128>() {
        check_wide_field_ops::<FiniteField<2, 8, Polynomial<POLY>>>(&[
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::ZERO,
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::ONE,
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(0x53),
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(0xff),
            Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(0x02),
        ]);
    }
    every_gf8_field!(wide_ops);
}

// ---------------------------------------------------------------------------
// Prime fields GF(2^31 - 1) and GF(2^64 - 2^32 + 1)
// ---------------------------------------------------------------------------
// Byte lengths straddling the SSE (16 B) and AVX2 (32 B) lane boundaries plus
// odd element tails; Mersenne31 is 4-byte, Goldilocks 8-byte. Truncated under
// Miri to the same boundary cases (see `LENGTHS`).
#[cfg(not(miri))]
const M31_LENS: [usize; 12] = [0, 4, 8, 16, 20, 32, 36, 64, 68, 128, 256, 1020];
#[cfg(miri)]
const M31_LENS: [usize; 4] = [0, 4, 20, 36];
#[cfg(not(miri))]
const GLD_LENS: [usize; 11] = [0, 8, 16, 24, 32, 40, 64, 72, 128, 256, 1024];
#[cfg(miri)]
const GLD_LENS: [usize; 5] = [0, 8, 16, 24, 40];

fn oracle_add_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        let v = F::decode(d).add(F::decode(s));
        F::encode(d, v);
    }
}

fn oracle_sub_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        let v = F::decode(d).sub(F::decode(s));
        F::encode(d, v);
    }
}

fn oracle_mul_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        let v = F::decode(d).mul(coeff);
        F::encode(d, v);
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
        let v = F::decode(x).sub(F::decode(y));
        F::encode(d, v);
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

/// Canonicalize every lane of `buf` in place through the scalar field, giving
/// the canonical bytes the vector kernels must produce.
fn canon<F: FieldBuffer>(buf: &mut [u8]) {
    let zero = vec![0u8; buf.len()];
    oracle_add_assign::<F>(buf, &zero);
}

/// Exercise the full public operation surface for a prime field against the
/// scalar-field oracle, on whatever backend the host selected.
fn check_prime_ops<F: FieldBuffer>(lens: &[usize], coeffs: &[Elem<F>]) {
    for &len in lens {
        // Kernel arithmetic is contracted over canonical inputs; raw-lane
        // totality is covered by the scalar algebra suite.
        let mut src = noise(len, 0xa1);
        canon::<F>(&mut src);
        // Zero lanes across the source: the additive folds carry per-limb
        // zero shortcuts that random canonical bytes never trigger.
        for lane in src.chunks_exact_mut(F::BYTES).skip(1).step_by(3) {
            lane.fill(0);
        }
        let dst0 = {
            let mut b = noise(len, 0xb2);
            canon::<F>(&mut b);
            b
        };

        // add_assign / sub_assign and their round trip.
        {
            let mut got = dst0.clone();
            let mut want = dst0.clone();
            ops::add_assign::<F>(&mut got, &src);
            oracle_add_assign::<F>(&mut want, &src);
            assert_eq!(got, want, "add_assign len {len}");

            let mut got = dst0.clone();
            let mut want = dst0.clone();
            ops::sub_assign::<F>(&mut got, &src);
            oracle_sub_assign::<F>(&mut want, &src);
            assert_eq!(got, want, "sub_assign len {len}");

            let mut rt = dst0.clone();
            ops::add_assign::<F>(&mut rt, &src);
            ops::sub_assign::<F>(&mut rt, &src);
            assert_eq!(rt, dst0, "add then sub restores the addend len {len}");
        }

        // mul_elementwise: both operands vary per lane.
        {
            let mut b = noise(len, 0xc3);
            canon::<F>(&mut b);
            let mut got = vec![0u8; len];
            let mut want = vec![0u8; len];
            ops::mul_elementwise_into::<F>(&mut got, &src, &b);
            oracle_mul_elementwise::<F>(&mut want, &src, &b);
            assert_eq!(got, want, "mul_elementwise len {len}");
        }

        // mul_elementwise_assign: the destination is also the first operand.
        {
            let mut got = dst0.clone();
            ops::mul_elementwise_assign::<F>(&mut got, &src);
            let mut want = vec![0u8; len];
            oracle_mul_elementwise::<F>(&mut want, &dst0, &src);
            assert_eq!(got, want, "mul_elementwise_assign len {len}");
        }

        for &coeff in coeffs {
            let mut got = dst0.clone();
            let mut want = dst0.clone();
            ops::mul_add::<F>(&mut got, coeff, &src);
            oracle_mul_add::<F>(&mut want, coeff, &src);
            assert_eq!(got, want, "mul_add len {len} coeff {coeff:?}");

            let mut got = dst0.clone();
            let mut want = dst0.clone();
            ops::mul_assign::<F>(&mut got, coeff);
            oracle_mul_assign::<F>(&mut want, coeff);
            assert_eq!(got, want, "mul_assign len {len} coeff {coeff:?}");

            let mut got = dst0.clone();
            let mut want = src.clone();
            ops::mul_into::<F>(&mut got, coeff, &src);
            oracle_mul_assign::<F>(&mut want, coeff);
            assert_eq!(got, want, "mul_into len {len} coeff {coeff:?}");
            let mut got = dst0.clone();
            ops::add_assign_scalar::<F>(&mut got, coeff);
            let mut want = dst0.clone();
            oracle_add_scalar::<F>(&mut want, coeff);
            assert_eq!(got, want, "add_assign_scalar len {len} coeff {coeff:?}");

            let mut got = dst0.clone();
            ops::sub_assign_scalar::<F>(&mut got, coeff);
            let mut want = dst0.clone();
            oracle_sub_scalar::<F>(&mut want, coeff);
            assert_eq!(got, want, "sub_assign_scalar len {len} coeff {coeff:?}");
        }
    }
}

/// Gather/scatter/matrix and an erasure round trip for a prime field.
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

/// Recover a lost symbol over GF(p): a subtraction the binary fields never do.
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

fn m31(v: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(v)
}
fn gld(v: u64) -> Elem<Goldilocks> {
    Elem::<Goldilocks>::from_raw(v)
}

#[test]
fn mersenne31_public_ops_match_oracle() {
    // Under Miri only the contract-sensitive representatives run: the zero/one
    // short-circuits, one ordinary value, and the non-canonical
    // representatives that exercise the reduction path.
    #[cfg(not(miri))]
    let coeffs = [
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
    let coeffs = [
        m31(0),
        m31(1),
        m31(0x5555_5555),
        m31(0xFFFF_FFFF), // non-canonical one
    ];
    check_prime_ops::<Mersenne31>(&M31_LENS, &coeffs);
    #[cfg(not(miri))]
    let shape_coeffs = &coeffs[1..6];
    #[cfg(miri)]
    let shape_coeffs = &coeffs[1..3];
    check_prime_shapes::<Mersenne31>(64, shape_coeffs);
    check_prime_shapes::<Mersenne31>(20, shape_coeffs);
    check_prime_recovery::<Mersenne31>(64, m31(3), m31(0x1234_5678));
}

fn qm(re: u32, im: u32) -> Elem<QuadMersenne31> {
    Elem::<QuadMersenne31>::from_raw([re, im])
}

/// 8-byte element lengths straddling the SSE (16 B = 2 elements) and AVX2
/// (32 B = 4 elements) lane boundaries plus odd-element tails. Truncated
/// under Miri to the same boundary cases (see `LENGTHS`).
#[cfg(not(miri))]
const QM_LENS: [usize; 12] = [0, 8, 16, 24, 32, 40, 64, 72, 128, 256, 512, 1016];
#[cfg(miri)]
const QM_LENS: [usize; 5] = [0, 8, 16, 24, 40];

#[test]
fn quad_mersenne31_public_ops_match_oracle() {
    let coeffs = [
        qm(0, 0),
        qm(1, 0),
        qm(0, 1), // i
        qm(2, 7),
        qm(0x5555_5555, 0x1234_5678),
        qm(0x7FFF_FFFE, 0x7FFF_FFFF), // non-canonical zero in im
        qm(0xFFFF_FFFF, 0x8000_0000), // non-canonical limbs
    ];
    check_prime_ops::<QuadMersenne31>(&QM_LENS, &coeffs);
    check_prime_shapes::<QuadMersenne31>(64, &coeffs[1..6]);
    check_prime_shapes::<QuadMersenne31>(24, &coeffs[1..6]);
    // Recovery needs two independent coefficients with a nonzero determinant;
    // (3+i) and (5+2i) qualify.
    check_prime_recovery::<QuadMersenne31>(64, qm(3, 1), qm(5, 2));
}

/// In-place elementwise multiply and broadcast scalar add/sub for a binary
/// or wide field, at whole-vector, mixed-tail, and tail-only element counts.
fn check_assign_and_broadcast_scalar<F: FieldBuffer>(lens: &[usize], values: &[Elem<F>]) {
    for &n in lens {
        let len = n * F::BYTES;
        let a = noise(len, 0x7100 + u64::from(F::STORAGE_BITS));
        let b = noise(len, 0x7200 + u64::from(F::STORAGE_BITS));

        let mut got = a.clone();
        ops::mul_elementwise_assign::<F>(&mut got, &b);
        let mut want = vec![0u8; len];
        oracle_mul_elementwise::<F>(&mut want, &a, &b);
        assert_eq!(got, want, "{} mul_elementwise_assign {n} elements", F::NAME);

        for &v in values {
            let mut got = a.clone();
            ops::add_assign_scalar::<F>(&mut got, v);
            let mut want = a.clone();
            oracle_add_scalar::<F>(&mut want, v);
            assert_eq!(got, want, "{} add_assign_scalar {n} elements", F::NAME);

            let mut got = a.clone();
            ops::sub_assign_scalar::<F>(&mut got, v);
            let mut want = a.clone();
            oracle_sub_scalar::<F>(&mut want, v);
            assert_eq!(got, want, "{} sub_assign_scalar {n} elements", F::NAME);
        }
    }
}

/// Every field without a hand-written prime dispatch: whole-vector (3),
/// mixed-tail (257), and tail-only (1024) element counts, plus zero and one
/// broadcast values.
#[test]
fn binary_and_wide_field_assign_scalar_ops_match_oracle() {
    const ELEMS: [usize; 3] = [3, 257, 1024];
    check_assign_and_broadcast_scalar::<FiniteField<2, 8, Polynomial<AES>>>(
        &ELEMS,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x53),
        ],
    );
    check_assign_and_broadcast_scalar::<FiniteField<2, 8, Polynomial<RS>>>(
        &ELEMS,
        &[
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0),
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0x53),
        ],
    );
    check_assign_and_broadcast_scalar::<Gf16>(
        &ELEMS,
        &[
            Elem::<Gf16>::from_raw(0),
            Elem::<Gf16>::from_raw(1),
            Elem::<Gf16>::from_raw(0x53a7),
        ],
    );
    check_assign_and_broadcast_scalar::<Gf32>(
        &ELEMS,
        &[
            Elem::<Gf32>::from_raw(0),
            Elem::<Gf32>::from_raw(1),
            Elem::<Gf32>::from_raw(0xdead_beef),
        ],
    );
    check_assign_and_broadcast_scalar::<Gf64>(
        &ELEMS,
        &[
            Elem::<Gf64>::from_raw(0),
            Elem::<Gf64>::from_raw(1),
            Elem::<Gf64>::from_raw(0x0123_4567_89ab_cdef),
        ],
    );
    check_assign_and_broadcast_scalar::<FanPaar8Field>(
        &ELEMS,
        &[
            Elem::<FanPaar8Field>::from_raw(0),
            Elem::<FanPaar8Field>::from_raw(1),
            Elem::<FanPaar8Field>::from_raw(0xa5),
        ],
    );
    check_assign_and_broadcast_scalar::<FanPaar16Field>(
        &ELEMS,
        &[
            Elem::<FanPaar16Field>::from_raw(0),
            Elem::<FanPaar16Field>::from_raw(1),
            Elem::<FanPaar16Field>::from_raw(0xa55a),
        ],
    );
    check_assign_and_broadcast_scalar::<FanPaar32Field>(
        &ELEMS,
        &[
            Elem::<FanPaar32Field>::from_raw(0),
            Elem::<FanPaar32Field>::from_raw(1),
            Elem::<FanPaar32Field>::from_raw(0xa55a_1234),
        ],
    );
    check_assign_and_broadcast_scalar::<FanPaar64Field>(
        &ELEMS,
        &[
            Elem::<FanPaar64Field>::from_raw(0),
            Elem::<FanPaar64Field>::from_raw(1),
            Elem::<FanPaar64Field>::from_raw(0xa55a_1234_dead_beef),
        ],
    );
    check_assign_and_broadcast_scalar::<Flat16>(
        &ELEMS,
        &[
            Elem::<Flat16>::from_raw(0),
            Elem::<Flat16>::from_raw(1),
            Elem::<Flat16>::from_raw(0xA55A),
        ],
    );
    check_assign_and_broadcast_scalar::<Flat32>(
        &ELEMS,
        &[
            Elem::<Flat32>::from_raw(0),
            Elem::<Flat32>::from_raw(1),
            Elem::<Flat32>::from_raw(0xA55A_1234),
        ],
    );
    check_assign_and_broadcast_scalar::<Flat64>(
        &ELEMS,
        &[
            Elem::<Flat64>::from_raw(0),
            Elem::<Flat64>::from_raw(1),
            Elem::<Flat64>::from_raw(0xa55a_1234_dead_beef),
        ],
    );
}

/// Broadcast add/sub must equal filling a broadcast buffer with the value
/// and folding it through `add_assign`/`sub_assign` — the definitional
/// identity — at byte lengths straddling the 16- and 32-byte lane
/// boundaries of the vector broadcast kernels.
fn check_broadcast_scalar_matches_filled_add<F: FieldBuffer>(lens: &[usize], values: &[Elem<F>]) {
    for &len in lens {
        let base = noise(len, 0x7400 + u64::from(F::STORAGE_BITS));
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
            assert_eq!(got, want, "{} add_assign_scalar at {len} bytes", F::NAME);

            let mut got = base.clone();
            ops::sub_assign_scalar::<F>(&mut got, v);
            let mut want = base.clone();
            ops::sub_assign::<F>(&mut want, &broadcast);
            assert_eq!(got, want, "{} sub_assign_scalar at {len} bytes", F::NAME);
        }
    }
}

/// Byte lengths straddling the 16- and 32-byte lane boundaries of the
/// broadcast kernels: below one lane, exactly one, one plus a byte, one
/// below, a 32-byte block plus a 16-byte block plus a tail, and the
/// body-plus-tail compound. The GF(2^16) lengths stay even and land on the
/// same boundaries.
#[test]
fn binary_broadcast_scalar_matches_filled_add_assign() {
    check_broadcast_scalar_matches_filled_add::<FiniteField<2, 8, Polynomial<AES>>>(
        &[1, 15, 16, 17, 31, 32, 33, 49, 257],
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x53),
        ],
    );
    check_broadcast_scalar_matches_filled_add::<FiniteField<2, 8, Polynomial<RS>>>(
        &[1, 15, 16, 17, 31, 32, 33, 49, 257],
        &[
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0),
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0x53),
        ],
    );
    check_broadcast_scalar_matches_filled_add::<Gf16>(
        &[2, 14, 16, 18, 30, 32, 34, 50, 258],
        &[
            Elem::<Gf16>::from_raw(0),
            Elem::<Gf16>::from_raw(1),
            Elem::<Gf16>::from_raw(0x53a7),
        ],
    );
    check_broadcast_scalar_matches_filled_add::<Flat12>(
        &[2, 14, 16, 18, 30, 32, 34, 50, 258],
        &[
            Elem::<Flat12>::from_raw(0),
            Elem::<Flat12>::from_raw(1),
            Elem::<Flat12>::from_raw(0x53A),
        ],
    );
    check_broadcast_scalar_matches_filled_add::<Flat13>(
        &[2, 14, 16, 18, 30, 32, 34, 50, 258],
        &[
            Elem::<Flat13>::from_raw(0),
            Elem::<Flat13>::from_raw(1),
            Elem::<Flat13>::from_raw(0x1A5B),
        ],
    );
    check_broadcast_scalar_matches_filled_add::<Flat24>(
        &[4, 16, 20, 32, 36, 48, 52, 64, 260],
        &[
            Elem::<Flat24>::from_raw(0),
            Elem::<Flat24>::from_raw(1),
            Elem::<Flat24>::from_raw(0x00A5_5A12),
        ],
    );
    check_broadcast_scalar_matches_filled_add::<Flat64>(
        &[8, 16, 24, 32, 40, 48, 56, 64, 264],
        &[
            Elem::<Flat64>::from_raw(0),
            Elem::<Flat64>::from_raw(1),
            Elem::<Flat64>::from_raw(0xa55a_1234_dead_beef),
        ],
    );
}

#[test]
fn assign_scalar_empty_buffers_are_no_ops() {
    let mut empty: [u8; 0] = [];
    ops::mul_elementwise_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut empty, &[]);
    ops::add_assign_scalar::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut empty,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(7),
    );
    ops::sub_assign_scalar::<Gf16>(&mut empty, Elem::<Gf16>::from_raw(7));
    ops::mul_elementwise_assign::<Goldilocks>(&mut empty, &[]);
    ops::add_assign_scalar::<Mersenne31>(&mut empty, m31(0));
}

#[test]
#[should_panic(expected = "mul_elementwise_assign:")]
fn mul_elementwise_assign_rejects_length_mismatch() {
    ops::mul_elementwise_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut [0u8; 8], &[0u8; 7]);
}

#[test]
#[should_panic(expected = "add_assign_scalar:")]
fn add_assign_scalar_rejects_partial_trailing_element() {
    ops::add_assign_scalar::<Goldilocks>(&mut [0u8; 6], gld(1));
}

/// Ignored under Miri: the modular-fold path duplicates Mersenne31's with a
/// wider lane, so ordinary tests carry the arithmetic coverage.
#[cfg_attr(miri, ignore)]
#[test]
fn goldilocks_public_ops_match_oracle() {
    let coeffs = [
        gld(0),
        gld(1),
        gld(2),
        gld(7),
        gld(0x5555_5555_5555_5555),
        gld(0xFFFF_FFFF_0000_0000),
        gld(0xFFFF_FFFF_0000_0001), // non-canonical zero
        gld(u64::MAX),              // non-canonical
    ];
    check_prime_ops::<Goldilocks>(&GLD_LENS, &coeffs);
    check_prime_shapes::<Goldilocks>(64, &coeffs[1..6]);
    check_prime_shapes::<Goldilocks>(24, &coeffs[1..6]);
    check_prime_recovery::<Goldilocks>(64, gld(3), gld(0x1234_5678_9abc_def0));
}

/// `sub_into` over one field: the field-definition difference with a dirty
/// destination overwritten, at whole-vector, mixed-tail, and tail-only
/// element counts.
fn check_sub_into<F: FieldBuffer>(lens: &[usize]) {
    for &n in lens {
        let len = n * F::BYTES;
        // Canonical fixtures: a padded binary lane's padding bits pass
        // through the XOR unchanged, exactly as in `sub_assign`, so both
        // operands canonicalize before the field difference is taken.
        let mut a = noise(len, 0x7a00 + u64::from(F::STORAGE_BITS));
        let mut b = noise(len, 0x7b00 + u64::from(F::STORAGE_BITS));
        ops::canonicalize_assign::<F>(&mut a);
        ops::canonicalize_assign::<F>(&mut b);

        let mut got = vec![0xAAu8; len];
        ops::sub_into::<F>(&mut got, &a, &b);
        let mut want = vec![0u8; len];
        oracle_sub_into::<F>(&mut want, &a, &b);
        assert_eq!(
            got,
            want,
            "{} sub_into overwrites a dirty dst at {n} elements",
            F::NAME
        );
    }
}

#[test]
fn sub_into_matches_field_difference_on_every_field() {
    // Element counts straddling every SIMD lane boundary and tail width:
    // 8 u32 lanes (Mersenne31, residue u32), 4 u64 lanes (Goldilocks),
    // 2 QuadMersenne31 limbs, plus the odd tails in between.
    const LENS: [usize; 12] = [0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 100];
    check_sub_into::<FiniteField<2, 8, Polynomial<AES>>>(&LENS);
    check_sub_into::<Gf16>(&LENS);
    check_sub_into::<FanPaar16Field>(&LENS);
    check_sub_into::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(&LENS);
    check_sub_into::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(&LENS);
    check_sub_into::<Flat24>(&LENS);
    check_sub_into::<Flat64>(&LENS);
    check_sub_into::<Mersenne31>(&LENS);
    check_sub_into::<Goldilocks>(&LENS);
    check_sub_into::<QuadMersenne31>(&LENS);
    check_sub_into::<ResidueU8>(&LENS);
    check_sub_into::<ResidueU16>(&LENS);
    check_sub_into::<ResidueU32>(&LENS);
    check_sub_into::<ResidueU64>(&LENS);
}

/// Non-canonical raw prime lanes canonicalize on output, exactly as the
/// portable decode-reduce load does.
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

#[test]
fn sub_into_accepts_empty_buffers() {
    ops::sub_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut [], &[], &[]);
    ops::sub_into::<Mersenne31>(&mut [], &[], &[]);
    ops::sub_into::<ResidueU64>(&mut [], &[], &[]);
}

#[test]
#[should_panic(expected = "sub_into:")]
fn sub_into_rejects_length_mismatch_in_a() {
    ops::sub_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut [0u8; 8], &[0u8; 7], &[0u8; 8]);
}

#[test]
#[should_panic(expected = "sub_into:")]
fn sub_into_rejects_length_mismatch_in_b() {
    ops::sub_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut [0u8; 8], &[0u8; 8], &[0u8; 9]);
}

#[test]
#[should_panic(expected = "sub_into:")]
fn sub_into_rejects_partial_trailing_element() {
    ops::sub_into::<Goldilocks>(&mut [0u8; 6], &[0u8; 6], &[0u8; 6]);
}

// ---------------------------------------------------------------------------
// Backend queries and prepared-coefficient plumbing
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "alloc")]
fn prepared_collections_report_their_contents() {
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
    assert_eq!(matrix.get_at(1, 2).map(|c| c.value()), Some(coeffs[0]));
    assert!(matrix.get_at(0, 3).is_none(), "output out of bounds");
}

/// Clones own their prepared tables: each keeps multiplying by its value
/// after the original is dropped, exactly as the one-shot operation does.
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
    assert_eq!(
        (matrix.source_count(), matrix.output_count()),
        (2, 2),
        "cloned CoeffMatrix shape"
    );
    let mut got = noise(row_len * 2, 0x3a5);
    let mut want = got.clone();
    ops::mul_add_matrix_with(&mut got, row_len, &matrix, &src_refs);
    let terms = [(&values[..2], src_refs[0]), (&values[2..], src_refs[1])];
    ops::mul_add_matrix::<Gf16>(&mut want, row_len, 2, &terms);
    assert_eq!(got, want, "cloned CoeffMatrix");
}

/// A zero-output matrix still answers every in-bounds source with a view,
/// and that view is empty.
#[test]
#[cfg(feature = "alloc")]
fn zero_output_matrix_sources_are_empty_views() {
    let matrix = ops::CoeffMatrix::<Gf16>::from_source_major(3, 0, &[]);
    assert!(matrix.is_empty());
    for source in 0..3 {
        let view = matrix.source(source).expect("source in bounds");
        assert!(view.is_empty(), "source {source}");
        assert_eq!(view.len(), 0);
        assert!(view.get(0).is_none());
    }
    assert!(matrix.source(3).is_none());

    let matrix =
        ops::CoeffMatrix::<Gf16>::from_source_major(1, 2, &[Elem::<Gf16>::ONE, Elem::<Gf16>::ZERO]);
    let view = matrix.source(0).expect("source in bounds");
    assert!(!view.is_empty());
    assert_eq!(view.len(), 2);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic]
fn coeff_matrix_rejects_wrong_coefficient_count() {
    let _ = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        2,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 3],
    );
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "CoeffMatrix::from_source_major:")]
fn coeff_matrix_rejects_overflowing_dimensions() {
    let _ = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        usize::MAX,
        2,
        &[],
    );
}

// ---------------------------------------------------------------------------
// Geometry validation and degenerate inputs
// ---------------------------------------------------------------------------

#[test]
#[cfg(feature = "alloc")]
fn zero_and_empty_inputs_are_well_defined() {
    // All-zero coefficient vectors skip the kernel entirely and leave the
    // destination untouched (or zeroed, for the overwrite shapes).
    let srcs: Vec<Vec<u8>> = [noise(8, 0x31), noise(8, 0x32)].to_vec();
    let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
    let zero_vector = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0); 2],
    );

    let mut rows = noise(16, 0x33);
    let before = rows.clone();
    ops::mul_add_scatter_with(&mut rows, 8, zero_vector.as_ref(), &srcs[0]);
    assert_eq!(rows, before, "all-zero scatter vector is a no-op");

    let mut dst = noise(8, 0x34);
    let before = dst.clone();
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0),
        ],
        &refs,
    );
    assert_eq!(dst, before, "all-zero gather is a no-op");
    ops::mul_add_gather_with(&mut dst, zero_vector.as_ref(), &refs);
    assert_eq!(dst, before, "all-zero gather vector is a no-op");

    // Overwrite shapes zero the destination instead.
    let mut dst = noise(8, 0x35);
    ops::mul_into_gather_with(&mut dst, zero_vector.as_ref(), &refs);
    assert_eq!(dst, vec![0; 8], "all-zero dot product vector fills zero");

    // Empty inputs.
    let mut dst = noise(8, 0x36);
    let empty_vector = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(&[]);
    ops::mul_into_gather_with(&mut dst, empty_vector.as_ref(), &[]);
    assert_eq!(dst, vec![0; 8], "empty vector fills zero");

    let mut rows = noise(16, 0x37);
    let before = rows.clone();
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 8, 2, &[]);
    assert_eq!(rows, before, "no terms is a no-op");
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 8, 0, &[(&[], &srcs[0])]);
    assert_eq!(rows, before, "zero rows is a no-op");
    ops::mul_add_matrix_with(
        &mut rows,
        8,
        &ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(1, 0, &[]),
        &[&srcs[0]],
    );
    assert_eq!(rows, before, "zero-output matrix is a no-op");
    ops::mul_add_matrix_with(
        &mut rows,
        8,
        &ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(rows, before, "empty-source matrix is a no-op");

    let mut overwritten = vec![1u8; 16];
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut overwritten,
        8,
        0,
        &[(&[], &srcs[0])],
    );
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(&mut overwritten, 8, 2, &[]);
    assert_eq!(overwritten, vec![0; 16], "empty terms zero the rows");
    ops::mul_into_matrix_with(
        &mut overwritten,
        8,
        &ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(0, 0, &[]),
        &[],
    );
    assert_eq!(overwritten, vec![0; 16], "zero-row matrix keeps bytes");
    let mut seeded = vec![1u8; 16];
    ops::mul_into_matrix_with(
        &mut seeded,
        8,
        &ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(seeded, vec![0; 16], "empty-source matrix zeros the rows");

    // Scattered reconstruction with nothing to do.
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 8, &[0, 8], &[]);
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        &[],
        &[(&[], &srcs[0])],
    );
    ops::mul_add_matrix_at_with(
        &mut rows,
        8,
        &[0, 8],
        &ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(0, 2, &[]),
        &[],
    );
    assert_eq!(rows, before, "empty-source scattered matrix is a no-op");

    // Scattered overwrite with no terms zeros the named rows and leaves the
    // gaps alone.
    let mut frame = noise(24, 0x38);
    let gap = frame[8..16].to_vec();
    ops::mul_into_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(&mut frame, 8, &[0, 16], &[]);
    assert_eq!(&frame[0..8], &[0; 8], "empty terms zero named row 0");
    assert_eq!(&frame[16..24], &[0; 8], "empty terms zero named row 1");
    assert_eq!(&frame[8..16], gap.as_slice(), "empty terms leave the gap");
    let mut planned = noise(24, 0x39);
    let frame_gap = planned[8..16].to_vec();
    ops::mul_into_matrix_at_with(
        &mut planned,
        8,
        &[0, 16],
        &ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(0, 2, &[]),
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

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_add_scatter_with:")]
fn scatter_with_rejects_short_rows_buffer() {
    let coeffs = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
    );
    let mut rows = vec![0u8; 8];
    ops::mul_add_scatter_with(&mut rows, 8, coeffs.as_ref(), &[0u8; 8]);
}

#[test]
#[should_panic(expected = "mul_add_gather:")]
fn gather_rejects_coefficient_count_mismatch() {
    let src = [0u8; 8];
    let mut dst = vec![0u8; 8];
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        ],
        &[&src],
    );
}

#[test]
#[should_panic(expected = "mul_add_gather:")]
fn gather_rejects_source_length_mismatch() {
    let src = [0u8; 7];
    let mut dst = vec![0u8; 8];
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1)],
        &[&src],
    );
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_add_gather_with:")]
fn gather_with_rejects_vector_source_mismatch() {
    let src = [0u8; 8];
    let mut dst = vec![0u8; 8];
    let coeffs = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(&[
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
    ]);
    ops::mul_add_gather_with(&mut dst, coeffs.as_ref(), &[&src]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_add_gather_with:")]
fn gather_with_rejects_source_length_mismatch() {
    let src = [0u8; 7];
    let mut dst = vec![0u8; 8];
    let coeffs = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(&[Elem::<
        FiniteField<2, 8, Polynomial<AES>>,
    >::from_raw(1)]);
    ops::mul_add_gather_with(&mut dst, coeffs.as_ref(), &[&src]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_gather_with:")]
fn mul_into_gather_with_rejects_vector_source_mismatch() {
    let src = [0u8; 8];
    let mut dst = vec![0u8; 8];
    let coeffs = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(&[
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
    ]);
    ops::mul_into_gather_with(&mut dst, coeffs.as_ref(), &[&src]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_gather_with:")]
fn mul_into_gather_with_rejects_source_length_mismatch() {
    let srcs = [vec![0u8; 8], vec![0u8; 9]];
    let mut dst = vec![0u8; 8];
    let coeffs = ops::CoeffVec::<FiniteField<2, 8, Polynomial<AES>>>::new(&[
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
    ]);
    ops::mul_into_gather_with(
        &mut dst,
        coeffs.as_ref(),
        &[srcs[0].as_slice(), srcs[1].as_slice()],
    );
}

#[test]
#[should_panic(expected = "mul_add_matrix:")]
fn matrix_rejects_short_rows_buffer() {
    let mut rows = vec![0u8; 8];
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        2,
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
            &[0u8; 8],
        )],
    );
}

#[test]
#[should_panic(expected = "mul_add_matrix:")]
fn matrix_rejects_term_coefficient_count() {
    let mut rows = vec![0u8; 16];
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        2,
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1)],
            &[0u8; 8],
        )],
    );
}

#[test]
#[should_panic(expected = "mul_add_matrix:")]
fn matrix_rejects_source_length_mismatch() {
    let mut rows = vec![0u8; 16];
    ops::mul_add_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        2,
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
            &[0u8; 7],
        )],
    );
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_add_matrix_with:")]
fn matrix_with_rejects_short_rows_buffer() {
    let mut rows = vec![0u8; 8];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        ],
    );
    ops::mul_add_matrix_with(&mut rows, 8, &matrix, &[&[0u8; 8]]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic]
fn matrix_with_rejects_dimension_mismatch() {
    let mut rows = vec![0u8; 16];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        2,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 4],
    );
    ops::mul_add_matrix_with(&mut rows, 8, &matrix, &[&[0u8; 8]]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_add_matrix_with:")]
fn matrix_with_rejects_source_length_mismatch() {
    let mut rows = vec![0u8; 16];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        ],
    );
    ops::mul_add_matrix_with(&mut rows, 8, &matrix, &[&[0u8; 7]]);
}

#[test]
#[should_panic(expected = "mul_into_matrix:")]
fn mul_into_matrix_rejects_short_rows_buffer() {
    let mut rows = vec![0u8; 8];
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        2,
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
            &[0u8; 8],
        )],
    );
}

#[test]
#[should_panic(expected = "mul_into_matrix:")]
fn mul_into_matrix_rejects_term_coefficient_count() {
    let mut rows = vec![0u8; 16];
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        2,
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1)],
            &[0u8; 8],
        )],
    );
}

#[test]
#[should_panic(expected = "mul_into_matrix:")]
fn mul_into_matrix_rejects_source_length_mismatch() {
    let mut rows = vec![0u8; 16];
    ops::mul_into_matrix::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        8,
        2,
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
            &[0u8; 7],
        )],
    );
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_matrix_with:")]
fn mul_into_matrix_with_rejects_short_rows_buffer() {
    let mut rows = vec![0u8; 8];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        ],
    );
    ops::mul_into_matrix_with(&mut rows, 8, &matrix, &[&[0u8; 8]]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic]
fn mul_into_matrix_with_rejects_dimension_mismatch() {
    let mut rows = vec![0u8; 16];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        3,
        2,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 6],
    );
    ops::mul_into_matrix_with(&mut rows, 8, &matrix, &[&[0u8; 8]]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_matrix_with:")]
fn mul_into_matrix_with_rejects_source_length_mismatch() {
    let mut rows = vec![0u8; 16];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Polynomial<AES>>>::from_source_major(
        1,
        2,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
        ],
    );
    ops::mul_into_matrix_with(&mut rows, 8, &matrix, &[&[0u8; 7]]);
}

#[test]
#[should_panic]
fn scattered_rejects_out_of_bounds_row() {
    let mut dst = vec![0u8; 12];
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        8,
        &[0, 8],
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
            &[0u8; 8],
        )],
    );
}

#[test]
#[should_panic]
fn scattered_rejects_misaligned_row_start() {
    let mut dst = vec![0u8; 32];
    ops::mul_add_matrix_at::<Gf16>(
        &mut dst,
        8,
        &[0, 13],
        &[(&[Elem::<Gf16>::from_raw(1); 2], &[0u8; 8])],
    );
}

#[test]
#[should_panic(expected = "mul_add_matrix_at:")]
fn scattered_rejects_term_coefficient_count() {
    let mut dst = vec![0u8; 16];
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        8,
        &[0, 8],
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1)],
            &[0u8; 8],
        )],
    );
}

#[test]
#[should_panic(expected = "mul_add_matrix_at:")]
fn scattered_rejects_source_length_mismatch() {
    let mut dst = vec![0u8; 16];
    ops::mul_add_matrix_at::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        8,
        &[0, 8],
        &[(
            &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1); 2],
            &[0u8; 7],
        )],
    );
}

#[test]
#[should_panic(expected = "mul_elementwise_into:")]
fn elementwise_rejects_first_operand_mismatch() {
    let mut dst = vec![0u8; 8];
    ops::mul_elementwise_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[0u8; 7], &[0u8; 8]);
}

#[test]
#[should_panic(expected = "mul_elementwise_into:")]
fn elementwise_rejects_second_operand_mismatch() {
    let mut dst = vec![0u8; 8];
    ops::mul_elementwise_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[0u8; 8], &[0u8; 9]);
}

#[test]
#[should_panic(expected = "pack:")]
fn pack_rejects_destination_mismatch() {
    let mut dst = [0u8; 2];
    ops::pack::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2),
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(3),
        ],
    );
}

#[test]
#[should_panic(expected = "unpack:")]
fn unpack_rejects_source_mismatch() {
    let mut dst = [Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0); 3];
    ops::unpack::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[0u8; 2]);
}

#[cfg(not(miri))]
#[test]
fn gf8_reed_solomon_large_buffer_mul_assign_matches_oracle() {
    // Past 64 KiB the GFNI in-place scale takes its shuffle variant
    // (3.0.2 record: <https://github.com/nanithefkuc/fgf/blob/v3.0.2/benchmarks/v3/gf8.md>);
    // hold both sides of the crossover to the oracle.
    for len in [65_536 - 8, 65_536 + 7] {
        let mut got = noise(len, 0x62);
        let mut want = got.clone();
        ops::mul_assign::<FiniteField<2, 8, Polynomial<RS>>>(
            &mut got,
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0x53),
        );
        oracle_mul_assign::<FiniteField<2, 8, Polynomial<RS>>>(
            &mut want,
            Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0x53),
        );
        assert_eq!(got, want, "in-place scale at {len} bytes");
    }
}

// ---------------------------------------------------------------------------
// Prepared-coefficient operations match their one-shot forms
// ---------------------------------------------------------------------------

/// Every `_with` shape must produce byte-identical results to the one-shot
/// operation over the same coefficients, for a representative of each kernel
/// family: the flat byte fields (`FiniteField<2, 8, Polynomial<AES>>`, `FiniteField<2, 8, Polynomial<RS>>`), tower
/// (`Gf16`), scalar-defaulted wider towers (`Gf32`), Fan–Paar, and the prime
/// fields.
#[test]
#[cfg(feature = "alloc")]
fn prepared_variants_match_one_shot_operations() {
    fn run<F: FieldBuffer>(srcs: Vec<Vec<u8>>, coeffs: Vec<Elem<F>>) {
        const ELEMS: usize = 8;
        let row_len = ELEMS * F::BYTES;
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

        // Single-coefficient prepared forms, through both `Coeff` and a
        // borrowed `CoeffRef` from a vector.
        let mut one_shot = fresh(0xa4);
        let mut from_coeff = one_shot.clone();
        let mut from_coeff_ref = one_shot.clone();
        ops::mul_add::<F>(&mut one_shot, c2, &srcs[1]);
        ops::mul_add_with::<F>(&mut from_coeff, &ops::Coeff::new(c2), &srcs[1]);
        let borrowed = vector.get(2).expect("three coefficients");
        ops::mul_add_with::<F>(&mut from_coeff_ref, &borrowed, &srcs[1]);
        assert_eq!(one_shot, from_coeff, "mul_add_with through Coeff");
        assert_eq!(one_shot, from_coeff_ref, "mul_add_with through CoeffRef");

        let mut one_shot = fresh(0xa5);
        let mut planned = one_shot.clone();
        ops::mul_into::<F>(&mut one_shot, c1, &srcs[0]);
        ops::mul_into_with::<F>(&mut planned, &ops::Coeff::new(c1), &srcs[0]);
        assert_eq!(one_shot, planned, "mul_into_with");

        let mut one_shot = fresh(0xa6);
        let mut planned = one_shot.clone();
        ops::mul_assign::<F>(&mut one_shot, c1);
        ops::mul_assign_with::<F>(&mut planned, &ops::Coeff::new(c1));
        assert_eq!(one_shot, planned, "mul_assign_with");
        let _ = c0;
    }

    macro_rules! check {
        ($field:ty, $($coeff:expr),+ $(,)?) => {{
            let row_len = 8 * <$field as FieldBuffer>::BYTES;
            let srcs: Vec<Vec<u8>> = (0..3).map(|i| noise(row_len, 0x90 + i)).collect();
            run::<$field>(srcs, vec![$($coeff),+]);
        }};
    }
    check!(
        FiniteField<2, 8, Polynomial<AES>>,
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x8d)
    );
    check!(
        FiniteField<2, 8, Polynomial<RS>>,
        Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0),
        Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(1),
        Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(0x53)
    );
    check!(
        Gf16,
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(1),
        Elem::<Gf16>::from_raw(0x0a5a)
    );
    check!(
        Gf32,
        Elem::<Gf32>::from_raw(0),
        Elem::<Gf32>::from_raw(1),
        Elem::<Gf32>::from_raw(0x0a5a_1234)
    );
    check!(
        Gf64,
        Elem::<Gf64>::from_raw(0),
        Elem::<Gf64>::from_raw(1),
        Elem::<Gf64>::from_raw(0x0a5a_1234_dead_beef)
    );
    check!(
        FanPaar8Field,
        Elem::<FanPaar8Field>::from_raw(0),
        Elem::<FanPaar8Field>::from_raw(1),
        Elem::<FanPaar8Field>::from_raw(0x8d)
    );
    check!(
        FanPaar16Field,
        Elem::<FanPaar16Field>::from_raw(0),
        Elem::<FanPaar16Field>::from_raw(1),
        Elem::<FanPaar16Field>::from_raw(0xa55a)
    );
    check!(
        FanPaar32Field,
        Elem::<FanPaar32Field>::from_raw(0),
        Elem::<FanPaar32Field>::from_raw(1),
        Elem::<FanPaar32Field>::from_raw(0xa55a_1234)
    );
    check!(
        FanPaar64Field,
        Elem::<FanPaar64Field>::from_raw(0),
        Elem::<FanPaar64Field>::from_raw(1),
        Elem::<FanPaar64Field>::from_raw(0xa55a_1234_dead_beef)
    );
    check!(
        Mersenne31,
        Elem::<Mersenne31>::from_raw(0),
        Elem::<Mersenne31>::from_raw(1),
        Elem::<Mersenne31>::from_raw(0x1234_5678)
    );
    check!(
        Goldilocks,
        Elem::<Goldilocks>::from_raw(0),
        Elem::<Goldilocks>::from_raw(1),
        Elem::<Goldilocks>::from_raw(0x1234_5678_9abc_def0)
    );
    check!(
        QuadMersenne31,
        Elem::<QuadMersenne31>::from_raw([0, 0]),
        Elem::<QuadMersenne31>::from_raw([1, 0]),
        Elem::<QuadMersenne31>::from_raw([0x1234_5678, 0x9abc_def0])
    );
}

/// A `CoeffMatrix::source` view drives `mul_add_scatter_with` directly: one
/// source's coefficients leave the matrix as the exact borrowed view the
/// scatter kernel consumes, no restaging into a standalone vector required.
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

// ---------------------------------------------------------------------------
// add_assign_rows
// ---------------------------------------------------------------------------

/// Independent row-wise oracle: decode every element, add through the
/// field-value API, and encode again. Deliberately never touches
/// `add_assign`, `add_assign_rows`, or any XOR kernel.
fn oracle_add_assign_rows<F: FieldBuffer>(dst: &mut [u8], row_len: usize, src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(row_len).zip(src.chunks_exact(row_len)) {
        for (de, se) in d.chunks_exact_mut(F::BYTES).zip(s.chunks_exact(F::BYTES)) {
            let value = F::decode(de).add(F::decode(se));
            F::encode(de, value);
        }
    }
}

/// Row lengths in elements: below/exact/above the 16-, 32-, and 64-byte lane
/// boundaries (whatever the element width), plus 1 KiB. Truncated under Miri
/// to the boundary cases (see `LENGTHS`).
#[cfg(not(miri))]
const ROW_LEN_ELEMS: [usize; 12] = [3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 1024];
#[cfg(miri)]
const ROW_LEN_ELEMS: [usize; 4] = [3, 8, 9, 16];

/// Row counts straddling the four-row group of the interleaved backends and
/// its two-/one-row remainders, including zero rows (empty buffers).
#[cfg(not(miri))]
const ROW_COUNTS: [usize; 9] = [0, 1, 2, 3, 4, 5, 7, 8, 9];
/// Truncated under Miri to empty, single, full group, and group-plus-one: the
/// scalar loop has no group logic, so interior counts add no new shape.
#[cfg(miri)]
const ROW_COUNTS: [usize; 4] = [0, 1, 4, 5];

fn check_add_assign_rows<F: FieldBuffer>(seed: u64) {
    for &elems in &ROW_LEN_ELEMS {
        let row_len = elems * F::BYTES;
        for &rows in &ROW_COUNTS {
            let len = rows * row_len;
            let src = noise(len, seed ^ row_len as u64);
            let mut got = noise(len, seed.wrapping_add(0x515) ^ rows as u64);
            let mut want = got.clone();
            ops::add_assign_rows::<F>(&mut got, row_len, &src);
            oracle_add_assign_rows::<F>(&mut want, row_len, &src);
            assert_eq!(
                got,
                want,
                "{}: row_len {row_len} ({elems} elements), rows {rows}",
                F::NAME,
            );
        }
    }
}

#[test]
fn gf8_add_assign_rows_matches_oracle() {
    check_add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(0x1001);
}

#[test]
fn flat_add_assign_rows_matches_oracle() {
    // Rows whose storage width equals their degree: every byte pattern is
    // canonical, so the elementwise oracle applies to raw noise. The padded
    // degrees' byte-preserving XOR contract is covered separately.
    check_add_assign_rows::<Flat16>(0x1011);
    check_add_assign_rows::<Flat32>(0x1012);
    check_add_assign_rows::<Flat64>(0x1013);
}

#[test]
fn gf16_add_assign_rows_matches_oracle() {
    check_add_assign_rows::<Gf16>(0x2002);
}

#[test]
fn gf64_add_assign_rows_matches_oracle() {
    check_add_assign_rows::<Gf64>(0x3003);
}

#[test]
fn fan_paar8_add_assign_rows_matches_oracle() {
    check_add_assign_rows::<FanPaar8Field>(0x4004);
}

/// The prime fields have no interleaved kernel: their addition folds lanes,
/// so `add_assign_rows` must keep the defaulted semantic path and stay exact.
#[test]
fn mersenne31_add_assign_rows_matches_oracle() {
    check_add_assign_rows::<Mersenne31>(0x5005);
}

/// All-zero and all-one buffers through one geometry per binary field:
/// zero catches reads of uninitialized memory, all-one catches dropped
/// stores. The prime-field control uses its maximum canonical element
/// instead of the all-one byte pattern, which is not a valid Mersenne31
/// lane.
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
        assert_eq!(got, want, "{}: fill {fill:#04x}", F::NAME);
    }
    patterns::<FiniteField<2, 8, Polynomial<AES>>>(0x00);
    patterns::<FiniteField<2, 8, Polynomial<AES>>>(0xff);
    patterns::<Gf16>(0x00);
    patterns::<Gf16>(0xff);
    patterns::<Mersenne31>(0x00);
    // `0x7fff_ffff` is p − 1, the largest canonical Mersenne31 element.
    patterns::<Mersenne31>(0x7f);
}

/// The wide-row shapes from the benchmark matrix at reduced row counts.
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
#[should_panic(expected = "add_assign_rows:")]
fn add_assign_rows_rejects_zero_row_length() {
    let mut dst = [0u8; 8];
    let src = [0u8; 8];
    ops::add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 0, &src);
}

#[test]
#[should_panic(expected = "add_assign_rows:")]
fn add_assign_rows_rejects_row_length_with_partial_element() {
    // Three bytes is not a whole number of two-byte GF(2^16) elements.
    let mut dst = [0u8; 6];
    let src = [0u8; 6];
    ops::add_assign_rows::<Gf16>(&mut dst, 3, &src);
}

#[test]
#[should_panic(expected = "add_assign_rows:")]
fn add_assign_rows_rejects_mismatched_buffers() {
    let mut dst = [0u8; 6];
    let src = [0u8; 4];
    ops::add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 2, &src);
}

#[test]
#[should_panic(expected = "add_assign_rows:")]
fn add_assign_rows_rejects_partial_trailing_row() {
    // Ten bytes into four-byte rows leaves a two-byte remainder.
    let mut dst = [0u8; 10];
    let src = [0u8; 10];
    ops::add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 4, &src);
}

/// Empty buffers with a valid nonzero `row_len` are a no-op, not an error.
#[test]
fn add_assign_rows_accepts_empty_buffers() {
    let mut dst: [u8; 0] = [];
    let src: [u8; 0] = [];
    ops::add_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 16, &src);
    ops::add_assign_rows::<Gf16>(&mut dst, 2, &src);
}

// ---------------------------------------------------------------------------
// sub_assign_rows
// ---------------------------------------------------------------------------

/// Independent row-wise subtraction oracle: decode every element, subtract
/// through the field-value API, and encode again. Deliberately never touches
/// `sub_assign` or `sub_assign_rows`.
fn oracle_sub_assign_rows<F: FieldBuffer>(dst: &mut [u8], row_len: usize, src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(row_len).zip(src.chunks_exact(row_len)) {
        for (de, se) in d.chunks_exact_mut(F::BYTES).zip(s.chunks_exact(F::BYTES)) {
            let value = F::decode(de).sub(F::decode(se));
            F::encode(de, value);
        }
    }
}

fn check_sub_assign_rows<F: FieldBuffer>(seed: u64) {
    for &elems in &ROW_LEN_ELEMS {
        let row_len = elems * F::BYTES;
        for &rows in &ROW_COUNTS {
            let len = rows * row_len;
            let src = noise(len, seed ^ row_len as u64);
            let mut got = noise(len, seed.wrapping_add(0x515) ^ rows as u64);
            let mut want = got.clone();
            ops::sub_assign_rows::<F>(&mut got, row_len, &src);
            oracle_sub_assign_rows::<F>(&mut want, row_len, &src);
            assert_eq!(
                got,
                want,
                "{}: row_len {row_len} ({elems} elements), rows {rows}",
                F::NAME,
            );
        }
    }
}

#[test]
fn gf8_sub_assign_rows_matches_oracle() {
    check_sub_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(0x1101);
}

#[test]
fn gf16_sub_assign_rows_matches_oracle() {
    check_sub_assign_rows::<Gf16>(0x2202);
}

#[test]
fn flat_sub_assign_rows_matches_oracle() {
    check_sub_assign_rows::<Flat16>(0x2211);
    check_sub_assign_rows::<Flat32>(0x2212);
    check_sub_assign_rows::<Flat64>(0x2213);
}

/// In characteristic two subtraction is addition: both row forms coincide.
#[test]
fn sub_assign_rows_matches_add_assign_rows_in_characteristic_two() {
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
}

/// The prime fields subtract with a canonicalizing fold per lane.
#[test]
fn mersenne31_sub_assign_rows_matches_oracle() {
    check_sub_assign_rows::<Mersenne31>(0x5505);
}

#[test]
fn sub_assign_rows_add_assign_rows_round_trip_restores() {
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

#[test]
#[should_panic(expected = "sub_assign_rows:")]
fn sub_assign_rows_rejects_zero_row_length() {
    let mut dst = [0u8; 8];
    let src = [0u8; 8];
    ops::sub_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 0, &src);
}

#[test]
#[should_panic(expected = "sub_assign_rows:")]
fn sub_assign_rows_rejects_row_length_with_partial_element() {
    let mut dst = [0u8; 6];
    let src = [0u8; 6];
    ops::sub_assign_rows::<Gf16>(&mut dst, 3, &src);
}

#[test]
#[should_panic(expected = "sub_assign_rows:")]
fn sub_assign_rows_rejects_mismatched_buffers() {
    let mut dst = [0u8; 6];
    let src = [0u8; 4];
    ops::sub_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 2, &src);
}

#[test]
#[should_panic(expected = "sub_assign_rows:")]
fn sub_assign_rows_rejects_partial_trailing_row() {
    let mut dst = [0u8; 10];
    let src = [0u8; 10];
    ops::sub_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 4, &src);
}

#[test]
fn sub_assign_rows_accepts_empty_buffers() {
    let mut dst: [u8; 0] = [];
    let src: [u8; 0] = [];
    ops::sub_assign_rows::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, 16, &src);
    ops::sub_assign_rows::<Mersenne31>(&mut dst, 4, &src);
}
// ---------------------------------------------------------------------------
// add_gather_offsets
// ---------------------------------------------------------------------------

/// Independent gather oracle: fold each source in turn through the
/// field-value API. Deliberately never touches `add_gather_offsets` or any XOR
/// kernel, so it stays a valid reference for both the blocked and
/// per-source paths.
fn oracle_add_gather_offsets<F: FieldBuffer>(dst: &mut [u8], region: &[u8], offsets: &[u32]) {
    let live = dst.len();
    for &start in offsets {
        let start = start as usize;
        for (de, se) in dst
            .chunks_exact_mut(F::BYTES)
            .zip(region[start..start + live].chunks_exact(F::BYTES))
        {
            let value = F::decode(de).add(F::decode(se));
            F::encode(de, value);
        }
    }
}

/// Destination sizes in bytes straddling the blocked kernel's 32-byte lane
/// boundary, its eight-lane register budget, and the sub-lane inline path.
#[cfg(not(miri))]
const GATHER_DST_BYTES: [usize; 9] = [0, 8, 16, 31, 32, 64, 96, 256, 320];
/// Truncated under Miri to empty, sub-lane, lane, and one length with a
/// scalar-xor remainder inside gather; every value stays a whole number of
/// GF(2^16) elements.
#[cfg(miri)]
const GATHER_DST_BYTES: [usize; 4] = [0, 8, 10, 32];

fn check_add_gather<F: FieldBuffer>(seed: u64) {
    for &live in &GATHER_DST_BYTES {
        if !live.is_multiple_of(F::BYTES) {
            continue;
        }
        // A region of five rows the size of `dst`, so offsets can repeat,
        // overlap, and hit the last row exactly.
        let region = noise(live * 5, seed ^ live as u64);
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
            let mut got = noise(live, seed.wrapping_add(0xa9a) ^ set as u64);
            let mut want = got.clone();
            ops::add_gather_offsets::<F>(&mut got, offsets, &region);
            oracle_add_gather_offsets::<F>(&mut want, &region, offsets);
            assert_eq!(got, want, "{}: len {live}, set {set}", F::NAME);
        }
        // A small byte stride creates genuinely overlapping source windows.
        // Keep it to byte and two-byte fields: prime-field lanes are specified
        // as canonical packed elements, and an arbitrary byte shift can split
        // one lane across source elements.
        if F::BYTES <= 2 && live >= 4 {
            let offsets = [0, 2, 0];
            let mut got = noise(live, seed.wrapping_add(0x123));
            let mut want = got.clone();
            ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
            oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
            assert_eq!(got, want, "{}: len {live}, partial overlap", F::NAME);
        }
    }
}

#[test]
fn gf8_add_gather_matches_oracle() {
    check_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(0x7101);
    check_add_gather::<FiniteField<2, 8, Polynomial<RS>>>(0x7202);
}

#[test]
fn gf16_add_gather_matches_oracle() {
    check_add_gather::<Gf16>(0x7303);
}

#[test]
fn flat_add_gather_matches_oracle() {
    check_add_gather::<Flat16>(0x7311);
    check_add_gather::<Flat32>(0x7312);
    check_add_gather::<Flat64>(0x7313);
}

#[test]
fn gf64_add_gather_matches_oracle() {
    check_add_gather::<Gf64>(0x7404);
}

#[test]
fn fan_paar8_add_gather_matches_oracle() {
    check_add_gather::<FanPaar8Field>(0x7505);
}

/// The prime fields fold modularly, not by XOR: their addition must stay
/// exact through the defaulted semantic path.
#[test]
fn mersenne31_add_gather_matches_oracle() {
    check_add_gather::<Mersenne31>(0x7606);
}

/// All-identical sources cancel in pairs; all-one bytes catch dropped
/// stores and uninitialized reads.
#[test]
fn add_gather_extreme_patterns_match_oracle() {
    let live = 64;
    let region = vec![0xffu8; live * 2];
    let offsets = [0u32, 0, live as u32, live as u32, 0];
    let mut got = vec![0xffu8; live];
    let mut want = got.clone();
    ops::add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut got, &offsets, &region);
    oracle_add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut want, &region, &offsets);
    assert_eq!(got, want);
}

#[test]
#[should_panic(expected = "add_gather_offsets:")]
fn add_gather_rejects_offset_out_of_region() {
    let region = [0u8; 80];
    let mut dst = [0u8; 40];
    ops::add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[0, 48], &region);
}

/// Empty destination with valid offsets is a no-op, not an error.
#[test]
fn add_gather_accepts_empty_destination() {
    let region = [0x11u8; 16];
    let mut dst: [u8; 0] = [];
    ops::add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut dst, &[0, 8], &region);
}

// ---------------------------------------------------------------------------
// mul gather offsets
// ---------------------------------------------------------------------------

/// Differential sweep for the coefficient-bearing offset gathers: the
/// offsets form must equal the slice form over the staged rows, for
/// accumulation and overwrite alike, at every destination size, source
/// count past the sixteen-slot dispatch chunk, zero/unit/general
/// coefficient, and repeated offset.
fn check_mul_gather_offsets_matches_staged_for<F: FieldBuffer>(seed: u64) {
    const SOURCE_COUNTS: [usize; 4] = [0, 1, 5, 41];
    for &live in &GATHER_DST_BYTES {
        if !live.is_multiple_of(F::BYTES) {
            continue;
        }
        // Six rows the size of `dst`, so offsets repeat, overlap, and hit
        // the last row exactly.
        let region = noise(live * 6, seed ^ live as u64);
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

            // Accumulation into a dirty destination.
            let mut got = noise(live, seed.wrapping_add(0xb1b) ^ count as u64);
            let mut want = got.clone();
            ops::mul_add_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
            ops::mul_add_gather::<F>(&mut want, &coeffs, &refs);
            assert_eq!(got, want, "{}: add, {live} bytes, {count} sources", F::NAME);

            // Overwrite ignores the prior destination.
            ops::mul_into_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
            ops::mul_into_gather::<F>(&mut want, &coeffs, &refs);
            assert_eq!(
                got,
                want,
                "{}: into, {live} bytes, {count} sources",
                F::NAME
            );
        }
    }
}

#[test]
fn gf8_mul_gather_offsets_match_staged_gathers() {
    check_mul_gather_offsets_matches_staged_for::<FiniteField<2, 8, Polynomial<AES>>>(0x7701);
    check_mul_gather_offsets_matches_staged_for::<FiniteField<2, 8, Polynomial<RS>>>(0x7702);
}

#[test]
fn gf16_mul_gather_offsets_match_staged_gathers() {
    check_mul_gather_offsets_matches_staged_for::<Gf16>(0x7703);
}

#[test]
fn fan_paar16_mul_gather_offsets_match_staged_gathers() {
    check_mul_gather_offsets_matches_staged_for::<FanPaar16Field>(0x7704);
}

/// The prime fields fold modularly, not by XOR: their offset gathers must
/// stay exact through the defaulted semantic path.
#[test]
fn prime_mul_gather_offsets_match_staged_gathers() {
    check_mul_gather_offsets_matches_staged_for::<Mersenne31>(0x7705);
    check_mul_gather_offsets_matches_staged_for::<Goldilocks>(0x7706);
    check_mul_gather_offsets_matches_staged_for::<QuadMersenne31>(0x7707);
    check_mul_gather_offsets_matches_staged_for::<FiniteField<1_000_000_007, 1, Residue>>(0x7708);
}

/// Noncanonical prime lanes flow through the offset gathers exactly as
/// through the staged slice gathers: alias lanes decode, outputs
/// canonicalize, and the byte-preserving zero and unit dispositions hold.
#[test]
fn prime_mul_gather_offsets_keep_alias_lane_dispositions() {
    // Mersenne31: 0xFFFF_FFFF aliases to one modulo 2^31 - 1.
    let region = vec![0xFFu8; 24];
    let live = 8;
    let offsets = [0u32, live as u32];

    // A zero coefficient in accumulation leaves the destination untouched,
    // alias bytes included.
    let mut got = vec![0xFFu8; live];
    let mut want = got.clone();
    ops::mul_add_gather_offsets::<Mersenne31>(
        &mut got,
        &[Elem::<Mersenne31>::ZERO; 2],
        &offsets,
        &region,
    );
    ops::mul_add_gather::<Mersenne31>(
        &mut want,
        &[Elem::<Mersenne31>::ZERO; 2],
        &[&region[0..live], &region[live..2 * live]],
    );
    assert_eq!(got, want);
    assert_eq!(got, vec![0xFFu8; live]);

    // A unit coefficient in accumulation adds and canonicalizes like any
    // other accumulation.
    let mut got = vec![0xFFu8; live];
    let mut want = got.clone();
    let coeffs = [Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::ONE];
    ops::mul_add_gather_offsets::<Mersenne31>(&mut got, &coeffs, &offsets, &region);
    ops::mul_add_gather::<Mersenne31>(
        &mut want,
        &coeffs,
        &[&region[0..live], &region[live..2 * live]],
    );
    assert_eq!(got, want);

    // A single unit coefficient in overwrite copies the source bytes
    // unchanged, alias bytes included.
    let mut got = noise(live, 0x7a1);
    let mut want = got.clone();
    ops::mul_into_gather_offsets::<Mersenne31>(
        &mut got,
        &[Elem::<Mersenne31>::ONE],
        &offsets[..1],
        &region,
    );
    ops::mul_into_gather::<Mersenne31>(&mut want, &[Elem::<Mersenne31>::ONE], &[&region[0..live]]);
    assert_eq!(got, want);
    assert_eq!(got, region[..live]);

    // Goldilocks: the u64::MAX lane reduces to 2^32 - 2, not one.
    let region = vec![0xFFu8; 32];
    let live = 16;
    let offsets = [0u32, live as u32];
    let mut got = vec![0xFFu8; live];
    let mut want = got.clone();
    let coeffs = [Elem::<Goldilocks>::ZERO, Elem::<Goldilocks>::ONE];
    ops::mul_add_gather_offsets::<Goldilocks>(&mut got, &coeffs, &offsets, &region);
    ops::mul_add_gather::<Goldilocks>(
        &mut want,
        &coeffs,
        &[&region[0..live], &region[live..2 * live]],
    );
    assert_eq!(got, want);
}

#[test]
#[should_panic(expected = "mul_add_gather_offsets:")]
fn mul_add_gather_offsets_rejects_coefficient_count_mismatch() {
    let region = [0u8; 64];
    let mut dst = [0u8; 8];
    ops::mul_add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE; 2],
        &[0],
        &region,
    );
}

#[test]
#[should_panic(expected = "mul_into_gather_offsets:")]
fn mul_into_gather_offsets_rejects_coefficient_count_mismatch() {
    let region = [0u8; 64];
    let mut dst = [0u8; 8];
    ops::mul_into_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE],
        &[0, 8],
        &region,
    );
}

#[test]
#[should_panic(expected = "mul_add_gather_offsets: dst of 3 bytes")]
fn mul_add_gather_offsets_rejects_partial_destination() {
    let region = [0u8; 64];
    let mut dst = [0u8; 3];
    ops::mul_add_gather_offsets::<Gf16>(&mut dst, &[Elem::<Gf16>::ONE], &[0], &region);
}

#[test]
#[should_panic(expected = "mul_add_gather_offsets: offset 1 (60) + 8 exceeds region")]
fn mul_add_gather_offsets_rejects_offset_out_of_region() {
    let region = [0u8; 64];
    let mut dst = [0u8; 8];
    ops::mul_add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE; 2],
        &[0, 60],
        &region,
    );
}

#[test]
#[should_panic(expected = "mul_into_gather_offsets: offset")]
fn mul_into_gather_offsets_rejects_offset_out_of_region() {
    let region = [0u8; 64];
    let mut dst = [0u8; 8];
    ops::mul_into_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE],
        &[u32::MAX],
        &region,
    );
}

/// Empty destination with valid offsets is a no-op, not an error.
#[test]
fn mul_gather_offsets_accept_empty_destination() {
    let region = [0x11u8; 16];
    let mut dst: [u8; 0] = [];
    let one = Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE;
    ops::mul_add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[one, one],
        &[0, 8],
        &region,
    );
    ops::mul_into_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut dst,
        &[one, one],
        &[0, 8],
        &region,
    );
}

/// Empty source lists with a dirty destination: accumulation leaves it
/// untouched, overwrite zeroes it.
#[test]
fn mul_gather_offsets_empty_source_lists_match_staged_gathers() {
    let region = [0x11u8; 16];
    let mut got = noise(8, 0x7a2);
    let mut want = got.clone();
    ops::mul_add_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut got, &[], &[], &region);
    ops::mul_add_gather::<FiniteField<2, 8, Polynomial<AES>>>(&mut want, &[], &[]);
    assert_eq!(got, want);

    ops::mul_into_gather_offsets::<FiniteField<2, 8, Polynomial<AES>>>(&mut got, &[], &[], &region);
    ops::mul_into_gather::<FiniteField<2, 8, Polynomial<AES>>>(&mut want, &[], &[]);
    assert_eq!(got, want);
    assert!(got.iter().all(|&byte| byte == 0));
}

/// The `[ONE, ZERO]` overwrite keeps the staged gather's exact
/// dispositions, byte for byte: the destination holds the first source as
/// the field's overwrite gather writes it. The plain `Residue` kernels keep
/// their byte-preserving unit shortcut, so a non-canonical alias encoding
/// of one stays; the Mersenne fold's overwrite kernel canonicalizes.
#[test]
fn mul_into_gather_offsets_unit_zero_matches_the_staged_disposition() {
    type Q = FiniteField<1_000_000_007, 1, Residue>;
    // 1_000_000_008 aliases to one modulo 1_000_000_007; its little-endian
    // lane is not the canonical encoding of one.
    let live = 4;
    let region: Vec<u8> = [1_000_000_008u32, 0x1122_3344]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let mut got = noise(live, 0x7a3);
    ops::mul_into_gather_offsets::<Q>(
        &mut got,
        &[Elem::<Q>::ONE, Elem::<Q>::ZERO],
        &[0, live as u32],
        &region,
    );
    assert_eq!(got, region[..live]);

    let mut want = noise(live, 0x7a3);
    ops::mul_into_gather::<Q>(
        &mut want,
        &[Elem::<Q>::ONE, Elem::<Q>::ZERO],
        &[&region[..live], &region[live..2 * live]],
    );
    assert_eq!(got, want);

    // Mersenne31: 0xFFFF_FFFF aliases to one, and the staged overwrite
    // gather writes canonical one lanes.
    let live = 8;
    let region = vec![0xFFu8; 2 * live];
    let mut got = noise(live, 0x7a4);
    ops::mul_into_gather_offsets::<Mersenne31>(
        &mut got,
        &[Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::ZERO],
        &[0, live as u32],
        &region,
    );
    assert_eq!(got, vec![1u8, 0, 0, 0, 1, 0, 0, 0]);

    let mut want = noise(live, 0x7a4);
    ops::mul_into_gather::<Mersenne31>(
        &mut want,
        &[Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::ZERO],
        &[&region[..live], &region[live..2 * live]],
    );
    assert_eq!(got, want);
}

/// A single nonzero coefficient through the offset gathers matches the
/// single-source staged gathers: accumulation adds into a dirty
/// destination, overwrite equals the staged overwrite.
#[test]
fn mul_gather_offsets_single_nonzero_source_matches_staged() {
    fn check_for<F: FieldBuffer>(seed: u64) {
        for &live in &GATHER_DST_BYTES {
            if !live.is_multiple_of(F::BYTES) {
                continue;
            }
            let coeff = pattern_elem::<F>(0x5c);
            assert!(!coeff.is_zero(), "{}: single-source coefficient", F::NAME);
            let region = noise(2 * live, seed ^ live as u64);
            let mut got = noise(live, seed.wrapping_add(0x7b7));
            let mut want = got.clone();
            ops::mul_add_gather_offsets::<F>(&mut got, &[coeff], &[0], &region);
            ops::mul_add_gather::<F>(&mut want, &[coeff], &[&region[..live]]);
            assert_eq!(got, want, "{}: add, {live} bytes", F::NAME);

            ops::mul_into_gather_offsets::<F>(&mut got, &[coeff], &[0], &region);
            ops::mul_into_gather::<F>(&mut want, &[coeff], &[&region[..live]]);
            assert_eq!(got, want, "{}: into, {live} bytes", F::NAME);
        }
    }
    check_for::<FiniteField<2, 8, Polynomial<AES>>>(0x7a5);
    check_for::<Gf16>(0x7a6);
    check_for::<Mersenne31>(0x7a7);
}

/// Distinct starts closer than one destination length overlap byte-wise;
/// both weighted offset gathers fold them like any other source list.
#[test]
fn mul_gather_offsets_overlapping_windows_match_staged_gathers() {
    fn check_for<F: FieldBuffer>(seed: u64) {
        let live = 4 * F::BYTES;
        let region = noise(live + 2 * F::BYTES, seed);
        let offsets: Vec<u32> = (0..3).map(|t| (t * F::BYTES) as u32).collect();
        let refs: Vec<&[u8]> = offsets
            .iter()
            .map(|&start| &region[start as usize..start as usize + live])
            .collect();
        let coeffs: Vec<Elem<F>> = (0..3)
            .map(|t| pattern_elem::<F>(0x2a + 3 * t as u8))
            .collect();
        assert!(
            coeffs.iter().all(|c| !c.is_zero()),
            "{}: overlapping-window coefficients",
            F::NAME
        );

        let mut got = noise(live, seed.wrapping_add(0x7c9));
        let mut want = got.clone();
        ops::mul_add_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
        ops::mul_add_gather::<F>(&mut want, &coeffs, &refs);
        assert_eq!(got, want, "{}: add", F::NAME);

        ops::mul_into_gather_offsets::<F>(&mut got, &coeffs, &offsets, &region);
        ops::mul_into_gather::<F>(&mut want, &coeffs, &refs);
        assert_eq!(got, want, "{}: into", F::NAME);
    }
    check_for::<FiniteField<2, 8, Polynomial<AES>>>(0x7a8);
    check_for::<Gf16>(0x7a9);
    check_for::<Mersenne31>(0x7aa);
}

// ---------------------------------------------------------------------------
// Ordered-basis bulk operations
// ---------------------------------------------------------------------------

/// Single-row basis operations agree with the scalar reference at
/// lane-straddling lengths while `backend_for` reports the scalar fallback.
fn basis_bulk_matches_scalar_for<F: FieldBuffer>() {
    use fgf::{Backend, backend_for};
    assert_eq!(
        backend_for::<F>(),
        Backend::Scalar,
        "basis bulk operations must report the scalar fallback"
    );
    let coeffs = [0u8, 1, 0x53, 0xFF, 0x20, 0x07].map(|raw| {
        let mut bytes = [0u8; 1];
        bytes[0] = raw;
        F::decode(&bytes)
    });
    for &len in &LENGTHS {
        let src = noise(len, 0x243F_6A88);
        let dst = noise(len, 0x85A3_08D3);
        for &coeff in &coeffs {
            let mut got = dst.clone();
            let mut want = dst.clone();
            oracle_mul_add::<F>(&mut want, coeff, &src);
            ops::mul_add::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "mul_add at {len}");
            // `mul_into` overwrites, so its oracle starts from zero.
            let mut got = vec![0u8; len];
            let mut want = vec![0u8; len];
            oracle_mul_add::<F>(&mut want, coeff, &src);
            ops::mul_into::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "mul_into at {len}");
            let mut got = dst.clone();
            let mut want = dst.clone();
            oracle_mul_assign::<F>(&mut want, coeff);
            ops::mul_assign::<F>(&mut got, coeff);
            assert_eq!(got, want, "mul_assign at {len}");
        }
        // Elementwise products against per-lane field arithmetic.
        let a = noise(len, 0x11);
        let b = noise(len, 0x22);
        let mut want = vec![0u8; len];
        for ((d, x), y) in want
            .chunks_exact_mut(F::BYTES)
            .zip(a.chunks_exact(F::BYTES))
            .zip(b.chunks_exact(F::BYTES))
        {
            F::encode(d, F::decode(x).mul(F::decode(y)));
        }
        let mut got = vec![0u8; len];
        ops::mul_elementwise_into::<F>(&mut got, &a, &b);
        assert_eq!(got, want, "mul_elementwise at {len}");
        let mut assign = a.clone();
        ops::mul_elementwise_assign::<F>(&mut assign, &b);
        assert_eq!(assign, want, "mul_elementwise_assign at {len}");
    }
}

/// Multi-row basis shapes agree with repeated single-row oracles.
fn basis_scatter_gather_matrix_for<F: FieldBuffer>() {
    let raws = [0x03u8, 0x53, 0x00, 0xFF];
    let elem = |raw: u8| {
        let mut bytes = [0u8; 1];
        bytes[0] = raw;
        F::decode(&bytes)
    };
    for &row_len in &[1usize, 16, 33, 64] {
        let src = noise(row_len, 0x77);
        let coeffs: Vec<Elem<F>> = raws.iter().copied().map(elem).collect();
        let mut got = vec![0u8; coeffs.len() * row_len];
        let mut want = got.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, &coeffs, &src);
        for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
            oracle_mul_add::<F>(row, coeff, &src);
        }
        assert_eq!(got, want, "scatter at {row_len}");
        let srcs: Vec<Vec<u8>> = (0..3).map(|i| noise(row_len, 0x100 + i)).collect();
        let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
        let gather_coeffs = &coeffs[..3];
        let mut got = vec![0u8; row_len];
        let mut want = vec![0u8; row_len];
        ops::mul_add_gather::<F>(&mut got, gather_coeffs, &refs);
        for (&coeff, src) in gather_coeffs.iter().zip(&refs) {
            oracle_mul_add::<F>(&mut want, coeff, src);
        }
        assert_eq!(got, want, "gather at {row_len}");
        for &nrows in &[1usize, 3] {
            let terms: Vec<(Vec<Elem<F>>, Vec<u8>)> = (0..2)
                .map(|t| {
                    (
                        (0..nrows).map(|j| coeffs[(t + j) % coeffs.len()]).collect(),
                        noise(row_len, 0x200 + t as u64),
                    )
                })
                .collect();
            let term_refs: Vec<(&[Elem<F>], &[u8])> = terms
                .iter()
                .map(|(coeffs, src)| (coeffs.as_slice(), src.as_slice()))
                .collect();
            let mut got = vec![0u8; nrows * row_len];
            let mut want = got.clone();
            ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &term_refs);
            for &(cs, src) in &term_refs {
                for (row, &coeff) in want.chunks_exact_mut(row_len).take(nrows).zip(cs) {
                    oracle_mul_add::<F>(row, coeff, src);
                }
            }
            assert_eq!(got, want, "matrix at {row_len}x{nrows}");
            let starts: Vec<usize> = (0..nrows).map(|j| j * (row_len + 1)).collect();
            let mut got = vec![0u8; nrows * (row_len + 1)];
            let mut want = got.clone();
            ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &term_refs);
            for &(cs, src) in &term_refs {
                for (&start, &coeff) in starts.iter().zip(cs) {
                    oracle_mul_add::<F>(&mut want[start..start + row_len], coeff, src);
                }
            }
            assert_eq!(got, want, "matrix_at at {row_len}x{nrows}");
        }
    }
}

#[cfg(feature = "alloc")]
fn basis_prepared_matches_one_shot_for<F: FieldBuffer>() {
    let coeffs = [0x53u8, 0x00, 0xFF, 0x20].map(|raw| {
        let mut bytes = [0u8; 1];
        bytes[0] = raw;
        F::decode(&bytes)
    });
    let src = noise(64, 0x99);
    let vector = ops::CoeffVec::<F>::new(&coeffs);
    let mut got = vec![0u8; 4 * 64];
    let mut want = got.clone();
    ops::mul_add_scatter_with::<F>(&mut got, 64, vector.as_ref(), &src);
    ops::mul_add_scatter::<F>(&mut want, 64, &coeffs, &src);
    assert_eq!(got, want, "prepared scatter matches one-shot");
    let refs: Vec<&[u8]> = (0..4).map(|_| src.as_slice()).collect();
    let mut got = vec![0u8; 64];
    let mut want = got.clone();
    ops::mul_add_gather_with::<F>(&mut got, vector.as_ref(), &refs);
    ops::mul_add_gather::<F>(&mut want, &coeffs, &refs);
    assert_eq!(got, want, "prepared gather matches one-shot");
    let matrix = ops::CoeffMatrix::<F>::from_source_major(2, 2, &coeffs);
    let matrix_srcs: Vec<&[u8]> = vec![src.as_slice(), src.as_slice()];
    let mut got = vec![0u8; 2 * 64];
    let mut want = got.clone();
    ops::mul_add_matrix_with::<F>(&mut got, 64, &matrix, &matrix_srcs);
    let flat: Vec<Elem<F>> = matrix.to_source_major();
    let terms: Vec<(&[Elem<F>], &[u8])> = (0..2)
        .map(|t| (&flat[t * 2..(t + 1) * 2], src.as_slice()))
        .collect();
    ops::mul_add_matrix::<F>(&mut want, 64, 2, &terms);
    assert_eq!(got, want, "prepared matrix matches one-shot");
}

#[test]
fn normal_bulk_matches_scalar_and_reports_scalar() {
    basis_bulk_matches_scalar_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
    basis_scatter_gather_matrix_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
    #[cfg(feature = "alloc")]
    basis_prepared_matches_one_shot_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
}

#[test]
fn cantor_bulk_matches_scalar_and_reports_scalar() {
    basis_bulk_matches_scalar_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
    basis_scatter_gather_matrix_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
    #[cfg(feature = "alloc")]
    basis_prepared_matches_one_shot_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
}

// ---------------------------------------------------------------------------
// Custom extension rows and the scalar-fallback classes
// ---------------------------------------------------------------------------

/// A custom degree-8 extension over the degree-four polynomial field
/// `GF(2^4)/0x13`: `t^2 + t + 0x8`.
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

/// A custom degree-16 extension over the Reed–Solomon byte field:
/// `t^2 + 2*t + 0x80`.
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

/// A custom degree-32 extension over GF(2^16): `t^2 + t + 0x2001`. The
/// relation constant differs from the pinned Rijndael32 word, so the
/// presentation is not structurally any pinned instance.
#[derive(Clone, Copy)]
struct Custom32Spec;
impl ExtensionSpec<2> for Custom32Spec {
    type Base = Gf16;
    type Storage = Packed<u32>;
    const NAME: &'static str = "custom GF(2^32) extension";
    const RELATION: Relation = Relation::from_binary_words::<Gf16>(&[0x2001, 0x0001]);
}
type Custom32Row = FiniteField<2, 32, Extension<Custom32Spec, 2>>;

/// A custom degree-64 extension over GF(2^32): `t^2 + t + 0x2ada7f36`.
#[derive(Clone, Copy)]
struct Custom64Spec;
impl ExtensionSpec<2> for Custom64Spec {
    type Base = Gf32;
    type Storage = Packed<u64>;
    const NAME: &'static str = "custom GF(2^64) extension";
    const RELATION: Relation = Relation::from_binary_words::<Gf32>(&[0x2ada_7f36, 0x0000_0001]);
}
type Custom64Row = FiniteField<2, 64, Extension<Custom64Spec, 2>>;

/// A custom degree-16 extension over a normal-basis byte field: the linear
/// coefficient is the base's actual one (all bits set) and the constant term
/// is a trace-one element in normal coordinates.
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

/// The per-field backend queries and the per-family backend report: the
/// tier serving each class's bulk operations — [`Backend::Scalar`] for the
/// typed scalar fallback — with elementwise eligibility reported
/// separately and the query invariants checked for every field.
#[test]
fn backend_reports_match_family_routes() {
    use fgf::{Backend, backend, backend_for};

    let process = backend();
    if cfg!(not(feature = "simd")) {
        assert!(matches!(process, Backend::Scalar), "simd is compiled out");
    }
    // The capability bits of the process backend are behind `internals`
    // (`tests/internals.rs::kernel_backend_capability_bits_of_scalar`).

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
        Flat4,
        Flat12,
        Flat13,
        Flat24,
        Flat64,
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
        if gfni { process } else { Backend::Scalar },
    );
    assert_eq!(
        backend_for::<Gf64>(),
        if gfni { process } else { Backend::Scalar },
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

/// Lengths in elements straddling every lane and unroll boundary — below
/// one lane, exactly one, one plus an element, and several unroll tiles —
/// plus one row past 4 KiB with a tail. Truncated under Miri to the
/// boundary cases (see `LENGTHS`).
#[cfg(not(miri))]
const FALLBACK_ELEMS: [usize; 14] = [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4103];
#[cfg(miri)]
const FALLBACK_ELEMS: [usize; 4] = [1, 15, 17, 33];

/// Row lengths in elements for the fallback multi-row sweeps, straddling
/// the same boundaries.
#[cfg(not(miri))]
const FALLBACK_ROW_ELEMS: [usize; 7] = [1, 15, 16, 17, 63, 64, 65];
#[cfg(miri)]
const FALLBACK_ROW_ELEMS: [usize; 3] = [1, 15, 17];

/// One element per repeated byte pattern: binary raw words accept every
/// byte pattern, and the set deliberately includes the zero word.
fn pattern_elem<F: FieldBuffer>(byte: u8) -> Elem<F> {
    let mut bytes = [0u8; 8];
    bytes.fill(byte);
    F::decode(&bytes[..F::BYTES])
}

/// Elementwise `dst = coeff * src`, straight from the field definition.
fn oracle_mul_into<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(s).mul(coeff));
    }
}

/// Elementwise `dst[i] = a[i] * b[i]`, straight from the field definition.
fn oracle_elementwise<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x).mul(F::decode(y)));
    }
}

/// Every single-row bulk entry over one fallback class against the
/// element-by-element scalar reference, with zero and actual-one
/// coefficients.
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
            let mut want = dst.clone();
            oracle_mul_add::<F>(&mut want, coeff, &src);
            let mut got = dst.clone();
            ops::mul_add::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "{}: mul_add at {elems} elements", F::NAME);
            #[cfg(feature = "alloc")]
            {
                let prepared = ops::Coeff::<F>::new(coeff);
                let mut got = dst.clone();
                ops::mul_add_with::<F>(&mut got, &prepared, &src);
                assert_eq!(got, want, "{}: mul_add_with at {elems}", F::NAME);
            }

            let mut want = vec![0u8; len];
            oracle_mul_into::<F>(&mut want, coeff, &src);
            let mut got = vec![0xFFu8; len];
            ops::mul_into::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "{}: mul_into at {elems}", F::NAME);
            #[cfg(feature = "alloc")]
            {
                let prepared = ops::Coeff::<F>::new(coeff);
                let mut got = vec![0xFFu8; len];
                ops::mul_into_with::<F>(&mut got, &prepared, &src);
                assert_eq!(got, want, "{}: mul_into_with at {elems}", F::NAME);
            }

            let mut want = dst.clone();
            oracle_mul_assign::<F>(&mut want, coeff);
            let mut got = dst.clone();
            ops::mul_assign::<F>(&mut got, coeff);
            assert_eq!(got, want, "{}: mul_assign at {elems}", F::NAME);
            #[cfg(feature = "alloc")]
            {
                let prepared = ops::Coeff::<F>::new(coeff);
                let mut got = dst.clone();
                ops::mul_assign_with::<F>(&mut got, &prepared);
                assert_eq!(got, want, "{}: mul_assign_with at {elems}", F::NAME);
            }
        }

        let mut want = dst.clone();
        oracle_add_assign::<F>(&mut want, &src);
        let mut got = dst.clone();
        ops::add_assign::<F>(&mut got, &src);
        assert_eq!(got, want, "{}: add_assign at {elems}", F::NAME);

        let mut want = dst.clone();
        oracle_sub_assign::<F>(&mut want, &src);
        let mut got = dst.clone();
        ops::sub_assign::<F>(&mut got, &src);
        assert_eq!(got, want, "{}: sub_assign at {elems}", F::NAME);

        let mut want = vec![0u8; len];
        oracle_elementwise::<F>(&mut want, &src, &b);
        let mut got = vec![0u8; len];
        ops::mul_elementwise_into::<F>(&mut got, &src, &b);
        assert_eq!(got, want, "{}: mul_elementwise at {elems}", F::NAME);
        let mut got = src.clone();
        ops::mul_elementwise_assign::<F>(&mut got, &b);
        assert_eq!(got, want, "{}: mul_elementwise_assign at {elems}", F::NAME);

        for &value in &[Elem::<F>::ZERO, Elem::<F>::ONE, pattern_elem::<F>(0x5C)] {
            // Broadcast oracle: add `value` to every lane elementwise.
            let mut want = dst.clone();
            for chunk in want.chunks_exact_mut(F::BYTES) {
                let updated = F::decode(chunk).add(value);
                F::encode(chunk, updated);
            }
            let mut got = dst.clone();
            ops::add_assign_scalar::<F>(&mut got, value);
            assert_eq!(got, want, "{}: add_assign_scalar at {elems}", F::NAME);

            let mut want = dst.clone();
            for chunk in want.chunks_exact_mut(F::BYTES) {
                let updated = F::decode(chunk).sub(value);
                F::encode(chunk, updated);
            }
            let mut got = dst.clone();
            ops::sub_assign_scalar::<F>(&mut got, value);
            assert_eq!(got, want, "{}: sub_assign_scalar at {elems}", F::NAME);
        }

        // Row-interleaved addition over whole rows, and the unit-gather
        // over offset-addressed sources.
        if len.is_multiple_of(3 * F::BYTES) {
            let row_len = 3 * F::BYTES;
            let mut want = dst.clone();
            oracle_add_assign_rows::<F>(&mut want, row_len, &src);
            let mut got = dst.clone();
            ops::add_assign_rows::<F>(&mut got, row_len, &src);
            assert_eq!(got, want, "{}: add_assign_rows at {elems}", F::NAME);
        }
        let region = noise(len * 3, 0x4a4a ^ elems as u64);
        let offsets = [0u32, len as u32, 2 * len as u32, len as u32];
        let mut want = dst.clone();
        oracle_add_gather_offsets::<F>(&mut want, &region, &offsets);
        let mut got = dst.clone();
        ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
        assert_eq!(got, want, "{}: add_gather_offsets at {elems}", F::NAME);

        // Pack/unpack round trip: canonical coordinates are fixed points.
        let mut elems_out = vec![Elem::<F>::ZERO; elems];
        ops::unpack::<F>(&mut elems_out, &src);
        let mut repacked = vec![0u8; len];
        ops::pack::<F>(&mut repacked, &elems_out);
        assert_eq!(
            repacked,
            src,
            "{}: pack/unpack round trip at {elems}",
            F::NAME
        );
    }
}

/// Every multi-row bulk entry over one fallback class — raw, prepared, and
/// scattered forms, aligned and misaligned rows — against repeated
/// single-row oracles.
#[allow(clippy::too_many_lines)]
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
        assert_eq!(got, want, "{}: scatter at {row_elems} elements", F::NAME);
        #[cfg(feature = "alloc")]
        {
            let vector = ops::CoeffVec::<F>::new(&coeffs);
            let mut got = noise(nrows * row_len, 0x6161);
            ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &src);
            assert_eq!(got, want, "{}: prepared scatter at {row_elems}", F::NAME);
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
        assert_eq!(got, want, "{}: gather at {row_elems}", F::NAME);
        #[cfg(feature = "alloc")]
        {
            let vector = ops::CoeffVec::<F>::new(&coeffs);
            let mut got = noise(row_len, 0x7272);
            ops::mul_add_gather_with::<F>(&mut got, vector.as_ref(), &refs);
            assert_eq!(got, want, "{}: prepared gather at {row_elems}", F::NAME);

            // Overwrite gathers start from garbage and match the accumulate
            // form from zero.
            let mut want = vec![0u8; row_len];
            for (&coeff, &source) in coeffs.iter().zip(&refs) {
                oracle_mul_add::<F>(&mut want, coeff, source);
            }
            let mut got = vec![0xFFu8; row_len];
            ops::mul_into_gather::<F>(&mut got, &coeffs, &refs);
            assert_eq!(got, want, "{}: into_gather at {row_elems}", F::NAME);
            let mut got = vec![0xFFu8; row_len];
            ops::mul_into_gather_with::<F>(&mut got, vector.as_ref(), &refs);
            assert_eq!(
                got,
                want,
                "{}: prepared into_gather at {row_elems}",
                F::NAME
            );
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
        assert_eq!(got, want, "{}: matrix at {row_elems}", F::NAME);

        let mut want_zero = vec![0u8; nrows * row_len];
        for &(cs, source) in &term_refs {
            for (row, &coeff) in want_zero.chunks_exact_mut(row_len).zip(cs) {
                oracle_mul_add::<F>(row, coeff, source);
            }
        }
        let mut got = vec![0xFFu8; nrows * row_len];
        ops::mul_into_matrix::<F>(&mut got, row_len, nrows, &term_refs);
        assert_eq!(got, want_zero, "{}: into_matrix at {row_elems}", F::NAME);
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
            assert_eq!(got, want, "{}: prepared matrix at {row_elems}", F::NAME);
            let mut got = vec![0xFFu8; nrows * row_len];
            ops::mul_into_matrix_with::<F>(&mut got, row_len, &matrix, &matrix_refs);
            assert_eq!(
                got,
                want_zero,
                "{}: prepared into_matrix at {row_elems}",
                F::NAME
            );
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
                got,
                want,
                "{}: matrix_at (gap {gap}, shuffled {shuffle}) at {row_elems}",
                F::NAME,
            );
        }
    }
}

#[test]
fn basis8_fallback_bulk_matches_scalar() {
    fallback_single_row_matches_scalar_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
    fallback_multi_row_matches_scalar_for::<FiniteField<2, 8, Normal<0x11B, 0x20>>>();
    fallback_single_row_matches_scalar_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
    fallback_multi_row_matches_scalar_for::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>();
}

#[test]
fn custom_tower8_fallback_bulk_matches_scalar() {
    fallback_single_row_matches_scalar_for::<Custom8Row>();
    fallback_multi_row_matches_scalar_for::<Custom8Row>();
}

#[test]
fn custom_tower16_fallback_bulk_matches_scalar() {
    fallback_single_row_matches_scalar_for::<Custom16Row>();
    fallback_multi_row_matches_scalar_for::<Custom16Row>();
}

/// A custom degree-16 extension whose presentation is structurally
/// identical to the pinned Rijndael16 row: same base, relation, and storage.
#[derive(Clone, Copy)]
struct SameRijndael16Spec;
impl ExtensionSpec<2> for SameRijndael16Spec {
    type Base = FiniteField<2, 8, Polynomial<AES>>;
    type Storage = Packed<u16>;
    const NAME: &'static str = "rijndael-shaped custom GF(2^16) extension";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 8, Polynomial<AES>>>(&[0x20, 0x01]);
}

/// A custom extension with the pinned presentation multiplies exactly as
/// the pinned field does — the generic [`FieldElem`] route and the
/// dispatched `ops` buffers — while a custom extension without that
/// presentation takes its own correct route.
#[test]
fn structural_route_matches_pinned_and_custom_route_matches_oracle() {
    type Same16 = FiniteField<2, 16, Extension<SameRijndael16Spec, 2>>;
    type Custom16 = Custom16Row;

    // Deterministic raw words: boundary values and a spread over both
    // bytes.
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

#[test]
fn custom_tower32_fallback_bulk_matches_scalar() {
    fallback_single_row_matches_scalar_for::<Custom32Row>();
    fallback_multi_row_matches_scalar_for::<Custom32Row>();
}

#[test]
fn custom_tower64_fallback_bulk_matches_scalar() {
    fallback_single_row_matches_scalar_for::<Custom64Row>();
    fallback_multi_row_matches_scalar_for::<Custom64Row>();
}

#[test]
fn normal_base_tower16_fallback_bulk_matches_scalar() {
    fallback_single_row_matches_scalar_for::<NormalBase16Row>();
    fallback_multi_row_matches_scalar_for::<NormalBase16Row>();
}

// ---------------------------------------------------------------------------
// Checked geometry over the fallback classes
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "mul_add:")]
fn fallback_mul_add_rejects_length_mismatch() {
    let mut dst = [0u8; 4];
    let src = [0u8; 8];
    ops::mul_add::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(&mut dst, pattern_elem(0x53), &src);
}

#[test]
#[should_panic(expected = "mul_assign:")]
fn fallback_mul_assign_rejects_partial_element() {
    let mut dst = [0u8; 3];
    ops::mul_assign::<Custom16Row>(&mut dst, pattern_elem(0x53));
}

#[test]
#[should_panic(expected = "mul_add_scatter:")]
fn fallback_scatter_rejects_short_rows_buffer() {
    let coeffs = [
        Elem::<Custom16Row>::ZERO,
        Elem::<Custom16Row>::ONE,
        pattern_elem::<Custom16Row>(0x53),
        pattern_elem::<Custom16Row>(0xA7),
    ];
    let mut rows = [0u8; 6];
    let src = [0u8; 2];
    ops::mul_add_scatter::<Custom16Row>(&mut rows, 2, &coeffs, &src);
}

#[test]
#[should_panic]
fn fallback_matrix_rejects_term_coefficient_count() {
    let coeffs = [pattern_elem::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(0x53); 2];
    let mut rows = [0u8; 3];
    let src = [0u8; 1];
    ops::mul_add_matrix::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>(
        &mut rows,
        1,
        3,
        &[(&coeffs, &src)],
    );
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_matrix_with:")]
fn fallback_prepared_matrix_rejects_dimension_mismatch() {
    let coeffs = [pattern_elem::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(0x53); 4];
    let matrix = ops::CoeffMatrix::<FiniteField<2, 8, Normal<0x11B, 0x20>>>::from_source_major(
        2, 2, &coeffs,
    );
    let srcs: [&[u8]; 3] = [&[0u8; 2], &[0u8; 2], &[0u8; 2]];
    let mut rows = [0u8; 4];
    ops::mul_into_matrix_with::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(
        &mut rows, 2, &matrix, &srcs,
    );
}

#[test]
#[should_panic]
fn fallback_matrix_at_rejects_overlapping_rows() {
    let coeffs = [pattern_elem::<Custom32Row>(0x53); 2];
    let mut dst = [0u8; 12];
    let src = [0u8; 8];
    ops::mul_add_matrix_at::<Custom32Row>(&mut dst, 8, &[0, 4], &[(&coeffs, &src)]);
}

#[test]
#[should_panic(expected = "unpack:")]
fn fallback_unpack_rejects_source_mismatch() {
    let mut out = [Elem::<Custom32Row>::ZERO; 4];
    let src = [0u8; 3];
    ops::unpack::<Custom32Row>(&mut out, &src);
}

#[test]
#[should_panic(expected = "add_assign_rows:")]
fn fallback_add_assign_rows_rejects_partial_row() {
    let mut dst = [0u8; 10];
    let src = [0u8; 10];
    ops::add_assign_rows::<FiniteField<2, 8, Normal<0x11B, 0x20>>>(&mut dst, 4, &src);
}

// ---------------------------------------------------------------------------
// bulk_dot_product: byte-lane inner product over two packed rows
// ---------------------------------------------------------------------------

/// Scalar-fold oracle: the definitional `sum(a[i] * b[i])` from the field
/// operations, independent of the `ops` under test.
fn oracle_dot_product<F: FieldBuffer>(a: &[u8], b: &[u8]) -> Elem<F> {
    let mut acc = Elem::<F>::ZERO;
    for (x, y) in a.chunks_exact(F::BYTES).zip(b.chunks_exact(F::BYTES)) {
        acc = acc.add(F::decode(x).mul(F::decode(y)));
    }
    acc
}

/// Element counts straddling scalar unroll and vector lane boundaries:
/// empty, one lane, sub-lane remainders, and multi-tile rows with odd
/// tails. GF(2^16) rows stay even automatically since `BYTES == 2`.
const BULK_DOT_ELEMS: [usize; 8] = [0, 1, 2, 3, 17, 33, 257, 1025];

fn check_bulk_dot_product<F: FieldBuffer>(tag: &str, seed: u64) {
    for &n in &BULK_DOT_ELEMS {
        let len = n * F::BYTES;
        let a = noise(len, seed);
        let b = noise(len, seed + 0x100);
        let got = ops::dot_product::<F>(&a, &b);
        let want = oracle_dot_product::<F>(&a, &b);
        assert_eq!(got, want, "{tag}: dot at {n} elements");
        // Commutativity and self-product (norm) come free from the same
        // oracle on swapped and aliased inputs.
        assert_eq!(
            ops::dot_product::<F>(&b, &a),
            want,
            "{tag}: dot commutes at {n} elements"
        );
        assert_eq!(
            ops::dot_product::<F>(&a, &a),
            oracle_dot_product::<F>(&a, &a),
            "{tag}: self dot at {n} elements"
        );
    }
}

#[test]
fn bulk_dot_product_matches_scalar_fold_on_every_family() {
    check_bulk_dot_product::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0xd01);
    check_bulk_dot_product::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0xd02);
    check_bulk_dot_product::<Gf16>("gf16", 0xd03);
    check_bulk_dot_product::<Gf32>("gf32", 0xd04);
    check_bulk_dot_product::<Gf64>("gf64", 0xd05);
    check_bulk_dot_product::<FanPaar8Field>("fan-paar8", 0xd06);
    check_bulk_dot_product::<FanPaar16Field>("fan-paar16", 0xd07);
    check_bulk_dot_product::<FanPaar32Field>("fan-paar32", 0xd08);
    check_bulk_dot_product::<FanPaar64Field>("fan-paar64", 0xd09);
    check_bulk_dot_product::<Mersenne31>("mersenne31", 0xd0a);
    check_bulk_dot_product::<Goldilocks>("goldilocks", 0xd0b);
    check_bulk_dot_product::<QuadMersenne31>("quad-mersenne31", 0xd0c);
    check_bulk_dot_product::<FiniteField<1_000_000_007, 1, Residue>>("residue-u32", 0xd0d);
    check_bulk_dot_product::<FiniteField<127, 1, Residue>>("residue-u8", 0xd0e);
    check_bulk_dot_product::<FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>>("residue-u64", 0xd0f);
    check_bulk_dot_product::<Flat4>("flat4", 0xd10);
    check_bulk_dot_product::<Flat12>("flat12", 0xd11);
    check_bulk_dot_product::<Flat13>("flat13", 0xd12);
    check_bulk_dot_product::<Flat24>("flat24", 0xd13);
    check_bulk_dot_product::<Flat64>("flat64", 0xd14);
}

#[test]
fn bulk_dot_product_empty_is_zero_and_orthogonal_rows_cancel() {
    // Empty rows fold to the additive identity on every family.
    assert_eq!(
        ops::dot_product::<FiniteField<2, 8, Polynomial<AES>>>(&[], &[]),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::ZERO
    );
    assert_eq!(
        ops::dot_product::<Mersenne31>(&[], &[]),
        Elem::<Mersenne31>::ZERO
    );
    assert_eq!(
        ops::dot_product::<Goldilocks>(&[], &[]),
        Elem::<Goldilocks>::ZERO
    );
    // A one-lane sanity case with hand-computed arithmetic: over AES,
    // 0x53 * 0xca is 0x01 (the AES test-vector product), so the dot of
    // single-lane rows is that product.
    let a = [0x53u8];
    let b = [0xcau8];
    assert_eq!(
        ops::dot_product::<FiniteField<2, 8, Polynomial<AES>>>(&a, &b),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x01)
    );
    // Orthogonal rows cancel in characteristic two: `a.b == 0` where the
    // lane products XOR to zero.
    let zero_row = [0u8; 4];
    let some_row = noise(4, 0xd10);
    assert_eq!(
        ops::dot_product::<FiniteField<2, 8, Polynomial<AES>>>(&zero_row, &some_row),
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::ZERO
    );
}

#[test]
fn bulk_dot_product_accepts_raw_prime_aliases() {
    // A non-canonical Mersenne31 lane (2^31 aliases zero) folds exactly as
    // the scalar field does: the alias decodes to zero, so the lane
    // product is zero and the dot is unaffected.
    let alias = [0xFFu8, 0xFF, 0xFF, 0xFF]; // 0xFFFF_FFFF == 1 mod 2^31 - 1
    let unit = [0x01u8, 0x00, 0x00, 0x00];
    let got = ops::dot_product::<Mersenne31>(&alias, &unit);
    let want = oracle_dot_product::<Mersenne31>(&alias, &unit);
    assert_eq!(got, want, "m31 alias lane folds like the scalar field");
    assert_eq!(got, m31(1), "0xFFFF_FFFF decodes to one");
    // Non-canonical Goldilocks lanes fold the same way.
    let g_alias = u64::MAX.to_le_bytes();
    let g_unit = 1u64.to_le_bytes();
    assert_eq!(
        ops::dot_product::<Goldilocks>(&g_alias, &g_unit),
        oracle_dot_product::<Goldilocks>(&g_alias, &g_unit),
        "goldilocks alias lane folds like the scalar field"
    );
}

#[test]
#[should_panic(expected = "dot_product:")]
fn bulk_dot_product_rejects_length_mismatch() {
    let _ = ops::dot_product::<FiniteField<2, 8, Polynomial<AES>>>(&[0u8; 4], &[0u8; 3]);
}

#[test]
#[should_panic(expected = "dot_product:")]
fn bulk_dot_product_rejects_partial_trailing_element() {
    let _ = ops::dot_product::<Gf16>(&[0u8; 3], &[0u8; 3]);
}

// ---------------------------------------------------------------------------
// inv/div rows: batch reciprocal and elementwise division against the
// per-element scalar oracle
// ---------------------------------------------------------------------------

/// Per-element oracle straight from the scalar field: `inv` maps zero to
/// zero, `div` maps a zero divisor to zero.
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

/// Element counts covering the single-lane, sub-chunk, exact-chunk
/// (64), cross-chunk, and multi-chunk Montgomery paths.
const INV_DIV_ELEMS: [usize; 9] = [0, 1, 2, 3, 17, 63, 64, 65, 257];

fn check_inv_div_rows<F: FieldBuffer>(tag: &str, seed: u64) {
    for &n in &INV_DIV_ELEMS {
        let len = n * F::BYTES;
        let src = noise(len, seed);
        let num = noise(len, seed + 0x100);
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
        {
            let mut got = vec![0u8; len];
            let mut want = vec![0u8; len];
            ops::inv_into::<F>(&mut got, &sparse_src);
            oracle_inv_into::<F>(&mut want, &sparse_src);
            assert_eq!(got, want, "{tag}: inv_into at {n} elements");
        }
        // inv_assign matches the oracle on the same buffer.
        {
            let mut got = sparse_src.clone();
            let mut want = vec![0u8; len];
            ops::inv_assign::<F>(&mut got);
            oracle_inv_into::<F>(&mut want, &sparse_src);
            assert_eq!(got, want, "{tag}: inv_assign at {n} elements");
        }
        // div_elementwise matches the per-element oracle.
        {
            let mut got = vec![0u8; len];
            let mut want = vec![0u8; len];
            ops::div_elementwise_into::<F>(&mut got, &src, &sparse_den);
            oracle_div_elementwise::<F>(&mut want, &src, &sparse_den);
            assert_eq!(got, want, "{tag}: div_elementwise at {n} elements");
        }
        // div_elementwise_assign matches the oracle on the same buffer.
        {
            let mut got = src.clone();
            let mut want = vec![0u8; len];
            ops::div_elementwise_assign::<F>(&mut got, &sparse_den);
            oracle_div_elementwise::<F>(&mut want, &src, &sparse_den);
            assert_eq!(got, want, "{tag}: div_elementwise_assign at {n} elements");
        }
        // Involution up to canonicalization: inv(inv(x)) == x where
        // x != 0, but raw alias lanes come back canonical. Compare
        // against the scalar oracle's own round trip instead of the
        // raw input bytes.
        {
            let mut once = vec![0u8; len];
            let mut twice = vec![0u8; len];
            ops::inv_into::<F>(&mut once, &sparse_src);
            ops::inv_into::<F>(&mut twice, &once);
            let mut oracle_once = vec![0u8; len];
            let mut oracle_twice = vec![0u8; len];
            oracle_inv_into::<F>(&mut oracle_once, &sparse_src);
            oracle_inv_into::<F>(&mut oracle_twice, &oracle_once);
            assert_eq!(twice, oracle_twice, "{tag}: inv involution at {n} elements");
        }
    }
}

/// `t^2 + 7` over Goldilocks: seven is a quadratic non-residue, and each
/// 16-byte element is wider than the 8-byte lanes a full batch chunk holds.
#[derive(Clone, Copy)]
struct GoldilocksSquaredSpec;
impl ExtensionSpec<2> for GoldilocksSquaredSpec {
    type Base = Goldilocks;
    type Storage = Components;
    const NAME: &'static str = "GF(goldilocks^2)";
    const RELATION: Relation = Relation::from_coordinates(&[7, 0]);
}
type GoldilocksSquared = FiniteField<0xFFFF_FFFF_0000_0001, 2, Extension<GoldilocksSquaredSpec, 2>>;

#[test]
fn inv_div_rows_match_scalar_oracle_on_every_family() {
    check_inv_div_rows::<FiniteField<2, 8, Polynomial<AES>>>("gf8-aes", 0xe01);
    check_inv_div_rows::<FiniteField<2, 8, Polynomial<RS>>>("gf8-rs", 0xe02);
    check_inv_div_rows::<Gf16>("gf16", 0xe03);
    check_inv_div_rows::<Gf32>("gf32", 0xe04);
    check_inv_div_rows::<Gf64>("gf64", 0xe05);
    check_inv_div_rows::<FanPaar8Field>("fan-paar8", 0xe06);
    check_inv_div_rows::<FanPaar16Field>("fan-paar16", 0xe07);
    check_inv_div_rows::<FanPaar32Field>("fan-paar32", 0xe08);
    check_inv_div_rows::<FanPaar64Field>("fan-paar64", 0xe09);
    check_inv_div_rows::<Mersenne31>("mersenne31", 0xe0a);
    check_inv_div_rows::<Goldilocks>("goldilocks", 0xe0b);
    check_inv_div_rows::<QuadMersenne31>("quad-mersenne31", 0xe0c);
    check_inv_div_rows::<FiniteField<1_000_000_007, 1, Residue>>("residue-u32", 0xe0d);
    check_inv_div_rows::<FiniteField<127, 1, Residue>>("residue-u8", 0xe0e);
    check_inv_div_rows::<FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>>("residue-u64", 0xe0f);
    check_inv_div_rows::<GoldilocksSquared>("goldilocks-squared", 0xe10);
    check_inv_div_rows::<Flat4>("flat4", 0xe11);
    check_inv_div_rows::<Flat12>("flat12", 0xe12);
    check_inv_div_rows::<Flat13>("flat13", 0xe13);
    check_inv_div_rows::<Flat24>("flat24", 0xe14);
    check_inv_div_rows::<Flat32>("flat32", 0xe15);
    check_inv_div_rows::<Flat64>("flat64", 0xe16);
}

#[test]
fn inv_div_all_zero_rows_stay_zero() {
    // An all-zero batch inverts the identity internally but writes zero
    // in every lane; division by an all-zero divisor is all zero.
    for len in [0usize, 1, 64, 65, 128] {
        let zeros = vec![0u8; len];
        let ones = vec![1u8; len];
        let mut got = vec![0xA5u8; len];
        ops::inv_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut got, &zeros);
        assert_eq!(got, zeros, "all-zero inv_into at {len} bytes");
        let mut got = vec![0xA5u8; len];
        ops::div_elementwise_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut got, &ones, &zeros);
        assert_eq!(got, zeros, "divide by all-zero at {len} bytes");
    }
    // Prime-field all-zero rows behave the same way.
    let zeros31 = vec![0u8; 64];
    let mut got = vec![0xA5u8; 64];
    ops::inv_into::<Mersenne31>(&mut got, &zeros31);
    assert_eq!(got, zeros31, "m31 all-zero inv_into");
    let mut got = vec![0xA5u8; 64];
    ops::div_elementwise_into::<Mersenne31>(&mut got, &zeros31, &zeros31);
    assert_eq!(got, zeros31, "m31 zero over zero");
}

#[test]
fn inv_div_accept_raw_prime_aliases() {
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
#[should_panic(expected = "inv_into:")]
fn inv_into_rejects_length_mismatch() {
    ops::inv_into::<FiniteField<2, 8, Polynomial<AES>>>(&mut [0u8; 4], &[0u8; 3]);
}

#[test]
#[should_panic(expected = "inv_assign:")]
fn inv_assign_rejects_partial_trailing_element() {
    ops::inv_assign::<Gf16>(&mut [0u8; 3]);
}

#[test]
#[should_panic(expected = "div_elementwise_into:")]
fn div_elementwise_rejects_divisor_mismatch() {
    ops::div_elementwise_into::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut [0u8; 4],
        &[0u8; 4],
        &[0u8; 3],
    );
}

#[test]
#[should_panic(expected = "div_elementwise_assign:")]
fn div_elementwise_assign_rejects_length_mismatch() {
    ops::div_elementwise_assign::<FiniteField<2, 8, Polynomial<AES>>>(&mut [0u8; 4], &[0u8; 5]);
}

#[test]
#[should_panic(expected = "canonicalize_into")]
fn canonicalize_into_rejects_length_mismatch() {
    ops::canonicalize_into::<MersenneResidue>(&mut [0u8; 8], &[0u8; 4]);
}

#[test]
#[should_panic(expected = "canonicalize_into")]
fn canonicalize_into_rejects_partial_destination_lane() {
    ops::canonicalize_into::<MersenneResidue>(&mut [0u8; 6], &[0u8; 6]);
}

#[test]
fn canonicalize_into_rejects_geometry_before_writing() {
    let mut partial = [0xA5u8; 6];
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ops::canonicalize_into::<MersenneResidue>(&mut partial, &[0x12; 6]);
    }));
    assert!(failure.is_err());
    assert_eq!(partial, [0xA5; 6]);

    let mut mismatch = [0xA5u8; 8];
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ops::canonicalize_into::<MersenneResidue>(&mut mismatch, &[0x12; 4]);
    }));
    assert!(failure.is_err());
    assert_eq!(mismatch, [0xA5; 8]);
}

// ---------------------------------------------------------------------------
// Zero and unit coefficients over noncanonical bytes
// ---------------------------------------------------------------------------

/// Element counts straddling the prime and quadratic lane widths.
const ALIAS_LANES: [usize; 8] = [1, 7, 8, 9, 16, 17, 64, 65];

type MersenneResidue = FiniteField<0x7fff_ffff, 1, Residue>;
type GoldilocksResidue = FiniteField<0xffff_ffff_0000_0001, 1, Residue>;

/// Accumulating with only zero coefficients leaves every destination byte as
/// it was, including bytes that do not encode a canonical element, in every
/// one-shot and prepared row composition.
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
        ops::mul_add_with::<F>(&mut got, &ops::Coeff::new(zero), &src);
        assert_eq!(got, untouched[..row_len], "{}", label("mul_add_with"));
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
    check_zero_accumulation_preserves_destination::<Mersenne31>();
    check_zero_accumulation_preserves_destination::<Goldilocks>();
    check_zero_accumulation_preserves_destination::<QuadMersenne31>();
    check_zero_accumulation_preserves_destination::<MersenneResidue>();
    check_zero_accumulation_preserves_destination::<GoldilocksResidue>();
    check_zero_accumulation_preserves_destination::<FiniteField<101, 1, Residue>>();
    check_zero_accumulation_preserves_destination::<FiniteField<2, 1, Residue>>();
    check_zero_accumulation_preserves_destination::<FiniteField<2, 8, Polynomial<AES>>>();
}

/// Scatter and matrix rows whose coefficients are all zero keep their bytes
/// while the other rows accumulate, one-shot and prepared.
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
fn zero_rows_preserve_noncanonical_destination_bytes() {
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

/// Requires a panic and an unchanged destination, labelled by `case`.
fn rejects_untouched(dst: &[u8], case: &str, op: impl FnOnce(&mut [u8])) {
    let mut got = dst.to_vec();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op(&mut got)));
    outcome.expect_err("invalid geometry must panic");
    assert_eq!(got, dst, "{case}: destination untouched");
}

/// All-zero coefficients do not skip validation: every geometry error the
/// matrix operations report for live coefficients is still reported, before
/// any destination byte changes.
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

/// Overwrite scatter writes zero rows as canonical zero and unit rows as the
/// source bytes verbatim, noncanonical lanes included, and leaves rows past
/// the coefficient list alone.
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
    check_unit_overwrite_scatter_copies_source::<Mersenne31>();
    check_unit_overwrite_scatter_copies_source::<Goldilocks>();
    check_unit_overwrite_scatter_copies_source::<QuadMersenne31>();
    check_unit_overwrite_scatter_copies_source::<FiniteField<101, 1, Residue>>();
    check_unit_overwrite_scatter_copies_source::<FiniteField<2, 1, Residue>>();
    check_unit_overwrite_scatter_copies_source::<MersenneResidue>();
    check_unit_overwrite_scatter_copies_source::<GoldilocksResidue>();
}

/// The fused multi-row routes for the shipped Fan-Paar byte field: scatter,
/// gather, and matrix over one source, many sources, and many terms, across
/// every lane boundary and row-group size the other byte fields sweep.
#[test]
fn fan_paar8_multi_row_ops_match_oracle() {
    const FP8_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let coeff_at = |j: usize| Elem::<FanPaar8Field>::from_raw(FP8_COEFFS[j % FP8_COEFFS.len()]);

    for &len in &[1usize, 16, 17, 32, 33, 64, 65, 128, 129] {
        let src = noise(len, 0x5f11);

        // Scatter: one source into a flat row buffer.
        for &nrows in &[1usize, 3, 8, 9, 13] {
            let coeffs: Vec<Elem<FanPaar8Field>> = (0..nrows).map(coeff_at).collect();
            let initial_rows = noise(len * nrows, 0x5f12);
            let mut rows = initial_rows.clone();
            let mut want = rows.clone();
            ops::mul_add_scatter::<FanPaar8Field>(&mut rows, len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(len).zip(&coeffs) {
                oracle_mul_add::<FanPaar8Field>(row, coeff, &src);
            }
            assert_eq!(rows, want, "scatter: len {len} nrows {nrows}");

            // Prepared plan: the prepared byte is the raw coefficient.
            #[cfg(feature = "alloc")]
            {
                let vector = ops::CoeffVec::<FanPaar8Field>::new(&coeffs);
                let mut plan_rows = initial_rows.clone();
                ops::mul_add_scatter_with::<FanPaar8Field>(
                    &mut plan_rows,
                    len,
                    vector.as_ref(),
                    &src,
                );
                assert_eq!(plan_rows, want, "scatter plan: len {len} nrows {nrows}");
            }
        }

        // Gather: many sources folded into one row.
        for &nterms in &[0usize, 1, 2, 3, 4, 8, 9, 17] {
            let sources: Vec<Vec<u8>> =
                (0..nterms).map(|t| noise(len, 0x5f13 + t as u64)).collect();
            let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
            let coeffs: Vec<Elem<FanPaar8Field>> = (0..nterms).map(coeff_at).collect();
            let initial = noise(len, 0x5f14);
            let mut dst = initial.clone();
            let mut want = dst.clone();
            ops::mul_add_gather::<FanPaar8Field>(&mut dst, &coeffs, &srcs);
            for (&coeff, &src) in coeffs.iter().zip(&srcs) {
                oracle_mul_add::<FanPaar8Field>(&mut want, coeff, src);
            }
            assert_eq!(dst, want, "gather: len {len} nterms {nterms}");

            // Prepared plan: same fixture set, prepared once.
            #[cfg(feature = "alloc")]
            if nterms > 0 {
                let vector = ops::CoeffVec::<FanPaar8Field>::new(&coeffs);
                let mut plan_dst = initial.clone();
                ops::mul_add_gather_with::<FanPaar8Field>(&mut plan_dst, vector.as_ref(), &srcs);
                assert_eq!(plan_dst, want, "gather plan: len {len} nterms {nterms}");
            }
        }

        // Matrix: many terms over many destination rows.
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
                let mut want = rows.clone();
                ops::mul_add_matrix::<FanPaar8Field>(&mut rows, len, nrows, &terms);
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(len).zip(coeffs) {
                        oracle_mul_add::<FanPaar8Field>(row, coeff, src);
                    }
                }
                assert_eq!(
                    rows, want,
                    "matrix: len {len} nrows {nrows} nterms {nterms}"
                );

                // Prepared flat plan over the same source-major
                // coefficients (term t's nrows coefficients precede
                // term t + 1's).
                #[cfg(feature = "alloc")]
                if nterms > 0 {
                    let flat: Vec<Elem<FanPaar8Field>> =
                        coeff_sets.iter().flat_map(|c| c.iter().copied()).collect();
                    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                    let matrix =
                        ops::CoeffMatrix::<FanPaar8Field>::from_source_major(nterms, nrows, &flat);
                    let mut plan_rows = initial_rows.clone();
                    ops::mul_add_matrix_with::<FanPaar8Field>(
                        &mut plan_rows,
                        len,
                        &matrix,
                        &src_refs,
                    );
                    assert_eq!(
                        plan_rows, want,
                        "matrix plan: len {len} nrows {nrows} nterms {nterms}"
                    );
                }
            }
        }
    }
}

/// No-op Fan-Paar byte multi-row shapes leave every destination byte
/// untouched: empty and zero-length inputs, zero-row and zero-term matrices,
/// and all-zero coefficient sets, in both the raw and prepared forms.
#[test]
fn fan_paar8_multi_row_noop_shapes_leave_destinations_untouched() {
    let len = 64;
    let nrows = 4;
    let src = noise(len, 0x5f21);
    let source = noise(len, 0x5f22);
    let zeros = [Elem::<FanPaar8Field>::ZERO; 4];
    let zero_refs: [&[u8]; 4] = [&source; 4];
    let sentinel_rows = vec![0xA5u8; len * nrows];
    let sentinel_row = vec![0x5Au8; len];
    let mut rows;
    let mut dst;

    // Zero-length scatter: no row bytes exist to touch.
    let mut empty_rows: Vec<u8> = Vec::new();
    ops::mul_add_scatter::<FanPaar8Field>(&mut empty_rows, 0, &zeros, &[]);
    assert!(empty_rows.is_empty(), "zero-length scatter wrote rows");

    // All-zero scatter, raw and prepared.
    rows = sentinel_rows.clone();
    ops::mul_add_scatter::<FanPaar8Field>(&mut rows, len, &zeros, &src);
    assert_eq!(rows, sentinel_rows, "all-zero scatter touched rows");
    #[cfg(feature = "alloc")]
    {
        let zero_vector = ops::CoeffVec::<FanPaar8Field>::new(&zeros);
        rows = sentinel_rows.clone();
        ops::mul_add_scatter_with::<FanPaar8Field>(&mut rows, len, zero_vector.as_ref(), &src);
        assert_eq!(rows, sentinel_rows, "all-zero scatter plan touched rows");
    }

    // All-zero gather, raw and prepared.
    dst = sentinel_row.clone();
    ops::mul_add_gather::<FanPaar8Field>(&mut dst, &zeros, &zero_refs);
    assert_eq!(dst, sentinel_row, "all-zero gather touched dst");
    #[cfg(feature = "alloc")]
    {
        let zero_vector = ops::CoeffVec::<FanPaar8Field>::new(&zeros);
        dst = sentinel_row.clone();
        ops::mul_add_gather_with::<FanPaar8Field>(&mut dst, zero_vector.as_ref(), &zero_refs);
        assert_eq!(dst, sentinel_row, "all-zero gather plan touched dst");
    }

    // Empty gather, raw and prepared: no terms at all.
    dst = sentinel_row.clone();
    ops::mul_add_gather::<FanPaar8Field>(&mut dst, &[], &[]);
    assert_eq!(dst, sentinel_row, "empty gather touched dst");
    #[cfg(feature = "alloc")]
    {
        let empty_vector = ops::CoeffVec::<FanPaar8Field>::new(&[]);
        dst = sentinel_row.clone();
        ops::mul_add_gather_with::<FanPaar8Field>(&mut dst, empty_vector.as_ref(), &[]);
        assert_eq!(dst, sentinel_row, "empty gather plan touched dst");
    }

    // All-zero matrix, raw and prepared.
    let zero_terms: [(&[Elem<FanPaar8Field>], &[u8]); 1] = [(&zeros[..], &source[..])];
    rows = sentinel_rows.clone();
    ops::mul_add_matrix::<FanPaar8Field>(&mut rows, len, nrows, &zero_terms);
    assert_eq!(rows, sentinel_rows, "all-zero matrix touched rows");
    #[cfg(feature = "alloc")]
    {
        let zero_matrix = ops::CoeffMatrix::<FanPaar8Field>::from_source_major(1, nrows, &zeros);
        rows = sentinel_rows.clone();
        ops::mul_add_matrix_with::<FanPaar8Field>(&mut rows, len, &zero_matrix, &zero_refs[..1]);
        assert_eq!(rows, sentinel_rows, "all-zero matrix plan touched rows");
    }

    // Zero-term matrix, raw and prepared.
    rows = sentinel_rows.clone();
    ops::mul_add_matrix::<FanPaar8Field>(&mut rows, len, nrows, &[]);
    assert_eq!(rows, sentinel_rows, "zero-term matrix touched rows");
    #[cfg(feature = "alloc")]
    {
        let empty_matrix = ops::CoeffMatrix::<FanPaar8Field>::from_source_major(0, nrows, &[]);
        rows = sentinel_rows.clone();
        ops::mul_add_matrix_with::<FanPaar8Field>(&mut rows, len, &empty_matrix, &[]);
        assert_eq!(rows, sentinel_rows, "zero-term matrix plan touched rows");
    }

    // Zero-row matrix, raw and prepared: no destination rows exist, so a
    // term supplies zero coefficients per row.
    let empty_term: [(&[Elem<FanPaar8Field>], &[u8]); 1] = [(&[], &source[..])];
    rows = sentinel_rows.clone();
    ops::mul_add_matrix::<FanPaar8Field>(&mut rows, len, 0, &empty_term);
    assert_eq!(rows, sentinel_rows, "zero-row matrix touched rows");
    #[cfg(feature = "alloc")]
    {
        let zero_row_matrix = ops::CoeffMatrix::<FanPaar8Field>::from_source_major(1, 0, &[]);
        rows = sentinel_rows.clone();
        ops::mul_add_matrix_with::<FanPaar8Field>(
            &mut rows,
            len,
            &zero_row_matrix,
            &zero_refs[..1],
        );
        assert_eq!(rows, sentinel_rows, "zero-row matrix plan touched rows");
    }
}

// ---------------------------------------------------------------------------
// Flat polynomial rows outside the frozen small degrees
// ---------------------------------------------------------------------------

/// The whole public operation surface of each flat word width against the
/// elementwise oracle, including the padded degrees whose lanes carry bits
/// above the field degree.
#[test]
fn flat_binary_public_ops_match_oracle() {
    // Rows whose storage width equals their degree accept raw noise as
    // canonical lanes, so the elementwise oracle applies directly. The
    // padded degrees run the same shapes over canonical lanes in
    // `flat_padded_lanes_mask_padding_bits`.
    check_wide_field_ops::<Flat16>(&[
        Elem::<Flat16>::ZERO,
        Elem::<Flat16>::ONE,
        Elem::<Flat16>::from_raw(0xA55A),
    ]);
    check_wide_field_ops::<Flat32>(&[
        Elem::<Flat32>::ZERO,
        Elem::<Flat32>::ONE,
        Elem::<Flat32>::from_raw(0xA55A_1234),
    ]);
    check_wide_field_ops::<Flat64>(&[
        Elem::<Flat64>::ZERO,
        Elem::<Flat64>::ONE,
        Elem::<Flat64>::from_raw(0xA55A_1234_DEAD_BEEF),
    ]);
}

/// Padding bits above a padded degree are accepted on every lane: decoding
/// masks them, equality and zero tests see the masked value, and
/// canonicalization rewrites the lane. The zero and unit coefficient
/// shortcuts stay byte-preserving; every other coefficient emits canonical
/// lanes.
fn check_padded_flat_lanes<F: FieldBuffer>(tag: &str, seed: u64) {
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

    // The bits at and above the degree inside each lane's top byte.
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

    // A lane holding only padding bits decodes to zero.
    let mut padding_lanes = vec![0u8; len];
    for lane in padding_lanes.chunks_exact_mut(F::BYTES) {
        lane[F::BYTES - 1] = pad_mask;
    }
    let padding = padding_lanes;
    assert!(ops::is_zero::<F>(&padding), "{tag}: padding is zero");
    let mut padding_fixed = padding.clone();
    ops::canonicalize_assign::<F>(&mut padding_fixed);
    assert!(
        ops::is_zero::<F>(&padding_fixed),
        "{tag}: padding canonicalizes to zero"
    );

    let dst = noise(len, seed);
    let src = noise(len, seed + 1);

    // The zero coefficient leaves the destination untouched.
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ZERO, &src);
    assert_eq!(got, dst, "{tag}: zero coefficient");

    // The unit coefficient is a byte-preserving XOR of the source.
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ONE, &src);
    let mut want = dst.clone();
    for (d, s) in want.iter_mut().zip(&src) {
        *d ^= s;
    }
    assert_eq!(got, want, "{tag}: unit coefficient");

    // Every other coefficient decodes, multiplies, and encodes canonically.
    let coeff = values[1];
    assert!(!coeff.is_zero() && !coeff.is_one(), "{tag}: nontrivial");
    let mut got = dst.clone();
    ops::mul_add::<F>(&mut got, coeff, &src);
    let mut want = dst.clone();
    oracle_mul_add::<F>(&mut want, coeff, &src);
    assert_eq!(got, want, "{tag}: nontrivial coefficient");

    // mul_into: zero fills, one copies bytes verbatim, else canonical lanes.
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

    // Value-level shapes over canonical lanes: scatter, gather, matrix,
    // elementwise products, and a prepared coefficient.
    let mut src_canonical = noise(len, seed + 2);
    ops::canonicalize_assign::<F>(&mut src_canonical);
    let coeffs = [values[0], values[1], values[2]];

    let mut rows = canonical.clone();
    rows.extend_from_slice(&canonical);
    rows.extend_from_slice(&canonical);
    let mut rows_want = rows.clone();
    for (row, &c) in rows_want.chunks_exact_mut(len).zip(&coeffs) {
        oracle_mul_add::<F>(row, c, &src_canonical);
    }
    ops::mul_add_scatter::<F>(&mut rows, len, &coeffs, &src_canonical);
    assert_eq!(rows, rows_want, "{tag}: scatter");

    let sources = [src_canonical.as_slice(), canonical.as_slice()];
    let gather_coeffs = [values[2], values[1]];
    let mut gather = canonical.clone();
    let mut gather_want = gather.clone();
    for (&c, source) in gather_coeffs.iter().zip(sources) {
        oracle_mul_add::<F>(&mut gather_want, c, source);
    }
    ops::mul_add_gather::<F>(&mut gather, &gather_coeffs, &sources);
    assert_eq!(gather, gather_want, "{tag}: gather");

    let nrows = 3usize;
    let mut matrix = canonical.clone();
    matrix.extend_from_slice(&canonical);
    matrix.extend_from_slice(&canonical);
    let reverse = [values[2], values[1], values[0]];
    let terms = [
        (&values[..nrows], src_canonical.as_slice()),
        (&reverse[..], canonical.as_slice()),
    ];
    let mut matrix_want = matrix.clone();
    for &(term_coeffs, source) in &terms {
        for (row, &c) in matrix_want.chunks_exact_mut(len).zip(term_coeffs) {
            oracle_mul_add::<F>(row, c, source);
        }
    }
    ops::mul_add_matrix::<F>(&mut matrix, len, nrows, &terms);
    assert_eq!(matrix, matrix_want, "{tag}: matrix");

    let mut elementwise = vec![0u8; len];
    ops::mul_elementwise_into::<F>(&mut elementwise, &canonical, &src_canonical);
    let mut elementwise_want = vec![0u8; len];
    for ((d, a), b) in elementwise_want
        .chunks_exact_mut(F::BYTES)
        .zip(canonical.chunks_exact(F::BYTES))
        .zip(src_canonical.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(a).mul(F::decode(b)));
    }
    assert_eq!(elementwise, elementwise_want, "{tag}: elementwise");

    let prepared = ops::Coeff::<F>::new(values[1]);
    let mut got = canonical.clone();
    ops::mul_add_with::<F>(&mut got, &prepared, &src_canonical);
    let mut want = canonical.clone();
    oracle_mul_add::<F>(&mut want, values[1], &src_canonical);
    assert_eq!(got, want, "{tag}: prepared coefficient");
}

#[test]
fn flat_padded_lanes_mask_padding_bits() {
    check_padded_flat_lanes::<Flat2>("flat2", 0x8101);
    check_padded_flat_lanes::<Flat4>("flat4", 0x8102);
    check_padded_flat_lanes::<Flat12>("flat12", 0x8103);
    check_padded_flat_lanes::<Flat13>("flat13", 0x8104);
    check_padded_flat_lanes::<Flat24>("flat24", 0x8105);
}

/// `canonicalize_into` writes the canonical encoding of one row into
/// another: dirty noise, modulus aliases, padding bits, and one already
/// canonical lane, at lane counts that straddle the portable and SIMD
/// canonicalization widths. Each lane must equal the scalar round trip
/// `encode(decode(lane))`, independent of the crate's canonicalization.
fn check_canonicalize_into<F: FieldBuffer>(tag: &str, seed: u64) {
    for (case, lanes) in [0usize, 1, 7, 8, 9, 31, 33, 67].into_iter().enumerate() {
        let len = lanes * F::BYTES;
        let mut src = noise(len, seed ^ case as u64);
        if lanes > 0 {
            let value = Elem::<F>::from_index(1).expect("index below the order");
            F::encode(&mut src[..F::BYTES], value);
        }
        let original = src.clone();
        let mut want = src.clone();
        ops::canonicalize_assign::<F>(&mut want);
        let mut got = vec![0xA5u8; len];
        ops::canonicalize_into::<F>(&mut got, &src);
        assert_eq!(got, want, "{tag}: lanes={lanes}");
        for (got_lane, src_lane) in got.chunks_exact(F::BYTES).zip(src.chunks_exact(F::BYTES)) {
            let mut lane = vec![0u8; F::BYTES];
            F::encode(&mut lane, F::decode(src_lane));
            assert_eq!(got_lane, lane, "{tag}: lanes={lanes}");
        }
        assert_eq!(src, original, "{tag}: src changed at lanes={lanes}");
    }
}

#[test]
fn canonicalize_into_matches_copy_then_canonicalize_across_families() {
    check_canonicalize_into::<Flat12>("flat12", 0x9101);
    check_canonicalize_into::<Flat13>("flat13", 0x9102);
    check_canonicalize_into::<Flat24>("flat24", 0x9103);
    check_canonicalize_into::<Gf16>("tower16", 0x9104);
    check_canonicalize_into::<FanPaar8Field>("fanpaar8", 0x9105);
    check_canonicalize_into::<FiniteField<2, 8, Normal<0x11B, 0x20>>>("normal", 0x9106);
    check_canonicalize_into::<FiniteField<2, 8, Cantor<0x11B, 0x20>>>("cantor", 0x9107);
    check_canonicalize_into::<FiniteField<7, 1, Residue>>("residue7", 0x9108);
    check_canonicalize_into::<MersenneResidue>("m31-residue", 0x9109);
    check_canonicalize_into::<Mersenne31>("m31", 0x910a);
    check_canonicalize_into::<Goldilocks>("goldilocks", 0x910b);
    check_canonicalize_into::<QuadMersenne31>("qm31", 0x910c);
    check_canonicalize_into::<GoldilocksSquared>("goldilocks-squared", 0x910d);
    check_canonicalize_into::<Custom16Row>("packed16", 0x910e);
}

/// Random noise almost never names a Goldilocks alias, so the first, middle,
/// and last lane of each row are overwritten with `p`, `p + 1`, and
/// `u64::MAX` — in every coordinate of the `Components` row — at lane counts
/// that straddle the portable and SIMD widths. Every lane still has to equal
/// the scalar round trip.
#[test]
fn canonicalize_into_reduces_goldilocks_aliases() {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const ALIASES: [u64; 3] = [P, P + 1, u64::MAX];

    fn check<F: FieldBuffer>(tag: &str, words: usize) {
        assert_eq!(F::BYTES, 8 * words, "{tag}: long-lane width");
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
                assert_eq!(got_lane, want, "{tag}: lanes={lanes} at lane {index}");
                if injected.contains(&index) {
                    assert_ne!(got_lane, src_lane, "{tag}: alias at lane {index} is raw");
                }
            }
            assert_eq!(src, original, "{tag}: src changed at lanes={lanes}");
        }
    }
    check::<Goldilocks>("goldilocks", 1);
    check::<GoldilocksSquared>("goldilocks-squared", 2);
}

/// Padded flat rows canonicalize through `canonicalize_into`: padding-only
/// lanes become canonical zero bytes and canonical rows copy unchanged. The
/// ordered-basis rows of degree two and four share the one-byte lane.
#[test]
fn flat_padded_lanes_canonicalize_into_a_separate_row() {
    fn check<F: FieldBuffer>(tag: &str) {
        assert!(
            F::DEGREE < F::STORAGE_BITS,
            "{tag}: a padded row has bits above its degree"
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
        assert!(ops::is_zero::<F>(&padding), "{tag}: padding is zero");
        let mut got = vec![0xA5u8; len];
        ops::canonicalize_into::<F>(&mut got, &padding);
        assert!(got.iter().all(|&byte| byte == 0), "{tag}: padding zeroes");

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
        assert_eq!(got, canonical, "{tag}: canonical rows copy unchanged");
    }
    check::<Flat2>("flat2");
    check::<Flat4>("flat4");
    check::<Flat12>("flat12");
    check::<Flat13>("flat13");
    check::<Flat24>("flat24");
    check::<FiniteField<2, 2, Normal<0x7, 2>>>("normal2");
    check::<FiniteField<2, 4, Normal<0x13, 8>>>("normal4");
    check::<FiniteField<2, 2, Cantor<0x7, 2>>>("cantor2");
    check::<FiniteField<2, 4, Cantor<0x13, 8>>>("cantor4");
}

/// The new rows report the portable backend and accept empty rows.
#[test]
fn flat_rows_report_scalar_and_accept_empty_rows() {
    assert_eq!(fgf::backend_for::<Flat12>(), fgf::Backend::Scalar);
    assert_eq!(fgf::backend_for::<Flat13>(), fgf::Backend::Scalar);
    assert_eq!(fgf::backend_for::<Flat64>(), fgf::Backend::Scalar);
    assert!(ops::is_zero::<Flat12>(&[]));
    assert!(ops::is_equal::<Flat13>(&[], &[]));
    ops::canonicalize_assign::<Flat24>(&mut []);
    ops::mul_add::<Flat64>(&mut [], Elem::<Flat64>::ONE, &[]);
    ops::mul_into::<Flat12>(&mut [], Elem::<Flat12>::ZERO, &[]);
}

/// Deterministic batch entries for the batch-inversion cases: every fifth
/// entry is zero and the rest lie in `1..ORDER`.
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

/// One field's batch-inversion case run: the scalar `inv` oracle over both
/// public forms, dirty destination and dirty scratch never leaking into the
/// result, and slots past the count in an oversized scratch left untouched.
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
    for &count in &[2usize, 3, 8, 17, 33] {
        let tag = format!("{tag} {count}");
        check_batch_invert::<F>(&tag, &batch_values::<F>(count, 0x52 + count as u64));
    }
}

/// The batch inversions match the scalar oracle across the binary families:
/// the AES byte field, the Rijndael towers, and the padded Fan-Paar rows.
#[test]
fn batch_invert_scratch_matches_the_scalar_oracle_over_binary_rows() {
    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    type Rijndael16Tower = FiniteField<2, 16, Extension<Rijndael16, 2>>;
    type Rijndael64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;
    type FanPaar2Tower = FiniteField<2, 2, Extension<FanPaar2, 2>>;
    type FanPaar4Tower = FiniteField<2, 4, Extension<FanPaar4, 2>>;

    check_batch_invert_geometry::<Aes8>("aes8");
    check_batch_invert_geometry::<Rijndael16Tower>("rijndael16");
    check_batch_invert_geometry::<Rijndael64Tower>("rijndael64");
    check_batch_invert_geometry::<FanPaar2Tower>("fanpaar2");
    check_batch_invert_geometry::<FanPaar4Tower>("fanpaar4");
}

/// The batch inversions match the scalar oracle across the odd
/// characteristic families.
#[test]
fn batch_invert_scratch_matches_the_scalar_oracle_over_prime_rows() {
    check_batch_invert_geometry::<Mersenne31>("m31");
    check_batch_invert_geometry::<Goldilocks>("goldilocks");
    check_batch_invert_geometry::<QuadMersenne31>("qm31");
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

// ---------------------------------------------------------------------------
// additive butterflies
// ---------------------------------------------------------------------------

/// Independent per-lane forward butterfly: `low ← u + c·v`, `high ← v + low`.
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

/// Independent per-lane inverse butterfly: `high ← v + u`, `low ← u + c·high`.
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

/// Canonical packed lanes of `F`: deterministic indices below the order,
/// encoded through the field's own representation. Sub-byte flat rows keep
/// their padding bits zero, the form the kernels require.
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

/// Differential butterfly sweep over one binary field: the oracles above,
/// prepared forms matching the raw coefficient, the zero and unit
/// coefficients, and both directional round trips, at every length in
/// [`LENGTHS`] the field's lanes divide.
fn butterfly_differential_for<F: BinaryField + FieldBuffer>(tag: &str) {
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

// ---------------------------------------------------------------------------
// butterfly stage
// ---------------------------------------------------------------------------

/// Raw prime-field lane words that alias the modulus or exceed it: every
/// decoded value is legal and every stage output must re-encode canonically.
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

/// Packs one lane word per element: the low `F::BYTES` bytes of each word,
/// cycling through the list.
fn packed_raw_lanes<F: FieldBuffer>(lanes: usize, words: &[u64]) -> Vec<u8> {
    let mut rows = Vec::with_capacity(lanes * F::BYTES);
    for k in 0..lanes {
        let bytes = words[k % words.len()].to_le_bytes();
        rows.extend_from_slice(&bytes[..F::BYTES]);
    }
    rows
}

/// Independent butterfly expectation: per-lane scalar `Elem` arithmetic over
/// the whole block layout, producing canonical bytes.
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

/// Deterministic twiddle elements: zero, one, and index-derived spread.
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

/// The stage matches independent per-lane arithmetic on every listed
/// presentation, over several row lengths, halves, and two blocks, with raw
/// alias lanes in and canonical lanes out.
#[test]
fn butterfly_dit_stage_matches_scalar_oracle() {
    const BLOCKS: usize = 2;
    fn run<F: FieldBuffer>(label: &str, raw_words: Option<Vec<u64>>) {
        let elem_bytes = F::BYTES;
        for &row_elems in &[1usize, 2, 3, 4, 5, 8, 9, 16, 17] {
            let row_len = row_elems * elem_bytes;
            for &half in &[1usize, 2, 4] {
                let twiddles = butterfly_twiddles::<F>(half);
                let lanes_per_row = row_elems;
                let block_elems = 2 * half * lanes_per_row;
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

/// Zero and unit twiddles canonicalize the raw rows too: `t = 0` reduces
/// both rows of the pair to their canonical residues and `t = 1` folds them
/// exactly, so no caller needs a canonicalization pre-pass.
#[test]
fn butterfly_dit_stage_canonicalizes_raw_lanes_on_zero_and_unit_twiddles() {
    type F = FiniteField<1_000_000_007, 1>;
    let raw = packed_raw_lanes::<F>(8, &prime_lane_words(1_000_000_007));
    for raw_twiddle in [0u64, 1] {
        let twiddles = [Elem::<F>::from_raw(raw_twiddle)];
        let mut got = raw.clone();
        ops::butterfly_dit_stage::<F>(&mut got, 4, &twiddles);
        for lane in got.chunks_exact(4) {
            let stored = u32::from_le_bytes(lane.try_into().unwrap());
            assert!(
                stored < 1_000_000_007,
                "twiddle {raw_twiddle}: lane {stored} is not canonical"
            );
        }
        let want = butterfly_expectation::<F>(&raw, 4, &twiddles);
        assert_eq!(got, want, "twiddle {raw_twiddle}: stage values");
    }
    // With the unit twiddle the values fold, not copy: `low' = low + high`.
    let twiddles = [Elem::<F>::ONE];
    let mut got = raw.clone();
    ops::butterfly_dit_stage::<F>(&mut got, 4, &twiddles);
    let want = butterfly_expectation::<F>(&raw, 4, &twiddles);
    assert_eq!(got, want);
}

/// An empty row buffer is a valid no-op after geometry validation.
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

/// The prepared form matches the unprepared stage, including through one
/// `slice` window of a larger coefficient vector whose neighbours hold
/// different coefficients.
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

/// Four-byte routing edges: rows at and around the AVX2 and AVX-512 stage
/// floors, and twiddle counts across the unprepared form's prepared-word
/// stack chunk, against the independent oracle on GF(0xFFF00001).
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
fn butterfly_matches_the_oracle_on_every_binary_family() {
    butterfly_differential_for::<FiniteField<2, 8, Polynomial<AES>>>("gf2p8-aes");
    butterfly_differential_for::<FiniteField<2, 8, Polynomial<RS>>>("gf2p8-rs");
    butterfly_differential_for::<Gf16>("gf2p16-rijndael");
    butterfly_differential_for::<Gf32>("gf2p32-rijndael");
    butterfly_differential_for::<Gf64>("gf2p64-rijndael");
    butterfly_differential_for::<FanPaar8Field>("gf2p8-fanpaar");
    butterfly_differential_for::<FanPaar16Field>("gf2p16-fanpaar");
    butterfly_differential_for::<Flat2>("flat2");
    butterfly_differential_for::<Flat16>("flat16");
    butterfly_differential_for::<FiniteField<2, 2, Normal<0x7, 2>>>("normal2");
    butterfly_differential_for::<FiniteField<2, 4, Cantor<0x13, 8>>>("cantor4");
    butterfly_differential_for::<Custom8Row>("custom-gf8-extension");
    butterfly_differential_for::<Custom32Row>("custom-gf32-extension");
}

#[test]
#[should_panic(expected = "butterfly_additive_forward_assign: low")]
fn butterfly_forward_rejects_mismatched_lanes() {
    let mut low = [0u8; 8];
    let mut high = [0u8; 9];
    ops::butterfly_additive_forward_assign::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut low,
        &mut high,
        <Elem<FiniteField<2, 8, Polynomial<AES>>> as FieldElem>::ZERO,
    );
}

/// Bad geometry rejects before any write, leaving the rows byte-identical.
#[test]
fn butterfly_dit_stage_rejects_geometry_without_writing() {
    type F = FiniteField<1_000_000_007, 1>;
    let rows_before = vec![0x5Au8; 32];
    let twiddles = butterfly_twiddles::<F>(3);
    let cases: [(usize, usize, &str); 4] = [
        (0, 2, "row_len is 0"),
        (3, 2, "not a whole number"),
        (4, 0, "twiddles is empty"),
        (4, 3, "not a whole number of"),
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
}

#[test]
#[should_panic(expected = "butterfly_dit_stage: row_len is 0")]
fn butterfly_dit_stage_rejects_zero_row_len() {
    let mut rows = [0u8; 16];
    ops::butterfly_dit_stage::<FiniteField<2, 8, Polynomial<AES>>>(
        &mut rows,
        0,
        &[Elem::<FiniteField<2, 8, Polynomial<AES>>>::ONE],
    );
}

#[test]
#[should_panic(expected = "butterfly_additive_inverse_assign: low")]
fn butterfly_inverse_rejects_a_partial_trailing_element() {
    let mut low = [0u8; 1];
    let mut high = [0u8; 1];
    ops::butterfly_additive_inverse_assign::<Gf16>(
        &mut low,
        &mut high,
        <Elem<Gf16> as FieldElem>::ZERO,
    );
}

#[test]
#[should_panic(expected = "butterfly_additive_forward_assign_with: low")]
fn butterfly_prepared_rejects_mismatched_lanes() {
    let mut low = [0u8; 4];
    let mut high = [0u8; 8];
    let prepared = ops::Coeff::<Gf16>::new(<Elem<Gf16> as FieldElem>::ZERO);
    ops::butterfly_additive_forward_assign_with::<Gf16>(&mut low, &mut high, &prepared);
}

#[test]
#[should_panic(expected = "butterfly_additive_inverse_assign_with: low")]
fn butterfly_prepared_rejects_a_partial_trailing_element() {
    let mut low = [0u8; 1];
    let mut high = [0u8; 1];
    let prepared = ops::Coeff::<Gf16>::new(<Elem<Gf16> as FieldElem>::ZERO);
    ops::butterfly_additive_inverse_assign_with::<Gf16>(&mut low, &mut high, &prepared);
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

#[test]
#[should_panic(expected = "butterfly_dit_stage: row_len of 3 bytes is not a whole number")]
fn butterfly_dit_stage_rejects_partial_lane_row_len() {
    let mut rows = [0u8; 24];
    ops::butterfly_dit_stage::<Gf16>(&mut rows, 3, &[Elem::<Gf16>::ONE]);
}

#[test]
#[should_panic(expected = "butterfly_dit_stage: twiddles is empty")]
fn butterfly_dit_stage_rejects_empty_twiddles() {
    let mut rows = [0u8; 8];
    ops::butterfly_dit_stage::<FiniteField<2, 8, Polynomial<AES>>>(&mut rows, 8, &[]);
}

#[test]
#[should_panic(
    expected = "butterfly_dit_stage: rows of 4 bytes is not a whole number of 16-byte blocks"
)]
fn butterfly_dit_stage_rejects_partial_block() {
    let mut rows = [0u8; 4];
    ops::butterfly_dit_stage::<FiniteField<1_000_000_007, 1>>(
        &mut rows,
        4,
        &[Elem::<FiniteField<1_000_000_007, 1>>::ONE; 2],
    );
}

#[test]
#[should_panic(expected = "overflows usize")]
fn butterfly_dit_stage_rejects_block_length_overflow() {
    ops::butterfly_dit_stage::<FiniteField<1_000_000_007, 1>>(
        &mut [],
        usize::MAX - 3,
        &[Elem::<FiniteField<1_000_000_007, 1>>::ONE; 4],
    );
}

#[cfg(feature = "alloc")]
#[test]
#[should_panic(expected = "butterfly_dit_stage_with: twiddles is empty")]
fn butterfly_dit_stage_with_names_the_operation() {
    let vector = ops::CoeffVec::<FiniteField<1_000_000_007, 1>>::new(&[]);
    let mut rows: Vec<u8> = Vec::new();
    ops::butterfly_dit_stage_with::<FiniteField<1_000_000_007, 1>>(&mut rows, 4, vector.as_ref());
}
