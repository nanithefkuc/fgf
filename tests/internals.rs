//! End-to-end differential tests for the token-gated `internals` surface.
//!
//! Both differential suites call architecture entries past dispatch. This
//! suite exercises the feature-gated facade as an external `internals`
//! consumer, through the shared request-bounded tier gate: every arithmetic
//! differential runs via [`tier_gate::run_entry`], which materializes the
//! entry's capability token only when the host ceiling and the
//! `SIMD_BACKEND` request ceiling allow the entry's tier, and reports
//! `kernel_differential executed tier=… entry=…` after a successful body.
//! Entries above the request ceiling skip, so a test spanning several tiers
//! still executes every allowed weaker tier. Geometry-panic and allocation
//! checks go through [`tier_gate::summon`] instead and earn no receipts. The
//! file also holds the direct gather-offset validation cases and the tier
//! capability queries that read `internals` state.
//!
//! Destinations are seeded with nonzero noise before every overwrite
//! operation so an accumulation-into-destination bug cannot agree with the
//! overwrite oracle.

#![cfg(all(feature = "simd", feature = "std", target_arch = "x86_64"))]
#![allow(clippy::cast_possible_truncation)]
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use fgf::binary::{AES, Polynomial, RS};
#[cfg(feature = "simd512")]
use fgf::internals::kernel::X64V4xToken;
use fgf::internals::kernel::gf8::Prepared;
use fgf::internals::kernel::scalar;
use fgf::internals::kernel::tables::{TowerCoeff, TowerTables, isomorphism_to_aes, scale_table};
use fgf::internals::kernel::x86::residue::avx2 as res_avx2;
#[cfg(feature = "simd512")]
use fgf::internals::kernel::x86::residue::avx512 as res_avx512;
use fgf::internals::kernel::x86::{goldilocks as gld, quad_mersenne31 as qm31};
use fgf::internals::kernel::{FlatMatrix, X64V3Token, x86};
use fgf::{Elem, FiniteField};

#[path = "../src/kernel/tests/fixtures.rs"]
mod fixtures;

use fixtures::noise_odd_seed as noise;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use fgf::internals::kernel::FGF_TIERS;
#[path = "../src/kernel/tests/tier_gate.rs"]
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod tier_gate;

#[path = "internals/goldilocks_wrap.rs"]
mod goldilocks_wrap;

type Gf16 = fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;

/// Byte lengths straddling the 16/32-byte lane boundaries and tails.
#[cfg(not(miri))]
const LENGTHS8: &[usize] = fixtures::LANE_BOUNDARY_LENGTHS;
/// Truncated under Miri; the long rows only multiply interpreted bytes.
#[cfg(miri)]
const LENGTHS8: &[usize] = &[0, 1, 15, 16, 17, 32, 33];
/// Even lengths for GF(2^16)-shaped kernels.
#[cfg(not(miri))]
const LENGTHS16: &[usize] = fixtures::EVEN_BYTE_LENGTHS;
/// Truncated under Miri on the same terms as `LENGTHS8`.
#[cfg(miri)]
const LENGTHS16: &[usize] = &[0, 2, 30, 32, 34];
/// Row counts straddling the blocked kernels' four/two/one row groups.
#[cfg(not(miri))]
const ROW_COUNTS: &[usize] = fixtures::ROW_GROUP_COUNTS;
/// Truncated under Miri; every row window keeps the offset-row residue.
#[cfg(miri)]
const ROW_COUNTS: &[usize] = &[1, 2, 4, 5];
/// 617 bytes: six 96-byte three-lane tiles, one whole 32-byte lane, a tail.
#[cfg(not(miri))]
const ROW_LENS: &[usize] = fixtures::ROW_LENGTHS;
/// Truncated under Miri: the long row only multiplies interpreted bytes.
#[cfg(miri)]
const ROW_LENS: &[usize] = &[2, 32, 34];
/// Truncated under Miri on the same terms as `ROW_LENS`.
#[cfg(not(miri))]
const EVEN_ROW_LENS: &[usize] = fixtures::EVEN_ROW_LENGTHS;
#[cfg(miri)]
const EVEN_ROW_LENS: &[usize] = &[2, 32, 34];
#[cfg(not(miri))]
const NTERMS: &[usize] = fixtures::TERM_COUNTS;
/// Truncated under Miri; the last count keeps the scratch-staging seam.
#[cfg(miri)]
const NTERMS: &[usize] = &[1, 2, 9];

/// GF(2^8) coefficients over one polynomial: both short-circuits, the
/// extremes, a spread; four values under Miri.
fn gf8_coeffs<const POLY: u128>() -> Vec<Elem<FiniteField<2, 8, Polynomial<POLY>>>> {
    #[cfg(miri)]
    let raw = [0u8, 1, 0x53, 0xff];
    #[cfg(not(miri))]
    let raw = fixtures::GF8_COEFFICIENTS;
    raw.iter()
        .map(|&c| Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(c))
        .collect()
}

/// GF(2^16) coefficients: short-circuits, pure components, mixed, extremes.
fn gf16_coeffs() -> Vec<Elem<Gf16>> {
    #[cfg(miri)]
    let raw = [0u16, 1, 0x1234, 0xffff];
    #[cfg(not(miri))]
    let raw = fixtures::GF16_COEFFICIENTS;
    raw.iter().map(|&c| Elem::<Gf16>::from_raw(c)).collect()
}

fn gf8_ref<const POLY: u128>(
    dst: &mut [u8],
    coeff: Elem<FiniteField<2, 8, Polynomial<POLY>>>,
    src: &[u8],
) {
    scalar::mul_add::<FiniteField<2, 8, Polynomial<POLY>>>(dst, coeff, src);
}
fn gf16_ref(dst: &mut [u8], coeff: Elem<Gf16>, src: &[u8]) {
    scalar::mul_add::<Gf16>(dst, coeff, src);
}

/// A deterministic GF(2^8) coefficient: `(i * m + a)` as a raw byte.
fn gf8_affine<const POLY: u128>(
    i: usize,
    m: u8,
    a: u8,
) -> Elem<FiniteField<2, 8, Polynomial<POLY>>> {
    Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw((i as u8).wrapping_mul(m).wrapping_add(a))
}

/// Shared `mul_add`/`mul_into` driver. `accumulate` folds the reference AXPY
/// onto the destination's existing noise; otherwise the reference accumulates
/// from zero, so a fused kernel that adds to the destination fails.
fn check_mul<E: Copy + core::fmt::Debug>(
    name: &str,
    lengths: &[usize],
    coeffs: &[E],
    accumulate: bool,
    reference: impl Fn(&mut [u8], E, &[u8]),
    kernel: impl Fn(&mut [u8], E, &[u8]),
) {
    let (src_seed, dst_seed) = if accumulate {
        (0x51, 0x62)
    } else {
        (0x84, 0x95)
    };
    for &len in lengths {
        let src = noise(len, src_seed);
        for &coeff in coeffs {
            let mut got = noise(len, dst_seed);
            let mut want = if accumulate {
                got.clone()
            } else {
                vec![0u8; len]
            };
            kernel(&mut got, coeff, &src);
            reference(&mut want, coeff, &src);
            assert_eq!(got, want, "{name}: len {len}, coeff {coeff:?}");
        }
    }
}

fn check_mul_assign<E: Copy + core::fmt::Debug>(
    name: &str,
    lengths: &[usize],
    coeffs: &[E],
    reference: impl Fn(&mut [u8], E),
    kernel: impl Fn(&mut [u8], E),
) {
    for &len in lengths {
        for &coeff in coeffs {
            let mut got = noise(len, 0x73);
            let mut want = got.clone();
            kernel(&mut got, coeff);
            reference(&mut want, coeff);
            assert_eq!(got, want, "{name}: len {len}, coeff {coeff:?}");
        }
    }
}

fn check_elementwise<F: fgf::FieldBuffer>(
    name: &str,
    lengths: &[usize],
    kernel: impl Fn(&mut [u8], &[u8], &[u8]),
) {
    for &len in lengths {
        let a = noise(len, 0x21);
        let b = noise(len, 0x32);
        let mut got = noise(len, 0x43);
        let mut want = got.clone();
        kernel(&mut got, &a, &b);
        scalar::mul_elementwise::<F>(&mut want, &a, &b);
        assert_eq!(got, want, "{name}: len {len}");
    }
}

/// Scatter driver with surplus preservation: the rows buffer carries extra
/// trailing bytes and they must survive untouched.
fn check_scatter<E: Copy + core::fmt::Debug>(
    name: &str,
    row_lens: &[usize],
    reference: impl Fn(&mut [u8], E, &[u8]),
    coeff_at: impl Fn(usize) -> E,
    kernel: impl Fn(&mut [u8], usize, &[E], &[u8]),
) {
    const SURPLUS: usize = 19;
    for &row_len in row_lens {
        for &nrows in ROW_COUNTS {
            let src = noise(row_len, 0xb7);
            let coeffs: Vec<E> = (0..nrows).map(&coeff_at).collect();
            let mut got = noise(nrows * row_len + SURPLUS, 0xc8);
            let mut want = got.clone();

            kernel(&mut got, row_len, &coeffs, &src);
            for (row, &coeff) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                reference(row, coeff, &src);
            }
            assert_eq!(got, want, "{name}: row_len {row_len}, nrows {nrows}");
        }
    }
}

/// Gather driver: `dst ^= sum(coeffs[i] * srcs[i])` from a noise seed.
fn check_gather<E: Copy + core::fmt::Debug>(
    name: &str,
    row_len: usize,
    reference: impl Fn(&mut [u8], E, &[u8]),
    coeff_at: impl Fn(usize) -> E,
    kernel: impl Fn(&mut [u8], &[E], &[&[u8]]),
) {
    for &nterms in NTERMS {
        let sources: Vec<Vec<u8>> = (0..nterms)
            .map(|t| noise(row_len, 0x400 + t as u64))
            .collect();
        let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let coeffs: Vec<E> = (0..nterms).map(&coeff_at).collect();

        let mut got = noise(row_len, 0xd9);
        let mut want = got.clone();
        kernel(&mut got, &coeffs, &srcs);
        for (&coeff, &src) in coeffs.iter().zip(&srcs) {
            reference(&mut want, coeff, src);
        }
        assert_eq!(got, want, "{name}: row_len {row_len}, terms {nterms}");
    }
}

/// Matrix driver with surplus preservation. `zeroed` zeroes the addressed
/// rows of the oracle first, so the kernel must overwrite rather than add to
/// the destination's noise; the term list carries identically seeded noise
/// sources.
fn check_matrix<E: Copy>(
    name: &str,
    row_lens: &[usize],
    zeroed: bool,
    coeff_at: impl Fn(usize, usize) -> E,
    reference: impl Fn(&mut [u8], E, &[u8]),
    kernel: impl Fn(&mut [u8], usize, usize, &[(&[E], &[u8])], &[u8]),
) {
    const SURPLUS: usize = 19;
    for &row_len in row_lens {
        for &nrows in ROW_COUNTS {
            for &nterms in NTERMS {
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| noise(row_len, 0x500 + t as u64))
                    .collect();
                let coeff_sets: Vec<Vec<E>> = (0..nterms)
                    .map(|t| (0..nrows).map(|j| coeff_at(t, j)).collect())
                    .collect();
                let terms: Vec<(&[E], &[u8])> = coeff_sets
                    .iter()
                    .zip(&sources)
                    .map(|(c, s)| (c.as_slice(), s.as_slice()))
                    .collect();
                let mut got = noise(nrows * row_len + SURPLUS, 0xd9);
                let mut want = got.clone();
                if zeroed {
                    want[..nrows * row_len].fill(0);
                }
                // Fold every term into the oracle with the scalar reference
                // AXPY.
                for &(coeffs, src) in &terms {
                    for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
                        reference(row, coeff, src);
                    }
                }
                kernel(&mut got, row_len, nrows, &terms, &want);
                assert_eq!(
                    got, want,
                    "{name}: row_len {row_len}, nrows {nrows}, terms {nterms}"
                );
            }
        }
    }
}

fn gf8_coeff_at2<const POLY: u128>(
    t: usize,
    j: usize,
) -> Elem<FiniteField<2, 8, Polynomial<POLY>>> {
    Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(((t * 31 + j * 29) % 256) as u8)
}

/// The low byte of a polynomial, the reduction the shift/reduce elementwise
/// entries thread, through the public polynomial constant.
fn reduction_low<const POLY: u128>() -> u8 {
    Polynomial::<POLY>::POLY.to_le_bytes()[0]
}

/// Resolve element coefficients to the prepared form the blocked entries take.
fn prepared<const POLY: u128>(
    coeffs: &[Elem<FiniteField<2, 8, Polynomial<POLY>>>],
) -> Vec<Prepared> {
    coeffs.iter().map(|&c| Prepared::new(c)).collect()
}

/// Resolve raw GF(2^8) terms into the prepared coefficient pairs the blocked
/// matrix entries take; the sets stay alive across `body`.
macro_rules! prepared_pairs {
    ($terms:expr, |$pairs:ident| $body:expr) => {{
        let sets: Vec<Vec<Prepared>> = $terms.iter().map(|(coeffs, _)| prepared(coeffs)).collect();
        let $pairs: Vec<(&[Prepared], &[u8])> = sets
            .iter()
            .zip($terms.iter().map(|&(_, src)| src))
            .map(|(set, src)| (set.as_slice(), src))
            .collect();
        $body
    }};
}
fn gf16_coeff_at2(t: usize, j: usize) -> Elem<Gf16> {
    Elem::<Gf16>::from_raw(((t * 7919 + j * 613) % 65536) as u16)
}

// --- Per-tier multiply drivers ---

/// One GF(2^8) field's `mul_add`, `mul_assign`, and `mul_into` differentials
/// on one tier, sharing one coefficient preparation.
macro_rules! gf8_triple {
    ($poly:ident, $coeffs:expr, $prep:path, gfni, $native:literal) => {
        gf8_triple!(@ $poly, $coeffs, $prep,
            x86::gf8::mul_add_gfni::<$native>,
            x86::gf8::mul_assign_gfni::<$native>,
            x86::gf8::mul_into_gfni::<$native>);
    };
    ($poly:ident, $coeffs:expr, $prep:path, avx2) => {
        gf8_triple!(@ $poly, $coeffs, $prep,
            x86::gf8::mul_add_avx2, x86::gf8::mul_assign_avx2, x86::gf8::mul_into_avx2);
    };
    ($poly:ident, $coeffs:expr, $prep:path, ssse3) => {
        gf8_triple!(@ $poly, $coeffs, $prep,
            x86::gf8::mul_add_ssse3, x86::gf8::mul_assign_ssse3, x86::gf8::mul_into_ssse3);
    };
    (@ $poly:ident, $coeffs:expr, $prep:path, $add:path, $assign:path, $into:path) => {
        tier_gate::run_entry($add, |token, entry| {
            check_mul(stringify!($add), LENGTHS8, $coeffs, true, gf8_ref::<$poly>, |dst, c, src| {
                entry(token, dst, ($prep)(c), src)
            })
        });
        tier_gate::run_entry($assign, |token, entry| {
            check_mul_assign(
                stringify!($assign),
                LENGTHS8,
                $coeffs,
                scalar::mul_assign::<FiniteField<2, 8, Polynomial<$poly>>>,
                |dst, c| entry(token, dst, ($prep)(c)),
            )
        });
        tier_gate::run_entry($into, |token, entry| {
            check_mul(stringify!($into), LENGTHS8, $coeffs, false, gf8_ref::<$poly>, |dst, c, src| {
                entry(token, dst, ($prep)(c), src)
            })
        });
    };
}

/// Elementwise differential for the shift/reduce GF(2^8) bodies.
macro_rules! gf8_elementwise {
    ($poly:ident, $path:path) => {
        tier_gate::run_entry($path, |token, entry| {
            check_elementwise::<FiniteField<2, 8, Polynomial<$poly>>>(
                stringify!($path),
                LENGTHS8,
                |dst, a, b| entry(token, reduction_low::<$poly>(), dst, a, b),
            )
        });
    };
}

/// Elementwise differential for the GFNI body, which also takes the
/// isomorphism-to-AES table.
macro_rules! gf8_elementwise_gfni {
    ($poly:ident, $path:path) => {
        tier_gate::run_entry($path, |token, entry| {
            check_elementwise::<FiniteField<2, 8, Polynomial<$poly>>>(
                stringify!($path),
                LENGTHS8,
                |dst, a, b| {
                    entry(
                        token,
                        isomorphism_to_aes::<$poly>(),
                        reduction_low::<$poly>(),
                        dst,
                        a,
                        b,
                    )
                },
            )
        });
    };
}

/// One GF(2^16) field's `mul_add`, `mul_assign`, and `mul_into` differentials
/// on one tier. The trailing `|$c| $slot` supplies the coefficient slot, so
/// the by-value GFNI tier and the by-reference AVX2/SSSE3 tiers share a body.
macro_rules! gf16_triple {
    ($coeffs:expr, gfni, |$c:ident| $slot:expr) => {
        gf16_triple!(@ $coeffs,
            x86::gf16::mul_add_gfni, x86::gf16::mul_assign_gfni, x86::gf16::mul_into_gfni, |$c| $slot);
    };
    ($coeffs:expr, avx2, |$c:ident| $slot:expr) => {
        gf16_triple!(@ $coeffs,
            x86::gf16::mul_add_avx2, x86::gf16::mul_assign_avx2, x86::gf16::mul_into_avx2, |$c| $slot);
    };
    ($coeffs:expr, ssse3, |$c:ident| $slot:expr) => {
        gf16_triple!(@ $coeffs,
            x86::gf16::mul_add_ssse3, x86::gf16::mul_assign_ssse3, x86::gf16::mul_into_ssse3, |$c| $slot);
    };
    (@ $coeffs:expr, $add:path, $assign:path, $into:path, |$c:ident| $slot:expr) => {
        tier_gate::run_entry($add, |token, entry| {
            check_mul(stringify!($add), LENGTHS16, $coeffs, true, gf16_ref, |dst, $c, src| {
                entry(token, dst, $slot, src)
            })
        });
        tier_gate::run_entry($assign, |token, entry| {
            check_mul_assign(stringify!($assign), LENGTHS16, $coeffs, scalar::mul_assign::<Gf16>, |dst, $c| {
                entry(token, dst, $slot)
            })
        });
        tier_gate::run_entry($into, |token, entry| {
            check_mul(stringify!($into), LENGTHS16, $coeffs, false, gf16_ref, |dst, $c, src| {
                entry(token, dst, $slot, src)
            })
        });
    };
}

/// One GF(2^16) scatter differential on one tier.
macro_rules! gf16_scatter {
    ($path:path) => {
        tier_gate::run_entry($path, |token, entry| {
            check_scatter(
                stringify!($path),
                EVEN_ROW_LENS,
                gf16_ref,
                |j| Elem::<Gf16>::from_raw((j as u16).wrapping_mul(7411)),
                |rows, row_len, coeffs, src| entry(token, rows, row_len, coeffs, src),
            )
        });
    };
}

/// One GF(2^16) gather differential at one row length.
macro_rules! gf16_gather {
    ($path:path, $row_len:expr) => {
        tier_gate::run_entry($path, |token, entry| {
            check_gather(
                stringify!($path),
                $row_len,
                gf16_ref,
                |i| Elem::<Gf16>::from_raw((i as u16).wrapping_mul(613)),
                |dst, coeffs, srcs| entry(token, dst, coeffs, srcs),
            )
        });
    };
}

/// One GF(2^16) matrix-accumulate differential on one tier.
macro_rules! gf16_matrix {
    ($path:path) => {
        tier_gate::run_entry($path, |token, entry| {
            check_matrix(
                stringify!($path),
                EVEN_ROW_LENS,
                false,
                gf16_coeff_at2,
                gf16_ref,
                |rows, row_len, nrows, terms, _want| entry(token, rows, row_len, nrows, terms),
            )
        });
    };
}

/// One GF(2^16) elementwise differential; `$delta` is the byte or prepared
/// table delta the entry threads ahead of the two operands.
macro_rules! gf16_elementwise {
    ($path:path, $delta:expr, $reduction:expr) => {
        tier_gate::run_entry($path, |token, entry| {
            check_elementwise::<Gf16>(stringify!($path), LENGTHS16, |dst, a, b| {
                entry(token, dst, a, b, $delta, $reduction)
            })
        });
    };
}

/// One GF(2^8) scatter differential: prepared coefficients over fixed rows.
macro_rules! gf8_scatter {
    ($poly:ident, $native:literal) => {
        tier_gate::run_entry(x86::gf8::mul_add_scatter_gfni::<$native>, |token, entry| {
            check_scatter(
                stringify!(x86::gf8::mul_add_scatter_gfni::<$native>),
                ROW_LENS,
                gf8_ref::<$poly>,
                |j| gf8_affine::<$poly>(j, 29, 0),
                |rows, row_len, coeffs, src| entry(token, rows, row_len, &prepared(coeffs), src),
            )
        });
    };
}

/// One GF(2^8) gather differential at the caller's row length.
macro_rules! gf8_gather {
    ($poly:ident, $native:literal, $row_len:expr, $m:expr, $a:expr) => {
        tier_gate::run_entry(x86::gf8::mul_add_gather_gfni::<$native>, |token, entry| {
            check_gather(
                stringify!(x86::gf8::mul_add_gather_gfni::<$native>),
                $row_len,
                gf8_ref::<$poly>,
                |i| gf8_affine::<$poly>(i, $m, $a),
                |dst, coeffs, srcs| entry(token, dst, &prepared(coeffs), srcs),
            )
        });
    };
}

#[test]
fn proven_gf8_mul_kernels_match_scalar() {
    let coeffs = gf8_coeffs::<AES>();
    let rs_coeffs = gf8_coeffs::<RS>();
    gf8_triple!(AES, &coeffs, Prepared::new, gfni, true);
    gf8_triple!(AES, &coeffs, scale_table, avx2);
    gf8_triple!(AES, &coeffs, scale_table, ssse3);
    gf8_elementwise_gfni!(AES, x86::gf8::mul_elementwise_gfni::<true>);
    gf8_elementwise!(AES, x86::gf8::mul_elementwise_avx2);
    gf8_elementwise!(AES, x86::gf8::mul_elementwise_ssse3);

    // The shuffle single-row kernels are polynomial-agnostic: the
    // coefficient's own bank serves the Reed–Solomon field too.
    gf8_triple!(RS, &rs_coeffs, scale_table, avx2);
    gf8_triple!(RS, &rs_coeffs, scale_table, ssse3);
    gf8_elementwise!(RS, x86::gf8::mul_elementwise_avx2);
    gf8_elementwise!(RS, x86::gf8::mul_elementwise_ssse3);
}

#[test]
fn proven_gf8_rs_kernels_gfni_match_scalar() {
    let coeffs = gf8_coeffs::<RS>();
    gf8_triple!(RS, &coeffs, Prepared::new, gfni, false);

    // The affine body on AES data: the selection every non-AES-native
    // representation takes, exercised on the native field.
    let aes = gf8_coeffs::<AES>();
    gf8_triple!(AES, &aes, Prepared::new, gfni, false);

    gf8_elementwise_gfni!(RS, x86::gf8::mul_elementwise_gfni::<false>);
}

#[test]
fn proven_gf8_scatter_gather_match_scalar() {
    gf8_scatter!(AES, true);
    gf8_scatter!(RS, false);

    #[cfg(not(miri))]
    let row_lens: &[usize] = &[32usize, 130, 300];
    // The long row only multiplies interpreted bytes under Miri.
    #[cfg(miri)]
    let row_lens: &[usize] = &[32usize, 130];
    for &row_len in row_lens {
        gf8_gather!(AES, true, row_len, 37, 3);
        gf8_gather!(RS, false, row_len, 53, 13);
    }
}

/// Build a stable FlatMatrix of prepared coefficients over a term list and
/// hand it to `body`.
// Term geometry nests the unified element spelling; the slices stay slices.
#[allow(clippy::type_complexity)]
fn flat_gf8<const POLY: u128>(
    terms: &[(&[Elem<FiniteField<2, 8, Polynomial<POLY>>>], &[u8])],
    nrows: usize,
    body: impl FnOnce(&FlatMatrix<'_, Prepared>),
) {
    let mut flat = Vec::with_capacity(terms.len() * nrows);
    for &(coeffs, _) in terms {
        flat.extend(prepared(coeffs));
    }
    let srcs: Vec<&[u8]> = terms.iter().map(|&(_, s)| s).collect();
    body(&FlatMatrix {
        coefficients: &flat,
        nrows,
        sources: &srcs,
    });
}

#[test]
fn proven_gf8_matrix_kernels_match_scalar() {
    if tier_gate::summon::<archmage::X64V3GfniCryptoToken>().is_none() {
        return;
    }
    macro_rules! checked {
        ($poly:ident, $path:path, $zeroed:expr, slice) => {
            check_matrix(
                stringify!($path),
                ROW_LENS,
                $zeroed,
                gf8_coeff_at2::<$poly>,
                gf8_ref::<$poly>,
                |rows, row_len, nrows, terms, want| {
                    prepared_pairs!(terms, |pairs| {
                        tier_gate::run_entry($path, |token, entry| {
                            entry(token, rows, row_len, nrows, &pairs[..]);
                            assert_eq!(rows, want, stringify!($path));
                        });
                    });
                },
            );
        };
        ($poly:ident, $path:path, $zeroed:expr, flat) => {
            check_matrix(
                stringify!($path),
                ROW_LENS,
                $zeroed,
                gf8_coeff_at2::<$poly>,
                gf8_ref::<$poly>,
                |rows, row_len, nrows, terms, want| {
                    flat_gf8::<$poly>(terms, nrows, |matrix| {
                        tier_gate::run_entry($path, |token, entry| {
                            entry(token, rows, row_len, nrows, matrix);
                            assert_eq!(rows, want, stringify!($path));
                        });
                    });
                },
            );
        };
    }
    checked!(
        AES,
        x86::gf8::mul_add_matrix_gfni_with::<true, _>,
        false,
        slice
    );
    checked!(
        RS,
        x86::gf8::mul_add_matrix_gfni_with::<false, _>,
        false,
        slice
    );
    checked!(
        AES,
        x86::gf8::mul_into_matrix_gfni_with::<true, _>,
        true,
        slice
    );
    checked!(
        RS,
        x86::gf8::mul_into_matrix_gfni_with::<false, _>,
        true,
        slice
    );
    checked!(
        AES,
        x86::gf8::mul_add_matrix_gfni_with::<true, _>,
        false,
        flat
    );
    checked!(
        RS,
        x86::gf8::mul_add_matrix_gfni_with::<false, _>,
        false,
        flat
    );
    checked!(
        AES,
        x86::gf8::mul_into_matrix_gfni_with::<true, _>,
        true,
        flat
    );
    checked!(
        RS,
        x86::gf8::mul_into_matrix_gfni_with::<false, _>,
        true,
        flat
    );
}

#[test]
fn proven_gf8_matrix_scattered_matches_scalar() {
    // Disjoint rows at mixed byte offsets, including zero rows and a
    // tight fit; GF(2^8) rows only need byte alignment.
    let starts = [0usize, 40, 96, 200, 260, 320, 400];
    if tier_gate::summon::<archmage::X64V3GfniCryptoToken>().is_none() {
        return;
    }
    for &row_len in &[2usize, 32, 34] {
        for nrows in [0usize, 1, 3, starts.len()] {
            scattered_case_gf8::<AES, true>("mul_add_matrix_at_gfni", row_len, &starts[..nrows]);
            scattered_case_gf8::<RS, false>("mul_add_matrix_at_gfni rs", row_len, &starts[..nrows]);
        }
    }
}

// Term geometry nests the unified element spelling; the slices stay slices.
fn scattered_case_gf8<const POLY: u128, const NATIVE: bool>(
    name: &str,
    row_len: usize,
    starts: &[usize],
) {
    const TOTAL: usize = 512;
    let sources: Vec<Vec<u8>> = (0..3).map(|t| noise(row_len, 0x600 + t as u64)).collect();
    let coeff_sets: Vec<Vec<_>> = (0..3)
        .map(|t| {
            (0..starts.len())
                .map(|j| gf8_coeff_at2::<POLY>(t, j))
                .collect()
        })
        .collect();
    let terms: Vec<_> = coeff_sets
        .iter()
        .zip(&sources)
        .map(|(c, s)| (c.as_slice(), s.as_slice()))
        .collect();
    let mut got = noise(TOTAL, 0xe1);
    let mut want = got.clone();
    for &(coeffs, src) in &terms {
        for (&start, &coeff) in starts.iter().zip(coeffs) {
            gf8_ref::<POLY>(&mut want[start..start + row_len], coeff, src);
        }
    }
    prepared_pairs!(terms, |pairs| {
        tier_gate::run_entry(
            x86::gf8::mul_add_matrix_at_gfni_with::<NATIVE, _>,
            |token, entry| {
                entry(token, &mut got, row_len, starts, &pairs[..]);
                assert_eq!(got, want, "{name}: row_len {row_len}");
            },
        );
    });
}

// --- Degenerate boundaries: empty terms/sources and zero rows ---

/// Runs an overwrite entry on a fresh noise destination and asserts the
/// addressed rows are zeroed while the surplus keeps its noise.
fn assert_zeroed(
    rows: usize,
    surplus: usize,
    seed: u64,
    what: &str,
    entry: impl FnOnce(&mut [u8]),
) {
    let mut got = noise(rows + surplus, seed);
    let mut want = got.clone();
    entry(&mut got);
    want[..rows].fill(0);
    assert_eq!(got, want, "{what}");
}

/// Runs a no-op entry on a fresh noise destination and asserts the
/// destination is byte-identical.
fn assert_no_op(len: usize, seed: u64, what: &str, entry: impl FnOnce(&mut [u8])) {
    let mut got = noise(len, seed);
    let want = got.clone();
    entry(&mut got);
    assert_eq!(got, want, "{what}");
}

#[test]
fn proven_overwrite_wrappers_zero_addressed_rows_on_empty_terms() {
    let (row_len, nrows, surplus) = (96usize, 6, 17);
    let Some(token) = tier_gate::summon::<archmage::X64V3GfniCryptoToken>() else {
        return;
    };
    let rows = nrows * row_len;

    // Empty term list: the overwrite sum is zero over the addressed rows;
    // the surplus stays untouched.
    let empty: [(&[Prepared], &[u8]); 0] = [];
    assert_zeroed(
        rows,
        surplus,
        0xf1,
        "mul_into_matrix_gfni: empty terms",
        |dst| {
            x86::gf8::mul_into_matrix_gfni_with::<true, _>(token, dst, row_len, nrows, &empty[..])
        },
    );
    // The FlatMatrix twins must agree with their slice twins.
    let srcs: Vec<&[u8]> = Vec::new();
    let flat: Vec<Prepared> = Vec::new();
    let matrix = FlatMatrix {
        coefficients: &flat,
        nrows,
        sources: &srcs,
    };
    assert_zeroed(
        rows,
        surplus,
        0xf3,
        "mul_into_matrix_gfni_with: empty terms",
        |dst| x86::gf8::mul_into_matrix_gfni_with::<true, _>(token, dst, row_len, nrows, &matrix),
    );
    assert_zeroed(
        rows,
        surplus,
        0xf4,
        "mul_into_matrix_gfni_with rs: empty terms",
        |dst| x86::gf8::mul_into_matrix_gfni_with::<false, _>(token, dst, row_len, nrows, &matrix),
    );
    // Accumulation with no terms is a no-op: nothing changes.
    assert_no_op(
        rows + surplus,
        0xf5,
        "mul_add_matrix_gfni: empty terms is a no-op",
        |dst| x86::gf8::mul_add_matrix_gfni_with::<true, _>(token, dst, row_len, nrows, &empty[..]),
    );

    // Zero rows: nothing is addressed, nothing changes (every term supplies
    // zero coefficients, matching the zero row count).
    let src = noise(row_len, 0xf7);
    let no_coeffs: [Prepared; 0] = [];
    let terms: Vec<(&[Prepared], &[u8])> = vec![(no_coeffs.as_slice(), src.as_slice())];
    for add in [true, false] {
        assert_no_op(
            row_len + surplus,
            0xf6,
            "zero rows address nothing",
            |dst| {
                if add {
                    x86::gf8::mul_add_matrix_gfni_with::<true, _>(
                        token,
                        dst,
                        row_len,
                        0,
                        &terms[..],
                    );
                } else {
                    x86::gf8::mul_into_matrix_gfni_with::<true, _>(
                        token,
                        dst,
                        row_len,
                        0,
                        &terms[..],
                    );
                }
            },
        );
    }

    // Zero-length rows with a zero-length source are a documented no-op; an
    // empty gather with no sources must also leave the destination be.
    let coeffs = [Prepared::new(
        Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(7),
    )];
    let no_srcs: [&[u8]; 0] = [];
    assert_no_op(surplus, 0xf8, "zero-length rows are a no-op", |dst| {
        x86::gf8::mul_add_scatter_gfni::<true>(token, dst, 0, &coeffs, &[]);
    });
    assert_no_op(surplus, 0xf8, "zero-length rows are a no-op", |dst| {
        x86::gf8::mul_add_gather_gfni::<true>(token, dst, &no_coeffs, &no_srcs);
    });
}

#[test]
fn proven_gf16_degenerate_boundaries() {
    let (row_len, nrows, surplus) = (96usize, 5, 18);
    let Some(token) = tier_gate::summon::<archmage::X64V3GfniCryptoToken>() else {
        return;
    };

    // Accumulate with no terms: no-op.
    let no_terms: [(&[Elem<Gf16>], &[u8]); 0] = [];
    assert_no_op(
        nrows * row_len + surplus,
        0x171,
        "gf16::mul_add_matrix_gfni: empty terms is a no-op",
        |dst| x86::gf16::mul_add_matrix_gfni(token, dst, row_len, nrows, &no_terms),
    );

    // Zero rows and empty gather sources.
    let coeffs = [Elem::<Gf16>::from_raw(0xbeef)];
    let no_coeffs: [Elem<Gf16>; 0] = [];
    assert_no_op(
        row_len + surplus,
        0x172,
        "gf16: degenerate geometry is a no-op",
        |dst| x86::gf16::mul_add_gather_gfni(token, dst, &no_coeffs, &[]),
    );
    assert_no_op(
        row_len + surplus,
        0x172,
        "gf16: degenerate geometry is a no-op",
        |dst| x86::gf16::mul_add_scatter_gfni(token, dst, 0, &coeffs, &[]),
    );
}

// --- Geometry rejection: real panics from the entry validation ---

/// Runs `call` for each `(entry, row_len, half, rows_len, fragment)` case
/// and asserts the panic message names `fragment`.
fn expect_geometry_panic(
    cases: &[(&str, usize, usize, usize, &str)],
    mut call: impl FnMut(usize, usize, usize),
) {
    for &(entry, row_len, half, rows_len, fragment) in cases {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            call(row_len, half, rows_len);
        }));
        let message = outcome
            .expect_err(&format!("{entry} must reject bad geometry"))
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(message.contains(fragment), "{entry}: {message}");
    }
}

/// Asserts that `body` panics, skipping when the request-bounded gate
/// cannot hand over the capability token the kernel demands. Geometry
/// checks earn no execution receipts, and `#[should_panic]` cannot express
/// the token-less skip: a token-less early return is reported as "did not
/// panic as expected" on every host without the feature.
fn rejects_geometry<T: tier_gate::TokenTier>(what: &str, body: impl FnOnce(T)) {
    let Some(token) = tier_gate::summon::<T>() else {
        eprintln!("skipping {what}: host cannot summon the required token");
        return;
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(token)));
    assert!(outcome.is_err(), "{what}: expected a geometry panic");
}

/// Row-shaped kernels reject length mismatches, partial elements, gather
/// count mismatches, out-of-bounds gather offsets, and partial prime lanes
/// before any write.
#[test]
fn proven_row_kernels_reject_bad_geometry() {
    rejects_geometry("gf8 mul_add", |token| {
        let mut dst = vec![0u8; 16];
        let src = vec![0u8; 17];
        x86::gf8::mul_add_gfni::<true>(
            token,
            &mut dst,
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(3)),
            &src,
        );
    });
    rejects_geometry("gf16 mul_add", |token| {
        let mut dst = vec![0u8; 3];
        let src = vec![0u8; 3];
        x86::gf16::mul_add_gfni(
            token,
            &mut dst,
            TowerCoeff::new(Elem::<Gf16>::from_raw(7)),
            &src,
        );
    });
    rejects_geometry("gf8 gather", |token| {
        let mut dst = vec![0u8; 32];
        let src = vec![0u8; 32];
        let coeffs = [
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1)),
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(2)),
        ];
        x86::gf8::mul_add_gather_gfni::<true>(token, &mut dst, &coeffs, &[src.as_slice()]);
    });
    rejects_geometry("xor_gather avx2", |v3: X64V3Token| {
        let region = vec![0u8; 64];
        let mut dst = vec![0u8; 32];
        x86::bytes::xor_gather_avx2(v3, &region, &mut dst, &[40]);
    });
    rejects_geometry("m31 add_assign avx2", |v3: X64V3Token| {
        let mut dst = vec![0u8; 7];
        let src = vec![0u8; 7];
        x86::mersenne31::add_assign_avx2(v3, &mut dst, &src);
    });
}

/// Matrix kernels reject a term whose coefficient set is shorter than the
/// row count, and scattered rows that overlap or overrun the destination.
#[test]
fn proven_matrix_kernels_reject_bad_geometry() {
    rejects_geometry("gf8 matrix", |token| {
        let mut rows = vec![0u8; 64];
        let src = vec![0u8; 32];
        let short = [Prepared::new(
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
        )];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(short.as_slice(), src.as_slice())];
        x86::gf8::mul_add_matrix_gfni_with::<true, _>(token, &mut rows, 32, 2, &terms[..]);
    });
    rejects_geometry("gf8 matrix_at overlap", |token| {
        let mut dst = vec![0u8; 128];
        let src = vec![0u8; 64];
        let coeffs = [Prepared::new(Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1)); 2];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(coeffs.as_slice(), src.as_slice())];
        x86::gf8::mul_add_matrix_at_gfni_with::<true, _>(token, &mut dst, 64, &[0, 32], &terms[..]);
    });
    rejects_geometry("gf8 matrix_at bounds", |token| {
        let mut dst = vec![0u8; 64];
        let src = vec![0u8; 64];
        let coeffs = [Prepared::new(
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(1),
        )];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(coeffs.as_slice(), src.as_slice())];
        x86::gf8::mul_add_matrix_at_gfni_with::<true, _>(token, &mut dst, 64, &[16], &terms[..]);
    });
}

/// A safe matrix provider whose first `source` call returns a full row and
/// every later call an empty slice: a provider the entry's geometry check
/// cannot pin, since it answers differently each time it is asked.
struct ShrinkingSource<'a, C> {
    coefficients: &'a [C],
    full: &'a [u8],
    calls: std::cell::Cell<usize>,
}

impl<C: Copy> fgf::internals::kernel::Matrix<C> for ShrinkingSource<'_, C> {
    fn len(&self) -> usize {
        1
    }
    fn coefficient(&self, _term: usize, row: usize) -> C {
        self.coefficients[row]
    }
    fn source(&self, _term: usize) -> &[u8] {
        let calls = self.calls.get();
        self.calls.set(calls + 1);
        if calls == 0 { self.full } else { &[] }
    }
}

#[test]
fn proven_matrix_with_rejects_source_that_shrinks_after_validation() {
    fn shrinks<'a>(coeffs: &'a [Prepared], src: &'a [u8]) -> ShrinkingSource<'a, Prepared> {
        ShrinkingSource {
            coefficients: coeffs,
            full: src,
            calls: std::cell::Cell::new(0),
        }
    }
    rejects_geometry("gf8 matrix_with shrinking source", |token| {
        let coeffs = [Prepared::new(
            Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(3),
        )];
        let src = vec![1u8; 256];
        let mut rows = vec![0u8; 256];
        x86::gf8::mul_add_matrix_gfni_with::<true, _>(
            token,
            &mut rows,
            256,
            1,
            &shrinks(&coeffs, &src),
        );
    });
    #[cfg(feature = "simd512")]
    for row_len in [256, 512, 576] {
        rejects_geometry(
            "gf8 avx512 matrix_with shrinking source",
            |token: X64V4xToken| {
                let coeffs = [Prepared::new(
                    Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(3),
                )];
                let src = vec![1u8; row_len];
                let mut rows = vec![0u8; row_len];
                x86::gf8::mul_add_matrix_avx512_with(
                    token,
                    &mut rows,
                    row_len,
                    1,
                    &shrinks(&coeffs, &src),
                );
            },
        );
    }
}

#[cfg(feature = "simd512")]
#[test]
fn proven_gf8_rs512_rejects_bad_geometry() {
    rejects_geometry("gf8<0x11d>512 mul_add", |token: X64V4xToken| {
        let mut dst = vec![0u8; 16];
        let src = vec![0u8; 17];
        let coeff = Prepared::new(Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(3));
        x86::gf8::mul_add_avx512(token, &mut dst, coeff, &src);
    });
    rejects_geometry("gf8<0x11d>512 scatter", |token: X64V4xToken| {
        let mut rows = vec![0u8; 16];
        let src = vec![0u8; 16];
        let coeffs = [
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(1)),
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(2)),
        ];
        x86::gf8::mul_add_scatter_avx512(token, &mut rows, 16, &coeffs, &src);
    });
    rejects_geometry("gf8<0x11d>512 matrix_at overlap", |token: X64V4xToken| {
        let mut dst = vec![0u8; 128];
        let src = vec![0u8; 64];
        let coeffs = [
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(1)),
            Prepared::new(Elem::<FiniteField<2, 8, Polynomial<RS>>>::from_raw(2)),
        ];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(coeffs.as_slice(), src.as_slice())];
        x86::gf8::mul_add_matrix_at_avx512_with(token, &mut dst, 64, &[0, 32], &terms[..]);
    });
}

// --- GF(2^16) / GF(2^32) / GF(2^64) tower kernels ---

#[test]
fn proven_gf16_kernels_match_scalar() {
    let coeffs = gf16_coeffs();
    gf16_triple!(&coeffs, gfni, |c| TowerCoeff::new(c));
    gf16_triple!(&coeffs, avx2, |c| &TowerTables::new(c));
    gf16_triple!(&coeffs, ssse3, |c| &TowerTables::new(c));

    let reduction = reduction_low::<AES>();
    let delta_table = scale_table(Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(0x20));
    gf16_elementwise!(x86::gf16::mul_elementwise_gfni, 0x20u8, reduction);
    gf16_elementwise!(x86::gf16::mul_elementwise_avx2, delta_table, reduction);
    gf16_elementwise!(x86::gf16::mul_elementwise_ssse3, delta_table, reduction);

    // Scatter/gather/matrix across all three tiers.
    gf16_scatter!(x86::gf16::mul_add_scatter_gfni);
    gf16_scatter!(x86::gf16::mul_add_scatter_avx2);
    gf16_scatter!(x86::gf16::mul_add_scatter_ssse3);
    for &row_len in &[32usize, 130] {
        gf16_gather!(x86::gf16::mul_add_gather_gfni, row_len);
        gf16_gather!(x86::gf16::mul_add_gather_ssse3, row_len);
    }
    gf16_matrix!(x86::gf16::mul_add_matrix_gfni);
    gf16_matrix!(x86::gf16::mul_add_matrix_ssse3);
}

#[derive(Clone, Copy)]
enum VectorToken {
    Avx2(X64V3Token),
    #[cfg(feature = "simd512")]
    Avx512(archmage::X64V4Token),
}

/// Enumerates the residue tiers the host and request allow. Panic checks
/// receive the token directly and earn no receipts; arithmetic differentials
/// only select the entry, which `vector_entry!` re-derives through
/// [`tier_gate::run_entry`].
fn for_vector_kernels(mut check: impl FnMut(VectorToken)) {
    if let Some(token) = tier_gate::summon::<X64V3Token>() {
        check(VectorToken::Avx2(token));
    } else {
        eprintln!("vector differential: skipping unsupported kernel=avx2 token=x64_v3");
    }
    #[cfg(feature = "simd512")]
    if let Some(token) = tier_gate::summon::<archmage::X64V4Token>() {
        check(VectorToken::Avx512(token));
    } else {
        eprintln!("vector differential: skipping unsupported kernel=avx512 token=x64_v4");
    }
}

/// Direct dispatch on a summoned token for the geometry-panic checks;
/// earns no execution receipts.
macro_rules! vector_call {
    ($token:expr, $avx2:path, $avx512:path $(, $arg:expr)* $(,)?) => {
        match $token {
            VectorToken::Avx2(token) => $avx2(token $(, $arg)*),
            #[cfg(feature = "simd512")]
            VectorToken::Avx512(token) => $avx512(token $(, $arg)*),
        }
    };
}

/// Runs one arithmetic residue differential through the request-bounded
/// gate. The summoned token only selects the entry; the gate re-derives the
/// token and emits the entry's receipt after a successful body.
macro_rules! vector_entry {
    ($token:expr, $avx2:path, $avx512:path $(, $arg:expr)* => $check:block) => {
        match $token {
            VectorToken::Avx2(..) => tier_gate::run_entry(
                $avx2,
                |token, entry| { entry(token $(, $arg)*); $check },
            ),
            #[cfg(feature = "simd512")]
            VectorToken::Avx512(..) => tier_gate::run_entry(
                $avx512,
                |token, entry| { entry(token $(, $arg)*); $check },
            ),
        }
    };
}

/// Overwrites the four-byte lanes of `bytes` with a raw edge cycle: `0`, `1`,
/// `P-1`, `P`, `P+1`, `i32::MAX`, `i32::MIN`, `u32::MAX`, and `ninth` in the
/// ninth slot when given; the remaining lanes keep their noise. `shift`
/// rotates the cycle so two buffers meet different lanes.
fn edge_lanes_u32(bytes: &mut [u8], p: u64, shift: usize, ninth: Option<u64>) {
    let edges = [0, 1, p - 1, p, p + 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    for (i, lane) in bytes.chunks_exact_mut(4).enumerate() {
        let noise = u64::from(u32::from_le_bytes(lane.try_into().unwrap()));
        let edge = match (i + shift) % 10 {
            8 => noise,
            9 => ninth.unwrap_or(noise),
            k => edges[k],
        };
        lane.copy_from_slice(&(edge as u32).to_le_bytes());
    }
}

/// Overwrites the eight-byte lanes of `bytes` with a raw edge cycle: `0`,
/// `1`, `P-1`, `P`, `P+1`, `u64::MAX`, and `ninth` in the seventh slot when
/// given.
fn edge_lanes_u64(bytes: &mut [u8], p: u64, ninth: Option<u64>) {
    let edges = [0, 1, p - 1, p, p + 1, 0xFFFF_FFFF_FFFF_FFFF];
    for (i, lane) in bytes.chunks_exact_mut(8).enumerate() {
        let noise = u64::from_le_bytes(lane.try_into().unwrap());
        let edge = match i % 8 {
            6 => noise,
            7 => ninth.unwrap_or(noise),
            k => edges[k],
        };
        lane.copy_from_slice(&edge.to_le_bytes());
    }
}

/// Asserts the padded bytes outside `offset..offset + len` are untouched.
fn assert_guards(what: &str, after: &[u8], before: &[u8], offset: usize, len: usize) {
    assert_eq!(&after[..offset], &before[..offset], "{what}: head guard");
    assert_eq!(
        &after[offset + len..],
        &before[offset + len..],
        "{what}: tail guard"
    );
}

/// A fresh `offset + row + guard`-byte noise backing; the `guard` trailing
/// bytes shield the window's tail.
fn noise_window(seed: u64, offset: usize, row: usize, guard: usize) -> Vec<u8> {
    noise(offset + row + guard, seed)
}

/// Runs `entry` on the `offset..offset + want.len()` window of `backing`,
/// asserts the window against `want`, and asserts the guard bytes survive.
fn window_checked(
    what: &str,
    backing: &mut [u8],
    offset: usize,
    want: &[u8],
    entry: impl FnOnce(&mut [u8]),
) {
    let before = backing.to_vec();
    entry(&mut backing[offset..offset + want.len()]);
    assert_eq!(&backing[offset..offset + want.len()], want, "{what}");
    assert_guards(what, backing, &before, offset, want.len());
}

/// Lane counts `0..=33` plus one long row past both vector widths.
fn lane_lengths(long: usize) -> Vec<usize> {
    let mut lens: Vec<usize> = (0..=33).collect();
    lens.push(long);
    lens
}

/// The shared LCG step behind every coefficient and twiddle spread.
fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    *state
}

/// Both short-circuits, the midpoint, and four seeded spread coefficients.
fn coeff_spread(p: u64, reduce: impl Fn(u64) -> u64) -> Vec<u64> {
    let mut coeffs = vec![2, p / 2, p - 1];
    let mut state = p.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..4 {
        coeffs.push(reduce(lcg(&mut state)));
    }
    coeffs
}

/// Reads a little-endian lane of any width as a `u128`.
fn lane_u128(bytes: &[u8]) -> u128 {
    let mut buf = [0u8; 16];
    buf[..bytes.len()].copy_from_slice(bytes);
    u128::from_le_bytes(buf)
}

/// The canonical elementwise product oracle `(x mod P) * (y mod P) mod P`
/// per four-byte lane.
fn u32_mul_oracle(a: &[u8], b: &[u8], p: u64) -> Vec<u8> {
    let mut want = vec![0u8; a.len()];
    for ((w, x), y) in want
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4))
        .zip(b.chunks_exact(4))
    {
        let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
        let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % p;
        w.copy_from_slice(&((x as u128 * y as u128 % p as u128) as u32).to_le_bytes());
    }
    want
}

/// The canonical add/sub oracle per four-byte lane: the modular sum and the
/// modular difference of the two reduced operands.
fn u32_addsub_oracle(a: &[u8], b: &[u8], p: u64) -> (Vec<u8>, Vec<u8>) {
    let mut add = vec![0u8; a.len()];
    let mut sub = vec![0u8; a.len()];
    for ((w_add, w_sub), (x, y)) in add
        .chunks_exact_mut(4)
        .zip(sub.chunks_exact_mut(4))
        .zip(a.chunks_exact(4).zip(b.chunks_exact(4)))
    {
        let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
        let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % p;
        w_add.copy_from_slice(&(((x + y) % p) as u32).to_le_bytes());
        w_sub.copy_from_slice(&(((x + p - y) % p) as u32).to_le_bytes());
    }
    (add, sub)
}

/// The canonical fixed-coefficient oracle `(x mod P) * c mod P` per
/// `W`-byte lane.
fn scalar_lane_oracle<const W: usize>(src: &[u8], c: u64, p: u64) -> Vec<u8> {
    src.chunks_exact(W)
        .flat_map(|x| {
            let x = lane_u128(x) % p as u128;
            ((x * u128::from(c) % p as u128) as u64).to_le_bytes()[..W].to_vec()
        })
        .collect()
}

/// The accumulate variant: `(a + x * c) mod P` per `W`-byte lane, keeping
/// `dst`'s addressed bytes as the addend.
fn scalar_lane_add_oracle<const W: usize>(dst: &[u8], src: &[u8], c: u64, p: u64) -> Vec<u8> {
    dst.chunks_exact(W)
        .zip(src.chunks_exact(W))
        .flat_map(|(d, x)| {
            let a = lane_u128(d) % p as u128;
            let x = lane_u128(x) % p as u128;
            (((a + x * u128::from(c) % p as u128) % p as u128) as u64).to_le_bytes()[..W].to_vec()
        })
        .collect()
}

/// Four-byte residue lanes past dispatch: the AVX2 and AVX-512 elementwise,
/// Shoup fixed-coefficient, and add/sub entries against the independent
/// `u128` oracle, with raw lanes in and canonical lanes out. Byte offsets 0
/// and 4 into guard-padded buffers exercise alignment.
#[test]
fn proven_residue_u32_lane_arithmetic_matches_oracle() {
    const PRIMES: [u64; 9] = [
        65_537,
        1_000_000_007,
        2_013_265_921,
        2_013_265_939,
        2_147_483_647,
        2_147_483_659,
        0xFFF0_0001, // the NTT prime motivating this kernel
        4_294_967_279,
        4_294_967_291,
    ];
    for_vector_kernels(|token| {
        for &p in &PRIMES {
            let p32 = p as u32;
            let params = x86::residue::U32Params::new(p32);
            let shoup = coeff_spread(p, |s| (s >> 11) % p);
            for &lanes in &lane_lengths(517) {
                let row = lanes * 4;
                for &offset in &[0usize, 4] {
                    let mut a = noise_window(0x1a2b + p + lanes as u64, offset, row, 4);
                    let mut b = noise_window(0x3c4d + p + lanes as u64, offset, row, 4);
                    edge_lanes_u32(&mut a[offset..offset + row], p, 0, None);
                    edge_lanes_u32(&mut b[offset..offset + row], p, 4, None);
                    let aw = &a[offset..offset + row];
                    let bw = &b[offset..offset + row];
                    let want_mul = u32_mul_oracle(aw, bw, p);
                    let want_dot =
                        aw.chunks_exact(4)
                            .zip(bw.chunks_exact(4))
                            .fold(0u64, |acc, (x, y)| {
                                let xv = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
                                let yv = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % p;
                                (acc + (xv * yv) % p) % p
                            }) as u32;
                    let (want_add, want_sub) = u32_addsub_oracle(aw, bw, p);
                    match token {
                        VectorToken::Avx2(..) => tier_gate::run_entry(
                            res_avx2::single::u32::dot_product_avx2,
                            |t, entry| {
                                assert_eq!(
                                    entry(t, aw, bw, params),
                                    want_dot,
                                    "residue dot avx2 p {p} lanes {lanes} off {offset}"
                                );
                            },
                        ),
                        #[cfg(feature = "simd512")]
                        VectorToken::Avx512(..) => tier_gate::run_entry(
                            res_avx512::single::u32::dot_product_avx512,
                            |t, entry| {
                                assert_eq!(
                                    entry(t, aw, bw, params),
                                    want_dot,
                                    "residue dot avx512 p {p} lanes {lanes} off {offset}"
                                );
                            },
                        ),
                    }
                    // Elementwise product into a fresh window, then in place
                    // over `a`'s raw lanes.
                    let mut d = noise_window(0x5e6f + p + lanes as u64, offset, row, 4);
                    window_checked("residue mul", &mut d, offset, &want_mul, |dst| {
                        vector_entry!(token,
                        res_avx2::single::u32::mul_elementwise_avx2, res_avx512::single::u32::mul_elementwise_avx512,
                        dst, &a[offset..offset + row], &b[offset..offset + row], params => {
                            assert_eq!(dst, want_mul, "residue mul p {p} lanes {lanes} off {offset}");
                        });
                    });
                    let mut a_assign = a.clone();
                    window_checked(
                        "residue mul_assign",
                        &mut a_assign,
                        offset,
                        &want_mul,
                        |dst| {
                            vector_entry!(token,
                            res_avx2::single::u32::mul_elementwise_assign_avx2, res_avx512::single::u32::mul_elementwise_assign_avx512,
                            dst, &b[offset..offset + row], params => {
                                assert_eq!(dst, want_mul, "residue mul_assign p {p} lanes {lanes} off {offset}");
                            });
                        },
                    );
                    // Modular add and subtract; the destination starts as
                    // `a`'s raw edge lanes either way.
                    let mut add = a.clone();
                    window_checked("residue add", &mut add, offset, &want_add, |dst| {
                        vector_entry!(token,
                        res_avx2::single::u32::add_assign_avx2, res_avx512::single::u32::add_assign_avx512,
                        dst, &b[offset..offset + row], p32 => {
                            assert_eq!(dst, want_add, "residue add p {p} lanes {lanes} off {offset}");
                        });
                    });
                    let mut sub = a.clone();
                    window_checked("residue sub", &mut sub, offset, &want_sub, |dst| {
                        vector_entry!(token,
                        res_avx2::single::u32::sub_assign_avx2, res_avx512::single::u32::sub_assign_avx512,
                        dst, &b[offset..offset + row], p32 => {
                            assert_eq!(dst, want_sub, "residue sub p {p} lanes {lanes} off {offset}");
                        });
                    });
                    // Shoup dispositions: overwrite into a fresh window,
                    // accumulate onto a fresh window, in place.
                    for &c in &shoup {
                        let (c32, q) = (
                            c as u32,
                            ((c as u128 * (1u128 << 32) / p as u128) as u64) as u32,
                        );
                        let mut s = noise_window(0x81 + p + c + lanes as u64, offset, row, 4);
                        edge_lanes_u32(&mut s[offset..offset + row], p, 0, Some(c));
                        let want = scalar_lane_oracle::<4>(&s[offset..offset + row], c, p);
                        let mut e = noise_window(0x83 + p + c + lanes as u64, offset, row, 4);
                        window_checked("shoup into", &mut e, offset, &want, |dst| {
                            vector_entry!(token,
                            res_avx2::single::u32::mul_into_avx2, res_avx512::single::u32::mul_into_avx512,
                            dst, &s[offset..offset + row], c32, q, p32 => {
                                assert_eq!(dst, want, "shoup into p {p} c {c} lanes {lanes} off {offset}");
                            });
                        });
                        let mut f = noise_window(0x82 + p + c + lanes as u64, offset, row, 4);
                        let want_acc = scalar_lane_add_oracle::<4>(
                            &f[offset..offset + row],
                            &s[offset..offset + row],
                            c,
                            p,
                        );
                        window_checked("shoup add", &mut f, offset, &want_acc, |dst| {
                            vector_entry!(token,
                            res_avx2::single::u32::mul_add_avx2, res_avx512::single::u32::mul_add_avx512,
                            dst, &s[offset..offset + row], c32, q, p32 => {
                                assert_eq!(dst, want_acc, "shoup add p {p} c {c} lanes {lanes} off {offset}");
                            });
                        });
                        window_checked("shoup assign", &mut s, offset, &want, |dst| {
                            vector_entry!(token,
                            res_avx2::single::u32::mul_assign_avx2, res_avx512::single::u32::mul_assign_avx512,
                            dst, c32, q, p32 => {
                                assert_eq!(dst, want, "shoup assign p {p} c {c} lanes {lanes} off {offset}");
                            });
                        });
                    }
                }
            }
        }
    });
}

/// Prepared doubleword-REDC fixed-coefficient kernels past dispatch:
/// eight-byte odd rows against the same oracle and geometry.
#[test]
fn proven_residue_u64_redc_coeff_matches_oracle() {
    const PRIMES: [u64; 3] = [
        4_294_967_311,
        1_000_000_000_000_000_003,
        18_446_744_073_709_551_557,
    ];
    for_vector_kernels(|token| {
        for &p in &PRIMES {
            for &c in &coeff_spread(p, |s| s % p) {
                let c_mont = (c as u128 * (1u128 << 64) % p as u128) as u64;
                for &lanes in &lane_lengths(257) {
                    let row = lanes * 8;
                    for &offset in &[0usize, 8] {
                        let mut s = noise_window(
                            0x91u64
                                .wrapping_add(p)
                                .wrapping_add(c)
                                .wrapping_add(lanes as u64),
                            offset,
                            row,
                            8,
                        );
                        edge_lanes_u64(&mut s[offset..offset + row], p, Some(c));
                        let want = scalar_lane_oracle::<8>(&s[offset..offset + row], c, p);
                        // Overwrite into a fresh destination window.
                        let mut d = noise_window(
                            0x93u64
                                .wrapping_add(p)
                                .wrapping_add(c)
                                .wrapping_add(lanes as u64),
                            offset,
                            row,
                            8,
                        );
                        window_checked("wide into", &mut d, offset, &want, |dst| {
                            vector_entry!(token,
                            res_avx2::single::u64::mul_into_avx2, res_avx512::single::u64::mul_into_avx512,
                            dst, &s[offset..offset + row], c_mont, p => {
                                assert_eq!(dst, want, "wide into p {p} c {c} lanes {lanes} off {offset}");
                            });
                        });
                        // Accumulate onto a fresh destination window.
                        let mut f = noise_window(
                            0x94u64
                                .wrapping_add(p)
                                .wrapping_add(c)
                                .wrapping_add(lanes as u64),
                            offset,
                            row,
                            8,
                        );
                        let want_acc = scalar_lane_add_oracle::<8>(
                            &f[offset..offset + row],
                            &s[offset..offset + row],
                            c,
                            p,
                        );
                        window_checked("wide add", &mut f, offset, &want_acc, |dst| {
                            vector_entry!(token,
                            res_avx2::single::u64::mul_add_avx2, res_avx512::single::u64::mul_add_avx512,
                            dst, &s[offset..offset + row], c_mont, p => {
                                assert_eq!(dst, want_acc, "wide add p {p} c {c} lanes {lanes} off {offset}");
                            });
                        });
                        // In place on the source window itself.
                        window_checked("wide assign", &mut s, offset, &want, |dst| {
                            vector_entry!(token,
                            res_avx2::single::u64::mul_assign_avx2, res_avx512::single::u64::mul_assign_avx512,
                            dst, c_mont, p => {
                                assert_eq!(dst, want, "wide assign p {p} c {c} lanes {lanes} off {offset}");
                            });
                        });
                    }
                }
            }
        }
    });
}

/// Byte nibble-lookup kernels, exhaustive: every odd prime `P <= 127`,
/// every coefficient, and every raw byte 0..=255, through all three
/// dispositions against the integer oracle, at lengths below, at, and
/// above both vector widths (tails included).
#[test]
fn proven_residue_u8_lookup_coeff_is_exhaustive() {
    const PRIMES: [u64; 30] = [
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97, 101, 103, 107, 109, 113, 127,
    ];
    const LENS: [usize; 8] = [0, 1, 31, 32, 33, 63, 64, 65];
    for_vector_kernels(|token| {
        for &p in &PRIMES {
            let p8 = p as u8;
            for c in 0..p {
                let c8 = c as u8;
                // Full raw-byte coverage in one 256-byte body: the lanes
                // cycle all 256 values, so vector lanes and scalar tails
                // both meet raw bytes at and above `P`.
                let full: Vec<u8> = (0..=255u16).map(|x| x as u8).collect();
                let want: Vec<u8> = full
                    .iter()
                    .map(|&x| ((x as u128 * c as u128 % p as u128) as u64) as u8)
                    .collect();
                let mut got = vec![0u8; 256];
                vector_entry!(token,
                res_avx2::single::u8::mul_into_avx2, res_avx512::single::u8::mul_into_avx512,
                &mut got, &full, c8, p8 => {
                    assert_eq!(got, want, "lookup into p {p} c {c}");
                });
                let want_add: Vec<u8> = full
                    .iter()
                    .map(|&x| {
                        (((x as u128 % p as u128) + x as u128 * c as u128 % p as u128) % p as u128)
                            as u8
                    })
                    .collect();
                let mut acc = full.clone();
                vector_entry!(token,
                res_avx2::single::u8::mul_add_avx2, res_avx512::single::u8::mul_add_avx512,
                &mut acc, &full, c8, p8 => {
                    assert_eq!(acc, want_add, "lookup add p {p} c {c}");
                });
                let mut inplace = full.clone();
                vector_entry!(token,
                res_avx2::single::u8::mul_assign_avx2, res_avx512::single::u8::mul_assign_avx512,
                &mut inplace, c8, p8 => {
                    assert_eq!(inplace, want, "lookup assign p {p} c {c}");
                });
                for &len in &LENS {
                    // Guard-padded backings; source and destination offsets
                    // vary with the prime and coefficient.
                    let (doff, soff) = ((p as usize) % 3, (c as usize) % 3);
                    let src: Vec<u8> = (0..len)
                        .map(|i| ((i * 37 + c as usize) % 256) as u8)
                        .collect();
                    let tail_want: Vec<u8> = src
                        .iter()
                        .map(|&x| ((x as u128 * c as u128 % p as u128) as u64) as u8)
                        .collect();
                    let mut s = noise_window(0xa1 + p + c, soff, len, 2);
                    s[soff..soff + len].copy_from_slice(&src);
                    let before_s = s.clone();
                    let mut d = noise_window(0xa2 + p + c, doff, len, 2);
                    window_checked("lookup into", &mut d, doff, &tail_want, |dst| {
                        vector_entry!(token,
                        res_avx2::single::u8::mul_into_avx2, res_avx512::single::u8::mul_into_avx512,
                        dst, &s[soff..soff + len], c8, p8 => {
                            assert_eq!(dst, tail_want, "lookup into tail p {p} c {c} len {len}");
                        });
                    });
                    assert_eq!(&s[..], &before_s[..], "source untouched");
                    // Accumulate onto raw destination bytes (the destination
                    // doubles as the addend oracle).
                    let mut f = noise_window(0xa3 + p + c, doff, len, 2);
                    let tail_add: Vec<u8> = f[doff..doff + len]
                        .iter()
                        .zip(src.iter())
                        .map(|(&d, &x)| {
                            (((d as u128 % p as u128) + x as u128 * c as u128 % p as u128)
                                % p as u128) as u8
                        })
                        .collect();
                    window_checked("lookup add", &mut f, doff, &tail_add, |dst| {
                        vector_entry!(token,
                        res_avx2::single::u8::mul_add_avx2, res_avx512::single::u8::mul_add_avx512,
                        dst, &s[soff..soff + len], c8, p8 => {
                            assert_eq!(dst, tail_add, "lookup add tail p {p} c {c} len {len}");
                        });
                    });
                    // In place on the source window itself.
                    window_checked("lookup assign", &mut s, soff, &tail_want, |dst| {
                        vector_entry!(token,
                        res_avx2::single::u8::mul_assign_avx2, res_avx512::single::u8::mul_assign_avx512,
                        dst, c8, p8 => {
                            assert_eq!(dst, tail_want, "lookup assign tail p {p} c {c} len {len}");
                        });
                    });
                }
            }
        }
    });
}

/// The delayed block-final oracle: per lane, `sum_t (x_t mod P) * c_t mod P`
/// over canonical raw-lane sources.
fn delayed_oracle(
    sources: &[&[u8]],
    coeffs: &[u64],
    nrows: usize,
    row_len: usize,
    p: u64,
) -> Vec<u8> {
    let mut want = vec![0u8; nrows * row_len];
    for j in 0..nrows {
        for (l, w) in want[j * row_len..(j + 1) * row_len]
            .chunks_exact_mut(4)
            .enumerate()
        {
            let mut acc: u128 = 0;
            for (t, src) in sources.iter().enumerate() {
                let x = u64::from(u32::from_le_bytes(
                    src[l * 4..l * 4 + 4].try_into().unwrap(),
                )) % p;
                acc += u128::from(x) * u128::from(coeffs[t * nrows + j]);
            }
            w.copy_from_slice(&((acc % u128::from(p)) as u32).to_le_bytes());
        }
    }
    want
}

/// The accumulate variant: `(destination lane + oracle lane) mod P` per
/// canonical lane.
fn delayed_add_oracle(dest: &[u8], want: &[u8], p: u64) -> Vec<u8> {
    dest.chunks_exact(4)
        .zip(want.chunks_exact(4))
        .flat_map(|(d, r)| {
            let d = u128::from(u64::from(u32::from_le_bytes(d.try_into().unwrap())) % p);
            let r = u128::from(u32::from_le_bytes(r.try_into().unwrap()));
            (((d + r) % u128::from(p)) as u32).to_le_bytes()
        })
        .collect()
}

/// Delayed-reduction prepared matrix kernels past dispatch: the direct
/// AVX2 and AVX-512 entries against the independent block-final `u128`
/// oracle, then overwrite or modular add of the raw destination. Sources
/// carry raw lanes (noise plus all-ones words); every stored lane is
/// canonical. Rows sit at byte offsets 0 and 4 in a larger buffer, whose
/// guards must survive untouched.
#[test]
fn proven_residue_delayed_matrix_matches_oracle() {
    use fgf::internals::kernel::x86::residue::PreparedResidue;

    const PRIMES: [u64; 8] = [
        65_537,
        1_000_000_007,
        1_073_741_827,
        1_280_000_003,
        1_431_655_751,
        2_013_265_921,
        2_147_483_647,
        4_294_967_291,
    ];
    const LONG_LANES: usize = 260;
    for_vector_kernels(|token| {
        for &p in &PRIMES {
            let k = ((1u128 << 32) / p as u128) as usize;
            if k < 2 {
                // The kernel itself rejects `k < 2`, and routing requires a
                // deeper delay, so the fallback covers this prime through
                // `ops`.
                continue;
            }
            let p32 = p as u32;
            let mut counts = vec![0usize, 1, k - 1, k, k + 1, 16, 17];
            counts.sort_unstable();
            counts.dedup();
            for &nterms in &counts {
                // Source counts past the small panel only run at two lane
                // counts; the oracle is linear in sources either way.
                let lane_counts: Vec<usize> = if nterms > 32 {
                    vec![1, 9]
                } else {
                    let mut lanes: Vec<usize> = (0..=17).collect();
                    lanes.push(LONG_LANES);
                    lanes
                };
                for &lanes in &lane_counts {
                    let row_len = lanes * 4;
                    for nrows in 1..=6usize {
                        for &offset in &[0usize, 4] {
                            // Coefficients cycle {0, 1, P-1} so every row
                            // and column covers all three.
                            let raw: Vec<u64> =
                                (0..nterms * nrows).map(|i| [0, 1, p - 1][i % 3]).collect();
                            let flat: Vec<PreparedResidue> = raw
                                .iter()
                                .map(|&c| {
                                    let q = (c as u128 * (1u128 << 32) / p as u128) as u64;
                                    PreparedResidue::from_word(c | (q << 32))
                                })
                                .collect();
                            // Two source fixtures: deterministic noise with
                            // edge lanes, and raw all-ones words.
                            for &ones in &[false, true] {
                                let sources: Vec<Vec<u8>> = (0..nterms)
                                    .map(|t| {
                                        let mut src = if ones {
                                            vec![0xFFu8; row_len]
                                        } else {
                                            noise(row_len, 0xd1 + p + t as u64 + lanes as u64)
                                        };
                                        let head = src.len().min(32);
                                        edge_lanes_u32(&mut src[..head], p, t, None);
                                        src
                                    })
                                    .collect();
                                let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                                let terms = FlatMatrix {
                                    coefficients: &flat,
                                    nrows,
                                    sources: &refs,
                                };
                                let want = delayed_oracle(&refs, &raw, nrows, row_len, p);
                                let pad = offset + nrows * row_len + offset;
                                let span = nrows * row_len;
                                let msg = |op: &str| {
                                    format!(
                                        "delayed {op} p {p} terms {nterms} rows {nrows} lanes {lanes} ones {ones} off {offset}"
                                    )
                                };
                                // Overwrite past dispatch. The nonzero
                                // destination catches accumulation bugs.
                                let mut backing = noise(pad, 0xd2 + p + nterms as u64);
                                let before = backing.clone();
                                for b in backing[offset..offset + span].iter_mut() {
                                    *b = b.wrapping_mul(3).wrapping_add(0x5a);
                                }
                                vector_entry!(token,
                                res_avx2::matrix::mul_into_matrix_avx2_with, res_avx512::matrix::mul_into_matrix_avx512_with,
                                &mut backing[offset..offset + span], row_len, nrows, &terms, p32 => {
                                    assert_eq!(&backing[offset..offset + span], want, "{}", msg("into"));
                                });
                                assert_guards("delayed into", &backing, &before, offset, span);
                                // Accumulation past dispatch. An empty sum is
                                // a no-op: the destination, canonical or not,
                                // survives byte-identical.
                                let mut backing = noise(pad, 0xd3 + p + nterms as u64);
                                let want_add = if nterms > 0 {
                                    delayed_add_oracle(&backing[offset..offset + span], &want, p)
                                } else {
                                    backing[offset..offset + span].to_vec()
                                };
                                let before = backing.clone();
                                vector_entry!(token,
                                res_avx2::matrix::mul_add_matrix_avx2_with, res_avx512::matrix::mul_add_matrix_avx512_with,
                                &mut backing[offset..offset + span], row_len, nrows, &terms, p32 => {
                                    assert_eq!(&backing[offset..offset + span], want_add, "{}", msg("add"));
                                });
                                assert_guards("delayed add", &backing, &before, offset, span);
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Asserts both delayed entries panic on `modulus` before the first lane,
/// with the destination untouched.
fn delayed_rejects(
    token: VectorToken,
    coeff: x86::residue::PreparedResidue,
    row_len: usize,
    nrows: usize,
    modulus: u32,
    what: &str,
) {
    let src = vec![0u8; 32];
    let terms = FlatMatrix {
        coefficients: &[coeff],
        nrows,
        sources: &[src.as_slice()],
    };
    for into in [true, false] {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut rows = vec![0u8; row_len];
            if into {
                vector_call!(
                    token,
                    res_avx2::matrix::mul_into_matrix_avx2_with,
                    res_avx512::matrix::mul_into_matrix_avx512_with,
                    &mut rows,
                    row_len,
                    nrows,
                    &terms,
                    modulus
                );
            } else {
                vector_call!(
                    token,
                    res_avx2::matrix::mul_add_matrix_avx2_with,
                    res_avx512::matrix::mul_add_matrix_avx512_with,
                    &mut rows,
                    row_len,
                    nrows,
                    &terms,
                    modulus
                );
            }
        }));
        outcome.expect_err(&format!(
            "{what}: into={into} must reject modulus {modulus}"
        ));
    }
}

/// The delayed entries reject even, non-positive, and depth-below-two
/// moduli, noncanonical coefficients, and overflowing row geometry before
/// the first lane.
#[test]
fn proven_residue_delayed_matrix_rejects_bad_inputs() {
    for_vector_kernels(|token| {
        let coeff = || x86::residue::PreparedResidue::from_word(1 | (1u64 << 32));
        delayed_rejects(token, coeff(), 32, 1, 2, "even modulus");
        for modulus in [0u32, 1] {
            delayed_rejects(
                token,
                x86::residue::PreparedResidue::from_word(0),
                32,
                1,
                modulus,
                "non-positive modulus",
            );
        }
        delayed_rejects(
            token,
            coeff(),
            32,
            1,
            4_294_967_291,
            "depth-below-two modulus",
        );
        let p = 1_000_000_007u32;
        delayed_rejects(
            token,
            x86::residue::PreparedResidue::from_word(u64::from(p) | (1u64 << 32)),
            32,
            1,
            p,
            "noncanonical coefficient",
        );
        delayed_rejects(
            token,
            coeff(),
            32,
            usize::MAX,
            1_000_000_007,
            "overflowing row geometry",
        );
    });
}

/// Asserts `body` panics on `dst` and that `dst` still holds `sentinel` bytes
/// afterwards, proving the rejection preceded every write.
fn rejects_without_mutating(sentinel: &[u8], body: impl FnOnce(&mut [u8])) {
    let mut got = sentinel.to_vec();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(&mut got)));
    assert!(outcome.is_err(), "invalid gather offsets must panic");
    assert_eq!(
        got, sentinel,
        "a rejected gather must not write any destination byte",
    );
}

/// The AVX2 gather rejects an invalid later offset before writing any
/// destination byte, in both fallback shapes: 33 bytes is one whole 32-byte
/// lane plus a 1-byte tail, and 288 bytes is nine whole lanes.
#[test]
fn direct_avx2_gather_rejects_invalid_offset_before_mutation() {
    let Some(token) = tier_gate::summon::<X64V3Token>() else {
        eprintln!("skipping: no AVX2 on this host");
        return;
    };
    for (region_len, dst_len, offsets, seed) in [
        (128usize, 33usize, &[0u32, 96][..], 0x61u64),
        (512, 288, &[0u32, 32, 480][..], 0x63),
    ] {
        let region = noise(region_len, seed);
        rejects_without_mutating(&noise(dst_len, seed + 1), |got| {
            x86::bytes::xor_gather_avx2(token, &region, got, offsets);
        });
    }
}

/// On an AVX-512+GFNI host the process and field backends must actually
/// report `V4x`; a green run alone never proves the tier executed. A
/// `SIMD_BACKEND` request below `v4x` lowers the tier on purpose, and hosts
/// without the token cannot select it; both report a skip and return.
#[cfg(feature = "simd512")]
#[test]
fn v4x_host_selects_v4x_backends() {
    use fgf::binary::Polynomial;
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Backend, backend, backend_for};

    let downgrade = std::env::var("SIMD_BACKEND")
        .ok()
        .filter(|tier| tier != "v4x");
    if let Some(tier) = &downgrade {
        eprintln!("skipping V4x assertion: SIMD_BACKEND={tier} requests a lower tier");
        return;
    }
    if tier_gate::summon::<X64V4xToken>().is_none() {
        eprintln!("skipping V4x assertion: host cannot summon X64V4xToken");
        return;
    }
    assert_eq!(
        backend(),
        Backend::V4x,
        "AVX-512+GFNI summons but dispatch did not select V4x"
    );
    assert_eq!(
        backend_for::<FiniteField<2, 8, Polynomial<RS>>>(),
        Backend::V4x,
        "FiniteField<2, 8, Polynomial<RS>> does not report V4x on a V4x host"
    );
    // Both prime fields carry 64-byte kernels on V4x.
    assert_eq!(
        (backend_for::<Mersenne31>(), backend_for::<Goldilocks>()),
        (Backend::V4x, Backend::V4x),
        "prime fields do not report V4x on a V4x host"
    );
}

// --- Radix-2 DIT block-stage drivers ---

/// Overwrites the eight-byte lanes of `bytes` with `cycle[i % 10]`, keeping
/// the lane's noise where the cycle index is out of range.
fn fill_lanes_u64(bytes: &mut [u8], cycle: &[u64]) {
    for (i, lane) in bytes.chunks_exact_mut(8).enumerate() {
        if let Some(&v) = cycle.get(i % 10) {
            lane.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Overwrites each eight-byte element of `bytes` with `cycle[i % 10]` in the
/// low limb and its `0x2A` variant in the high limb.
fn fill_qm31_elements(bytes: &mut [u8], cycle: &[u32]) {
    for (i, element) in bytes.chunks_exact_mut(8).enumerate() {
        if let Some(&raw) = cycle.get(i % 10) {
            element[..4].copy_from_slice(&raw.to_le_bytes());
            element[4..8].copy_from_slice(&(raw ^ 0x2A).to_le_bytes());
        }
    }
}

/// The `count` deterministic twiddle values the block-stage differentials
/// share: both short-circuits, both extremes, then a spread of canonical
/// values, seeded from the geometry.
fn spread_values(p: u64, row_len: usize, half: usize, blocks: usize, count: usize) -> Vec<u64> {
    let mut values = vec![0, 1, p - 1, p / 2 + 1];
    let mut state = (p ^ (row_len as u64) ^ (half as u64) ^ (blocks as u64)) | 1;
    while values.len() < count {
        values.push((lcg(&mut state) >> 11) % p);
    }
    values.truncate(count);
    values
}

/// The shared block-stage sweep: every `(row_len, half, blocks)` geometry at
/// both lane offsets, the caller's edge-filled input, its oracle, and the
/// guarded stage run. `lane` is the element width in bytes; the two noise
/// seeds differ by two.
#[allow(clippy::too_many_arguments)]
fn butterfly_sweep<W: Copy>(
    token: VectorToken,
    row_lens: &[usize],
    halves: &[usize],
    blocks: &[usize],
    lane: usize,
    seed: u64,
    fill: impl Fn(&mut [u8], usize, usize, usize),
    twiddles: impl Fn(usize, usize, usize) -> Vec<W>,
    oracle: impl Fn(&[u8], usize, usize, usize, &[W]) -> Vec<u8>,
    run: impl Fn(VectorToken, &mut [u8], usize, &[W], &[u8], &str),
) {
    for &row_len in row_lens {
        for &half in halves {
            for &blocks in blocks {
                let values = twiddles(row_len, half, blocks);
                for &offset in &[0usize, lane] {
                    let stage_bytes = blocks * 2 * half * row_len;
                    let pad = offset + stage_bytes + lane;
                    let mut rows =
                        noise(pad, seed + row_len as u64)[offset..offset + stage_bytes].to_vec();
                    fill(&mut rows, row_len, half, blocks);
                    let want = oracle(&rows, row_len, half, blocks, &values);
                    let tag = format!("row_len {row_len} half {half} blocks {blocks} off {offset}");
                    let mut backing = noise(pad, seed + 2 + row_len as u64);
                    let before = backing.to_vec();
                    backing[offset..offset + stage_bytes].copy_from_slice(&rows);
                    run(
                        token,
                        &mut backing[offset..offset + stage_bytes],
                        row_len,
                        &values,
                        &want,
                        &tag,
                    );
                    assert_guards(&tag, &backing, &before, offset, stage_bytes);
                }
            }
        }
    }
}

/// Reads limb `index` (0 = real, 1 = imaginary) of one 8-byte QM31 element.
fn limb(element: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(element[index * 4..index * 4 + 4].try_into().unwrap())
}

/// The independent `2^31 ≡ 1` limb fold: one split plus one conditional
/// subtract, valid for every raw `u32`.
fn fold_limb(x: u32, p: u32) -> u32 {
    let s = u64::from(x & p) + u64::from(x >> 31);
    (if s >= u64::from(p) {
        s - u64::from(p)
    } else {
        s
    }) as u32
}

/// The independent radix-2 DIT block oracle over `W`-byte lanes: low half
/// `(u + v*c) mod P` and high half `(u - v*c) mod P`, with raw lanes
/// reduced canonically through `u128` arithmetic.
fn dit_oracle<const W: usize>(
    rows: &[u8],
    row_len: usize,
    half: usize,
    blocks: usize,
    twiddles: &[u64],
    p: u128,
) -> Vec<u8> {
    let mut want = vec![0u8; rows.len()];
    let block_bytes = 2 * half * row_len;
    for block in 0..blocks {
        let base = block * block_bytes;
        let (lows, highs) = rows[base..base + block_bytes].split_at(half * row_len);
        let (want_lows, want_highs) = want[base..base + block_bytes].split_at_mut(half * row_len);
        for (j, (((low, high), want_low), want_high)) in lows
            .chunks_exact(row_len)
            .zip(highs.chunks_exact(row_len))
            .zip(want_lows.chunks_exact_mut(row_len))
            .zip(want_highs.chunks_exact_mut(row_len))
            .enumerate()
        {
            let c = u128::from(twiddles[j]);
            for (((l, lh), hl), hr) in want_low
                .chunks_exact_mut(W)
                .zip(low.chunks_exact(W))
                .zip(want_high.chunks_exact_mut(W))
                .zip(high.chunks_exact(W))
            {
                let u = lane_u128(lh) % p;
                let v = lane_u128(hr) % p;
                let w = v * c % p;
                let sum = u + w;
                l.copy_from_slice(
                    &(if sum >= p { sum - p } else { sum } as u64).to_le_bytes()[..W],
                );
                let diff = if u >= w { u - w } else { u + p - w };
                hl.copy_from_slice(&(diff as u64).to_le_bytes()[..W]);
            }
        }
    }
    want
}

/// The independent QuadMersenne31 complex oracle over eight-byte elements:
/// the per-limb complex twiddle product, then the canonical add and subtract.
fn qm31_oracle(
    rows: &[u8],
    row_len: usize,
    half: usize,
    blocks: usize,
    twiddles: &[[u32; 2]],
    p: u32,
) -> Vec<u8> {
    let mut want = vec![0u8; rows.len()];
    let block_bytes = 2 * half * row_len;
    let wide = u128::from(p);
    let p2 = wide * wide;
    for block in 0..blocks {
        let base = block * block_bytes;
        let (lows, highs) = rows[base..base + block_bytes].split_at(half * row_len);
        let (want_lows, want_highs) = want[base..base + block_bytes].split_at_mut(half * row_len);
        for (j, (((low, high), want_low), want_high)) in lows
            .chunks_exact(row_len)
            .zip(highs.chunks_exact(row_len))
            .zip(want_lows.chunks_exact_mut(row_len))
            .zip(want_highs.chunks_exact_mut(row_len))
            .enumerate()
        {
            let [cr, ci] = [u128::from(twiddles[j][0]), u128::from(twiddles[j][1])];
            for (((l, lh), hl), hr) in want_low
                .chunks_exact_mut(8)
                .zip(low.chunks_exact(8))
                .zip(want_high.chunks_exact_mut(8))
                .zip(high.chunks_exact(8))
            {
                let lr = u128::from(fold_limb(limb(lh, 0), p));
                let li = u128::from(fold_limb(limb(lh, 1), p));
                let vr = u128::from(fold_limb(limb(hr, 0), p));
                let vi = u128::from(fold_limb(limb(hr, 1), p));
                let wr = (vr * cr + p2 - vi * ci) % wide;
                let wi = (vi * cr + vr * ci) % wide;
                l[..4].copy_from_slice(&(((lr + wr) % wide) as u32).to_le_bytes());
                l[4..8].copy_from_slice(&(((li + wi) % wide) as u32).to_le_bytes());
                hl[..4].copy_from_slice(&(((lr + wide - wr) % wide) as u32).to_le_bytes());
                hl[4..8].copy_from_slice(&(((li + wide - wi) % wide) as u32).to_le_bytes());
            }
        }
    }
    want
}

/// Direct radix-2 DIT butterfly stages past dispatch: every four-byte row
/// class against the independent `u128` oracle over whole row blocks, with
/// raw lanes in — aliases at and above the modulus included — and canonical
/// lanes out, zero and unit twiddles included.
#[test]
fn proven_residue_u32_butterfly_stage_matches_oracle() {
    const PRIMES: [u64; 6] = [
        65_537,
        1_000_000_007,
        2_013_265_921,
        2_147_483_647,
        4_293_918_721,
        4_294_967_291,
    ];
    const ROW_LENS: [usize; 10] = [4, 16, 28, 32, 36, 60, 64, 68, 128, 132];
    const HALVES: [usize; 4] = [1, 2, 4, 8];
    const BLOCKS: [usize; 2] = [1, 2];
    for_vector_kernels(|token| {
        for &p in &PRIMES {
            butterfly_sweep(
                token,
                &ROW_LENS,
                &HALVES,
                &BLOCKS,
                4,
                0x2b1 + p,
                |rows, _, _, _| edge_lanes_u32(rows, p, 0, None),
                |row_len, half, blocks| spread_values(p, row_len, half, blocks, half),
                |rows, row_len, half, blocks, values| {
                    dit_oracle::<4>(rows, row_len, half, blocks, values, p as u128)
                },
                |token, live, row_len, values, want, tag| {
                    let prepared: Vec<x86::residue::PreparedResidue> = values
                        .iter()
                        .map(|&c| {
                            let q = ((c as u128 * (1u128 << 32) / p as u128) as u64) as u32;
                            x86::residue::PreparedResidue::from_word(c | ((q as u64) << 32))
                        })
                        .collect();
                    vector_entry!(token,
                    res_avx2::single::u32::butterfly_dit_stage_avx2, res_avx512::single::u32::butterfly_dit_stage_avx512,
                    live, row_len, &prepared, p as u32 => {
                        assert_eq!(live, want, "residue butterfly p {p} {tag}");
                    });
                },
            );
        }
    });
}

/// The direct butterfly-stage entries reject bad geometry before the first
/// lane: a zero or partial-lane row width, an empty twiddle table, and a
/// buffer that is not a whole number of row blocks — the residue stage, and
/// the Goldilocks and QuadMersenne31 stages likewise.
#[test]
fn proven_residue_butterfly_stage_rejects_bad_geometry() {
    for_vector_kernels(|token| {
        let prepared = [x86::residue::PreparedResidue::from_word(0)];
        let empty: [x86::residue::PreparedResidue; 0] = [];
        const LANE: &str = "not a positive whole four-byte lane width";
        let cases: [(&str, usize, usize, usize, &str); 4] = [
            ("residue butterfly zero row_len", 0, 1, 64, LANE),
            ("residue butterfly partial lane", 6, 1, 64, LANE),
            (
                "residue butterfly empty twiddles",
                32,
                0,
                64,
                "twiddles is empty",
            ),
            (
                "residue butterfly partial block",
                32,
                1,
                32,
                "not a whole number of",
            ),
        ];
        expect_geometry_panic(&cases, |row_len, half, rows_len| {
            let mut rows = vec![0u8; rows_len];
            let twiddles: &[x86::residue::PreparedResidue] =
                if half == 0 { &empty } else { &prepared[..half] };
            vector_call!(
                token,
                res_avx2::single::u32::butterfly_dit_stage_avx2,
                res_avx512::single::u32::butterfly_dit_stage_avx512,
                &mut rows,
                row_len,
                twiddles,
                65_537u32
            );
        });
        // The Goldilocks and QuadMersenne31 stages reject the same shapes.
        const WIDE: &str = "not a positive whole eight-byte lane width";
        const ELEMENT: &str = "not a positive whole eight-byte element width";
        const EMPTY: &str = "twiddles is empty";
        const BLOCK: &str = "not a whole number of";
        let full = [fgf::Elem::<fgf::prime::Goldilocks>::from_raw(0)];
        let gld_cases: [(&str, usize, usize, usize, &str); 4] = [
            ("goldilocks butterfly zero row_len", 0, 1, 64, WIDE),
            ("goldilocks butterfly partial lane", 12, 1, 64, WIDE),
            ("goldilocks butterfly empty twiddles", 32, 0, 64, EMPTY),
            ("goldilocks butterfly partial block", 32, 1, 32, BLOCK),
        ];
        expect_geometry_panic(&gld_cases, |row_len, half, rows_len| {
            let mut rows = vec![0u8; rows_len];
            vector_call!(
                token,
                gld::butterfly_dit_stage_avx2,
                gld::butterfly_dit_stage_avx512,
                &mut rows,
                row_len,
                &full[..half]
            );
        });
        let qm_cases: [(&str, usize, usize, usize, &str); 4] = [
            ("qm31 butterfly zero row_len", 0, 1, 64, ELEMENT),
            ("qm31 butterfly partial element", 12, 1, 64, ELEMENT),
            ("qm31 butterfly empty twiddles", 32, 0, 64, EMPTY),
            ("qm31 butterfly partial block", 32, 1, 32, BLOCK),
        ];
        expect_geometry_panic(&qm_cases, |row_len, half, rows_len| {
            let mut rows = vec![0u8; rows_len];
            vector_call!(
                token,
                qm31::butterfly_dit_stage_avx2,
                qm31::butterfly_dit_stage_avx512,
                &mut rows,
                row_len,
                half,
                |_| [0u32; 2]
            );
        });
    });
}

/// Direct radix-2 DIT butterfly stages past dispatch: Goldilocks lanes
/// against the independent `u128` oracle over whole row blocks, with raw
/// lanes in — aliases at and above the modulus included — and canonical
/// lanes out, zero and unit twiddles included. Row lengths cover one lane,
/// the AVX2 vector and its tails, the AVX-512 vector and its tails, and
/// whole vector multiples.
#[test]
fn proven_goldilocks_butterfly_stage_matches_oracle() {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const ROW_LENS: [usize; 12] = [8, 32, 40, 64, 72, 96, 104, 120, 128, 136, 256, 264];
    const HALVES: [usize; 4] = [1, 2, 4, 8];
    const BLOCKS: [usize; 2] = [1, 2];
    for_vector_kernels(|token| {
        butterfly_sweep(
            token,
            &ROW_LENS,
            &HALVES,
            &BLOCKS,
            8,
            0x2c1 + P,
            |rows, _, _, _| {
                fill_lanes_u64(
                    rows,
                    &[0, 1, P - 1, P, P + 1, u64::from(u32::MAX), u64::MAX],
                )
            },
            |row_len, half, blocks| spread_values(P, row_len, half, blocks, half),
            |rows, row_len, half, blocks, values| {
                dit_oracle::<8>(rows, row_len, half, blocks, values, P as u128)
            },
            |token, live, row_len, values, want, tag| {
                let twiddles: Vec<fgf::Elem<fgf::prime::Goldilocks>> = values
                    .iter()
                    .map(|&c| fgf::Elem::<fgf::prime::Goldilocks>::from_raw(c))
                    .collect();
                vector_entry!(token,
                gld::butterfly_dit_stage_avx2, gld::butterfly_dit_stage_avx512,
                live, row_len, &twiddles => {
                    assert_eq!(live, want, "goldilocks butterfly {tag}");
                });
            },
        );
    });
}

/// Direct radix-2 DIT butterfly stages past dispatch: QM31 elements against
/// the independent `u128` complex oracle over whole row blocks, with raw
/// limbs in — aliases at and above the modulus included — and canonical
/// limbs out, complex-zero, unit, and imaginary-unit twiddles included.
#[test]
fn proven_quad_mersenne31_butterfly_stage_matches_oracle() {
    const P: u32 = 0x7FFF_FFFF;
    const ROW_LENS: [usize; 12] = [8, 32, 40, 64, 72, 96, 104, 120, 128, 136, 256, 264];
    const HALVES: [usize; 4] = [1, 2, 4, 8];
    const BLOCKS: [usize; 2] = [1, 2];
    for_vector_kernels(|token| {
        butterfly_sweep(
            token,
            &ROW_LENS,
            &HALVES,
            &BLOCKS,
            8,
            0x2c5 + u64::from(P),
            |rows, _, _, _| {
                fill_qm31_elements(
                    rows,
                    &[0, 1, P - 1, P, P + 1, 0x7FFF_FFFE, 0x8000_0000, u32::MAX],
                )
            },
            |row_len, half, _| {
                // Complex zero, complex unit, the imaginary unit, both limb
                // extremes, then a deterministic spread of canonical pairs,
                // exactly `half` of them.
                let mut values: Vec<[u32; 2]> = vec![[0, 0], [1, 0], [P - 1, P - 1], [0, 1]];
                let mut state = (u64::from(P) ^ (row_len as u64) ^ (half as u64)) | 1;
                while values.len() < half {
                    let s = lcg(&mut state);
                    values.push([
                        ((s >> 11) % u64::from(P)) as u32,
                        ((s >> 43) % u64::from(P)) as u32,
                    ]);
                }
                values.truncate(half);
                values
            },
            |rows, row_len, half, blocks, values| {
                qm31_oracle(rows, row_len, half, blocks, values, P)
            },
            |token, live, row_len, values, want, tag| {
                vector_entry!(token,
                qm31::butterfly_dit_stage_avx2, qm31::butterfly_dit_stage_avx512,
                live, row_len, values.len(), |j| values[j] => {
                    assert_eq!(live, want, "qm31 butterfly {tag}");
                });
            },
        );
    });
}

/// Direct radix-2 DIT butterfly stages past dispatch: every `±2^k`
/// Goldilocks twiddle plus zero and generic controls, and the QM31 corner
/// twiddles, against the independent oracles, with every lane forced to a
/// raw edge value and the 32-byte remainder shapes of the AVX-512 stage
/// covered.
#[test]
fn proven_prime_butterfly_stage_corner_twiddles_match_oracle() {
    for_vector_kernels(|token| {
        // Goldilocks: every power of two and its additive inverse, then zero
        // and two generic controls.
        const P: u64 = 0xFFFF_FFFF_0000_0001;
        const ROW_LENS: [usize; 6] = [32, 40, 64, 96, 104, 128];
        const EDGES: [u64; 6] = [P, P + 1, u64::MAX, 0, 1, P - 1];
        let mut twiddle_values: Vec<u64> = (0..64u32)
            .flat_map(|k| [1u64 << k, P - (1u64 << k)])
            .collect();
        twiddle_values.push(0);
        twiddle_values.push(0x1234_5678_9ABC_DEF0 % P);
        twiddle_values.push(P - 0x1234_5678_9ABC_DEF0 % P);
        for &c in &twiddle_values {
            for &row_len in &ROW_LENS {
                let stage_bytes = 2 * row_len;
                // Every lane forced onto a raw edge value; the cycle of
                // six puts both raw modulus aliases and both extremes into
                // even the shortest row.
                let mut rows = vec![0u8; stage_bytes];
                for (i, lane) in rows.chunks_exact_mut(8).enumerate() {
                    lane.copy_from_slice(&EDGES[i % EDGES.len()].to_le_bytes());
                }
                let want = dit_oracle::<8>(&rows, row_len, 1, 1, &[c], P as u128);
                let twiddles = [fgf::Elem::<fgf::prime::Goldilocks>::from_raw(c)];
                vector_entry!(token,
                gld::butterfly_dit_stage_avx2, gld::butterfly_dit_stage_avx512,
                &mut rows, row_len, &twiddles => {
                    assert_eq!(rows, want, "goldilocks shift twiddle {c:#x} row_len {row_len}");
                });
            }
        }
        // QM31: complex zero, the unit and its additive inverse, both
        // imaginary units, and generic twiddles.
        const QP: u32 = 0x7FFF_FFFF;
        const QROW_LENS: [usize; 6] = [32, 40, 64, 96, 104, 128];
        const QEDGES: [u32; 7] = [QP, QP + 1, u32::MAX, 0x8000_0000, 0, 1, QP - 1];
        const TWIDDLES: [[u32; 2]; 7] = [
            [0, 0],
            [1, 0],
            [QP - 1, 0],
            [0, 1],
            [0, QP - 1],
            [0x1234_5678, 0x0765_4321],
            [QP - 2, 3],
        ];
        for &tw in &TWIDDLES {
            for &row_len in &QROW_LENS {
                let stage_bytes = 2 * row_len;
                // Every limb forced onto a raw edge value; the real and
                // imaginary cycles are offset so both limbs of an element
                // differ.
                let mut rows = vec![0u8; stage_bytes];
                for (i, element) in rows.chunks_exact_mut(8).enumerate() {
                    element[..4].copy_from_slice(&QEDGES[i % QEDGES.len()].to_le_bytes());
                    element[4..8].copy_from_slice(&QEDGES[(i + 3) % QEDGES.len()].to_le_bytes());
                }
                let want = qm31_oracle(&rows, row_len, 1, 1, &[tw], QP);
                vector_entry!(token,
                qm31::butterfly_dit_stage_avx2, qm31::butterfly_dit_stage_avx512,
                &mut rows, row_len, 1, |_| tw => {
                    assert_eq!(rows, want, "qm31 corner twiddle {tw:?} row_len {row_len}");
                });
            }
        }
    });
}
