//! End-to-end differential tests for the token-gated `internals` surface.
//!
//! Both differential suites call architecture entries past dispatch. This
//! suite exercises the feature-gated facade as an external `internals`
//! consumer, through the shared request-bounded tier gate:
//! every arithmetic differential runs via [`tier_gate::run_entry`], which
//! materializes the entry's capability token only when the host ceiling and
//! the `SIMD_BACKEND` request ceiling allow the entry's tier, and reports
//! `kernel_differential executed tier=… entry=…` after a successful body, one
//! receipt per executed entry definition. Entries above the request ceiling
//! skip, so a test spanning several tiers still executes every allowed
//! weaker tier. Geometry-panic and allocation checks go through
//! [`tier_gate::summon`] instead and earn no receipts. The file also holds
//! the direct gather-offset validation cases and the tier capability queries
//! that read `internals` state.
//!
//! Destinations are seeded with nonzero noise before every overwrite
//! operation so an accumulation-into-destination bug cannot agree with the
//! overwrite oracle.

#![cfg(all(feature = "simd", feature = "std", target_arch = "x86_64"))]
#![allow(clippy::cast_possible_truncation)]
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use fgf::binary::{
    Aes8, BinaryField, FanPaar16, FanPaar32, FanPaar64, Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
#[cfg(feature = "simd512")]
use fgf::internals::kernel::X64V4xToken;
use fgf::internals::kernel::matrix_provider::{FlatMatrix, Matrix};
use fgf::internals::kernel::tables::{
    FpTowerTables, ScaleTable, TowerCoeff, TowerTables, gf32_tiles_raw, gf64_tiles_raw,
    isomorphism_to_aes_poly,
};
use fgf::internals::kernel::x86_64::{self as x86, gf8::Prepared};
use fgf::internals::kernel::{
    ButterflyDir, Radix2Dir, X64V2Token, X64V3GfniCryptoToken, X64V3Token, butterfly,
};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem};

#[path = "../src/kernel/tests/fixtures.rs"]
mod fixtures;

use fixtures::noise_odd_seed as noise;

#[path = "internals/goldilocks_wrap.rs"]
mod goldilocks_wrap;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod tier_gate {
    use archmage::SimdToken;
    use core::any::type_name;
    use fgf::Backend;
    use fgf::internals::kernel::{
        X64V1Token, X64V2Token, X64V3GfniCryptoToken, X64V3Token, proof, x86_64::Proof,
    };
    #[cfg(feature = "simd512")]
    use fgf::internals::kernel::{X64V4Token, X64V4xToken};
    use std::collections::HashSet;
    use std::io::Write;
    use std::sync::{LazyLock, Mutex};

    pub trait TokenTier: SimdToken {
        const TIER: Backend;
        fn extract(p: Proof) -> Option<Self>;
    }

    impl TokenTier for X64V1Token {
        const TIER: Backend = Backend::V2;
        fn extract(p: Proof) -> Option<Self> {
            match p {
                #[cfg(feature = "simd512")]
                Proof::V4x(t) => Some(t.v4().v3().v2().v1()),
                Proof::V3GfniCrypto(t) => Some(t.v3().v2().v1()),
                Proof::V3(t) => Some(t.v2().v1()),
                Proof::V2(t) => Some(t.v1()),
                Proof::Scalar => None,
            }
        }
    }

    impl TokenTier for X64V2Token {
        const TIER: Backend = Backend::V2;
        fn extract(p: Proof) -> Option<Self> {
            match p {
                #[cfg(feature = "simd512")]
                Proof::V4x(t) => Some(t.v4().v3().v2()),
                Proof::V3GfniCrypto(t) => Some(t.v3().v2()),
                Proof::V3(t) => Some(t.v2()),
                Proof::V2(t) => Some(t),
                Proof::Scalar => None,
            }
        }
    }

    impl TokenTier for X64V3Token {
        const TIER: Backend = Backend::V3;
        fn extract(p: Proof) -> Option<Self> {
            match p {
                #[cfg(feature = "simd512")]
                Proof::V4x(t) => Some(t.v4().v3()),
                Proof::V3GfniCrypto(t) => Some(t.v3()),
                Proof::V3(t) => Some(t),
                Proof::V2(_) | Proof::Scalar => None,
            }
        }
    }

    impl TokenTier for X64V3GfniCryptoToken {
        const TIER: Backend = Backend::V3GfniCrypto;
        fn extract(p: Proof) -> Option<Self> {
            match p {
                #[cfg(feature = "simd512")]
                Proof::V4x(t) => Some(t.v3_gfni_crypto()),
                Proof::V3GfniCrypto(t) => Some(t),
                Proof::V3(_) | Proof::V2(_) | Proof::Scalar => None,
            }
        }
    }

    #[cfg(feature = "simd512")]
    impl TokenTier for X64V4Token {
        const TIER: Backend = Backend::V4x;
        fn extract(p: Proof) -> Option<Self> {
            match p {
                Proof::V4x(t) => Some(t.v4()),
                Proof::V3GfniCrypto(_) | Proof::V3(_) | Proof::V2(_) | Proof::Scalar => None,
            }
        }
    }

    #[cfg(feature = "simd512")]
    impl TokenTier for X64V4xToken {
        const TIER: Backend = Backend::V4x;
        fn extract(p: Proof) -> Option<Self> {
            match p {
                Proof::V4x(t) => Some(t),
                Proof::V3GfniCrypto(_) | Proof::V3(_) | Proof::V2(_) | Proof::Scalar => None,
            }
        }
    }

    static CHECK_REQUIREMENT: LazyLock<()> = LazyLock::new(|| {
        if let Ok(name) = std::env::var("FGF_REQUIRE_TIER") {
            let ok = match name.as_str() {
                "v4x" => {
                    #[cfg(feature = "simd512")]
                    {
                        X64V4xToken::summon().is_some()
                    }
                    #[cfg(not(feature = "simd512"))]
                    {
                        false
                    }
                }
                "v3_gfni_crypto" => X64V3GfniCryptoToken::summon().is_some(),
                "v3" => X64V3Token::summon().is_some(),
                "v2" => X64V2Token::summon().is_some(),
                "scalar" => true,
                _ => panic!("unsupported required tier: {name}"),
            };
            assert!(ok, "kernel capability missing: required={name}");
        }
    });

    pub fn summon<T: TokenTier>() -> Option<T> {
        *CHECK_REQUIREMENT;
        T::extract(proof())
    }

    static EXECUTED: LazyLock<Mutex<HashSet<&'static str>>> =
        LazyLock::new(|| Mutex::new(HashSet::new()));

    pub fn run_entry<T: TokenTier, E>(entry: E, body: impl FnOnce(T, E)) {
        let Some(token) = summon::<T>() else {
            return;
        };
        let identity = type_name::<E>();
        body(token, entry);
        let mut executed = EXECUTED.lock().expect("entry receipt lock poisoned");
        if executed.insert(identity) {
            let path = definition_path(identity);
            let receipt = format!(
                "\nkernel_differential executed tier={} entry={path}\n",
                T::TIER.name()
            );
            std::io::stderr()
                .lock()
                .write_all(receipt.as_bytes())
                .expect("writing kernel execution receipt");
        }
    }

    fn definition_path(name: &str) -> String {
        let mut path = String::new();
        let mut depth = 0usize;
        for ch in name.chars() {
            match ch {
                '<' => depth += 1,
                '>' => depth = depth.checked_sub(1).expect("unbalanced entry identity"),
                _ if depth == 0 => path.push(ch),
                _ => {}
            }
        }
        assert_eq!(depth, 0, "unbalanced entry identity");
        assert!(
            path.starts_with("fgf::kernel::x86_64::")
                && path.split("::").all(|part| {
                    !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                }),
            "entry identity is not a kernel definition path: {name}"
        );
        path
    }
}

type Gf16 = Rijndael16;

const AES_POLY: u128 = 0x11B;
const RS_POLY: u128 = 0x11D;

const fn gf8_mul_const(poly: u128, mut a: u8, mut b: u8) -> u8 {
    let red = poly as u8;
    let mut acc = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b & 1) != 0 {
            acc ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= red;
        }
        b >>= 1;
        i += 1;
    }
    acc
}

const fn build_gf8_scale_bank(poly: u128) -> [ScaleTable; 256] {
    let mut bank = [ScaleTable {
        coeff: 0,
        lo: [0; 16],
        hi: [0; 16],
    }; 256];
    let mut c = 0usize;
    while c < 256 {
        let cb = c as u8;
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut i = 0usize;
        while i < 16 {
            lo[i] = gf8_mul_const(poly, cb, i as u8);
            hi[i] = gf8_mul_const(poly, cb, (i as u8) << 4);
            i += 1;
        }
        bank[c] = ScaleTable { coeff: cb, lo, hi };
        c += 1;
    }
    bank
}

const fn build_gf8_affine_bank(poly: u128) -> [u64; 256] {
    let mut bank = [0u64; 256];
    let mut c = 0usize;
    while c < 256 {
        let cb = c as u8;
        let mut cols = [0u8; 8];
        let mut k = 0;
        while k < 8 {
            cols[k] = gf8_mul_const(poly, cb, 1u8 << k);
            k += 1;
        }
        let mut map = 0u64;
        let mut r = 0;
        while r < 8 {
            let mut row = 0u8;
            let mut k = 0;
            while k < 8 {
                row |= ((cols[k] >> (7 - r)) & 1) << k;
                k += 1;
            }
            map |= (row as u64) << (8 * r);
            r += 1;
        }
        bank[c] = map;
        c += 1;
    }
    bank
}

static AES_SCALE: [ScaleTable; 256] = build_gf8_scale_bank(AES_POLY);
static AES_AFFINE: [u64; 256] = build_gf8_affine_bank(AES_POLY);
static RS_SCALE: [ScaleTable; 256] = build_gf8_scale_bank(RS_POLY);
static RS_AFFINE: [u64; 256] = build_gf8_affine_bank(RS_POLY);

trait Gf8Poly: BinaryField<Raw = u8> + FieldBuffer {
    const POLY: u128;
    const SCALE: &'static [ScaleTable; 256];
    const AFFINE: &'static [u64; 256];
}

impl Gf8Poly for Aes8 {
    const POLY: u128 = AES_POLY;
    const SCALE: &'static [ScaleTable; 256] = &AES_SCALE;
    const AFFINE: &'static [u64; 256] = &AES_AFFINE;
}

impl Gf8Poly for Rs8 {
    const POLY: u128 = RS_POLY;
    const SCALE: &'static [ScaleTable; 256] = &RS_SCALE;
    const AFFINE: &'static [u64; 256] = &RS_AFFINE;
}

fn prepare_gf8<F: Gf8Poly>(coeff: Elem<F>) -> Prepared {
    let idx = coeff.to_raw() as usize;
    Prepared::from_raw(&F::SCALE[idx], F::AFFINE[idx])
}

fn scale_table<F: Gf8Poly>(coeff: Elem<F>) -> &'static ScaleTable {
    &F::SCALE[coeff.to_raw() as usize]
}

fn scalar_mul_add<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) + coeff * F::decode(s));
    }
}

fn scalar_mul_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, coeff * F::decode(d));
    }
}

fn scalar_mul_elementwise<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x) * F::decode(y));
    }
}

/// Byte lengths straddling the 16/32-byte lane boundaries and tails.
#[cfg(not(miri))]
const LENGTHS8: &[usize] = fixtures::LANE_BOUNDARY_LENGTHS;
/// Truncated under Miri to empty, tiny, lane-minus-one, lane, lane-plus-one,
/// and two lanes with a tail; the long rows only multiply interpreted bytes.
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
/// Truncated under Miri to single, pair, full group, and group-plus-one: the
/// walk-transition counters are safe control flow, while every row window
/// keeps the offset-row residue.
#[cfg(miri)]
const ROW_COUNTS: &[usize] = &[1, 2, 4, 5];
#[cfg(not(miri))]
/// 617 bytes: six 96-byte three-lane tiles, one whole 32-byte lane, and a
/// sub-lane tail.
const ROW_LENS: &[usize] = fixtures::ROW_LENGTHS;
/// Truncated under Miri: the long row only multiplies interpreted bytes.
#[cfg(miri)]
const ROW_LENS: &[usize] = &[2, 32, 34];
#[cfg(not(miri))]
const EVEN_ROW_LENS: &[usize] = fixtures::EVEN_ROW_LENGTHS;
/// Truncated under Miri on the same terms as `ROW_LENS`.
#[cfg(miri)]
const EVEN_ROW_LENS: &[usize] = &[2, 32, 34];
#[cfg(not(miri))]
const NTERMS: &[usize] = fixtures::TERM_COUNTS;
/// Truncated under Miri to single, pair, and one count past the resolve
/// chunk, which keeps the scratch-staging seam.
#[cfg(miri)]
const NTERMS: &[usize] = &[1, 2, 9];

/// GF(2^8) coefficients: both short-circuits, the extremes, a spread.
fn gf8_coeffs() -> Vec<Elem<Aes8>> {
    #[cfg(not(miri))]
    let raw = fixtures::GF8_COEFFICIENTS;
    // Short-circuits, one ordinary value, and the extreme under Miri.
    #[cfg(miri)]
    let raw = [0u8, 1, 0x53, 0xff];
    raw.iter().map(|&c| Elem::<Aes8>::from_raw(c)).collect()
}

/// The Reed–Solomon field's coefficients, same byte spread under `0x11D`.
fn gf8_rs_coeffs() -> Vec<Elem<Rs8>> {
    #[cfg(not(miri))]
    let raw = fixtures::GF8_COEFFICIENTS;
    // Short-circuits, one ordinary value, and the extreme under Miri.
    #[cfg(miri)]
    let raw = [0u8, 1, 0x53, 0xff];
    raw.iter().map(|&c| Elem::<Rs8>::from_raw(c)).collect()
}

/// GF(2^16) coefficients: short-circuits, pure components, mixed, extremes.
fn gf16_coeffs() -> Vec<Elem<Gf16>> {
    #[cfg(not(miri))]
    let raw = fixtures::GF16_COEFFICIENTS;
    // Short-circuits, one mixed value, and the extreme under Miri.
    #[cfg(miri)]
    let raw = [0u16, 1, 0x1234, 0xffff];
    raw.iter().map(|&c| Elem::<Gf16>::from_raw(c)).collect()
}

// ---------------------------------------------------------------------------
// Scalar oracles.
// ---------------------------------------------------------------------------

fn gf8_ref<F: Gf8Poly>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    scalar_mul_add::<F>(dst, coeff, src);
}
fn gf16_ref(dst: &mut [u8], coeff: Elem<Gf16>, src: &[u8]) {
    scalar_mul_add::<Gf16>(dst, coeff, src);
}

// ---------------------------------------------------------------------------
// Generic differential drivers.
// ---------------------------------------------------------------------------

fn check_mul_add<E: Copy + core::fmt::Debug>(
    name: &str,
    lengths: &[usize],
    coeffs: &[E],
    reference: impl Fn(&mut [u8], E, &[u8]),
    kernel: impl Fn(&mut [u8], E, &[u8]),
) {
    for &len in lengths {
        let src = noise(len, 0x51);
        for &coeff in coeffs {
            let mut got = noise(len, 0x62);
            let mut want = got.clone();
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

fn check_mul_into<E: Copy + core::fmt::Debug>(
    name: &str,
    lengths: &[usize],
    coeffs: &[E],
    reference: impl Fn(&mut [u8], E, &[u8]),
    kernel: impl Fn(&mut [u8], E, &[u8]),
) {
    for &len in lengths {
        let src = noise(len, 0x84);
        for &coeff in coeffs {
            // Noise in the destination: a fused kernel must overwrite, not
            // accumulate. The oracle accumulates from zero, which the AXPY
            // reference expresses exactly.
            let mut got = noise(len, 0x95);
            let mut want = vec![0u8; len];
            kernel(&mut got, coeff, &src);
            reference(&mut want, coeff, &src);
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
        scalar_mul_elementwise::<F>(&mut want, &a, &b);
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

/// Build one matrix case: identically seeded destination-with-surplus for
/// kernel and oracle, plus the term list.
fn matrix_case<E: Copy, R>(
    row_len: usize,
    nrows: usize,
    nterms: usize,
    coeff_at: &impl Fn(usize, usize) -> E,
    body: impl FnOnce(Vec<u8>, Vec<u8>, &[(&[E], &[u8])]) -> R,
) -> R {
    const SURPLUS: usize = 19;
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
    body(
        noise(nrows * row_len + SURPLUS, 0xd9),
        noise(nrows * row_len + SURPLUS, 0xd9),
        &terms,
    )
}

/// Fold every term into the oracle with the scalar reference AXPY.
fn fold_terms<E: Copy>(
    want: &mut [u8],
    row_len: usize,
    terms: &[(&[E], &[u8])],
    reference: &impl Fn(&mut [u8], E, &[u8]),
) {
    for &(coeffs, src) in terms {
        for (row, &coeff) in want.chunks_exact_mut(row_len).zip(coeffs) {
            reference(row, coeff, src);
        }
    }
}

/// Accumulate matrix driver with surplus preservation.
fn check_matrix_accumulate<E: Copy>(
    name: &str,
    row_lens: &[usize],
    coeff_at: impl Fn(usize, usize) -> E,
    reference: impl Fn(&mut [u8], E, &[u8]),
    kernel: impl Fn(&mut [u8], usize, usize, &[(&[E], &[u8])], &[u8]),
) {
    for &row_len in row_lens {
        for &nrows in ROW_COUNTS {
            for &nterms in NTERMS {
                matrix_case(
                    row_len,
                    nrows,
                    nterms,
                    &coeff_at,
                    |mut got, mut want, terms| {
                        fold_terms(&mut want, row_len, terms, &reference);
                        kernel(&mut got, row_len, nrows, terms, &want);
                        assert_eq!(
                            got, want,
                            "{name}: row_len {row_len}, nrows {nrows}, terms {nterms}"
                        );
                    },
                );
            }
        }
    }
}

/// Overwrite matrix driver: the destination is nonzero noise, the oracle
/// accumulates from zero over exactly the addressed rows, and the trailing
/// surplus must survive untouched.
fn check_matrix_overwrite<E: Copy>(
    name: &str,
    row_lens: &[usize],
    coeff_at: impl Fn(usize, usize) -> E,
    reference: impl Fn(&mut [u8], E, &[u8]),
    kernel: impl Fn(&mut [u8], usize, usize, &[(&[E], &[u8])], &[u8]),
) {
    for &row_len in row_lens {
        for &nrows in ROW_COUNTS {
            for &nterms in NTERMS {
                matrix_case(
                    row_len,
                    nrows,
                    nterms,
                    &coeff_at,
                    |mut got, mut want, terms| {
                        // The oracle accumulates from zero over the addressed
                        // rows and keeps the surplus noise.
                        want[..nrows * row_len].fill(0);
                        fold_terms(&mut want, row_len, terms, &reference);
                        kernel(&mut got, row_len, nrows, terms, &want);
                        assert_eq!(
                            got, want,
                            "{name}: row_len {row_len}, nrows {nrows}, terms {nterms}"
                        );
                    },
                );
            }
        }
    }
}

fn gf8_coeff_at2<F: Gf8Poly>(t: usize, j: usize) -> Elem<F> {
    Elem::<F>::from_raw(((t * 31 + j * 29) % 256) as u8)
}

/// The low byte of a polynomial, the reduction the shift/reduce elementwise
/// entries thread.
fn reduction_low<F: Gf8Poly>() -> u8 {
    F::POLY.to_le_bytes()[0]
}

/// Resolve element coefficients to the prepared form the blocked entries take.
fn prepared<F: Gf8Poly>(coeffs: &[Elem<F>]) -> Vec<Prepared> {
    coeffs.iter().map(|&c| prepare_gf8(c)).collect()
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

// ---------------------------------------------------------------------------
// GF(2^8) multiply kernels across tiers.
// ---------------------------------------------------------------------------

#[test]
fn proven_gf8_mul_kernels_match_scalar() {
    let coeffs = gf8_coeffs();
    let rs_coeffs = gf8_rs_coeffs();
    tier_gate::run_entry(x86::gf8::mul_add_gfni::<true>, |token, entry| {
        check_mul_add(
            "gf8<0x11b>::mul_add_gfni",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, prepare_gf8(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_gfni::<true>, |token, entry| {
        check_mul_assign(
            "gf8<0x11b>::mul_assign_gfni",
            LENGTHS8,
            &coeffs,
            scalar_mul_assign::<Aes8>,
            |dst, c| entry(token, dst, prepare_gf8(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_gfni::<true>, |token, entry| {
        check_mul_into(
            "gf8<0x11b>::mul_into_gfni",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, prepare_gf8(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_add_avx2, |token, entry| {
        check_mul_add(
            "gf8<0x11b>::mul_add_avx2",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_avx2, |token, entry| {
        check_mul_assign(
            "gf8<0x11b>::mul_assign_avx2",
            LENGTHS8,
            &coeffs,
            scalar_mul_assign::<Aes8>,
            |dst, c| entry(token, dst, scale_table(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_avx2, |token, entry| {
        check_mul_into(
            "gf8<0x11b>::mul_into_avx2",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_add_ssse3, |token, entry| {
        check_mul_add(
            "gf8<0x11b>::mul_add_ssse3",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_ssse3, |token, entry| {
        check_mul_assign(
            "gf8<0x11b>::mul_assign_ssse3",
            LENGTHS8,
            &coeffs,
            scalar_mul_assign::<Aes8>,
            |dst, c| entry(token, dst, scale_table(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_ssse3, |token, entry| {
        check_mul_into(
            "gf8<0x11b>::mul_into_ssse3",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });

    tier_gate::run_entry(x86::gf8::mul_elementwise_gfni::<true>, |token, entry| {
        check_elementwise::<Aes8>("gf8::mul_elementwise_gfni", LENGTHS8, |dst, a, b| {
            entry(
                token,
                isomorphism_to_aes_poly(Aes8::POLY),
                reduction_low::<Aes8>(),
                dst,
                a,
                b,
            )
        })
    });
    tier_gate::run_entry(x86::gf8::mul_elementwise_avx2, |token, entry| {
        check_elementwise::<Aes8>("gf8::mul_elementwise_avx2", LENGTHS8, |dst, a, b| {
            entry(token, reduction_low::<Aes8>(), dst, a, b)
        })
    });
    tier_gate::run_entry(x86::gf8::mul_elementwise_ssse3, |token, entry| {
        check_elementwise::<Aes8>("gf8::mul_elementwise_ssse3", LENGTHS8, |dst, a, b| {
            entry(token, reduction_low::<Aes8>(), dst, a, b)
        })
    });

    // The shuffle single-row kernels are polynomial-agnostic: the
    // coefficient's own bank serves the Reed–Solomon field too.
    tier_gate::run_entry(x86::gf8::mul_add_avx2, |token, entry| {
        check_mul_add(
            "gf8<0x11d>::mul_add_avx2",
            LENGTHS8,
            &rs_coeffs,
            gf8_ref::<Rs8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_avx2, |token, entry| {
        check_mul_assign(
            "gf8<0x11d>::mul_assign_avx2",
            LENGTHS8,
            &rs_coeffs,
            scalar_mul_assign::<Rs8>,
            |dst, c| entry(token, dst, scale_table(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_avx2, |token, entry| {
        check_mul_into(
            "gf8<0x11d>::mul_into_avx2",
            LENGTHS8,
            &rs_coeffs,
            gf8_ref::<Rs8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_add_ssse3, |token, entry| {
        check_mul_add(
            "gf8<0x11d>::mul_add_ssse3",
            LENGTHS8,
            &rs_coeffs,
            gf8_ref::<Rs8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_ssse3, |token, entry| {
        check_mul_assign(
            "gf8<0x11d>::mul_assign_ssse3",
            LENGTHS8,
            &rs_coeffs,
            scalar_mul_assign::<Rs8>,
            |dst, c| entry(token, dst, scale_table(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_ssse3, |token, entry| {
        check_mul_into(
            "gf8<0x11d>::mul_into_ssse3",
            LENGTHS8,
            &rs_coeffs,
            gf8_ref::<Rs8>,
            |dst, c, src| entry(token, dst, scale_table(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_elementwise_avx2, |token, entry| {
        check_elementwise::<Rs8>("gf8::mul_elementwise_avx2 rs", LENGTHS8, |dst, a, b| {
            entry(token, reduction_low::<Rs8>(), dst, a, b)
        })
    });
    tier_gate::run_entry(x86::gf8::mul_elementwise_ssse3, |token, entry| {
        check_elementwise::<Rs8>("gf8::mul_elementwise_ssse3 rs", LENGTHS8, |dst, a, b| {
            entry(token, reduction_low::<Rs8>(), dst, a, b)
        })
    });
}

#[test]
fn proven_gf8_rs_kernels_gfni_match_scalar() {
    let coeffs = gf8_rs_coeffs();
    tier_gate::run_entry(x86::gf8::mul_add_gfni::<false>, |token, entry| {
        check_mul_add(
            "gf8<0x11d>::mul_add_gfni",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Rs8>,
            |dst, c, src| entry(token, dst, prepare_gf8(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_gfni::<false>, |token, entry| {
        check_mul_assign(
            "gf8<0x11d>::mul_assign_gfni",
            LENGTHS8,
            &coeffs,
            scalar_mul_assign::<Rs8>,
            |dst, c| entry(token, dst, prepare_gf8(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_gfni::<false>, |token, entry| {
        check_mul_into(
            "gf8<0x11d>::mul_into_gfni",
            LENGTHS8,
            &coeffs,
            gf8_ref::<Rs8>,
            |dst, c, src| entry(token, dst, prepare_gf8(c), src),
        )
    });

    // The affine body on AES data: the selection every non-AES-native
    // representation takes, exercised on the native field.
    tier_gate::run_entry(x86::gf8::mul_add_gfni::<false>, |token, entry| {
        check_mul_add(
            "gf8<0x11b>::mul_add_gfni affine",
            LENGTHS8,
            &gf8_coeffs(),
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, prepare_gf8(c), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_assign_gfni::<false>, |token, entry| {
        check_mul_assign(
            "gf8<0x11b>::mul_assign_gfni affine",
            LENGTHS8,
            &gf8_coeffs(),
            scalar_mul_assign::<Aes8>,
            |dst, c| entry(token, dst, prepare_gf8(c)),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_into_gfni::<false>, |token, entry| {
        check_mul_into(
            "gf8<0x11b>::mul_into_gfni affine",
            LENGTHS8,
            &gf8_coeffs(),
            gf8_ref::<Aes8>,
            |dst, c, src| entry(token, dst, prepare_gf8(c), src),
        )
    });

    tier_gate::run_entry(x86::gf8::mul_elementwise_gfni::<false>, |token, entry| {
        check_elementwise::<Rs8>("gf8::mul_elementwise_gfni rs", LENGTHS8, |dst, a, b| {
            entry(
                token,
                isomorphism_to_aes_poly(Rs8::POLY),
                reduction_low::<Rs8>(),
                dst,
                a,
                b,
            )
        })
    });
}

// ---------------------------------------------------------------------------
// GF(2^8) scatter / gather / matrix / scattered.
// ---------------------------------------------------------------------------

#[test]
fn proven_gf8_scatter_gather_match_scalar() {
    tier_gate::run_entry(x86::gf8::mul_add_scatter_gfni::<true>, |token, entry| {
        check_scatter(
            "gf8::mul_add_scatter_gfni",
            ROW_LENS,
            gf8_ref::<Aes8>,
            |j| Elem::<Aes8>::from_raw((j as u8).wrapping_mul(29)),
            |rows, row_len, coeffs, src| entry(token, rows, row_len, &prepared(coeffs), src),
        )
    });
    tier_gate::run_entry(x86::gf8::mul_add_scatter_gfni::<false>, |token, entry| {
        check_scatter(
            "gf8::mul_add_scatter_gfni rs",
            ROW_LENS,
            gf8_ref::<Rs8>,
            |j| Elem::<Rs8>::from_raw((j as u8).wrapping_mul(29)),
            |rows, row_len, coeffs, src| entry(token, rows, row_len, &prepared(coeffs), src),
        )
    });

    #[cfg(not(miri))]
    let row_lens: &[usize] = &[32usize, 130, 300];
    // The long row only multiplies interpreted bytes under Miri.
    #[cfg(miri)]
    let row_lens: &[usize] = &[32usize, 130];
    for &row_len in row_lens {
        tier_gate::run_entry(x86::gf8::mul_add_gather_gfni::<true>, |token, entry| {
            check_gather(
                "gf8::mul_add_gather_gfni",
                row_len,
                gf8_ref::<Aes8>,
                |i| Elem::<Aes8>::from_raw((i as u8).wrapping_mul(37).wrapping_add(3)),
                |dst, coeffs, srcs| entry(token, dst, &prepared(coeffs), srcs),
            )
        });
        tier_gate::run_entry(x86::gf8::mul_add_gather_gfni::<false>, |token, entry| {
            check_gather(
                "gf8::mul_add_gather_gfni rs",
                row_len,
                gf8_ref::<Rs8>,
                |i| Elem::<Rs8>::from_raw((i as u8).wrapping_mul(53).wrapping_add(13)),
                |dst, coeffs, srcs| entry(token, dst, &prepared(coeffs), srcs),
            )
        });
    }
}

#[test]
fn proven_gf8_matrix_kernels_match_scalar() {
    if tier_gate::summon::<archmage::X64V3GfniCryptoToken>().is_none() {
        return;
    }
    macro_rules! checked {
        ($driver:ident, $field:ty, $name:expr, $path:path, slice) => {
            $driver(
                $name,
                ROW_LENS,
                gf8_coeff_at2::<$field>,
                gf8_ref::<$field>,
                |rows, row_len, nrows, terms, want| {
                    prepared_pairs!(terms, |pairs| {
                        tier_gate::run_entry($path, |token, entry| {
                            entry(token, rows, row_len, nrows, &pairs[..]);
                            assert_eq!(rows, want, "{}", $name);
                        });
                    });
                },
            );
        };
        ($driver:ident, $field:ty, $name:expr, $path:path, flat) => {
            $driver(
                $name,
                ROW_LENS,
                gf8_coeff_at2::<$field>,
                gf8_ref::<$field>,
                |rows, row_len, nrows, terms, want| {
                    flat_gf8::<$field>(terms, nrows, |matrix| {
                        tier_gate::run_entry($path, |token, entry| {
                            entry(token, rows, row_len, nrows, matrix);
                            assert_eq!(rows, want, "{}", $name);
                        });
                    });
                },
            );
        };
    }
    checked!(
        check_matrix_accumulate,
        Aes8,
        "gf8::mul_add_matrix_gfni",
        x86::gf8::mul_add_matrix_gfni_with::<true, _>,
        slice
    );
    checked!(
        check_matrix_accumulate,
        Rs8,
        "gf8::mul_add_matrix_gfni rs",
        x86::gf8::mul_add_matrix_gfni_with::<false, _>,
        slice
    );
    checked!(
        check_matrix_overwrite,
        Aes8,
        "gf8::mul_into_matrix_gfni",
        x86::gf8::mul_into_matrix_gfni_with::<true, _>,
        slice
    );
    checked!(
        check_matrix_overwrite,
        Rs8,
        "gf8::mul_into_matrix_gfni rs",
        x86::gf8::mul_into_matrix_gfni_with::<false, _>,
        slice
    );
    checked!(
        check_matrix_accumulate,
        Aes8,
        "gf8::mul_add_matrix_gfni_with",
        x86::gf8::mul_add_matrix_gfni_with::<true, _>,
        flat
    );
    checked!(
        check_matrix_overwrite,
        Aes8,
        "gf8::mul_into_matrix_gfni_with",
        x86::gf8::mul_into_matrix_gfni_with::<true, _>,
        flat
    );
    checked!(
        check_matrix_accumulate,
        Rs8,
        "gf8::mul_add_matrix_gfni_with rs",
        x86::gf8::mul_add_matrix_gfni_with::<false, _>,
        flat
    );
    checked!(
        check_matrix_overwrite,
        Rs8,
        "gf8::mul_into_matrix_gfni_with rs",
        x86::gf8::mul_into_matrix_gfni_with::<false, _>,
        flat
    );
    tier_gate::run_entry(x86::gf8::horner_lanes_gfni::<true>, |token, entry| {
        let points = noise(79, 0x960);
        let coeffs = noise(9, 0x961);
        let mut want = vec![0u8; 79];
        for (d, &x_raw) in want.iter_mut().zip(&points) {
            let x = Elem::<Aes8>::from_raw(x_raw);
            let mut acc = Elem::<Aes8>::ZERO;
            for &c_raw in coeffs.iter().rev() {
                acc = acc * x + Elem::<Aes8>::from_raw(c_raw);
            }
            *d = acc.to_raw();
        }
        let mut got = noise(79, 0x962);
        entry(
            token,
            isomorphism_to_aes_poly(Aes8::POLY),
            &mut got,
            &points,
            &coeffs,
        );
        assert_eq!(got, want, "gf8::horner_lanes_gfni<true>");
    });
    tier_gate::run_entry(x86::gf8::horner_lanes_gfni::<false>, |token, entry| {
        let points = noise(79, 0x963);
        let coeffs = noise(9, 0x964);
        let mut want = vec![0u8; 79];
        for (d, &x_raw) in want.iter_mut().zip(&points) {
            let x = Elem::<Rs8>::from_raw(x_raw);
            let mut acc = Elem::<Rs8>::ZERO;
            for &c_raw in coeffs.iter().rev() {
                acc = acc * x + Elem::<Rs8>::from_raw(c_raw);
            }
            *d = acc.to_raw();
        }
        let mut got = noise(79, 0x965);
        entry(
            token,
            isomorphism_to_aes_poly(Rs8::POLY),
            &mut got,
            &points,
            &coeffs,
        );
        assert_eq!(got, want, "gf8::horner_lanes_gfni<false>");
    });
}

/// Build a stable FlatMatrix of prepared coefficients over a term list and
/// hand it to `body`.
// Term geometry nests the unified element spelling; the slices stay slices.
#[allow(clippy::type_complexity)]
fn flat_gf8<F: Gf8Poly>(
    terms: &[(&[Elem<F>], &[u8])],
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
fn proven_gf8_matrix_scattered_matches_scalar() {
    // Disjoint rows at mixed byte offsets, including zero rows and a
    // tight fit; GF(2^8) rows only need byte alignment.
    let starts = [0usize, 40, 96, 200, 260, 320, 400];
    if tier_gate::summon::<archmage::X64V3GfniCryptoToken>().is_none() {
        return;
    }
    for &row_len in &[2usize, 32, 34] {
        for nrows in [0usize, 1, 3, starts.len()] {
            scattered_case_gf8::<Aes8, true>("mul_add_matrix_at_gfni", row_len, &starts[..nrows]);
            scattered_case_gf8::<Rs8, false>(
                "mul_add_matrix_at_gfni rs",
                row_len,
                &starts[..nrows],
            );
        }
    }
}

// Term geometry nests the unified element spelling; the slices stay slices.
#[allow(clippy::type_complexity)]
fn scattered_case_gf8<F: Gf8Poly, const NATIVE: bool>(
    name: &str,
    row_len: usize,
    starts: &[usize],
) {
    const TOTAL: usize = 512;
    let nterms = 3;
    let sources: Vec<Vec<u8>> = (0..nterms)
        .map(|t| noise(row_len, 0x600 + t as u64))
        .collect();
    let coeff_sets: Vec<Vec<Elem<F>>> = (0..nterms)
        .map(|t| {
            (0..starts.len())
                .map(|j| gf8_coeff_at2::<F>(t, j))
                .collect()
        })
        .collect();
    let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
        .iter()
        .zip(&sources)
        .map(|(c, s)| (c.as_slice(), s.as_slice()))
        .collect();
    let mut got = noise(TOTAL, 0xe1);
    let mut want = got.clone();
    for &(coeffs, src) in &terms {
        for (&start, &coeff) in starts.iter().zip(coeffs) {
            gf8_ref::<F>(&mut want[start..start + row_len], coeff, src);
        }
    }
    prepared_pairs!(terms, |pairs| {
        tier_gate::run_entry(
            x86::gf8::mul_add_matrix_at_gfni_with::<NATIVE, _, _>,
            |token, entry| {
                entry(token, &mut got, row_len, starts, &pairs[..]);
                assert_eq!(got, want, "{name}: row_len {row_len}");
            },
        );
    });
}

// ---------------------------------------------------------------------------
// Degenerate boundaries: empty terms/sources and zero rows.
// ---------------------------------------------------------------------------
#[test]
fn proven_overwrite_wrappers_zero_addressed_rows_on_empty_terms() {
    let (row_len, nrows, surplus) = (96usize, 6, 17);
    let Some(token) = tier_gate::summon::<archmage::X64V3GfniCryptoToken>() else {
        return;
    };

    // Empty term list: the overwrite sum is zero over the addressed rows;
    // the surplus stays untouched.
    let empty: [(&[Prepared], &[u8]); 0] = [];
    let mut got = noise(nrows * row_len + surplus, 0xf1);
    let mut want = got.clone();
    {
        let entry = x86::gf8::mul_into_matrix_gfni_with::<true, _>;
        entry(token, &mut got, row_len, nrows, &empty[..]);
        want[..nrows * row_len].fill(0);
        assert_eq!(got, want, "mul_into_matrix_gfni: empty terms");
    }

    // The FlatMatrix twins must agree with their slice twins.
    let srcs: Vec<&[u8]> = Vec::new();
    let flat: Vec<Prepared> = Vec::new();
    let matrix = FlatMatrix {
        coefficients: &flat,
        nrows,
        sources: &srcs,
    };
    let mut got = noise(nrows * row_len + surplus, 0xf3);
    let mut want = got.clone();
    {
        let entry = x86::gf8::mul_into_matrix_gfni_with::<true, _>;
        entry(token, &mut got, row_len, nrows, &matrix);
        want[..nrows * row_len].fill(0);
        assert_eq!(got, want, "mul_into_matrix_gfni_with: empty terms");
    }

    let mut got = noise(nrows * row_len + surplus, 0xf4);
    let mut want = got.clone();
    {
        let entry = x86::gf8::mul_into_matrix_gfni_with::<false, _>;
        entry(token, &mut got, row_len, nrows, &matrix);
        want[..nrows * row_len].fill(0);
        assert_eq!(got, want, "mul_into_matrix_gfni_with rs: empty terms");
    }

    // Accumulation with no terms is a no-op: nothing changes.
    let mut got = noise(nrows * row_len + surplus, 0xf5);
    let want = got.clone();
    {
        let entry = x86::gf8::mul_add_matrix_gfni_with::<true, _>;
        entry(token, &mut got, row_len, nrows, &empty[..]);
        assert_eq!(got, want, "mul_add_matrix_gfni: empty terms is a no-op");
    }

    // Zero rows: nothing is addressed, nothing changes (every term supplies
    // zero coefficients, matching the zero row count).
    let mut got = noise(row_len + surplus, 0xf6);
    let want = got.clone();
    let src = noise(row_len, 0xf7);
    let no_coeffs: [Prepared; 0] = [];
    let terms: Vec<(&[Prepared], &[u8])> = vec![(no_coeffs.as_slice(), src.as_slice())];
    {
        let entry = x86::gf8::mul_add_matrix_gfni_with::<true, _>;
        entry(token, &mut got, row_len, 0, &terms[..]);
        assert_eq!(got, want, "zero rows address nothing");
    }
    {
        let entry = x86::gf8::mul_into_matrix_gfni_with::<true, _>;
        entry(token, &mut got, row_len, 0, &terms[..]);
        assert_eq!(got, want, "zero rows address nothing");
    }

    // Zero-length rows with a zero-length source are a documented no-op;
    // an empty gather with no sources must also leave the destination be.
    let mut got = noise(surplus, 0xf8);
    let want = got.clone();
    let coeffs = [prepare_gf8(Elem::<Aes8>::from_raw(7))];
    let no_coeffs: [Prepared; 0] = [];
    let no_srcs: [&[u8]; 0] = [];
    {
        let entry = x86::gf8::mul_add_scatter_gfni::<true>;
        entry(token, &mut got, 0, &coeffs, &[]);
        assert_eq!(got, want, "zero-length rows are a no-op");
    }
    {
        let entry = x86::gf8::mul_add_gather_gfni::<true>;
        entry(token, &mut got, &no_coeffs, &no_srcs);
        assert_eq!(got, want, "zero-length rows are a no-op");
    }
}

#[test]
fn proven_gf16_degenerate_boundaries() {
    let (row_len, nrows, surplus) = (96usize, 5, 18);
    let Some(token) = tier_gate::summon::<archmage::X64V3GfniCryptoToken>() else {
        return;
    };

    // Accumulate with no terms: no-op.
    let mut got = noise(nrows * row_len + surplus, 0x171);
    let want = got.clone();
    let no_terms: [(&[TowerCoeff], &[u8]); 0] = [];
    {
        let entry = x86::gf16::mul_add_matrix_gfni;
        entry(token, &mut got, row_len, nrows, &no_terms);
        assert_eq!(
            got, want,
            "gf16::mul_add_matrix_gfni: empty terms is a no-op"
        );
    }

    // Zero rows and empty gather sources.
    let mut got = noise(row_len + surplus, 0x172);
    let want = got.clone();
    let coeffs = [Elem::<Gf16>::from_raw(0xbeef)];
    let no_coeffs: [Elem<Gf16>; 0] = [];
    {
        let entry = x86::gf16::mul_add_gather_gfni;
        entry(token, &mut got, &no_coeffs[..], &[]);
        assert_eq!(got, want, "gf16: degenerate geometry is a no-op");
    }
    {
        let entry = x86::gf16::mul_add_scatter_gfni;
        entry(token, &mut got, 0, &coeffs[..], &[]);
        assert_eq!(got, want, "gf16: degenerate geometry is a no-op");
    }
}

// ---------------------------------------------------------------------------
// Geometry rejection — real panics from the entry validation.
// ---------------------------------------------------------------------------

/// Asserts that `body` panics, skipping when the request-bounded gate
/// cannot hand over the capability token the kernel demands.
///
/// Geometry checks earn no execution receipts: the gate only materializes
/// the token, skipping a tier the `SIMD_BACKEND` request ceiling excludes.
/// Under `FGF_REQUIRE_TIER` a floor-allowed entry whose hardware is missing
/// fails closed instead of skipping.
///
/// `#[should_panic]` cannot express the skip: a token-less early return is
/// reported as "did not panic as expected" on every host without the feature.
fn rejects_geometry<T: tier_gate::TokenTier>(what: &str, body: impl FnOnce(T)) {
    let Some(token) = tier_gate::summon::<T>() else {
        eprintln!("skipping {what}: host cannot summon the required token");
        return;
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(token)));
    assert!(outcome.is_err(), "{what}: expected a geometry panic");
}

#[test]
fn proven_gf8_mul_add_rejects_length_mismatch() {
    rejects_geometry("gf8 mul_add", |token| {
        let mut dst = vec![0u8; 16];
        let src = vec![0u8; 17];
        x86::gf8::mul_add_gfni::<true>(
            token,
            &mut dst,
            prepare_gf8(Elem::<Aes8>::from_raw(3)),
            &src,
        );
    });
}

#[test]
fn proven_gf16_rejects_partial_element() {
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
}

#[test]
fn proven_matrix_rejects_term_coefficient_mismatch() {
    rejects_geometry("gf8 matrix", |token| {
        let mut rows = vec![0u8; 64];
        let src = vec![0u8; 32];
        let short = [prepare_gf8(Elem::<Aes8>::from_raw(1))];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(short.as_slice(), src.as_slice())];
        x86::gf8::mul_add_matrix_gfni_with::<true, _>(token, &mut rows, 32, 2, &terms[..]);
    });
}

#[test]
fn proven_matrix_scattered_rejects_overlapping_rows() {
    rejects_geometry("gf8 matrix_at overlap", |token| {
        let mut dst = vec![0u8; 128];
        let src = vec![0u8; 64];
        let coeffs = [prepare_gf8(Elem::<Aes8>::from_raw(1)); 2];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(coeffs.as_slice(), src.as_slice())];
        let starts = [0usize, 32];
        x86::gf8::mul_add_matrix_at_gfni_with::<true, _, _>(
            token,
            &mut dst,
            64,
            &starts[..],
            &terms[..],
        );
    });
}

#[test]
fn proven_matrix_scattered_rejects_out_of_bounds_row() {
    rejects_geometry("gf8 matrix_at bounds", |token| {
        let mut dst = vec![0u8; 64];
        let src = vec![0u8; 64];
        let coeffs = [prepare_gf8(Elem::<Aes8>::from_raw(1))];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(coeffs.as_slice(), src.as_slice())];
        let starts = [16usize];
        x86::gf8::mul_add_matrix_at_gfni_with::<true, _, _>(
            token,
            &mut dst,
            64,
            &starts[..],
            &terms[..],
        );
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

impl<C: Copy> Matrix<C> for ShrinkingSource<'_, C> {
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
    rejects_geometry("gf8 matrix_with shrinking source", |token| {
        let coeffs = [prepare_gf8(Elem::<Aes8>::from_raw(3))];
        let src = vec![1u8; 256];
        let terms = ShrinkingSource {
            coefficients: &coeffs,
            full: &src,
            calls: std::cell::Cell::new(0),
        };
        let mut rows = vec![0u8; 256];
        x86::gf8::mul_add_matrix_gfni_with::<true, _>(token, &mut rows, 256, 1, &terms);
    });
    #[cfg(feature = "simd512")]
    for row_len in [256, 512, 576] {
        rejects_geometry(
            "gf8 avx512 matrix_with shrinking source",
            |token: X64V4xToken| {
                let coeffs = [prepare_gf8(Elem::<Rs8>::from_raw(3))];
                let src = vec![1u8; row_len];
                let terms = ShrinkingSource {
                    coefficients: &coeffs,
                    full: &src,
                    calls: std::cell::Cell::new(0),
                };
                let mut rows = vec![0u8; row_len];
                x86::gf8::mul_add_matrix_avx512_with(token, &mut rows, row_len, 1, &terms);
            },
        );
    }
}

#[test]
fn proven_gather_rejects_count_mismatch() {
    rejects_geometry("gf8 gather", |token| {
        let mut dst = vec![0u8; 32];
        let src = vec![0u8; 32];
        let coeffs = [
            prepare_gf8(Elem::<Aes8>::from_raw(1)),
            prepare_gf8(Elem::<Aes8>::from_raw(2)),
        ];
        let srcs: Vec<&[u8]> = vec![src.as_slice()];
        x86::gf8::mul_add_gather_gfni::<true>(token, &mut dst, &coeffs, &srcs);
    });
}

#[cfg(feature = "simd512")]
#[test]
fn proven_gf8_rs512_rejects_bad_geometry() {
    rejects_geometry("gf8<0x11d>512 mul_add", |token: X64V4xToken| {
        let mut dst = vec![0u8; 16];
        let src = vec![0u8; 17];
        let coeff = prepare_gf8(Elem::<Rs8>::from_raw(3));
        x86::gf8::mul_add_avx512(token, &mut dst, coeff, &src);
    });
    rejects_geometry("gf8<0x11d>512 scatter", |token: X64V4xToken| {
        let mut rows = vec![0u8; 16];
        let src = vec![0u8; 16];
        let coeffs = [
            prepare_gf8(Elem::<Rs8>::from_raw(1)),
            prepare_gf8(Elem::<Rs8>::from_raw(2)),
        ];
        x86::gf8::mul_add_scatter_avx512(token, &mut rows, 16, &coeffs, &src);
    });
    rejects_geometry("gf8<0x11d>512 matrix_at overlap", |token: X64V4xToken| {
        let mut dst = vec![0u8; 128];
        let src = vec![0u8; 64];
        let coeffs = [
            prepare_gf8(Elem::<Rs8>::from_raw(1)),
            prepare_gf8(Elem::<Rs8>::from_raw(2)),
        ];
        let terms: Vec<(&[Prepared], &[u8])> = vec![(coeffs.as_slice(), src.as_slice())];
        let starts = [0usize, 32];
        x86::gf8::mul_add_matrix_at_avx512_with(token, &mut dst, 64, &starts[..], &terms[..]);
    });
}

#[test]
fn proven_xor_gather_rejects_out_of_bounds_offset() {
    rejects_geometry("xor_gather avx2", |v3: X64V3Token| {
        let region = vec![0u8; 64];
        let mut dst = vec![0u8; 32];
        x86::bytes::xor_gather_avx2(v3, &region, &mut dst, &[40]);
    });
}

#[test]
fn proven_prime_rejects_partial_lane() {
    rejects_geometry("m31 add_assign avx2", |v3: X64V3Token| {
        let mut dst = vec![0u8; 7];
        let src = vec![0u8; 7];
        x86::mersenne31::add_assign_avx2(v3, &mut dst, &src);
    });
}

// ---------------------------------------------------------------------------
// GF(2^16) / GF(2^32) / GF(2^64) tower kernels.
// ---------------------------------------------------------------------------

#[test]
fn proven_gf16_kernels_match_scalar() {
    let coeffs = gf16_coeffs();

    tier_gate::run_entry(x86::gf16::mul_add_gfni, |token, entry| {
        check_mul_add(
            "gf16::mul_add_gfni",
            LENGTHS16,
            &coeffs,
            gf16_ref,
            |dst, c, src| entry(token, dst, TowerCoeff::new(c), src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_assign_gfni, |token, entry| {
        check_mul_assign(
            "gf16::mul_assign_gfni",
            LENGTHS16,
            &coeffs,
            scalar_mul_assign::<Gf16>,
            |dst, c| entry(token, dst, TowerCoeff::new(c)),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_into_gfni, |token, entry| {
        check_mul_into(
            "gf16::mul_into_gfni",
            LENGTHS16,
            &coeffs,
            gf16_ref,
            |dst, c, src| entry(token, dst, TowerCoeff::new(c), src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_add_avx2, |token, entry| {
        check_mul_add(
            "gf16::mul_add_avx2",
            LENGTHS16,
            &coeffs,
            gf16_ref,
            |dst, c, src| entry(token, dst, &TowerTables::new(c), src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_assign_avx2, |token, entry| {
        check_mul_assign(
            "gf16::mul_assign_avx2",
            LENGTHS16,
            &coeffs,
            scalar_mul_assign::<Gf16>,
            |dst, c| entry(token, dst, &TowerTables::new(c)),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_into_avx2, |token, entry| {
        check_mul_into(
            "gf16::mul_into_avx2",
            LENGTHS16,
            &coeffs,
            gf16_ref,
            |dst, c, src| entry(token, dst, &TowerTables::new(c), src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_add_ssse3, |token, entry| {
        check_mul_add(
            "gf16::mul_add_ssse3",
            LENGTHS16,
            &coeffs,
            gf16_ref,
            |dst, c, src| entry(token, dst, &TowerTables::new(c), src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_assign_ssse3, |token, entry| {
        check_mul_assign(
            "gf16::mul_assign_ssse3",
            LENGTHS16,
            &coeffs,
            scalar_mul_assign::<Gf16>,
            |dst, c| entry(token, dst, &TowerTables::new(c)),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_into_ssse3, |token, entry| {
        check_mul_into(
            "gf16::mul_into_ssse3",
            LENGTHS16,
            &coeffs,
            gf16_ref,
            |dst, c, src| entry(token, dst, &TowerTables::new(c), src),
        )
    });

    let delta_byte: u8 = 0x20;
    let reduction = reduction_low::<Aes8>();
    let delta_table = scale_table(Elem::<Aes8>::from_raw(0x20));
    tier_gate::run_entry(x86::gf16::mul_elementwise_gfni, |token, entry| {
        check_elementwise::<Gf16>("gf16::mul_elementwise_gfni", LENGTHS16, |dst, a, b| {
            entry(token, dst, a, b, delta_byte, reduction)
        })
    });
    tier_gate::run_entry(x86::gf16::mul_elementwise_avx2, |token, entry| {
        check_elementwise::<Gf16>("gf16::mul_elementwise_avx2", LENGTHS16, |dst, a, b| {
            entry(token, dst, a, b, delta_table, reduction)
        })
    });
    tier_gate::run_entry(x86::gf16::mul_elementwise_ssse3, |token, entry| {
        check_elementwise::<Gf16>("gf16::mul_elementwise_ssse3", LENGTHS16, |dst, a, b| {
            entry(token, dst, a, b, delta_table, reduction)
        })
    });

    // Scatter/gather/matrix across all three tiers.
    tier_gate::run_entry(x86::gf16::mul_add_scatter_gfni, |token, entry| {
        check_scatter(
            "gf16::mul_add_scatter_gfni",
            EVEN_ROW_LENS,
            gf16_ref,
            |j| Elem::<Gf16>::from_raw((j as u16).wrapping_mul(7411)),
            |rows, row_len, coeffs, src| entry(token, rows, row_len, coeffs, src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_add_scatter_avx2, |token, entry| {
        check_scatter(
            "gf16::mul_add_scatter_avx2",
            EVEN_ROW_LENS,
            gf16_ref,
            |j| Elem::<Gf16>::from_raw((j as u16).wrapping_mul(7411)),
            |rows, row_len, coeffs, src| entry(token, rows, row_len, coeffs, src),
        )
    });
    tier_gate::run_entry(x86::gf16::mul_add_scatter_ssse3, |token, entry| {
        check_scatter(
            "gf16::mul_add_scatter_ssse3",
            EVEN_ROW_LENS,
            gf16_ref,
            |j| Elem::<Gf16>::from_raw((j as u16).wrapping_mul(7411)),
            |rows, row_len, coeffs, src| entry(token, rows, row_len, coeffs, src),
        )
    });
    for &row_len in &[32usize, 130] {
        tier_gate::run_entry(x86::gf16::mul_add_gather_gfni, |token, entry| {
            check_gather(
                "gf16::mul_add_gather_gfni",
                row_len,
                gf16_ref,
                |i| Elem::<Gf16>::from_raw((i as u16).wrapping_mul(613)),
                |dst, coeffs, srcs| entry(token, dst, coeffs, srcs),
            )
        });
        tier_gate::run_entry(x86::gf16::mul_add_gather_ssse3, |token, entry| {
            check_gather(
                "gf16::mul_add_gather_ssse3",
                row_len,
                gf16_ref,
                |i| Elem::<Gf16>::from_raw((i as u16).wrapping_mul(613)),
                |dst, coeffs, srcs| entry(token, dst, coeffs, srcs),
            )
        });
    }
    tier_gate::run_entry(x86::gf16::mul_add_matrix_gfni, |token, entry| {
        check_matrix_accumulate(
            "gf16::mul_add_matrix_gfni",
            EVEN_ROW_LENS,
            gf16_coeff_at2,
            gf16_ref,
            |rows, row_len, nrows, terms, _want| {
                let sets: Vec<Vec<TowerCoeff>> = terms
                    .iter()
                    .map(|(cs, _)| cs.iter().copied().map(TowerCoeff::new).collect())
                    .collect();
                let prepared: Vec<(&[TowerCoeff], &[u8])> = sets
                    .iter()
                    .zip(terms.iter().map(|&(_, src)| src))
                    .map(|(c, s)| (c.as_slice(), s))
                    .collect();
                entry(token, rows, row_len, nrows, &prepared);
            },
        )
    });
    tier_gate::run_entry(x86::gf16::mul_add_matrix_ssse3, |token, entry| {
        check_matrix_accumulate(
            "gf16::mul_add_matrix_ssse3",
            EVEN_ROW_LENS,
            gf16_coeff_at2,
            gf16_ref,
            |rows, row_len, nrows, terms, _want| {
                let sets: Vec<Vec<TowerTables>> = terms
                    .iter()
                    .map(|(cs, _)| cs.iter().copied().map(TowerTables::new).collect())
                    .collect();
                let prepared: Vec<(&[TowerTables], &[u8])> = sets
                    .iter()
                    .zip(terms.iter().map(|&(_, src)| src))
                    .map(|(c, s)| (c.as_slice(), s))
                    .collect();
                entry(token, rows, row_len, nrows, &prepared);
            },
        )
    });
    tier_gate::run_entry(x86::gf16::horner_lanes_gfni, |token, entry| {
        let points = noise(94, 0x9d0);
        let coeffs = noise(14, 0x9d1);
        let mut want = vec![0u8; 94];
        for (dst, pt) in want.chunks_exact_mut(2).zip(points.chunks_exact(2)) {
            let x = Elem::<Gf16>::from_raw(u16::from_le_bytes([pt[0], pt[1]]));
            let mut acc = Elem::<Gf16>::ZERO;
            for c_bytes in coeffs.chunks_exact(2).rev() {
                let c = Elem::<Gf16>::from_raw(u16::from_le_bytes([c_bytes[0], c_bytes[1]]));
                acc = acc * x + c;
            }
            dst.copy_from_slice(&acc.to_raw().to_le_bytes());
        }
        let mut got = noise(94, 0x9d2);
        entry(token, &mut got, &points, &coeffs, 0x20);
        assert_eq!(got, want, "gf16::horner_lanes_gfni");
    });
}

#[derive(Clone, Copy)]
enum VectorToken {
    Avx2(X64V3Token),
    #[cfg(feature = "simd512")]
    Avx512(archmage::X64V4Token),
}

/// Enumerates the residue tiers the host and request allow, summoning each
/// token through the request-bounded gate. Panic checks receive the token
/// directly and earn no receipts; arithmetic differentials use the token
/// only to select the entry, which `vector_entry!` then re-derives through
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
/// token and emits the entry's receipt after a successful body, so each
/// tier's entry is reported on its own.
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

/// Four-byte generic residue lanes past dispatch: the direct AVX2 and AVX-512 entries
/// against the independent `u128` oracle, with raw lanes in and canonical
/// lanes out. Byte offsets 0 and 4 into a larger buffer exercise alignment.
#[test]
fn proven_residue_u32_elementwise_matches_oracle() {
    const PRIMES: [u64; 6] = [
        65_537,
        1_000_000_007,
        2_013_265_921,
        2_147_483_647,
        2_147_483_659,
        4_294_967_291,
    ];
    for_vector_kernels(|token| {
        let mut lens: Vec<usize> = (0..=33).collect();
        lens.push(517);
        for &p in &PRIMES {
            let params = x86::residue::U32Params::new(p as u32);
            for &lanes in &lens {
                for &offset in &[0usize, 4] {
                    let pad = offset + lanes * 4 + 4;
                    let mut backing_a = noise(pad, 0x1a2b + p + lanes as u64);
                    let mut backing_b = noise(pad, 0x3c4d + p + lanes as u64);
                    for (i, lane) in backing_a[offset..offset + lanes * 4]
                        .chunks_exact_mut(4)
                        .enumerate()
                    {
                        let edge = match i % 10 {
                            0 => 0u64,
                            1 => 1,
                            2 => p - 1,
                            3 => p,
                            4 => p + 1,
                            5 => 0x7FFF_FFFF,
                            6 => 0x8000_0000,
                            7 => 0xFFFF_FFFF,
                            _ => u64::from(u32::from_le_bytes(lane.try_into().unwrap())),
                        };
                        lane.copy_from_slice(&(edge as u32).to_le_bytes());
                    }
                    for (i, lane) in backing_b[offset..offset + lanes * 4]
                        .chunks_exact_mut(4)
                        .enumerate()
                    {
                        let edge = match (i + 4) % 10 {
                            0 => 0u64,
                            1 => 1,
                            2 => p - 1,
                            3 => p,
                            4 => p + 1,
                            5 => 0x7FFF_FFFF,
                            6 => 0x8000_0000,
                            7 => 0xFFFF_FFFF,
                            _ => u64::from(u32::from_le_bytes(lane.try_into().unwrap())),
                        };
                        lane.copy_from_slice(&(edge as u32).to_le_bytes());
                    }
                    let (a, b) = (
                        backing_a[offset..offset + lanes * 4].to_vec(),
                        backing_b[offset..offset + lanes * 4].to_vec(),
                    );
                    let mut want = vec![0u8; lanes * 4];
                    for ((w, x), y) in want
                        .chunks_exact_mut(4)
                        .zip(a.chunks_exact(4))
                        .zip(b.chunks_exact(4))
                    {
                        let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
                        let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % p;
                        w.copy_from_slice(
                            &((x as u128 * y as u128 % p as u128) as u32).to_le_bytes(),
                        );
                    }
                    // Offset windows of the retained backings, with guards.
                    let mut backing_d = noise(pad, 0x5e6f + p + lanes as u64);
                    let before_d = backing_d.clone();
                    {
                        let (dst, a_win, b_win) = (
                            &mut backing_d[offset..offset + lanes * 4],
                            &backing_a[offset..offset + lanes * 4],
                            &backing_b[offset..offset + lanes * 4],
                        );
                        vector_entry!(
                            token,
                            x86::residue::avx2::single::u32::mul_elementwise_avx2,
                            x86::residue::avx512::single::u32::mul_elementwise_avx512,
                            dst,
                            a_win,
                            b_win,
                            params => {
                                assert_eq!(dst, &want, "residue mul p {p} lanes {lanes} off {offset}");
                            }
                        );
                    }
                    assert_eq!(&backing_d[..offset], &before_d[..offset], "head guard");
                    assert_eq!(
                        &backing_d[offset + lanes * 4..],
                        &before_d[offset + lanes * 4..],
                        "tail guard"
                    );
                    let mut backing_assign = backing_a.clone();
                    let before_assign = backing_assign.clone();
                    {
                        let (dst, src) = (
                            &mut backing_assign[offset..offset + lanes * 4],
                            &backing_b[offset..offset + lanes * 4],
                        );
                        vector_entry!(
                            token,
                            x86::residue::avx2::single::u32::mul_elementwise_assign_avx2,
                            x86::residue::avx512::single::u32::mul_elementwise_assign_avx512,
                            dst,
                            src,
                            params => {
                                assert_eq!(dst, &want, "residue mul_assign p {p} lanes {lanes} off {offset}");
                            }
                        );
                    }
                    assert_eq!(
                        &backing_assign[..offset],
                        &before_assign[..offset],
                        "head guard"
                    );
                    assert_eq!(
                        &backing_assign[offset + lanes * 4..],
                        &before_assign[offset + lanes * 4..],
                        "tail guard"
                    );
                }
            }
        }
    });
}

/// Four-byte generic residue lanes past dispatch: the direct AVX2 and AVX-512
/// add/sub entries against the independent `u128` oracle, with raw lanes in
/// and canonical lanes out. Byte offsets 0 and 4 into a larger buffer
/// exercise alignment.
#[test]
fn proven_residue_u32_add_sub_matches_oracle() {
    const PRIMES: [u64; 8] = [
        65_537,
        1_000_000_007,
        2_013_265_939,
        2_147_483_647,
        2_147_483_659,
        0xFFF0_0001, // the NTT prime motivating this kernel
        4_294_967_279,
        4_294_967_291,
    ];
    for_vector_kernels(|token| {
        let mut lens: Vec<usize> = (0..=33).collect();
        lens.push(517);
        for &p in &PRIMES {
            for &lanes in &lens {
                for &offset in &[0usize, 4] {
                    let pad = offset + lanes * 4 + 4;
                    let mut backing_a = noise(pad, 0x1a2b + p + lanes as u64);
                    let mut backing_b = noise(pad, 0x2b3c + p + lanes as u64);
                    for (i, lane) in backing_a[offset..offset + lanes * 4]
                        .chunks_exact_mut(4)
                        .enumerate()
                    {
                        let edge = match i % 10 {
                            0 => 0u64,
                            1 => 1,
                            2 => p - 1,
                            3 => p,
                            4 => p + 1,
                            5 => 0x7FFF_FFFF,
                            6 => 0x8000_0000,
                            7 => 0xFFFF_FFFF,
                            _ => u64::from(u32::from_le_bytes(lane.try_into().unwrap())),
                        };
                        lane.copy_from_slice(&(edge as u32).to_le_bytes());
                    }
                    for (i, lane) in backing_b[offset..offset + lanes * 4]
                        .chunks_exact_mut(4)
                        .enumerate()
                    {
                        let edge = match (i + 4) % 10 {
                            0 => 0u64,
                            1 => 1,
                            2 => p - 1,
                            3 => p,
                            4 => p + 1,
                            5 => 0x7FFF_FFFF,
                            6 => 0x8000_0000,
                            7 => 0xFFFF_FFFF,
                            _ => u64::from(u32::from_le_bytes(lane.try_into().unwrap())),
                        };
                        lane.copy_from_slice(&(edge as u32).to_le_bytes());
                    }
                    let (a, b) = (
                        backing_a[offset..offset + lanes * 4].to_vec(),
                        backing_b[offset..offset + lanes * 4].to_vec(),
                    );
                    let mut want_add = vec![0u8; lanes * 4];
                    let mut want_sub = vec![0u8; lanes * 4];
                    for ((w_add, w_sub), (x, y)) in want_add
                        .chunks_exact_mut(4)
                        .zip(want_sub.chunks_exact_mut(4))
                        .zip(a.chunks_exact(4).zip(b.chunks_exact(4)))
                    {
                        let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
                        let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % p;
                        let sum = (x + y) % p;
                        let diff = (x + p - y) % p;
                        w_add.copy_from_slice(&(sum as u32).to_le_bytes());
                        w_sub.copy_from_slice(&(diff as u32).to_le_bytes());
                    }
                    // Offset windows of the retained backings, with guards.
                    // The destination holds the same edge-lane mix as `a`,
                    // so the destination aliases canonicalize too.
                    let mut backing_add = backing_a.clone();
                    let before_add = backing_add.clone();
                    {
                        let (dst, s) = (
                            &mut backing_add[offset..offset + lanes * 4],
                            &backing_b[offset..offset + lanes * 4],
                        );
                        vector_entry!(
                            token,
                            x86::residue::avx2::single::u32::add_assign_avx2,
                            x86::residue::avx512::single::u32::add_assign_avx512,
                            dst,
                            s,
                            p as u32 => {
                                assert_eq!(dst, &want_add, "residue add p {p} lanes {lanes} off {offset}");
                            }
                        );
                    }
                    assert_eq!(&backing_add[..offset], &before_add[..offset], "head guard");
                    assert_eq!(
                        &backing_add[offset + lanes * 4..],
                        &before_add[offset + lanes * 4..],
                        "tail guard"
                    );
                    let mut backing_sub = backing_a.clone();
                    let before_sub = backing_sub.clone();
                    {
                        let (dst, s) = (
                            &mut backing_sub[offset..offset + lanes * 4],
                            &backing_b[offset..offset + lanes * 4],
                        );
                        vector_entry!(
                            token,
                            x86::residue::avx2::single::u32::sub_assign_avx2,
                            x86::residue::avx512::single::u32::sub_assign_avx512,
                            dst,
                            s,
                            p as u32 => {
                                assert_eq!(dst, &want_sub, "residue sub p {p} lanes {lanes} off {offset}");
                            }
                        );
                    }
                    assert_eq!(&backing_sub[..offset], &before_sub[..offset], "head guard");
                    assert_eq!(
                        &backing_sub[offset + lanes * 4..],
                        &before_sub[offset + lanes * 4..],
                        "tail guard"
                    );
                }
            }
        }
    });
}

/// Prepared Shoup fixed-coefficient kernels past dispatch: every four-byte
/// row class against the independent `u128` oracle
/// `((x mod P) * c) mod P`, with raw lanes in and canonical lanes out.
#[test]
fn proven_residue_u32_shoup_coeff_matches_oracle() {
    const PRIMES: [u64; 6] = [
        65_537,
        1_000_000_007,
        2_013_265_921,
        2_147_483_647,
        2_147_483_659,
        4_294_967_291,
    ];
    for_vector_kernels(|token| {
        let mut lens: Vec<usize> = (0..=33).collect();
        lens.push(517);
        for &p in &PRIMES {
            let p32 = p as u32;
            let mut coeffs = vec![2u64, p / 2, p - 1];
            let mut state = p.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..4 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                coeffs.push((state >> 11) % p);
            }
            for &c in &coeffs {
                let c32 = c as u32;
                let q = ((c as u128 * (1u128 << 32) / p as u128) as u64) as u32;
                for &lanes in &lens {
                    for &offset in &[0usize, 4] {
                        let pad = offset + lanes * 4 + 4;
                        let raw = noise(pad, 0x81 + p + c + lanes as u64);
                        let mut backing_s = raw.clone();
                        for (i, lane) in backing_s[offset..offset + lanes * 4]
                            .chunks_exact_mut(4)
                            .enumerate()
                        {
                            let edge = match i % 10 {
                                0 => 0u64,
                                1 => 1,
                                2 => p - 1,
                                3 => p,
                                4 => p + 1,
                                5 => 0x7FFF_FFFF,
                                6 => 0x8000_0000,
                                7 => 0xFFFF_FFFF,
                                9 => c,
                                _ => u64::from(u32::from_le_bytes(lane.try_into().unwrap())),
                            };
                            lane.copy_from_slice(&(edge as u32).to_le_bytes());
                        }
                        let src = backing_s[offset..offset + lanes * 4].to_vec();
                        let mut want = vec![0u8; lanes * 4];
                        for (w, x) in want.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                            let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
                            w.copy_from_slice(
                                &((x as u128 * c as u128 % p as u128) as u32).to_le_bytes(),
                            );
                        }
                        // Overwrite into a retained destination window.
                        let mut backing_d = noise(pad, 0x83 + p + c + lanes as u64);
                        let before_d = backing_d.clone();
                        {
                            let (dst, s) = (
                                &mut backing_d[offset..offset + lanes * 4],
                                &backing_s[offset..offset + lanes * 4],
                            );
                            vector_entry!(
                                token,
                                x86::residue::avx2::single::u32::mul_into_avx2,
                                x86::residue::avx512::single::u32::mul_into_avx512,
                                dst,
                                s,
                                c32,
                                q,
                                p32 => {
                                    assert_eq!(dst, &want, "shoup into p {p} c {c} lanes {lanes} off {offset}");
                                }
                            );
                        }
                        assert_eq!(&backing_d[..offset], &before_d[..offset], "head guard");
                        assert_eq!(
                            &backing_d[offset + lanes * 4..],
                            &before_d[offset + lanes * 4..],
                            "tail guard"
                        );
                        // Accumulate into a retained destination window at
                        // the same offset as the source window.
                        let mut backing_a = noise(pad, 0x82 + p + c + lanes as u64);
                        let mut want_add = backing_a[offset..offset + lanes * 4].to_vec();
                        for (d, x) in want_add.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                            let a = u64::from(u32::from_le_bytes(d.try_into().unwrap())) % p;
                            let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
                            d.copy_from_slice(
                                &(((a as u128 + x as u128 * c as u128 % p as u128) % p as u128)
                                    as u32)
                                    .to_le_bytes(),
                            );
                        }
                        let before_a = backing_a.clone();
                        {
                            let (dst, s) = (
                                &mut backing_a[offset..offset + lanes * 4],
                                &backing_s[offset..offset + lanes * 4],
                            );
                            vector_entry!(
                                token,
                                x86::residue::avx2::single::u32::mul_add_avx2,
                                x86::residue::avx512::single::u32::mul_add_avx512,
                                dst,
                                s,
                                c32,
                                q,
                                p32 => {
                                    assert_eq!(dst, &want_add, "shoup add p {p} c {c} lanes {lanes} off {offset}");
                                }
                            );
                        }
                        assert_eq!(&backing_a[..offset], &before_a[..offset], "head guard");
                        assert_eq!(
                            &backing_a[offset + lanes * 4..],
                            &before_a[offset + lanes * 4..],
                            "tail guard"
                        );
                        // In-place window of the retained source backing.
                        let before_s = backing_s.clone();
                        {
                            let dst = &mut backing_s[offset..offset + lanes * 4];
                            vector_entry!(
                                token,
                                x86::residue::avx2::single::u32::mul_assign_avx2,
                                x86::residue::avx512::single::u32::mul_assign_avx512,
                                dst,
                                c32,
                                q,
                                p32 => {
                                    assert_eq!(dst, &want, "shoup assign p {p} c {c} lanes {lanes} off {offset}");
                                }
                            );
                        }
                        assert_eq!(&backing_s[..offset], &before_s[..offset], "head guard");
                        assert_eq!(
                            &backing_s[offset + lanes * 4..],
                            &before_s[offset + lanes * 4..],
                            "tail guard"
                        );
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
        let mut lens: Vec<usize> = (0..=33).collect();
        lens.push(257);
        for &p in &PRIMES {
            let mut coeffs = vec![2u64 % p, p / 2, p - 1];
            let mut state = p.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..4 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                coeffs.push((state as u128 % p as u128) as u64);
            }
            for &c in &coeffs {
                let c_mont = (c as u128 * (1u128 << 64) % p as u128) as u64;
                for &lanes in &lens {
                    for &offset in &[0usize, 8] {
                        let pad = offset + lanes * 8 + 8;
                        let raw = noise(
                            pad,
                            0x91u64
                                .wrapping_add(p)
                                .wrapping_add(c)
                                .wrapping_add(lanes as u64),
                        );
                        let mut backing_s = raw.clone();
                        for (i, lane) in backing_s[offset..offset + lanes * 8]
                            .chunks_exact_mut(8)
                            .enumerate()
                        {
                            let edge: u128 = match i % 8 {
                                0 => 0,
                                1 => 1,
                                2 => (p - 1) as u128,
                                3 => p as u128,
                                4 => p as u128 + 1,
                                5 => 0xFFFF_FFFF_FFFF_FFFF,
                                7 => c as u128,
                                _ => u64::from_le_bytes(lane.try_into().unwrap()) as u128,
                            };
                            lane.copy_from_slice(&((edge % (1u128 << 64)) as u64).to_le_bytes());
                        }
                        let src = backing_s[offset..offset + lanes * 8].to_vec();
                        let mut want = vec![0u8; lanes * 8];
                        for (w, x) in want.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
                            let x = (u64::from_le_bytes(x.try_into().unwrap()) as u128) % p as u128;
                            w.copy_from_slice(&((x * c as u128 % p as u128) as u64).to_le_bytes());
                        }
                        // Overwrite into a retained destination window.
                        let mut backing_d = noise(
                            pad,
                            0x93u64
                                .wrapping_add(p)
                                .wrapping_add(c)
                                .wrapping_add(lanes as u64),
                        );
                        let before_d = backing_d.clone();
                        {
                            let (dst, s) = (
                                &mut backing_d[offset..offset + lanes * 8],
                                &backing_s[offset..offset + lanes * 8],
                            );
                            vector_entry!(
                                token,
                                x86::residue::avx2::single::u64::mul_into_avx2,
                                x86::residue::avx512::single::u64::mul_into_avx512,
                                dst,
                                s,
                                c_mont,
                                p => {
                                    assert_eq!(dst, &want, "wide into p {p} c {c} lanes {lanes} off {offset}");
                                }
                            );
                        }
                        assert_eq!(&backing_d[..offset], &before_d[..offset], "head guard");
                        assert_eq!(
                            &backing_d[offset + lanes * 8..],
                            &before_d[offset + lanes * 8..],
                            "tail guard"
                        );
                        // Accumulate into a retained destination window.
                        let mut backing_a_pad = noise(
                            pad,
                            0x94u64
                                .wrapping_add(p)
                                .wrapping_add(c)
                                .wrapping_add(lanes as u64),
                        );
                        let mut want_add = backing_a_pad[offset..offset + lanes * 8].to_vec();
                        for (d, x) in want_add.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
                            let a = (u64::from_le_bytes(d.try_into().unwrap()) as u128) % p as u128;
                            let x = (u64::from_le_bytes(x.try_into().unwrap()) as u128) % p as u128;
                            d.copy_from_slice(
                                &(((a + x * c as u128 % p as u128) % p as u128) as u64)
                                    .to_le_bytes(),
                            );
                        }
                        let before_a = backing_a_pad.clone();
                        {
                            let (dst, s) = (
                                &mut backing_a_pad[offset..offset + lanes * 8],
                                &backing_s[offset..offset + lanes * 8],
                            );
                            vector_entry!(
                                token,
                                x86::residue::avx2::single::u64::mul_add_avx2,
                                x86::residue::avx512::single::u64::mul_add_avx512,
                                dst,
                                s,
                                c_mont,
                                p => {
                                    assert_eq!(&dst[..], &want_add[..], "wide add p {p} c {c} lanes {lanes} off {offset}");
                                }
                            );
                        }
                        assert_eq!(&backing_a_pad[..offset], &before_a[..offset], "head guard");
                        assert_eq!(
                            &backing_a_pad[offset + lanes * 8..],
                            &before_a[offset + lanes * 8..],
                            "tail guard"
                        );
                        // In-place window of the retained source backing.
                        let before_s = backing_s.clone();
                        {
                            let dst = &mut backing_s[offset..offset + lanes * 8];
                            vector_entry!(
                                token,
                                x86::residue::avx2::single::u64::mul_assign_avx2,
                                x86::residue::avx512::single::u64::mul_assign_avx512,
                                dst,
                                c_mont,
                                p => {
                                    assert_eq!(dst, &want, "wide assign p {p} c {c} lanes {lanes} off {offset}");
                                }
                            );
                        }
                        assert_eq!(&backing_s[..offset], &before_s[..offset], "head guard");
                        assert_eq!(
                            &backing_s[offset + lanes * 8..],
                            &before_s[offset + lanes * 8..],
                            "tail guard"
                        );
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
                // Full raw-byte coverage in one 256-byte body plus tails at
                // every length class: the body lanes cycle all 256 values, so
                // vector lanes and scalar tails both meet raw bytes at and
                // above `P`.
                let full: Vec<u8> = (0..=255u16).map(|x| x as u8).collect();
                let mut want_full = vec![0u8; 256];
                for (w, &x) in want_full.iter_mut().zip(full.iter()) {
                    *w = ((x as u128 * c as u128 % p as u128) as u64) as u8;
                }
                let mut got = vec![0u8; 256];
                vector_entry!(
                    token,
                    x86::residue::avx2::single::u8::mul_into_avx2,
                    x86::residue::avx512::single::u8::mul_into_avx512,
                    &mut got,
                    &full,
                    c8,
                    p8 => { assert_eq!(got, want_full, "lookup into p {p} c {c}"); }
                );
                let mut acc = full.clone();
                let mut want_add = full.clone();
                for (d, &x) in want_add.iter_mut().zip(full.iter()) {
                    *d = (((*d as u128 % p as u128) + x as u128 * c as u128 % p as u128)
                        % p as u128) as u8;
                }
                vector_entry!(
                    token,
                    x86::residue::avx2::single::u8::mul_add_avx2,
                    x86::residue::avx512::single::u8::mul_add_avx512,
                    &mut acc,
                    &full,
                    c8,
                    p8 => { assert_eq!(acc, want_add, "lookup add p {p} c {c}"); }
                );
                let mut got_assign = full.clone();
                vector_entry!(
                    token,
                    x86::residue::avx2::single::u8::mul_assign_avx2,
                    x86::residue::avx512::single::u8::mul_assign_avx512,
                    &mut got_assign,
                    c8,
                    p8 => { assert_eq!(got_assign, want_full, "lookup assign p {p} c {c}"); }
                );
                for &len in &LENS {
                    // Retained backings with head/tail guards; the kernel sees
                    // the offset window, and source/destination offsets vary
                    // independently with the prime and coefficient.
                    let doff = (p as usize) % 3;
                    let soff = (c as usize) % 3;
                    let dpad = doff + len + 2;
                    let spad = soff + len + 2;
                    let src: Vec<u8> = (0..len)
                        .map(|i| ((i * 37 + c as usize) % 256) as u8)
                        .collect();
                    let mut want = vec![0u8; len];
                    for (w, &x) in want.iter_mut().zip(src.iter()) {
                        *w = ((x as u128 * c as u128 % p as u128) as u64) as u8;
                    }
                    let mut backing_s = noise(spad, 0xa1 + p + c);
                    backing_s[soff..soff + len].copy_from_slice(&src);
                    let before_s = backing_s.clone();
                    let mut backing_d = noise(dpad, 0xa2 + p + c);
                    let before_d = backing_d.clone();
                    {
                        let (dst, s) = (
                            &mut backing_d[doff..doff + len],
                            &backing_s[soff..soff + len],
                        );
                        vector_entry!(token, x86::residue::avx2::single::u8::mul_into_avx2, x86::residue::avx512::single::u8::mul_into_avx512, dst, s, c8, p8 => {
                            assert_eq!(dst, &want, "lookup into tail p {p} c {c} len {len}");
                        });
                    }
                    assert_eq!(&backing_d[..doff], &before_d[..doff], "head guard");
                    assert_eq!(
                        &backing_d[doff + len..],
                        &before_d[doff + len..],
                        "tail guard"
                    );
                    assert_eq!(&backing_s[..], &before_s[..], "source untouched");
                    // Accumulate into a retained window over raw destination
                    // bytes (the destination doubles as the addend oracle).
                    let mut backing_a = noise(dpad, 0xa3 + p + c);
                    let mut want_add = backing_a[doff..doff + len].to_vec();
                    for (d, &x) in want_add.iter_mut().zip(src.iter()) {
                        *d = (((*d as u128 % p as u128) + x as u128 * c as u128 % p as u128)
                            % p as u128) as u8;
                    }
                    let before_a = backing_a.clone();
                    {
                        let (dst, s) = (
                            &mut backing_a[doff..doff + len],
                            &backing_s[soff..soff + len],
                        );
                        vector_entry!(token, x86::residue::avx2::single::u8::mul_add_avx2, x86::residue::avx512::single::u8::mul_add_avx512, dst, s, c8, p8 => {
                            if c8 != 0 {
                                assert_eq!(dst, &want_add, "lookup add tail p {p} c {c} len {len}");
                            } else {
                                // Scalar tail skips on c == 0 while vector chunks canonicalize.
                                for ((&g, &w), &orig) in dst.iter().zip(&want_add).zip(&before_a[doff..doff + len]) {
                                    assert!(g == w || g == orig, "lookup add c=0 tail p {p} len {len}: {g} != {w} or {orig}");
                                }
                            }
                        });
                    }
                    assert_eq!(&backing_a[..doff], &before_a[..doff], "head guard");
                    assert_eq!(
                        &backing_a[doff + len..],
                        &before_a[doff + len..],
                        "tail guard"
                    );
                    // In-place window of a retained backing.
                    let mut backing_m = noise(dpad, 0xa4 + p + c);
                    backing_m[doff..doff + len].copy_from_slice(&src);
                    let before_m = backing_m.clone();
                    {
                        let dst = &mut backing_m[doff..doff + len];
                        vector_entry!(token, x86::residue::avx2::single::u8::mul_assign_avx2, x86::residue::avx512::single::u8::mul_assign_avx512, dst, c8, p8 => {
                            assert_eq!(dst, &want, "lookup assign tail p {p} c {c} len {len}");
                        });
                    }
                    assert_eq!(&backing_m[..doff], &before_m[..doff], "head guard");
                    assert_eq!(
                        &backing_m[doff + len..],
                        &before_m[doff + len..],
                        "tail guard"
                    );
                }
            }
        }
    });
}

/// Delayed-reduction prepared matrix kernels past dispatch: the direct
/// AVX2 and AVX-512 entries against the independent block-final `u128` oracle
/// `sum_i (x_i mod P) * c_i mod P`, then overwrite or modular add of the
/// raw destination. Sources carry raw lanes (noise plus all-ones words);
/// every stored lane is canonical. Rows sit at byte offsets 0 and 4 in a
/// larger buffer, whose guards must survive untouched.
#[test]
fn proven_residue_delayed_matrix_matches_oracle() {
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
                    let mut lane_counts: Vec<usize> = (0..=17).collect();
                    lane_counts.push(LONG_LANES);
                    lane_counts
                };
                for &lanes in &lane_counts {
                    let row_len = lanes * 4;
                    for nrows in 1..=6usize {
                        for &offset in &[0usize, 4] {
                            // Coefficients cycle {0, 1, P-1} so every row
                            // and column covers all three.
                            let raw: Vec<u64> =
                                (0..nterms * nrows).map(|i| [0, 1, p - 1][i % 3]).collect();
                            let flat: Vec<u64> = raw
                                .iter()
                                .map(|&c| {
                                    let q = (c as u128 * (1u128 << 32) / p as u128) as u64;
                                    c | (q << 32)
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
                                        for (i, lane) in src.chunks_exact_mut(4).enumerate().take(8)
                                        {
                                            let edge = match (i + t) % 10 {
                                                0 => 0u64,
                                                1 => 1,
                                                2 => p - 1,
                                                3 => p,
                                                4 => p + 1,
                                                5 => 0x7FFF_FFFF,
                                                6 => 0x8000_0000,
                                                7 => 0xFFFF_FFFF,
                                                _ => u64::from(u32::from_le_bytes(
                                                    lane.try_into().unwrap(),
                                                )),
                                            };
                                            lane.copy_from_slice(&(edge as u32).to_le_bytes());
                                        }
                                        src
                                    })
                                    .collect();
                                let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                                let terms = FlatMatrix {
                                    coefficients: &flat,
                                    nrows,
                                    sources: &refs,
                                };
                                // Block-final oracle, one `u128` sum per lane.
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
                                            acc += x as u128 * raw[t * nrows + j] as u128;
                                        }
                                        w.copy_from_slice(
                                            &((acc % p as u128) as u32).to_le_bytes(),
                                        );
                                    }
                                }
                                // Overwrite past dispatch, with guards.
                                let pad = offset + nrows * row_len + offset;
                                let mut backing = noise(pad, 0xd2 + p + nterms as u64);
                                let before = backing.clone();
                                {
                                    let rows = &mut backing[offset..offset + nrows * row_len];
                                    // Nonzero destination catches
                                    // accumulation-into-destination bugs.
                                    for b in rows.iter_mut() {
                                        *b = b.wrapping_mul(3).wrapping_add(0x5a);
                                    }
                                    vector_entry!(
                                        token,
                                        x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
                                        x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
                                        rows,
                                        row_len,
                                        nrows,
                                        &terms,
                                        p32 => {
                                            assert_eq!(rows, &want,
                                                "delayed into p {p} terms {nterms} rows {nrows} lanes {lanes} ones {ones} off {offset}");
                                        }
                                    );
                                }
                                assert_eq!(
                                    &backing[..offset],
                                    &before[..offset],
                                    "delayed into head guard p {p}"
                                );
                                assert_eq!(
                                    &backing[offset + nrows * row_len..],
                                    &before[offset + nrows * row_len..],
                                    "delayed into tail guard p {p}"
                                );
                                // Accumulation past dispatch, with guards. An
                                // empty sum is a no-op: the destination,
                                // canonical or not, survives byte-identical.
                                let mut backing = noise(pad, 0xd3 + p + nterms as u64);
                                let mut want_add =
                                    backing[offset..offset + nrows * row_len].to_vec();
                                if nterms > 0 {
                                    for j in 0..nrows {
                                        for (l, w) in want_add[j * row_len..(j + 1) * row_len]
                                            .chunks_exact_mut(4)
                                            .enumerate()
                                        {
                                            let d = u64::from(u32::from_le_bytes(
                                                backing[offset + j * row_len + l * 4
                                                    ..offset + j * row_len + l * 4 + 4]
                                                    .try_into()
                                                    .unwrap(),
                                            )) % p;
                                            let r = u64::from(u32::from_le_bytes(
                                                want[j * row_len + l * 4..j * row_len + l * 4 + 4]
                                                    .try_into()
                                                    .unwrap(),
                                            ));
                                            w.copy_from_slice(
                                                &(((d as u128 + r as u128) % p as u128) as u32)
                                                    .to_le_bytes(),
                                            );
                                        }
                                    }
                                }
                                let before = backing.clone();
                                {
                                    let rows = &mut backing[offset..offset + nrows * row_len];
                                    vector_entry!(
                                        token,
                                        x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
                                        x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
                                        rows,
                                        row_len,
                                        nrows,
                                        &terms,
                                        p32 => {
                                            assert_eq!(rows, &want_add,
                                                "delayed add p {p} terms {nterms} rows {nrows} lanes {lanes} ones {ones} off {offset}");
                                        }
                                    );
                                }
                                assert_eq!(
                                    &backing[..offset],
                                    &before[..offset],
                                    "delayed add head guard p {p}"
                                );
                                assert_eq!(
                                    &backing[offset + nrows * row_len..],
                                    &before[offset + nrows * row_len..],
                                    "delayed add tail guard p {p}"
                                );
                            }
                        }
                    }
                }
            }
        }
    });
}

/// The delayed entries reject an even modulus before the first lane.
#[test]
fn proven_residue_delayed_matrix_rejects_even_modulus() {
    for_vector_kernels(|token| {
        let coeff = 1u64 | (1u64 << 32);
        let src = vec![0u8; 32];
        let terms = FlatMatrix {
            coefficients: &[coeff],
            nrows: 1,
            sources: &[src.as_slice()],
        };
        let rows_of = |entry: &str, into: bool| {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rows = vec![0u8; 32];
                if into {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
                        &mut rows,
                        32,
                        1,
                        &terms,
                        2
                    );
                } else {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
                        &mut rows,
                        32,
                        1,
                        &terms,
                        2
                    );
                }
            }));
            outcome.expect_err(&format!("{entry} must reject an even modulus"));
        };
        rows_of("residue::avx2::matrix::mul_into_matrix_avx2_with", true);
        rows_of("residue::avx2::matrix::mul_add_matrix_avx2_with", false);
    });
}
/// The delayed entries reject a non-positive modulus before the first lane.
#[test]
fn proven_residue_delayed_matrix_rejects_non_positive_modulus() {
    for_vector_kernels(|token| {
        let coeff = 0u64;
        let src = vec![0u8; 32];
        let terms = FlatMatrix {
            coefficients: &[coeff],
            nrows: 1,
            sources: &[src.as_slice()],
        };
        for (entry, into, modulus) in [
            (
                "residue::avx2::matrix::mul_into_matrix_avx2_with",
                true,
                0u32,
            ),
            (
                "residue::avx2::matrix::mul_add_matrix_avx2_with",
                false,
                0u32,
            ),
            (
                "residue::avx2::matrix::mul_into_matrix_avx2_with",
                true,
                1u32,
            ),
            (
                "residue::avx2::matrix::mul_add_matrix_avx2_with",
                false,
                1u32,
            ),
        ] {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rows = vec![0u8; 32];
                if into {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
                        &mut rows,
                        32,
                        1,
                        &terms,
                        modulus,
                    );
                } else {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
                        &mut rows,
                        32,
                        1,
                        &terms,
                        modulus,
                    );
                }
            }));
            outcome.expect_err(&format!("{entry} must reject modulus {modulus}"));
        }
    });
}

/// The delayed entries reject a modulus whose derived depth sits below two
/// (any odd `p` above `2^31`) before the first lane.
#[test]
fn proven_residue_delayed_matrix_rejects_shallow_depth() {
    for_vector_kernels(|token| {
        let p = 4_294_967_291u32;
        let coeff = 1u64 | (1u64 << 32);
        let src = vec![0u8; 32];
        let terms = FlatMatrix {
            coefficients: &[coeff],
            nrows: 1,
            sources: &[src.as_slice()],
        };
        for (entry, into) in [
            ("residue::avx2::matrix::mul_into_matrix_avx2_with", true),
            ("residue::avx2::matrix::mul_add_matrix_avx2_with", false),
        ] {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rows = vec![0u8; 32];
                if into {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
                        &mut rows,
                        32,
                        1,
                        &terms,
                        p
                    );
                } else {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
                        &mut rows,
                        32,
                        1,
                        &terms,
                        p
                    );
                }
            }));
            outcome.expect_err(&format!("{entry} must reject a depth-below-two modulus"));
        }
    });
}

/// The delayed entries reject a noncanonical coefficient before the first
/// lane.
#[test]
fn proven_residue_delayed_matrix_rejects_noncanonical_coefficient() {
    for_vector_kernels(|token| {
        let p = 1_000_000_007u32;
        let bad = u64::from(p) | (1u64 << 32);
        let src = vec![0u8; 32];
        let terms = FlatMatrix {
            coefficients: &[bad],
            nrows: 1,
            sources: &[src.as_slice()],
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut rows = vec![0u8; 32];
            vector_call!(
                token,
                x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
                x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
                &mut rows,
                32,
                1,
                &terms,
                p
            );
        }));
        outcome.expect_err("delayed overwrite must reject a noncanonical coefficient");

        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut rows = vec![0u8; 32];
            vector_call!(
                token,
                x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
                x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
                &mut rows,
                32,
                1,
                &terms,
                p
            );
        }));
        outcome.expect_err("delayed accumulate must reject a noncanonical coefficient");
    });
}

/// The delayed entries reject a row geometry whose byte count overflows
/// before touching any lane.
#[test]
fn proven_residue_delayed_matrix_rejects_overflowing_geometry() {
    for_vector_kernels(|token| {
        let p = 1_000_000_007u32;
        let coeff = 1u64 | (1u64 << 32);
        let src = vec![0u8; 32];
        let terms = FlatMatrix {
            coefficients: &[coeff],
            nrows: 1,
            sources: &[src.as_slice()],
        };
        for into in [true, false] {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rows = vec![0u8; 32];
                if into {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
                        &mut rows,
                        32,
                        usize::MAX,
                        &terms,
                        p,
                    );
                } else {
                    vector_call!(
                        token,
                        x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
                        x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
                        &mut rows,
                        32,
                        usize::MAX,
                        &terms,
                        p,
                    );
                }
            }));
            outcome.expect_err("an overflowing row geometry must be rejected");
        }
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

/// 33 bytes is one whole 32-byte lane plus a 1-byte tail: the shape that
/// falls back to the per-source fold.
#[test]
fn direct_avx2_tail_row_rejects_invalid_later_offset_before_mutation() {
    let Some(token) = tier_gate::summon::<X64V3Token>() else {
        eprintln!("skipping: no AVX2 on this host");
        return;
    };
    let region = noise(128, 0x61);
    let dst = noise(33, 0x62);
    rejects_without_mutating(&dst, |got| {
        x86::bytes::xor_gather_avx2(token, &region, got, &[0, 96]);
    });
}

/// 288 bytes is nine whole lanes: wider than eight vectors, the other shape
/// that falls back to the per-source fold.
#[test]
fn direct_avx2_wide_row_rejects_invalid_later_offset_before_mutation() {
    let Some(token) = tier_gate::summon::<X64V3Token>() else {
        eprintln!("skipping: no AVX2 on this host");
        return;
    };
    let region = noise(512, 0x63);
    let dst = noise(288, 0x64);
    rejects_without_mutating(&dst, |got| {
        x86::bytes::xor_gather_avx2(token, &region, got, &[0, 32, 480]);
    });
}

/// On an AVX-512+GFNI host the process and field backends must actually
/// report `V4x`; a green run alone never proves the tier executed. A
/// `SIMD_BACKEND` request below `v4x` lowers the tier on purpose, and hosts
/// without the token cannot select it; both report a skip and return.
#[cfg(feature = "simd512")]
#[test]
fn v4x_host_selects_v4x_backends() {
    use fgf::binary::Rs8;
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
        backend_for::<Rs8>(),
        Backend::V4x,
        "Rs8 does not report V4x on a V4x host"
    );
    // Both prime fields carry 64-byte kernels on V4x.
    assert_eq!(
        (backend_for::<Mersenne31>(), backend_for::<Goldilocks>()),
        (Backend::V4x, Backend::V4x),
        "prime fields do not report V4x on a V4x host"
    );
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
            for &row_len in &ROW_LENS {
                for &half in &HALVES {
                    for &blocks in &BLOCKS {
                        // Twiddles: both short-circuits, both extremes, and a
                        // deterministic spread of canonical values, exactly
                        // `half` of them. The extreme and spread values
                        // enter only once `half >= 3`; shorter tables carry
                        // only the short-circuits.
                        let mut twiddle_values: Vec<u64> = vec![0, 1, p - 1, p / 2 + 1];
                        let mut state = (p ^ (row_len as u64) ^ (half as u64) ^ blocks as u64) | 1;
                        while twiddle_values.len() < half {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1);
                            twiddle_values.push((state >> 11) % p);
                        }
                        twiddle_values.truncate(half);
                        let prepared: Vec<u64> = twiddle_values
                            .iter()
                            .map(|&c| {
                                let q = ((c as u128 * (1u128 << 32) / p as u128) as u64) as u32;
                                c | ((q as u64) << 32)
                            })
                            .collect();
                        for &offset in &[0usize, 4] {
                            let stage_bytes = blocks * 2 * half * row_len;
                            let pad = offset + stage_bytes + 4;
                            // The stage input: deterministic noise with eight of
                            // every ten lanes forced to an edge value, raw
                            // aliases at and above the modulus included.
                            let mut rows = noise(pad, 0x2b1 + p + row_len as u64)
                                [offset..offset + stage_bytes]
                                .to_vec();
                            for (i, lane) in rows.chunks_exact_mut(4).enumerate() {
                                let raw = match i % 10 {
                                    0 => 0u64,
                                    1 => 1,
                                    2 => p - 1,
                                    3 => p,
                                    4 => p + 1,
                                    5 => 0x7FFF_FFFF,
                                    6 => 0x8000_0000,
                                    7 => 0xFFFF_FFFF,
                                    _ => continue,
                                };
                                lane.copy_from_slice(&(raw as u32).to_le_bytes());
                            }
                            // The independent oracle: reduce both raw words,
                            // take the twiddle product, then add and
                            // subtract canonically.
                            let mut want = vec![0u8; stage_bytes];
                            let block_bytes = 2 * half * row_len;
                            for block in 0..blocks {
                                let base = block * block_bytes;
                                let (lows, highs) =
                                    rows[base..base + block_bytes].split_at(half * row_len);
                                let (want_lows, want_highs) =
                                    want[base..base + block_bytes].split_at_mut(half * row_len);
                                for (j, (((low, high), want_low), want_high)) in lows
                                    .chunks_exact(row_len)
                                    .zip(highs.chunks_exact(row_len))
                                    .zip(want_lows.chunks_exact_mut(row_len))
                                    .zip(want_highs.chunks_exact_mut(row_len))
                                    .enumerate()
                                {
                                    let c = twiddle_values[j];
                                    for (((l, lh), hl), hr) in want_low
                                        .chunks_exact_mut(4)
                                        .zip(low.chunks_exact(4))
                                        .zip(want_high.chunks_exact_mut(4))
                                        .zip(high.chunks_exact(4))
                                    {
                                        let u =
                                            u64::from(u32::from_le_bytes(lh.try_into().unwrap()))
                                                % p;
                                        let v =
                                            u64::from(u32::from_le_bytes(hr.try_into().unwrap()))
                                                % p;
                                        let w =
                                            (u128::from(v) * u128::from(c) % u128::from(p)) as u64;
                                        let sum = u + w;
                                        l.copy_from_slice(
                                            &(if sum >= p { sum - p } else { sum } as u32)
                                                .to_le_bytes(),
                                        );
                                        let diff = if u >= w { u - w } else { u + p - w };
                                        hl.copy_from_slice(&(diff as u32).to_le_bytes());
                                    }
                                }
                            }
                            let mut backing = noise(pad, 0x2b3 + p + row_len as u64);
                            let before = backing.clone();
                            backing[offset..offset + stage_bytes].copy_from_slice(&rows);
                            {
                                let rows = &mut backing[offset..offset + stage_bytes];
                                for block in 0..blocks {
                                    let base = block * block_bytes;
                                    let (low, high) =
                                        rows[base..base + block_bytes].split_at_mut(half * row_len);
                                    let want_block = &want[base..base + block_bytes];
                                    vector_call!(
                                        token,
                                        butterfly::residue_u32_rows_avx2,
                                        butterfly::residue_u32_rows_avx512,
                                        low,
                                        high,
                                        row_len,
                                        half,
                                        Radix2Dir::Dit,
                                        |j| prepared[j],
                                        p as u32,
                                    );
                                    assert_eq!(
                                        low,
                                        &want_block[..half * row_len],
                                        "residue butterfly lo p {p} row_len {row_len} half {half} blocks {blocks} off {offset}"
                                    );
                                    assert_eq!(
                                        high,
                                        &want_block[half * row_len..],
                                        "residue butterfly hi p {p} row_len {row_len} half {half} blocks {blocks} off {offset}"
                                    );
                                }
                                assert_eq!(
                                    rows, &want,
                                    "residue butterfly p {p} row_len {row_len} half {half} blocks {blocks} off {offset}"
                                );
                            }
                            assert_eq!(&backing[..offset], &before[..offset], "head guard");
                            assert_eq!(
                                &backing[offset + stage_bytes..],
                                &before[offset + stage_bytes..],
                                "tail guard"
                            );
                        }
                    }
                }
            }
        }
    });
}

/// The direct butterfly-stage entries reject bad geometry before the first
/// lane: a zero or partial-lane row width, mismatched low/high halves, and a
/// buffer that is not a whole number of rows.
#[test]
fn proven_residue_butterfly_stage_rejects_bad_geometry() {
    let cases: [(&str, usize, usize, usize, usize, &str); 4] = [
        (
            "residue butterfly zero row_len",
            32,
            32,
            0,
            1,
            "must be a positive multiple of 4",
        ),
        (
            "residue butterfly partial lane",
            32,
            32,
            6,
            1,
            "must be a positive multiple of 4",
        ),
        (
            "residue butterfly lo/hi mismatch",
            32,
            64,
            32,
            1,
            "while hi has",
        ),
        (
            "residue butterfly partial block",
            32,
            32,
            32,
            2,
            "does not match",
        ),
    ];
    for (entry, lo_len, hi_len, row_len, n_rows, fragment) in cases {
        for_vector_kernels(|token| {
            let mut lo = vec![0u8; lo_len];
            let mut hi = vec![0u8; hi_len];
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                vector_call!(
                    token,
                    butterfly::residue_u32_rows_avx2,
                    butterfly::residue_u32_rows_avx512,
                    &mut lo,
                    &mut hi,
                    row_len,
                    n_rows,
                    Radix2Dir::Dit,
                    |_| 0u64,
                    65_537u32
                );
            }));
            let message = outcome
                .expect_err(&format!("{entry} must reject bad geometry"))
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(message.contains(fragment), "{entry}: {message}");
        });
    }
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
        for &row_len in &ROW_LENS {
            for &half in &HALVES {
                for &blocks in &BLOCKS {
                    // Twiddles: both short-circuits, both extremes, and a
                    // deterministic spread of canonical values, exactly
                    // `half` of them. The extreme and spread values enter
                    // only once `half >= 3`; shorter tables carry only the
                    // short-circuits.
                    let mut twiddle_values: Vec<u64> = vec![0, 1, P - 1, P / 2 + 1];
                    let mut state = (P ^ (row_len as u64) ^ (half as u64) ^ blocks as u64) | 1;
                    while twiddle_values.len() < half {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        twiddle_values.push((state >> 11) % P);
                    }
                    twiddle_values.truncate(half);
                    for &offset in &[0usize, 8] {
                        let stage_bytes = blocks * 2 * half * row_len;
                        let pad = offset + stage_bytes + 8;
                        // The stage input: deterministic noise with eight of
                        // every ten lanes forced to an edge value, raw
                        // aliases at and above the modulus included.
                        let mut rows = noise(pad, 0x2c1 + P + row_len as u64)
                            [offset..offset + stage_bytes]
                            .to_vec();
                        for (i, lane) in rows.chunks_exact_mut(8).enumerate() {
                            let raw = match i % 10 {
                                0 => 0u64,
                                1 => 1,
                                2 => P - 1,
                                3 => P,
                                4 => P + 1,
                                5 => u64::from(u32::MAX),
                                6 => u64::MAX,
                                _ => continue,
                            };
                            lane.copy_from_slice(&raw.to_le_bytes());
                        }
                        // The independent oracle: reduce both raw words, take
                        // the twiddle product, then add and subtract
                        // canonically.
                        let mut want = vec![0u8; stage_bytes];
                        let block_bytes = 2 * half * row_len;
                        let wide = u128::from(P);
                        for block in 0..blocks {
                            let base = block * block_bytes;
                            let (lows, highs) =
                                rows[base..base + block_bytes].split_at(half * row_len);
                            let (want_lows, want_highs) =
                                want[base..base + block_bytes].split_at_mut(half * row_len);
                            for (j, (((low, high), want_low), want_high)) in lows
                                .chunks_exact(row_len)
                                .zip(highs.chunks_exact(row_len))
                                .zip(want_lows.chunks_exact_mut(row_len))
                                .zip(want_highs.chunks_exact_mut(row_len))
                                .enumerate()
                            {
                                let c = u128::from(twiddle_values[j]);
                                for (((l, lh), hl), hr) in want_low
                                    .chunks_exact_mut(8)
                                    .zip(low.chunks_exact(8))
                                    .zip(want_high.chunks_exact_mut(8))
                                    .zip(high.chunks_exact(8))
                                {
                                    let u = u128::from(u64::from_le_bytes(lh.try_into().unwrap()))
                                        % wide;
                                    let v = u128::from(u64::from_le_bytes(hr.try_into().unwrap()))
                                        % wide;
                                    let w = v * c % wide;
                                    let sum = u + w;
                                    l.copy_from_slice(
                                        &(if sum >= wide { sum - wide } else { sum } as u64)
                                            .to_le_bytes(),
                                    );
                                    let diff = if u >= w { u - w } else { u + wide - w };
                                    hl.copy_from_slice(&(diff as u64).to_le_bytes());
                                }
                            }
                        }
                        let mut backing = noise(pad, 0x2c3 + P + row_len as u64);
                        let before = backing.clone();
                        backing[offset..offset + stage_bytes].copy_from_slice(&rows);
                        {
                            let rows = &mut backing[offset..offset + stage_bytes];
                            for block in 0..blocks {
                                let base = block * block_bytes;
                                let (low, high) =
                                    rows[base..base + block_bytes].split_at_mut(half * row_len);
                                let want_block = &want[base..base + block_bytes];
                                vector_call!(
                                    token,
                                    butterfly::goldilocks_rows_avx2,
                                    butterfly::goldilocks_rows_avx512,
                                    low,
                                    high,
                                    row_len,
                                    half,
                                    Radix2Dir::Dit,
                                    |j| twiddle_values[j],
                                );
                                assert_eq!(
                                    low,
                                    &want_block[..half * row_len],
                                    "goldilocks butterfly lo row_len {row_len} half {half} blocks {blocks} off {offset}"
                                );
                                assert_eq!(
                                    high,
                                    &want_block[half * row_len..],
                                    "goldilocks butterfly hi row_len {row_len} half {half} blocks {blocks} off {offset}"
                                );
                            }
                            assert_eq!(
                                rows, &want,
                                "goldilocks butterfly row_len {row_len} half {half} blocks {blocks} off {offset}"
                            );
                        }
                        assert_eq!(&backing[..offset], &before[..offset], "head guard");
                        assert_eq!(
                            &backing[offset + stage_bytes..],
                            &before[offset + stage_bytes..],
                            "tail guard"
                        );
                    }
                }
            }
        }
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
    /// The independent limb fold: one `2^31 ≡ 1` split plus one
    /// conditional subtract, valid for every raw `u32`.
    fn fold(x: u32) -> u32 {
        let s = u64::from(x & P) + u64::from(x >> 31);
        (if s >= u64::from(P) {
            s - u64::from(P)
        } else {
            s
        }) as u32
    }
    for_vector_kernels(|token| {
        for &row_len in &ROW_LENS {
            for &half in &HALVES {
                for &blocks in &BLOCKS {
                    // Twiddles: complex zero, complex unit, the imaginary
                    // unit, both limb extremes, and a deterministic spread
                    // of canonical pairs, exactly `half` of them. The
                    // extreme and spread values enter only once `half >= 5`;
                    // shorter tables carry only the short-circuits.
                    let mut twiddle_values: Vec<[u32; 2]> =
                        vec![[0, 0], [1, 0], [P - 1, P - 1], [0, 1]];
                    let mut state = (u64::from(P) ^ (row_len as u64) ^ (half as u64)) | 1;
                    while twiddle_values.len() < half {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        twiddle_values.push([
                            ((state >> 11) % u64::from(P)) as u32,
                            ((state >> 43) % u64::from(P)) as u32,
                        ]);
                    }
                    twiddle_values.truncate(half);
                    for &offset in &[0usize, 8] {
                        let stage_bytes = blocks * 2 * half * row_len;
                        let pad = offset + stage_bytes + 8;
                        // The stage input: deterministic noise with eight of
                        // every ten elements forced to an edge value, raw
                        // aliases at and above the modulus included.
                        let mut rows = noise(pad, 0x2c5 + u64::from(P) + row_len as u64)
                            [offset..offset + stage_bytes]
                            .to_vec();
                        for (i, element) in rows.chunks_exact_mut(8).enumerate() {
                            let raw = match i % 10 {
                                0 => 0u32,
                                1 => 1,
                                2 => P - 1,
                                3 => P,
                                4 => P + 1,
                                5 => 0x7FFF_FFFE,
                                6 => 0x8000_0000,
                                7 => u32::MAX,
                                _ => continue,
                            };
                            element[..4].copy_from_slice(&raw.to_le_bytes());
                            element[4..8].copy_from_slice(&(raw ^ 0x2A).to_le_bytes());
                        }
                        // The independent oracle: reduce both raw elements,
                        // take the complex twiddle product, then add and
                        // subtract canonically per limb.
                        let mut want = vec![0u8; stage_bytes];
                        let block_bytes = 2 * half * row_len;
                        let wide = u128::from(P);
                        let p2 = wide * wide;
                        for block in 0..blocks {
                            let base = block * block_bytes;
                            let (lows, highs) =
                                rows[base..base + block_bytes].split_at(half * row_len);
                            let (want_lows, want_highs) =
                                want[base..base + block_bytes].split_at_mut(half * row_len);
                            for (j, (((low, high), want_low), want_high)) in lows
                                .chunks_exact(row_len)
                                .zip(highs.chunks_exact(row_len))
                                .zip(want_lows.chunks_exact_mut(row_len))
                                .zip(want_highs.chunks_exact_mut(row_len))
                                .enumerate()
                            {
                                let [cr, ci] = twiddle_values[j];
                                let cr = u128::from(cr);
                                let ci = u128::from(ci);
                                for (((l, lh), hl), hr) in want_low
                                    .chunks_exact_mut(8)
                                    .zip(low.chunks_exact(8))
                                    .zip(want_high.chunks_exact_mut(8))
                                    .zip(high.chunks_exact(8))
                                {
                                    let lr = u128::from(fold(limb(lh, 0)));
                                    let li = u128::from(fold(limb(lh, 1)));
                                    let vr = u128::from(fold(limb(hr, 0)));
                                    let vi = u128::from(fold(limb(hr, 1)));
                                    let wr = (vr * cr + p2 - vi * ci) % wide;
                                    let wi = (vi * cr + vr * ci) % wide;
                                    l[..4].copy_from_slice(
                                        &(((lr + wr) % wide) as u32).to_le_bytes(),
                                    );
                                    l[4..8].copy_from_slice(
                                        &(((li + wi) % wide) as u32).to_le_bytes(),
                                    );
                                    hl[..4].copy_from_slice(
                                        &(((lr + wide - wr) % wide) as u32).to_le_bytes(),
                                    );
                                    hl[4..8].copy_from_slice(
                                        &(((li + wide - wi) % wide) as u32).to_le_bytes(),
                                    );
                                }
                            }
                        }
                        let mut backing = noise(pad, 0x2c7 + u64::from(P) + row_len as u64);
                        let before = backing.clone();
                        backing[offset..offset + stage_bytes].copy_from_slice(&rows);
                        {
                            let rows = &mut backing[offset..offset + stage_bytes];
                            for block in 0..blocks {
                                let base = block * block_bytes;
                                let (low, high) =
                                    rows[base..base + block_bytes].split_at_mut(half * row_len);
                                let want_block = &want[base..base + block_bytes];
                                vector_call!(
                                    token,
                                    butterfly::quad_mersenne31_rows_avx2,
                                    butterfly::quad_mersenne31_rows_avx512,
                                    low,
                                    high,
                                    row_len,
                                    half,
                                    Radix2Dir::Dit,
                                    |j| twiddle_values[j],
                                );
                                assert_eq!(
                                    low,
                                    &want_block[..half * row_len],
                                    "qm31 butterfly lo row_len {row_len} half {half} blocks {blocks} off {offset}"
                                );
                                assert_eq!(
                                    high,
                                    &want_block[half * row_len..],
                                    "qm31 butterfly hi row_len {row_len} half {half} blocks {blocks} off {offset}"
                                );
                            }
                            assert_eq!(
                                rows, &want,
                                "qm31 butterfly row_len {row_len} half {half} blocks {blocks} off {offset}"
                            );
                        }
                        assert_eq!(&backing[..offset], &before[..offset], "head guard");
                        assert_eq!(
                            &backing[offset + stage_bytes..],
                            &before[offset + stage_bytes..],
                            "tail guard"
                        );
                    }
                }
            }
        }
    });
}

/// Reads limb `index` (0 = real, 1 = imaginary) of one 8-byte QM31 element.
fn limb(element: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(element[index * 4..index * 4 + 4].try_into().unwrap())
}

/// Direct radix-2 DIT butterfly stages past dispatch: every `±2^k`
/// Goldilocks twiddle plus zero and generic controls, against the
/// independent `u128` oracle, with every lane forced to a raw edge value
/// and the 32-byte remainder shapes of the AVX-512 stage covered.
#[test]
fn proven_goldilocks_butterfly_stage_shift_twiddles_match_oracle() {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const ROW_LENS: [usize; 6] = [32, 40, 64, 96, 104, 128];
    const EDGES: [u64; 6] = [P, P + 1, u64::MAX, 0, 1, P - 1];
    // Every power of two and its additive inverse, then zero and two
    // generic controls.
    let mut twiddle_values: Vec<u64> = (0..64u32)
        .flat_map(|k| [1u64 << k, P - (1u64 << k)])
        .collect();
    twiddle_values.push(0);
    twiddle_values.push(0x1234_5678_9ABC_DEF0 % P);
    twiddle_values.push(P - 0x1234_5678_9ABC_DEF0 % P);
    for_vector_kernels(|token| {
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
                // The independent oracle: reduce both raw words, take the
                // twiddle product, then add and subtract canonically.
                let mut want = vec![0u8; stage_bytes];
                let (want_low, want_high) = want.split_at_mut(row_len);
                let wide = u128::from(P);
                for (((l, h), wl), wh) in rows[..row_len]
                    .chunks_exact(8)
                    .zip(rows[row_len..].chunks_exact(8))
                    .zip(want_low.chunks_exact_mut(8))
                    .zip(want_high.chunks_exact_mut(8))
                {
                    let u = u128::from(u64::from_le_bytes(l.try_into().unwrap())) % wide;
                    let v = u128::from(u64::from_le_bytes(h.try_into().unwrap())) % wide;
                    let w = v * u128::from(c) % wide;
                    let sum = u + w;
                    wl.copy_from_slice(
                        &(if sum >= wide { sum - wide } else { sum } as u64).to_le_bytes(),
                    );
                    let diff = if u >= w { u - w } else { u + wide - w };
                    wh.copy_from_slice(&(diff as u64).to_le_bytes());
                }
                let (lo, hi) = rows.split_at_mut(row_len);
                vector_call!(
                    token,
                    butterfly::goldilocks_rows_avx2,
                    butterfly::goldilocks_rows_avx512,
                    lo,
                    hi,
                    row_len,
                    1,
                    Radix2Dir::Dit,
                    |_| c,
                );
                assert_eq!(
                    lo,
                    &want[..row_len],
                    "goldilocks shift twiddle {c:#x} row_len {row_len}"
                );
                assert_eq!(
                    hi,
                    &want[row_len..],
                    "goldilocks shift twiddle {c:#x} row_len {row_len}"
                );
            }
        }
    });
}

/// Direct radix-2 DIT butterfly stages past dispatch: complex zero, the
/// unit and its additive inverse, both imaginary units, and generic
/// twiddles against the independent complex oracle, with every limb forced
/// to a raw edge value and the 32-byte remainder shapes of the AVX-512
/// stage covered.
#[test]
fn proven_quad_mersenne31_butterfly_stage_corner_twiddles_match_oracle() {
    const P: u32 = 0x7FFF_FFFF;
    const ROW_LENS: [usize; 6] = [32, 40, 64, 96, 104, 128];
    const EDGES: [u32; 7] = [P, P + 1, u32::MAX, 0x8000_0000, 0, 1, P - 1];
    const TWIDDLES: [[u32; 2]; 7] = [
        [0, 0],
        [1, 0],
        [P - 1, 0],
        [0, 1],
        [0, P - 1],
        [0x1234_5678, 0x0765_4321],
        [P - 2, 3],
    ];
    /// The independent limb fold: one `2^31 ≡ 1` split plus one
    /// conditional subtract, valid for every raw `u32`.
    fn fold(x: u32) -> u32 {
        let s = u64::from(x & P) + u64::from(x >> 31);
        (if s >= u64::from(P) {
            s - u64::from(P)
        } else {
            s
        }) as u32
    }
    for_vector_kernels(|token| {
        for &tw in &TWIDDLES {
            for &row_len in &ROW_LENS {
                let stage_bytes = 2 * row_len;
                // Every limb forced onto a raw edge value; the real and
                // imaginary cycles are offset so both limbs of an element
                // differ.
                let mut rows = vec![0u8; stage_bytes];
                for (i, element) in rows.chunks_exact_mut(8).enumerate() {
                    element[..4].copy_from_slice(&EDGES[i % EDGES.len()].to_le_bytes());
                    element[4..8].copy_from_slice(&EDGES[(i + 3) % EDGES.len()].to_le_bytes());
                }
                // The independent oracle: reduce both raw elements, take
                // the complex twiddle product, then add and subtract
                // canonically per limb.
                let mut want = vec![0u8; stage_bytes];
                let (want_low, want_high) = want.split_at_mut(row_len);
                let wide = u128::from(P);
                let p2 = wide * wide;
                for (((l, h), wl), wh) in rows[..row_len]
                    .chunks_exact(8)
                    .zip(rows[row_len..].chunks_exact(8))
                    .zip(want_low.chunks_exact_mut(8))
                    .zip(want_high.chunks_exact_mut(8))
                {
                    let lr = u128::from(fold(limb(l, 0)));
                    let li = u128::from(fold(limb(l, 1)));
                    let vr = u128::from(fold(limb(h, 0)));
                    let vi = u128::from(fold(limb(h, 1)));
                    let wr = (vr * u128::from(tw[0]) + p2 - vi * u128::from(tw[1])) % wide;
                    let wi = (vi * u128::from(tw[0]) + vr * u128::from(tw[1])) % wide;
                    wl[..4].copy_from_slice(&(((lr + wr) % wide) as u32).to_le_bytes());
                    wl[4..8].copy_from_slice(&(((li + wi) % wide) as u32).to_le_bytes());
                    wh[..4].copy_from_slice(&(((lr + wide - wr) % wide) as u32).to_le_bytes());
                    wh[4..8].copy_from_slice(&(((li + wide - wi) % wide) as u32).to_le_bytes());
                }
                let (lo, hi) = rows.split_at_mut(row_len);
                vector_call!(
                    token,
                    butterfly::quad_mersenne31_rows_avx2,
                    butterfly::quad_mersenne31_rows_avx512,
                    lo,
                    hi,
                    row_len,
                    1,
                    Radix2Dir::Dit,
                    |_| tw,
                );
                assert_eq!(
                    lo,
                    &want[..row_len],
                    "qm31 corner twiddle {tw:?} row_len {row_len}"
                );
                assert_eq!(
                    hi,
                    &want[row_len..],
                    "qm31 corner twiddle {tw:?} row_len {row_len}"
                );
            }
        }
    });
}

/// The direct prime-lane butterfly-stage entries reject bad geometry before
/// the first lane: a zero or partial-lane row width, mismatched low/high
/// halves, and a buffer that is not a whole number of rows.
#[test]
fn proven_prime_butterfly_stage_rejects_bad_geometry() {
    for_vector_kernels(|token| {
        let gld_cases: [(&str, usize, usize, usize, usize, &str); 4] = [
            (
                "goldilocks butterfly zero row_len",
                32,
                32,
                0,
                1,
                "must be a positive multiple of 8",
            ),
            (
                "goldilocks butterfly partial lane",
                32,
                32,
                12,
                1,
                "must be a positive multiple of 8",
            ),
            (
                "goldilocks butterfly lo/hi mismatch",
                32,
                64,
                32,
                1,
                "while hi has",
            ),
            (
                "goldilocks butterfly partial block",
                32,
                32,
                32,
                2,
                "does not match",
            ),
        ];
        for (entry, lo_len, hi_len, row_len, n_rows, fragment) in gld_cases {
            let mut lo = vec![0u8; lo_len];
            let mut hi = vec![0u8; hi_len];
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                vector_call!(
                    token,
                    butterfly::goldilocks_rows_avx2,
                    butterfly::goldilocks_rows_avx512,
                    &mut lo,
                    &mut hi,
                    row_len,
                    n_rows,
                    Radix2Dir::Dit,
                    |_| 0u64
                );
            }));
            let message = outcome
                .expect_err(&format!("{entry} must reject bad geometry"))
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(message.contains(fragment), "{entry}: {message}");
        }
        let qm_cases: [(&str, usize, usize, usize, usize, &str); 4] = [
            (
                "qm31 butterfly zero row_len",
                32,
                32,
                0,
                1,
                "must be a positive multiple of 8",
            ),
            (
                "qm31 butterfly partial element",
                32,
                32,
                12,
                1,
                "must be a positive multiple of 8",
            ),
            (
                "qm31 butterfly lo/hi mismatch",
                32,
                64,
                32,
                1,
                "while hi has",
            ),
            (
                "qm31 butterfly partial block",
                32,
                32,
                32,
                2,
                "does not match",
            ),
        ];
        for (entry, lo_len, hi_len, row_len, n_rows, fragment) in qm_cases {
            let mut lo = vec![0u8; lo_len];
            let mut hi = vec![0u8; hi_len];
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                vector_call!(
                    token,
                    butterfly::quad_mersenne31_rows_avx2,
                    butterfly::quad_mersenne31_rows_avx512,
                    &mut lo,
                    &mut hi,
                    row_len,
                    n_rows,
                    Radix2Dir::Dit,
                    |_| [0u32; 2]
                );
            }));
            let message = outcome
                .expect_err(&format!("{entry} must reject bad geometry"))
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(message.contains(fragment), "{entry}: {message}");
        }
    });
}

#[test]
fn proven_wave_b_matrix_rows_and_prime_avx2_match_scalar() {
    // GF(2^8) GFNI independent-row matrix entries (AES native + RS conjugated)
    let row8 = 79usize;
    let nrows = 3usize;
    let nsrcs = 4usize;
    let srcs8: Vec<Vec<u8>> = (0..nsrcs).map(|s| noise(row8, 0x910 + s as u64)).collect();
    let src8_refs: Vec<&[u8]> = srcs8.iter().map(Vec::as_slice).collect();
    let init8: Vec<Vec<u8>> = (0..nrows).map(|r| noise(row8, 0x940 + r as u64)).collect();
    let run_gf8_rows = |native: bool, field_is_aes: bool| {
        let raw_coeffs: Vec<u8> = (0..nsrcs * nrows)
            .map(|i| ((i * 37 + if field_is_aes { 11 } else { 17 }) & 0xff) as u8)
            .collect();
        let preps: Vec<Prepared> = if field_is_aes {
            raw_coeffs
                .iter()
                .map(|&b| prepare_gf8(Elem::<Aes8>::from_raw(b)))
                .collect()
        } else {
            raw_coeffs
                .iter()
                .map(|&b| prepare_gf8(Elem::<Rs8>::from_raw(b)))
                .collect()
        };
        let matrix = FlatMatrix {
            coefficients: &preps,
            nrows,
            sources: &src8_refs,
        };
        let mut want_add = init8.clone();
        let mut want_into = vec![vec![0u8; row8]; nrows];
        for (t, src) in srcs8.iter().enumerate() {
            for r in 0..nrows {
                let raw = raw_coeffs[t * nrows + r];
                if field_is_aes {
                    let c = Elem::<Aes8>::from_raw(raw);
                    gf8_ref(&mut want_add[r], c, src);
                    gf8_ref(&mut want_into[r], c, src);
                } else {
                    let c = Elem::<Rs8>::from_raw(raw);
                    gf8_ref(&mut want_add[r], c, src);
                    gf8_ref(&mut want_into[r], c, src);
                }
            }
        }
        if native {
            tier_gate::run_entry(
                x86::gf8::mul_add_matrix_rows_gfni_with::<true, FlatMatrix<'_, Prepared>>,
                |token, entry| {
                    let mut got = init8.clone();
                    let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                    entry(token, &mut refs, &matrix);
                    assert_eq!(got, want_add);
                },
            );
            tier_gate::run_entry(
                x86::gf8::mul_into_matrix_rows_gfni_with::<true, FlatMatrix<'_, Prepared>>,
                |token, entry| {
                    let mut got = init8.clone();
                    let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                    entry(token, &mut refs, &matrix);
                    assert_eq!(got, want_into);
                },
            );
        } else {
            tier_gate::run_entry(
                x86::gf8::mul_add_matrix_rows_gfni_with::<false, FlatMatrix<'_, Prepared>>,
                |token, entry| {
                    let mut got = init8.clone();
                    let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                    entry(token, &mut refs, &matrix);
                    assert_eq!(got, want_add);
                },
            );
            tier_gate::run_entry(
                x86::gf8::mul_into_matrix_rows_gfni_with::<false, FlatMatrix<'_, Prepared>>,
                |token, entry| {
                    let mut got = init8.clone();
                    let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                    entry(token, &mut refs, &matrix);
                    assert_eq!(got, want_into);
                },
            );
        }
        #[cfg(feature = "simd512")]
        {
            let row512 = 143usize;
            let srcs512: Vec<Vec<u8>> = (0..nsrcs)
                .map(|s| noise(row512, 0x970 + s as u64))
                .collect();
            let src512_refs: Vec<&[u8]> = srcs512.iter().map(Vec::as_slice).collect();
            let init512: Vec<Vec<u8>> = (0..nrows)
                .map(|r| noise(row512, 0x980 + r as u64))
                .collect();
            let mut w_add = init512.clone();
            let mut w_into = vec![vec![0u8; row512]; nrows];
            for (t, src) in srcs512.iter().enumerate() {
                for r in 0..nrows {
                    let raw = raw_coeffs[t * nrows + r];
                    if field_is_aes {
                        let c = Elem::<Aes8>::from_raw(raw);
                        gf8_ref(&mut w_add[r], c, src);
                        gf8_ref(&mut w_into[r], c, src);
                    } else {
                        let c = Elem::<Rs8>::from_raw(raw);
                        gf8_ref(&mut w_add[r], c, src);
                        gf8_ref(&mut w_into[r], c, src);
                    }
                }
            }
            let mat512 = FlatMatrix {
                coefficients: &preps,
                nrows,
                sources: &src512_refs,
            };
            tier_gate::run_entry(
                x86::gf8::mul_add_matrix_rows_avx512_with::<FlatMatrix<'_, Prepared>>,
                |token, entry| {
                    let mut got = init512.clone();
                    let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                    entry(token, &mut refs, &mat512);
                    assert_eq!(got, w_add);
                },
            );
            tier_gate::run_entry(
                x86::gf8::mul_into_matrix_rows_avx512_with::<FlatMatrix<'_, Prepared>>,
                |token, entry| {
                    let mut got = init512.clone();
                    let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                    entry(token, &mut refs, &mat512);
                    assert_eq!(got, w_into);
                },
            );
        }
    };
    run_gf8_rows(true, true);
    run_gf8_rows(false, false);

    // GF(2^16) Rijndael16 GFNI + AVX-512 independent-row & overwrite matrix entries
    let row16 = 158usize;
    let srcs16: Vec<Vec<u8>> = (0..nsrcs).map(|s| noise(row16, 0x9a0 + s as u64)).collect();
    let src16_refs: Vec<&[u8]> = srcs16.iter().map(Vec::as_slice).collect();
    let coeffs16_elem: Vec<Elem<Gf16>> = (0..nsrcs * nrows)
        .map(|i| Elem::<Gf16>::from_raw(((i * 0x1337 + 0x25) & 0xffff) as u16))
        .collect();
    let coeffs16_tower: Vec<TowerCoeff> =
        coeffs16_elem.iter().copied().map(TowerCoeff::new).collect();
    let mat16 = FlatMatrix {
        coefficients: &coeffs16_tower,
        nrows,
        sources: &src16_refs,
    };
    let init16: Vec<Vec<u8>> = (0..nrows).map(|r| noise(row16, 0x9b0 + r as u64)).collect();
    let mut want16_add = init16.clone();
    let mut want16_into = vec![vec![0u8; row16]; nrows];
    for (t, src) in srcs16.iter().enumerate() {
        for r in 0..nrows {
            let c = coeffs16_elem[t * nrows + r];
            gf16_ref(&mut want16_add[r], c, src);
            gf16_ref(&mut want16_into[r], c, src);
        }
    }
    let want16_into_flat: Vec<u8> = want16_into.iter().flatten().copied().collect();
    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_gfni_with::<FlatMatrix<'_, TowerCoeff>>,
        |token, entry| {
            let mut got = noise(row16 * nrows, 0x9c0);
            entry(token, &mut got, row16, nrows, &mat16);
            assert_eq!(got, want16_into_flat);
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_add_matrix_rows_gfni_with::<FlatMatrix<'_, TowerCoeff>>,
        |token, entry| {
            let mut got = init16.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &mat16);
            assert_eq!(got, want16_add);
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_rows_gfni_with::<FlatMatrix<'_, TowerCoeff>>,
        |token, entry| {
            let mut got = init16.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &mat16);
            assert_eq!(got, want16_into);
        },
    );
    #[cfg(feature = "simd512")]
    {
        tier_gate::run_entry(
            x86::gf16::mul_into_matrix_avx512_with::<FlatMatrix<'_, TowerCoeff>>,
            |token, entry| {
                let mut got = noise(row16 * nrows, 0x9f8);
                entry(token, &mut got, row16, nrows, &mat16);
                assert_eq!(got, want16_into_flat);
            },
        );
        tier_gate::run_entry(
            x86::gf16::mul_add_matrix_rows_avx512_with::<FlatMatrix<'_, TowerCoeff>>,
            |token, entry| {
                let mut got = init16.clone();
                let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                entry(token, &mut refs, &mat16);
                assert_eq!(got, want16_add);
            },
        );
        tier_gate::run_entry(
            x86::gf16::mul_into_matrix_rows_avx512_with::<FlatMatrix<'_, TowerCoeff>>,
            |token, entry| {
                let mut got = init16.clone();
                let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                entry(token, &mut refs, &mat16);
                assert_eq!(got, want16_into);
            },
        );
    }

    // Mersenne31 AVX2 fused gather & matrix entries (76B = 2 AVX2 vectors + 3 scalar tail)
    let m31_p = 0x7FFF_FFFFu32;
    let m31_row = 76usize;
    let m31_srcs: Vec<Vec<u8>> = (0..nsrcs)
        .map(|s| {
            (0..m31_row / 4)
                .flat_map(|i| (((i * 1_234_567 + s * 99991 + 17) as u32) % m31_p).to_le_bytes())
                .collect()
        })
        .collect();
    let m31_src_refs: Vec<&[u8]> = m31_srcs.iter().map(Vec::as_slice).collect();
    let m31_gather_raw: Vec<u32> = (0..nsrcs)
        .map(|s| ((s * 77773 + 5) as u32) % m31_p)
        .collect();
    let m31_mat_raw: Vec<u32> = (0..nsrcs * nrows)
        .map(|i| ((i * 55553 + 13) as u32) % m31_p)
        .collect();
    let m31_init: Vec<Vec<u8>> = (0..nrows)
        .map(|r| {
            (0..m31_row / 4)
                .flat_map(|i| (((i * 314_159 + r * 27182 + 3) as u32) % m31_p).to_le_bytes())
                .collect()
        })
        .collect();
    let m31_mul_add_ref = |dst: &mut [u8], coeff_raw: u32, src: &[u8]| {
        let c = Elem::<fgf::prime::Mersenne31>::from_raw(coeff_raw);
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let v = fgf::prime::Mersenne31::decode(d) + fgf::prime::Mersenne31::decode(s) * c;
            fgf::prime::Mersenne31::encode(d, v);
        }
    };
    let mut m31_want_gather_add = m31_init[0].clone();
    let mut m31_want_gather_into = vec![0u8; m31_row];
    for (&c, src) in m31_gather_raw.iter().zip(&m31_srcs) {
        m31_mul_add_ref(&mut m31_want_gather_add, c, src);
        m31_mul_add_ref(&mut m31_want_gather_into, c, src);
    }
    let mut m31_want_mat_add = m31_init.clone();
    let mut m31_want_mat_into = vec![vec![0u8; m31_row]; nrows];
    for (t, src) in m31_srcs.iter().enumerate() {
        for r in 0..nrows {
            let c = m31_mat_raw[t * nrows + r];
            m31_mul_add_ref(&mut m31_want_mat_add[r], c, src);
            m31_mul_add_ref(&mut m31_want_mat_into[r], c, src);
        }
    }
    let m31_want_mat_add_flat: Vec<u8> = m31_want_mat_add.iter().flatten().copied().collect();
    let m31_want_mat_into_flat: Vec<u8> = m31_want_mat_into.iter().flatten().copied().collect();
    let m31_mat = FlatMatrix {
        coefficients: &m31_mat_raw,
        nrows,
        sources: &m31_src_refs,
    };
    tier_gate::run_entry(x86::mersenne31::mul_add_gather_avx2, |token, entry| {
        let mut got = m31_init[0].clone();
        entry(token, &mut got, &m31_gather_raw, &m31_src_refs);
        assert_eq!(got, m31_want_gather_add);
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_gather_avx2, |token, entry| {
        let mut got = m31_init[0].clone();
        entry(token, &mut got, &m31_gather_raw, &m31_src_refs);
        assert_eq!(got, m31_want_gather_into);
    });
    tier_gate::run_entry(
        x86::mersenne31::mul_add_matrix_avx2::<FlatMatrix<'_, u32>>,
        |token, entry| {
            let mut got: Vec<u8> = m31_init.iter().flatten().copied().collect();
            entry(token, &mut got, m31_row, nrows, &m31_mat);
            assert_eq!(got, m31_want_mat_add_flat);
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_into_matrix_avx2::<FlatMatrix<'_, u32>>,
        |token, entry| {
            let mut got: Vec<u8> = m31_init.iter().flatten().copied().collect();
            entry(token, &mut got, m31_row, nrows, &m31_mat);
            assert_eq!(got, m31_want_mat_into_flat);
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_add_matrix_rows_avx2::<FlatMatrix<'_, u32>>,
        |token, entry| {
            let mut got = m31_init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &m31_mat);
            assert_eq!(got, m31_want_mat_add);
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_into_matrix_rows_avx2::<FlatMatrix<'_, u32>>,
        |token, entry| {
            let mut got = m31_init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &m31_mat);
            assert_eq!(got, m31_want_mat_into);
        },
    );

    // Goldilocks AVX2 fused gather & matrix entries (88B = 2 AVX2 vectors + 3 scalar tail)
    let gld_p = 0xFFFF_FFFF_0000_0001u64;
    let gld_row = 88usize;
    let gld_srcs: Vec<Vec<u8>> = (0..nsrcs)
        .map(|s| {
            (0..gld_row / 8)
                .flat_map(|i| {
                    (((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ ((s as u64 + 1) * 0x1000_0000_0001))
                        % gld_p)
                        .to_le_bytes()
                })
                .collect()
        })
        .collect();
    let gld_src_refs: Vec<&[u8]> = gld_srcs.iter().map(Vec::as_slice).collect();
    let gld_gather_raw: Vec<u64> = (0..nsrcs)
        .map(|s| ((s as u64 + 1) * 0x1234_5678_9abc) % gld_p)
        .collect();
    let gld_mat_raw: Vec<u64> = (0..nsrcs * nrows)
        .map(|i| ((i as u64 + 1) * 0xfedc_ba98_7654) % gld_p)
        .collect();
    let gld_init: Vec<Vec<u8>> = (0..nrows)
        .map(|r| {
            (0..gld_row / 8)
                .flat_map(|i| {
                    (((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95) + (r as u64 + 3) * 19) % gld_p)
                        .to_le_bytes()
                })
                .collect()
        })
        .collect();
    let gld_mul_add_ref = |dst: &mut [u8], coeff_raw: u64, src: &[u8]| {
        let c = Elem::<fgf::prime::Goldilocks>::from_raw(coeff_raw);
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let v = fgf::prime::Goldilocks::decode(d) + fgf::prime::Goldilocks::decode(s) * c;
            fgf::prime::Goldilocks::encode(d, v);
        }
    };
    let mut gld_want_gather_add = gld_init[0].clone();
    let mut gld_want_gather_into = vec![0u8; gld_row];
    for (&c, src) in gld_gather_raw.iter().zip(&gld_srcs) {
        gld_mul_add_ref(&mut gld_want_gather_add, c, src);
        gld_mul_add_ref(&mut gld_want_gather_into, c, src);
    }
    let mut gld_want_mat_add = gld_init.clone();
    let mut gld_want_mat_into = vec![vec![0u8; gld_row]; nrows];
    for (t, src) in gld_srcs.iter().enumerate() {
        for r in 0..nrows {
            let c = gld_mat_raw[t * nrows + r];
            gld_mul_add_ref(&mut gld_want_mat_add[r], c, src);
            gld_mul_add_ref(&mut gld_want_mat_into[r], c, src);
        }
    }
    let gld_want_mat_add_flat: Vec<u8> = gld_want_mat_add.iter().flatten().copied().collect();
    let gld_want_mat_into_flat: Vec<u8> = gld_want_mat_into.iter().flatten().copied().collect();
    let gld_mat = FlatMatrix {
        coefficients: &gld_mat_raw,
        nrows,
        sources: &gld_src_refs,
    };
    tier_gate::run_entry(x86::goldilocks::mul_add_gather_avx2, |token, entry| {
        let mut got = gld_init[0].clone();
        entry(token, &mut got, &gld_gather_raw, &gld_src_refs);
        assert_eq!(got, gld_want_gather_add);
    });
    tier_gate::run_entry(x86::goldilocks::mul_into_gather_avx2, |token, entry| {
        let mut got = gld_init[0].clone();
        entry(token, &mut got, &gld_gather_raw, &gld_src_refs);
        assert_eq!(got, gld_want_gather_into);
    });
    tier_gate::run_entry(
        x86::goldilocks::mul_add_matrix_avx2::<FlatMatrix<'_, u64>>,
        |token, entry| {
            let mut got: Vec<u8> = gld_init.iter().flatten().copied().collect();
            entry(token, &mut got, gld_row, nrows, &gld_mat);
            assert_eq!(got, gld_want_mat_add_flat);
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_into_matrix_avx2::<FlatMatrix<'_, u64>>,
        |token, entry| {
            let mut got: Vec<u8> = gld_init.iter().flatten().copied().collect();
            entry(token, &mut got, gld_row, nrows, &gld_mat);
            assert_eq!(got, gld_want_mat_into_flat);
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_add_matrix_rows_avx2::<FlatMatrix<'_, u64>>,
        |token, entry| {
            let mut got = gld_init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &gld_mat);
            assert_eq!(got, gld_want_mat_add);
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_into_matrix_rows_avx2::<FlatMatrix<'_, u64>>,
        |token, entry| {
            let mut got = gld_init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &gld_mat);
            assert_eq!(got, gld_want_mat_into);
        },
    );
}

// ---------------------------------------------------------------------------
// Direct butterfly wrappers, Coeffs traits, degenerate x86 kernel edges, and
// large column-blocked GF(2^8) matrix coverage.
// ---------------------------------------------------------------------------

const M31_P: u32 = 0x7FFF_FFFF;
const GLD_P: u64 = 0xFFFF_FFFF_0000_0001;

const fn radix2_to_butterfly(dir: Radix2Dir) -> ButterflyDir {
    match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    }
}

fn decode_u128_le(bytes: &[u8]) -> u128 {
    let mut tmp = [0u8; 16];
    tmp[..bytes.len()].copy_from_slice(bytes);
    u128::from_le_bytes(tmp)
}

fn encode_u128_le(dst: &mut [u8], val: u128) {
    let le = val.to_le_bytes();
    dst.copy_from_slice(&le[..dst.len()]);
}

fn make_noncanon_lane_buf(len: usize, width: usize, p: u128, seed: u64) -> Vec<u8> {
    let mut buf = noise(len, seed);
    let mask = if width == 16 {
        u128::MAX
    } else {
        (1u128 << (width * 8)) - 1
    };
    for (idx, chunk) in buf.chunks_exact_mut(width).enumerate() {
        let val = match idx % 8 {
            0 => 0,
            1 => 1,
            2 => p - 1,
            3 => p & mask,
            4 => p.saturating_add(1) & mask,
            5 => mask,
            6 => (p / 2) & mask,
            _ => decode_u128_le(chunk),
        };
        encode_u128_le(chunk, val);
    }
    buf
}

fn butterfly_mod_ref(
    low: &mut [u8],
    high: &mut [u8],
    width: usize,
    p: u128,
    dir: ButterflyDir,
    tw: u128,
) {
    let w = tw % p;
    for (l, h) in low
        .chunks_exact_mut(width)
        .zip(high.chunks_exact_mut(width))
    {
        let a = decode_u128_le(l) % p;
        let b = decode_u128_le(h) % p;
        let add = |x: u128, y: u128| (x + y) % p;
        let sub = |x: u128, y: u128| (x + p - y) % p;
        let mul = |x: u128, y: u128| (x * y) % p;
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let wb = mul(w, b);
                (add(a, wb), sub(a, wb))
            }
            ButterflyDir::Dif => (add(a, b), mul(w, sub(a, b))),
            ButterflyDir::AdditiveForward => {
                let s = add(a, mul(w, b));
                (s, add(s, b))
            }
            ButterflyDir::AdditiveInverse => {
                let s = add(a, b);
                (add(a, mul(w, s)), s)
            }
        };
        encode_u128_le(l, lo);
        encode_u128_le(h, hi);
    }
}

fn qm31_mul_pair(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    let p = u128::from(M31_P);
    let (a0, a1) = (u128::from(a[0]) % p, u128::from(a[1]) % p);
    let (b0, b1) = (u128::from(b[0]) % p, u128::from(b[1]) % p);
    let ac = (a0 * b0) % p;
    let bd = (a1 * b1) % p;
    let ad = (a0 * b1) % p;
    let bc = (a1 * b0) % p;
    [((ac + p - bd) % p) as u32, ((ad + bc) % p) as u32]
}

fn qm31_add_pair(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    let p = u64::from(M31_P);
    [
        ((u64::from(a[0]) + u64::from(b[0])) % p) as u32,
        ((u64::from(a[1]) + u64::from(b[1])) % p) as u32,
    ]
}

fn qm31_sub_pair(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    let p = u64::from(M31_P);
    [
        ((u64::from(a[0]) + p - (u64::from(b[0]) % p)) % p) as u32,
        ((u64::from(a[1]) + p - (u64::from(b[1]) % p)) % p) as u32,
    ]
}

fn decode_pair(bytes: &[u8]) -> [u32; 2] {
    let p = M31_P;
    [
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()) % p,
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()) % p,
    ]
}

fn encode_pair(dst: &mut [u8], v: [u32; 2]) {
    dst[0..4].copy_from_slice(&v[0].to_le_bytes());
    dst[4..8].copy_from_slice(&v[1].to_le_bytes());
}

fn butterfly_qm31_ref(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, tw: [u32; 2]) {
    let w = [tw[0] % M31_P, tw[1] % M31_P];
    for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
        let a = decode_pair(l);
        let b = decode_pair(h);
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let wb = qm31_mul_pair(w, b);
                (qm31_add_pair(a, wb), qm31_sub_pair(a, wb))
            }
            ButterflyDir::Dif => (qm31_add_pair(a, b), qm31_mul_pair(w, qm31_sub_pair(a, b))),
            ButterflyDir::AdditiveForward => {
                let s = qm31_add_pair(a, qm31_mul_pair(w, b));
                (s, qm31_add_pair(s, b))
            }
            ButterflyDir::AdditiveInverse => {
                let s = qm31_add_pair(a, b);
                (qm31_add_pair(a, qm31_mul_pair(w, s)), s)
            }
        };
        encode_pair(l, lo);
        encode_pair(h, hi);
    }
}

fn butterfly_gf_ref<F: FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    w: Elem<F>,
) {
    for (l, h) in low
        .chunks_exact_mut(F::BYTES)
        .zip(high.chunks_exact_mut(F::BYTES))
    {
        let a = F::decode(l);
        let b = F::decode(h);
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let wb = w * b;
                (a + wb, a - wb)
            }
            ButterflyDir::Dif => (a + b, w * (a - b)),
            ButterflyDir::AdditiveForward => {
                let s = a + w * b;
                (s, s + b)
            }
            ButterflyDir::AdditiveInverse => {
                let s = a + b;
                (a + w * s, s)
            }
        };
        F::encode(l, lo);
        F::encode(h, hi);
    }
}

const ALL_BUTTERFLY_DIRS: [ButterflyDir; 4] = [
    ButterflyDir::Dit,
    ButterflyDir::Dif,
    ButterflyDir::AdditiveForward,
    ButterflyDir::AdditiveInverse,
];

const RADIX2_DIRS: [Radix2Dir; 2] = [Radix2Dir::Dit, Radix2Dir::Dif];

#[test]
fn proven_direct_butterfly_odd_prime_wrappers() {
    let v2 = tier_gate::summon::<X64V2Token>();
    let v3 = tier_gate::summon::<X64V3Token>();

    // Mersenne31 (`sse42` and `avx2`): all 4 dirs, Shift/edge/non-canon twiddles, vector + tail.
    let m31_tws: [u32; 8] = [
        0,
        1,
        M31_P - 1,
        1 << 13,
        0x1234_5678,
        M31_P,
        M31_P + 1,
        u32::MAX,
    ];
    for &len in &[0usize, 4, 12, 68] {
        let base_lo = make_noncanon_lane_buf(len, 4, u128::from(M31_P), 0x1100 + len as u64);
        let base_hi = make_noncanon_lane_buf(len, 4, u128::from(M31_P), 0x2200 + len as u64);
        for &dir in &ALL_BUTTERFLY_DIRS {
            for &tw in &m31_tws {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                butterfly_mod_ref(
                    &mut want_lo,
                    &mut want_hi,
                    4,
                    u128::from(M31_P),
                    dir,
                    u128::from(tw),
                );
                if let Some(t) = v2 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::mersenne31_assign_sse42(t, &mut got_lo, &mut got_hi, dir, tw);
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "m31 assign sse42 len={len} dir={dir:?} tw={tw}"
                    );
                }
                if let Some(t) = v3 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::mersenne31_assign_avx2(t, &mut got_lo, &mut got_hi, dir, tw);
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "m31 assign avx2 len={len} dir={dir:?} tw={tw}"
                    );
                }
            }
        }
    }
    let m31_row_tws: [u32; 5] = [0, 1, M31_P - 1, 1 << 17, 0x5A3C_1907];
    for &n_rows in &[0usize, 5] {
        for &row_len in &[4usize, 12, 68] {
            let total = n_rows * row_len;
            let base_lo =
                make_noncanon_lane_buf(total, 4, u128::from(M31_P), 0x3300 + row_len as u64);
            let base_hi =
                make_noncanon_lane_buf(total, 4, u128::from(M31_P), 0x4400 + row_len as u64);
            for &rdir in &RADIX2_DIRS {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                for (r, &tw) in m31_row_tws[..n_rows].iter().enumerate() {
                    let s = r * row_len..(r + 1) * row_len;
                    butterfly_mod_ref(
                        &mut want_lo[s.clone()],
                        &mut want_hi[s],
                        4,
                        u128::from(M31_P),
                        radix2_to_butterfly(rdir),
                        u128::from(tw),
                    );
                }
                if let Some(t) = v2 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::mersenne31_rows_sse42(
                        t,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| m31_row_tws[r],
                    );
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "m31 rows sse42");
                }
                if let Some(t) = v3 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::mersenne31_rows_avx2(
                        t,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| m31_row_tws[r],
                    );
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "m31 rows avx2");
                }
            }
        }
    }

    // Goldilocks (`sse42` and `avx2`): Zero, Unit, NegUnit, Shift, NegShift, Generic.
    let gld_tws: [u64; 6] = [
        0,
        1,
        GLD_P - 1,
        1u64 << 17,
        GLD_P - (1u64 << 23),
        0x0123_4567_89AB_CDEF,
    ];
    for &len in &[0usize, 8, 24, 72] {
        let base_lo = make_noncanon_lane_buf(len, 8, u128::from(GLD_P), 0x5500 + len as u64);
        let base_hi = make_noncanon_lane_buf(len, 8, u128::from(GLD_P), 0x6600 + len as u64);
        for &dir in &ALL_BUTTERFLY_DIRS {
            for &tw in &gld_tws {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                butterfly_mod_ref(
                    &mut want_lo,
                    &mut want_hi,
                    8,
                    u128::from(GLD_P),
                    dir,
                    u128::from(tw),
                );
                if let Some(t) = v2 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::goldilocks_assign_sse42(t, &mut got_lo, &mut got_hi, dir, tw);
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "gld assign sse42 len={len} dir={dir:?}"
                    );
                }
                if let Some(t) = v3 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::goldilocks_assign_avx2(t, &mut got_lo, &mut got_hi, dir, tw);
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "gld assign avx2 len={len} dir={dir:?}"
                    );
                }
            }
        }
    }
    for &n_rows in &[0usize, 6] {
        for &row_len in &[8usize, 24, 72] {
            let total = n_rows * row_len;
            let base_lo =
                make_noncanon_lane_buf(total, 8, u128::from(GLD_P), 0x7700 + row_len as u64);
            let base_hi =
                make_noncanon_lane_buf(total, 8, u128::from(GLD_P), 0x8800 + row_len as u64);
            for &rdir in &RADIX2_DIRS {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                for (r, &tw) in gld_tws[..n_rows].iter().enumerate() {
                    let s = r * row_len..(r + 1) * row_len;
                    butterfly_mod_ref(
                        &mut want_lo[s.clone()],
                        &mut want_hi[s],
                        8,
                        u128::from(GLD_P),
                        radix2_to_butterfly(rdir),
                        u128::from(tw),
                    );
                }
                if let Some(t) = v2 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::goldilocks_rows_sse42(
                        t,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| gld_tws[r],
                    );
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "gld rows sse42");
                }
                if let Some(t) = v3 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::goldilocks_rows_avx2(
                        t,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| gld_tws[r],
                    );
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "gld rows avx2");
                }
            }
        }
    }

    // QuadMersenne31 (`sse42` and `avx2`): Zero, Unit, NegUnit, +i, -i, Generic.
    let qm31_tws: [[u32; 2]; 6] = [
        [0, 0],
        [1, 0],
        [M31_P - 1, 0],
        [0, 1],
        [0, M31_P - 1],
        [0x1357_2468, 0x2468_1357],
    ];
    for &len in &[0usize, 8, 24, 72] {
        let base_lo = make_noncanon_lane_buf(len, 4, u128::from(M31_P), 0x9900 + len as u64);
        let base_hi = make_noncanon_lane_buf(len, 4, u128::from(M31_P), 0xAA00 + len as u64);
        for &dir in &ALL_BUTTERFLY_DIRS {
            for &tw in &qm31_tws {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                butterfly_qm31_ref(&mut want_lo, &mut want_hi, dir, tw);
                if let Some(t) = v2 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::quad_mersenne31_assign_sse42(t, &mut got_lo, &mut got_hi, dir, tw);
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "qm31 assign sse42"
                    );
                }
                if let Some(t) = v3 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::quad_mersenne31_assign_avx2(t, &mut got_lo, &mut got_hi, dir, tw);
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "qm31 assign avx2");
                }
            }
        }
    }
    for &n_rows in &[0usize, 6] {
        for &row_len in &[8usize, 24, 72] {
            let total = n_rows * row_len;
            let base_lo =
                make_noncanon_lane_buf(total, 4, u128::from(M31_P), 0xBB00 + row_len as u64);
            let base_hi =
                make_noncanon_lane_buf(total, 4, u128::from(M31_P), 0xCC00 + row_len as u64);
            for &rdir in &RADIX2_DIRS {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                for (r, &tw) in qm31_tws[..n_rows].iter().enumerate() {
                    let s = r * row_len..(r + 1) * row_len;
                    butterfly_qm31_ref(
                        &mut want_lo[s.clone()],
                        &mut want_hi[s],
                        radix2_to_butterfly(rdir),
                        tw,
                    );
                }
                if let Some(t) = v2 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::quad_mersenne31_rows_sse42(
                        t,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| qm31_tws[r],
                    );
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "qm31 rows sse42");
                }
                if let Some(t) = v3 {
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::quad_mersenne31_rows_avx2(
                        t,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| qm31_tws[r],
                    );
                    assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "qm31 rows avx2");
                }
            }
        }
    }

    // Generic residue AVX2 butterflies (`u8`, `u32`, `u64`).
    let Some(t3) = v3 else {
        return;
    };
    let p8 = 101u8;
    let tws8: [u8; 4] = [0, 1, p8 - 1, 37];
    for &len in &[0usize, 1, 7, 65] {
        let base_lo = make_noncanon_lane_buf(len, 1, u128::from(p8), 0xDD01 + len as u64);
        let base_hi = make_noncanon_lane_buf(len, 1, u128::from(p8), 0xDD02 + len as u64);
        for &dir in &ALL_BUTTERFLY_DIRS {
            for &c in &tws8 {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                butterfly_mod_ref(
                    &mut want_lo,
                    &mut want_hi,
                    1,
                    u128::from(p8),
                    dir,
                    u128::from(c),
                );
                let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                butterfly::residue_u8_assign_avx2(t3, &mut got_lo, &mut got_hi, dir, c, p8);
                assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "res u8 assign");
            }
        }
    }
    for &n_rows in &[0usize, 4] {
        for &row_len in &[3usize, 65] {
            let total = n_rows * row_len;
            let base_lo = make_noncanon_lane_buf(total, 1, u128::from(p8), 0xDD11);
            let base_hi = make_noncanon_lane_buf(total, 1, u128::from(p8), 0xDD12);
            for &rdir in &RADIX2_DIRS {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                for (r, &c) in tws8[..n_rows].iter().enumerate() {
                    let s = r * row_len..(r + 1) * row_len;
                    butterfly_mod_ref(
                        &mut want_lo[s.clone()],
                        &mut want_hi[s],
                        1,
                        u128::from(p8),
                        radix2_to_butterfly(rdir),
                        u128::from(c),
                    );
                }
                let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                butterfly::residue_u8_rows_avx2(
                    t3,
                    &mut got_lo,
                    &mut got_hi,
                    row_len,
                    n_rows,
                    rdir,
                    |r| tws8[r],
                    p8,
                );
                assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi), "res u8 rows");
            }
        }
    }

    for &p32 in &[65_537u32, 1_000_000_007, 4_294_967_291] {
        let tws32: [u32; 4] = [0, 1, p32 - 1, p32 / 3];
        let shoup = |c: u32| -> u32 { ((u64::from(c) << 32) / u64::from(p32)) as u32 };
        for &len in &[0usize, 4, 12, 68] {
            let base_lo = make_noncanon_lane_buf(len, 4, u128::from(p32), 0xEE01 + u64::from(p32));
            let base_hi = make_noncanon_lane_buf(len, 4, u128::from(p32), 0xEE02 + u64::from(p32));
            for &dir in &ALL_BUTTERFLY_DIRS {
                for &c in &tws32 {
                    let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly_mod_ref(
                        &mut want_lo,
                        &mut want_hi,
                        4,
                        u128::from(p32),
                        dir,
                        u128::from(c),
                    );
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::residue_u32_assign_avx2(
                        t3,
                        &mut got_lo,
                        &mut got_hi,
                        dir,
                        c,
                        shoup(c),
                        p32,
                    );
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "res u32 assign p={p32}"
                    );
                }
            }
        }
        for &n_rows in &[0usize, 4] {
            for &row_len in &[4usize, 68] {
                let total = n_rows * row_len;
                let base_lo =
                    make_noncanon_lane_buf(total, 4, u128::from(p32), 0xEE11 + u64::from(p32));
                let base_hi =
                    make_noncanon_lane_buf(total, 4, u128::from(p32), 0xEE12 + u64::from(p32));
                for &rdir in &RADIX2_DIRS {
                    let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                    for (r, &c) in tws32[..n_rows].iter().enumerate() {
                        let s = r * row_len..(r + 1) * row_len;
                        butterfly_mod_ref(
                            &mut want_lo[s.clone()],
                            &mut want_hi[s],
                            4,
                            u128::from(p32),
                            radix2_to_butterfly(rdir),
                            u128::from(c),
                        );
                    }
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::residue_u32_rows_avx2(
                        t3,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| {
                            let c = tws32[r];
                            u64::from(c) | (u64::from(shoup(c)) << 32)
                        },
                        p32,
                    );
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "res u32 rows p={p32}"
                    );
                }
            }
        }
    }

    for &p64 in &[4_294_967_311u64, 0xFFFF_FFFF_FFFF_FFC5] {
        let tws64: [u64; 4] = [0, 1, p64 - 1, p64 / 3];
        let to_mont = |c: u64| -> u64 { ((u128::from(c) << 64) % u128::from(p64)) as u64 };
        for &len in &[0usize, 8, 24, 72] {
            let base_lo =
                make_noncanon_lane_buf(len, 8, u128::from(p64), 0xFF01u64.wrapping_add(p64));
            let base_hi =
                make_noncanon_lane_buf(len, 8, u128::from(p64), 0xFF02u64.wrapping_add(p64));
            for &dir in &ALL_BUTTERFLY_DIRS {
                for &c in &tws64 {
                    let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly_mod_ref(
                        &mut want_lo,
                        &mut want_hi,
                        8,
                        u128::from(p64),
                        dir,
                        u128::from(c),
                    );
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::residue_u64_assign_avx2(
                        t3,
                        &mut got_lo,
                        &mut got_hi,
                        dir,
                        to_mont(c),
                        p64,
                    );
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "res u64 assign p={p64}"
                    );
                }
            }
        }
        for &n_rows in &[0usize, 4] {
            for &row_len in &[8usize, 72] {
                let total = n_rows * row_len;
                let base_lo =
                    make_noncanon_lane_buf(total, 8, u128::from(p64), 0xFF11u64.wrapping_add(p64));
                let base_hi =
                    make_noncanon_lane_buf(total, 8, u128::from(p64), 0xFF12u64.wrapping_add(p64));
                for &rdir in &RADIX2_DIRS {
                    let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                    for (r, &c) in tws64[..n_rows].iter().enumerate() {
                        let s = r * row_len..(r + 1) * row_len;
                        butterfly_mod_ref(
                            &mut want_lo[s.clone()],
                            &mut want_hi[s],
                            8,
                            u128::from(p64),
                            radix2_to_butterfly(rdir),
                            u128::from(c),
                        );
                    }
                    let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                    butterfly::residue_u64_rows_avx2(
                        t3,
                        &mut got_lo,
                        &mut got_hi,
                        row_len,
                        n_rows,
                        rdir,
                        |r| to_mont(tws64[r]),
                        p64,
                    );
                    assert_eq!(
                        (&got_lo, &got_hi),
                        (&want_lo, &want_hi),
                        "res u64 rows p={p64}"
                    );
                }
            }
        }
    }
}

fn check_gf_butterfly_assign<F: FieldBuffer>(
    tws: &[Elem<F>],
    lens: &[usize],
    mut run: impl FnMut(&mut [u8], &mut [u8], ButterflyDir, Elem<F>),
) {
    for &len in lens {
        let base_lo = noise(len, 0xA100 + len as u64);
        let base_hi = noise(len, 0xA200 + len as u64);
        for &dir in &ALL_BUTTERFLY_DIRS {
            for &w in tws {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                butterfly_gf_ref::<F>(&mut want_lo, &mut want_hi, dir, w);
                let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                run(&mut got_lo, &mut got_hi, dir, w);
                assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi));
            }
        }
    }
}

fn check_gf_butterfly_rows<F: FieldBuffer>(
    tws: &[Elem<F>],
    row_lens: &[usize],
    mut run: impl FnMut(&mut [u8], &mut [u8], usize, usize, Radix2Dir),
) {
    for &n_rows in &[0usize, tws.len()] {
        for &row_len in row_lens {
            let total = n_rows * row_len;
            let base_lo = noise(total, 0xB100 + row_len as u64);
            let base_hi = noise(total, 0xB200 + row_len as u64);
            for &rdir in &RADIX2_DIRS {
                let (mut want_lo, mut want_hi) = (base_lo.clone(), base_hi.clone());
                for (r, &w) in tws[..n_rows].iter().enumerate() {
                    let s = r * row_len..(r + 1) * row_len;
                    butterfly_gf_ref::<F>(
                        &mut want_lo[s.clone()],
                        &mut want_hi[s],
                        radix2_to_butterfly(rdir),
                        w,
                    );
                }
                let (mut got_lo, mut got_hi) = (base_lo.clone(), base_hi.clone());
                run(&mut got_lo, &mut got_hi, row_len, n_rows, rdir);
                assert_eq!((&got_lo, &got_hi), (&want_lo, &want_hi));
            }
        }
    }
}

#[test]
fn proven_direct_butterfly_binary_wrappers() {
    let v2 = tier_gate::summon::<X64V2Token>();
    let v3 = tier_gate::summon::<X64V3Token>();
    let gfni = tier_gate::summon::<X64V3GfniCryptoToken>();

    let aes_tws: [Elem<Aes8>; 4] = [0u8, 1, 0x53, 0xCA].map(Elem::<Aes8>::from_raw);
    let rs_tws: [Elem<Rs8>; 4] = [0u8, 1, 0x53, 0xCA].map(Elem::<Rs8>::from_raw);
    let gf16_tws: [Elem<Rijndael16>; 4] =
        [0u16, 1, 0x0100, 0xBEEF].map(Elem::<Rijndael16>::from_raw);
    let gf32_tws: [Elem<Rijndael32>; 4] =
        [0u32, 1, 0x0001_0000, 0xCAFE_BABE].map(Elem::<Rijndael32>::from_raw);
    let gf64_tws: [Elem<Rijndael64>; 4] =
        [0u64, 1, 0x0001_0000_0000_0000, 0xDEAD_BEEF_CAFE_BABE].map(Elem::<Rijndael64>::from_raw);
    let fp16_tws: [Elem<FanPaar16>; 4] = [0u16, 1, 0x0100, 0x1234].map(Elem::<FanPaar16>::from_raw);
    let fp32_tws: [Elem<FanPaar32>; 4] =
        [0u32, 1, 0x0001_0000, 0x89AB_CDEF].map(Elem::<FanPaar32>::from_raw);
    let fp64_tws: [Elem<FanPaar64>; 4] =
        [0u64, 1, 0x0001_0000_0000_0000, 0x1234_5678_9ABC_DEF0].map(Elem::<FanPaar64>::from_raw);

    if let Some(t) = v2 {
        check_gf_butterfly_assign::<Aes8>(&aes_tws, &[0, 1, 7, 65], |lo, hi, dir, w| {
            butterfly::gf8_assign_ssse3(t, lo, hi, dir, scale_table::<Aes8>(w));
        });
        check_gf_butterfly_rows::<Aes8>(&aes_tws, &[3, 65], |lo, hi, row_len, n_rows, rdir| {
            butterfly::gf8_rows_ssse3(t, lo, hi, row_len, n_rows, rdir, |r| {
                scale_table::<Aes8>(aes_tws[r])
            });
        });
        check_gf_butterfly_assign::<Rijndael16>(&gf16_tws, &[0, 2, 6, 66], |lo, hi, dir, w| {
            let tbl = TowerTables::new(w);
            butterfly::gf16_assign_ssse3(t, lo, hi, dir, &tbl);
        });
        check_gf_butterfly_rows::<Rijndael16>(
            &gf16_tws,
            &[4, 66],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::gf16_rows_ssse3(t, lo, hi, row_len, n_rows, rdir, |r| {
                    TowerTables::new(gf16_tws[r])
                });
            },
        );
        check_gf_butterfly_assign::<FanPaar16>(&fp16_tws, &[0, 2, 6, 66], |lo, hi, dir, w| {
            let tbl = FpTowerTables::new(w);
            butterfly::fan_paar16_assign_ssse3(t, lo, hi, dir, &tbl);
        });
        check_gf_butterfly_rows::<FanPaar16>(
            &fp16_tws,
            &[4, 66],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::fan_paar16_rows_ssse3(t, lo, hi, row_len, n_rows, rdir, |r| {
                    FpTowerTables::new(fp16_tws[r])
                });
            },
        );
    }

    if let Some(t) = v3 {
        check_gf_butterfly_assign::<Aes8>(&aes_tws, &[0, 1, 7, 65], |lo, hi, dir, w| {
            butterfly::gf8_assign_avx2(t, lo, hi, dir, scale_table::<Aes8>(w));
        });
        check_gf_butterfly_rows::<Aes8>(&aes_tws, &[3, 65], |lo, hi, row_len, n_rows, rdir| {
            butterfly::gf8_rows_avx2(t, lo, hi, row_len, n_rows, rdir, |r| {
                scale_table::<Aes8>(aes_tws[r])
            });
        });
        check_gf_butterfly_assign::<Rijndael16>(&gf16_tws, &[0, 2, 6, 66], |lo, hi, dir, w| {
            let tbl = TowerTables::new(w);
            butterfly::gf16_assign_avx2(t, lo, hi, dir, &tbl);
        });
        check_gf_butterfly_rows::<Rijndael16>(
            &gf16_tws,
            &[4, 66],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::gf16_rows_avx2(t, lo, hi, row_len, n_rows, rdir, |r| {
                    TowerTables::new(gf16_tws[r])
                });
            },
        );
        check_gf_butterfly_assign::<FanPaar16>(&fp16_tws, &[0, 2, 6, 66], |lo, hi, dir, w| {
            let tbl = FpTowerTables::new(w);
            butterfly::fan_paar16_assign_avx2(t, lo, hi, dir, &tbl);
        });
        check_gf_butterfly_rows::<FanPaar16>(
            &fp16_tws,
            &[4, 66],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::fan_paar16_rows_avx2(t, lo, hi, row_len, n_rows, rdir, |r| {
                    FpTowerTables::new(fp16_tws[r])
                });
            },
        );
        check_gf_butterfly_assign::<FanPaar32>(&fp32_tws, &[0, 4, 12, 68], |lo, hi, dir, w| {
            butterfly::fan_paar32_assign_avx2(t, lo, hi, dir, w);
        });
        check_gf_butterfly_rows::<FanPaar32>(
            &fp32_tws,
            &[4, 68],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::fan_paar32_rows_avx2(t, lo, hi, row_len, n_rows, rdir, |r| fp32_tws[r]);
            },
        );
        check_gf_butterfly_assign::<FanPaar64>(&fp64_tws, &[0, 8, 24, 72], |lo, hi, dir, w| {
            butterfly::fan_paar64_assign_avx2(t, lo, hi, dir, w);
        });
        check_gf_butterfly_rows::<FanPaar64>(
            &fp64_tws,
            &[8, 72],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::fan_paar64_rows_avx2(t, lo, hi, row_len, n_rows, rdir, |r| fp64_tws[r]);
            },
        );
    }

    if let Some(t) = gfni {
        check_gf_butterfly_assign::<Aes8>(&aes_tws, &[0, 1, 7, 65], |lo, hi, dir, w| {
            butterfly::gf8_assign_gfni::<true>(t, lo, hi, dir, prepare_gf8::<Aes8>(w));
        });
        check_gf_butterfly_rows::<Aes8>(&aes_tws, &[3, 65], |lo, hi, row_len, n_rows, rdir| {
            butterfly::gf8_rows_gfni::<true>(t, lo, hi, row_len, n_rows, rdir, |r| {
                prepare_gf8::<Aes8>(aes_tws[r])
            });
        });
        check_gf_butterfly_assign::<Rs8>(&rs_tws, &[0, 1, 7, 65], |lo, hi, dir, w| {
            butterfly::gf8_assign_gfni::<false>(t, lo, hi, dir, prepare_gf8::<Rs8>(w));
        });
        check_gf_butterfly_rows::<Rs8>(&rs_tws, &[3, 65], |lo, hi, row_len, n_rows, rdir| {
            butterfly::gf8_rows_gfni::<false>(t, lo, hi, row_len, n_rows, rdir, |r| {
                prepare_gf8::<Rs8>(rs_tws[r])
            });
        });
        check_gf_butterfly_assign::<Rijndael16>(&gf16_tws, &[0, 2, 6, 66], |lo, hi, dir, w| {
            butterfly::gf16_assign_gfni(t, lo, hi, dir, TowerCoeff::new(w));
        });
        check_gf_butterfly_rows::<Rijndael16>(
            &gf16_tws,
            &[4, 66],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::gf16_rows_gfni(t, lo, hi, row_len, n_rows, rdir, |r| {
                    TowerCoeff::new(gf16_tws[r])
                });
            },
        );
        check_gf_butterfly_assign::<Rijndael32>(&gf32_tws, &[0, 4, 12, 68], |lo, hi, dir, w| {
            butterfly::gf32_assign_gfni(t, lo, hi, dir, w, gf32_tiles_raw(w.to_raw()));
        });
        check_gf_butterfly_rows::<Rijndael32>(
            &gf32_tws,
            &[4, 68],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::gf32_rows_gfni(t, lo, hi, row_len, n_rows, rdir, |r| gf32_tws[r]);
            },
        );
        check_gf_butterfly_assign::<Rijndael64>(&gf64_tws, &[0, 8, 24, 72], |lo, hi, dir, w| {
            butterfly::gf64_assign_gfni(t, lo, hi, dir, w, gf64_tiles_raw(w.to_raw()));
        });
        check_gf_butterfly_rows::<Rijndael64>(
            &gf64_tws,
            &[8, 72],
            |lo, hi, row_len, n_rows, rdir| {
                butterfly::gf64_rows_gfni(t, lo, hi, row_len, n_rows, rdir, |r| gf64_tws[r]);
            },
        );
    }
}

#[test]
fn proven_x86_coeffs_traits_and_prepared_helpers() {
    // GF(2^8) Prepared constructors & x86::gf8::Coeffs.
    let zero = Prepared::zero();
    assert!(zero.is_zero());
    assert_eq!(zero.byte(), 0);
    let fp0 = Prepared::fan_paar(0);
    let fp53 = Prepared::fan_paar(0x53);
    assert!(fp0.is_zero());
    assert!(!fp53.is_zero());
    assert_eq!(fp53.byte(), 0x53);
    let arr8: [Prepared; 3] = [
        Prepared::zero(),
        prepare_gf8::<Aes8>(Elem::<Aes8>::from_raw(1)),
        prepare_gf8::<Aes8>(Elem::<Aes8>::from_raw(0x53)),
    ];
    let slice8: &[Prepared] = &arr8;
    let vec8: Vec<Prepared> = arr8.to_vec();
    for src in [slice8, &arr8[..], &vec8[..]] {
        assert_eq!(x86::gf8::Coeffs::count(src), 3);
        for (i, &p) in arr8.iter().enumerate() {
            assert_eq!(x86::gf8::Coeffs::byte(src, i), p.byte());
            assert_eq!(x86::gf8::Coeffs::affine(src, i), p.affine);
            assert_eq!(x86::gf8::Coeffs::table(src, i).coeff, p.byte());
            assert_eq!(x86::gf8::Coeffs::resolved(src, i).byte(), p.byte());
        }
    }
    assert_eq!(x86::gf8::Coeffs::count(&arr8), 3);
    assert_eq!(x86::gf8::Coeffs::byte(&arr8, 2), 0x53);
    assert_eq!(x86::gf8::Coeffs::count(&vec8), 3);
    assert_eq!(x86::gf8::Coeffs::byte(&vec8, 1), 1);

    // GF(2^16) x86::gf16::Coeffs on [u16], [u16; N], [Elem], [TowerCoeff], [TowerTables], Vec<_>.
    let raw16: [u16; 3] = [0, 1, 0x1234];
    let elems16: [Elem<Rijndael16>; 3] = raw16.map(Elem::<Rijndael16>::from_raw);
    let tcoeffs: [TowerCoeff; 3] = raw16.map(TowerCoeff::from_raw);
    let ttables: [TowerTables; 3] = raw16.map(TowerTables::from_raw);
    fn check_gf16<C: x86::gf16::Coeffs + ?Sized>(c: &C, raw16: &[u16]) {
        assert_eq!(c.count(), 3);
        for (i, &r) in raw16.iter().enumerate() {
            let want_c = TowerCoeff::from_raw(r);
            let want_t = TowerTables::from_raw(r);
            let got_c = c.compact(i);
            let got_t = c.resolved(i);
            assert_eq!(
                (got_c.same, got_c.cross, got_c.coeff),
                (want_c.same, want_c.cross, want_c.coeff)
            );
            assert_eq!(got_t.coeff, want_t.coeff);
        }
    }
    check_gf16(&raw16, &raw16);
    check_gf16(&raw16[..], &raw16);
    check_gf16(&raw16.to_vec(), &raw16);
    check_gf16(&elems16[..], &raw16);
    check_gf16(&elems16.to_vec(), &raw16);
    check_gf16(&tcoeffs[..], &raw16);
    check_gf16(&tcoeffs.to_vec(), &raw16);
    check_gf16(&ttables[..], &raw16);
    check_gf16(&ttables.to_vec(), &raw16);

    // Mersenne31 & Goldilocks Coeffs.
    let raw31: [u32; 3] = [0, 1, 0x1234_5678];
    let el31: [Elem<Mersenne31>; 3] = raw31.map(Elem::<Mersenne31>::from_raw);
    fn check_m31<C: x86::mersenne31::Coeffs + ?Sized>(c: &C, raw31: &[u32]) {
        assert_eq!(c.count(), 3);
        for (i, &w) in raw31.iter().enumerate() {
            assert_eq!(c.coeff(i), w);
        }
    }
    check_m31(&raw31, &raw31);
    check_m31(&raw31[..], &raw31);
    check_m31(&raw31.to_vec(), &raw31);
    check_m31(&el31[..], &raw31);
    check_m31(&el31.to_vec(), &raw31);

    let raw64: [u64; 3] = [0, 1, 0x1234_5678_9ABC_DEF0];
    let el64: [Elem<Goldilocks>; 3] = raw64.map(Elem::<Goldilocks>::from_raw);
    fn check_gld<C: x86::goldilocks::Coeffs + ?Sized>(c: &C, raw64: &[u64]) {
        assert_eq!(c.count(), 3);
        for (i, &w) in raw64.iter().enumerate() {
            assert_eq!(c.coeff(i), w);
        }
    }
    check_gld(&raw64, &raw64);
    check_gld(&raw64[..], &raw64);
    check_gld(&raw64.to_vec(), &raw64);
    check_gld(&el64[..], &raw64);
    check_gld(&el64.to_vec(), &raw64);
}

#[test]
fn proven_x86_kernel_degenerate_edges_and_gf8_column_blocks() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let v2 = tier_gate::summon::<X64V2Token>();
    let v3 = tier_gate::summon::<X64V3Token>();
    let gfni = tier_gate::summon::<X64V3GfniCryptoToken>();

    // Mersenne31, Goldilocks, QuadMersenne31 degenerate & edge paths.
    for &len in &[0usize, 4, 68] {
        let a = make_noncanon_lane_buf(len, 4, u128::from(M31_P), 0x1111 + len as u64);
        let b = make_noncanon_lane_buf(len, 4, u128::from(M31_P), 0x2222 + len as u64);
        let mut canon_a = a.clone();
        for c in canon_a.chunks_exact_mut(4) {
            encode_u128_le(c, decode_u128_le(c) % u128::from(M31_P));
        }
        let mut canon_b = b.clone();
        for c in canon_b.chunks_exact_mut(4) {
            encode_u128_le(c, decode_u128_le(c) % u128::from(M31_P));
        }
        let mut alt_a = a.clone();
        if len >= 4 {
            // Differ at last lane (covers tail early-exit).
            let off = len - 4;
            let v = (decode_u128_le(&alt_a[off..]) + 1) % u128::from(M31_P);
            encode_u128_le(&mut alt_a[off..], v);
        }
        let zeros_p: Vec<u8> = (0..len / 4)
            .flat_map(|i| if i % 2 == 0 { 0u32 } else { M31_P }.to_le_bytes())
            .collect();

        for &coeff in &[0u32, 1, M31_P - 1] {
            let e_c = Elem::<Mersenne31>::from_raw(coeff);
            let mut want_add = canon_a.clone();
            scalar_mul_add::<Mersenne31>(&mut want_add, e_c, &canon_b);
            let mut want_assign = canon_a.clone();
            scalar_mul_assign::<Mersenne31>(&mut want_assign, e_c);
            let mut want_into = vec![0u8; len];
            scalar_mul_add::<Mersenne31>(&mut want_into, e_c, &canon_b);
            if let Some(t) = v2 {
                let mut g = canon_a.clone();
                x86::mersenne31::mul_add_sse42(t, &mut g, coeff, &canon_b);
                assert_eq!(g, want_add);
                let mut g2 = canon_a.clone();
                x86::mersenne31::mul_assign_sse42(t, &mut g2, coeff);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0xAAu8; len];
                x86::mersenne31::mul_into_sse42(t, &mut g3, coeff, &canon_b);
                assert_eq!(g3, want_into);
            }
            if let Some(t) = v3 {
                let mut g = canon_a.clone();
                x86::mersenne31::mul_add_avx2(t, &mut g, coeff, &canon_b);
                assert_eq!(g, want_add);
                let mut g2 = canon_a.clone();
                x86::mersenne31::mul_assign_avx2(t, &mut g2, coeff);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0xAAu8; len];
                x86::mersenne31::mul_into_avx2(t, &mut g3, coeff, &canon_b);
                assert_eq!(g3, want_into);
            }
        }
        if let Some(t) = v2 {
            assert!(x86::mersenne31::is_zero_sse42(t, &zeros_p));
            assert!(x86::mersenne31::is_equal_sse42(t, &a, &canon_a));
            assert_eq!(x86::mersenne31::is_equal_sse42(t, &a, &alt_a), len == 0);
            let mut c = a.clone();
            x86::mersenne31::canonicalize_assign_sse42(t, &mut c);
            assert_eq!(c, canon_a);
        }
        if let Some(t) = v3 {
            assert!(x86::mersenne31::is_zero_avx2(t, &zeros_p));
            assert!(x86::mersenne31::is_equal_avx2(t, &a, &canon_a));
            assert_eq!(x86::mersenne31::is_equal_avx2(t, &a, &alt_a), len == 0);
            let mut c = a.clone();
            x86::mersenne31::canonicalize_assign_avx2(t, &mut c);
            assert_eq!(c, canon_a);
            // Gather & Matrix edges.
            let mut g_keep = a.clone();
            x86::mersenne31::mul_add_gather_avx2(t, &mut g_keep, &[] as &[u32], &[]);
            assert_eq!(g_keep, a);
            let mut g_zero = a.clone();
            x86::mersenne31::mul_into_gather_avx2(t, &mut g_zero, &[] as &[u32], &[]);
            assert_eq!(g_zero, vec![0u8; len]);
            let empty_mat = FlatMatrix::<u32> {
                coefficients: &[],
                nrows: 7,
                sources: &[],
            };
            let mut m7 = vec![0x55u8; 7 * len];
            x86::mersenne31::mul_add_matrix_avx2(t, &mut m7, len, 7, &empty_mat);
            assert!(m7.iter().all(|&x| x == 0x55));
            x86::mersenne31::mul_into_matrix_avx2(t, &mut m7, len, 7, &empty_mat);
            assert!(m7.iter().all(|&x| x == 0));
            let c7 = [0u32, 1, 0, 1, 0, 1, 0];
            let mat7 = FlatMatrix {
                coefficients: &c7,
                nrows: 7,
                sources: &[&b[..]],
            };
            let mut r7: Vec<Vec<u8>> = (0..7).map(|_| a.clone()).collect();
            let mut r7_refs: Vec<&mut [u8]> = r7.iter_mut().map(Vec::as_mut_slice).collect();
            x86::mersenne31::mul_into_matrix_rows_avx2(t, &mut r7_refs, &mat7);
            for (row, &ci) in r7.iter().zip(&c7) {
                let mut w = vec![0u8; len];
                scalar_mul_add::<Mersenne31>(&mut w, Elem::<Mersenne31>::from_raw(ci), &b);
                assert_eq!(row, &w);
            }
            let zero_mat = FlatMatrix {
                coefficients: &[0u32; 7],
                nrows: 0,
                sources: &[&b[..]],
            };
            let mut empty_dst: [&mut [u8]; 0] = [];
            x86::mersenne31::mul_add_matrix_avx2(t, &mut [], len, 0, &zero_mat);
            x86::mersenne31::mul_add_matrix_rows_avx2(t, &mut empty_dst, &zero_mat);
            x86::mersenne31::mul_into_matrix_rows_avx2(t, &mut empty_dst, &zero_mat);
        }
    }

    for &len in &[0usize, 8, 72] {
        let a = make_noncanon_lane_buf(len, 8, u128::from(GLD_P), 0x3333 + len as u64);
        let b = make_noncanon_lane_buf(len, 8, u128::from(GLD_P), 0x4444 + len as u64);
        let mut canon_a = a.clone();
        for c in canon_a.chunks_exact_mut(8) {
            encode_u128_le(c, decode_u128_le(c) % u128::from(GLD_P));
        }
        let mut canon_b = b.clone();
        for c in canon_b.chunks_exact_mut(8) {
            encode_u128_le(c, decode_u128_le(c) % u128::from(GLD_P));
        }
        let zeros_p: Vec<u8> = (0..len / 8)
            .flat_map(|i| if i % 2 == 0 { 0u64 } else { GLD_P }.to_le_bytes())
            .collect();
        for &coeff in &[0u64, 1, GLD_P - 1] {
            let e_c = Elem::<Goldilocks>::from_raw(coeff);
            let mut want_add = canon_a.clone();
            scalar_mul_add::<Goldilocks>(&mut want_add, e_c, &canon_b);
            if let Some(t) = v2 {
                let mut g = canon_a.clone();
                x86::goldilocks::mul_add_sse42(t, &mut g, coeff, &canon_b);
                assert_eq!(g, want_add);
            }
            if let Some(t) = v3 {
                let mut g = canon_a.clone();
                x86::goldilocks::mul_add_avx2(t, &mut g, coeff, &canon_b);
                assert_eq!(g, want_add);
            }
        }
        if let Some(t) = v2 {
            assert!(x86::goldilocks::is_zero_sse42(t, &zeros_p));
            assert!(x86::goldilocks::is_equal_sse42(t, &a, &canon_a));
            let mut c = a.clone();
            x86::goldilocks::canonicalize_assign_sse42(t, &mut c);
            assert_eq!(c, canon_a);
        }
        if let Some(t) = v3 {
            assert!(x86::goldilocks::is_zero_avx2(t, &zeros_p));
            assert!(x86::goldilocks::is_equal_avx2(t, &a, &canon_a));
            let mut g_keep = a.clone();
            x86::goldilocks::mul_add_gather_avx2(t, &mut g_keep, &[] as &[u64], &[]);
            assert_eq!(g_keep, a);
            let mut g_zero = a.clone();
            x86::goldilocks::mul_into_gather_avx2(t, &mut g_zero, &[] as &[u64], &[]);
            assert_eq!(g_zero, vec![0u8; len]);
            let empty_mat = FlatMatrix::<u64> {
                coefficients: &[],
                nrows: 7,
                sources: &[],
            };
            let mut m7 = vec![0x66u8; 7 * len];
            x86::goldilocks::mul_add_matrix_avx2(t, &mut m7, len, 7, &empty_mat);
            assert!(m7.iter().all(|&x| x == 0x66));
            x86::goldilocks::mul_into_matrix_avx2(t, &mut m7, len, 7, &empty_mat);
            assert!(m7.iter().all(|&x| x == 0));
            let mut empty_dst: [&mut [u8]; 0] = [];
            x86::goldilocks::mul_add_matrix_avx2(t, &mut [], len, 0, &empty_mat);
            x86::goldilocks::mul_add_matrix_rows_avx2(t, &mut empty_dst, &empty_mat);
            x86::goldilocks::mul_into_matrix_rows_avx2(t, &mut empty_dst, &empty_mat);
        }

        // QuadMersenne31 degenerate & edge paths.
        let mut qcanon_a = a.clone();
        for c in qcanon_a.chunks_exact_mut(8) {
            encode_pair(c, decode_pair(c));
        }
        let mut qcanon_b = b.clone();
        for c in qcanon_b.chunks_exact_mut(8) {
            encode_pair(c, decode_pair(c));
        }
        let qzeros_p: Vec<u8> = (0..len / 4)
            .flat_map(|i| if i % 2 == 0 { 0u32 } else { M31_P }.to_le_bytes())
            .collect();
        for &coeff in &[[0u32, 0], [1, 0], [M31_P - 1, 0], [0, 1]] {
            let e_c = Elem::<QuadMersenne31>::from_raw(coeff);
            let mut want_add = qcanon_a.clone();
            scalar_mul_add::<QuadMersenne31>(&mut want_add, e_c, &qcanon_b);
            let mut want_assign = qcanon_a.clone();
            scalar_mul_assign::<QuadMersenne31>(&mut want_assign, e_c);
            let mut want_into = vec![0u8; len];
            scalar_mul_add::<QuadMersenne31>(&mut want_into, e_c, &qcanon_b);
            if let Some(t) = v2 {
                let mut g1 = qcanon_a.clone();
                x86::quad_mersenne31::mul_add_sse42(t, &mut g1, coeff, &qcanon_b);
                assert_eq!(g1, want_add);
                let mut g2 = qcanon_a.clone();
                x86::quad_mersenne31::mul_assign_sse42(t, &mut g2, coeff);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0xAAu8; len];
                x86::quad_mersenne31::mul_into_sse42(t, &mut g3, coeff, &qcanon_b);
                assert_eq!(g3, want_into);
            }
            if let Some(t) = v3 {
                let mut g1 = qcanon_a.clone();
                x86::quad_mersenne31::mul_add_avx2(t, &mut g1, coeff, &qcanon_b);
                assert_eq!(g1, want_add);
                let mut g2 = qcanon_a.clone();
                x86::quad_mersenne31::mul_assign_avx2(t, &mut g2, coeff);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0xAAu8; len];
                x86::quad_mersenne31::mul_into_avx2(t, &mut g3, coeff, &qcanon_b);
                assert_eq!(g3, want_into);
            }
        }
        if let Some(t) = v2 {
            assert!(x86::quad_mersenne31::is_zero_sse42(t, &qzeros_p));
            assert!(x86::quad_mersenne31::is_equal_sse42(t, &a, &qcanon_a));
            let mut c = a.clone();
            x86::quad_mersenne31::canonicalize_assign_sse42(t, &mut c);
            assert_eq!(c, qcanon_a);
        }
        if let Some(t) = v3 {
            assert!(x86::quad_mersenne31::is_zero_avx2(t, &qzeros_p));
            assert!(x86::quad_mersenne31::is_equal_avx2(t, &a, &qcanon_a));
            let mut c = a.clone();
            x86::quad_mersenne31::canonicalize_assign_avx2(t, &mut c);
            assert_eq!(c, qcanon_a);
        }
    }

    // GF16 degenerate & edge paths + `check_terms` panic validation.
    for &len in &[0usize, 2, 66] {
        let a = noise(len, 0x5555 + len as u64);
        let b = noise(len, 0x6666 + len as u64);
        for &raw in &[0u16, 1] {
            let tt = TowerTables::from_raw(raw);
            let tc = TowerCoeff::from_raw(raw);
            let ec = Elem::<Gf16>::from_raw(raw);
            let mut want_add = a.clone();
            gf16_ref(&mut want_add, ec, &b);
            let mut want_assign = a.clone();
            scalar_mul_assign::<Gf16>(&mut want_assign, ec);
            let mut want_into = vec![0u8; len];
            gf16_ref(&mut want_into, ec, &b);
            if let Some(t) = v2 {
                let mut g1 = a.clone();
                x86::gf16::mul_add_ssse3(t, &mut g1, &tt, &b);
                assert_eq!(g1, want_add);
                let mut g2 = a.clone();
                x86::gf16::mul_assign_ssse3(t, &mut g2, &tt);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0x99u8; len];
                x86::gf16::mul_into_ssse3(t, &mut g3, &tt, &b);
                assert_eq!(g3, want_into);
            }
            if let Some(t) = v3 {
                let mut g1 = a.clone();
                x86::gf16::mul_add_avx2(t, &mut g1, &tt, &b);
                assert_eq!(g1, want_add);
                let mut g2 = a.clone();
                x86::gf16::mul_assign_avx2(t, &mut g2, &tt);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0x99u8; len];
                x86::gf16::mul_into_avx2(t, &mut g3, &tt, &b);
                assert_eq!(g3, want_into);
            }
            if let Some(t) = gfni {
                let mut g1 = a.clone();
                x86::gf16::mul_add_gfni(t, &mut g1, tc, &b);
                assert_eq!(g1, want_add);
                let mut g2 = a.clone();
                x86::gf16::mul_assign_gfni(t, &mut g2, tc);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0x99u8; len];
                x86::gf16::mul_into_gfni(t, &mut g3, tc, &b);
                assert_eq!(g3, want_into);
            }
        }
        let zc16 = [0u16; 7];
        let zero_src16 = vec![0xAAu8; 7 * len];
        if let Some(t) = v2 {
            let mut dst = a.clone();
            x86::gf16::mul_add_scatter_ssse3(t, &mut [], len, &[] as &[u16], &b);
            x86::gf16::mul_add_gather_ssse3(t, &mut dst, &[] as &[u16], &[]);
            assert_eq!(dst, a);
            let empty_t: [(&[TowerTables], &[u8]); 0] = [];
            let mut m = vec![0x33u8; 7 * len];
            x86::gf16::mul_add_matrix_ssse3(t, &mut m, len, 7, &empty_t);
            assert!(m.iter().all(|&x| x == 0x33));
            let m0 = FlatMatrix::<TowerTables> {
                coefficients: &[],
                nrows: 7,
                sources: &[],
            };
            x86::gf16::mul_into_matrix_ssse3_with(t, &mut m, len, 7, &m0);
            assert!(m.iter().all(|&x| x == 0));
            let offs: Vec<usize> = (0..7).map(|r| r * len).collect();
            let mut ms = zero_src16.clone();
            let zmat = FlatMatrix {
                coefficients: &zc16.map(TowerTables::from_raw),
                nrows: 7,
                sources: &[&b[..]],
            };
            x86::gf16::mul_add_matrix_at_ssse3_with(t, &mut ms, len, &offs[..], &zmat);
            assert_eq!(ms, zero_src16);
            x86::gf16::mul_into_matrix_at_ssse3_with(t, &mut ms, len, &offs[..], &zmat);
            assert!(ms.iter().all(|&x| x == 0));
            x86::gf16::mul_add_matrix_ssse3_with(t, &mut [], len, 0, &m0);
        }
        if let Some(t) = v3 {
            x86::gf16::mul_add_scatter_avx2(t, &mut [], len, &[] as &[u16], &b);
            let m0 = FlatMatrix::<TowerTables> {
                coefficients: &[],
                nrows: 7,
                sources: &[],
            };
            let mut m = vec![0x44u8; 7 * len];
            x86::gf16::mul_add_matrix_avx2_with(t, &mut m, len, 7, &m0);
            assert!(m.iter().all(|&x| x == 0x44));
            x86::gf16::mul_into_matrix_avx2_with(t, &mut m, len, 7, &m0);
            assert!(m.iter().all(|&x| x == 0));
            let offs: Vec<usize> = (0..7).map(|r| r * len).collect();
            x86::gf16::mul_add_matrix_at_avx2_with(t, &mut m, len, &offs[..], &m0);
            x86::gf16::mul_into_matrix_at_avx2_with(t, &mut m, len, &offs[..], &m0);
            x86::gf16::mul_add_matrix_avx2_with(t, &mut [], len, 0, &m0);
        }
        if let Some(t) = gfni {
            let empty_t: [(&[TowerCoeff], &[u8]); 0] = [];
            let mut m = vec![0x77u8; 7 * len];
            x86::gf16::mul_add_matrix_gfni(t, &mut m, len, 7, &empty_t);
            assert!(m.iter().all(|&x| x == 0x77));
            let m0 = FlatMatrix::<TowerCoeff> {
                coefficients: &[],
                nrows: 7,
                sources: &[],
            };
            x86::gf16::mul_into_matrix_gfni_with(t, &mut m, len, 7, &m0);
            assert!(m.iter().all(|&x| x == 0));
            let offs: Vec<usize> = (0..7).map(|r| r * len).collect();
            let zmat = FlatMatrix {
                coefficients: &zc16.map(TowerCoeff::from_raw),
                nrows: 7,
                sources: &[&b[..]],
            };
            x86::gf16::mul_add_matrix_at_gfni_with(t, &mut m, len, &offs[..], &zmat);
            assert!(m.iter().all(|&x| x == 0));
            x86::gf16::mul_into_matrix_at_gfni_with(t, &mut m, len, &offs[..], &zmat);
            let mut empty_dst: [&mut [u8]; 0] = [];
            x86::gf16::mul_add_matrix_rows_gfni_with(t, &mut empty_dst, &m0);
            x86::gf16::mul_into_matrix_rows_gfni_with(t, &mut empty_dst, &m0);
            let mut rows7: Vec<Vec<u8>> = (0..7).map(|_| zero_src16[..len].to_vec()).collect();
            let mut r7_refs: Vec<&mut [u8]> = rows7.iter_mut().map(Vec::as_mut_slice).collect();
            x86::gf16::mul_into_matrix_rows_gfni_with(t, &mut r7_refs, &zmat);
            assert!(rows7.iter().flatten().all(|&x| x == 0));
        }
    }

    let t1 = TowerTables::from_raw(1);
    let t2 = TowerTables::from_raw(2);
    if let Some(t) = v2 {
        let mut rows = vec![0u8; 8];
        let bad_coeff: [(&[TowerTables], &[u8]); 1] = [(&[t1], &[0u8; 4])];
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                x86::gf16::mul_add_matrix_ssse3(t, &mut rows, 4, 2, &bad_coeff);
            }))
            .is_err()
        );
        let bad_src: [(&[TowerTables], &[u8]); 1] = [(&[t1, t2], &[0u8; 2])];
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                x86::gf16::mul_add_matrix_ssse3(t, &mut rows, 4, 2, &bad_src);
            }))
            .is_err()
        );
    }
    let c1 = TowerCoeff::from_raw(1);
    let c2 = TowerCoeff::from_raw(2);
    if let Some(t) = gfni {
        let mut rows = vec![0u8; 8];
        let bad_coeff: [(&[TowerCoeff], &[u8]); 1] = [(&[c1], &[0u8; 4])];
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                x86::gf16::mul_add_matrix_gfni(t, &mut rows, 4, 2, &bad_coeff);
            }))
            .is_err()
        );
        let bad_src: [(&[TowerCoeff], &[u8]); 1] = [(&[c1, c2], &[0u8; 2])];
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                x86::gf16::mul_add_matrix_gfni(t, &mut rows, 4, 2, &bad_src);
            }))
            .is_err()
        );
    }

    // GF(2^8) degenerate & edge paths.
    for &len in &[0usize, 1, 65] {
        let a = noise(len, 0x7777 + len as u64);
        let b = noise(len, 0x8888 + len as u64);
        for &raw in &[0u8, 1] {
            let ec = Elem::<Aes8>::from_raw(raw);
            let tbl = scale_table::<Aes8>(ec);
            let prep = prepare_gf8::<Aes8>(ec);
            let mut want_add = a.clone();
            gf8_ref::<Aes8>(&mut want_add, ec, &b);
            let mut want_assign = a.clone();
            scalar_mul_assign::<Aes8>(&mut want_assign, ec);
            let mut want_into = vec![0u8; len];
            gf8_ref::<Aes8>(&mut want_into, ec, &b);
            if let Some(t) = v2 {
                let mut g1 = a.clone();
                x86::gf8::mul_add_ssse3(t, &mut g1, tbl, &b);
                assert_eq!(g1, want_add);
                let mut g2 = a.clone();
                x86::gf8::mul_assign_ssse3(t, &mut g2, tbl);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0x99u8; len];
                x86::gf8::mul_into_ssse3(t, &mut g3, tbl, &b);
                assert_eq!(g3, want_into);
            }
            if let Some(t) = v3 {
                let mut g1 = a.clone();
                x86::gf8::mul_add_avx2(t, &mut g1, tbl, &b);
                assert_eq!(g1, want_add);
                let mut g2 = a.clone();
                x86::gf8::mul_assign_avx2(t, &mut g2, tbl);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0x99u8; len];
                x86::gf8::mul_into_avx2(t, &mut g3, tbl, &b);
                assert_eq!(g3, want_into);
            }
            if let Some(t) = gfni {
                let mut g1 = a.clone();
                x86::gf8::mul_add_gfni::<true>(t, &mut g1, prep, &b);
                assert_eq!(g1, want_add);
                let mut g2 = a.clone();
                x86::gf8::mul_assign_gfni::<true>(t, &mut g2, prep);
                assert_eq!(g2, want_assign);
                let mut g3 = vec![0x99u8; len];
                x86::gf8::mul_into_gfni::<true>(t, &mut g3, prep, &b);
                assert_eq!(g3, want_into);
            }
        }
        let zprep = [Prepared::zero(); 7];
        let zmat = FlatMatrix {
            coefficients: &zprep,
            nrows: 7,
            sources: &[&b[..]],
        };
        let empty_mat = FlatMatrix::<Prepared> {
            coefficients: &[],
            nrows: 7,
            sources: &[],
        };
        let offs: Vec<usize> = (0..7).map(|r| r * len).collect();
        if let Some(t) = v2 {
            let mut m = vec![0x22u8; 7 * len];
            x86::gf8::mul_add_matrix_ssse3_with(t, &mut m, len, 7, &empty_mat);
            assert!(m.iter().all(|&x| x == 0x22));
            x86::gf8::mul_into_matrix_ssse3_with(t, &mut m, len, 7, &zmat);
            assert!(m.iter().all(|&x| x == 0));
            let mut ms = vec![0x33u8; 7 * len];
            x86::gf8::mul_add_matrix_at_ssse3_with(t, &mut ms, len, &offs[..], &zmat);
            assert!(ms.iter().all(|&x| x == 0x33));
            x86::gf8::mul_into_matrix_at_ssse3_with(t, &mut ms, len, &offs[..], &empty_mat);
            assert!(ms.iter().all(|&x| x == 0));
        }
        if let Some(t) = v3 {
            let mut m = vec![0x22u8; 7 * len];
            x86::gf8::mul_add_matrix_avx2_with(t, &mut m, len, 7, &empty_mat);
            assert!(m.iter().all(|&x| x == 0x22));
            x86::gf8::mul_into_matrix_avx2_with(t, &mut m, len, 7, &zmat);
            assert!(m.iter().all(|&x| x == 0));
            let mut ms = vec![0x33u8; 7 * len];
            x86::gf8::mul_add_matrix_at_avx2_with(t, &mut ms, len, &offs[..], &zmat);
            assert!(ms.iter().all(|&x| x == 0x33));
            x86::gf8::mul_into_matrix_at_avx2_with(t, &mut ms, len, &offs[..], &empty_mat);
            assert!(ms.iter().all(|&x| x == 0));
        }
        if let Some(t) = gfni {
            let mut m = vec![0x44u8; 7 * len];
            x86::gf8::mul_add_matrix_gfni_with::<true, _>(t, &mut m, len, 7, &empty_mat);
            assert!(m.iter().all(|&x| x == 0x44));
            x86::gf8::mul_into_matrix_gfni_with::<true, _>(t, &mut m, len, 7, &zmat);
            assert!(m.iter().all(|&x| x == 0));
            let mut ms = vec![0x55u8; 7 * len];
            x86::gf8::mul_add_matrix_at_gfni_with::<false, _, _>(t, &mut ms, len, &offs[..], &zmat);
            assert!(ms.iter().all(|&x| x == 0x55));
            x86::gf8::mul_into_matrix_at_gfni_with::<false, _, _>(
                t,
                &mut ms,
                len,
                &offs[..],
                &empty_mat,
            );
            assert!(ms.iter().all(|&x| x == 0));
            let mut empty_dst: [&mut [u8]; 0] = [];
            x86::gf8::mul_add_matrix_rows_gfni_with::<true, _>(t, &mut empty_dst, &empty_mat);
            x86::gf8::mul_into_matrix_rows_gfni_with::<false, _>(t, &mut empty_dst, &empty_mat);
        }
    }

    // Large column-blocked (`row_len = 8320 > 2 * 4096`) and prefetch / three-lane paths.
    #[cfg(not(miri))]
    {
        const BIG_ROW_LEN: usize = 8320;
        for &nrows in &[3usize, 5] {
            for &(nterms, seed_base) in &[(3usize, 0x9100u64), (6, 0x9200), (33, 0x9300)] {
                let srcs: Vec<Vec<u8>> = (0..nterms)
                    .map(|t_idx| noise(BIG_ROW_LEN, seed_base + t_idx as u64))
                    .collect();
                let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                let init: Vec<Vec<u8>> = (0..nrows)
                    .map(|r| noise(BIG_ROW_LEN, seed_base + 0x40 + r as u64))
                    .collect();

                let raw_coeffs: Vec<u8> = (0..nterms * nrows)
                    .map(|idx| (((idx * 37 + 11) % 255) + 1) as u8)
                    .collect();

                let prepare_case = |is_native: bool| {
                    let mut want_add = init.clone();
                    let mut want_into = vec![vec![0u8; BIG_ROW_LEN]; nrows];
                    for term in 0..nterms {
                        for row in 0..nrows {
                            let raw = raw_coeffs[term * nrows + row];
                            if is_native {
                                gf8_ref::<Aes8>(
                                    &mut want_add[row],
                                    Elem::<Aes8>::from_raw(raw),
                                    &srcs[term],
                                );
                                gf8_ref::<Aes8>(
                                    &mut want_into[row],
                                    Elem::<Aes8>::from_raw(raw),
                                    &srcs[term],
                                );
                            } else {
                                gf8_ref::<Rs8>(
                                    &mut want_add[row],
                                    Elem::<Rs8>::from_raw(raw),
                                    &srcs[term],
                                );
                                gf8_ref::<Rs8>(
                                    &mut want_into[row],
                                    Elem::<Rs8>::from_raw(raw),
                                    &srcs[term],
                                );
                            }
                        }
                    }
                    let want_add_flat: Vec<u8> = want_add.iter().flatten().copied().collect();
                    let want_into_flat: Vec<u8> = want_into.iter().flatten().copied().collect();
                    let prep_vec: Vec<Prepared> = raw_coeffs
                        .iter()
                        .map(|&raw| {
                            if is_native {
                                prepare_gf8::<Aes8>(Elem::<Aes8>::from_raw(raw))
                            } else {
                                prepare_gf8::<Rs8>(Elem::<Rs8>::from_raw(raw))
                            }
                        })
                        .collect();
                    (prep_vec, want_add, want_into, want_add_flat, want_into_flat)
                };

                if nterms == 3 {
                    let (prep_vec, _wa, _wi, want_add_flat, want_into_flat) = prepare_case(true);
                    let mat = FlatMatrix {
                        coefficients: &prep_vec,
                        nrows,
                        sources: &src_refs,
                    };
                    if let Some(t) = v2 {
                        let mut got_add: Vec<u8> = init.iter().flatten().copied().collect();
                        x86::gf8::mul_add_matrix_ssse3_with(
                            t,
                            &mut got_add,
                            BIG_ROW_LEN,
                            nrows,
                            &mat,
                        );
                        assert_eq!(got_add, want_add_flat);
                        let mut got_into = vec![0x5Au8; nrows * BIG_ROW_LEN];
                        x86::gf8::mul_into_matrix_ssse3_with(
                            t,
                            &mut got_into,
                            BIG_ROW_LEN,
                            nrows,
                            &mat,
                        );
                        assert_eq!(got_into, want_into_flat);
                    }
                    if let Some(t) = v3 {
                        let mut got_add: Vec<u8> = init.iter().flatten().copied().collect();
                        x86::gf8::mul_add_matrix_avx2_with(
                            t,
                            &mut got_add,
                            BIG_ROW_LEN,
                            nrows,
                            &mat,
                        );
                        assert_eq!(got_add, want_add_flat);
                        let mut got_into = vec![0x5Au8; nrows * BIG_ROW_LEN];
                        x86::gf8::mul_into_matrix_avx2_with(
                            t,
                            &mut got_into,
                            BIG_ROW_LEN,
                            nrows,
                            &mat,
                        );
                        assert_eq!(got_into, want_into_flat);
                    }
                } else if let Some(t) = gfni {
                    let gap = 64usize;
                    let stride = BIG_ROW_LEN + gap;
                    let offs: Vec<usize> = (0..nrows).map(|r| r * stride).collect();
                    let mut init_scat = vec![0xC3u8; nrows * stride];
                    for (r, row) in init.iter().enumerate() {
                        init_scat[offs[r]..offs[r] + BIG_ROW_LEN].copy_from_slice(row);
                    }

                    for is_native in [true, false] {
                        let (prep_vec, want_add, want_into, want_add_flat, want_into_flat) =
                            prepare_case(is_native);
                        let mat = FlatMatrix {
                            coefficients: &prep_vec,
                            nrows,
                            sources: &src_refs,
                        };
                        let mut got_add: Vec<u8> = init.iter().flatten().copied().collect();
                        let mut got_into = vec![0x5Au8; nrows * BIG_ROW_LEN];
                        let mut got_scat_add = init_scat.clone();
                        let mut got_scat_into = vec![0x5Au8; nrows * stride];
                        let mut got_rows_add = init.clone();
                        let mut got_rows_into = vec![vec![0x5Au8; BIG_ROW_LEN]; nrows];
                        let mut refs_add: Vec<&mut [u8]> =
                            got_rows_add.iter_mut().map(Vec::as_mut_slice).collect();
                        let mut refs_into: Vec<&mut [u8]> =
                            got_rows_into.iter_mut().map(Vec::as_mut_slice).collect();

                        if is_native {
                            x86::gf8::mul_add_matrix_gfni_with::<true, _>(
                                t,
                                &mut got_add,
                                BIG_ROW_LEN,
                                nrows,
                                &mat,
                            );
                            x86::gf8::mul_into_matrix_gfni_with::<true, _>(
                                t,
                                &mut got_into,
                                BIG_ROW_LEN,
                                nrows,
                                &mat,
                            );
                            x86::gf8::mul_add_matrix_at_gfni_with::<true, _, _>(
                                t,
                                &mut got_scat_add,
                                BIG_ROW_LEN,
                                &offs[..],
                                &mat,
                            );
                            x86::gf8::mul_into_matrix_at_gfni_with::<true, _, _>(
                                t,
                                &mut got_scat_into,
                                BIG_ROW_LEN,
                                &offs[..],
                                &mat,
                            );
                            x86::gf8::mul_add_matrix_rows_gfni_with::<true, _>(
                                t,
                                &mut refs_add,
                                &mat,
                            );
                            x86::gf8::mul_into_matrix_rows_gfni_with::<true, _>(
                                t,
                                &mut refs_into,
                                &mat,
                            );
                        } else {
                            x86::gf8::mul_add_matrix_gfni_with::<false, _>(
                                t,
                                &mut got_add,
                                BIG_ROW_LEN,
                                nrows,
                                &mat,
                            );
                            x86::gf8::mul_into_matrix_gfni_with::<false, _>(
                                t,
                                &mut got_into,
                                BIG_ROW_LEN,
                                nrows,
                                &mat,
                            );
                            x86::gf8::mul_add_matrix_at_gfni_with::<false, _, _>(
                                t,
                                &mut got_scat_add,
                                BIG_ROW_LEN,
                                &offs[..],
                                &mat,
                            );
                            x86::gf8::mul_into_matrix_at_gfni_with::<false, _, _>(
                                t,
                                &mut got_scat_into,
                                BIG_ROW_LEN,
                                &offs[..],
                                &mat,
                            );
                            x86::gf8::mul_add_matrix_rows_gfni_with::<false, _>(
                                t,
                                &mut refs_add,
                                &mat,
                            );
                            x86::gf8::mul_into_matrix_rows_gfni_with::<false, _>(
                                t,
                                &mut refs_into,
                                &mat,
                            );
                        }
                        assert_eq!(got_add, want_add_flat);
                        assert_eq!(got_into, want_into_flat);
                        for r in 0..nrows {
                            assert_eq!(&got_scat_add[offs[r]..offs[r] + BIG_ROW_LEN], &want_add[r]);
                            assert_eq!(
                                &got_scat_into[offs[r]..offs[r] + BIG_ROW_LEN],
                                &want_into[r]
                            );
                            assert_eq!(got_rows_add[r], want_add[r]);
                            assert_eq!(got_rows_into[r], want_into[r]);
                        }
                    }
                }
            }
        }
    }
}
