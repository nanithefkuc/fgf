//! Comprehensive behavioral and compile-time verification for UOW-03:
//! nominal field model, core sealed traits, all 5 field families, scalar
//! arithmetic, wide Montgomery primes, zero-allocation formatting, and MSRV
//! const evaluation.

use core::fmt::{self, Write as _};
use core::hash::{Hash, Hasher};
use std::collections::hash_map::DefaultHasher;

use fgf::__private::{
    BinaryCantorSpec, BinaryNormalSpec, BinaryPolySpec, ComponentsStorage, DisplayKind,
    ExtensionSpec, GeneratorSpec, PackedStorage, PrimeSpec, TwoAdicRootSpec,
};
use fgf::binary::{BinaryField, Cantor, Gf1, Normal, Polynomial};
use fgf::extension::{Extension, ExtensionField};
use fgf::prime::{Prime, PrimeField};
use fgf::{
    Elem, Field, FieldBuffer, FieldElem, HasGenerator, HasTwoAdicRoot, Integer, Nat, RangeError,
    Uint,
};
use fgf_core::descriptor::{BasisKind, Descriptor, PrimePresentation, Storage};
use fgf_core::fingerprint::{
    fingerprint_binary_cantor, fingerprint_binary_normal, fingerprint_binary_poly,
    fingerprint_extension, fingerprint_prime,
};
use fgf_core::irreducibility::{
    validate_binary_poly, validate_cantor_basis, validate_extension_node, validate_normal_basis,
};
use fgf_core::limb::{mont_n0, mont_r, mont_r2};
use fgf_core::primality::validate_prime_field_modulus;

struct StackWriter<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackWriter<N> {
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).expect("ASCII Display output")
    }
}

impl<const N: usize> fmt::Write for StackWriter<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let next = self.len.checked_add(bytes.len()).ok_or(fmt::Error)?;
        if next > N {
            return Err(fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        Ok(())
    }
}

fn format_zero_alloc<T: fmt::Display>(value: &T) -> String {
    let mut writer = StackWriter::<512>::new();
    let (res, calls, bytes) = crate::counting_alloc::measure_allocs(|| write!(writer, "{value}"));
    res.expect("stack buffer sufficient for Display");
    assert_eq!(
        calls,
        0,
        "Display allocated {calls} times ({bytes} bytes) for `{}`",
        writer.as_str()
    );
    writer.as_str().to_owned()
}

// ---------------------------------------------------------------------------
// Const helpers mirroring `fgf-core` Montgomery setup
// ---------------------------------------------------------------------------

const fn mont_r_arr<const L: usize>(m: [u64; L]) -> [u64; L] {
    let mut out = [0u64; L];
    mont_r(&mut out, &m);
    out
}

const fn mont_r2_arr<const L: usize>(m: [u64; L]) -> [u64; L] {
    let mut out = [0u64; L];
    mont_r2(&mut out, &m);
    out
}

const fn mont_r_u64(p: u64) -> u64 {
    ((1u128 << 64) % (p as u128)) as u64
}

const fn mont_r2_u64(p: u64) -> u64 {
    let r = mont_r_u64(p) as u128;
    ((r * r) % (p as u128)) as u64
}

// ---------------------------------------------------------------------------
// Synthetic Prime Family Specs (`u8`, `u32`, M31, Goldilocks, Uint<2/4/8>)
// ---------------------------------------------------------------------------

struct SmallPrime8Spec;
impl PrimeSpec<u8> for SmallPrime8Spec {
    const NAME: &'static str = "GF(251)";
    const MODULUS: u8 = 251;
    const MONT_N0: u64 = mont_n0(251);
    const MONT_R: u8 = mont_r_u64(251) as u8;
    const MONT_R2: u8 = mont_r2_u64(251) as u8;
    const TWO_ADICITY: u32 = 1;
    const GENERATOR: Option<u8> = Some(6);
    const TWO_ADIC_ROOT: Option<u8> = Some(250);
    const FINGERPRINT: u128 = fingerprint_prime(
        b"GF(251)",
        &[251],
        8,
        1,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &[Self::MONT_R as u64],
        &[Self::MONT_R2 as u64],
        1,
        Some(&[6]),
        Some(&[250]),
    );
}
type SmallPrime8 = Prime<SmallPrime8Spec, u8>;
impl GeneratorSpec<SmallPrime8> for SmallPrime8Spec {
    const GENERATOR: Elem<SmallPrime8> = Elem::<SmallPrime8>::from_raw(6);
}
impl TwoAdicRootSpec<SmallPrime8> for SmallPrime8Spec {
    const TWO_ADIC_ROOT: Elem<SmallPrime8> = Elem::<SmallPrime8>::from_raw(250);
}

struct SmallPrime32Spec;
impl PrimeSpec<u32> for SmallPrime32Spec {
    const NAME: &'static str = "GF(65537)";
    const MODULUS: u32 = 65537;
    const MONT_N0: u64 = mont_n0(65537);
    const MONT_R: u32 = mont_r_u64(65537) as u32;
    const MONT_R2: u32 = mont_r2_u64(65537) as u32;
    const TWO_ADICITY: u32 = 16;
    const GENERATOR: Option<u32> = Some(3);
    const TWO_ADIC_ROOT: Option<u32> = Some(3);
    const FINGERPRINT: u128 = fingerprint_prime(
        b"GF(65537)",
        &[65537],
        32,
        1,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &[Self::MONT_R as u64],
        &[Self::MONT_R2 as u64],
        16,
        Some(&[3]),
        Some(&[3]),
    );
}
type SmallPrime32 = Prime<SmallPrime32Spec, u32>;
impl GeneratorSpec<SmallPrime32> for SmallPrime32Spec {
    const GENERATOR: Elem<SmallPrime32> = Elem::<SmallPrime32>::from_raw(3);
}
impl TwoAdicRootSpec<SmallPrime32> for SmallPrime32Spec {
    const TWO_ADIC_ROOT: Elem<SmallPrime32> = Elem::<SmallPrime32>::from_raw(3);
}

struct M31Spec;
impl PrimeSpec<u32> for M31Spec {
    const NAME: &'static str = "GF(2^31 - 1)";
    const MODULUS: u32 = 0x7FFF_FFFF;
    const MONT_N0: u64 = mont_n0(0x7FFF_FFFF);
    const MONT_R: u32 = mont_r_u64(0x7FFF_FFFF) as u32;
    const MONT_R2: u32 = mont_r2_u64(0x7FFF_FFFF) as u32;
    const TWO_ADICITY: u32 = 1;
    const GENERATOR: Option<u32> = Some(7);
    const TWO_ADIC_ROOT: Option<u32> = Some(0x7FFF_FFFE);
    const FINGERPRINT: u128 = fingerprint_prime(
        b"GF(2^31 - 1)",
        &[0x7FFF_FFFF],
        32,
        1,
        PrimePresentation::MersenneFold,
        Self::MONT_N0,
        &[Self::MONT_R as u64],
        &[Self::MONT_R2 as u64],
        1,
        Some(&[7]),
        Some(&[0x7FFF_FFFE]),
    );
}
type M31Prime = Prime<M31Spec, u32>;
impl GeneratorSpec<M31Prime> for M31Spec {
    const GENERATOR: Elem<M31Prime> = Elem::<M31Prime>::from_raw(7);
}
impl TwoAdicRootSpec<M31Prime> for M31Spec {
    const TWO_ADIC_ROOT: Elem<M31Prime> = Elem::<M31Prime>::from_raw(0x7FFF_FFFE);
}

const GL_MOD: u64 = 0xFFFF_FFFF_0000_0001;
const GL_ROOT: u64 = 1_753_635_133_440_165_772;
struct GoldilocksSpec;
impl PrimeSpec<u64> for GoldilocksSpec {
    const NAME: &'static str = "GF(2^64 - 2^32 + 1)";
    const MODULUS: u64 = GL_MOD;
    const MONT_N0: u64 = mont_n0(GL_MOD);
    const MONT_R: u64 = mont_r_u64(GL_MOD);
    const MONT_R2: u64 = mont_r2_u64(GL_MOD);
    const TWO_ADICITY: u32 = 32;
    const GENERATOR: Option<u64> = Some(7);
    const TWO_ADIC_ROOT: Option<u64> = Some(GL_ROOT);
    const FINGERPRINT: u128 = fingerprint_prime(
        b"GF(2^64 - 2^32 + 1)",
        &[GL_MOD],
        64,
        1,
        PrimePresentation::GoldilocksFold,
        Self::MONT_N0,
        &[Self::MONT_R],
        &[Self::MONT_R2],
        32,
        Some(&[7]),
        Some(&[GL_ROOT]),
    );
}
type GoldilocksPrime = Prime<GoldilocksSpec, u64>;
impl GeneratorSpec<GoldilocksPrime> for GoldilocksSpec {
    const GENERATOR: Elem<GoldilocksPrime> = Elem::<GoldilocksPrime>::from_raw(7);
}
impl TwoAdicRootSpec<GoldilocksPrime> for GoldilocksSpec {
    const TWO_ADIC_ROOT: Elem<GoldilocksPrime> = Elem::<GoldilocksPrime>::from_raw(GL_ROOT);
}

const P128_LIMBS: [u64; 2] = [u64::MAX - 158, u64::MAX]; // 2^128 - 159
const P128_ROOT32: [u64; 2] = [0xfb41_4cca_9401_92c7, 0xd142_3e98_49c7_1404];
struct Prime128Spec;
impl PrimeSpec<Uint<2>> for Prime128Spec {
    const NAME: &'static str = "GF(2^128 - 159)";
    const MODULUS: Uint<2> = Uint::from_limbs(P128_LIMBS);
    const MONT_N0: u64 = mont_n0(P128_LIMBS[0]);
    const MONT_R: Uint<2> = Uint::from_limbs(mont_r_arr(P128_LIMBS));
    const MONT_R2: Uint<2> = Uint::from_limbs(mont_r2_arr(P128_LIMBS));
    const TWO_ADICITY: u32 = 5;
    const TWO_ADIC_ROOT: Option<Uint<2>> = Some(Uint::from_limbs(P128_ROOT32));
    const FINGERPRINT: u128 = fingerprint_prime(
        b"GF(2^128 - 159)",
        &P128_LIMBS,
        128,
        2,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &mont_r_arr(P128_LIMBS),
        &mont_r2_arr(P128_LIMBS),
        5,
        None,
        Some(&P128_ROOT32),
    );
}
type Prime128 = Prime<Prime128Spec, Uint<2>>;
impl TwoAdicRootSpec<Prime128> for Prime128Spec {
    const TWO_ADIC_ROOT: Elem<Prime128> = Elem::<Prime128>::from_raw(Uint::from_limbs(P128_ROOT32));
}

// BN254 scalar field Fr (254 bits -> Uint<4>, TWO_ADICITY = 28)
const P254_LIMBS: [u64; 4] = [
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];
const P254_ROOT: [u64; 4] = [
    0x9bd6_1b6e_725b_19f0,
    0x402d_111e_4111_2ed4,
    0x00e0_a7eb_8ef6_2abc,
    0x2a3c_09f0_a58a_7e85,
];
struct Prime256Spec;
impl PrimeSpec<Uint<4>> for Prime256Spec {
    const NAME: &'static str = "BN254-Fr";
    const MODULUS: Uint<4> = Uint::from_limbs(P254_LIMBS);
    const MONT_N0: u64 = mont_n0(P254_LIMBS[0]);
    const MONT_R: Uint<4> = Uint::from_limbs(mont_r_arr(P254_LIMBS));
    const MONT_R2: Uint<4> = Uint::from_limbs(mont_r2_arr(P254_LIMBS));
    const TWO_ADICITY: u32 = 28;
    const GENERATOR: Option<Uint<4>> = Some(Uint::from_u64(5));
    const TWO_ADIC_ROOT: Option<Uint<4>> = Some(Uint::from_limbs(P254_ROOT));
    const FINGERPRINT: u128 = fingerprint_prime(
        b"BN254-Fr",
        &P254_LIMBS,
        256,
        4,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &mont_r_arr(P254_LIMBS),
        &mont_r2_arr(P254_LIMBS),
        28,
        Some(&[5, 0, 0, 0]),
        Some(&P254_ROOT),
    );
}
type Prime256 = Prime<Prime256Spec, Uint<4>>;
impl GeneratorSpec<Prime256> for Prime256Spec {
    const GENERATOR: Elem<Prime256> = Elem::<Prime256>::from_raw(Uint::from_u64(5));
}
impl TwoAdicRootSpec<Prime256> for Prime256Spec {
    const TWO_ADIC_ROOT: Elem<Prime256> = Elem::<Prime256>::from_raw(Uint::from_limbs(P254_ROOT));
}

// 512-bit prime: 2^512 - 569 (TWO_ADICITY = 1)
const P512_LIMBS: [u64; 8] = [
    u64::MAX - 568,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
];
const P512_MINUS_1: [u64; 8] = [
    u64::MAX - 569,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
];
struct Prime512Spec;
impl PrimeSpec<Uint<8>> for Prime512Spec {
    const NAME: &'static str = "GF(2^512 - 569)";
    const MODULUS: Uint<8> = Uint::from_limbs(P512_LIMBS);
    const MONT_N0: u64 = mont_n0(P512_LIMBS[0]);
    const MONT_R: Uint<8> = Uint::from_limbs(mont_r_arr(P512_LIMBS));
    const MONT_R2: Uint<8> = Uint::from_limbs(mont_r2_arr(P512_LIMBS));
    const TWO_ADICITY: u32 = 1;
    const TWO_ADIC_ROOT: Option<Uint<8>> = Some(Uint::from_limbs(P512_MINUS_1));
    const FINGERPRINT: u128 = fingerprint_prime(
        b"GF(2^512 - 569)",
        &P512_LIMBS,
        512,
        8,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &mont_r_arr(P512_LIMBS),
        &mont_r2_arr(P512_LIMBS),
        1,
        None,
        Some(&P512_MINUS_1),
    );
}
type Prime512 = Prime<Prime512Spec, Uint<8>>;
impl TwoAdicRootSpec<Prime512> for Prime512Spec {
    const TWO_ADIC_ROOT: Elem<Prime512> =
        Elem::<Prime512>::from_raw(Uint::from_limbs(P512_MINUS_1));
}

// ---------------------------------------------------------------------------
// Synthetic Binary Polynomial, Normal, Cantor Specs
// ---------------------------------------------------------------------------

macro_rules! def_poly_field {
    ($spec:ident, $alias:ident, $w:ty, $bits:literal, $name:literal, $deg:literal, $poly:expr, $gen:expr) => {
        struct $spec;
        impl BinaryPolySpec<$w> for $spec {
            const NAME: &'static str = $name;
            const DEGREE: u32 = $deg;
            const POLY: u128 = $poly;
            const GENERATOR: Option<$w> = $gen;
            const DISPLAY: DisplayKind = DisplayKind::Standard;
            const FINGERPRINT: u128 = fingerprint_binary_poly(
                $name.as_bytes(),
                $deg,
                $poly,
                $bits,
                match <Self as BinaryPolySpec<$w>>::GENERATOR {
                    Some(g) => Some(g as u64),
                    None => None,
                },
            );
        }
        type $alias = Polynomial<$spec, $w>;
    };
}

def_poly_field!(Poly2Spec, Poly2, u8, 8, "GF(2^2)", 2, 0x7, Some(2));
impl GeneratorSpec<Poly2> for Poly2Spec {
    const GENERATOR: Elem<Poly2> = Elem::<Poly2>::from_raw(2);
}

def_poly_field!(Poly5Spec, Poly5, u8, 8, "GF(2^5)", 5, 0x25, Some(2));
impl GeneratorSpec<Poly5> for Poly5Spec {
    const GENERATOR: Elem<Poly5> = Elem::<Poly5>::from_raw(2);
}

def_poly_field!(Poly8Spec, Poly8, u8, 8, "GF(2^8)/AES", 8, 0x11B, Some(3));
impl GeneratorSpec<Poly8> for Poly8Spec {
    const GENERATOR: Elem<Poly8> = Elem::<Poly8>::from_raw(3);
}

def_poly_field!(Poly12Spec, Poly12, u16, 16, "GF(2^12)", 12, 0x1053, Some(2));
impl GeneratorSpec<Poly12> for Poly12Spec {
    const GENERATOR: Elem<Poly12> = Elem::<Poly12>::from_raw(2);
}

def_poly_field!(
    Poly32Spec,
    Poly32,
    u32,
    32,
    "GF(2^32)",
    32,
    0x1_0000_008D,
    None
);

def_poly_field!(
    Poly64Spec,
    Poly64,
    u64,
    64,
    "GF(2^64)",
    64,
    (1u128 << 64) | 0x1B,
    None
);

macro_rules! def_normal_field {
    ($spec:ident, $alias:ident, $name:literal, $deg:literal, $poly:expr, $el:expr) => {
        struct $spec;
        impl $spec {
            const MATRICES: fgf_core::irreducibility::BasisMatrices =
                match validate_normal_basis($poly, $deg, $el) {
                    Ok(m) => m,
                    Err(_) => panic!("invalid normal test basis"),
                };
        }
        impl BinaryNormalSpec<u8> for $spec {
            const NAME: &'static str = $name;
            const DEGREE: u32 = $deg;
            const POLY: u128 = $poly;
            const ELEMENT: u8 = $el;
            const TO_BASE: [u8; 8] = Self::MATRICES.to_base;
            const FROM_BASE: [u8; 8] = Self::MATRICES.from_base;
            const DISPLAY: DisplayKind = DisplayKind::Standard;
            const FINGERPRINT: u128 = fingerprint_binary_normal(
                $name.as_bytes(),
                $deg,
                $poly,
                $el,
                &Self::TO_BASE,
                &Self::FROM_BASE,
                None,
            );
        }
        type $alias = Normal<$spec, u8>;
    };
}

macro_rules! def_cantor_field {
    ($spec:ident, $alias:ident, $name:literal, $deg:literal, $poly:expr, $seed:expr) => {
        struct $spec;
        impl $spec {
            const MATRICES: fgf_core::irreducibility::BasisMatrices =
                match validate_cantor_basis($poly, $deg, $seed) {
                    Ok(m) => m,
                    Err(_) => panic!("invalid Cantor test basis"),
                };
        }
        impl BinaryCantorSpec<u8> for $spec {
            const NAME: &'static str = $name;
            const DEGREE: u32 = $deg;
            const POLY: u128 = $poly;
            const SEED: u8 = $seed;
            const TO_BASE: [u8; 8] = Self::MATRICES.to_base;
            const FROM_BASE: [u8; 8] = Self::MATRICES.from_base;
            const DISPLAY: DisplayKind = DisplayKind::Standard;
            const FINGERPRINT: u128 = fingerprint_binary_cantor(
                $name.as_bytes(),
                $deg,
                $poly,
                $seed,
                &Self::TO_BASE,
                &Self::FROM_BASE,
                None,
            );
        }
        type $alias = Cantor<$spec, u8>;
    };
}

def_normal_field!(Normal2Spec, Normal2, "Normal(2)", 2, 0x7, 0x2);
def_normal_field!(Normal4Spec, Normal4, "Normal(4)", 4, 0x13, 0x8);
def_normal_field!(Normal8Spec, Normal8, "Normal(8)", 8, 0x11B, 0x20);

def_cantor_field!(Cantor2Spec, Cantor2, "Cantor(2)", 2, 0x7, 0x2);
def_cantor_field!(Cantor4Spec, Cantor4, "Cantor(4)", 4, 0x13, 0x8);
def_cantor_field!(Cantor8Spec, Cantor8, "Cantor(8)", 8, 0x11D, 0x20);

// ---------------------------------------------------------------------------
// Synthetic Extension Family Specs (Gf1-base, Packed, Multi-level Odd Prime)
// ---------------------------------------------------------------------------

const fn gf1_core_desc() -> Descriptor {
    Descriptor::gf1()
}

struct Gf1Ext2Spec;
const GF1_EXT2_DESC: Descriptor =
    match gf1_core_desc().append_binary_extension_words(2, &[1, 1], Storage::Components) {
        Ok(d) => d,
        Err(_) => panic!("invalid Gf1Ext2 desc"),
    };
impl ExtensionSpec<2> for Gf1Ext2Spec {
    type Base = Gf1;
    type Storage = ComponentsStorage;
    type Int = u8;
    const GROUP_ORDER: u8 = 3;
    const NAME: &'static str = "GF(2)[u]/(u^2+u+1)";
    const RELATION_WORDS: &'static [u64] = &[1, 1];
    const TWO_ADICITY: u32 = 0;
    const GENERATOR_WORDS: Option<&'static [u64]> = Some(&[2]);
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF(2)[u]/(u^2+u+1)",
        &GF1_EXT2_DESC,
        2,
        2,
        Storage::Components,
        0,
        Some(&[2]),
        None,
    );
}
type Gf1Ext2 = Extension<Gf1Ext2Spec, 2>;
impl GeneratorSpec<Gf1Ext2> for Gf1Ext2Spec {
    const GENERATOR: Elem<Gf1Ext2> =
        Elem::<Gf1Ext2>::const_from_components([Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE]);
}

struct Gf1Ext4Spec;
const GF1_EXT4_DESC: Descriptor =
    match gf1_core_desc().append_binary_extension_words(4, &[1, 1, 0, 0], Storage::Components) {
        Ok(d) => d,
        Err(_) => panic!("invalid Gf1Ext4 desc"),
    };
impl ExtensionSpec<4> for Gf1Ext4Spec {
    type Base = Gf1;
    type Storage = ComponentsStorage;
    type Int = u8;
    const GROUP_ORDER: u8 = 15;
    const NAME: &'static str = "GF(2)[u]/(u^4+u+1)";
    const RELATION_WORDS: &'static [u64] = &[1, 1, 0, 0];
    const TWO_ADICITY: u32 = 0;
    const GENERATOR_WORDS: Option<&'static [u64]> = Some(&[2]);
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF(2)[u]/(u^4+u+1)",
        &GF1_EXT4_DESC,
        4,
        4,
        Storage::Components,
        0,
        Some(&[2]),
        None,
    );
}
type Gf1Ext4 = Extension<Gf1Ext4Spec, 4>;
impl GeneratorSpec<Gf1Ext4> for Gf1Ext4Spec {
    const GENERATOR: Elem<Gf1Ext4> = Elem::<Gf1Ext4>::const_from_components([
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ZERO,
    ]);
}

struct Gf1Ext12Spec;
const GF1_EXT12_REL: [u64; 12] = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0];
const GF1_EXT12_DESC: Descriptor =
    match gf1_core_desc().append_binary_extension_words(12, &GF1_EXT12_REL, Storage::Components) {
        Ok(d) => d,
        Err(_) => panic!("invalid Gf1Ext12 desc"),
    };
impl ExtensionSpec<12> for Gf1Ext12Spec {
    type Base = Gf1;
    type Storage = ComponentsStorage;
    type Int = u16;
    const GROUP_ORDER: u16 = 4095;
    const NAME: &'static str = "GF(2)[u]/(u^12+u^6+u^4+u+1)";
    const RELATION_WORDS: &'static [u64] = &GF1_EXT12_REL;
    const TWO_ADICITY: u32 = 0;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF(2)[u]/(u^12+u^6+u^4+u+1)",
        &GF1_EXT12_DESC,
        12,
        12,
        Storage::Components,
        0,
        None,
        None,
    );
}
type Gf1Ext12 = Extension<Gf1Ext12Spec, 12>;

// Frozen narrowest-word `Gf1` component extensions at degrees 17 (4B), 24 (4B), 33 (8B), 48 (8B)
// plus nested component extensions over `Gf1Comp17` (8B) and `Gf1Comp24` (8B).
fgf::field! {
    /// Degree-17 `Gf1` component extension (`x^17 + x^3 + 1`, `BYTES = 4`).
    pub Gf1Comp17 = extension(Gf1, [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// Degree-24 `Gf1` component extension (`x^24 + x^4 + x^3 + x + 1`, `BYTES = 4`).
    pub Gf1Comp24 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// Degree-33 `Gf1` component extension (`x^33 + x^13 + 1`, `BYTES = 8`).
    pub Gf1Comp33 = extension(
        Gf1,
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    /// Degree-48 `Gf1` component extension (`x^48 + x^5 + x^3 + x^2 + 1`, `BYTES = 8`).
    pub Gf1Comp48 = extension(
        Gf1,
        [
            1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    /// Nested quadratic component extension over `Gf1Comp17` (`t^2 + t + 1`, `BYTES = 8`, `STORAGE_BITS = 34`).
    pub ExtGf1Comp17_2 = extension(
        Gf1Comp17,
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
    );
    /// Nested quadratic component extension over `Gf1Comp24` (`t^2 + t + x^21`, `BYTES = 8`, `STORAGE_BITS = 48`).
    pub ExtGf1Comp24_2 = extension(
        Gf1Comp24,
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
    );
}

// Packed extensions:
// 1. Packed16: D = 2 over Poly8 (AES 0x11B), y^2 + y + 0x20
const POLY8_DESC: Descriptor = match Descriptor::polynomial(8, 0x11B) {
    Ok(d) => d,
    Err(_) => panic!("poly8"),
};
const PACKED16_DESC: Descriptor =
    match POLY8_DESC.append_binary_extension_words(2, &[0x20, 1], Storage::Packed { width: 16 }) {
        Ok(d) => d,
        Err(_) => panic!("packed16"),
    };
struct Packed16Spec;
impl ExtensionSpec<2> for Packed16Spec {
    type Base = Poly8;
    type Storage = PackedStorage<u16>;
    type Int = u16;
    const GROUP_ORDER: u16 = u16::MAX;
    const NAME: &'static str = "GF((2^8)^2)/Packed";
    const RELATION_WORDS: &'static [u64] = &[0x20, 1];
    const TWO_ADICITY: u32 = 0;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF((2^8)^2)/Packed",
        &PACKED16_DESC,
        2,
        16,
        Storage::Packed { width: 16 },
        0,
        None,
        None,
    );
}
type Packed16 = Extension<Packed16Spec, 2>;

// 2. Packed32: D = 4 over Poly8 (AES 0x11B), t^4 + t^3 + t + 0x07
const PACKED32_DESC: Descriptor = match POLY8_DESC.append_binary_extension_words(
    4,
    &[0x07, 1, 0, 1],
    Storage::Packed { width: 32 },
) {
    Ok(d) => d,
    Err(_) => panic!("packed32"),
};
struct Packed32Spec;
impl ExtensionSpec<4> for Packed32Spec {
    type Base = Poly8;
    type Storage = PackedStorage<u32>;
    type Int = u32;
    const GROUP_ORDER: u32 = u32::MAX;
    const NAME: &'static str = "GF((2^8)^4)/Packed";
    const RELATION_WORDS: &'static [u64] = &[0x07, 1, 0, 1];
    const TWO_ADICITY: u32 = 0;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF((2^8)^4)/Packed",
        &PACKED32_DESC,
        4,
        32,
        Storage::Packed { width: 32 },
        0,
        None,
        None,
    );
}
type Packed32 = Extension<Packed32Spec, 4>;

// 3. Packed8 over Normal4 (deg 4 -> deg 8)
const NORMAL4_BASE_DESC: Descriptor = match Descriptor::polynomial(4, 0x13) {
    Ok(d) => match d.append_basis(
        BasisKind::Normal { element: 0x8 },
        Normal4Spec::TO_BASE,
        Normal4Spec::FROM_BASE,
    ) {
        Ok(b) => b,
        Err(_) => panic!("normal4 basis"),
    },
    Err(_) => panic!("poly4"),
};
const PACKED8_NORMAL_DESC: Descriptor = match NORMAL4_BASE_DESC.append_binary_extension_words(
    2,
    &[1, 0xF],
    Storage::Packed { width: 8 },
) {
    Ok(d) => d,
    Err(_) => panic!("packed8 normal"),
};
struct Packed8NormalSpec;
impl ExtensionSpec<2> for Packed8NormalSpec {
    type Base = Normal4;
    type Storage = PackedStorage<u8>;
    type Int = u8;
    const GROUP_ORDER: u8 = u8::MAX;
    const NAME: &'static str = "GF(Normal4^2)/Packed";
    const RELATION_WORDS: &'static [u64] = &[1, 0xF];
    const TWO_ADICITY: u32 = 0;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF(Normal4^2)/Packed",
        &PACKED8_NORMAL_DESC,
        2,
        8,
        Storage::Packed { width: 8 },
        0,
        None,
        None,
    );
}
type Packed8Normal = Extension<Packed8NormalSpec, 2>;

// Multi-level odd-prime tower: GF(251) -> GF(251^2) -> GF((251^2)^3)
const PRIME251_DESC: Descriptor = match Descriptor::prime(&[251], 8, 1, PrimePresentation::Residue)
{
    Ok(d) => d,
    Err(_) => panic!("p251"),
};
const QUAD_SMALL_DESC: Descriptor =
    match PRIME251_DESC.append_extension_flat(2, &[245, 0], Storage::Components) {
        Ok(d) => d,
        Err(_) => panic!("quad_small"),
    };
struct QuadSmallSpec;
impl ExtensionSpec<2> for QuadSmallSpec {
    type Base = SmallPrime8;
    type Storage = ComponentsStorage;
    type Int = u16;
    const GROUP_ORDER: u16 = 63_000;
    const NAME: &'static str = "GF(251^2)";
    const RELATION_WORDS: &'static [u64] = &[245, 0];
    const TWO_ADICITY: u32 = 3;
    const GENERATOR_WORDS: Option<&'static [u64]> = Some(&[20, 1]);
    const TWO_ADIC_ROOT_WORDS: Option<&'static [u64]> = Some(&[80, 71]);
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF(251^2)",
        &QUAD_SMALL_DESC,
        2,
        2,
        Storage::Components,
        3,
        Some(&[20, 1]),
        Some(&[80, 71]),
    );
}
type QuadSmall = Extension<QuadSmallSpec, 2>;
impl GeneratorSpec<QuadSmall> for QuadSmallSpec {
    const GENERATOR: Elem<QuadSmall> = Elem::<QuadSmall>::const_from_components([
        Elem::<SmallPrime8>::from_raw(20),
        Elem::<SmallPrime8>::from_raw(1),
    ]);
}
impl TwoAdicRootSpec<QuadSmall> for QuadSmallSpec {
    const TWO_ADIC_ROOT: Elem<QuadSmall> = Elem::<QuadSmall>::const_from_components([
        Elem::<SmallPrime8>::from_raw(80),
        Elem::<SmallPrime8>::from_raw(71),
    ]);
}

const CUBE_OF_QUAD_DESC: Descriptor =
    match QUAD_SMALL_DESC.append_extension_flat(3, &[231, 250, 0, 0, 0, 0], Storage::Components) {
        Ok(d) => d,
        Err(_) => panic!("cube_of_quad"),
    };
struct CubeOfQuadSpec;
impl ExtensionSpec<3> for CubeOfQuadSpec {
    type Base = QuadSmall;
    type Storage = ComponentsStorage;
    type Int = u64;
    const GROUP_ORDER: u64 = 250_058_907_189_000;
    const NAME: &'static str = "GF((251^2)^3)";
    const RELATION_WORDS: &'static [u64] = &[231, 250, 0, 0, 0, 0];
    const TWO_ADICITY: u32 = 3;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF((251^2)^3)",
        &CUBE_OF_QUAD_DESC,
        3,
        6,
        Storage::Components,
        3,
        None,
        None,
    );
}
type CubeOfQuad = Extension<CubeOfQuadSpec, 3>;

// Quadratic extension over 128-bit Prime128: t^2 - 5 = t^2 + (p128 - 5)
const P128_DESC: Descriptor =
    match Descriptor::prime(&P128_LIMBS, 128, 2, PrimePresentation::Residue) {
        Ok(d) => d,
        Err(_) => panic!("p128"),
    };
const QUAD128_REL: [u64; 4] = [u64::MAX - 163, u64::MAX, 0, 0];
const QUAD128_DESC: Descriptor =
    match P128_DESC.append_extension_flat(2, &QUAD128_REL, Storage::Components) {
        Ok(d) => d,
        Err(_) => panic!("quad128"),
    };
const QUAD128_GO: Uint<4> =
    Uint::from_limbs([0x62c0, 0, 0xffff_ffff_ffff_fec2, 0xffff_ffff_ffff_ffff]);
struct Quad128Spec;
impl ExtensionSpec<2> for Quad128Spec {
    type Base = Prime128;
    type Storage = ComponentsStorage;
    type Int = Uint<4>;
    const GROUP_ORDER: Uint<4> = QUAD128_GO;
    const NAME: &'static str = "GF((2^128 - 159)^2)";
    const RELATION_WORDS: &'static [u64] = &QUAD128_REL;
    const TWO_ADICITY: u32 = 6;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"GF((2^128 - 159)^2)",
        &QUAD128_DESC,
        2,
        2,
        Storage::Components,
        6,
        None,
        None,
    );
}
type Quad128 = Extension<Quad128Spec, 2>;

// Compile-time oracle validation of test specs
// Compile-time oracle validation of test binary/extension specs, plus runtime primality validation
#[test]
fn test_specs_pass_fgf_core_primality() {
    assert!(validate_prime_field_modulus(&[251], false, None).is_ok());
    assert!(validate_prime_field_modulus(&[65537], false, None).is_ok());
    assert!(validate_prime_field_modulus(&[0x7FFF_FFFF], false, None).is_ok());
    assert!(validate_prime_field_modulus(&[GL_MOD], false, None).is_ok());
    assert!(validate_prime_field_modulus(&P128_LIMBS, true, None).is_ok());
    assert!(validate_prime_field_modulus(&P254_LIMBS, true, None).is_ok());
    assert!(validate_prime_field_modulus(&P512_LIMBS, true, None).is_ok());
}

const _: () = {
    assert!(validate_binary_poly(0x7, 2).is_ok());
    assert!(validate_binary_poly(0x25, 5).is_ok());
    assert!(validate_binary_poly(0x11B, 8).is_ok());
    assert!(validate_binary_poly(0x1053, 12).is_ok());
    assert!(validate_binary_poly(0x1_0000_008D, 32).is_ok());
    assert!(validate_binary_poly((1u128 << 64) | 0x1B, 64).is_ok());

    assert!(validate_extension_node(&GF1_EXT2_DESC, GF1_EXT2_DESC.root_index()).is_ok());
    assert!(validate_extension_node(&GF1_EXT4_DESC, GF1_EXT4_DESC.root_index()).is_ok());
    assert!(validate_extension_node(&GF1_EXT12_DESC, GF1_EXT12_DESC.root_index()).is_ok());
    assert!(validate_extension_node(&PACKED16_DESC, PACKED16_DESC.root_index()).is_ok());
    assert!(validate_extension_node(&PACKED32_DESC, PACKED32_DESC.root_index()).is_ok());
    assert!(
        validate_extension_node(&PACKED8_NORMAL_DESC, PACKED8_NORMAL_DESC.root_index()).is_ok()
    );
    assert!(validate_extension_node(&QUAD_SMALL_DESC, QUAD_SMALL_DESC.root_index()).is_ok());
    assert!(validate_extension_node(&CUBE_OF_QUAD_DESC, CUBE_OF_QUAD_DESC.root_index()).is_ok());
    assert!(validate_extension_node(&QUAD128_DESC, QUAD128_DESC.root_index()).is_ok());
};

// ---------------------------------------------------------------------------
// Generic behavioral test harnesses
// ---------------------------------------------------------------------------

fn hash_of<T: Hash>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

fn verify_galois_traces_and_norms<F: Field>(samples: &[Elem<F>]) {
    let zero_p = Elem::<F::Prime>::ZERO;
    let one_p = Elem::<F::Prime>::ONE;
    assert_eq!(Elem::<F>::ZERO.trace(), zero_p);
    assert_eq!(Elem::<F>::ZERO.norm(), zero_p);
    assert_eq!(Elem::<F>::ONE.norm(), one_p);

    for &a in samples {
        let mut conj_sum = Elem::<F>::ZERO;
        let mut conj_prod = Elem::<F>::ONE;
        let mut cur = a;
        for _ in 0..F::DEGREE {
            conj_sum += cur;
            conj_prod *= cur;
            cur = cur.frobenius(1);
        }
        let tr = a.trace();
        let nm = a.norm();
        // Trace and norm embedded back via prime residue must match conjugates
        let tr_res = tr.to_residue().expect("prime field element has residue");
        let nm_res = nm.to_residue().expect("prime field element has residue");
        assert_eq!(
            conj_sum.to_residue(),
            Some(tr_res),
            "trace mismatch for {}",
            F::NAME
        );
        assert_eq!(
            conj_prod.to_residue(),
            Some(nm_res),
            "norm mismatch for {}",
            F::NAME
        );
        // Trace is prime-linear and Norm is multiplicative
        for &b in samples {
            assert_eq!((a + b).trace(), a.trace() + b.trace());
            assert_eq!((a * b).norm(), a.norm() * b.norm());
        }
    }
}

fn verify_buffer_roundtrip_and_padding<F: FieldBuffer>(samples: &[Elem<F>]) {
    let mut lane = vec![0xFFu8; F::BYTES];
    for &x in samples {
        lane.fill(0xFF);
        F::encode(&mut lane, x);
        let decoded = F::decode(&lane);
        assert_eq!(decoded, x);
        assert_eq!(decoded.to_index(), x.to_index());

        // Check all trailing high bits in `used_bits..total_bits` are zeroed on encode and masked on decode.
        let used_bits = F::STORAGE_BITS as usize;
        let total_bits = F::BYTES * 8;
        if used_bits < total_bits {
            let mut dirty = lane.clone();
            for (byte_idx, byte) in lane.iter().enumerate() {
                let bit_start = byte_idx * 8;
                let pad_mask = if bit_start >= used_bits {
                    0xFFu8
                } else if bit_start + 8 > used_bits {
                    !((1u8 << (used_bits - bit_start)) - 1)
                } else {
                    0u8
                };
                assert_eq!(
                    byte & pad_mask,
                    0,
                    "encode must zero unused padding bits at byte {byte_idx} for {}",
                    F::NAME
                );
                dirty[byte_idx] |= pad_mask;
            }
            let cleaned = F::decode(&dirty);
            assert_eq!(cleaned, x, "decode must mask unused bits for {}", F::NAME);
        }
    }

    // Exercise `fgf::ops` with sanitized padded buffers
    if samples.len() >= 2 {
        let a = samples[0];
        let b = samples[1];
        let mut buf_a = vec![0xFFu8; F::BYTES * 2];
        let mut buf_b = vec![0xFFu8; F::BYTES * 2];
        let mut dst = vec![0xAAu8; F::BYTES * 2];
        F::encode(&mut buf_a[..F::BYTES], a);
        F::encode(&mut buf_a[F::BYTES..], b);
        F::encode(&mut buf_b[..F::BYTES], b);
        F::encode(&mut buf_b[F::BYTES..], a);

        fgf::ops::sub_into::<F>(&mut dst, &buf_a, &buf_b);
        assert_eq!(F::decode(&dst[..F::BYTES]), a - b);
        assert_eq!(F::decode(&dst[F::BYTES..]), b - a);

        fgf::ops::mul_into::<F>(&mut dst, b, &buf_a);
        assert_eq!(F::decode(&dst[..F::BYTES]), a * b);
        assert_eq!(F::decode(&dst[F::BYTES..]), b * b);
    }
}

fn verify_concrete_vs_generic_resolution<F: Field>(x: Elem<F>) {
    fn via_trait<E: FieldElem>(e: E) -> (E, Result<E, RangeError>, Result<E, RangeError>) {
        (e.pow(3u64), E::from_index(1u64), E::from_residue(1u64))
    }
    let concrete = (
        x.pow(3u64),
        Elem::<F>::from_index(1u64),
        Elem::<F>::from_residue(1u64),
    );
    let generic = via_trait(x);
    assert_eq!(concrete.0, generic.0);
    assert_eq!(concrete.1, generic.1);
    assert_eq!(concrete.2, generic.2);
}

// ---------------------------------------------------------------------------
// Compile-time constant evaluation tests (Req 13, 22) without any allow attribute
// ---------------------------------------------------------------------------

const LEAF_PRIME_U8_CONST: () = {
    type E = Elem<SmallPrime8>;
    let a = E::from_raw(7);
    let b = E::from_raw(200);
    let sum = a.add(b);
    let diff = a.sub(b);
    let prod = a.mul(b);
    let inv_b = b.inv();
    let quot = prod.div(b);
    assert!(sum.to_raw() == 207);
    assert!(diff.to_raw() == 58);
    assert!(b.mul(inv_b).is_one());
    assert!(quot.to_raw() == 7);
    assert!(E::from_raw(0).inv().is_zero());
    assert!(a.div(E::from_raw(0)).is_zero());
    assert!(E::from_raw(0).const_pow(Nat::from_u64(0)).is_one());

    let bytes = b.to_bytes();
    assert!(E::from_bytes(bytes).to_raw() == 200);
    assert!(E::const_from_residue(Nat::from_u64(300)).is_err());
    let ok_elem = match E::const_from_index(Nat::from_u64(250)) {
        Ok(v) => v,
        Err(_) => panic!("250 must fit in GF(251)"),
    };
    let ok_res = match ok_elem.to_residue() {
        Some(r) => r,
        None => panic!("prime element must have residue"),
    };
    assert!(ok_res == 250);
};

const LEAF_PRIME_128_CONST: Elem<Prime128> = {
    let a = Elem::<Prime128>::from_raw(Uint::from_limbs([
        0x1234_5678_9abc_def0,
        0x0fed_cba9_8765_4321,
    ]));
    let inv_a = a.inv();
    assert!(a.mul(inv_a).is_one());
    a.const_pow(Nat::from_u64(19))
};

const LEAF_PRIME_256_CONST: Elem<Prime256> = {
    let a = Elem::<Prime256>::from_raw(Uint::from_limbs([
        0x1111_2222_3333_4444,
        0x5555_6666_7777_8888,
        0x9999_aaaa_bbbb_cccc,
        0x1010_2020_3030_4040,
    ]));
    let inv_a = a.inv();
    assert!(a.mul(inv_a).is_one());
    assert!(inv_a.inv().to_raw().as_limbs()[0] == a.to_raw().as_limbs()[0]);
    a.const_pow(Nat::from_u64(17))
};

const LEAF_PRIME_512_CONST: Elem<Prime512> = {
    let a = Elem::<Prime512>::from_raw(Uint::from_limbs([
        0x0123_4567_89ab_cdef,
        0x1234_5678_9abc_def0,
        0x2345_6789_abcd_ef01,
        0x3456_789a_bcde_f012,
        0x4567_89ab_cdef_0123,
        0x5678_9abc_def0_1234,
        0x6789_abcd_ef01_2345,
        0x789a_bcde_f012_3456,
    ]));
    let inv_a = a.inv();
    assert!(a.mul(inv_a).is_one());
    a.const_pow(Nat::from_u64(13))
};

const LEAF_BINARY_CONST: () = {
    let g0 = Elem::<Gf1>::from_raw(0);
    let g1 = Elem::<Gf1>::from_raw(1);
    assert!(g0.is_zero() && g1.is_one());
    assert!(g1.add(g1).is_zero());
    assert!(g1.inv().is_one() && g0.inv().is_zero());

    let p = Elem::<Poly12>::from_raw(0xABC);
    assert!(p.mul(p.inv()).is_one());
    assert!(p.to_bytes()[0] == 0xBC && p.to_bytes()[1] == 0x0A);
    assert!(Elem::<Poly12>::from_bytes(p.to_bytes()).to_raw() == 0xABC);
    assert!(p.const_pow(Nat::from_u64(7)).to_raw() != 0);

    let n = Elem::<Normal8>::from_raw(0x5A);
    assert!(n.mul(n.inv()).is_one());
    assert!(Elem::<Normal8>::from_bytes(n.to_bytes()).to_raw() == 0x5A);

    let c = Elem::<Cantor8>::from_raw(0x3C);
    assert!(c.mul(c.inv()).is_one());
    assert!(Elem::<Cantor8>::from_bytes(c.to_bytes()).to_raw() == 0x3C);
};

const EXT_CONST_ZERO: Elem<Gf1Ext4> = Elem::<Gf1Ext4>::ZERO;
const EXT_CONST_ONE: Elem<Gf1Ext4> = Elem::<Gf1Ext4>::ONE;

// ---------------------------------------------------------------------------
// Main test cases
// ---------------------------------------------------------------------------

#[test]
fn const_leaf_eval_smoke() {
    let () = LEAF_PRIME_U8_CONST;
    let () = LEAF_BINARY_CONST;
    assert!(EXT_CONST_ZERO.is_zero());
    assert!(EXT_CONST_ONE.is_one());
    assert!(!LEAF_PRIME_128_CONST.is_zero());
    assert!(!LEAF_PRIME_256_CONST.is_zero());
    assert!(!LEAF_PRIME_512_CONST.is_zero());
}

#[test]
fn prime_family_all_widths_and_folds() {
    fn check_prime_samples<P: PrimeField>(samples: &[Elem<P>]) {
        // Basic field + Galois + Buffer checks (without requiring From<Int> helper)
        let zero = Elem::<P>::ZERO;
        let one = Elem::<P>::ONE;
        assert!(zero.is_zero() && one.is_one());
        verify_galois_traces_and_norms(samples);
        assert_eq!(samples[0].trace().to_raw(), samples[0].to_raw());
        assert_eq!(samples[0].norm().to_raw(), samples[0].to_raw());

        // Check out-of-range `from_residue` / `from_index`
        assert!(Elem::<P>::from_residue(P::CHARACTERISTIC).is_err());
        assert!(Elem::<P>::from_index(P::ORDER).is_err());

        // Canonical raw reduction on `from_raw` and `Ord == to_index`
        for &a in samples {
            assert_eq!(a.to_residue(), Some(a.to_index()));
            assert_eq!(Elem::<P>::from_residue(a.to_index().as_nat()).unwrap(), a);
            verify_concrete_vs_generic_resolution(a);
        }
        // Exhaustive owned/by-ref/axioms
        verify_field_axioms_core(samples);
    }

    // Small u8
    let s8: Vec<Elem<SmallPrime8>> = [0, 1, 2, 6, 125, 250]
        .into_iter()
        .map(Elem::<SmallPrime8>::from_raw)
        .collect();
    check_prime_samples(&s8);
    verify_buffer_roundtrip_and_padding(&s8);
    assert_eq!(
        Elem::<SmallPrime8>::from_raw(255),
        Elem::<SmallPrime8>::from_raw(4)
    );

    // u32 Residue
    let s32: Vec<Elem<SmallPrime32>> = [0, 1, 3, 12345, 65536]
        .into_iter()
        .map(Elem::<SmallPrime32>::from_raw)
        .collect();
    check_prime_samples(&s32);
    verify_buffer_roundtrip_and_padding(&s32);

    // M31 MersenneFold
    let sm31: Vec<Elem<M31Prime>> = [0, 1, 7, 123_456_789, 0x7FFF_FFFE]
        .into_iter()
        .map(Elem::<M31Prime>::from_raw)
        .collect();
    check_prime_samples(&sm31);
    verify_buffer_roundtrip_and_padding(&sm31);
    // M31 canonicalization of unreduced u32 literal
    assert_eq!(
        Elem::<M31Prime>::from_raw(0x7FFF_FFFF),
        Elem::<M31Prime>::ZERO
    );
    assert_eq!(
        Elem::<M31Prime>::from_raw(0x8000_0005),
        Elem::<M31Prime>::from_raw(6)
    );

    // GoldilocksFold
    let sgl: Vec<Elem<GoldilocksPrime>> = [0, 1, 7, 1 << 32, GL_MOD - 1]
        .into_iter()
        .map(Elem::<GoldilocksPrime>::from_raw)
        .collect();
    check_prime_samples(&sgl);
    verify_buffer_roundtrip_and_padding(&sgl);
    assert_eq!(
        Elem::<GoldilocksPrime>::from_raw(GL_MOD),
        Elem::<GoldilocksPrime>::ZERO
    );
    assert_eq!(
        Elem::<GoldilocksPrime>::from_raw(u64::MAX),
        Elem::<GoldilocksPrime>::from_raw((1u64 << 32) - 2)
    );

    // Uint<2> (128-bit Montgomery)
    let s128 = vec![
        Elem::<Prime128>::ZERO,
        Elem::<Prime128>::ONE,
        Elem::<Prime128>::from_raw(Uint::from_u64(42)),
        Elem::<Prime128>::from_raw(Uint::from_limbs([u64::MAX - 200, u64::MAX])),
        Elem::<Prime128>::from_raw(Uint::from_limbs([
            0x1234_5678_9abc_def0,
            0x0fed_cba9_8765_4321,
        ])),
    ];
    check_prime_samples(&s128);
    verify_buffer_roundtrip_and_padding(&s128);
    assert_eq!(
        Elem::<Prime128>::from_raw(Uint::from_limbs(P128_LIMBS)),
        Elem::<Prime128>::ZERO
    );

    // Uint<4> (256-bit Montgomery)
    let s256 = vec![
        Elem::<Prime256>::ZERO,
        Elem::<Prime256>::ONE,
        Elem::<Prime256>::from_raw(Uint::from_u64(5)),
        Elem::<Prime256>::from_raw(Uint::from_limbs(P254_ROOT)),
        Elem::<Prime256>::from_raw(Uint::from_limbs([
            0x43e1_f593_f000_0000,
            0x2833_e848_79b9_7091,
            0xb850_45b6_8181_585d,
            0x3064_4e72_e131_a029,
        ])),
    ];
    check_prime_samples(&s256);
    verify_buffer_roundtrip_and_padding(&s256);

    // Uint<8> (512-bit Montgomery)
    let mut p512_minus_1 = P512_LIMBS;
    p512_minus_1[0] -= 1;
    let s512 = vec![
        Elem::<Prime512>::ZERO,
        Elem::<Prime512>::ONE,
        Elem::<Prime512>::from_raw(Uint::from_u64(17)),
        Elem::<Prime512>::from_raw(Uint::from_limbs(p512_minus_1)),
        Elem::<Prime512>::from_raw(Uint::from_limbs([1, 2, 3, 4, 5, 6, 7, 8])),
    ];
    check_prime_samples(&s512);
    verify_buffer_roundtrip_and_padding(&s512);
}

#[test]
fn generators_and_two_adic_roots() {
    fn check_gen<F: HasGenerator>() {
        let g = Elem::<F>::GENERATOR;
        assert!(!g.is_zero());
        let go = F::GROUP_ORDER;
        if go.as_nat() != Nat::from_u64(1) {
            assert!(!g.is_one());
        }
        assert_eq!(Elem::<F>::root_of_unity(0), None);
        assert_eq!(Elem::<F>::root_of_unity(1), Some(Elem::<F>::ONE));
        assert_eq!(g.pow(go.as_nat()), Elem::<F>::ONE);
    }
    fn check_root<F: HasTwoAdicRoot>() {
        let r = Elem::<F>::TWO_ADIC_ROOT;
        assert_eq!(Elem::<F>::two_adic_root(0), Some(Elem::<F>::ONE));
        assert_eq!(Elem::<F>::two_adic_root(F::TWO_ADICITY), Some(r));
        assert_eq!(Elem::<F>::two_adic_root(F::TWO_ADICITY + 1), None);
        if F::TWO_ADICITY >= 1 {
            let mut cur = r;
            for _ in 0..(F::TWO_ADICITY - 1) {
                cur = cur.square();
            }
            // Element of exact order 2 is -1 in odd characteristic
            assert_ne!(cur, Elem::<F>::ONE);
            assert_eq!(cur, -Elem::<F>::ONE);
            assert_eq!(cur.square(), Elem::<F>::ONE);
        }
        if F::TWO_ADICITY >= 2 {
            let r2 = Elem::<F>::two_adic_root(2).unwrap();
            assert_eq!(r2.square(), -Elem::<F>::ONE);
            assert_eq!(r2.pow(4u64), Elem::<F>::ONE);
        }
    }

    check_gen::<SmallPrime8>();
    check_gen::<SmallPrime32>();
    check_gen::<M31Prime>();
    check_gen::<GoldilocksPrime>();
    check_gen::<Prime256>();
    check_gen::<Gf1>();
    check_gen::<Poly2>();
    check_gen::<Poly5>();
    check_gen::<Poly8>();
    check_gen::<Poly12>();
    check_gen::<Gf1Ext2>();
    check_gen::<Gf1Ext4>();
    check_gen::<QuadSmall>();

    assert_eq!(Elem::<SmallPrime32>::root_of_unity(3), None);
    assert_eq!(
        Elem::<SmallPrime32>::root_of_unity(256)
            .unwrap()
            .pow(256u64),
        Elem::<SmallPrime32>::ONE
    );
    assert_eq!(
        Elem::<Gf1Ext4>::root_of_unity(5).unwrap().pow(5u64),
        Elem::<Gf1Ext4>::ONE
    );
    assert_eq!(Elem::<Gf1Ext4>::root_of_unity(2), None);

    check_root::<SmallPrime8>();
    check_root::<SmallPrime32>();
    check_root::<M31Prime>();
    check_root::<GoldilocksPrime>();
    check_root::<Prime128>();
    check_root::<Prime256>();
    check_root::<Prime512>();
    check_root::<QuadSmall>();
}

#[test]
fn binary_families_gf1_poly_normal_cantor() {
    // Gf1
    let gf1_samples = [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
    verify_field_axioms_core(&gf1_samples);
    verify_galois_traces_and_norms(&gf1_samples);
    verify_concrete_vs_generic_resolution(Elem::<Gf1>::ONE);
    assert_eq!(Elem::<Gf1>::from_raw(2), Elem::<Gf1>::ZERO);
    assert_eq!(Elem::<Gf1>::from_raw(3), Elem::<Gf1>::ONE);
    assert!(Elem::<Gf1>::from_residue(2u64).is_err());
    assert!(Elem::<Gf1>::from_index(2u64).is_err());
    assert_eq!(Elem::<Gf1>::ZERO.to_residue(), Some(0));
    assert_eq!(Elem::<Gf1>::ONE.to_residue(), Some(1));

    // Verify Static-Assertion style Family traits
    fn assert_prime<P: PrimeField>() {}
    fn assert_binary<B: BinaryField>() {}
    assert_prime::<Gf1>();
    assert_binary::<Gf1>();
    assert_binary::<Poly8>();
    assert_binary::<Normal8>();
    assert_binary::<Cantor8>();
    assert_binary::<Gf1Ext12>();
    assert_binary::<Packed32>();

    // Polynomial degrees 2, 5, 8, 12, 32, 64
    let p2: Vec<_> = (0u8..4).map(Elem::<Poly2>::from_raw).collect();
    verify_field_axioms_core(&p2);
    verify_galois_traces_and_norms(&p2);
    verify_buffer_roundtrip_and_padding(&p2);
    assert_eq!(
        Elem::<Poly2>::from_raw(0b1111),
        Elem::<Poly2>::from_raw(0b11)
    );

    let p5: Vec<_> = [0, 1, 2, 17, 31]
        .into_iter()
        .map(Elem::<Poly5>::from_raw)
        .collect();
    verify_field_axioms_core(&p5);
    verify_galois_traces_and_norms(&p5);
    verify_buffer_roundtrip_and_padding(&p5);

    let p8: Vec<_> = [0, 1, 3, 0x57, 0x83, 0xFF]
        .into_iter()
        .map(Elem::<Poly8>::from_raw)
        .collect();
    verify_field_axioms_core(&p8);
    verify_galois_traces_and_norms(&p8);
    verify_buffer_roundtrip_and_padding(&p8);

    let p12: Vec<_> = [0, 1, 2, 0x5A5, 0xFFF]
        .into_iter()
        .map(Elem::<Poly12>::from_raw)
        .collect();
    verify_field_axioms_core(&p12);
    verify_galois_traces_and_norms(&p12);
    verify_buffer_roundtrip_and_padding(&p12);
    verify_concrete_vs_generic_resolution(p12[3]);

    let p32: Vec<_> = [0, 1, 2, 0xDEAD_BEEF, u32::MAX]
        .into_iter()
        .map(Elem::<Poly32>::from_raw)
        .collect();
    verify_field_axioms_core(&p32);
    verify_galois_traces_and_norms(&p32);
    verify_buffer_roundtrip_and_padding(&p32);

    let p64: Vec<_> = [0, 1, 2, 0x0123_4567_89AB_CDEF, u64::MAX]
        .into_iter()
        .map(Elem::<Poly64>::from_raw)
        .collect();
    verify_field_axioms_core(&p64);
    verify_galois_traces_and_norms(&p64);
    verify_buffer_roundtrip_and_padding(&p64);

    // Normal 2, 4, 8
    let n2: Vec<_> = (0u8..4).map(Elem::<Normal2>::from_raw).collect();
    verify_field_axioms_core(&n2);
    verify_galois_traces_and_norms(&n2);
    verify_buffer_roundtrip_and_padding(&n2);
    // In normal basis, Frobenius is cyclic coordinate rotation
    let x_n4 = Elem::<Normal4>::from_raw(0b1011);
    assert_eq!(x_n4.frobenius(1), Elem::<Normal4>::from_raw(0b0111));
    assert_eq!(x_n4.trace(), Elem::<Gf1>::ONE); // popcount(0b1011) = 3 mod 2 = 1
    let n4: Vec<_> = [0, 1, 5, 11, 15]
        .into_iter()
        .map(Elem::<Normal4>::from_raw)
        .collect();
    verify_field_axioms_core(&n4);
    verify_galois_traces_and_norms(&n4);
    verify_buffer_roundtrip_and_padding(&n4);

    let n8: Vec<_> = [0, 1, 0x37, 0xA5, 0xFF]
        .into_iter()
        .map(Elem::<Normal8>::from_raw)
        .collect();
    verify_field_axioms_core(&n8);
    verify_galois_traces_and_norms(&n8);
    verify_buffer_roundtrip_and_padding(&n8);

    // Cantor 2, 4, 8
    let c2: Vec<_> = (0u8..4).map(Elem::<Cantor2>::from_raw).collect();
    verify_field_axioms_core(&c2);
    verify_galois_traces_and_norms(&c2);
    verify_buffer_roundtrip_and_padding(&c2);

    let c4: Vec<_> = [0, 1, 3, 9, 15]
        .into_iter()
        .map(Elem::<Cantor4>::from_raw)
        .collect();
    verify_field_axioms_core(&c4);
    verify_galois_traces_and_norms(&c4);
    verify_buffer_roundtrip_and_padding(&c4);

    let c8: Vec<_> = [0, 1, 0x19, 0x7E, 0xFF]
        .into_iter()
        .map(Elem::<Cantor8>::from_raw)
        .collect();
    verify_field_axioms_core(&c8);
    verify_galois_traces_and_norms(&c8);
    verify_buffer_roundtrip_and_padding(&c8);
}

#[test]
fn extension_family_gf1_packed_and_multi_level_towers() {
    // 1. Gf1-base Components extensions (D = 2, 4, 12)
    assert_eq!(Gf1Ext2::BYTES, 1);
    assert_eq!(Gf1Ext2::STORAGE_BITS, 2);
    assert_eq!(Gf1Ext4::BYTES, 1);
    assert_eq!(Gf1Ext4::STORAGE_BITS, 4);
    assert_eq!(Gf1Ext12::BYTES, 2);
    assert_eq!(Gf1Ext12::STORAGE_BITS, 12);

    let g0 = Elem::<Gf1>::ZERO;
    let g1 = Elem::<Gf1>::ONE;
    let e2_0 = Elem::<Gf1Ext2>::ZERO;
    let e2_1 = Elem::<Gf1Ext2>::ONE;
    let e2_u = Gf1Ext2::from_components([g0, g1]);
    let e2_u1 = Gf1Ext2::from_components([g1, g1]);
    // Verify MSB-first Ord == to_index(): u (0b10 = 2) > 1 (0b01 = 1)
    assert!(e2_u > e2_1);
    assert_eq!(e2_u.to_index(), 2);
    assert_eq!(e2_1.to_residue(), Some(1));
    assert_eq!(e2_u.to_residue(), None);
    let e2_samples = [e2_0, e2_1, e2_u, e2_u1];
    verify_field_axioms_core(&e2_samples);
    verify_galois_traces_and_norms(&e2_samples);
    verify_buffer_roundtrip_and_padding(&e2_samples);

    let e4_samples = [
        Elem::<Gf1Ext4>::ZERO,
        Elem::<Gf1Ext4>::ONE,
        Gf1Ext4::from_components([g0, g1, g0, g0]),
        Gf1Ext4::from_components([g1, g0, g1, g1]),
        Gf1Ext4::from_components([g1, g1, g1, g1]),
    ];
    verify_field_axioms_core(&e4_samples);
    verify_galois_traces_and_norms(&e4_samples);
    verify_buffer_roundtrip_and_padding(&e4_samples);

    let e12_a = Gf1Ext12::from_components([g1, g0, g1, g0, g1, g1, g0, g0, g1, g0, g0, g1]);
    let mut bytes12 = [0xFFu8; Gf1Ext12::BYTES];
    Gf1Ext12::encode(&mut bytes12, e12_a);
    assert_eq!(bytes12[1] & 0xF0, 0);
    // Bit ordering: LSB-first across components 0..12
    assert_eq!(bytes12[0], 0b0011_0101);
    assert_eq!(bytes12[1], 0b0000_1001);
    let e12_samples = [
        Elem::<Gf1Ext12>::ZERO,
        Elem::<Gf1Ext12>::ONE,
        Gf1Ext12::from_components([g0, g1, g0, g0, g0, g0, g0, g0, g0, g0, g0, g0]),
        e12_a,
    ];
    verify_field_axioms_core(&e12_samples);
    verify_galois_traces_and_norms(&e12_samples);
    verify_buffer_roundtrip_and_padding(&e12_samples);

    // 2. Packed binary extensions
    let p16_samples = [
        Elem::<Packed16>::ZERO,
        Elem::<Packed16>::ONE,
        Elem::<Packed16>::from_raw(0x0100),
        Elem::<Packed16>::from_raw(0xABCD),
        Elem::<Packed16>::from_raw(0xFFFF),
    ];
    assert_eq!(
        Packed16::to_components(Elem::<Packed16>::from_raw(0xABCD)),
        [Elem::<Poly8>::from_raw(0xCD), Elem::<Poly8>::from_raw(0xAB)]
    );
    verify_field_axioms_core(&p16_samples);
    verify_galois_traces_and_norms(&p16_samples);
    verify_buffer_roundtrip_and_padding(&p16_samples);

    let p32_samples = [
        Elem::<Packed32>::ZERO,
        Elem::<Packed32>::ONE,
        Elem::<Packed32>::from_raw(0x0000_0100),
        Elem::<Packed32>::from_raw(0x1234_5678),
        Elem::<Packed32>::from_raw(0xFFFF_FFFF),
    ];
    verify_field_axioms_core(&p32_samples);
    verify_galois_traces_and_norms(&p32_samples);
    verify_buffer_roundtrip_and_padding(&p32_samples);

    let p8n_samples = [
        Elem::<Packed8Normal>::ZERO,
        Elem::<Packed8Normal>::ONE,
        Elem::<Packed8Normal>::from_raw(0x10),
        Elem::<Packed8Normal>::from_raw(0x5A),
        Elem::<Packed8Normal>::from_raw(0xFF),
    ];
    verify_field_axioms_core(&p8n_samples);
    verify_galois_traces_and_norms(&p8n_samples);
    verify_buffer_roundtrip_and_padding(&p8n_samples);

    // 3. Odd-prime extensions and multi-level tower: GF(251) -> GF(251^2) -> GF((251^2)^3)
    fn assert_ext<const D: usize, E: ExtensionField<D>>() {}
    assert_ext::<2, QuadSmall>();
    assert_ext::<3, CubeOfQuad>();
    assert_ext::<2, Quad128>();

    let qs_samples = [
        Elem::<QuadSmall>::ZERO,
        Elem::<QuadSmall>::ONE,
        Elem::<QuadSmall>::from_raw([0, 1]),
        Elem::<QuadSmall>::from_raw([20, 1]),
        Elem::<QuadSmall>::from_raw([250, 250]),
    ];
    verify_field_axioms_core(&qs_samples);
    verify_galois_traces_and_norms(&qs_samples);
    verify_buffer_roundtrip_and_padding(&qs_samples);
    // MSB coordinate (index 1) dominates index 0 in Ord
    assert!(Elem::<QuadSmall>::from_raw([0, 1]) > Elem::<QuadSmall>::from_raw([250, 0]));
    assert_eq!(
        Elem::<QuadSmall>::from_raw([123, 0]).to_residue(),
        Some(123)
    );
    assert_eq!(Elem::<QuadSmall>::from_raw([123, 1]).to_residue(), None);

    let cq_samples = [
        Elem::<CubeOfQuad>::ZERO,
        Elem::<CubeOfQuad>::ONE,
        CubeOfQuad::from_components([
            Elem::<QuadSmall>::ZERO,
            Elem::<QuadSmall>::ONE,
            Elem::<QuadSmall>::ZERO,
        ]),
        CubeOfQuad::from_components([qs_samples[3], qs_samples[2], Elem::<QuadSmall>::ONE]),
        CubeOfQuad::from_components([qs_samples[4], qs_samples[3], qs_samples[4]]),
    ];
    verify_field_axioms_core(&cq_samples);
    verify_galois_traces_and_norms(&cq_samples);
    verify_buffer_roundtrip_and_padding(&cq_samples);
    // Multi-level MSB-first Ord: outer coeff[2] > coeff[1] > coeff[0]
    let small_high =
        CubeOfQuad::from_components([qs_samples[4], qs_samples[4], Elem::<QuadSmall>::ZERO]);
    let big_high = CubeOfQuad::from_components([
        Elem::<QuadSmall>::ZERO,
        Elem::<QuadSmall>::ZERO,
        Elem::<QuadSmall>::ONE,
    ]);
    assert!(big_high > small_high);
    assert_eq!(
        big_high.cmp(&small_high),
        big_high.to_index().cmp(&small_high.to_index())
    );

    let q128_samples = [
        Elem::<Quad128>::ZERO,
        Elem::<Quad128>::ONE,
        Quad128::from_components([Elem::<Prime128>::ZERO, Elem::<Prime128>::ONE]),
        Quad128::from_components([
            Elem::<Prime128>::from_raw(Uint::from_u64(99)),
            Elem::<Prime128>::from_raw(Uint::from_u64(7)),
        ]),
    ];
    verify_field_axioms_core(&q128_samples);
    verify_galois_traces_and_norms(&q128_samples);
    verify_buffer_roundtrip_and_padding(&q128_samples);
}

#[test]
fn display_formatting_and_zero_allocation() {
    assert_eq!(format_zero_alloc(&Elem::<Gf1>::ZERO), "0");
    assert_eq!(format_zero_alloc(&Elem::<Gf1>::ONE), "1");

    assert_eq!(format_zero_alloc(&Elem::<SmallPrime8>::ZERO), "0");
    assert_eq!(
        format_zero_alloc(&Elem::<SmallPrime8>::from_raw(250)),
        "250"
    );
    assert_eq!(
        format_zero_alloc(&Elem::<M31Prime>::from_raw(0x7FFF_FFFE)),
        "2147483646"
    );

    let p256_max_m1 = Elem::<Prime256>::from_raw(Uint::from_limbs([
        P254_LIMBS[0] - 1,
        P254_LIMBS[1],
        P254_LIMBS[2],
        P254_LIMBS[3],
    ]));
    assert_eq!(
        format_zero_alloc(&p256_max_m1),
        "21888242871839275222246405745257275088548364400416034343698204186575808495616"
    );

    let mut p512_m1 = P512_LIMBS;
    p512_m1[0] -= 1;
    let p512_disp = format_zero_alloc(&Elem::<Prime512>::from_raw(Uint::from_limbs(p512_m1)));
    assert_eq!(
        p512_disp,
        "13407807929942597099574024998205846127479365820592393377723561443721764030073546976801874298166903427690031858186486050853753882811946569946433649006083526"
    );

    // Binary words use padded uppercase hex (`0x...`)
    assert_eq!(format_zero_alloc(&Elem::<Poly2>::from_raw(0x3)), "0x03");
    assert_eq!(format_zero_alloc(&Elem::<Poly8>::from_raw(0x5)), "0x05");
    assert_eq!(
        format_zero_alloc(&Elem::<Poly12>::from_raw(0xABC)),
        "0x0ABC"
    );
    assert_eq!(
        format_zero_alloc(&Elem::<Poly32>::from_raw(0x42)),
        "0x00000042"
    );
    assert_eq!(
        format_zero_alloc(&Elem::<Poly64>::from_raw(0x42)),
        "0x0000000000000042"
    );
    assert_eq!(format_zero_alloc(&Elem::<Normal8>::from_raw(0x0A)), "0x0A");
    assert_eq!(format_zero_alloc(&Elem::<Cantor4>::from_raw(0x0C)), "0x0C");
    assert_eq!(
        format_zero_alloc(&Elem::<Packed16>::from_raw(0x0102)),
        "0x0102"
    );

    // Components extensions use `[c0, c1, ...]`
    assert_eq!(
        format_zero_alloc(&Elem::<QuadSmall>::from_raw([12, 34])),
        "[12, 34]"
    );
    assert_eq!(
        format_zero_alloc(&CubeOfQuad::from_components([
            Elem::<QuadSmall>::from_raw([1, 2]),
            Elem::<QuadSmall>::from_raw([3, 4]),
            Elem::<QuadSmall>::from_raw([5, 6]),
        ])),
        "[[1, 2], [3, 4], [5, 6]]"
    );
    assert_eq!(format_zero_alloc(&Elem::<Gf1Ext4>::ONE), "[1, 0, 0, 0]");
}

// ---------------------------------------------------------------------------
// Core field axioms helper (independent of prime-residue helper trait)
// ---------------------------------------------------------------------------

#[allow(clippy::eq_op, clippy::op_ref)]
fn verify_field_axioms_core<F: Field>(samples: &[Elem<F>]) {
    let zero = Elem::<F>::ZERO;
    let one = Elem::<F>::ONE;
    assert!(zero.is_zero());
    assert!(!zero.is_one());
    assert!(one.is_one());
    assert!(!one.is_zero());

    assert_eq!(zero.pow(0u64), one);
    assert_eq!(zero.pow(1u64), zero);
    assert_eq!(zero.pow(5u64), zero);
    assert_eq!(zero.inv(), zero);
    assert_eq!(one / zero, zero);
    assert_eq!(zero / zero, zero);

    for &a in samples {
        assert_eq!(a + zero, a);
        assert_eq!(zero + a, a);
        assert_eq!(a - zero, a);
        assert_eq!(a - a, zero);
        assert_eq!(a + (-a), zero);
        assert_eq!(a * one, a);
        assert_eq!(one * a, a);
        assert_eq!(a * zero, zero);
        assert_eq!(a.square(), a * a);
        assert_eq!(a.pow(0u64), one);
        assert_eq!(a.pow(1u64), a);
        assert_eq!(a.pow(2u64), a.square());
        assert_eq!(a.pow(3u64), a * a * a);
        assert_eq!(a / zero, zero);
        if a.is_zero() {
            assert_eq!(a.inv(), zero);
        } else {
            assert_eq!(a * a.inv(), one);
            assert_eq!(a / a, one);
        }

        for &b in samples {
            assert_eq!(&a + &b, a + b);
            assert_eq!(&a + b, a + b);
            assert_eq!(a + &b, a + b);
            assert_eq!(&a - &b, a - b);
            assert_eq!(&a - b, a - b);
            assert_eq!(a - &b, a - b);
            assert_eq!(&a * &b, a * b);
            assert_eq!(&a * b, a * b);
            assert_eq!(a * &b, a * b);
            assert_eq!(&a / &b, a / b);
            assert_eq!(&a / b, a / b);
            assert_eq!(a / &b, a / b);
            assert_eq!(-&a, -a);

            let mut acc = a;
            acc += &b;
            assert_eq!(acc, a + b);
            let mut acc = a;
            acc -= &b;
            assert_eq!(acc, a - b);
            let mut acc = a;
            acc *= &b;
            assert_eq!(acc, a * b);
            let mut acc = a;
            acc /= &b;
            assert_eq!(acc, a / b);
        }

        for (&b, &c) in samples.iter().zip(samples.iter().rev()) {
            assert_eq!(a + b, b + a);
            assert_eq!(a * b, b * a);
            assert_eq!((a + b) + c, a + (b + c));
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            if !c.is_zero() {
                assert_eq!((a * c) / c, a);
            }
        }

        let raw = a.to_raw();
        let rebuilt = Elem::<F>::from_raw(raw);
        assert_eq!(rebuilt, a);
        assert_eq!(hash_of(&rebuilt), hash_of(&a));

        let idx = a.to_index();
        assert_eq!(Elem::<F>::from_index(idx.as_nat()).unwrap(), a);
        assert_eq!(a.frobenius(0), a);
        assert_eq!(a.frobenius(F::DEGREE), a);
    }

    let expected_sum = samples.iter().copied().fold(zero, |acc, x| acc + x);
    let expected_prod = samples.iter().copied().fold(one, |acc, x| acc * x);
    assert_eq!(samples.iter().copied().sum::<Elem<F>>(), expected_sum);
    assert_eq!(samples.iter().copied().product::<Elem<F>>(), expected_prod);

    for &a in samples {
        for &b in samples {
            assert_eq!(a.cmp(&b), a.to_index().cmp(&b.to_index()));
        }
    }

    assert_eq!(Elem::<F>::from_nat_mod_char(0u64), zero);
    assert_eq!(Elem::<F>::from_nat_mod_char(1u64), one);
    assert_eq!(Elem::<F>::from_nat_mod_char(F::CHARACTERISTIC), zero);
}

#[test]
fn montgomery_ord_and_hash_ignore_internal_representation() {
    // For p = 2^128 - 159, Montgomery radix R = 159 mod p.
    // Hence inv(159) has Montgomery storage == 1 < 159 == ONE's storage,
    // yet canonically inv(159) > ONE.
    let one_128 = Elem::<Prime128>::ONE;
    let r_inv_128 = Elem::<Prime128>::from_raw(Uint::from_u64(159)).inv();
    assert!(r_inv_128 > one_128);
    assert_eq!(
        r_inv_128.cmp(&one_128),
        r_inv_128.to_index().cmp(&one_128.to_index())
    );

    // For p = 2^512 - 569, Montgomery radix R = 569 mod p.
    let one_512 = Elem::<Prime512>::ONE;
    let r_inv_512 = Elem::<Prime512>::from_raw(Uint::from_u64(569)).inv();
    assert!(r_inv_512 > one_512);
    assert_eq!(
        r_inv_512.cmp(&one_512),
        r_inv_512.to_index().cmp(&one_512.to_index())
    );

    // Also verify Hash matches decoded canonical value across unreduced inputs.
    let wrapped = Elem::<Prime128>::from_raw(Uint::from_limbs(P128_LIMBS));
    assert_eq!(wrapped, Elem::<Prime128>::ZERO);
    assert_eq!(hash_of(&wrapped), hash_of(&Elem::<Prime128>::ZERO));

    let a256 = Elem::<Prime256>::from_raw(Uint::from_u64(7));
    let mut p254_plus_7 = P254_LIMBS;
    p254_plus_7[0] += 7;
    let unreduced_256 = Elem::<Prime256>::from_raw(Uint::from_limbs(p254_plus_7));
    assert_eq!(unreduced_256, a256);
    assert_eq!(hash_of(&unreduced_256), hash_of(&a256));
}

#[test]
fn backend_query_and_butterfly_smoke() {
    let _proc_backend = fgf::backend();
    assert_eq!(fgf::backend_for::<SmallPrime8>(), fgf::Backend::Scalar);
    assert_eq!(fgf::backend_for::<Prime256>(), fgf::Backend::Scalar);
    assert_eq!(fgf::backend_for::<Poly8>(), fgf::backend());
    assert_eq!(fgf::backend_for::<QuadSmall>(), fgf::Backend::Scalar);

    // DIT butterfly rows over QuadSmall: 1 paired row of 2-element lanes
    let tw = Elem::<QuadSmall>::from_raw([20, 1]);
    let u = Elem::<QuadSmall>::from_raw([12, 34]);
    let v = Elem::<QuadSmall>::from_raw([56, 78]);
    let row_len = QuadSmall::BYTES * 2;
    let mut rows = [0u8; QuadSmall::BYTES * 4];
    QuadSmall::encode(&mut rows[0..QuadSmall::BYTES], u);
    QuadSmall::encode(&mut rows[QuadSmall::BYTES..2 * QuadSmall::BYTES], v);
    QuadSmall::encode(&mut rows[2 * QuadSmall::BYTES..3 * QuadSmall::BYTES], v);
    QuadSmall::encode(&mut rows[3 * QuadSmall::BYTES..4 * QuadSmall::BYTES], u);
    let (lo, hi) = rows.split_at_mut(row_len);
    fgf::ops::butterfly_dit_assign_rows::<QuadSmall>(lo, hi, row_len, &[tw]);
    assert_eq!(QuadSmall::decode(&rows[0..QuadSmall::BYTES]), u + tw * v);
    assert_eq!(
        QuadSmall::decode(&rows[QuadSmall::BYTES..2 * QuadSmall::BYTES]),
        v + tw * u
    );
    assert_eq!(
        QuadSmall::decode(&rows[2 * QuadSmall::BYTES..3 * QuadSmall::BYTES]),
        u - tw * v
    );
    assert_eq!(
        QuadSmall::decode(&rows[3 * QuadSmall::BYTES..4 * QuadSmall::BYTES]),
        v - tw * u
    );
}

#[test]
fn gf1_components_narrowest_word_wire_fixtures() {
    let g0 = Elem::<Gf1>::ZERO;
    let g1 = Elem::<Gf1>::ONE;

    // Locked Decision A1 wire byte widths: narrowest unsigned word (1/2/4/8 B).
    assert_eq!(Gf1Comp17::BYTES, 4);
    assert_eq!(Gf1Comp17::STORAGE_BITS, 17);
    assert_eq!(Gf1Comp24::BYTES, 4);
    assert_eq!(Gf1Comp24::STORAGE_BITS, 24);
    assert_eq!(Gf1Comp33::BYTES, 8);
    assert_eq!(Gf1Comp33::STORAGE_BITS, 33);
    assert_eq!(Gf1Comp48::BYTES, 8);
    assert_eq!(Gf1Comp48::STORAGE_BITS, 48);
    assert_eq!(ExtGf1Comp17_2::BYTES, 8);
    assert_eq!(ExtGf1Comp17_2::STORAGE_BITS, 34);
    assert_eq!(ExtGf1Comp24_2::BYTES, 8);
    assert_eq!(ExtGf1Comp24_2::STORAGE_BITS, 48);

    // 1. D = 17 (4B): bits 0..17 live, bits 17..32 padding (byte 2 bits 1..7 + all of byte 3).
    let mut c17_a = [g0; 17];
    c17_a[0] = g1;
    c17_a[9] = g1;
    c17_a[16] = g1;
    let e17_a = Gf1Comp17::from_components(c17_a);
    let mut c17_b = [g0; 17];
    c17_b[1] = g1;
    c17_b[15] = g1;
    let e17_b = Gf1Comp17::from_components(c17_b);

    let mut enc17 = [0xFFu8; 4];
    Gf1Comp17::encode(&mut enc17, e17_a);
    assert_eq!(enc17, [0x01, 0x02, 0x01, 0x00]);
    assert_eq!(Gf1Comp17::decode(&[0x01, 0x02, 0xFF, 0xFF]), e17_a);
    assert_eq!(
        Gf1Comp17::decode(&[0x00, 0x00, 0xFE, 0xFF]),
        Elem::<Gf1Comp17>::ZERO
    );

    // Adjacent 2-lane buffer at exact 4-byte stride (offsets 0 and 4, NOT 3!).
    let mut two17 = [0u8; 8];
    two17[..4].copy_from_slice(&[0x01, 0x02, 0xFF, 0xFF]); // dirty e17_a at byte offset 0..4
    two17[4..8].copy_from_slice(&[0x02, 0x80, 0xFE, 0xAA]); // dirty e17_b at byte offset 4..8
    assert_eq!(Gf1Comp17::decode(&two17[0..4]), e17_a);
    assert_eq!(Gf1Comp17::decode(&two17[4..8]), e17_b);
    fgf::ops::canonicalize_assign::<Gf1Comp17>(&mut two17);
    assert_eq!(two17, [0x01, 0x02, 0x01, 0x00, 0x02, 0x80, 0x00, 0x00]);
    verify_field_axioms_core(&[
        Elem::<Gf1Comp17>::ZERO,
        Elem::<Gf1Comp17>::ONE,
        e17_a,
        e17_b,
    ]);
    verify_buffer_roundtrip_and_padding(&[
        Elem::<Gf1Comp17>::ZERO,
        Elem::<Gf1Comp17>::ONE,
        e17_a,
        e17_b,
    ]);

    // 2. D = 24 (4B): bytes 0..3 live, byte 3 padding.
    let mut c24_a = [g0; 24];
    c24_a[0] = g1;
    c24_a[17] = g1;
    c24_a[23] = g1;
    let e24_a = Gf1Comp24::from_components(c24_a);
    let mut c24_b = [g0; 24];
    c24_b[8] = g1;
    c24_b[22] = g1;
    let e24_b = Gf1Comp24::from_components(c24_b);

    let mut enc24 = [0xFFu8; 4];
    Gf1Comp24::encode(&mut enc24, e24_a);
    assert_eq!(enc24, [0x01, 0x00, 0x82, 0x00]);
    assert_eq!(Gf1Comp24::decode(&[0x01, 0x00, 0x82, 0xFF]), e24_a);
    assert_eq!(
        Gf1Comp24::decode(&[0x00, 0x00, 0x00, 0xFF]),
        Elem::<Gf1Comp24>::ZERO
    );

    let mut two24 = [0x01, 0x00, 0x82, 0xCC, 0x00, 0x01, 0x40, 0xFF];
    assert_eq!(Gf1Comp24::decode(&two24[0..4]), e24_a);
    assert_eq!(Gf1Comp24::decode(&two24[4..8]), e24_b);
    fgf::ops::canonicalize_assign::<Gf1Comp24>(&mut two24);
    assert_eq!(two24, [0x01, 0x00, 0x82, 0x00, 0x00, 0x01, 0x40, 0x00]);
    verify_buffer_roundtrip_and_padding(&[
        Elem::<Gf1Comp24>::ZERO,
        Elem::<Gf1Comp24>::ONE,
        e24_a,
        e24_b,
    ]);

    // 3. D = 33 (8B): bits 0..33 live, bits 33..64 padding (byte 4 bits 1..7 + bytes 5..8).
    let mut c33_a = [g0; 33];
    c33_a[0] = g1;
    c33_a[32] = g1;
    let e33_a = Gf1Comp33::from_components(c33_a);
    let mut c33_b = [g0; 33];
    c33_b[13] = g1;
    let e33_b = Gf1Comp33::from_components(c33_b);

    let mut enc33 = [0xFFu8; 8];
    Gf1Comp33::encode(&mut enc33, e33_a);
    assert_eq!(enc33, [0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00]);
    assert_eq!(
        Gf1Comp33::decode(&[0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]),
        e33_a
    );
    assert_eq!(
        Gf1Comp33::decode(&[0x00, 0x00, 0x00, 0x00, 0xFE, 0xFF, 0xFF, 0xFF]),
        Elem::<Gf1Comp33>::ZERO
    );

    // Adjacent 2-lane buffer at exact 8-byte stride (offsets 0 and 8, NOT 5!).
    let mut two33 = [0u8; 16];
    two33[..8].copy_from_slice(&[0x01, 0x00, 0x00, 0x00, 0xFF, 0xAA, 0xBB, 0xCC]);
    two33[8..16].copy_from_slice(&[0x00, 0x20, 0x00, 0x00, 0xFE, 0x11, 0x22, 0x33]);
    assert_eq!(Gf1Comp33::decode(&two33[0..8]), e33_a);
    assert_eq!(Gf1Comp33::decode(&two33[8..16]), e33_b);
    fgf::ops::canonicalize_assign::<Gf1Comp33>(&mut two33);
    assert_eq!(
        two33,
        [
            0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00
        ]
    );
    verify_buffer_roundtrip_and_padding(&[
        Elem::<Gf1Comp33>::ZERO,
        Elem::<Gf1Comp33>::ONE,
        e33_a,
        e33_b,
    ]);

    // 4. D = 48 (8B): bytes 0..6 live, bytes 6..8 padding.
    let mut c48_a = [g0; 48];
    c48_a[0] = g1;
    c48_a[47] = g1;
    let e48_a = Gf1Comp48::from_components(c48_a);
    let mut c48_b = [g0; 48];
    c48_b[5] = g1;
    c48_b[40] = g1;
    let e48_b = Gf1Comp48::from_components(c48_b);

    let mut enc48 = [0xFFu8; 8];
    Gf1Comp48::encode(&mut enc48, e48_a);
    assert_eq!(enc48, [0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00]);
    assert_eq!(
        Gf1Comp48::decode(&[0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF]),
        e48_a
    );
    assert_eq!(
        Gf1Comp48::decode(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF]),
        Elem::<Gf1Comp48>::ZERO
    );

    let mut two48 = [0u8; 16];
    two48[..8].copy_from_slice(&[0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0xFF, 0xEE]);
    two48[8..16].copy_from_slice(&[0x20, 0x00, 0x00, 0x00, 0x00, 0x01, 0xDD, 0xCC]);
    assert_eq!(Gf1Comp48::decode(&two48[0..8]), e48_a);
    assert_eq!(Gf1Comp48::decode(&two48[8..16]), e48_b);
    fgf::ops::canonicalize_assign::<Gf1Comp48>(&mut two48);
    assert_eq!(
        two48,
        [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00
        ]
    );
    verify_buffer_roundtrip_and_padding(&[
        Elem::<Gf1Comp48>::ZERO,
        Elem::<Gf1Comp48>::ONE,
        e48_a,
        e48_b,
    ]);

    // 5. Nested component extensions (`ExtGf1Comp17_2` 8B / 34b, `ExtGf1Comp24_2` 8B / 48b).
    let nested17 = ExtGf1Comp17_2::from_components([e17_a, e17_b]);
    let mut enc_n17 = [0xFFu8; 8];
    ExtGf1Comp17_2::encode(&mut enc_n17, nested17);
    assert_eq!(enc_n17, [0x01, 0x02, 0x01, 0x00, 0x02, 0x80, 0x00, 0x00]);
    assert_eq!(
        ExtGf1Comp17_2::decode(&[0x01, 0x02, 0xFF, 0xAA, 0x02, 0x80, 0xFE, 0x55]),
        nested17
    );
    assert_eq!(
        ExtGf1Comp17_2::decode(&[0x00, 0x00, 0xFE, 0xFF, 0x00, 0x00, 0xFE, 0xFF]),
        Elem::<ExtGf1Comp17_2>::ZERO
    );
    verify_field_axioms_core(&[
        Elem::<ExtGf1Comp17_2>::ZERO,
        Elem::<ExtGf1Comp17_2>::ONE,
        nested17,
        ExtGf1Comp17_2::from_components([e17_b, e17_a]),
    ]);

    let nested24 = ExtGf1Comp24_2::from_components([e24_a, e24_b]);
    let mut enc_n24 = [0xFFu8; 8];
    ExtGf1Comp24_2::encode(&mut enc_n24, nested24);
    assert_eq!(enc_n24, [0x01, 0x00, 0x82, 0x00, 0x00, 0x01, 0x40, 0x00]);
    assert_eq!(
        ExtGf1Comp24_2::decode(&[0x01, 0x00, 0x82, 0xFF, 0x00, 0x01, 0x40, 0xEE]),
        nested24
    );
    verify_field_axioms_core(&[
        Elem::<ExtGf1Comp24_2>::ZERO,
        Elem::<ExtGf1Comp24_2>::ONE,
        nested24,
        ExtGf1Comp24_2::from_components([e24_b, e24_a]),
    ]);
}
