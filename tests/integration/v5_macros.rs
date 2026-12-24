//! Comprehensive tests for UOW-04: `fgf::field!`, `fgf::elem!`, launch size-cap
//! enforcement/MSRV `const` eval, all 15 shipped fields and their preserved
//! 4.x `const fn` surfaces, and E0 compile-fail diagnostics.

use core::fmt::Write as _;
use fgf::binary::{
    Aes8, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1, Rijndael16,
    Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::{ExtensionField, QuadMersenne31};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat};

// ---------------------------------------------------------------------------
// Hygiene under `#![deny(missing_docs)]` and `#![deny(unnameable_types)]`
// ---------------------------------------------------------------------------

mod strict_docs {
    #![deny(missing_docs)]
    #![deny(unnameable_types)]

    fgf::field! {
        /// A prime field of 127 bits (`2^128 - 159` or `2^127 - 1`).
        pub Fq = prime(0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, probable_prime = true);
        /// Quadratic extension `t^2 + 1 = 0` over `Fq`.
        pub Fq2 = extension(Fq, [1, 0]);
        /// Cubic extension `t^3 - (2 + u) = 0` over `Fq2`.
        pub Fq6 = extension(Fq2, [[-2, -1], 0, 0]);
        /// Degree-8 binary polynomial field `0x12D`.
        pub(crate) Dm8 = binary(0x12D, generator = 0x02);
        /// Degree-12 binary polynomial field `0x1053`.
        pub(super) G12 = binary(0x1053);
        /// Packed quadratic extension over `Dm8`.
        K16 = extension(Dm8, [0x20, 0x01], storage = packed);
    }

    pub(crate) const fn check_private_k16() -> fgf::Elem<K16> {
        fgf::elem!(K16, [0x20, 0x01])
    }
}

// ---------------------------------------------------------------------------
// Declarations covering options in arbitrary order, bases, Lucas upgrade, etc.
// ---------------------------------------------------------------------------

fgf::field! {
    /// Lucas-proven 127-bit Mersenne prime WITHOUT `probable_prime = true`.
    pub M127Proven = prime(
        0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        generator = 43,
        group_order_factors = [
            2, 3, 3, 3, 7, 7, 19, 43, 73, 127, 337, 5419, 92737, 649657, 77158673929
        ],
        name = "Mersenne127-Lucas",
    );

    /// Small prime with `TWO_ADICITY == 1` (`p = 11`): auto-derives `TWO_ADIC_ROOT = -ONE`.
    pub PrimeS1 = prime(11, generator = 2);

    /// Small prime with `TWO_ADICITY >= 2` (`p = 17`): auto-derives `TWO_ADIC_ROOT` from generator.
    pub PrimeS4FromGen = prime(17, generator = 3);

    /// `p = 17` with explicit `two_adic_root` and NO generator (`HasTwoAdicRoot` without `HasGenerator`).
    pub PrimeS4ExplicitRoot = prime(17, two_adic_root = 3);

    /// `p = 17` with BOTH `generator` and matching explicit `two_adic_root` (-3 mod 17 == 14).
    pub PrimeS4Both = prime(17, two_adic_root = -3, generator = 14);

    /// Distinct nominal re-declarations of shipped presentations (`Mersenne31` and `Aes8`).
    pub UserM31Copy = prime(0x7FFF_FFFF, name = "User M31 Copy", generator = 7);
    pub UserAesCopy = binary(0x11B, name = "User AES Copy", generator = 0x03);

    /// Normal and Cantor ordered binary bases (literals take poly-basis words).
    pub Norm8 = binary(0x11B, basis = normal(0x20), generator = 0x03);
    pub Cant8 = binary(0x11B, generator = 0x03, basis = cantor(0x20));

    /// Packed extension over Normal basis & Components extension over Cantor basis.
    pub Norm16 = extension(Norm8, [0x20, 0x01], storage = packed);
    pub Cant16Comp = extension(Cant8, [0x20, 0x01], storage = components);

    /// Shipped base resolved both unqualified and module-qualified.
    pub ExtOverM31 = extension(Mersenne31, [1, 0]);
    pub ExtOverQualifiedAes = extension(fgf::binary::Aes8, [0x20, 0x01], storage = packed);
    pub ExtOverModRs = extension(fgf::binary::Rs8, [0x20, 0x01], storage = components);

    /// Component and packed extensions over `Gf1` (`deg = 5`).
    pub Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0]);
    pub Gf1Pack5 = extension(Gf1, [1, 0, 1, 0, 0], storage = packed);

    /// Max launch prime width: 512-bit prime.
    pub LaunchMaxP512 = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    pub P512_2 = extension(LaunchMaxP512, [1, 0]);
    pub P512_4 = extension(P512_2, [[-1, -2], 0]);
    pub P512_8 = extension(P512_4, [[0, [-1, 0]], 0]);

    /// Flat degree-64 prime extension (`2^64 - 83 ≡ 1 mod 4`, `t^64 - 2` irreducible).
    pub P64Mod1 = prime(0xffff_ffff_ffff_ffad);
    pub OddDeg64 = extension(
        P64Mod1,
        [
            -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
}

#[test]
fn shipped_fields_metadata_generators_and_roots() {
    assert_eq!(Mersenne31::NAME, "GF(2^31 - 1)");
    assert_eq!(Goldilocks::NAME, "GF(2^64 - 2^32 + 1)");
    assert_eq!(Gf1::NAME, "GF(2)");
    assert_eq!(Aes8::NAME, "GF(2^8)/0x11B");
    assert_eq!(Rs8::NAME, "GF(2^8)/0x11D");
    assert_eq!(Rijndael16::NAME, "GF(2^16)");
    assert_eq!(Rijndael32::NAME, "GF(2^32)");
    assert_eq!(Rijndael64::NAME, "GF(2^64)");
    assert_eq!(FanPaar2::NAME, "Fan-Paar GF(2^2)");
    assert_eq!(FanPaar4::NAME, "Fan-Paar GF(2^4)");
    assert_eq!(FanPaar8::NAME, "Fan-Paar GF(2^8)");
    assert_eq!(FanPaar16::NAME, "Fan-Paar GF(2^16)");
    assert_eq!(FanPaar32::NAME, "Fan-Paar GF(2^32)");
    assert_eq!(FanPaar64::NAME, "Fan-Paar GF(2^64)");
    assert_eq!(QuadMersenne31::NAME, "GF((2^31 - 1)^2)");

    assert_eq!(Elem::<Mersenne31>::GENERATOR.to_raw(), 7);
    assert_eq!(Elem::<Goldilocks>::GENERATOR.to_raw(), 7);
    assert_eq!(Elem::<Gf1>::GENERATOR.to_raw(), 1);
    assert_eq!(Elem::<Aes8>::GENERATOR.to_raw(), 0x03);
    assert_eq!(Elem::<Rs8>::GENERATOR.to_raw(), 0x02);
    assert_eq!(Elem::<Rijndael16>::GENERATOR.to_raw(), 0x0108);
    assert_eq!(Elem::<Rijndael32>::GENERATOR.to_raw(), 0x0001_0002);
    assert_eq!(
        Elem::<Rijndael64>::GENERATOR.to_raw(),
        0x0000_0001_0000_0004
    );
    assert_eq!(Elem::<FanPaar2>::GENERATOR.to_raw(), 0x2);
    assert_eq!(Elem::<FanPaar4>::GENERATOR.to_raw(), 0x7);
    assert_eq!(Elem::<FanPaar8>::GENERATOR.to_raw(), 0x2d);
    assert_eq!(Elem::<FanPaar16>::GENERATOR.to_raw(), 0xe2de);
    assert_eq!(Elem::<FanPaar32>::GENERATOR.to_raw(), 0x03e2_1cea);
    assert_eq!(Elem::<FanPaar64>::GENERATOR.to_raw(), 0x070f_870d_cd9c_1d88);
    assert_eq!(Elem::<QuadMersenne31>::GENERATOR.to_raw(), [1, 12]);

    // Check Two-adic roots on Mersenne31, Goldilocks, QuadMersenne31
    assert_eq!(Mersenne31::TWO_ADICITY, 1);
    assert_eq!(Elem::<Mersenne31>::TWO_ADIC_ROOT.to_raw(), 0x7FFF_FFFE);

    assert_eq!(Goldilocks::TWO_ADICITY, 32);
    let gl_r = Elem::<Goldilocks>::TWO_ADIC_ROOT;
    assert_eq!(gl_r.pow(1u64 << 31), -Elem::<Goldilocks>::ONE);
    assert_eq!(gl_r.pow(1u64 << 32), Elem::<Goldilocks>::ONE);

    assert_eq!(QuadMersenne31::TWO_ADICITY, 32);
    let qm_r = Elem::<QuadMersenne31>::TWO_ADIC_ROOT;
    assert_eq!(qm_r.pow(1u64 << 31), -Elem::<QuadMersenne31>::ONE);
    assert_eq!(qm_r.pow(1u64 << 32), Elem::<QuadMersenne31>::ONE);
}

#[test]
fn shipped_fields_display_conventions() {
    let mut s = String::new();

    s.clear();
    let _ = write!(s, "{}", Elem::<Gf1>::ZERO);
    assert_eq!(s, "0");
    s.clear();
    let _ = write!(s, "{}", Elem::<Gf1>::ONE);
    assert_eq!(s, "1");

    s.clear();
    let _ = write!(s, "{}", Elem::<Aes8>::GENERATOR);
    assert_eq!(s, "03");
    s.clear();
    let _ = write!(s, "{}", Elem::<Rs8>::GENERATOR);
    assert_eq!(s, "02");

    s.clear();
    let _ = write!(s, "{}", Elem::<FanPaar2>::GENERATOR);
    assert_eq!(s, "2");
    s.clear();
    let _ = write!(s, "{}", Elem::<FanPaar4>::GENERATOR);
    assert_eq!(s, "7");
    s.clear();
    let _ = write!(s, "{}", Elem::<FanPaar8>::GENERATOR);
    assert_eq!(s, "2d");
    s.clear();
    let _ = write!(s, "{}", Elem::<FanPaar16>::GENERATOR);
    assert_eq!(s, "e2de");
    s.clear();
    let _ = write!(s, "{}", Elem::<FanPaar32>::GENERATOR);
    assert_eq!(s, "03e21cea");
    s.clear();
    let _ = write!(s, "{}", Elem::<FanPaar64>::GENERATOR);
    assert_eq!(s, "070f870dcd9c1d88");

    s.clear();
    let _ = write!(s, "{}", Elem::<Rijndael16>::GENERATOR);
    assert_eq!(s, "0108");
    s.clear();
    let _ = write!(s, "{}", Elem::<Rijndael32>::GENERATOR);
    assert_eq!(s, "00010002");
    s.clear();
    let _ = write!(s, "{}", Elem::<Rijndael64>::GENERATOR);
    assert_eq!(s, "0000000100000004");

    // Declared `binary` uses standard 0x... uppercase word-padded Display.
    s.clear();
    let _ = write!(s, "{}", Elem::<strict_docs::Dm8>::from_raw(0xAB));
    assert_eq!(s, "0xAB");
    s.clear();
    let _ = write!(s, "{}", Elem::<strict_docs::G12>::from_raw(0x0ABC));
    assert_eq!(s, "0x0ABC");
}

// Compile-time evaluation of preserved 4.x inherent const surfaces on shipped towers
const CONST_QM_EXPR: Elem<QuadMersenne31> = {
    let x = Elem::<QuadMersenne31>::from_raw([3, 5]);
    let y = Elem::<QuadMersenne31>::from_components([
        Elem::<Mersenne31>::from_raw(7),
        Elem::<Mersenne31>::from_raw(12),
    ]);
    assert!(Elem::<QuadMersenne31>::I.square().to_raw()[0] == 0x7FFF_FFFE);
    assert!(x.conjugate().to_components()[1].to_raw() == 0x7FFF_FFFA);
    assert!(x.norm().to_raw() == 34);
    let b = x.to_bytes();
    assert!(Elem::<QuadMersenne31>::from_bytes(b).to_raw()[0] == 3);
    x.mul(y)
        .div(y)
        .add(Elem::<QuadMersenne31>::I)
        .sub(Elem::<QuadMersenne31>::I)
        .canonical()
        .inv()
        .const_pow(Nat::from_u64(5))
};

const _: () = {
    assert!(!CONST_QM_EXPR.is_zero() && !Elem::<QuadMersenne31>::I.is_one());
    let r16 = Elem::<Rijndael16>::from_raw(0x1B70);
    let r32 = Elem::<Rijndael32>::from_raw(0x5555_5555);
    let r64 = Elem::<Rijndael64>::from_raw(0x0123_4567_89AB_CDEF);
    assert!(r16.mul(r16.inv()).is_one());
    assert!(r32.mul(r32.inv()).is_one());
    assert!(r64.mul(r64.inv()).is_one());
    assert!(r16.const_pow(Nat::from_u64(0)).is_one());

    let f2 = Elem::<FanPaar2>::from_raw(0x3);
    let f4 = Elem::<FanPaar4>::from_raw(0x9);
    let f8 = Elem::<FanPaar8>::from_raw(0x1b);
    let f16 = Elem::<FanPaar16>::from_raw(0x48a8);
    let f32 = Elem::<FanPaar32>::from_raw(0x1234_5678);
    let f64 = Elem::<FanPaar64>::from_raw(0xc84d_6191_1083_1cef);
    assert!(f2.mul(f2.inv()).is_one());
    assert!(f4.mul(f4.inv()).is_one());
    assert!(f8.mul(Elem::<FanPaar8>::from_raw(0xa8)).to_raw() == 0x09);
    assert!(f8.mul_alpha().to_raw() == f8.mul(Elem::<FanPaar8>::from_raw(0x10)).to_raw());
    assert!(f16.mul(Elem::<FanPaar16>::from_raw(0xf8a4)).to_raw() == 0x3656);
    assert!(f16.mul_alpha().to_raw() == f16.mul(Elem::<FanPaar16>::from_raw(0x0100)).to_raw());
    assert!(f32.mul(Elem::<FanPaar32>::from_raw(0x9abcdef0)).to_raw() == 0x9f77_a270);
    assert!(f32.mul_alpha().to_raw() == f32.mul(Elem::<FanPaar32>::from_raw(0x0001_0000)).to_raw());
    assert!(
        f64.mul(Elem::<FanPaar64>::from_raw(0x0000_0000_0000_a14f))
            .to_raw()
            == 0x3565_086d_6b9e_f595
    );
    assert!(Elem::<FanPaar2>::from_bytes(f2.to_bytes()).to_raw() == f2.to_raw());
    assert!(Elem::<FanPaar4>::from_bytes(f4.to_bytes()).to_raw() == f4.to_raw());
    let [c0, c1] = f64.to_components();
    assert!(Elem::<FanPaar64>::from_components([c0, c1]).to_raw() == f64.to_raw());
};

#[test]
fn shipped_const_and_runtime_surfaces_agree() {
    assert_eq!(Elem::<FanPaar2>::from_raw(0xFF).to_raw(), 0x3);
    assert_eq!(Elem::<FanPaar4>::from_raw(0xFF).to_raw(), 0xF);
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([3, 5]).pow(0),
        Elem::<QuadMersenne31>::ONE
    );

    let x = Elem::<Rijndael64>::from_raw(0x0123_4567_89AB_CDEF);
    assert_eq!(x.const_pow(Nat::from_u64(17)), x.pow(17));
    assert_eq!(x.inv(), FieldElem::inv(x));

    // Byte encoding round-trip through FieldBuffer
    let qm = Elem::<QuadMersenne31>::from_raw([7, 13]);
    let mut buf8 = [0u8; 8];
    QuadMersenne31::encode(&mut buf8, qm);
    assert_eq!(buf8, qm.to_bytes());
    assert_eq!(QuadMersenne31::decode(&buf8), qm);

    // Non-interference between const_pow and FieldElem::pow
    assert_eq!(
        Elem::<FanPaar16>::from_raw(0xf8a4).pow(2),
        Elem::<FanPaar16>::from_raw(0xe7e6)
    );
}

// ---------------------------------------------------------------------------
// `fgf::elem!` across every family and nested towers in `const` context
// ---------------------------------------------------------------------------

const CONST_FQ_NEG: Elem<strict_docs::Fq> = fgf::elem!(strict_docs::Fq, -5);
const CONST_FQ2: Elem<strict_docs::Fq2> = fgf::elem!(strict_docs::Fq2, [-2, -1]);
const CONST_FQ6: Elem<strict_docs::Fq6> = fgf::elem!(strict_docs::Fq6, [[-2, -1], 0, 0]);
const CONST_K16: Elem<Rijndael16> = fgf::elem!(Rijndael16, [0x20, 0x01]);
const CONST_R64_GEN: Elem<Rijndael64> =
    fgf::elem!(Rijndael64, [[[0x04, 0x00], 0], [[0x01, 0x00], 0]]);
const CONST_FP8_GEN: Elem<FanPaar8> = fgf::elem!(FanPaar8, [[[1, 0], [1, 1]], [[0, 1], 0]]);
const CONST_NORM_ONE: Elem<Norm8> = fgf::elem!(Norm8, 1);
const CONST_NORM_GEN: Elem<Norm8> = fgf::elem!(Norm8, 0x03);
const CONST_NORM_X57: Elem<Norm8> = fgf::elem!(Norm8, 0x57);
const CONST_CANT_ONE: Elem<Cant8> = fgf::elem!(Cant8, 1);
const CONST_CANT_GEN: Elem<Cant8> = fgf::elem!(Cant8, 0x03);
const CONST_NORM16_NESTED: Elem<Norm16> = fgf::elem!(Norm16, [0x01, 0x03]);
const CONST_CANT16_NESTED: Elem<Cant16Comp> = fgf::elem!(Cant16Comp, [0x01, 0x03]);
const CONST_GF1_ZERO: Elem<Gf1> = fgf::elem!(Gf1, 0);
const CONST_GF1_ONE: Elem<Gf1> = fgf::elem!(Gf1, 1);
const CONST_P512_VAL: Elem<LaunchMaxP512> = fgf::elem!(LaunchMaxP512, -0x1234_5678);
const CONST_P512_INV: Elem<LaunchMaxP512> = CONST_P512_VAL.inv();
const CONST_P512_POW_MAX: Elem<LaunchMaxP512> =
    CONST_P512_VAL.const_pow(Nat::from_limbs(LaunchMaxP512::GROUP_ORDER.as_limbs()));
const CONST_P512_8_VAL: Elem<P512_8> = fgf::elem!(P512_8, [[[1, 2], 0], [0, [-1, 3]]]);
const CONST_DEG64_VAL: Elem<OddDeg64> = fgf::elem!(
    OddDeg64,
    [
        -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ]
);

#[test]
fn elem_macro_const_values_and_towers() {
    assert_eq!(
        CONST_FQ_NEG + fgf::elem!(strict_docs::Fq, 5),
        Elem::<strict_docs::Fq>::ZERO
    );
    assert_eq!(
        CONST_FQ2,
        strict_docs::Fq2::from_components([
            fgf::elem!(strict_docs::Fq, -2),
            fgf::elem!(strict_docs::Fq, -1),
        ])
    );
    let [c0, c1, c2] = strict_docs::Fq6::to_components(CONST_FQ6);
    assert_eq!(c0, CONST_FQ2);
    assert_eq!(c1, Elem::<strict_docs::Fq2>::ZERO);
    assert_eq!(c2, Elem::<strict_docs::Fq2>::ZERO);

    assert_eq!(CONST_K16.to_raw(), 0x0120);
    assert_eq!(CONST_R64_GEN, Elem::<Rijndael64>::GENERATOR);
    assert_eq!(CONST_FP8_GEN, Elem::<FanPaar8>::GENERATOR);

    // Normal & Cantor take polynomial-basis coordinate words in `elem!` / `generator` /
    // extension `relation`, while `from_raw`/`to_raw` expose the field's own basis words.
    assert_eq!(CONST_NORM_ONE, Elem::<Norm8>::ONE);
    assert_eq!(Elem::<Norm8>::ONE.to_raw(), 0xff);
    assert_ne!(CONST_NORM_ONE.to_raw(), 1);
    assert_eq!(CONST_NORM_GEN, Elem::<Norm8>::GENERATOR);
    assert_ne!(CONST_NORM_GEN.to_raw(), 0x03);
    assert_ne!(CONST_NORM_X57.to_raw(), 0x57);
    assert_eq!(
        CONST_NORM_X57 + CONST_NORM_ONE,
        fgf::elem!(Norm8, 0x56),
        "poly XOR matches field addition in Norm8"
    );
    assert_eq!(CONST_CANT_ONE, Elem::<Cant8>::ONE);
    assert_eq!(CONST_CANT_GEN, Elem::<Cant8>::GENERATOR);
    assert_ne!(CONST_CANT_GEN.to_raw(), 0x03);
    assert_eq!(
        CONST_CANT_GEN + CONST_CANT_ONE,
        fgf::elem!(Cant8, 0x02),
        "poly XOR matches field addition in Cant8"
    );
    assert_eq!(
        Norm16::to_components(CONST_NORM16_NESTED),
        [CONST_NORM_ONE, CONST_NORM_GEN]
    );
    assert_eq!(
        CONST_NORM16_NESTED.to_raw(),
        u16::from(CONST_NORM_ONE.to_raw()) | (u16::from(CONST_NORM_GEN.to_raw()) << 8)
    );
    assert_ne!(CONST_NORM16_NESTED.to_raw(), 0x0301);
    assert_eq!(
        Cant16Comp::to_components(CONST_CANT16_NESTED),
        [CONST_CANT_ONE, CONST_CANT_GEN]
    );
    assert_eq!(
        CONST_CANT16_NESTED.to_raw(),
        [CONST_CANT_ONE.to_raw(), CONST_CANT_GEN.to_raw()]
    );
    assert_eq!(CONST_GF1_ZERO, Elem::<Gf1>::ZERO);
    assert_eq!(CONST_GF1_ONE, Elem::<Gf1>::ONE);

    assert_eq!(strict_docs::check_private_k16().to_raw(), 0x0120);

    // Launch max 512-bit prime + 4096-bit order extension + degree-64 prime extension
    assert_eq!(CONST_P512_VAL * CONST_P512_INV, Elem::<LaunchMaxP512>::ONE);
    assert_eq!(CONST_P512_POW_MAX, Elem::<LaunchMaxP512>::ONE);
    assert_eq!(P512_8::DEGREE, 8);
    assert_eq!(P512_8::ORDER.bits(), 4096);
    assert_ne!(CONST_P512_8_VAL, Elem::<P512_8>::ZERO);
    assert_eq!(OddDeg64::DEGREE, 64);
    assert_ne!(CONST_DEG64_VAL, Elem::<OddDeg64>::ZERO);

    // Distinct nominal types matching shipped presentations
    assert_eq!(UserM31Copy::NAME, "User M31 Copy");
    assert_eq!(UserAesCopy::NAME, "User AES Copy");
    assert_eq!(Elem::<UserM31Copy>::GENERATOR.to_raw(), 7);
    assert_eq!(Elem::<UserAesCopy>::GENERATOR.to_raw(), 0x03);
    assert_eq!(ExtOverM31::NAME, "GF(2^31 - 1)^2");
    assert_eq!(ExtOverQualifiedAes::NAME, "GF(2^8)/0x11B^2");
    assert_eq!(ExtOverModRs::NAME, "GF(2^8)/0x11D^2");

    // Gf1 extensions (Components vs Packed)
    assert_eq!(Gf1Comp5::BYTES, 1);
    assert_eq!(Gf1Pack5::BYTES, 1);
    let gc = fgf::elem!(Gf1Comp5, [0, 1, 0, 0, 0]);
    let gp = fgf::elem!(Gf1Pack5, [0, 1, 0, 0, 0]);
    assert_eq!(gc.pow(5), gc.pow(2) + gc.pow(0));
    assert_eq!(gp.to_raw(), 2);

    // HasGenerator / HasTwoAdicRoot checks
    assert_eq!(Elem::<M127Proven>::GENERATOR.to_raw().as_limbs()[0], 43);
    assert_eq!(M127Proven::TWO_ADICITY, 1);
    assert_eq!(Elem::<M127Proven>::TWO_ADIC_ROOT, -Elem::<M127Proven>::ONE);

    assert_eq!(PrimeS1::TWO_ADICITY, 1);
    assert_eq!(Elem::<PrimeS1>::TWO_ADIC_ROOT, -Elem::<PrimeS1>::ONE);

    assert_eq!(PrimeS4FromGen::TWO_ADICITY, 4);
    assert_eq!(
        Elem::<PrimeS4FromGen>::TWO_ADIC_ROOT.pow(8),
        -Elem::<PrimeS4FromGen>::ONE
    );
    assert_eq!(Elem::<PrimeS4ExplicitRoot>::TWO_ADIC_ROOT.to_raw(), 3);
    assert_eq!(Elem::<PrimeS4Both>::TWO_ADIC_ROOT.to_raw(), 14); // -3 mod 17 = 14 = 5^1 mod 17

    // Runtime norm16 sanity
    let n16 = fgf::elem!(Norm16, [0x01, 0x02]);
    assert_eq!(n16 * n16.inv(), Elem::<Norm16>::ONE);
}

// ---------------------------------------------------------------------------
// Out-of-process rustc UI checks: renamed `fgf`, E0 rejections, missing traits
// ---------------------------------------------------------------------------

#[cfg(not(miri))]
mod rustc_ui_checks {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::OnceLock;

    struct RustcEnv {
        rustc: String,
        profile_dir: PathBuf,
        dep_dirs: Vec<PathBuf>,
        rlib: PathBuf,
    }

    fn derive_profile_dir(exe_dir: &Path) -> PathBuf {
        if exe_dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
            return exe_dir.parent().unwrap_or(exe_dir).to_path_buf();
        }
        if exe_dir.file_name().and_then(|n| n.to_str()) == Some("out") {
            let build_dir = exe_dir
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent);
            if matches!(
                build_dir
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str()),
                Some("build")
            ) {
                return build_dir
                    .and_then(Path::parent)
                    .unwrap_or(exe_dir)
                    .to_path_buf();
            }
        }
        exe_dir.to_path_buf()
    }

    fn build_rustc_cmd(
        rustc: &str,
        rlib: &Path,
        dep_dirs: &[PathBuf],
        out_path: &Path,
        src_path: &Path,
    ) -> Command {
        let mut cmd = Command::new(rustc);
        cmd.args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--extern",
            &format!("fgf_renamed={}", rlib.display()),
        ]);
        for dir in dep_dirs {
            cmd.arg("-L").arg(format!("dependency={}", dir.display()));
        }
        cmd.arg("-o").arg(out_path).arg(src_path);
        cmd
    }

    fn rustc_env() -> &'static RustcEnv {
        static ENV: OnceLock<RustcEnv> = OnceLock::new();
        ENV.get_or_init(|| {
            let exe = std::env::current_exe().expect("current_exe");
            let exe_dir = exe.parent().expect("exe parent dir");
            let profile_dir = derive_profile_dir(exe_dir);

            let rustc = if let Some(r) = std::env::var("RUSTC").ok().filter(|s| !s.is_empty()) {
                r
            } else if let Ok(tc) = std::env::var("RUSTUP_TOOLCHAIN") {
                let out = Command::new("rustup")
                    .args(["which", "--toolchain", &tc, "rustc"])
                    .output()
                    .expect("rustup which rustc");
                if out.status.success() {
                    String::from_utf8_lossy(&out.stdout).trim().to_string()
                } else {
                    String::from("rustc")
                }
            } else {
                String::from("rustc")
            };

            let mut dep_dirs = Vec::new();
            let mut candidates = Vec::new();

            let deps_dir = profile_dir.join("deps");
            if let Ok(deps_entries) = std::fs::read_dir(&deps_dir) {
                dep_dirs.push(deps_dir);
                for entry in deps_entries.flatten() {
                    let p = entry.path();
                    if matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("rlib" | "rmeta")
                    ) && p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libfgf-"))
                    {
                        candidates.push(p);
                    }
                }
            }

            if let Ok(pkg_entries) = std::fs::read_dir(profile_dir.join("build")) {
                for pkg in pkg_entries.flatten() {
                    let is_fgf_pkg = pkg.file_name().to_str() == Some("fgf");
                    let Ok(hash_entries) = std::fs::read_dir(pkg.path()) else {
                        continue;
                    };
                    for hash in hash_entries.flatten() {
                        let out = hash.path().join("out");
                        let Ok(out_entries) = std::fs::read_dir(&out) else {
                            continue;
                        };
                        let mut has_artifact = false;
                        for entry in out_entries.flatten() {
                            let p = entry.path();
                            let ext = p.extension().and_then(|e| e.to_str());
                            if matches!(ext, Some("rlib" | "rmeta" | "so" | "dylib" | "dll")) {
                                has_artifact = true;
                            }
                            if is_fgf_pkg
                                && matches!(ext, Some("rlib" | "rmeta"))
                                && p.file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.starts_with("libfgf-"))
                            {
                                candidates.push(p);
                            }
                        }
                        if has_artifact {
                            dep_dirs.push(out);
                        }
                    }
                }
            }

            candidates.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
            candidates.reverse();

            for unhashed in [
                profile_dir.join("libfgf.rmeta"),
                profile_dir.join("libfgf.rlib"),
            ] {
                if unhashed.is_file() {
                    candidates.push(unhashed);
                }
            }

            let scratch = profile_dir.join(format!("v5_macros_ui_{}", std::process::id()));
            std::fs::create_dir_all(&scratch).expect("create scratch");
            let probe_src = scratch.join("_probe.rs");
            let probe_out = scratch.join("lib_probe.rlib");
            std::fs::write(&probe_src, "use fgf_renamed::Field;\n").expect("write probe");

            let candidate_count = candidates.len();
            let mut last_err = String::new();
            let matched = candidates
                .into_iter()
                .find(|rlib| {
                    match build_rustc_cmd(&rustc, rlib, &dep_dirs, &probe_out, &probe_src).output()
                    {
                        Ok(o) if o.status.success() => true,
                        Ok(o) => {
                            last_err = String::from_utf8_lossy(&o.stderr).into_owned();
                            false
                        }
                        Err(err) => {
                            last_err = err.to_string();
                            false
                        }
                    }
                })
                .unwrap_or_else(|| {
                    panic!(
                        "matching compiled libfgf-*.rlib for active rustc toolchain `{rustc}` \
                         (profile_dir={}, candidates={candidate_count}, dep_dirs={}):\n{last_err}",
                        profile_dir.display(),
                        dep_dirs.len()
                    )
                });

            let _ = std::fs::remove_file(&probe_src);
            let _ = std::fs::remove_file(&probe_out);

            RustcEnv {
                rustc,
                profile_dir,
                dep_dirs,
                rlib: matched,
            }
        })
    }

    fn compile_snippet(name: &str, code: &str, expect_ok: bool, expect_substr: &str) {
        let env = rustc_env();
        let scratch = env
            .profile_dir
            .join(format!("v5_macros_ui_{}", std::process::id()));
        std::fs::create_dir_all(&scratch).expect("create scratch");
        let src_path = scratch.join(format!("{name}.rs"));
        let out_path = scratch.join(format!("lib{name}.rlib"));
        std::fs::write(&src_path, code).expect("write snippet");

        let out = build_rustc_cmd(&env.rustc, &env.rlib, &env.dep_dirs, &out_path, &src_path)
            .output()
            .expect("spawn rustc");

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&out_path);

        let stderr = String::from_utf8_lossy(&out.stderr);
        if expect_ok {
            assert!(
                out.status.success(),
                "expected `{name}` to compile cleanly, got stderr:\n{stderr}"
            );
        } else {
            assert!(
                !out.status.success(),
                "expected `{name}` to FAIL compilation, but it succeeded!"
            );
            assert!(
                stderr.contains(expect_substr),
                "case `{name}` failed cleanly, but expected stderr to contain `{expect_substr}`, got:\n{stderr}"
            );
        }
    }

    #[test]
    fn renamed_crate_works_without_fgf_in_scope() {
        compile_snippet(
            "renamed_crate",
            r#"//! Renamed crate integration smoke check.
#![deny(missing_docs)]
#![deny(unnameable_types)]

use fgf_renamed::{Elem, FieldElem};
use fgf_renamed::binary::Aes8;
use fgf_renamed::prime::Mersenne31;

fgf_renamed::field! {
    /// Prime field via renamed crate.
    pub F17 = prime(17, generator = 3);
    /// Extension over F17.
    pub F17_2 = extension(F17, [3, 0], generator = [2, 1]);
    /// Packed extension over shipped base.
    pub A16 = extension(Aes8, [0x20, 0x01], storage = packed);
    /// Extension over Mersenne31.
    pub M2 = extension(Mersenne31, [1, 0]);
}

/// Public element constant using renamed `elem!`.
pub const E: Elem<F17_2> = fgf_renamed::elem!(F17_2, [-2, 4]);
/// Shipped packed element via renamed `elem!`.
pub const B: Elem<A16> = fgf_renamed::elem!(A16, [0x20, 0x01]);
/// Check runtime execution of renamed constants.
pub fn check() -> bool {
    E * E.inv() == Elem::<F17_2>::ONE && B.to_raw() == 0x0120
}
"#,
            true,
            "",
        );
    }

    #[test]
    fn e0_and_macro_compile_fail_matrix() {
        let cases: &[(&str, &str, &str)] = &[
            (
                "prime_two",
                "fgf_renamed::field! { pub Bad = prime(2); }",
                "binary::Gf1",
            ),
            (
                "composite_prime",
                "fgf_renamed::field! { pub Bad = prime(21); }",
                "composite",
            ),
            (
                "probable_prime_omitted",
                "fgf_renamed::field! { pub Bad = prime(0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff); }",
                "probable_prime = true",
            ),
            (
                "certificate_reserved",
                "fgf_renamed::field! { pub Bad = prime(17, certificate = 1); }",
                "certificate",
            ),
            (
                "foreign_base_path",
                "mod foreign { fgf_renamed::field! { pub B = prime(17); } } fgf_renamed::field! { pub Bad = extension(foreign::B, [3, 0]); }",
                "foreign base field path",
            ),
            (
                "reducible_binary",
                "fgf_renamed::field! { pub Bad = binary(0x11F); }",
                "invalid degree-8 binary polynomial",
            ),
            (
                "cantor_non_pow2",
                "fgf_renamed::field! { pub Bad = binary(0x43, basis = cantor(0x02)); }",
                "not a power of two",
            ),
            (
                "reducible_ext",
                "fgf_renamed::field! { pub F17 = prime(17); pub Bad = extension(F17, [-1, 0]); }",
                "reducible",
            ),
            (
                "packed_on_odd",
                "fgf_renamed::field! { pub F17 = prime(17); pub Bad = extension(F17, [3, 0], storage = packed); }",
                "characteristic-2",
            ),
            (
                "internal_gf1_rejected",
                "fgf_renamed::field! { pub Bad = __gf1(name = \"GF(2)\", generator = 1); }",
                "internal to `fgf`",
            ),
            (
                "internal_display_rejected",
                "fgf_renamed::field! { pub Bad = binary(0x11B, display = bare_binary_hex); }",
                "unknown option `display`",
            ),
            (
                "bad_generator",
                "fgf_renamed::field! { pub Bad = prime(17, generator = 2); }",
                "not a primitive element",
            ),
            (
                "bad_group_factors",
                "fgf_renamed::field! { pub Bad = prime(17, group_order_factors = [2, 2, 2, 3]); }",
                "group_order_factors",
            ),
            (
                "binary_two_adic_root",
                "fgf_renamed::field! { pub Bad = binary(0x11B, two_adic_root = 1); }",
                "TWO_ADICITY == 0",
            ),
            (
                "wrong_root_s1",
                "fgf_renamed::field! { pub Bad = prime(11, two_adic_root = 5); }",
                "TWO_ADICITY == 1 must equal `-ONE`",
            ),
            (
                "mismatched_gen_and_root",
                "fgf_renamed::field! { pub Bad = prime(17, generator = 3, two_adic_root = 5); }",
                "disagrees with",
            ),
            (
                "cap_above_512_prime",
                "fgf_renamed::field! { pub TooWide = prime(0x200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000043, probable_prime = true); }",
                "512 bits",
            ),
            (
                "missing_docs_enforced",
                "#![deny(missing_docs)] fgf_renamed::field! { pub NoDocs = prime(17); }",
                "missing documentation",
            ),
            (
                "elem_bare_nonzero_on_ext",
                "fgf_renamed::field! { pub F17 = prime(17); pub F2 = extension(F17, [3, 0]); } pub const BAD: fgf_renamed::Elem<F2> = fgf_renamed::elem!(F2, 1);",
                "bare nonzero scalar literal is rejected",
            ),
            (
                "elem_wrong_arity",
                "fgf_renamed::field! { pub F17 = prime(17); pub F2 = extension(F17, [3, 0]); } pub const BAD: fgf_renamed::Elem<F2> = fgf_renamed::elem!(F2, [1, 2, 3]);",
                "expected an array with a size of 2, found one with a size of 3",
            ),
            (
                "elem_out_of_range_prime",
                "fgf_renamed::field! { pub F17 = prime(17); } pub const BAD: fgf_renamed::Elem<F17> = fgf_renamed::elem!(F17, 17);",
                "MODULUS",
            ),
            (
                "elem_negative_binary",
                "fgf_renamed::field! { pub B = binary(0x11B); } pub const BAD: fgf_renamed::Elem<B> = fgf_renamed::elem!(B, -1);",
                "negative",
            ),
            (
                "no_has_generator_without_opt",
                "fgf_renamed::field! { pub NoGen = prime(17); } fn req<F: fgf_renamed::HasGenerator>() {} pub fn f() { req::<NoGen>(); }",
                "HasGenerator",
            ),
            (
                "no_has_two_adic_root_when_omitted_s_ge_2",
                "fgf_renamed::field! { pub NoRoot = prime(17); } fn req<F: fgf_renamed::HasTwoAdicRoot>() {} pub fn f() { req::<NoRoot>(); }",
                "HasTwoAdicRoot",
            ),
            (
                "shadowed_shipped_base_rejected",
                "pub type Aes8 = fgf_renamed::prime::Mersenne31; fgf_renamed::field! { pub Bad = extension(Aes8, [0x20, 0x01]); }",
                "SameField",
            ),
            (
                "binary_no_has_two_adic_root",
                "fn req<F: fgf_renamed::HasTwoAdicRoot>() {} pub fn f() { req::<fgf_renamed::binary::Aes8>(); }",
                "HasTwoAdicRoot",
            ),
            (
                "elem_excess_depth_rejected",
                "fgf_renamed::field! { pub F17 = prime(17); pub F2 = extension(F17, [3, 0]); } pub const BAD: fgf_renamed::Elem<F2> = fgf_renamed::elem!(F2, [[1, 2], 0]);",
                "ExtLitBase",
            ),
            (
                "elem_normal_out_of_range",
                "fgf_renamed::field! { pub N4 = binary(0x13, basis = normal(0x8)); } pub const BAD: fgf_renamed::Elem<N4> = fgf_renamed::elem!(N4, 0x10);",
                "2^DEGREE",
            ),
            (
                "elem_packed_bare_nonzero_inner_rejected",
                "fgf_renamed::field! { pub G8 = binary(0x11B); pub G16 = extension(G8, [0x20, 0x01], storage = packed); pub G32 = extension(G16, [[0x00, 0x20], [0x01, 0x00]], storage = packed); } pub const BAD: fgf_renamed::Elem<G32> = fgf_renamed::elem!(G32, [1, 0]);",
                "bare nonzero scalar literal is rejected",
            ),
            (
                "elem_prime_neg_zero_rejected",
                "fgf_renamed::field! { pub F17 = prime(17); } pub const BAD: fgf_renamed::Elem<F17> = fgf_renamed::elem!(F17, -0);",
                "1 <= k < MODULUS",
            ),
        ];

        for &(name, code, substr) in cases {
            compile_snippet(name, code, false, substr);
        }
    }
}
