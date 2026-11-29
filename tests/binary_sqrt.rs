//! Characteristic-two square roots over the flat binary rows, the shipped
//! quadratic towers, and user-defined binary extension specs.
//!
//! Squaring is a field automorphism in characteristic two, so every element
//! has exactly one square root. The suite pins that contract through the
//! sealed [`BinaryField::sqrt`] method and the inherent `const` surface, and
//! covers the exhaustive small rows, the wide flat degrees, the shipped
//! tower formulas, and the generic extension fallback.

use fgf::binary::{
    AES, BinaryField, Cantor, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64,
    Normal, Polynomial, RS, Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::{Extension, ExtensionSpec, Packed, PackedPadded, Relation};
use fgf::{Elem, Field, FieldElem, FiniteField};

type Gf1 = FiniteField<2, 1, Polynomial<3>>;
type Gf2Poly = FiniteField<2, 2, Polynomial<0x7>>;
type Gf3 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;
type Gf5 = FiniteField<2, 5, Polynomial<0x25>>;
type Gf6 = FiniteField<2, 6, Polynomial<0x43>>;
type Gf7 = FiniteField<2, 7, Polynomial<0x83>>;
type Gf8Aes = FiniteField<2, 8, Polynomial<AES>>;
type Gf8Rs = FiniteField<2, 8, Polynomial<RS>>;
type Gf8Dm = FiniteField<2, 8, Polynomial<0x12D>>;
type Gf2Normal = FiniteField<2, 2, Normal<0x7, 2>>;
type Gf4Normal = FiniteField<2, 4, Normal<0x13, 8>>;
type Gf8Normal = FiniteField<2, 8, Normal<AES, 0x20>>;
type Gf2Cantor = FiniteField<2, 2, Cantor<0x7, 2>>;
type Gf4Cantor = FiniteField<2, 4, Cantor<0x13, 8>>;
type Gf8Cantor = FiniteField<2, 8, Cantor<AES, 0x20>>;

type Gf9 = FiniteField<2, 9, Polynomial<0x203>>;
type Gf12 = FiniteField<2, 12, Polynomial<0x1009>>;
type Gf16Flat = FiniteField<2, 16, Polynomial<0x1100B>>;
type Gf24 = FiniteField<2, 24, Polynomial<{ (1u128 << 24) | 0x1B }>>;
type Gf32Flat = FiniteField<2, 32, Polynomial<{ (1u128 << 32) | 0x04C1_1DB7 }>>;
type Gf48 = FiniteField<2, 48, Polynomial<{ (1u128 << 48) | 0xAF }>>;
type Gf63 = FiniteField<2, 63, Polynomial<{ (1u128 << 63) | (1u128 << 62) | 1 }>>;
type Gf64Flat = FiniteField<2, 64, Polynomial<{ (1u128 << 64) | 0x1B }>>;

type Gf2FanPaar = FiniteField<2, 2, Extension<FanPaar2, 2>>;
type Gf4FanPaar = FiniteField<2, 4, Extension<FanPaar4, 2>>;
type Gf8FanPaar = FiniteField<2, 8, Extension<FanPaar8, 2>>;
type Gf16FanPaar = FiniteField<2, 16, Extension<FanPaar16, 2>>;
type Gf32FanPaar = FiniteField<2, 32, Extension<FanPaar32, 2>>;
type Gf64FanPaar = FiniteField<2, 64, Extension<FanPaar64, 2>>;
type Gf16Rijndael = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf32Rijndael = FiniteField<2, 32, Extension<Rijndael32, 2>>;
type Gf64Rijndael = FiniteField<2, 64, Extension<Rijndael64, 2>>;

/// `t^2 + t + 0x2C` over the AES byte field: a user-defined binary row with
/// no pinned specialized body, so it exercises the generic Frobenius
/// fallback.
#[derive(Clone, Copy)]
struct CustomSqrt16;

impl ExtensionSpec<2> for CustomSqrt16 {
    type Base = Gf8Aes;
    type Storage = Packed<u16>;
    const NAME: &'static str = "custom sqrt GF(2^16)";
    const RELATION: Relation = Relation::from_binary_words::<Gf8Aes>(&[0x2C, 0x01]);
}

type Gf16Custom = FiniteField<2, 16, Extension<CustomSqrt16, 2>>;

/// `t^3 + t + 1` over GF(2): a degree-three binary extension with no pinned
/// specialized body.
#[derive(Clone, Copy)]
struct CustomCubic3;

impl ExtensionSpec<3> for CustomCubic3 {
    type Base = Gf1;
    type Storage = PackedPadded<u8>;
    const NAME: &'static str = "custom cubic GF(2^3)";
    const RELATION: Relation = Relation::from_binary_words::<Gf1>(&[1, 1, 0]);
}

type Gf3Cubic = FiniteField<2, 3, Extension<CustomCubic3, 3>>;

/// The sealed trait contract for one element: the root squares back to the
/// input, the input's square roots back to the input, and zero and one are
/// their own roots.
fn check_trait_sqrt<F: BinaryField>(x: Elem<F>) {
    let root = F::sqrt(x);
    assert_eq!(<Elem<F> as FieldElem>::square(root), x, "sqrt(x)^2 == x");
    assert_eq!(
        F::sqrt(<Elem<F> as FieldElem>::square(x)),
        x,
        "sqrt(x^2) == x"
    );
    assert_eq!(F::sqrt(x), root, "sqrt is deterministic");
}

/// The trait contract at the field identities.
fn check_identities<F: BinaryField>() {
    assert_eq!(
        F::sqrt(<Elem<F> as FieldElem>::ZERO),
        <Elem<F> as FieldElem>::ZERO
    );
    assert_eq!(
        F::sqrt(<Elem<F> as FieldElem>::ONE),
        <Elem<F> as FieldElem>::ONE
    );
}

/// A generic caller of the sealed method, exercised on every family.
fn generic_sqrt<F: BinaryField>(value: Elem<F>) -> Elem<F> {
    F::sqrt(value)
}

/// Exhaustively compares the inherent and trait square roots over one row
/// whose element count is small.
macro_rules! check_exhaustive {
    ($field:ty, $count:expr) => {{
        for index in 0u128..($count as u128) {
            let x = <Elem<$field> as FieldElem>::from_index(index)
                .expect("index below the field order");
            let root = Elem::<$field>::sqrt(x);
            assert_eq!(root.square(), x, "{}: sqrt(x)^2 == x", stringify!($field));
            assert_eq!(
                x.square().sqrt(),
                x,
                "{}: sqrt(x^2) == x",
                stringify!($field)
            );
            assert_eq!(
                <$field as BinaryField>::sqrt(x),
                root,
                "{}: trait agrees with the inherent method",
                stringify!($field)
            );
            check_trait_sqrt::<$field>(x);
        }
        check_identities::<$field>();
        assert_eq!(Elem::<$field>::ZERO.sqrt(), Elem::<$field>::ZERO);
        assert_eq!(Elem::<$field>::ONE.sqrt(), Elem::<$field>::ONE);
    }};
}

/// Exhaustively checks one user-defined row through the trait surface only.
macro_rules! check_trait_exhaustive {
    ($field:ty, $count:expr) => {{
        for index in 0u128..($count as u128) {
            let x = <Elem<$field> as FieldElem>::from_index(index)
                .expect("index below the field order");
            check_trait_sqrt::<$field>(x);
        }
        check_identities::<$field>();
    }};
}

/// Boundary words and deterministic samples through the inherent surface.
macro_rules! check_samples {
    ($field:ty, $mask:expr) => {{
        let mask: <$field as Field>::Raw = $mask;
        let one: <$field as Field>::Raw = 1;
        let high_bit = (mask >> 1) + one;
        for &word in &[0, one, high_bit, mask] {
            let x = Elem::<$field>::from_raw(word);
            let root = Elem::<$field>::sqrt(x);
            assert_eq!(root.square(), x, "{}: boundary root", stringify!($field));
            assert_eq!(
                x.square().sqrt(),
                x,
                "{}: boundary square root",
                stringify!($field)
            );
            assert_eq!(
                <$field as BinaryField>::sqrt(x),
                root,
                "{}: boundary trait agreement",
                stringify!($field)
            );
            check_trait_sqrt::<$field>(x);
        }
        let mut state = 0x0123_4567_89ab_cdefu64;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let index = u128::from(state ^ (state >> 29)) % <$field as Field>::ORDER;
            let x = <Elem<$field> as FieldElem>::from_index(index)
                .expect("index below the field order");
            let root = Elem::<$field>::sqrt(x);
            assert_eq!(root.square(), x, "{}: sampled root", stringify!($field));
            assert_eq!(
                x.square().sqrt(),
                x,
                "{}: sampled square root",
                stringify!($field)
            );
            assert_eq!(
                <$field as BinaryField>::sqrt(x),
                root,
                "{}: sampled trait agreement",
                stringify!($field)
            );
            check_trait_sqrt::<$field>(x);
        }
        check_identities::<$field>();
    }};
}

#[test]
fn exhaustive_small_flat_rows_have_unique_roots() {
    check_exhaustive!(Gf1, 2);
    check_exhaustive!(Gf2Poly, 4);
    check_exhaustive!(Gf3, 8);
    check_exhaustive!(Gf4, 16);
    check_exhaustive!(Gf5, 32);
    check_exhaustive!(Gf6, 64);
    check_exhaustive!(Gf7, 128);
    check_exhaustive!(Gf2Normal, 4);
    check_exhaustive!(Gf4Normal, 16);
    check_exhaustive!(Gf2Cantor, 4);
    check_exhaustive!(Gf4Cantor, 16);
    check_exhaustive!(Gf8Aes, 256);
    check_exhaustive!(Gf8Rs, 256);
    check_exhaustive!(Gf8Dm, 256);
    check_exhaustive!(Gf8Normal, 256);
    check_exhaustive!(Gf8Cantor, 256);
}

#[test]
fn exhaustive_small_fan_paar_levels_have_unique_roots() {
    check_exhaustive!(Gf2FanPaar, 4);
    check_exhaustive!(Gf4FanPaar, 16);
    check_exhaustive!(Gf8FanPaar, 256);
}

#[test]
fn wide_flat_rows_have_unique_roots() {
    check_samples!(Gf9, 0x1FFu16);
    check_samples!(Gf12, 0xFFFu16);
    check_samples!(Gf16Flat, u16::MAX);
    check_samples!(Gf24, 0x00FF_FFFFu32);
    check_samples!(Gf32Flat, u32::MAX);
    check_samples!(Gf48, 0x0000_FFFF_FFFF_FFFFu64);
    check_samples!(Gf63, 0x7FFF_FFFF_FFFF_FFFFu64);
    check_samples!(Gf64Flat, u64::MAX);
}

#[test]
fn shipped_towers_have_unique_roots() {
    check_samples!(Gf16Rijndael, u16::MAX);
    check_samples!(Gf32Rijndael, u32::MAX);
    check_samples!(Gf64Rijndael, u64::MAX);
    check_samples!(Gf16FanPaar, u16::MAX);
    check_samples!(Gf32FanPaar, u32::MAX);
    check_samples!(Gf64FanPaar, u64::MAX);
}

#[test]
fn user_defined_binary_extensions_invert_the_frobenius() {
    // The cubic row has eight elements; the fallback squares twice.
    check_trait_exhaustive!(Gf3Cubic, 8);

    // The quadratic row has 65,536 elements; the fallback squares fifteen
    // times, so sample it deterministically.
    check_identities::<Gf16Custom>();
    let mut state = 0x0F1E_2D3C_4B5A_6978u64;
    for _ in 0..256 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let index = u128::from(state ^ (state >> 29)) % <Gf16Custom as Field>::ORDER;
        let x = <Elem<Gf16Custom> as FieldElem>::from_index(index)
            .expect("index below the field order");
        check_trait_sqrt::<Gf16Custom>(x);
    }
    let one = <Elem<Gf16Custom> as FieldElem>::ONE;
    let root = <Gf16Custom as BinaryField>::sqrt(one);
    assert_eq!(<Elem<Gf16Custom> as FieldElem>::square(root), one);
}

#[test]
fn generators_have_square_roots() {
    macro_rules! check {
        ($field:ty) => {{
            let generator = Elem::<$field>::GENERATOR;
            let root = Elem::<$field>::sqrt(generator);
            assert_eq!(
                root.square(),
                generator,
                "{}: generator root",
                stringify!($field)
            );
            assert_eq!(
                <$field as BinaryField>::sqrt(generator),
                root,
                "{}: generator trait agreement",
                stringify!($field)
            );
        }};
    }
    check!(Gf1);
    check!(Gf2Poly);
    check!(Gf4);
    check!(Gf8Aes);
    check!(Gf8Rs);
    check!(Gf8Dm);
    check!(Gf2Normal);
    check!(Gf4Normal);
    check!(Gf8Normal);
    check!(Gf2Cantor);
    check!(Gf4Cantor);
    check!(Gf8Cantor);
    check!(Gf2FanPaar);
    check!(Gf4FanPaar);
    check!(Gf8FanPaar);
    check!(Gf16FanPaar);
    check!(Gf32FanPaar);
    check!(Gf64FanPaar);
    check!(Gf16Rijndael);
    check!(Gf32Rijndael);
    check!(Gf64Rijndael);
}

#[test]
fn generic_binary_sqrt_agrees_with_the_trait() {
    let x = Elem::<Gf8Aes>::from_raw(0x53);
    assert_eq!(generic_sqrt(x), <Gf8Aes as BinaryField>::sqrt(x));
    let x = Elem::<Gf64Flat>::from_raw(0x0123_4567_89ab_cdef);
    assert_eq!(generic_sqrt(x), <Gf64Flat as BinaryField>::sqrt(x));
    let x = Elem::<Gf16Rijndael>::from_raw(0x1234);
    assert_eq!(generic_sqrt(x), <Gf16Rijndael as BinaryField>::sqrt(x));
    let x = Elem::<Gf16Custom>::from_raw(0x1234);
    assert_eq!(generic_sqrt(x), <Gf16Custom as BinaryField>::sqrt(x));
    let x = <Elem<Gf3Cubic> as FieldElem>::from_index(5).expect("in-range coordinates");
    assert_eq!(generic_sqrt(x), <Gf3Cubic as BinaryField>::sqrt(x));
}

/// The inherent `sqrt` is callable in `const` context for the flat rows at
/// degrees one, eight, twelve, and sixty-four.
const _: () = {
    let x = Elem::<Gf1>::from_raw(1);
    assert!(x.sqrt().to_raw() == 1);
    assert!(x.sqrt().square().to_raw() == 1);

    let x = Elem::<Gf8Aes>::from_raw(0x53);
    assert!(x.sqrt().square().to_raw() == 0x53);
    assert!(x.square().sqrt().to_raw() == 0x53);

    let x = Elem::<Gf12>::from_raw(0xABC);
    assert!(x.sqrt().square().to_raw() == 0xABC);
    assert!(x.square().sqrt().to_raw() == 0xABC);

    let x = Elem::<Gf64Flat>::from_raw(0x0123_4567_89ab_cdef);
    assert!(x.sqrt().square().to_raw() == 0x0123_4567_89ab_cdef);
    assert!(x.square().sqrt().to_raw() == 0x0123_4567_89ab_cdef);
};

/// The inherent `sqrt` is callable in `const` context for the shipped
/// towers.
const _: () = {
    let x = Elem::<Gf8FanPaar>::from_raw(0xAB);
    assert!(x.sqrt().square().to_raw() == 0xAB);
    assert!(x.square().sqrt().to_raw() == 0xAB);

    let x = Elem::<Gf64FanPaar>::from_raw(0x0123_4567_89ab_cdef);
    assert!(x.sqrt().square().to_raw() == 0x0123_4567_89ab_cdef);

    let x = Elem::<Gf16Rijndael>::from_raw(0x1234);
    assert!(x.sqrt().square().to_raw() == 0x1234);
    assert!(x.square().sqrt().to_raw() == 0x1234);

    let x = Elem::<Gf64Rijndael>::from_raw(0x0123_4567_89ab_cdef);
    assert!(x.sqrt().square().to_raw() == 0x0123_4567_89ab_cdef);
};
