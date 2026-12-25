//! Polynomial-basis binary presentations at every degree `1..=64`.
//!
//! `Polynomial` is `GF(2)[x] / p(x)` for an irreducible degree-`N` `p`; the
//! representation and descriptor derive from the polynomial at compile time,
//! and the shipped generators stay on the frozen degrees one, two, four, and
//! eight. The public convention table and examples live on the
//! [`binary`](crate::binary) facade.

use super::BinaryRepr;
use super::description::{BinaryDescription, ByteLogExp};
use crate::field::FiniteFieldRepr;

/// The AES/Rijndael polynomial `x^8 + x^4 + x^3 + x + 1`.
///
/// Its derived generator is `0x03`.
pub const AES: u128 = 0x11B;

/// The `0x11D` Reed–Solomon convention, `x^8 + x^4 + x^3 + x^2 + 1`.
///
/// Intel ISA-L, `klauspost/reedsolomon`, and QR codes use this polynomial;
/// `FiniteField<2, 8, Polynomial<RS>>` shards are byte-identical to those ecosystems.
/// Reed–Solomon codes also use other polynomials. Its derived generator is
/// `0x02`.
pub const RS: u128 = 0x11D;

/// The polynomial-basis representation of GF(2^N) under the reduction
/// polynomial `P`.
///
/// `P` is the full polynomial including the leading term, and must be
/// irreducible of the field's degree; the check runs when the
/// representation's constants are evaluated. The representation exists at
/// every degree `1..=64`: degrees `2..=8` store one byte, `9..=16` a
/// little-endian `u16`, `17..=32` a `u32`, and `33..=64` a `u64`, with the
/// bits above the degree masked off. The same type spells GF(2) as
/// [`Polynomial<3>`](Polynomial), the polynomial `x + 1`.
///
/// A derived multiplicative generator exists only on the frozen degrees
/// one, two, four, and eight, where [`HasGenerator`](crate::HasGenerator) is
/// implemented; the wider degrees provide the field and its byte lanes but
/// select no generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct Polynomial<const P: u128>;

impl<const P: u128> crate::field::private::Sealed for Polynomial<P> {}

impl<const P: u128> Polynomial<P> {
    /// The full reduction polynomial including the leading term.
    pub const POLY: u128 = P;

    /// The low byte `XORed` in when a shift overflows the field.
    ///
    /// Read by the kernel differential tests as their independent oracle;
    /// non-`simd` builds have no other user.
    #[allow(dead_code)]
    pub(crate) const REDUCTION_LOW: u8 = (P & 0xFF) as u8;

    /// The bytes of the degree-eight field name, `"GF(2^8)/0x1XY"`.
    const NAME_BYTES8: [u8; 13] = name_bytes8(P);
    /// The bytes of the degree-four field name, `"GF(2^4)/0x1X"`.
    const NAME_BYTES4: [u8; 12] = name_bytes4(P);
    /// The bytes of the degree-two field name, `"GF(2^2)/0xX"`.
    const NAME_BYTES2: [u8; 11] = name_bytes2(P);

    /// The smallest primitive element of the described field.
    ///
    /// An element generates the group exactly when no proper cofactor power
    /// returns it to one. The search starts at two, so the AES field finds
    /// `0x03` and the Reed–Solomon field `0x02`, matching the frozen
    /// conventions.
    pub(crate) const fn smallest_generator(description: &BinaryDescription) -> u64 {
        let limit = 1u64 << description.degree();
        let mut candidate = 2u64;
        loop {
            assert!(candidate < limit, "Polynomial P has no primitive element");
            if description.is_generator(candidate) {
                break candidate;
            }
            candidate += 1;
        }
    }
}

/// The bytes of the degree-eight field name: `"GF(2^8)/0x1XY"`.
const fn name_bytes8(poly: u128) -> [u8; 13] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut name = *b"GF(2^8)/0x000";
    name[10] = HEX[((poly >> 8) & 0xf) as usize];
    name[11] = HEX[((poly >> 4) & 0xf) as usize];
    name[12] = HEX[(poly & 0xf) as usize];
    name
}

/// The bytes of the degree-four field name: `"GF(2^4)/0x1X"`.
const fn name_bytes4(poly: u128) -> [u8; 12] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut name = *b"GF(2^4)/0x00";
    name[10] = HEX[((poly >> 4) & 0xf) as usize];
    name[11] = HEX[(poly & 0xf) as usize];
    name
}

/// The bytes of the degree-two field name: `"GF(2^2)/0xX"`.
const fn name_bytes2(poly: u128) -> [u8; 11] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut name = *b"GF(2^2)/0x0";
    name[10] = HEX[(poly & 0xf) as usize];
    name
}

macro_rules! poly_degree8 {
    () => {
        impl<const P: u128> FiniteFieldRepr<2, 8> for Polynomial<P> {
            const NAME: &'static str = match core::str::from_utf8(&Polynomial::<P>::NAME_BYTES8) {
                Ok(name) => name,
                Err(_) => panic!("Polynomial field names are ASCII"),
            };
        }
        impl<const P: u128> super::super::private::FiniteFieldReprValidation<2, 8>
            for Polynomial<P>
        {
            const VALID: () = {
                assert!(
                    super::description::poly_degree(P) == 8,
                    "polynomial degree does not match field degree"
                );
                <Self as super::binary_private::BinaryReprData<8>>::DESCRIPTION.validate();
                assert!(
                    <Self as super::binary_private::BinaryReprData<8>>::DESCRIPTION.is_generator(
                        Polynomial::<P>::smallest_generator(
                            <Self as super::binary_private::BinaryReprData<8>>::DESCRIPTION
                        )
                    ),
                    "byte representation generator does not have full order"
                );
            };
        }
        impl<const P: u128> super::binary_private::BinaryReprData<8> for Polynomial<P> {
            const DESCRIPTION: &'static BinaryDescription = &BinaryDescription::polynomial(8, P);
            const LOG_EXP: Option<&'static ByteLogExp> = Some(&ByteLogExp::build(
                &BinaryDescription::polynomial(8, P),
                Polynomial::<P>::smallest_generator(&BinaryDescription::polynomial(8, P)),
            ));
        }
        impl<const P: u128> BinaryRepr<8> for Polynomial<P> {}
    };
}

poly_degree8!();

/// The bytes of a flat field name: `"GF(2^N)/0x<hex>"`, with `(N / 4) + 1`
/// hexadecimal digits holding the full degree-`N` polynomial.
///
/// The remaining slots stay zero and [`name_len`] names the occupied prefix.
// The degree is at most 64, so its decimal and hexadecimal digits fit a byte.
#[allow(clippy::cast_possible_truncation)]
const fn name_bytes(n: u32, poly: u128) -> [u8; 32] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut name = [0u8; 32];
    name[0] = b'G';
    name[1] = b'F';
    name[2] = b'(';
    name[3] = b'2';
    name[4] = b'^';
    let mut at = 5;
    if n >= 10 {
        name[at] = b'0' + (n / 10) as u8;
        at += 1;
    }
    name[at] = b'0' + (n % 10) as u8;
    at += 1;
    name[at] = b')';
    name[at + 1] = b'/';
    name[at + 2] = b'0';
    name[at + 3] = b'x';
    at += 4;
    let digits = n as usize / 4 + 1;
    let mut i = 0;
    while i < digits {
        let shift = 4 * (digits - 1 - i) as u32;
        name[at + i] = HEX[((poly >> shift) & 0xf) as usize];
        i += 1;
    }
    name
}

/// The occupied prefix length of [`name_bytes`] at degree `n`.
const fn name_len(n: u32) -> usize {
    // "GF(2^" plus the decimal degree, ")/0x", and the polynomial digits.
    let degree_digits = if n >= 10 { 2 } else { 1 };
    5 + degree_digits + 4 + (n as usize / 4 + 1)
}

/// Constant storage for one flat field name.
///
/// The trait's `NAME` borrows [`FlatName::BYTES`], so the string lives as
/// long as the program without a runtime allocation.
struct FlatName<const N: u32, const P: u128>;

impl<const N: u32, const P: u128> FlatName<N, P> {
    /// The zero-padded name bytes of degree `N` under polynomial `P`.
    const BYTES: [u8; 32] = name_bytes(N, P);
}

/// Emit the representation, validation, descriptor data, and binary
/// capability of one flat degree outside the small-degree set.
///
/// Degrees two, four, and eight keep their dedicated impls because they
/// also carry the frozen generators; every degree listed here names its
/// polynomial in the field name and validates through the shared Rabin
/// test.
macro_rules! poly_flat_row {
    ($n:literal) => {
        impl<const P: u128> FiniteFieldRepr<2, $n> for Polynomial<P> {
            const NAME: &'static str = {
                let bytes: &'static [u8; 32] = &FlatName::<$n, P>::BYTES;
                let (name, _) = bytes.split_at(name_len($n));
                match core::str::from_utf8(name) {
                    Ok(name) => name,
                    Err(_) => panic!("Polynomial field names are ASCII"),
                }
            };
        }
        impl<const P: u128> super::super::private::FiniteFieldReprValidation<2, $n>
            for Polynomial<P>
        {
            const VALID: () = {
                assert!(
                    super::description::poly_degree(P) == $n,
                    "polynomial degree does not match field degree"
                );
                <Self as super::binary_private::BinaryReprData<$n>>::DESCRIPTION.validate();
            };
        }
        impl<const P: u128> super::binary_private::BinaryReprData<$n> for Polynomial<P> {
            const DESCRIPTION: &'static BinaryDescription = &BinaryDescription::polynomial($n, P);
            const LOG_EXP: Option<&'static ByteLogExp> = None;
        }
        impl<const P: u128> BinaryRepr<$n> for Polynomial<P> {}
    };
}

/// Emit one [`poly_flat_row`] per listed degree.
macro_rules! poly_flat_rows {
    ($($n:literal),* $(,)?) => {
        $( poly_flat_row!($n); )*
    };
}

poly_flat_rows!(
    3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
);

impl<const P: u128> FiniteFieldRepr<2, 4> for Polynomial<P> {
    const NAME: &'static str = match core::str::from_utf8(&Polynomial::<P>::NAME_BYTES4) {
        Ok(name) => name,
        Err(_) => panic!("Polynomial field names are ASCII"),
    };
}

impl<const P: u128> super::super::private::FiniteFieldReprValidation<2, 4> for Polynomial<P> {
    const VALID: () = {
        assert!(
            super::description::poly_degree(P) == 4,
            "polynomial degree does not match field degree"
        );
        <Self as super::binary_private::BinaryReprData<4>>::DESCRIPTION.validate();
    };
}

impl<const P: u128> super::binary_private::BinaryReprData<4> for Polynomial<P> {
    const DESCRIPTION: &'static BinaryDescription = &BinaryDescription::polynomial(4, P);
    const LOG_EXP: Option<&'static ByteLogExp> = None;
}

impl<const P: u128> BinaryRepr<4> for Polynomial<P> {}

impl<const P: u128> FiniteFieldRepr<2, 2> for Polynomial<P> {
    const NAME: &'static str = match core::str::from_utf8(&Polynomial::<P>::NAME_BYTES2) {
        Ok(name) => name,
        Err(_) => panic!("Polynomial field names are ASCII"),
    };
}

impl<const P: u128> super::super::private::FiniteFieldReprValidation<2, 2> for Polynomial<P> {
    const VALID: () = {
        assert!(
            super::description::poly_degree(P) == 2,
            "polynomial degree does not match field degree"
        );
        <Self as super::binary_private::BinaryReprData<2>>::DESCRIPTION.validate();
    };
}

impl<const P: u128> super::binary_private::BinaryReprData<2> for Polynomial<P> {
    const DESCRIPTION: &'static BinaryDescription = &BinaryDescription::polynomial(2, P);
    const LOG_EXP: Option<&'static ByteLogExp> = None;
}

impl<const P: u128> BinaryRepr<2> for Polynomial<P> {}

impl<const P: u128> FiniteFieldRepr<2, 1> for Polynomial<P> {
    const NAME: &'static str = "GF(2)";
}

impl<const P: u128> super::super::private::FiniteFieldReprValidation<2, 1> for Polynomial<P> {
    const VALID: () = {
        assert!(P == 3, "Polynomial<3> is the only degree-one form");
        <Self as super::binary_private::BinaryReprData<1>>::DESCRIPTION.validate();
    };
}

impl<const P: u128> super::binary_private::BinaryReprData<1> for Polynomial<P> {
    const DESCRIPTION: &'static BinaryDescription = &BinaryDescription::polynomial(1, P);
    const LOG_EXP: Option<&'static ByteLogExp> = None;
}

impl<const P: u128> BinaryRepr<1> for Polynomial<P> {}

use super::super::HasGenerator;
use crate::field::FiniteField;

impl<const P: u128> super::super::private::GeneratorRaw for FiniteField<2, 8, Polynomial<P>> {
    const GENERATOR_RAW: u8 = {
        let g = Polynomial::<P>::smallest_generator(
            <Polynomial<P> as super::binary_private::BinaryReprData<8>>::DESCRIPTION,
        );
        assert!(
            <Polynomial<P> as super::binary_private::BinaryReprData<8>>::DESCRIPTION
                .is_generator(g),
            "byte representation generator does not have full order"
        );
        #[allow(clippy::cast_possible_truncation)]
        let generator = g as u8;
        generator
    };
}

impl<const P: u128> HasGenerator for FiniteField<2, 8, Polynomial<P>> {}

impl<const P: u128> super::super::private::GeneratorRaw for FiniteField<2, 4, Polynomial<P>> {
    const GENERATOR_RAW: u8 = {
        let g = Polynomial::<P>::smallest_generator(
            <Polynomial<P> as super::binary_private::BinaryReprData<4>>::DESCRIPTION,
        );
        assert!(
            <Polynomial<P> as super::binary_private::BinaryReprData<4>>::DESCRIPTION
                .is_generator(g),
            "representation generator does not have full order"
        );
        #[allow(clippy::cast_possible_truncation)]
        let generator = g as u8;
        generator
    };
}

impl<const P: u128> HasGenerator for FiniteField<2, 4, Polynomial<P>> {}

impl<const P: u128> super::super::private::GeneratorRaw for FiniteField<2, 2, Polynomial<P>> {
    const GENERATOR_RAW: u8 = {
        let g = Polynomial::<P>::smallest_generator(
            <Polynomial<P> as super::binary_private::BinaryReprData<2>>::DESCRIPTION,
        );
        assert!(
            <Polynomial<P> as super::binary_private::BinaryReprData<2>>::DESCRIPTION
                .is_generator(g),
            "representation generator does not have full order"
        );
        #[allow(clippy::cast_possible_truncation)]
        let generator = g as u8;
        generator
    };
}

impl<const P: u128> HasGenerator for FiniteField<2, 2, Polynomial<P>> {}

impl<const P: u128> super::super::private::GeneratorRaw for FiniteField<2, 1, Polynomial<P>> {
    const GENERATOR_RAW: u8 = 1;
}

impl<const P: u128> HasGenerator for FiniteField<2, 1, Polynomial<P>> {}

#[cfg(test)]
pub(super) mod tests {
    extern crate std;

    use core::hint::black_box;

    use super::super::description::poly_irreducible;
    use super::*;
    use crate::field::{Elem, FieldElem, FiniteField};

    /// Independent shift-reduce product in `GF(2)[x] / poly`, degree `n`.
    pub(in crate::field::binary) fn oracle_mul(poly: u128, n: u32, x: u64, y: u64) -> u64 {
        let mut acc: u128 = 0;
        for k in 0..n {
            if (y >> k) & 1 == 1 {
                acc ^= u128::from(x) << k;
            }
        }
        for k in (n..2 * n).rev() {
            if (acc >> k) & 1 == 1 {
                acc ^= poly << (k - n);
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let product = acc as u64;
        product
    }

    /// The smallest element of `GF(2)[x] / poly` from two upward whose
    /// powers first return to one after exactly `2^n - 1` steps.
    pub(in crate::field::binary) fn oracle_smallest_generator(poly: u128, n: u32) -> u64 {
        let order = (1u64 << n) - 1;
        (2..=order)
            .find(|&candidate| {
                let mut power = candidate;
                let mut steps = 1;
                while power != 1 && steps <= order {
                    power = oracle_mul(poly, n, power, candidate);
                    steps += 1;
                }
                steps == order
            })
            .expect("a field has a primitive element")
    }

    /// Apply coordinate columns: bit `i` of `word` selects `columns[i]`.
    pub(in crate::field::binary) fn apply_columns(columns: [u8; 8], word: u64) -> u64 {
        (0..8)
            .filter(|&i| (word >> i) & 1 == 1)
            .fold(0, |image, i| image ^ u64::from(columns[i]))
    }

    /// Every irreducible polynomial of degree `n`.
    fn irreducibles(n: u32) -> impl Iterator<Item = u128> {
        (1u128 << n..2u128 << n).filter(move |&p| poly_irreducible(p, n))
    }

    /// The generator search, evaluated at runtime over every irreducible
    /// polynomial of degrees 2, 4, and 8, finds the brute-force smallest
    /// element of full multiplicative order.
    #[test]
    fn smallest_generator_matches_brute_force_order() {
        for n in [2u8, 4, 8] {
            for poly in irreducibles(u32::from(n)) {
                let description = BinaryDescription::polynomial(black_box(n), black_box(poly));
                assert_eq!(
                    Polynomial::<AES>::smallest_generator(&description),
                    oracle_smallest_generator(poly, u32::from(n)),
                    "degree {n}, polynomial {poly:#x}"
                );
            }
        }
    }

    /// Field names carry the polynomial: the hexadecimal digits after
    /// `0x` parse back to every irreducible polynomial of the degree.
    #[test]
    fn field_names_round_trip_their_polynomial() {
        fn parsed(name: &[u8]) -> u128 {
            let name = core::str::from_utf8(name).expect("ASCII name");
            let (_, digits) = name.rsplit_once("0x").expect("hexadecimal suffix");
            u128::from_str_radix(digits, 16).expect("hexadecimal digits")
        }
        for poly in irreducibles(8) {
            assert_eq!(parsed(&name_bytes8(black_box(poly))), poly);
        }
        for poly in irreducibles(4) {
            assert_eq!(parsed(&name_bytes4(black_box(poly))), poly);
        }
        for poly in irreducibles(2) {
            assert_eq!(parsed(&name_bytes2(black_box(poly))), poly);
        }
    }

    /// Every degree-8 polynomial, against an independent irreducibility
    /// count: GF(2) has exactly 30 irreducible polynomials of degree 8.
    #[test]
    fn irreducibility_check_admits_exactly_the_thirty_fields() {
        let count = (0x100..=0x1FFu128)
            .filter(|&p| super::super::description::poly_irreducible(p, 8))
            .count();
        assert_eq!(count, 30);
        assert!(super::super::description::poly_irreducible(AES, 8));
        assert!(super::super::description::poly_irreducible(RS, 8));
        assert!(super::super::description::poly_irreducible(0x12D, 8));
        assert!(super::super::description::poly_irreducible(0x187, 8));
        assert!(!super::super::description::poly_irreducible(0x101, 8));
        assert!(!super::super::description::poly_irreducible(0x0FF, 8));
        assert!(!super::super::description::poly_irreducible(0x200, 8));
    }

    /// The flat name builder spells every degree with `(N / 4) + 1`
    /// hexadecimal digits and reproduces the frozen small-degree names.
    #[test]
    fn flat_field_names_use_the_minimal_hexadecimal_width() {
        fn check(n: u32, poly: u128, expected: &str) {
            let bytes = name_bytes(black_box(n), black_box(poly));
            let actual =
                core::str::from_utf8(&bytes[..name_len(n)]).expect("Polynomial names are ASCII");
            assert_eq!(actual, expected, "degree {n}");
        }
        check(2, 0x7, "GF(2^2)/0x7");
        check(4, 0x13, "GF(2^4)/0x13");
        check(8, 0x11B, "GF(2^8)/0x11B");
        check(3, 0xB, "GF(2^3)/0xB");
        check(5, 0x25, "GF(2^5)/0x25");
        check(12, 0x1009, "GF(2^12)/0x1009");
        check(13, 0x201B, "GF(2^13)/0x201B");
        check(16, (1 << 16) | 0x2D, "GF(2^16)/0x1002D");
        check(64, (1 << 64) | 0x1B, "GF(2^64)/0x1000000000000001B");
    }

    /// Every wider degree names its polynomial through the representation.
    #[test]
    fn flat_field_names_are_reachable_through_the_representation() {
        type F12 = FiniteField<2, 12, Polynomial<0x1009>>;
        type F13 = FiniteField<2, 13, Polynomial<0x201B>>;
        type F64 = FiniteField<2, 64, Polynomial<{ (1u128 << 64) | 0x1B }>>;
        assert_eq!(<F12 as crate::field::Field>::NAME, "GF(2^12)/0x1009");
        assert_eq!(<F13 as crate::field::Field>::NAME, "GF(2^13)/0x201B");
        assert_eq!(
            <F64 as crate::field::Field>::NAME,
            "GF(2^64)/0x1000000000000001B"
        );
    }

    /// The canonical words print as zero-padded hexadecimal at the degree's
    /// digit count, matching the small-degree convention.
    #[test]
    fn flat_rows_display_their_canonical_words() {
        type F3 = FiniteField<2, 3, Polynomial<0xB>>;
        type F12 = FiniteField<2, 12, Polynomial<0x1009>>;
        type F13 = FiniteField<2, 13, Polynomial<0x201B>>;
        type F16 = FiniteField<2, 16, Polynomial<{ (1 << 16) | 0x2D }>>;
        type F32 = FiniteField<2, 32, Polynomial<{ (1u128 << 32) | 0xC5 }>>;
        type F64 = FiniteField<2, 64, Polynomial<{ (1u128 << 64) | 0x1B }>>;
        assert_eq!(std::format!("{}", Elem::<F3>::from_raw(0xFF)), "7");
        assert_eq!(std::format!("{}", Elem::<F12>::from_raw(0xABC)), "abc");
        assert_eq!(std::format!("{}", Elem::<F13>::from_raw(0x1FFF)), "1fff");
        assert_eq!(std::format!("{}", Elem::<F16>::from_raw(0xBEEF)), "beef");
        assert_eq!(
            std::format!("{}", Elem::<F32>::from_raw(0xDEAD_BEEF)),
            "deadbeef"
        );
        assert_eq!(
            std::format!("{}", Elem::<F64>::from_raw(u64::MAX)),
            "ffffffffffffffff"
        );
    }

    /// The masked byte lanes keep the low degree bits on decode and emit
    /// zero padding on encode.
    #[test]
    fn flat_byte_lanes_mask_on_decode_and_pad_on_encode() {
        type F4 = FiniteField<2, 4, Polynomial<0x13>>;
        type F12 = FiniteField<2, 12, Polynomial<0x1009>>;
        type F13 = FiniteField<2, 13, Polynomial<0x201B>>;
        type F24 = FiniteField<2, 24, Polynomial<{ (1u128 << 24) | 0x1B }>>;
        assert_eq!(Elem::<F4>::from_bytes([0xFF]).to_raw(), 0xF);
        assert_eq!(Elem::<F12>::from_bytes([0xFF, 0xFF]).to_raw(), 0xFFF);
        assert_eq!(Elem::<F13>::from_bytes([0xFF, 0xFF]).to_raw(), 0x1FFF);
        assert_eq!(
            Elem::<F24>::from_bytes([0xFF, 0xFF, 0xFF, 0xFF]).to_raw(),
            0x00FF_FFFF
        );
        assert_eq!(Elem::<F4>::from_raw(0xF).to_bytes(), [0x0F]);
        assert_eq!(Elem::<F12>::from_raw(0xABC).to_bytes(), [0xBC, 0x0A]);
        assert_eq!(Elem::<F13>::from_raw(0x1ABC).to_bytes(), [0xBC, 0x1A]);
        assert_eq!(
            Elem::<F24>::from_raw(0x00AB_CDEF).to_bytes(),
            [0xEF, 0xCD, 0xAB, 0x00]
        );
    }

    /// Field laws over every flat word width: exhaustive triples on the
    /// smallest rows and sampled triples on the wider ones.
    fn check_field_laws<F: crate::field::binary::BinaryField + crate::field::FieldBuffer>(
        seed: u64,
        samples: u32,
    ) {
        let order = F::ORDER;
        assert_eq!(order, 1u128 << F::DEGREE);
        let zero = Elem::<F>::ZERO;
        let one = Elem::<F>::ONE;
        let element = |index: u128| Elem::<F>::from_index(index).expect("index below the order");

        let check = |a: Elem<F>, b: Elem<F>, c: Elem<F>| {
            assert_eq!(a + b, a - b, "characteristic two addition");
            assert_eq!(a + a, zero);
            assert_eq!(-a, a);
            assert_eq!(a * one, a);
            assert_eq!(a * zero, zero);
            assert_eq!(a * b, b * a);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a.square(), a * a);
            if a == zero {
                assert_eq!(a.inv(), zero);
            } else {
                assert_eq!(a * a.inv(), one, "inverse of {a:?}");
            }
            assert_eq!(a / b, a * b.inv());
            assert_eq!(a / zero, zero);
            assert_eq!(zero / a, zero);
            assert_eq!(a.pow(0), one);
            assert_eq!(a.pow(1), a);
            assert_eq!(a.pow(2), a * a);
            if a != zero {
                assert_eq!(a.pow(order - 1), one, "Fermat at {a:?}");
            }
            // `a^(order - 1) = 1` for nonzero `a`, so `a^(order + 3) = a^4`.
            assert_eq!(a.pow(order + 3), a.pow(4));
            assert_eq!(element(a.to_index()), a);
            let mut lane = [0u8; 64];
            let lane = &mut lane[..F::BYTES];
            F::encode(lane, a);
            assert_eq!(F::decode(lane), a);
            let expected_backend = if matches!(F::DEGREE, 2..=4) {
                match crate::backend() {
                    crate::Backend::V4x => crate::Backend::V4x,
                    crate::Backend::V3GfniCrypto | crate::Backend::V3 => crate::Backend::V3,
                    crate::Backend::V2 => crate::Backend::V2,
                    _ => crate::Backend::Scalar,
                }
            } else {
                crate::Backend::Scalar
            };
            assert_eq!(crate::backend_for::<F>(), expected_backend);
        };

        // Exhaustive triples where the whole cube is small, sampled above.
        let sweep = if order <= 16 { order } else { 0 };
        for i in 0..sweep {
            for j in 0..sweep {
                for k in 0..sweep {
                    check(element(i), element(j), element(k));
                }
            }
        }
        // Sample full-width raw words, masked to the field's degree. A
        // wider row thus exercises its high coordinates, including bit 63
        // of GF(2^64), rather than only the low 32 bits.
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut word = state;
            word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            word ^= word >> 31;
            u128::from(word) & (order - 1)
        };
        for _ in 0..samples {
            let (i, j, k) = (next(), next(), next());
            check(element(i), element(j), element(k));
        }
    }

    #[test]
    fn flat_polynomial_rows_satisfy_the_field_laws() {
        check_field_laws::<FiniteField<2, 3, Polynomial<0xB>>>(0x0301, 32);
        check_field_laws::<FiniteField<2, 4, Polynomial<0x13>>>(0x0401, 32);
        check_field_laws::<FiniteField<2, 5, Polynomial<0x25>>>(0x0501, 32);
        check_field_laws::<FiniteField<2, 10, Polynomial<0x409>>>(0x0A01, 32);
        check_field_laws::<FiniteField<2, 12, Polynomial<0x1009>>>(0x0C01, 32);
        check_field_laws::<FiniteField<2, 13, Polynomial<0x201B>>>(0x0D01, 32);
        check_field_laws::<FiniteField<2, 16, Polynomial<{ (1 << 16) | 0x2D }>>>(0x1001, 32);
        check_field_laws::<FiniteField<2, 24, Polynomial<{ (1u128 << 24) | 0x1B }>>>(0x1801, 32);
        check_field_laws::<FiniteField<2, 32, Polynomial<{ (1u128 << 32) | 0xC5 }>>>(0x2001, 32);
        check_field_laws::<FiniteField<2, 48, Polynomial<{ (1u128 << 48) | 0x2D }>>>(0x3001, 32);
        check_field_laws::<FiniteField<2, 64, Polynomial<{ (1u128 << 64) | 0x1B }>>>(0x4001, 32);
    }

    /// Degree 64 covers the full 64-bit coordinate range, including bit 63,
    /// in `const` evaluation.
    #[test]
    fn degree_64_const_arithmetic_covers_the_full_word() {
        type F64 = FiniteField<2, 64, Polynomial<{ (1u128 << 64) | 0x1B }>>;
        const ZERO: Elem<F64> = Elem::<F64>::from_raw(0);
        const ONE: Elem<F64> = Elem::<F64>::from_raw(1);
        const HIGH: Elem<F64> = Elem::<F64>::from_raw(1u64 << 63);
        const ALL: Elem<F64> = Elem::<F64>::from_raw(u64::MAX);
        const _: () = {
            assert!(ZERO.inv().to_raw() == 0);
            assert!(ZERO.mul(ALL).to_raw() == 0);
            assert!(ZERO.div(ALL).to_raw() == 0);
            assert!(ALL.div(ZERO).to_raw() == 0);
            assert!(ONE.inv().to_raw() == 1);
            assert!(HIGH.mul(HIGH.inv()).to_raw() == 1);
            assert!(ALL.mul(ALL.inv()).to_raw() == 1);
            assert!(ALL.to_raw() == u64::MAX);
            assert!(ALL.pow(0).to_raw() == 1);
            assert!(ALL.pow(1).to_raw() == ALL.to_raw());
            assert!(HIGH.pow(2).to_raw() == HIGH.mul(HIGH).to_raw());
            assert!(ALL.pow((1u128 << 64) - 1).to_raw() == 1);
        };
    }

    /// A reducible polynomial at a wide degree is rejected when the
    /// representation's constants are evaluated.
    #[test]
    #[should_panic(expected = "polynomial is reducible")]
    fn validate_rejects_a_reducible_degree_twelve_polynomial() {
        BinaryDescription::polynomial(12, (1u128 << 12) | 1).validate();
    }
}
