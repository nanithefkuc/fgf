//! The Mersenne31 row and its scalar body.
//!
//! Reduction exploits `2^31 ≡ 1 (mod p)`: the high bit folds back into the
//! low 31 bits, followed by one conditional subtract. The public contract for
//! this field lives on the [`prime`](crate::prime) facade.

use super::extension::Descriptor;
use super::extension::descriptor::PrimePresentation;
use super::finite_field::{FiniteField, FiniteFieldRepr, checked_order};
use super::{Elem, Field, FieldBuffer, HasGenerator, PrimeCharacteristic, RangeError, Validate};

/// The field modulus, the Mersenne prime `2^31 − 1`.
pub(crate) const MODULUS: u32 = 0x7FFF_FFFF;

/// Reduces an arbitrary 32-bit lane to the canonical range `0..p`.
///
/// `2^31 ≡ 1 (mod p)`, so folding the top bit into the low 31 bits and one
/// conditional subtract suffices for any `u32`.
///
/// `reduce` maps a machine integer into the residue range; element storage
/// is canonical by construction.
#[inline]
#[must_use]
pub const fn reduce(x: u32) -> u32 {
    let s = (x & MODULUS) + (x >> 31);
    if s >= MODULUS { s - MODULUS } else { s }
}

/// Adds two canonical lanes `0..p`.
#[inline]
#[must_use]
const fn add_canonical(a: u32, b: u32) -> u32 {
    let sum = a + b;
    if sum >= MODULUS { sum - MODULUS } else { sum }
}

/// Subtracts two canonical lanes `0..p`.
#[inline]
#[must_use]
const fn sub_canonical(a: u32, b: u32) -> u32 {
    let (diff, borrow) = a.overflowing_sub(b);
    if borrow {
        diff.wrapping_add(MODULUS)
    } else {
        diff
    }
}

/// Negates a canonical lane `0..p`, mapping zero to zero.
#[inline]
#[must_use]
const fn neg_canonical(a: u32) -> u32 {
    if a == 0 { 0 } else { MODULUS - a }
}

/// Multiplies two canonical lanes `0..p` without branches or conditional moves.
///
/// For `0 <= a, b < p = 2^31 - 1`, `lo + hi <= 2p - 3` and `lo + hi != p`
/// (since `p` is prime and cannot divide `a * b` unless `a == 0` or `b == 0`,
/// which gives `lo + hi == 0`). Thus folding bit 31 back with `+ 1` is exact.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub(crate) const fn mul_canonical(a: u32, b: u32) -> u32 {
    let product = a as u64 * b as u64;
    let lo = (product as u32) & MODULUS;
    let hi = (product >> 31) as u32;
    let s = lo + hi;
    (s & MODULUS) + (s >> 31)
}

/// Squares a canonical lane `n` times.
#[inline]
#[must_use]
const fn sq_n(mut x: u32, n: u32) -> u32 {
    let mut i = 0;
    while i < n {
        x = mul_canonical(x, x);
        i += 1;
    }
    x
}

/// Multiplicative inverse of a canonical lane via a fixed 38-multiply
/// addition chain for `p - 2 = 2^31 - 3 = (2^29 - 1) * 4 + 1`.
///
/// Maps zero to zero naturally because every intermediate product is zero.
#[inline]
#[must_use]
const fn inv_canonical(x: u32) -> u32 {
    let x2 = mul_canonical(mul_canonical(x, x), x); // 2^2 - 1
    let x3 = mul_canonical(mul_canonical(x2, x2), x); // 2^3 - 1
    let x6 = mul_canonical(sq_n(x3, 3), x3); // 2^6 - 1
    let x7 = mul_canonical(mul_canonical(x6, x6), x); // 2^7 - 1
    let x14 = mul_canonical(sq_n(x7, 7), x7); // 2^14 - 1
    let x15 = mul_canonical(mul_canonical(x14, x14), x); // 2^15 - 1
    let x29 = mul_canonical(sq_n(x15, 14), x14); // 2^29 - 1
    mul_canonical(sq_n(x29, 2), x) // 2^31 - 3
}

/// The Mersenne fold presentation of GF(2^31 − 1).
///
/// One canonical `u32` per element, reduced with `2^31 ≡ 1`. Field
/// [`NAME`](Field::NAME): `GF(2^31 - 1)`; this label: `mersenne-fold`. The
/// [`Residue`](crate::prime::Residue) row at the same modulus is a distinct
/// presentation with `u64` storage; values move between the two by residue,
/// never by buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct MersenneFold;

impl super::private::Sealed for MersenneFold {}

impl FiniteFieldRepr<0x7FFF_FFFF, 1> for MersenneFold {
    const NAME: &'static str = "mersenne-fold";
}

impl super::private::FiniteFieldReprValidation<0x7FFF_FFFF, 1> for MersenneFold {
    const VALID: () = {
        checked_order::<0x7FFF_FFFF, 1>();
    };
}

/// GF(2^31 − 1): the [`MersenneFold`] row of the canonical family.
pub type Mersenne31 = FiniteField<0x7FFF_FFFF, 1, MersenneFold>;

/// Prime factors of the group order `p − 1`, for the generator check.
const GROUP_FACTORS: [u64; 7] = [2, 3, 7, 11, 31, 151, 331];

/// Whether `candidate` has full multiplicative order `p − 1`.
const fn is_primitive(candidate: u64) -> bool {
    let order = (MODULUS - 1) as u64;
    if super::powmod(candidate, order, MODULUS as u64) != 1 {
        return false;
    }
    let mut i = 0;
    while i < GROUP_FACTORS.len() {
        if super::powmod(candidate, order / GROUP_FACTORS[i], MODULUS as u64) == 1 {
            return false;
        }
        i += 1;
    }
    true
}

impl Field for Mersenne31 {
    type Raw = u32;
    type Characteristic = PrimeCharacteristic<{ MODULUS as u64 }>;
    const NAME: &'static str = "GF(2^31 - 1)";
    const DEGREE: u32 = 1;
    const ORDER: u128 = MODULUS as u128;
}

impl super::private::RawArithmetic<u32> for Mersenne31 {
    const ZERO_RAW: u32 = 0;
    const ONE_RAW: u32 = 1;
    const VALID: () =
        <MersenneFold as super::private::FiniteFieldReprValidation<0x7FFF_FFFF, 1>>::VALID;

    #[inline]
    fn canonical_raw(raw: u32) -> u32 {
        reduce(raw)
    }

    #[inline]
    fn add_raw(left: u32, right: u32) -> u32 {
        add_canonical(left, right)
    }

    #[inline]
    fn sub_raw(left: u32, right: u32) -> u32 {
        sub_canonical(left, right)
    }

    #[inline]
    fn neg_raw(value: u32) -> u32 {
        neg_canonical(value)
    }

    #[inline]
    fn mul_raw(left: u32, right: u32) -> u32 {
        mul_canonical(left, right)
    }

    #[inline]
    fn inv_raw(value: u32) -> u32 {
        inv_canonical(reduce(value))
    }
}

impl super::private::RowAccess for Mersenne31 {
    const DESCRIPTOR: &'static Descriptor =
        &Descriptor::prime(MODULUS as u64, PrimePresentation::MersenneFold);
    const BINARY_DESCRIPTION: Option<&'static super::binary::description::BinaryDescription> = None;

    #[inline]
    fn prime_coordinates_into(dst: &mut [u64], raw: <Self as Field>::Raw) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            dst.len(),
            1,
            "prime coordinate count differs from the field degree"
        );
        dst[0] = u64::from(reduce(raw));
    }

    #[inline]
    fn from_prime_coordinates(src: &[u64]) -> <Self as Field>::Raw {
        let () = Validate::<Self>::OK;
        assert_eq!(
            src.len(),
            1,
            "prime coordinate count differs from the field degree"
        );
        assert!(
            src[0] < u64::from(MODULUS),
            "prime coordinate is not below the characteristic"
        );
        // The checked coordinate is below the modulus, so it fits the lane.
        #[allow(clippy::cast_possible_truncation)]
        let residue = src[0] as u32;
        residue
    }

    #[inline]
    fn from_prime(value: u64) -> <Self as Field>::Raw {
        // Shares the inherent `from_raw` body, so const and runtime
        // contexts build exactly the same element. The remainder below
        // the modulus fits the lane.
        #[allow(clippy::cast_possible_truncation)]
        Elem::<Self>::from_raw((value % u64::from(MODULUS)) as u32).to_raw()
    }

    #[inline]
    fn to_prime(raw: <Self as Field>::Raw) -> Option<u64> {
        let () = Validate::<Self>::OK;
        Some(u64::from(reduce(raw)))
    }

    fn coordinate_word(_raw: <Self as Field>::Raw) -> u64 {
        panic!("coordinate word on a row of odd characteristic");
    }

    fn from_coordinate_word(_word: u64) -> <Self as Field>::Raw {
        panic!("coordinate word on a row of odd characteristic");
    }
}

impl super::private::GeneratorRaw for Mersenne31 {
    const GENERATOR_RAW: u32 = {
        assert!(
            is_primitive(7),
            "Mersenne31 generator does not have full order"
        );
        7
    };
}

impl HasGenerator for Mersenne31 {}

impl FieldBuffer for Mersenne31 {
    const BYTES: usize = 4;
    const STORAGE_BITS: u32 = 32;

    #[inline]
    fn decode(bytes: &[u8]) -> Elem<Self> {
        let () = Validate::<Self>::OK;
        let bytes: [u8; 4] = bytes.try_into().expect(
            "FieldBuffer::decode: bytes has the wrong byte width for a GF(2^31 - 1) element",
        );
        Elem::<Self>::from_raw(u32::from_le_bytes(bytes))
    }

    #[inline]
    fn encode(bytes: &mut [u8], value: Elem<Self>) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            4,
            "FieldBuffer::encode: bytes has the wrong byte width for a GF(2^31 - 1) element"
        );
        bytes.copy_from_slice(&value.to_raw().to_le_bytes());
    }
}

impl Elem<Mersenne31> {
    /// Decodes a little-endian lane: every `u32` is accepted and reduced
    /// modulo the characteristic.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 4]) -> Self {
        Self::from_raw(u32::from_le_bytes(bytes))
    }

    /// Encodes to the stable little-endian representation.
    #[inline]
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 4] {
        self.raw.to_le_bytes()
    }

    /// Wraps a raw lane, reducing it into canonical storage.
    #[inline]
    #[must_use]
    pub const fn from_raw(value: u32) -> Self {
        let () = super::Validate::<Mersenne31>::OK;
        Elem { raw: reduce(value) }
    }

    /// The element with ordinary residue `value`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `value` is at or above the modulus.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn from_residue(value: u64) -> Result<Self, RangeError> {
        match super::check_residue(value, MODULUS as u64) {
            Ok(checked) => Ok(Self::from_raw(checked as u32)),
            Err(error) => Err(error),
        }
    }

    /// The ordinary residue naming this element. Always `Some` at degree
    /// one.
    #[inline]
    #[must_use]
    pub const fn to_residue(self) -> Option<u64> {
        Some(self.raw as u64)
    }

    /// Field addition.
    #[inline]
    #[must_use]
    pub const fn add(self, rhs: Self) -> Self {
        Elem {
            raw: add_canonical(self.raw, rhs.raw),
        }
    }

    /// Field subtraction.
    #[inline]
    #[must_use]
    pub const fn sub(self, rhs: Self) -> Self {
        Elem {
            raw: sub_canonical(self.raw, rhs.raw),
        }
    }

    /// Additive inverse. `neg(0) == 0`.
    #[inline]
    #[must_use]
    pub const fn neg(self) -> Self {
        Elem {
            raw: neg_canonical(self.raw),
        }
    }

    /// Field multiplication, folding the 62-bit product with `2^31 ≡ 1`.
    #[inline]
    #[must_use]
    pub const fn mul(self, rhs: Self) -> Self {
        Elem {
            raw: mul_canonical(self.raw, rhs.raw),
        }
    }

    /// Squares the element.
    #[inline]
    #[must_use]
    pub const fn square(self) -> Self {
        self.mul(self)
    }

    /// Multiplicative inverse by Fermat's little theorem (`a^(p−2)`).
    ///
    /// Maps zero to zero by convention.
    #[inline]
    #[must_use]
    pub const fn inv(self) -> Self {
        Elem {
            raw: inv_canonical(self.raw),
        }
    }

    /// Field division. Returns zero when the divisor is zero.
    ///
    /// `x / 0 == 0` is a definition, not an oversight: keeping division total
    /// leaves hot loops branch-free and keeps this callable from `const`
    /// context.
    #[inline]
    #[must_use]
    pub const fn div(self, rhs: Self) -> Self {
        if rhs.raw == 0 {
            return Self::ZERO;
        }
        self.mul(rhs.inv())
    }

    /// Raises to an unsigned integer power. `pow(_, 0) == ONE`.
    #[inline]
    #[must_use]
    pub const fn pow(self, mut exponent: u128) -> Self {
        let mut base = self;
        let mut result = Self::ONE;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = result.mul(base);
            }
            base = base.square();
            exponent >>= 1;
        }
        result
    }

    /// The canonical form of this element. Storage is canonical already, so
    /// this preserves every constructed element.
    #[inline]
    #[must_use]
    pub const fn canonical(self) -> Self {
        Self::from_raw(self.raw)
    }
}

impl core::fmt::Display for Elem<Mersenne31> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "{}", self.raw)
    }
}

#[cfg(test)]
mod tests {
    use super::{Elem, MODULUS, Mersenne31, is_primitive, reduce};

    /// The Mersenne fold reduces every non-canonical lane branchlessly.
    #[test]
    fn fold_reduces_noncanonical_lanes() {
        assert_eq!(reduce(0x8000_0000), 1);
        assert_eq!(reduce(0xFFFF_FFFF), 1);
        assert_eq!(reduce(0x7FFF_FFFF), 0);
    }

    const fn gcd(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }

    /// `g^k` has full order `p − 1` exactly when `gcd(k, p − 1) = 1`, so the
    /// check must accept and reject powers of the generator by that rule.
    #[test]
    fn primitivity_follows_generator_power_coprimality() {
        let generator = Elem::<Mersenne31>::from_raw(core::hint::black_box(
            Elem::<Mersenne31>::GENERATOR.to_raw(),
        ));
        for k in 1..=96u64 {
            let candidate = u64::from(generator.pow(u128::from(k)).to_raw());
            assert_eq!(
                is_primitive(core::hint::black_box(candidate)),
                gcd(k, u64::from(MODULUS - 1)) == 1,
                "7^{k}"
            );
        }
    }

    /// Zero has no multiplicative order; one and `−1` have orders 1 and 2.
    #[test]
    fn primitivity_rejects_degenerate_orders() {
        for candidate in [0, 1, u64::from(MODULUS - 1)] {
            assert!(
                !is_primitive(core::hint::black_box(candidate)),
                "{candidate}"
            );
        }
    }

    /// Canonical arithmetic helpers and the fixed addition-chain inverse match
    /// widening `u128 % p` arithmetic across boundary values.
    #[test]
    fn canonical_ops_and_inv_chain_match_model() {
        use crate::field::private::RawArithmetic;

        let p = u128::from(MODULUS);
        let edges: [u32; 10] = [
            0,
            1,
            2,
            7,
            0x3FFF_FFFF,
            0x4000_0000,
            MODULUS - 3,
            MODULUS - 2,
            MODULUS - 1,
            0x1234_5678,
        ];
        assert_eq!(Elem::<Mersenne31>::from_raw(0).inv().to_raw(), 0);
        assert_eq!(Mersenne31::inv_raw(MODULUS), 0);
        for &a in &edges {
            let ea = Elem::<Mersenne31>::from_raw(a);
            assert_eq!(u128::from(ea.neg().to_raw()), (p - u128::from(a)) % p);
            assert_eq!(Mersenne31::neg_raw(a), ea.neg().to_raw());
            let inv = ea.inv();
            assert_eq!(Mersenne31::inv_raw(a), inv.to_raw());
            if a == 0 {
                assert_eq!(inv.to_raw(), 0);
            } else {
                assert_eq!(ea.mul(inv).to_raw(), 1, "inv failed for {a}");
                assert_eq!(
                    u128::from(inv.to_raw()),
                    u128::from(crate::field::powmod(
                        u64::from(a),
                        u64::from(MODULUS - 2),
                        u64::from(MODULUS),
                    ))
                );
            }
            for &b in &edges {
                let eb = Elem::<Mersenne31>::from_raw(b);
                assert_eq!(
                    u128::from(ea.add(eb).to_raw()),
                    (u128::from(a) + u128::from(b)) % p
                );
                assert_eq!(Mersenne31::add_raw(a, b), ea.add(eb).to_raw());
                assert_eq!(
                    u128::from(ea.sub(eb).to_raw()),
                    (u128::from(a) + p - u128::from(b)) % p
                );
                assert_eq!(Mersenne31::sub_raw(a, b), ea.sub(eb).to_raw());
                assert_eq!(
                    u128::from(ea.mul(eb).to_raw()),
                    (u128::from(a) * u128::from(b)) % p
                );
                assert_eq!(Mersenne31::mul_raw(a, b), ea.mul(eb).to_raw());
            }
        }
    }
}
