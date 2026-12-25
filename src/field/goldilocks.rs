//! The Goldilocks row and its scalar body.
//!
//! Reduction uses `2^64 ≡ 2^32 − 1 (mod p)`, the split-fold that makes
//! Goldilocks fast on 32-bit-half integer SIMD. The public contract for this
//! field lives on the [`prime`](crate::prime) facade.

use super::extension::Descriptor;
use super::extension::descriptor::PrimePresentation;
use super::finite_field::{FiniteField, FiniteFieldRepr, checked_order};
use super::{Elem, Field, FieldBuffer, HasGenerator, PrimeCharacteristic, RangeError, Validate};

/// The field modulus, `2^64 − 2^32 + 1`.
pub(crate) const MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

/// `2^32 − 1`, the residue of `2^64` modulo `p` and the fold constant.
const EPSILON: u64 = 0xFFFF_FFFF;

/// Reduces a value already in `0..2^64` to the canonical range `0..p`.
///
/// A single conditional subtract suffices: any `u64` exceeds `p` by less than
/// `2^32`.
///
/// The `reduce*` family maps a machine integer into the residue range;
/// element storage is canonical by construction.
#[inline]
#[must_use]
pub const fn reduce(x: u64) -> u64 {
    if x >= MODULUS { x - MODULUS } else { x }
}

/// Adds two canonical lanes `0..p` without widening to `u128`.
///
/// If `a + b` wraps past `2^64`, the lost `2^64` folds back as `+ EPSILON`;
/// since `a, b < p`, the wrapped result is at most `p - 2`, so no second
/// subtraction is needed.
#[inline]
#[must_use]
const fn add_canonical(a: u64, b: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    if carry {
        sum.wrapping_add(EPSILON)
    } else {
        reduce(sum)
    }
}

/// Subtracts two canonical lanes `0..p` without widening to `u128`.
///
/// If `a < b`, the gained `2^64` is removed by subtracting `EPSILON`,
/// leaving `a - b + p` in `1..p`.
#[inline]
#[must_use]
const fn sub_canonical(a: u64, b: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    if borrow {
        diff.wrapping_sub(EPSILON)
    } else {
        diff
    }
}

/// Negates a canonical lane `0..p`, mapping zero to zero.
#[inline]
#[must_use]
const fn neg_canonical(a: u64) -> u64 {
    if a == 0 { 0 } else { MODULUS - a }
}

/// Reduces a full 128-bit product modulo `p`, returning a canonical lane.
///
/// Splits the high 64 bits at the 32-bit boundary and folds each part with
/// `2^64 ≡ 2^32 − 1` and `2^96 ≡ −1`, the Plonky2 Goldilocks reduction. The
/// constants are derived from the modulus, not copied from a comparable.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub const fn reduce_wide(x: u128) -> u64 {
    let x_lo = x as u64;
    let x_hi = (x >> 64) as u64;
    let x_hi_hi = x_hi >> 32;
    let x_hi_lo = x_hi & EPSILON;

    // 2^96 ≡ −1, so subtract the top 32 bits of the high word.
    let (t0, borrow) = x_lo.overflowing_sub(x_hi_hi);
    let t0 = if borrow { t0.wrapping_sub(EPSILON) } else { t0 };
    // 2^64 ≡ 2^32 − 1, so scale the low 32 bits of the high word by EPSILON.
    let t1 = x_hi_lo * EPSILON;
    let (res, carry) = t0.overflowing_add(t1);
    // `t1 <= (2^32 - 1)^2`, so `carry` (res + EPSILON < p - 1) and
    // `res >= p` (res.overflowing_add(EPSILON) wraps to res - p) are mutually
    // exclusive; one add with the 32-bit fold constant handles both.
    let (res_adj, wrap) = res.overflowing_add(EPSILON);
    if carry || wrap { res_adj } else { res }
}

/// The Goldilocks fold presentation of GF(2^64 − 2^32 + 1).
///
/// One canonical `u64` per element, with 128-bit products reduced by
/// `2^64 ≡ 2^32 − 1`. Field [`NAME`](Field::NAME): `GF(2^64 - 2^32 + 1)`;
/// this label: `goldilocks-fold`. The [`Residue`](crate::prime::Residue) row at the
/// same modulus is a distinct presentation; values move between the two by
/// residue, never by buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct GoldilocksFold;

impl super::private::Sealed for GoldilocksFold {}

impl FiniteFieldRepr<0xFFFF_FFFF_0000_0001, 1> for GoldilocksFold {
    const NAME: &'static str = "goldilocks-fold";
}

impl super::private::FiniteFieldReprValidation<0xFFFF_FFFF_0000_0001, 1> for GoldilocksFold {
    const VALID: () = {
        checked_order::<0xFFFF_FFFF_0000_0001, 1>();
    };
}

/// GF(2^64 − 2^32 + 1): the [`GoldilocksFold`] row of the canonical family.
pub type Goldilocks = FiniteField<0xFFFF_FFFF_0000_0001, 1, GoldilocksFold>;

/// Prime factors of the group order `p − 1`, for the generator check.
const GROUP_FACTORS: [u64; 6] = [2, 3, 5, 17, 257, 65537];

/// Whether `candidate` has full multiplicative order `p − 1`.
const fn is_primitive(candidate: u64) -> bool {
    let order = MODULUS - 1;
    if super::powmod(candidate, order, MODULUS) != 1 {
        return false;
    }
    let mut i = 0;
    while i < GROUP_FACTORS.len() {
        if super::powmod(candidate, order / GROUP_FACTORS[i], MODULUS) == 1 {
            return false;
        }
        i += 1;
    }
    true
}

impl Field for Goldilocks {
    type Raw = u64;
    type Characteristic = PrimeCharacteristic<MODULUS>;
    const NAME: &'static str = "GF(2^64 - 2^32 + 1)";
    const DEGREE: u32 = 1;
    const ORDER: u128 = MODULUS as u128;
}

impl super::private::RawArithmetic<u64> for Goldilocks {
    const ZERO_RAW: u64 = 0;
    const ONE_RAW: u64 = 1;
    const VALID: () = <GoldilocksFold as super::private::FiniteFieldReprValidation<
        0xFFFF_FFFF_0000_0001,
        1,
    >>::VALID;

    #[inline]
    fn canonical_raw(raw: u64) -> u64 {
        reduce(raw)
    }

    #[inline]
    fn add_raw(left: u64, right: u64) -> u64 {
        add_canonical(left, right)
    }

    #[inline]
    fn sub_raw(left: u64, right: u64) -> u64 {
        sub_canonical(left, right)
    }

    #[inline]
    fn neg_raw(value: u64) -> u64 {
        neg_canonical(value)
    }

    #[inline]
    fn mul_raw(left: u64, right: u64) -> u64 {
        reduce_wide(u128::from(left) * u128::from(right))
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
    fn inv_raw(value: u64) -> u64 {
        if reduce(value) == 0 {
            return 0;
        }
        Elem::<Goldilocks>::from_raw(value)
            .pow((MODULUS - 2) as u128)
            .to_raw()
    }
}

impl super::private::RowAccess for Goldilocks {
    const DESCRIPTOR: &'static Descriptor =
        &Descriptor::prime(MODULUS, PrimePresentation::GoldilocksFold);
    const BINARY_DESCRIPTION: Option<&'static super::binary::description::BinaryDescription> = None;

    #[inline]
    fn prime_coordinates_into(dst: &mut [u64], raw: <Self as Field>::Raw) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            dst.len(),
            1,
            "prime coordinate count differs from the field degree"
        );
        dst[0] = reduce(raw);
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
            src[0] < MODULUS,
            "prime coordinate is not below the characteristic"
        );
        src[0]
    }

    #[inline]
    fn from_prime(value: u64) -> <Self as Field>::Raw {
        // Shares the inherent `from_raw` body, so const and runtime
        // contexts build exactly the same element.
        Elem::<Self>::from_raw(value).to_raw()
    }

    #[inline]
    fn to_prime(raw: <Self as Field>::Raw) -> Option<u64> {
        let () = Validate::<Self>::OK;
        Some(reduce(raw))
    }

    fn coordinate_word(_raw: <Self as Field>::Raw) -> u64 {
        panic!("coordinate word on a row of odd characteristic");
    }

    fn from_coordinate_word(_word: u64) -> <Self as Field>::Raw {
        panic!("coordinate word on a row of odd characteristic");
    }
}

impl super::private::GeneratorRaw for Goldilocks {
    const GENERATOR_RAW: u64 = {
        assert!(
            is_primitive(7),
            "Goldilocks generator does not have full order"
        );
        7
    };
}

impl HasGenerator for Goldilocks {}

impl FieldBuffer for Goldilocks {
    const BYTES: usize = 8;
    const STORAGE_BITS: u32 = 64;

    #[inline]
    fn decode(bytes: &[u8]) -> Elem<Self> {
        let () = Validate::<Self>::OK;
        let bytes: [u8; 8] = bytes.try_into().expect(
            "FieldBuffer::decode: bytes has the wrong byte width for a GF(2^64 - 2^32 + 1) element",
        );
        Elem::<Self>::from_raw(u64::from_le_bytes(bytes))
    }

    #[inline]
    fn encode(bytes: &mut [u8], value: Elem<Self>) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            8,
            "FieldBuffer::encode: bytes has the wrong byte width for a GF(2^64 - 2^32 + 1) element"
        );
        bytes.copy_from_slice(&value.to_raw().to_le_bytes());
    }
}

impl Elem<Goldilocks> {
    /// Decodes a little-endian lane: every `u64` is accepted and reduced
    /// modulo the characteristic.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 8]) -> Self {
        Self::from_raw(u64::from_le_bytes(bytes))
    }

    /// Encodes to the stable little-endian representation.
    #[inline]
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 8] {
        self.raw.to_le_bytes()
    }

    /// Wraps a raw lane, reducing it into canonical storage.
    #[inline]
    #[must_use]
    pub const fn from_raw(value: u64) -> Self {
        let () = super::Validate::<Goldilocks>::OK;
        Elem { raw: reduce(value) }
    }

    /// The element with ordinary residue `value`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `value` is at or above the modulus.
    #[inline]
    pub const fn from_residue(value: u64) -> Result<Self, RangeError> {
        match super::check_residue(value, MODULUS) {
            Ok(checked) => Ok(Self::from_raw(checked)),
            Err(error) => Err(error),
        }
    }

    /// The ordinary residue naming this element. Always `Some` at degree
    /// one.
    #[inline]
    #[must_use]
    pub const fn to_residue(self) -> Option<u64> {
        Some(self.raw)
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

    /// Field multiplication, folding the 128-bit product modulo `p`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_lossless)]
    pub const fn mul(self, rhs: Self) -> Self {
        Elem {
            raw: reduce_wide(self.raw as u128 * rhs.raw as u128),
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
        self.pow((MODULUS - 2) as u128)
    }

    /// Field division. Returns zero when the divisor is zero.
    ///
    /// `x / 0 == 0` is a definition, not an oversight: keeping division total
    /// leaves hot loops branch-free and keeps this callable from `const`
    /// context.
    #[inline]
    #[must_use]
    pub const fn div(self, rhs: Self) -> Self {
        if reduce(rhs.raw) == 0 {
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

impl core::fmt::Display for Elem<Goldilocks> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "{}", self.raw)
    }
}

#[cfg(test)]
mod tests {
    use super::{Elem, Goldilocks, MODULUS, is_primitive, reduce, reduce_wide};

    /// The Goldilocks split reduction chain lands on its published
    /// constants.
    #[test]
    fn fold_reductions_match_known_answers() {
        use crate::field::private::RawArithmetic;

        assert_eq!(reduce(0xFFFF_FFFF_0000_0001), 0);
        assert_eq!(reduce(u64::MAX), 0xFFFF_FFFE);
        assert_eq!(reduce_wide(1u128 << 64), 0xFFFF_FFFF); // 2^64 = 2^32 − 1
        assert_eq!(reduce_wide(1u128 << 96), 0xFFFF_FFFF_0000_0000); // 2^96 = −1
        let p = u128::from(MODULUS);
        let wide_edges: [u128; 10] = [
            0,
            1,
            p - 1,
            p,
            p + 1,
            u128::from(u64::MAX),
            u128::from(u64::MAX) + u128::from(0xFFFF_FFFF_u64),
            (p - 1) * (p - 1),
            u128::MAX - 1,
            u128::MAX,
        ];
        for &x in &wide_edges {
            let got = reduce_wide(core::hint::black_box(x));
            assert!(got < MODULUS, "reduce_wide({x:#x}) = {got:#x} >= p");
            assert_eq!(u128::from(got), x % p, "reduce_wide({x:#x})");
        }
        // Cover all three `(carry, wrap)` outcomes in `reduce_wide` and `mul_raw`.
        let mul_edges: [u64; 7] = [
            0,
            1,
            0xFFFF_FFFF,
            0x1_0000_0000,
            MODULUS - 2,
            MODULUS - 1,
            u64::MAX,
        ];
        for &a in &mul_edges {
            for &b in &mul_edges {
                let want = ((u128::from(a) % p) * (u128::from(b) % p)) % p;
                let got = Goldilocks::mul_raw(a, b);
                assert!(got < MODULUS);
                assert_eq!(u128::from(got), want, "mul_raw({a:#x}, {b:#x})");
                assert_eq!(
                    u128::from(
                        Elem::<Goldilocks>::from_raw(a)
                            .mul(Elem::<Goldilocks>::from_raw(b))
                            .to_raw()
                    ),
                    want
                );
            }
        }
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
        let generator = Elem::<Goldilocks>::from_raw(core::hint::black_box(
            Elem::<Goldilocks>::GENERATOR.to_raw(),
        ));
        for k in 1..=96u64 {
            let candidate = generator.pow(u128::from(k)).to_raw();
            assert_eq!(
                is_primitive(core::hint::black_box(candidate)),
                gcd(k, MODULUS - 1) == 1,
                "7^{k}"
            );
        }
    }

    /// Zero has no multiplicative order; one and `−1` have orders 1 and 2.
    #[test]
    fn primitivity_rejects_degenerate_orders() {
        for candidate in [0, 1, MODULUS - 1] {
            assert!(
                !is_primitive(core::hint::black_box(candidate)),
                "{candidate}"
            );
        }
    }

    /// Canonical `add`/`sub`/`neg` match `u128 % p` across carry and borrow
    /// boundaries.
    #[test]
    fn canonical_add_sub_neg_match_model() {
        use crate::field::private::RawArithmetic;

        let p = u128::from(MODULUS);
        let edges: [u64; 9] = [
            0,
            1,
            2,
            0xFFFF_FFFF,
            0x1_0000_0000,
            0x7FFF_FFFF_8000_0000,
            MODULUS - 2,
            MODULUS - 1,
            0x1234_5678_9abc_def0,
        ];
        for &a in &edges {
            let ea = Elem::<Goldilocks>::from_raw(a);
            assert_eq!(u128::from(ea.neg().to_raw()), (p - u128::from(a)) % p);
            assert_eq!(Goldilocks::neg_raw(a), ea.neg().to_raw());
            for &b in &edges {
                let eb = Elem::<Goldilocks>::from_raw(b);
                assert_eq!(
                    u128::from(ea.add(eb).to_raw()),
                    (u128::from(a) + u128::from(b)) % p
                );
                assert_eq!(Goldilocks::add_raw(a, b), ea.add(eb).to_raw());
                assert_eq!(
                    u128::from(ea.sub(eb).to_raw()),
                    (u128::from(a) + p - u128::from(b)) % p
                );
                assert_eq!(Goldilocks::sub_raw(a, b), ea.sub(eb).to_raw());
            }
        }
    }
}
