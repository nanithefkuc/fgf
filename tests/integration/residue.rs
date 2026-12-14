//! Residue values and operators against independent references.
//!
//! The production arithmetic bodies are plain widened modular arithmetic;
//! the references here deliberately are not. Multiplication is
//! double-and-add built only from conditional addition, inversion is
//! extended Euclid, and subtraction composes the two. Every prime with
//! order small enough to enumerate fully is checked exhaustively; the
//! full-width primes check carry, borrow, alias, and inverse-zero
//! boundaries.

use core::error::Error;

use fgf::binary::Gf1;
use fgf::extension::ExtensionField;
use fgf::prime::PrimeField;
use fgf::{Elem, Field, FieldBuffer, FieldElem, Integer, Nat, RangeError};

/// `2^64 − 59`, the largest `u64` prime.
const WIDE: u64 = 0xFFFF_FFFF_FFFF_FFC5;
/// `2^64 − 83`.
const WIDE2: u64 = 0xFFFF_FFFF_FFFF_FFAD;
/// `2^63 − 25`.
const WIDE3: u64 = 0x7FFF_FFFF_FFFF_FFE7;

fgf::field! {
    /// Residue field modulo 3.
    pub Res3 = prime(3);
    /// Residue field modulo 5.
    pub Res5 = prime(5);
    /// Residue field modulo 7.
    pub Res7 = prime(7);
    /// Residue field modulo 11.
    pub Res11 = prime(11);
    /// Residue field modulo 13.
    pub Res13 = prime(13);
    /// Residue field modulo 251.
    pub Res251 = prime(251);
    /// Residue field modulo 257.
    pub Res257 = prime(257);
    /// Residue field modulo 65521.
    pub Res65521 = prime(65_521);
    /// Residue field modulo 65537.
    pub Res65537 = prime(65_537);
    /// Residue field modulo 4294967291.
    pub Res4294967291 = prime(4_294_967_291);
    /// Residue field modulo 4294967311.
    pub Res4294967311 = prime(4_294_967_311);
    /// Residue field modulo `2^63 - 25`.
    pub ResWide3 = prime(0x7FFF_FFFF_FFFF_FFE7);
    /// Residue field modulo `2^64 - 83`.
    pub ResWide2 = prime(0xFFFF_FFFF_FFFF_FFAD);
    /// Residue field modulo `2^64 - 59`.
    pub ResWide = prime(0xFFFF_FFFF_FFFF_FFC5);
    /// GF(49) as `t^2 - 3` over `Res7`.
    pub SevenSquare = extension(Res7, [4, 0]);
}

/// `a + b mod p`, one conditional subtraction over the widened sum.
#[allow(clippy::cast_possible_truncation)]
fn add_ref(a: u64, b: u64, p: u64) -> u64 {
    let sum = u128::from(a) + u128::from(b);
    let modulus = u128::from(p);
    if sum >= modulus {
        (sum - modulus) as u64
    } else {
        sum as u64
    }
}

/// `a * b mod p` by double-and-add, conditional addition only.
fn mul_ref(mut a: u64, mut b: u64, p: u64) -> u64 {
    a %= p;
    let mut result = 0;
    while b != 0 {
        if b & 1 == 1 {
            result = add_ref(result, a, p);
        }
        a = add_ref(a, a, p);
        b >>= 1;
    }
    result
}

/// `a^e mod p` from the multiplication reference.
fn pow_ref(mut a: u64, mut e: u64, p: u64) -> u64 {
    a %= p;
    let mut result = 1 % p;
    while e != 0 {
        if e & 1 == 1 {
            result = mul_ref(result, a, p);
        }
        a = mul_ref(a, a, p);
        e >>= 1;
    }
    result
}

/// `a - b mod p`, as addition of the reference negation.
fn sub_ref(a: u64, b: u64, p: u64) -> u64 {
    add_ref(a, p - b % p, p)
}

/// `-a mod p`.
fn neg_ref(a: u64, p: u64) -> u64 {
    sub_ref(0, a, p)
}

/// Modular inverse by extended Euclid over `i128`; `None` when `a` shares
/// a factor with `p`.
#[allow(clippy::cast_possible_truncation)]
fn inv_ref(a: u64, p: u64) -> Option<u64> {
    let (mut t, mut next_t) = (0i128, 1i128);
    let (mut r, mut next_r) = (i128::from(p), i128::from(a % p));
    while next_r != 0 {
        let quotient = r / next_r;
        (t, next_t) = (next_t, t - quotient * next_t);
        (r, next_r) = (next_r, r - quotient * next_r);
    }
    if r != 1 {
        return None;
    }
    Some(t.rem_euclid(i128::from(p)) as u64)
}

fn from_raw_u64<F: PrimeField>(value: u64) -> Elem<F>
where
    F::Raw: TryFrom<u64>,
{
    Elem::<F>::from_raw(F::Raw::try_from(value).ok().expect("raw fits"))
}

fn to_u64<F: PrimeField>(elem: Elem<F>) -> u64
where
    u64: From<F::Raw>,
{
    u64::from(elem.to_raw())
}

#[test]
fn exhaustive_small_primes_match_references() {
    fn check<F: FieldBuffer + PrimeField>(p: u64)
    where
        F::Raw: TryFrom<u64>,
        u64: From<F::Raw>,
    {
        for a in 0..p {
            let value = from_raw_u64::<F>(a);
            assert_eq!(to_u64(value), a, "a={a}");
            assert_eq!(value.to_residue().map(|r| r.as_nat().limb(0)), Some(a));
            assert_eq!(value.is_zero(), a == 0);
            assert_eq!(value.is_one(), a == 1 % p);

            let width = F::BYTES;
            let mut lane = [0u8; 8];
            F::encode(&mut lane[..width], value);
            assert_eq!(
                to_u64(F::decode(&a.to_le_bytes()[..width])),
                a,
                "decode a={a}"
            );
            assert_eq!(&lane[..width], &a.to_le_bytes()[..width], "encode a={a}");

            assert_eq!(to_u64(-value), neg_ref(a, p));
            assert_eq!(to_u64(value.inv()), inv_ref(a, p).unwrap_or(0));
            assert_eq!(to_u64(value / Elem::<F>::ZERO), 0);
            assert_eq!(to_u64(value.pow(0u64)), 1 % p, "0^0 == 1 and a^0 == 1");
            assert_eq!(to_u64(value.pow(p - 1)), if a == 0 { 0 } else { 1 });

            if let Some(inverse) = inv_ref(a, p) {
                assert_eq!(to_u64(value.inv()), inverse, "a={a}");
                assert_eq!(to_u64(value * value.inv()), 1);
                assert_eq!(to_u64(value / value), 1);
            }
            for e in 0..=p + 2 {
                assert_eq!(to_u64(value.pow(e)), pow_ref(a, e, p), "a={a} e={e}");
            }
            for b in 0..p {
                let right = from_raw_u64::<F>(b);
                assert_eq!(to_u64(value + right), add_ref(a, b, p), "{a}+{b}");
                assert_eq!(to_u64(value - right), sub_ref(a, b, p), "{a}-{b}");
                assert_eq!(to_u64(value * right), mul_ref(a, b, p), "{a}*{b}");
                let want = match inv_ref(b, p) {
                    Some(inverse) => mul_ref(a, inverse, p),
                    None => 0,
                };
                assert_eq!(to_u64(value / right), want, "{a}/{b}");
            }
        }
    }

    // GF(2) = `Gf1` (scalar Field without FieldBuffer).
    for a in 0..2u8 {
        let va = Elem::<Gf1>::from_raw(a);
        assert_eq!(va.inv().to_raw(), a);
        assert_eq!((va / Elem::<Gf1>::ZERO).to_raw(), 0);
        assert_eq!(va.pow(0u64).to_raw(), 1);
        for b in 0..2u8 {
            let vb = Elem::<Gf1>::from_raw(b);
            assert_eq!((va + vb).to_raw(), a ^ b);
            assert_eq!((va - vb).to_raw(), a ^ b);
            assert_eq!((va * vb).to_raw(), a & b);
            assert_eq!((va / vb).to_raw(), if b == 0 { 0 } else { a });
        }
    }

    check::<Res3>(3);
    check::<Res5>(5);
    check::<Res7>(7);
    check::<Res11>(11);
    check::<Res13>(13);
}

#[test]
fn wide_and_boundary_primes_match_references() {
    fn check<F: PrimeField>(p: u64)
    where
        F::Raw: TryFrom<u64>,
        u64: From<F::Raw>,
    {
        let samples = [
            0,
            1,
            2,
            3,
            p / 2,
            p / 2 + 1,
            p - 2,
            p - 1,
            0x0000_0001_0000_0000 % p,
            0x7FFF_FFFF_FFFF_FFFF % p,
        ];
        for a in samples {
            let value = from_raw_u64::<F>(a);
            assert_eq!(to_u64(-value), neg_ref(a, p));
            assert_eq!(to_u64(value.inv()), inv_ref(a, p).unwrap_or(0));
            if a != 0 {
                assert_eq!(to_u64(value * value.inv()), 1);
            }
            assert_eq!(to_u64(value.pow(p - 1)), if a == 0 { 0 } else { 1 });
            for b in samples {
                let right = from_raw_u64::<F>(b);
                assert_eq!(to_u64(value + right), add_ref(a, b, p));
                assert_eq!(to_u64(value - right), sub_ref(a, b, p));
                assert_eq!(to_u64(value * right), mul_ref(a, b, p));
                let want = match inv_ref(b, p) {
                    Some(inv_b) => mul_ref(a, inv_b, p),
                    None => 0,
                };
                assert_eq!(to_u64(value / right), want);
            }
        }
    }

    fn edge_cases<F: PrimeField>(p: u64)
    where
        F::Raw: TryFrom<u64>,
        u64: From<F::Raw>,
    {
        let el = |x| from_raw_u64::<F>(x);
        assert_eq!(to_u64(el(p - 1) + el(p - 1)), p - 2);
        assert_eq!(to_u64(el(p - 1) + el(1)), 0);
        assert_eq!(to_u64(el(p - 1) * el(p - 1)), 1);
        assert_eq!(to_u64(el(0) - el(1)), p - 1);
        assert_eq!(to_u64(el(1) - el(2)), p - 1);
        assert_eq!(to_u64(-el(1)), p - 1);
        assert_eq!(to_u64(el(0).pow(0u64)), 1);
        assert_eq!(to_u64(el(p - 1).square()), 1);
        assert_eq!(to_u64(el(p - 1) / Elem::<F>::ZERO), 0);
        assert_eq!(to_u64(Elem::<F>::ZERO.inv()), 0);
    }

    fn aliases<F: FieldBuffer + PrimeField>(p: u64, raw_limit: u64)
    where
        F::Raw: TryFrom<u64>,
        u64: From<F::Raw>,
    {
        for alias in [p, p + 1, p.saturating_mul(2), raw_limit - 1, raw_limit] {
            if alias > raw_limit {
                continue;
            }
            let value = from_raw_u64::<F>(alias);
            assert_eq!(
                value.to_residue().map(|r| r.as_nat().limb(0)),
                Some(alias % p)
            );
            assert_eq!(value, from_raw_u64::<F>(alias % p));
            assert_eq!(
                to_u64(F::decode(&alias.to_le_bytes()[..F::BYTES])),
                alias % p
            );
            assert_eq!(to_u64(value + value), add_ref(alias % p, alias % p, p));
        }
    }

    check::<Res251>(251);
    check::<Res257>(257);
    check::<Res65521>(65_521);
    check::<Res65537>(65_537);
    check::<Res4294967291>(4_294_967_291);
    check::<Res4294967311>(4_294_967_311);
    check::<ResWide3>(WIDE3);
    check::<ResWide2>(WIDE2);
    check::<ResWide>(WIDE);

    edge_cases::<Res3>(3);
    edge_cases::<Res7>(7);
    edge_cases::<Res251>(251);
    edge_cases::<Res65537>(65_537);
    edge_cases::<Res4294967291>(4_294_967_291);
    edge_cases::<ResWide>(WIDE);

    aliases::<Res7>(7, u64::from(u8::MAX));
    aliases::<Res251>(251, u64::from(u8::MAX));
    aliases::<Res4294967291>(4_294_967_291, u64::from(u32::MAX));
    aliases::<ResWide>(WIDE, u64::MAX);
}

#[test]
fn residue_conversions_reject_out_of_range() {
    assert_eq!(
        Elem::<Res7>::from_residue(0u64).map(Elem::<Res7>::to_raw),
        Ok(0)
    );
    assert_eq!(
        Elem::<Res7>::from_residue(6u64).map(Elem::<Res7>::to_raw),
        Ok(6)
    );
    assert!(matches!(
        Elem::<Res7>::from_residue(7u64),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Res7>::from_residue(8u64),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Res7>::from_residue(u64::MAX),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<ResWide>::from_residue(WIDE),
        Err(RangeError { .. })
    ));
    assert_eq!(
        Elem::<ResWide>::from_residue(WIDE - 1).map(Elem::<ResWide>::to_raw),
        Ok(WIDE - 1)
    );
    assert_eq!(Elem::<Res7>::from_raw(5).to_residue(), Some(5));
    assert_eq!(
        Elem::<ResWide>::from_raw(u64::MAX).to_residue(),
        Some(u64::MAX % WIDE)
    );

    const ACCEPTED: bool = Elem::<Res7>::const_from_residue(Nat::from_u64(3)).is_ok();
    const REJECTED: bool = Elem::<Res7>::const_from_residue(Nat::from_u64(7)).is_err();
    const {
        assert!(ACCEPTED);
        assert!(REJECTED);
    }

    fn display_and_source<E: Error>(error: &E) -> bool {
        let _ = error.source();
        !error.to_string().is_empty()
    }
    let rejected = Elem::<Res7>::from_residue(7u64).expect_err("seven is out of range");
    assert!(display_and_source(&rejected));
}

#[test]
fn const_context_construction_and_arithmetic() {
    const HALF: Elem<Res7> = Elem::<Res7>::from_raw(2).inv();
    const _: () = assert!(HALF.to_raw() == 4);
    const SUM: Elem<Res7> = Elem::<Res7>::from_raw(6).add(Elem::<Res7>::from_raw(6));
    const _: () = assert!(SUM.to_raw() == 5);
    const NEGATED: Elem<Res7> = Elem::<Res7>::ONE.neg();
    const _: () = assert!(NEGATED.to_raw() == 6);
    const WIDE_PRODUCT: Elem<ResWide> =
        Elem::<ResWide>::from_raw(u64::MAX).mul(Elem::<ResWide>::from_raw(u64::MAX));
    const _: () = assert!(WIDE_PRODUCT.to_raw() == mul_const::<WIDE>(u64::MAX, u64::MAX));
    const TWO_INVERSE_WIDE: Elem<ResWide> = Elem::<ResWide>::from_raw(2).inv();
    const _: () = assert!(TWO_INVERSE_WIDE.to_raw() == (WIDE + 1) >> 1);
    const ZERO_RESIDUE: Option<u8> = Elem::<Res7>::ZERO.to_residue();
    const _: () = assert!(matches!(ZERO_RESIDUE, Some(0)));
}

#[allow(clippy::cast_possible_truncation)]
const fn mul_const<const P: u64>(a: u64, b: u64) -> u64 {
    let modulus = P as u128;
    let mut base = a as u128 % modulus;
    let mut exponent = b as u128;
    let mut result: u128 = 0;
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = (result + base) % modulus;
        }
        base = base * 2 % modulus;
        exponent >>= 1;
    }
    result as u64
}

#[test]
fn row_metadata_marker_traits_and_generic_surface() {
    assert_eq!(<Res7 as Field>::NAME, "GF(7)");
    assert_eq!(<Res7 as Field>::DEGREE, 1);
    assert_eq!(<Res7 as Field>::ORDER, Nat::from_u64(7));
    assert_eq!(<ResWide as Field>::ORDER, Nat::from_u64(WIDE));
    assert_eq!(<Res7 as Field>::CHARACTERISTIC, Nat::from_u64(7));
    assert_eq!(<ResWide as Field>::CHARACTERISTIC, Nat::from_u64(WIDE));
    assert_eq!(Elem::<Res7>::ZERO.to_raw(), 0);
    assert_eq!(Elem::<Res7>::ONE.to_raw(), 1);

    fn require_marker_traits<T>()
    where
        T: Clone + Copy + Default + PartialEq + Eq + core::hash::Hash + PartialOrd + Ord,
    {
    }
    require_marker_traits::<Res7>();
    require_marker_traits::<ResWide>();

    assert_eq!(size_of::<Res7>(), 0);
    assert_eq!(size_of::<Elem<Res7>>(), size_of::<u8>());
    assert_eq!(size_of::<Elem<ResWide>>(), size_of::<u64>());
    assert_eq!(Res7::default(), Res7::default());
    assert_eq!(format!("{}", Elem::<Res7>::from_raw(3)), "3");
    assert!(!format!("{:?}", Elem::<Res7>::from_raw(3)).is_empty());
    assert_eq!(Elem::<Res7>::from_raw(3), Elem::<Res7>::from_raw(3));
    assert_ne!(Elem::<Res7>::from_raw(3), Elem::<Res7>::from_raw(4));

    fn exercise<F: Field>(x: F::Raw, y: F::Raw) -> (F::Raw, F::Raw) {
        let (left, right) = (Elem::<F>::from_raw(x), Elem::<F>::from_raw(y));
        ((left + right).to_raw(), (left * right.inv()).to_raw())
    }
    assert_eq!(
        exercise::<Res7>(6, 6),
        (
            u8::try_from(add_ref(6, 6, 7)).unwrap(),
            u8::try_from(mul_ref(6, inv_ref(6, 7).unwrap(), 7)).unwrap()
        )
    );
    assert_eq!(
        exercise::<ResWide>(WIDE - 1, 3),
        (
            add_ref(WIDE - 1, 3, WIDE),
            mul_ref(WIDE - 1, inv_ref(3, WIDE).unwrap(), WIDE)
        )
    );
}

#[test]
fn prime_lane_widths_and_frozen_encodings() {
    macro_rules! widths {
        ($($field:ty => ($bytes:literal, $bits:literal)),* $(,)?) => {$(
            assert_eq!((<$field as FieldBuffer>::BYTES, <$field as FieldBuffer>::STORAGE_BITS), ($bytes, $bits));
        )*};
    }
    widths!(
        Res3 => (1, 8),
        Res251 => (1, 8),
        Res257 => (2, 16),
        Res65521 => (2, 16),
        Res65537 => (4, 32),
        Res4294967291 => (4, 32),
        Res4294967311 => (8, 64),
        ResWide => (8, 64),
    );

    fn lane<F: FieldBuffer>(value: Elem<F>) -> Vec<u8> {
        let mut bytes = vec![0u8; F::BYTES];
        F::encode(&mut bytes, value);
        bytes
    }
    macro_rules! lanes {
        ($field:ty, $($v:expr => $b:expr),* $(,)?) => {$(
            assert_eq!(lane::<$field>(Elem::<$field>::from_raw($v)), $b);
        )*};
    }
    lanes!(Res3, 0 => [0], 1 => [1], 2 => [2]);
    lanes!(Res251, 0 => [0], 1 => [1], 250 => [0xFA]);
    lanes!(Res257, 0 => [0, 0], 1 => [1, 0], 256 => [0, 1]);
    lanes!(Res65521, 0 => [0, 0], 1 => [1, 0], 65_520 => [0xF0, 0xFF]);
    lanes!(Res65537, 0 => [0, 0, 0, 0], 1 => [1, 0, 0, 0], 65_536 => [0, 0, 1, 0]);
    lanes!(Res4294967291, 0 => [0, 0, 0, 0], 1 => [1, 0, 0, 0], 4_294_967_290 => [0xFA, 0xFF, 0xFF, 0xFF]);
    lanes!(Res4294967311, 0 => [0u8; 8], 1 => [1, 0, 0, 0, 0, 0, 0, 0], 4_294_967_310 => [0x0E, 0, 0, 0, 1, 0, 0, 0]);
    lanes!(ResWide, 0 => [0u8; 8], 1 => [1, 0, 0, 0, 0, 0, 0, 0], WIDE - 1 => [0xC4, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);

    fn ones<F: FieldBuffer + PrimeField>() -> u64
    where
        u64: From<F::Raw>,
    {
        let bytes = [0xFFu8; 8];
        u64::from(F::decode(&bytes[..F::BYTES]).to_raw())
    }
    macro_rules! ones_reduced {
        ($($field:ty => $p:expr),* $(,)?) => {$(
            assert_eq!(u128::from(ones::<$field>()), ((1u128 << (8 * <$field as FieldBuffer>::BYTES)) - 1) % u128::from($p));
        )*};
    }
    ones_reduced!(
        Res3 => 3u64,
        Res251 => 251u64,
        Res257 => 257u64,
        Res65521 => 65_521u64,
        Res65537 => 65_537u64,
        Res4294967291 => 4_294_967_291u64,
        Res4294967311 => 4_294_967_311u64,
        ResWide => WIDE,
    );

    fn round_trips<F: FieldBuffer + PrimeField>(p: u64)
    where
        F::Raw: TryFrom<u64>,
        u64: From<F::Raw>,
    {
        let width = F::BYTES;
        for a in 0..p {
            let mut lane = [0u8; 8];
            let v = from_raw_u64::<F>(a);
            F::encode(&mut lane[..width], v);
            assert_eq!(&lane[..width], &a.to_le_bytes()[..width], "a={a}");
            assert_eq!(F::decode(&lane[..width]), v, "a={a}");
        }
    }
    round_trips::<Res3>(3);
    round_trips::<Res251>(251);
    round_trips::<Res257>(257);

    fn buffer_round_trip<F: FieldBuffer>(value: Elem<F>) -> Elem<F> {
        let mut bytes = vec![0u8; F::BYTES];
        F::encode(&mut bytes, value);
        F::decode(&bytes)
    }
    assert_eq!(
        buffer_round_trip(Elem::<Res7>::from_raw(6)),
        Elem::<Res7>::from_raw(6)
    );
    assert_eq!(
        buffer_round_trip(Elem::<ResWide>::from_raw(u64::MAX)),
        Elem::<ResWide>::from_raw(u64::MAX % WIDE)
    );
    assert!(buffer_round_trip(Elem::<Res7>::ZERO).is_zero());
    assert!(buffer_round_trip(Elem::<ResWide>::ZERO).is_zero());
}

#[test]
#[should_panic(expected = "FieldBuffer::decode: expected 2 bytes")]
fn decode_rejects_a_wrong_length_slice() {
    let _ = <Res257 as FieldBuffer>::decode(&[0u8; 1]);
}

#[test]
#[should_panic(expected = "FieldBuffer::encode: expected 2 bytes")]
fn encode_rejects_a_wrong_length_slice() {
    let mut lane = [0u8; 1];
    <Res257 as FieldBuffer>::encode(&mut lane, Elem::<Res257>::ONE);
}

#[test]
fn extension_components_over_a_one_byte_base_pack_tightly() {
    assert_eq!(<SevenSquare as FieldBuffer>::BYTES, 2);
    let a = Elem::<Res7>::from_raw(3);
    let b = Elem::<Res7>::from_raw(5);
    let element = <SevenSquare as ExtensionField<2>>::from_components([a, b]);
    let mut lane = [0u8; 2];
    <SevenSquare as FieldBuffer>::encode(&mut lane, element);
    assert_eq!(lane, [3, 5]);
    assert_eq!(<SevenSquare as FieldBuffer>::decode(&lane), element);
}
