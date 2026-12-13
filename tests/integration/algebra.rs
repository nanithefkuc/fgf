//! Scalar field axioms and cross-backend algebra checks.
//!
//! The independent oracle for GF(2^8) is shift-and-XOR; every tower oracle
//! uses schoolbook expansion over its already-tested base field, so Karatsuba
//! reduction bugs stay visible rather than self-consistent.

use fgf::binary::{AES, Cantor, Normal, Polynomial, RS};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31, PrimeIdentity};
use fgf::{Elem, Field, FieldBuffer, FieldElem as _, FiniteField, HasGenerator};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::iter::{Product, Sum};

type Gf1 = FiniteField<2, 1, Polynomial<3>>;
type Gf8<const P: u128> = FiniteField<2, 8, Polynomial<P>>;
type GfN<const N: u32, const P: u128> = FiniteField<2, N, Polynomial<P>>;
type Gf16 = FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;
type Gf32 = FiniteField<2, 32, fgf::extension::Extension<fgf::binary::Rijndael32, 2>>;
type Gf64 = FiniteField<2, 64, fgf::extension::Extension<fgf::binary::Rijndael64, 2>>;
type FanPaar8Field = FiniteField<2, 8, fgf::extension::Extension<fgf::binary::FanPaar8, 2>>;
type FanPaar16Field = FiniteField<2, 16, fgf::extension::Extension<fgf::binary::FanPaar16, 2>>;
type FanPaar32Field = FiniteField<2, 32, fgf::extension::Extension<fgf::binary::FanPaar32, 2>>;
type FanPaar64Field = FiniteField<2, 64, fgf::extension::Extension<fgf::binary::FanPaar64, 2>>;
type Aes8 = Gf8<AES>;
type Rs8 = Gf8<RS>;
type Dm8 = Gf8<0x12D>;
type Ccsds8 = Gf8<0x187>;
type Poly2 = GfN<2, 0x7>;
type Poly4 = GfN<4, 0x13>;
type Normal2 = FiniteField<2, 2, Normal<0x7, 2>>;
type Normal4 = FiniteField<2, 4, Normal<0x13, 8>>;
type Normal8a = FiniteField<2, 8, Normal<0x11B, 0x20>>;
type Normal8b = FiniteField<2, 8, Normal<0x11D, 0x20>>;
type Cantor2 = FiniteField<2, 2, Cantor<0x7, 2>>;
type Cantor4 = FiniteField<2, 4, Cantor<0x13, 8>>;
type Cantor8a = FiniteField<2, 8, Cantor<0x11B, 0x20>>;
type Cantor8b = FiniteField<2, 8, Cantor<0x11D, 0x20>>;
type Seven = FiniteField<7, 1>;

const M31_CHARACTERISTIC: u64 =
    <<Mersenne31 as Field>::Characteristic as PrimeIdentity>::CHARACTERISTIC;
const GLD_CHARACTERISTIC: u64 =
    <<Goldilocks as Field>::Characteristic as PrimeIdentity>::CHARACTERISTIC;

const GF16_B: [u16; 6] = [0, 1, 0x0100, 0x00ff, 0xff00, 0xffff];
const GF32_B: [u32; 4] = [0, u32::MAX, 0x0000_ffff, 0xffff_0000];
const GF64_B: [u64; 4] = [0, u64::MAX, 0x0000_0000_ffff_ffff, 0xffff_ffff_0000_0000];
const M31_B: [u32; 14] = [
    0,
    1,
    2,
    3,
    0x7FFF_FFFD,
    0x7FFF_FFFE,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0xC000_0000,
    0xBFFF_FFFE,
    0x5555_5555,
    0xAAAA_AAAA,
    7,
];
const GLD_B: [u64; 12] = [
    0,
    1,
    2,
    3,
    0xFFFF_FFFE_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_0000_0001,
    0xFFFF_FFFF_0000_0002,
    0xFFFF_FFFF_FFFF_FFFF,
    0x5555_5555_5555_5555,
    0xAAAA_AAAA_AAAA_AAAA,
    7,
];

/// Boundary values followed by a deterministic LCG spray of raw lanes.
macro_rules! spray {
    ($field:ty, $raw:ty, $seed:expr, $mul:expr, $add:expr, $count:literal, $bounds:expr) => {{
        let mut values: Vec<Elem<$field>> =
            $bounds.into_iter().map(Elem::<$field>::from_raw).collect();
        let mut state: $raw = $seed;
        for _ in 0..$count {
            state = state.wrapping_mul($mul).wrapping_add($add);
            values.push(Elem::<$field>::from_raw(state));
        }
        values
    }};
}

/// Known-answer products: `from_raw(a) * from_raw(b) == from_raw(p)`.
macro_rules! kat {
    ($elem:ty, $(($a:expr, $b:expr, $p:expr)),+ $(,)?) => {$(
        assert_eq!(<$elem>::from_raw($a).mul(<$elem>::from_raw($b)), <$elem>::from_raw($p));
    )+};
}

/// Known-answer inverses: `from_raw(a).inv() == from_raw(inv)`.
macro_rules! kat_inv {
    ($elem:ty, $(($a:expr, $inv:expr)),+ $(,)?) => {$(
        assert_eq!(<$elem>::from_raw($a).inv(), <$elem>::from_raw($inv));
    )+};
}

/// Round-trip every sample through the fixed-width little-endian codec.
macro_rules! le_round_trip {
    ($field:ty, $samples:expr) => {
        for a in $samples {
            let mut buffer = [0u8; <$field as FieldBuffer>::BYTES];
            <$field>::encode(&mut buffer, a);
            assert_eq!(<$field>::decode(&buffer), a);
            assert_eq!(buffer, a.to_raw().to_le_bytes(), "representation is not LE");
        }
    };
}

/// Every field publishes `STORAGE_BITS == 8 * BYTES`.
macro_rules! storage_geometry {
    ($($field:ty),+ $(,)?) => {$({
        assert_eq!(<$field as FieldBuffer>::STORAGE_BITS as usize, 8 * <$field as FieldBuffer>::BYTES);
    })+};
}

/// Every binary field's order is the degree-th power of two.
macro_rules! binary_order_is_a_power_of_two {
    ($($field:ty),+ $(,)?) => {$({
        assert_eq!(<$field>::ORDER, 1u128 << <$field>::DEGREE);
    })+};
}

fn sample_gf16() -> Vec<Elem<Gf16>> {
    let mut v = spray!(Gf16, u16, 0x9abc, 0x6d2b, 1, 512, GF16_B);
    v.push(Elem::<Gf16>::GENERATOR);
    v
}

fn sample_gf32() -> Vec<Elem<Gf32>> {
    let mut v = spray!(Gf32, u32, 0x243f_6a88, 1_664_525, 1_013_904_223, 48, GF32_B);
    v.push(Elem::<Gf32>::from_components([
        Elem::<Gf16>::from_raw(0x2000),
        Elem::<Gf16>::ZERO,
    ]));
    v.push(Elem::<Gf32>::GENERATOR);
    v
}

fn sample_gf64() -> Vec<Elem<Gf64>> {
    let mut v = spray!(
        Gf64,
        u64,
        0x243f_6a88_85a3_08d3,
        6_364_136_223_846_793_005,
        1_442_695_040_888_963_407,
        32,
        GF64_B
    );
    v.push(Elem::<Gf64>::GENERATOR);
    v
}

fn sample_m31() -> Vec<Elem<Mersenne31>> {
    let mut v = spray!(
        Mersenne31,
        u32,
        0x243f_6a88,
        1_664_525,
        1_013_904_223,
        64,
        M31_B
    );
    v.push(Elem::<Mersenne31>::GENERATOR);
    v
}

fn sample_gld() -> Vec<Elem<Goldilocks>> {
    let mut v = spray!(
        Goldilocks,
        u64,
        0x243f_6a88_85a3_08d3,
        6_364_136_223_846_793_005,
        1_442_695_040_888_963_407,
        48,
        GLD_B
    );
    v.push(Elem::<Goldilocks>::GENERATOR);
    v
}

/// Boundary pairs plus a deterministic spray of limb pairs.
fn sample_qm() -> Vec<Elem<QuadMersenne31>> {
    let mut v: Vec<Elem<QuadMersenne31>> = [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 3),
        (0x7FFF_FFFE, 0x7FFF_FFFD),
        (0x7FFF_FFFF, 0x8000_0000),
        (0xFFFF_FFFF, 0x5555_5555),
        (7, 12),
    ]
    .into_iter()
    .map(|(re, im)| Elem::<QuadMersenne31>::from_raw([re, im]))
    .collect();
    let mut state = 0x243f_6a88u32;
    for _ in 0..48 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        v.push(Elem::<QuadMersenne31>::from_raw([
            state,
            state.rotate_left(7),
        ]));
    }
    v
}

fn hashes_equal<T: Hash>(a: &T, b: &T) -> bool {
    let (mut ha, mut hb) = (DefaultHasher::new(), DefaultHasher::new());
    a.hash(&mut ha);
    b.hash(&mut hb);
    ha.finish() == hb.finish()
}

fn empty_sum_of<E: fgf::FieldElem + Sum>(_seed: E) -> E {
    std::iter::empty::<E>().sum()
}
fn empty_product_of<E: fgf::FieldElem + Product>(_seed: E) -> E {
    std::iter::empty::<E>().product()
}
fn sum_of<E: fgf::FieldElem + Sum>(it: impl Iterator<Item = E>) -> E {
    it.sum()
}
fn product_of<E: fgf::FieldElem + Product>(it: impl Iterator<Item = E>) -> E {
    it.product()
}
fn sum_of_ref<'a, E: fgf::FieldElem + Sum<&'a E>>(it: impl Iterator<Item = &'a E>) -> E {
    it.sum()
}
fn product_of_ref<'a, E: fgf::FieldElem + Product<&'a E>>(it: impl Iterator<Item = &'a E>) -> E {
    it.product()
}
fn empty_sum_of_ref<'a, E: fgf::FieldElem + Sum<&'a E>>(_seed: &'a E) -> E {
    std::iter::empty::<&'a E>().sum()
}
fn empty_product_of_ref<'a, E: fgf::FieldElem + Product<&'a E>>(_seed: &'a E) -> E {
    std::iter::empty::<&'a E>().product()
}

/// One aliased pair naming one field value: equal, same hash,
/// `Ordering::Equal`, and indistinguishable inside a `HashSet`.
fn assert_same_value<E: fgf::FieldElem + Ord>(noncanonical: E, canonical: E) {
    use std::cmp::Ordering;
    use std::collections::HashSet;

    assert_eq!(
        noncanonical, canonical,
        "equivalent representatives are one value"
    );
    assert!(
        hashes_equal(&noncanonical, &canonical),
        "equal field values must hash equally"
    );
    assert_eq!(
        noncanonical.cmp(&canonical),
        Ordering::Equal,
        "ordering must agree with equality"
    );
    assert!(!(noncanonical < canonical) && !(canonical < noncanonical));
    let set: HashSet<E> = HashSet::from([noncanonical, canonical]);
    assert_eq!(
        set.len(),
        1,
        "equivalent representatives collapse in a HashSet"
    );
}

/// Four sample values must sort into the given canonical-value order.
fn sorts_by_value<E: Ord + core::fmt::Debug>(mut got: [E; 4], want: [E; 4]) {
    got.sort();
    assert_eq!(got, want, "ordering must follow the field value");
}

/// Embed the integer `n` into the field by double-and-add over `ONE`; the only
/// portable integer embedding (a raw lane is not an integer in an extension).
fn embed<F: Field>(mut n: u64) -> Elem<F> {
    let mut term = Elem::<F>::ONE;
    let mut total = Elem::<F>::ZERO;
    while n != 0 {
        if n & 1 != 0 {
            total = total.add(term);
        }
        term = term.add(term);
        n >>= 1;
    }
    total
}

/// Every `FieldElem`/`Field` surface reachable from generic code: the trait's
/// arithmetic (including defaulted methods), the total zero conventions, the
/// ring laws, `Debug`/`Hash`/`Default`, and the byte codec.
fn exercise_surface<F: FieldBuffer>(samples: &[Elem<F>]) {
    let (zero, one) = (Elem::<F>::ZERO, Elem::<F>::ONE);
    let len = samples.len();
    assert!(len >= 2, "surface sweep needs samples");
    assert_eq!(
        Elem::<F>::default(),
        zero,
        "Default must be the additive identity"
    );
    assert!(!F::NAME.is_empty());
    assert_eq!(F::STORAGE_BITS as usize, 8 * F::BYTES);
    assert!(zero.is_zero());
    assert!(!one.is_zero());
    assert!(one.is_one());
    assert!(!zero.is_one());

    for (i, &a) in samples.iter().enumerate() {
        let mut buffer = [0u8; 16];
        F::encode(&mut buffer[..F::BYTES], a);
        assert_eq!(F::decode(&buffer[..F::BYTES]), a, "write/read round trip");

        assert_eq!(a.add(zero), a, "a + 0");
        assert_eq!(a.sub(a), zero, "a - a");
        assert_eq!(a.add(a.neg()), zero, "a + (-a)");
        assert_eq!(a.mul(one), a, "a * 1");
        assert_eq!(a.mul(zero), zero, "a * 0");
        assert_eq!(a.square(), a.mul(a), "square");
        assert_eq!(a.pow(3), a.mul(a).mul(a), "a^3");
        assert_eq!(a.inv().mul(a), if a.is_zero() { zero } else { one }, "inv");
        assert_eq!(a.div(zero), zero, "a / 0");

        let b = samples[(i * 7 + 3) % len];
        let c = samples[(i * 13 + 5) % len];
        assert_eq!(a.add(b).add(c), a.add(b.add(c)), "addition associates");
        assert_eq!(
            a.mul(b).mul(c),
            a.mul(b.mul(c)),
            "multiplication associates"
        );
        assert_eq!(
            a.mul(b.add(c)),
            a.mul(b).add(a.mul(c)),
            "multiplication distributes"
        );
        assert_eq!(a.sub(b), a.add(b.neg()), "sub is add of neg");
        assert!(hashes_equal(&a, &a.clone()), "equal elements hash equally");
    }
}

/// The generator surface: the published generator is a nonzero element. Its
/// full-order proof lives in the per-row generator tests.
fn exercise_generator<F: HasGenerator>() {
    assert!(!Elem::<F>::GENERATOR.is_zero());
}

/// The per-concrete-type surfaces generic code cannot reach: `core::ops`
/// overloads, the `Sum`/`Product` folds, and `Display`.
macro_rules! exercise_operators {
    ($samples:expr) => {{
        let samples: Vec<_> = $samples;
        let [a, b, ..] = samples[..] else {
            panic!("operator sweep needs samples");
        };
        let zero = a - a;
        let one = a.pow(0);
        assert_eq!(a + b, a.add(b), "Add");
        assert_eq!(a - b, a.sub(b), "Sub");
        assert_eq!(a * b, a.mul(b), "Mul");
        assert_eq!(a / b, a.div(b), "Div");
        let mut assigned = a;
        assigned += b;
        assert_eq!(assigned, a.add(b), "AddAssign");
        assigned -= b;
        assert_eq!(assigned, a, "SubAssign");
        assigned *= b;
        assert_eq!(assigned, a.mul(b), "MulAssign");
        assigned /= b;
        assert_eq!(assigned, if b.is_zero() { zero } else { a }, "DivAssign");
        assert_eq!(-a, a.neg(), "Neg");

        let folded_sum = samples.iter().fold(zero, |acc, &x| acc.add(x));
        let folded_product = samples.iter().fold(one, |acc, &x| acc.mul(x));
        assert_eq!(empty_sum_of(a), zero, "empty Sum must be ZERO");
        assert_eq!(empty_product_of(a), one, "empty Product must be ONE");
        assert_eq!(
            empty_sum_of_ref(&a),
            zero,
            "empty by-reference Sum must be ZERO"
        );
        assert_eq!(
            empty_product_of_ref(&a),
            one,
            "empty by-reference Product must be ONE"
        );
        assert_eq!(sum_of(samples.iter().copied()), folded_sum, "Sum (owned)");
        assert_eq!(sum_of_ref(samples.iter()), folded_sum, "Sum (by reference)");
        assert_eq!(
            product_of(samples.iter().copied()),
            folded_product,
            "Product (owned)"
        );
        assert_eq!(
            product_of_ref(samples.iter()),
            folded_product,
            "Product (by reference)"
        );
    }};
}

/// Instantiate the whole trait/operator/formatting surface for one field.
macro_rules! surface {
    ($field:ty, $samples:expr) => {{
        let samples: Vec<_> = $samples;
        exercise_surface::<$field>(&samples);
        exercise_generator::<$field>();
        exercise_operators!(samples);
    }};
}

/// Every element of `Gf8<POLY>`, in ascending raw order.
fn all_gf8_elems<const POLY: u128>() -> impl Iterator<Item = Elem<Gf8<POLY>>> {
    (0..=u8::MAX).map(Elem::<Gf8<POLY>>::from_raw)
}

/// Independent shift-and-XOR GF(2^8) multiply over a field's public reduction
/// polynomial: the oracle for the table backends.
fn xtime_mul(a: u8, b: u8, poly: u128) -> u8 {
    let mut a = a;
    let mut acc = 0u8;
    for i in 0..8 {
        if (b >> i) & 1 == 1 {
            acc ^= a;
        }
        let overflow = a & 0x80 != 0;
        a <<= 1;
        if overflow {
            a ^= (poly & 0xFF) as u8;
        }
    }
    acc
}

/// GF(2^8) inverse oracle: `a^254` by square-and-multiply, MSB first, with the
/// crate's `inv(0) == 0` convention.
fn xtime_inv(a: u8, poly: u128) -> u8 {
    if a == 0 {
        return 0;
    }
    let mut result = 1u8;
    for i in 0..8 {
        result = xtime_mul(result, result, poly);
        if (254u32 >> (7 - i)) & 1 == 1 {
            result = xtime_mul(result, a, poly);
        }
    }
    result
}

/// Exhaustive table products, Fermat inverses, and `pow` against the
/// shift-and-XOR oracles for one flat field.
fn oracle_laws<const POLY: u128>() {
    for a in all_gf8_elems::<POLY>() {
        for b in all_gf8_elems::<POLY>() {
            assert_eq!(
                a.mul(b),
                Elem::<Gf8<POLY>>::from_raw(xtime_mul(
                    a.to_raw(),
                    b.to_raw(),
                    Polynomial::<POLY>::POLY
                )),
                "table and xtime disagree on {a:?} * {b:?}"
            );
        }
    }
    assert_eq!(
        xtime_inv(Elem::<Gf8<POLY>>::ZERO.to_raw(), Polynomial::<POLY>::POLY),
        0,
        "inv_xtime(0) must be 0"
    );
    assert_eq!(
        Elem::<Gf8<POLY>>::ZERO.inv(),
        Elem::<Gf8<POLY>>::ZERO,
        "inv(0) must be 0"
    );
    for a in all_gf8_elems::<POLY>().skip(1) {
        assert_eq!(
            a.inv().to_raw(),
            xtime_inv(a.to_raw(), Polynomial::<POLY>::POLY),
            "inverse backends disagree on {a:?}"
        );
        assert_eq!(
            a.mul(a.inv()),
            Elem::<Gf8<POLY>>::ONE,
            "{a:?} * inv({a:?}) != 1"
        );
        assert_eq!(a.div(a), Elem::<Gf8<POLY>>::ONE, "{a:?} / {a:?} != 1");
    }
    for a in all_gf8_elems::<POLY>().step_by(11) {
        let mut expected = Elem::<Gf8<POLY>>::ONE;
        for exponent in 0..20u128 {
            assert_eq!(a.pow(exponent), expected, "{a:?}^{exponent}");
            expected = expected.mul(a);
        }
    }
}

fn generator_has_full_order<const POLY: u128>() {
    let mut seen = [false; 256];
    let mut value = Elem::<Gf8<POLY>>::ONE;
    for step in 0..255u32 {
        assert!(
            !seen[value.to_raw() as usize],
            "generator repeats at step {step}"
        );
        seen[value.to_raw() as usize] = true;
        value = value.mul(Elem::<Gf8<POLY>>::GENERATOR);
    }
    assert_eq!(value, Elem::<Gf8<POLY>>::ONE, "generator order is not 255");
    assert!(
        seen.iter().skip(1).all(|&hit| hit),
        "orbit misses an element"
    );
}

/// Run one scalar law on every flat field: the two named conventions and two
/// further irreducible polynomials spelled directly.
macro_rules! every_gf8_field {
    ($law:ident) => {
        $law::<AES>();
        $law::<RS>();
        $law::<0x12D>();
        $law::<0x187>();
    };
}

#[test]
fn gf8_laws_match_the_oracles() {
    every_gf8_field!(oracle_laws);
}

#[test]
fn gf8_generator_has_full_order() {
    every_gf8_field!(generator_has_full_order);
}

#[test]
fn gf8_known_answer_products() {
    assert_eq!(Elem::<Aes8>::GENERATOR, Elem::<Aes8>::from_raw(0x03));
    assert_eq!(Elem::<Rs8>::GENERATOR, Elem::<Rs8>::from_raw(0x02));
    kat!(Elem<Aes8>, (0x53, 0xca, 0x01), (0xff, 0xff, 0x13));
    kat!(
        Elem<Rs8>,
        (0x53, 0xca, 0x8f),
        (0x57, 0x83, 0x31),
        (0xff, 0xff, 0xe2)
    );
    assert_eq!(Polynomial::<AES>::POLY, 0x11B);
    assert_eq!(Polynomial::<RS>::POLY, 0x11D);
    assert_eq!(Polynomial::<0x12D>::POLY, 0x12D);
    assert_eq!(Polynomial::<0x187>::POLY, 0x187);
}

#[test]
fn gf8_fields_are_pairwise_distinct() {
    // Same raw bytes, genuinely different products: the guard against filling
    // one polynomial's tables from another's arithmetic.
    fn disagreement_count<const P: u128, const Q: u128>() -> usize {
        (0u16..=255)
            .flat_map(|a| (0u16..=255).map(move |b| (a as u8, b as u8)))
            .filter(|&(a, b)| {
                Elem::<Gf8<P>>::from_raw(a)
                    .mul(Elem::<Gf8<P>>::from_raw(b))
                    .to_raw()
                    != Elem::<Gf8<Q>>::from_raw(a)
                        .mul(Elem::<Gf8<Q>>::from_raw(b))
                        .to_raw()
            })
            .count()
    }
    assert_eq!(
        disagreement_count::<AES, RS>(),
        63_232,
        "0x11B and 0x11D must differ on most products"
    );
    assert_ne!(disagreement_count::<AES, 0x12D>(), 0);
    assert_ne!(disagreement_count::<AES, 0x187>(), 0);
    assert_ne!(disagreement_count::<RS, 0x12D>(), 0);
    assert_ne!(disagreement_count::<RS, 0x187>(), 0);
    assert_ne!(disagreement_count::<0x12D, 0x187>(), 0);
}

/// Independent shift-and-reduce multiply under a degree-`n` polynomial: the
/// oracle for every degree-2/4 field and basis map.
fn small_mul(poly: u128, n: u32, a: u8, b: u8) -> u8 {
    let mut acc: u128 = 0;
    for k in 0..n {
        if (b >> k) & 1 == 1 {
            acc ^= u128::from(a) << k;
        }
    }
    let mut k = 2 * n;
    while k > n {
        k -= 1;
        if (acc >> k) & 1 == 1 {
            acc ^= poly << (k - n);
        }
    }
    u8::try_from(acc).expect("reduction leaves n bits")
}

/// Exhaustive products, inversion, and generator order of one small polynomial
/// field, against the shift-and-reduce oracle.
macro_rules! small_poly_field {
    ($poly:expr, $n:literal, $mask:literal, [$($factor:literal),+]) => {{
        for a in 0..=$mask {
            for b in 0..=$mask {
                assert_eq!(
                    Elem::<GfN<$n, $poly>>::from_raw(a).mul(Elem::<GfN<$n, $poly>>::from_raw(b)).to_raw(),
                    small_mul($poly, $n, a, b),
                    "{a:#x} * {b:#x} under {:#x}",
                    $poly
                );
            }
        }
        for a in 0..=$mask {
            let elem = Elem::<GfN<$n, $poly>>::from_raw(a);
            if a != 0 {
                assert_eq!(elem.mul(elem.inv()), Elem::<GfN<$n, $poly>>::ONE, "inverse of {a:#x}");
            } else {
                assert_eq!(elem.inv(), elem, "inv(0) == 0");
            }
        }
        let order = (1u128 << $n) - 1;
        let generator = Elem::<GfN<$n, $poly>>::GENERATOR;
        assert_eq!(generator.pow(order), Elem::<GfN<$n, $poly>>::ONE);
        for factor in [$($factor),+] {
            assert_ne!(generator.pow(order / factor), Elem::<GfN<$n, $poly>>::ONE, "cofactor {factor}");
        }
    }};
}

#[test]
fn small_polynomial_products_match_shift_and_xor() {
    small_poly_field!(0x7, 2, 0x3, [3]);
    small_poly_field!(0x13, 4, 0xF, [3, 5]);
    small_poly_field!(0x19, 4, 0xF, [3, 5]);
    small_poly_field!(0x1F, 4, 0xF, [3, 5]);
}

/// The normal-basis coordinate columns of `e` over `poly`, computed by
/// repeated squaring through the oracle: column `i` is `e^(2^i)`.
fn normal_columns(poly: u128, n: u32, e: u8) -> [u8; 8] {
    let mut columns = [0u8; 8];
    let mut power = e;
    for column in columns.iter_mut().take(n as usize) {
        *column = power;
        power = small_mul(poly, n, power, power);
    }
    columns
}

/// The Cantor coordinate columns of `seed` over `poly`, computed through the
/// oracle: `chain[n - 1]` is the seed and each lower entry squares and adds its
/// successor.
fn cantor_columns(poly: u128, n: u32, seed: u8) -> [u8; 8] {
    let mut chain = [0u8; 8];
    chain[n as usize - 1] = seed;
    for i in (0..n as usize - 1).rev() {
        let top = chain[i + 1];
        chain[i] = small_mul(poly, n, top, top) ^ top;
    }
    chain
}

/// Apply coordinate columns: bit `i` of `word` selects `columns[i]`.
fn apply_columns(columns: [u8; 8], word: u64) -> u64 {
    let mut image = 0u64;
    for (i, &column) in columns.iter().enumerate() {
        if (word >> i) & 1 == 1 {
            image ^= u64::from(column);
        }
    }
    image
}

/// Product agreement after mapping back, actual one and zero, and generator
/// order of one ordered-basis presentation, against oracle-built columns.
macro_rules! basis_field {
    ($field:ty, $poly:expr, $n:literal, $columns:expr, $one:literal) => {{
        let columns = $columns;
        let map = |word: u8| apply_columns(columns, u64::from(word)) as u8;
        let count = 1u32 << $n;
        for x in 0..count {
            for y in 0..count {
                let product = Elem::<$field>::from_raw(x as u8)
                    .mul(Elem::<$field>::from_raw(y as u8))
                    .to_raw();
                assert_eq!(
                    map(product),
                    small_mul($poly, $n, map(x as u8), map(y as u8)),
                    "{x:#x} * {y:#x}"
                );
            }
        }
        assert_eq!(Elem::<$field>::ZERO.to_raw(), 0, "zero is zero");
        assert_eq!(
            Elem::<$field>::ONE.to_raw(),
            $one,
            "actual one of the basis"
        );
        assert_eq!(
            Elem::<$field>::ONE.mul(Elem::<$field>::ONE),
            Elem::<$field>::ONE
        );
        let order = (1u128 << $n) - 1;
        let generator = Elem::<$field>::GENERATOR;
        assert_eq!(generator.pow(order), Elem::<$field>::ONE);
        for factor in [3u128, 5, 17] {
            if order % factor != 0 {
                continue;
            }
            assert_ne!(
                generator.pow(order / factor),
                Elem::<$field>::ONE,
                "cofactor {factor}"
            );
        }
    }};
}

#[test]
fn normal_forward_coordinates_match_independent_powers() {
    basis_field!(Normal2, 0x7, 2, normal_columns(0x7, 2, 2), 0x3);
    basis_field!(Normal4, 0x13, 4, normal_columns(0x13, 4, 8), 0xF);
    basis_field!(Normal8a, 0x11B, 8, normal_columns(0x11B, 8, 0x20), 0xFF);
    basis_field!(Normal8b, 0x11D, 8, normal_columns(0x11D, 8, 0x20), 0xFF);
}

#[test]
fn cantor_forward_coordinates_match_the_independent_chain() {
    basis_field!(Cantor2, 0x7, 2, cantor_columns(0x7, 2, 2), 0x1);
    basis_field!(Cantor4, 0x13, 4, cantor_columns(0x13, 4, 8), 0x1);
    basis_field!(Cantor8a, 0x11B, 8, cantor_columns(0x11B, 8, 0x20), 0x1);
    basis_field!(Cantor8b, 0x11D, 8, cantor_columns(0x11D, 8, 0x20), 0x1);
}

#[test]
fn binary_coordinates_round_trip_and_reject_excess_bits() {
    macro_rules! round_trip {
        ($field:ty, $valid:literal, [$($bad:expr),+]) => {{
            assert_eq!(
                u64::try_from(Elem::<$field>::from_index($valid as u128).expect("valid word").to_index()).unwrap(),
                $valid
            );
            $(assert!(Elem::<$field>::from_index($bad as u128).is_err(), "excess bits {:#x} must be rejected", $bad);)+
        }};
    }
    round_trip!(Gf1, 1, [2, 0xFF, u64::MAX]);
    round_trip!(Poly2, 3, [4, 0xFF, u64::MAX]);
    round_trip!(Normal2, 3, [4, 0xFF, u64::MAX]);
    round_trip!(Cantor2, 3, [4, 0xFF, u64::MAX]);
    round_trip!(Poly4, 0xF, [0x10, 0xFF, u64::MAX]);
    round_trip!(Normal4, 0xF, [0x10, 0xFF, u64::MAX]);
    round_trip!(Cantor4, 0xF, [0x10, 0xFF, u64::MAX]);
    round_trip!(Aes8, 0xFF, [0x100, 0xFFFF, u64::MAX]);
    round_trip!(Normal8a, 0xFF, [0x100, 0xFFFF, u64::MAX]);
    round_trip!(Cantor8a, 0xFF, [0x100, 0xFFFF, u64::MAX]);
    round_trip!(Gf16, 0xFFFF, [0x1_0000, u64::MAX]);
}

/// Schoolbook `(a + b*u)(c + d*u)` reduced by `u^2 = u + DELTA`, over the
/// GF(2^8) shift-and-XOR multiply. Independent of the Karatsuba form.
fn gf16_mul_oracle(x: Elem<Gf16>, y: Elem<Gf16>) -> Elem<Gf16> {
    let [a, b] = x.to_components();
    let [c, d] = y.to_components();
    let xt = |p: Elem<Aes8>, q: Elem<Aes8>| {
        Elem::<Aes8>::from_raw(xtime_mul(p.to_raw(), q.to_raw(), Polynomial::<AES>::POLY))
    };
    let ac = xt(a, c);
    let ad = xt(a, d);
    let bc = xt(b, c);
    let bd = xt(b, d);
    let constant = ac.add(xt(Elem::<Aes8>::from_raw(0x20), bd));
    let extension = ad.add(bc).add(bd);
    Elem::<Gf16>::from_components([constant, extension])
}

#[test]
fn gf16_karatsuba_matches_schoolbook() {
    let sample = sample_gf16();
    for (i, &a) in sample.iter().enumerate() {
        assert_eq!(a.square(), a.mul(a), "square({a:?})");
        assert_eq!(a.add(a), Elem::<Gf16>::ZERO, "characteristic two");
        if a != Elem::<Gf16>::ZERO {
            assert_eq!(a.mul(a.inv()), Elem::<Gf16>::ONE, "{a:?} * inv({a:?}) != 1");
            assert_eq!(a.div(a), Elem::<Gf16>::ONE, "{a:?} / {a:?} != 1");
        }
        let b = sample[(i * 7 + 3) % sample.len()];
        let c = sample[(i * 13 + 5) % sample.len()];
        assert_eq!(a.mul(b), gf16_mul_oracle(a, b), "{a:?} * {b:?}");
        assert_eq!(
            a.mul(b.add(c)),
            a.mul(b).add(a.mul(c)),
            "multiplication distributes"
        );
        assert_eq!(
            a.mul(b).mul(c),
            a.mul(b.mul(c)),
            "multiplication associates"
        );
    }
    assert_eq!(
        Elem::<Gf16>::ZERO.inv(),
        Elem::<Gf16>::ZERO,
        "inv(0) must be 0"
    );
}

fn gf32_mul_oracle(x: Elem<Gf32>, y: Elem<Gf32>) -> Elem<Gf32> {
    let [a, b] = x.to_components();
    let [c, d] = y.to_components();
    Elem::<Gf32>::from_components([
        a.mul(c).add(Elem::<Gf16>::from_raw(0x2000).mul(b.mul(d))),
        a.mul(d).add(b.mul(c)).add(b.mul(d)),
    ])
}

fn gf64_mul_oracle(x: Elem<Gf64>, y: Elem<Gf64>) -> Elem<Gf64> {
    let [a, b] = x.to_components();
    let [c, d] = y.to_components();
    Elem::<Gf64>::from_components([
        a.mul(c)
            .add(Elem::<Gf32>::from_raw(0x2000_0000).mul(b.mul(d))),
        a.mul(d).add(b.mul(c)).add(b.mul(d)),
    ])
}

/// Square, additive order two, inverse round trip, and schoolbook differential,
/// association, and distribution over one tower field.
macro_rules! tower_arithmetic {
    ($field:ty, $samples:expr, $oracle:expr) => {{
        let sample = $samples;
        for (i, &a) in sample.iter().enumerate() {
            assert_eq!(a.square(), a.mul(a), "square({a:?})");
            assert_eq!(a.add(a), Elem::<$field>::ZERO);
            if a != Elem::<$field>::ZERO {
                assert_eq!(a.mul(a.inv()), Elem::<$field>::ONE, "inverse({a:?})");
            }
            let b = sample[(i * 7 + 3) % sample.len()];
            let c = sample[(i * 13 + 5) % sample.len()];
            assert_eq!(a.mul(b), $oracle(a, b), "{a:?} * {b:?}");
            assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
            assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
        }
    }};
}

#[test]
fn wide_tower_arithmetic_matches_the_schoolbook_oracle() {
    tower_arithmetic!(Gf32, sample_gf32(), gf32_mul_oracle);
    tower_arithmetic!(Gf64, sample_gf64(), gf64_mul_oracle);
}

/// Every published generator has exactly the announced multiplicative order:
/// `g^order == 1` and `g^(order/q) != 1` for each prime factor q.
macro_rules! generator_order {
    ($field:ty, $order:expr, [$($factor:expr),+ $(,)?]) => {{
        let g = Elem::<$field>::GENERATOR;
        assert_eq!(g.pow($order), Elem::<$field>::ONE);
        for factor in [$($factor),+] {
            assert_ne!(g.pow($order / factor), Elem::<$field>::ONE, "factor {factor}");
        }
    }};
}

#[test]
fn generators_have_full_order() {
    generator_order!(FanPaar8Field, 255, [3, 5, 17]);
    generator_order!(FanPaar16Field, 65_535, [3, 5, 17, 257]);
    generator_order!(FanPaar32Field, u32::MAX as u128, [3, 5, 17, 257, 65_537]);
    generator_order!(
        FanPaar64Field,
        u128::from(u64::MAX),
        [3, 5, 17, 257, 641, 65_537, 6_700_417]
    );
    generator_order!(Gf16, 65_535, [3, 5, 17, 257]);
    generator_order!(Gf32, u32::MAX as u128, [3, 5, 17, 257, 65_537]);
    generator_order!(
        Gf64,
        u128::from(u64::MAX),
        [3, 5, 17, 257, 641, 65_537, 6_700_417]
    );
    generator_order!(Mersenne31, 0x7FFF_FFFEu128, [2, 3, 7, 11, 31, 151, 331]);
    generator_order!(
        Goldilocks,
        0xFFFF_FFFF_0000_0000u128,
        [2, 3, 5, 17, 257, 65_537]
    );
    generator_order!(
        QuadMersenne31,
        0x3FFF_FFFF_0000_0000u128,
        [2, 3, 7, 11, 31, 151, 331]
    );
}

// The independent prime oracle is `u128 % p` schoolbook arithmetic: no fold, no
// Shoup, no lane tricks, so a reduction bug stays visible.
const M31_P: u128 = 0x7FFF_FFFF;
const GLD_P: u128 = 0xFFFF_FFFF_0000_0001;

macro_rules! prime_oracles {
    ($field:ty, $lane:ty, $p:expr, $mul:ident, $add:ident, $sub:ident) => {
        fn $mul(x: Elem<$field>, y: Elem<$field>) -> Elem<$field> {
            let (a, b) = (u128::from(x.to_raw()) % $p, u128::from(y.to_raw()) % $p);
            Elem::<$field>::from_raw((a * b % $p) as $lane)
        }
        fn $add(x: Elem<$field>, y: Elem<$field>) -> Elem<$field> {
            let (a, b) = (u128::from(x.to_raw()) % $p, u128::from(y.to_raw()) % $p);
            Elem::<$field>::from_raw(((a + b) % $p) as $lane)
        }
        fn $sub(x: Elem<$field>, y: Elem<$field>) -> Elem<$field> {
            let (a, b) = (u128::from(x.to_raw()) % $p, u128::from(y.to_raw()) % $p);
            Elem::<$field>::from_raw(((a + $p - b) % $p) as $lane)
        }
    };
}

prime_oracles!(
    Mersenne31,
    u32,
    M31_P,
    m31_mul_oracle,
    m31_add_oracle,
    m31_sub_oracle
);
prime_oracles!(
    Goldilocks,
    u64,
    GLD_P,
    gld_mul_oracle,
    gld_add_oracle,
    gld_sub_oracle
);

/// Non-canonical raw lanes are legal input: every output is canonical, every
/// operation matches the u128 schoolbook oracle on the reduced operands,
/// negation is exact, and division and inversion stay total.
macro_rules! prime_differential {
    ($field:ty, $mul:expr, $add:expr, $sub:expr, $modulus:expr, [$($raw:expr),+]) => {{
        for ra in [$($raw),+] {
            for rb in [$($raw),+] {
                let a = Elem::<$field>::from_raw(ra);
                let b = Elem::<$field>::from_raw(rb);
                assert!(a.mul(b).to_raw() < $modulus, "mul canonical");
                assert!(a.add(b).to_raw() < $modulus, "add canonical");
                assert!(a.sub(b).to_raw() < $modulus, "sub canonical");
                assert!(a.neg().to_raw() < $modulus, "neg canonical");
                assert_eq!(a.mul(b), $mul(a, b), "raw {ra:#x} * {rb:#x}");
                assert_eq!(a.add(b), $add(a, b), "raw {ra:#x} + {rb:#x}");
                assert_eq!(a.sub(b), $sub(a, b), "raw {ra:#x} - {rb:#x}");
                assert_eq!(a.add(a.neg()), Elem::<$field>::ZERO);
                assert_eq!(a.neg().neg(), a);
                assert_eq!(a.square(), a.mul(a));
                assert_eq!(a.div(Elem::<$field>::ZERO), Elem::<$field>::ZERO);
                if a != Elem::<$field>::ZERO {
                    assert_eq!(a.mul(a.inv()), Elem::<$field>::ONE, "inv({ra:#x})");
                    assert_eq!(a.div(a), Elem::<$field>::ONE);
                }
            }
        }
        assert_eq!(Elem::<$field>::ZERO.inv(), Elem::<$field>::ZERO);
    }};
}

#[test]
fn prime_arithmetic_matches_the_schoolbook_oracle() {
    prime_differential!(
        Mersenne31,
        m31_mul_oracle,
        m31_add_oracle,
        m31_sub_oracle,
        0x7FFF_FFFFu32,
        [
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            0xC000_0000,
            0xBFFF_FFFE
        ]
    );
    prime_differential!(
        Goldilocks,
        gld_mul_oracle,
        gld_add_oracle,
        gld_sub_oracle,
        GLD_CHARACTERISTIC,
        [
            GLD_CHARACTERISTIC,
            GLD_CHARACTERISTIC + 1,
            u64::MAX,
            0xFFFF_FFFF_8000_0000
        ]
    );
}

#[test]
fn m31_known_answer_products() {
    kat!(
        Elem<Mersenne31>,
        (0x5555_5555, 0x5555_5555, 0x71C7_1C71),
        (0x5555_5555, 0x7FFF_FFFE, 0x2AAA_AAAA),
        (0x7FFF_FFFE, 0x7FFF_FFFE, 0x0000_0001),
        (0x7FFF_FFFD, 0x7FFF_FFFE, 0x0000_0002),
        (0x5555_5555, 0x5EAD_BEF0, 0x74E4_94FA)
    );
    kat_inv!(Elem<Mersenne31>, (2, 0x4000_0000), (0x5555_5555, 3));
}

#[test]
fn gld_known_answer_products() {
    kat!(
        Elem<Goldilocks>,
        (
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0xFFFF_FFFE_5555_5557
        ),
        (
            0xFFFF_FFFF_0000_0000,
            0xFFFF_FFFF_0000_0000,
            0x0000_0000_0000_0001
        ),
        (
            0x7FFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFD_C000_0003
        ),
        (
            0x0000_0000_7FFF_FFFF,
            0xFFFF_FFFF_0000_0000,
            0xFFFF_FFFE_8000_0002
        )
    );
    kat_inv!(
        Elem<Goldilocks>,
        (2, 0x7FFF_FFFF_8000_0001),
        (7, 0x2492_4924_6DB6_DB6E)
    );
}

#[test]
fn qm31_known_answer_products() {
    // i^2 = -1, through both the square and the product entry points.
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([0, 1]).square(),
        Elem::<QuadMersenne31>::from_raw([0x7FFF_FFFE, 0])
    );
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([0, 1]).mul(Elem::<QuadMersenne31>::from_raw([0, 1])),
        Elem::<QuadMersenne31>::from_raw([0x7FFF_FFFE, 0])
    );
    // (a+ai)^2 = 2a^2 i with a^2 = 0x71C7_1C71 (the frozen M31 known answer).
    let a_sq = Elem::<Mersenne31>::from_raw(0x71C7_1C71);
    let two_a_sq = a_sq.add(a_sq).to_raw();
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([0x5555_5555, 0x5555_5555]).square(),
        Elem::<QuadMersenne31>::from_raw([0, two_a_sq])
    );
    // Conjugate/norm inverse: inv(a+bi) = (a-bi)/(a^2+b^2).
    let x = Elem::<QuadMersenne31>::from_raw([0x1234_5678, 0x9abc_def0 % 0x7FFF_FFFF]);
    assert_eq!(x.mul(x.inv()), Elem::<QuadMersenne31>::ONE);
    assert_eq!(
        Elem::<QuadMersenne31>::ZERO.inv(),
        Elem::<QuadMersenne31>::ZERO
    );
}

#[test]
fn fan_paar_matches_canonical_vectors() {
    kat!(Elem<FanPaar8Field>, (0x1b, 0xa8, 0x09));
    kat!(Elem<FanPaar16Field>, (0x48a8, 0xf8a4, 0x3656));
    assert_eq!(
        Elem::<FanPaar16Field>::from_raw(0xf8a4).square(),
        Elem::<FanPaar16Field>::from_raw(0xe7e6)
    );
    kat!(
        Elem<FanPaar64Field>,
        (
            0xc84d_6191_1083_1cef,
            0x0000_0000_0000_a14f,
            0x3565_086d_6b9e_f595
        )
    );
}

#[test]
fn fan_paar_arithmetic_round_trips() {
    macro_rules! check {
        ($field:ty, $($value:expr),+ $(,)?) => {$(
            let a = Elem::<$field>::from_raw($value);
            assert_eq!(a.square(), a.mul(a));
            assert_eq!(a.add(a), Elem::<$field>::ZERO);
            if a != Elem::<$field>::ZERO {
                assert_eq!(a.mul(a.inv()), Elem::<$field>::ONE);
            }
        )+};
    }
    check!(FanPaar8Field, 0, 1, 0x2d, 0x53, u8::MAX);
    check!(FanPaar16Field, 0, 1, 0xe2de, 0x1234, u16::MAX);
    check!(FanPaar32Field, 0, 1, 0x03e2_1cea, 0xdead_beef, u32::MAX);
    check!(
        FanPaar64Field,
        0,
        1,
        0x070f_870d_cd9c_1d88,
        0x0123_4567_89ab_cdef,
        u64::MAX
    );
}

#[test]
fn fan_paar_subfield_encodings_are_nested() {
    for (a, b) in [(0x1bu8, 0xa8u8), (0x53, 0xca), (0xff, 0x42)] {
        let product = Elem::<FanPaar8Field>::from_raw(a)
            .mul(Elem::<FanPaar8Field>::from_raw(b))
            .to_raw();
        macro_rules! lift {
            ($field:ty, $wide:ty) => {
                assert_eq!(
                    Elem::<$field>::from_raw(<$wide>::from(a))
                        .mul(Elem::<$field>::from_raw(<$wide>::from(b)))
                        .to_raw(),
                    <$wide>::from(product)
                );
            };
        }
        lift!(FanPaar16Field, u16);
        lift!(FanPaar32Field, u32);
        lift!(FanPaar64Field, u64);
    }
}

#[test]
fn byte_representation_round_trips() {
    le_round_trip!(Aes8, all_gf8_elems::<AES>());
    le_round_trip!(Gf16, sample_gf16());
    le_round_trip!(Gf32, sample_gf32());
    le_round_trip!(Gf64, sample_gf64());
    le_round_trip!(Mersenne31, sample_m31());
    le_round_trip!(Goldilocks, sample_gld());
    le_round_trip!(FanPaar8Field, [Elem::<FanPaar8Field>::from_raw(0xa5)]);
    le_round_trip!(FanPaar16Field, [Elem::<FanPaar16Field>::from_raw(0xa55a)]);
    le_round_trip!(
        FanPaar32Field,
        [Elem::<FanPaar32Field>::from_raw(0xa55a_1234)]
    );
    le_round_trip!(
        FanPaar64Field,
        [Elem::<FanPaar64Field>::from_raw(0xa55a_1234_dead_beef)]
    );
}

#[test]
fn field_constants_are_consistent() {
    storage_geometry!(
        Aes8,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field,
        Mersenne31,
        Goldilocks,
        QuadMersenne31
    );
    binary_order_is_a_power_of_two!(
        Aes8,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field
    );
    // Prime fields: ORDER is the modulus, not 2^STORAGE_BITS.
    assert_eq!(<Aes8 as FieldBuffer>::BYTES, 1);
    assert_eq!(<Gf16 as FieldBuffer>::BYTES, 2);
    assert_eq!(<Gf32 as FieldBuffer>::BYTES, 4);
    assert_eq!(<Gf64 as FieldBuffer>::BYTES, 8);
    assert_eq!(<Mersenne31 as FieldBuffer>::BYTES, 4);
    assert_eq!(<QuadMersenne31 as FieldBuffer>::BYTES, 8);
    assert_eq!(<Goldilocks as FieldBuffer>::BYTES, 8);
    assert_eq!(Mersenne31::ORDER, 0x7FFF_FFFF);
    assert_eq!(QuadMersenne31::ORDER, 0x3FFF_FFFF_0000_0001);
    assert_eq!(Goldilocks::ORDER, 0xFFFF_FFFF_0000_0001);
}

#[test]
fn field_characteristic_is_not_derived_from_order() {
    fn characteristic<F: Field>() -> u64 {
        <<F as Field>::Characteristic as PrimeIdentity>::CHARACTERISTIC
    }
    macro_rules! binary_characteristics {
        ($($f:ty),+ $(,)?) => {[$(characteristic::<$f>()),+]};
    }
    for c in binary_characteristics!(
        Aes8,
        Rs8,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field
    ) {
        assert_eq!(c, 2);
    }
    assert_eq!(
        u128::from(characteristic::<Mersenne31>()),
        Mersenne31::ORDER
    );
    assert_eq!(
        u128::from(characteristic::<Goldilocks>()),
        Goldilocks::ORDER
    );
    assert_eq!(
        characteristic::<QuadMersenne31>(),
        characteristic::<Mersenne31>()
    );
    assert_ne!(
        u128::from(characteristic::<QuadMersenne31>()),
        QuadMersenne31::ORDER
    );
    let base = u128::from(characteristic::<QuadMersenne31>());
    assert_eq!(base * base, QuadMersenne31::ORDER);
    macro_rules! check_embedding {
        ($($field:ty),+ $(,)?) => {$({
            assert!(embed::<$field>(characteristic::<$field>()).is_zero());
            assert!(!embed::<$field>(characteristic::<$field>() - 1).is_zero());
        })+};
    }
    check_embedding!(
        Aes8,
        Rs8,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Field,
        FanPaar16Field,
        FanPaar32Field,
        FanPaar64Field,
        Mersenne31,
        Goldilocks,
        QuadMersenne31
    );
}

#[test]
fn element_formatting_reports_insufficient_writer_capacity() {
    use std::fmt::{self, Write};

    struct SliceWriter<'a> {
        bytes: &'a mut [u8],
        used: usize,
    }

    impl Write for SliceWriter<'_> {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            let end = self.used.checked_add(text.len()).ok_or(fmt::Error)?;
            let destination = self.bytes.get_mut(self.used..end).ok_or(fmt::Error)?;
            destination.copy_from_slice(text.as_bytes());
            self.used = end;
            Ok(())
        }
    }

    fn check<E: Default + fmt::Debug + fmt::Display>() {
        let value = E::default();
        let mut storage = [];
        let mut writer = SliceWriter {
            bytes: &mut storage,
            used: 0,
        };
        assert!(matches!(write!(writer, "{value:?}"), Err(fmt::Error)));
        assert!(matches!(write!(writer, "{value}"), Err(fmt::Error)));
    }

    macro_rules! fmt_capacity {
        ($($t:ty),+ $(,)?) => {$(check::<$t>();)+};
    }
    fmt_capacity!(
        Elem<Aes8>,
        Elem<Rs8>,
        Elem<Dm8>,
        Elem<Ccsds8>,
        Elem<Gf16>,
        Elem<Gf32>,
        Elem<Gf64>,
        Elem<FanPaar8Field>,
        Elem<FanPaar16Field>,
        Elem<FanPaar32Field>,
        Elem<FanPaar64Field>,
        Elem<Mersenne31>,
        Elem<Goldilocks>,
        Elem<QuadMersenne31>,
        Elem<Gf1>
    );
}

#[test]
fn gf8_trait_operator_and_formatting_surface() {
    fn surface8<const POLY: u128>() {
        surface!(
            Gf8<POLY>,
            all_gf8_elems::<POLY>().step_by(97).collect::<Vec<_>>()
        );
    }
    every_gf8_field!(surface8);
}

#[test]
fn wide_tower_trait_operator_and_formatting_surface() {
    surface!(
        Gf16,
        sample_gf16().into_iter().step_by(61).collect::<Vec<_>>()
    );
    surface!(
        Gf32,
        sample_gf32().into_iter().step_by(7).collect::<Vec<_>>()
    );
    surface!(
        Gf64,
        sample_gf64().into_iter().step_by(7).collect::<Vec<_>>()
    );
}

#[test]
fn fan_paar_trait_operator_and_formatting_surface() {
    surface!(
        FanPaar8Field,
        (0..=u8::MAX)
            .step_by(97)
            .map(Elem::<FanPaar8Field>::from_raw)
            .collect::<Vec<_>>()
    );
    surface!(
        FanPaar16Field,
        [0u16, 1, 0x0100, 0xffff, 0xa55a, 0x1234]
            .into_iter()
            .map(Elem::<FanPaar16Field>::from_raw)
            .collect::<Vec<_>>()
    );
    surface!(
        FanPaar32Field,
        [0u32, 1, 0x10000, 0xffff_ffff, 0xa55a_1234]
            .into_iter()
            .map(Elem::<FanPaar32Field>::from_raw)
            .collect::<Vec<_>>()
    );
    surface!(
        FanPaar64Field,
        [0u64, 1, 1 << 32, u64::MAX, 0xa55a_1234_dead_beef]
            .into_iter()
            .map(Elem::<FanPaar64Field>::from_raw)
            .collect::<Vec<_>>()
    );
}

#[test]
fn prime_trait_operator_and_formatting_surface() {
    // Non-canonical lanes run through the surface laws uncanonicalized: a
    // non-canonical lane and its canonical image compare equal everywhere.
    surface!(
        Mersenne31,
        sample_m31().into_iter().step_by(7).collect::<Vec<_>>()
    );
    surface!(
        Goldilocks,
        sample_gld().into_iter().step_by(7).collect::<Vec<_>>()
    );
    surface!(
        QuadMersenne31,
        sample_qm().into_iter().step_by(7).collect::<Vec<_>>()
    );
}

/// Inherent helpers beside the trait surface: raw/byte conversions and the
/// tower/extension projections.
#[test]
fn inherent_conversion_helpers_round_trip() {
    fn gf8_conversions<const POLY: u128>() {
        for a in all_gf8_elems::<POLY>().step_by(53) {
            assert_eq!(Elem::<Gf8<POLY>>::from_raw(a.to_raw()), a);
            assert_eq!(Elem::<Gf8<POLY>>::from_bytes(a.to_bytes()), a);
        }
    }
    every_gf8_field!(gf8_conversions);

    macro_rules! components {
        ($field:ty, $samples:expr) => {
            for a in $samples {
                let [lo, hi] = a.to_components();
                assert_eq!(Elem::<$field>::from_components([lo, hi]), a);
                assert_eq!(Elem::<$field>::from_raw(a.to_raw()), a);
                assert_eq!(Elem::<$field>::from_bytes(a.to_bytes()), a);
            }
        };
    }
    components!(Gf16, sample_gf16().into_iter().step_by(61));
    components!(Gf32, sample_gf32().into_iter().step_by(11));
    components!(Gf64, sample_gf64().into_iter().step_by(11));

    for a in sample_m31().into_iter().step_by(7) {
        assert!(
            u64::from(a.to_raw()) < M31_CHARACTERISTIC,
            "canonical storage"
        );
        assert_eq!(Elem::<Mersenne31>::from_raw(a.to_raw()), a);
        assert_eq!(Elem::<Mersenne31>::from_bytes(a.to_bytes()), a);
    }
    for a in sample_gld().into_iter().step_by(7) {
        assert!(
            a.to_raw() < GLD_CHARACTERISTIC,
            "storage is below the modulus"
        );
        assert_eq!(Elem::<Goldilocks>::from_raw(a.to_raw()), a);
        assert_eq!(Elem::<Goldilocks>::from_bytes(a.to_bytes()), a);
    }

    // Quadratic extension: conjugation and the norm land in the base field.
    for a in sample_qm().into_iter().step_by(7) {
        assert_eq!(Elem::<QuadMersenne31>::from_raw(a.to_raw()), a);
        assert_eq!(Elem::<QuadMersenne31>::from_bytes(a.to_bytes()), a);
        let [re, im] = a.to_components();
        assert_eq!(Elem::<QuadMersenne31>::from_components([re, im]), a);
        assert_eq!(a.conjugate().conjugate(), a, "conjugation is an involution");
        assert_eq!(
            a.conjugate().norm(),
            a.norm(),
            "norm is fixed under conjugation"
        );
        assert!(
            a.norm().to_raw() < 0x7FFF_FFFF,
            "norm lands in the base field"
        );
        let [re, im] = a.mul(a.conjugate()).to_components();
        assert_eq!(
            re.to_raw(),
            a.norm().to_raw(),
            "a * conj(a) is the norm, really"
        );
        assert!(im.to_raw() == 0, "a * conj(a) is real");
    }

    macro_rules! fp_level {
        ($field:ty, $value:expr) => {{
            let a = Elem::<$field>::from_raw($value);
            assert_eq!(Elem::<$field>::from_raw(a.to_raw()), a);
            assert_eq!(Elem::<$field>::from_bytes(a.to_bytes()), a);
            let [lo, hi] = a.to_components();
            assert_eq!(Elem::<$field>::from_components([lo, hi]), a);
        }};
    }
    fp_level!(FanPaar16Field, 0xa55a);
    fp_level!(FanPaar32Field, 0xa55a_1234);
    fp_level!(FanPaar64Field, 0xa55a_1234_dead_beef);
    assert_eq!(
        Elem::<FanPaar8Field>::from_raw(0xa5).mul_alpha(),
        Elem::<FanPaar8Field>::from_raw(0xa5).mul(Elem::<FanPaar8Field>::from_raw(0x10))
    );
}

#[test]
fn gf1_arithmetic_is_xor_and_and() {
    let elems = [Elem::<Gf1>::from_raw(0), Elem::<Gf1>::from_raw(1)];
    for &a in &elems {
        for &b in &elems {
            assert_eq!(a.add(b).to_raw(), a.to_raw() ^ b.to_raw());
            assert_eq!(a.mul(b).to_raw(), a.to_raw() & b.to_raw());
            assert_eq!(a.sub(b), a.add(b), "sub is add in characteristic two");
            assert_eq!(a.neg(), a, "neg is the identity");
            assert_eq!(a.square(), a, "x^2 = x");
            assert_eq!(a + b, a.add(b));
            assert_eq!(a - b, a.sub(b));
            assert_eq!(a * b, a.mul(b));
            assert_eq!(-a, a);
        }
    }
    for raw in [0u8, 1, 2, 3, 0x7f, 0x80, 0xfe, 0xff] {
        let a = Elem::<Gf1>::from_raw(raw);
        assert_eq!(a.add(Elem::<Gf1>::from_raw(1)).to_raw(), (raw & 1) ^ 1);
        assert_eq!(a.mul(Elem::<Gf1>::from_raw(1)).to_raw(), raw & 1);
        assert_eq!(a.square().to_raw(), raw & 1);
        assert_eq!(a.inv().to_raw(), raw & 1);
        assert_eq!(a.div(Elem::<Gf1>::from_raw(0)).to_raw(), 0);
        assert_eq!(a.is_zero(), raw & 1 == 0);
        assert_eq!(a.is_one(), raw & 1 == 1);
    }
    assert_eq!(Elem::<Gf1>::from_raw(0xfe).to_raw(), 0, "from_raw masks");
    assert_eq!(
        Elem::<Gf1>::from_bytes([0xfe]).to_bytes(),
        [0],
        "byte round trip masks"
    );
    assert_eq!(Elem::<Gf1>::from_raw(1).canonical(), Elem::<Gf1>::ONE);
    assert_eq!(Gf1::ORDER, 2);
    assert_eq!(<Gf1 as Field>::NAME, "GF(2)");
    assert_eq!(Elem::<Gf1>::GENERATOR, Elem::<Gf1>::ONE);
    for exponent in [0u128, 1, 2, 100] {
        assert_eq!(Elem::<Gf1>::GENERATOR.pow(exponent), Elem::<Gf1>::ONE);
    }
    assert!(Elem::<Gf1>::from_raw(0).is_zero());
    assert!(Elem::<Gf1>::from_raw(1).is_one());
    assert_eq!(Elem::<Gf1>::ZERO.to_raw(), 0);
    assert_eq!(Elem::<Gf1>::ONE.to_raw(), 1);
    assert_eq!(Elem::<Gf1>::default(), Elem::<Gf1>::ZERO);
    assert_same_value(Elem::<Gf1>::from_raw(0x02), Elem::<Gf1>::ZERO);
    assert_same_value(Elem::<Gf1>::from_raw(0xFD), Elem::<Gf1>::ONE);
    assert!(Elem::<Gf1>::ZERO < Elem::<Gf1>::ONE);
    let mut bits = [Elem::<Gf1>::from_raw(0x80), Elem::<Gf1>::from_raw(3)];
    bits.sort();
    assert_eq!(bits, [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE]);
}

#[test]
fn gf1_conventions_and_trait_delegation() {
    let elems = [Elem::<Gf1>::from_raw(0), Elem::<Gf1>::from_raw(1)];
    for &a in &elems {
        assert_eq!(a.inv(), a, "inv is the identity on canonical values");
        assert_eq!(a.pow(0), Elem::<Gf1>::ONE, "pow(_, 0) is one");
        for exponent in [1u128, 2, 3, 63, u128::from(u64::MAX)] {
            assert_eq!(a.pow(exponent), a, "x^n = x for n > 0");
        }
        for &b in &elems {
            let expected = if b.to_raw() == 0 { 0 } else { a.to_raw() };
            assert_eq!(a.div(b).to_raw(), expected, "x / 0 == 0 and x / 1 == x");
            assert_eq!(a / b, a.div(b));
        }
    }
    // Division stays total in const context.
    const _: () = assert!(Elem::<Gf1>::from_raw(1).div(Elem::<Gf1>::ZERO).to_raw() == 0);
    const _: () = assert!(Elem::<Gf1>::from_raw(1).pow(0).to_raw() == 1);

    // Through a generic: only the trait's methods are visible.
    fn through_trait<E: fgf::FieldElem>(a: E, b: E) {
        let zero = E::ZERO;
        let one = E::ONE;
        assert_eq!(a.add(zero), a, "a + 0");
        assert_eq!(a.sub(a), zero, "a - a");
        assert_eq!(a.sub(b), a.add(b.neg()), "a - b in characteristic two");
        assert_eq!(a.mul(one), a, "a * 1");
        assert_eq!(a.mul(zero), zero, "a * 0");
        assert_eq!(a.square(), a, "x^2 = x");
        assert_eq!(a.pow(0), one, "a^0");
        assert_eq!(a.pow(5), a, "x^5 = x");
        assert_eq!(
            a.inv().mul(a),
            if a.is_zero() { zero } else { one },
            "inv round trip"
        );
        assert_eq!(a.div(zero), zero, "a / 0");
        assert_eq!(a.div(one), a, "a / 1");
        assert_eq!(a.is_zero(), a == zero);
        assert_eq!(a.is_one(), a == one);
    }
    macro_rules! both {
        ($($m:ident($($arg:expr),*)),+ $(,)?) => {$(
            assert_eq!(<Elem<Gf1> as fgf::FieldElem>::$m($($arg),*), Elem::<Gf1>::$m($($arg),*));
        )+};
    }
    for &a in &elems {
        for &b in &elems {
            through_trait(a, b);
            both!(add(a, b), sub(a, b), mul(a, b), div(a, b));
        }
        both!(neg(a), square(a), inv(a), pow(a, 7), is_zero(a), is_one(a));
    }

    let mut a = Elem::<Gf1>::from_raw(1);
    a += Elem::<Gf1>::from_raw(1);
    assert_eq!(a, Elem::<Gf1>::ZERO);
    a -= Elem::<Gf1>::from_raw(1);
    assert_eq!(a, Elem::<Gf1>::ONE);
    a *= Elem::<Gf1>::from_raw(0);
    assert_eq!(a, Elem::<Gf1>::ZERO);
    a += Elem::<Gf1>::from_raw(1);
    a /= Elem::<Gf1>::from_raw(1);
    assert_eq!(a, Elem::<Gf1>::ONE);
    a /= Elem::<Gf1>::ZERO;
    assert_eq!(a, Elem::<Gf1>::ZERO);

    let one = Elem::<Gf1>::from_raw(1);
    let xor_sum: Elem<Gf1> = [one, one, one].into_iter().sum();
    assert_eq!(xor_sum, Elem::<Gf1>::ONE, "sum of three ones");
    let and_product: Elem<Gf1> = [one, one].into_iter().product();
    assert_eq!(and_product, Elem::<Gf1>::ONE);
    let borrowed_sum: Elem<Gf1> = [&one, &one].into_iter().sum();
    assert_eq!(borrowed_sum, Elem::<Gf1>::ZERO);
    let borrowed_product: Elem<Gf1> = [&one, &one].into_iter().product();
    assert_eq!(borrowed_product, Elem::<Gf1>::ONE);
}

#[test]
fn elem_trait_defaults_hold_over_every_residue_element() {
    let samples: Vec<Elem<Seven>> = (0..7u64).map(Elem::<Seven>::from_raw).collect();
    exercise_surface::<Seven>(&samples);
    // The blanket bodies specifically: neg is the additive inverse, square is
    // mul, pow is square-and-multiply.
    for &a in &samples {
        assert_eq!(
            <Elem<Seven> as fgf::FieldElem>::neg(a).add(a),
            Elem::<Seven>::ZERO,
            "blanket neg"
        );
        assert_eq!(
            <Elem<Seven> as fgf::FieldElem>::square(a),
            a.mul(a),
            "blanket square"
        );
        assert_eq!(
            <Elem<Seven> as fgf::FieldElem>::pow(a, 5),
            a.mul(a).mul(a).mul(a).mul(a),
            "blanket pow"
        );
    }
}

#[test]
fn generic_from_raw_agrees_with_inherent_constructors() {
    // On a concrete `Elem<F>` the inherent `const` constructor wins with
    // `FieldElem` in scope, while the fully-qualified trait spelling takes the
    // blanket implementation.
    macro_rules! check_agreement {
        ($($field:ty: [$($raw:expr),+]),+) => {$({
            $(assert_eq!(
                <Elem<$field> as fgf::FieldElem>::from_raw($raw),
                Elem::<$field>::from_raw($raw),
                "generic and inherent from_raw disagree",
            );)+
        })+};
    }
    check_agreement!(
        Aes8: [0, 1, 0x53, 0xFF],
        Rs8: [0, 1, 0x53, 0xFF],
        Gf16: [0, 1, 0x0108, 0xFFFF],
        Gf32: [0, 1, 0x0001_0002, u32::MAX],
        Gf64: [0, 1, 0x0000_0001_0000_0004, u64::MAX],
        FanPaar8Field: [0, 1, 0x2D, 0xFF],
        FanPaar16Field: [0, 1, 0xE2DE, 0xFFFF],
        FanPaar32Field: [0, 1, 0x03E2_1CEA, u32::MAX],
        FanPaar64Field: [0, 1, 0x070F_870D_CD9C_1D88, u64::MAX],
        Mersenne31: [0, 1, 0x7FFF_FFFE, 0x7FFF_FFFF, u32::MAX],
        Goldilocks: [0, 1, 0xFFFF_FFFF_FFFF_FFFE, u64::MAX],
        Gf1: [0, 1, 2, 0xFF]
    );
    // QuadMersenne31 takes two limbs, so it does not fit the macro above.
    for &raw in &[[0, 0], [1, 0], [0x7FFF_FFFF, 0], [u32::MAX, u32::MAX]] {
        assert_eq!(
            <Elem<QuadMersenne31> as fgf::FieldElem>::from_raw(raw),
            Elem::<QuadMersenne31>::from_raw(raw),
            "generic and inherent from_raw disagree",
        );
    }
}

#[test]
fn qm31_wide_pow_matches_repeated_squaring() {
    let a = Elem::<QuadMersenne31>::from_raw([0x1234_5678, 0x9abc_def0]);
    for exponent in [0u128, 1, 2, 3, 7, 255, 1 << 32, u64::MAX as u128] {
        let mut expected = Elem::<QuadMersenne31>::ONE;
        let mut base = a;
        let mut remaining = exponent;
        while remaining != 0 {
            if remaining & 1 != 0 {
                expected = expected.mul(base);
            }
            base = base.square();
            remaining >>= 1;
        }
        assert_eq!(a.pow(exponent), expected, "pow({exponent})");
    }
    let mut expected = a;
    for _ in 0..70 {
        expected = expected.square();
    }
    assert_eq!(a.pow(1u128 << 70), expected, "pow(2^70)");
}

// `Eq`/`Hash`/`Ord` follow the field value: `from_raw` accepts non-canonical
// raw inputs and canonicalizes them, so aliased inputs name one element and
// collapse in hash containers. Ordering is canonical-value order.
#[test]
fn canonical_equivalents_are_one_value() {
    let p31 =
        u32::try_from(M31_CHARACTERISTIC).expect("the Mersenne31 characteristic fits its lane");
    // p ≡ 0, p + 1 ≡ 1, 2^31 ≡ 1, 2^32 − 1 ≡ 1 (mod p).
    assert_same_value(Elem::<Mersenne31>::from_raw(p31), Elem::<Mersenne31>::ZERO);
    assert_same_value(
        Elem::<Mersenne31>::from_raw(p31 + 1),
        Elem::<Mersenne31>::ONE,
    );
    assert_same_value(
        Elem::<Mersenne31>::from_raw(0x8000_0000),
        Elem::<Mersenne31>::ONE,
    );
    assert_same_value(
        Elem::<Mersenne31>::from_raw(u32::MAX),
        Elem::<Mersenne31>::ONE,
    );
    assert!(Elem::<Mersenne31>::from_raw(p31) < Elem::<Mersenne31>::ONE);
    sorts_by_value(
        [
            Elem::<Mersenne31>::from_raw(p31 + 2),
            Elem::<Mersenne31>::ZERO,
            Elem::<Mersenne31>::ONE,
            Elem::<Mersenne31>::from_raw(3),
        ],
        [
            Elem::<Mersenne31>::ZERO,
            Elem::<Mersenne31>::ONE,
            Elem::<Mersenne31>::from_raw(2),
            Elem::<Mersenne31>::from_raw(3),
        ],
    );

    let p = GLD_CHARACTERISTIC;
    assert_same_value(Elem::<Goldilocks>::from_raw(p), Elem::<Goldilocks>::ZERO);
    assert_same_value(Elem::<Goldilocks>::from_raw(p + 1), Elem::<Goldilocks>::ONE);
    assert_same_value(
        Elem::<Goldilocks>::from_raw(u64::MAX),
        Elem::<Goldilocks>::from_raw(0xFFFF_FFFE),
    );
    assert!(Elem::<Goldilocks>::from_raw(p) < Elem::<Goldilocks>::ONE);
    sorts_by_value(
        [
            Elem::<Goldilocks>::from_raw(p + 2),
            Elem::<Goldilocks>::ZERO,
            Elem::<Goldilocks>::ONE,
            Elem::<Goldilocks>::from_raw(3),
        ],
        [
            Elem::<Goldilocks>::ZERO,
            Elem::<Goldilocks>::ONE,
            Elem::<Goldilocks>::from_raw(2),
            Elem::<Goldilocks>::from_raw(3),
        ],
    );
}

#[test]
fn qm31_equivalent_representatives_are_one_value() {
    let p = u32::try_from(M31_CHARACTERISTIC).expect("the Mersenne31 characteristic fits its lane");
    assert_same_value(
        Elem::<QuadMersenne31>::from_raw([p, 0]),
        Elem::<QuadMersenne31>::ZERO,
    );
    assert_same_value(
        Elem::<QuadMersenne31>::from_raw([0x8000_0000, 0x8000_0000]),
        Elem::<QuadMersenne31>::from_raw([1, 1]),
    );
    assert_same_value(
        Elem::<QuadMersenne31>::from_raw([1, p + 5]),
        Elem::<QuadMersenne31>::from_raw([1, 5]),
    );
    assert_same_value(
        Elem::<QuadMersenne31>::from_raw([0xFFFF_FFFF, 2]),
        Elem::<QuadMersenne31>::from_raw([1, 2]),
    );
    // Lexicographic order over canonical limbs.
    let i = Elem::<QuadMersenne31>::I;
    assert!(Elem::<QuadMersenne31>::ZERO < i);
    assert!(i < Elem::<QuadMersenne31>::ONE);
    assert!(Elem::<QuadMersenne31>::ONE < Elem::<QuadMersenne31>::ONE.add(i));
    assert_eq!(Elem::<QuadMersenne31>::from_raw([p, 1]), i);
    assert!(Elem::<QuadMersenne31>::from_raw([p, 1]) < Elem::<QuadMersenne31>::ONE);
}
