//! Scalar field axioms and cross-backend algebra checks.
//!
//! The independent oracle for GF(2^8) is shift-and-XOR; every tower oracle
//! uses schoolbook expansion over its already-tested base field, so Karatsuba
//! reduction bugs remain visible rather than self-consistent.

use core::hash::{Hash, Hasher};
use core::iter::{Product, Sum};
use core::ops::{Add, Div, Mul, Neg, Sub};
use fgf::binary::{
    Aes8, BinaryField, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1, Rijndael16, Rijndael32,
    Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem as _, HasGenerator, Integer, Nat, Uint};

fgf::field! {
    /// Data Matrix polynomial field.
    pub Poly12D = binary(0x12D, name = "GF(2^8)/0x12D", generator = 0x02);
    /// CCSDS Reed-Solomon polynomial field.
    pub Poly187 = binary(0x187, name = "GF(2^8)/0x187", generator = 0x02);
    /// Degree-2 polynomial reference.
    pub Poly7 = binary(0x7, generator = 0x02);
    /// Degree-4 polynomial references.
    pub Poly13 = binary(0x13, generator = 0x02);
    pub Poly19 = binary(0x19, generator = 0x02);
    pub Poly1F = binary(0x1F, generator = 0x03);
    /// Normal-basis fields.
    pub Norm2 = binary(0x7, basis = normal(2), generator = 0x02);
    pub Norm4 = binary(0x13, basis = normal(8), generator = 0x02);
    pub Norm8Aes = binary(0x11B, basis = normal(0x20), generator = 0x03);
    pub Norm8Rs = binary(0x11D, basis = normal(0x20), generator = 0x02);
    /// Cantor-basis fields.
    pub Cant2 = binary(0x7, basis = cantor(2), generator = 0x02);
    pub Cant4 = binary(0x13, basis = cantor(8), generator = 0x02);
    pub Cant8Aes = binary(0x11B, basis = cantor(0x20), generator = 0x03);
    pub Cant8Rs = binary(0x11D, basis = cantor(0x20), generator = 0x02);
    /// Odd prime field GF(7).
    pub Seven = prime(7, generator = 3);
}

type Gf16 = Rijndael16;
type Gf32 = Rijndael32;
type Gf64 = Rijndael64;
type FanPaar8Field = FanPaar8;
type FanPaar16Field = FanPaar16;
type FanPaar32Field = FanPaar32;
type FanPaar64Field = FanPaar64;

fn nat_u128(n: Nat<'_>) -> u128 {
    u128::from(n.limb(0)) | (u128::from(n.limb(1)) << 64)
}

/// The Mersenne31 characteristic.
const M31_CHARACTERISTIC: u64 = Mersenne31::CHARACTERISTIC.limb(0);

/// The Goldilocks characteristic.
const GLD_CHARACTERISTIC: u64 = Goldilocks::CHARACTERISTIC.limb(0);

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
        assert_eq!(<$field as FieldBuffer>::BYTES * 8, <$field as Field>::DEGREE as usize);
        assert_eq!(nat_u128(<$field as Field>::ORDER), 1u128 << <$field as Field>::DEGREE);
    })+};
}

fn sample_gf16() -> Vec<Elem<Gf16>> {
    let mut values: Vec<Elem<Gf16>> = GF16_B.into_iter().map(Elem::<Gf16>::from_raw).collect();
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..512 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        values.push(Elem::<Gf16>::from_raw((state >> 32) as u16));
    }
    values.push(Elem::<Gf16>::GENERATOR);
    values
}

fn sample_gf32() -> Vec<Elem<Gf32>> {
    let mut values = spray!(Gf32, u32, 0x1234_5678, 1_664_525, 1_013_904_223, 64, GF32_B);
    values.push(Elem::<Gf32>::GENERATOR);
    values
}

fn sample_gf64() -> Vec<Elem<Gf64>> {
    let mut values = spray!(
        Gf64,
        u64,
        0x1234_5678_9abc_def0,
        6_364_136_223_846_793_005,
        1_442_695_040_888_963_407,
        64,
        GF64_B
    );
    values.push(Elem::<Gf64>::GENERATOR);
    values
}

fn sample_m31() -> Vec<Elem<Mersenne31>> {
    let mut values = spray!(
        Mersenne31,
        u32,
        0xDEAD_BEEF,
        1_664_525,
        1_013_904_223,
        64,
        M31_B
    );
    values.push(Elem::<Mersenne31>::GENERATOR);
    values
}

fn sample_gld() -> Vec<Elem<Goldilocks>> {
    let mut values = spray!(
        Goldilocks,
        u64,
        0xCAFE_BABE_1234_5678,
        6_364_136_223_846_793_005,
        1_442_695_040_888_963_407,
        64,
        GLD_B
    );
    values.push(Elem::<Goldilocks>::GENERATOR);
    values
}

fn sample_qm() -> Vec<Elem<QuadMersenne31>> {
    let mut values: Vec<Elem<QuadMersenne31>> = [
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
        values.push(Elem::<QuadMersenne31>::from_raw([
            state,
            state.rotate_left(7),
        ]));
    }
    values
}

struct FnvHasher(u64);

impl FnvHasher {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn hashes_equal<T: Hash>(a: &T, b: &T) -> bool {
    let mut ha = FnvHasher::new();
    let mut hb = FnvHasher::new();
    a.hash(&mut ha);
    b.hash(&mut hb);
    ha.finish() == hb.finish()
}

fn empty_sum_of<E: fgf::FieldElem + Sum>(_seed: E) -> E {
    core::iter::empty::<E>().sum()
}
fn empty_product_of<E: fgf::FieldElem + Product>(_seed: E) -> E {
    core::iter::empty::<E>().product()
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
    core::iter::empty::<&'a E>().sum()
}
fn empty_product_of_ref<'a, E: fgf::FieldElem + Product<&'a E>>(_seed: &'a E) -> E {
    core::iter::empty::<&'a E>().product()
}

/// One aliased pair naming one field value: equal, same hash,
/// `Ordering::Equal`, and indistinguishable inside a `HashSet`.
fn assert_same_value<E: fgf::FieldElem + Ord>(noncanonical: E, canonical: E) {
    use core::cmp::Ordering;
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
    #[cfg(feature = "std")]
    {
        let set: std::collections::HashSet<E> =
            std::collections::HashSet::from([noncanonical, canonical]);
        assert_eq!(
            set.len(),
            1,
            "equivalent representatives collapse in a HashSet"
        );
    }
}

fn sorts_by_value<E: Ord + core::fmt::Debug>(mut got: [E; 4], want: [E; 4]) {
    got.sort();
    assert_eq!(got, want);
}

/// Embed the integer `n` into the field by double-and-add over `ONE`.
fn embed<F: Field>(mut n: u64) -> Elem<F> {
    let mut term = Elem::<F>::ONE;
    let mut total = Elem::<F>::ZERO;
    while n != 0 {
        if n & 1 != 0 {
            total += term;
        }
        term = term + term;
        n >>= 1;
    }
    total
}

/// Every `FieldElem`/`Field` surface reachable from generic code: the trait's
/// arithmetic (including operator overloads), the total zero conventions,
/// `Debug`/`Hash`/`Default`, and the byte codec.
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

        assert_eq!(a + zero, a, "a + 0");
        assert_eq!(a - zero, a, "a - 0");
        let copy = a;
        assert_eq!(a - copy, zero, "a - a");
        assert_eq!(a + (-a), zero, "a + (-a)");
        assert_eq!(a * one, a, "a * 1");
        assert_eq!(a * zero, zero, "a * 0");
        assert_eq!(a.square(), a * a, "square");
        assert_eq!(a.pow(0), one, "a^0");
        assert_eq!(a.pow(1), a, "a^1");
        assert_eq!(a.pow(3), a * a * a, "a^3");
        assert_eq!(zero.pow(7), zero, "0^7");
        assert_eq!(a.inv() * a, if a.is_zero() { zero } else { one }, "inv");
        assert_eq!(a / copy, if a.is_zero() { zero } else { one }, "a / a");
        assert_eq!(a / zero, zero, "a / 0");
        assert_eq!(zero / a, zero, "0 / a");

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

fn exercise_generator<F: HasGenerator>() {
    assert!(!Elem::<F>::GENERATOR.is_zero());
}

/// The per-concrete-type surfaces generic code cannot reach: `core::ops`
/// overloads and the `Sum`/`Product` folds.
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

/// Instantiate the whole trait/operator surface for one field.
macro_rules! surface {
    ($field:ty, $samples:expr) => {{
        let samples: Vec<_> = $samples;
        exercise_surface::<$field>(&samples);
        exercise_generator::<$field>();
        exercise_operators!(samples);
    }};
}

/// Every element of a flat `GF(2^8)` field, in ascending raw order.
fn all_gf8_elems<F: BinaryField<Raw = u8>>() -> impl Iterator<Item = Elem<F>> {
    (0..=u8::MAX).map(Elem::<F>::from_raw)
}

/// Independent shift-and-XOR GF(2^8) multiply over a reduction polynomial.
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

/// GF(2^8) inverse oracle: `a^254` by square-and-multiply, MSB first, with
/// `inv(0) == 0`.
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

/// Exhaustive table products, Fermat inverses, ring axioms, and `pow` against
/// shift-and-XOR oracles for one flat GF(2^8) field.
fn oracle_laws<F: BinaryField<Raw = u8>>(poly: u128) {
    for a in all_gf8_elems::<F>() {
        for b in all_gf8_elems::<F>() {
            assert_eq!(
                a * b,
                Elem::<F>::from_raw(xtime_mul(a.to_raw(), b.to_raw(), poly)),
                "table and xtime disagree on {a:?} * {b:?}"
            );
        }
    }
    assert_eq!(
        xtime_inv(Elem::<F>::ZERO.to_raw(), poly),
        0,
        "inv_xtime(0) must be 0"
    );
    assert_eq!(Elem::<F>::ZERO.inv(), Elem::<F>::ZERO, "inv(0) must be 0");
    for a in all_gf8_elems::<F>().skip(1) {
        assert_eq!(
            a.inv().to_raw(),
            xtime_inv(a.to_raw(), poly),
            "inverse backends disagree on {a:?}"
        );
        assert_eq!(a * a.inv(), Elem::<F>::ONE, "{a:?} * inv({a:?}) != 1");
        let copy = a;
        assert_eq!(a / copy, Elem::<F>::ONE, "{a:?} / {a:?} != 1");
    }
    let sample: Vec<_> = all_gf8_elems::<F>().step_by(7).collect();
    for &a in &sample {
        assert_eq!(a + Elem::<F>::ZERO, a);
        assert_eq!(a * Elem::<F>::ONE, a);
        assert_eq!(a * Elem::<F>::ZERO, Elem::<F>::ZERO);
        assert_eq!(a + a, Elem::<F>::ZERO, "characteristic two");
        let copy = a;
        assert_eq!(a - copy, Elem::<F>::ZERO);
        for &b in &sample {
            assert_eq!(a + b, b + a, "addition commutes");
            assert_eq!(a * b, b * a, "multiplication commutes");
            for &c in &sample {
                assert_eq!((a + b) + c, a + (b + c), "addition associates");
                assert_eq!((a * b) * c, a * (b * c), "multiplication associates");
                assert_eq!(a * (b + c), (a * b) + (a * c), "multiplication distributes");
            }
        }
    }
    for a in all_gf8_elems::<F>().step_by(11) {
        let mut expected = Elem::<F>::ONE;
        for exponent in 0..20u64 {
            assert_eq!(a.pow(exponent), expected, "{a:?}^{exponent}");
            expected *= a;
        }
    }
}

fn generator_has_full_order<F: BinaryField<Raw = u8> + HasGenerator>(_poly: u128) {
    let mut seen = [false; 256];
    let mut value = Elem::<F>::ONE;
    for step in 0..255u32 {
        assert!(
            !seen[value.to_raw() as usize],
            "generator repeats at step {step}"
        );
        seen[value.to_raw() as usize] = true;
        value *= Elem::<F>::GENERATOR;
    }
    assert_eq!(value, Elem::<F>::ONE, "generator order is not 255");
    assert!(
        seen.iter().skip(1).all(|&hit| hit),
        "orbit misses an element"
    );
}

/// Run one scalar law on every flat GF(2^8) field.
macro_rules! every_gf8_field {
    ($law:ident) => {
        $law::<Aes8>(0x11B);
        $law::<Rs8>(0x11D);
        $law::<Poly12D>(0x12D);
        $law::<Poly187>(0x187);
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
    assert_eq!(Aes8::NAME, "GF(2^8)/0x11B");
    assert_eq!(Rs8::NAME, "GF(2^8)/0x11D");
    assert_eq!(Poly12D::NAME, "GF(2^8)/0x12D");
    assert_eq!(Poly187::NAME, "GF(2^8)/0x187");
}

#[test]
fn gf8_fields_are_pairwise_distinct() {
    fn disagreement_count<P: BinaryField<Raw = u8>, Q: BinaryField<Raw = u8>>() -> usize {
        (0u16..=255)
            .flat_map(|a| (0u16..=255).map(move |b| (a as u8, b as u8)))
            .filter(|&(a, b)| {
                (Elem::<P>::from_raw(a) * Elem::<P>::from_raw(b)).to_raw()
                    != (Elem::<Q>::from_raw(a) * Elem::<Q>::from_raw(b)).to_raw()
            })
            .count()
    }
    assert_eq!(
        disagreement_count::<Aes8, Rs8>(),
        63_232,
        "0x11B and 0x11D must differ on most products"
    );
    assert_ne!(disagreement_count::<Aes8, Poly12D>(), 0);
    assert_ne!(disagreement_count::<Aes8, Poly187>(), 0);
    assert_ne!(disagreement_count::<Rs8, Poly12D>(), 0);
    assert_ne!(disagreement_count::<Rs8, Poly187>(), 0);
    assert_ne!(disagreement_count::<Poly12D, Poly187>(), 0);
}

/// Independent shift-and-reduce multiply under a degree-`n` polynomial.
fn small_mul(poly: u128, n: u32, a: u8, b: u8) -> u8 {
    let mut acc: u16 = 0;
    for i in 0..n {
        if (b >> i) & 1 == 1 {
            acc ^= u16::from(a) << i;
        }
    }
    for k in (n..2 * n).rev() {
        if (acc >> k) & 1 == 1 {
            acc ^= (poly as u16) << (k - n);
        }
    }
    acc as u8
}

macro_rules! small_poly_field {
    ($field:ty, $poly:expr, $n:literal, $mask:literal, [$($factor:literal),+]) => {{
        for a in 0..=$mask {
            for b in 0..=$mask {
                assert_eq!(
                    Elem::<$field>::from_raw(a)
                        .mul(Elem::<$field>::from_raw(b))
                        .to_raw(),
                    small_mul($poly, $n, a, b),
                    "{a:#x} * {b:#x} under {:#x}",
                    $poly
                );
            }
        }
        for a in 0..=$mask {
            let elem = Elem::<$field>::from_raw(a);
            if a != 0 {
                assert_eq!(elem.mul(elem.inv()), Elem::<$field>::ONE, "inverse of {a:#x}");
            } else {
                assert_eq!(elem.inv(), elem, "inv(0) == 0");
            }
        }
        let order = (1u64 << $n) - 1;
        let generator = Elem::<$field>::GENERATOR;
        assert_eq!(generator.pow(order), Elem::<$field>::ONE);
        for factor in [$($factor),+] {
            assert_ne!(generator.pow(order / factor), Elem::<$field>::ONE, "cofactor {factor}");
        }
    }};
}

#[test]
fn small_polynomial_products_match_shift_and_xor() {
    small_poly_field!(Poly7, 0x7, 2, 0x3, [3]);
    small_poly_field!(Poly13, 0x13, 4, 0xF, [3, 5]);
    small_poly_field!(Poly19, 0x19, 4, 0xF, [3, 5]);
    small_poly_field!(Poly1F, 0x1F, 4, 0xF, [3, 5]);
}

fn normal_columns(poly: u128, n: u32, e: u8) -> [u8; 8] {
    let mut columns = [0u8; 8];
    let mut power = e;
    for column in columns.iter_mut().take(n as usize) {
        *column = power;
        power = small_mul(poly, n, power, power);
    }
    columns
}

fn cantor_columns(poly: u128, n: u32, seed: u8) -> [u8; 8] {
    let mut chain = [0u8; 8];
    chain[n as usize - 1] = seed;
    for i in (0..n as usize - 1).rev() {
        let top = chain[i + 1];
        chain[i] = small_mul(poly, n, top, top) ^ top;
    }
    chain
}

fn apply_columns(columns: [u8; 8], word: u64) -> u64 {
    let mut image = 0u64;
    for (i, &column) in columns.iter().enumerate() {
        if (word >> i) & 1 == 1 {
            image ^= u64::from(column);
        }
    }
    image
}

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
        let order = (1u64 << $n) - 1;
        let generator = Elem::<$field>::GENERATOR;
        assert_eq!(generator.pow(order), Elem::<$field>::ONE);
        for factor in [3u64, 5, 17] {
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
    basis_field!(Norm2, 0x7, 2, normal_columns(0x7, 2, 2), 0x3);
    basis_field!(Norm4, 0x13, 4, normal_columns(0x13, 4, 8), 0xF);
    basis_field!(Norm8Aes, 0x11B, 8, normal_columns(0x11B, 8, 0x20), 0xFF);
    basis_field!(Norm8Rs, 0x11D, 8, normal_columns(0x11D, 8, 0x20), 0xFF);
}

#[test]
fn cantor_forward_coordinates_match_the_independent_chain() {
    basis_field!(Cant2, 0x7, 2, cantor_columns(0x7, 2, 2), 0x1);
    basis_field!(Cant4, 0x13, 4, cantor_columns(0x13, 4, 8), 0x1);
    basis_field!(Cant8Aes, 0x11B, 8, cantor_columns(0x11B, 8, 0x20), 0x1);
    basis_field!(Cant8Rs, 0x11D, 8, cantor_columns(0x11D, 8, 0x20), 0x1);
}

#[test]
fn binary_coordinates_round_trip_and_reject_excess_bits() {
    macro_rules! round_trip {
        ($field:ty, $valid:literal, [$($bad:expr),+]) => {{
            assert_eq!(
                Elem::<$field>::from_index($valid as u64)
                    .expect("valid word")
                    .to_index()
                    .as_nat()
                    .limb(0),
                $valid
            );
            $(assert!(Elem::<$field>::from_index($bad as u64).is_err(), "excess bits {:#x} must be rejected", $bad);)+
        }};
    }
    round_trip!(Gf1, 1, [2, 0xFF, u64::MAX]);
    round_trip!(Poly7, 3, [4, 0xFF, u64::MAX]);
    round_trip!(Norm2, 3, [4, 0xFF, u64::MAX]);
    round_trip!(Cant2, 3, [4, 0xFF, u64::MAX]);
    round_trip!(Poly13, 0xF, [0x10, 0xFF, u64::MAX]);
    round_trip!(Norm4, 0xF, [0x10, 0xFF, u64::MAX]);
    round_trip!(Cant4, 0xF, [0x10, 0xFF, u64::MAX]);
    round_trip!(Aes8, 0xFF, [0x100, 0xFFFF, u64::MAX]);
    round_trip!(Norm8Aes, 0xFF, [0x100, 0xFFFF, u64::MAX]);
    round_trip!(Cant8Aes, 0xFF, [0x100, 0xFFFF, u64::MAX]);
    round_trip!(Gf16, 0xFFFF, [0x1_0000, u64::MAX]);
}

/// Schoolbook `(a + b*u)(c + d*u)` reduced by `u^2 = u + DELTA`, over the
/// GF(2^8) shift-and-XOR multiply.
fn gf16_mul_oracle(x: Elem<Gf16>, y: Elem<Gf16>) -> Elem<Gf16> {
    let [a, b] = x.to_components();
    let [c, d] = y.to_components();
    let xt = |p: Elem<Aes8>, q: Elem<Aes8>| {
        Elem::<Aes8>::from_raw(xtime_mul(p.to_raw(), q.to_raw(), 0x11B))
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

    // Zero extension component embeds GF(2^8).
    for a in all_gf8_elems::<Aes8>().step_by(5) {
        for b in all_gf8_elems::<Aes8>().step_by(7) {
            let lifted =
                Elem::<Gf16>::from_components([a, b]).mul(Elem::<Gf16>::from_components([
                    Elem::<Aes8>::from_raw(0),
                    Elem::<Aes8>::from_raw(0),
                ]));
            assert_eq!(lifted, Elem::<Gf16>::ZERO);
            let x = Elem::<Gf16>::from_components([a, Elem::<Aes8>::from_raw(0)]);
            let y = Elem::<Gf16>::from_components([b, Elem::<Aes8>::from_raw(0)]);
            assert_eq!(
                x.mul(y),
                Elem::<Gf16>::from_components([a.mul(b), Elem::<Aes8>::from_raw(0)]),
            );
        }
    }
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

/// Square, additive order two, inverse round trip, schoolbook differential,
/// association, and distribution over one tower field.
macro_rules! tower_arithmetic {
    ($field:ty, $samples:expr, $oracle:expr) => {{
        let sample = $samples;
        for (i, &a) in sample.iter().enumerate() {
            assert_eq!(a.square(), a.mul(a), "square({a:?})");
            assert_eq!(a.add(a), Elem::<$field>::ZERO);
            if a != Elem::<$field>::ZERO {
                assert_eq!(a.mul(a.inv()), Elem::<$field>::ONE, "inverse({a:?})");
                assert_eq!(a.div(a), Elem::<$field>::ONE);
            }
            assert_eq!(a.div(Elem::<$field>::ZERO), Elem::<$field>::ZERO);
            let b = sample[(i * 7 + 3) % sample.len()];
            let c = sample[(i * 13 + 5) % sample.len()];
            assert_eq!(a.mul(b), $oracle(a, b), "{a:?} * {b:?}");
            assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
            assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
        }
        assert_eq!(Elem::<$field>::ZERO.inv(), Elem::<$field>::ZERO);
    }};
}

#[test]
fn wide_tower_arithmetic_matches_the_schoolbook_oracle() {
    tower_arithmetic!(Gf32, sample_gf32(), gf32_mul_oracle);
    tower_arithmetic!(Gf64, sample_gf64(), gf64_mul_oracle);
}

/// Every published generator has exactly the announced multiplicative order.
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
    generator_order!(FanPaar32Field, u64::from(u32::MAX), [3, 5, 17, 257, 65_537]);
    generator_order!(
        FanPaar64Field,
        u64::MAX,
        [3, 5, 17, 257, 641, 65_537, 6_700_417]
    );
    generator_order!(Gf16, 65_535, [3, 5, 17, 257]);
    generator_order!(Gf32, u64::from(u32::MAX), [3, 5, 17, 257, 65_537]);
    generator_order!(Gf64, u64::MAX, [3, 5, 17, 257, 641, 65_537, 6_700_417]);
    generator_order!(Mersenne31, 0x7FFF_FFFEu64, [2, 3, 7, 11, 31, 151, 331]);
    generator_order!(
        Goldilocks,
        0xFFFF_FFFF_0000_0000u64,
        [2, 3, 5, 17, 257, 65_537]
    );
    generator_order!(
        QuadMersenne31,
        0x3FFF_FFFF_0000_0000u64,
        [2, 3, 7, 11, 31, 151, 331]
    );
}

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

macro_rules! prime_differential {
    ($field:ty, $mul:expr, $add:expr, $sub:expr, $modulus:expr, $raws:expr) => {{
        let sample = $raws;
        for (i, &a) in sample.iter().enumerate() {
            assert!(a.to_raw() < $modulus, "stored sample must be canonical");
            let b = sample[(i * 7 + 3) % sample.len()];
            let c = sample[(i * 13 + 5) % sample.len()];
            assert!(a.mul(b).to_raw() < $modulus, "mul canonical");
            assert!(a.add(b).to_raw() < $modulus, "add canonical");
            assert!(a.sub(b).to_raw() < $modulus, "sub canonical");
            assert!(a.neg().to_raw() < $modulus, "neg canonical");
            assert_eq!(a.mul(b), $mul(a, b), "mul differential");
            assert_eq!(a.add(b), $add(a, b), "add differential");
            assert_eq!(a.sub(b), $sub(a, b), "sub differential");
            assert_eq!(a.add(a.neg()), Elem::<$field>::ZERO);
            assert_eq!(a.neg().neg(), a);
            assert_eq!(a.sub(b), a.add(b.neg()));
            assert_eq!(a.add(b), b.add(a));
            assert_eq!(a.mul(b), b.mul(a));
            assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
            assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
            assert_eq!(a.square(), a.mul(a));
            assert_eq!(a.div(Elem::<$field>::ZERO), Elem::<$field>::ZERO);
            if a != Elem::<$field>::ZERO {
                assert_eq!(a.mul(a.inv()), Elem::<$field>::ONE);
                assert_eq!(a.div(a), Elem::<$field>::ONE);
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
        sample_m31()
    );
    let m31_aliases: Vec<_> = [
        0x7FFF_FFFFu32,
        0x8000_0000,
        0xFFFF_FFFF,
        0xC000_0000,
        0xBFFF_FFFE,
    ]
    .into_iter()
    .map(Elem::<Mersenne31>::from_raw)
    .collect();
    prime_differential!(
        Mersenne31,
        m31_mul_oracle,
        m31_add_oracle,
        m31_sub_oracle,
        0x7FFF_FFFFu32,
        m31_aliases
    );

    prime_differential!(
        Goldilocks,
        gld_mul_oracle,
        gld_add_oracle,
        gld_sub_oracle,
        GLD_CHARACTERISTIC,
        sample_gld()
    );
    let gld_aliases: Vec<_> = [
        GLD_CHARACTERISTIC,
        GLD_CHARACTERISTIC + 1,
        u64::MAX,
        0xFFFF_FFFF_8000_0000,
    ]
    .into_iter()
    .map(Elem::<Goldilocks>::from_raw)
    .collect();
    prime_differential!(
        Goldilocks,
        gld_mul_oracle,
        gld_add_oracle,
        gld_sub_oracle,
        GLD_CHARACTERISTIC,
        gld_aliases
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

fn qm_mul_oracle(x: Elem<QuadMersenne31>, y: Elem<QuadMersenne31>) -> Elem<QuadMersenne31> {
    let [xr, xi] = x.to_raw();
    let [yr, yi] = y.to_raw();
    let (ar, ai) = (xr as u128 % M31_P, xi as u128 % M31_P);
    let (br, bi) = (yr as u128 % M31_P, yi as u128 % M31_P);
    let re = (ar * br + M31_P * M31_P - ai * bi) % M31_P;
    let im = (ar * bi + ai * br) % M31_P;
    Elem::<QuadMersenne31>::from_raw([re as u32, im as u32])
}

fn qm_add_oracle(x: Elem<QuadMersenne31>, y: Elem<QuadMersenne31>) -> Elem<QuadMersenne31> {
    let [xr, xi] = x.to_raw();
    let [yr, yi] = y.to_raw();
    let re = (xr as u128 % M31_P + yr as u128 % M31_P) % M31_P;
    let im = (xi as u128 % M31_P + yi as u128 % M31_P) % M31_P;
    Elem::<QuadMersenne31>::from_raw([re as u32, im as u32])
}

fn qm_sub_oracle(x: Elem<QuadMersenne31>, y: Elem<QuadMersenne31>) -> Elem<QuadMersenne31> {
    let [xr, xi] = x.to_raw();
    let [yr, yi] = y.to_raw();
    let re = (xr as u128 % M31_P + M31_P - yr as u128 % M31_P) % M31_P;
    let im = (xi as u128 % M31_P + M31_P - yi as u128 % M31_P) % M31_P;
    Elem::<QuadMersenne31>::from_raw([re as u32, im as u32])
}

#[test]
fn qm31_known_answer_products() {
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([0, 1]).square(),
        Elem::<QuadMersenne31>::from_raw([0x7FFF_FFFE, 0])
    );
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([0, 1]).mul(Elem::<QuadMersenne31>::from_raw([0, 1])),
        Elem::<QuadMersenne31>::from_raw([0x7FFF_FFFE, 0])
    );
    let a_sq = Elem::<Mersenne31>::from_raw(0x71C7_1C71);
    let two_a_sq = a_sq.add(a_sq).to_raw();
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([0x5555_5555, 0x5555_5555]).square(),
        Elem::<QuadMersenne31>::from_raw([0, two_a_sq])
    );
    let x = Elem::<QuadMersenne31>::from_raw([0x1234_5678, 0x9abc_def0 % 0x7FFF_FFFF]);
    assert_eq!(x.mul(x.inv()), Elem::<QuadMersenne31>::ONE);
    assert_eq!(
        Elem::<QuadMersenne31>::ZERO.inv(),
        Elem::<QuadMersenne31>::ZERO
    );
}

#[test]
fn qm31_field_axioms_and_raw_totals() {
    let mut sample = sample_qm();
    for &(ra, rai) in &[
        (0x7FFF_FFFFu32, 0x8000_0000),
        (0xFFFF_FFFF, 0xC000_0000),
        (0xBFFF_FFFE, 0xFFFF_FFFF),
    ] {
        sample.push(Elem::<QuadMersenne31>::from_raw([ra, rai]));
    }
    for (i, &a) in sample.iter().enumerate() {
        let b = sample[(i * 7 + 3) % sample.len()];
        let c = sample[(i * 13 + 5) % sample.len()];
        let m = a.mul(b);
        assert!(m.to_raw()[0] < 0x7FFF_FFFF && m.to_raw()[1] < 0x7FFF_FFFF);
        let s = a.add(b);
        assert!(s.to_raw()[0] < 0x7FFF_FFFF && s.to_raw()[1] < 0x7FFF_FFFF);
        let d = a.sub(b);
        assert!(d.to_raw()[0] < 0x7FFF_FFFF && d.to_raw()[1] < 0x7FFF_FFFF);
        let g = a.neg();
        assert!(g.to_raw()[0] < 0x7FFF_FFFF && g.to_raw()[1] < 0x7FFF_FFFF);
        assert_eq!(a.mul(b), qm_mul_oracle(a, b));
        assert_eq!(a.add(b), qm_add_oracle(a, b));
        assert_eq!(a.sub(b), qm_sub_oracle(a, b));
        assert_eq!(a.add(a.neg()), Elem::<QuadMersenne31>::ZERO);
        assert_eq!(a.neg().neg(), a);
        assert_eq!(a.sub(b), a.add(b.neg()));
        assert_eq!(a.add(b), b.add(a));
        assert_eq!(a.mul(b), b.mul(a));
        assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
        assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
        assert_eq!(a.square(), a.mul(a));
        assert_eq!(
            a.div(Elem::<QuadMersenne31>::ZERO),
            Elem::<QuadMersenne31>::ZERO
        );
        if a != Elem::<QuadMersenne31>::ZERO {
            assert_eq!(a.mul(a.inv()), Elem::<QuadMersenne31>::ONE);
            assert_eq!(a.div(a), Elem::<QuadMersenne31>::ONE);
        }
        let [ar, ai] = a.to_raw();
        assert_eq!(
            a.norm(),
            Elem::<Mersenne31>::from_raw(ar)
                .mul(Elem::<Mersenne31>::from_raw(ar))
                .add(Elem::<Mersenne31>::from_raw(ai).mul(Elem::<Mersenne31>::from_raw(ai)))
        );
    }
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
    le_round_trip!(Aes8, all_gf8_elems::<Aes8>());
    le_round_trip!(Gf16, sample_gf16());
    le_round_trip!(Gf32, sample_gf32());
    le_round_trip!(Gf64, sample_gf64());
    le_round_trip!(Mersenne31, sample_m31());
    le_round_trip!(Goldilocks, sample_gld());

    macro_rules! check_fan_paar_repr {
        ($field:ty, $elem:expr, $bytes:literal) => {{
            let value = $elem;
            let mut buffer = [0u8; $bytes];
            <$field>::encode(&mut buffer, value);
            assert_eq!(<$field>::decode(&buffer), value);
            assert_eq!(buffer, value.to_bytes());
        }};
    }
    check_fan_paar_repr!(FanPaar8Field, Elem::<FanPaar8Field>::from_raw(0xa5), 1);
    check_fan_paar_repr!(FanPaar16Field, Elem::<FanPaar16Field>::from_raw(0xa55a), 2);
    check_fan_paar_repr!(
        FanPaar32Field,
        Elem::<FanPaar32Field>::from_raw(0xa55a_1234),
        4
    );
    check_fan_paar_repr!(
        FanPaar64Field,
        Elem::<FanPaar64Field>::from_raw(0xa55a_1234_dead_beef),
        8
    );
}

#[test]
fn field_constants_are_consistent() {
    binary_order_is_a_power_of_two!(Aes8, Gf16, Gf32, Gf64);
    assert_eq!(<Mersenne31 as FieldBuffer>::BYTES, 4);
    assert_eq!(nat_u128(Mersenne31::ORDER), 0x7FFF_FFFF);
    assert_eq!(<QuadMersenne31 as FieldBuffer>::BYTES, 8);
    assert_eq!(nat_u128(QuadMersenne31::ORDER), 0x3FFF_FFFF_0000_0001);
    assert_eq!(<Goldilocks as FieldBuffer>::BYTES, 8);
    assert_eq!(nat_u128(Goldilocks::ORDER), 0xFFFF_FFFF_0000_0001);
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
}

#[test]
fn field_characteristic_is_not_derived_from_order() {
    fn characteristic<F: Field>() -> u64 {
        F::CHARACTERISTIC.limb(0)
    }
    for c in [
        characteristic::<Aes8>(),
        characteristic::<Rs8>(),
        characteristic::<Gf16>(),
        characteristic::<Gf32>(),
        characteristic::<Gf64>(),
        characteristic::<FanPaar8Field>(),
        characteristic::<FanPaar16Field>(),
        characteristic::<FanPaar32Field>(),
        characteristic::<FanPaar64Field>(),
    ] {
        assert_eq!(c, 2);
    }
    assert_eq!(
        u128::from(characteristic::<Mersenne31>()),
        nat_u128(Mersenne31::ORDER)
    );
    assert_eq!(
        u128::from(characteristic::<Goldilocks>()),
        nat_u128(Goldilocks::ORDER)
    );
    assert_eq!(
        characteristic::<QuadMersenne31>(),
        characteristic::<Mersenne31>()
    );
    let base = u128::from(characteristic::<QuadMersenne31>());
    assert_ne!(base, nat_u128(QuadMersenne31::ORDER));
    assert_eq!(base * base, nat_u128(QuadMersenne31::ORDER));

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
    use core::fmt::{self, Write};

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
        Elem<Poly12D>,
        Elem<Poly187>,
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
    fn surface8<F: BinaryField<Raw = u8> + FieldBuffer + HasGenerator>(_poly: u128) {
        surface!(F, all_gf8_elems::<F>().step_by(97).collect::<Vec<_>>());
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

#[test]
fn inherent_conversion_helpers_round_trip() {
    fn gf8_conversions<F: BinaryField<Raw = u8>>(_poly: u128) {
        for a in all_gf8_elems::<F>().step_by(53) {
            assert_eq!(Elem::<F>::from_raw(a.to_raw()), a);
            let mut bytes = [0u8; 1];
            bytes[0] = a.to_raw();
            assert_eq!(Elem::<F>::from_raw(bytes[0]), a);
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
        assert!(u64::from(a.to_raw()) < M31_CHARACTERISTIC);
        assert_eq!(Elem::<Mersenne31>::from_raw(a.to_raw()), a);
        assert_eq!(Elem::<Mersenne31>::from_bytes(a.to_bytes()), a);
    }
    for a in sample_gld().into_iter().step_by(7) {
        assert!(a.to_raw() < GLD_CHARACTERISTIC);
        assert_eq!(Elem::<Goldilocks>::from_raw(a.to_raw()), a);
        assert_eq!(Elem::<Goldilocks>::from_bytes(a.to_bytes()), a);
    }

    for a in sample_qm().into_iter().step_by(7) {
        assert_eq!(Elem::<QuadMersenne31>::from_raw(a.to_raw()), a);
        assert_eq!(Elem::<QuadMersenne31>::from_bytes(a.to_bytes()), a);
        let [re, im] = a.to_components();
        assert_eq!(Elem::<QuadMersenne31>::from_components([re, im]), a);
        assert_eq!(a.conjugate().conjugate(), a);
        assert_eq!(a.conjugate().norm(), a.norm());
        assert!(a.norm().to_raw() < 0x7FFF_FFFF);
        let [re, im] = a.mul(a.conjugate()).to_components();
        assert_eq!(re.to_raw(), a.norm().to_raw());
        assert_eq!(im.to_raw(), 0);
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
            assert_eq!(a.inv(), a);
            assert_eq!(
                a.div(b).to_raw(),
                if b.to_raw() == 0 { 0 } else { a.to_raw() }
            );
            assert_eq!(a / b, a.div(b));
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
    assert_eq!(Elem::<Gf1>::from_raw(1).canonical(), Elem::<Gf1>::ONE);
    assert_eq!(nat_u128(Gf1::ORDER), 2);
    assert_eq!(<Gf1 as Field>::NAME, "GF(2)");
    assert_eq!(Elem::<Gf1>::GENERATOR, Elem::<Gf1>::ONE);
    assert_eq!(Elem::<Gf1>::ZERO.to_raw(), 0);
    assert_eq!(Elem::<Gf1>::ONE.to_raw(), 1);
    assert_eq!(Elem::<Gf1>::default(), Elem::<Gf1>::ZERO);
    for a in elems {
        assert_eq!(a.pow(0), Elem::<Gf1>::ONE);
        for exponent in [1u64, 2, 3, 63, u64::MAX] {
            assert_eq!(a.pow(exponent), a);
        }
    }
    const _: () = assert!(Elem::<Gf1>::from_raw(1).div(Elem::<Gf1>::ZERO).to_raw() == 0);
    const _: () = assert!(
        Elem::<Gf1>::from_raw(1)
            .const_pow(Nat::from_u64(0))
            .to_raw()
            == 1
    );
}

#[test]
fn gf1_conventions_and_trait_delegation() {
    use core::ops::{Add, Div, Mul, Neg, Sub};

    fn through_trait<E: fgf::FieldElem>(a: E, b: E) {
        let (zero, one) = (E::ZERO, E::ONE);
        assert_eq!(a + zero, a);
        assert_eq!(a - a, zero);
        assert_eq!(a - b, a + (-b));
        assert_eq!(a * one, a);
        assert_eq!(a * zero, zero);
        assert_eq!(a.square(), a);
        assert_eq!(a.pow(0), one);
        assert_eq!(a.pow(5), a);
        assert_eq!(a.inv() * a, if a.is_zero() { zero } else { one });
        assert_eq!(a / zero, zero);
        assert_eq!(a / one, a);
        assert_eq!(a.is_zero(), a == zero);
        assert_eq!(a.is_one(), a == one);
    }

    for &a in &[Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE] {
        for &b in &[Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE] {
            through_trait(a, b);
            assert_eq!(<Elem<Gf1> as Add>::add(a, b), Elem::<Gf1>::add(a, b));
            assert_eq!(<Elem<Gf1> as Sub>::sub(a, b), Elem::<Gf1>::sub(a, b));
            assert_eq!(<Elem<Gf1> as Neg>::neg(a), Elem::<Gf1>::neg(a));
            assert_eq!(<Elem<Gf1> as Mul>::mul(a, b), Elem::<Gf1>::mul(a, b));
            assert_eq!(
                <Elem<Gf1> as fgf::FieldElem>::square(a),
                Elem::<Gf1>::square(a)
            );
            assert_eq!(<Elem<Gf1> as fgf::FieldElem>::inv(a), Elem::<Gf1>::inv(a));
            assert_eq!(<Elem<Gf1> as Div>::div(a, b), Elem::<Gf1>::div(a, b));
            assert_eq!(
                <Elem<Gf1> as fgf::FieldElem>::pow(a, 7),
                Elem::<Gf1>::const_pow(a, Nat::from_u64(7))
            );
            assert_eq!(
                <Elem<Gf1> as fgf::FieldElem>::is_zero(a),
                Elem::<Gf1>::is_zero(a)
            );
            assert_eq!(
                <Elem<Gf1> as fgf::FieldElem>::is_one(a),
                Elem::<Gf1>::is_one(a)
            );
        }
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
    assert_eq!(
        [one, one, one].into_iter().sum::<Elem<Gf1>>(),
        Elem::<Gf1>::ONE
    );
    assert_eq!(
        [one, one].into_iter().product::<Elem<Gf1>>(),
        Elem::<Gf1>::ONE
    );
    assert_eq!(
        [&one, &one].into_iter().sum::<Elem<Gf1>>(),
        Elem::<Gf1>::ZERO
    );
    assert_eq!(
        [&one, &one].into_iter().product::<Elem<Gf1>>(),
        Elem::<Gf1>::ONE
    );
}

#[test]
fn elem_trait_defaults_hold_over_every_residue_element() {
    use core::ops::Neg;
    let samples: Vec<Elem<Seven>> = (0..7u8).map(Elem::<Seven>::from_raw).collect();
    exercise_surface::<Seven>(&samples);
    for &a in &samples {
        assert_eq!(<Elem<Seven> as Neg>::neg(a) + a, Elem::<Seven>::ZERO);
        assert_eq!(<Elem<Seven> as fgf::FieldElem>::square(a), a.mul(a));
        assert_eq!(
            <Elem<Seven> as fgf::FieldElem>::pow(a, 5),
            a.mul(a).mul(a).mul(a).mul(a)
        );
    }
}

#[test]
fn generic_from_raw_agrees_with_inherent_constructors() {
    macro_rules! check_agreement {
        ($($field:ty: [$($raw:expr),+]),+ $(,)?) => {$({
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
    for exponent in [0u64, 1, 2, 3, 7, 255, 1 << 32, u64::MAX] {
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
    let exp = Uint::<2>::from_u128(1u128 << 70);
    assert_eq!(a.pow(&exp), expected, "pow(2^70)");
}

#[test]
fn canonical_equivalents_are_one_value() {
    let p31 =
        u32::try_from(M31_CHARACTERISTIC).expect("the Mersenne31 characteristic fits its lane");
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
    // Presentation-index order (most-significant coordinate first): `ZERO` (0) <
    // `ONE` (1) < `I` (`p`, `[0, 1]`) < `ONE + I` (`p + 1`, `[1, 1]`).
    let i = Elem::<QuadMersenne31>::I;
    assert!(Elem::<QuadMersenne31>::ZERO < Elem::<QuadMersenne31>::ONE);
    assert!(Elem::<QuadMersenne31>::ONE < i);
    assert!(i < Elem::<QuadMersenne31>::ONE.add(i));
    assert_eq!(Elem::<QuadMersenne31>::from_raw([p, 1]), i);
    assert_eq!(
        Elem::<QuadMersenne31>::from_raw([1, p]),
        Elem::<QuadMersenne31>::ONE
    );
    assert!(Elem::<QuadMersenne31>::ONE < Elem::<QuadMersenne31>::from_raw([p, 1]));
}

#[test]
fn gf1_masked_inputs_are_one_value() {
    assert_same_value(Elem::<Gf1>::from_raw(0x02), Elem::<Gf1>::ZERO);
    assert_same_value(Elem::<Gf1>::from_raw(0xFD), Elem::<Gf1>::ONE);
    assert!(Elem::<Gf1>::ZERO < Elem::<Gf1>::ONE);
    let mut bits = [Elem::<Gf1>::from_raw(0x80), Elem::<Gf1>::from_raw(3)];
    bits.sort();
    assert_eq!(bits, [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE]);
}
