//! Generic extension arithmetic against an independent reference.
//!
//! The reference is written inside this file against the defining data
//! alone: elements are flattened prime-subfield coordinate vectors,
//! products are plain schoolbook polynomial multiplication reduced by the
//! defining relation through recursive base multiplication, and inverses
//! are found by brute-force enumeration of the field. Exhaustive sweeps
//! cover every element pair of every row of order at most 625 — odd
//! relations with nonzero middle coefficients, the odd cubic and quartic,
//! and an odd depth-two tower included — and deterministic samples cover
//! the full-width prime rows.

use super::{Base7, Gf49, Gf49Full, Gf343, Sample};
use fgf::binary::{Aes8, FanPaar8, FanPaar16, FanPaar32, Gf1, Rijndael16, Rijndael32};
use fgf::extension::{ExtensionField, QuadMersenne31};
use fgf::maps::Embedding;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldElem, Integer};

fgf::field! {
    /// Residue base at three.
    pub Prime3 = prime(3);
    /// Residue base at five.
    pub Prime5 = prime(5);
    /// Largest `u64` prime.
    pub WidePrime = prime(0xFFFF_FFFF_FFFF_FFC5);
    /// Flat GF(4).
    pub FlatGf4 = binary(7);
    /// Normal-basis GF(4).
    pub Normal4 = binary(7, basis = normal(2));

    /// GF(4) as `t^2 + t + 1` over `Gf1`.
    pub Gf4Row = extension(Gf1, [1, 1]);
    /// GF(8) as `x^3 + x + 1` over `Gf1`.
    pub Gf8Row = extension(Gf1, [1, 1, 0], storage = packed);
    /// Depth-2 GF(64) tower over `Gf8Row`.
    pub Gf64Row = extension(Gf8Row, [[1, 0, 0], [0, 1, 0]], storage = packed);
    /// GF(16) in component storage over `FlatGf4`.
    pub BinaryComponents = extension(FlatGf4, [2, 1], storage = components);
    /// Goldilocks squared as `t^2 - 7`.
    pub GoldilocksSquare = extension(Goldilocks, [0xFFFF_FFFE_FFFF_FFFA, 0]);
    /// Custom GF(p^2) as `t^2 + 1` over Mersenne31.
    pub CustomComplex = extension(Mersenne31, [1, 0]);
    /// Custom GF(p^4) tower over `CustomComplex`.
    pub OverCustom = extension(CustomComplex, [[0x7FFF_FFFD, 0x7FFF_FFFE], 0]);
    /// Largest `u64` prime squared as `t^2 - 2`.
    pub WidePrimeSquare = extension(WidePrime, [0xFFFF_FFFF_FFFF_FFC3, 0]);
    /// GF(125) cubic over `Prime5`.
    pub Gf125 = extension(Prime5, [1, 1, 0]);
    /// GF(625) quartic over `Prime5`.
    pub Gf625 = extension(Prime5, [3, 1, 1, 1]);
    /// GF(9) as `a^2 + 1` over `Prime3`.
    pub Gf9Row = extension(Prime3, [1, 0]);
    /// GF(81) depth-2 tower over `Gf9Row`.
    pub Gf81Row = extension(Gf9Row, [[2, 2], 0]);
    /// GF(16) over normal-basis GF(4).
    pub OverNormal16 = extension(Normal4, [2, 1]);
}

#[allow(dead_code)]
type Gf16Tower = Rijndael16;
type FanPaar16Tower = FanPaar16;

/// One reference field: a prime field, or an extension by a monic
/// relation whose non-leading coefficients are flattened base coordinates,
/// constant term first.
enum Reference {
    /// The prime field of `p`.
    Prime(u64),
    /// The degree-`degree` extension of `base` by `relation`.
    Extension {
        base: Box<Reference>,
        degree: usize,
        relation: Vec<Vec<u64>>,
    },
}

/// The prime field of `p`.
fn prime(p: u64) -> Reference {
    Reference::Prime(p)
}

/// The degree-`degree` extension of `base` by `relation`, constant term
/// first.
fn ext(base: Reference, degree: usize, relation: &[&[u64]]) -> Reference {
    Reference::Extension {
        base: Box::new(base),
        degree,
        relation: relation
            .iter()
            .map(|coefficient| coefficient.to_vec())
            .collect(),
    }
}

impl Reference {
    /// The prime characteristic.
    fn characteristic(&self) -> u64 {
        match self {
            Reference::Prime(p) => *p,
            Reference::Extension { base, .. } => base.characteristic(),
        }
    }

    /// The flattened coordinate count of one element.
    fn words(&self) -> usize {
        match self {
            Reference::Prime(_) => 1,
            Reference::Extension { base, degree, .. } => base.words() * degree,
        }
    }

    /// The element count, `p^words`, at most 625 for every swept row.
    fn order(&self) -> usize {
        let mut order = 1usize;
        for _ in 0..self.words() {
            order *= self.characteristic() as usize;
        }
        order
    }

    /// The one element in flattened coordinates.
    fn one(&self) -> Vec<u64> {
        match self {
            Reference::Prime(_) => vec![1],
            Reference::Extension { base, .. } => {
                let mut one = vec![0u64; self.words()];
                one[..base.words()].copy_from_slice(&base.one());
                one
            }
        }
    }

    /// Coordinatewise sum over the prime field.
    fn add(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let p = u128::from(self.characteristic());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| ((u128::from(x) + u128::from(y)) % p) as u64)
            .collect()
    }

    /// Coordinatewise negation over the prime field.
    fn neg(&self, a: &[u64]) -> Vec<u64> {
        let p = self.characteristic();
        a.iter().map(|&x| if x == 0 { 0 } else { p - x }).collect()
    }

    /// The schoolbook product reduced by the defining relation, through
    /// recursive base multiplication.
    fn mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        match self {
            Reference::Prime(p) => {
                vec![((u128::from(a[0]) * u128::from(b[0])) % u128::from(*p)) as u64]
            }
            Reference::Extension {
                base,
                degree,
                relation,
            } => {
                let words = base.words();
                let mut wide = vec![vec![0u64; words]; 2 * degree - 1];
                for i in 0..*degree {
                    for j in 0..*degree {
                        let product = base.mul(
                            &a[i * words..(i + 1) * words],
                            &b[j * words..(j + 1) * words],
                        );
                        let slot = &mut wide[i + j];
                        *slot = base.add(slot, &product);
                    }
                }
                // `t^degree = -(relation[degree-1] t^(degree-1) + ...)`.
                for k in (*degree..2 * degree - 1).rev() {
                    let top = wide[k].clone();
                    if top.iter().all(|&x| x == 0) {
                        continue;
                    }
                    for (j, coefficient) in relation.iter().enumerate() {
                        let negated = base.neg(&base.mul(&top, coefficient));
                        let slot = &mut wide[k - degree + j];
                        *slot = base.add(slot, &negated);
                    }
                }
                wide.truncate(*degree);
                wide.concat()
            }
        }
    }

    /// The inverse by brute-force enumeration, zero mapping to zero.
    fn inv(&self, a: &[u64]) -> Vec<u64> {
        if a.iter().all(|&x| x == 0) {
            return vec![0; self.words()];
        }
        let one = self.one();
        for index in 1..self.order() {
            let candidate = self.index(index);
            if self.mul(a, &candidate) == one {
                return candidate;
            }
        }
        panic!("the brute-force reference found no inverse");
    }

    /// The element of a flattened coordinate index.
    fn index(&self, mut index: usize) -> Vec<u64> {
        let p = self.characteristic() as usize;
        (0..self.words())
            .map(|_| {
                let digit = index % p;
                index /= p;
                digit as u64
            })
            .collect()
    }
}

/// The flattened prime coordinates of one row, in component order through
/// the base: the format the reference computes in.
trait Coordinates {
    /// Flattened coordinate count of one element.
    const WORDS: usize;
    /// The flattened coordinates of `self`.
    fn coordinates(self) -> Vec<u64>;
    /// The element of flattened coordinates.
    fn element(coordinates: &[u64]) -> Self;
}

macro_rules! leaf_coordinates {
    ($row:ty) => {
        impl Coordinates for Elem<$row> {
            const WORDS: usize = 1;
            fn coordinates(self) -> Vec<u64> {
                vec![
                    self.to_residue()
                        .expect("a degree-one element carries its residue")
                        .as_nat()
                        .limb(0),
                ]
            }
            fn element(coordinates: &[u64]) -> Self {
                Self::from_residue(coordinates[0])
                    .expect("the reference stays below the characteristic")
            }
        }
    };
}

macro_rules! extension_coordinates {
    ($row:ty, $base:ty, $degree:literal) => {
        impl Coordinates for Elem<$row> {
            const WORDS: usize = <Elem<$base> as Coordinates>::WORDS * $degree;
            fn coordinates(self) -> Vec<u64> {
                <$row as ExtensionField<$degree>>::to_components(self)
                    .into_iter()
                    .flat_map(<Elem<$base> as Coordinates>::coordinates)
                    .collect()
            }
            fn element(coordinates: &[u64]) -> Self {
                let words = <Elem<$base> as Coordinates>::WORDS;
                let components: [_; $degree] = (0..$degree)
                    .map(|i| {
                        <Elem<$base> as Coordinates>::element(
                            &coordinates[i * words..(i + 1) * words],
                        )
                    })
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("the component count matches the relative degree");
                <$row as ExtensionField<$degree>>::from_components(components)
            }
        }
    };
}

leaf_coordinates!(Base7);
leaf_coordinates!(Gf1);
leaf_coordinates!(Prime3);
leaf_coordinates!(Prime5);
leaf_coordinates!(Mersenne31);
leaf_coordinates!(Goldilocks);
leaf_coordinates!(WidePrime);

/// The flat GF(4): one coordinate per bit of its byte word.
impl Coordinates for Elem<FlatGf4> {
    const WORDS: usize = 2;
    fn coordinates(self) -> Vec<u64> {
        let word = u64::from(self.to_raw());
        vec![word & 1, word >> 1]
    }
    fn element(coordinates: &[u64]) -> Self {
        FieldElem::from_raw(coordinates[0] as u8 | (coordinates[1] as u8) << 1)
    }
}

/// The normal-basis GF(4): two index bits through the row's own
/// presentation, not the polynomial basis.
impl Coordinates for Elem<Normal4> {
    const WORDS: usize = 2;
    fn coordinates(self) -> Vec<u64> {
        let index = u64::from(self.to_index());
        vec![index & 1, (index >> 1) & 1]
    }
    fn element(coordinates: &[u64]) -> Self {
        FieldElem::from_index(coordinates[0] | (coordinates[1] << 1))
            .expect("the reference stays below the order")
    }
}

extension_coordinates!(Gf49, Base7, 2);
extension_coordinates!(Gf4Row, Gf1, 2);
extension_coordinates!(Gf8Row, Gf1, 3);
extension_coordinates!(Gf64Row, Gf8Row, 2);
extension_coordinates!(BinaryComponents, FlatGf4, 2);
extension_coordinates!(GoldilocksSquare, Goldilocks, 2);
extension_coordinates!(CustomComplex, Mersenne31, 2);
extension_coordinates!(OverCustom, CustomComplex, 2);
extension_coordinates!(WidePrimeSquare, WidePrime, 2);
extension_coordinates!(Gf49Full, Base7, 2);
extension_coordinates!(Gf125, Prime5, 3);
extension_coordinates!(Gf343, Base7, 3);
extension_coordinates!(Gf625, Prime5, 4);
extension_coordinates!(Gf9Row, Prime3, 2);
extension_coordinates!(Gf81Row, Gf9Row, 2);
extension_coordinates!(OverNormal16, Normal4, 2);

/// Every element of a swept row, in flattened coordinate order.
fn every_element<F: Field>() -> Vec<Elem<F>>
where
    Elem<F>: Coordinates,
{
    (0..(<F as Field>::ORDER.limb(0) as usize))
        .map(|index| {
            let mut digits = index as u128;
            let p = u128::from(<F as Field>::CHARACTERISTIC.limb(0));
            let coordinates: Vec<u64> = (0..<Elem<F> as Coordinates>::WORDS)
                .map(|_| {
                    let digit = (digits % p) as u64;
                    digits /= p;
                    digit
                })
                .collect();
            <Elem<F> as Coordinates>::element(&coordinates)
        })
        .collect()
}

/// Checks `f(t) = 0` at the indeterminate against the reference's own
/// relation reduction.
fn relation_at_indeterminate<F: ExtensionField<D>, const D: usize>(
    reference: &Reference,
    label: &str,
) where
    Elem<F>: Coordinates,
{
    let mut components = <F as ExtensionField<D>>::to_components(Elem::<F>::ZERO);
    components[1] = Elem::<<F as ExtensionField<D>>::Base>::ONE;
    let t = <F as ExtensionField<D>>::from_components(components);
    let mut powers = vec![Elem::<F>::ONE, t];
    while powers.len() < D {
        powers.push(powers[powers.len() - 1] * t);
    }
    assert_eq!(
        (powers[D - 1] * t).coordinates(),
        reference.mul(&powers[D - 1].coordinates(), &t.coordinates()),
        "{label}: f(t) = 0",
    );
}

/// Sweep one row exhaustively against `reference`: every product pair,
/// every inverse by brute force, the defining relation at the
/// indeterminate, distributivity, the zero and one laws, and component
/// round trips.
fn sweep<F: ExtensionField<D>, const D: usize>(reference: &Reference)
where
    Elem<F>: Coordinates,
{
    let name = <F as Field>::NAME;
    let elements = every_element::<F>();
    let (zero, one) = (Elem::<F>::ZERO, Elem::<F>::ONE);
    assert_eq!(one.coordinates(), reference.one(), "{name}: one");
    let mut top_components = <F as ExtensionField<D>>::to_components(zero);
    top_components[1] = Elem::<<F as ExtensionField<D>>::Base>::ONE;
    let t = <F as ExtensionField<D>>::from_components(top_components);
    for (index, &a) in elements.iter().enumerate() {
        let a_coordinates = a.coordinates();
        if a == zero {
            assert_eq!(a.inv(), zero);
        } else {
            assert_eq!(a * a.inv(), one, "{name}: a * a^-1");
            assert_eq!(
                a.inv().coordinates(),
                reference.inv(&a_coordinates),
                "{name}: brute-force inverse",
            );
        }
        let components = <F as ExtensionField<D>>::to_components(a);
        assert_eq!(
            <F as ExtensionField<D>>::from_components(components),
            a,
            "{name}: comp",
        );
        assert_eq!(a + zero, a);
        let a_copy = a;
        assert_eq!(a - a_copy, zero);
        assert_eq!(a + (-a), zero);
        assert_eq!(a * one, a);
        for &b in &elements {
            assert_eq!(
                (a * b).coordinates(),
                reference.mul(&a_coordinates, &b.coordinates()),
                "{name}: product of {index}",
            );
            assert_eq!(a * b, b * a, "{name}: commutativity");
        }
        assert_eq!(a * (a + one), a * a + a, "{name}: distributivity");
        assert_eq!(
            (a + t).coordinates(),
            reference.add(&a_coordinates, &t.coordinates()),
            "{name}: addition",
        );
        assert_eq!(
            (-a).coordinates(),
            reference.neg(&a_coordinates),
            "{name}: negation",
        );
    }
    relation_at_indeterminate::<F, D>(reference, name);
}

/// Exhaustive reference sweeps over the odd-characteristic rows: the
/// binomial and full-relation GF(49) quadratics, the odd cubic GF(125)
/// and GF(343), the quartic GF(625), and the odd depth-two GF(81) tower.
#[test]
fn odd_rows_match_the_reference_exhaustively() {
    sweep::<Gf49, 2>(&ext(prime(7), 2, &[&[4], &[0]]));
    sweep::<Gf49Full, 2>(&ext(prime(7), 2, &[&[3], &[1]]));
    sweep::<Gf125, 3>(&ext(prime(5), 3, &[&[1], &[1], &[0]]));
    sweep::<Gf343, 3>(&ext(prime(7), 3, &[&[5], &[0], &[0]]));
    sweep::<Gf625, 4>(&ext(prime(5), 4, &[&[3], &[1], &[1], &[1]]));
    // `1 + a` in GF(9) has flattened coordinates `[1, 1]`, so its negation
    // is `[2, 2]`.
    sweep::<Gf81Row, 2>(&ext(
        ext(prime(3), 2, &[&[1], &[0]]),
        2,
        &[&[2, 2], &[0, 0]],
    ));
}

/// Exhaustive reference sweeps over the binary rows: the GF(4) row over
/// residues, the GF(8) cubic, the depth-two GF(64) tower, and component
/// storage over the flat GF(4).
#[test]
fn binary_rows_match_the_reference_exhaustively() {
    sweep::<Gf4Row, 2>(&ext(prime(2), 2, &[&[1], &[1]]));
    sweep::<Gf8Row, 3>(&ext(prime(2), 3, &[&[1], &[1], &[0]]));
    // `alpha`, the GF(8) indeterminate, has flattened coordinates
    // `[0, 1, 0]`; `omega`, the flat GF(4) indeterminate, `[0, 1]`.
    sweep::<Gf64Row, 2>(&ext(
        ext(prime(2), 3, &[&[1], &[1], &[0]]),
        2,
        &[&[1, 0, 0], &[0, 1, 0]],
    ));
    sweep::<BinaryComponents, 2>(&ext(
        ext(prime(2), 2, &[&[1], &[1]]),
        2,
        &[&[0, 1], &[1, 0]],
    ));
}

/// One sampled element's flattened coordinates: coordinate `i` derives
/// from `raw` with the salted multiplier, reduced modulo the
/// characteristic.
fn sampled(reference: &Reference, raw: u64, salt: u64) -> Vec<u64> {
    (0..reference.words())
        .map(|i| (raw.wrapping_mul(salt + i as u64)) % reference.characteristic())
        .collect()
}

/// Sample one extension row against `reference`: products, inverses,
/// distributivity, component round trips, and the relation.
fn sample<F: ExtensionField<D>, const D: usize>(reference: &Reference, seed: u64)
where
    Elem<F::Base>: Coordinates,
    Elem<F>: Coordinates,
{
    let name = <F as Field>::NAME;
    let one = Elem::<F>::ONE;
    let mut rng = Sample { state: seed };
    for _ in 0..64 {
        let a_coordinates = sampled(reference, rng.next(), 2_654_435_761);
        let b_coordinates = sampled(reference, rng.next(), 4_050_323_379);
        let a = <Elem<F> as Coordinates>::element(&a_coordinates);
        let b = <Elem<F> as Coordinates>::element(&b_coordinates);
        assert_eq!(
            (a * b).coordinates(),
            reference.mul(&a_coordinates, &b_coordinates),
            "{name}: sampled product",
        );
        assert_eq!(a * a.inv(), one);
        // The inverse is checked through the reference product: brute-force
        // enumeration cannot reach full-width prime orders.
        assert_eq!(
            reference.mul(&a_coordinates, &a.inv().coordinates()),
            reference.one(),
            "{name}: sampled inverse",
        );
        assert_eq!(a * (b + one), a * b + a, "{name}: distributivity");
        let components = <F as ExtensionField<D>>::to_components(a);
        assert_eq!(
            <F as ExtensionField<D>>::from_components(components),
            a,
            "{name}: sampled comp",
        );
    }
    relation_at_indeterminate::<F, D>(reference, name);
}

/// The explicit pow-based reference of one base-into-row embedding: the
/// scalar oracle the routing must match. The Frobenius is `x^|Base|`.
fn pow_frobenius<S: Field, T: Field>(value: Elem<T>) -> Elem<T> {
    value.pow(S::ORDER)
}

/// The pow-based trace reference: `x + x^|S|` restricted to the source.
fn pow_trace<S: Field, T: Field>(embedding: &Embedding<S, T>, value: Elem<T>) -> Elem<S> {
    embedding
        .restrict(value + pow_frobenius::<S, T>(value))
        .expect("a conjugate sum lies in the embedding image")
}

/// The pow-based norm reference: `x * x^|S|` restricted to the source.
fn pow_norm<S: Field, T: Field>(embedding: &Embedding<S, T>, value: Elem<T>) -> Elem<S> {
    embedding
        .restrict(value * pow_frobenius::<S, T>(value))
        .expect("a conjugate product lies in the embedding image")
}

/// Check one routed degree-2 pair element by element: the compact
/// `frobenius`, `trace`, `norm`, `contains`, and `restrict` agree with
/// the pow reference, and the routed Frobenius is an involution.
fn check_routed<S: Field, T: Field>(embedding: &Embedding<S, T>, value: Elem<T>) {
    let name = <T as Field>::NAME;
    let expected_frobenius = pow_frobenius::<S, T>(value);
    assert_eq!(
        embedding.frobenius(value),
        expected_frobenius,
        "{name}: frobenius",
    );
    assert_eq!(
        embedding.trace(value),
        pow_trace::<S, T>(embedding, value),
        "{name}: trace",
    );
    assert_eq!(
        embedding.norm(value),
        pow_norm::<S, T>(embedding, value),
        "{name}: norm",
    );
    let member = expected_frobenius == value;
    assert_eq!(embedding.contains(value), member, "{name}: contains");
    assert_eq!(
        embedding.restrict(value).is_some(),
        member,
        "{name}: restrict",
    );
    assert_eq!(
        embedding.frobenius(embedding.frobenius(value)),
        value,
        "{name}: involution",
    );
}

/// Sweep the base-into-row pair `(Base, Row)` exhaustively: every target
/// element through the routed check.
fn sweep_pair<Base, Row>()
where
    Base: Field,
    Row: Field,
    Elem<Row>: Coordinates,
{
    let embedding = Embedding::<Base, Row>::canonical().unwrap();
    for value in every_element::<Row>() {
        check_routed::<Base, Row>(&embedding, value);
    }
}

/// Sweep the base-into-row pair `(Base, Row)` by index order: every
/// target element through the routed check, for packed rows without a
/// `Coordinates` spelling.
fn sweep_indexed_pair<Base, Row>()
where
    Base: Field,
    Row: Field,
    Elem<Row>: FieldElem<Field = Row>,
{
    let embedding = Embedding::<Base, Row>::canonical().unwrap();
    let order_u64 = <Row as Field>::ORDER.limb(0);
    for index in 0..order_u64 {
        let value = <Elem<Row> as FieldElem>::from_index(index).expect("index below the order");
        check_routed::<Base, Row>(&embedding, value);
    }
}

#[test]
fn routed_degree2_matches_the_pow_reference_exhaustively() {
    // c1 = 0 (binomial), c1 = 1 in characteristic two, general c1 in odd
    // characteristic, and the normal-basis tower whose raw one is not 1.
    sweep_pair::<Base7, Gf49>();
    sweep_pair::<Gf1, Gf4Row>();
    sweep_pair::<Base7, Gf49Full>();
    sweep_pair::<Prime3, Gf9Row>();
    sweep_pair::<FlatGf4, BinaryComponents>();
    sweep_pair::<Normal4, OverNormal16>();
    sweep_pair::<Gf8Row, Gf64Row>();
    sweep_pair::<Gf9Row, Gf81Row>();
}

#[test]
fn routed_packed_towers_match_the_pow_reference_exhaustively() {
    sweep_indexed_pair::<Aes8, Gf16Tower>();
    sweep_indexed_pair::<FanPaar8, FanPaar16Tower>();
}

#[test]
fn quad_mersenne31_routing_matches_the_pow_reference_on_samples() {
    let embedding = Embedding::<Mersenne31, QuadMersenne31>::canonical().unwrap();
    let mut rng = Sample { state: 0xC01u64 };
    for _ in 0..64 {
        let re = Elem::<Mersenne31>::from_raw((rng.next() % Mersenne31::ORDER.limb(0)) as u32);
        let im = Elem::<Mersenne31>::from_raw((rng.next() % Mersenne31::ORDER.limb(0)) as u32);
        let value = Elem::<QuadMersenne31>::from_components([re, im]);
        check_routed::<Mersenne31, QuadMersenne31>(&embedding, value);
        // The inherent `const` conjugate/norm agree with the routed maps.
        let conjugate = value.conjugate();
        assert_eq!(conjugate.conjugate(), value, "conjugation is an involution");
        assert_eq!(conjugate, embedding.frobenius(value));
        assert_eq!(embedding.norm(value), value.norm());
        assert_eq!(
            value * conjugate,
            Elem::<QuadMersenne31>::from_components([value.norm(), Elem::<Mersenne31>::ZERO])
        );
    }
}

/// Sample one relative-degree-2 row against the pow reference with the
/// deterministic word generator.
fn sample_pair<F>(seed: u64, characteristic: u64)
where
    F: ExtensionField<2>,
    F::Base: Field,
    Elem<F>: Coordinates,
{
    let embedding = Embedding::<F::Base, F>::canonical().unwrap();
    let mut rng = Sample { state: seed };
    for _ in 0..64 {
        let raw = rng.next();
        let coordinates: Vec<u64> = (0..<Elem<F> as Coordinates>::WORDS)
            .map(|i| (raw.wrapping_mul(2_654_435_761 + i as u64)) % characteristic)
            .collect();
        check_routed::<F::Base, F>(&embedding, <Elem<F> as Coordinates>::element(&coordinates));
    }
}

/// Sample a packed binary quadratic tower row against the pow reference
/// with the deterministic word generator.
fn sample_packed_pair<Base, Row>(seed: u64)
where
    Base: fgf::binary::BinaryField,
    Row: Field + fgf::FieldBuffer,
    Elem<Row>: FieldElem<Field = Row>,
    Elem<Base>: FieldElem<Field = Base>,
{
    let embedding = Embedding::<Base, Row>::canonical().unwrap();
    let mut rng = Sample { state: seed };
    for _ in 0..64 {
        let order = u128::from(<Row as Field>::ORDER.limb(0))
            | (u128::from(<Row as Field>::ORDER.limb(1)) << 64);
        let index =
            u64::try_from(u128::from(rng.next()) % order).unwrap_or_else(|_| rng.next() % u64::MAX);
        let value = <Elem<Row> as FieldElem>::from_index(index).expect("index below the order");
        check_routed::<Base, Row>(&embedding, value);
    }
}

#[test]
fn wide_prime_squares_match_the_reference_on_samples() {
    let p = Goldilocks::ORDER.limb(0);
    sample::<GoldilocksSquare, 2>(&ext(prime(p), 2, &[&[p - 7], &[0]]), 0x0B00);
    sample_pair::<GoldilocksSquare>(0x0B00, p);

    let p = 0xFFFF_FFFF_FFFF_FFC5;
    sample::<WidePrimeSquare, 2>(&ext(prime(p), 2, &[&[p - 2], &[0]]), 0x0D00);
    sample_pair::<WidePrimeSquare>(0x0D00, p);
}

#[test]
fn mersenne_custom_tower_matches_the_reference_on_samples() {
    let base = || ext(prime(0x7FFF_FFFF), 2, &[&[1], &[0]]);
    sample::<CustomComplex, 2>(&base(), 0x1100);
    sample::<OverCustom, 2>(
        &ext(base(), 2, &[&[0x7FFF_FFFD, 0x7FFF_FFFE], &[0, 0]]),
        0x1300,
    );
    sample_pair::<CustomComplex>(0x1100, Mersenne31::ORDER.limb(0));
}

#[test]
fn routed_wide_towers_match_the_pow_reference_on_samples() {
    sample_packed_pair::<Gf16Tower, Rijndael32>(0xBEEF);
    sample_packed_pair::<FanPaar16Tower, FanPaar32>(0xCAFE);
}
