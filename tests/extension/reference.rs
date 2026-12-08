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

use super::{Gf49, Gf343, Sample};
use fgf::binary::{AES, Normal, Polynomial};
use fgf::extension::{
    Extension, ExtensionField, ExtensionSpec, PackedPadded, QuadMersenne31, Relation,
};
use fgf::maps::Embedding;
use fgf::prime::{Goldilocks, Mersenne31, PrimeIdentity};
use fgf::{Elem, Field, FieldElem, FiniteField};

// ---------------------------------------------------------------------------
// Rows under test
// ---------------------------------------------------------------------------

/// Declares one extension spec and its row alias. The relation is monic,
/// with the constant coefficient first in base coordinates or words.
macro_rules! spec {
    ($spec:ident, $row:ident, $p:literal, $n:literal, $base:ty, $degree:literal,
     $storage:ty, $name:literal, $relation:expr) => {
        struct $spec;
        impl ExtensionSpec<$degree> for $spec {
            type Base = $base;
            type Storage = $storage;
            const NAME: &'static str = $name;
            const RELATION: Relation = $relation;
        }
        type $row = FiniteField<$p, $n, Extension<$spec, $degree>>;
    };
}

/// The flat GF(4): one coordinate per bit of its byte word.
type FlatGf4 = FiniteField<2, 2, Polynomial<7>>;
/// The normal-basis GF(4), whose raw word one is not the field one.
type Normal4 = FiniteField<2, 2, Normal<7, 2>>;

// GF(4) as `t^2 + t + 1` over the residue row at two, which is not a
// binary presentation.
spec!(Gf4Spec, Gf4Row, 2, 2, FiniteField<2, 1>, 2, fgf::extension::Components,
    "GF(4) over residues", Relation::from_coordinates(&[1, 1]));
// GF(8) as `x^3 + x + 1` over GF(2).
spec!(Gf8Spec, Gf8Row, 2, 3, FiniteField<2, 1, Polynomial<3>>, 3, PackedPadded<u8>,
    "GF(8)", Relation::from_binary_words::<FiniteField<2, 1, Polynomial<3>>>(&[1, 1, 0]));
// GF(64) as `t^2 + alpha*t + 1` over GF(8): a depth-two tower whose base
// is a non-quadratic extension.
spec!(
    Gf64Spec,
    Gf64Row,
    2,
    6,
    Gf8Row,
    2,
    PackedPadded<u8>,
    "GF(64)",
    Relation::from_binary_words::<Gf8Row>(&[1, 2])
);
// GF(2^4) as `t^2 + t + omega` over the flat GF(4): component storage
// over a binary base.
spec!(
    BinaryComponentsSpec,
    BinaryComponents,
    2,
    4,
    FlatGf4,
    2,
    fgf::extension::Components,
    "GF(2^4) in components",
    Relation::from_binary_words::<FlatGf4>(&[2, 1])
);
// Goldilocks squared as `t^2 - 7`.
spec!(
    GoldilocksSquareSpec,
    GoldilocksSquare,
    0xFFFF_FFFF_0000_0001,
    2,
    Goldilocks,
    2,
    fgf::extension::Components,
    "GF(g^2)",
    Relation::from_coordinates(&[0xFFFF_FFFF_0000_0001 - 7, 0])
);
// A custom GF(p^2) as `t^2 + 1` over Mersenne31, and `t^2 - (2 + i)`
// above it: an extension over a custom extension base.
spec!(
    CustomComplexSpec,
    CustomComplex,
    0x7FFF_FFFF,
    2,
    Mersenne31,
    2,
    fgf::extension::Components,
    "custom GF(p^2)",
    Relation::from_coordinates(&[1, 0])
);
spec!(
    OverCustomSpec,
    OverCustom,
    0x7FFF_FFFF,
    4,
    CustomComplex,
    2,
    fgf::extension::Components,
    "GF(p^4) over custom",
    Relation::from_coordinates(&[0x7FFF_FFFD, 0x7FFF_FFFE, 0, 0])
);
// The largest `u64` prime squared as `t^2 - 2`, two its smallest
// quadratic nonresidue.
spec!(WidePrimeSquareSpec, WidePrimeSquare, 0xFFFF_FFFF_FFFF_FFC5, 2,
    FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1>, 2, fgf::extension::Components,
    "wide GF(p^2)", Relation::from_coordinates(&[0xFFFF_FFFF_FFFF_FFC5 - 2, 0]));
// GF(49) as `t^2 + t + 3` over the residue row at seven: a non-binomial
// odd relation.
spec!(Gf49FullSpec, Gf49Full, 7, 2, FiniteField<7, 1>, 2, fgf::extension::Components,
    "GF(49) full relation", Relation::from_coordinates(&[3, 1]));
// GF(125) as `x^3 + x + 1` over the residue row at five.
spec!(Gf125Spec, Gf125, 5, 3, FiniteField<5, 1>, 3, fgf::extension::Components,
    "GF(125)", Relation::from_coordinates(&[1, 1, 0]));
// GF(625) as `t^4 + t^3 + t^2 + t + 3` over the residue row at five: a
// quartic with every middle coefficient nonzero.
spec!(Gf625Spec, Gf625, 5, 4, FiniteField<5, 1>, 4, fgf::extension::Components,
    "GF(625)", Relation::from_coordinates(&[3, 1, 1, 1]));
// GF(9) as `a^2 + 1` over the residue row at three, and `t^2 - (1 + a)`
// above it: an odd depth-two tower. `-(1 + a)` in base components is
// `(2, 2)`, then the zero linear coefficient.
spec!(Gf9Spec, Gf9Row, 3, 2, FiniteField<3, 1>, 2, fgf::extension::Components,
    "GF(9)", Relation::from_coordinates(&[1, 0]));
spec!(
    Gf81Spec,
    Gf81Row,
    3,
    4,
    Gf9Row,
    2,
    fgf::extension::Components,
    "GF(81)",
    Relation::from_coordinates(&[2, 2, 0, 0])
);
// A quadratic extension of the normal-basis GF(4): the base word one is
// raw 3, so raw 1 is not field one anywhere on this tower. `t^2 + u*t +
// b` with `u` the base one (raw 3) and `b` the base element of raw 2 is
// irreducible by the Artin-Schreier criterion.
spec!(
    OverNormal4Spec,
    OverNormal16,
    2,
    4,
    Normal4,
    2,
    fgf::extension::Components,
    "GF(16) over normal-basis GF(4)",
    Relation::from_binary_words::<Normal4>(&[2, 3])
);

type Gf16Tower = FiniteField<2, 16, Extension<fgf::binary::Rijndael16, 2>>;
type FanPaar16Tower = FiniteField<2, 16, Extension<fgf::binary::FanPaar16, 2>>;

// ---------------------------------------------------------------------------
// The independent reference
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Flattened coordinates of the rows under test
// ---------------------------------------------------------------------------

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
                        .expect("a degree-one element carries its residue"),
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

leaf_coordinates!(FiniteField<7, 1>);
leaf_coordinates!(FiniteField<2, 1>);
leaf_coordinates!(FiniteField<2, 1, Polynomial<3>>);
leaf_coordinates!(FiniteField<3, 1>);
leaf_coordinates!(FiniteField<5, 1>);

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

leaf_coordinates!(Mersenne31);
leaf_coordinates!(Goldilocks);
leaf_coordinates!(FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1>);

extension_coordinates!(Gf49, FiniteField<7, 1>, 2);
extension_coordinates!(Gf4Row, FiniteField<2, 1>, 2);
extension_coordinates!(Gf8Row, FiniteField<2, 1, Polynomial<3>>, 3);
extension_coordinates!(Gf64Row, Gf8Row, 2);
extension_coordinates!(BinaryComponents, FlatGf4, 2);
extension_coordinates!(GoldilocksSquare, Goldilocks, 2);
extension_coordinates!(CustomComplex, Mersenne31, 2);
extension_coordinates!(OverCustom, CustomComplex, 2);
extension_coordinates!(WidePrimeSquare, FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1>, 2);
extension_coordinates!(Gf49Full, FiniteField<7, 1>, 2);
extension_coordinates!(Gf125, FiniteField<5, 1>, 3);
extension_coordinates!(Gf343, FiniteField<7, 1>, 3);
extension_coordinates!(Gf625, FiniteField<5, 1>, 4);
extension_coordinates!(Gf9Row, FiniteField<3, 1>, 2);
extension_coordinates!(Gf81Row, Gf9Row, 2);
extension_coordinates!(OverNormal16, Normal4, 2);

/// The normal-basis GF(4): two index bits through the row's own
/// presentation, not the polynomial basis.
impl Coordinates for Elem<Normal4> {
    const WORDS: usize = 2;
    fn coordinates(self) -> Vec<u64> {
        let index = self.to_index();
        vec![(index & 1) as u64, ((index >> 1) & 1) as u64]
    }
    fn element(coordinates: &[u64]) -> Self {
        FieldElem::from_index(u128::from(coordinates[0]) | (u128::from(coordinates[1]) << 1))
            .expect("the reference stays below the order")
    }
}

// ---------------------------------------------------------------------------
// Exhaustive sweeps
// ---------------------------------------------------------------------------

/// Every element of a swept row, in flattened coordinate order.
fn every_element<F: Field>() -> Vec<Elem<F>>
where
    Elem<F>: Coordinates,
{
    (0..<F as Field>::ORDER as usize)
        .map(|index| {
            let mut digits = index as u128;
            let p = <F as Field>::Characteristic::CHARACTERISTIC as u128;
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

/// The relation at the indeterminate, against the reference reduction:
/// `f(t) = 0`, the top product reducing through the defining relation,
/// exactly the reduction the reference applies.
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
        powers.push(powers[powers.len() - 1].mul(t));
    }
    assert_eq!(
        powers[D - 1].mul(t).coordinates(),
        reference.mul(&powers[D - 1].coordinates(), &t.coordinates()),
        "{}: f(t) = 0",
        label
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
    assert_eq!(one.coordinates(), reference.one(), "{}: one", name);
    let mut top_components = <F as ExtensionField<D>>::to_components(zero);
    top_components[1] = Elem::<<F as ExtensionField<D>>::Base>::ONE;
    let t = <F as ExtensionField<D>>::from_components(top_components);
    for (index, &a) in elements.iter().enumerate() {
        let a_coordinates = a.coordinates();
        // Inverse: identity and brute force; zero maps to zero.
        if a == zero {
            assert_eq!(a.inv(), zero);
        } else {
            assert_eq!(a.mul(a.inv()), one, "{}: a * a^-1", name);
            assert_eq!(
                a.inv().coordinates(),
                reference.inv(&a_coordinates),
                "{}: brute-force inverse",
                name
            );
        }
        // Component round trip, and the zero and one laws.
        let components = <F as ExtensionField<D>>::to_components(a);
        assert_eq!(
            <F as ExtensionField<D>>::from_components(components),
            a,
            "{}: comp",
            name
        );
        assert_eq!(a.add(zero), a);
        assert_eq!(a.sub(a), zero);
        assert_eq!(a.add(a.neg()), zero);
        assert_eq!(a.mul(one), a);
        for &b in &elements {
            let b_coordinates = b.coordinates();
            assert_eq!(
                a.mul(b).coordinates(),
                reference.mul(&a_coordinates, &b_coordinates),
                "{}: product of {index}",
                name
            );
            assert_eq!(a.mul(b), b.mul(a), "{}: commutativity", name);
        }
        // Distributivity, addition, and negation against the reference.
        assert_eq!(
            a.mul(a.add(one)),
            a.mul(a).add(a),
            "{}: distributivity",
            name
        );
        assert_eq!(
            a.add(t).coordinates(),
            reference.add(&a_coordinates, &t.coordinates()),
            "{}: addition",
            name
        );
        assert_eq!(
            a.neg().coordinates(),
            reference.neg(&a_coordinates),
            "{}: negation",
            name
        );
    }
    relation_at_indeterminate::<F, D>(reference, name);
}

/// Runs one exhaustive sweep test over `$row`.
macro_rules! sweep_test {
    ($name:ident, $row:ty, $degree:literal, $reference:expr) => {
        #[test]
        fn $name() {
            sweep::<$row, $degree>(&$reference);
        }
    };
}

sweep_test!(
    gf49_matches_the_reference_exhaustively,
    Gf49,
    2,
    ext(prime(7), 2, &[&[4], &[0]])
);
sweep_test!(
    gf4_over_residues_matches_the_reference_exhaustively,
    Gf4Row,
    2,
    ext(prime(2), 2, &[&[1], &[1]])
);
sweep_test!(
    gf8_matches_the_reference_exhaustively,
    Gf8Row,
    3,
    ext(prime(2), 3, &[&[1], &[1], &[0]])
);
// `alpha`, the GF(8) indeterminate, has flattened coordinates `[0, 1, 0]`.
sweep_test!(
    gf64_depth_two_tower_matches_the_reference_exhaustively,
    Gf64Row,
    2,
    ext(
        ext(prime(2), 3, &[&[1], &[1], &[0]]),
        2,
        &[&[1, 0, 0], &[0, 1, 0]]
    )
);
// `omega`, the flat GF(4) indeterminate, has coordinates `[0, 1]`.
sweep_test!(
    binary_components_row_matches_the_reference_exhaustively,
    BinaryComponents,
    2,
    ext(ext(prime(2), 2, &[&[1], &[1]]), 2, &[&[0, 1], &[1, 0]])
);
sweep_test!(
    gf49_full_relation_matches_the_reference_exhaustively,
    Gf49Full,
    2,
    ext(prime(7), 2, &[&[3], &[1]])
);
sweep_test!(
    gf125_matches_the_reference_exhaustively,
    Gf125,
    3,
    ext(prime(5), 3, &[&[1], &[1], &[0]])
);
sweep_test!(
    gf343_matches_the_reference_exhaustively,
    Gf343,
    3,
    ext(prime(7), 3, &[&[5], &[0], &[0]])
);
sweep_test!(
    gf625_quartic_matches_the_reference_exhaustively,
    Gf625,
    4,
    ext(prime(5), 4, &[&[3], &[1], &[1], &[1]])
);
// `1 + a` in GF(9) has flattened coordinates `[1, 1]`, so its negation is
// `[2, 2]`.
sweep_test!(
    gf81_odd_depth_two_tower_matches_the_reference_exhaustively,
    Gf81Row,
    2,
    ext(ext(prime(3), 2, &[&[1], &[0]]), 2, &[&[2, 2], &[0, 0]])
);

// ---------------------------------------------------------------------------
// Full-width prime samples
// ---------------------------------------------------------------------------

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
            a.mul(b).coordinates(),
            reference.mul(&a_coordinates, &b_coordinates),
            "{}: sampled product",
            name
        );
        assert_eq!(a.mul(a.inv()), one);
        // The inverse is checked through the reference product: brute-force
        // enumeration cannot reach full-width prime orders.
        assert_eq!(
            reference.mul(&a_coordinates, &a.inv().coordinates()),
            reference.one(),
            "{}: sampled inverse",
            name
        );
        assert_eq!(
            a.mul(b.add(one)),
            a.mul(b).add(a),
            "{}: distributivity",
            name
        );
        let components = <F as ExtensionField<D>>::to_components(a);
        assert_eq!(<F as ExtensionField<D>>::from_components(components), a);
    }
    relation_at_indeterminate::<F, D>(reference, name);
}

#[test]
fn goldilocks_square_matches_the_reference_on_samples() {
    let p = 0xFFFF_FFFF_0000_0001;
    sample::<GoldilocksSquare, 2>(&ext(prime(p), 2, &[&[p - 7], &[0]]), 0x0B00);
}

#[test]
fn wide_prime_square_matches_the_reference_on_samples() {
    let p = 0xFFFF_FFFF_FFFF_FFC5;
    sample::<WidePrimeSquare, 2>(&ext(prime(p), 2, &[&[p - 2], &[0]]), 0x0D00);
}

#[test]
fn mersenne_custom_tower_matches_the_reference_on_samples() {
    let base = ext(prime(0x7FFF_FFFF), 2, &[&[1], &[0]]);
    sample::<CustomComplex, 2>(&base, 0x1100);
    sample::<OverCustom, 2>(
        &ext(base, 2, &[&[0x7FFF_FFFD, 0x7FFF_FFFE], &[0, 0]]),
        0x1300,
    );
}

// ---------------------------------------------------------------------------
// Degree-2 routing against the pow-based reference
// ---------------------------------------------------------------------------

/// The explicit pow-based reference of one base-into-row embedding: the
/// scalar oracle the routing must match. The Frobenius is `x^|Base|`.
fn pow_frobenius<S: Field, T: Field<Characteristic = S::Characteristic>>(
    value: Elem<T>,
) -> Elem<T> {
    value.pow(S::ORDER)
}

/// The pow-based trace reference: `x + x^|S|` restricted to the source.
fn pow_trace<S: Field, T: Field<Characteristic = S::Characteristic>>(
    embedding: &Embedding<S, T>,
    value: Elem<T>,
) -> Elem<S> {
    embedding
        .restrict(value + pow_frobenius::<S, T>(value))
        .expect("conjugate sum in the image")
}

/// The pow-based norm reference: `x * x^|S|` restricted to the source.
fn pow_norm<S: Field, T: Field<Characteristic = S::Characteristic>>(
    embedding: &Embedding<S, T>,
    value: Elem<T>,
) -> Elem<S> {
    embedding
        .restrict(value * pow_frobenius::<S, T>(value))
        .expect("conjugate product in image")
}

/// Check one routed degree-2 pair element by element: the compact
/// `frobenius`, `trace`, `norm`, `contains`, and `restrict` agree with
/// the pow reference, and the routed Frobenius is an involution.
fn check_routed<S: Field, T: Field<Characteristic = S::Characteristic>>(
    embedding: &Embedding<S, T>,
    value: Elem<T>,
) {
    let name = <T as Field>::NAME;
    let expected_frobenius = pow_frobenius::<S, T>(value);
    assert_eq!(
        embedding.frobenius(value),
        expected_frobenius,
        "{}: frobenius",
        name
    );
    assert_eq!(
        embedding.trace(value),
        pow_trace::<S, T>(embedding, value),
        "{}: trace",
        name
    );
    assert_eq!(
        embedding.norm(value),
        pow_norm::<S, T>(embedding, value),
        "{}: norm",
        name
    );
    let member = expected_frobenius == value;
    assert_eq!(embedding.contains(value), member, "{}: contains", name);
    assert_eq!(
        embedding.restrict(value).is_some(),
        member,
        "{}: restrict",
        name
    );
    assert_eq!(
        embedding.frobenius(embedding.frobenius(value)),
        value,
        "{}: involution",
        name
    );
}

/// Sweep the base-into-row pair `(Base, Row)` exhaustively: every target
/// element through the routed check.
fn sweep_pair<Base, Row>()
where
    Base: Field,
    Row: Field<Characteristic = Base::Characteristic>,
    Elem<Row>: Coordinates,
{
    let embedding = Embedding::<Base, Row>::new();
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
    Row: Field<Characteristic = Base::Characteristic>,
    Elem<Row>: FieldElem<Field = Row>,
{
    let embedding = Embedding::<Base, Row>::new();
    for index in 0..<Row as Field>::ORDER {
        let value = <Elem<Row> as FieldElem>::from_index(index).expect("index below the order");
        check_routed::<Base, Row>(&embedding, value);
    }
}

#[test]
fn routed_degree2_matches_the_pow_reference_exhaustively() {
    // c1 = 0 (binomial), c1 = 1 in characteristic two, general c1 in odd
    // characteristic, and the normal-basis tower whose raw one is not 1.
    sweep_pair::<FiniteField<7, 1>, Gf49>();
    sweep_pair::<FiniteField<2, 1>, Gf4Row>();
    sweep_pair::<FiniteField<7, 1>, Gf49Full>();
    sweep_pair::<FiniteField<3, 1>, Gf9Row>();
    sweep_pair::<FlatGf4, BinaryComponents>();
    sweep_pair::<Normal4, OverNormal16>();
    sweep_pair::<Gf8Row, Gf64Row>();
    sweep_pair::<Gf9Row, Gf81Row>();
}

#[test]
fn routed_packed_towers_match_the_pow_reference_exhaustively() {
    sweep_indexed_pair::<FiniteField<2, 8, Polynomial<AES>>, Gf16Tower>();
    sweep_indexed_pair::<FiniteField<2, 8, Extension<fgf::binary::FanPaar8, 2>>, FanPaar16Tower>();
}

#[test]
fn quad_mersenne31_routing_matches_the_pow_reference_on_samples() {
    let embedding = Embedding::<Mersenne31, QuadMersenne31>::new();
    let mut rng = Sample { state: 0xC01u64 };
    for _ in 0..64 {
        let re = Elem::<Mersenne31>::from_raw((rng.next() % Mersenne31::ORDER as u64) as u32);
        let im = Elem::<Mersenne31>::from_raw((rng.next() % Mersenne31::ORDER as u64) as u32);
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
    F: ExtensionField<2> + Field<Characteristic = <F::Base as Field>::Characteristic>,
    F::Base: Field,
    Elem<F>: Coordinates,
{
    let embedding = Embedding::<F::Base, F>::new();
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
    Row: Field<Characteristic = <Base as Field>::Characteristic> + fgf::FieldBuffer,
    Elem<Row>: FieldElem<Field = Row>,
    Elem<Base>: FieldElem<Field = Base>,
{
    let embedding = Embedding::<Base, Row>::new();
    let mut rng = Sample { state: seed };
    for _ in 0..64 {
        let index = u128::from(rng.next()) % <Row as Field>::ORDER;
        let value = <Elem<Row> as FieldElem>::from_index(index).expect("index below the order");
        check_routed::<Base, Row>(&embedding, value);
    }
}

#[test]
fn goldilocks_square_routing_matches_the_pow_reference_on_samples() {
    sample_pair::<GoldilocksSquare>(0x0B00, Goldilocks::ORDER as u64);
}

#[test]
fn wide_prime_square_routing_matches_the_pow_reference_on_samples() {
    sample_pair::<WidePrimeSquare>(0x0D00, 0xFFFF_FFFF_FFFF_FFC5);
}

#[test]
fn mersenne_custom_quadratic_routing_matches_the_pow_reference_on_samples() {
    sample_pair::<CustomComplex>(0x1100, Mersenne31::ORDER as u64);
}

#[test]
fn routed_wide_towers_match_the_pow_reference_on_samples() {
    sample_packed_pair::<Gf16Tower, FiniteField<2, 32, Extension<fgf::binary::Rijndael32, 2>>>(
        0xBEEF,
    );
    sample_packed_pair::<FanPaar16Tower, FiniteField<2, 32, Extension<fgf::binary::FanPaar32, 2>>>(
        0xCAFE,
    );
}
