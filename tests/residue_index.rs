//! Residue and index conversions across every row family.
//!
//! `from_residue`/`to_residue` name the prime-subfield value independently
//! of presentation; `from_index`/`to_index` name the presentation index,
//! the flattened prime-subfield coordinates as base-characteristic digits.
//! Exhaustive rows round-trip every element; wide rows check boundaries
//! and deterministic samples. Residues agree with repeated addition at
//! small primes and double-and-add at full width.

use fgf::binary::{
    AES, Cantor, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Normal, Polynomial,
    Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::{
    ComplexMersenne31, Components, Extension, ExtensionField, ExtensionSpec, PackedPadded,
    QuadMersenne31, Relation,
};
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, Field, FieldElem, FiniteField, RangeError};

/// Every index round-trips, and the order and `u128::MAX` are rejected.
fn index_round_trip<F: Field>() {
    for index in 0..F::ORDER {
        let element = Elem::<F>::from_index(index).unwrap();
        assert_eq!(element.to_index(), index, "index {index}");
    }
    assert!(matches!(
        Elem::<F>::from_index(F::ORDER),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<F>::from_index(u128::MAX),
        Err(RangeError { .. })
    ));
}

/// Every residue round-trips through the prime subfield.
fn residue_round_trip<F: Field>(characteristic: u64) {
    for residue in 0..u128::from(characteristic) {
        let residue = u64::try_from(residue).unwrap();
        let element = Elem::<F>::from_residue(residue).unwrap();
        assert_eq!(element.to_residue(), Some(residue), "residue {residue}");
    }
    assert!(
        matches!(
            Elem::<F>::from_residue(characteristic),
            Err(RangeError { .. })
        ),
        "characteristic rejected"
    );
}

/// `from_residue(n)` equals `n · ONE` by repeated addition.
fn residue_matches_repeated_addition<F: Field>(characteristic: u64) {
    let mut sum = Elem::<F>::ZERO;
    for residue in 0..characteristic {
        assert_eq!(Elem::<F>::from_residue(residue).unwrap(), sum);
        sum += Elem::<F>::ONE;
    }
}

/// `from_residue` rejects narrowed aliases: values whose low bits look
/// valid but sit at or above the characteristic.
fn residue_rejects_aliases<F: Field>(values: &[u64]) {
    for &value in values {
        assert!(
            matches!(Elem::<F>::from_residue(value), Err(RangeError { .. })),
            "alias {value:#x}"
        );
    }
}

#[test]
fn residue_rows_round_trip_indices_and_residues() {
    index_round_trip::<FiniteField<2, 1, Residue>>();
    index_round_trip::<FiniteField<3, 1, Residue>>();
    index_round_trip::<FiniteField<5, 1, Residue>>();
    index_round_trip::<FiniteField<7, 1, Residue>>();
    residue_round_trip::<FiniteField<2, 1, Residue>>(2);
    residue_round_trip::<FiniteField<3, 1, Residue>>(3);
    residue_round_trip::<FiniteField<5, 1, Residue>>(5);
    residue_round_trip::<FiniteField<7, 1, Residue>>(7);
    residue_matches_repeated_addition::<FiniteField<2, 1, Residue>>(2);
    residue_matches_repeated_addition::<FiniteField<3, 1, Residue>>(3);
    residue_matches_repeated_addition::<FiniteField<5, 1, Residue>>(5);
    residue_matches_repeated_addition::<FiniteField<7, 1, Residue>>(7);
    // On every degree-one row the index is the ordinary residue.
    for residue in 0..7u64 {
        assert_eq!(
            Elem::<FiniteField<7, 1, Residue>>::from_index(residue as u128).unwrap(),
            Elem::<FiniteField<7, 1, Residue>>::from_residue(residue).unwrap()
        );
    }
    for residue in 0..2u64 {
        assert_eq!(
            Elem::<FiniteField<2, 1, Polynomial<3>>>::from_index(residue as u128).unwrap(),
            Elem::<FiniteField<2, 1, Polynomial<3>>>::from_residue(residue).unwrap()
        );
    }
}

#[test]
fn binary_flat_rows_round_trip_every_index() {
    index_round_trip::<FiniteField<2, 1, Polynomial<3>>>();
    index_round_trip::<FiniteField<2, 2, Polynomial<0x7>>>();
    index_round_trip::<FiniteField<2, 2, Normal<7, 2>>>();
    index_round_trip::<FiniteField<2, 2, Cantor<7, 2>>>();
    index_round_trip::<FiniteField<2, 4, Polynomial<0x13>>>();
    index_round_trip::<FiniteField<2, 4, Normal<0x13, 8>>>();
    index_round_trip::<FiniteField<2, 4, Cantor<0x13, 8>>>();
    index_round_trip::<FiniteField<2, 8, Polynomial<AES>>>();
    // The binary degree-one index is the coordinate word, and the residue
    // covers exactly the prime subfield.
    residue_round_trip::<FiniteField<2, 1, Polynomial<3>>>(2);
    residue_round_trip::<FiniteField<2, 8, Polynomial<AES>>>(2);
    residue_rejects_aliases::<FiniteField<2, 8, Polynomial<AES>>>(&[256, 512, u64::MAX]);
}

#[test]
fn extension_rows_round_trip_every_index() {
    struct Gf4Spec;
    impl ExtensionSpec<2> for Gf4Spec {
        type Base = FiniteField<2, 1, Polynomial<3>>;
        type Storage = Components;
        const NAME: &'static str = "GF(4)";
        const RELATION: Relation = Relation::from_coordinates(&[1, 1]);
    }
    struct Gf9Spec;
    impl ExtensionSpec<2> for Gf9Spec {
        type Base = FiniteField<3, 1, Residue>;
        type Storage = Components;
        const NAME: &'static str = "GF(9)";
        const RELATION: Relation = Relation::from_coordinates(&[1, 0]);
    }
    struct Gf25Spec;
    impl ExtensionSpec<2> for Gf25Spec {
        type Base = FiniteField<5, 1, Residue>;
        type Storage = Components;
        const NAME: &'static str = "GF(25) as x^2 + 4x + 2";
        const RELATION: Relation = Relation::from_coordinates(&[2, 4]);
    }
    struct Gf49Spec;
    impl ExtensionSpec<2> for Gf49Spec {
        type Base = FiniteField<7, 1, Residue>;
        type Storage = Components;
        const NAME: &'static str = "GF(49) as x^2 - 3";
        const RELATION: Relation = Relation::from_coordinates(&[4, 0]);
    }
    struct Gf81QuarticSpec;
    impl ExtensionSpec<4> for Gf81QuarticSpec {
        type Base = FiniteField<3, 1, Residue>;
        type Storage = Components;
        const NAME: &'static str = "GF(81) as x^4 + 2x^2 + 2";
        const RELATION: Relation = Relation::from_coordinates(&[2, 0, 2, 0]);
    }
    index_round_trip::<FiniteField<2, 2, Extension<Gf4Spec, 2>>>();
    index_round_trip::<FiniteField<3, 2, Extension<Gf9Spec, 2>>>();
    index_round_trip::<FiniteField<5, 2, Extension<Gf25Spec, 2>>>();
    index_round_trip::<FiniteField<7, 2, Extension<Gf49Spec, 2>>>();
    index_round_trip::<FiniteField<3, 4, Extension<Gf81QuarticSpec, 4>>>();
    residue_round_trip::<FiniteField<2, 2, Extension<Gf4Spec, 2>>>(2);
    residue_round_trip::<FiniteField<3, 2, Extension<Gf9Spec, 2>>>(3);
    residue_round_trip::<FiniteField<5, 2, Extension<Gf25Spec, 2>>>(5);
    residue_round_trip::<FiniteField<7, 2, Extension<Gf49Spec, 2>>>(7);
    residue_matches_repeated_addition::<FiniteField<3, 2, Extension<Gf9Spec, 2>>>(3);
    residue_matches_repeated_addition::<FiniteField<5, 2, Extension<Gf25Spec, 2>>>(5);
    // Off the prime subfield the readout is `None`, counted across the
    // row: every non-constant index reads back `None`.
    let off = Elem::<FiniteField<3, 2, Extension<Gf9Spec, 2>>>::from_index(4).unwrap();
    assert_eq!(off.to_residue(), None);
    let mut none_count = 0;
    for index in 0..9u128 {
        if Elem::<FiniteField<3, 2, Extension<Gf9Spec, 2>>>::from_index(index)
            .unwrap()
            .to_residue()
            .is_none()
        {
            none_count += 1;
        }
    }
    assert_eq!(none_count, 9 - 3);
}

#[test]
fn normal_seven_two_marks_the_index_residue_split() {
    type Row = FiniteField<2, 2, Normal<7, 2>>;
    // The normal basis one is the sum of the basis vectors, index 3, while
    // its prime-subfield value is residue 1.
    let one = Elem::<Row>::ONE;
    assert_eq!(one.to_index(), 3);
    assert_eq!(one.to_residue(), Some(1));
    assert_eq!(Elem::<Row>::from_index(3).unwrap(), one);
    assert_eq!(Elem::<Row>::from_residue(1).unwrap(), one);
}

#[test]
fn quad_mersenne31_index_is_real_plus_imaginary_times_p() {
    const P: u64 = 0x7FFF_FFFF;
    // Limbs stay below the modulus, so the index is `re + im * p`, and
    // decoding the index recovers the limbs.
    for (re, im) in [(0u64, 0u64), (1, 0), (0, 1), (1, 1), (P - 1, P - 1)] {
        let element = Elem::<QuadMersenne31>::from_raw([re as u32, im as u32]);
        let index = re as u128 + im as u128 * P as u128;
        assert_eq!(element.to_index(), index);
        assert_eq!(Elem::<QuadMersenne31>::from_index(index).unwrap(), element);
    }
    assert!(matches!(
        Elem::<QuadMersenne31>::from_index(P as u128 * P as u128),
        Err(RangeError { .. })
    ));
    // The prime subfield is the real axis.
    assert_eq!(
        Elem::<QuadMersenne31>::from_residue(5)
            .unwrap()
            .to_residue(),
        Some(5)
    );
    assert_eq!(
        Elem::<QuadMersenne31>::from_index(P as u128)
            .unwrap()
            .to_residue(),
        None
    );
}

#[test]
fn complex_mersenne31_shares_the_quad_mersenne31_index() {
    type Spelled = FiniteField<0x7FFF_FFFF, 2, Extension<ComplexMersenne31, 2>>;
    let element = Elem::<Spelled>::from_raw([3, 5]);
    assert_eq!(
        element.to_index(),
        Elem::<QuadMersenne31>::from_raw([3, 5]).to_index()
    );
}

#[test]
fn widest_prime_rows_agree_with_double_and_add() {
    const P: u64 = 0xFFFF_FFFF_FFFF_FFC5;
    type Row = FiniteField<P, 1, Residue>;
    // `from_residue(n)` equals the double-and-add multiple of one over
    // sampled residues, accumulating `ONE` into a binary decomposition.
    for n in [0u64, 1, 2, 3, 17, 255, 65535, P - 1, P - 2, u64::MAX % P] {
        let mut acc = Elem::<Row>::ZERO;
        let mut bit = 1u64;
        let mut addend = Elem::<Row>::ONE;
        while bit != 0 {
            if n & bit != 0 {
                acc += addend;
            }
            addend += addend;
            bit = bit.wrapping_mul(2);
            if bit == 0 {
                break;
            }
        }
        assert_eq!(Elem::<Row>::from_residue(n).unwrap(), acc, "residue {n}");
    }
    assert!(matches!(
        Elem::<Row>::from_residue(P),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Row>::from_residue(u64::MAX),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Row>::from_index(P as u128),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Row>::from_index(u128::MAX),
        Err(RangeError { .. })
    ));
    // At degree one the index is the ordinary residue.
    assert_eq!(Elem::<Row>::from_residue(17).unwrap().to_index(), 17);
}
#[test]
fn mersenne31_rejects_the_shifted_alias() {
    residue_rejects_aliases::<Mersenne31>(&[1 << 31, 1 << 32, u64::MAX]);
    assert!(matches!(
        Elem::<Mersenne31>::from_residue(0x7FFF_FFFF),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Mersenne31>::from_index(0x7FFF_FFFF),
        Err(RangeError { .. })
    ));
}

#[test]
fn residue_at_two_matches_binary_degree_one() {
    type Res2 = FiniteField<2, 1, Residue>;
    type Bin1 = FiniteField<2, 1, Polynomial<3>>;
    // Equal residues name equal values, and equal words name equal
    // indices, across the two degree-one presentations.
    for residue in 0..2u64 {
        assert_eq!(
            Elem::<Res2>::from_residue(residue).unwrap().to_residue(),
            Elem::<Bin1>::from_residue(residue).unwrap().to_residue(),
        );
    }
    for index in 0..2u128 {
        assert_eq!(
            Elem::<Res2>::from_index(index).unwrap().to_index(),
            Elem::<Bin1>::from_index(index).unwrap().to_index(),
        );
    }
}

struct GoldilocksSquareSpec;
impl ExtensionSpec<2> for GoldilocksSquareSpec {
    type Base = Goldilocks;
    type Storage = Components;
    const NAME: &'static str = "GF(p^2) over Goldilocks";
    // `t^2 - 7`: seven is a quadratic nonresidue, per the reference suite.
    const RELATION: Relation = Relation::from_coordinates(&[0xFFFF_FFFF_0000_0001 - 7, 0]);
}

#[test]
fn goldilocks_quadratic_indices_reach_the_order_edge() {
    type Row = FiniteField<0xFFFF_FFFF_0000_0001, 2, Extension<GoldilocksSquareSpec, 2>>;
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    // The last index names `(p - 1, p - 1)`: both components at their
    // maximum, ruling out a transposed digit order.
    let top = Elem::<Row>::from_index(Row::ORDER - 1).unwrap();
    assert_eq!(top.to_index(), Row::ORDER - 1);
    assert_eq!(
        <Row as ExtensionField<2>>::to_components(top),
        [
            Elem::<Goldilocks>::from_residue(P - 1).unwrap(),
            Elem::<Goldilocks>::from_residue(P - 1).unwrap(),
        ]
    );
    for index in [Row::ORDER - 1, Row::ORDER - 2] {
        assert_eq!(Elem::<Row>::from_index(index).unwrap().to_index(), index);
    }
    assert!(matches!(
        Elem::<Row>::from_index(Row::ORDER),
        Err(RangeError { .. })
    ));
}

// ---------------------------------------------------------------------------
// Index conversions at the total degree cap: GF(3^64)
// ---------------------------------------------------------------------------

struct G3e4Spec;
impl ExtensionSpec<4> for G3e4Spec {
    type Base = FiniteField<3, 1, Residue>;
    type Storage = Components;
    const NAME: &'static str = "GF(3^4) as x^4 + 2x^2 + 2";
    const RELATION: Relation = Relation::from_coordinates(&[2, 0, 2, 0]);
}
type G3e4 = FiniteField<3, 4, Extension<G3e4Spec, 4>>;

struct G3e8Spec;
impl ExtensionSpec<2> for G3e8Spec {
    type Base = G3e4;
    type Storage = Components;
    const NAME: &'static str = "GF(3^8) as t^2 - x";
    const RELATION: Relation = Relation::from_coordinates(&[0, 1, 0, 0, 0, 0, 0, 0]);
}
type G3e8 = FiniteField<3, 8, Extension<G3e8Spec, 2>>;

struct G3e16Spec;
impl ExtensionSpec<2> for G3e16Spec {
    type Base = G3e8;
    type Storage = Components;
    const NAME: &'static str = "GF(3^16) as t^2 - s^4";
    const RELATION: Relation =
        Relation::from_coordinates(&[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
}
type G3e16 = FiniteField<3, 16, Extension<G3e16Spec, 2>>;

struct G3e32Spec;
impl ExtensionSpec<2> for G3e32Spec {
    type Base = G3e16;
    type Storage = Components;
    const NAME: &'static str = "GF(3^32) as t^2 - s^8";
    const RELATION: Relation = Relation::from_coordinates(&[
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    ]);
}
type G3e32 = FiniteField<3, 32, Extension<G3e32Spec, 2>>;

struct G3e64Spec;
impl ExtensionSpec<2> for G3e64Spec {
    type Base = G3e32;
    type Storage = Components;
    const NAME: &'static str = "GF(3^64) as t^2 - s^16";
    const RELATION: Relation = Relation::from_coordinates(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ]);
}
type G3e64 = FiniteField<3, 64, Extension<G3e64Spec, 2>>;

#[test]
fn degree_64_odd_row_round_trips_indices_at_the_cap() {
    type Row = G3e64;
    assert_eq!(Row::DEGREE, 64);
    // The identities convert: zero and one fill the shared buffer exactly.
    assert_eq!(Elem::<Row>::ZERO.to_index(), 0);
    assert_eq!(Elem::<Row>::ONE.to_index(), 1);
    assert_eq!(Elem::<Row>::from_index(0).unwrap(), Elem::<Row>::ZERO);
    assert_eq!(Elem::<Row>::from_index(1).unwrap(), Elem::<Row>::ONE);
    // Boundaries round-trip: the last index names all-`p - 1` coordinates,
    // ruling out a transposed digit order.
    for index in [0u128, 1, 2, Row::ORDER - 1, Row::ORDER - 2] {
        let element = Elem::<Row>::from_index(index).unwrap();
        assert_eq!(element.to_index(), index, "index {index}");
    }
    assert!(matches!(
        Elem::<Row>::from_index(Row::ORDER),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Row>::from_index(u128::MAX),
        Err(RangeError { .. })
    ));
    // Deterministic samples across the full width: a fixed-seed stream
    // reduced below the order, each round-tripping through the conversion.
    let mut state = 0x243F_6A88_85A3_08D3u128;
    for _ in 0..64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let index = state % Row::ORDER;
        let element = Elem::<Row>::from_index(index).unwrap();
        assert_eq!(element.to_index(), index, "sampled index {index}");
    }
}

// ---------------------------------------------------------------------------
// Binary index differential: the index is the row's own coordinate word
// ---------------------------------------------------------------------------

/// The stride walk over a wide row samples about this many indices.
const BINARY_WIDE_SAMPLES: u128 = 2048;

/// Checks one binary row's index contract: the index is the flattened
/// coordinate word, rebuilt here from the row's own raw form, and addition
/// is XOR on the index. `word` reads the coordinate word independently of
/// the index conversion; `from_word` rebuilds an element from it.
fn binary_index_differential<F: Field>(
    word: impl Fn(Elem<F>) -> u64,
    from_word: impl Fn(u64) -> Elem<F>,
) {
    assert!(
        F::ORDER <= 1 << 64,
        "a binary index fits one coordinate word"
    );
    let check = |index: u128| {
        let element = Elem::<F>::from_index(index).expect("index below the order");
        assert_eq!(element.to_index(), index, "to_index {index:#x}");
        assert_eq!(word(element), index as u64, "coordinate word {index:#x}");
        assert_eq!(from_word(index as u64), element, "from word {index:#x}");
    };
    let order = F::ORDER;
    assert!(matches!(
        Elem::<F>::from_index(order),
        Err(RangeError { .. })
    ));
    if order <= 1 << 16 {
        for index in 0..order {
            check(index);
        }
    } else {
        for index in [0, 1, 2, order / 2 - 1, order / 2, order - 2, order - 1] {
            check(index);
        }
        let stride = (order / BINARY_WIDE_SAMPLES).max(1);
        let mut index = 0;
        while index < order {
            check(index);
            index += stride;
        }
        for bit in 0..64u32 {
            let index = u128::from(1u64 << bit);
            if index < order {
                check(index);
            }
        }
        for prefix in 1..=64u32 {
            let index = if prefix == 64 {
                u128::from(u64::MAX)
            } else {
                u128::from((1u64 << prefix) - 1)
            };
            if index < order {
                check(index);
            }
        }
    }
    // Addition is XOR on the coordinate index across sampled pairs.
    let mut samples: Vec<u128> = [
        0u128,
        1,
        2,
        3,
        order / 2,
        order / 2 + 1,
        order - 2,
        order - 1,
    ]
    .into_iter()
    .filter(|&index| index < order)
    .collect();
    let mut state = 0x243F_6A88_85A3_08D3u128;
    while samples.len() < 12 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        samples.push(state % order);
    }
    for &left in &samples {
        for &right in &samples {
            let left_element = Elem::<F>::from_index(left).expect("index below the order");
            let right_element = Elem::<F>::from_index(right).expect("index below the order");
            assert_eq!(
                (left_element + right_element).to_index(),
                left_element.to_index() ^ right_element.to_index(),
                "addition {left:#x} + {right:#x}",
            );
        }
    }
}

/// Runs the binary index differential for one flat row, whose raw word is
/// the coordinate word.
macro_rules! flat_binary_index_differential {
    ($row:ty, $raw:ty) => {
        binary_index_differential::<$row>(
            |element| u64::from(element.to_raw()),
            |word| Elem::<$row>::from_raw(<$raw>::try_from(word).unwrap()),
        );
    };
}

/// Runs the binary index differential for one quadratic extension: the two
/// base components pack into the coordinate word, least significant first.
macro_rules! quadratic_binary_index_differential {
    ($row:ty, $base:ty, $base_raw:ty, $base_degree:literal) => {
        binary_index_differential::<$row>(
            |element| {
                let [low, high] = <$row as ExtensionField<2>>::to_components(element);
                let low = u64::from(low.to_raw());
                let high = u64::from(high.to_raw());
                low | (high << $base_degree)
            },
            |word| {
                let low = <$base_raw>::try_from(word & ((1u64 << $base_degree) - 1)).unwrap();
                let high = <$base_raw>::try_from(word >> $base_degree).unwrap();
                <$row as ExtensionField<2>>::from_components([
                    Elem::<$base>::from_raw(low),
                    Elem::<$base>::from_raw(high),
                ])
            },
        );
    };
}

/// Runs the binary index differential for one cubic extension over GF(2).
macro_rules! cubic_binary_index_differential {
    ($row:ty, $base:ty) => {
        binary_index_differential::<$row>(
            |element| {
                let [low, middle, high] = <$row as ExtensionField<3>>::to_components(element);
                u64::from(low.to_raw())
                    | (u64::from(middle.to_raw()) << 1)
                    | (u64::from(high.to_raw()) << 2)
            },
            |word| {
                <$row as ExtensionField<3>>::from_components([
                    Elem::<$base>::from_raw((word & 0b001) as u8),
                    Elem::<$base>::from_raw(((word >> 1) & 0b001) as u8),
                    Elem::<$base>::from_raw(((word >> 2) & 0b001) as u8),
                ])
            },
        );
    };
}

/// `t^2 + t + 0x2C` over the AES byte field, in component storage.
#[derive(Clone, Copy)]
struct Gf16CustomComponents;

impl ExtensionSpec<2> for Gf16CustomComponents {
    type Base = FiniteField<2, 8, Polynomial<AES>>;
    type Storage = Components;
    const NAME: &'static str = "custom component GF(2^16)";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 8, Polynomial<AES>>>(&[0x2C, 0x01]);
}

/// `t^3 + t + 1` over GF(2), in component storage.
#[derive(Clone, Copy)]
struct Gf3CubicComponents;

impl ExtensionSpec<3> for Gf3CubicComponents {
    type Base = FiniteField<2, 1, Polynomial<3>>;
    type Storage = Components;
    const NAME: &'static str = "custom component GF(2^3)";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 1, Polynomial<3>>>(&[1, 1, 0]);
}

/// `t^3 + t + 1` over GF(2), in padded packed storage.
#[derive(Clone, Copy)]
struct Gf3CubicPacked;

impl ExtensionSpec<3> for Gf3CubicPacked {
    type Base = FiniteField<2, 1, Polynomial<3>>;
    type Storage = PackedPadded<u8>;
    const NAME: &'static str = "custom packed GF(2^3)";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 1, Polynomial<3>>>(&[1, 1, 0]);
}

#[test]
fn binary_index_matches_the_coordinate_word_across_families() {
    // Flat polynomial, normal, and Cantor rows: the raw word is the index.
    flat_binary_index_differential!(FiniteField<2, 1, Polynomial<3>>, u8);
    flat_binary_index_differential!(FiniteField<2, 2, Polynomial<0x7>>, u8);
    flat_binary_index_differential!(FiniteField<2, 2, Normal<7, 2>>, u8);
    flat_binary_index_differential!(FiniteField<2, 2, Cantor<7, 2>>, u8);
    flat_binary_index_differential!(FiniteField<2, 4, Polynomial<0x13>>, u8);
    flat_binary_index_differential!(FiniteField<2, 4, Normal<0x13, 8>>, u8);
    flat_binary_index_differential!(FiniteField<2, 4, Cantor<0x13, 8>>, u8);
    flat_binary_index_differential!(FiniteField<2, 8, Polynomial<AES>>, u8);
    flat_binary_index_differential!(FiniteField<2, 16, Polynomial<0x1100B>>, u16);
    flat_binary_index_differential!(FiniteField<2, 32, Polynomial<0x1000000C5>>, u32);
    flat_binary_index_differential!(FiniteField<2, 64, Polynomial<0x1000000000000001B>>, u64);

    // The Rijndael tower, from the AES byte field to degree 64.
    quadratic_binary_index_differential!(
        FiniteField<2, 16, Extension<Rijndael16, 2>>,
        FiniteField<2, 8, Polynomial<AES>>,
        u8,
        8
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 32, Extension<Rijndael32, 2>>,
        FiniteField<2, 16, Extension<Rijndael16, 2>>,
        u16,
        16
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 64, Extension<Rijndael64, 2>>,
        FiniteField<2, 32, Extension<Rijndael32, 2>>,
        u32,
        32
    );

    // The Fan-Paar tower, from GF(2) to degree 64.
    quadratic_binary_index_differential!(
        FiniteField<2, 2, Extension<FanPaar2, 2>>,
        FiniteField<2, 1, Polynomial<3>>,
        u8,
        1
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 4, Extension<FanPaar4, 2>>,
        FiniteField<2, 2, Extension<FanPaar2, 2>>,
        u8,
        2
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 8, Extension<FanPaar8, 2>>,
        FiniteField<2, 4, Extension<FanPaar4, 2>>,
        u8,
        4
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 16, Extension<FanPaar16, 2>>,
        FiniteField<2, 8, Extension<FanPaar8, 2>>,
        u8,
        8
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 32, Extension<FanPaar32, 2>>,
        FiniteField<2, 16, Extension<FanPaar16, 2>>,
        u16,
        16
    );
    quadratic_binary_index_differential!(
        FiniteField<2, 64, Extension<FanPaar64, 2>>,
        FiniteField<2, 32, Extension<FanPaar32, 2>>,
        u32,
        32
    );

    // User-defined characteristic-two extensions: component storage at
    // relative degrees two and three, and padded packed storage.
    quadratic_binary_index_differential!(
        FiniteField<2, 16, Extension<Gf16CustomComponents, 2>>,
        FiniteField<2, 8, Polynomial<AES>>,
        u8,
        8
    );
    cubic_binary_index_differential!(
        FiniteField<2, 3, Extension<Gf3CubicComponents, 3>>,
        FiniteField<2, 1, Polynomial<3>>
    );
    cubic_binary_index_differential!(
        FiniteField<2, 3, Extension<Gf3CubicPacked, 3>>,
        FiniteField<2, 1, Polynomial<3>>
    );
}
