//! Residue and index conversions across every row family.
//!
//! `from_residue`/`to_residue` name the prime-subfield value independently
//! of presentation; `from_index`/`to_index` name the presentation index,
//! the flattened prime-subfield coordinates as base-characteristic digits.

use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1,
    Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::{ExtensionField, QuadMersenne31};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldElem, Integer, Nat, RangeError};

fgf::field! {
    pub Res3 = prime(3);
    pub Res5 = prime(5);
    pub Res7 = prime(7);
    pub ResWide = prime(0xFFFF_FFFF_FFFF_FFC5);

    pub Poly2 = binary(0x7);
    pub Norm2 = binary(0x7, basis = normal(0x2));
    pub Cant2 = binary(0x7, basis = cantor(0x2));
    pub Poly4 = binary(0x13);
    pub Norm4 = binary(0x13, basis = normal(0x8));
    pub Cant4 = binary(0x13, basis = cantor(0x8));
    pub Poly16 = binary(0x1100B);
    pub Poly32 = binary(0x1000000C5);
    pub Poly64 = binary(0x1_0000_0000_0000_001b);

    pub Gf4Ext = extension(Gf1, [1, 1]);
    pub Gf9 = extension(Res3, [1, 0]);
    pub Gf25 = extension(Res5, [2, 4]);
    pub Gf49 = extension(Res7, [4, 0]);
    pub Gf81Quartic = extension(Res3, [2, 0, 2, 0]);

    pub GoldilocksSquare = extension(Goldilocks, [0xFFFF_FFFE_FFFF_FFFA, 0]);

    pub G3e4 = extension(Res3, [2, 0, 2, 0]);
    pub G3e8 = extension(G3e4, [[0, 1, 0, 0], 0]);
    pub G3e16 = extension(G3e8, [[0, [1, 0, 0, 0]], 0]);
    pub G3e32 = extension(G3e16, [[0, [0, [1, 0, 0, 0]]], 0]);
    pub G3e64 = extension(G3e32, [[0, [0, [0, [1, 0, 0, 0]]]], 0]);

    pub Gf16CustomComponents = extension(Aes8, [0x2C, 0x01], storage = components);
    pub Gf8CubicComponents = extension(Gf1, [1, 1, 0], storage = components);
    pub Gf8CubicPacked = extension(Gf1, [1, 1, 0], storage = packed);
}

#[allow(clippy::cast_possible_truncation)]
fn from_idx_u128<F: Field>(index: u128) -> Result<Elem<F>, RangeError> {
    let lo = index as u64;
    let hi = (index >> 64) as u64;
    let limbs = [lo, hi];
    if hi != 0 {
        Elem::<F>::from_index(Nat::from_limbs(&limbs))
    } else {
        Elem::<F>::from_index(lo)
    }
}

fn nat_u128(n: Nat<'_>) -> u128 {
    u128::from(n.limb(0)) | (u128::from(n.limb(1)) << 64)
}

fn to_idx_u128<F: Field>(e: Elem<F>) -> u128 {
    nat_u128(e.to_index().as_nat())
}

fn to_res_u64<F: Field>(e: Elem<F>) -> Option<u64> {
    e.to_residue().map(|r| r.as_nat().limb(0))
}

fn index_round_trip<F: Field>() {
    let order = nat_u128(F::ORDER);
    for index in 0..order {
        let element = from_idx_u128::<F>(index).unwrap();
        assert_eq!(to_idx_u128(element), index, "index {index}");
    }
    assert!(matches!(
        Elem::<F>::from_index(F::ORDER),
        Err(RangeError { .. })
    ));
    let max_limbs = [u64::MAX, u64::MAX];
    assert!(matches!(
        Elem::<F>::from_index(Nat::from_limbs(&max_limbs)),
        Err(RangeError { .. })
    ));
}

fn residue_round_trip<F: Field>(characteristic: u64) {
    for residue in 0..characteristic {
        let element = Elem::<F>::from_residue(residue).unwrap();
        assert_eq!(to_res_u64(element), Some(residue), "residue {residue}");
    }
    assert!(
        matches!(
            Elem::<F>::from_residue(characteristic),
            Err(RangeError { .. })
        ),
        "characteristic rejected"
    );
}

fn residue_matches_repeated_addition<F: Field>(characteristic: u64) {
    let mut sum = Elem::<F>::ZERO;
    for residue in 0..characteristic {
        assert_eq!(Elem::<F>::from_residue(residue).unwrap(), sum);
        sum += Elem::<F>::ONE;
    }
}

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
    index_round_trip::<Gf1>();
    index_round_trip::<Res3>();
    index_round_trip::<Res5>();
    index_round_trip::<Res7>();
    residue_round_trip::<Gf1>(2);
    residue_round_trip::<Res3>(3);
    residue_round_trip::<Res5>(5);
    residue_round_trip::<Res7>(7);
    residue_matches_repeated_addition::<Gf1>(2);
    residue_matches_repeated_addition::<Res3>(3);
    residue_matches_repeated_addition::<Res5>(5);
    residue_matches_repeated_addition::<Res7>(7);
    for residue in 0..7u64 {
        assert_eq!(
            Elem::<Res7>::from_index(residue).unwrap(),
            Elem::<Res7>::from_residue(residue).unwrap()
        );
    }
    for residue in 0..2u64 {
        assert_eq!(
            Elem::<Gf1>::from_index(residue).unwrap(),
            Elem::<Gf1>::from_residue(residue).unwrap()
        );
    }
}

#[test]
fn binary_rows_round_trip_indices_and_residues() {
    index_round_trip::<Gf1>();
    index_round_trip::<Poly2>();
    index_round_trip::<Norm2>();
    index_round_trip::<Cant2>();
    index_round_trip::<Poly4>();
    index_round_trip::<Norm4>();
    index_round_trip::<Cant4>();
    index_round_trip::<Aes8>();

    residue_round_trip::<Gf1>(2);
    residue_round_trip::<Aes8>(2);
    residue_rejects_aliases::<Aes8>(&[256, 512, u64::MAX]);
}

#[test]
fn extension_rows_round_trip_every_index() {
    index_round_trip::<Gf4Ext>();
    index_round_trip::<Gf9>();
    index_round_trip::<Gf25>();
    index_round_trip::<Gf49>();
    index_round_trip::<Gf81Quartic>();
    residue_round_trip::<Gf4Ext>(2);
    residue_round_trip::<Gf9>(3);
    residue_round_trip::<Gf25>(5);
    residue_round_trip::<Gf49>(7);
    residue_matches_repeated_addition::<Gf9>(3);
    residue_matches_repeated_addition::<Gf25>(5);

    let off = Elem::<Gf9>::from_index(4u64).unwrap();
    assert_eq!(to_res_u64(off), None);
    let mut prime_count = 0usize;
    for index in 0..9u64 {
        if Elem::<Gf9>::from_index(index)
            .unwrap()
            .to_residue()
            .is_some()
        {
            prime_count += 1;
        }
    }
    assert_eq!(prime_count, 3);
}

#[test]
fn normal_seven_two_marks_the_index_residue_split() {
    let one = Elem::<Norm2>::ONE;
    assert_eq!(to_idx_u128(one), 3);
    assert_eq!(to_res_u64(one), Some(1));
    assert_eq!(Elem::<Norm2>::from_index(3u64).unwrap(), one);
    assert_eq!(Elem::<Norm2>::from_residue(1u64).unwrap(), one);
}

#[test]
fn mersenne31_and_quadratic_match_documented_indices() {
    const P: u64 = 0x7FFF_FFFF;
    let max_idx = u128::from(P) * u128::from(P) - 1;
    for index in [
        0u128,
        1,
        2,
        u128::from(P - 1),
        u128::from(P),
        u128::from(P) + 7,
        max_idx,
    ] {
        let element = from_idx_u128::<QuadMersenne31>(index).unwrap();
        assert_eq!(to_idx_u128(element), index);
        assert_eq!(from_idx_u128::<QuadMersenne31>(index).unwrap(), element);
    }
    assert!(matches!(
        from_idx_u128::<QuadMersenne31>(u128::from(P) * u128::from(P)),
        Err(RangeError { .. })
    ));
    assert_eq!(
        Elem::<QuadMersenne31>::from_residue(5u64)
            .unwrap()
            .to_residue(),
        Some(5)
    );
    assert_eq!(
        Elem::<QuadMersenne31>::from_index(P).unwrap().to_residue(),
        None
    );

    let element = <QuadMersenne31 as ExtensionField<2>>::from_components([
        Elem::<Mersenne31>::from_residue(3u64).unwrap(),
        Elem::<Mersenne31>::from_residue(5u64).unwrap(),
    ]);
    assert_eq!(to_idx_u128(element), 5u128 * u128::from(P) + 3);
    assert_eq!(
        element.to_index(),
        Elem::<QuadMersenne31>::from_raw([3, 5]).to_index()
    );
}

#[test]
fn wide_residue_rows_preserve_indices_and_repeated_addition() {
    const WIDE: u64 = 0xFFFF_FFFF_FFFF_FFC5;
    let mut acc = Elem::<ResWide>::ZERO;
    let mut step = Elem::<ResWide>::ONE;
    let mut n = 0u64;
    let k = 1u64 << 62;
    let mut exp = k;
    while exp > 0 {
        if exp & 1 == 1 {
            acc += step;
        }
        step += step;
        exp >>= 1;
    }
    while n < 16 {
        assert_eq!(
            Elem::<ResWide>::from_residue(n).unwrap(),
            acc.inv().inv() * Elem::<ResWide>::ZERO + Elem::<ResWide>::from_raw(n)
        );
        n += 1;
    }
    let _ = k;
    // Double-and-add check at sparse wide residues.
    for val in [0u64, 1, 2, 17, 1u64 << 32, WIDE / 2, WIDE - 2, WIDE - 1] {
        let mut mul_acc = Elem::<ResWide>::ZERO;
        let mut addend = Elem::<ResWide>::ONE;
        let mut v = val;
        while v != 0 {
            if v & 1 == 1 {
                mul_acc += addend;
            }
            addend += addend;
            v >>= 1;
        }
        assert_eq!(
            Elem::<ResWide>::from_residue(val).unwrap(),
            mul_acc,
            "residue {val}"
        );
    }
    assert!(matches!(
        Elem::<ResWide>::from_residue(WIDE),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<ResWide>::from_residue(u64::MAX),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<ResWide>::from_index(WIDE),
        Err(RangeError { .. })
    ));
    assert_eq!(Elem::<ResWide>::from_residue(17u64).unwrap().to_index(), 17);
}

#[test]
fn mersenne31_rejects_the_shifted_alias() {
    assert!(matches!(
        Elem::<Mersenne31>::from_residue(0x7FFF_FFFFu64),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Mersenne31>::from_index(0x7FFF_FFFFu64),
        Err(RangeError { .. })
    ));
}

#[test]
fn goldilocks_quadratic_indices_reach_the_order_edge() {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    let order = nat_u128(GoldilocksSquare::ORDER);
    let top = from_idx_u128::<GoldilocksSquare>(order - 1).unwrap();
    assert_eq!(to_idx_u128(top), order - 1);
    assert_eq!(
        <GoldilocksSquare as ExtensionField<2>>::to_components(top),
        [
            Elem::<Goldilocks>::from_residue(P - 1).unwrap(),
            Elem::<Goldilocks>::from_residue(P - 1).unwrap(),
        ]
    );
    for index in [order - 1, order - 2] {
        assert_eq!(
            to_idx_u128(from_idx_u128::<GoldilocksSquare>(index).unwrap()),
            index
        );
    }
    assert!(matches!(
        from_idx_u128::<GoldilocksSquare>(order),
        Err(RangeError { .. })
    ));
}

#[test]
fn degree_64_odd_row_round_trips_indices_at_the_cap() {
    assert_eq!(G3e64::DEGREE, 64);
    assert_eq!(Elem::<G3e64>::ZERO.to_index(), fgf::Uint::<2>::ZERO);
    assert_eq!(Elem::<G3e64>::ONE.to_index(), fgf::Uint::<2>::from_u128(1));
    assert_eq!(
        Elem::<G3e64>::from_index(0u64).unwrap(),
        Elem::<G3e64>::ZERO
    );
    assert_eq!(Elem::<G3e64>::from_index(1u64).unwrap(), Elem::<G3e64>::ONE);
    let order = nat_u128(G3e64::ORDER);
    for index in [0u128, 1, 2, order - 1, order - 2] {
        let element = from_idx_u128::<G3e64>(index).unwrap();
        assert_eq!(to_idx_u128(element), index, "index {index}");
    }
    assert!(matches!(
        Elem::<G3e64>::from_index(G3e64::ORDER),
        Err(RangeError { .. })
    ));
    let mut state = 0x243F_6A88_85A3_08D3u128;
    for _ in 0..64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let index = state % order;
        let element = from_idx_u128::<G3e64>(index).unwrap();
        assert_eq!(to_idx_u128(element), index, "sampled index {index}");
    }
}

const BINARY_WIDE_SAMPLES: u128 = 2048;

fn binary_index_differential<F: BinaryField>(
    word: impl Fn(Elem<F>) -> u64,
    from_word: impl Fn(u64) -> Elem<F>,
) {
    let order = nat_u128(F::ORDER);
    let exhaustive = order <= 1 << 12;
    let indices: Vec<u128> = if exhaustive {
        (0..order).collect()
    } else {
        (0..BINARY_WIDE_SAMPLES)
            .map(|i| {
                let raw = if i < 64 {
                    i
                } else {
                    (i.wrapping_mul(0x9e37_79b9_7f4a_7c15_9e37_79b9)) % order
                };
                raw % order
            })
            .chain([0, 1, 2, order - 2, order - 1])
            .collect()
    };

    for &index in &indices {
        let element = from_idx_u128::<F>(index).expect("index below the order");
        assert_eq!(to_idx_u128(element), index, "to_index {index:#x}");
        let raw_idx = u64::try_from(index).expect("degree <= 64 index fits in u64");
        assert_eq!(word(element), raw_idx, "word {index:#x}");
        assert_eq!(from_word(raw_idx), element, "from_word {index:#x}");
    }
    assert!(matches!(
        Elem::<F>::from_index(F::ORDER),
        Err(RangeError { .. })
    ));
    // Addition is XOR on the index for sample pairs.
    for &left in indices.iter().take(64) {
        let el_l = from_idx_u128::<F>(left).unwrap();
        for &right in indices.iter().take(64) {
            let el_r = from_idx_u128::<F>(right).unwrap();
            assert_eq!(to_idx_u128(el_l + el_r), left ^ right);
        }
    }
}

#[test]
fn binary_indices_match_flattened_coordinate_words() {
    macro_rules! flat_binary_index_differential {
        ($field:ty, $word:ty) => {
            binary_index_differential::<$field>(
                |element| u64::from(element.to_raw()),
                |word| Elem::<$field>::from_raw(<$word>::try_from(word).expect("fits word")),
            );
        };
    }

    flat_binary_index_differential!(Gf1, u8);
    flat_binary_index_differential!(Poly2, u8);
    flat_binary_index_differential!(Norm2, u8);
    flat_binary_index_differential!(Cant2, u8);
    flat_binary_index_differential!(Poly4, u8);
    flat_binary_index_differential!(Norm4, u8);
    flat_binary_index_differential!(Cant4, u8);
    flat_binary_index_differential!(Aes8, u8);
    flat_binary_index_differential!(Poly16, u16);
    flat_binary_index_differential!(Poly32, u32);
    flat_binary_index_differential!(Poly64, u64);

    macro_rules! quadratic_index_differential {
        ($field:ty, $base:ty) => {
            binary_index_differential::<$field>(
                |element| {
                    let [low, high] = <$field as ExtensionField<2>>::to_components(element);
                    let shift = <$base as Field>::DEGREE;
                    (to_idx_u128(low) as u64) | ((to_idx_u128(high) as u64) << shift)
                },
                |word| {
                    let shift = <$base as Field>::DEGREE;
                    let mask = (1u64 << shift) - 1;
                    <$field as ExtensionField<2>>::from_components([
                        Elem::<$base>::from_index(word & mask).unwrap(),
                        Elem::<$base>::from_index(word >> shift).unwrap(),
                    ])
                },
            );
        };
    }

    quadratic_index_differential!(Rijndael16, Aes8);
    quadratic_index_differential!(Rijndael32, Rijndael16);
    quadratic_index_differential!(Rijndael64, Rijndael32);
    quadratic_index_differential!(FanPaar2, Gf1);
    quadratic_index_differential!(FanPaar4, FanPaar2);
    quadratic_index_differential!(FanPaar8, FanPaar4);
    quadratic_index_differential!(FanPaar16, FanPaar8);
    quadratic_index_differential!(FanPaar32, FanPaar16);
    quadratic_index_differential!(FanPaar64, FanPaar32);
    quadratic_index_differential!(Gf16CustomComponents, Aes8);

    for word in 0..8u64 {
        let element = Elem::<Gf8CubicComponents>::from_index(word).unwrap();
        let [c0, c1, c2] = <Gf8CubicComponents as ExtensionField<3>>::to_components(element);
        assert_eq!(
            u64::from(c0.to_raw()) | (u64::from(c1.to_raw()) << 1) | (u64::from(c2.to_raw()) << 2),
            word
        );
        let packed = Elem::<Gf8CubicPacked>::from_index(word).unwrap();
        assert_eq!(u64::from(packed.to_raw()), word);
    }
}
