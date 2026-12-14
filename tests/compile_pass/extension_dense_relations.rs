//! Dense extension relations validated under the default const-evaluation lint.
//!
//! Const element construction forces validation; runtime field identities and
//! relation evaluation exercise the accepted rows through the public API.

use fgf::extension::ExtensionField;
use fgf::{Elem, Field, FieldElem, Integer};

const GF3_DENSE_40_REL: [u64; 40] = [
    2, 0, 2, 0, 1, 1, 0, 1, 0, 2, 1, 2, 1, 2, 1, 1, 1, 0, 1, 1, 2, 2, 2, 1, 2, 2, 1, 0, 1, 1, 0, 2,
    0, 0, 2, 1, 0, 1, 2, 1,
];
const GF3_DENSE_48_REL: [u64; 48] = [
    2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 2, 0, 2, 2, 0, 1, 1, 2, 2, 2, 1, 1, 2, 0, 2, 0, 1, 1, 0, 2, 0, 2,
    2, 0, 1, 1, 2, 2, 1, 1, 1, 2, 1, 0, 0, 2, 1, 2,
];
const GF3_DENSE_64_REL: [u64; 64] = [
    1, 0, 1, 2, 0, 0, 2, 2, 2, 2, 2, 0, 1, 1, 2, 1, 0, 0, 0, 2, 0, 1, 2, 1, 1, 1, 2, 0, 2, 0, 2, 2,
    2, 0, 0, 2, 2, 2, 0, 0, 2, 0, 2, 0, 2, 1, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 0, 0, 1, 1, 1,
];
const GF9_DENSE_8_REL: [u64; 16] = [1, 0, 1, 0, 0, 2, 0, 1, 1, 0, 2, 0, 0, 0, 0, 2];
const M31_DENSE_4_REL: [u64; 4] = [535_977_110, 860_917_705, 1_097_133_730, 1_919_007_738];

fgf::field! {
    /// Base prime field `GF(3)`.
    pub Prime3 = prime(3);
    /// Residue presentation of `2^31 - 1`.
    pub M31Prime = prime(0x7FFF_FFFF);

    /// GF(3^40) dense irreducible extension.
    pub Gf3Dense40 = extension(
        Prime3,
        [
            2, 0, 2, 0, 1, 1, 0, 1, 0, 2, 1, 2, 1, 2, 1, 1, 1, 0, 1, 1,
            2, 2, 2, 1, 2, 2, 1, 0, 1, 1, 0, 2, 0, 0, 2, 1, 0, 1, 2, 1,
        ],
    );

    /// GF(3^48) dense irreducible extension.
    pub Gf3Dense48 = extension(
        Prime3,
        [
            2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 2, 0, 2, 2, 0, 1, 1, 2, 2, 2, 1, 1, 2, 0,
            2, 0, 1, 1, 0, 2, 0, 2, 2, 0, 1, 1, 2, 2, 1, 1, 1, 2, 1, 0, 0, 2, 1, 2,
        ],
    );

    /// GF(3^64) dense irreducible extension.
    pub Gf3Dense64 = extension(
        Prime3,
        [
            1, 0, 1, 2, 0, 0, 2, 2, 2, 2, 2, 0, 1, 1, 2, 1, 0, 0, 0, 2, 0, 1,
            2, 1, 1, 1, 2, 0, 2, 0, 2, 2, 2, 0, 0, 2, 2, 2, 0, 0, 2, 0, 2, 0,
            2, 1, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 0, 0, 1, 1, 1,
        ],
    );

    /// GF(9) base `t^2 + 1`.
    pub Gf9Base = extension(Prime3, [1, 0]);
    /// GF(9^8) dense irreducible extension.
    pub Gf9Dense8 = extension(
        Gf9Base,
        [[1, 0], [1, 0], [0, 2], [0, 1], [1, 0], [2, 0], [0, 0], [0, 2]],
    );

    /// GF((2^31 - 1)^4) dense irreducible extension.
    pub M31Dense4 = extension(
        M31Prime,
        [535_977_110, 860_917_705, 1_097_133_730, 1_919_007_738],
    );
}

const _: Elem<Gf3Dense40> = Elem::<Gf3Dense40>::ZERO;
const _: Elem<Gf3Dense48> = Elem::<Gf3Dense48>::ZERO;
const _: Elem<Gf3Dense64> = Elem::<Gf3Dense64>::ZERO;
const _: Elem<Gf9Dense8> = Elem::<Gf9Dense8>::ZERO;
const _: Elem<M31Dense4> = Elem::<M31Dense4>::ZERO;

// ---------------------------------------------------------------------------
// Runtime relation and arithmetic checks.

/// The indeterminate of an extension row: component one.
fn row_indeterminate<F: ExtensionField<D>, const D: usize>() -> Elem<F> {
    let mut components = <F as ExtensionField<D>>::to_components(Elem::<F>::ZERO);
    components[1] = Elem::<F::Base>::ONE;
    <F as ExtensionField<D>>::from_components(components)
}

/// Evaluates `t^D + c_{D-1} t^(D-1) + ... + c_0` for a prime-base row and
/// reports whether the defining relation vanishes at `t`.
fn gf3_relation_holds<F: ExtensionField<D, Base = Prime3>, const D: usize>(
    relation: &[u64],
) -> bool {
    let t = row_indeterminate::<F, D>();
    let mut value = Elem::<F>::ZERO;
    let mut index = D;
    while index > 0 {
        index -= 1;
        let mut components = [Elem::<Prime3>::ZERO; D];
        components[0] = Elem::<Prime3>::from_nat_mod_char(relation[index]);
        let coefficient = F::from_components(components);
        value = value * t + coefficient;
    }
    (value + t.pow(u64::try_from(D).expect("degree fits in u64"))).is_zero()
}

/// The GF(9) relative-degree-eight relation, whose coefficients are base
/// coordinates in pairs.
fn gf9_relation_holds(relation: &[u64]) -> bool {
    let t = row_indeterminate::<Gf9Dense8, 8>();
    let mut value = Elem::<Gf9Dense8>::ZERO;
    let mut index = 8;
    while index > 0 {
        index -= 1;
        let coefficient = Gf9Base::from_components([
            Elem::<Prime3>::from_nat_mod_char(relation[2 * index]),
            Elem::<Prime3>::from_nat_mod_char(relation[2 * index + 1]),
        ]);
        let mut components = [Elem::<Gf9Base>::ZERO; 8];
        components[0] = coefficient;
        value = value * t + Gf9Dense8::from_components(components);
    }
    (value + t.pow(8u64)).is_zero()
}

/// The Mersenne31 relative-degree-four relation over the prime presentation.
fn m31_relation_holds(relation: &[u64]) -> bool {
    let t = row_indeterminate::<M31Dense4, 4>();
    let mut value = Elem::<M31Dense4>::ZERO;
    let mut index = 4;
    while index > 0 {
        index -= 1;
        let mut components = [Elem::<M31Prime>::ZERO; 4];
        components[0] = Elem::<M31Prime>::from_nat_mod_char(relation[index]);
        value = value * t + M31Dense4::from_components(components);
    }
    (value + t.pow(4u64)).is_zero()
}

/// Tower arithmetic implied by an irreducible defining relation: the
/// indeterminate is nonzero and invertible, and it satisfies the group law.
fn exercise_tower<F: ExtensionField<D>, const D: usize>() {
    let t = row_indeterminate::<F, D>();
    assert!((t * t.inv()).is_one());
    assert!(t.pow(<F as Field>::GROUP_ORDER.as_nat()).is_one());
    assert_eq!(t.pow(<F as Field>::ORDER), t);
}

pub fn exercise() {
    assert!(gf3_relation_holds::<Gf3Dense40, 40>(&GF3_DENSE_40_REL));
    exercise_tower::<Gf3Dense40, 40>();

    assert!(gf3_relation_holds::<Gf3Dense48, 48>(&GF3_DENSE_48_REL));
    exercise_tower::<Gf3Dense48, 48>();

    assert!(gf3_relation_holds::<Gf3Dense64, 64>(&GF3_DENSE_64_REL));
    exercise_tower::<Gf3Dense64, 64>();

    assert!(gf9_relation_holds(&GF9_DENSE_8_REL));
    exercise_tower::<Gf9Dense8, 8>();

    assert!(m31_relation_holds(&M31_DENSE_4_REL));
    exercise_tower::<M31Dense4, 4>();
}
