//! Degree-64 relations over GF(2), compiled with the default const-eval lint.

use fgf::binary::Gf1;
use fgf::extension::ExtensionField;
use fgf::{Elem, FieldBuffer, FieldElem, ops};

fgf::field! {
    /// Sparse primitive polynomial `x^64 + x^4 + x^3 + x + 1` (`0x1b`).
    pub BinarySparse64 = binary(0x1_0000_0000_0000_001b);
    /// Dense irreducible polynomial `x^64 + 0xa1c6_7ae0_5c18_5c83`.
    pub BinaryDense64 = binary(0x1_a1c6_7ae0_5c18_5c83);

    /// Packed degree-64 extension over `Gf1` with the sparse relation `0x1b`.
    pub ExtSparse64 = extension(
        Gf1,
        [
            1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        storage = packed,
    );

    /// Packed degree-64 extension over `Gf1` with the dense relation `0xa1c6_7ae0_5c18_5c83`.
    pub ExtDense64 = extension(
        Gf1,
        [
            1, 1, 0, 0, 0, 0, 0, 1,
            0, 0, 1, 1, 1, 0, 1, 0,
            0, 0, 0, 1, 1, 0, 0, 0,
            0, 0, 1, 1, 1, 0, 1, 0,
            0, 0, 0, 0, 0, 1, 1, 1,
            0, 1, 0, 1, 1, 1, 1, 0,
            0, 1, 1, 0, 0, 0, 1, 1,
            1, 0, 0, 0, 0, 1, 0, 1,
        ],
        storage = packed,
    );
}

const _: Elem<BinarySparse64> = Elem::<BinarySparse64>::ZERO;
const _: Elem<BinaryDense64> = Elem::<BinaryDense64>::ZERO;
const _: Elem<ExtSparse64> = Elem::<ExtSparse64>::ZERO;
const _: Elem<ExtDense64> = Elem::<ExtDense64>::ZERO;

// Carryless multiplication and long division supply a reference independent
// of the descriptor's component arithmetic and relation validator.
fn reference(left: u64, right: u64, low: u64) -> u64 {
    let mut product = 0u128;
    for bit in 0..64 {
        if right & (1u64 << bit) != 0 {
            product ^= u128::from(left) << bit;
        }
    }
    let modulus = (1u128 << 64) | u128::from(low);
    for bit in (64..128).rev() {
        if product & (1u128 << bit) != 0 {
            product ^= modulus << (bit - 64);
        }
    }
    u64::try_from(product).unwrap()
}

fn exercise_row<F: FieldBuffer<Raw = u64>>(low: u64) {
    let words = [0, u64::MAX, 1 << 63, 0x1234_5678_9abc_def0];
    let coefficient = (1 << 63) | 7;
    let mut source = [0; 32];
    let mut expected = [0; 32];
    for (i, word) in words.into_iter().enumerate() {
        source[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
        expected[i * 8..i * 8 + 8]
            .copy_from_slice(&reference(word, coefficient, low).to_le_bytes());
    }
    let mut destination = [0xa5; 32];
    let coefficient = Elem::<F>::from_raw(coefficient);
    ops::mul_into::<F>(&mut destination, coefficient, &source);
    assert_eq!(destination, expected);
    ops::mul_add::<F>(&mut destination, coefficient, &source);
    assert_eq!(destination, [0; 32]);
    let prepared = ops::Coeff::<F>::new(coefficient);
    ops::mul_add_with::<F>(&mut destination, &prepared, &source);
    assert_eq!(destination, expected);
    assert_eq!(F::DEGREE, 64);
    assert!((coefficient * coefficient.inv()).is_one());
}

pub fn exercise() {
    exercise_row::<BinarySparse64>(0x1b);
    exercise_row::<BinaryDense64>(0xa1c6_7ae0_5c18_5c83);
    exercise_row::<ExtSparse64>(0x1b);
    exercise_row::<ExtDense64>(0xa1c6_7ae0_5c18_5c83);

    let comp = <ExtDense64 as ExtensionField<64>>::to_components(Elem::<ExtDense64>::from_raw(
        0xa1c6_7ae0_5c18_5c83,
    ));
    assert_eq!(
        <ExtDense64 as ExtensionField<64>>::from_components(comp).to_raw(),
        0xa1c6_7ae0_5c18_5c83
    );
}

#[cfg(not(test))]
fn main() {
    exercise();
    println!("degree64_consumer: sparse and dense relations pass bulk arithmetic");
}
