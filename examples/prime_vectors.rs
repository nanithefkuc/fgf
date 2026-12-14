//! Pointwise products, [`FieldSlice`] views, and fused butterflies over prime fields.
//!
//! Run with `just example prime_vectors`. Packed prime operations accept any
//! lane bit pattern and emit canonical lanes. `HasTwoAdicRoot` provides the
//! primitive `2^k`-th root of unity for fused multiplicative DIT/DIF
//! butterflies.

#![forbid(unsafe_code)]

use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{
    Elem, Field, FieldBuffer, FieldElem, HasTwoAdicRoot, backend_for,
    ops::{self, FieldSlice},
};

/// The Mersenne31 characteristic, read through `Field::CHARACTERISTIC`.
fn m31_characteristic() -> u32 {
    u32::try_from(Mersenne31::CHARACTERISTIC.limb(0))
        .expect("the Mersenne31 characteristic fits its lane")
}

/// The Goldilocks characteristic, read through `Field::CHARACTERISTIC`.
fn gld_characteristic() -> u64 {
    Goldilocks::CHARACTERISTIC.limb(0)
}

fn main() {
    // from_raw reduces the stored lane; noncanonical aliases such as the
    // modulus itself land on the same element as zero.
    let m = [0, 1, m31_characteristic() + 7, u32::MAX].map(Elem::<Mersenne31>::from_raw);
    combine::<Mersenne31>(
        m,
        [2, 3, 5, 8].map(Elem::<Mersenne31>::from_raw),
        Elem::<Mersenne31>::from_raw(13),
    );

    let g = [0, 1, gld_characteristic() + 7, u64::MAX].map(Elem::<Goldilocks>::from_raw);
    combine::<Goldilocks>(
        g,
        [2, 3, 5, 8].map(Elem::<Goldilocks>::from_raw),
        Elem::<Goldilocks>::from_raw(13),
    );

    // QuadMersenne31 has two canonical u32 limbs per element, in [re, im]
    // order. A raw byte stream is not automatically a valid evaluation vector.
    let q = [
        [0, 0],
        [1, 2],
        [m31_characteristic() + 7, 11],
        [u32::MAX, u32::MAX],
    ]
    .map(Elem::<QuadMersenne31>::from_raw);
    combine::<QuadMersenne31>(
        q,
        [[2, 1], [3, 4], [5, 6], [8, 9]].map(Elem::<QuadMersenne31>::from_raw),
        Elem::<QuadMersenne31>::from_raw([13, 17]),
    );

    // Fused multiplicative DIT + DIF butterfly round-trip using a two-adic root.
    let lo_elems = [1, 2, 3, 4].map(Elem::<Goldilocks>::from_raw);
    let hi_elems = [5, 6, 7, 8].map(Elem::<Goldilocks>::from_raw);
    let mut lo = ops::pack_to_vec::<Goldilocks>(&lo_elems);
    let mut hi = ops::pack_to_vec::<Goldilocks>(&hi_elems);
    let w = pick_two_adic_root::<Goldilocks>(3);
    let w_inv = w.inv();
    ops::butterfly_dit_assign::<Goldilocks>(&mut lo, &mut hi, w);
    ops::butterfly_dif_assign::<Goldilocks>(&mut lo, &mut hi, w_inv);

    let mut round_lo = [Elem::<Goldilocks>::ZERO; 4];
    let mut round_hi = [Elem::<Goldilocks>::ZERO; 4];
    ops::unpack::<Goldilocks>(&mut round_lo, &lo);
    ops::unpack::<Goldilocks>(&mut round_hi, &hi);
    let two = Elem::<Goldilocks>::from_raw(2);
    for i in 0..4 {
        assert_eq!(round_lo[i], lo_elems[i] * two);
        assert_eq!(round_hi[i], hi_elems[i] * two);
    }
    println!("Goldilocks DIT->DIF fused butterfly round-trip scaled by 2 verified.");
}

fn pick_two_adic_root<F: HasTwoAdicRoot>(log_n: u32) -> Elem<F> {
    Elem::<F>::two_adic_root(log_n).expect("requested root fits F::TWO_ADICITY")
}

fn combine<F: FieldBuffer>(a: [Elem<F>; 4], b: [Elem<F>; 4], challenge: Elem<F>) {
    let packed_a = ops::pack_to_vec::<F>(&a);
    let packed_b = ops::pack_to_vec::<F>(&b);
    let mut output = vec![0u8; packed_a.len()];
    let prepared = ops::Coeff::<F>::new(challenge);

    // Element-typed non-owning views over packed buffers measure length and
    // index operations in elements rather than bytes.
    let slice_a = FieldSlice::<F>::from_bytes(&packed_a);
    assert_eq!(slice_a.len(), 4);
    assert_eq!(slice_a.decode_at(2), a[2]);

    // output[i] = a[i]*b[i] + challenge*a[i].
    ops::mul_elementwise_into::<F>(&mut output, &packed_a, &packed_b);
    ops::mul_add_with::<F>(&mut output, &prepared, &packed_a);
    let mut elements = [Elem::<F>::ZERO; 4];
    ops::unpack::<F>(&mut elements, &output);
    let expected = std::array::from_fn(|i| a[i] * b[i] + challenge * a[i]);
    assert_eq!(elements, expected);

    // FieldSlice PartialEq compares decoded field values across canonical or
    // non-canonical representations.
    let mut expected_bytes = vec![0u8; packed_a.len()];
    ops::pack::<F>(&mut expected_bytes, &expected);
    assert_eq!(
        FieldSlice::<F>::from_bytes(&output),
        FieldSlice::<F>::from_bytes(&expected_bytes)
    );

    // Prime-field subtraction is modular subtraction, not bytewise XOR.
    ops::sub_assign::<F>(&mut output, &packed_a);
    ops::unpack::<F>(&mut elements, &output);
    assert_eq!(elements, std::array::from_fn(|i| expected[i] - a[i]));
    println!(
        "{} ({:?}): a*b + challenge*a - a = {elements:?}",
        F::NAME,
        backend_for::<F>()
    );
}
