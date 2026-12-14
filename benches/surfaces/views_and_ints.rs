//! Surfaces for [`FieldSlice`], chunk iterators, [`Nat`], and [`Integer`].

use std::hint::black_box;

use fgf::ops::{ChunksExact, ChunksExactMut, Coeff, FieldSlice};
use fgf::{Elem, FieldBuffer, Integer, Nat, Uint, ops};

use crate::fields::{self, Gf2p8Aes, Gf2p16Rijndael, Gld, M31};
use crate::fixture;
use crate::registry::{self, Case, Scope};
use crate::scalar::seed_for;

const API_FIELD_SLICE: &[&str] = &[
    "fgf::ops::FieldSlice::from_bytes",
    "fgf::ops::FieldSlice::from_bytes_mut",
    "fgf::ops::FieldSlice::as_bytes",
    "fgf::ops::FieldSlice::as_bytes_mut",
    "fgf::ops::FieldSlice::len",
    "fgf::ops::FieldSlice::is_empty",
    "fgf::ops::FieldSlice::decode_at",
    "fgf::ops::FieldSlice::encode_at",
    "fgf::ops::FieldSlice::split_at",
    "fgf::ops::FieldSlice::split_at_mut",
    "fgf::ops::FieldSlice::chunks_exact",
    "fgf::ops::FieldSlice::chunks_exact_mut",
    "fgf::ops::FieldSlice::copy_from",
    "fgf::ops::FieldSlice::set",
    "fgf::ops::ChunksExact::remainder",
    "fgf::ops::ChunksExactMut::into_remainder",
];

const API_NAT: &[&str] = &[
    "fgf::Nat::from_u64",
    "fgf::Nat::from_u128",
    "fgf::Nat::from_limbs",
    "fgf::Nat::from_le_bytes",
    "fgf::Nat::is_zero",
    "fgf::Nat::limb_len",
    "fgf::Nat::limb",
    "fgf::Nat::bits",
    "fgf::Nat::bit",
    "fgf::Nat::to_u64",
    "fgf::Nat::to_u128",
    "fgf::Nat::to_le_limbs_into",
];

const API_INTEGER: &[&str] = &[
    "fgf::Integer::as_nat",
    "fgf::Integer::try_from_nat",
    "fgf::Integer::checked_sub",
    "fgf::Integer::div_rem_word",
    "fgf::Integer::shr",
];

fn register_slice_surface<F: FieldBuffer>(label: &'static str) {
    const LANES: usize = 65;
    let bytes = LANES * F::BYTES;
    registry::add(Case {
        case: format!("ops/field-slice/{label}"),
        api: API_FIELD_SLICE,
        field: label.to_string(),
        operation: "field-slice-and-expr".to_string(),
        scope: Scope::Steady,
        bytes,
        lanes: LANES,
        sources: 2,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let bytes = case.bytes;
            let mut seed = seed_for(&case.case);
            let a_bytes = fixture::packed::<F>(LANES, fixture::lcg(&mut seed));
            let b_bytes = fixture::packed::<F>(LANES, fixture::lcg(&mut seed));
            let c_bytes = fixture::packed::<F>(LANES, fixture::lcg(&mut seed));
            let mut out_bytes = vec![0u8; bytes];
            let coeff = fixture::element::<F>(&mut seed);
            let prep = Coeff::<F>::new(coeff);

            let slice_a = FieldSlice::<F>::from_bytes(&a_bytes);
            let slice_b = FieldSlice::<F>::from_bytes(&b_bytes);
            let slice_c = FieldSlice::<F>::from_bytes(&c_bytes);
            assert_eq!(slice_a.len(), LANES);
            assert!(!slice_a.is_empty());
            assert_eq!(slice_a.as_bytes().len(), bytes);

            let (left, right) = slice_a.split_at(16);
            assert_eq!(left.len(), 16);
            assert_eq!(right.len(), LANES - 16);
            let chunks: ChunksExact<'_, F> = slice_a.chunks_exact(16);
            assert_eq!(chunks.remainder().len(), 1);

            let dst = FieldSlice::<F>::from_bytes_mut(&mut out_bytes);
            assert_eq!(dst.as_bytes_mut().len(), bytes);
            dst.copy_from(slice_a);
            dst.encode_at(0, slice_b.decode_at(0));
            assert_eq!(dst.decode_at(0), slice_b.decode_at(0));
            {
                let (dl, dr) = dst.split_at_mut(16);
                dl.copy_from(&slice_a[0..16]);
                dr.copy_from(&slice_a[16..LANES]);
                let mchunks: ChunksExactMut<'_, F> = dr.chunks_exact_mut(16);
                assert_eq!(mchunks.into_remainder().len(), LANES - 16 - 3 * 16);
            }

            // Expr assignments: ElementwiseMul, Combination, Difference, NegSlice, ElementwiseDiv.
            dst.set(slice_a * slice_b);
            let expected_elems: Vec<Elem<F>> = (0..LANES)
                .map(|i| slice_a.decode_at(i) * slice_b.decode_at(i))
                .collect();
            let mut expected = vec![0u8; bytes];
            ops::pack::<F>(&mut expected, &expected_elems);
            fixture::assert_bytes_equal(&case.case, dst.as_bytes(), &expected);

            dst.set(coeff * slice_a + coeff * slice_c);
            dst.set(&prep * slice_c);
            dst.set(slice_a - slice_b);
            dst.set(-slice_a);
            dst.set(slice_a / slice_b);

            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                let dst = FieldSlice::<F>::from_bytes_mut(black_box(&mut out_bytes));
                dst.set(coeff * black_box(slice_a) + coeff * black_box(slice_c));
                fixture::observe(dst.as_bytes().len());
            });
        },
    });
}

fn register_nat_and_integer() {
    registry::add(Case {
        case: "scalar/nat-surface".to_string(),
        api: API_NAT,
        field: "u64".to_string(),
        operation: "nat-methods".to_string(),
        scope: Scope::Query,
        bytes: 0,
        lanes: 1,
        sources: 1,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let n64 = Nat::from_u64(0xDEAD_BEEF);
            let n128 = Nat::from_u128((1u128 << 70) + 7);
            let limbs = [7u64, 64u64, 0u64];
            let nlimbs = Nat::from_limbs(&limbs);
            assert_eq!(nlimbs, n128);
            let mut le = [0u8; 16];
            le[..9].copy_from_slice(&n128.to_u128().unwrap().to_le_bytes()[..9]);
            let nbytes = Nat::from_le_bytes(&le);
            assert_eq!(nbytes, n128);
            assert!(!n128.is_zero());
            assert!(Nat::from_u64(0).is_zero());
            assert_eq!(n64.to_u64(), Some(0xDEAD_BEEF));
            assert_eq!(n128.limb_len(), 2);
            assert_eq!(n128.limb(0), 7);
            assert_eq!(n128.bits(), 71);
            assert!(n128.bit(70));
            let mut out = [0u64; 2];
            n128.to_le_limbs_into(&mut out);
            assert_eq!(out, [7, 64]);

            registry::time(case, ctx, "scalar", || {
                let n = Nat::from_u128(black_box((1u128 << 70) + 7));
                fixture::observe((n.bits(), n.limb(1), n.bit(70), n.to_u128()));
            });
        },
    });

    registry::add(Case {
        case: "scalar/integer-surface".to_string(),
        api: API_INTEGER,
        field: "u64".to_string(),
        operation: "integer-methods".to_string(),
        scope: Scope::Query,
        bytes: 0,
        lanes: 1,
        sources: 1,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let a = Uint::<2>::from_u128((1u128 << 70) + 19);
            let b = Uint::<2>::from_u128(12);
            let diff = <Uint<2> as Integer>::checked_sub(a, b).expect("a > b");
            assert_eq!(diff.as_nat().to_u128(), Some((1u128 << 70) + 7));
            let (q, r) = <Uint<2> as Integer>::div_rem_word(b, 5);
            assert_eq!((q.as_nat().to_u64(), r), (Some(2), 2));
            let shifted = <Uint<2> as Integer>::shr(a, 70);
            assert_eq!(shifted.as_nat().to_u64(), Some(1));
            assert_eq!(Uint::<2>::try_from_nat(a.as_nat()), Some(a));

            registry::time(case, ctx, "scalar", || {
                let d = <Uint<2> as Integer>::checked_sub(black_box(a), black_box(b)).unwrap();
                let (q, r) = <Uint<2> as Integer>::div_rem_word(d, 7);
                fixture::observe((q.shr(1).as_nat().to_u128(), r));
            });
        },
    });
}

/// Register the view and integer surface cases.
pub fn register() {
    register_slice_surface::<Gf2p8Aes>("gf2p8-aes");
    register_slice_surface::<Gf2p16Rijndael>("gf2p16-rijndael");
    register_slice_surface::<M31>("m31");
    register_slice_surface::<Gld>("goldilocks");
    register_nat_and_integer();
}
