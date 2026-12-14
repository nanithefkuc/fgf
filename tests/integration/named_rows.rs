//! Named prime fields as distinct nominal types alongside custom `field!` primes.
//!
//! `Mersenne31` and `Goldilocks` are shipped prime types with fold arithmetic;
//! separate `field!` declarations at the same modulus are distinct nominal
//! types reached by residue conversion, never by reinterpreting a buffer.

use core::any::TypeId;

use fgf::prime::{Goldilocks, Mersenne31, PrimeField};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat, RangeError};

const M31: u64 = 0x7FFF_FFFF;
const GOLDILOCKS: u64 = 0xFFFF_FFFF_0000_0001;

fgf::field! {
    /// Separate nominal prime type at `2^31 - 1`.
    pub CustomM31 = prime(0x7FFF_FFFF);
    /// Separate nominal prime type at `2^64 - 2^32 + 1`.
    pub CustomGl = prime(0xFFFF_FFFF_0000_0001);
}

fn require_prime_field<F: PrimeField>() {}

#[test]
fn aliases_are_distinct_nominal_types() {
    assert_ne!(TypeId::of::<Mersenne31>(), TypeId::of::<CustomM31>());
    assert_ne!(TypeId::of::<Goldilocks>(), TypeId::of::<CustomGl>());
    require_prime_field::<Mersenne31>();
    require_prime_field::<Goldilocks>();
    require_prime_field::<CustomM31>();
    require_prime_field::<CustomGl>();
}

#[test]
fn presentation_labels_and_field_names() {
    assert_eq!(Mersenne31::NAME, "GF(2^31 - 1)");
    assert_eq!(Goldilocks::NAME, "GF(2^64 - 2^32 + 1)");
}

/// Residues worth transporting: identities, the generator, `p − 1`, and a
/// spread of interior values.
fn sample_residues(modulus: u64) -> [u64; 7] {
    [0, 1, 2, 7, modulus / 3, modulus - 2, modulus - 1]
}

#[test]
fn residue_transport_preserves_arithmetic() {
    for &a in &sample_residues(M31) {
        for &b in &sample_residues(M31) {
            let (na, nb) = (
                Elem::<Mersenne31>::from_residue(a).unwrap(),
                Elem::<Mersenne31>::from_residue(b).unwrap(),
            );
            let (ra, rb) = (
                Elem::<CustomM31>::from_residue(u64::from(na.to_residue().unwrap())).unwrap(),
                Elem::<CustomM31>::from_residue(u64::from(nb.to_residue().unwrap())).unwrap(),
            );
            for (named, custom) in [
                (na + nb, ra + rb),
                (na - nb, ra - rb),
                (na * nb, ra * rb),
                (na / nb, ra / rb),
            ] {
                assert_eq!(named.to_residue(), custom.to_residue(), "{a} {b}");
            }
        }
    }

    for &a in &sample_residues(GOLDILOCKS) {
        for &b in &sample_residues(GOLDILOCKS) {
            let (na, nb) = (
                Elem::<Goldilocks>::from_residue(a).unwrap(),
                Elem::<Goldilocks>::from_residue(b).unwrap(),
            );
            let (ra, rb) = (
                Elem::<CustomGl>::from_residue(na.to_residue().unwrap()).unwrap(),
                Elem::<CustomGl>::from_residue(nb.to_residue().unwrap()).unwrap(),
            );
            for (named, custom) in [
                (na + nb, ra + rb),
                (na - nb, ra - rb),
                (na * nb, ra * rb),
                (na / nb, ra / rb),
            ] {
                assert_eq!(named.to_residue(), custom.to_residue(), "{a} {b}");
            }
        }
    }
}

#[test]
fn named_and_custom_lanes_have_expected_widths() {
    assert_eq!(Mersenne31::BYTES, 4);
    assert_eq!(<CustomM31 as FieldBuffer>::BYTES, 4);
    assert_eq!(Goldilocks::BYTES, 8);
    assert_eq!(<CustomGl as FieldBuffer>::BYTES, 8);
}

#[test]
fn residue_conversions_reject_out_of_range() {
    assert!(matches!(
        Elem::<Mersenne31>::from_residue(M31),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Mersenne31>::from_residue(u64::MAX),
        Err(RangeError { .. })
    ));
    // Values whose low 32 bits look like valid residues are still rejected:
    // the range check runs before any narrowing.
    assert!(matches!(
        Elem::<Mersenne31>::from_residue(1u64 << 32),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Mersenne31>::from_residue((1u64 << 32) + 7),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Goldilocks>::from_residue(GOLDILOCKS),
        Err(RangeError { .. })
    ));
    assert!(matches!(
        Elem::<Goldilocks>::from_residue(u64::MAX),
        Err(RangeError { .. })
    ));
    // The raw constructors still reduce aliases; only the checked residue
    // constructor rejects them.
    assert_eq!(
        Elem::<Mersenne31>::from_raw(u32::MAX).to_residue(),
        Some(u32::try_from(u64::from(u32::MAX) % M31).unwrap())
    );
    assert_eq!(
        Elem::<Goldilocks>::from_raw(u64::MAX).to_residue(),
        Some(u64::MAX - GOLDILOCKS)
    );
}

#[test]
fn residue_conversions_are_const() {
    const G: Option<u32> = match Elem::<Mersenne31>::const_from_residue(Nat::from_u64(7)) {
        Ok(value) => value.mul(value).to_residue(),
        Err(_) => None,
    };
    const H: Option<u64> =
        match Elem::<Goldilocks>::const_from_residue(Nat::from_u64(GOLDILOCKS - 1)) {
            Ok(value) => value.mul(value).to_residue(),
            Err(_) => None,
        };
    assert_eq!(G, Some(49));
    assert_eq!(H, Some(1));
    assert_eq!(Elem::<Mersenne31>::GENERATOR.to_raw(), 7);
    assert_eq!(Elem::<Goldilocks>::GENERATOR.to_raw(), 7);
}
