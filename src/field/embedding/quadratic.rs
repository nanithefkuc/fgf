//! Closed-form Vieta conjugation, relative trace, norm, and restriction for
//! structural quadratic extensions (`relative_degree == 2`).
//!
//! When `T` is a quadratic extension `t^2 + c1*t + c0 = 0` whose immediate base
//! shares the algebraic presentation of `S`, `self.structural` authorizes
//! closed-form Vieta conjugate arithmetic directly in `Elem<S>` across all prime
//! widths and binary towers without Frobenius exponentiation.

use crate::__private::{DescNode, MAX_EXT_COEFF_WORDS};
use crate::field::binary_family::low_mask;
use crate::field::{Elem, Field, FieldElem};

/// Classification of the linear coefficient `c1` in `t^2 + c1*t + c0 = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConjugationCoefficient {
    /// Odd characteristic with `c1 == 0`.
    Zero,
    /// Characteristic two with `c1 == ONE`.
    One,
    /// General nonzero linear coefficient read from the descriptor.
    General,
}

/// Whether `S` has the same algebraic presentation as `T`'s immediate base
/// and `T` is a quadratic extension (`relative_degree == 2`).
pub(super) const fn routes<S: Field, T: Field>() -> bool {
    if T::DEGREE != 2 * S::DEGREE {
        return false;
    }
    let target = &T::DESC;
    let DescNode::Extension {
        base,
        relative_degree: 2,
        ..
    } = target.nodes[target.root as usize]
    else {
        return false;
    };
    super::same_structure_at(target, base, &S::DESC, S::DESC.root)
}

/// Inspects `T`'s root quadratic relation to classify its linear coefficient.
pub(super) const fn conjugation_shape<T: Field>() -> Option<ConjugationCoefficient> {
    let target = &T::DESC;
    let DescNode::Extension {
        base,
        relative_degree: 2,
        characteristic_is_two,
        base_words,
        coefficients,
        ..
    } = target.nodes[target.root as usize]
    else {
        return None;
    };
    if characteristic_is_two {
        if coefficients[1] == super::word_one(target, base) {
            return Some(ConjugationCoefficient::One);
        }
        return Some(ConjugationCoefficient::General);
    }
    let bw = base_words as usize;
    let mut k = 0usize;
    while k < bw {
        if coefficients[bw + k] != 0 {
            return Some(ConjugationCoefficient::General);
        }
        k += 1;
    }
    Some(ConjugationCoefficient::Zero)
}

/// Whether `S -> T` is the `GF(2) -> GF(4)` tiny quadratic pair where squaring
/// is already a single operation.
pub(super) const fn is_tiny_gf4<S: Field, T: Field>() -> bool {
    S::DEGREE == 1 && T::DEGREE == 2 && T::DESC.is_binary()
}

#[inline]
fn split_components<S: Field, T: Field>(value: Elem<T>) -> (Elem<S>, Elem<S>) {
    if T::DESC.is_binary() {
        let mut word = [0u64; 1];
        T::elem_to_u64_words(value, &mut word);
        let mask = low_mask(S::DEGREE);
        let lo = S::elem_from_u64_words(&[word[0] & mask]);
        let hi = S::elem_from_u64_words(&[(word[0] >> S::DEGREE) & mask]);
        (lo, hi)
    } else {
        let sw = S::DESC.element_words();
        let mut words = [0u64; MAX_EXT_COEFF_WORDS];
        T::elem_to_u64_words(value, &mut words[..2 * sw]);
        let lo = S::elem_from_u64_words(&words[..sw]);
        let hi = S::elem_from_u64_words(&words[sw..2 * sw]);
        (lo, hi)
    }
}

#[inline]
fn join_components<S: Field, T: Field>(lo: Elem<S>, hi: Elem<S>) -> Elem<T> {
    if T::DESC.is_binary() {
        let mask = low_mask(S::DEGREE);
        let mut w0 = [0u64; 1];
        let mut w1 = [0u64; 1];
        S::elem_to_u64_words(lo, &mut w0);
        S::elem_to_u64_words(hi, &mut w1);
        T::elem_from_u64_words(&[(w0[0] & mask) | ((w1[0] & mask) << S::DEGREE)])
    } else {
        let sw = S::DESC.element_words();
        let mut words = [0u64; MAX_EXT_COEFF_WORDS];
        S::elem_to_u64_words(lo, &mut words[..sw]);
        S::elem_to_u64_words(hi, &mut words[sw..2 * sw]);
        T::elem_from_u64_words(&words[..2 * sw])
    }
}

#[inline]
fn relation_c0<S: Field, T: Field>() -> Elem<S> {
    let DescNode::Extension {
        characteristic_is_two,
        base_words,
        coefficients,
        ..
    } = T::DESC.nodes[T::DESC.root as usize]
    else {
        unreachable!("quadratic::relation_c0 called on non-extension");
    };
    if characteristic_is_two {
        S::elem_from_u64_words(&[coefficients[0]])
    } else {
        S::elem_from_u64_words(&coefficients[..base_words as usize])
    }
}

#[inline]
fn relation_c1<S: Field, T: Field>() -> Elem<S> {
    let DescNode::Extension {
        characteristic_is_two,
        base_words,
        coefficients,
        ..
    } = T::DESC.nodes[T::DESC.root as usize]
    else {
        unreachable!("quadratic::relation_c1 called on non-extension");
    };
    if characteristic_is_two {
        S::elem_from_u64_words(&[coefficients[1]])
    } else {
        let bw = base_words as usize;
        S::elem_from_u64_words(&coefficients[bw..2 * bw])
    }
}

/// Closed-form relative Frobenius conjugate `x^|S| = (a0 - c1*a1) - a1*t`.
pub(super) fn apply_conjugation<S: Field, T: Field>(
    value: Elem<T>,
    coeff: ConjugationCoefficient,
) -> Elem<T> {
    let (a0, a1) = split_components::<S, T>(value);
    let out_lo = match coeff {
        ConjugationCoefficient::Zero => a0,
        ConjugationCoefficient::One => a0 - a1,
        ConjugationCoefficient::General => a0 - relation_c1::<S, T>() * a1,
    };
    let out_hi = -a1;
    join_components::<S, T>(out_lo, out_hi)
}

/// Closed-form quadratic restriction: returns `Some(a0)` iff the upper
/// component `a1` vanishes.
pub(super) fn restrict_quad<S: Field, T: Field>(value: Elem<T>) -> Option<Elem<S>> {
    let (a0, a1) = split_components::<S, T>(value);
    if a1.is_zero() { Some(a0) } else { None }
}

/// Closed-form relative trace `x + x^|S| = 2*a0 - c1*a1`.
pub(super) fn apply_trace<S: Field, T: Field>(
    value: Elem<T>,
    coeff: ConjugationCoefficient,
) -> Elem<S> {
    let (a0, a1) = split_components::<S, T>(value);
    if T::DESC.is_binary() {
        match coeff {
            ConjugationCoefficient::One => a1,
            ConjugationCoefficient::General => relation_c1::<S, T>() * a1,
            ConjugationCoefficient::Zero => Elem::<S>::ZERO,
        }
    } else {
        let two_a0 = a0 + a0;
        match coeff {
            ConjugationCoefficient::Zero => two_a0,
            ConjugationCoefficient::One => two_a0 - a1,
            ConjugationCoefficient::General => two_a0 - relation_c1::<S, T>() * a1,
        }
    }
}

/// Closed-form relative norm `x * x^|S| = a0*(a0 - c1*a1) + c0*a1^2`.
pub(super) fn apply_norm<S: Field, T: Field>(
    value: Elem<T>,
    coeff: ConjugationCoefficient,
) -> Elem<S> {
    let (a0, a1) = split_components::<S, T>(value);
    let conj_lo = match coeff {
        ConjugationCoefficient::Zero => a0,
        ConjugationCoefficient::One => a0 - a1,
        ConjugationCoefficient::General => a0 - relation_c1::<S, T>() * a1,
    };
    let c0 = relation_c0::<S, T>();
    a0 * conj_lo + c0 * a1.square()
}

#[cfg(test)]
mod tests {
    use core::hint::black_box;

    use super::*;
    use crate::binary::{Aes8, FanPaar2, Gf1, Rijndael16, Rs8};
    use crate::extension::{ExtensionField, QuadMersenne31};
    use crate::prime::Mersenne31;

    crate::field! {
        Poly2 = binary(0x7);
        Poly4 = binary(0x13);
        OtherPrime = prime(17);
        M31Gen2 = extension(Mersenne31, [2, 2]);
        RsCustom16 = extension(Rs8, [0x80, 0x02], storage = packed);
        Gf8Cube = extension(Gf1, [1, 1, 0], storage = packed);
    }

    #[test]
    fn routes_and_tiny_gf4_classification_cover_all_branches() {
        assert!(black_box(routes::<Aes8, Rijndael16>()));
        assert!(black_box(routes::<Mersenne31, QuadMersenne31>()));
        assert!(black_box(routes::<Mersenne31, M31Gen2>()));
        assert!(black_box(routes::<Rs8, RsCustom16>()));
        assert!(black_box(routes::<Gf1, FanPaar2>()));

        assert!(!black_box(routes::<Gf1, Aes8>()));
        assert!(!black_box(routes::<Poly4, Aes8>()));
        assert!(!black_box(routes::<Gf1, Poly2>()));
        assert!(!black_box(routes::<Rs8, Rijndael16>()));
        assert!(!black_box(routes::<OtherPrime, QuadMersenne31>()));
        assert!(!black_box(routes::<Gf1, Gf8Cube>()));

        assert!(black_box(is_tiny_gf4::<Gf1, FanPaar2>()));
        assert!(black_box(is_tiny_gf4::<Gf1, Poly2>()));
        assert!(!black_box(is_tiny_gf4::<Poly2, Poly4>()));
        assert!(!black_box(is_tiny_gf4::<Mersenne31, QuadMersenne31>()));
        assert!(!black_box(is_tiny_gf4::<Gf1, Aes8>()));
        assert!(!black_box(is_tiny_gf4::<Aes8, Rijndael16>()));
    }

    #[test]
    fn conjugation_shape_and_relations_cover_all_variants() {
        assert_eq!(black_box(conjugation_shape::<Aes8>()), None);
        assert_eq!(black_box(conjugation_shape::<Mersenne31>()), None);
        assert_eq!(black_box(conjugation_shape::<Gf8Cube>()), None);
        assert_eq!(
            black_box(conjugation_shape::<Rijndael16>()),
            Some(ConjugationCoefficient::One)
        );
        assert_eq!(
            black_box(conjugation_shape::<RsCustom16>()),
            Some(ConjugationCoefficient::General)
        );
        assert_eq!(
            black_box(conjugation_shape::<QuadMersenne31>()),
            Some(ConjugationCoefficient::Zero)
        );
        assert_eq!(
            black_box(conjugation_shape::<M31Gen2>()),
            Some(ConjugationCoefficient::General)
        );

        assert_eq!(
            relation_c0::<Aes8, Rijndael16>(),
            Elem::<Aes8>::from_raw(0x20)
        );
        assert_eq!(relation_c1::<Aes8, Rijndael16>(), Elem::<Aes8>::ONE);
        assert_eq!(
            relation_c0::<Mersenne31, QuadMersenne31>(),
            Elem::<Mersenne31>::ONE
        );
        assert_eq!(
            relation_c1::<Mersenne31, QuadMersenne31>(),
            Elem::<Mersenne31>::ZERO
        );
        assert_eq!(
            relation_c0::<Mersenne31, M31Gen2>(),
            Elem::<Mersenne31>::from_raw(2)
        );
        assert_eq!(
            relation_c1::<Mersenne31, M31Gen2>(),
            Elem::<Mersenne31>::from_raw(2)
        );
    }

    #[test]
    fn binary_quadratic_runtime_paths() {
        // Binary `One` (`Rijndael16`)
        let bin_in_base = Elem::<Rijndael16>::from_raw(0x0053);
        let bin_out_base = Elem::<Rijndael16>::from_raw(0x1234);
        assert_eq!(
            restrict_quad::<Aes8, Rijndael16>(black_box(bin_in_base)),
            Some(Elem::<Aes8>::from_raw(0x53))
        );
        assert_eq!(
            restrict_quad::<Aes8, Rijndael16>(black_box(bin_out_base)),
            None
        );
        let conj_bin = apply_conjugation::<Aes8, Rijndael16>(
            black_box(bin_out_base),
            black_box(ConjugationCoefficient::One),
        );
        assert_eq!(conj_bin, bin_out_base.frobenius(8));
        assert_eq!(
            apply_trace::<Aes8, Rijndael16>(
                black_box(bin_out_base),
                black_box(ConjugationCoefficient::One)
            ),
            Elem::<Aes8>::from_raw(0x12)
        );
        assert_eq!(
            apply_trace::<Aes8, Rijndael16>(
                black_box(bin_out_base),
                black_box(ConjugationCoefficient::Zero)
            ),
            Elem::<Aes8>::ZERO
        );
        let norm_bin = apply_norm::<Aes8, Rijndael16>(
            black_box(bin_out_base),
            black_box(ConjugationCoefficient::One),
        );
        assert_eq!(
            Rijndael16::from_components([norm_bin, Elem::<Aes8>::ZERO]),
            bin_out_base * conj_bin
        );

        // Binary `General` (`RsCustom16`)
        let rs_elem = Elem::<RsCustom16>::from_raw(0x3456);
        let conj_rs = apply_conjugation::<Rs8, RsCustom16>(
            black_box(rs_elem),
            black_box(ConjugationCoefficient::General),
        );
        assert_eq!(conj_rs, rs_elem.frobenius(8));
        let tr_rs = apply_trace::<Rs8, RsCustom16>(
            black_box(rs_elem),
            black_box(ConjugationCoefficient::General),
        );
        assert_eq!(
            RsCustom16::from_components([tr_rs, Elem::<Rs8>::ZERO]),
            rs_elem + conj_rs
        );
        let nm_rs = apply_norm::<Rs8, RsCustom16>(
            black_box(rs_elem),
            black_box(ConjugationCoefficient::General),
        );
        assert_eq!(
            RsCustom16::from_components([nm_rs, Elem::<Rs8>::ZERO]),
            rs_elem * conj_rs
        );
    }

    #[test]
    fn odd_quadratic_runtime_paths() {
        // Odd `Zero` (`QuadMersenne31`)
        let qm_in = Elem::<QuadMersenne31>::from_raw([7, 0]);
        let qm_out = Elem::<QuadMersenne31>::from_raw([7, 9]);
        assert_eq!(
            restrict_quad::<Mersenne31, QuadMersenne31>(black_box(qm_in)),
            Some(Elem::<Mersenne31>::from_raw(7))
        );
        assert_eq!(
            restrict_quad::<Mersenne31, QuadMersenne31>(black_box(qm_out)),
            None
        );
        let conj_qm = apply_conjugation::<Mersenne31, QuadMersenne31>(
            black_box(qm_out),
            black_box(ConjugationCoefficient::Zero),
        );
        assert_eq!(conj_qm, qm_out.conjugate());
        assert_eq!(
            apply_trace::<Mersenne31, QuadMersenne31>(
                black_box(qm_out),
                black_box(ConjugationCoefficient::Zero)
            ),
            Elem::<Mersenne31>::from_raw(14)
        );
        assert_eq!(
            apply_trace::<Mersenne31, QuadMersenne31>(
                black_box(qm_out),
                black_box(ConjugationCoefficient::One)
            ),
            Elem::<Mersenne31>::from_raw(5)
        );
        assert_eq!(
            apply_norm::<Mersenne31, QuadMersenne31>(
                black_box(qm_out),
                black_box(ConjugationCoefficient::Zero)
            ),
            qm_out.norm()
        );

        // Odd `General` (`M31Gen2`)
        let g2_elem = <M31Gen2 as ExtensionField<2>>::from_components([
            Elem::<Mersenne31>::from_raw(5),
            Elem::<Mersenne31>::from_raw(3),
        ]);
        let conj_g2 = apply_conjugation::<Mersenne31, M31Gen2>(
            black_box(g2_elem),
            black_box(ConjugationCoefficient::General),
        );
        assert_eq!(conj_g2, g2_elem.pow(Mersenne31::ORDER));
        let tr_g2 = apply_trace::<Mersenne31, M31Gen2>(
            black_box(g2_elem),
            black_box(ConjugationCoefficient::General),
        );
        assert_eq!(
            M31Gen2::from_components([tr_g2, Elem::<Mersenne31>::ZERO]),
            g2_elem + conj_g2
        );
        let nm_g2 = apply_norm::<Mersenne31, M31Gen2>(
            black_box(g2_elem),
            black_box(ConjugationCoefficient::General),
        );
        assert_eq!(
            M31Gen2::from_components([nm_g2, Elem::<Mersenne31>::ZERO]),
            g2_elem * conj_g2
        );
    }
}
