//! The frozen characteristic-two canonical-image rule.
//!
//! Generic embeddings choose no map between unrelated odd-characteristic
//! presentations, whereas in characteristic two every covered pair keeps the
//! frozen canonical ladder map: the source's canonical map into the reference
//! of its degree, the frozen consecutive inclusions up to the target's
//! degree, and the inverse of the target's canonical map.
//!
//! References per degree:
//! - degree 1: `GF(2)` (`Gf1`)
//! - degree 2: `GF(2)[x]/(x^2 + x + 1)` (`0x7`)
//! - degree 4: `GF(2)[x]/(x^4 + x + 1)` (`0x13`)
//! - degree 8: `Aes8` (`0x11B`)
//! - degree 16: `Rijndael16`
//! - degree 32: `Rijndael32`
//! - degree 64: `Rijndael64`

use crate::__private::{DescNode, Descriptor, FieldDesc};
use crate::binary::{Aes8, Rijndael16, Rijndael32, Rijndael64};
use crate::field::binary_family::{apply_basis_u8, gf2_poly_inv_mod, gf2_poly_mul_mod, low_mask};

const REFERENCE_1: Descriptor = Descriptor::gf1();
const REFERENCE_2: Descriptor = Descriptor::polynomial(2, 0x7);
const REFERENCE_4: Descriptor = Descriptor::polynomial(4, 0x13);
const REFERENCE_8: Descriptor = <Aes8 as FieldDesc>::DESC;
const REFERENCE_16: Descriptor = <Rijndael16 as FieldDesc>::DESC;
const REFERENCE_32: Descriptor = <Rijndael32 as FieldDesc>::DESC;
const REFERENCE_64: Descriptor = <Rijndael64 as FieldDesc>::DESC;

/// The frozen reference descriptor of `degree`.
fn reference(degree: u32) -> &'static Descriptor {
    match degree {
        1 => &REFERENCE_1,
        2 => &REFERENCE_2,
        4 => &REFERENCE_4,
        8 => &REFERENCE_8,
        16 => &REFERENCE_16,
        32 => &REFERENCE_32,
        64 => &REFERENCE_64,
        _ => panic!("no reference field of degree {degree}"),
    }
}

/// Multiplies `a * b` in the binary presentation rooted at `at` in `desc`.
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn desc_mul_at(desc: &Descriptor, at: u8, a: u64, b: u64) -> u64 {
    match desc.nodes[at as usize] {
        DescNode::Gf1 => (a & 1) & (b & 1),
        DescNode::Polynomial { poly, .. } => gf2_poly_mul_mod(a, b, poly),
        DescNode::Basis {
            base,
            to_base,
            from_base,
            ..
        } => {
            let ap = u64::from(apply_basis_u8(to_base, a as u8));
            let bp = u64::from(apply_basis_u8(to_base, b as u8));
            let prod = desc_mul_at(desc, base, ap, bp) as u8;
            u64::from(apply_basis_u8(from_base, prod))
        }
        DescNode::Extension {
            base,
            relative_degree: 2,
            base_degree,
            coefficients,
            characteristic_is_two: true,
            ..
        } => {
            let h = u32::from(base_degree);
            let mask = low_mask(h);
            let a0 = a & mask;
            let a1 = (a >> h) & mask;
            let b0 = b & mask;
            let b1 = (b >> h) & mask;
            let c0 = coefficients[0];
            let c1 = coefficients[1];
            let v0 = desc_mul_at(desc, base, a0, b0);
            let v1 = desc_mul_at(desc, base, a1, b1);
            let mid = desc_mul_at(desc, base, a0 ^ a1, b0 ^ b1) ^ v0 ^ v1;
            let lo = v0 ^ desc_mul_at(desc, base, c0, v1);
            let hi = if c1 == 0 {
                mid
            } else {
                mid ^ desc_mul_at(desc, base, c1, v1)
            };
            lo | (hi << h)
        }
        DescNode::Extension {
            base,
            relative_degree,
            base_degree,
            coefficients,
            characteristic_is_two: true,
            ..
        } => {
            let d = usize::from(relative_degree);
            let h = u32::from(base_degree);
            let mask = low_mask(h);
            let mut acc = [0u64; 64];
            let mut i = d;
            while i > 0 {
                i -= 1;
                let top = acc[d - 1];
                let mut k = d - 1;
                while k > 0 {
                    acc[k] = acc[k - 1];
                    k -= 1;
                }
                acc[0] = 0;
                if top != 0 {
                    for (k, acc_slot) in acc.iter_mut().enumerate().take(d) {
                        if coefficients[k] != 0 {
                            *acc_slot ^= desc_mul_at(desc, base, top, coefficients[k]);
                        }
                    }
                }
                let ai = (a >> ((i as u32) * h)) & mask;
                if ai != 0 {
                    for (k, acc_slot) in acc.iter_mut().enumerate().take(d) {
                        let bk = (b >> ((k as u32) * h)) & mask;
                        if bk != 0 {
                            *acc_slot ^= desc_mul_at(desc, base, ai, bk);
                        }
                    }
                }
            }
            let mut out = 0u64;
            for (k, &v) in acc.iter().enumerate().take(d) {
                out |= v << ((k as u32) * h);
            }
            out
        }
        DescNode::Prime { .. } | DescNode::Extension { .. } | DescNode::Unused => {
            unreachable!("ladder descriptor multiplication only runs on binary nodes")
        }
    }
}

#[inline]
fn desc_mul(desc: &Descriptor, a: u64, b: u64) -> u64 {
    desc_mul_at(desc, desc.root, a, b)
}

/// Computes `a^{-1}` in the binary presentation rooted at `at` in `desc` (`inv(0) == 0`).
#[allow(clippy::cast_possible_truncation)]
fn desc_inv_at(desc: &Descriptor, at: u8, a: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    match desc.nodes[at as usize] {
        DescNode::Gf1 => a & 1,
        DescNode::Polynomial { poly, .. } => gf2_poly_inv_mod(a, poly),
        DescNode::Basis {
            base,
            to_base,
            from_base,
            ..
        } => {
            let ap = u64::from(apply_basis_u8(to_base, a as u8));
            let inv = desc_inv_at(desc, base, ap) as u8;
            u64::from(apply_basis_u8(from_base, inv))
        }
        DescNode::Extension {
            base,
            relative_degree: 2,
            base_degree,
            coefficients,
            characteristic_is_two: true,
            ..
        } => {
            let h = u32::from(base_degree);
            let mask = low_mask(h);
            let a0 = a & mask;
            let a1 = (a >> h) & mask;
            let c0 = coefficients[0];
            let c1 = coefficients[1];
            let conj0 = a0 ^ desc_mul_at(desc, base, c1, a1);
            let a1_sq = desc_mul_at(desc, base, a1, a1);
            let norm = desc_mul_at(desc, base, a0, conj0) ^ desc_mul_at(desc, base, c0, a1_sq);
            let inv_norm = desc_inv_at(desc, base, norm);
            let lo = desc_mul_at(desc, base, conj0, inv_norm);
            let hi = desc_mul_at(desc, base, a1, inv_norm);
            lo | (hi << h)
        }
        _ => unreachable!("ladder descriptor inversion only runs on reference towers"),
    }
}

#[inline]
fn desc_inv(desc: &Descriptor, a: u64) -> u64 {
    desc_inv_at(desc, desc.root, a)
}

/// Computes absolute trace `Tr_{F / GF(2)}(a)` in `desc`.
fn desc_trace(desc: &Descriptor, a: u64) -> u64 {
    let deg = desc.degree();
    let mut acc = 0u64;
    let mut cur = a;
    for _ in 0..deg {
        acc ^= cur;
        cur = desc_mul(desc, cur, cur);
    }
    acc
}

/// Whether the frozen reference ladder covers `desc`: a binary ladder degree
/// at the root, and every extension node of absolute degree above eight quadratic.
pub(super) fn covers(desc: &Descriptor) -> bool {
    if !desc.is_binary() {
        return false;
    }
    if !matches!(desc.degree(), 1 | 2 | 4 | 8 | 16 | 32 | 64) {
        return false;
    }
    let mut index = 0usize;
    while index < usize::from(desc.len) {
        let covered = match desc.nodes[index] {
            DescNode::Extension {
                relative_degree,
                total_degree,
                characteristic_is_two: true,
                ..
            } => relative_degree == 2 || total_degree <= 8,
            DescNode::Extension { .. } | DescNode::Prime { .. } | DescNode::Unused => false,
            _ => true,
        };
        if !covered {
            return false;
        }
        index += 1;
    }
    true
}

/// Computes the canonical images of the source's level-generator words in the
/// target's coordinates, in level order.
///
/// Returns `None` when either presentation lies outside the ladder's coverage.
pub(super) fn canonical_images(
    source: &Descriptor,
    target: &Descriptor,
    generator_words: &[u64],
) -> Option<[u64; 8]> {
    if !covers(source) || !covers(target) {
        return None;
    }
    let from = build_phi(source, source.root);
    let to = build_phi(target, target.root);
    let inclusion = ladder_inclusion(from.degree, to.degree);
    let mut images = [0u64; 8];
    for (slot, word) in images.iter_mut().zip(generator_words.iter()) {
        let reference_val = fold(&inclusion, fold(&from.forward, *word));
        *slot = fold(&to.inverse, reference_val);
    }
    Some(images)
}

/// Applies the GF(2)-linear map given by `columns` to `word`.
fn fold(columns: &[u64; 64], word: u64) -> u64 {
    let mut acc = 0;
    let mut rest = word;
    while rest != 0 {
        acc ^= columns[rest.trailing_zeros() as usize];
        rest &= rest - 1;
    }
    acc
}

/// Evaluates the full polynomial `poly` at `x` inside `field`.
fn evaluate(field: &Descriptor, top: u32, poly: u128, x: u64) -> u64 {
    let mut acc = 0;
    let mut bit = top;
    loop {
        acc = desc_mul(field, acc, x);
        if (poly >> bit) & 1 == 1 {
            acc ^= 1;
        }
        if bit == 0 {
            break;
        }
        bit -= 1;
    }
    acc
}

/// Smallest nonzero raw root of `poly` in the reference of degree `n`.
fn smallest_root(field: &Descriptor, n: u32, poly: u128) -> u64 {
    for candidate in 1..(1u64 << n) {
        if evaluate(field, n, poly, candidate) == 0 {
            return candidate;
        }
    }
    panic!("an irreducible polynomial has no root in the reference field")
}

/// Solves `w^2 + w = c` in the reference of degree `h`.
#[allow(clippy::many_single_char_names)]
fn solve_artin_schreier(h: u32, c: u64) -> u64 {
    let ref_h = reference(h);
    if h <= 8 {
        for candidate in 0..(1u64 << h) {
            if desc_mul(ref_h, candidate, candidate) ^ candidate == c {
                return candidate;
            }
        }
        panic!("reference artin-schreier equation has no solution");
    }
    let k = h / 2;
    let ref_k = reference(k);
    let DescNode::Extension {
        coefficients,
        relative_degree: 2,
        ..
    } = ref_h.nodes[ref_h.root as usize]
    else {
        panic!("the reference above degree eight is a quadratic tower");
    };
    let b = coefficients[0];
    let a = coefficients[1];
    let mask = (1u64 << k) - 1;
    let c0 = c & mask;
    let c1 = c >> k;
    let y = solve_artin_schreier(k, desc_mul(ref_k, a, c1));
    let a_inv = desc_inv(ref_k, a);
    let mut q = desc_mul(ref_k, y, a_inv);
    let mut rhs = c0 ^ desc_mul(ref_k, b, desc_mul(ref_k, q, q));
    if desc_trace(ref_k, rhs) != 0 {
        q ^= a_inv;
        rhs = c0 ^ desc_mul(ref_k, b, desc_mul(ref_k, q, q));
        assert!(
            desc_trace(ref_k, rhs) == 0,
            "both artin-schreier branches have trace one"
        );
    }
    let p = solve_artin_schreier(k, rhs);
    p | (q << k)
}

/// Columns of one frozen consecutive reference inclusion `Ref_d -> Ref_2d`.
fn ladder_step(d: u32) -> [u64; 64] {
    let mut columns = [0u64; 64];
    if d <= 4 {
        let ref_d = reference(d);
        let full = match ref_d.nodes[ref_d.root as usize] {
            DescNode::Gf1 => 0x3u128,
            DescNode::Polynomial { poly, .. } => poly,
            _ => panic!("the reference below degree eight is a flat polynomial"),
        };
        let target = reference(2 * d);
        let root = smallest_root(target, 2 * d, full);
        let mut power = 1;
        for column in columns.iter_mut().take(d as usize) {
            *column = power;
            power = desc_mul(target, power, root);
        }
    } else {
        for (index, column) in columns.iter_mut().enumerate().take(d as usize) {
            *column = 1 << index;
        }
    }
    columns
}

/// Columns of the frozen reference inclusion `Ref_m -> Ref_n`, for `m | n`.
fn ladder_inclusion(m: u32, n: u32) -> [u64; 64] {
    let mut columns = [0u64; 64];
    for (index, column) in columns.iter_mut().enumerate().take(m as usize) {
        *column = 1 << index;
    }
    let mut degree = m;
    while degree < n {
        let step = ladder_step(degree);
        let mut lifted = [0u64; 64];
        for (index, column) in lifted.iter_mut().enumerate().take(m as usize) {
            *column = fold(&step, columns[index]);
        }
        columns = lifted;
        degree *= 2;
    }
    columns
}

struct PhiMap {
    degree: u32,
    forward: [u64; 64],
    inverse: [u64; 64],
}

fn identity_phi(degree: u32) -> PhiMap {
    let mut forward = [0u64; 64];
    let mut inverse = [0u64; 64];
    for index in 0..degree as usize {
        forward[index] = 1 << index;
        inverse[index] = 1 << index;
    }
    PhiMap {
        degree,
        forward,
        inverse,
    }
}

fn build_polynomial_phi(degree: u32, full: u128) -> PhiMap {
    let field = reference(degree);
    if let DescNode::Polynomial {
        degree: ref_degree,
        poly: ref_full,
    } = field.nodes[field.root as usize]
        && u32::from(ref_degree) == degree
        && ref_full == full
    {
        return identity_phi(degree);
    }
    let root = smallest_root(field, degree, full);
    let mut forward = [0u64; 64];
    let mut power = 1;
    for column in forward.iter_mut().take(degree as usize) {
        *column = power;
        power = desc_mul(field, power, root);
    }
    let mut inverse = [0u64; 64];
    let mut forward_table = [0u8; 256];
    let mut inverse_table = [0u8; 256];
    #[allow(clippy::cast_possible_truncation)]
    for (word, slot) in forward_table.iter_mut().enumerate().take(1usize << degree) {
        let image = fold(&forward, word as u64) as u8;
        *slot = image;
        inverse_table[usize::from(image)] = word as u8;
    }
    for (index, column) in inverse.iter_mut().enumerate().take(degree as usize) {
        *column = u64::from(inverse_table[1usize << index]);
    }
    PhiMap {
        degree,
        forward,
        inverse,
    }
}

fn build_phi(desc: &Descriptor, at: u8) -> PhiMap {
    match desc.nodes[at as usize] {
        DescNode::Gf1 => identity_phi(1),
        DescNode::Polynomial { degree, poly } => build_polynomial_phi(u32::from(degree), poly),
        DescNode::Basis {
            base,
            to_base,
            from_base,
            ..
        } => {
            let inner = build_phi(desc, base);
            let mut forward = [0u64; 64];
            for (index, column) in forward.iter_mut().enumerate().take(inner.degree as usize) {
                *column = fold(
                    &inner.forward,
                    u64::from(apply_basis_u8(to_base, 1 << index)),
                );
            }
            let mut inverse = [0u64; 64];
            #[allow(clippy::cast_possible_truncation)]
            for (index, column) in inverse.iter_mut().enumerate().take(inner.degree as usize) {
                *column = u64::from(apply_basis_u8(
                    from_base,
                    fold(&inner.inverse, 1 << index) as u8,
                ));
            }
            PhiMap {
                degree: inner.degree,
                forward,
                inverse,
            }
        }
        DescNode::Extension {
            base,
            relative_degree: 2,
            coefficients,
            characteristic_is_two: true,
            ..
        } => {
            let inner = build_phi(desc, base);
            build_quadratic_phi(&inner, coefficients[1], coefficients[0])
        }
        DescNode::Extension {
            base,
            relative_degree,
            coefficients,
            characteristic_is_two: true,
            ..
        } => {
            let inner = build_phi(desc, base);
            let h = inner.degree;
            let rel = usize::from(relative_degree);
            assert!(
                matches!((h, rel), (1, 1..=8) | (2, 1..=4) | (4, 1..=2)),
                "a non-quadratic relation node sits above the bounded reference"
            );
            let mut transported = [0u64; 8];
            for (slot, coeff) in transported.iter_mut().zip(coefficients.iter()).take(rel) {
                *slot = fold(&inner.forward, *coeff);
            }
            build_small_relation_phi(&inner, &transported[..rel])
        }
        DescNode::Prime { .. } | DescNode::Extension { .. } | DescNode::Unused => {
            unreachable!("ladder build_phi only handles binary descriptor nodes")
        }
    }
}

#[allow(clippy::many_single_char_names)]
fn build_quadratic_phi(base: &PhiMap, a: u64, b: u64) -> PhiMap {
    let n = 2 * base.degree;
    let transported_a = fold(&base.forward, a);
    let transported_b = fold(&base.forward, b);
    if n <= 8 {
        build_small_relation_phi(base, &[transported_b, transported_a])
    } else {
        build_wide_quadratic_phi(base, transported_a, transported_b)
    }
}

#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn build_small_relation_phi(base: &PhiMap, transported: &[u64]) -> PhiMap {
    let h = base.degree;
    let d = transported.len();
    let n = h * (d as u32);
    assert!(
        n <= 8,
        "the bounded reference enumeration covers degrees up to eight"
    );
    let ref_n = reference(n);
    let iota = ladder_inclusion(h, n);
    let mut embedded = [0u64; 8];
    let mut j = 0;
    while j < d {
        embedded[j] = fold(&iota, transported[j]);
        j += 1;
    }
    let mut root = 0;
    for candidate in 1..(1u64 << n) {
        let mut acc = 1u64;
        let mut k = d;
        while k > 0 {
            k -= 1;
            acc = desc_mul(ref_n, acc, candidate) ^ embedded[k];
        }
        if acc == 0 {
            root = candidate;
            break;
        }
    }
    assert!(root != 0, "transported relation has no reference root");
    let mut forward = [0u64; 64];
    for (index, column) in forward.iter_mut().enumerate().take(h as usize) {
        *column = fold(&iota, base.forward[index]);
    }
    let mut power = 1u64;
    for j in 1..d {
        power = desc_mul(ref_n, power, root);
        for index in 0..h as usize {
            forward[j * (h as usize) + index] =
                desc_mul(ref_n, fold(&iota, base.forward[index]), power);
        }
    }
    let mut inverse = [0u64; 64];
    let mut forward_table = [0u8; 256];
    let mut inverse_table = [0u8; 256];
    for (word, slot) in forward_table.iter_mut().enumerate().take(1usize << n) {
        let image = fold(&forward, word as u64) as u8;
        *slot = image;
        inverse_table[usize::from(image)] = word as u8;
    }
    for (index, column) in inverse.iter_mut().enumerate().take(n as usize) {
        *column = u64::from(inverse_table[1usize << index]);
    }
    PhiMap {
        degree: n,
        forward,
        inverse,
    }
}

#[allow(clippy::many_single_char_names)]
fn build_wide_quadratic_phi(base: &PhiMap, transported_a: u64, transported_b: u64) -> PhiMap {
    let h = base.degree;
    let n = 2 * h;
    let ref_h = reference(h);
    let ref_n = reference(n);
    let DescNode::Extension {
        coefficients,
        relative_degree: 2,
        ..
    } = ref_n.nodes[ref_n.root as usize]
    else {
        panic!("the reference above degree eight is a quadratic tower");
    };
    let b_r = coefficients[0];
    let a_r = coefficients[1];
    let v = desc_mul(ref_h, transported_a, desc_inv(ref_h, a_r));
    assert!(
        v != 0,
        "transported relation is reducible over the reference"
    );
    let norm_a = desc_mul(ref_h, transported_a, transported_a);
    let rhs = desc_mul(
        ref_h,
        transported_b ^ desc_mul(ref_h, b_r, desc_mul(ref_h, v, v)),
        desc_inv(ref_h, norm_a),
    );
    let w = solve_artin_schreier(h, rhs);
    let mut u = desc_mul(ref_h, transported_a, w);
    let mut z = u | (v << h);
    assert!(
        desc_mul(ref_n, z, z) ^ desc_mul(ref_n, z, transported_a) ^ transported_b == 0,
        "the solved root fails the transported relation"
    );
    if (z ^ transported_a) < z {
        u ^= transported_a;
        z = u | (v << h);
    }
    let mut forward = [0u64; 64];
    forward[..h as usize].copy_from_slice(&base.forward[..h as usize]);
    for (index, column) in forward
        .iter_mut()
        .skip(h as usize)
        .enumerate()
        .take(h as usize)
    {
        *column = desc_mul(ref_n, base.forward[index], z);
    }
    let v_inv = desc_inv(ref_h, v);
    let mut inverse = [0u64; 64];
    inverse[..h as usize].copy_from_slice(&base.inverse[..h as usize]);
    for (index, column) in inverse
        .iter_mut()
        .skip(h as usize)
        .enumerate()
        .take(h as usize)
    {
        let beta = desc_mul(ref_h, 1 << index, v_inv);
        let alpha = desc_mul(ref_h, beta, u);
        *column = fold(&base.inverse, alpha) | (fold(&base.inverse, beta) << h);
    }
    PhiMap {
        degree: n,
        forward,
        inverse,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Elem;
    use crate::binary::{Aes8, FanPaar16, FanPaar32, FanPaar64, Gf1};

    fn check_tower_phi(desc: &Descriptor) {
        let phi = build_phi(desc, desc.root);
        let n = phi.degree;
        let h = n / 2;
        for index in 0..n as usize {
            assert_eq!(fold(&phi.inverse, phi.forward[index]), 1 << index);
        }
        let DescNode::Extension {
            coefficients,
            relative_degree: 2,
            ..
        } = desc.nodes[desc.root as usize]
        else {
            panic!("the shipped tower root is a quadratic extension node");
        };
        let transported_a = fold(&phi.forward, coefficients[1]);
        let transported_b = fold(&phi.forward, coefficients[0]);
        let ref_n = reference(n);
        let z = phi.forward[h as usize];
        assert_eq!(
            desc_mul(ref_n, z, z) ^ desc_mul(ref_n, z, transported_a) ^ transported_b,
            0,
            "the shipped tower root fails its transported relation"
        );
        assert!(z <= z ^ transported_a, "the chosen root is not minimal");
    }

    #[test]
    fn shipped_tower_reference_maps_satisfy_their_relations() {
        check_tower_phi(&REFERENCE_16);
        check_tower_phi(&REFERENCE_32);
        check_tower_phi(&REFERENCE_64);
        check_tower_phi(&<FanPaar16 as FieldDesc>::DESC);
        check_tower_phi(&<FanPaar32 as FieldDesc>::DESC);
        check_tower_phi(&<FanPaar64 as FieldDesc>::DESC);
    }

    #[test]
    fn reference_ladder_steps_are_frozen() {
        let step = ladder_step(1);
        assert_eq!(step[0], 1);
        for d in [8u32, 16, 32] {
            let step = ladder_step(d);
            for (index, column) in step.iter().enumerate().take(d as usize) {
                assert_eq!(*column, 1 << index);
            }
        }
        let columns = ladder_inclusion(8, 64);
        for (index, column) in columns.iter().enumerate().take(8) {
            assert_eq!(*column, 1 << index);
        }
    }

    #[test]
    fn artin_schreier_solutions_satisfy_their_equations() {
        for h in [16u32, 32, 64] {
            let field = reference(h);
            let mut state = 0x0123_4567_89ab_cdefu64;
            for _ in 0..8 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                if desc_trace(field, state) == 0 {
                    let w = solve_artin_schreier(h, state);
                    assert_eq!(desc_mul(field, w, w) ^ w, state);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "no reference field of degree")]
    fn reference_rejects_an_unsupported_degree() {
        let _ = reference(core::hint::black_box(3));
    }

    #[test]
    #[should_panic(expected = "has no root")]
    fn smallest_root_rejects_a_polynomial_without_nonzero_roots() {
        let _ = smallest_root(&REFERENCE_2, 2, core::hint::black_box(0x4));
    }

    #[test]
    #[should_panic(expected = "has no solution")]
    fn artin_schreier_rejects_a_trace_one_right_side() {
        let _ = solve_artin_schreier(1, core::hint::black_box(1));
    }

    crate::field! {
        Norm4 = binary(0x13, basis = normal(0x8));
        Cant4 = binary(0x13, basis = cantor(0xE));
        Norm8 = binary(0x11B, basis = normal(0x20));
        Cant8 = binary(0x11B, basis = cantor(0x20));
        Gf8Cube = extension(Gf1, [1, 1, 0], storage = packed);
        AesCube = extension(Aes8, [1, 1, 0], storage = packed);
        Poly4 = binary(0x13);
        Poly4Cube = extension(Poly4, [1, 1, 0], storage = packed);
        Gf1Ext8 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0], storage = packed);
    }

    #[test]
    fn desc_mul_and_inv_cover_all_binary_descriptor_variants() {
        use crate::__private::StorageKind;
        use crate::field::FieldElem;
        use core::hint::black_box;

        // Gf1
        assert_eq!(desc_mul_at(&REFERENCE_1, 0, black_box(1), black_box(1)), 1);
        assert_eq!(desc_mul_at(&REFERENCE_1, 0, black_box(1), black_box(0)), 0);
        assert_eq!(desc_inv_at(&REFERENCE_1, 0, black_box(0)), 0);
        assert_eq!(desc_inv_at(&REFERENCE_1, 0, black_box(1)), 1);

        // Polynomial
        let inv4 = desc_inv_at(&REFERENCE_4, 0, black_box(5));
        assert_eq!(
            desc_mul_at(&REFERENCE_4, 0, black_box(5), black_box(inv4)),
            1
        );
        assert_eq!(desc_inv_at(&REFERENCE_4, 0, black_box(0)), 0);

        // Basis (Normal & Cantor)
        let norm_desc = <Norm8 as FieldDesc>::DESC;
        let cant_desc = <Cant8 as FieldDesc>::DESC;
        let norm_one = apply_basis_u8(
            match norm_desc.nodes[norm_desc.root as usize] {
                DescNode::Basis { from_base, .. } => from_base,
                _ => unreachable!(),
            },
            1,
        );
        let a_norm = black_box(0x53u64);
        let inv_norm = desc_inv_at(&norm_desc, norm_desc.root, a_norm);
        assert_eq!(
            desc_mul_at(&norm_desc, norm_desc.root, a_norm, black_box(inv_norm)),
            u64::from(norm_one)
        );
        let cant_one = apply_basis_u8(
            match cant_desc.nodes[cant_desc.root as usize] {
                DescNode::Basis { from_base, .. } => from_base,
                _ => unreachable!(),
            },
            1,
        );
        let a_cant = black_box(0x2du64);
        let inv_cant = desc_inv_at(&cant_desc, cant_desc.root, a_cant);
        assert_eq!(
            desc_mul_at(&cant_desc, cant_desc.root, a_cant, black_box(inv_cant)),
            u64::from(cant_one)
        );

        // Quadratic Extension with c1 != 0 and c1 == 0
        let a16 = black_box(0x1234u64);
        let inv16 = desc_inv_at(&REFERENCE_16, REFERENCE_16.root, a16);
        assert_eq!(
            desc_mul_at(&REFERENCE_16, REFERENCE_16.root, a16, black_box(inv16)),
            1
        );
        let pure_quad = REFERENCE_8.append_extension(2, &[0x20, 0], StorageKind::Packed, 16);
        let pq_a = black_box(0x0305u64);
        let pq_b = black_box(0x0709u64);
        let pq_prod = desc_mul_at(&pure_quad, pure_quad.root, pq_a, pq_b);
        assert_ne!(pq_prod, 0);

        // Degree >= 3 binary Extension (`relative_degree != 2` loop in `desc_mul_at`)
        let gf8_desc = <Gf8Cube as FieldDesc>::DESC;
        let aes3_desc = <AesCube as FieldDesc>::DESC;
        let g_a = black_box(0x05u64);
        let g_b = black_box(0x06u64);
        assert_eq!(
            desc_mul_at(&gf8_desc, gf8_desc.root, g_a, g_b),
            u64::from((Elem::<Gf8Cube>::from_raw(5) * Elem::<Gf8Cube>::from_raw(6)).to_raw())
        );
        assert_eq!(desc_mul_at(&gf8_desc, gf8_desc.root, black_box(0), g_b), 0);
        let c_a = black_box(0x0012_3456u64);
        let c_b = black_box(0x00ab_cdefu64);
        assert_eq!(
            desc_mul_at(&aes3_desc, aes3_desc.root, c_a, c_b),
            u64::from(
                (Elem::<AesCube>::from_raw(0x0012_3456) * Elem::<AesCube>::from_raw(0x00ab_cdef))
                    .to_raw()
            )
        );
    }

    #[test]
    fn ladder_covers_canonical_images_and_reference_variants() {
        use crate::binary::Rs8;
        use core::hint::black_box;

        let norm_desc = <Norm8 as FieldDesc>::DESC;
        let cant_desc = <Cant8 as FieldDesc>::DESC;
        let gf8_desc = <Gf8Cube as FieldDesc>::DESC;
        let norm_one = apply_basis_u8(
            match norm_desc.nodes[norm_desc.root as usize] {
                DescNode::Basis { from_base, .. } => from_base,
                _ => unreachable!(),
            },
            1,
        );

        assert!(covers(black_box(&REFERENCE_1)));
        assert!(covers(black_box(&norm_desc)));
        assert!(covers(black_box(&<Gf1Ext8 as FieldDesc>::DESC)));
        assert!(!covers(black_box(
            &<crate::prime::Mersenne31 as FieldDesc>::DESC
        )));
        assert!(!covers(black_box(&gf8_desc)));
        assert!(!covers(black_box(&<Poly4Cube as FieldDesc>::DESC)));
        let mut bad = REFERENCE_2;
        bad.len = 2;
        bad.nodes[1] = DescNode::Unused;
        assert!(!covers(black_box(&bad)));

        assert!(canonical_images(&gf8_desc, &REFERENCE_8, &[2]).is_none());
        assert!(canonical_images(&REFERENCE_8, &gf8_desc, &[2]).is_none());

        let rs_desc = <Rs8 as FieldDesc>::DESC;
        assert!(canonical_images(&rs_desc, &REFERENCE_8, &[2]).is_some());
        assert!(canonical_images(&norm_desc, &cant_desc, &[u64::from(norm_one)]).is_some());
        assert!(
            canonical_images(
                &<Norm4 as FieldDesc>::DESC,
                &<Cant4 as FieldDesc>::DESC,
                &[2]
            )
            .is_some()
        );
        assert!(canonical_images(&<Gf1Ext8 as FieldDesc>::DESC, &REFERENCE_8, &[2]).is_some());
        assert!(canonical_images(&REFERENCE_2, &REFERENCE_16, &[2]).is_some());
        assert!(canonical_images(&REFERENCE_4, &REFERENCE_16, &[2]).is_some());

        // `reference` all supported degrees
        for deg in [1u32, 2, 4, 8, 16, 32, 64] {
            assert_eq!(reference(black_box(deg)).degree(), deg);
        }
        assert_eq!(<Gf1 as crate::Field>::NAME, "GF(2)");
    }
}
