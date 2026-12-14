//! Multiplicative group order factorization, generator checks, and two-adic root validators.
//!
//! Implements Requirements 10, 15, 27, and 28:
//! - Validation of user-supplied `group_order_factors` against `ORDER - 1` and Req 10 primality.
//! - Deterministic trial-division factoring of `ORDER - 1` under a fixed work budget.
//! - Exact-order verification for stated `generator` (never searches for a generator).
//! - Verification and derivation of `two_adic_root` for `s = TWO_ADICITY`.

use core::cmp::Ordering;
use core::fmt;

use crate::descriptor::Descriptor;
use crate::eval::{MAX_ELEM_WORDS, canonicalize, eq, is_one, is_zero, neg, one, pow, square};
use crate::limb::{
    MAX_ORDER_LIMBS, MAX_WIDE_LIMBS, cmp, copy, div_rem, div_rem_u64, is_one as limb_is_one,
    is_zero as limb_is_zero, mul, norm_len, prefix, prefix_mut, rem_u64, shr, sub_u64_assign,
    to_u128, trailing_zeros, two_adicity,
};
use crate::primality::{Primality, ProvenPrime, classify_primality};

/// Default deterministic trial-division work budget (number of odd candidates tested).
pub const DEFAULT_FACTOR_WORK_BUDGET: u64 = 1_000_000;

/// Maximum distinct prime factors possible for any integer `< 2^4096` (`prod_{i<=357} p_i > 2^4096`).
pub const MAX_DISTINCT_FACTORS: usize = 384;

/// Limb arena capacity for storing all distinct prime factors of any `< 2^4096` integer.
const FACTOR_ARENA_LIMBS: usize = 512;

/// Fixed-capacity `#![no_std]` container storing the prime factorization of `ORDER - 1`.
#[derive(Clone, Copy, Debug)]
pub struct FactorArena {
    limbs: [u64; FACTOR_ARENA_LIMBS],
    entries: [(u16, u8, u32); MAX_DISTINCT_FACTORS],
    len: usize,
    limbs_used: usize,
}

impl FactorArena {
    /// Creates an empty [`FactorArena`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            limbs: [0u64; FACTOR_ARENA_LIMBS],
            entries: [(0, 0, 0); MAX_DISTINCT_FACTORS],
            len: 0,
            limbs_used: 0,
        }
    }

    /// Number of distinct prime factors stored.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no factors are stored (`ORDER - 1 == 1`).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `(prime_limbs, exponent)` for factor index `idx`.
    ///
    /// # Panics
    /// Panics if `idx >= self.len()`.
    #[must_use]
    pub const fn get(&self, idx: usize) -> (&[u64], u32) {
        assert!(idx < self.len, "factor index out of bounds");
        let (off, count, exp) = self.entries[idx];
        let (_, tail) = self.limbs.split_at(off as usize);
        (prefix(tail, count as usize), exp)
    }

    /// Appends a `(prime, exponent)` entry.
    ///
    /// # Errors
    /// Returns [`GroupError::FactorCapacityExceeded`] if capacity is exhausted.
    pub const fn push(&mut self, prime: &[u64], exponent: u32) -> Result<(), GroupError> {
        if exponent == 0 {
            return Err(GroupError::InvalidFactorization);
        }
        let np = norm_len(prime);
        if np == 0 || np > MAX_ORDER_LIMBS {
            return Err(GroupError::InvalidFactorization);
        }
        if self.len >= MAX_DISTINCT_FACTORS || self.limbs_used + np > FACTOR_ARENA_LIMBS {
            return Err(GroupError::FactorCapacityExceeded);
        }
        let off = self.limbs_used;
        let (_, dst) = self.limbs.split_at_mut(off);
        copy(prefix_mut(dst, np), prefix(prime, np));
        self.entries[self.len] = (off as u16, np as u8, exponent);
        self.len += 1;
        self.limbs_used += np;
        Ok(())
    }
}

impl Default for FactorArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors produced by group-order factorization, generator, and two-adic root validators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupError {
    /// Group order `ORDER - 1` is zero (`ORDER <= 1`).
    EmptyGroup,
    /// Supplied factorization is empty (when `ORDER - 1 > 1`) or contains a zero exponent.
    InvalidFactorization,
    /// Supplied factorization contains duplicate prime factors.
    DuplicateFactor,
    /// A factor in `group_order_factors` is composite.
    CompositeFactor,
    /// A factor in `group_order_factors` is only `Probable` without permission.
    FactorOnlyProbable,
    /// A supplied factor does not divide `ORDER - 1`.
    FactorDoesNotDivideOrder,
    /// Product of supplied factors with multiplicity differs from `ORDER - 1`.
    FactorProductMismatch,
    /// Deterministic trial division exceeded its work budget; supply `group_order_factors`.
    FactorBudgetExceeded,
    /// Factor arena capacity exceeded.
    FactorCapacityExceeded,
    /// Generator literal is zero, non-canonical, or wrong length.
    InvalidGeneratorElement,
    /// Stated generator does not have exact multiplicative order `ORDER - 1`.
    NotPrimitiveGenerator,
    /// `TWO_ADICITY == 0`: no nontrivial two-adic root exists.
    ZeroTwoAdicity,
    /// Two-adic root is zero, non-canonical, or fails primitive `2^s`-th root equations.
    InvalidTwoAdicRoot,
    /// Stated `two_adic_root` disagrees with `generator^((ORDER - 1) / 2^s)`.
    TwoAdicRootGeneratorMismatch,
    /// Cannot derive `two_adic_root` for `s >= 2` without a generator or explicit root.
    MissingTwoAdicWitness,
    /// Element slice size does not match descriptor element words.
    ElementLengthMismatch,
}

impl fmt::Display for GroupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGroup => f.write_str("multiplicative group order is zero"),
            Self::InvalidFactorization => {
                f.write_str("invalid group_order_factors: empty or zero exponent")
            }
            Self::DuplicateFactor => f.write_str("duplicate prime factor in group_order_factors"),
            Self::CompositeFactor => f.write_str("group_order_factors contains a composite entry"),
            Self::FactorOnlyProbable => {
                f.write_str("group_order_factors contains a Probable prime without probable_prime = true")
            }
            Self::FactorDoesNotDivideOrder => {
                f.write_str("factor in group_order_factors does not divide ORDER - 1")
            }
            Self::FactorProductMismatch => {
                f.write_str("product of group_order_factors with multiplicity does not equal ORDER - 1")
            }
            Self::FactorBudgetExceeded => f.write_str(
                "deterministic trial-division budget exceeded; provide group_order_factors explicitly",
            ),
            Self::FactorCapacityExceeded => f.write_str("group factor arena capacity exceeded"),
            Self::InvalidGeneratorElement => {
                f.write_str("generator is zero, non-canonical, or malformed")
            }
            Self::NotPrimitiveGenerator => {
                f.write_str("stated generator does not have exact order ORDER - 1")
            }
            Self::ZeroTwoAdicity => {
                f.write_str("field has TWO_ADICITY == 0 and admits no nontrivial two-adic root")
            }
            Self::InvalidTwoAdicRoot => {
                f.write_str("two_adic_root does not satisfy primitive 2^TWO_ADICITY-th root conditions")
            }
            Self::TwoAdicRootGeneratorMismatch => {
                f.write_str("stated two_adic_root disagrees with generator^((ORDER - 1) / 2^TWO_ADICITY)")
            }
            Self::MissingTwoAdicWitness => {
                f.write_str("cannot derive two_adic_root for TWO_ADICITY >= 2 without generator")
            }
            Self::ElementLengthMismatch => f.write_str("element slice length mismatch"),
        }
    }
}

impl core::error::Error for GroupError {}

/// Validates user-supplied `group_order_factors` against `order` (`ORDER`, not `ORDER - 1`).
///
/// Checks:
/// - Every factor passes Req 10 primality (`Deterministic` or `Proven`, or `Probable` if `allow_probable`).
/// - Every factor is distinct, has `exponent >= 1`, and divides `ORDER - 1`.
/// - Full product with multiplicity equals `ORDER - 1`.
///
/// # Errors
/// Returns [`GroupError`] on any validation failure.
pub fn validate_group_order_factors(
    order: &[u64],
    factors: &[(&[u64], u32)],
    allow_probable: bool,
) -> Result<FactorArena, GroupError> {
    validate_factors_inner(order, factors, allow_probable, true)
}

/// Validates user-supplied `group_order_factors` where every prime factor carries a [`ProvenPrime`] token.
///
/// # Errors
/// Returns [`GroupError`] on divisibility, multiplicity, duplicate, or product mismatch.
pub fn validate_group_order_factors_proven(
    order: &[u64],
    factors: &[(&ProvenPrime<'_>, u32)],
) -> Result<FactorArena, GroupError> {
    let mut raw_refs: [(&[u64], u32); MAX_DISTINCT_FACTORS] = [(&[], 0); MAX_DISTINCT_FACTORS];
    if factors.len() > MAX_DISTINCT_FACTORS {
        return Err(GroupError::FactorCapacityExceeded);
    }
    for (i, &(pp, exp)) in factors.iter().enumerate() {
        if !matches!(pp.primality(), Primality::Deterministic | Primality::Proven) {
            return Err(GroupError::FactorOnlyProbable);
        }
        raw_refs[i] = (pp.as_limbs(), exp);
    }
    validate_factors_inner(order, &raw_refs[..factors.len()], false, false)
}

fn validate_factors_inner(
    order: &[u64],
    factors: &[(&[u64], u32)],
    allow_probable: bool,
    check_primality: bool,
) -> Result<FactorArena, GroupError> {
    let mut order_m1 = [0u64; MAX_ORDER_LIMBS];
    let no = norm_len(order);
    if no == 0 || no > MAX_ORDER_LIMBS || limb_is_one(order) {
        return Err(GroupError::EmptyGroup);
    }
    copy(&mut order_m1[..no], &order[..no]);
    let _ = sub_u64_assign(&mut order_m1[..no], 1);
    let nm = norm_len(&order_m1[..no]);
    let target = &order_m1[..nm];

    if limb_is_one(target) {
        return if factors.is_empty() {
            Ok(FactorArena::new())
        } else {
            Err(GroupError::FactorProductMismatch)
        };
    }
    if factors.is_empty() {
        return Err(GroupError::InvalidFactorization);
    }

    let mut arena = FactorArena::new();
    let mut product = [0u64; MAX_ORDER_LIMBS];
    product[0] = 1;
    let mut wide = [0u64; MAX_WIDE_LIMBS];
    let mut q_buf = [0u64; MAX_ORDER_LIMBS];
    let mut r_buf = [0u64; MAX_ORDER_LIMBS];

    for (i, &(q, exp)) in factors.iter().enumerate() {
        if exp == 0 {
            return Err(GroupError::InvalidFactorization);
        }
        let nq = norm_len(q);
        if nq == 0 || nq > nm {
            return Err(GroupError::FactorDoesNotDivideOrder);
        }
        let q_norm = &q[..nq];
        if factors
            .iter()
            .take(i)
            .any(|&(prev, _)| crate::limb::eq(q_norm, prev))
        {
            return Err(GroupError::DuplicateFactor);
        }
        if check_primality {
            match classify_primality(q_norm) {
                Primality::Composite => return Err(GroupError::CompositeFactor),
                Primality::Probable if !allow_probable => {
                    return Err(GroupError::FactorOnlyProbable);
                }
                Primality::Deterministic | Primality::Proven | Primality::Probable => {}
            }
        }
        div_rem(&mut q_buf[..nm], &mut r_buf[..nq], target, q_norm);
        if !limb_is_zero(&r_buf[..nq]) {
            return Err(GroupError::FactorDoesNotDivideOrder);
        }
        for _ in 0..exp {
            let np_cur = norm_len(&product[..nm]);
            if np_cur + nq > MAX_WIDE_LIMBS {
                return Err(GroupError::FactorProductMismatch);
            }
            mul(&mut wide[..np_cur + nq], &product[..np_cur], q_norm);
            let nw = norm_len(&wide[..np_cur + nq]);
            if nw > nm || matches!(cmp(&wide[..nw], target), Ordering::Greater) {
                return Err(GroupError::FactorProductMismatch);
            }
            product[..nm].fill(0);
            product[..nw].copy_from_slice(&wide[..nw]);
        }
        arena.push(q_norm, exp)?;
    }

    if !crate::limb::eq(&product[..nm], target) {
        return Err(GroupError::FactorProductMismatch);
    }
    Ok(arena)
}

/// Deterministically factors `order - 1` by trial division under `budget` steps when omitted.
///
/// Extracts powers of `2`, tests primality of the remaining cofactor after each found divisor,
/// and terminates with [`GroupError::FactorBudgetExceeded`] if unfactored after `budget` steps.
///
/// # Errors
/// Returns [`GroupError`] if `order <= 1`, budget is exhausted, or cofactor is only probable without `allow_probable`.
pub fn factor_order_minus_one(
    order: &[u64],
    budget: u64,
    allow_probable: bool,
) -> Result<FactorArena, GroupError> {
    let no = norm_len(order);
    if no == 0 || no > MAX_ORDER_LIMBS || limb_is_one(order) {
        return Err(GroupError::EmptyGroup);
    }
    let mut cur = [0u64; MAX_ORDER_LIMBS];
    copy(&mut cur[..no], &order[..no]);
    let _ = sub_u64_assign(&mut cur[..no], 1);
    let mut n_cur = norm_len(&cur[..no]);

    let mut arena = FactorArena::new();
    if limb_is_one(&cur[..n_cur]) {
        return Ok(arena);
    }

    if let Some(tz) = trailing_zeros(&cur[..n_cur])
        && tz > 0
    {
        arena.push(&[2], tz)?;
        let mut shifted = [0u64; MAX_ORDER_LIMBS];
        shr(&mut shifted[..n_cur], &cur[..n_cur], tz);
        cur[..n_cur].copy_from_slice(&shifted[..n_cur]);
        n_cur = norm_len(&cur[..n_cur]);
        if limb_is_one(&cur[..n_cur]) {
            return Ok(arena);
        }
    }

    match check_cofactor(&cur[..n_cur], allow_probable) {
        Ok(true) => {
            arena.push(&cur[..n_cur], 1)?;
            return Ok(arena);
        }
        Ok(false) => {}
        Err(e) => return Err(e),
    }

    let mut q = [0u64; MAX_ORDER_LIMBS];
    let mut steps = 0u64;

    // Test 3, then 2,3-wheel: 5, 7, 11, 13, ... (+2, +4 alternating).
    let mut d = 3u64;
    let mut step_inc = 2u64;
    while steps < budget {
        if let Some(c_u128) = to_u128(&cur[..n_cur])
            && (d as u128) * (d as u128) > c_u128
        {
            arena.push(&cur[..n_cur], 1)?;
            return Ok(arena);
        }
        if rem_u64(&cur[..n_cur], d) == 0 {
            let mut exp = 0u32;
            while rem_u64(&cur[..n_cur], d) == 0 {
                let _ = div_rem_u64(&mut q[..n_cur], &cur[..n_cur], d);
                cur[..n_cur].copy_from_slice(&q[..n_cur]);
                q[..n_cur].fill(0);
                n_cur = norm_len(&cur[..n_cur]);
                exp += 1;
            }
            arena.push(&[d], exp)?;
            if limb_is_one(&cur[..n_cur]) {
                return Ok(arena);
            }
            match check_cofactor(&cur[..n_cur], allow_probable) {
                Ok(true) => {
                    arena.push(&cur[..n_cur], 1)?;
                    return Ok(arena);
                }
                Ok(false) => {}
                Err(e) => return Err(e),
            }
        }
        steps += 1;
        if d == 3 {
            d = 5;
            step_inc = 2;
        } else {
            d = match d.checked_add(step_inc) {
                Some(next) => next,
                None => break,
            };
            step_inc = 6 - step_inc;
        }
    }

    Err(GroupError::FactorBudgetExceeded)
}

fn check_cofactor(cofactor: &[u64], allow_probable: bool) -> Result<bool, GroupError> {
    match classify_primality(cofactor) {
        Primality::Deterministic | Primality::Proven => Ok(true),
        Primality::Probable => {
            if allow_probable {
                Ok(true)
            } else {
                Err(GroupError::FactorOnlyProbable)
            }
        }
        Primality::Composite => Ok(false),
    }
}

/// Verifies that `generator` has exact multiplicative order `ORDER - 1` in `desc`.
///
/// Never searches for a generator (Req 27).
///
/// # Errors
/// Returns [`GroupError`] if `generator` is malformed, zero, or fails exact order checks.
pub fn verify_generator(
    desc: &Descriptor,
    generator: &[u64],
    factors: &FactorArena,
) -> Result<(), GroupError> {
    let root = desc.root_index();
    let w = desc.element_words(root);
    if generator.len() != w {
        return Err(GroupError::ElementLengthMismatch);
    }
    let mut canon = [0u64; MAX_ELEM_WORDS];
    canonicalize(desc, root, &mut canon[..w], generator);
    if !eq(desc, root, &canon[..w], generator) || is_zero(desc, root, generator) {
        return Err(GroupError::InvalidGeneratorElement);
    }

    let order = desc.order();
    let no = norm_len(&order);
    if no == 0 || (no == 1 && order[0] <= 1) {
        return Err(GroupError::EmptyGroup);
    }
    let mut order_m1 = order;
    let _ = sub_u64_assign(&mut order_m1[..no], 1);
    let nm = norm_len(&order_m1[..no]);

    let mut out = [0u64; MAX_ELEM_WORDS];
    pow(desc, root, &mut out[..w], generator, &order_m1[..nm]);
    if !is_one(desc, root, &out[..w]) {
        return Err(GroupError::NotPrimitiveGenerator);
    }

    let mut sub_exp = [0u64; MAX_ORDER_LIMBS];
    let mut rem_buf = [0u64; MAX_ORDER_LIMBS];
    for i in 0..factors.len() {
        let (q, _) = factors.get(i);
        div_rem(
            &mut sub_exp[..nm],
            &mut rem_buf[..q.len()],
            &order_m1[..nm],
            q,
        );
        if !limb_is_zero(&rem_buf[..q.len()]) {
            return Err(GroupError::FactorDoesNotDivideOrder);
        }
        pow(desc, root, &mut out[..w], generator, &sub_exp[..nm]);
        if is_one(desc, root, &out[..w]) {
            return Err(GroupError::NotPrimitiveGenerator);
        }
        sub_exp[..nm].fill(0);
    }
    Ok(())
}

/// Verifies a stated `two_adic_root` against `s = TWO_ADICITY` and optional `generator` (Req 28).
///
/// Rules:
/// - `s == 0`: rejected with [`GroupError::ZeroTwoAdicity`].
/// - `s == 1`: requires `two_adic_root == -ONE`.
/// - `s >= 2`: requires `r^(2^(s-1)) != ONE` and `r^(2^s) == ONE`.
/// - If `generator` is `Some(g)`, requires `two_adic_root == g^((ORDER - 1) / 2^s)`.
///
/// # Errors
/// Returns [`GroupError`] on any mismatch or invalid root.
pub fn verify_two_adic_root(
    desc: &Descriptor,
    two_adic_root: &[u64],
    generator: Option<&[u64]>,
) -> Result<(), GroupError> {
    let root = desc.root_index();
    let w = desc.element_words(root);
    if two_adic_root.len() != w {
        return Err(GroupError::ElementLengthMismatch);
    }
    let mut canon = [0u64; MAX_ELEM_WORDS];
    canonicalize(desc, root, &mut canon[..w], two_adic_root);
    if !eq(desc, root, &canon[..w], two_adic_root) || is_zero(desc, root, two_adic_root) {
        return Err(GroupError::InvalidTwoAdicRoot);
    }

    let order = desc.order();
    let s = two_adicity(&order).ok_or(GroupError::EmptyGroup)?;
    if s == 0 {
        return Err(GroupError::ZeroTwoAdicity);
    }

    if s == 1 {
        let mut one_elem = [0u64; MAX_ELEM_WORDS];
        let mut neg_one = [0u64; MAX_ELEM_WORDS];
        one(desc, root, &mut one_elem[..w]);
        neg(desc, root, &mut neg_one[..w], &one_elem[..w]);
        if !eq(desc, root, two_adic_root, &neg_one[..w]) {
            return Err(GroupError::InvalidTwoAdicRoot);
        }
    } else {
        let mut cur = [0u64; MAX_ELEM_WORDS];
        let mut next = [0u64; MAX_ELEM_WORDS];
        cur[..w].copy_from_slice(two_adic_root);
        for _ in 0..(s - 1) {
            square(desc, root, &mut next[..w], &cur[..w]);
            cur[..w].copy_from_slice(&next[..w]);
        }
        if is_one(desc, root, &cur[..w]) {
            return Err(GroupError::InvalidTwoAdicRoot);
        }
        square(desc, root, &mut next[..w], &cur[..w]);
        if !is_one(desc, root, &next[..w]) {
            return Err(GroupError::InvalidTwoAdicRoot);
        }
    }

    if let Some(gen_elem) = generator {
        if gen_elem.len() != w {
            return Err(GroupError::ElementLengthMismatch);
        }
        let mut derived = [0u64; MAX_ELEM_WORDS];
        derive_from_generator(desc, &order, s, gen_elem, &mut derived[..w]);
        if !eq(desc, root, two_adic_root, &derived[..w]) {
            return Err(GroupError::TwoAdicRootGeneratorMismatch);
        }
    }

    Ok(())
}

/// Auto-derives `two_adic_root` when omitted (`s == 1 -> -ONE`; `s >= 2 -> generator^((ORDER - 1) / 2^s)`).
///
/// # Errors
/// Returns [`GroupError::ZeroTwoAdicity`] when `s == 0`, or [`GroupError::MissingTwoAdicWitness`]
/// when `s >= 2` and `generator` is `None`.
pub fn derive_two_adic_root(
    desc: &Descriptor,
    generator: Option<&[u64]>,
    out: &mut [u64],
) -> Result<(), GroupError> {
    let root = desc.root_index();
    let w = desc.element_words(root);
    if out.len() < w {
        return Err(GroupError::ElementLengthMismatch);
    }
    let order = desc.order();
    let s = two_adicity(&order).ok_or(GroupError::EmptyGroup)?;
    if s == 0 {
        return Err(GroupError::ZeroTwoAdicity);
    }
    if s == 1 {
        let mut one_elem = [0u64; MAX_ELEM_WORDS];
        one(desc, root, &mut one_elem[..w]);
        neg(desc, root, &mut out[..w], &one_elem[..w]);
        return Ok(());
    }
    let Some(gen_elem) = generator else {
        return Err(GroupError::MissingTwoAdicWitness);
    };
    if gen_elem.len() != w {
        return Err(GroupError::ElementLengthMismatch);
    }
    derive_from_generator(desc, &order, s, gen_elem, &mut out[..w]);
    Ok(())
}

fn derive_from_generator(
    desc: &Descriptor,
    order: &[u64; MAX_ORDER_LIMBS],
    s: u32,
    generator: &[u64],
    out: &mut [u64],
) {
    let root = desc.root_index();
    let no = norm_len(order);
    let mut order_m1 = *order;
    let _ = sub_u64_assign(&mut order_m1[..no], 1);
    let mut exp = [0u64; MAX_ORDER_LIMBS];
    shr(&mut exp[..no], &order_m1[..no], s);
    let ne = norm_len(&exp[..no]);
    pow(desc, root, out, generator, &exp[..ne]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{PrimePresentation, Storage};

    #[test]
    fn factor_trial_division_shipped_fields() {
        // Mersenne31: p = 2^31 - 1, p - 1 = 2 * 3^2 * 7 * 11 * 31 * 151 * 331.
        let m31 =
            Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold).unwrap();
        let factors_m31 =
            factor_order_minus_one(&m31.order(), DEFAULT_FACTOR_WORK_BUDGET, false).unwrap();
        assert_eq!(factors_m31.len(), 7);
        assert!(verify_generator(&m31, &[7], &factors_m31).is_ok());
        assert_eq!(
            verify_generator(&m31, &[4], &factors_m31),
            Err(GroupError::NotPrimitiveGenerator)
        );
        // M31 has TWO_ADICITY = 1 -> -ONE = 0x7FFF_FFFE.
        let mut derived = [0u64; 1];
        derive_two_adic_root(&m31, None, &mut derived).unwrap();
        assert_eq!(derived[0], 0x7FFF_FFFE);
        assert!(verify_two_adic_root(&m31, &derived, Some(&[7])).is_ok());
        assert_eq!(
            verify_two_adic_root(&m31, &[2], None),
            Err(GroupError::InvalidTwoAdicRoot)
        );

        // Goldilocks: p = 2^64 - 2^32 + 1, TWO_ADICITY = 32.
        let gld = Descriptor::prime(
            &[0xFFFF_FFFF_0000_0001],
            64,
            1,
            PrimePresentation::GoldilocksFold,
        )
        .unwrap();
        let factors_gld =
            factor_order_minus_one(&gld.order(), DEFAULT_FACTOR_WORK_BUDGET, false).unwrap();
        assert!(verify_generator(&gld, &[7], &factors_gld).is_ok());
        let mut gld_root = [0u64; 1];
        derive_two_adic_root(&gld, Some(&[7]), &mut gld_root).unwrap();
        assert!(verify_two_adic_root(&gld, &gld_root, Some(&[7])).is_ok());
        // Square root of 2^32-th root fails (order 2^31 instead of 2^32).
        let mut bad_root = [0u64; 1];
        crate::eval::square(&gld, 0, &mut bad_root, &gld_root);
        assert_eq!(
            verify_two_adic_root(&gld, &bad_root, None),
            Err(GroupError::InvalidTwoAdicRoot)
        );
        // Distinct primitive 2^32-th root passes standalone, fails generator agreement if mismatched.
        let mut other_root = [0u64; 1];
        crate::eval::pow_u128(&gld, 0, &mut other_root, &gld_root, 3);
        assert!(verify_two_adic_root(&gld, &other_root, None).is_ok());
        assert_eq!(
            verify_two_adic_root(&gld, &other_root, Some(&[7])),
            Err(GroupError::TwoAdicRootGeneratorMismatch)
        );

        // GF(2^64): 2^64 - 1 = 3 * 5 * 17 * 257 * 641 * 65537 * 6700417.
        let aes = Descriptor::polynomial(8, 0x11B).unwrap();
        let r16 = aes
            .append_binary_extension_words(2, &[0x20, 0x01], Storage::Packed { width: 16 })
            .unwrap();
        let r32 = r16
            .append_binary_extension_words(2, &[0x2000, 0x0001], Storage::Packed { width: 32 })
            .unwrap();
        let r64 = r32
            .append_binary_extension_words(
                2,
                &[0x2000_0000, 0x0000_0001],
                Storage::Packed { width: 64 },
            )
            .unwrap();
        let factors_64 =
            factor_order_minus_one(&r64.order(), DEFAULT_FACTOR_WORK_BUDGET, false).unwrap();
        assert_eq!(factors_64.len(), 7);
        // Binary fields have TWO_ADICITY = 0 -> reject any two_adic_root.
        assert_eq!(
            verify_two_adic_root(&r64, &[1], None),
            Err(GroupError::ZeroTwoAdicity)
        );
        assert_eq!(
            derive_two_adic_root(&r64, None, &mut gld_root),
            Err(GroupError::ZeroTwoAdicity)
        );
    }

    #[test]
    fn quad_mersenne31_and_user_group_order_factors() {
        let m31 =
            Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold).unwrap();
        let qm31 = m31
            .append_extension_flat(2, &[1, 0], Storage::Components)
            .unwrap();
        let factors = validate_group_order_factors(
            &qm31.order(),
            &[
                (&[2], 32),
                (&[3], 2),
                (&[7], 1),
                (&[11], 1),
                (&[31], 1),
                (&[151], 1),
                (&[331], 1),
            ],
            false,
        )
        .unwrap();
        assert!(verify_generator(&qm31, &[1, 12], &factors).is_ok());

        let mut qm31_root = [0u64; 2];
        derive_two_adic_root(&qm31, Some(&[1, 12]), &mut qm31_root).unwrap();
        assert!(verify_two_adic_root(&qm31, &qm31_root, Some(&[1, 12])).is_ok());

        // Reject bad factorizations.
        assert_eq!(
            validate_group_order_factors(&qm31.order(), &[(&[4], 16)], false).unwrap_err(),
            GroupError::CompositeFactor
        );
        assert_eq!(
            validate_group_order_factors(&qm31.order(), &[(&[5], 1)], false).unwrap_err(),
            GroupError::FactorDoesNotDivideOrder
        );
        assert_eq!(
            validate_group_order_factors(&qm31.order(), &[(&[2], 31)], false).unwrap_err(),
            GroupError::FactorProductMismatch
        );

        // Budget exhaustion when small budget cannot factor large semiprime.
        let p_semi = [1_000_000_007u64 * 1_000_000_009u64 + 1]; // order - 1 = product of two ~30-bit primes!
        assert_eq!(
            factor_order_minus_one(&p_semi, 100, false).unwrap_err(),
            GroupError::FactorBudgetExceeded
        );
    }
}
