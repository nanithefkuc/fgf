//! Tiered primality testing and Lucas primality proof verification.
//!
//! Implements Requirements 7 and 10:
//! - Rejects `p == 2` at the prime-family boundary with an error naming `binary::Gf1`.
//! - `< 2^64`: exact 4.x deterministic Miller–Rabin base set -> `Deterministic`.
//! - `2^64 <= p < 3_317_044_064_679_887_385_961_981`: Miller–Rabin over the first
//!   13 prime bases `{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41}` -> `Deterministic`.
//! - `>= 3_317_044_064_679_887_385_961_981`: Baillie–PSW (base-2 strong probable prime,
//!   perfect-square rejection before Selfridge parameter search, strong Lucas test with
//!   Selfridge Method A parameters) plus extra Miller–Rabin bases `{3..=23}` -> `Probable`.
//! - Lucas primality upgrade (`Probable -> Proven`) from a complete factorization of `p - 1`
//!   into `Deterministic` or `Proven` primes (never `Probable`) and a primitive witness.

use core::cmp::Ordering;
use core::fmt;

use crate::limb::{
    self, MAX_ORDER_LIMBS, MAX_PRIME_BITS, MAX_WIDE_LIMBS, add_assign, add_mod, bit, bit_len, cmp,
    copy, div_rem, eq, is_even, is_one, is_perfect_square, is_zero, mont_mul, mont_n0, mont_pow,
    mont_r, mont_r2, mont_sqr, mul, norm_len, prefix, prefix_mut, rem_u64, shr, shr1_assign, sub,
    sub_mod, sub_u64_assign, to_u64, to_u128, trailing_zeros,
};

/// Exclusive upper bound below which the first 13 prime bases are deterministic (Sorenson–Webster 2015).
pub const DETERMINISTIC_13_BOUND: u128 = 3_317_044_064_679_887_385_961_981;

/// First 13 primes used for deterministic Miller–Rabin below [`DETERMINISTIC_13_BOUND`].
const FIRST_13_PRIMES: [u64; 13] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];

/// Extra Miller–Rabin bases combined with Baillie–PSW above [`DETERMINISTIC_13_BOUND`].
const EXTRA_MR_BASES: [u64; 8] = [3, 5, 7, 11, 13, 17, 19, 23];

/// Small primes used as an inexpensive trial-division filter for wide candidates.
const SMALL_FILTER_PRIMES: [u64; 25] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

/// Result of tiered primality classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primality {
    /// Definitely composite (or `< 2`).
    Composite,
    /// Deterministically proven prime by bounded Miller–Rabin classification.
    Deterministic,
    /// Deterministically proven prime via Lucas primality upgrade over proven factors.
    Proven,
    /// Passed Baillie–PSW and extra Miller–Rabin bases above the deterministic bound.
    Probable,
}

/// Errors produced by prime-field validation and Lucas primality upgrades.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrimeError {
    /// Value is `< 2` or composite.
    NotPrime,
    /// Characteristic 2 is rejected at the prime-family boundary; use `binary::Gf1`.
    CharacteristicTwoRequiresGf1,
    /// Prime modulus exceeds the 1024-bit design ceiling.
    ExceedsMaxPrimeBits,
    /// Modulus is only `Probable` and neither `probable_prime = true` nor a valid Lucas proof was supplied.
    ProbablePrimeNotPermitted,
    /// Lucas factor list is empty or contains a zero exponent.
    InvalidFactorization,
    /// Lucas factor list contains duplicate prime factors.
    DuplicateFactor,
    /// Product of supplied factors with multiplicity does not equal `p - 1`.
    FactorProductMismatch,
    /// A factor in `p - 1` is only `Probable` (never accepted by Lucas upgrade).
    FactorOnlyProbable,
    /// Witness does not have exact multiplicative order `p - 1` modulo `p`.
    InvalidWitness,
}

impl fmt::Display for PrimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPrime => f.write_str("modulus is not prime"),
            Self::CharacteristicTwoRequiresGf1 => {
                f.write_str("characteristic 2 is not valid for prime fields; use binary::Gf1")
            }
            Self::ExceedsMaxPrimeBits => f.write_str("prime modulus exceeds 1024-bit design ceiling"),
            Self::ProbablePrimeNotPermitted => f.write_str(
                "prime exceeds deterministic bound; set probable_prime = true or provide a valid Lucas proof",
            ),
            Self::InvalidFactorization => {
                f.write_str("invalid p - 1 factorization: empty list or zero exponent")
            }
            Self::DuplicateFactor => f.write_str("duplicate prime factor in p - 1 factorization"),
            Self::FactorProductMismatch => {
                f.write_str("product of p - 1 factors with multiplicity does not equal p - 1")
            }
            Self::FactorOnlyProbable => {
                f.write_str("Lucas primality upgrade requires Deterministic or Proven factors; Probable factors are rejected")
            }
            Self::InvalidWitness => {
                f.write_str("Lucas witness does not have exact multiplicative order p - 1 mod p")
            }
        }
    }
}

impl core::error::Error for PrimeError {}

/// Validated prime factor token guaranteed to be [`Primality::Deterministic`] or [`Primality::Proven`].
#[derive(Clone, Copy, Debug)]
pub struct ProvenPrime<'a> {
    limbs: &'a [u64],
    primality: Primality,
}

impl<'a> ProvenPrime<'a> {
    /// Returns the prime's little-endian limbs.
    #[inline]
    #[must_use]
    pub const fn as_limbs(&self) -> &'a [u64] {
        self.limbs
    }

    /// Returns the proven primality tier (`Deterministic` or `Proven`).
    #[inline]
    #[must_use]
    pub const fn primality(&self) -> Primality {
        self.primality
    }

    /// Validates `p` as a [`Primality::Deterministic`] prime.
    ///
    /// Rejects `Probable` primes with [`PrimeError::ProbablePrimeNotPermitted`] and
    /// composites with [`PrimeError::NotPrime`].
    ///
    /// # Errors
    /// Returns [`PrimeError`] if `p` is composite, exceeds [`MAX_PRIME_BITS`], or is above the deterministic bound.
    pub const fn deterministic(p: &'a [u64]) -> Result<Self, PrimeError> {
        if bit_len(p) > MAX_PRIME_BITS {
            return Err(PrimeError::ExceedsMaxPrimeBits);
        }
        match classify_primality(p) {
            Primality::Composite => Err(PrimeError::NotPrime),
            Primality::Deterministic => Ok(Self {
                limbs: p,
                primality: Primality::Deterministic,
            }),
            Primality::Proven => Ok(Self {
                limbs: p,
                primality: Primality::Proven,
            }),
            Primality::Probable => Err(PrimeError::ProbablePrimeNotPermitted),
        }
    }

    /// Upgrades `p` to [`Primality::Proven`] via Lucas's primality theorem using proven factors of `p - 1`.
    ///
    /// Every factor in `factors` is already a [`ProvenPrime`] (`Deterministic` or `Proven`,
    /// never `Probable`).
    ///
    /// # Errors
    /// Returns [`PrimeError`] if `p` is composite, exceeds [`MAX_PRIME_BITS`], the factorization
    /// is incomplete/mismatched, or `witness` fails exact order `p - 1` mod `p`.
    pub const fn lucas(
        p: &'a [u64],
        witness: &[u64],
        factors: &[(&ProvenPrime<'_>, u32)],
    ) -> Result<Self, PrimeError> {
        let status = match verify_lucas_upgrade(p, witness, factors) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        Ok(Self {
            limbs: p,
            primality: status,
        })
    }
}

/// Exact 4.x deterministic Miller–Rabin primality test for `u64`.
#[must_use]
pub const fn is_prime_u64(candidate: u64) -> bool {
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    const WITNESSES: [u64; 7] = [2, 325, 9375, 28_178, 450_775, 9_780_504, 1_795_265_022];

    if candidate < 2 {
        return false;
    }
    let mut i = 0;
    while i < SMALL.len() {
        let prime = SMALL[i];
        if candidate == prime {
            return true;
        }
        if candidate.is_multiple_of(prime) {
            return false;
        }
        i += 1;
    }
    let mut odd = candidate - 1;
    let mut shifts = 0u32;
    while (odd & 1) == 0 {
        odd >>= 1;
        shifts += 1;
    }
    let mut i = 0;
    while i < WITNESSES.len() {
        let residue = WITNESSES[i] % candidate;
        i += 1;
        if residue == 0 {
            continue;
        }
        let mut trial = powmod_u64(residue, odd, candidate);
        if trial == 1 || trial == candidate - 1 {
            continue;
        }
        let mut round = 1;
        let mut composite = true;
        while round < shifts {
            trial = ((trial as u128 * trial as u128) % candidate as u128) as u64;
            if trial == candidate - 1 {
                composite = false;
                break;
            }
            round += 1;
        }
        if composite {
            return false;
        }
    }
    true
}

#[inline]
const fn powmod_u64(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut result = 1 % modulus;
    base %= modulus;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = ((result as u128 * base as u128) % modulus as u128) as u64;
        }
        base = ((base as u128 * base as u128) % modulus as u128) as u64;
        exponent >>= 1;
    }
    result
}

/// Classifies the primality of unsigned integer `p` (little-endian limbs).
///
/// Note: `p == 2` classifies as [`Primality::Deterministic`] (needed when `2` appears as a
/// factor of `p - 1` or `ORDER - 1`). Prime-family field validation must call
/// [`validate_prime_field_modulus`], which rejects `p == 2` with
/// [`PrimeError::CharacteristicTwoRequiresGf1`].
///
/// # Panics
/// Panics if `norm_len(p) > MAX_ORDER_LIMBS`.
#[must_use]
pub const fn classify_primality(p: &[u64]) -> Primality {
    let np = norm_len(p);
    assert!(
        np <= MAX_ORDER_LIMBS,
        "primality input exceeds MAX_ORDER_LIMBS"
    );
    if np == 0 {
        return Primality::Composite;
    }
    let p_norm = prefix(p, np);
    if let Some(v) = to_u64(p_norm) {
        return if is_prime_u64(v) {
            Primality::Deterministic
        } else {
            Primality::Composite
        };
    }
    if is_even(p_norm) {
        return Primality::Composite;
    }

    if let Some(v) = to_u128(p_norm)
        && v < DETERMINISTIC_13_BOUND
    {
        if !trial_divide(p_norm, &FIRST_13_PRIMES) {
            return Primality::Composite;
        }
        return if miller_rabin_bases(p_norm, &FIRST_13_PRIMES) {
            Primality::Deterministic
        } else {
            Primality::Composite
        };
    }

    if !trial_divide(p_norm, &SMALL_FILTER_PRIMES) {
        return Primality::Composite;
    }
    if !baillie_psw_odd_gt2(p_norm) {
        return Primality::Composite;
    }
    if !miller_rabin_bases(p_norm, &EXTRA_MR_BASES) {
        return Primality::Composite;
    }
    Primality::Probable
}

/// Validates a prime-field modulus at the prime-family boundary (Req 7, Req 10).
///
/// - Rejects `p == 2` with [`PrimeError::CharacteristicTwoRequiresGf1`].
/// - Rejects primes wider than [`MAX_PRIME_BITS`] (1024 bits).
/// - Accepts [`Primality::Deterministic`] unconditionally.
/// - For [`Primality::Probable`]:
///   - If `lucas` is `Some((witness, factors))`, runs Lucas upgrade and returns `Ok(Primality::Proven)`.
///   - Else if `allow_probable`, returns `Ok(Primality::Probable)`.
///   - Else returns `Err(PrimeError::ProbablePrimeNotPermitted)`.
///
/// # Errors
/// Returns [`PrimeError`] on invalid, composite, characteristic-2, oversized, or unpermitted probable primes.
#[allow(clippy::type_complexity)]
pub const fn validate_prime_field_modulus(
    p: &[u64],
    allow_probable: bool,
    lucas: Option<(&[u64], &[(&ProvenPrime<'_>, u32)])>,
) -> Result<Primality, PrimeError> {
    if bit_len(p) > MAX_PRIME_BITS {
        return Err(PrimeError::ExceedsMaxPrimeBits);
    }
    if let Some(2) = to_u64(p) {
        return Err(PrimeError::CharacteristicTwoRequiresGf1);
    }
    match classify_primality(p) {
        Primality::Composite => Err(PrimeError::NotPrime),
        Primality::Deterministic => Ok(Primality::Deterministic),
        Primality::Proven => Ok(Primality::Proven),
        Primality::Probable => {
            if let Some((witness, factors)) = lucas {
                verify_lucas_upgrade(p, witness, factors)
            } else if allow_probable {
                Ok(Primality::Probable)
            } else {
                Err(PrimeError::ProbablePrimeNotPermitted)
            }
        }
    }
}

/// Runs the Baillie–PSW probable-prime test on an arbitrary odd integer `n >= 3`.
///
/// Performs:
/// 1. Base-2 strong probable-prime test.
/// 2. Explicit perfect-square rejection prior to Selfridge parameter search.
/// 3. Strong Lucas probable-prime test with Selfridge's Method A parameters.
#[must_use]
pub const fn baillie_psw(n: &[u64]) -> bool {
    let nn = norm_len(n);
    if nn == 0 {
        return false;
    }
    let n_norm = prefix(n, nn);
    if let Some(v) = to_u64(n_norm) {
        if v < 2 {
            return false;
        }
        if v == 2 {
            return true;
        }
        if v & 1 == 0 {
            return false;
        }
    } else if is_even(n_norm) {
        return false;
    }
    baillie_psw_odd_gt2(n_norm)
}

const fn baillie_psw_odd_gt2(modulus: &[u64]) -> bool {
    let len = modulus.len();
    let n0 = mont_n0(modulus[0]);
    let mut mont_one = [0u64; MAX_ORDER_LIMBS];
    let mut mont_r2_val = [0u64; MAX_ORDER_LIMBS];
    mont_r(prefix_mut(&mut mont_one, len), modulus);
    mont_r2(prefix_mut(&mut mont_r2_val, len), modulus);

    let mut diff = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut diff, len), modulus);
    let _ = sub_u64_assign(prefix_mut(&mut diff, len), 1);
    let Some(shifts) = trailing_zeros(prefix(&diff, len)) else {
        return false;
    };
    let mut odd_exp = [0u64; MAX_ORDER_LIMBS];
    shr(prefix_mut(&mut odd_exp, len), prefix(&diff, len), shifts);
    let odd_len = norm_len(prefix(&odd_exp, len));

    if !mr_single_base_mont(
        modulus,
        n0,
        prefix(&mont_one, len),
        prefix(&mont_r2_val, len),
        prefix(&odd_exp, odd_len),
        shifts,
        2,
    ) {
        return false;
    }

    // Reject perfect squares BEFORE Selfridge parameter search (squares never yield Jacobi(D/n) == -1).
    if is_perfect_square(modulus) {
        return false;
    }

    strong_lucas_selfridge(
        modulus,
        n0,
        prefix(&mont_one, len),
        prefix(&mont_r2_val, len),
    )
}

const fn trial_divide(modulus: &[u64], primes: &[u64]) -> bool {
    let mut idx = 0;
    while idx < primes.len() {
        if rem_u64(modulus, primes[idx]) == 0 {
            return false;
        }
        idx += 1;
    }
    true
}

const fn miller_rabin_bases(modulus: &[u64], bases: &[u64]) -> bool {
    let len = modulus.len();
    let n0 = mont_n0(modulus[0]);
    let mut mont_one = [0u64; MAX_ORDER_LIMBS];
    let mut mont_r2_val = [0u64; MAX_ORDER_LIMBS];
    mont_r(prefix_mut(&mut mont_one, len), modulus);
    mont_r2(prefix_mut(&mut mont_r2_val, len), modulus);

    let mut diff = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut diff, len), modulus);
    let _ = sub_u64_assign(prefix_mut(&mut diff, len), 1);
    let Some(shifts) = trailing_zeros(prefix(&diff, len)) else {
        return false;
    };
    let mut odd_exp = [0u64; MAX_ORDER_LIMBS];
    shr(prefix_mut(&mut odd_exp, len), prefix(&diff, len), shifts);
    let odd_len = norm_len(prefix(&odd_exp, len));

    let mut idx = 0;
    while idx < bases.len() {
        if !mr_single_base_mont(
            modulus,
            n0,
            prefix(&mont_one, len),
            prefix(&mont_r2_val, len),
            prefix(&odd_exp, odd_len),
            shifts,
            bases[idx],
        ) {
            return false;
        }
        idx += 1;
    }
    true
}

const fn mr_single_base_mont(
    n: &[u64],
    n0: u64,
    r: &[u64],
    r2: &[u64],
    d_odd: &[u64],
    s: u32,
    base: u64,
) -> bool {
    let l = n.len();
    let mut base_limbs = [0u64; MAX_ORDER_LIMBS];
    if l == 1 && base >= n[0] {
        let rem = base % n[0];
        if rem == 0 {
            return true;
        }
        base_limbs[0] = rem;
    } else {
        base_limbs[0] = base;
    }

    let mut base_m = [0u64; MAX_ORDER_LIMBS];
    mont_mul(
        prefix_mut(&mut base_m, l),
        prefix(&base_limbs, l),
        r2,
        n,
        n0,
    );

    let mut neg_one_m = [0u64; MAX_ORDER_LIMBS];
    let _ = sub(prefix_mut(&mut neg_one_m, l), n, r);

    let mut trial = [0u64; MAX_ORDER_LIMBS];
    mont_pow(
        prefix_mut(&mut trial, l),
        prefix(&base_m, l),
        d_odd,
        n,
        r,
        n0,
    );

    if eq(prefix(&trial, l), r) || eq(prefix(&trial, l), prefix(&neg_one_m, l)) {
        return true;
    }
    let mut round = 1u32;
    let mut tmp = [0u64; MAX_ORDER_LIMBS];
    while round < s {
        mont_sqr(prefix_mut(&mut tmp, l), prefix(&trial, l), n, n0);
        copy(prefix_mut(&mut trial, l), prefix(&tmp, l));
        if eq(prefix(&trial, l), prefix(&neg_one_m, l)) {
            return true;
        }
        round += 1;
    }
    false
}

/// Jacobi symbol `(d / n)` for signed `d` and odd `n >= 3`.
///
/// Returns `-1`, `0`, or `1`.
#[must_use]
pub const fn jacobi_i64(numer: i64, denom: &[u64]) -> i8 {
    assert!(
        limb::is_odd(denom) && !is_one(denom),
        "Jacobi requires odd n >= 3"
    );
    if numer == 0 {
        return 0;
    }
    let mut sign_acc: i8 = 1;
    if numer < 0 && (denom[0] & 3) == 3 {
        sign_acc = -sign_acc;
    }
    let mut abs_num = numer.unsigned_abs();
    let tz = abs_num.trailing_zeros();
    if (tz & 1) == 1 {
        let mod8 = denom[0] & 7;
        if mod8 == 3 || mod8 == 5 {
            sign_acc = -sign_acc;
        }
    }
    abs_num >>= tz;
    if abs_num == 1 {
        return sign_acc;
    }

    if (abs_num & 3) == 3 && (denom[0] & 3) == 3 {
        sign_acc = -sign_acc;
    }
    let mut modulus_u64 = abs_num;
    let mut rem_val = rem_u64(denom, modulus_u64);
    while rem_val != 0 {
        let tz = rem_val.trailing_zeros();
        if (tz & 1) == 1 {
            let b8 = modulus_u64 & 7;
            if b8 == 3 || b8 == 5 {
                sign_acc = -sign_acc;
            }
        }
        rem_val >>= tz;
        let tmp = rem_val;
        rem_val = modulus_u64;
        modulus_u64 = tmp;
        if (rem_val & 3) == 3 && (modulus_u64 & 3) == 3 {
            sign_acc = -sign_acc;
        }
        rem_val %= modulus_u64;
    }
    if modulus_u64 == 1 { sign_acc } else { 0 }
}

/// Euclidean GCD over `u64`.
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Converts a small signed `i64` into Montgomery form modulo `n` (`n > 2` odd).
const fn signed_to_mont(out: &mut [u64], val: i64, n: &[u64], r2: &[u64], n0: u64) -> bool {
    let l = n.len();
    let mut abs_limbs = [0u64; MAX_ORDER_LIMBS];
    let abs = val.unsigned_abs();
    if abs > 1 {
        let g = if l == 1 {
            gcd_u64(n[0], abs)
        } else {
            gcd_u64(abs, rem_u64(n, abs))
        };
        if g > 1 && (l > 1 || g < n[0]) {
            return false;
        }
    }
    if l == 1 && abs >= n[0] {
        abs_limbs[0] = abs % n[0];
    } else {
        abs_limbs[0] = abs;
    }
    let mut residue = [0u64; MAX_ORDER_LIMBS];
    if val < 0 && !is_zero(prefix(&abs_limbs, l)) {
        let _ = sub(prefix_mut(&mut residue, l), n, prefix(&abs_limbs, l));
    } else {
        copy(prefix_mut(&mut residue, l), prefix(&abs_limbs, l));
    }
    mont_mul(out, prefix(&residue, l), r2, n, n0);
    true
}

/// Computes `(x / 2) mod n` in place, where `n` is odd and `x < n`.
const fn div2_mod_assign(x: &mut [u64], n: &[u64]) {
    let l = n.len();
    if (x[0] & 1) == 0 {
        shr1_assign(prefix_mut(x, l));
    } else {
        let carry = add_assign(prefix_mut(x, l), n);
        shr1_assign(prefix_mut(x, l));
        if carry {
            x[l - 1] |= 1u64 << 63;
        }
    }
}

/// Finds Selfridge Method A parameter `D` in `5, -7, 9, -11, ...` with `Jacobi(D / n) == -1`.
const fn find_selfridge_d(modulus: &[u64]) -> Option<i64> {
    let len = modulus.len();
    let mut abs_d = 5u64;
    let mut sign = 1i64;
    loop {
        let cand = sign * abs_d.cast_signed();
        let jac = jacobi_i64(cand, modulus);
        if jac == -1 {
            return Some(cand);
        }
        if jac == 0 {
            if len > 1 || abs_d < modulus[0] {
                return None;
            }
            let gcd_val = gcd_u64(abs_d, modulus[0]);
            if gcd_val > 1 && gcd_val < modulus[0] {
                return None;
            }
        }
        abs_d += 2;
        sign = -sign;
        if abs_d >= (i64::MAX as u64) - 2 {
            return None;
        }
    }
}

#[allow(clippy::too_many_arguments)]
const fn lucas_binary_ladder(
    modulus: &[u64],
    n0: u64,
    mont_one: &[u64],
    d_mont: &[u64],
    q_mont: &[u64],
    odd_part: &[u64],
    u_seq: &mut [u64],
    v_seq: &mut [u64],
    q_pow: &mut [u64],
) {
    let len = modulus.len();
    let k_len = norm_len(odd_part);
    let k_bits = bit_len(prefix(odd_part, k_len));
    copy(prefix_mut(u_seq, len), mont_one);
    copy(prefix_mut(v_seq, len), mont_one);
    copy(prefix_mut(q_pow, len), prefix(q_mont, len));

    let mut tmp1 = [0u64; MAX_ORDER_LIMBS];
    let mut tmp2 = [0u64; MAX_ORDER_LIMBS];
    let mut tmp3 = [0u64; MAX_ORDER_LIMBS];
    let mut bit_idx = k_bits - 1;
    while bit_idx > 0 {
        bit_idx -= 1;
        mont_mul(
            prefix_mut(&mut tmp1, len),
            prefix(u_seq, len),
            prefix(v_seq, len),
            modulus,
            n0,
        );
        mont_sqr(prefix_mut(&mut tmp2, len), prefix(v_seq, len), modulus, n0);
        add_mod(
            prefix_mut(&mut tmp3, len),
            prefix(q_pow, len),
            prefix(q_pow, len),
            modulus,
        );
        sub_mod(
            prefix_mut(v_seq, len),
            prefix(&tmp2, len),
            prefix(&tmp3, len),
            modulus,
        );
        copy(prefix_mut(u_seq, len), prefix(&tmp1, len));
        mont_sqr(prefix_mut(&mut tmp1, len), prefix(q_pow, len), modulus, n0);
        copy(prefix_mut(q_pow, len), prefix(&tmp1, len));

        if bit(prefix(odd_part, k_len), bit_idx) {
            add_mod(
                prefix_mut(&mut tmp1, len),
                prefix(u_seq, len),
                prefix(v_seq, len),
                modulus,
            );
            div2_mod_assign(prefix_mut(&mut tmp1, len), modulus);

            mont_mul(
                prefix_mut(&mut tmp2, len),
                prefix(d_mont, len),
                prefix(u_seq, len),
                modulus,
                n0,
            );
            add_mod(
                prefix_mut(&mut tmp3, len),
                prefix(&tmp2, len),
                prefix(v_seq, len),
                modulus,
            );
            div2_mod_assign(prefix_mut(&mut tmp3, len), modulus);

            copy(prefix_mut(u_seq, len), prefix(&tmp1, len));
            copy(prefix_mut(v_seq, len), prefix(&tmp3, len));

            mont_mul(
                prefix_mut(&mut tmp1, len),
                prefix(q_pow, len),
                prefix(q_mont, len),
                modulus,
                n0,
            );
            copy(prefix_mut(q_pow, len), prefix(&tmp1, len));
        }
    }
}

/// Strong Lucas probable-prime test using Selfridge's Method A parameters (`P = 1`, `Q = (1 - D)/4`).
const fn strong_lucas_selfridge(
    modulus: &[u64],
    n0: u64,
    mont_one: &[u64],
    mont_r2_val: &[u64],
) -> bool {
    let len = modulus.len();
    let Some(d_val) = find_selfridge_d(modulus) else {
        return false;
    };
    let q_val = (1i64 - d_val) / 4;
    let mut d_mont = [0u64; MAX_ORDER_LIMBS];
    let mut q_mont = [0u64; MAX_ORDER_LIMBS];
    if !signed_to_mont(
        prefix_mut(&mut d_mont, len),
        d_val,
        modulus,
        mont_r2_val,
        n0,
    ) || !signed_to_mont(
        prefix_mut(&mut q_mont, len),
        q_val,
        modulus,
        mont_r2_val,
        n0,
    ) {
        return false;
    }

    let mut n_plus_1 = [0u64; MAX_ORDER_LIMBS + 1];
    copy(prefix_mut(&mut n_plus_1, len), modulus);
    let _ = add_assign(prefix_mut(&mut n_plus_1, len + 1), &[1]);
    let Some(shifts) = trailing_zeros(prefix(&n_plus_1, len + 1)) else {
        return false;
    };
    let mut odd_part = [0u64; MAX_ORDER_LIMBS + 1];
    shr(
        prefix_mut(&mut odd_part, len + 1),
        prefix(&n_plus_1, len + 1),
        shifts,
    );

    let mut u_seq = [0u64; MAX_ORDER_LIMBS];
    let mut v_seq = [0u64; MAX_ORDER_LIMBS];
    let mut q_pow = [0u64; MAX_ORDER_LIMBS];
    lucas_binary_ladder(
        modulus,
        n0,
        mont_one,
        &d_mont,
        &q_mont,
        prefix(&odd_part, len + 1),
        prefix_mut(&mut u_seq, len),
        prefix_mut(&mut v_seq, len),
        prefix_mut(&mut q_pow, len),
    );

    if is_zero(prefix(&u_seq, len)) || is_zero(prefix(&v_seq, len)) {
        return true;
    }
    lucas_doubling_tail(
        modulus,
        n0,
        shifts,
        prefix_mut(&mut v_seq, len),
        prefix_mut(&mut q_pow, len),
    )
}

const fn lucas_doubling_tail(
    modulus: &[u64],
    n0: u64,
    shifts: u32,
    v_seq: &mut [u64],
    q_pow: &mut [u64],
) -> bool {
    let len = modulus.len();
    let mut tmp1 = [0u64; MAX_ORDER_LIMBS];
    let mut tmp2 = [0u64; MAX_ORDER_LIMBS];
    let mut tmp3 = [0u64; MAX_ORDER_LIMBS];
    let mut step = 1u32;
    while step < shifts {
        mont_sqr(prefix_mut(&mut tmp2, len), v_seq, modulus, n0);
        add_mod(prefix_mut(&mut tmp3, len), q_pow, q_pow, modulus);
        sub_mod(v_seq, prefix(&tmp2, len), prefix(&tmp3, len), modulus);
        if is_zero(v_seq) {
            return true;
        }
        mont_sqr(prefix_mut(&mut tmp1, len), q_pow, modulus, n0);
        copy(q_pow, prefix(&tmp1, len));
        step += 1;
    }
    false
}

/// Verifies a Lucas primality upgrade (`Probable -> Proven`) using proven prime factors of `p - 1`.
///
/// Checks:
const fn check_lucas_factors_product(
    p_minus_1: &[u64],
    factors: &[(&ProvenPrime<'_>, u32)],
) -> Result<(), PrimeError> {
    let np = p_minus_1.len();
    let mut product = [0u64; MAX_ORDER_LIMBS];
    product[0] = 1;
    let mut wide = [0u64; MAX_WIDE_LIMBS];

    let mut i = 0;
    while i < factors.len() {
        let (factor, exp) = factors[i];
        match factor.primality() {
            Primality::Deterministic | Primality::Proven => {}
            Primality::Probable => return Err(PrimeError::FactorOnlyProbable),
            Primality::Composite => return Err(PrimeError::NotPrime),
        }
        if exp == 0 {
            return Err(PrimeError::InvalidFactorization);
        }
        let fq = factor.as_limbs();
        let nq = norm_len(fq);
        if nq == 0 || nq > np {
            return Err(PrimeError::FactorProductMismatch);
        }
        let mut j = 0;
        while j < i {
            if eq(fq, factors[j].0.as_limbs()) {
                return Err(PrimeError::DuplicateFactor);
            }
            j += 1;
        }
        let mut e = 0;
        while e < exp {
            let np_cur = norm_len(prefix(&product, np));
            if np_cur + nq > MAX_WIDE_LIMBS {
                return Err(PrimeError::FactorProductMismatch);
            }
            mul(
                prefix_mut(&mut wide, np_cur + nq),
                prefix(&product, np_cur),
                prefix(fq, nq),
            );
            let nw = norm_len(&wide);
            if nw > np || matches!(cmp(prefix(&wide, nw), p_minus_1), Ordering::Greater) {
                return Err(PrimeError::FactorProductMismatch);
            }
            copy(prefix_mut(&mut product, np), prefix(&wide, nw));
            e += 1;
        }
        i += 1;
    }

    if !eq(prefix(&product, np), p_minus_1) {
        return Err(PrimeError::FactorProductMismatch);
    }
    Ok(())
}

/// Verifies a Lucas primality upgrade (`Probable -> Proven`) using proven prime factors of `p - 1`.
///
/// Checks:
/// 1. `p` passes [`classify_primality`] (is not `Composite`) and fits [`MAX_PRIME_BITS`].
/// 2. `factors` is non-empty, exponents are positive, all factor primes are distinct and
///    [`Primality::Deterministic`] or [`Primality::Proven`] (never `Probable`).
/// 3. Product `prod q_i^e_i == p - 1`.
/// 4. `1 <= witness < p`, `witness^(p-1) ≡ 1 (mod p)`, and `witness^((p-1)/q_i) ≢ 1 (mod p)`
///    for every distinct factor `q_i`.
///
/// # Errors
/// Returns [`PrimeError`] on any validation failure.
pub const fn verify_lucas_upgrade(
    p: &[u64],
    witness: &[u64],
    factors: &[(&ProvenPrime<'_>, u32)],
) -> Result<Primality, PrimeError> {
    if bit_len(p) > MAX_PRIME_BITS {
        return Err(PrimeError::ExceedsMaxPrimeBits);
    }
    let np = norm_len(p);
    if np == 0 {
        return Err(PrimeError::NotPrime);
    }
    let p_norm = prefix(p, np);
    match classify_primality(p_norm) {
        Primality::Composite => return Err(PrimeError::NotPrime),
        Primality::Deterministic => return Ok(Primality::Deterministic),
        Primality::Proven => return Ok(Primality::Proven),
        Primality::Probable => {}
    }
    if factors.is_empty() {
        return Err(PrimeError::InvalidFactorization);
    }
    if is_zero(witness) || !matches!(cmp(witness, p_norm), Ordering::Less) {
        return Err(PrimeError::InvalidWitness);
    }

    let mut p_minus_1 = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut p_minus_1, np), p_norm);
    let _ = sub_u64_assign(prefix_mut(&mut p_minus_1, np), 1);

    if let Err(err) = check_lucas_factors_product(prefix(&p_minus_1, np), factors) {
        return Err(err);
    }

    let n0 = mont_n0(p_norm[0]);
    let mut r = [0u64; MAX_ORDER_LIMBS];
    let mut r2 = [0u64; MAX_ORDER_LIMBS];
    mont_r(prefix_mut(&mut r, np), p_norm);
    mont_r2(prefix_mut(&mut r2, np), p_norm);

    let mut witness_pad = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut witness_pad, np), witness);
    let mut witness_m = [0u64; MAX_ORDER_LIMBS];
    mont_mul(
        prefix_mut(&mut witness_m, np),
        prefix(&witness_pad, np),
        prefix(&r2, np),
        p_norm,
        n0,
    );

    let mut out_m = [0u64; MAX_ORDER_LIMBS];
    mont_pow(
        prefix_mut(&mut out_m, np),
        prefix(&witness_m, np),
        prefix(&p_minus_1, np),
        p_norm,
        prefix(&r, np),
        n0,
    );
    if !eq(prefix(&out_m, np), prefix(&r, np)) {
        return Err(PrimeError::InvalidWitness);
    }

    let mut sub_exp = [0u64; MAX_ORDER_LIMBS];
    let mut rem_buf = [0u64; MAX_ORDER_LIMBS];
    let mut i = 0;
    while i < factors.len() {
        let fq = factors[i].0.as_limbs();
        div_rem(
            prefix_mut(&mut sub_exp, np),
            prefix_mut(&mut rem_buf, np),
            prefix(&p_minus_1, np),
            fq,
        );
        if !is_zero(prefix(&rem_buf, np)) {
            return Err(PrimeError::FactorProductMismatch);
        }
        mont_pow(
            prefix_mut(&mut out_m, np),
            prefix(&witness_m, np),
            prefix(&sub_exp, np),
            p_norm,
            prefix(&r, np),
            n0,
        );
        if eq(prefix(&out_m, np), prefix(&r, np)) {
            return Err(PrimeError::InvalidWitness);
        }
        i += 1;
    }

    Ok(Primality::Proven)
}

/// Convenience helper for Lucas primality upgrade from unvalidated factor slices (plus explicit primality tags).
///
/// Rejects any factor tagged [`Primality::Probable`] with [`PrimeError::FactorOnlyProbable`],
/// and validates every [`Primality::Deterministic`] factor via [`ProvenPrime::deterministic`].
/// If all factors are deterministic, delegates to [`verify_lucas_upgrade`].
///
/// # Errors
/// Returns [`PrimeError`] if any factor is `Probable`, composite, not deterministic, or Lucas checks fail.
pub const fn verify_lucas_with_deterministic_factors(
    p: &[u64],
    witness: &[u64],
    factors: &[(&[u64], u32, Primality)],
) -> Result<Primality, PrimeError> {
    // Max distinct prime factors of a <= 1024-bit integer is <= 130 (product of first 130 primes > 2^1024).
    const MAX_D_FACTORS: usize = 160;
    if factors.is_empty() {
        return Err(PrimeError::InvalidFactorization);
    }
    if factors.len() > MAX_D_FACTORS {
        return Err(PrimeError::InvalidFactorization);
    }
    // Validate every factor slice before building ProvenPrime references.
    let mut i = 0;
    while i < factors.len() {
        let (fq, _, tag) = factors[i];
        match tag {
            Primality::Probable => return Err(PrimeError::FactorOnlyProbable),
            Primality::Composite => return Err(PrimeError::NotPrime),
            Primality::Deterministic | Primality::Proven => {
                if let Err(err) = ProvenPrime::deterministic(fq) {
                    if matches!(err, PrimeError::ProbablePrimeNotPermitted) {
                        return Err(PrimeError::FactorOnlyProbable);
                    }
                    return Err(err);
                }
            }
        }
        i += 1;
    }
    let dummy = ProvenPrime {
        limbs: &[2],
        primality: Primality::Deterministic,
    };
    let mut proven_storage = [dummy; MAX_D_FACTORS];
    let mut i = 0;
    while i < factors.len() {
        let (fq, _, _) = factors[i];
        proven_storage[i] = match ProvenPrime::deterministic(fq) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        i += 1;
    }
    let mut refs: [(&ProvenPrime<'_>, u32); MAX_D_FACTORS] = [(&dummy, 0); MAX_D_FACTORS];
    let mut i = 0;
    while i < factors.len() {
        refs[i] = (&proven_storage[i], factors[i].1);
        i += 1;
    }
    let (used_refs, _) = refs.split_at(factors.len());
    verify_lucas_upgrade(p, witness, used_refs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limbs_from_u128(v: u128) -> [u64; 2] {
        [v as u64, (v >> 64) as u64]
    }

    #[test]
    fn prime_family_rejects_two_with_gf1_error() {
        assert_eq!(classify_primality(&[2]), Primality::Deterministic);
        let err = validate_prime_field_modulus(&[2], false, None).unwrap_err();
        assert_eq!(err, PrimeError::CharacteristicTwoRequiresGf1);
        assert!(err.to_string_contains_gf1());
    }

    trait ErrorCheckExt {
        fn to_string_contains_gf1(&self) -> bool;
    }

    impl ErrorCheckExt for PrimeError {
        fn to_string_contains_gf1(&self) -> bool {
            let mut buf = [0u8; 128];
            let mut cursor = 0usize;
            let mut w = SliceWriter {
                buf: &mut buf,
                pos: &mut cursor,
            };
            let _ = core::fmt::Write::write_fmt(&mut w, format_args!("{self}"));
            let s = core::str::from_utf8(&buf[..cursor]).unwrap();
            s.contains("binary::Gf1")
        }
    }

    struct SliceWriter<'a> {
        buf: &'a mut [u8],
        pos: &'a mut usize,
    }

    impl core::fmt::Write for SliceWriter<'_> {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let bytes = s.as_bytes();
            let avail = self.buf.len() - *self.pos;
            let n = bytes.len().min(avail);
            self.buf[*self.pos..*self.pos + n].copy_from_slice(&bytes[..n]);
            *self.pos += n;
            Ok(())
        }
    }

    #[test]
    fn carmichael_numbers_and_strong_pseudoprimes_are_composite() {
        // Classic Carmichael numbers.
        for &c in &[561u64, 1105, 1729, 2465, 2821, 6601, 8911, 41041] {
            assert_eq!(classify_primality(&[c]), Primality::Composite, "{c}");
            assert!(!baillie_psw(&[c]), "baillie_psw {c}");
        }
        // Smallest 12-base strong pseudoprime (< DETERMINISTIC_13_BOUND, caught by base 41).
        let psp12 = limbs_from_u128(318_665_857_834_031_151_167_461u128);
        assert_eq!(classify_primality(&psp12), Primality::Composite);
        assert!(!baillie_psw(&psp12));

        // Smallest 13-base strong pseudoprime (== DETERMINISTIC_13_BOUND, falls into Baillie-PSW tier).
        let psp13 = limbs_from_u128(3_317_044_064_679_887_385_961_981u128);
        assert_eq!(classify_primality(&psp13), Primality::Composite);
        assert!(!baillie_psw(&psp13));
    }

    #[test]
    fn perfect_squares_of_large_primes_are_rejected() {
        // Wieferich primes squared pass base-2 Fermat/MR! Baillie-PSW must reject them before Selfridge search.
        for &w in &[1093u128, 3511u128] {
            let sq = limbs_from_u128(w * w);
            assert!(!baillie_psw(&sq), "Wieferich square {w}^2");
            assert_eq!(classify_primality(&sq), Primality::Composite);
        }
        // Square of a large 64-bit prime > DETERMINISTIC_13_BOUND:
        // p = 2^64 - 59 (prime), p^2 > 2^126 > 3.317e24.
        let p64 = [0xFFFF_FFFF_FFFF_FFC5u64];
        assert_eq!(classify_primality(&p64), Primality::Deterministic);
        let mut sq64 = [0u64; 2];
        limb::sqr(&mut sq64, &p64);
        assert_eq!(classify_primality(&sq64), Primality::Composite);
        assert!(!baillie_psw(&sq64));

        // Square of 2^127 - 1 (Mersenne prime M127): (2^127 - 1)^2 ~ 2^254.
        let m127 = [u64::MAX, 0x7FFF_FFFF_FFFF_FFFFu64];
        assert_eq!(classify_primality(&m127), Primality::Probable);
        let mut sq127 = [0u64; 4];
        limb::sqr(&mut sq127, &m127);
        assert_eq!(classify_primality(&sq127), Primality::Composite);
        assert!(!baillie_psw(&sq127));
    }

    #[test]
    fn deterministic_tiers_and_lucas_upgrade() {
        // u64 deterministic boundary primes.
        assert_eq!(classify_primality(&[0x7FFF_FFFF]), Primality::Deterministic);
        assert_eq!(
            classify_primality(&[0xFFFF_FFFF_0000_0001]),
            Primality::Deterministic
        );
        // 2^64 + 13 (fits in < DETERMINISTIC_13_BOUND -> Deterministic via 13 primes).
        let p_mid = limbs_from_u128((1u128 << 64) + 13);
        assert_eq!(classify_primality(&p_mid), Primality::Deterministic);
        // Largest prime < 2^81 (still < DETERMINISTIC_13_BOUND: 2^81 - 95 is prime? Wait: test 2^80 + 13? Wait let's test known prime 2^89 - 1: M89).
        // M89 = 2^89 - 1 = 618_970_019_642_690_137_449_562_111 > 3.317e24 -> Probable.
        let m89 = limbs_from_u128((1u128 << 89) - 1);
        assert_eq!(classify_primality(&m89), Primality::Probable);

        // Without probable_prime or Lucas proof, M89 is rejected.
        assert_eq!(
            validate_prime_field_modulus(&m89, false, None),
            Err(PrimeError::ProbablePrimeNotPermitted)
        );
        assert_eq!(
            validate_prime_field_modulus(&m89, true, None),
            Ok(Primality::Probable)
        );

        // Lucas upgrade for M127 = 2^127 - 1.
        // M127 - 1 = 2 * 3^3 * 7^2 * 19 * 43 * 73 * 127 * 337 * 5419 * 92737 * 649657 * 77158673929.
        // Every factor is < 2^37 (Deterministic). Smallest primitive root mod M127 is 43.
        let m127 = [u64::MAX, 0x7FFF_FFFF_FFFF_FFFFu64];
        let factors_m127: [(&[u64], u32, Primality); 12] = [
            (&[2], 1, Primality::Deterministic),
            (&[3], 3, Primality::Deterministic),
            (&[7], 2, Primality::Deterministic),
            (&[19], 1, Primality::Deterministic),
            (&[43], 1, Primality::Deterministic),
            (&[73], 1, Primality::Deterministic),
            (&[127], 1, Primality::Deterministic),
            (&[337], 1, Primality::Deterministic),
            (&[5419], 1, Primality::Deterministic),
            (&[92737], 1, Primality::Deterministic),
            (&[649_657], 1, Primality::Deterministic),
            (&[77_158_673_929], 1, Primality::Deterministic),
        ];
        let mut upgraded = false;
        for g in 2u64..50 {
            if let Ok(Primality::Proven) =
                verify_lucas_with_deterministic_factors(&m127, &[g], &factors_m127)
            {
                upgraded = true;
                break;
            }
        }
        assert!(upgraded, "M127 should upgrade to Proven");

        // Reject witness 1 (or 4 = 2^2, which is a QR).
        assert_eq!(
            verify_lucas_with_deterministic_factors(&m127, &[4], &factors_m127),
            Err(PrimeError::InvalidWitness)
        );

        // Reject Probable factor in Lucas upgrade!
        // Use a valid safe prime or synthetic check: e.g., p = 2 * M89 + 1? Wait: check 2 * M89 + 1 or test ProvenPrime::deterministic(m89).
        assert_eq!(
            ProvenPrime::deterministic(&m89).unwrap_err(),
            PrimeError::ProbablePrimeNotPermitted
        );
        // Construct p = 2 * M89 + 1? Wait: 2 * (2^89 - 1) + 1 = 2^90 - 1 (div by 3).
        // Take p = 6 * M89 + 1? Even simpler: verify_lucas_with_deterministic_factors MUST reject M89 even if tagged Proven!
        let res =
            verify_lucas_with_deterministic_factors(&m127, &[3], &[(&m89, 1, Primality::Probable)]);
        assert_eq!(res, Err(PrimeError::FactorOnlyProbable));
        let res_spoof =
            verify_lucas_with_deterministic_factors(&m127, &[3], &[(&m89, 1, Primality::Proven)]);
        assert_eq!(res_spoof, Err(PrimeError::FactorOnlyProbable));
    }

    #[test]
    fn nested_proven_prime_chain() {
        // Prove M127 -> ProvenPrime, then prove p = 2 * 3 * 19 * M127 + 1 (134-bit prime) using M127's ProvenPrime!
        let m127 = [u64::MAX, 0x7FFF_FFFF_FFFF_FFFFu64];
        let f2 = ProvenPrime::deterministic(&[2]).unwrap();
        let f3 = ProvenPrime::deterministic(&[3]).unwrap();
        let f7 = ProvenPrime::deterministic(&[7]).unwrap();
        let f19 = ProvenPrime::deterministic(&[19]).unwrap();
        let f43 = ProvenPrime::deterministic(&[43]).unwrap();
        let f73 = ProvenPrime::deterministic(&[73]).unwrap();
        let f127 = ProvenPrime::deterministic(&[127]).unwrap();
        let f337 = ProvenPrime::deterministic(&[337]).unwrap();
        let f5419 = ProvenPrime::deterministic(&[5419]).unwrap();
        let f92737 = ProvenPrime::deterministic(&[92737]).unwrap();
        let f649657 = ProvenPrime::deterministic(&[649_657]).unwrap();
        let f_big = ProvenPrime::deterministic(&[77_158_673_929]).unwrap();
        let factors_m127 = [
            (&f2, 1),
            (&f3, 3),
            (&f7, 2),
            (&f19, 1),
            (&f43, 1),
            (&f73, 1),
            (&f127, 1),
            (&f337, 1),
            (&f5419, 1),
            (&f92737, 1),
            (&f649657, 1),
            (&f_big, 1),
        ];
        let mut m127_proven = None;
        for g in 2u64..50 {
            if let Ok(pp) = ProvenPrime::lucas(&m127, &[g], &factors_m127) {
                m127_proven = Some(pp);
                break;
            }
        }
        let m127_proven = m127_proven.expect("M127 proven");
        assert_eq!(m127_proven.primality(), Primality::Proven);

        // p = 2 * 3 * 19 * M127 + 1 = 114 * M127 + 1 is prime!
        let mut p_buf = [0u64; 4];
        limb::mul(&mut p_buf, &m127, &[114]);
        limb::add_u64_assign(&mut p_buf, 1);
        let np = norm_len(&p_buf);
        assert_eq!(classify_primality(&p_buf[..np]), Primality::Probable);
        let factors_p = [(&f2, 1), (&f3, 1), (&f19, 1), (&m127_proven, 1)];
        let mut p_proven = None;
        for g in 2u64..50 {
            if let Ok(pp) = ProvenPrime::lucas(&p_buf[..np], &[g], &factors_p) {
                p_proven = Some(pp);
                break;
            }
        }
        assert_eq!(p_proven.unwrap().primality(), Primality::Proven);
    }

    #[test]
    fn wide_1024_bit_prime_and_512_bit_square_rejection() {
        // Const primality checks on deterministic tiers.
        const P_M31: Primality = classify_primality(&[0x7FFF_FFFF]);
        const P_MID: Primality = classify_primality(&[13, 1]);
        assert_eq!(P_M31, Primality::Deterministic);
        assert_eq!(P_MID, Primality::Deterministic);

        // True 1024-bit prime: 2^1024 - 105.
        let mut p1024 = [u64::MAX; 16];
        p1024[0] = u64::MAX - 104;
        assert_eq!(classify_primality(&p1024), Primality::Probable);
        assert_eq!(
            validate_prime_field_modulus(&p1024, false, None),
            Err(PrimeError::ProbablePrimeNotPermitted)
        );
        assert_eq!(
            validate_prime_field_modulus(&p1024, true, None),
            Ok(Primality::Probable)
        );
        // p1024 - 2 is even -> Composite, and 2^1024 + 1 (65-limb / 1025 bits) exceeds ceiling.
        let mut p1025 = [0u64; 17];
        p1025[0] = 643;
        p1025[16] = 1;
        assert_eq!(
            validate_prime_field_modulus(&p1025, true, None),
            Err(PrimeError::ExceedsMaxPrimeBits)
        );

        // Square of a 512-bit prime: (2^512 - 569)^2 is ~1024 bits and must be rejected.
        let mut p512 = [u64::MAX; 8];
        p512[0] = u64::MAX - 568;
        assert_eq!(classify_primality(&p512), Primality::Probable);
        let mut sq1024 = [0u64; 16];
        limb::sqr(&mut sq1024, &p512);
        assert_eq!(classify_primality(&sq1024), Primality::Composite);
        assert!(!baillie_psw(&sq1024));
    }

    #[test]
    fn jacobi_matches_legendre_on_small_odd_primes() {
        for p in (3u64..150).filter(|&x| is_prime_u64(x)) {
            for d in -40i64..=40 {
                let got = jacobi_i64(d, &[p]);
                let d_mod = d.rem_euclid(p.cast_signed()) as u64;
                let expected = if d_mod == 0 {
                    0
                } else {
                    let pow = powmod_u64(d_mod, (p - 1) / 2, p);
                    if pow == 1 {
                        1
                    } else if pow == p - 1 {
                        -1
                    } else {
                        unreachable!()
                    }
                };
                assert_eq!(got, expected, "jacobi({d} / {p})");
            }
        }
    }
}
