//! Irreducibility and binary basis validators (polynomials, normal, Cantor, and towers).
//!
//! Covers:
//! - Flat binary polynomial irreducibility for degrees `2..=64` via Rabin's test.
//! - Normal basis (`normal(E)`) validation and matrix derivation for degrees `2, 4, 8`.
//! - Cantor basis (`cantor(SEED)`) validation and matrix derivation for degrees `2, 4, 8`
//!   with explicit non-power-of-two rejection.
//! - Extension relation irreducibility over arbitrary base towers (total degree `<= 64`,
//!   depth `<= 8`, prime characteristic up to 1024 bits) via quadratic invariants,
//!   subfield descent, and Rabin Frobenius-composition irreducibility.

use core::fmt;

use crate::descriptor::{BasisKind, Descriptor, DescriptorError, Node};
use crate::eval::{
    self, MAX_ELEM_WORDS, add, apply_basis, inv, is_one, is_zero, mul, one, pow, square, sub,
    word_inv, word_mul, word_one, word_sqr,
};
use crate::limb::{
    MAX_PRIME_LIMBS, bit, bit_len, copy, gf2_poly_gcd, gf2_poly_sqr_mod, norm_len, prefix,
    prefix_mut, sub_u64_assign,
};

/// Polynomial scratch capacity (`(D + 1) * base_words <= 168` and `(2D - 1) * base_words <= 251`).
const POLY_BUF: usize = 256;

/// Forward (`to_base`) and inverse (`from_base`) column matrices for a degree `2, 4, 8` binary basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BasisMatrices {
    /// Basis coordinates -> polynomial coordinates (`to_base[i]` is the polynomial image of bit `i`).
    pub to_base: [u8; 8],
    /// Polynomial coordinates -> basis coordinates (`from_base[j]` is the basis image of `x^j`).
    pub from_base: [u8; 8],
}

/// Errors produced by irreducibility and basis validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IrreducibilityError {
    /// Flat polynomial degree outside `2..=64`.
    UnsupportedBinaryDegree {
        /// Provided degree.
        degree: u32,
    },
    /// Polynomial degree `ilog2(poly)` differs from declared degree (or `poly == 0`).
    DegreeMismatch {
        /// Expected degree.
        expected: u32,
        /// Actual polynomial degree (0 when `poly == 0`).
        actual: u32,
    },
    /// Binary polynomial is reducible over GF(2).
    ReduciblePolynomial,
    /// Cantor basis requested on a non-power-of-two degree.
    CantorNonPowerOfTwoDegree {
        /// Provided degree.
        degree: u32,
    },
    /// Basis degree is outside `{2, 4, 8}`.
    UnsupportedBasisDegree {
        /// Provided degree.
        degree: u32,
    },
    /// Basis seed/element is zero (for normal) or exceeds `2^degree - 1`.
    BasisElementOutOfRange,
    /// Basis vectors are linearly dependent (singular transition matrix).
    BasisNotLinearlyIndependent,
    /// Cantor chain `c_i = c_{i+1}^2 + c_{i+1}` does not reach `1` at index 0.
    CantorChainDoesNotReachOne,
    /// Stored basis matrices disagree with derived basis matrices.
    BasisMatrixMismatch,
    /// Extension defining relation is reducible over its base field.
    ReducibleRelation,
    /// Descriptor structural or primality check failed.
    DescriptorInvalid(DescriptorError),
}

impl From<DescriptorError> for IrreducibilityError {
    #[inline]
    fn from(err: DescriptorError) -> Self {
        Self::DescriptorInvalid(err)
    }
}

impl fmt::Display for IrreducibilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedBinaryDegree { degree } => {
                write!(
                    f,
                    "flat binary polynomial degree {degree} must be in 2..=64"
                )
            }
            Self::DegreeMismatch { expected, actual } => {
                write!(
                    f,
                    "polynomial degree mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ReduciblePolynomial => f.write_str("binary polynomial is reducible over GF(2)"),
            Self::CantorNonPowerOfTwoDegree { degree } => {
                write!(
                    f,
                    "Cantor basis requires a power-of-two degree (2, 4, or 8); got non-power-of-two degree {degree}"
                )
            }
            Self::UnsupportedBasisDegree { degree } => {
                write!(
                    f,
                    "ordered basis degree {degree} is unsupported; expected 2, 4, or 8"
                )
            }
            Self::BasisElementOutOfRange => {
                f.write_str("normal/Cantor basis parameter is zero or outside field degree")
            }
            Self::BasisNotLinearlyIndependent => {
                f.write_str("basis vectors are linearly dependent over GF(2)")
            }
            Self::CantorChainDoesNotReachOne => {
                f.write_str("Cantor basis chain does not reach 1 at c_0")
            }
            Self::BasisMatrixMismatch => {
                f.write_str("descriptor basis matrices do not match derived matrices")
            }
            Self::ReducibleRelation => f.write_str("extension defining relation is reducible"),
            Self::DescriptorInvalid(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl core::error::Error for IrreducibilityError {}

// ---------------------------------------------------------------------------
// Flat binary polynomial irreducibility (degrees 2..=64)
// ---------------------------------------------------------------------------

/// Validates that `poly` is an irreducible polynomial over GF(2) of exact degree `degree ∈ 2..=64`.
///
/// # Errors
/// Returns [`IrreducibilityError`] if `degree` is out of `2..=64`, degree mismatches, or `poly` is reducible.
pub const fn validate_binary_poly(poly: u128, degree: u32) -> Result<(), IrreducibilityError> {
    if degree < 2 || degree > 64 {
        return Err(IrreducibilityError::UnsupportedBinaryDegree { degree });
    }
    if poly == 0 {
        return Err(IrreducibilityError::DegreeMismatch {
            expected: degree,
            actual: 0,
        });
    }
    let actual = poly.ilog2();
    if actual != degree {
        return Err(IrreducibilityError::DegreeMismatch {
            expected: degree,
            actual,
        });
    }
    if !rabin_gf2_poly(poly, degree) {
        return Err(IrreducibilityError::ReduciblePolynomial);
    }
    Ok(())
}

/// Returns `true` if `poly` is irreducible over GF(2) of exact degree `degree ∈ 2..=64`.
#[must_use]
pub const fn is_binary_poly_irreducible(poly: u128, degree: u32) -> bool {
    validate_binary_poly(poly, degree).is_ok()
}

/// Rabin's irreducibility test over GF(2) for `degree ∈ 2..=64`.
const fn rabin_gf2_poly(poly: u128, degree: u32) -> bool {
    if (poly & 1) == 0 {
        return false;
    }
    let mut powers = [0u64; 65];
    powers[0] = 2;
    let mut k = 1usize;
    while k <= degree as usize {
        powers[k] = gf2_poly_sqr_mod(powers[k - 1], poly);
        k += 1;
    }
    let mut rest = degree;
    let mut divisor = 2u32;
    while divisor * divisor <= rest {
        if rest.is_multiple_of(divisor) {
            while rest.is_multiple_of(divisor) {
                rest /= divisor;
            }
            let below = powers[(degree / divisor) as usize];
            if gf2_poly_gcd(poly, (below ^ 2) as u128) != 1 {
                return false;
            }
        }
        divisor += 1;
    }
    if rest > 1 {
        let below = powers[(degree / rest) as usize];
        if gf2_poly_gcd(poly, (below ^ 2) as u128) != 1 {
            return false;
        }
    }
    powers[degree as usize] == 2
}

// ---------------------------------------------------------------------------
// GF(2) basis matrix inversion, Normal basis, and Cantor basis (degrees 2, 4, 8)
// ---------------------------------------------------------------------------

/// Inverts a column-major `n x n` matrix over GF(2) (`n <= 8`) via Gaussian elimination.
const fn invert_gf2_matrix(cols: [u8; 8], degree: u32) -> Option<[u8; 8]> {
    let n = degree as usize;
    let mut a = cols;
    let mut inv_cols = [0u8; 8];
    let mut j = 0usize;
    while j < n {
        inv_cols[j] = 1u8 << j;
        j += 1;
    }
    let mut row = 0usize;
    while row < n {
        let mut piv = row;
        while piv < n && ((a[piv] >> row) & 1) == 0 {
            piv += 1;
        }
        if piv == n {
            return None;
        }
        if piv != row {
            let ta = a[row];
            a[row] = a[piv];
            a[piv] = ta;
            let tm = inv_cols[row];
            inv_cols[row] = inv_cols[piv];
            inv_cols[piv] = tm;
        }
        let mut j = 0usize;
        while j < n {
            if j != row && ((a[j] >> row) & 1) == 1 {
                a[j] ^= a[row];
                inv_cols[j] ^= inv_cols[row];
            }
            j += 1;
        }
        row += 1;
    }
    Some(inv_cols)
}

/// Validates `normal(element)` over `GF(2)[x] / poly` at `degree ∈ {2, 4, 8}` and derives matrices.
///
/// # Errors
/// Returns [`IrreducibilityError`] if degree is unsupported, `poly` is reducible, `element` is
/// zero/out-of-range, or the Frobenius orbit is linearly dependent.
pub const fn validate_normal_basis(
    poly: u128,
    degree: u32,
    element: u8,
) -> Result<BasisMatrices, IrreducibilityError> {
    if !matches!(degree, 2 | 4 | 8) {
        return Err(IrreducibilityError::UnsupportedBasisDegree { degree });
    }
    if let Err(e) = validate_binary_poly(poly, degree) {
        return Err(e);
    }
    if element == 0 || (element as u64) >= (1u64 << degree) {
        return Err(IrreducibilityError::BasisElementOutOfRange);
    }
    let mut to_base = [0u8; 8];
    let mut cur = element as u64;
    let mut i = 0usize;
    while i < degree as usize {
        to_base[i] = cur as u8;
        cur = gf2_poly_sqr_mod(cur, poly);
        i += 1;
    }
    let Some(from_base) = invert_gf2_matrix(to_base, degree) else {
        return Err(IrreducibilityError::BasisNotLinearlyIndependent);
    };
    if apply_basis(from_base, 1) != (1u64 << degree) - 1 {
        return Err(IrreducibilityError::BasisNotLinearlyIndependent);
    }
    Ok(BasisMatrices { to_base, from_base })
}

/// Validates `cantor(seed)` over `GF(2)[x] / poly` at `degree ∈ {2, 4, 8}` and derives matrices.
///
/// Explicitly rejects non-power-of-two degrees with [`IrreducibilityError::CantorNonPowerOfTwoDegree`].
///
/// # Errors
/// Returns [`IrreducibilityError`] on invalid degree, reducible `poly`, bad seed, chain not
/// reaching `1`, or linear dependence.
pub const fn validate_cantor_basis(
    poly: u128,
    degree: u32,
    seed: u8,
) -> Result<BasisMatrices, IrreducibilityError> {
    if degree == 0 || !degree.is_power_of_two() {
        return Err(IrreducibilityError::CantorNonPowerOfTwoDegree { degree });
    }
    if !matches!(degree, 2 | 4 | 8) {
        return Err(IrreducibilityError::UnsupportedBasisDegree { degree });
    }
    if let Err(e) = validate_binary_poly(poly, degree) {
        return Err(e);
    }
    if (seed as u64) >= (1u64 << degree) {
        return Err(IrreducibilityError::BasisElementOutOfRange);
    }
    let mut to_base = [0u8; 8];
    let n = degree as usize;
    to_base[n - 1] = seed;
    let mut i = n - 1;
    while i > 0 {
        let top = to_base[i] as u64;
        let sq = gf2_poly_sqr_mod(top, poly);
        to_base[i - 1] = (sq ^ top) as u8;
        i -= 1;
    }
    if to_base[0] != 1 {
        return Err(IrreducibilityError::CantorChainDoesNotReachOne);
    }
    let Some(from_base) = invert_gf2_matrix(to_base, degree) else {
        return Err(IrreducibilityError::BasisNotLinearlyIndependent);
    };
    Ok(BasisMatrices { to_base, from_base })
}

// ---------------------------------------------------------------------------
// Extension relation irreducibility over arbitrary base towers
// ---------------------------------------------------------------------------

/// Validates that the monic relation `t^D + c_{D-1} t^{D-1} + ... + c_0` stored on node `ext_node`
/// is irreducible over its base field.
///
/// # Errors
/// Returns [`IrreducibilityError::ReducibleRelation`] when reducible.
pub const fn validate_extension_node(
    desc: &Descriptor,
    ext_node: u8,
) -> Result<(), IrreducibilityError> {
    let (base, rel, base_deg, bw, is_two, coeffs) = match desc.node(ext_node) {
        Node::Extension {
            base,
            relative_degree,
            base_degree,
            base_words,
            characteristic_is_two,
            coefficients,
            ..
        } => (
            *base,
            *relative_degree as usize,
            *base_degree as u32,
            *base_words as usize,
            *characteristic_is_two,
            coefficients,
        ),
        _ => panic!("validate_extension_node requires an Extension node"),
    };

    if rel == 2 {
        return if quadratic_irreducible(desc, base, base_deg, bw, is_two, coeffs) {
            Ok(())
        } else {
            Err(IrreducibilityError::ReducibleRelation)
        };
    }

    if is_two && base_deg == 1 {
        let mut poly = 1u128 << rel;
        let mut j = 0usize;
        while j < rel {
            poly |= ((coeffs[j] & 1) as u128) << j;
            j += 1;
        }
        return if rabin_gf2_poly(poly, rel as u32) {
            Ok(())
        } else {
            Err(IrreducibilityError::ReducibleRelation)
        };
    }

    let ok = relation_irreducible_general(desc, base, rel, prefix(coeffs, rel * bw));
    if ok {
        Ok(())
    } else {
        Err(IrreducibilityError::ReducibleRelation)
    }
}

/// Validates structure, primality, and irreducibility of every node in `desc`.
///
/// # Errors
/// Returns [`IrreducibilityError`] on any structural, primality, basis, or irreducibility failure.
pub const fn validate_descriptor(
    desc: &Descriptor,
    allow_probable: bool,
) -> Result<(), IrreducibilityError> {
    if let Err(e) = desc.validate_structure_and_primality(allow_probable) {
        return Err(IrreducibilityError::DescriptorInvalid(e));
    }
    let mut i = 0u8;
    while i < desc.node_count() {
        match desc.node(i) {
            Node::Polynomial { degree, poly } => {
                if let Err(e) = validate_binary_poly(*poly, *degree as u32) {
                    return Err(e);
                }
            }
            Node::Basis {
                base,
                kind,
                to_base,
                from_base,
            } => {
                let (poly_deg, poly) = match desc.node(*base) {
                    Node::Polynomial { degree, poly } => (*degree as u32, *poly),
                    _ => {
                        return Err(IrreducibilityError::DescriptorInvalid(
                            DescriptorError::InvalidBasisNode,
                        ));
                    }
                };
                let derived = match *kind {
                    BasisKind::Normal { element } => {
                        match validate_normal_basis(poly, poly_deg, element) {
                            Ok(m) => m,
                            Err(e) => return Err(e),
                        }
                    }
                    BasisKind::Cantor { seed } => match validate_cantor_basis(poly, poly_deg, seed)
                    {
                        Ok(m) => m,
                        Err(e) => return Err(e),
                    },
                };
                let mut k = 0usize;
                while k < 8 {
                    if to_base[k] != derived.to_base[k] || from_base[k] != derived.from_base[k] {
                        return Err(IrreducibilityError::BasisMatrixMismatch);
                    }
                    k += 1;
                }
            }
            Node::Extension { .. } => {
                if let Err(e) = validate_extension_node(desc, i) {
                    return Err(e);
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

const fn quadratic_irreducible(
    desc: &Descriptor,
    base: u8,
    base_deg: u32,
    bw: usize,
    is_two: bool,
    coeffs: &[u64],
) -> bool {
    if is_two {
        let (c0, c1) = (coeffs[0], coeffs[1]);
        if c1 == 0 {
            return false;
        }
        let c1_inv = word_inv(desc, base, c1);
        let mut val = word_mul(desc, base, c0, word_sqr(desc, base, c1_inv));
        let mut tr = 0u64;
        let mut k = 0u32;
        while k < base_deg {
            tr ^= val;
            val = word_sqr(desc, base, val);
            k += 1;
        }
        tr == word_one(desc, base)
    } else {
        let c0 = prefix(coeffs, bw);
        let c1 = prefix(coeffs.split_at(bw).1, bw);
        let mut four = [0u64; MAX_ELEM_WORDS];
        let ch = desc.characteristic_at(base);
        let mut r_four = [0u64; MAX_PRIME_LIMBS];
        crate::limb::rem(prefix_mut(&mut r_four, ch.len()), &[4], ch);
        copy(prefix_mut(&mut four, ch.len()), prefix(&r_four, ch.len()));

        let mut c1_sq = [0u64; MAX_ELEM_WORDS];
        let mut four_c0 = [0u64; MAX_ELEM_WORDS];
        let mut discriminant = [0u64; MAX_ELEM_WORDS];
        square(desc, base, prefix_mut(&mut c1_sq, bw), c1);
        mul(
            desc,
            base,
            prefix_mut(&mut four_c0, bw),
            prefix(&four, bw),
            c0,
        );
        sub(
            desc,
            base,
            prefix_mut(&mut discriminant, bw),
            prefix(&c1_sq, bw),
            prefix(&four_c0, bw),
        );
        if is_zero(desc, base, prefix(&discriminant, bw)) {
            return false;
        }
        let mut exp = desc.order_at(base);
        let _ = sub_u64_assign(&mut exp, 1);
        crate::limb::shr1_assign(&mut exp);
        let mut res = [0u64; MAX_ELEM_WORDS];
        pow(
            desc,
            base,
            prefix_mut(&mut res, bw),
            prefix(&discriminant, bw),
            &exp,
        );
        !is_one(desc, base, prefix(&res, bw))
    }
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Checks subfield descent (into prime subfield or direct ancestor) before running Rabin over `base`.
const fn relation_irreducible_general(
    desc: &Descriptor,
    base: u8,
    d: usize,
    coeffs: &[u64],
) -> bool {
    let bw = desc.element_words(base);
    // Constant term zero -> divisible by t.
    if is_zero(desc, base, prefix(coeffs, bw)) {
        return false;
    }

    let base_deg = desc.degree_at(base) as usize;
    if base_deg > 1 {
        let ch = desc.characteristic_at(base);
        let pl = ch.len();
        let is_two = desc.is_binary_at(base);

        // 1. Check if every coefficient lies in the prime subfield F_p.
        let mut prime_coeffs = [0u64; MAX_ELEM_WORDS];
        let mut all_in_prime = true;
        let mut r_buf = [0u64; MAX_PRIME_LIMBS];
        let mut j = 0usize;
        while j < d {
            let cj = prefix(coeffs.split_at(j * bw).1, bw);
            if !to_residue_at(desc, base, prefix_mut(&mut r_buf, pl), cj) {
                all_in_prime = false;
                break;
            }
            copy(
                prefix_mut(prime_coeffs.split_at_mut(j * pl).1, pl),
                prefix(&r_buf, pl),
            );
            j += 1;
        }
        if all_in_prime {
            if gcd_usize(d, base_deg) != 1 {
                return false;
            }
            if is_two {
                let mut poly = 1u128 << d;
                let mut j = 0usize;
                while j < d {
                    poly |= ((prime_coeffs[j] & 1) as u128) << j;
                    j += 1;
                }
                return rabin_gf2_poly(poly, d as u32);
            }
            let prime_node = find_prime_leaf(desc, base);
            if d == 2 {
                return quadratic_irreducible(desc, prime_node, 1, pl, false, &prime_coeffs);
            }
            return rabin_over_base(desc, prime_node, d, prefix(&prime_coeffs, d * pl));
        }

        // 2. Check if every coefficient lies in the direct ancestor node of an Extension base.
        if let Node::Extension {
            base: ancestor,
            base_degree: anc_deg,
            base_words: anc_words,
            ..
        } = desc.node(base)
        {
            let anc_deg_u = *anc_deg as usize;
            let anc_w = *anc_words as usize;
            let mut anc_coeffs = [0u64; MAX_ELEM_WORDS];
            let mut all_in_anc = true;
            let mask_anc = eval::low_mask(anc_deg_u as u32);
            let mut j = 0usize;
            while j < d {
                let cj = prefix(coeffs.split_at(j * bw).1, bw);
                if is_two {
                    if (cj[0] & !mask_anc) != 0 {
                        all_in_anc = false;
                        break;
                    }
                    anc_coeffs[j] = cj[0];
                } else {
                    let mut k = anc_w;
                    while k < bw {
                        if cj[k] != 0 {
                            all_in_anc = false;
                            break;
                        }
                        k += 1;
                    }
                    if !all_in_anc {
                        break;
                    }
                    copy(
                        prefix_mut(anc_coeffs.split_at_mut(j * anc_w).1, anc_w),
                        prefix(cj, anc_w),
                    );
                }
                j += 1;
            }
            if all_in_anc {
                if gcd_usize(d, base_deg / anc_deg_u) != 1 {
                    return false;
                }
                return relation_irreducible_general(
                    desc,
                    *ancestor,
                    d,
                    prefix(&anc_coeffs, d * anc_w),
                );
            }
        }
    }

    rabin_over_base(desc, base, d, coeffs)
}

const fn find_prime_leaf(desc: &Descriptor, mut node: u8) -> u8 {
    loop {
        match desc.node(node) {
            Node::Gf1 | Node::Prime { .. } => return node,
            Node::Basis { base, .. } | Node::Extension { base, .. } => node = *base,
            _ => panic!("cannot find prime leaf"),
        }
    }
}

const fn to_residue_at(desc: &Descriptor, node: u8, out_residue: &mut [u64], a: &[u64]) -> bool {
    let w = desc.element_words(node);
    let ch = desc.characteristic_at(node);
    let pl = ch.len();
    crate::limb::zero(out_residue);
    if desc.is_binary_at(node) {
        let one_w = word_one(desc, node);
        if a[0] == 0 {
            true
        } else if a[0] == one_w {
            out_residue[0] = 1;
            true
        } else {
            false
        }
    } else {
        let mut i = pl;
        while i < w {
            if a[i] != 0 {
                return false;
            }
            i += 1;
        }
        copy(prefix_mut(out_residue, pl), prefix(a, pl));
        true
    }
}

// ---------------------------------------------------------------------------
// Polynomial arithmetic over arbitrary `base` node + Rabin Frobenius-composition
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
const fn base_poly_deg(desc: &Descriptor, base: u8, poly: &[u64], bw: usize, from: usize) -> isize {
    let mut i = from as isize;
    while i >= 0 {
        if !is_zero(desc, base, prefix(poly.split_at((i as usize) * bw).1, bw)) {
            return i;
        }
        i -= 1;
    }
    -1
}

/// Computes `out = (a * b) mod f` where `f` is monic of degree `d` with non-leading coeffs `f_coeffs`.
#[allow(clippy::cast_sign_loss)]
const fn poly_mul_mod(
    desc: &Descriptor,
    base: u8,
    f_coeffs: &[u64],
    rel_deg: usize,
    out: &mut [u64],
    lhs: &[u64],
    rhs: &[u64],
) {
    let bw = desc.element_words(base);
    let da = base_poly_deg(desc, base, lhs, bw, rel_deg - 1);
    let db = base_poly_deg(desc, base, rhs, bw, rel_deg - 1);
    if da < 0 || db < 0 {
        crate::limb::zero(prefix_mut(out, rel_deg * bw));
        return;
    }
    let da = da.cast_unsigned();
    let db = db.cast_unsigned();
    let mut wide = [0u64; POLY_BUF];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut sum = [0u64; MAX_ELEM_WORDS];

    let mut row = 0usize;
    while row <= da {
        let ai = prefix(lhs.split_at(row * bw).1, bw);
        if !is_zero(desc, base, ai) {
            let mut col = 0usize;
            while col <= db {
                let bj = prefix(rhs.split_at(col * bw).1, bw);
                if !is_zero(desc, base, bj) {
                    mul(desc, base, prefix_mut(&mut prod, bw), ai, bj);
                    let slot = prefix(wide.split_at((row + col) * bw).1, bw);
                    add(
                        desc,
                        base,
                        prefix_mut(&mut sum, bw),
                        slot,
                        prefix(&prod, bw),
                    );
                    copy(
                        prefix_mut(wide.split_at_mut((row + col) * bw).1, bw),
                        prefix(&sum, bw),
                    );
                }
                col += 1;
            }
        }
        row += 1;
    }

    let mut top = [0u64; MAX_ELEM_WORDS];
    let mut diff = [0u64; MAX_ELEM_WORDS];
    let mut term = da + db;
    while term >= rel_deg {
        let slot = prefix(wide.split_at(term * bw).1, bw);
        if !is_zero(desc, base, slot) {
            copy(prefix_mut(&mut top, bw), slot);
            let mut col = 0usize;
            while col < rel_deg {
                let fj = prefix(f_coeffs.split_at(col * bw).1, bw);
                if !is_zero(desc, base, fj) {
                    mul(desc, base, prefix_mut(&mut prod, bw), prefix(&top, bw), fj);
                    let target = prefix(wide.split_at((term - rel_deg + col) * bw).1, bw);
                    sub(
                        desc,
                        base,
                        prefix_mut(&mut diff, bw),
                        target,
                        prefix(&prod, bw),
                    );
                    copy(
                        prefix_mut(wide.split_at_mut((term - rel_deg + col) * bw).1, bw),
                        prefix(&diff, bw),
                    );
                }
                col += 1;
            }
        }
        term -= 1;
    }
    copy(prefix_mut(out, rel_deg * bw), prefix(&wide, rel_deg * bw));
}

/// Computes `out = t^q mod f` where `t` is the indeterminate polynomial and `q` is in `exp` limbs.
const fn poly_t_pow_mod(
    desc: &Descriptor,
    base: u8,
    f_coeffs: &[u64],
    d: usize,
    exp: &[u64],
    out: &mut [u64],
) {
    let bw = desc.element_words(base);
    let mut acc = [0u64; MAX_ELEM_WORDS];
    let mut tmp = [0u64; MAX_ELEM_WORDS];
    let mut t_poly = [0u64; MAX_ELEM_WORDS];
    one(desc, base, prefix_mut(t_poly.split_at_mut(bw).1, bw));

    let bits = bit_len(exp);
    if bits == 0 {
        one(desc, base, prefix_mut(out, d * bw));
        return;
    }
    copy(prefix_mut(&mut acc, d * bw), prefix(&t_poly, d * bw));
    let mut b = bits - 1;
    while b > 0 {
        b -= 1;
        poly_mul_mod(
            desc,
            base,
            f_coeffs,
            d,
            prefix_mut(&mut tmp, d * bw),
            prefix(&acc, d * bw),
            prefix(&acc, d * bw),
        );
        if bit(exp, b) {
            // Multiply by t: shift up 1 block and fold top if nonzero.
            poly_mul_t(
                desc,
                base,
                f_coeffs,
                d,
                prefix_mut(&mut acc, d * bw),
                prefix(&tmp, d * bw),
            );
        } else {
            copy(prefix_mut(&mut acc, d * bw), prefix(&tmp, d * bw));
        }
    }
    copy(prefix_mut(out, d * bw), prefix(&acc, d * bw));
}

/// Multiplies polynomial `a` (degree `< d`) by `t` modulo monic `f`.
const fn poly_mul_t(
    desc: &Descriptor,
    base: u8,
    f_coeffs: &[u64],
    d: usize,
    out: &mut [u64],
    a: &[u64],
) {
    let bw = desc.element_words(base);
    let mut top = [0u64; MAX_ELEM_WORDS];
    copy(
        prefix_mut(&mut top, bw),
        prefix(a.split_at((d - 1) * bw).1, bw),
    );
    crate::limb::zero(prefix_mut(out, bw));
    let mut j = 1usize;
    while j < d {
        copy(
            prefix_mut(out.split_at_mut(j * bw).1, bw),
            prefix(a.split_at((j - 1) * bw).1, bw),
        );
        j += 1;
    }
    if !is_zero(desc, base, prefix(&top, bw)) {
        let mut prod = [0u64; MAX_ELEM_WORDS];
        let mut diff = [0u64; MAX_ELEM_WORDS];
        let mut j = 0usize;
        while j < d {
            let fj = prefix(f_coeffs.split_at(j * bw).1, bw);
            if !is_zero(desc, base, fj) {
                mul(desc, base, prefix_mut(&mut prod, bw), prefix(&top, bw), fj);
                let cur = prefix(out.split_at(j * bw).1, bw);
                sub(
                    desc,
                    base,
                    prefix_mut(&mut diff, bw),
                    cur,
                    prefix(&prod, bw),
                );
                copy(
                    prefix_mut(out.split_at_mut(j * bw).1, bw),
                    prefix(&diff, bw),
                );
            }
            j += 1;
        }
    }
}

/// Horner modular composition: computes `out = a(b(t)) mod f(t)`.
const fn poly_compose(
    desc: &Descriptor,
    base: u8,
    f_coeffs: &[u64],
    d: usize,
    out: &mut [u64],
    a: &[u64],
    b: &[u64],
) {
    let bw = desc.element_words(base);
    let da = base_poly_deg(desc, base, a, bw, d - 1);
    if da < 0 {
        crate::limb::zero(prefix_mut(out, d * bw));
        return;
    }
    let da = da.cast_unsigned();
    let mut acc = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut sum = [0u64; MAX_ELEM_WORDS];
    copy(prefix_mut(&mut acc, bw), prefix(a.split_at(da * bw).1, bw));
    let mut i = da;
    while i > 0 {
        i -= 1;
        poly_mul_mod(
            desc,
            base,
            f_coeffs,
            d,
            prefix_mut(&mut prod, d * bw),
            prefix(&acc, d * bw),
            b,
        );
        let ai = prefix(a.split_at(i * bw).1, bw);
        let p0 = prefix(&prod, bw);
        add(desc, base, prefix_mut(&mut sum, bw), p0, ai);
        copy(prefix_mut(&mut acc, d * bw), prefix(&prod, d * bw));
        copy(prefix_mut(&mut acc, bw), prefix(&sum, bw));
    }
    copy(prefix_mut(out, d * bw), prefix(&acc, d * bw));
}

/// Returns `true` iff `gcd(monic_f, g) == 1` over `base`.
#[allow(clippy::cast_sign_loss)]
const fn poly_gcd_is_one(
    desc: &Descriptor,
    base: u8,
    f_coeffs: &[u64],
    d: usize,
    g: &[u64],
) -> bool {
    let bw = desc.element_words(base);
    let mut r0_buf = [0u64; POLY_BUF];
    let mut r1_buf = [0u64; POLY_BUF];
    copy(prefix_mut(&mut r0_buf, d * bw), f_coeffs);
    one(desc, base, prefix_mut(r0_buf.split_at_mut(d * bw).1, bw));
    copy(prefix_mut(&mut r1_buf, d * bw), g);

    let mut r0 = &mut r0_buf;
    let mut r1 = &mut r1_buf;
    let mut deg0 = d.cast_signed();
    let mut deg1 = base_poly_deg(desc, base, r1, bw, d - 1);
    if deg1 < 0 {
        return false;
    }
    if deg1 == 0 {
        return true;
    }

    let mut lead_inv = [0u64; MAX_ELEM_WORDS];
    let mut factor = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut diff = [0u64; MAX_ELEM_WORDS];

    while deg1 > 0 {
        let d1 = deg1 as usize;
        inv(
            desc,
            base,
            prefix_mut(&mut lead_inv, bw),
            prefix(r1.split_at(d1 * bw).1, bw),
        );
        let mut cur = deg0;
        while cur >= deg1 {
            let ci = cur as usize;
            let c_top = prefix(r0.split_at(ci * bw).1, bw);
            if !is_zero(desc, base, c_top) {
                mul(
                    desc,
                    base,
                    prefix_mut(&mut factor, bw),
                    c_top,
                    prefix(&lead_inv, bw),
                );
                let shift = ci - d1;
                let mut j = 0usize;
                while j <= d1 {
                    mul(
                        desc,
                        base,
                        prefix_mut(&mut prod, bw),
                        prefix(&factor, bw),
                        prefix(r1.split_at(j * bw).1, bw),
                    );
                    let target = prefix(r0.split_at((shift + j) * bw).1, bw);
                    sub(
                        desc,
                        base,
                        prefix_mut(&mut diff, bw),
                        target,
                        prefix(&prod, bw),
                    );
                    copy(
                        prefix_mut(r0.split_at_mut((shift + j) * bw).1, bw),
                        prefix(&diff, bw),
                    );
                    j += 1;
                }
            }
            cur = if ci == 0 {
                -1
            } else {
                base_poly_deg(desc, base, r0, bw, ci - 1)
            };
        }
        if cur < 0 {
            return false;
        }
        if cur == 0 {
            return true;
        }
        let tmp = r0;
        r0 = r1;
        r1 = tmp;
        deg0 = deg1;
        deg1 = cur;
    }
    true
}

/// Subtracts `t` (monomial of degree 1) from polynomial `poly` in place.
const fn poly_sub_t(desc: &Descriptor, base: u8, poly: &mut [u64]) {
    let bw = desc.element_words(base);
    let mut one_elem = [0u64; MAX_ELEM_WORDS];
    let mut diff = [0u64; MAX_ELEM_WORDS];
    one(desc, base, prefix_mut(&mut one_elem, bw));
    let c1 = prefix(poly.split_at(bw).1, bw);
    sub(
        desc,
        base,
        prefix_mut(&mut diff, bw),
        c1,
        prefix(&one_elem, bw),
    );
    copy(prefix_mut(poly.split_at_mut(bw).1, bw), prefix(&diff, bw));
}

/// Composes `g_k = t^(q^k) mod f` using precomputed `pows[b] = t^(q^(2^b)) mod f`.
const fn compose_k_from_pows(
    desc: &Descriptor,
    base: u8,
    f_coeffs: &[u64],
    d: usize,
    k: usize,
    pows: &[[u64; MAX_ELEM_WORDS]; 7],
    out: &mut [u64],
) {
    let bw = desc.element_words(base);
    let mut acc = [0u64; MAX_ELEM_WORDS];
    let mut tmp = [0u64; MAX_ELEM_WORDS];
    let mut started = false;
    let mut b = 0usize;
    while b < 7 {
        if ((k >> b) & 1) != 0 {
            if started {
                poly_compose(
                    desc,
                    base,
                    f_coeffs,
                    d,
                    prefix_mut(&mut tmp, d * bw),
                    prefix(&acc, d * bw),
                    prefix(&pows[b], d * bw),
                );
                copy(prefix_mut(&mut acc, d * bw), prefix(&tmp, d * bw));
            } else {
                copy(prefix_mut(&mut acc, d * bw), prefix(&pows[b], d * bw));
                started = true;
            }
        }
        b += 1;
    }
    copy(prefix_mut(out, d * bw), prefix(&acc, d * bw));
}

/// General Rabin irreducibility test using Frobenius composition over `base`.
const fn rabin_over_base(desc: &Descriptor, base: u8, d: usize, f_coeffs: &[u64]) -> bool {
    let bw = desc.element_words(base);
    let q_order = desc.order_at(base);
    let q_len = norm_len(&q_order);

    let mut pows = [[0u64; MAX_ELEM_WORDS]; 7];
    poly_t_pow_mod(
        desc,
        base,
        f_coeffs,
        d,
        prefix(&q_order, q_len),
        prefix_mut(&mut pows[0], d * bw),
    );

    // Check gcd(f, g_1 - t) == 1.
    let mut g_sub_t = [0u64; MAX_ELEM_WORDS];
    copy(prefix_mut(&mut g_sub_t, d * bw), prefix(&pows[0], d * bw));
    poly_sub_t(desc, base, prefix_mut(&mut g_sub_t, d * bw));
    if !poly_gcd_is_one(desc, base, f_coeffs, d, prefix(&g_sub_t, d * bw)) {
        return false;
    }
    if d == 3 {
        return true;
    }

    // Build Frobenius doubling table pows[b] = g_{2^b}.
    let mut b = 1usize;
    while (1usize << b) <= d {
        let mut next = [0u64; MAX_ELEM_WORDS];
        poly_compose(
            desc,
            base,
            f_coeffs,
            d,
            prefix_mut(&mut next, d * bw),
            prefix(&pows[b - 1], d * bw),
            prefix(&pows[b - 1], d * bw),
        );
        pows[b] = next;
        b += 1;
    }

    // Check gcd(f, g_{d/r} - t) == 1 for every prime divisor r < d of d.
    let mut rest = d;
    let mut r = 2usize;
    let mut g_sub = [0u64; MAX_ELEM_WORDS];
    while r * r <= rest {
        if rest.is_multiple_of(r) {
            while rest.is_multiple_of(r) {
                rest /= r;
            }
            if r < d {
                compose_k_from_pows(
                    desc,
                    base,
                    f_coeffs,
                    d,
                    d / r,
                    &pows,
                    prefix_mut(&mut g_sub, d * bw),
                );
                poly_sub_t(desc, base, prefix_mut(&mut g_sub, d * bw));
                if !poly_gcd_is_one(desc, base, f_coeffs, d, prefix(&g_sub, d * bw)) {
                    return false;
                }
            }
        }
        r += 1;
    }
    if rest > 1 && rest < d {
        compose_k_from_pows(
            desc,
            base,
            f_coeffs,
            d,
            d / rest,
            &pows,
            prefix_mut(&mut g_sub, d * bw),
        );
        poly_sub_t(desc, base, prefix_mut(&mut g_sub, d * bw));
        if !poly_gcd_is_one(desc, base, f_coeffs, d, prefix(&g_sub, d * bw)) {
            return false;
        }
    }

    // Final check: g_d == t.
    let mut g_full = [0u64; MAX_ELEM_WORDS];
    compose_k_from_pows(
        desc,
        base,
        f_coeffs,
        d,
        d,
        &pows,
        prefix_mut(&mut g_full, d * bw),
    );
    let mut t_poly = [0u64; MAX_ELEM_WORDS];
    one(desc, base, prefix_mut(t_poly.split_at_mut(bw).1, bw));
    let mut i = 0usize;
    while i < d * bw {
        if g_full[i] != t_poly[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{PrimePresentation, Storage};

    const IRRED_LOW64: [u64; 63] = [
        0x7,
        0xb,
        0x13,
        0x25,
        0x43,
        0x83,
        0x11b,
        0x203,
        0x409,
        0x805,
        0x1009,
        0x201b,
        0x4021,
        0x8003,
        0x1_002b,
        0x2_0009,
        0x4_0009,
        0x8_0027,
        0x0010_0009,
        0x0020_0005,
        0x0040_0003,
        0x0080_0021,
        0x0100_001b,
        0x0200_0009,
        0x0400_001b,
        0x0800_0027,
        0x1000_0003,
        0x2000_0005,
        0x4000_0003,
        0x8000_0009,
        0x0001_0000_008d,
        0x0002_0000_0401,
        0x0004_0000_0081,
        0x0008_0000_0005,
        0x0010_0000_0201,
        0x0020_0000_0053,
        0x0040_0000_0063,
        0x0080_0000_0011,
        0x0100_0000_0039,
        0x0200_0000_0009,
        0x0400_0000_0081,
        0x0800_0000_0059,
        0x1000_0000_0021,
        0x2000_0000_001b,
        0x4000_0000_0003,
        0x8000_0000_0021,
        0x0001_0000_0000_002d,
        0x0002_0000_0000_0201,
        0x0004_0000_0000_001d,
        0x0008_0000_0000_004b,
        0x0010_0000_0000_0009,
        0x0020_0000_0000_0047,
        0x0040_0000_0000_0201,
        0x0080_0000_0000_0081,
        0x0100_0000_0000_0095,
        0x0200_0000_0000_0011,
        0x0400_0000_0008_0001,
        0x0800_0000_0000_0095,
        0x1000_0000_0000_0003,
        0x2000_0000_0000_0027,
        0x4000_0000_2000_0001,
        0x8000_0000_0000_0003,
        0x1b,
    ];

    #[test]
    fn all_binary_polys_2_through_64() {
        for (idx, &low) in IRRED_LOW64.iter().enumerate() {
            let deg = (idx + 2) as u32;
            let poly = (1u128 << deg) | (low as u128);
            assert!(
                validate_binary_poly(poly, deg).is_ok(),
                "degree {deg} poly {poly:#x} should be irreducible"
            );
        }
    }

    #[test]
    fn flat_binary_polys_2_through_64() {
        // Known irreducible binary polynomials spanning degrees 2..=64.
        let samples: &[(u32, u128)] = &[
            (2, 0x7),
            (3, 0xB),
            (4, 0x13),
            (5, 0x25),
            (6, 0x43),
            (7, 0x83),
            (8, 0x11B),
            (8, 0x11D),
            (9, 0x211),
            (10, 0x409),
            (11, 0x805),
            (12, 0x1053),
            (13, 0x201B),
            (16, (1 << 16) | 0x2D),
            (24, (1 << 24) | 0x1B),
            (32, (1 << 32) | 0xC5),
            (48, (1 << 48) | 0x2D),
            (63, (1 << 63) | 0x3),
            (64, (1 << 64) | 0x1B),
        ];
        for &(deg, poly) in samples {
            assert!(
                validate_binary_poly(poly, deg).is_ok(),
                "degree {deg} poly {poly:#x} should be irreducible"
            );
            // Multiply by (x + 1) or clear constant term -> reducible (except if degree changes).
            if deg < 64 {
                let prod_x = poly << 1;
                assert!(validate_binary_poly(prod_x, deg + 1).is_err());
            }
        }
        // Exhaustive count of degree-8 irreducibles over GF(2) == 30.
        let count_deg8 = (0x100u128..=0x1FF)
            .filter(|&p| is_binary_poly_irreducible(p, 8))
            .count();
        assert_eq!(count_deg8, 30);

        // Degree 1 and 65 rejected.
        assert_eq!(
            validate_binary_poly(3, 1).unwrap_err(),
            IrreducibilityError::UnsupportedBinaryDegree { degree: 1 }
        );
        assert_eq!(
            validate_binary_poly((1u128 << 65) | 1, 65).unwrap_err(),
            IrreducibilityError::UnsupportedBinaryDegree { degree: 65 }
        );
    }

    #[test]
    fn normal_and_cantor_basis_validation() {
        // Normal bases matching 4.x normal.rs fixtures.
        let n2 = validate_normal_basis(0x7, 2, 2).unwrap();
        for x in 0..4u64 {
            assert_eq!(apply_basis(n2.from_base, apply_basis(n2.to_base, x)), x);
        }
        let n4 = validate_normal_basis(0x13, 4, 8).unwrap();
        for x in 0..16u64 {
            assert_eq!(apply_basis(n4.from_base, apply_basis(n4.to_base, x)), x);
        }
        let n8 = validate_normal_basis(0x11B, 8, 0x20).unwrap();
        for x in 0..=255u64 {
            assert_eq!(apply_basis(n8.from_base, apply_basis(n8.to_base, x)), x);
        }
        // Element 1 generates {1, 1, ...} -> linearly dependent!
        assert_eq!(
            validate_normal_basis(0x11B, 8, 1).unwrap_err(),
            IrreducibilityError::BasisNotLinearlyIndependent
        );

        // Cantor bases matching 4.x cantor.rs fixtures.
        let c2 = validate_cantor_basis(0x7, 2, 2).unwrap();
        assert_eq!(c2.to_base[0], 1);
        let c4 = validate_cantor_basis(0x13, 4, 8).unwrap();
        assert_eq!(c4.to_base[0], 1);
        let c8 = validate_cantor_basis(0x11B, 8, 0x20).unwrap();
        assert_eq!(c8.to_base[0], 1);
        for x in 0..=255u64 {
            assert_eq!(apply_basis(c8.from_base, apply_basis(c8.to_base, x)), x);
        }

        // Explicit non-power-of-two rejection for Cantor.
        assert_eq!(
            validate_cantor_basis(0xB, 3, 2).unwrap_err(),
            IrreducibilityError::CantorNonPowerOfTwoDegree { degree: 3 }
        );
        assert_eq!(
            validate_cantor_basis(0x43, 6, 2).unwrap_err(),
            IrreducibilityError::CantorNonPowerOfTwoDegree { degree: 6 }
        );
        // Invalid seed not reaching 1 at c_0.
        assert_eq!(
            validate_cantor_basis(0x11B, 8, 1).unwrap_err(),
            IrreducibilityError::CantorChainDoesNotReachOne
        );
    }

    #[test]
    fn extension_irreducibility_across_odd_and_binary_towers() {
        // 1) QuadMersenne31: t^2 + 1 irreducible; t^2 - 1 reducible.
        let m31 =
            Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold).unwrap();
        let qm31 = m31
            .append_extension_flat(2, &[1, 0], Storage::Components)
            .unwrap();
        assert!(validate_descriptor(&qm31, false).is_ok());

        let qm31_bad = m31
            .append_extension_flat(2, &[0x7FFF_FFFE, 0], Storage::Components)
            .unwrap();
        assert_eq!(
            validate_descriptor(&qm31_bad, false).unwrap_err(),
            IrreducibilityError::ReducibleRelation
        );

        // 2) Multi-level odd tower: F_5 -> F_25 (t^2 + 3) -> F_625 (u^2 + 4*t).
        let f5 = Descriptor::prime(&[5], 8, 1, PrimePresentation::Residue).unwrap();
        let f5_quad = f5
            .append_extension_flat(2, &[3, 0], Storage::Components)
            .unwrap();
        let f5_quartic = f5_quad
            .append_extension_flat(2, &[0, 4, 0, 0], Storage::Components)
            .unwrap();
        assert!(validate_descriptor(&f5_quartic, false).is_ok());

        // Reducible over F_25 via subfield descent mismatch: x^2 + 2 over F_25 (all coeffs in F_5, gcd(2, 2) = 2 != 1!).
        let f25_bad = f5_quad
            .append_extension_flat(2, &[2, 0, 0, 0], Storage::Components)
            .unwrap();
        assert_eq!(
            validate_descriptor(&f25_bad, false).unwrap_err(),
            IrreducibilityError::ReducibleRelation
        );

        // 3) BabyBear quartic: t^4 - 11 = t^4 + (p - 11) over p = 2_013_265_921.
        let bb = 2_013_265_921u64;
        let f_bb = Descriptor::prime(&[bb], 32, 1, PrimePresentation::Residue).unwrap();
        let bb4 = f_bb
            .append_extension_flat(4, &[bb - 11, 0, 0, 0], Storage::Components)
            .unwrap();
        assert!(validate_descriptor(&bb4, false).is_ok());
        // t^4 - 1 is reducible over F_p.
        let bb4_bad = f_bb
            .append_extension_flat(4, &[bb - 1, 0, 0, 0], Storage::Components)
            .unwrap();
        assert_eq!(
            validate_descriptor(&bb4_bad, false).unwrap_err(),
            IrreducibilityError::ReducibleRelation
        );

        // 4) GF(2^64) Rijndael tower & degree-12 binary extension over GF(4).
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
        assert!(validate_descriptor(&r64, false).is_ok());

        // 5) Wide 256-bit prime p25519 cubic / quadratic check.
        let p25519 = [
            0xFFFF_FFFF_FFFF_FFEDu64,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        let fp = Descriptor::prime(&p25519, 256, 4, PrimePresentation::Residue).unwrap();
        let mut c0 = p25519;
        c0[0] -= 2; // x^2 - 2
        let mut flat = [0u64; 8];
        flat[..4].copy_from_slice(&c0);
        let fp2 = fp
            .append_extension_flat(2, &flat, Storage::Components)
            .unwrap();
        assert_eq!(
            validate_descriptor(&fp2, false).unwrap_err(),
            IrreducibilityError::DescriptorInvalid(DescriptorError::InvalidPrimeLeaf)
        );
        assert!(validate_descriptor(&fp2, true).is_ok());

        // 6) Full 1024-bit prime p = 2^1024 - 105 cubic extension (t^3 - 2 = t^3 + (p - 2)).
        let mut p1024 = [u64::MAX; 16];
        p1024[0] = u64::MAX - 104;
        let f1024 = Descriptor::prime(&p1024, 1024, 16, PrimePresentation::Residue).unwrap();
        let mut c0_1024 = p1024;
        c0_1024[0] -= 2;
        let mut cubic_coeffs = [0u64; 48];
        cubic_coeffs[..16].copy_from_slice(&c0_1024);
        let f1024_3 = f1024
            .append_extension_flat(3, &cubic_coeffs, Storage::Components)
            .unwrap();
        assert!(validate_descriptor(&f1024_3, true).is_ok());
    }
}
