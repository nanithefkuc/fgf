//! Slice-based reference finite field evaluator and map oracle.
//!
//! Operates directly on `&Descriptor` and `&[u64]` / `&mut [u64]` element slices
//! up to the design ceiling (1024-bit prime characteristic, total degree 64,
//! 4096-bit field order, depth <= 8).
//!
//! Element layout in `u64` slices (`words = desc.element_words(node)`):
//! - Characteristic 2: `words == 1`. `elem[0]` is the packed coordinate word
//!   with active bits `0..degree` (unused high bits zero).
//! - Odd characteristic: `words == degree * prime_limbs`. Coordinates `0..degree`
//!   are stored contiguously in descriptor order (innermost / constant-term first),
//!   each occupying `prime_limbs` little-endian `u64` limbs in `0..p`.

use core::cmp::Ordering;
use core::fmt;

use crate::descriptor::{Descriptor, MAX_DEGREE, MAX_NODES, Node, Storage};
use crate::limb::{
    self, MAX_ORDER_LIMBS, MAX_PRIME_LIMBS, MAX_WIDE_LIMBS, add_mod, bit, bit_len, cmp, copy,
    div_rem, from_le_bytes, from_u64, gf2_poly_inv_mod, gf2_poly_mul_mod, gf2_poly_sqr_mod,
    inv_mod, mul_mod, neg_mod, norm_len, prefix, prefix_mut, rem, sub_mod, to_le_bytes,
};

/// Maximum words in one reference element (`total_degree * prime_limbs <= 126`).
pub const MAX_ELEM_WORDS: usize = 128;

/// Scratch capacity in `u64` words for a polynomial over a base (`(2 * D - 1) * base_words <= 251`).
const POLY_SCRATCH_WORDS: usize = 256;

/// Errors returned by [`crate::eval`] functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalError {
    /// Byte slice width differs from the descriptor's `FieldBuffer::BYTES`.
    BufferLengthMismatch {
        /// Expected byte width.
        expected: usize,
        /// Provided byte width.
        actual: usize,
    },
    /// Operation requires `FieldBuffer` (not implemented by `binary::Gf1`).
    NotFieldBuffer,
    /// Element slice length differs from `element_words`.
    ElementLengthMismatch,
    /// Value is outside the valid domain (e.g. `index >= ORDER`, `residue >= p`, or bad level).
    OutOfRange,
    /// Supplied generator image count differs from source level count.
    WrongImageCount {
        /// Expected number of level images.
        expected: usize,
        /// Supplied number of level images.
        actual: usize,
    },
    /// Supplied generator images fail a transported relation.
    InvalidRelation,
    /// Descriptor is not an extension node for component decomposition.
    NotAnExtension,
    /// Slice length for components or coordinates does not match expected degree.
    CountMismatch,
    /// Source and target fields are incompatible for the map operation.
    IncompatibleFields,
    /// Descriptor is structurally invalid or contains an unused node.
    InvalidDescriptor,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NotFieldBuffer => f.write_str("binary::Gf1 has no FieldBuffer byte layout"),
            Self::ElementLengthMismatch => f.write_str("element slice has wrong word count"),
            Self::OutOfRange => f.write_str("value is out of range"),
            Self::WrongImageCount { expected, actual } => {
                write!(
                    f,
                    "wrong generator image count: expected {expected}, got {actual}"
                )
            }
            Self::InvalidRelation => f.write_str("generator image fails transported relation"),
            Self::NotAnExtension => f.write_str("descriptor root is not an extension node"),
            Self::CountMismatch => f.write_str("component or coordinate count mismatch"),
            Self::IncompatibleFields => f.write_str("fields are incompatible for map operation"),
            Self::InvalidDescriptor => f.write_str("invalid field descriptor"),
        }
    }
}

impl core::error::Error for EvalError {}

// ---------------------------------------------------------------------------
// Characteristic-two word layer (`const fn`)
// ---------------------------------------------------------------------------

/// Bitmask for low `bits` bits of a `u64` (`0..=64`).
#[inline]
#[must_use]
pub const fn low_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

/// Applies an 8-bit GF(2)-linear column map: bit `i` of `x` selects `cols[i]`.
#[inline]
#[must_use]
pub const fn apply_basis(cols: [u8; 8], x: u64) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < 8 {
        if ((x >> i) & 1) != 0 {
            acc ^= cols[i] as u64;
        }
        i += 1;
    }
    acc
}

/// Returns the multiplicative identity word of characteristic-two node `index`.
#[must_use]
pub const fn word_one(desc: &Descriptor, index: u8) -> u64 {
    match desc.node(index) {
        Node::Gf1 | Node::Polynomial { .. } => 1,
        Node::Basis { from_base, .. } => apply_basis(*from_base, 1),
        Node::Extension {
            characteristic_is_two: true,
            base,
            ..
        } => word_one(desc, *base),
        _ => panic!("word_one requires a characteristic-two node"),
    }
}

/// Canonicalizes a characteristic-two word at `index` by masking bits `>= degree`.
#[inline]
#[must_use]
pub const fn word_canonical(desc: &Descriptor, index: u8, word: u64) -> u64 {
    word & low_mask(desc.degree_at(index))
}

/// Multiplies two canonical words in characteristic-two node `index`.
#[must_use]
pub const fn word_mul(desc: &Descriptor, index: u8, lhs: u64, rhs: u64) -> u64 {
    match desc.node(index) {
        Node::Gf1 => (lhs & rhs) & 1,
        Node::Polynomial { poly, .. } => gf2_poly_mul_mod(lhs, rhs, *poly),
        Node::Basis {
            base,
            to_base,
            from_base,
            ..
        } => apply_basis(
            *from_base,
            word_mul(
                desc,
                *base,
                apply_basis(*to_base, lhs),
                apply_basis(*to_base, rhs),
            ),
        ),
        Node::Extension {
            base,
            relative_degree,
            base_degree,
            characteristic_is_two: true,
            coefficients,
            ..
        } => {
            let bd = *base_degree as u32;
            let mask = low_mask(bd);
            if *relative_degree == 2 {
                let (x0, x1, y0, y1) = (lhs & mask, lhs >> bd, rhs & mask, rhs >> bd);
                let ac = word_mul(desc, *base, x0, y0);
                let bd_prod = word_mul(desc, *base, x1, y1);
                let mid = word_mul(desc, *base, x0 ^ x1, y0 ^ y1) ^ ac ^ bd_prod;
                let lo = ac ^ word_mul(desc, *base, coefficients[0], bd_prod);
                let hi = mid ^ word_mul(desc, *base, coefficients[1], bd_prod);
                (lo & mask) | ((hi & mask) << bd)
            } else {
                let rel_deg = *relative_degree as usize;
                let mut words = [0u64; 128];
                let mut row = 0usize;
                while row < rel_deg {
                    let xi = (lhs >> (row as u32 * bd)) & mask;
                    if xi != 0 {
                        let mut col = 0usize;
                        while col < rel_deg {
                            let yj = (rhs >> (col as u32 * bd)) & mask;
                            if yj != 0 {
                                words[row + col] ^= word_mul(desc, *base, xi, yj);
                            }
                            col += 1;
                        }
                    }
                    row += 1;
                }
                let mut term = 2 * rel_deg - 2;
                while term >= rel_deg {
                    let top = words[term];
                    if top != 0 {
                        let mut col = 0usize;
                        while col < rel_deg {
                            if coefficients[col] != 0 {
                                words[term - rel_deg + col] ^=
                                    word_mul(desc, *base, top, coefficients[col]);
                            }
                            col += 1;
                        }
                    }
                    term -= 1;
                }
                let mut res = 0u64;
                let mut idx = 0usize;
                while idx < rel_deg {
                    res |= (words[idx] & mask) << (idx as u32 * bd);
                    idx += 1;
                }
                res
            }
        }
        _ => panic!("word_mul requires a characteristic-two node"),
    }
}

/// Squares a canonical word in characteristic-two node `index`.
#[inline]
#[must_use]
pub const fn word_sqr(desc: &Descriptor, index: u8, x: u64) -> u64 {
    match desc.node(index) {
        Node::Gf1 => x & 1,
        Node::Polynomial { poly, .. } => gf2_poly_sqr_mod(x, *poly),
        _ => word_mul(desc, index, x, x),
    }
}

/// Computes `x^exp` in characteristic-two node `index`.
#[must_use]
pub const fn word_pow(desc: &Descriptor, index: u8, mut x: u64, mut exp: u128) -> u64 {
    let mut res = word_one(desc, index);
    while exp > 0 {
        if exp & 1 == 1 {
            res = word_mul(desc, index, res, x);
        }
        exp >>= 1;
        if exp > 0 {
            x = word_sqr(desc, index, x);
        }
    }
    res
}

/// Inverts a canonical word in characteristic-two node `index`, mapping zero to zero.
#[must_use]
pub const fn word_inv(desc: &Descriptor, index: u8, x: u64) -> u64 {
    let x = word_canonical(desc, index, x);
    if x == 0 {
        return 0;
    }
    match desc.node(index) {
        Node::Gf1 => 1,
        Node::Polynomial { poly, .. } => gf2_poly_inv_mod(x, *poly),
        Node::Basis {
            base,
            to_base,
            from_base,
            ..
        } => apply_basis(*from_base, word_inv(desc, *base, apply_basis(*to_base, x))),
        Node::Extension {
            base,
            relative_degree,
            base_degree,
            characteristic_is_two: true,
            coefficients,
            ..
        } => {
            let bd = *base_degree as u32;
            let mask = low_mask(bd);
            if *relative_degree == 2 {
                let (x0, x1) = (x & mask, x >> bd);
                let x0_sq = word_sqr(desc, *base, x0);
                let x1_sq = word_sqr(desc, *base, x1);
                let mid = word_mul(desc, *base, coefficients[1], word_mul(desc, *base, x0, x1));
                let norm = x0_sq ^ mid ^ word_mul(desc, *base, coefficients[0], x1_sq);
                let norm_inv = word_inv(desc, *base, norm);
                let lo = word_mul(
                    desc,
                    *base,
                    x0 ^ word_mul(desc, *base, coefficients[1], x1),
                    norm_inv,
                );
                let hi = word_mul(desc, *base, x1, norm_inv);
                (lo & mask) | ((hi & mask) << bd)
            } else {
                let d = *relative_degree as usize;
                let mut val = [0u64; MAX_ELEM_WORDS];
                let mut inv_out = [0u64; MAX_ELEM_WORDS];
                let mut i = 0usize;
                while i < d {
                    val[i] = (x >> (i as u32 * bd)) & mask;
                    i += 1;
                }
                ext_euclid_inv(desc, index, &mut inv_out, &val);
                let mut res = 0u64;
                let mut i = 0usize;
                while i < d {
                    res |= (inv_out[i] & mask) << (i as u32 * bd);
                    i += 1;
                }
                res
            }
        }
        _ => panic!("word_inv requires a characteristic-two node"),
    }
}

/// Absolute trace `Tr_{F / GF(2)}(x)` in characteristic-two node `index`.
#[must_use]
pub const fn word_trace(desc: &Descriptor, index: u8, x: u64) -> u64 {
    let n = desc.degree_at(index);
    let mut acc = 0u64;
    let mut cur = word_canonical(desc, index, x);
    let mut k = 0u32;
    while k < n {
        acc ^= cur;
        cur = word_sqr(desc, index, cur);
        k += 1;
    }
    acc
}

// ---------------------------------------------------------------------------
// General slice-based scalar arithmetic (`const fn`)
// ---------------------------------------------------------------------------

/// Sets `out` to the additive identity of node `index`.
pub const fn zero(desc: &Descriptor, index: u8, out: &mut [u64]) {
    let w = desc.element_words(index);
    assert!(out.len() >= w, "zero output slice too small");
    crate::limb::zero(out);
}

/// Sets `out` to the multiplicative identity of node `index`.
pub const fn one(desc: &Descriptor, index: u8, out: &mut [u64]) {
    let w = desc.element_words(index);
    assert!(out.len() >= w, "one output slice too small");
    crate::limb::zero(out);
    if desc.is_binary_at(index) {
        out[0] = word_one(desc, index);
    } else {
        out[0] = 1;
    }
}

/// Returns `true` if `a == ZERO` in node `index`.
#[must_use]
pub const fn is_zero(desc: &Descriptor, index: u8, a: &[u64]) -> bool {
    let w = desc.element_words(index);
    assert!(a.len() >= w, "is_zero input slice too small");
    crate::limb::is_zero(prefix(a, w))
}

/// Returns `true` if `a == ONE` in node `index`.
#[must_use]
pub const fn is_one(desc: &Descriptor, index: u8, a: &[u64]) -> bool {
    let w = desc.element_words(index);
    assert!(a.len() >= w, "is_one input slice too small");
    if desc.is_binary_at(index) {
        a[0] == word_one(desc, index)
    } else {
        let mut expected = [0u64; MAX_ELEM_WORDS];
        expected[0] = 1;
        eq(desc, index, a, prefix(&expected, w))
    }
}

/// Returns `true` if canonical elements `a` and `b` are equal in node `index`.
#[must_use]
pub const fn eq(desc: &Descriptor, index: u8, a: &[u64], b: &[u64]) -> bool {
    let w = desc.element_words(index);
    assert!(a.len() >= w && b.len() >= w, "eq slice too small");
    let mut i = 0usize;
    while i < w {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Total numeric presentation ordering (`to_index` order: most-significant coordinate first).
#[must_use]
pub const fn cmp_elements(desc: &Descriptor, index: u8, a: &[u64], b: &[u64]) -> Ordering {
    let w = desc.element_words(index);
    assert!(a.len() >= w && b.len() >= w, "cmp_elements slice too small");
    if desc.is_binary_at(index) {
        if a[0] < b[0] {
            Ordering::Less
        } else if a[0] > b[0] {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    } else {
        let pl = desc.characteristic_at(index).len();
        let deg = desc.degree_at(index) as usize;
        let mut c = deg;
        while c > 0 {
            c -= 1;
            let ca = prefix(a.split_at(c * pl).1, pl);
            let cb = prefix(b.split_at(c * pl).1, pl);
            let ord = cmp(ca, cb);
            if !matches!(ord, Ordering::Equal) {
                return ord;
            }
        }
        Ordering::Equal
    }
}

/// Canonicalizes `raw` into `out` at node `index` (masking bits or reducing mod `p`).
pub const fn canonicalize(desc: &Descriptor, index: u8, out: &mut [u64], raw: &[u64]) {
    let w = desc.element_words(index);
    assert!(
        out.len() >= w && raw.len() >= w,
        "canonicalize slice too small"
    );
    crate::limb::zero(out);
    if desc.is_binary_at(index) {
        out[0] = word_canonical(desc, index, raw[0]);
    } else {
        let ch = desc.characteristic_at(index);
        let pl = ch.len();
        let deg = desc.degree_at(index) as usize;
        let mut c = 0usize;
        while c < deg {
            let src = prefix(raw.split_at(c * pl).1, pl);
            let dst = prefix_mut(out.split_at_mut(c * pl).1, pl);
            rem(dst, src, ch);
            c += 1;
        }
    }
}

/// Computes `out = a + b` in node `index` (over canonical inputs).
pub const fn add(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64], b: &[u64]) {
    let w = desc.element_words(index);
    assert!(
        out.len() >= w && a.len() >= w && b.len() >= w,
        "add slice too small"
    );
    if desc.is_binary_at(index) {
        out[0] = a[0] ^ b[0];
        return;
    }
    let ch = desc.characteristic_at(index);
    let pl = ch.len();
    let deg = desc.degree_at(index) as usize;
    let mut c = 0usize;
    while c < deg {
        let ca = prefix(a.split_at(c * pl).1, pl);
        let cb = prefix(b.split_at(c * pl).1, pl);
        let co = prefix_mut(out.split_at_mut(c * pl).1, pl);
        add_mod(co, ca, cb, ch);
        c += 1;
    }
}

/// Computes `out = a - b` in node `index` (over canonical inputs).
pub const fn sub(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64], b: &[u64]) {
    let w = desc.element_words(index);
    assert!(
        out.len() >= w && a.len() >= w && b.len() >= w,
        "sub slice too small"
    );
    if desc.is_binary_at(index) {
        out[0] = a[0] ^ b[0];
        return;
    }
    let ch = desc.characteristic_at(index);
    let pl = ch.len();
    let deg = desc.degree_at(index) as usize;
    let mut c = 0usize;
    while c < deg {
        let ca = prefix(a.split_at(c * pl).1, pl);
        let cb = prefix(b.split_at(c * pl).1, pl);
        let co = prefix_mut(out.split_at_mut(c * pl).1, pl);
        sub_mod(co, ca, cb, ch);
        c += 1;
    }
}

/// Computes `out = -a` in node `index`.
pub const fn neg(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64]) {
    let w = desc.element_words(index);
    assert!(out.len() >= w && a.len() >= w, "neg slice too small");
    if desc.is_binary_at(index) {
        out[0] = a[0];
        return;
    }
    let ch = desc.characteristic_at(index);
    let pl = ch.len();
    let deg = desc.degree_at(index) as usize;
    let mut c = 0usize;
    while c < deg {
        let ca = prefix(a.split_at(c * pl).1, pl);
        let co = prefix_mut(out.split_at_mut(c * pl).1, pl);
        neg_mod(co, ca, ch);
        c += 1;
    }
}

/// Computes `out = a * b` in node `index`.
pub const fn mul(desc: &Descriptor, index: u8, out: &mut [u64], lhs: &[u64], rhs: &[u64]) {
    let width = desc.element_words(index);
    assert!(
        out.len() >= width && lhs.len() >= width && rhs.len() >= width,
        "mul slice too small"
    );
    if desc.is_binary_at(index) {
        out[0] = word_mul(desc, index, lhs[0], rhs[0]);
        return;
    }
    match desc.node(index) {
        Node::Prime {
            modulus,
            modulus_limbs,
            ..
        } => {
            let mod_slice = prefix(modulus, *modulus_limbs as usize);
            mul_mod(
                prefix_mut(out, width),
                prefix(lhs, width),
                prefix(rhs, width),
                mod_slice,
            );
        }
        Node::Extension {
            base,
            relative_degree,
            base_words,
            coefficients,
            ..
        } => {
            let rel_deg = *relative_degree as usize;
            let bw = *base_words as usize;
            let mut wide = [0u64; POLY_SCRATCH_WORDS];
            let mut prod = [0u64; MAX_ELEM_WORDS];
            let mut sum = [0u64; MAX_ELEM_WORDS];
            let mut row = 0usize;
            while row < rel_deg {
                let ai = prefix(lhs.split_at(row * bw).1, bw);
                if !crate::limb::is_zero(ai) {
                    let mut col = 0usize;
                    while col < rel_deg {
                        let bj = prefix(rhs.split_at(col * bw).1, bw);
                        if !crate::limb::is_zero(bj) {
                            mul(desc, *base, prefix_mut(&mut prod, bw), ai, bj);
                            let slot = prefix(wide.split_at((row + col) * bw).1, bw);
                            add(
                                desc,
                                *base,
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
            let mut term = 2 * rel_deg - 2;
            while term >= rel_deg {
                let slot = prefix(wide.split_at(term * bw).1, bw);
                if !crate::limb::is_zero(slot) {
                    copy(prefix_mut(&mut top, bw), slot);
                    let mut col = 0usize;
                    while col < rel_deg {
                        let cj = prefix(coefficients.split_at(col * bw).1, bw);
                        if !crate::limb::is_zero(cj) {
                            mul(desc, *base, prefix_mut(&mut prod, bw), prefix(&top, bw), cj);
                            let target = prefix(wide.split_at((term - rel_deg + col) * bw).1, bw);
                            sub(
                                desc,
                                *base,
                                prefix_mut(&mut sum, bw),
                                target,
                                prefix(&prod, bw),
                            );
                            copy(
                                prefix_mut(wide.split_at_mut((term - rel_deg + col) * bw).1, bw),
                                prefix(&sum, bw),
                            );
                        }
                        col += 1;
                    }
                }
                term -= 1;
            }
            copy(prefix_mut(out, width), prefix(&wide, width));
        }
        _ => panic!("invalid odd node in mul"),
    }
}

/// Computes `out = a^2` in node `index`.
#[inline]
pub const fn square(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64]) {
    if desc.is_binary_at(index) {
        let w = desc.element_words(index);
        assert!(out.len() >= w && a.len() >= w, "square slice too small");
        out[0] = word_sqr(desc, index, a[0]);
    } else {
        mul(desc, index, out, a, a);
    }
}

/// Computes `out = a^{-1}` in node `index`, mapping zero to zero.
pub const fn inv(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64]) {
    let w = desc.element_words(index);
    assert!(out.len() >= w && a.len() >= w, "inv slice too small");
    if desc.is_binary_at(index) {
        out[0] = word_inv(desc, index, a[0]);
        return;
    }
    if is_zero(desc, index, a) {
        crate::limb::zero(prefix_mut(out, w));
        return;
    }
    match desc.node(index) {
        Node::Prime {
            modulus,
            modulus_limbs,
            ..
        } => {
            let m = prefix(modulus, *modulus_limbs as usize);
            let _ = inv_mod(prefix_mut(out, w), prefix(a, w), m);
        }
        Node::Extension {
            base,
            relative_degree: 2,
            base_words,
            coefficients,
            ..
        } => {
            // Conjugate-norm formula: (a0 + a1*t)^-1 = ((a0 - c1*a1) - a1*t) / (a0^2 - c1*a0*a1 + c0*a1^2).
            let bw = *base_words as usize;
            let a0 = prefix(a, bw);
            let a1 = prefix(a.split_at(bw).1, bw);
            let c0 = prefix(coefficients, bw);
            let c1 = prefix(coefficients.split_at(bw).1, bw);

            let mut t1 = [0u64; MAX_ELEM_WORDS];
            let mut t2 = [0u64; MAX_ELEM_WORDS];
            let mut t3 = [0u64; MAX_ELEM_WORDS];
            let mut norm = [0u64; MAX_ELEM_WORDS];
            let mut norm_inv = [0u64; MAX_ELEM_WORDS];

            mul(desc, *base, prefix_mut(&mut t1, bw), a0, a0);
            mul(desc, *base, prefix_mut(&mut t2, bw), a0, a1);
            mul(desc, *base, prefix_mut(&mut t3, bw), c1, prefix(&t2, bw));
            sub(
                desc,
                *base,
                prefix_mut(&mut norm, bw),
                prefix(&t1, bw),
                prefix(&t3, bw),
            );
            mul(desc, *base, prefix_mut(&mut t1, bw), a1, a1);
            mul(desc, *base, prefix_mut(&mut t2, bw), c0, prefix(&t1, bw));
            add(
                desc,
                *base,
                prefix_mut(&mut t3, bw),
                prefix(&norm, bw),
                prefix(&t2, bw),
            );

            inv(desc, *base, prefix_mut(&mut norm_inv, bw), prefix(&t3, bw));

            // Numerator real: a0 - c1*a1
            mul(desc, *base, prefix_mut(&mut t1, bw), c1, a1);
            sub(desc, *base, prefix_mut(&mut t2, bw), a0, prefix(&t1, bw));
            mul(
                desc,
                *base,
                prefix_mut(out, bw),
                prefix(&t2, bw),
                prefix(&norm_inv, bw),
            );

            // Numerator imag: -a1
            neg(desc, *base, prefix_mut(&mut t1, bw), a1);
            mul(
                desc,
                *base,
                prefix_mut(out.split_at_mut(bw).1, bw),
                prefix(&t1, bw),
                prefix(&norm_inv, bw),
            );
        }
        Node::Extension { .. } => {
            ext_euclid_inv(desc, index, out, a);
        }
        _ => panic!("invalid node in inv"),
    }
}

/// Degree of packed base polynomial in `poly` scanning from `from` down, or `-1` if zero.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
const fn poly_deg(desc: &Descriptor, base: u8, poly: &[u64], bw: usize, from: usize) -> isize {
    let mut i = from as isize;
    while i >= 0 {
        let block = prefix(poly.split_at((i as usize) * bw).1, bw);
        if !is_zero(desc, base, block) {
            return i;
        }
        i -= 1;
    }
    -1
}

#[allow(clippy::cast_sign_loss)]
const fn ext_poly_div_rem(
    desc: &Descriptor,
    base: u8,
    rel_deg: usize,
    dividend: &[u64],
    divisor: &[u64],
    quot: &mut [u64],
    rem_poly: &mut [u64],
) {
    let bw = desc.element_words(base);
    let mut lead_inv = [0u64; MAX_ELEM_WORDS];
    let mut factor = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut diff = [0u64; MAX_ELEM_WORDS];

    copy(
        prefix_mut(rem_poly, (rel_deg + 1) * bw),
        prefix(dividend, (rel_deg + 1) * bw),
    );
    crate::limb::zero(prefix_mut(quot, (rel_deg + 1) * bw));
    let deg1 = poly_deg(desc, base, divisor, bw, rel_deg) as usize;
    inv(
        desc,
        base,
        prefix_mut(&mut lead_inv, bw),
        prefix(divisor.split_at(deg1 * bw).1, bw),
    );
    let mut cur = poly_deg(desc, base, rem_poly, bw, rel_deg);
    while cur >= deg1.cast_signed() {
        let ci = cur as usize;
        let shift = ci - deg1;
        mul(
            desc,
            base,
            prefix_mut(&mut factor, bw),
            prefix(rem_poly.split_at(ci * bw).1, bw),
            prefix(&lead_inv, bw),
        );
        copy(
            prefix_mut(quot.split_at_mut(shift * bw).1, bw),
            prefix(&factor, bw),
        );
        let mut col = 0usize;
        while col <= deg1 {
            mul(
                desc,
                base,
                prefix_mut(&mut prod, bw),
                prefix(&factor, bw),
                prefix(divisor.split_at(col * bw).1, bw),
            );
            let target = prefix(rem_poly.split_at((shift + col) * bw).1, bw);
            sub(
                desc,
                base,
                prefix_mut(&mut diff, bw),
                target,
                prefix(&prod, bw),
            );
            copy(
                prefix_mut(rem_poly.split_at_mut((shift + col) * bw).1, bw),
                prefix(&diff, bw),
            );
            col += 1;
        }
        cur = if ci == 0 {
            -1
        } else {
            poly_deg(desc, base, rem_poly, bw, ci - 1)
        };
    }
}

#[allow(clippy::cast_sign_loss)]
const fn ext_poly_sub_mul(
    desc: &Descriptor,
    base: u8,
    rel_deg: usize,
    s0: &[u64],
    quot: &[u64],
    s1: &[u64],
    next_s: &mut [u64],
) {
    let bw = desc.element_words(base);
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut diff = [0u64; MAX_ELEM_WORDS];
    let mut sum = [0u64; MAX_ELEM_WORDS];

    crate::limb::zero(prefix_mut(next_s, (rel_deg + 1) * bw));
    let q_deg = poly_deg(desc, base, quot, bw, rel_deg);
    let s1_deg = poly_deg(desc, base, s1, bw, rel_deg);
    if q_deg >= 0 && s1_deg >= 0 {
        let mut row = 0usize;
        while row <= q_deg as usize {
            let qi = prefix(quot.split_at(row * bw).1, bw);
            if !is_zero(desc, base, qi) {
                let mut col = 0usize;
                while col <= s1_deg as usize {
                    let s1j = prefix(s1.split_at(col * bw).1, bw);
                    if !is_zero(desc, base, s1j) {
                        mul(desc, base, prefix_mut(&mut prod, bw), qi, s1j);
                        let slot = prefix(next_s.split_at((row + col) * bw).1, bw);
                        add(
                            desc,
                            base,
                            prefix_mut(&mut sum, bw),
                            slot,
                            prefix(&prod, bw),
                        );
                        copy(
                            prefix_mut(next_s.split_at_mut((row + col) * bw).1, bw),
                            prefix(&sum, bw),
                        );
                    }
                    col += 1;
                }
            }
            row += 1;
        }
    }
    let mut idx = 0usize;
    while idx < rel_deg {
        let s0i = prefix(s0.split_at(idx * bw).1, bw);
        let p_i = prefix(next_s.split_at(idx * bw).1, bw);
        sub(desc, base, prefix_mut(&mut diff, bw), s0i, p_i);
        copy(
            prefix_mut(next_s.split_at_mut(idx * bw).1, bw),
            prefix(&diff, bw),
        );
        idx += 1;
    }
}

/// Extended Euclidean polynomial inverse over an extension node's base field.
const fn ext_euclid_inv(desc: &Descriptor, index: u8, out: &mut [u64], elem: &[u64]) {
    let (base, rel_deg, bw, coefficients) = match desc.node(index) {
        Node::Extension {
            base,
            relative_degree,
            base_words,
            coefficients,
            ..
        } => (
            *base,
            *relative_degree as usize,
            *base_words as usize,
            coefficients,
        ),
        _ => panic!("ext_euclid_inv requires Extension node"),
    };
    let mut r0 = [0u64; POLY_SCRATCH_WORDS];
    let mut r1 = [0u64; POLY_SCRATCH_WORDS];
    let mut s0 = [0u64; POLY_SCRATCH_WORDS];
    let mut s1 = [0u64; POLY_SCRATCH_WORDS];
    let mut quot = [0u64; POLY_SCRATCH_WORDS];
    let mut rem_poly = [0u64; POLY_SCRATCH_WORDS];
    let mut next_s = [0u64; POLY_SCRATCH_WORDS];

    copy(
        prefix_mut(&mut r0, rel_deg * bw),
        prefix(coefficients, rel_deg * bw),
    );
    one(desc, base, prefix_mut(r0.split_at_mut(rel_deg * bw).1, bw));
    copy(
        prefix_mut(&mut r1, rel_deg * bw),
        prefix(elem, rel_deg * bw),
    );
    one(desc, base, prefix_mut(&mut s1, bw));

    while poly_deg(desc, base, &r1, bw, rel_deg) >= 0 {
        ext_poly_div_rem(desc, base, rel_deg, &r0, &r1, &mut quot, &mut rem_poly);
        ext_poly_sub_mul(desc, base, rel_deg, &s0, &quot, &s1, &mut next_s);

        copy(
            prefix_mut(&mut r0, (rel_deg + 1) * bw),
            prefix(&r1, (rel_deg + 1) * bw),
        );
        copy(
            prefix_mut(&mut r1, (rel_deg + 1) * bw),
            prefix(&rem_poly, (rel_deg + 1) * bw),
        );
        copy(prefix_mut(&mut s0, rel_deg * bw), prefix(&s1, rel_deg * bw));
        copy(
            prefix_mut(&mut s1, rel_deg * bw),
            prefix(&next_s, rel_deg * bw),
        );
    }

    let mut gcd_inv = [0u64; MAX_ELEM_WORDS];
    inv(desc, base, prefix_mut(&mut gcd_inv, bw), prefix(&r0, bw));
    let mut idx = 0usize;
    while idx < rel_deg {
        mul(
            desc,
            base,
            prefix_mut(out.split_at_mut(idx * bw).1, bw),
            prefix(s0.split_at(idx * bw).1, bw),
            prefix(&gcd_inv, bw),
        );
        idx += 1;
    }
}

/// Computes `out = a / b` in node `index` (`x / 0 == 0`).
pub const fn div(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64], b: &[u64]) {
    let w = desc.element_words(index);
    if is_zero(desc, index, b) {
        zero(desc, index, out);
        return;
    }
    let mut b_inv = [0u64; MAX_ELEM_WORDS];
    inv(desc, index, prefix_mut(&mut b_inv, w), b);
    mul(desc, index, out, a, prefix(&b_inv, w));
}

/// Computes `out = a^exp` in node `index` (`0^0 == ONE`).
pub const fn pow(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64], exp: &[u64]) {
    let w = desc.element_words(index);
    assert!(out.len() >= w && a.len() >= w, "pow slice too small");
    if desc.is_binary_at(index) {
        let Some(e) = crate::limb::to_u128(exp) else {
            panic!("binary pow exponent exceeds u128");
        };
        crate::limb::zero(out);
        out[0] = word_pow(desc, index, a[0], e);
        return;
    }
    let bits = bit_len(exp);
    if bits == 0 {
        one(desc, index, out);
        return;
    }
    let mut acc = [0u64; MAX_ELEM_WORDS];
    let mut tmp = [0u64; MAX_ELEM_WORDS];
    copy(prefix_mut(&mut acc, w), prefix(a, w));
    let mut b = bits - 1;
    while b > 0 {
        b -= 1;
        square(desc, index, prefix_mut(&mut tmp, w), prefix(&acc, w));
        if bit(exp, b) {
            mul(desc, index, prefix_mut(&mut acc, w), prefix(&tmp, w), a);
        } else {
            copy(prefix_mut(&mut acc, w), prefix(&tmp, w));
        }
    }
    copy(prefix_mut(out, w), prefix(&acc, w));
}

/// Computes `out = a^exp` for `u128` exponent in node `index`.
pub const fn pow_u128(desc: &Descriptor, index: u8, out: &mut [u64], a: &[u64], exp: u128) {
    let limbs = [exp as u64, (exp >> 64) as u64];
    pow(desc, index, out, a, &limbs);
}

// ---------------------------------------------------------------------------
// Frobenius, Trace, Norm, Residues, Indices, Encoding
// ---------------------------------------------------------------------------

/// Computes the absolute Frobenius `out = a^p` in `desc`.
pub fn frobenius(desc: &Descriptor, out: &mut [u64], a: &[u64]) {
    let root = desc.root_index();
    let deg = desc.degree();
    if deg == 1 {
        let w = desc.element_words(root);
        copy(prefix_mut(out, w), prefix(a, w));
    } else if desc.is_binary() {
        square(desc, root, out, a);
    } else {
        pow(desc, root, out, a, desc.characteristic());
    }
}

/// Computes the absolute trace `Tr_{F / F_p}(a)` into `out_residue` (`prime_limbs` words).
pub fn trace(desc: &Descriptor, out_residue: &mut [u64], a: &[u64]) {
    let root = desc.root_index();
    let w = desc.element_words(root);
    let deg = desc.degree();
    let mut sum = [0u64; MAX_ELEM_WORDS];
    let mut cur = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];
    let mut tmp = [0u64; MAX_ELEM_WORDS];
    copy(&mut sum[..w], &a[..w]);
    copy(&mut cur[..w], &a[..w]);
    for _ in 1..deg {
        frobenius(desc, &mut next[..w], &cur[..w]);
        add(desc, root, &mut tmp[..w], &sum[..w], &next[..w]);
        sum[..w].copy_from_slice(&tmp[..w]);
        cur[..w].copy_from_slice(&next[..w]);
    }
    let ok = to_residue(desc, out_residue, &sum[..w]);
    assert!(ok, "absolute trace must lie in the prime subfield");
}

/// Computes the absolute norm `N_{F / F_p}(a)` into `out_residue` (`prime_limbs` words).
pub fn norm(desc: &Descriptor, out_residue: &mut [u64], a: &[u64]) {
    let root = desc.root_index();
    let w = desc.element_words(root);
    let deg = desc.degree();
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut cur = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];
    let mut tmp = [0u64; MAX_ELEM_WORDS];
    copy(&mut prod[..w], &a[..w]);
    copy(&mut cur[..w], &a[..w]);
    for _ in 1..deg {
        frobenius(desc, &mut next[..w], &cur[..w]);
        mul(desc, root, &mut tmp[..w], &prod[..w], &next[..w]);
        prod[..w].copy_from_slice(&tmp[..w]);
        cur[..w].copy_from_slice(&next[..w]);
    }
    let ok = to_residue(desc, out_residue, &prod[..w]);
    assert!(ok, "absolute norm must lie in the prime subfield");
}

/// Converts a prime residue `< p` into a field element (`residue * ONE`).
///
/// Returns `false` if `residue >= p`.
pub const fn from_residue(desc: &Descriptor, out: &mut [u64], residue: &[u64]) -> bool {
    let ch = desc.characteristic();
    if !matches!(cmp(residue, ch), Ordering::Less) {
        return false;
    }
    let root = desc.root_index();
    let w = desc.element_words(root);
    assert!(out.len() >= w, "from_residue output slice too small");
    crate::limb::zero(out);
    if desc.is_binary() {
        if !crate::limb::is_zero(residue) {
            out[0] = word_one(desc, root);
        }
    } else {
        let pl = ch.len();
        copy(prefix_mut(out, pl), residue);
    }
    true
}

/// Extracts the prime residue if `a` lies in the prime subfield (`a == c * ONE`).
pub const fn to_residue(desc: &Descriptor, out_residue: &mut [u64], a: &[u64]) -> bool {
    let root = desc.root_index();
    let w = desc.element_words(root);
    assert!(a.len() >= w, "to_residue input slice too small");
    let ch = desc.characteristic();
    let pl = ch.len();
    assert!(out_residue.len() >= pl, "to_residue output slice too small");
    crate::limb::zero(out_residue);
    if desc.is_binary() {
        let one_word = word_one(desc, root);
        if a[0] == 0 {
            true
        } else if a[0] == one_word {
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

/// Reduces arbitrary `nat` modulo the characteristic and lifts `(nat mod p) * ONE` into `out`.
pub const fn from_nat_mod_char(desc: &Descriptor, out: &mut [u64], nat: &[u64]) {
    let ch = desc.characteristic();
    let mut r = [0u64; MAX_PRIME_LIMBS];
    rem(prefix_mut(&mut r, ch.len()), nat, ch);
    let _ = from_residue(desc, out, prefix(&r, ch.len()));
}

/// Decodes a presentation index in `0..ORDER` into canonical element `out`.
///
/// # Errors
/// Returns [`EvalError::OutOfRange`] if `index >= ORDER`.
pub fn from_index(desc: &Descriptor, out: &mut [u64], index: &[u64]) -> Result<(), EvalError> {
    let root = desc.root_index();
    let w = desc.element_words(root);
    if out.len() < w {
        return Err(EvalError::ElementLengthMismatch);
    }
    crate::limb::zero(&mut out[..w]);
    let deg = desc.degree();
    if desc.is_binary() {
        let n = norm_len(index);
        if n > 1 {
            return Err(EvalError::OutOfRange);
        }
        let word = if n == 0 { 0 } else { index[0] };
        if deg < 64 && (word >> deg) != 0 {
            return Err(EvalError::OutOfRange);
        }
        out[0] = word;
        return Ok(());
    }

    let ch = desc.characteristic();
    let pl = ch.len();
    let mut rest = [0u64; MAX_ORDER_LIMBS + 1];
    let ni = norm_len(index);
    if ni > MAX_ORDER_LIMBS {
        return Err(EvalError::OutOfRange);
    }
    copy(&mut rest[..ni], &index[..ni]);
    let mut q = [0u64; MAX_ORDER_LIMBS + 1];
    let mut r = [0u64; MAX_PRIME_LIMBS];
    for c in 0..(deg as usize) {
        let nr = norm_len(&rest);
        div_rem(&mut q[..nr.max(1)], &mut r[..pl], &rest[..nr], ch);
        out[c * pl..(c + 1) * pl].copy_from_slice(&r[..pl]);
        rest.copy_from_slice(&q);
        q.fill(0);
    }
    if !crate::limb::is_zero(&rest) {
        return Err(EvalError::OutOfRange);
    }
    Ok(())
}

/// Computes the presentation index `sum_i d_i * p^i` of `a` into `out_index`.
pub fn to_index(desc: &Descriptor, out_index: &mut [u64], a: &[u64]) {
    let root = desc.root_index();
    let w = desc.element_words(root);
    assert!(a.len() >= w, "to_index input slice too small");
    crate::limb::zero(out_index);
    if desc.is_binary() {
        from_u64(out_index, a[0]);
        return;
    }
    let ch = desc.characteristic();
    let pl = ch.len();
    let deg = desc.degree() as usize;
    let mut wide = [0u64; MAX_WIDE_LIMBS];
    let mut acc = [0u64; MAX_ORDER_LIMBS];
    for c in (0..deg).rev() {
        let na = norm_len(&acc);
        limb::mul(&mut wide[..na + pl], &acc[..na], ch);
        let nw = norm_len(&wide[..na + pl]);
        let coord = &a[c * pl..(c + 1) * pl];
        let mut next = [0u64; MAX_ORDER_LIMBS + 1];
        let nmax = nw.max(pl);
        let _ = crate::limb::add(&mut next[..=nmax], &wide[..nw], coord);
        let nn = norm_len(&next);
        assert!(nn <= out_index.len(), "to_index output slice too small");
        copy(&mut acc[..nn], &next[..nn]);
        wide.fill(0);
    }
    copy(out_index, &acc);
}

/// Decodes a stable little-endian byte buffer into canonical element `out`.
///
/// # Errors
/// Returns [`EvalError::NotFieldBuffer`] on `binary::Gf1` or [`EvalError::BufferLengthMismatch`] on bad width.
pub fn decode(desc: &Descriptor, out: &mut [u64], bytes: &[u8]) -> Result<(), EvalError> {
    decode_at(desc, desc.root_index(), out, bytes)
}

fn decode_at(desc: &Descriptor, node: u8, out: &mut [u64], bytes: &[u8]) -> Result<(), EvalError> {
    let expected = desc
        .buffer_bytes_at(node)
        .ok_or(EvalError::NotFieldBuffer)?;
    if bytes.len() != expected {
        return Err(EvalError::BufferLengthMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let w = desc.element_words(node);
    if out.len() < w {
        return Err(EvalError::ElementLengthMismatch);
    }
    crate::limb::zero(&mut out[..w]);

    match desc.node(node) {
        Node::Gf1 => Err(EvalError::NotFieldBuffer),
        Node::Prime {
            modulus,
            modulus_limbs,
            ..
        } => {
            let mut raw = [0u64; MAX_PRIME_LIMBS];
            if !from_le_bytes(&mut raw, bytes) {
                return Err(EvalError::OutOfRange);
            }
            let m = &modulus[..(*modulus_limbs as usize)];
            rem(&mut out[..w], &raw, m);
            Ok(())
        }
        Node::Polynomial { degree, .. } => {
            let mut tmp = [0u64; 1];
            let _ = from_le_bytes(&mut tmp, bytes);
            out[0] = tmp[0] & low_mask(*degree as u32);
            Ok(())
        }
        Node::Basis { .. } => {
            let mut tmp = [0u64; 1];
            let _ = from_le_bytes(&mut tmp, bytes);
            out[0] = tmp[0] & low_mask(desc.degree_at(node));
            Ok(())
        }
        Node::Extension {
            base,
            relative_degree,
            total_degree,
            base_degree,
            base_words,
            storage,
            ..
        } => match storage {
            Storage::Packed { .. } => {
                let mut tmp = [0u64; 1];
                let _ = from_le_bytes(&mut tmp, bytes);
                out[0] = tmp[0] & low_mask(*total_degree as u32);
                Ok(())
            }
            Storage::Components => {
                if matches!(desc.node(*base), Node::Gf1) {
                    let mut tmp = [0u64; 1];
                    let _ = from_le_bytes(&mut tmp, bytes);
                    out[0] = tmp[0] & low_mask(*relative_degree as u32);
                    return Ok(());
                }
                let base_bytes = desc
                    .buffer_bytes_at(*base)
                    .ok_or(EvalError::NotFieldBuffer)?;
                let bw = *base_words as usize;
                let bd = *base_degree as u32;
                let mut comp = [0u64; MAX_ELEM_WORDS];
                let is_bin = desc.is_binary_at(node);
                for i in 0..(*relative_degree as usize) {
                    decode_at(
                        desc,
                        *base,
                        &mut comp[..bw],
                        &bytes[i * base_bytes..(i + 1) * base_bytes],
                    )?;
                    if is_bin {
                        out[0] |= (comp[0] & low_mask(bd)) << (i as u32 * bd);
                    } else {
                        out[i * bw..(i + 1) * bw].copy_from_slice(&comp[..bw]);
                    }
                }
                Ok(())
            }
        },
        Node::Unused => Err(EvalError::InvalidDescriptor),
    }
}

/// Encodes canonical element `a` into a stable little-endian byte buffer.
///
/// # Errors
/// Returns [`EvalError::NotFieldBuffer`] on `binary::Gf1` or [`EvalError::BufferLengthMismatch`] on bad width.
pub fn encode(desc: &Descriptor, out_bytes: &mut [u8], a: &[u64]) -> Result<(), EvalError> {
    encode_at(desc, desc.root_index(), out_bytes, a)
}

fn encode_at(
    desc: &Descriptor,
    node: u8,
    out_bytes: &mut [u8],
    a: &[u64],
) -> Result<(), EvalError> {
    let expected = desc
        .buffer_bytes_at(node)
        .ok_or(EvalError::NotFieldBuffer)?;
    if out_bytes.len() != expected {
        return Err(EvalError::BufferLengthMismatch {
            expected,
            actual: out_bytes.len(),
        });
    }
    let w = desc.element_words(node);
    if a.len() < w {
        return Err(EvalError::ElementLengthMismatch);
    }
    match desc.node(node) {
        Node::Gf1 => Err(EvalError::NotFieldBuffer),
        Node::Prime { .. } => {
            if !to_le_bytes(out_bytes, &a[..w]) {
                return Err(EvalError::OutOfRange);
            }
            Ok(())
        }
        Node::Polynomial { degree, .. } => {
            let masked = [a[0] & low_mask(*degree as u32)];
            let _ = to_le_bytes(out_bytes, &masked);
            Ok(())
        }
        Node::Basis { .. } => {
            let masked = [a[0] & low_mask(desc.degree_at(node))];
            let _ = to_le_bytes(out_bytes, &masked);
            Ok(())
        }
        Node::Extension {
            base,
            relative_degree,
            total_degree,
            base_degree,
            base_words,
            storage,
            ..
        } => match storage {
            Storage::Packed { .. } => {
                let masked = [a[0] & low_mask(*total_degree as u32)];
                let _ = to_le_bytes(out_bytes, &masked);
                Ok(())
            }
            Storage::Components => {
                if matches!(desc.node(*base), Node::Gf1) {
                    let masked = [a[0] & low_mask(*relative_degree as u32)];
                    let _ = to_le_bytes(out_bytes, &masked);
                    return Ok(());
                }
                let base_bytes = desc
                    .buffer_bytes_at(*base)
                    .ok_or(EvalError::NotFieldBuffer)?;
                let bw = *base_words as usize;
                let bd = *base_degree as u32;
                let is_bin = desc.is_binary_at(node);
                for i in 0..(*relative_degree as usize) {
                    let chunk = &mut out_bytes[i * base_bytes..(i + 1) * base_bytes];
                    if is_bin {
                        let c = [(a[0] >> (i as u32 * bd)) & low_mask(bd)];
                        encode_at(desc, *base, chunk, &c)?;
                    } else {
                        encode_at(desc, *base, chunk, &a[i * bw..(i + 1) * bw])?;
                    }
                }
                Ok(())
            }
        },
        Node::Unused => Err(EvalError::InvalidDescriptor),
    }
}

/// Assembles an extension element from `D` flattened base components (constant term first).
///
/// # Errors
/// Returns [`EvalError::NotAnExtension`] or [`EvalError::CountMismatch`].
pub fn from_components(
    desc: &Descriptor,
    out: &mut [u64],
    components_flat: &[u64],
) -> Result<(), EvalError> {
    let root = desc.root_index();
    let (base, d, bw, bd) = match desc.node(root) {
        Node::Extension {
            base,
            relative_degree,
            base_words,
            base_degree,
            ..
        } => (
            *base,
            *relative_degree as usize,
            *base_words as usize,
            *base_degree as u32,
        ),
        _ => return Err(EvalError::NotAnExtension),
    };
    if components_flat.len() != d * bw {
        return Err(EvalError::CountMismatch);
    }
    let w = desc.element_words(root);
    if out.len() < w {
        return Err(EvalError::ElementLengthMismatch);
    }
    crate::limb::zero(&mut out[..w]);
    let mut comp = [0u64; MAX_ELEM_WORDS];
    for i in 0..d {
        canonicalize(
            desc,
            base,
            &mut comp[..bw],
            &components_flat[i * bw..(i + 1) * bw],
        );
        if desc.is_binary() {
            out[0] |= (comp[0] & low_mask(bd)) << (i as u32 * bd);
        } else {
            out[i * bw..(i + 1) * bw].copy_from_slice(&comp[..bw]);
        }
    }
    Ok(())
}

/// Splits an extension element into `D` flattened base components (constant term first).
///
/// # Errors
/// Returns [`EvalError::NotAnExtension`] or [`EvalError::CountMismatch`].
pub fn to_components(
    desc: &Descriptor,
    a: &[u64],
    out_components_flat: &mut [u64],
) -> Result<(), EvalError> {
    let root = desc.root_index();
    let (d, bw, bd) = match desc.node(root) {
        Node::Extension {
            relative_degree,
            base_words,
            base_degree,
            ..
        } => (
            *relative_degree as usize,
            *base_words as usize,
            *base_degree as u32,
        ),
        _ => return Err(EvalError::NotAnExtension),
    };
    let w = desc.element_words(root);
    if a.len() < w {
        return Err(EvalError::ElementLengthMismatch);
    }
    if out_components_flat.len() != d * bw {
        return Err(EvalError::CountMismatch);
    }
    if desc.is_binary() {
        let mask = low_mask(bd);
        for (i, slot) in out_components_flat.iter_mut().enumerate().take(d) {
            *slot = (a[0] >> (i as u32 * bd)) & mask;
        }
    } else {
        out_components_flat.copy_from_slice(&a[..d * bw]);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Maps, restriction, binary reference ladder, and normative coordinates
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum LevelKind {
    Extension,
    Polynomial,
    Basis,
}

#[derive(Clone, Copy)]
struct Level {
    kind: LevelKind,
    node: u8,
    base: Option<u8>,
    base_degree: usize,
    relative_degree: usize,
    span_offset: usize,
    span_len: usize,
}

fn collect_levels_rec(
    desc: &Descriptor,
    root: u8,
    offset: usize,
    out: &mut [Level; MAX_NODES],
    count: &mut usize,
) {
    match desc.node(root) {
        Node::Unused | Node::Gf1 | Node::Prime { .. } => {}
        Node::Polynomial { degree, .. } => {
            out[*count] = Level {
                kind: LevelKind::Polynomial,
                node: root,
                base: None,
                base_degree: 1,
                relative_degree: *degree as usize,
                span_offset: offset,
                span_len: *degree as usize,
            };
            *count += 1;
        }
        Node::Basis { base, .. } => {
            let deg = desc.degree_at(*base) as usize;
            out[*count] = Level {
                kind: LevelKind::Basis,
                node: root,
                base: None,
                base_degree: 1,
                relative_degree: deg,
                span_offset: offset,
                span_len: deg,
            };
            *count += 1;
        }
        Node::Extension {
            base,
            base_degree,
            relative_degree,
            ..
        } => {
            collect_levels_rec(desc, *base, offset, out, count);
            let bd = *base_degree as usize;
            let rel = *relative_degree as usize;
            out[*count] = Level {
                kind: LevelKind::Extension,
                node: root,
                base: Some(*base),
                base_degree: bd,
                relative_degree: rel,
                span_offset: offset,
                span_len: bd * rel,
            };
            *count += 1;
        }
    }
}

fn collect_levels(desc: &Descriptor) -> ([Level; MAX_NODES], usize) {
    let dummy = Level {
        kind: LevelKind::Extension,
        node: u8::MAX,
        base: None,
        base_degree: 0,
        relative_degree: 0,
        span_offset: 0,
        span_len: 0,
    };
    let mut out = [dummy; MAX_NODES];
    let mut count = 0usize;
    collect_levels_rec(desc, desc.root_index(), 0, &mut out, &mut count);
    (out, count)
}

/// Returns the number of generator levels of `desc` (`0` at degree 1).
#[must_use]
pub fn level_count(desc: &Descriptor) -> usize {
    collect_levels(desc).1
}

/// Computes the `level`-th source generator of `desc` (prime field upward) into `out`.
///
/// # Errors
/// Returns [`EvalError::OutOfRange`] if `level >= level_count(desc)`.
pub fn source_generator(desc: &Descriptor, level: usize, out: &mut [u64]) -> Result<(), EvalError> {
    let (levels, count) = collect_levels(desc);
    if level >= count {
        return Err(EvalError::OutOfRange);
    }
    let root = desc.root_index();
    let w = desc.element_words(root);
    if out.len() < w {
        return Err(EvalError::ElementLengthMismatch);
    }
    let deg = desc.degree() as usize;
    let pl = desc.prime_limbs();
    let mut flat = [0u64; MAX_ELEM_WORDS];
    level_generator_prime_coords(desc, &levels[level], &mut flat[..deg * pl]);
    pack_prime_coords_into(desc, root, &flat[..deg * pl], out);
    Ok(())
}

fn one_prime_coords(desc: &Descriptor, node: u8, out: &mut [u64]) {
    let pl = desc.prime_limbs();
    let deg = desc.degree_at(node) as usize;
    out[..deg * pl].fill(0);
    if desc.is_binary_at(node) {
        let w = word_one(desc, node);
        for (i, slot) in out.iter_mut().enumerate().take(deg) {
            *slot = (w >> i) & 1;
        }
    } else {
        out[0] = 1;
    }
}

fn level_generator_prime_coords(desc: &Descriptor, level: &Level, out: &mut [u64]) {
    out.fill(0);
    let pl = desc.prime_limbs();
    match level.kind {
        LevelKind::Polynomial => {
            out[(level.span_offset + 1) * pl] = 1;
        }
        LevelKind::Basis => {
            let Node::Basis { from_base, .. } = desc.node(level.node) else {
                unreachable!();
            };
            let word = apply_basis(*from_base, 2);
            for i in 0..level.span_len {
                out[level.span_offset + i] = (word >> i) & 1;
            }
        }
        LevelKind::Extension => {
            let base = level.base.expect("extension has base");
            let bd = level.base_degree;
            let mut base_one = [0u64; MAX_ELEM_WORDS];
            one_prime_coords(desc, base, &mut base_one[..bd * pl]);
            let start = (level.span_offset + bd) * pl;
            out[start..start + bd * pl].copy_from_slice(&base_one[..bd * pl]);
        }
    }
}

fn unpack_prime_coords_from(desc: &Descriptor, node: u8, elem: &[u64], out_coords: &mut [u64]) {
    let deg = desc.degree_at(node) as usize;
    let pl = desc.prime_limbs();
    if desc.is_binary_at(node) {
        for (i, slot) in out_coords.iter_mut().enumerate().take(deg) {
            *slot = (elem[0] >> i) & 1;
        }
    } else {
        out_coords[..deg * pl].copy_from_slice(&elem[..deg * pl]);
    }
}

fn pack_prime_coords_into(desc: &Descriptor, node: u8, coords: &[u64], out_elem: &mut [u64]) {
    let w = desc.element_words(node);
    let deg = desc.degree_at(node) as usize;
    let pl = desc.prime_limbs();
    crate::limb::zero(&mut out_elem[..w]);
    if desc.is_binary_at(node) {
        let mut word = 0u64;
        for (i, &c) in coords.iter().enumerate().take(deg) {
            word |= (c & 1) << i;
        }
        out_elem[0] = word;
    } else {
        out_elem[..deg * pl].copy_from_slice(&coords[..deg * pl]);
    }
}

fn level_of(levels: &[Level; MAX_NODES], count: usize, node: u8) -> Option<usize> {
    (0..count).find(|&i| levels[i].node == node)
}

#[allow(clippy::too_many_arguments)]
fn embed_prime_coords(
    src_desc: &Descriptor,
    at: u8,
    coords: &[u64],
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    out: &mut [u64],
) {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let pl = src_desc.prime_limbs();
    match src_desc.node(at) {
        Node::Unused | Node::Gf1 | Node::Prime { .. } => {
            let _ = from_residue(dst_desc, out, &coords[..pl]);
        }
        Node::Polynomial { degree, .. } => {
            let idx = level_of(levels, count, at).expect("polynomial level");
            let img = &images_flat[idx * dw..(idx + 1) * dw];
            horner_prime_coords(dst_desc, img, coords, *degree as usize, 1, out);
        }
        Node::Basis { to_base, .. } => {
            let deg = src_desc.degree_at(at) as usize;
            let mut packed = 0u64;
            for (i, &c) in coords.iter().enumerate().take(deg) {
                packed |= (c & 1) << i;
            }
            let poly_word = apply_basis(*to_base, packed);
            let mut poly_coords = [0u64; 8];
            for (i, slot) in poly_coords.iter_mut().enumerate().take(deg) {
                *slot = (poly_word >> i) & 1;
            }
            let idx = level_of(levels, count, at).expect("basis level");
            let img = &images_flat[idx * dw..(idx + 1) * dw];
            horner_prime_coords(dst_desc, img, &poly_coords[..deg], deg, 1, out);
        }
        Node::Extension {
            base,
            base_degree,
            relative_degree,
            ..
        } => {
            let idx = level_of(levels, count, at).expect("extension level");
            let img = &images_flat[idx * dw..(idx + 1) * dw];
            let span = (*base_degree as usize) * pl;
            let rel = *relative_degree as usize;
            zero(dst_desc, dst_root, out);
            let mut comp = [0u64; MAX_ELEM_WORDS];
            let mut prod = [0u64; MAX_ELEM_WORDS];
            let mut next = [0u64; MAX_ELEM_WORDS];
            for j in (0..rel).rev() {
                embed_prime_coords(
                    src_desc,
                    *base,
                    &coords[j * span..(j + 1) * span],
                    levels,
                    count,
                    dst_desc,
                    images_flat,
                    &mut comp[..dw],
                );
                mul(dst_desc, dst_root, &mut prod[..dw], &out[..dw], img);
                add(
                    dst_desc,
                    dst_root,
                    &mut next[..dw],
                    &prod[..dw],
                    &comp[..dw],
                );
                out[..dw].copy_from_slice(&next[..dw]);
            }
        }
    }
}

fn horner_prime_coords(
    dst_desc: &Descriptor,
    image: &[u64],
    coords: &[u64],
    count: usize,
    pl: usize,
    out: &mut [u64],
) {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    zero(dst_desc, dst_root, out);
    let mut coeff = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];
    for i in (0..count).rev() {
        let _ = from_residue(dst_desc, &mut coeff[..dw], &coords[i * pl..(i + 1) * pl]);
        mul(dst_desc, dst_root, &mut prod[..dw], &out[..dw], image);
        add(
            dst_desc,
            dst_root,
            &mut next[..dw],
            &prod[..dw],
            &coeff[..dw],
        );
        out[..dw].copy_from_slice(&next[..dw]);
    }
}

#[allow(clippy::too_many_arguments)]
fn transport_coeff(
    src_desc: &Descriptor,
    at: u8,
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    coeff_idx: usize,
    out: &mut [u64],
) {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    match src_desc.node(at) {
        Node::Extension {
            base,
            base_degree,
            characteristic_is_two,
            base_words,
            coefficients,
            ..
        } => {
            if *characteristic_is_two {
                let mut chunk = [0u64; MAX_DEGREE as usize];
                let word = coefficients[coeff_idx];
                let bd = *base_degree as usize;
                for (k, slot) in chunk.iter_mut().enumerate().take(bd) {
                    *slot = (word >> k) & 1;
                }
                embed_prime_coords(
                    src_desc,
                    *base,
                    &chunk[..bd],
                    levels,
                    count,
                    dst_desc,
                    images_flat,
                    out,
                );
            } else {
                let bw = *base_words as usize;
                embed_prime_coords(
                    src_desc,
                    *base,
                    &coefficients[coeff_idx * bw..(coeff_idx + 1) * bw],
                    levels,
                    count,
                    dst_desc,
                    images_flat,
                    out,
                );
            }
        }
        Node::Polynomial { poly, .. } => {
            let bit_val = ((poly >> coeff_idx) & 1) as u64;
            let _ = from_residue(dst_desc, &mut out[..dw], &[bit_val]);
        }
        Node::Basis { base, .. } => {
            let Node::Polynomial { poly, .. } = src_desc.node(*base) else {
                unreachable!();
            };
            let bit_val = ((poly >> coeff_idx) & 1) as u64;
            let _ = from_residue(dst_desc, &mut out[..dw], &[bit_val]);
        }
        _ => unreachable!(),
    }
}

/// Checks whether `images_flat` satisfies every transported defining relation of `src_desc` in `dst_desc`.
#[must_use]
pub fn relations_hold(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
) -> bool {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return false;
    }
    let (levels, count) = collect_levels(src_desc);
    if image_count != count {
        return false;
    }
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    if images_flat.len() < count * dw {
        return false;
    }
    let mut acc = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut coeff = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];
    for l in 0..count {
        let img = &images_flat[l * dw..(l + 1) * dw];
        one(dst_desc, dst_root, &mut acc[..dw]);
        for j in (0..levels[l].relative_degree).rev() {
            transport_coeff(
                src_desc,
                levels[l].node,
                &levels,
                count,
                dst_desc,
                images_flat,
                j,
                &mut coeff[..dw],
            );
            mul(dst_desc, dst_root, &mut prod[..dw], &acc[..dw], img);
            add(
                dst_desc,
                dst_root,
                &mut next[..dw],
                &prod[..dw],
                &coeff[..dw],
            );
            acc[..dw].copy_from_slice(&next[..dw]);
        }
        if !is_zero(dst_desc, dst_root, &acc[..dw]) {
            return false;
        }
    }
    true
}

/// Applies map `images_flat` from `src_desc` into `dst_desc` on element `value`.
///
/// # Errors
/// Returns [`EvalError`] on characteristic mismatch, wrong image count, or wrong slice lengths.
pub fn map_apply(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
    value: &[u64],
    out: &mut [u64],
) -> Result<(), EvalError> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return Err(EvalError::IncompatibleFields);
    }
    let src_root = src_desc.root_index();
    let dst_root = dst_desc.root_index();
    let sw = src_desc.element_words(src_root);
    let dw = dst_desc.element_words(dst_root);
    if value.len() < sw || out.len() < dw {
        return Err(EvalError::ElementLengthMismatch);
    }
    let (levels, count) = collect_levels(src_desc);
    if image_count != count {
        return Err(EvalError::WrongImageCount {
            expected: count,
            actual: image_count,
        });
    }
    if images_flat.len() < count * dw {
        return Err(EvalError::CountMismatch);
    }
    if src_desc.degree() == 1 {
        let pl = src_desc.prime_limbs();
        let mut r = [0u64; MAX_PRIME_LIMBS];
        let _ = to_residue(src_desc, &mut r[..pl], value);
        let _ = from_residue(dst_desc, &mut out[..dw], &r[..pl]);
        return Ok(());
    }
    let deg = src_desc.degree() as usize;
    let pl = src_desc.prime_limbs();
    let mut coords = [0u64; MAX_ELEM_WORDS];
    unpack_prime_coords_from(src_desc, src_root, value, &mut coords[..deg * pl]);
    embed_prime_coords(
        src_desc,
        src_root,
        &coords[..deg * pl],
        &levels,
        count,
        dst_desc,
        images_flat,
        &mut out[..dw],
    );
    Ok(())
}

/// Returns `true` if `value` in `dst_desc` lies in the subfield of degree `src_desc.degree()`.
#[must_use]
pub fn map_contains(src_desc: &Descriptor, dst_desc: &Descriptor, value: &[u64]) -> bool {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return false;
    }
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let src_order = src_desc.order();
    let mut power = [0u64; MAX_ELEM_WORDS];
    pow(
        dst_desc,
        dst_root,
        &mut power[..dw],
        &value[..dw],
        &src_order,
    );
    eq(dst_desc, dst_root, &power[..dw], &value[..dw])
}

/// Restricts `value` in `dst_desc` back into `src_desc`, returning `Ok(false)` when outside the image.
///
/// # Errors
/// Returns [`EvalError`] on incompatible fields or wrong slice lengths.
pub fn map_restrict(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
    value: &[u64],
    out: &mut [u64],
) -> Result<bool, EvalError> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return Err(EvalError::IncompatibleFields);
    }
    let src_root = src_desc.root_index();
    let dst_root = dst_desc.root_index();
    let sw = src_desc.element_words(src_root);
    let dw = dst_desc.element_words(dst_root);
    if value.len() < dw || out.len() < sw {
        return Err(EvalError::ElementLengthMismatch);
    }
    let (levels, count) = collect_levels(src_desc);
    if image_count != count {
        return Err(EvalError::WrongImageCount {
            expected: count,
            actual: image_count,
        });
    }
    if !map_contains(src_desc, dst_desc, value) {
        return Ok(false);
    }
    let deg = src_desc.degree() as usize;
    let pl = src_desc.prime_limbs();
    let mut coords = [0u64; MAX_ELEM_WORDS];
    if !restrict_coords(
        src_desc,
        src_root,
        value,
        &levels,
        count,
        dst_desc,
        images_flat,
        &mut coords[..deg * pl],
    ) {
        return Ok(false);
    }
    pack_prime_coords_into(src_desc, src_root, &coords[..deg * pl], out);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn restrict_coords(
    src_desc: &Descriptor,
    at: u8,
    value: &[u64],
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    out_coords: &mut [u64],
) -> bool {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let sub_order = src_desc.order_at(at);
    let mut check = [0u64; MAX_ELEM_WORDS];
    pow(
        dst_desc,
        dst_root,
        &mut check[..dw],
        &value[..dw],
        &sub_order,
    );
    if !eq(dst_desc, dst_root, &check[..dw], &value[..dw]) {
        return false;
    }

    let pl = src_desc.prime_limbs();
    match src_desc.node(at) {
        Node::Unused | Node::Gf1 | Node::Prime { .. } => {
            to_residue(dst_desc, &mut out_coords[..pl], value)
        }
        Node::Polynomial { degree, .. } => restrict_flat(
            src_desc,
            at,
            value,
            levels,
            count,
            dst_desc,
            images_flat,
            &mut out_coords[..*degree as usize],
        ),
        Node::Basis { from_base, .. } => {
            let deg = src_desc.degree_at(at) as usize;
            let mut poly = [0u64; 8];
            if !restrict_flat(
                src_desc,
                at,
                value,
                levels,
                count,
                dst_desc,
                images_flat,
                &mut poly[..deg],
            ) {
                return false;
            }
            let mut packed = 0u64;
            for (i, &bit_val) in poly.iter().enumerate().take(deg) {
                packed |= (bit_val & 1) << i;
            }
            let mapped = apply_basis(*from_base, packed);
            for (i, slot) in out_coords.iter_mut().enumerate().take(deg) {
                *slot = (mapped >> i) & 1;
            }
            true
        }
        Node::Extension {
            base,
            base_degree,
            relative_degree,
            ..
        } => {
            let span = (*base_degree as usize) * pl;
            let rel = *relative_degree as usize;
            let mut comp_elem = [0u64; MAX_ELEM_WORDS];
            let mut sub_coords = [0u64; MAX_ELEM_WORDS];
            for i in 0..rel {
                if !restrict_component(
                    src_desc,
                    at,
                    *base,
                    value,
                    i,
                    levels,
                    count,
                    dst_desc,
                    images_flat,
                    &mut comp_elem[..dw],
                ) {
                    return false;
                }
                if !restrict_coords(
                    src_desc,
                    *base,
                    &comp_elem[..dw],
                    levels,
                    count,
                    dst_desc,
                    images_flat,
                    &mut sub_coords[..span],
                ) {
                    return false;
                }
                out_coords[i * span..(i + 1) * span].copy_from_slice(&sub_coords[..span]);
            }
            true
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn restrict_component(
    src_desc: &Descriptor,
    at: u8,
    base: u8,
    value: &[u64],
    index: usize,
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    out: &mut [u64],
) -> bool {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let sub_order = src_desc.order_at(base);
    let lvl_idx = level_of(levels, count, at).expect("level");
    let img = &images_flat[lvl_idx * dw..(lvl_idx + 1) * dw];
    let rel = levels[lvl_idx].relative_degree;
    let mut dual = [0u64; MAX_ELEM_WORDS];
    if !dual_element(
        src_desc,
        at,
        img,
        levels,
        count,
        dst_desc,
        images_flat,
        index,
        &mut dual[..dw],
    ) {
        return false;
    }
    let mut power = [0u64; MAX_ELEM_WORDS];
    mul(
        dst_desc,
        dst_root,
        &mut power[..dw],
        &value[..dw],
        &dual[..dw],
    );
    zero(dst_desc, dst_root, out);
    let mut next_sum = [0u64; MAX_ELEM_WORDS];
    let mut next_pow = [0u64; MAX_ELEM_WORDS];
    for _ in 0..rel {
        add(
            dst_desc,
            dst_root,
            &mut next_sum[..dw],
            &out[..dw],
            &power[..dw],
        );
        out[..dw].copy_from_slice(&next_sum[..dw]);
        pow(
            dst_desc,
            dst_root,
            &mut next_pow[..dw],
            &power[..dw],
            &sub_order,
        );
        power[..dw].copy_from_slice(&next_pow[..dw]);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn restrict_flat(
    src_desc: &Descriptor,
    at: u8,
    value: &[u64],
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    out_bits: &mut [u64],
) -> bool {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let lvl_idx = level_of(levels, count, at).expect("flat level");
    let img = &images_flat[lvl_idx * dw..(lvl_idx + 1) * dw];
    let rel = out_bits.len();
    let mut dual = [0u64; MAX_ELEM_WORDS];
    let mut power = [0u64; MAX_ELEM_WORDS];
    let mut trace_acc = [0u64; MAX_ELEM_WORDS];
    let mut next_sum = [0u64; MAX_ELEM_WORDS];
    let mut next_pow = [0u64; MAX_ELEM_WORDS];
    let mut res = [0u64; 1];
    for (i, slot) in out_bits.iter_mut().enumerate() {
        if !dual_element(
            src_desc,
            at,
            img,
            levels,
            count,
            dst_desc,
            images_flat,
            i,
            &mut dual[..dw],
        ) {
            return false;
        }
        mul(
            dst_desc,
            dst_root,
            &mut power[..dw],
            &value[..dw],
            &dual[..dw],
        );
        zero(dst_desc, dst_root, &mut trace_acc[..dw]);
        for _ in 0..rel {
            add(
                dst_desc,
                dst_root,
                &mut next_sum[..dw],
                &trace_acc[..dw],
                &power[..dw],
            );
            trace_acc[..dw].copy_from_slice(&next_sum[..dw]);
            square(dst_desc, dst_root, &mut next_pow[..dw], &power[..dw]);
            power[..dw].copy_from_slice(&next_pow[..dw]);
        }
        if !to_residue(dst_desc, &mut res, &trace_acc[..dw]) {
            return false;
        }
        *slot = res[0];
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn transported_relation_derivative(
    src_desc: &Descriptor,
    at: u8,
    image: &[u64],
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    rel: usize,
    out_deriv: &mut [u64],
) {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let ch = dst_desc.characteristic();
    let mut coeff = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];
    let mut scaled = [0u64; MAX_ELEM_WORDS];
    let mut scalar_elem = [0u64; MAX_ELEM_WORDS];
    let mut j_rem = [0u64; MAX_PRIME_LIMBS];
    out_deriv[..dw].fill(0);

    for j in (1..rel).rev() {
        transport_coeff(
            src_desc,
            at,
            levels,
            count,
            dst_desc,
            images_flat,
            j,
            &mut coeff[..dw],
        );
        crate::limb::rem(&mut j_rem[..ch.len()], &[j as u64], ch);
        let _ = from_residue(dst_desc, &mut scalar_elem[..dw], &j_rem[..ch.len()]);
        mul(
            dst_desc,
            dst_root,
            &mut scaled[..dw],
            &coeff[..dw],
            &scalar_elem[..dw],
        );
        mul(dst_desc, dst_root, &mut prod[..dw], &out_deriv[..dw], image);
        add(
            dst_desc,
            dst_root,
            &mut next[..dw],
            &prod[..dw],
            &scaled[..dw],
        );
        out_deriv[..dw].copy_from_slice(&next[..dw]);
    }
    let mut pow_img = [0u64; MAX_ELEM_WORDS];
    pow_u128(
        dst_desc,
        dst_root,
        &mut pow_img[..dw],
        image,
        (rel - 1) as u128,
    );
    crate::limb::rem(&mut j_rem[..ch.len()], &[rel as u64], ch);
    let _ = from_residue(dst_desc, &mut scalar_elem[..dw], &j_rem[..ch.len()]);
    mul(
        dst_desc,
        dst_root,
        &mut scaled[..dw],
        &pow_img[..dw],
        &scalar_elem[..dw],
    );
    add(
        dst_desc,
        dst_root,
        &mut next[..dw],
        &out_deriv[..dw],
        &scaled[..dw],
    );
    out_deriv[..dw].copy_from_slice(&next[..dw]);
}

#[allow(clippy::too_many_arguments)]
fn dual_element(
    src_desc: &Descriptor,
    at: u8,
    image: &[u64],
    levels: &[Level; MAX_NODES],
    count: usize,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    index: usize,
    out: &mut [u64],
) -> bool {
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let lvl_idx = level_of(levels, count, at).expect("level");
    let rel = levels[lvl_idx].relative_degree;
    if index >= rel {
        return false;
    }
    let mut acc = [0u64; MAX_ELEM_WORDS];
    let mut coeff = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];
    one(dst_desc, dst_root, &mut acc[..dw]);
    for j in ((index + 1)..rel).rev() {
        transport_coeff(
            src_desc,
            at,
            levels,
            count,
            dst_desc,
            images_flat,
            j,
            &mut coeff[..dw],
        );
        mul(dst_desc, dst_root, &mut prod[..dw], &acc[..dw], image);
        add(
            dst_desc,
            dst_root,
            &mut next[..dw],
            &prod[..dw],
            &coeff[..dw],
        );
        acc[..dw].copy_from_slice(&next[..dw]);
    }

    let mut deriv = [0u64; MAX_ELEM_WORDS];
    transported_relation_derivative(
        src_desc,
        at,
        image,
        levels,
        count,
        dst_desc,
        images_flat,
        rel,
        &mut deriv[..dw],
    );

    if is_zero(dst_desc, dst_root, &deriv[..dw]) {
        return false;
    }
    let mut deriv_inv = [0u64; MAX_ELEM_WORDS];
    inv(dst_desc, dst_root, &mut deriv_inv[..dw], &deriv[..dw]);
    mul(
        dst_desc,
        dst_root,
        &mut out[..dw],
        &acc[..dw],
        &deriv_inv[..dw],
    );
    true
}

// ---------------------------------------------------------------------------
// Canonical map image derivation (structural + binary reference ladder)
// ---------------------------------------------------------------------------

fn structural_images(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    out_images_flat: &mut [u64],
) -> Option<usize> {
    let mut uppers = [0u8; MAX_NODES];
    let mut upper_count = 0usize;
    let mut cur = *dst_desc;
    loop {
        if cur.same_algebraic_structure(src_desc) {
            break;
        }
        let root = cur.root_index();
        match cur.node(root) {
            Node::Basis { .. } | Node::Extension { .. } => {
                uppers[upper_count] = root;
                upper_count += 1;
                cur = cur.base_descriptor();
            }
            _ => return None,
        }
    }

    let (levels, count) = collect_levels(src_desc);
    let src_deg = src_desc.degree() as usize;
    let dst_deg = dst_desc.degree() as usize;
    let pl = src_desc.prime_limbs();
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    if out_images_flat.len() < count * dw {
        return None;
    }

    for l in 0..count {
        let mut coords = [0u64; MAX_ELEM_WORDS];
        level_generator_prime_coords(src_desc, &levels[l], &mut coords[..src_deg * pl]);
        let mut len = src_deg;
        for u in (0..upper_count).rev() {
            match dst_desc.node(uppers[u]) {
                Node::Extension {
                    base_degree,
                    relative_degree,
                    ..
                } => {
                    let bd = *base_degree as usize;
                    let rel = *relative_degree as usize;
                    let new_len = bd * rel;
                    coords[len * pl..new_len * pl].fill(0);
                    len = new_len;
                }
                Node::Basis { from_base, .. } => {
                    let mut packed = 0u64;
                    for (i, &c) in coords.iter().enumerate().take(len) {
                        packed |= (c & 1) << i;
                    }
                    let mapped = apply_basis(*from_base, packed);
                    for (i, slot) in coords.iter_mut().enumerate().take(len) {
                        *slot = (mapped >> i) & 1;
                    }
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(len, dst_deg);
        pack_prime_coords_into(
            dst_desc,
            dst_root,
            &coords[..dst_deg * pl],
            &mut out_images_flat[l * dw..(l + 1) * dw],
        );
    }
    Some(count)
}

/// Computes canonical embedding images into `out_images_flat` (returning `Some(level_count)` if covered).
#[must_use]
pub fn canonical_embedding_images(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    out_images_flat: &mut [u64],
) -> Option<usize> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return None;
    }
    let m = src_desc.degree();
    let n = dst_desc.degree();
    if m == n || !n.is_multiple_of(m) {
        return None;
    }
    if m == 1 {
        return Some(0);
    }
    if let Some(count) = structural_images(src_desc, dst_desc, out_images_flat) {
        return Some(count);
    }
    if src_desc.is_binary() && dst_desc.is_binary() {
        return ladder::canonical_binary_images(src_desc, dst_desc, out_images_flat);
    }
    None
}

/// Computes canonical isomorphism forward images into `out_images_flat` (returning `Some(level_count)` if covered).
#[must_use]
pub fn canonical_isomorphism_images(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    out_images_flat: &mut [u64],
) -> Option<usize> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return None;
    }
    if src_desc.degree() != dst_desc.degree() {
        return None;
    }
    if let Some(count) = structural_images(src_desc, dst_desc, out_images_flat) {
        return Some(count);
    }
    if src_desc.degree() == 1 {
        return Some(0);
    }
    if src_desc.is_binary() && dst_desc.is_binary() {
        return ladder::canonical_binary_images(src_desc, dst_desc, out_images_flat);
    }
    None
}

/// Binary characteristic-two frozen reference ladder (4.x compatible).
mod ladder {
    use super::{
        Descriptor, Node, Storage, apply_basis, collect_levels, level_generator_prime_coords,
        low_mask, word_inv, word_mul, word_sqr, word_trace,
    };

    fn reference_desc(degree: u32) -> Descriptor {
        let aes = Descriptor::polynomial(8, 0x11B).unwrap();
        let r16 = aes
            .append_binary_extension_words(2, &[0x20, 0x01], Storage::Packed { width: 16 })
            .unwrap();
        let r32 = r16
            .append_binary_extension_words(2, &[0x2000, 0x0001], Storage::Packed { width: 32 })
            .unwrap();
        match degree {
            1 => Descriptor::gf1(),
            2 => Descriptor::polynomial(2, 0x7).unwrap(),
            4 => Descriptor::polynomial(4, 0x13).unwrap(),
            8 => aes,
            16 => r16,
            32 => r32,
            64 => r32
                .append_binary_extension_words(
                    2,
                    &[0x2000_0000, 0x0000_0001],
                    Storage::Packed { width: 64 },
                )
                .unwrap(),
            _ => panic!("no reference binary field of degree {degree}"),
        }
    }

    fn covers(desc: &Descriptor) -> bool {
        if !desc.is_binary() || !matches!(desc.degree(), 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return false;
        }
        for i in 0..desc.node_count() {
            if let Node::Extension {
                relative_degree,
                total_degree,
                ..
            } = desc.node(i)
                && *total_degree > 8
                && *relative_degree != 2
            {
                return false;
            }
        }
        true
    }

    fn fold(cols: &[u64; 64], mut word: u64) -> u64 {
        let mut acc = 0u64;
        while word != 0 {
            acc ^= cols[word.trailing_zeros() as usize];
            word &= word - 1;
        }
        acc
    }

    fn eval_poly(field: &Descriptor, top: u32, poly: u128, x: u64) -> u64 {
        let r = field.root_index();
        let mut acc = 0u64;
        for bit in (0..=top).rev() {
            acc = word_mul(field, r, acc, x);
            if ((poly >> bit) & 1) == 1 {
                acc ^= 1;
            }
        }
        acc
    }

    fn smallest_root(field: &Descriptor, n: u32, poly: u128) -> u64 {
        for cand in 1..(1u64 << n) {
            if eval_poly(field, n, poly, cand) == 0 {
                return cand;
            }
        }
        panic!("irreducible polynomial has no root in reference field");
    }

    fn solve_artin_schreier(height: u32, rhs_val: u64) -> u64 {
        let ref_h = reference_desc(height);
        let rh = ref_h.root_index();
        if height <= 8 {
            for cand in 0..(1u64 << height) {
                if (word_sqr(&ref_h, rh, cand) ^ cand) == rhs_val {
                    return cand;
                }
            }
            panic!("Artin-Schreier equation has no solution");
        }
        let half = height / 2;
        let ref_k = reference_desc(half);
        let rk = ref_k.root_index();
        let Node::Extension { coefficients, .. } = ref_h.node(rh) else {
            unreachable!();
        };
        let (lin, cnst) = (coefficients[1], coefficients[0]);
        let mask = low_mask(half);
        let lo_val = rhs_val & mask;
        let hi_val = rhs_val >> half;
        let y_part = solve_artin_schreier(half, word_mul(&ref_k, rk, lin, hi_val));
        let lin_inv = word_inv(&ref_k, rk, lin);
        let mut q_part = word_mul(&ref_k, rk, y_part, lin_inv);
        let mut inner_rhs = lo_val ^ word_mul(&ref_k, rk, cnst, word_sqr(&ref_k, rk, q_part));
        if word_trace(&ref_k, rk, inner_rhs) != 0 {
            q_part ^= lin_inv;
            inner_rhs = lo_val ^ word_mul(&ref_k, rk, cnst, word_sqr(&ref_k, rk, q_part));
        }
        let p_part = solve_artin_schreier(half, inner_rhs);
        p_part | (q_part << half)
    }

    fn ladder_step(d: u32) -> [u64; 64] {
        let mut cols = [0u64; 64];
        if d <= 4 {
            let src = reference_desc(d);
            let poly = match src.node(src.root_index()) {
                Node::Gf1 => 3,
                Node::Polynomial { poly, .. } => *poly,
                _ => unreachable!(),
            };
            let target = reference_desc(2 * d);
            let tr = target.root_index();
            let root = smallest_root(&target, 2 * d, poly);
            let mut power = 1u64;
            for col in cols.iter_mut().take(d as usize) {
                *col = power;
                power = word_mul(&target, tr, power, root);
            }
        } else {
            for (i, col) in cols.iter_mut().enumerate().take(d as usize) {
                *col = 1u64 << i;
            }
        }
        cols
    }

    fn ladder_inclusion(m: u32, n: u32) -> [u64; 64] {
        let mut cols = [0u64; 64];
        for (i, col) in cols.iter_mut().enumerate().take(m as usize) {
            *col = 1u64 << i;
        }
        let mut deg = m;
        while deg < n {
            let step = ladder_step(deg);
            let mut lifted = [0u64; 64];
            for (i, col) in lifted.iter_mut().enumerate().take(m as usize) {
                *col = fold(&step, cols[i]);
            }
            cols = lifted;
            deg *= 2;
        }
        cols
    }

    struct PhiMap {
        degree: u32,
        forward: [u64; 64],
        inverse: [u64; 64],
    }

    fn identity_phi(degree: u32) -> PhiMap {
        let mut forward = [0u64; 64];
        let mut inverse = [0u64; 64];
        for i in 0..degree as usize {
            forward[i] = 1u64 << i;
            inverse[i] = 1u64 << i;
        }
        PhiMap {
            degree,
            forward,
            inverse,
        }
    }

    fn build_small_phi(base: &PhiMap, transported: &[u64]) -> PhiMap {
        let h = base.degree;
        let d = transported.len();
        let n = h * d as u32;
        let ref_n = reference_desc(n);
        let rn = ref_n.root_index();
        let iota = ladder_inclusion(h, n);
        let mut embedded = [0u64; 8];
        for j in 0..d {
            embedded[j] = fold(&iota, transported[j]);
        }
        let mut root = 0u64;
        for cand in 1..(1u64 << n) {
            let mut acc = 1u64;
            for k in (0..d).rev() {
                acc = word_mul(&ref_n, rn, acc, cand) ^ embedded[k];
            }
            if acc == 0 {
                root = cand;
                break;
            }
        }
        assert!(root != 0);
        let mut forward = [0u64; 64];
        for (i, col) in forward.iter_mut().enumerate().take(h as usize) {
            *col = fold(&iota, base.forward[i]);
        }
        let mut power = 1u64;
        for j in 1..d {
            power = word_mul(&ref_n, rn, power, root);
            for i in 0..h as usize {
                forward[j * h as usize + i] =
                    word_mul(&ref_n, rn, fold(&iota, base.forward[i]), power);
            }
        }
        let mut inverse = [0u64; 64];
        let mut fwd_tbl = [0u8; 256];
        let mut inv_tbl = [0u8; 256];
        for (w, slot) in fwd_tbl.iter_mut().enumerate().take(1usize << n) {
            let img = fold(&forward, w as u64) as u8;
            *slot = img;
            inv_tbl[img as usize] = w as u8;
        }
        for (i, col) in inverse.iter_mut().enumerate().take(n as usize) {
            *col = u64::from(inv_tbl[1usize << i]);
        }
        PhiMap {
            degree: n,
            forward,
            inverse,
        }
    }

    fn build_poly_phi(degree: u32, poly: u128) -> PhiMap {
        let ref_n = reference_desc(degree);
        if let Node::Polynomial {
            degree: rd,
            poly: rp,
        } = ref_n.node(ref_n.root_index())
            && u32::from(*rd) == degree
            && *rp == poly
        {
            return identity_phi(degree);
        }
        let root = smallest_root(&ref_n, degree, poly);
        let rn = ref_n.root_index();
        let mut forward = [0u64; 64];
        let mut power = 1u64;
        for col in forward.iter_mut().take(degree as usize) {
            *col = power;
            power = word_mul(&ref_n, rn, power, root);
        }
        let mut inverse = [0u64; 64];
        let mut inv_tbl = [0u8; 256];
        for w in 0..(1usize << degree) {
            let img = fold(&forward, w as u64) as u8;
            inv_tbl[img as usize] = w as u8;
        }
        for (i, col) in inverse.iter_mut().enumerate().take(degree as usize) {
            *col = u64::from(inv_tbl[1usize << i]);
        }
        PhiMap {
            degree,
            forward,
            inverse,
        }
    }

    fn build_quadratic_wide_phi(inner: &PhiMap, transported: &[u64]) -> PhiMap {
        let base_deg = inner.degree;
        let tot_deg = base_deg * 2;
        let (tr_b, tr_a) = (transported[0], transported[1]);
        let ref_h = reference_desc(base_deg);
        let rh = ref_h.root_index();
        let ref_n = reference_desc(tot_deg);
        let rn = ref_n.root_index();
        let Node::Extension {
            coefficients: ref_c,
            ..
        } = ref_n.node(rn)
        else {
            unreachable!();
        };
        let (ref_a, ref_b) = (ref_c[1], ref_c[0]);
        let v_part = word_mul(&ref_h, rh, tr_a, word_inv(&ref_h, rh, ref_a));
        let norm_a = word_sqr(&ref_h, rh, tr_a);
        let rhs = word_mul(
            &ref_h,
            rh,
            tr_b ^ word_mul(&ref_h, rh, ref_b, word_sqr(&ref_h, rh, v_part)),
            word_inv(&ref_h, rh, norm_a),
        );
        let w_root = solve_artin_schreier(base_deg, rhs);
        let mut u_part = word_mul(&ref_h, rh, tr_a, w_root);
        let combined = u_part | (v_part << base_deg);
        if (combined ^ tr_a) < combined {
            u_part ^= tr_a;
        }
        let z_root = u_part | (v_part << base_deg);
        let mut forward = [0u64; 64];
        forward[..base_deg as usize].copy_from_slice(&inner.forward[..base_deg as usize]);
        for i in 0..base_deg as usize {
            forward[base_deg as usize + i] = word_mul(&ref_n, rn, inner.forward[i], z_root);
        }
        let v_inv = word_inv(&ref_h, rh, v_part);
        let mut inverse = [0u64; 64];
        inverse[..base_deg as usize].copy_from_slice(&inner.inverse[..base_deg as usize]);
        for i in 0..base_deg as usize {
            let beta = word_mul(&ref_h, rh, 1u64 << i, v_inv);
            let alpha = word_mul(&ref_h, rh, beta, u_part);
            inverse[base_deg as usize + i] =
                fold(&inner.inverse, alpha) | (fold(&inner.inverse, beta) << base_deg);
        }
        PhiMap {
            degree: tot_deg,
            forward,
            inverse,
        }
    }

    fn build_phi(desc: &Descriptor) -> PhiMap {
        match desc.node(desc.root_index()) {
            Node::Gf1 => identity_phi(1),
            Node::Polynomial { degree, poly } => build_poly_phi(u32::from(*degree), *poly),
            Node::Basis {
                to_base, from_base, ..
            } => {
                let inner = build_phi(&desc.base_descriptor());
                let mut forward = [0u64; 64];
                let mut inverse = [0u64; 64];
                for i in 0..inner.degree as usize {
                    forward[i] = fold(&inner.forward, apply_basis(*to_base, 1u64 << i));
                    inverse[i] = apply_basis(*from_base, fold(&inner.inverse, 1u64 << i));
                }
                PhiMap {
                    degree: inner.degree,
                    forward,
                    inverse,
                }
            }
            Node::Extension {
                relative_degree,
                coefficients,
                ..
            } => {
                let inner = build_phi(&desc.base_descriptor());
                let rel_deg = *relative_degree as usize;
                let tot_deg = inner.degree * rel_deg as u32;
                let mut transported = [0u64; 8];
                for j in 0..rel_deg {
                    transported[j] = fold(&inner.forward, coefficients[j]);
                }
                if tot_deg <= 8 {
                    build_small_phi(&inner, &transported[..rel_deg])
                } else {
                    assert_eq!(rel_deg, 2);
                    build_quadratic_wide_phi(&inner, &transported)
                }
            }
            _ => unreachable!(),
        }
    }

    pub(super) fn canonical_binary_images(
        src_desc: &Descriptor,
        dst_desc: &Descriptor,
        out_images_flat: &mut [u64],
    ) -> Option<usize> {
        if !covers(src_desc) || !covers(dst_desc) {
            return None;
        }
        let (levels, count) = collect_levels(src_desc);
        let dw = dst_desc.element_words(dst_desc.root_index());
        if out_images_flat.len() < count * dw {
            return None;
        }
        let from = build_phi(src_desc);
        let to = build_phi(dst_desc);
        let inclusion = ladder_inclusion(from.degree, to.degree);
        let mut coords = [0u64; 64];
        for l in 0..count {
            level_generator_prime_coords(src_desc, &levels[l], &mut coords[..from.degree as usize]);
            let mut word = 0u64;
            for (i, &coord) in coords.iter().enumerate().take(from.degree as usize) {
                word |= (coord & 1) << i;
            }
            let lifted = fold(&inclusion, fold(&from.forward, word));
            out_images_flat[l * dw] = fold(&to.inverse, lifted);
        }
        Some(count)
    }
}

// ---------------------------------------------------------------------------
// Normative relative coordinates (`Req 32`, `UOW-05`)
// ---------------------------------------------------------------------------

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm_usize(a: usize, b: usize) -> usize {
    (a / gcd_usize(a, b)) * b
}

/// Returns the relative degree `T::DEGREE / S::DEGREE`, or `None` if `S::DEGREE ∤ T::DEGREE`.
#[must_use]
pub const fn relative_degree(src_desc: &Descriptor, dst_desc: &Descriptor) -> Option<u32> {
    let m = src_desc.degree();
    let n = dst_desc.degree();
    if m == 0 || !n.is_multiple_of(m) {
        None
    } else {
        Some(n / m)
    }
}

/// Computes the `index`-th normative relative basis element of `dst_desc` over `src_desc`.
///
/// Basis elements are `{prod_{i=1}^k alpha_i^{e_i} | 0 <= e_i < r_i}` where
/// `r_i = lcm(m, n_i) / lcm(m, n_{i-1})` and the innermost exponent (`i = 1`) varies fastest.
///
/// # Errors
/// Returns [`EvalError`] on incompatible degrees or `index >= relative_degree`.
pub fn basis_element(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    index: usize,
    out: &mut [u64],
) -> Result<(), EvalError> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return Err(EvalError::IncompatibleFields);
    }
    let rel = relative_degree(src_desc, dst_desc).ok_or(EvalError::IncompatibleFields)? as usize;
    if index >= rel {
        return Err(EvalError::OutOfRange);
    }
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    if out.len() < dw {
        return Err(EvalError::ElementLengthMismatch);
    }
    one(dst_desc, dst_root, &mut out[..dw]);

    let m = src_desc.degree() as usize;
    let (levels, k) = collect_levels(dst_desc);
    let mut prev_n = 1usize;
    let mut rem = index;
    let mut gen_elem = [0u64; MAX_ELEM_WORDS];
    let mut pow_gen = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];

    for (i, lvl) in levels.iter().enumerate().take(k) {
        let cur_n = prev_n * lvl.relative_degree;
        let ri = lcm_usize(m, cur_n) / lcm_usize(m, prev_n);
        let ei = rem % ri;
        rem /= ri;
        prev_n = cur_n;
        if ei > 0 {
            source_generator(dst_desc, i, &mut gen_elem[..dw])?;
            pow_u128(
                dst_desc,
                dst_root,
                &mut pow_gen[..dw],
                &gen_elem[..dw],
                ei as u128,
            );
            mul(
                dst_desc,
                dst_root,
                &mut prod[..dw],
                &out[..dw],
                &pow_gen[..dw],
            );
            out[..dw].copy_from_slice(&prod[..dw]);
        }
    }
    Ok(())
}

/// Evaluates `sum_{j=0}^{r-1} embed(coords[j]) * basis_element(j)` in `dst_desc`.
///
/// # Errors
/// Returns [`EvalError`] on incompatible fields, wrong image count, or wrong coordinate length.
pub fn from_coordinates(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
    coords_flat: &[u64],
    out: &mut [u64],
) -> Result<(), EvalError> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return Err(EvalError::IncompatibleFields);
    }
    let rel = relative_degree(src_desc, dst_desc).ok_or(EvalError::IncompatibleFields)? as usize;
    let src_root = src_desc.root_index();
    let dst_root = dst_desc.root_index();
    let sw = src_desc.element_words(src_root);
    let dw = dst_desc.element_words(dst_root);
    if coords_flat.len() != rel * sw {
        return Err(EvalError::CountMismatch);
    }
    if out.len() < dw {
        return Err(EvalError::ElementLengthMismatch);
    }
    zero(dst_desc, dst_root, &mut out[..dw]);
    let mut emb = [0u64; MAX_ELEM_WORDS];
    let mut basis = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut next = [0u64; MAX_ELEM_WORDS];

    for j in 0..rel {
        let cj = &coords_flat[j * sw..(j + 1) * sw];
        if is_zero(src_desc, src_root, cj) {
            continue;
        }
        map_apply(
            src_desc,
            dst_desc,
            images_flat,
            image_count,
            cj,
            &mut emb[..dw],
        )?;
        basis_element(src_desc, dst_desc, j, &mut basis[..dw])?;
        mul(
            dst_desc,
            dst_root,
            &mut prod[..dw],
            &emb[..dw],
            &basis[..dw],
        );
        add(dst_desc, dst_root, &mut next[..dw], &out[..dw], &prod[..dw]);
        out[..dw].copy_from_slice(&next[..dw]);
    }
    Ok(())
}

/// Decomposes `value` in `dst_desc` into `relative_degree` `src_desc` coordinates in the normative basis.
///
/// # Errors
/// Returns [`EvalError`] on incompatible fields, wrong image count, or wrong slice lengths.
pub fn to_coordinates(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
    value: &[u64],
    out_coords_flat: &mut [u64],
) -> Result<(), EvalError> {
    if !limb::eq(src_desc.characteristic(), dst_desc.characteristic()) {
        return Err(EvalError::IncompatibleFields);
    }
    let rel = relative_degree(src_desc, dst_desc).ok_or(EvalError::IncompatibleFields)? as usize;
    let src_root = src_desc.root_index();
    let dst_root = dst_desc.root_index();
    let sw = src_desc.element_words(src_root);
    let dw = dst_desc.element_words(dst_root);
    if value.len() < dw {
        return Err(EvalError::ElementLengthMismatch);
    }
    if out_coords_flat.len() != rel * sw {
        return Err(EvalError::CountMismatch);
    }

    let m = src_desc.degree() as usize;
    let n = dst_desc.degree() as usize;
    let pl = src_desc.prime_limbs();

    if dst_desc.is_binary() {
        // Fast GF(2) 64x64 linear solve using packed u64 columns.
        let mut cols = [0u64; MAX_DEGREE as usize];
        let mut s_unit = [0u64; 1];
        let mut emb = [0u64; 1];
        let mut basis = [0u64; 1];
        for j in 0..rel {
            basis_element(src_desc, dst_desc, j, &mut basis)?;
            for u in 0..m {
                s_unit[0] = 1u64 << u;
                map_apply(
                    src_desc,
                    dst_desc,
                    images_flat,
                    image_count,
                    &s_unit,
                    &mut emb,
                )?;
                cols[j * m + u] = word_mul(dst_desc, dst_root, emb[0], basis[0]);
            }
        }
        let sol = solve_gf2_system(&cols[..n], n, value[0]);
        for (j, slot) in out_coords_flat.iter_mut().enumerate().take(rel) {
            *slot = (sol >> (j * m)) & low_mask(m as u32);
        }
        return Ok(());
    }

    // Odd-characteristic linear solve over F_p (`n x (n + 1)` matrix, `n * (n + 1) * pl <= 4160`).
    let ch = dst_desc.characteristic();
    let row_stride = (n + 1) * pl;
    #[allow(clippy::large_stack_arrays)]
    let mut mat = [0u64; 4224];
    let mut s_unit = [0u64; MAX_ELEM_WORDS];
    let mut emb = [0u64; MAX_ELEM_WORDS];
    let mut basis = [0u64; MAX_ELEM_WORDS];
    let mut prod = [0u64; MAX_ELEM_WORDS];

    for j in 0..rel {
        basis_element(src_desc, dst_desc, j, &mut basis[..dw])?;
        for u in 0..m {
            s_unit[..sw].fill(0);
            s_unit[u * pl] = 1;
            map_apply(
                src_desc,
                dst_desc,
                images_flat,
                image_count,
                &s_unit[..sw],
                &mut emb[..dw],
            )?;
            mul(
                dst_desc,
                dst_root,
                &mut prod[..dw],
                &emb[..dw],
                &basis[..dw],
            );
            let col = j * m + u;
            for r in 0..n {
                let dst_off = r * row_stride + col * pl;
                mat[dst_off..dst_off + pl].copy_from_slice(&prod[r * pl..(r + 1) * pl]);
            }
        }
    }
    for r in 0..n {
        let dst_off = r * row_stride + n * pl;
        mat[dst_off..dst_off + pl].copy_from_slice(&value[r * pl..(r + 1) * pl]);
    }

    solve_fp_system(&mut mat[..n * row_stride], n, pl, ch);

    for j in 0..rel {
        for u in 0..m {
            let r = j * m + u;
            let rhs_off = r * row_stride + n * pl;
            out_coords_flat[j * sw + u * pl..j * sw + (u + 1) * pl]
                .copy_from_slice(&mat[rhs_off..rhs_off + pl]);
        }
    }
    Ok(())
}

fn solve_gf2_system(cols: &[u64], n: usize, target: u64) -> u64 {
    let mut rows = [0u64; MAX_DEGREE as usize];
    let mut rhs = [0u64; MAX_DEGREE as usize];
    for r in 0..n {
        let mut row = 0u64;
        for (c, &col) in cols.iter().enumerate() {
            row |= ((col >> r) & 1) << c;
        }
        rows[r] = row;
        rhs[r] = (target >> r) & 1;
    }
    let mut piv_row = 0usize;
    let mut piv_cols = [0usize; MAX_DEGREE as usize];
    for c in 0..n {
        let Some(found) = (piv_row..n).find(|&r| ((rows[r] >> c) & 1) != 0) else {
            continue;
        };
        rows.swap(piv_row, found);
        rhs.swap(piv_row, found);
        for r in 0..n {
            if r != piv_row && ((rows[r] >> c) & 1) != 0 {
                rows[r] ^= rows[piv_row];
                rhs[r] ^= rhs[piv_row];
            }
        }
        piv_cols[piv_row] = c;
        piv_row += 1;
    }
    assert_eq!(piv_row, n, "normative relative basis matrix is singular");
    let mut sol = 0u64;
    for r in 0..n {
        sol |= (rhs[r] & 1) << piv_cols[r];
    }
    sol
}

fn solve_fp_system(mat: &mut [u64], n: usize, pl: usize, p: &[u64]) {
    let row_stride = (n + 1) * pl;
    let mut piv_inv = [0u64; MAX_PRIME_LIMBS];
    let mut prod = [0u64; MAX_PRIME_LIMBS];
    let mut tmp = [0u64; MAX_PRIME_LIMBS];
    let mut factor = [0u64; MAX_PRIME_LIMBS];

    for col in 0..n {
        let piv = (col..n)
            .find(|&r| {
                !crate::limb::is_zero(
                    &mat[r * row_stride + col * pl..r * row_stride + (col + 1) * pl],
                )
            })
            .expect("normative relative basis matrix is singular");
        if piv != col {
            for k in 0..row_stride {
                mat.swap(col * row_stride + k, piv * row_stride + k);
            }
        }
        let piv_off = col * row_stride + col * pl;
        let ok = inv_mod(&mut piv_inv[..pl], &mat[piv_off..piv_off + pl], p);
        assert!(ok, "pivot must be invertible mod prime");

        // Scale pivot row.
        for c in col..=n {
            let off = col * row_stride + c * pl;
            mul_mod(&mut prod[..pl], &mat[off..off + pl], &piv_inv[..pl], p);
            mat[off..off + pl].copy_from_slice(&prod[..pl]);
        }

        // Eliminate all other rows.
        for r in 0..n {
            if r == col {
                continue;
            }
            let f_off = r * row_stride + col * pl;
            if crate::limb::is_zero(&mat[f_off..f_off + pl]) {
                continue;
            }
            factor[..pl].copy_from_slice(&mat[f_off..f_off + pl]);
            for c in col..=n {
                let p_off = col * row_stride + c * pl;
                let r_off = r * row_stride + c * pl;
                mul_mod(&mut prod[..pl], &factor[..pl], &mat[p_off..p_off + pl], p);
                sub_mod(&mut tmp[..pl], &mat[r_off..r_off + pl], &prod[..pl], p);
                mat[r_off..r_off + pl].copy_from_slice(&tmp[..pl]);
            }
        }
    }
}

/// Computes the relative Frobenius `x^|S|` in `dst_desc`.
pub fn relative_frobenius(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    value: &[u64],
    out: &mut [u64],
) {
    let dst_root = dst_desc.root_index();
    let src_order = src_desc.order();
    pow(dst_desc, dst_root, out, value, &src_order);
}

/// Computes the relative trace `Tr_{T / S}(x)` restricted into `src_desc`.
///
/// # Errors
/// Returns [`EvalError`] on incompatible fields or slice mismatches.
pub fn relative_trace(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
    value: &[u64],
    out: &mut [u64],
) -> Result<(), EvalError> {
    let rel = relative_degree(src_desc, dst_desc).ok_or(EvalError::IncompatibleFields)?;
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let mut sum = [0u64; MAX_ELEM_WORDS];
    let mut cur = [0u64; MAX_ELEM_WORDS];
    let mut next_pow = [0u64; MAX_ELEM_WORDS];
    let mut next_sum = [0u64; MAX_ELEM_WORDS];
    sum[..dw].copy_from_slice(&value[..dw]);
    cur[..dw].copy_from_slice(&value[..dw]);
    for _ in 1..rel {
        relative_frobenius(src_desc, dst_desc, &cur[..dw], &mut next_pow[..dw]);
        add(
            dst_desc,
            dst_root,
            &mut next_sum[..dw],
            &sum[..dw],
            &next_pow[..dw],
        );
        sum[..dw].copy_from_slice(&next_sum[..dw]);
        cur[..dw].copy_from_slice(&next_pow[..dw]);
    }
    let ok = map_restrict(
        src_desc,
        dst_desc,
        images_flat,
        image_count,
        &sum[..dw],
        out,
    )?;
    assert!(ok, "relative trace must restrict to source");
    Ok(())
}

/// Computes the relative norm `N_{T / S}(x)` restricted into `src_desc`.
///
/// # Errors
/// Returns [`EvalError`] on incompatible fields or slice mismatches.
pub fn relative_norm(
    src_desc: &Descriptor,
    dst_desc: &Descriptor,
    images_flat: &[u64],
    image_count: usize,
    value: &[u64],
    out: &mut [u64],
) -> Result<(), EvalError> {
    let rel = relative_degree(src_desc, dst_desc).ok_or(EvalError::IncompatibleFields)?;
    let dst_root = dst_desc.root_index();
    let dw = dst_desc.element_words(dst_root);
    let mut prod = [0u64; MAX_ELEM_WORDS];
    let mut cur = [0u64; MAX_ELEM_WORDS];
    let mut next_pow = [0u64; MAX_ELEM_WORDS];
    let mut next_prod = [0u64; MAX_ELEM_WORDS];
    prod[..dw].copy_from_slice(&value[..dw]);
    cur[..dw].copy_from_slice(&value[..dw]);
    for _ in 1..rel {
        relative_frobenius(src_desc, dst_desc, &cur[..dw], &mut next_pow[..dw]);
        mul(
            dst_desc,
            dst_root,
            &mut next_prod[..dw],
            &prod[..dw],
            &next_pow[..dw],
        );
        prod[..dw].copy_from_slice(&next_prod[..dw]);
        cur[..dw].copy_from_slice(&next_pow[..dw]);
    }
    let ok = map_restrict(
        src_desc,
        dst_desc,
        images_flat,
        image_count,
        &prod[..dw],
        out,
    )?;
    assert!(ok, "relative norm must restrict to source");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::PrimePresentation;

    fn verify_field_axioms(desc: &Descriptor, samples: &[&[u64]]) {
        let root = desc.root_index();
        let w = desc.element_words(root);
        let mut z = [0u64; MAX_ELEM_WORDS];
        let mut o = [0u64; MAX_ELEM_WORDS];
        zero(desc, root, &mut z[..w]);
        one(desc, root, &mut o[..w]);
        let ord = desc.order();
        let mut ord_m1 = ord;
        crate::limb::sub_u64_assign(&mut ord_m1, 1);

        let mut tmp1 = [0u64; MAX_ELEM_WORDS];
        let mut tmp2 = [0u64; MAX_ELEM_WORDS];
        let mut tmp3 = [0u64; MAX_ELEM_WORDS];
        let mut tmp4 = [0u64; MAX_ELEM_WORDS];
        let mut tmp5 = [0u64; MAX_ELEM_WORDS];

        for &a in samples {
            // Identity & zero.
            add(desc, root, &mut tmp1[..w], a, &z[..w]);
            assert!(eq(desc, root, &tmp1[..w], a));
            mul(desc, root, &mut tmp1[..w], a, &o[..w]);
            assert!(eq(desc, root, &tmp1[..w], a));
            mul(desc, root, &mut tmp1[..w], a, &z[..w]);
            assert!(is_zero(desc, root, &tmp1[..w]));
            neg(desc, root, &mut tmp1[..w], a);
            add(desc, root, &mut tmp2[..w], a, &tmp1[..w]);
            assert!(is_zero(desc, root, &tmp2[..w]));

            // Inverse & division.
            inv(desc, root, &mut tmp1[..w], a);
            if is_zero(desc, root, a) {
                assert!(is_zero(desc, root, &tmp1[..w]));
            } else {
                mul(desc, root, &mut tmp2[..w], a, &tmp1[..w]);
                assert!(is_one(desc, root, &tmp2[..w]));
                pow(desc, root, &mut tmp2[..w], a, &ord_m1);
                assert!(is_one(desc, root, &tmp2[..w]));
            }
            div(desc, root, &mut tmp1[..w], a, &z[..w]);
            assert!(is_zero(desc, root, &tmp1[..w]));

            // Frobenius x^(p^n) == x.
            let mut fcur = [0u64; MAX_ELEM_WORDS];
            fcur[..w].copy_from_slice(&a[..w]);
            for _ in 0..desc.degree() {
                frobenius(desc, &mut tmp1[..w], &fcur[..w]);
                fcur[..w].copy_from_slice(&tmp1[..w]);
            }
            assert!(eq(desc, root, &fcur[..w], a), "Frobenius x^(p^n) != x");

            // Encode / Decode roundtrip if FieldBuffer exists.
            if let Some(bytes) = desc.buffer_bytes() {
                let mut buf = [0u8; 512];
                encode(desc, &mut buf[..bytes], a).unwrap();
                decode(desc, &mut tmp1[..w], &buf[..bytes]).unwrap();
                assert!(eq(desc, root, &tmp1[..w], a));
            }

            // Index roundtrip.
            let mut idx = [0u64; MAX_ORDER_LIMBS];
            to_index(desc, &mut idx, a);
            from_index(desc, &mut tmp1[..w], &idx).unwrap();
            assert!(eq(desc, root, &tmp1[..w], a));
        }

        for &a in samples {
            for &b in samples {
                for &c in samples {
                    // Associativity & distributivity.
                    add(desc, root, &mut tmp1[..w], a, b);
                    add(desc, root, &mut tmp2[..w], &tmp1[..w], c);
                    add(desc, root, &mut tmp3[..w], b, c);
                    add(desc, root, &mut tmp4[..w], a, &tmp3[..w]);
                    assert!(eq(desc, root, &tmp2[..w], &tmp4[..w]));

                    mul(desc, root, &mut tmp1[..w], a, b);
                    mul(desc, root, &mut tmp2[..w], &tmp1[..w], c);
                    mul(desc, root, &mut tmp3[..w], b, c);
                    mul(desc, root, &mut tmp4[..w], a, &tmp3[..w]);
                    assert!(eq(desc, root, &tmp2[..w], &tmp4[..w]));

                    // a * (b + c) == a*b + a*c
                    add(desc, root, &mut tmp1[..w], b, c);
                    mul(desc, root, &mut tmp2[..w], a, &tmp1[..w]);
                    mul(desc, root, &mut tmp3[..w], a, b);
                    mul(desc, root, &mut tmp4[..w], a, c);
                    add(desc, root, &mut tmp5[..w], &tmp3[..w], &tmp4[..w]);
                    assert!(eq(desc, root, &tmp2[..w], &tmp5[..w]));
                }
            }
        }
    }

    #[test]
    fn field_axioms_across_wide_prime_and_towers() {
        // 1) QuadMersenne31 (t^2 + 1 over M31).
        let m31 =
            Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold).unwrap();
        let qm31 = m31
            .append_extension_flat(2, &[1, 0], Storage::Components)
            .unwrap();
        verify_field_axioms(
            &qm31,
            &[&[0, 0], &[1, 0], &[0, 1], &[1, 12], &[0x7FFF_FFFE, 42]],
        );

        // 2) 3-level odd tower: F_5 -> F_25 (t^2 - 2) -> F_625 (u^2 - t).
        let f5 = Descriptor::prime(&[5], 8, 1, PrimePresentation::Residue).unwrap();
        let f5_quad = f5
            .append_extension_flat(2, &[3, 0], Storage::Components)
            .unwrap();
        // u^2 + (5 - t) = u^2 + 4*t = 0 -> u^2 = t; coeffs = [[0, 4], [0, 0]]
        let f5_quartic = f5_quad
            .append_extension_flat(2, &[0, 4, 0, 0], Storage::Components)
            .unwrap();
        verify_field_axioms(
            &f5_quartic,
            &[&[0, 0, 0, 0], &[1, 0, 0, 0], &[2, 3, 1, 4], &[4, 1, 2, 0]],
        );

        // 3) GF(2^64) Rijndael tower & Gf1-base Components extension.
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
        verify_field_axioms(&r64, &[&[0], &[1], &[0xDEAD_BEEF_CAFE_BABE], &[u64::MAX]]);

        let gf1 = Descriptor::gf1();
        let gf8_comp = gf1
            .append_binary_extension_words(3, &[1, 1, 0], Storage::Components)
            .unwrap();
        verify_field_axioms(&gf8_comp, &[&[0], &[1], &[2], &[7]]);
    }

    #[test]
    fn wide_1024_bit_prime_and_cubic_extension_axioms() {
        // 1024-bit prime? Let's use 256-bit prime p25519 = 2^255 - 19 and cubic extension t^3 - 2 = 0?
        // Wait: 25519 = 3 * k + 1? (2^255 - 19) mod 3 = (2 - 1) = 1 mod 3! Need a cubic non-residue mod p25519:
        // Check 2^((p-1)/3) != 1: let's test small c in 2..20 in test or 2^255 - 19 with x^2 + 1 (since 2^255-19 ≡ 1 mod 4 -> -1 is QR, x^2 + 2: 2 is QNR since p ≡ 5 mod 8!).
        let p25519 = [
            0xFFFF_FFFF_FFFF_FFEDu64,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        let fp = Descriptor::prime(&p25519, 256, 4, PrimePresentation::Residue).unwrap();
        // t^2 - 2 = t^2 + (p - 2): constant term = p - 2, linear term = 0.
        let mut c0 = p25519;
        c0[0] -= 2;
        let mut flat = [0u64; 8];
        flat[..4].copy_from_slice(&c0);
        let fp2 = fp
            .append_extension_flat(2, &flat, Storage::Components)
            .unwrap();
        let e0 = [0u64; 8];
        let e1 = [1, 0, 0, 0, 0, 0, 0, 0];
        let e2 = [7, 11, 13, 17, 19, 23, 29, 31];
        verify_field_axioms(&fp2, &[&e0, &e1, &e2]);

        // Full 1024-bit prime p = 2^1024 - 105: base field + quadratic t^2 + 1 + cubic t^3 - 2.
        let mut p1024 = [u64::MAX; 16];
        p1024[0] = u64::MAX - 104;
        let f1024 = Descriptor::prime(&p1024, 1024, 16, PrimePresentation::Residue).unwrap();
        let mut s_1024 = [0u64; 16];
        s_1024[0] = 0xDEAD_BEEF_CAFE_BABE;
        s_1024[15] = 0x1234_5678_9ABC_DEF0;
        verify_field_axioms(
            &f1024,
            &[
                &[0u64; 16],
                &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &s_1024,
            ],
        );

        let mut c_quad = [0u64; 32];
        c_quad[0] = 1; // t^2 + 1 (since p1024 ≡ 3 mod 4)
        let f1024_2 = f1024
            .append_extension_flat(2, &c_quad, Storage::Components)
            .unwrap();
        let mut q0 = [0u64; 32];
        q0[0] = 1;
        let mut q1 = [0u64; 32];
        q1[0] = 7;
        q1[16] = 11;
        q1[31] = 3;
        verify_field_axioms(&f1024_2, &[&[0u64; 32], &q0, &q1]);

        let mut c0_1024 = p1024;
        c0_1024[0] -= 2; // t^3 - 2 (p1024 ≡ 1 mod 3 and 2^((p-1)/3) != 1)
        let mut c_cubic = [0u64; 48];
        c_cubic[..16].copy_from_slice(&c0_1024);
        let f1024_3 = f1024
            .append_extension_flat(3, &c_cubic, Storage::Components)
            .unwrap();
        let mut b0 = [0u64; 48];
        b0[0] = 1;
        let mut b1 = [0u64; 48];
        b1[0] = 5;
        b1[16] = 9;
        b1[32] = 13;
        verify_field_axioms(&f1024_3, &[&[0u64; 48], &b0, &b1]);

        // Binary cubic extension GF((2^8)^3) with t^3 + t + 1 over AES (exercises non-quadratic word_inv).
        let aes = Descriptor::polynomial(8, 0x11B).unwrap();
        let gf24 = aes
            .append_binary_extension_words(3, &[1, 1, 0], Storage::Packed { width: 32 })
            .unwrap();
        verify_field_axioms(&gf24, &[&[0], &[1], &[0x0200], &[0x00AB_CDEF]]);
    }

    #[test]
    fn maps_coordinates_and_trace_norm_transitivity() {
        // F_5 -> F_25 -> F_625
        let f5 = Descriptor::prime(&[5], 8, 1, PrimePresentation::Residue).unwrap();
        let f5_quad = f5
            .append_extension_flat(2, &[3, 0], Storage::Components)
            .unwrap();
        let f5_quartic = f5_quad
            .append_extension_flat(2, &[0, 4, 0, 0], Storage::Components)
            .unwrap();

        let mut img_sub = [0u64; 8 * MAX_ELEM_WORDS];
        let c1 = canonical_embedding_images(&f5, &f5_quad, &mut img_sub).unwrap();
        let mut img_25_625 = [0u64; 8 * MAX_ELEM_WORDS];
        let c2 = canonical_embedding_images(&f5_quad, &f5_quartic, &mut img_25_625).unwrap();
        let mut img_full = [0u64; 8 * MAX_ELEM_WORDS];
        let c3 = canonical_embedding_images(&f5, &f5_quartic, &mut img_full).unwrap();
        assert!(relations_hold(&f5, &f5_quad, &img_sub, c1));
        assert!(relations_hold(&f5_quad, &f5_quartic, &img_25_625, c2));
        assert!(relations_hold(&f5, &f5_quartic, &img_full, c3));

        // Trace transitivity: Tr_{F625/F5}(x) == Tr_{F25/F5}(Tr_{F625/F25}(x))
        let x = [2u64, 3, 4, 1];
        let mut tr_25 = [0u64; 2];
        let mut tr_5_via_25 = [0u64; 1];
        let mut tr_5_direct = [0u64; 1];
        relative_trace(&f5_quad, &f5_quartic, &img_25_625, c2, &x, &mut tr_25).unwrap();
        relative_trace(&f5, &f5_quad, &img_sub, c1, &tr_25, &mut tr_5_via_25).unwrap();
        relative_trace(&f5, &f5_quartic, &img_full, c3, &x, &mut tr_5_direct).unwrap();
        assert_eq!(tr_5_via_25, tr_5_direct);

        // Norm transitivity: N_{F625/F5}(x) == N_{F25/F5}(N_{F625/F25}(x))
        let mut n_25 = [0u64; 2];
        let mut n_5_via_25 = [0u64; 1];
        let mut n_5_direct = [0u64; 1];
        relative_norm(&f5_quad, &f5_quartic, &img_25_625, c2, &x, &mut n_25).unwrap();
        relative_norm(&f5, &f5_quad, &img_sub, c1, &n_25, &mut n_5_via_25).unwrap();
        relative_norm(&f5, &f5_quartic, &img_full, c3, &x, &mut n_5_direct).unwrap();
        assert_eq!(n_5_via_25, n_5_direct);

        // Normative relative coordinates round-trip in F_625 over F_5 and F_25.
        let mut coords_mid = [0u64; 4];
        to_coordinates(&f5_quad, &f5_quartic, &img_25_625, c2, &x, &mut coords_mid).unwrap();
        assert_eq!(coords_mid, x); // direct structural extension matches components!
        let mut back = [0u64; 4];
        from_coordinates(
            &f5_quad,
            &f5_quartic,
            &img_25_625,
            c2,
            &coords_mid,
            &mut back,
        )
        .unwrap();
        assert_eq!(back, x);

        let mut coords_base = [0u64; 4];
        to_coordinates(&f5, &f5_quartic, &img_full, c3, &x, &mut coords_base).unwrap();
        from_coordinates(&f5, &f5_quartic, &img_full, c3, &coords_base, &mut back).unwrap();
        assert_eq!(back, x);

        // Binary ladder: AES (8) -> Rijndael16 (16) -> coordinates roundtrip.
        let aes = Descriptor::polynomial(8, 0x11B).unwrap();
        let r16 = aes
            .append_binary_extension_words(2, &[0x20, 0x01], Storage::Packed { width: 16 })
            .unwrap();
        let mut img_aes_r16 = [0u64; 8];
        let cb = canonical_embedding_images(&aes, &r16, &mut img_aes_r16).unwrap();
        assert!(relations_hold(&aes, &r16, &img_aes_r16, cb));
        let val = [0xBEEFu64];
        let mut c_bin = [0u64; 2];
        to_coordinates(&aes, &r16, &img_aes_r16, cb, &val, &mut c_bin).unwrap();
        assert_eq!(c_bin, [0xEF, 0xBE]);
        let mut r_bin = [0u64; 1];
        from_coordinates(&aes, &r16, &img_aes_r16, cb, &c_bin, &mut r_bin).unwrap();
        assert_eq!(r_bin, val);
    }
}
