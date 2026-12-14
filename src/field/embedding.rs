//! Core field map engine (`Embedding`, `Isomorphism`, `Compose`, `ImageError`)
//! backing the [`maps`](crate::maps) facade.

mod ladder;
mod linalg;
mod quadratic;

use core::fmt;
use core::marker::PhantomData;

use crate::__private::{DescNode, Descriptor, FieldDesc, MAX_EXT_COEFF_WORDS, MAX_PRIME_LIMBS};
use crate::field::binary_family::{apply_basis_u8, low_mask};
use crate::field::{Elem, Field, FieldElem, Validate};
use crate::int::Nat;

// ---------------------------------------------------------------------------
// Public error and sealing/composition traits
// ---------------------------------------------------------------------------

/// Errors returned when validating explicit generator images in `from_images`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageError {
    /// Supplied generator-image count differs from the source tower level count.
    WrongCount {
        /// Expected number of level images.
        expected: usize,
        /// Supplied number of level images.
        actual: usize,
    },
    /// Generator image at `level` fails a transported defining relation.
    InvalidRelation {
        /// Index of the failing source level.
        level: usize,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongCount { expected, actual } => {
                write!(
                    formatter,
                    "wrong generator image count: expected {expected}, got {actual}"
                )
            }
            Self::InvalidRelation { level } => {
                write!(formatter, "generator image at level {level} fails relation")
            }
        }
    }
}

impl core::error::Error for ImageError {}

mod compose_private {
    pub trait Sealed {}
}

/// Sealed trait unifying sequential composition across [`Embedding`] and [`Isomorphism`].
///
/// Implemented solely for the four pairs:
/// - `Embedding<S, T>` with `Embedding<T, U>` -> `Embedding<S, U>`
/// - `Embedding<S, T>` with `Isomorphism<T, U>` -> `Embedding<S, U>`
/// - `Isomorphism<S, T>` with `Embedding<T, U>` -> `Embedding<S, U>`
/// - `Isomorphism<S, T>` with `Isomorphism<T, U>` -> `Isomorphism<S, U>`
#[allow(private_bounds)]
pub trait Compose<Rhs>: compose_private::Sealed {
    /// Resulting composed map type.
    type Output;

    /// Composes `self` followed by `rhs` (`x -> rhs(self(x))`).
    #[must_use]
    fn then(&self, rhs: &Rhs) -> Self::Output;
}

// ---------------------------------------------------------------------------
// Const descriptor helpers (cross-nominal structural matching & tower metadata)
// ---------------------------------------------------------------------------

#[inline]
const fn nat_eq(a: &Nat<'_>, b: &Nat<'_>) -> bool {
    let len = a.limb_len();
    if len != b.limb_len() {
        return false;
    }
    let mut i = 0usize;
    while i < len {
        if a.limb(i) != b.limb(i) {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
const fn bytes8_eq(a: [u8; 8], b: [u8; 8]) -> bool {
    let mut i = 0usize;
    while i < 8 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
const fn basis_tag_eq(a: crate::__private::BasisTag, b: crate::__private::BasisTag) -> bool {
    use crate::__private::BasisTag;
    match (a, b) {
        (BasisTag::Normal { element: e1 }, BasisTag::Normal { element: e2 }) => e1 == e2,
        (BasisTag::Cantor { seed: s1 }, BasisTag::Cantor { seed: s2 }) => s1 == s2,
        _ => false,
    }
}

/// Returns `1` in the binary coordinate layout rooted at `at` in `desc`.
pub(super) const fn word_one(desc: &Descriptor, at: u8) -> u64 {
    match desc.nodes[at as usize] {
        DescNode::Basis { from_base, .. } => apply_basis_u8(from_base, 1) as u64,
        DescNode::Extension {
            base,
            characteristic_is_two: true,
            ..
        } => word_one(desc, base),
        _ => 1,
    }
}

const fn same_prime_node(
    m1: &[u64; MAX_PRIME_LIMBS],
    l1: u8,
    m2: &[u64; MAX_PRIME_LIMBS],
    l2: u8,
) -> bool {
    if l1 != l2 {
        return false;
    }
    let mut i = 0usize;
    while i < (l1 as usize) {
        if m1[i] != m2[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn same_extension_node(a: &Descriptor, idx_a: u8, b: &Descriptor, idx_b: u8) -> bool {
    let (
        DescNode::Extension {
            base: b1,
            relative_degree: rd1,
            total_degree: td1,
            characteristic_is_two: c1,
            prime_limbs: pl1,
            base_degree: bd1,
            base_words: bw1,
            coefficients: cf1,
            ..
        },
        DescNode::Extension {
            base: b2,
            relative_degree: rd2,
            total_degree: td2,
            characteristic_is_two: c2,
            prime_limbs: pl2,
            base_degree: bd2,
            base_words: bw2,
            coefficients: cf2,
            ..
        },
    ) = (a.nodes[idx_a as usize], b.nodes[idx_b as usize])
    else {
        return false;
    };
    if rd1 != rd2 || td1 != td2 || c1 != c2 || pl1 != pl2 || bd1 != bd2 || bw1 != bw2 {
        return false;
    }
    let used = if c1 {
        rd1 as usize
    } else {
        (td1 as usize) * (pl1 as usize)
    };
    let mut i = 0usize;
    while i < used {
        if cf1[i] != cf2[i] {
            return false;
        }
        i += 1;
    }
    same_structure_at(a, b1, b, b2)
}

/// Checks whether the algebraic presentation subtree `(a, idx_a)` matches
/// `(b, idx_b)` independently of nominal Rust types, storage strategies
/// (`Packed` vs `Components`), or prime word widths/fold tags.
pub(super) const fn same_structure_at(
    a: &Descriptor,
    idx_a: u8,
    b: &Descriptor,
    idx_b: u8,
) -> bool {
    match (a.nodes[idx_a as usize], b.nodes[idx_b as usize]) {
        (DescNode::Gf1, DescNode::Gf1) => true,
        (
            DescNode::Prime {
                modulus: m1,
                modulus_limbs: l1,
                ..
            },
            DescNode::Prime {
                modulus: m2,
                modulus_limbs: l2,
                ..
            },
        ) => same_prime_node(&m1, l1, &m2, l2),
        (
            DescNode::Polynomial {
                degree: d1,
                poly: p1,
            },
            DescNode::Polynomial {
                degree: d2,
                poly: p2,
            },
        ) => d1 == d2 && p1 == p2,
        (
            DescNode::Basis {
                base: b1,
                kind: k1,
                to_base: tb1,
                from_base: fb1,
            },
            DescNode::Basis {
                base: b2,
                kind: k2,
                to_base: tb2,
                from_base: fb2,
            },
        ) => {
            basis_tag_eq(k1, k2)
                && bytes8_eq(tb1, tb2)
                && bytes8_eq(fb1, fb2)
                && same_structure_at(a, b1, b, b2)
        }
        (DescNode::Extension { .. }, DescNode::Extension { .. }) => {
            same_extension_node(a, idx_a, b, idx_b)
        }
        _ => false,
    }
}

/// Whether `T` descends purely through `Extension` nodes (no `Basis` wrapper
/// above `S`) to a node structurally identical to `S`.
const fn has_only_extensions_above<S: Field, T: Field>() -> bool {
    let target = &T::DESC;
    let source = &S::DESC;
    let mut cur = target.root;
    while let DescNode::Extension { base, .. } = target.nodes[cur as usize] {
        if same_structure_at(target, base, source, source.root) {
            return true;
        }
        cur = base;
    }
    false
}

// ---------------------------------------------------------------------------
// Generator levels over `Descriptor`
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelKind {
    Extension,
    Polynomial { degree: u8, poly: u128 },
    Basis { poly: u8 },
}

#[derive(Clone, Copy)]
struct Level {
    kind: LevelKind,
    node: u8,
    base: Option<u8>,
    abs_degree: u32,
    base_degree: u32,
    span_offset: usize,
}

fn collect_levels(
    desc: &Descriptor,
    root: u8,
    offset: usize,
    out: &mut [Level; 8],
    count: &mut usize,
) {
    let push = |level: Level, out: &mut [Level; 8], count: &mut usize| {
        assert!(*count < 8, "a presentation holds at most eight levels");
        out[*count] = level;
        *count += 1;
    };
    match desc.nodes[root as usize] {
        DescNode::Unused | DescNode::Gf1 | DescNode::Prime { .. } => {}
        DescNode::Polynomial { degree, poly } => {
            if degree > 1 {
                push(
                    Level {
                        kind: LevelKind::Polynomial { degree, poly },
                        node: root,
                        base: None,
                        abs_degree: u32::from(degree),
                        base_degree: 1,
                        span_offset: offset,
                    },
                    out,
                    count,
                );
            }
        }
        DescNode::Basis { base, .. } => {
            let deg = desc.degree_at(base);
            push(
                Level {
                    kind: LevelKind::Basis { poly: base },
                    node: root,
                    base: None,
                    abs_degree: deg,
                    base_degree: 1,
                    span_offset: offset,
                },
                out,
                count,
            );
        }
        DescNode::Extension {
            base,
            total_degree,
            base_degree,
            ..
        } => {
            collect_levels(desc, base, offset, out, count);
            push(
                Level {
                    kind: LevelKind::Extension,
                    node: root,
                    base: Some(base),
                    abs_degree: u32::from(total_degree),
                    base_degree: u32::from(base_degree),
                    span_offset: offset,
                },
                out,
                count,
            );
        }
    }
}

fn levels(desc: &Descriptor) -> ([Level; 8], usize) {
    let mut out = [Level {
        kind: LevelKind::Extension,
        node: u8::MAX,
        base: None,
        abs_degree: 0,
        base_degree: 0,
        span_offset: usize::MAX,
    }; 8];
    let mut count = 0usize;
    collect_levels(desc, desc.root, 0, &mut out, &mut count);
    (out, count)
}

fn level_of(levels: &[Level; 8], count: usize, node: u8) -> Option<usize> {
    levels[..count].iter().position(|lvl| lvl.node == node)
}

/// Writes the multiplicative identity `1` of the presentation rooted at `at`
/// into flattened `u64` words (`out[..elem_words(at)]`).
fn write_one_words(desc: &Descriptor, at: u8, out: &mut [u64]) {
    out.fill(0);
    if desc.is_binary() {
        out[0] = word_one(desc, at);
    } else {
        // In every odd-characteristic tower, `ONE` has `[1, 0, ..., 0]` at prime
        // coordinate 0 (`out[0] = 1`).
        out[0] = 1;
    }
}

/// Writes the flattened coordinate words of `level`'s generator into `out`.
fn write_generator_words(desc: &Descriptor, level: &Level, out: &mut [u64]) {
    out.fill(0);
    if desc.is_binary() {
        let shift = level.span_offset;
        let word = match level.kind {
            LevelKind::Polynomial { .. } => 2u64,
            LevelKind::Basis { .. } => {
                let DescNode::Basis { from_base, .. } = desc.nodes[level.node as usize] else {
                    unreachable!("basis level must point to Basis node");
                };
                u64::from(apply_basis_u8(from_base, 2))
            }
            LevelKind::Extension => {
                let base_node = level.base.expect("extension level has a base");
                word_one(desc, base_node) << level.base_degree
            }
        };
        out[0] = word << shift;
        return;
    }
    // Odd characteristic: only `LevelKind::Extension` exists.
    let DescNode::Extension { base_words, .. } = desc.nodes[level.node as usize] else {
        unreachable!("odd-characteristic level must be an Extension node");
    };
    let bw = usize::from(base_words);
    let base_node = level.base.expect("extension level has a base");
    write_one_words(
        desc,
        base_node,
        &mut out[level.span_offset + bw..level.span_offset + 2 * bw],
    );
}

#[inline]
fn level_elem<F: Field>(desc: &Descriptor, level: &Level) -> Elem<F> {
    let mut words = [0u64; MAX_EXT_COEFF_WORDS];
    let ew = desc.element_words();
    write_generator_words(desc, level, &mut words[..ew]);
    F::elem_from_u64_words(&words[..ew])
}

// ---------------------------------------------------------------------------
// Evaluation, relation validation, and structural lift engine
// ---------------------------------------------------------------------------

#[inline]
fn lift_prime_limbs<F: Field>(limbs: &[u64]) -> Elem<F> {
    let nat = Nat::from_limbs(limbs);
    if nat.is_zero() {
        return Elem::<F>::ZERO;
    }
    if nat.limb_len() == 1 && nat.limb(0) == 1 {
        return Elem::<F>::ONE;
    }
    Elem::<F>::from_residue(nat).expect("equal-characteristic prime coordinate fits target field")
}

#[inline]
fn horner_bits<T: Field>(image: Elem<T>, word: u64, degree: u32) -> Elem<T> {
    let mut acc = Elem::<T>::ZERO;
    let mut i = degree;
    while i > 0 {
        i -= 1;
        if !acc.is_zero() {
            acc *= image;
        }
        if ((word >> i) & 1) != 0 {
            acc += Elem::<T>::ONE;
        }
    }
    acc
}

fn embed_words<T: Field>(
    desc: &Descriptor,
    at: u8,
    words: &[u64],
    levels: &[Level; 8],
    count: usize,
    images: &[Elem<T>],
) -> Elem<T> {
    match desc.nodes[at as usize] {
        DescNode::Gf1 => {
            if (words[0] & 1) == 0 {
                Elem::<T>::ZERO
            } else {
                Elem::<T>::ONE
            }
        }
        DescNode::Prime { modulus_limbs, .. } => {
            lift_prime_limbs::<T>(&words[..usize::from(modulus_limbs)])
        }
        DescNode::Polynomial { degree, .. } => {
            let image =
                images[level_of(levels, count, at).expect("polynomial level owns an image")];
            horner_bits(image, words[0], u32::from(degree))
        }
        DescNode::Basis { base, to_base, .. } => {
            let poly_deg = desc.degree_at(base);
            #[allow(clippy::cast_possible_truncation)]
            let poly_word = u64::from(apply_basis_u8(to_base, words[0] as u8));
            let image = images[level_of(levels, count, at).expect("basis level owns an image")];
            horner_bits(image, poly_word, poly_deg)
        }
        DescNode::Extension {
            base,
            relative_degree,
            characteristic_is_two,
            base_degree,
            base_words,
            ..
        } => {
            let image = images[level_of(levels, count, at).expect("extension level owns an image")];
            let rel = usize::from(relative_degree);
            if characteristic_is_two {
                let bd = u32::from(base_degree);
                let mask = low_mask(bd);
                let mut acc = Elem::<T>::ZERO;
                let mut j = rel;
                while j > 0 {
                    j -= 1;
                    #[allow(clippy::cast_possible_truncation)]
                    let chunk = (words[0] >> ((j as u32) * bd)) & mask;
                    let comp = embed_words(desc, base, &[chunk], levels, count, images);
                    if acc.is_zero() {
                        acc = comp;
                    } else {
                        acc = acc * image + comp;
                    }
                }
                acc
            } else {
                let bw = usize::from(base_words);
                let mut acc = Elem::<T>::ZERO;
                let mut j = rel;
                while j > 0 {
                    j -= 1;
                    let comp = embed_words(
                        desc,
                        base,
                        &words[j * bw..(j + 1) * bw],
                        levels,
                        count,
                        images,
                    );
                    if acc.is_zero() {
                        acc = comp;
                    } else {
                        acc = acc * image + comp;
                    }
                }
                acc
            }
        }
        DescNode::Unused => unreachable!("embed_words visited Unused node"),
    }
}

fn check_relations<T: Field>(
    desc: &Descriptor,
    levels: &[Level; 8],
    count: usize,
    images: &[Elem<T>],
) -> Result<(), usize> {
    for (l, level) in levels[..count].iter().enumerate() {
        match desc.nodes[level.node as usize] {
            DescNode::Polynomial { degree, poly } => {
                if !eval_monic_binary_poly(images[l], poly, degree).is_zero() {
                    return Err(l);
                }
            }
            DescNode::Basis { base, .. } => {
                let DescNode::Polynomial { degree, poly } = desc.nodes[base as usize] else {
                    unreachable!("basis node base must be Polynomial");
                };
                if !eval_monic_binary_poly(images[l], poly, degree).is_zero() {
                    return Err(l);
                }
            }
            DescNode::Extension {
                base,
                relative_degree,
                characteristic_is_two,
                base_words,
                coefficients,
                ..
            } => {
                let rel = usize::from(relative_degree);
                let mut acc = Elem::<T>::ONE;
                let mut j = rel;
                while j > 0 {
                    j -= 1;
                    let coeff = if characteristic_is_two {
                        embed_words(desc, base, &[coefficients[j]], levels, count, images)
                    } else {
                        let bw = usize::from(base_words);
                        embed_words(
                            desc,
                            base,
                            &coefficients[j * bw..(j + 1) * bw],
                            levels,
                            count,
                            images,
                        )
                    };
                    acc = acc * images[l] + coeff;
                }
                if !acc.is_zero() {
                    return Err(l);
                }
            }
            DescNode::Unused | DescNode::Gf1 | DescNode::Prime { .. } => {
                unreachable!("invalid level node kind");
            }
        }
    }
    Ok(())
}

#[inline]
fn eval_monic_binary_poly<T: Field>(image: Elem<T>, poly: u128, degree: u8) -> Elem<T> {
    let mut acc = Elem::<T>::ONE;
    let mut i = degree;
    while i > 0 {
        i -= 1;
        acc *= image;
        if ((poly >> i) & 1) != 0 {
            acc += Elem::<T>::ONE;
        }
    }
    acc
}

fn structural_images<T: Field>(
    source_desc: &Descriptor,
    source_levels: &[Level; 8],
    source_count: usize,
    target_desc: &Descriptor,
) -> Option<([Elem<T>; 8], usize)> {
    let mut uppers = [0u8; 8];
    let mut upper_count = 0usize;
    let mut cur = target_desc.root;
    loop {
        if same_structure_at(target_desc, cur, source_desc, source_desc.root) {
            break;
        }
        match target_desc.nodes[cur as usize] {
            DescNode::Extension { base, .. } | DescNode::Basis { base, .. } => {
                assert!(
                    upper_count < 8,
                    "a tower descent visits at most eight nodes"
                );
                uppers[upper_count] = cur;
                upper_count += 1;
                cur = base;
            }
            _ => return None,
        }
    }
    let sw = source_desc.element_words();
    let tw = target_desc.element_words();
    let mut images = [Elem::<T>::ZERO; 8];
    for l in 0..source_count {
        let mut words = [0u64; MAX_EXT_COEFF_WORDS];
        write_generator_words(source_desc, &source_levels[l], &mut words[..sw]);
        let mut u = upper_count;
        while u > 0 {
            u -= 1;
            if let DescNode::Basis { from_base, .. } = target_desc.nodes[uppers[u] as usize] {
                #[allow(clippy::cast_possible_truncation)]
                {
                    words[0] = u64::from(apply_basis_u8(from_base, words[0] as u8));
                }
            }
        }
        images[l] = T::elem_from_u64_words(&words[..tw]);
    }
    Some((images, source_count))
}

fn is_structural_images<S: Field, T: Field>(
    source_levels: &[Level; 8],
    source_count: usize,
    stored: &[Elem<T>; 8],
) -> bool {
    let Some((expected, _)) =
        structural_images::<T>(&S::DESC, source_levels, source_count, &T::DESC)
    else {
        return false;
    };
    stored[..source_count] == expected[..source_count]
}

fn embed_with_images<S: Field, T: Field>(images: &[Elem<T>], value: Elem<S>) -> Elem<T> {
    if S::DEGREE == 1 {
        let mut buf = [0u64; MAX_PRIME_LIMBS];
        let len = S::to_residue_u64_or_limbs(value.internal(), &mut buf)
            .expect("degree-one field element is a prime residue");
        return lift_prime_limbs::<T>(&buf[..len]);
    }
    let desc = &S::DESC;
    let (source_levels, source_count) = levels(desc);
    let mut words = [0u64; MAX_EXT_COEFF_WORDS];
    let sw = desc.element_words();
    S::elem_to_u64_words(value, &mut words[..sw]);
    embed_words(
        desc,
        desc.root,
        &words[..sw],
        &source_levels,
        source_count,
        images,
    )
}

#[inline]
fn unit_basis_elem<S: Field>(coord_idx: usize) -> Elem<S> {
    let mut words = [0u64; MAX_EXT_COEFF_WORDS];
    let sw = S::DESC.element_words();
    if S::DESC.is_binary() {
        words[0] = 1u64 << coord_idx;
    } else {
        let pl = S::DESC.characteristic().1;
        words[coord_idx * pl] = 1;
    }
    S::elem_from_u64_words(&words[..sw])
}

/// Restricts `x` to `S` through explicit `images` via prime-subfield linear algebra.
fn restrict_via_linalg<S: Field, T: Field>(images: &[Elem<T>], x: Elem<T>) -> Option<Elem<S>> {
    if S::DEGREE == 1 {
        let mut buf = [0u64; MAX_PRIME_LIMBS];
        let len = T::to_residue_u64_or_limbs(x.internal(), &mut buf)?;
        return Some(lift_prime_limbs::<S>(&buf[..len]));
    }
    let m = S::DEGREE as usize;
    let n = T::DEGREE as usize;
    if T::DESC.is_binary() {
        let mut basis = [0u64; 64];
        let mut tmp = [0u64; 1];
        for (a, slot) in basis.iter_mut().enumerate().take(m) {
            let img = embed_with_images::<S, T>(images, unit_basis_elem::<S>(a));
            T::elem_to_u64_words(img, &mut tmp);
            *slot = tmp[0];
        }
        T::elem_to_u64_words(x, &mut tmp);
        let span = linalg::BinarySpan::from_basis(&basis[..m]);
        let sol = span.decompose(tmp[0])?;
        return Some(S::elem_from_u64_words(&[sol]));
    }
    let pl = T::DESC.characteristic().1;
    let tw = n * pl;
    let mut out_elem = Elem::<S>::ZERO;
    let ok = linalg::solve_odd_system::<S::Prime, _, _>(
        n,
        m,
        1,
        |stride, mat| {
            let mut tmp = [0u64; MAX_EXT_COEFF_WORDS];
            for col in 0..m {
                let img = embed_with_images::<S, T>(images, unit_basis_elem::<S>(col));
                T::elem_to_u64_words(img, &mut tmp[..tw]);
                for row in 0..n {
                    mat[row * stride + col] =
                        lift_prime_limbs::<S::Prime>(&tmp[row * pl..(row + 1) * pl]);
                }
            }
            T::elem_to_u64_words(x, &mut tmp[..tw]);
            for row in 0..n {
                mat[row * stride + m] =
                    lift_prime_limbs::<S::Prime>(&tmp[row * pl..(row + 1) * pl]);
            }
        },
        |stride, mat| {
            let mut s_words = [0u64; MAX_EXT_COEFF_WORDS];
            for col in 0..m {
                S::Prime::elem_to_u64_words(
                    mat[col * stride + m],
                    &mut s_words[col * pl..(col + 1) * pl],
                );
            }
            out_elem = S::elem_from_u64_words(&s_words[..m * pl]);
        },
    );
    if ok { Some(out_elem) } else { None }
}

/// Computes `reverse` images of `T`'s generators inside `S` for `Isomorphism`.
fn compute_iso_reverse<S: Field, T: Field>(forward: &[Elem<T>]) -> ([Elem<S>; 8], usize) {
    let target_desc = &T::DESC;
    let (target_levels, target_count) = levels(target_desc);
    if target_count == 0 {
        return ([Elem::<S>::ZERO; 8], 0);
    }
    let n = T::DEGREE as usize;
    let mut reverse = [Elem::<S>::ZERO; 8];
    if T::DESC.is_binary() {
        let mut basis = [0u64; 64];
        let mut tmp = [0u64; 1];
        for (a, slot) in basis.iter_mut().enumerate().take(n) {
            let img = embed_with_images::<S, T>(forward, unit_basis_elem::<S>(a));
            T::elem_to_u64_words(img, &mut tmp);
            *slot = tmp[0];
        }
        let span = linalg::BinarySpan::from_basis(&basis[..n]);
        for (l, slot) in reverse.iter_mut().enumerate().take(target_count) {
            let target_gen = level_elem::<T>(target_desc, &target_levels[l]);
            T::elem_to_u64_words(target_gen, &mut tmp);
            let sol = span
                .decompose(tmp[0])
                .expect("target generator lies in isomorphism image");
            *slot = S::elem_from_u64_words(&[sol]);
        }
        return (reverse, target_count);
    }
    let pl = T::DESC.characteristic().1;
    let tw = n * pl;
    let ok = linalg::solve_odd_system::<S::Prime, _, _>(
        n,
        n,
        target_count,
        |stride, mat| {
            let mut tmp = [0u64; MAX_EXT_COEFF_WORDS];
            for col in 0..n {
                let img = embed_with_images::<S, T>(forward, unit_basis_elem::<S>(col));
                T::elem_to_u64_words(img, &mut tmp[..tw]);
                for row in 0..n {
                    mat[row * stride + col] =
                        lift_prime_limbs::<S::Prime>(&tmp[row * pl..(row + 1) * pl]);
                }
            }
            for k in 0..target_count {
                let target_gen = level_elem::<T>(target_desc, &target_levels[k]);
                T::elem_to_u64_words(target_gen, &mut tmp[..tw]);
                for row in 0..n {
                    mat[row * stride + n + k] =
                        lift_prime_limbs::<S::Prime>(&tmp[row * pl..(row + 1) * pl]);
                }
            }
        },
        |stride, mat| {
            for (k, slot) in reverse.iter_mut().enumerate().take(target_count) {
                let mut s_words = [0u64; MAX_EXT_COEFF_WORDS];
                for a in 0..n {
                    S::Prime::elem_to_u64_words(
                        mat[a * stride + n + k],
                        &mut s_words[a * pl..(a + 1) * pl],
                    );
                }
                *slot = S::elem_from_u64_words(&s_words[..n * pl]);
            }
        },
    );
    assert!(ok, "target generator lies in isomorphism image");
    (reverse, target_count)
}

// ---------------------------------------------------------------------------
// Normative relative basis helpers
// ---------------------------------------------------------------------------

#[inline]
const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
const fn lcm_u32(a: u32, b: u32) -> u32 {
    (a / gcd_u32(a, b)) * b
}

fn relative_radices(m: u32, target_levels: &[Level; 8], target_count: usize) -> [u32; 8] {
    let mut radices = [1u32; 8];
    let mut prev_lcm = m;
    for (slot, lvl) in radices.iter_mut().zip(target_levels[..target_count].iter()) {
        let cur_lcm = lcm_u32(m, lvl.abs_degree);
        *slot = cur_lcm / prev_lcm;
        prev_lcm = cur_lcm;
    }
    radices
}

fn small_pow<F: Field>(mut base: Elem<F>, mut exp: usize) -> Elem<F> {
    let mut acc = Elem::<F>::ONE;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base = base.square();
        }
    }
    acc
}

fn compute_basis_element<S: Field, T: Field>(index: usize) -> Elem<T> {
    let target_desc = &T::DESC;
    let (target_levels, target_count) = levels(target_desc);
    let radices = relative_radices(S::DEGREE, &target_levels, target_count);
    let mut acc = Elem::<T>::ONE;
    let mut rem = index;
    for i in 0..target_count {
        let ri = radices[i] as usize;
        let exp = rem % ri;
        rem /= ri;
        if exp > 0 {
            let lvl_gen = level_elem::<T>(target_desc, &target_levels[i]);
            let factor = if exp == 1 {
                lvl_gen
            } else {
                small_pow(lvl_gen, exp)
            };
            acc *= factor;
        }
    }
    acc
}

fn eval_basis_horner<S: Field, T: Field>(
    images: &[Elem<T>],
    coords: &[Elem<S>],
    gens: &[Elem<T>],
    radices: &[u32],
) -> Elem<T> {
    if radices.is_empty() {
        return embed_with_images::<S, T>(images, coords[0]);
    }
    let last = radices.len() - 1;
    let r_last = radices[last] as usize;
    let gen_last = gens[last];
    let chunk_len = coords.len() / r_last;
    let mut acc = Elem::<T>::ZERO;
    let mut e = r_last;
    while e > 0 {
        e -= 1;
        let term = eval_basis_horner(
            images,
            &coords[e * chunk_len..(e + 1) * chunk_len],
            &gens[..last],
            &radices[..last],
        );
        if acc.is_zero() {
            acc = term;
        } else {
            acc = acc * gen_last + term;
        }
    }
    acc
}

fn to_coordinates_linalg<S: Field, T: Field>(images: &[Elem<T>], dst: &mut [Elem<S>], x: Elem<T>) {
    let m = S::DEGREE as usize;
    let n = T::DEGREE as usize;
    let r = dst.len();
    if T::DESC.is_binary() {
        let mut basis = [0u64; 64];
        let mut tmp = [0u64; 1];
        for a in 0..m {
            let ea = embed_with_images::<S, T>(images, unit_basis_elem::<S>(a));
            for j in 0..r {
                let bj = if j == 0 {
                    Elem::<T>::ONE
                } else {
                    compute_basis_element::<S, T>(j)
                };
                T::elem_to_u64_words(ea * bj, &mut tmp);
                basis[j * m + a] = tmp[0];
            }
        }
        T::elem_to_u64_words(x, &mut tmp);
        let span = linalg::BinarySpan::from_basis(&basis[..n]);
        let sol = span
            .decompose(tmp[0])
            .expect("relative basis spans target field");
        let mask = low_mask(S::DEGREE);
        for (j, slot) in dst.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let chunk = (sol >> ((j as u32) * S::DEGREE)) & mask;
            *slot = S::elem_from_u64_words(&[chunk]);
        }
        return;
    }

    let pl = T::DESC.characteristic().1;
    let tw = n * pl;
    let ok = linalg::solve_odd_system::<S::Prime, _, _>(
        n,
        n,
        1,
        |stride, mat| {
            let mut tmp = [0u64; MAX_EXT_COEFF_WORDS];
            for a in 0..m {
                let ea = embed_with_images::<S, T>(images, unit_basis_elem::<S>(a));
                for j in 0..r {
                    let col = j * m + a;
                    let bj = if j == 0 {
                        Elem::<T>::ONE
                    } else {
                        compute_basis_element::<S, T>(j)
                    };
                    T::elem_to_u64_words(ea * bj, &mut tmp[..tw]);
                    for row in 0..n {
                        mat[row * stride + col] =
                            lift_prime_limbs::<S::Prime>(&tmp[row * pl..(row + 1) * pl]);
                    }
                }
            }
            T::elem_to_u64_words(x, &mut tmp[..tw]);
            for row in 0..n {
                mat[row * stride + n] =
                    lift_prime_limbs::<S::Prime>(&tmp[row * pl..(row + 1) * pl]);
            }
        },
        |stride, mat| {
            for (j, slot) in dst.iter_mut().enumerate() {
                let mut s_words = [0u64; MAX_EXT_COEFF_WORDS];
                for a in 0..m {
                    let col = j * m + a;
                    S::Prime::elem_to_u64_words(
                        mat[col * stride + n],
                        &mut s_words[a * pl..(a + 1) * pl],
                    );
                }
                *slot = S::elem_from_u64_words(&s_words[..m * pl]);
            }
        },
    );
    assert!(ok, "relative basis spans target field");
}

// ---------------------------------------------------------------------------
// `Embedding<S, T>`
// ---------------------------------------------------------------------------

/// A prepared field embedding `S -> T` (`S::DEGREE < T::DEGREE`, `S::DEGREE | T::DEGREE`).
///
/// The map is fixed by the image in `T` of each generator level of `S` from the
/// prime subfield upward. Canonical inclusions from [`Embedding::canonical`]
/// commute across all covered triangles; maps built via [`Embedding::from_images`]
/// compose by transporting their actual images without shortcutting to a canonical map.
///
/// **Orientation note (Req 28):** Field embeddings do **not** preserve
/// multiplicative generators or roots of unity in general, except where frozen
/// by shipped-field fixtures.
///
/// Construction, cloning, and all evaluation and coordinate operations are
/// allocation-free with bounded stack usage.
pub struct Embedding<S: Field, T: Field> {
    images: [Elem<T>; 8],
    count: u8,
    structural: bool,
    phantom: PhantomData<fn() -> (S, T)>,
}

impl<S: Field, T: Field> Clone for Embedding<S, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            images: self.images,
            count: self.count,
            structural: self.structural,
            phantom: PhantomData,
        }
    }
}

impl<S: Field, T: Field> fmt::Debug for Embedding<S, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Embedding<{}, {}>", S::NAME, T::NAME)
    }
}

impl<S: Field, T: Field> Embedding<S, T> {
    /// Pair contract checked at compile time:
    /// 1. Both fields pass `Validate`.
    /// 2. Numeric characteristics match (`S::CHARACTERISTIC == T::CHARACTERISTIC`).
    /// 3. Source degree strictly divides target degree.
    const VALID: () = {
        let () = Validate::<S>::OK;
        let () = Validate::<T>::OK;
        assert!(
            nat_eq(&S::CHARACTERISTIC, &T::CHARACTERISTIC),
            "Embedding requires equal source and target characteristics"
        );
        assert!(
            S::DEGREE != T::DEGREE,
            "Embedding requires distinct source and target degrees"
        );
        assert!(
            T::DEGREE.is_multiple_of(S::DEGREE),
            "Embedding requires the source degree to divide the target degree"
        );
    };

    const DIRECT_EXT: bool = has_only_extensions_above::<S, T>();

    const QUAD: Option<quadratic::ConjugationCoefficient> = {
        if quadratic::routes::<S, T>() {
            quadratic::conjugation_shape::<T>()
        } else {
            None
        }
    };

    const QUAD_FROBENIUS: bool = {
        match Self::QUAD {
            Some(_) => !quadratic::is_tiny_gf4::<S, T>(),
            None => false,
        }
    };

    const QUAD_CONTAINS: bool = {
        match Self::QUAD {
            Some(_) => !quadratic::is_tiny_gf4::<S, T>(),
            None => false,
        }
    };

    const QUAD_RESTRICT: bool = {
        match Self::QUAD {
            Some(_) => !quadratic::is_tiny_gf4::<S, T>(),
            None => false,
        }
    };

    const QUAD_TRACE: bool = Self::QUAD.is_some();
    const QUAD_NORM: bool = Self::QUAD.is_some();

    /// Prepares the canonical proper inclusion of `S` into `T`, returning
    /// `None` when no canonical map covers the pair.
    ///
    /// Canonical coverage includes:
    /// - any prime-subfield inclusion (`S::DEGREE == 1`),
    /// - any structural tower inclusion (including across distinct nominal types
    ///   sharing an algebraic presentation or equal-modulus prime subfields),
    /// - any characteristic-two pair covered by the frozen reference ladder.
    #[must_use]
    pub fn canonical() -> Option<Self> {
        let () = Self::VALID;
        let source_desc = &S::DESC;
        let target_desc = &T::DESC;
        let (source_levels, source_count) = levels(source_desc);
        if S::DEGREE == 1 {
            let structural =
                structural_images::<T>(source_desc, &source_levels, source_count, target_desc)
                    .is_some();
            return Some(Self {
                images: [Elem::<T>::ZERO; 8],
                count: 0,
                structural,
                phantom: PhantomData,
            });
        }
        if let Some((images, count)) =
            structural_images::<T>(source_desc, &source_levels, source_count, target_desc)
        {
            return Some(Self::checked(
                images,
                count,
                source_desc,
                &source_levels,
                source_count,
            ));
        }
        if source_desc.is_binary() && target_desc.is_binary() {
            let mut words = [0u64; 8];
            let mut tmp = [0u64; 1];
            for (l, slot) in words.iter_mut().enumerate().take(source_count) {
                write_generator_words(source_desc, &source_levels[l], &mut tmp);
                *slot = tmp[0];
            }
            if let Some(image_words) =
                ladder::canonical_images(source_desc, target_desc, &words[..source_count])
            {
                let mut images = [Elem::<T>::ZERO; 8];
                for (l, slot) in images.iter_mut().enumerate().take(source_count) {
                    *slot = T::elem_from_u64_words(&[image_words[l]]);
                }
                return Some(Self::checked(
                    images,
                    source_count,
                    source_desc,
                    &source_levels,
                    source_count,
                ));
            }
        }
        None
    }

    /// Prepares the proper inclusion fixed by explicit generator `images` in
    /// level order, validated against the source's transported defining relations.
    ///
    /// # Errors
    /// - [`ImageError::WrongCount`] if `images.len() != Self::image_count()`, checked
    ///   before examining any element in `images`.
    /// - [`ImageError::InvalidRelation`] if the generator image at `level` fails its
    ///   transported defining relation.
    pub fn from_images(images: &[Elem<T>]) -> Result<Self, ImageError> {
        let () = Self::VALID;
        let source_desc = &S::DESC;
        let (source_levels, source_count) = levels(source_desc);
        if images.len() != source_count {
            return Err(ImageError::WrongCount {
                expected: source_count,
                actual: images.len(),
            });
        }
        let mut stored = [Elem::<T>::ZERO; 8];
        stored[..source_count].copy_from_slice(images);
        if let Err(level) = check_relations(source_desc, &source_levels, source_count, &stored) {
            return Err(ImageError::InvalidRelation { level });
        }
        let structural = is_structural_images::<S, T>(&source_levels, source_count, &stored);
        Ok(Self {
            images: stored,
            #[allow(clippy::cast_possible_truncation)]
            count: source_count as u8,
            structural,
            phantom: PhantomData,
        })
    }

    fn checked(
        images: [Elem<T>; 8],
        count: usize,
        descriptor: &Descriptor,
        source_levels: &[Level; 8],
        level_count: usize,
    ) -> Self {
        assert_eq!(count, level_count, "a constructed map covers every level");
        assert!(
            check_relations(descriptor, source_levels, level_count, &images).is_ok(),
            "a constructed canonical image fails its transported relation"
        );
        let structural = is_structural_images::<S, T>(source_levels, level_count, &images);
        Self {
            images,
            #[allow(clippy::cast_possible_truncation)]
            count: count as u8,
            structural,
            phantom: PhantomData,
        }
    }

    /// Returns the stored target images of each source generator level, in
    /// the exact order accepted by [`from_images`](Self::from_images).
    #[must_use]
    pub fn to_images(&self) -> &[Elem<T>] {
        &self.images[..usize::from(self.count)]
    }

    /// Number of generator levels of the source field `S` (`0` for degree-1 prime fields).
    #[must_use]
    pub fn image_count() -> usize {
        let () = Self::VALID;
        levels(&S::DESC).1
    }

    /// Returns the `level`-th source tower generator (prime field upward).
    ///
    /// # Panics
    /// Panics if `level >= Self::image_count()`.
    #[must_use]
    pub fn source_generator(level: usize) -> Elem<S> {
        let () = Self::VALID;
        let desc = &S::DESC;
        let (source_levels, source_count) = levels(desc);
        assert!(
            level < source_count,
            "Embedding::source_generator: `level` {level} is not below image count {source_count}"
        );
        level_elem::<S>(desc, &source_levels[level])
    }

    /// Returns the relative extension degree `T::DEGREE / S::DEGREE`.
    #[must_use]
    pub fn relative_degree(&self) -> u32 {
        let _ = self.phantom;
        T::DEGREE / S::DEGREE
    }

    /// Embeds `x` from `S` into `T`.
    #[must_use]
    pub fn embed(&self, x: Elem<S>) -> Elem<T> {
        embed_with_images::<S, T>(self.to_images(), x)
    }

    /// Returns `true` iff `x` lies in the image `iota(S)` inside `T`.
    #[must_use]
    pub fn contains(&self, x: Elem<T>) -> bool {
        if Self::QUAD_CONTAINS
            && let Some(coeff) = Self::QUAD
            && self.structural
        {
            return quadratic::apply_conjugation::<S, T>(x, coeff) == x;
        }
        if Self::DIRECT_EXT && self.structural {
            return Self::restrict_direct(x).is_some();
        }
        self.restrict(x).is_some()
    }

    #[inline]
    fn restrict_direct(x: Elem<T>) -> Option<Elem<S>> {
        if T::DESC.is_binary() {
            let mut word = [0u64; 1];
            T::elem_to_u64_words(x, &mut word);
            if (word[0] >> S::DEGREE) != 0 {
                return None;
            }
            Some(S::elem_from_u64_words(&[word[0] & low_mask(S::DEGREE)]))
        } else {
            let sw = S::DESC.element_words();
            let tw = T::DESC.element_words();
            let mut words = [0u64; MAX_EXT_COEFF_WORDS];
            T::elem_to_u64_words(x, &mut words[..tw]);
            if words[sw..tw].iter().any(|&w| w != 0) {
                return None;
            }
            Some(S::elem_from_u64_words(&words[..sw]))
        }
    }

    /// Returns the preimage `s` such that `self.embed(s) == x`, or `None` if `x`
    /// lies outside the image of `self`.
    #[must_use]
    pub fn restrict(&self, x: Elem<T>) -> Option<Elem<S>> {
        if Self::QUAD_RESTRICT && Self::QUAD.is_some() && self.structural {
            return quadratic::restrict_quad::<S, T>(x);
        }
        if Self::DIRECT_EXT && self.structural {
            return Self::restrict_direct(x);
        }
        restrict_via_linalg::<S, T>(self.to_images(), x)
    }

    /// Computes the relative Frobenius endomorphism `x^|S|` in `T`.
    #[must_use]
    pub fn frobenius(&self, x: Elem<T>) -> Elem<T> {
        if Self::QUAD_FROBENIUS
            && let Some(coeff) = Self::QUAD
            && self.structural
        {
            return quadratic::apply_conjugation::<S, T>(x, coeff);
        }
        if T::DESC.is_binary() {
            x.frobenius(S::DEGREE)
        } else {
            x.pow(S::ORDER)
        }
    }

    /// Computes the relative trace `Tr_{T / iota(S)}(x)` restricted back to `S`.
    ///
    /// # Panics
    /// Panics only if an internal invariant fails (a conjugate sum always lies in `iota(S)`).
    #[must_use]
    pub fn trace(&self, x: Elem<T>) -> Elem<S> {
        if Self::QUAD_TRACE
            && let Some(coeff) = Self::QUAD
            && self.structural
        {
            return quadratic::apply_trace::<S, T>(x, coeff);
        }
        let r = self.relative_degree();
        let mut sum = x;
        let mut power = x;
        for _ in 1..r {
            power = self.frobenius(power);
            sum += power;
        }
        self.restrict(sum)
            .expect("relative trace lies in the embedding image")
    }

    /// Computes the relative norm `N_{T / iota(S)}(x)` restricted back to `S`.
    ///
    /// # Panics
    /// Panics only if an internal invariant fails (a conjugate product always lies in `iota(S)`).
    #[must_use]
    pub fn norm(&self, x: Elem<T>) -> Elem<S> {
        if Self::QUAD_NORM
            && let Some(coeff) = Self::QUAD
            && self.structural
        {
            return quadratic::apply_norm::<S, T>(x, coeff);
        }
        if S::DEGREE == 1 && T::DESC.is_binary() {
            return if x.is_zero() {
                Elem::<S>::ZERO
            } else {
                Elem::<S>::ONE
            };
        }
        let r = self.relative_degree();
        let mut prod = x;
        let mut power = x;
        for _ in 1..r {
            power = self.frobenius(power);
            prod *= power;
        }
        self.restrict(prod)
            .expect("relative norm lies in the embedding image")
    }

    /// Returns the `index`-th element of the normative relative coordinate basis
    /// of `T` over `iota(S)`.
    ///
    /// For target presentation tower `T_0 = F_p ⊂ T_1 ⊂ ... ⊂ T_k = T` with
    /// presentation generators `alpha_i` of absolute degrees `n_i`, let
    /// `r_i = lcm(m, n_i) / lcm(m, n_{i-1})` where `m = S::DEGREE`. The ordered
    /// basis is `{ prod_i alpha_i^{e_i} | 0 <= e_i < r_i }` with the innermost
    /// exponent `e_1` varying fastest (`basis_element(0) == Elem::ONE`).
    ///
    /// # Panics
    /// Panics if `index >= self.relative_degree() as usize`.
    #[must_use]
    pub fn basis_element(&self, index: usize) -> Elem<T> {
        let r = self.relative_degree() as usize;
        assert!(
            index < r,
            "Embedding::basis_element: index {index} out of bounds for relative degree {r}"
        );
        compute_basis_element::<S, T>(index)
    }

    /// Decomposes `x` into `dst` over the normative relative coordinate basis
    /// (`x == sum_j self.embed(dst[j]) * self.basis_element(j)`).
    ///
    /// # Panics
    /// Panics before mutating `dst` if `dst.len() != self.relative_degree() as usize`.
    pub fn to_coordinates_into(&self, dst: &mut [Elem<S>], x: Elem<T>) {
        let r = self.relative_degree() as usize;
        assert!(
            dst.len() == r,
            "Embedding::to_coordinates_into: expected slice length {r}, got {}",
            dst.len()
        );
        if Self::DIRECT_EXT && self.structural {
            if T::DESC.is_binary() {
                let mut word = [0u64; 1];
                T::elem_to_u64_words(x, &mut word);
                let mask = low_mask(S::DEGREE);
                for (j, slot) in dst.iter_mut().enumerate() {
                    #[allow(clippy::cast_possible_truncation)]
                    let chunk = (word[0] >> ((j as u32) * S::DEGREE)) & mask;
                    *slot = S::elem_from_u64_words(&[chunk]);
                }
            } else {
                let sw = S::DESC.element_words();
                let tw = T::DESC.element_words();
                let mut words = [0u64; MAX_EXT_COEFF_WORDS];
                T::elem_to_u64_words(x, &mut words[..tw]);
                for (j, slot) in dst.iter_mut().enumerate() {
                    *slot = S::elem_from_u64_words(&words[j * sw..(j + 1) * sw]);
                }
            }
            return;
        }
        to_coordinates_linalg::<S, T>(self.to_images(), dst, x);
    }

    /// Assembles the target element `sum_j self.embed(coords[j]) * self.basis_element(j)`.
    ///
    /// # Panics
    /// Panics if `coords.len() != self.relative_degree() as usize`.
    #[must_use]
    pub fn from_coordinates(&self, coords: &[Elem<S>]) -> Elem<T> {
        let r = self.relative_degree() as usize;
        assert!(
            coords.len() == r,
            "Embedding::from_coordinates: expected {r} coordinates, got {}",
            coords.len()
        );
        if Self::DIRECT_EXT && self.structural {
            if T::DESC.is_binary() {
                let mask = low_mask(S::DEGREE);
                let mut acc = 0u64;
                let mut tmp = [0u64; 1];
                for (j, &c) in coords.iter().enumerate() {
                    S::elem_to_u64_words(c, &mut tmp);
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        acc |= (tmp[0] & mask) << ((j as u32) * S::DEGREE);
                    }
                }
                return T::elem_from_u64_words(&[acc]);
            }
            let sw = S::DESC.element_words();
            let tw = T::DESC.element_words();
            let mut words = [0u64; MAX_EXT_COEFF_WORDS];
            for (j, &c) in coords.iter().enumerate() {
                S::elem_to_u64_words(c, &mut words[j * sw..(j + 1) * sw]);
            }
            return T::elem_from_u64_words(&words[..tw]);
        }

        let target_desc = &T::DESC;
        let (target_levels, target_count) = levels(target_desc);
        let radices = relative_radices(S::DEGREE, &target_levels, target_count);
        let mut active_gens = [Elem::<T>::ZERO; 8];
        let mut active_rads = [1u32; 8];
        let mut active = 0usize;
        for i in 0..target_count {
            if radices[i] > 1 {
                active_gens[active] = level_elem::<T>(target_desc, &target_levels[i]);
                active_rads[active] = radices[i];
                active += 1;
            }
        }
        eval_basis_horner::<S, T>(
            self.to_images(),
            coords,
            &active_gens[..active],
            &active_rads[..active],
        )
    }

    /// Composes `self` followed by `rhs` (`x -> rhs(self(x))`), transporting
    /// `self.to_images()` through `rhs`.
    #[must_use]
    pub fn then<Rhs>(&self, rhs: &Rhs) -> <Self as Compose<Rhs>>::Output
    where
        Self: Compose<Rhs>,
    {
        <Self as Compose<Rhs>>::then(self, rhs)
    }
}

// ---------------------------------------------------------------------------
// `Isomorphism<S, T>`
// ---------------------------------------------------------------------------

/// A prepared field isomorphism `S -> T` (`S::DEGREE == T::DEGREE`, equal characteristic)
/// with a total inverse.
///
/// **Orientation note (Req 28):** Canonical and caller-supplied maps do **not**
/// preserve multiplicative generators or roots of unity in general, except where
/// frozen by shipped-field fixtures.
///
/// Construction, cloning, and all map applications are allocation-free with bounded
/// stack usage.
pub struct Isomorphism<S: Field, T: Field> {
    forward: [Elem<T>; 8],
    reverse: [Elem<S>; 8],
    forward_count: u8,
    reverse_count: u8,
    phantom: PhantomData<fn() -> (S, T)>,
}

impl<S: Field, T: Field> Clone for Isomorphism<S, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            forward: self.forward,
            reverse: self.reverse,
            forward_count: self.forward_count,
            reverse_count: self.reverse_count,
            phantom: PhantomData,
        }
    }
}

impl<S: Field, T: Field> fmt::Debug for Isomorphism<S, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Isomorphism<{}, {}>", S::NAME, T::NAME)
    }
}

impl<F: Field> Isomorphism<F, F> {
    /// Returns the identity isomorphism on `F`.
    #[must_use]
    pub fn identity() -> Self {
        let () = Self::VALID;
        let desc = &F::DESC;
        let (lvls, count) = levels(desc);
        let mut forward = [Elem::<F>::ZERO; 8];
        for (l, slot) in forward.iter_mut().enumerate().take(count) {
            *slot = level_elem::<F>(desc, &lvls[l]);
        }
        #[allow(clippy::cast_possible_truncation)]
        let c = count as u8;
        Self {
            forward,
            reverse: forward,
            forward_count: c,
            reverse_count: c,
            phantom: PhantomData,
        }
    }
}

impl<S: Field, T: Field> Isomorphism<S, T> {
    /// Pair contract checked at compile time:
    /// 1. Both fields pass `Validate`.
    /// 2. Numeric characteristics match (`S::CHARACTERISTIC == T::CHARACTERISTIC`).
    /// 3. Source and target degrees are equal.
    const VALID: () = {
        let () = Validate::<S>::OK;
        let () = Validate::<T>::OK;
        assert!(
            nat_eq(&S::CHARACTERISTIC, &T::CHARACTERISTIC),
            "Isomorphism requires equal source and target characteristics"
        );
        assert!(
            S::DEGREE == T::DEGREE,
            "Isomorphism requires equal source and target degrees"
        );
    };

    /// Prepares the canonical isomorphism from `S` onto `T`, returning `None`
    /// when no canonical map covers the pair.
    ///
    /// Canonical coverage includes:
    /// - any degree-one prime pair of equal characteristic,
    /// - any structurally equivalent pair (matching algebraic presentation across
    ///   equal-modulus prime leaves and storage layouts),
    /// - any characteristic-two pair covered by the frozen reference ladder.
    #[must_use]
    pub fn canonical() -> Option<Self> {
        let () = Self::VALID;
        let source_desc = &S::DESC;
        let target_desc = &T::DESC;
        let (source_levels, source_count) = levels(source_desc);
        if S::DEGREE == 1 {
            return Some(Self {
                forward: [Elem::<T>::ZERO; 8],
                reverse: [Elem::<S>::ZERO; 8],
                forward_count: 0,
                reverse_count: 0,
                phantom: PhantomData,
            });
        }
        if same_structure_at(source_desc, source_desc.root, target_desc, target_desc.root) {
            let (target_levels, target_count) = levels(target_desc);
            let (forward, _) =
                structural_images::<T>(source_desc, &source_levels, source_count, target_desc)?;
            let (reverse, _) =
                structural_images::<S>(target_desc, &target_levels, target_count, source_desc)?;
            debug_assert!(
                check_relations(source_desc, &source_levels, source_count, &forward).is_ok()
            );
            debug_assert!(
                check_relations(target_desc, &target_levels, target_count, &reverse).is_ok()
            );
            #[allow(clippy::cast_possible_truncation)]
            return Some(Self {
                forward,
                reverse,
                forward_count: source_count as u8,
                reverse_count: target_count as u8,
                phantom: PhantomData,
            });
        }
        if source_desc.is_binary() && target_desc.is_binary() {
            let mut words = [0u64; 8];
            let mut tmp = [0u64; 1];
            for (l, slot) in words.iter_mut().enumerate().take(source_count) {
                write_generator_words(source_desc, &source_levels[l], &mut tmp);
                *slot = tmp[0];
            }
            if let Some(image_words) =
                ladder::canonical_images(source_desc, target_desc, &words[..source_count])
            {
                let mut forward = [Elem::<T>::ZERO; 8];
                for (l, slot) in forward.iter_mut().enumerate().take(source_count) {
                    *slot = T::elem_from_u64_words(&[image_words[l]]);
                }
                debug_assert!(
                    check_relations(source_desc, &source_levels, source_count, &forward).is_ok(),
                    "canonical binary ladder image fails its transported relation"
                );
                let (reverse, reverse_count) =
                    compute_iso_reverse::<S, T>(&forward[..source_count]);
                #[allow(clippy::cast_possible_truncation)]
                return Some(Self {
                    forward,
                    reverse,
                    forward_count: source_count as u8,
                    reverse_count: reverse_count as u8,
                    phantom: PhantomData,
                });
            }
        }
        None
    }

    /// Prepares the isomorphism fixed by explicit generator `images` in level
    /// order, validated against the source's transported defining relations.
    ///
    /// # Errors
    /// - [`ImageError::WrongCount`] if `images.len() != Self::image_count()`, checked
    ///   before examining any element in `images`.
    /// - [`ImageError::InvalidRelation`] if the generator image at `level` fails its
    ///   transported defining relation.
    pub fn from_images(images: &[Elem<T>]) -> Result<Self, ImageError> {
        let () = Self::VALID;
        let source_desc = &S::DESC;
        let (source_levels, source_count) = levels(source_desc);
        if images.len() != source_count {
            return Err(ImageError::WrongCount {
                expected: source_count,
                actual: images.len(),
            });
        }
        let mut forward = [Elem::<T>::ZERO; 8];
        forward[..source_count].copy_from_slice(images);
        if let Err(level) = check_relations(source_desc, &source_levels, source_count, &forward) {
            return Err(ImageError::InvalidRelation { level });
        }
        let (reverse, reverse_count) = compute_iso_reverse::<S, T>(&forward[..source_count]);
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self {
            forward,
            reverse,
            forward_count: source_count as u8,
            reverse_count: reverse_count as u8,
            phantom: PhantomData,
        })
    }

    /// Returns the stored forward target images in the order [`from_images`](Self::from_images) accepts.
    #[must_use]
    pub fn to_images(&self) -> &[Elem<T>] {
        &self.forward[..usize::from(self.forward_count)]
    }

    /// Number of generator levels of the source field `S` (`0` for degree-1 prime fields).
    #[must_use]
    pub fn image_count() -> usize {
        let () = Self::VALID;
        levels(&S::DESC).1
    }

    /// Returns the `level`-th source tower generator (prime field upward).
    ///
    /// # Panics
    /// Panics if `level >= Self::image_count()`.
    #[must_use]
    pub fn source_generator(level: usize) -> Elem<S> {
        let () = Self::VALID;
        let desc = &S::DESC;
        let (source_levels, source_count) = levels(desc);
        assert!(
            level < source_count,
            "Isomorphism::source_generator: `level` {level} is not below image count {source_count}"
        );
        level_elem::<S>(desc, &source_levels[level])
    }

    /// Applies the forward isomorphism `S -> T` to `x`.
    #[must_use]
    pub fn apply(&self, x: Elem<S>) -> Elem<T> {
        embed_with_images::<S, T>(self.to_images(), x)
    }

    /// Applies the inverse isomorphism `T -> S` to `x`.
    #[must_use]
    pub fn unapply(&self, x: Elem<T>) -> Elem<S> {
        embed_with_images::<T, S>(&self.reverse[..usize::from(self.reverse_count)], x)
    }

    /// Returns the inverse isomorphism `T -> S`.
    #[must_use]
    pub fn inverse(&self) -> Isomorphism<T, S> {
        let () = Isomorphism::<T, S>::VALID;
        Isomorphism {
            forward: self.reverse,
            reverse: self.forward,
            forward_count: self.reverse_count,
            reverse_count: self.forward_count,
            phantom: PhantomData,
        }
    }

    /// Composes `self` followed by `rhs` (`x -> rhs(self(x))`), transporting
    /// `self.to_images()` through `rhs`.
    #[must_use]
    pub fn then<Rhs>(&self, rhs: &Rhs) -> <Self as Compose<Rhs>>::Output
    where
        Self: Compose<Rhs>,
    {
        <Self as Compose<Rhs>>::then(self, rhs)
    }
}

// ---------------------------------------------------------------------------
// `Compose` implementations (4 sealed map-composition combinations)
// ---------------------------------------------------------------------------

impl<S: Field, T: Field> compose_private::Sealed for Embedding<S, T> {}
impl<S: Field, T: Field> compose_private::Sealed for Isomorphism<S, T> {}

impl<S: Field, T: Field, U: Field> Compose<Embedding<T, U>> for Embedding<S, T> {
    type Output = Embedding<S, U>;

    fn then(&self, rhs: &Embedding<T, U>) -> Embedding<S, U> {
        let () = Embedding::<S, U>::VALID;
        let mut images = [Elem::<U>::ZERO; 8];
        let count = usize::from(self.count);
        for (dst, &src) in images.iter_mut().zip(&self.images[..count]) {
            *dst = rhs.embed(src);
        }
        let (source_levels, source_count) = levels(&S::DESC);
        let structural = is_structural_images::<S, U>(&source_levels, source_count, &images);
        Embedding {
            images,
            count: self.count,
            structural,
            phantom: PhantomData,
        }
    }
}

impl<S: Field, T: Field, U: Field> Compose<Isomorphism<T, U>> for Embedding<S, T> {
    type Output = Embedding<S, U>;

    fn then(&self, rhs: &Isomorphism<T, U>) -> Embedding<S, U> {
        let () = Embedding::<S, U>::VALID;
        let mut images = [Elem::<U>::ZERO; 8];
        let count = usize::from(self.count);
        for (dst, &src) in images.iter_mut().zip(&self.images[..count]) {
            *dst = rhs.apply(src);
        }
        let (source_levels, source_count) = levels(&S::DESC);
        let structural = is_structural_images::<S, U>(&source_levels, source_count, &images);
        Embedding {
            images,
            count: self.count,
            structural,
            phantom: PhantomData,
        }
    }
}

impl<S: Field, T: Field, U: Field> Compose<Embedding<T, U>> for Isomorphism<S, T> {
    type Output = Embedding<S, U>;

    fn then(&self, rhs: &Embedding<T, U>) -> Embedding<S, U> {
        let () = Embedding::<S, U>::VALID;
        let mut images = [Elem::<U>::ZERO; 8];
        let count = usize::from(self.forward_count);
        for (dst, &src) in images.iter_mut().zip(&self.forward[..count]) {
            *dst = rhs.embed(src);
        }
        let (source_levels, source_count) = levels(&S::DESC);
        let structural = is_structural_images::<S, U>(&source_levels, source_count, &images);
        Embedding {
            images,
            count: self.forward_count,
            structural,
            phantom: PhantomData,
        }
    }
}

impl<S: Field, T: Field, U: Field> Compose<Isomorphism<T, U>> for Isomorphism<S, T> {
    type Output = Isomorphism<S, U>;

    fn then(&self, rhs: &Isomorphism<T, U>) -> Isomorphism<S, U> {
        let () = Isomorphism::<S, U>::VALID;
        let mut forward = [Elem::<U>::ZERO; 8];
        let fwd_count = usize::from(self.forward_count);
        for (dst, &src) in forward.iter_mut().zip(&self.forward[..fwd_count]) {
            *dst = rhs.apply(src);
        }
        let mut reverse = [Elem::<S>::ZERO; 8];
        let rev_count = usize::from(rhs.reverse_count);
        for (dst, &src) in reverse.iter_mut().zip(&rhs.reverse[..rev_count]) {
            *dst = self.unapply(src);
        }
        Isomorphism {
            forward,
            reverse,
            forward_count: self.forward_count,
            reverse_count: rhs.reverse_count,
            phantom: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use core::fmt::Write as _;
    use core::hint::black_box;

    use super::*;
    use crate::__private::BasisTag;
    use crate::binary::{Aes8, FanPaar2, Gf1, Rijndael16, Rijndael32, Rs8};
    use crate::extension::{ExtensionField, QuadMersenne31};
    use crate::prime::Mersenne31;

    crate::field! {
        UserM31 = prime(0x7FFF_FFFF, name = "UserM31");
        UserAes = binary(0x11B, name = "UserAes");
        Poly4 = binary(0x13);
        Norm4 = binary(0x13, basis = normal(0x8));
        Norm8 = binary(0x11B, basis = normal(0x20));
        UserNorm8 = binary(0x11B, basis = normal(0x20));
        Cant8 = binary(0x11B, basis = cantor(0x20));
        OverNormal = extension(Norm8, [0x20, 0x01], storage = packed);
        Gf1Pack5 = extension(Gf1, [1, 0, 1, 0, 0], storage = packed);
        Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0], storage = components);
        Gf1Pack16NonQuad = extension(
            Gf1,
            [1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            storage = packed,
        );
        M31Gen2 = extension(Mersenne31, [2, 2]);
        M31Cube = extension(Mersenne31, [0x7FFF_FFFA, 0, 0]);
        OverQuad = extension(QuadMersenne31, [[0x7FFF_FFFD, 0x7FFF_FFFE], 0]);
    }

    struct StackBuf {
        buf: [u8; 256],
        len: usize,
    }

    impl StackBuf {
        fn new() -> Self {
            Self {
                buf: [0u8; 256],
                len: 0,
            }
        }
        fn as_str(&self) -> &str {
            core::str::from_utf8(&self.buf[..self.len]).unwrap()
        }
    }

    impl fmt::Write for StackBuf {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            let bytes = s.as_bytes();
            let take = bytes.len().min(self.buf.len() - self.len);
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            Ok(())
        }
    }

    #[test]
    fn const_descriptor_predicates_and_word_one_cover_all_branches() {
        let n1 = Nat::from_u64(5);
        let n2 = Nat::from_limbs(&[5, 1]);
        let n3 = Nat::from_limbs(&[5, 2]);
        assert!(nat_eq(black_box(&n1), black_box(&n1)));
        assert!(!nat_eq(black_box(&n1), black_box(&n2)));
        assert!(!nat_eq(black_box(&n2), black_box(&n3)));

        let b0 = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let b1 = [9u8, 2, 3, 4, 5, 6, 7, 8];
        let b2 = [1u8, 2, 3, 4, 5, 6, 7, 9];
        assert!(bytes8_eq(black_box(b0), black_box(b0)));
        assert!(!bytes8_eq(black_box(b0), black_box(b1)));
        assert!(!bytes8_eq(black_box(b0), black_box(b2)));

        let nt1 = BasisTag::Normal { element: 0x20 };
        let nt2 = BasisTag::Normal { element: 0x08 };
        let ct1 = BasisTag::Cantor { seed: 0x20 };
        let ct2 = BasisTag::Cantor { seed: 0x0E };
        assert!(basis_tag_eq(black_box(nt1), black_box(nt1)));
        assert!(!basis_tag_eq(black_box(nt1), black_box(nt2)));
        assert!(basis_tag_eq(black_box(ct1), black_box(ct1)));
        assert!(!basis_tag_eq(black_box(ct1), black_box(ct2)));
        assert!(!basis_tag_eq(black_box(nt1), black_box(ct1)));

        let mut p1 = [0u64; MAX_PRIME_LIMBS];
        let mut p2 = [0u64; MAX_PRIME_LIMBS];
        p1[0] = 17;
        p1[1] = 3;
        p2[0] = 17;
        p2[1] = 4;
        assert!(same_prime_node(black_box(&p1), 2, black_box(&p1), 2));
        assert!(!same_prime_node(black_box(&p1), 1, black_box(&p1), 2));
        assert!(!same_prime_node(black_box(&p1), 2, black_box(&p2), 2));

        assert!(black_box(has_only_extensions_above::<Aes8, Rijndael16>()));
        assert!(black_box(has_only_extensions_above::<
            Mersenne31,
            QuadMersenne31,
        >()));
        assert!(!black_box(has_only_extensions_above::<Aes8, Norm8>()));
        assert!(!black_box(has_only_extensions_above::<Poly4, Norm4>()));
        assert!(!black_box(has_only_extensions_above::<Gf1, Aes8>()));
        assert!(!black_box(has_only_extensions_above::<Aes8, Rs8>()));

        assert!(same_structure_at(
            black_box(&Gf1Pack5::DESC),
            Gf1Pack5::DESC.root,
            black_box(&Gf1Comp5::DESC),
            Gf1Comp5::DESC.root,
        ));
        assert!(!same_structure_at(
            black_box(&Aes8::DESC),
            Aes8::DESC.root,
            black_box(&Mersenne31::DESC),
            Mersenne31::DESC.root,
        ));
        assert!(!same_structure_at(
            black_box(&Rijndael16::DESC),
            Rijndael16::DESC.root,
            black_box(&Gf1Pack16NonQuad::DESC),
            Gf1Pack16NonQuad::DESC.root,
        ));
        assert!(!same_structure_at(
            black_box(&QuadMersenne31::DESC),
            QuadMersenne31::DESC.root,
            black_box(&M31Gen2::DESC),
            M31Gen2::DESC.root,
        ));

        assert_eq!(word_one(black_box(&Gf1::DESC), Gf1::DESC.root), 1);
        assert_eq!(word_one(black_box(&Aes8::DESC), Aes8::DESC.root), 1);
        assert_eq!(word_one(black_box(&Norm8::DESC), Norm8::DESC.root), 0xFF);
        assert_eq!(
            word_one(black_box(&OverNormal::DESC), OverNormal::DESC.root),
            0xFF
        );
        assert_eq!(
            word_one(black_box(&Mersenne31::DESC), Mersenne31::DESC.root),
            1
        );
    }

    #[test]
    fn image_error_clone_debug_and_display_work() {
        let e1 = ImageError::WrongCount {
            expected: 2,
            actual: 1,
        };
        let e2 = ImageError::InvalidRelation { level: 0 };
        let mut s = StackBuf::new();
        write!(s, "{e1} | {e2} | {e1:?}").unwrap();
        assert!(s.as_str().contains("expected 2, got 1"));
        assert!(s.as_str().contains("level 0"));
        let _: &dyn core::error::Error = &e1;
        assert_eq!(e1.clone(), e1);
    }

    #[test]
    fn embedding_runtime_paths_cover_structural_and_linalg() {
        assert!(Embedding::<Gf1Pack16NonQuad, Rijndael32>::canonical().is_none());
        assert!(Embedding::<M31Gen2, OverQuad>::canonical().is_none());

        let emb_tiny = Embedding::<Gf1, FanPaar2>::canonical().unwrap();
        let emb_tiny_c = emb_tiny.clone();
        let mut dbg = StackBuf::new();
        write!(dbg, "{emb_tiny_c:?}").unwrap();
        assert!(dbg.as_str().contains("Embedding<"));
        assert_eq!(emb_tiny.relative_degree(), 2);
        let fp2_one = Elem::<FanPaar2>::ONE;
        assert!(emb_tiny.contains(fp2_one));
        assert_eq!(emb_tiny.restrict(fp2_one), Some(Elem::<Gf1>::ONE));
        assert_eq!(emb_tiny.restrict(Elem::<FanPaar2>::from_raw(2)), None);
        assert_eq!(emb_tiny.norm(Elem::<FanPaar2>::ZERO), Elem::<Gf1>::ZERO);
        assert_eq!(
            emb_tiny.norm(Elem::<FanPaar2>::from_raw(2)),
            Elem::<Gf1>::ONE
        );

        let m31_emb = Embedding::<Mersenne31, QuadMersenne31>::canonical().unwrap();
        let q_val = Elem::<QuadMersenne31>::from_raw([7, 9]);
        assert!(m31_emb.contains(Elem::<QuadMersenne31>::from_raw([7, 0])));
        assert!(!m31_emb.contains(q_val));
        assert_eq!(m31_emb.trace(q_val), Elem::<Mersenne31>::from_raw(14));
        assert_eq!(m31_emb.norm(q_val), q_val.norm());
        assert_eq!(m31_emb.frobenius(q_val), q_val.conjugate());

        let r32_emb = Embedding::<Aes8, Rijndael32>::canonical().unwrap();
        let r32_in = r32_emb.embed(Elem::<Aes8>::from_raw(0x57));
        let r32_out = Elem::<Rijndael32>::from_raw(0x0102_0304);
        assert!(r32_emb.contains(r32_in));
        assert!(!r32_emb.contains(r32_out));
        assert_eq!(r32_emb.restrict(r32_out), None);
        let mut coords32 = [Elem::<Aes8>::ZERO; 4];
        r32_emb.to_coordinates_into(&mut coords32, r32_out);
        assert_eq!(r32_emb.from_coordinates(&coords32), r32_out);

        let emb_oq_canon = Embedding::<QuadMersenne31, OverQuad>::canonical().unwrap();
        let oq_x =
            emb_oq_canon.from_coordinates(&[q_val, Elem::<QuadMersenne31>::from_raw([3, 4])]);
        let mut oq_coords = [Elem::<QuadMersenne31>::ZERO; 2];
        emb_oq_canon.to_coordinates_into(&mut oq_coords, oq_x);
        assert_eq!(oq_coords[0], q_val);
        assert_eq!(emb_oq_canon.basis_element(0), Elem::<OverQuad>::ONE);

        let conj_i = emb_oq_canon.embed(-Elem::<QuadMersenne31>::I);
        let emb_oq_nonstruct =
            Embedding::<QuadMersenne31, OverQuad>::from_images(&[conj_i]).unwrap();
        let oq_mapped = emb_oq_nonstruct.embed(q_val);
        assert_eq!(emb_oq_nonstruct.restrict(oq_mapped), Some(q_val));
        assert!(!emb_oq_nonstruct.contains(oq_x));
        let mut ns_coords = [Elem::<QuadMersenne31>::ZERO; 2];
        emb_oq_nonstruct.to_coordinates_into(&mut ns_coords, oq_x);
        assert_eq!(emb_oq_nonstruct.from_coordinates(&ns_coords), oq_x);
        assert_eq!(
            emb_oq_nonstruct.norm(oq_x),
            emb_oq_canon.norm(oq_x).conjugate()
        );
        assert_eq!(
            emb_oq_nonstruct.trace(oq_x),
            emb_oq_canon.trace(oq_x).conjugate()
        );

        let emb_norm = Embedding::<Norm8, Rijndael16>::canonical().unwrap();
        let n_gen = Embedding::<Norm8, Rijndael16>::source_generator(0);
        let embedded = emb_norm.embed(n_gen);
        assert_eq!(emb_norm.restrict(embedded), Some(n_gen));
        assert_eq!(
            emb_norm.restrict(Elem::<Rijndael16>::from_raw(0x1234)),
            None
        );
        let mut bcoords = [Elem::<Norm8>::ZERO; 2];
        emb_norm.to_coordinates_into(&mut bcoords, Elem::<Rijndael16>::from_raw(0x1234));
        assert_eq!(
            emb_norm.from_coordinates(&bcoords),
            Elem::<Rijndael16>::from_raw(0x1234)
        );
    }

    #[test]
    fn isomorphism_and_compose_cover_all_paths() {
        assert!(Isomorphism::<M31Gen2, QuadMersenne31>::canonical().is_none());
        assert_eq!(
            Embedding::<Aes8, Rijndael16>::from_images(&[]).unwrap_err(),
            ImageError::WrongCount {
                expected: 1,
                actual: 0
            }
        );
        assert_eq!(
            Embedding::<Aes8, Rijndael16>::from_images(&[Elem::<Rijndael16>::ZERO]).unwrap_err(),
            ImageError::InvalidRelation { level: 0 }
        );
        assert_eq!(
            Embedding::<Norm8, Rijndael16>::from_images(&[Elem::<Rijndael16>::ZERO]).unwrap_err(),
            ImageError::InvalidRelation { level: 0 }
        );
        assert_eq!(
            Embedding::<QuadMersenne31, OverQuad>::from_images(&[Elem::<OverQuad>::ZERO])
                .unwrap_err(),
            ImageError::InvalidRelation { level: 0 }
        );

        let id_aes = Isomorphism::<Aes8, Aes8>::identity();
        let mut iso_dbg = StackBuf::new();
        write!(iso_dbg, "{:?}", id_aes.clone()).unwrap();
        assert!(iso_dbg.as_str().contains("Isomorphism<"));
        assert_eq!(Isomorphism::<Aes8, Aes8>::image_count(), 1);
        assert_eq!(
            Isomorphism::<Aes8, Aes8>::source_generator(0),
            Elem::<Aes8>::from_raw(2)
        );

        let iso_p = Isomorphism::<Mersenne31, UserM31>::canonical().unwrap();
        assert_eq!(iso_p.apply(Elem::<Mersenne31>::from_raw(42)).to_raw(), 42);
        assert_eq!(iso_p.unapply(Elem::<UserM31>::from_raw(42)).to_raw(), 42);

        let iso_struct = Isomorphism::<Aes8, UserAes>::canonical().unwrap();
        let iso_ladder = Isomorphism::<Norm8, Cant8>::canonical().unwrap();
        let inv_ladder = iso_ladder.inverse();
        let sample_n = Elem::<Norm8>::from_raw(0x55);
        assert_eq!(inv_ladder.apply(iso_ladder.apply(sample_n)), sample_n);

        let img_gen2 = Elem::<QuadMersenne31>::I - Elem::<QuadMersenne31>::ONE;
        let iso_odd = Isomorphism::<M31Gen2, QuadMersenne31>::from_images(&[img_gen2]).unwrap();
        let g2_sample = <M31Gen2 as ExtensionField<2>>::from_components([
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(5),
        ]);
        let mapped_q = iso_odd.apply(g2_sample);
        assert_eq!(iso_odd.unapply(mapped_q), g2_sample);
        assert_eq!(
            Isomorphism::<M31Gen2, QuadMersenne31>::from_images(&[]).unwrap_err(),
            ImageError::WrongCount {
                expected: 1,
                actual: 0
            }
        );
        assert_eq!(
            Isomorphism::<M31Gen2, QuadMersenne31>::from_images(&[Elem::<QuadMersenne31>::ZERO])
                .unwrap_err(),
            ImageError::InvalidRelation { level: 0 }
        );

        let a16_emb = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
        let emb_16_32 = Embedding::<Rijndael16, Rijndael32>::canonical().unwrap();
        let chain_emb_emb = a16_emb.then(&emb_16_32);
        let chain_emb_iso = a16_emb.then(&Isomorphism::<Rijndael16, Rijndael16>::identity());
        let chain_iso_emb =
            iso_struct.then(&Embedding::<UserAes, Rijndael16>::canonical().unwrap());
        let chain_iso_iso = id_aes.then(&iso_struct);
        let x8 = Elem::<Aes8>::from_raw(0x19);
        assert_eq!(chain_emb_emb.embed(x8), emb_16_32.embed(a16_emb.embed(x8)));
        assert_eq!(chain_emb_iso.embed(x8), a16_emb.embed(x8));
        assert_eq!(chain_iso_emb.embed(x8), a16_emb.embed(x8));
        assert_eq!(chain_iso_iso.apply(x8), iso_struct.apply(x8));
    }

    #[test]
    #[should_panic(expected = "Embedding::source_generator")]
    fn embedding_source_generator_panics_out_of_bounds() {
        let _ = Embedding::<Aes8, Rijndael16>::source_generator(black_box(1));
    }

    #[test]
    #[should_panic(expected = "Isomorphism::source_generator")]
    fn isomorphism_source_generator_panics_out_of_bounds() {
        let _ = Isomorphism::<Aes8, UserAes>::source_generator(black_box(1));
    }

    #[test]
    #[should_panic(expected = "Embedding::basis_element")]
    fn embedding_basis_element_panics_out_of_bounds() {
        let emb = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
        let _ = emb.basis_element(black_box(2));
    }

    #[test]
    #[should_panic(expected = "Embedding::to_coordinates_into")]
    fn embedding_to_coordinates_panics_wrong_len() {
        let emb = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
        let mut dst = [Elem::<Aes8>::ZERO; 1];
        emb.to_coordinates_into(&mut dst, Elem::<Rijndael16>::ONE);
    }

    #[test]
    #[should_panic(expected = "Embedding::from_coordinates")]
    fn embedding_from_coordinates_panics_wrong_len() {
        let emb = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
        let _ = emb.from_coordinates(&[Elem::<Aes8>::ONE]);
    }

    #[test]
    fn embedding_additional_coverage_paths() {
        assert!(black_box(
            has_only_extensions_above::<Mersenne31, OverQuad>()
        ));
        assert!(same_structure_at(
            black_box(&Norm8::DESC),
            Norm8::DESC.root,
            black_box(&UserNorm8::DESC),
            UserNorm8::DESC.root,
        ));
        assert_eq!(Embedding::<Mersenne31, QuadMersenne31>::image_count(), 0);
        assert_eq!(Embedding::<Aes8, Rijndael16>::image_count(), 1);

        let emb_m31_cube = Embedding::<Mersenne31, M31Cube>::canonical().unwrap();
        assert_eq!(
            emb_m31_cube.basis_element(2),
            emb_m31_cube.basis_element(1).square()
        );
        let cube_sample = emb_m31_cube.from_coordinates(&[
            Elem::<Mersenne31>::from_raw(1),
            Elem::<Mersenne31>::from_raw(2),
            Elem::<Mersenne31>::from_raw(3),
        ]);
        let _ = emb_m31_cube.norm(cube_sample);
        let _ = emb_m31_cube.trace(cube_sample);

        let emb_gf1_aes = Embedding::<Gf1, Aes8>::canonical().unwrap();
        assert_eq!(emb_gf1_aes.norm(Elem::<Aes8>::ZERO), Elem::<Gf1>::ZERO);
        assert_eq!(
            emb_gf1_aes.norm(Elem::<Aes8>::from_raw(7)),
            Elem::<Gf1>::ONE
        );
        assert_eq!(
            emb_gf1_aes.restrict(Elem::<Aes8>::ONE),
            Some(Elem::<Gf1>::ONE)
        );
        assert_eq!(emb_gf1_aes.restrict(Elem::<Aes8>::from_raw(2)), None);

        let r32_emb = Embedding::<Aes8, Rijndael32>::canonical().unwrap();
        let x32 = Elem::<Rijndael32>::from_raw(0x1234_5678);
        assert_eq!(r32_emb.frobenius(x32), x32.frobenius(8));

        let oq_emb = Embedding::<QuadMersenne31, OverQuad>::canonical().unwrap();
        let q_in = oq_emb.embed(Elem::<QuadMersenne31>::from_raw([2, 3]));
        let q_out = Elem::<OverQuad>::from_raw([[2, 3], [0, 1]]);
        assert_eq!(
            oq_emb.restrict(q_in),
            Some(Elem::<QuadMersenne31>::from_raw([2, 3]))
        );
        assert_eq!(oq_emb.restrict(q_out), None);

        let iso_norm = Isomorphism::<Norm8, UserNorm8>::canonical().unwrap();
        let n_sample = Elem::<Norm8>::from_raw(0x42);
        assert_eq!(iso_norm.unapply(iso_norm.apply(n_sample)), n_sample);

        let fp4_emb = Embedding::<FanPaar2, crate::binary::FanPaar4>::canonical().unwrap();
        let fp2_sample = Elem::<FanPaar2>::from_raw(3);
        assert_eq!(
            fp4_emb.restrict(fp4_emb.embed(fp2_sample)),
            Some(fp2_sample)
        );

        let m31_iso = Embedding::<Mersenne31, QuadMersenne31>::from_images(&[]).unwrap();
        assert_eq!(
            m31_iso.restrict(Elem::<QuadMersenne31>::from_raw([5, 0])),
            Some(Elem::<Mersenne31>::from_raw(5))
        );
    }
}
