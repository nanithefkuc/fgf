//! Characteristic-two field families: [`Gf1`], [`Polynomial`], [`Normal`],
//! [`Cantor`], and the [`BinaryField`] trait.
//!
//! # Physical Geometry vs. Validated Mathematical Metadata
//!
//! All physical layout guarantees — [`FieldBuffer::BYTES`],
//! `Elem<F>` size and alignment (`$w`), slice byte bounds, and all downstream
//! `unsafe` preconditions — derive exclusively from library-owned family, word,
//! and storage marker types (`$w` / `$bytes` / `u8`). `Field::DEGREE`,
//! `FieldDesc::BUFFER_STORAGE_BITS_OPT`, and
//! [`FieldBuffer::STORAGE_BITS`] carry
//! validated mathematical metadata (such as active polynomial degree `S::DEGREE`)
//! and are never relied upon for memory safety or layout invariants.
//!
//! All arithmetic is variable-time and unsuitable for secret data.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

use crate::__private::{
    BasisTag, BinaryCantorSpec, BinaryNormalSpec, BinaryPolySpec, BinaryWord, Descriptor,
    ElemLiteral, FieldDesc, GeneratorSpec, Sealed, fingerprint_binary_cantor,
    fingerprint_binary_normal, fingerprint_binary_poly, fingerprint_gf1, narrowest_packed_width,
    nat_cmp_limbs, seal,
};
use crate::field::{
    Elem, Field, FieldBuffer, FieldOps, HasGenerator, HasGeneratorRaw, RangeError, Validate,
    fmt_binary_word,
};
use crate::int::Nat;
use crate::prime::PrimeField;

/// Sealed trait implemented by all characteristic-two fields: [`Gf1`],
/// [`Polynomial`], [`Normal`], [`Cantor`], and every
/// [`extension::Extension`](crate::extension::Extension) over a `BinaryField` base.
#[allow(private_bounds)]
pub trait BinaryField: Field<Prime = Gf1> + Sealed {}

// ---------------------------------------------------------------------------
// Internal GF(2)[x] carry-less arithmetic helpers (`const fn`)
// ---------------------------------------------------------------------------

/// Bitmask for the low `bits` bits of a `u64` (`0..=64`).
#[inline]
#[must_use]
pub(crate) const fn low_mask(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Validates that `poly` is a polynomial of exact degree `degree` (`2..=64`) with nonzero constant term.
#[must_use]
const fn valid_binary_poly_bits(degree: u32, poly: u128) -> bool {
    if degree < 2 || degree > 64 {
        return false;
    }
    let top = 1u128 << degree;
    (poly & top) != 0 && (poly >> degree) == 1 && (poly & 1) == 1
}

/// Carry-less polynomial multiplication `a * b mod poly` over GF(2) (`degree(poly) <= 64`).
#[must_use]
#[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
pub(crate) const fn gf2_poly_mul_mod(a: u64, mut b: u64, poly: u128) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    let mut a_ext = a as u128;
    let mut prod = 0u128;
    while b != 0 {
        if (b & 1) != 0 {
            prod ^= a_ext;
        }
        b >>= 1;
        a_ext <<= 1;
    }
    gf2_reduce_u128(prod, poly)
}

/// Carry-less squaring `a^2 mod poly` over GF(2).
#[must_use]
#[allow(clippy::cast_lossless)]
pub(crate) const fn gf2_poly_sqr_mod(a: u64, poly: u128) -> u64 {
    if a == 0 {
        return 0;
    }
    let mut x = a as u128;
    x = (x | (x << 32)) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555_5555_5555_5555_5555;
    gf2_reduce_u128(x, poly)
}

#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn gf2_reduce_u128(mut prod: u128, poly: u128) -> u64 {
    let poly_deg = poly.ilog2();
    while prod != 0 {
        let cur_deg = prod.ilog2();
        if cur_deg < poly_deg {
            break;
        }
        prod ^= poly << (cur_deg - poly_deg);
    }
    prod as u64
}

/// Non-exponentiation extended Euclidean inversion `a^{-1} mod poly` in `GF(2)[x]` (`inv(0) == 0`).
#[must_use]
#[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
pub(crate) const fn gf2_poly_inv_mod(a: u64, poly: u128) -> u64 {
    if a == 0 {
        return 0;
    }
    let mut u = a as u128;
    let mut v = poly;
    let mut g1 = 1u128;
    let mut g2 = 0u128;
    while u != 1 {
        if u == 0 {
            return 0;
        }
        let u_deg = u.ilog2();
        let v_deg = v.ilog2();
        if u_deg < v_deg {
            let tmp_u = u;
            u = v;
            v = tmp_u;
            let tmp_g = g1;
            g1 = g2;
            g2 = tmp_g;
        }
        let diff = u.ilog2() - v.ilog2();
        u ^= v << diff;
        g1 ^= g2 << diff;
    }
    g1 as u64
}

/// Exponentiation `base^exp` over GF(2^N) (`0^0 == 1`).
#[must_use]
const fn poly_pow_nat(base: u64, exp: &Nat<'_>, poly: u128) -> u64 {
    let bits = exp.bits();
    let mut res = 1u64;
    let mut cur = base;
    let mut i = 0u32;
    while i < bits {
        if exp.bit(i) {
            res = gf2_poly_mul_mod(res, cur, poly);
        }
        i += 1;
        if i < bits {
            cur = gf2_poly_sqr_mod(cur, poly);
        }
    }
    res
}

/// Applies an 8-column GF(2) basis-change matrix (`cols[i]` is the image of basis vector `e_i`).
#[inline]
#[must_use]
pub(crate) const fn apply_basis_u8(cols: [u8; 8], x: u8) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < 8 {
        if ((x >> i) & 1) != 0 {
            acc ^= cols[i];
        }
        i += 1;
    }
    acc
}

/// Checks `to_base` and `from_base` column tables stay within `0..2^degree` and invert each other.
#[must_use]
const fn valid_basis_pair(degree: u32, to_base: [u8; 8], from_base: [u8; 8]) -> bool {
    if !matches!(degree, 2 | 4 | 8) {
        return false;
    }
    #[allow(clippy::cast_possible_truncation)]
    let mask = low_mask(degree) as u8;
    let mut i = 0usize;
    while i < 8 {
        if i < degree as usize {
            if (to_base[i] & !mask) != 0 || (from_base[i] & !mask) != 0 {
                return false;
            }
        } else if to_base[i] != 0 || from_base[i] != 0 {
            return false;
        }
        i += 1;
    }
    let mut b = 0usize;
    while b < degree as usize {
        let e = 1u8 << b;
        if apply_basis_u8(from_base, apply_basis_u8(to_base, e)) != e {
            return false;
        }
        if apply_basis_u8(to_base, apply_basis_u8(from_base, e)) != e {
            return false;
        }
        b += 1;
    }
    apply_basis_u8(from_base, 1) != 0
}

// ---------------------------------------------------------------------------
// Degree-1 binary prime field `binary::Gf1` (no `FieldBuffer`)
// ---------------------------------------------------------------------------

/// The degree-one binary prime field $\mathbb{F}_2$ (`GF(2)`).
///
/// Implements [`PrimeField`] and [`BinaryField`], and intentionally does **not**
/// implement [`FieldBuffer`]: bulk bit-packed GF(2) buffers live in
/// [`crate::ops::bits`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Gf1;

impl seal::Sealed for Gf1 {}
impl Sealed for Gf1 {}
impl PrimeField for Gf1 {}
impl BinaryField for Gf1 {}

impl Field for Gf1 {
    type Raw = u8;
    type Int = u8;
    type Prime = Self;

    const NAME: &'static str = "GF(2)";
    const CHARACTERISTIC: Nat<'static> = Nat::from_u64(2);
    const DEGREE: u32 = 1;
    const ORDER: Nat<'static> = Nat::from_u64(2);
    const GROUP_ORDER: Self::Int = 1;
    const TWO_ADICITY: u32 = 0;
}

impl FieldDesc for Gf1 {
    const DESC: Descriptor = Descriptor::gf1();
    const IS_BINARY: bool = true;
    const BUFFER_BYTES_OPT: Option<usize> = None;
    const BUFFER_STORAGE_BITS_OPT: Option<u32> = None;

    fn decode_elem_bytes(_bytes: &[u8]) -> Elem<Self> {
        unreachable!("binary::Gf1 has no byte-lane FieldBuffer encoding")
    }

    fn encode_elem_bytes(_bytes: &mut [u8], _elem: Elem<Self>) {
        unreachable!("binary::Gf1 has no byte-lane FieldBuffer encoding")
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn elem_from_u64_words(words: &[u64]) -> Elem<Self> {
        Elem::<Self>::from_raw((words[0] & 1) as u8)
    }

    #[inline]
    fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64]) {
        out[0] = u64::from(elem.to_raw());
    }
}

impl FieldOps for Gf1 {
    type Storage = u8;

    const VALID: () = {
        let _ = fingerprint_gf1(b"GF(2)");
    };
    const ZERO_STORAGE: Self::Storage = 0;
    const ONE_STORAGE: Self::Storage = 1;

    #[inline]
    fn from_raw_storage(raw: <Self as Field>::Raw) -> Self::Storage {
        raw & 1
    }

    #[inline]
    fn to_raw_storage(storage: Self::Storage) -> <Self as Field>::Raw {
        storage
    }

    #[inline]
    fn eq_storage(left: &Self::Storage, right: &Self::Storage) -> bool {
        *left == *right
    }

    #[inline]
    fn cmp_storage(left: &Self::Storage, right: &Self::Storage) -> Ordering {
        left.cmp(right)
    }

    #[inline]
    fn hash_storage<H: Hasher>(storage: &Self::Storage, state: &mut H) {
        storage.hash(state);
    }

    fn fmt_debug_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GF(2)({storage})")
    }

    fn fmt_display_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{storage}")
    }

    #[inline]
    fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        left ^ right
    }

    #[inline]
    fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        left ^ right
    }

    #[inline]
    fn neg_storage(value: Self::Storage) -> Self::Storage {
        value
    }

    #[inline]
    fn mul_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        left & right
    }

    #[inline]
    fn square_storage(value: Self::Storage) -> Self::Storage {
        value
    }

    #[inline]
    fn inv_storage(value: Self::Storage) -> Self::Storage {
        value
    }

    #[inline]
    fn pow_storage(value: Self::Storage, exponent: &Nat<'_>) -> Self::Storage {
        if exponent.is_zero() { 1 } else { value }
    }

    #[inline]
    fn from_residue_nat(value: &Nat<'_>) -> Result<Self::Storage, RangeError> {
        Elem::<Self>::const_from_residue(*value).map(|e| e.raw)
    }

    #[inline]
    fn to_residue_u64_or_limbs(storage: Self::Storage, out: &mut [u64]) -> Option<usize> {
        if storage == 0 {
            Some(0)
        } else {
            out[0] = u64::from(storage);
            Some(1)
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage {
        (value.limb(0) & 1) as u8
    }

    #[inline]
    fn from_index_nat(index: &Nat<'_>) -> Result<Self::Storage, RangeError> {
        Elem::<Self>::const_from_index(*index).map(|e| e.raw)
    }

    #[inline]
    fn to_index_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        if storage == 0 {
            0
        } else {
            out[0] = u64::from(storage);
            1
        }
    }

    #[inline]
    fn frobenius_storage(storage: Self::Storage, _power: u32) -> Self::Storage {
        storage
    }

    #[inline]
    fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        if storage == 0 {
            0
        } else {
            out[0] = u64::from(storage);
            1
        }
    }

    #[inline]
    fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        if storage == 0 {
            0
        } else {
            out[0] = u64::from(storage);
            1
        }
    }
}

impl HasGeneratorRaw for Gf1 {
    const GENERATOR_ELEM: Elem<Self> = Elem { raw: 1 };
}

impl HasGenerator for Gf1 {}

impl ElemLiteral for Gf1 {
    const ZERO_LIT: Elem<Self> = Elem { raw: 0 };
    const ONE_LIT: Elem<Self> = Elem { raw: 1 };
    const IS_BINARY_LIT: bool = true;

    #[allow(clippy::cast_possible_truncation)]
    fn from_signed_limbs(limbs: &[u64], _negative: bool) -> Elem<Self> {
        let nat = Nat::from_limbs(limbs);
        assert!(
            nat_cmp_limbs(&nat, &[2]) == Ordering::Less,
            "GF(2) literal must be 0 or 1"
        );
        Elem::<Self>::from_raw(nat.limb(0) as u8)
    }
}

/// Inherent `const fn` surface for [`Elem<Gf1>`].
impl Elem<Gf1> {
    /// Canonicalizes a raw byte (`raw & 1`) into a `GF(2)` element.
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        Self { raw: raw & 1 }
    }

    /// Returns the canonical bit (`0` or `1`).
    #[inline]
    #[must_use]
    pub const fn to_raw(self) -> u8 {
        self.raw
    }

    /// Returns the prime-subfield residue (`Some(0)` or `Some(1)`).
    #[inline]
    #[must_use]
    pub const fn to_residue(self) -> Option<u8> {
        Some(self.raw)
    }

    /// Returns the presentation index (`0` or `1`).
    #[inline]
    #[must_use]
    pub const fn to_index(self) -> u8 {
        self.raw
    }

    /// Returns the canonical element (identity).
    #[inline]
    #[must_use]
    pub const fn canonical(self) -> Self {
        self
    }

    /// Returns `true` iff `self == ZERO`.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.raw == 0
    }

    /// Returns `true` iff `self == ONE`.
    #[inline]
    #[must_use]
    pub const fn is_one(self) -> bool {
        self.raw == 1
    }

    /// `GF(2)` addition (XOR) in `const`.
    #[inline]
    #[must_use]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            raw: self.raw ^ rhs.raw,
        }
    }

    /// `GF(2)` subtraction (XOR) in `const`.
    #[inline]
    #[must_use]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            raw: self.raw ^ rhs.raw,
        }
    }

    /// `GF(2)` negation (identity) in `const`.
    #[inline]
    #[must_use]
    pub const fn neg(self) -> Self {
        self
    }

    /// `GF(2)` multiplication (AND) in `const`.
    #[inline]
    #[must_use]
    pub const fn mul(self, rhs: Self) -> Self {
        Self {
            raw: self.raw & rhs.raw,
        }
    }

    /// `GF(2)` squaring (identity) in `const`.
    #[inline]
    #[must_use]
    pub const fn square(self) -> Self {
        self
    }

    /// `GF(2)` multiplicative inverse (`inv(0) == 0`, `inv(1) == 1`) in `const`.
    #[inline]
    #[must_use]
    pub const fn inv(self) -> Self {
        self
    }

    /// Total `GF(2)` division (`x / 0 == 0`) in `const`.
    #[inline]
    #[must_use]
    pub const fn div(self, rhs: Self) -> Self {
        Self {
            raw: self.raw & rhs.raw,
        }
    }

    /// Exponentiation in `const` (`0^0 == 1`).
    #[inline]
    #[must_use]
    pub const fn const_pow(self, exponent: Nat<'_>) -> Self {
        if exponent.is_zero() {
            Self { raw: 1 }
        } else {
            self
        }
    }

    /// Lifts `0` or `1` in `const`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `value >= 2`.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn const_from_residue(value: Nat<'_>) -> Result<Self, RangeError> {
        if matches!(nat_cmp_limbs(&value, &[2]), Ordering::Less) {
            Ok(Self {
                raw: value.limb(0) as u8,
            })
        } else {
            Err(RangeError)
        }
    }

    /// Decodes index `0` or `1` in `const`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `index >= 2`.
    #[inline]
    pub const fn const_from_index(index: Nat<'_>) -> Result<Self, RangeError> {
        Self::const_from_residue(index)
    }
}

// ---------------------------------------------------------------------------
// Flat polynomial-basis binary family `binary::Polynomial<S, W>` (`2..=64`)
// ---------------------------------------------------------------------------

/// A flat characteristic-two field over `GF(2)[x]/(P(x))` for degree `2..=64`.
///
/// Uses the narrowest unsigned storage word `W` (`u8`, `u16`, `u32`, or `u64`).
/// Arithmetic is variable-time and unsuitable for secret data.
pub struct Polynomial<S, W>(PhantomData<fn() -> (S, W)>);

impl<S, W> Clone for Polynomial<S, W> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, W> Copy for Polynomial<S, W> {}
impl<S, W> Default for Polynomial<S, W> {
    #[inline]
    fn default() -> Self {
        Self(PhantomData)
    }
}
impl<S, W> PartialEq for Polynomial<S, W> {
    #[inline]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl<S, W> Eq for Polynomial<S, W> {}
impl<S, W> PartialOrd for Polynomial<S, W> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<S, W> Ord for Polynomial<S, W> {
    #[inline]
    fn cmp(&self, _: &Self) -> Ordering {
        Ordering::Equal
    }
}
impl<S, W> Hash for Polynomial<S, W> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::any::type_name::<Self>().hash(state);
    }
}
impl<S, W> fmt::Debug for Polynomial<S, W> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(core::any::type_name::<Self>())
    }
}

impl<S, W> seal::Sealed for Polynomial<S, W> {}
impl<S, W> Sealed for Polynomial<S, W> {}

struct PolyOrderConst<S, W>(PhantomData<fn() -> (S, W)>);

impl<S: BinaryPolySpec<W>, W: BinaryWord> PolyOrderConst<S, W> {
    const ORDER_TWO_POW_64: [u64; 2] = [0, 1];
}

macro_rules! impl_binary_poly {
    ($w:ty, $bits:literal, $bytes:literal) => {
        impl<S: BinaryPolySpec<$w>> BinaryField for Polynomial<S, $w> {}

        impl<S: BinaryPolySpec<$w>> Field for Polynomial<S, $w> {
            type Raw = $w;
            type Int = $w;
            type Prime = Gf1;

            const NAME: &'static str = S::NAME;
            const CHARACTERISTIC: Nat<'static> = Nat::from_u64(2);
            const DEGREE: u32 = S::DEGREE;
            const ORDER: Nat<'static> = if S::DEGREE == 64 {
                Nat::from_limbs(&PolyOrderConst::<S, $w>::ORDER_TWO_POW_64)
            } else {
                Nat::from_u64(1u64 << S::DEGREE)
            };
            #[allow(clippy::cast_possible_truncation)]
            const GROUP_ORDER: Self::Int = low_mask(S::DEGREE) as $w;
            const TWO_ADICITY: u32 = 0;
        }

        impl<S: BinaryPolySpec<$w>> FieldDesc for Polynomial<S, $w> {
            #[allow(clippy::cast_possible_truncation)]
            const DESC: Descriptor = Descriptor::polynomial(S::DEGREE as u8, S::POLY);
            const IS_BINARY: bool = true;
            // Physical lane geometry ($bytes) derives strictly from library-owned `$w`.
            const BUFFER_BYTES_OPT: Option<usize> = Some($bytes);
            // Mathematical metadata only; never read for memory layout or unsafe bounds.
            const BUFFER_STORAGE_BITS_OPT: Option<u32> = Some(S::DEGREE);

            #[inline]
            fn decode_elem_bytes(bytes: &[u8]) -> Elem<Self> {
                <Self as FieldBuffer>::decode(bytes)
            }

            #[inline]
            fn encode_elem_bytes(bytes: &mut [u8], elem: Elem<Self>) {
                <Self as FieldBuffer>::encode(bytes, elem);
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn elem_from_u64_words(words: &[u64]) -> Elem<Self> {
                Elem::<Self>::from_raw(words[0] as $w)
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64]) {
                out[0] = elem.to_raw() as u64;
            }
        }

        impl<S: BinaryPolySpec<$w>> FieldOps for Polynomial<S, $w> {
            type Storage = $w;

            const VALID: () = {
                assert!(
                    S::DEGREE >= 2 && S::DEGREE <= 64,
                    "Polynomial degree must be in 2..=64"
                );
                assert!(
                    narrowest_packed_width(S::DEGREE) == $bits,
                    "Polynomial raw word does not match narrowest degree width"
                );
                assert!(
                    valid_binary_poly_bits(S::DEGREE, S::POLY),
                    "Polynomial POLY bits do not match DEGREE or have even constant term"
                );
                if let Some(g) = S::GENERATOR {
                    let gv = g as u64;
                    assert!(
                        gv != 0 && (gv & !low_mask(S::DEGREE)) == 0,
                        "Polynomial GENERATOR out of range"
                    );
                }
                let gen_opt = match S::GENERATOR {
                    Some(g) => Some(g as u64),
                    None => None,
                };
                let fp =
                    fingerprint_binary_poly(S::NAME.as_bytes(), S::DEGREE, S::POLY, $bits, gen_opt);
                assert!(
                    fp == S::FINGERPRINT,
                    "Polynomial specification fingerprint mismatch"
                );
            };

            const ZERO_STORAGE: Self::Storage = {
                let () = Self::VALID;
                0
            };

            const ONE_STORAGE: Self::Storage = {
                let () = Self::VALID;
                1
            };

            #[inline]
            fn from_raw_storage(raw: <Self as Field>::Raw) -> Self::Storage {
                Elem::<Self>::from_raw(raw).raw
            }

            #[inline]
            fn to_raw_storage(storage: Self::Storage) -> <Self as Field>::Raw {
                storage
            }

            #[inline]
            fn eq_storage(left: &Self::Storage, right: &Self::Storage) -> bool {
                *left == *right
            }

            #[inline]
            fn cmp_storage(left: &Self::Storage, right: &Self::Storage) -> Ordering {
                left.cmp(right)
            }

            #[inline]
            fn hash_storage<H: Hasher>(storage: &Self::Storage, state: &mut H) {
                storage.hash(state);
            }

            fn fmt_debug_storage(
                storage: &Self::Storage,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                write!(f, "{}({:#x})", S::NAME, storage)
            }

            #[allow(clippy::cast_lossless)]
            fn fmt_display_storage(
                storage: &Self::Storage,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                fmt_binary_word(*storage as u64, S::DEGREE, $bytes, S::DISPLAY, f)
            }

            #[inline]
            fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                left ^ right
            }

            #[inline]
            fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                left ^ right
            }

            #[inline]
            fn neg_storage(value: Self::Storage) -> Self::Storage {
                value
            }

            #[inline]
            fn mul_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(left)
                    .mul(Elem::<Self>::from_internal(right))
                    .raw
            }

            #[inline]
            fn square_storage(value: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(value).square().raw
            }

            #[inline]
            fn inv_storage(value: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(value).inv().raw
            }

            #[inline]
            fn pow_storage(value: Self::Storage, exponent: &Nat<'_>) -> Self::Storage {
                Elem::<Self>::from_internal(value).const_pow(*exponent).raw
            }

            #[inline]
            fn from_residue_nat(value: &Nat<'_>) -> Result<Self::Storage, RangeError> {
                Elem::<Self>::const_from_residue(*value).map(|e| e.raw)
            }

            #[inline]
            fn to_residue_u64_or_limbs(storage: Self::Storage, out: &mut [u64]) -> Option<usize> {
                if storage == 0 {
                    Some(0)
                } else if storage == 1 {
                    out[0] = 1;
                    Some(1)
                } else {
                    None
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage {
                (value.limb(0) & 1) as $w
            }

            #[inline]
            fn from_index_nat(index: &Nat<'_>) -> Result<Self::Storage, RangeError> {
                Elem::<Self>::const_from_index(*index).map(|e| e.raw)
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn to_index_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                if storage == 0 {
                    0
                } else {
                    out[0] = storage as u64;
                    1
                }
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn frobenius_storage(storage: Self::Storage, power: u32) -> Self::Storage {
                let k = power % S::DEGREE;
                let mut cur = storage as u64;
                let mut i = 0;
                while i < k {
                    cur = gf2_poly_sqr_mod(cur, S::POLY);
                    i += 1;
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    cur as $w
                }
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                let mut acc = 0u64;
                let mut cur = storage as u64;
                let mut i = 0;
                while i < S::DEGREE {
                    acc ^= cur;
                    cur = gf2_poly_sqr_mod(cur, S::POLY);
                    i += 1;
                }
                if acc == 0 {
                    0
                } else {
                    out[0] = acc & 1;
                    1
                }
            }

            #[inline]
            fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                if storage == 0 {
                    0
                } else {
                    out[0] = 1;
                    1
                }
            }
        }

        impl<S: BinaryPolySpec<$w>> FieldBuffer for Polynomial<S, $w>
        where
            Self: crate::field::dispatch::KernelDispatch,
        {
            const BYTES: usize = $bytes;
            // Validated mathematical metadata (`1..=8*BYTES`); layout/unsafe depend only on `BYTES`/`$w`.
            const STORAGE_BITS: u32 = S::DEGREE;

            #[inline]
            fn decode(bytes: &[u8]) -> Elem<Self> {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    bytes.len(),
                    $bytes,
                    "FieldBuffer::decode: expected {} bytes for {}, got {}",
                    $bytes,
                    S::NAME,
                    bytes.len()
                );
                let arr: [u8; $bytes] = bytes.try_into().unwrap();
                Elem::<Self>::from_bytes(arr)
            }

            #[inline]
            fn encode(bytes: &mut [u8], value: Elem<Self>) {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    bytes.len(),
                    $bytes,
                    "FieldBuffer::encode: expected {} bytes for {}, got {}",
                    $bytes,
                    S::NAME,
                    bytes.len()
                );
                bytes.copy_from_slice(&value.to_bytes());
            }
        }

        impl<S: BinaryPolySpec<$w> + GeneratorSpec<Self>> HasGeneratorRaw for Polynomial<S, $w> {
            const GENERATOR_ELEM: Elem<Self> = {
                let () = Validate::<Self>::OK;
                assert!(
                    <S as BinaryPolySpec<$w>>::GENERATOR.is_some(),
                    "HasGenerator requires GENERATOR on BinaryPolySpec"
                );
                let g = <S as GeneratorSpec<Self>>::GENERATOR;
                assert!(
                    g.raw == <S as BinaryPolySpec<$w>>::GENERATOR.unwrap(),
                    "GeneratorSpec::GENERATOR must match BinaryPolySpec::GENERATOR"
                );
                g
            };
        }

        impl<S: BinaryPolySpec<$w> + GeneratorSpec<Self>> HasGenerator for Polynomial<S, $w> {}

        impl<S: BinaryPolySpec<$w>> ElemLiteral for Polynomial<S, $w> {
            const ZERO_LIT: Elem<Self> = Elem { raw: 0 };
            const ONE_LIT: Elem<Self> = {
                let () = Validate::<Self>::OK;
                Elem { raw: 1 }
            };
            const IS_BINARY_LIT: bool = true;

            #[allow(clippy::cast_possible_truncation)]
            fn from_signed_limbs(limbs: &[u64], _negative: bool) -> Elem<Self> {
                let nat = Nat::from_limbs(limbs);
                Elem::<Self>::const_from_index(nat).expect("binary literal exceeds 2^DEGREE")
            }
        }

        /// Inherent `const fn` surface for [`Elem<Polynomial<S, $w>>`].
        impl<S: BinaryPolySpec<$w>> Elem<Polynomial<S, $w>> {
            /// Canonicalizes a raw lane word by masking padding bits `>= DEGREE`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn from_raw(raw: $w) -> Self {
                let () = Validate::<Polynomial<S, $w>>::OK;
                Self {
                    raw: ((raw as u64) & low_mask(S::DEGREE)) as $w,
                }
            }

            /// Returns the canonical polynomial coordinate word.
            #[inline]
            #[must_use]
            pub const fn to_raw(self) -> $w {
                self.raw
            }

            /// Returns `Some(0)` for zero, `Some(1)` for one, and `None` otherwise.
            #[inline]
            #[must_use]
            pub const fn to_residue(self) -> Option<u8> {
                if self.raw == 0 {
                    Some(0)
                } else if self.raw == 1 {
                    Some(1)
                } else {
                    None
                }
            }

            /// Returns the numeric presentation index (`0..2^DEGREE`).
            #[inline]
            #[must_use]
            pub const fn to_index(self) -> $w {
                self.raw
            }

            /// Returns the canonicalized element (identity on already-valid [`Elem`]).
            #[inline]
            #[must_use]
            pub const fn canonical(self) -> Self {
                self
            }

            /// Returns `true` iff `self == ZERO`.
            #[inline]
            #[must_use]
            pub const fn is_zero(self) -> bool {
                self.raw == 0
            }

            /// Returns `true` iff `self == ONE`.
            #[inline]
            #[must_use]
            pub const fn is_one(self) -> bool {
                self.raw == 1
            }

            /// Field addition (XOR) in `const`.
            #[inline]
            #[must_use]
            pub const fn add(self, rhs: Self) -> Self {
                Self {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field subtraction (XOR) in `const`.
            #[inline]
            #[must_use]
            pub const fn sub(self, rhs: Self) -> Self {
                Self {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field negation (identity in characteristic 2) in `const`.
            #[inline]
            #[must_use]
            pub const fn neg(self) -> Self {
                self
            }

            /// Carry-less polynomial multiplication modulo `POLY` in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn mul(self, rhs: Self) -> Self {
                Self {
                    raw: gf2_poly_mul_mod(self.raw as u64, rhs.raw as u64, S::POLY) as $w,
                }
            }

            /// Carry-less squaring modulo `POLY` in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn square(self) -> Self {
                Self {
                    raw: gf2_poly_sqr_mod(self.raw as u64, S::POLY) as $w,
                }
            }

            /// Total multiplicative inverse in `const` via extended Euclidean algorithm (`inv(0) == 0`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn inv(self) -> Self {
                Self {
                    raw: gf2_poly_inv_mod(self.raw as u64, S::POLY) as $w,
                }
            }

            /// Total field division in `const` (`x / 0 == 0`).
            #[inline]
            #[must_use]
            pub const fn div(self, rhs: Self) -> Self {
                if rhs.raw == 0 {
                    Self { raw: 0 }
                } else {
                    self.mul(rhs.inv())
                }
            }

            /// Exponentiation in `const` (`0^0 == 1`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn const_pow(self, exponent: Nat<'_>) -> Self {
                Self {
                    raw: poly_pow_nat(self.raw as u64, &exponent, S::POLY) as $w,
                }
            }

            /// Lifts prime-subfield residue `0` or `1` in `const`.
            ///
            /// # Errors
            /// Returns [`RangeError`] when `value >= 2`.
            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn const_from_residue(value: Nat<'_>) -> Result<Self, RangeError> {
                let () = Validate::<Polynomial<S, $w>>::OK;
                if matches!(nat_cmp_limbs(&value, &[2]), Ordering::Less) {
                    Ok(Self {
                        raw: value.limb(0) as $w,
                    })
                } else {
                    Err(RangeError)
                }
            }

            /// Decodes a presentation index in `0..2^DEGREE` in `const`.
            ///
            /// # Errors
            /// Returns [`RangeError`] when `index >= 2^DEGREE`.
            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn const_from_index(index: Nat<'_>) -> Result<Self, RangeError> {
                let () = Validate::<Polynomial<S, $w>>::OK;
                let len = index.limb_len();
                if len > 1 {
                    return Err(RangeError);
                }
                let w = index.limb(0);
                if (w & !low_mask(S::DEGREE)) != 0 {
                    return Err(RangeError);
                }
                Ok(Self { raw: w as $w })
            }

            /// Decodes a little-endian byte array and masks excess high bits above `DEGREE`.
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; $bytes]) -> Self {
                Self::from_raw(<$w>::from_le_bytes(bytes))
            }

            /// Encodes this element as a zero-padded little-endian byte array.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; $bytes] {
                self.raw.to_le_bytes()
            }
        }
    };
}

impl_binary_poly!(u8, 8, 1);
impl_binary_poly!(u16, 16, 2);
impl_binary_poly!(u32, 32, 4);
impl_binary_poly!(u64, 64, 8);

// ---------------------------------------------------------------------------
// Basis-wrapped binary families `binary::Normal<S, W>` and `binary::Cantor<S, W>`
// ---------------------------------------------------------------------------

/// A normal-basis representation of $\mathbb{F}_{2^N}$ for `N ∈ {2, 4, 8}`.
///
/// Arithmetic is variable-time and unsuitable for secret data.
pub struct Normal<S, W = u8>(PhantomData<fn() -> (S, W)>);

/// A Cantor-basis representation of $\mathbb{F}_{2^N}$ for `N ∈ {2, 4, 8}`.
///
/// Arithmetic is variable-time and unsuitable for secret data.
pub struct Cantor<S, W = u8>(PhantomData<fn() -> (S, W)>);

macro_rules! impl_basis_family {
    (
        $name:ident,
        $spec_trait:ident,
        $basis_tag_expr:expr,
        $fp_fn:ident,
        $extra_param:ident,
        $kind_label:literal
    ) => {
        impl<S, W> Clone for $name<S, W> {
            #[inline]
            fn clone(&self) -> Self {
                *self
            }
        }
        impl<S, W> Copy for $name<S, W> {}
        impl<S, W> Default for $name<S, W> {
            #[inline]
            fn default() -> Self {
                Self(PhantomData)
            }
        }
        impl<S, W> PartialEq for $name<S, W> {
            #[inline]
            fn eq(&self, _: &Self) -> bool {
                true
            }
        }
        impl<S, W> Eq for $name<S, W> {}
        impl<S, W> PartialOrd for $name<S, W> {
            #[inline]
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl<S, W> Ord for $name<S, W> {
            #[inline]
            fn cmp(&self, _: &Self) -> Ordering {
                Ordering::Equal
            }
        }
        impl<S, W> Hash for $name<S, W> {
            #[inline]
            fn hash<H: Hasher>(&self, state: &mut H) {
                core::any::type_name::<Self>().hash(state);
            }
        }
        impl<S, W> fmt::Debug for $name<S, W> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(core::any::type_name::<Self>())
            }
        }

        impl<S, W> seal::Sealed for $name<S, W> {}
        impl<S, W> Sealed for $name<S, W> {}
        impl<S: $spec_trait<u8>> BinaryField for $name<S, u8> {}

        impl<S: $spec_trait<u8>> Field for $name<S, u8> {
            type Raw = u8;
            type Int = u8;
            type Prime = Gf1;

            const NAME: &'static str = S::NAME;
            const CHARACTERISTIC: Nat<'static> = Nat::from_u64(2);
            const DEGREE: u32 = S::DEGREE;
            const ORDER: Nat<'static> = Nat::from_u64(1u64 << S::DEGREE);
            #[allow(clippy::cast_possible_truncation)]
            const GROUP_ORDER: Self::Int = low_mask(S::DEGREE) as u8;
            const TWO_ADICITY: u32 = 0;
        }

        impl<S: $spec_trait<u8>> FieldDesc for $name<S, u8> {
            #[allow(clippy::cast_possible_truncation)]
            const DESC: Descriptor = Descriptor::basis(
                S::DEGREE as u8,
                S::POLY,
                $basis_tag_expr(S::$extra_param),
                S::TO_BASE,
                S::FROM_BASE,
            );
            const IS_BINARY: bool = true;
            // Physical lane geometry (1 byte) derives strictly from library-owned `u8`.
            const BUFFER_BYTES_OPT: Option<usize> = Some(1);
            // Mathematical metadata only; never read for memory layout or unsafe bounds.
            const BUFFER_STORAGE_BITS_OPT: Option<u32> = Some(S::DEGREE);

            #[inline]
            fn decode_elem_bytes(bytes: &[u8]) -> Elem<Self> {
                <Self as FieldBuffer>::decode(bytes)
            }

            #[inline]
            fn encode_elem_bytes(bytes: &mut [u8], elem: Elem<Self>) {
                <Self as FieldBuffer>::encode(bytes, elem);
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn elem_from_u64_words(words: &[u64]) -> Elem<Self> {
                Elem::<Self>::from_raw(words[0] as u8)
            }

            #[inline]
            fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64]) {
                out[0] = u64::from(elem.to_raw());
            }
        }

        impl<S: $spec_trait<u8>> FieldOps for $name<S, u8> {
            type Storage = u8;

            const VALID: () = {
                assert!(
                    matches!(S::DEGREE, 2 | 4 | 8),
                    concat!($kind_label, " basis degree must be 2, 4, or 8")
                );
                assert!(
                    valid_binary_poly_bits(S::DEGREE, S::POLY),
                    concat!($kind_label, " POLY does not match DEGREE")
                );
                assert!(
                    valid_basis_pair(S::DEGREE, S::TO_BASE, S::FROM_BASE),
                    concat!(
                        $kind_label,
                        " TO_BASE / FROM_BASE tables are invalid or non-invertible"
                    )
                );
                if let Some(g) = S::GENERATOR {
                    #[allow(clippy::cast_lossless)]
                    let gv = g as u64;
                    assert!(
                        gv != 0 && (gv & !low_mask(S::DEGREE)) == 0,
                        concat!($kind_label, " GENERATOR out of range")
                    );
                }
                let gen_opt = match S::GENERATOR {
                    Some(g) => Some(g as u64),
                    None => None,
                };
                let fp = $fp_fn(
                    S::NAME.as_bytes(),
                    S::DEGREE,
                    S::POLY,
                    S::$extra_param,
                    &S::TO_BASE,
                    &S::FROM_BASE,
                    gen_opt,
                );
                assert!(
                    fp == S::FINGERPRINT,
                    concat!($kind_label, " specification fingerprint mismatch")
                );
            };

            const ZERO_STORAGE: Self::Storage = {
                let () = Self::VALID;
                0
            };

            const ONE_STORAGE: Self::Storage = {
                let () = Self::VALID;
                apply_basis_u8(S::FROM_BASE, 1)
            };

            #[inline]
            fn from_raw_storage(raw: <Self as Field>::Raw) -> Self::Storage {
                Elem::<Self>::from_raw(raw).raw
            }

            #[inline]
            fn to_raw_storage(storage: Self::Storage) -> <Self as Field>::Raw {
                storage
            }

            #[inline]
            fn eq_storage(left: &Self::Storage, right: &Self::Storage) -> bool {
                *left == *right
            }

            #[inline]
            fn cmp_storage(left: &Self::Storage, right: &Self::Storage) -> Ordering {
                left.cmp(right)
            }

            #[inline]
            fn hash_storage<H: Hasher>(storage: &Self::Storage, state: &mut H) {
                storage.hash(state);
            }

            fn fmt_debug_storage(
                storage: &Self::Storage,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                write!(f, "{}({storage:#04x})", S::NAME)
            }

            fn fmt_display_storage(
                storage: &Self::Storage,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                fmt_binary_word(u64::from(*storage), S::DEGREE, 1, S::DISPLAY, f)
            }

            #[inline]
            fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                left ^ right
            }

            #[inline]
            fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                left ^ right
            }

            #[inline]
            fn neg_storage(value: Self::Storage) -> Self::Storage {
                value
            }

            #[inline]
            fn mul_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(left)
                    .mul(Elem::<Self>::from_internal(right))
                    .raw
            }

            #[inline]
            fn square_storage(value: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(value).square().raw
            }

            #[inline]
            fn inv_storage(value: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(value).inv().raw
            }

            #[inline]
            fn pow_storage(value: Self::Storage, exponent: &Nat<'_>) -> Self::Storage {
                Elem::<Self>::from_internal(value).const_pow(*exponent).raw
            }

            #[inline]
            fn from_residue_nat(value: &Nat<'_>) -> Result<Self::Storage, RangeError> {
                Elem::<Self>::const_from_residue(*value).map(|e| e.raw)
            }

            #[inline]
            fn to_residue_u64_or_limbs(storage: Self::Storage, out: &mut [u64]) -> Option<usize> {
                if storage == 0 {
                    Some(0)
                } else if storage == Self::ONE_STORAGE {
                    out[0] = 1;
                    Some(1)
                } else {
                    None
                }
            }

            #[inline]
            fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage {
                if (value.limb(0) & 1) == 0 {
                    0
                } else {
                    Self::ONE_STORAGE
                }
            }

            #[inline]
            fn from_index_nat(index: &Nat<'_>) -> Result<Self::Storage, RangeError> {
                Elem::<Self>::const_from_index(*index).map(|e| e.raw)
            }

            #[inline]
            fn to_index_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                if storage == 0 {
                    0
                } else {
                    out[0] = u64::from(storage);
                    1
                }
            }

            #[inline]
            fn frobenius_storage(storage: Self::Storage, power: u32) -> Self::Storage {
                let k = power % S::DEGREE;
                let mut cur = Elem::<Self>::from_internal(storage);
                let mut i = 0;
                while i < k {
                    cur = cur.square();
                    i += 1;
                }
                cur.raw
            }

            #[inline]
            fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                let poly_el = u64::from(apply_basis_u8(S::TO_BASE, storage));
                let mut acc = 0u64;
                let mut cur = poly_el;
                let mut i = 0;
                while i < S::DEGREE {
                    acc ^= cur;
                    cur = gf2_poly_sqr_mod(cur, S::POLY);
                    i += 1;
                }
                if acc == 0 {
                    0
                } else {
                    out[0] = acc & 1;
                    1
                }
            }

            #[inline]
            fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                if storage == 0 {
                    0
                } else {
                    out[0] = 1;
                    1
                }
            }
        }

        impl<S: $spec_trait<u8>> FieldBuffer for $name<S, u8>
        where
            Self: crate::field::dispatch::KernelDispatch,
        {
            const BYTES: usize = 1;
            // Validated mathematical metadata (`2 | 4 | 8`); layout/unsafe depend only on `BYTES`/`u8`.
            const STORAGE_BITS: u32 = S::DEGREE;

            #[inline]
            fn decode(bytes: &[u8]) -> Elem<Self> {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    bytes.len(),
                    1,
                    "FieldBuffer::decode: expected 1 byte for {}, got {}",
                    S::NAME,
                    bytes.len()
                );
                Elem::<Self>::from_raw(bytes[0])
            }

            #[inline]
            fn encode(bytes: &mut [u8], value: Elem<Self>) {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    bytes.len(),
                    1,
                    "FieldBuffer::encode: expected 1 byte for {}, got {}",
                    S::NAME,
                    bytes.len()
                );
                bytes[0] = value.to_raw();
            }
        }

        impl<S: $spec_trait<u8> + GeneratorSpec<Self>> HasGeneratorRaw for $name<S, u8> {
            const GENERATOR_ELEM: Elem<Self> = {
                let () = Validate::<Self>::OK;
                assert!(
                    <S as $spec_trait<u8>>::GENERATOR.is_some(),
                    "HasGenerator requires GENERATOR on spec"
                );
                let g = <S as GeneratorSpec<Self>>::GENERATOR;
                assert!(
                    g.raw == <S as $spec_trait<u8>>::GENERATOR.unwrap(),
                    "GeneratorSpec::GENERATOR must match spec GENERATOR"
                );
                g
            };
        }

        impl<S: $spec_trait<u8> + GeneratorSpec<Self>> HasGenerator for $name<S, u8> {}

        impl<S: $spec_trait<u8>> ElemLiteral for $name<S, u8> {
            const ZERO_LIT: Elem<Self> = Elem { raw: 0 };
            const ONE_LIT: Elem<Self> = {
                let () = Validate::<Self>::OK;
                Elem {
                    raw: apply_basis_u8(S::FROM_BASE, 1),
                }
            };
            const IS_BINARY_LIT: bool = true;

            #[allow(clippy::cast_possible_truncation)]
            fn from_signed_limbs(limbs: &[u64], negative: bool) -> Elem<Self> {
                assert!(
                    !negative,
                    "characteristic-2 basis literal cannot be negative"
                );
                let nat = Nat::from_limbs(limbs);
                let idx = Elem::<Self>::const_from_index(nat)
                    .expect("basis polynomial-coordinate literal exceeds 2^DEGREE");
                Elem::<Self>::from_raw(apply_basis_u8(S::FROM_BASE, idx.raw))
            }
        }

        /// Inherent `const fn` surface for [`Elem<$name<S, u8>>`].
        impl<S: $spec_trait<u8>> Elem<$name<S, u8>> {
            /// Canonicalizes a raw coordinate byte by masking padding bits `>= DEGREE`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn from_raw(raw: u8) -> Self {
                let () = Validate::<$name<S, u8>>::OK;
                Self {
                    raw: raw & (low_mask(S::DEGREE) as u8),
                }
            }

            /// Returns the canonical basis coordinate byte.
            #[inline]
            #[must_use]
            pub const fn to_raw(self) -> u8 {
                self.raw
            }

            /// Returns `Some(0)` for zero, `Some(1)` for multiplicative identity, and `None` otherwise.
            #[inline]
            #[must_use]
            pub const fn to_residue(self) -> Option<u8> {
                if self.raw == 0 {
                    Some(0)
                } else if self.raw == apply_basis_u8(S::FROM_BASE, 1) {
                    Some(1)
                } else {
                    None
                }
            }

            /// Returns the numeric presentation index (`0..2^DEGREE`).
            #[inline]
            #[must_use]
            pub const fn to_index(self) -> u8 {
                self.raw
            }

            /// Returns the canonicalized element (identity on already-valid [`Elem`]).
            #[inline]
            #[must_use]
            pub const fn canonical(self) -> Self {
                self
            }

            /// Returns `true` iff `self == ZERO`.
            #[inline]
            #[must_use]
            pub const fn is_zero(self) -> bool {
                self.raw == 0
            }

            /// Returns `true` iff `self == ONE`.
            #[inline]
            #[must_use]
            pub const fn is_one(self) -> bool {
                self.raw == apply_basis_u8(S::FROM_BASE, 1)
            }

            /// Field addition (XOR) in `const`.
            #[inline]
            #[must_use]
            pub const fn add(self, rhs: Self) -> Self {
                Self {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field subtraction (XOR) in `const`.
            #[inline]
            #[must_use]
            pub const fn sub(self, rhs: Self) -> Self {
                Self {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field negation (identity in characteristic 2) in `const`.
            #[inline]
            #[must_use]
            pub const fn neg(self) -> Self {
                self
            }

            /// Field multiplication in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn mul(self, rhs: Self) -> Self {
                let a_poly = apply_basis_u8(S::TO_BASE, self.raw) as u64;
                let b_poly = apply_basis_u8(S::TO_BASE, rhs.raw) as u64;
                let prod = gf2_poly_mul_mod(a_poly, b_poly, S::POLY) as u8;
                Self {
                    raw: apply_basis_u8(S::FROM_BASE, prod),
                }
            }

            /// Field squaring in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn square(self) -> Self {
                let a_poly = apply_basis_u8(S::TO_BASE, self.raw) as u64;
                let sq = gf2_poly_sqr_mod(a_poly, S::POLY) as u8;
                Self {
                    raw: apply_basis_u8(S::FROM_BASE, sq),
                }
            }

            /// Total multiplicative inverse in `const` via extended Euclidean algorithm (`inv(0) == 0`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn inv(self) -> Self {
                if self.raw == 0 {
                    return Self { raw: 0 };
                }
                let a_poly = apply_basis_u8(S::TO_BASE, self.raw) as u64;
                let inv_poly = gf2_poly_inv_mod(a_poly, S::POLY) as u8;
                Self {
                    raw: apply_basis_u8(S::FROM_BASE, inv_poly),
                }
            }

            /// Total field division in `const` (`x / 0 == 0`).
            #[inline]
            #[must_use]
            pub const fn div(self, rhs: Self) -> Self {
                if rhs.raw == 0 {
                    Self { raw: 0 }
                } else {
                    self.mul(rhs.inv())
                }
            }

            /// Exponentiation in `const` (`0^0 == 1`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn const_pow(self, exponent: Nat<'_>) -> Self {
                let a_poly = apply_basis_u8(S::TO_BASE, self.raw) as u64;
                let p = poly_pow_nat(a_poly, &exponent, S::POLY) as u8;
                Self {
                    raw: apply_basis_u8(S::FROM_BASE, p),
                }
            }

            /// Lifts prime-subfield residue `0` or `1` in `const`.
            ///
            /// # Errors
            /// Returns [`RangeError`] when `value >= 2`.
            #[inline]
            pub const fn const_from_residue(value: Nat<'_>) -> Result<Self, RangeError> {
                let () = Validate::<$name<S, u8>>::OK;
                if !matches!(nat_cmp_limbs(&value, &[2]), Ordering::Less) {
                    return Err(RangeError);
                }
                if value.is_zero() {
                    Ok(Self { raw: 0 })
                } else {
                    Ok(Self {
                        raw: apply_basis_u8(S::FROM_BASE, 1),
                    })
                }
            }

            /// Decodes a presentation index in `0..2^DEGREE` in `const`.
            ///
            /// # Errors
            /// Returns [`RangeError`] when `index >= 2^DEGREE`.
            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn const_from_index(index: Nat<'_>) -> Result<Self, RangeError> {
                let () = Validate::<$name<S, u8>>::OK;
                if index.limb_len() > 1 {
                    return Err(RangeError);
                }
                let w = index.limb(0);
                if (w & !low_mask(S::DEGREE)) != 0 {
                    return Err(RangeError);
                }
                Ok(Self { raw: w as u8 })
            }

            /// Decodes a single-byte lane and masks excess bits above `DEGREE`.
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; 1]) -> Self {
                Self::from_raw(bytes[0])
            }

            /// Encodes this element into a single masked canonical byte.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; 1] {
                [self.raw]
            }
        }
    };
}

const fn normal_tag(element: u8) -> BasisTag {
    BasisTag::Normal { element }
}

const fn cantor_tag(seed: u8) -> BasisTag {
    BasisTag::Cantor { seed }
}

impl_basis_family!(
    Normal,
    BinaryNormalSpec,
    normal_tag,
    fingerprint_binary_normal,
    ELEMENT,
    "Normal"
);
impl_basis_family!(
    Cantor,
    BinaryCantorSpec,
    cantor_tag,
    fingerprint_binary_cantor,
    SEED,
    "Cantor"
);

#[cfg(test)]
mod tests {
    use core::fmt::Write as _;
    use core::hint::black_box;

    use super::*;
    use crate::binary::Aes8;
    use crate::field::FieldElem;

    crate::field! {
        Poly5 = binary(0x25);
        Poly12 = binary(0x1053);
        Poly24 = binary(0x100_001B);
        Poly64 = binary(0x1_0000_0000_0000_001b);
        Norm4 = binary(0x13, basis = normal(0x8));
        Cant4 = binary(0x13, basis = cantor(0xE));
        Norm8 = binary(0x11B, basis = normal(0x20));
        Cant8 = binary(0x11B, basis = cantor(0x20));
    }

    struct SimpleHasher(u64);

    impl Hasher for SimpleHasher {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(1_099_511_628_211) ^ u64::from(b);
            }
        }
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

    fn exercise_marker<T: Clone + Default + Eq + Ord + Hash + fmt::Debug>() {
        let a = T::default();
        let b = a.clone();
        assert_eq!(black_box(&a), black_box(&b));
        assert_eq!(black_box(&a).cmp(black_box(&b)), Ordering::Equal);
        assert_eq!(
            black_box(&a).partial_cmp(black_box(&b)),
            Some(Ordering::Equal)
        );
        let mut h1 = SimpleHasher(1);
        let mut h2 = SimpleHasher(1);
        a.hash(&mut h1);
        b.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());
        let mut dbg = StackBuf::new();
        write!(dbg, "{a:?}").unwrap();
        assert_ne!(dbg.as_str(), "");
    }

    #[test]
    fn binary_const_validation_helpers_and_poly_ops_cover_edge_branches() {
        assert_eq!(low_mask(black_box(0)), 0);
        assert_eq!(low_mask(black_box(5)), 0x1F);
        assert_eq!(low_mask(black_box(64)), u64::MAX);
        assert_eq!(low_mask(black_box(65)), u64::MAX);

        assert!(valid_binary_poly_bits(black_box(2), black_box(0x7)));
        assert!(valid_binary_poly_bits(black_box(8), black_box(0x11B)));
        assert!(valid_binary_poly_bits(
            black_box(64),
            black_box(0x1_0000_0000_0000_001b)
        ));
        assert!(!valid_binary_poly_bits(black_box(1), black_box(0x3)));
        assert!(!valid_binary_poly_bits(black_box(65), black_box(0x1)));
        assert!(!valid_binary_poly_bits(black_box(8), black_box(0x11A)));
        assert!(!valid_binary_poly_bits(black_box(8), black_box(0x21B)));
        assert!(!valid_binary_poly_bits(black_box(8), black_box(0x1B)));

        let crate::__private::DescNode::Basis {
            to_base: norm_to,
            from_base: norm_from,
            ..
        } = Norm8::DESC.nodes[Norm8::DESC.root as usize]
        else {
            unreachable!();
        };
        let crate::__private::DescNode::Basis {
            to_base: cant4_to,
            from_base: cant4_from,
            ..
        } = Cant4::DESC.nodes[Cant4::DESC.root as usize]
        else {
            unreachable!();
        };
        assert!(valid_basis_pair(
            black_box(8),
            black_box(norm_to),
            black_box(norm_from)
        ));
        assert!(valid_basis_pair(
            black_box(4),
            black_box(cant4_to),
            black_box(cant4_from)
        ));
        assert!(!valid_basis_pair(
            black_box(3),
            black_box(cant4_to),
            black_box(cant4_from)
        ));
        let mut bad_high = cant4_to;
        bad_high[0] |= 0x80;
        assert!(!valid_basis_pair(
            black_box(4),
            black_box(bad_high),
            black_box(cant4_from)
        ));
        let mut bad_tail = cant4_to;
        bad_tail[4] = 1;
        assert!(!valid_basis_pair(
            black_box(4),
            black_box(bad_tail),
            black_box(cant4_from)
        ));
        let mut bad_inv = norm_to;
        bad_inv[1] = bad_inv[0];
        assert!(!valid_basis_pair(
            black_box(8),
            black_box(bad_inv),
            black_box(norm_from)
        ));
        let mut zero_one = norm_from;
        zero_one[0] = 0;
        assert!(!valid_basis_pair(
            black_box(8),
            black_box(norm_to),
            black_box(zero_one)
        ));

        assert_eq!(gf2_poly_mul_mod(black_box(0), black_box(5), 0x11B), 0);
        assert_eq!(gf2_poly_mul_mod(black_box(5), black_box(0), 0x11B), 0);
        assert_eq!(gf2_poly_sqr_mod(black_box(0), 0x11B), 0);
        assert_eq!(gf2_poly_inv_mod(black_box(0), 0x11B), 0);
        assert_eq!(gf2_poly_inv_mod(black_box(1), 0x11B), 1);
        // Reducible modulus `x^2 + 1 = 0x5` with `x + 1 = 0x3` hits `u == 0`.
        assert_eq!(gf2_poly_inv_mod(black_box(0x3), black_box(0x5)), 0);
    }

    #[test]
    fn gf1_inherent_const_fns_and_ops_work_at_runtime() {
        let z = Elem::<Gf1>::from_raw(black_box(2));
        let o = Elem::<Gf1>::from_raw(black_box(3));
        assert_eq!(z.to_raw(), 0);
        assert_eq!(o.to_raw(), 1);
        assert_eq!(z.to_residue(), Some(0));
        assert_eq!(o.to_residue(), Some(1));
        assert_eq!(o.to_index(), 1);
        assert_eq!(o.canonical(), o);
        assert!(z.is_zero());
        assert!(!o.is_zero());
        assert!(o.is_one());
        assert!(!z.is_one());

        assert_eq!(z.add(o), o);
        assert_eq!(o.add(o), z);
        assert_eq!(o.sub(o), z);
        assert_eq!(o.neg(), o);
        assert_eq!(o.mul(o), o);
        assert_eq!(o.mul(z), z);
        assert_eq!(o.square(), o);
        assert_eq!(z.inv(), z);
        assert_eq!(o.inv(), o);
        assert_eq!(o.div(o), o);
        assert_eq!(o.div(z), z);
        assert_eq!(z.const_pow(black_box(Nat::from_u64(0))), o);
        assert_eq!(z.const_pow(black_box(Nat::from_u64(5))), z);
        assert_eq!(o.const_pow(black_box(Nat::from_u64(5))), o);

        assert_eq!(
            Elem::<Gf1>::const_from_residue(black_box(Nat::from_u64(0))),
            Ok(z)
        );
        assert_eq!(
            Elem::<Gf1>::const_from_residue(black_box(Nat::from_u64(1))),
            Ok(o)
        );
        assert_eq!(
            Elem::<Gf1>::const_from_residue(black_box(Nat::from_u64(2))),
            Err(RangeError)
        );
        assert_eq!(
            Elem::<Gf1>::const_from_index(black_box(Nat::from_u64(1))),
            Ok(o)
        );
        assert_eq!(
            Elem::<Gf1>::const_from_index(black_box(Nat::from_u64(2))),
            Err(RangeError)
        );

        assert_eq!(<Gf1 as ElemLiteral>::from_signed_limbs(&[], false), z);
        assert_eq!(<Gf1 as ElemLiteral>::from_signed_limbs(&[1], false), o);

        assert_eq!(Gf1::from_nat_mod_char_nat(&Nat::from_u64(5)), 1);
        assert_eq!(Gf1::frobenius_storage(1, 3), 1);
        let mut out = [0u64; 1];
        assert_eq!(Gf1::to_residue_u64_or_limbs(0, &mut out), Some(0));
        assert_eq!(Gf1::to_residue_u64_or_limbs(1, &mut out), Some(1));
        assert_eq!(Gf1::to_index_limbs(0, &mut out), 0);
        assert_eq!(Gf1::to_index_limbs(1, &mut out), 1);
        assert_eq!(Gf1::trace_limbs(0, &mut out), 0);
        assert_eq!(Gf1::trace_limbs(1, &mut out), 1);
        assert_eq!(Gf1::norm_limbs(0, &mut out), 0);
        assert_eq!(Gf1::norm_limbs(1, &mut out), 1);
        let mut w = [0u64; 1];
        Gf1::elem_to_u64_words(o, &mut w);
        assert_eq!(Gf1::elem_from_u64_words(&w), o);

        let mut buf = StackBuf::new();
        write!(buf, "{z:?} {o}").unwrap();
        assert_eq!(buf.as_str(), "GF(2)(0) 1");
        assert_eq!(z.cmp(&o), Ordering::Less);
        let mut h = SimpleHasher(7);
        o.hash(&mut h);
        assert_ne!(h.finish(), 7);
    }

    #[test]
    #[should_panic(expected = "GF(2) literal must be 0 or 1")]
    fn gf1_from_signed_limbs_panics_out_of_range() {
        let _ = <Gf1 as ElemLiteral>::from_signed_limbs(black_box(&[2]), false);
    }

    #[test]
    fn basis_markers_and_inherent_const_fns() {
        exercise_marker::<Gf1>();
        exercise_marker::<Norm4>();
        exercise_marker::<Cant4>();
        exercise_marker::<Norm8>();
        exercise_marker::<Cant8>();

        let n_zero = Elem::<Norm8>::from_raw(black_box(0));
        let n_one = Elem::<Norm8>::from_raw(black_box(0xFF));
        let n_val = Elem::<Norm8>::from_raw(black_box(0x53));
        assert_eq!(n_zero.to_residue(), Some(0));
        assert_eq!(n_one.to_residue(), Some(1));
        assert_eq!(n_val.to_residue(), None);
        assert_eq!(n_val.to_index(), 0x53);
        assert_eq!(n_val.canonical(), n_val);
        assert!(n_zero.is_zero());
        assert!(n_one.is_one());
        assert_eq!(n_val.add(n_one).sub(n_one), n_val);
        assert_eq!(n_val.neg(), n_val);
        assert_eq!(n_val.mul(n_val.inv()), n_one);
        assert_eq!(n_zero.inv(), n_zero);
        assert_eq!(n_val.div(n_zero), n_zero);
        assert_eq!(n_val.div(n_val), n_one);
        assert_eq!(n_val.square(), n_val.mul(n_val));
        assert_eq!(n_zero.const_pow(black_box(Nat::from_u64(0))), n_one);
        assert_eq!(n_val.const_pow(black_box(Nat::from_u64(255))), n_one);
        assert_eq!(
            Elem::<Norm8>::const_from_residue(black_box(Nat::from_u64(0))),
            Ok(n_zero)
        );
        assert_eq!(
            Elem::<Norm8>::const_from_residue(black_box(Nat::from_u64(1))),
            Ok(n_one)
        );
        assert_eq!(
            Elem::<Norm8>::const_from_residue(black_box(Nat::from_u64(2))),
            Err(RangeError)
        );
        assert_eq!(
            Elem::<Norm4>::const_from_index(black_box(Nat::from_u64(16))),
            Err(RangeError)
        );
        assert_eq!(
            Elem::<Norm4>::const_from_index(black_box(Nat::from_limbs(&[1, 1]))),
            Err(RangeError)
        );
        assert_eq!(Elem::<Norm8>::from_bytes(n_val.to_bytes()), n_val);
        assert_eq!(
            <Norm8 as ElemLiteral>::from_signed_limbs(black_box(&[1]), false),
            n_one
        );
        assert_eq!(
            <Cant8 as ElemLiteral>::from_signed_limbs(black_box(&[1]), false),
            Elem::<Cant8>::ONE
        );

        let c_zero = Elem::<Cant4>::from_raw(black_box(0));
        let c_one = Elem::<Cant4>::ONE;
        let c_val = Elem::<Cant4>::from_raw(black_box(0x15));
        assert_eq!(c_val.to_raw(), 0x05);
        assert_eq!(c_zero.to_residue(), Some(0));
        assert_eq!(c_one.to_residue(), Some(1));
        assert_eq!(c_val.to_residue(), None);
        assert_eq!(c_val.add(c_one).sub(c_one), c_val);
        assert_eq!(c_val.div(c_zero), c_zero);
        assert_eq!(c_val.div(c_val), c_one);
        assert_eq!(c_val.canonical(), c_val);

        assert_eq!(Norm8::from_nat_mod_char_nat(&Nat::from_u64(4)), 0);
        assert_eq!(Norm8::from_nat_mod_char_nat(&Nat::from_u64(5)), 0xFF);
        let mut buf_u64 = [0u64; 1];
        assert_eq!(Norm8::to_residue_u64_or_limbs(0xFF, &mut buf_u64), Some(1));
        assert_eq!(Norm8::to_residue_u64_or_limbs(0x03, &mut buf_u64), None);
        assert_eq!(Norm8::norm_limbs(0, &mut buf_u64), 0);
        assert_eq!(Norm8::norm_limbs(0x53, &mut buf_u64), 1);
        let mut saw_t0 = false;
        let mut saw_t1 = false;
        for b in 0..16u8 {
            if Norm8::trace_limbs(b, &mut buf_u64) == 0 {
                saw_t0 = true;
            } else {
                saw_t1 = true;
            }
        }
        assert!(saw_t0 && saw_t1);
    }

    #[test]
    fn polynomial_markers_and_inherent_const_fns() {
        exercise_marker::<Aes8>();
        exercise_marker::<Poly5>();
        exercise_marker::<Poly12>();
        exercise_marker::<Poly24>();
        exercise_marker::<Poly64>();

        let p5 = Elem::<Poly5>::from_raw(black_box(0xFF));
        assert_eq!(p5.to_raw(), 0x1F);
        assert_eq!(p5.canonical(), p5);
        assert_eq!(p5.to_residue(), None);
        assert_eq!(Elem::<Poly5>::ZERO.to_residue(), Some(0));
        assert_eq!(Elem::<Poly5>::ONE.to_residue(), Some(1));
        assert_eq!(p5.add(Elem::<Poly5>::ONE).sub(Elem::<Poly5>::ONE), p5);
        assert_eq!(p5.div(Elem::<Poly5>::ZERO), Elem::<Poly5>::ZERO);
        assert_eq!(p5.div(p5), Elem::<Poly5>::ONE);
        assert_eq!(
            Elem::<Poly5>::const_from_index(black_box(Nat::from_limbs(&[1, 1]))),
            Err(RangeError)
        );
        assert_eq!(
            Elem::<Poly5>::const_from_residue(black_box(Nat::from_u64(2))),
            Err(RangeError)
        );
        assert_eq!(
            <Poly5 as ElemLiteral>::from_signed_limbs(black_box(&[0x15]), false),
            Elem::<Poly5>::from_raw(0x15)
        );

        let p12 = Elem::<Poly12>::from_raw(black_box(0xF123));
        assert_eq!(p12.to_raw(), 0x0123);
        assert_eq!(p12.div(p12), Elem::<Poly12>::ONE);
        assert_eq!(p12.div(Elem::<Poly12>::ZERO), Elem::<Poly12>::ZERO);
        assert_eq!(
            <Poly12 as ElemLiteral>::from_signed_limbs(black_box(&[0x123]), false),
            p12
        );

        let p24 = Elem::<Poly24>::from_raw(black_box(0xFF12_3456));
        assert_eq!(p24.to_raw(), 0x0012_3456);
        assert_eq!(p24.div(p24), Elem::<Poly24>::ONE);
        assert_eq!(
            <Poly24 as ElemLiteral>::from_signed_limbs(black_box(&[0x12_3456]), false),
            p24
        );

        let p64 = Elem::<Poly64>::from_raw(black_box(0x1234_5678_9abc_def0));
        assert_eq!(p64.canonical(), p64);
        assert_eq!(p64.div(p64), Elem::<Poly64>::ONE);
        assert_eq!(p64.div(Elem::<Poly64>::ZERO), Elem::<Poly64>::ZERO);
        assert_eq!(p64.roundtrip_bytes_check(), p64);
        assert_eq!(
            <Poly64 as ElemLiteral>::from_signed_limbs(black_box(&[0x1234_5678_9abc_def0]), false),
            p64
        );
    }

    trait RoundtripCheck: Sized {
        fn roundtrip_bytes_check(self) -> Self;
    }

    impl RoundtripCheck for Elem<Poly64> {
        fn roundtrip_bytes_check(self) -> Self {
            Self::from_bytes(self.to_bytes())
        }
    }

    #[test]
    #[should_panic(expected = "characteristic-2 basis literal cannot be negative")]
    fn normal_from_signed_limbs_rejects_negative() {
        let _ = <Norm8 as ElemLiteral>::from_signed_limbs(black_box(&[1]), true);
    }

    fn exercise_binary_field_ops<F: BinaryField + FieldBuffer<Raw = u8, Int = u8>>() {
        let z = <Elem<F> as FieldElem>::ZERO;
        let o = <Elem<F> as FieldElem>::ONE;
        let a = <Elem<F> as FieldElem>::from_raw(0x05);
        assert_eq!(a.square(), a * a);
        assert_eq!(a * a.inv(), o);
        assert_eq!(<Elem<F> as FieldElem>::pow(a, 5u64), a * a * a * a * a);
        assert_eq!(<Elem<F> as FieldElem>::from_residue(1u64), Ok(o));
        assert_eq!(<Elem<F> as FieldElem>::to_residue(o), Some(1));
        assert_eq!(<Elem<F> as FieldElem>::to_residue(z), Some(0));
        assert_eq!(<Elem<F> as FieldElem>::to_residue(a), None);
        assert_eq!(<Elem<F> as FieldElem>::from_nat_mod_char(3u64), o);
        let idx = <Elem<F> as FieldElem>::to_index(a);
        assert_eq!(<Elem<F> as FieldElem>::from_index(u64::from(idx)), Ok(a));
        assert_eq!(<Elem<F> as FieldElem>::to_index(z), 0);
        let _ = a.frobenius(2);
        let _ = z.trace();
        let _ = a.trace();
        assert_eq!(z.norm(), Elem::<Gf1>::ZERO);
        assert_eq!(a.norm(), Elem::<Gf1>::ONE);
        assert_eq!(z.cmp(&o), Ordering::Less);
        let mut h = SimpleHasher(11);
        a.hash(&mut h);
        assert_ne!(h.finish(), 11);
        let mut buf = [0u8; 1];
        F::encode(&mut buf, a);
        assert_eq!(F::decode(&buf), a);
        let mut text = StackBuf::new();
        write!(text, "{a:?} {a}").unwrap();
        assert_ne!(text.as_str(), "");
    }

    #[test]
    fn binary_trait_ops_and_buffer_roundtrips() {
        exercise_binary_field_ops::<Poly5>();
        exercise_binary_field_ops::<Aes8>();
        exercise_binary_field_ops::<Norm8>();
        exercise_binary_field_ops::<Cant8>();
    }
}
