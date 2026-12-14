//! Prime field family `prime::Prime<S, W>` and [`PrimeField`] trait.
//!
//! Odd primes `p >= 3` only (`p = 2` is [`binary::Gf1`](crate::binary::Gf1)).
//! Specialized reduction strategies (Mersenne31 fold for `p = 2^31 - 1` on
//! `u32`, Goldilocks fold for `p = 2^64 - 2^32 + 1` on `u64`, dedicated two-limb
//! fast paths for `Uint<2>`, and CIOS Montgomery for multi-limb primes) are
//! derived exclusively inside `fgf` from `MODULUS`, never from a spec strategy
//! tag.
//!
//! Arithmetic is variable-time and unsuitable for secret data.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

use crate::__private::{
    Descriptor, ElemLiteral, FieldDesc, GeneratorSpec, MAX_PRIME_LIMBS, PrimePresentationTag,
    PrimeSpec, Sealed, TwoAdicRootSpec, fingerprint_prime, limb_trailing_zeros, nat_cmp_limbs,
    norm_len, seal,
};
use crate::field::{
    Elem, Field, FieldBuffer, FieldOps, HasGenerator, HasGeneratorRaw, HasTwoAdicRoot,
    HasTwoAdicRootRaw, RangeError, Validate,
};
use crate::int::Nat;
use zlimb::Uint;
use zlimb::limb::{adc, add_with_carry, cmp_limbs, mac, sub_with_borrow};

/// Odd Mersenne31 prime `2^31 - 1`.
const MERSENNE31_MODULUS: u64 = 0x7FFF_FFFF;

/// Odd Goldilocks prime `2^64 - 2^32 + 1`.
const GOLDILOCKS_MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

/// Goldilocks `2^32 - 1`.
const GOLDILOCKS_EPSILON: u64 = 0xFFFF_FFFF;

/// A nominal odd-prime field parameterized by specification `S` and narrowest
/// storage word `W`.
///
/// Valid widths are `u8`, `u16`, `u32`, `u64`, and `Uint<L>` for `2 <= L <= 16`.
/// For `p = 2`, use [`binary::Gf1`](crate::binary::Gf1).
pub struct Prime<S, W>(PhantomData<fn() -> (S, W)>);

impl<S, W> Clone for Prime<S, W> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, W> Copy for Prime<S, W> {}

impl<S, W> Default for Prime<S, W> {
    #[inline]
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<S, W> PartialEq for Prime<S, W> {
    #[inline]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<S, W> Eq for Prime<S, W> {}

impl<S, W> PartialOrd for Prime<S, W> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<S, W> Ord for Prime<S, W> {
    #[inline]
    fn cmp(&self, _: &Self) -> Ordering {
        Ordering::Equal
    }
}

impl<S, W> Hash for Prime<S, W> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::any::type_name::<Self>().hash(state);
    }
}

impl<S, W> fmt::Debug for Prime<S, W> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(core::any::type_name::<Self>())
    }
}

/// Sealed trait implemented by all degree-one prime fields (`Prime<S, W>` and
/// [`binary::Gf1`](crate::binary::Gf1)).
#[allow(private_bounds)]
pub trait PrimeField: Field<Prime = Self> + Sealed {}

impl<S, W> seal::Sealed for Prime<S, W> {}
impl<S, W> Sealed for Prime<S, W> {}

// ---------------------------------------------------------------------------
// Internal prime-leaf classification & shared single-word helpers (`const fn`)
// ---------------------------------------------------------------------------

#[inline]
#[must_use]
const fn classify_u64(modulus: u64, word_bits: u16) -> PrimePresentationTag {
    if word_bits == 32 && modulus == MERSENNE31_MODULUS {
        PrimePresentationTag::MersenneFold
    } else if word_bits == 64 && modulus == GOLDILOCKS_MODULUS {
        PrimePresentationTag::GoldilocksFold
    } else {
        PrimePresentationTag::Residue
    }
}

#[inline]
#[must_use]
const fn reduce_mersenne31(x: u32) -> u32 {
    const P: u32 = 0x7FFF_FFFF;
    let s = (x & P) + (x >> 31);
    if s >= P { s - P } else { s }
}

#[inline]
#[must_use]
#[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
const fn reduce_wide_goldilocks(x: u128) -> u64 {
    let x_lo = x as u64;
    let x_mid = ((x >> 64) as u64) & GOLDILOCKS_EPSILON;
    let x_hi = (x >> 96) as u64;
    let (s1, underflow) = x_lo.overflowing_sub(x_hi);
    let s1 = if underflow {
        s1.wrapping_add(GOLDILOCKS_MODULUS)
    } else {
        s1
    };
    let t2 = x_mid * GOLDILOCKS_EPSILON;
    let (sum, carry) = s1.overflowing_add(t2);
    if carry || sum >= GOLDILOCKS_MODULUS {
        sum.wrapping_sub(GOLDILOCKS_MODULUS)
    } else {
        sum
    }
}

#[inline]
#[must_use]
const fn add_u64(a: u64, b: u64, p: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    if carry || sum >= p {
        sum.wrapping_sub(p)
    } else {
        sum
    }
}

#[inline]
#[must_use]
const fn sub_u64(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { p - (b - a) }
}

#[inline]
#[must_use]
const fn neg_u64(a: u64, p: u64) -> u64 {
    if a == 0 { 0 } else { p - a }
}

#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
const fn mul_u64(a: u64, b: u64, p: u64, tag: PrimePresentationTag) -> u64 {
    match tag {
        PrimePresentationTag::MersenneFold => {
            let prod = a * b;
            let lo = (prod as u32) & 0x7FFF_FFFF;
            let hi = (prod >> 31) as u32;
            reduce_mersenne31(lo + hi) as u64
        }
        PrimePresentationTag::GoldilocksFold => reduce_wide_goldilocks((a as u128) * (b as u128)),
        PrimePresentationTag::Residue => (((a as u128) * (b as u128)) % (p as u128)) as u64,
    }
}

/// Non-exponentiation binary extended GCD modular inversion for any odd `p` in `3..=u64::MAX`.
///
/// Maps `0` to `0` by library-wide convention.
#[must_use]
const fn inv_u64(a: u64, p: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    let mut u = a;
    let mut v = p;
    let mut x1 = 1u64;
    let mut x2 = 0u64;
    let half_p = (p >> 1) + 1;
    while u != 1 && v != 1 {
        while (u & 1) == 0 {
            u >>= 1;
            x1 = if (x1 & 1) == 0 {
                x1 >> 1
            } else {
                (x1 >> 1) + half_p
            };
        }
        while (v & 1) == 0 {
            v >>= 1;
            x2 = if (x2 & 1) == 0 {
                x2 >> 1
            } else {
                (x2 >> 1) + half_p
            };
        }
        if u >= v {
            u -= v;
            x1 = sub_u64(x1, x2, p);
        } else {
            v -= u;
            x2 = sub_u64(x2, x1, p);
        }
    }
    if u == 1 { x1 } else { x2 }
}

/// Computes `x^exp mod p` for single-word `p`, defining `0^0 == 1`.
#[must_use]
const fn pow_nat_u64(base: u64, exp: &Nat<'_>, p: u64, tag: PrimePresentationTag) -> u64 {
    let bits = exp.bits();
    let mut res = 1u64;
    let mut cur = base;
    let mut i = 0u32;
    while i < bits {
        if exp.bit(i) {
            res = mul_u64(res, cur, p, tag);
        }
        i += 1;
        if i < bits {
            cur = mul_u64(cur, cur, p, tag);
        }
    }
    res
}

#[must_use]
#[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
const fn rem_nat_u64(nat: &Nat<'_>, p: u64) -> u64 {
    let len = nat.limb_len();
    let p_wide = p as u128;
    let mut acc = 0u128;
    let mut i = len;
    while i > 0 {
        i -= 1;
        acc = ((acc << 64) | (nat.limb(i) as u128)) % p_wide;
    }
    acc as u64
}

// ---------------------------------------------------------------------------
// Primitive-width `Prime<S, u8 | u16 | u32 | u64>` implementations
// ---------------------------------------------------------------------------

macro_rules! impl_prim_prime {
    ($w:ty, $bits:literal, $bytes:literal, $min_modulus:expr) => {
        impl<S: PrimeSpec<$w>> PrimeField for Prime<S, $w> {}

        impl<S: PrimeSpec<$w>> Field for Prime<S, $w> {
            type Raw = $w;
            type Int = $w;
            type Prime = Self;

            const NAME: &'static str = S::NAME;
            const CHARACTERISTIC: Nat<'static> = Nat::from_u64(S::MODULUS as u64);
            const DEGREE: u32 = 1;
            const ORDER: Nat<'static> = Nat::from_u64(S::MODULUS as u64);
            const GROUP_ORDER: Self::Int = S::MODULUS - 1;
            const TWO_ADICITY: u32 = S::TWO_ADICITY;
        }

        impl<S: PrimeSpec<$w>> FieldDesc for Prime<S, $w> {
            const DESC: Descriptor = {
                let m = S::MODULUS as u64;
                let tag = classify_u64(m, $bits);
                Descriptor::prime(&[m], $bits, 1, tag)
            };
            const IS_BINARY: bool = false;
            const BUFFER_BYTES_OPT: Option<usize> = Some($bytes);
            const BUFFER_STORAGE_BITS_OPT: Option<u32> = Some($bits);

            #[inline]
            fn decode_elem_bytes(bytes: &[u8]) -> Elem<Self> {
                <Self as FieldBuffer>::decode(bytes)
            }

            #[inline]
            fn encode_elem_bytes(bytes: &mut [u8], elem: Elem<Self>) {
                <Self as FieldBuffer>::encode(bytes, elem);
            }

            #[inline]
            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            fn elem_from_u64_words(words: &[u64]) -> Elem<Self> {
                Elem::<Self>::from_raw((words[0] % (S::MODULUS as u64)) as $w)
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64]) {
                out[0] = elem.to_raw() as u64;
            }
        }

        impl<S: PrimeSpec<$w>> FieldOps for Prime<S, $w> {
            type Storage = $w;

            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            const VALID: () = {
                let p = S::MODULUS as u64;
                assert!(
                    p != 2,
                    "characteristic 2 is not valid for Prime; use binary::Gf1"
                );
                assert!(
                    p >= $min_modulus,
                    "Prime modulus does not match narrowest word width"
                );
                assert!((p & 1) == 1, "Prime modulus must be odd");
                assert!(
                    p.wrapping_mul(S::MONT_N0) == u64::MAX,
                    "Prime MONT_N0 does not match modulus"
                );
                let expected_r = ((1u128 << 64) % (p as u128)) as u64;
                assert!(
                    (S::MONT_R as u64) == expected_r,
                    "Prime MONT_R does not match modulus"
                );
                let expected_r2 = ((expected_r as u128 * expected_r as u128) % (p as u128)) as u64;
                assert!(
                    (S::MONT_R2 as u64) == expected_r2,
                    "Prime MONT_R2 does not match modulus"
                );
                assert!(
                    S::TWO_ADICITY == (p - 1).trailing_zeros(),
                    "Prime TWO_ADICITY does not match trailing_zeros(p - 1)"
                );
                if let Some(g) = S::GENERATOR {
                    let gv = g as u64;
                    assert!(gv != 0 && gv < p, "Prime GENERATOR out of range");
                }
                if let Some(r) = S::TWO_ADIC_ROOT {
                    let rv = r as u64;
                    assert!(
                        S::TWO_ADICITY >= 1,
                        "TWO_ADIC_ROOT requires TWO_ADICITY >= 1"
                    );
                    assert!(rv != 0 && rv < p, "Prime TWO_ADIC_ROOT out of range");
                    if S::TWO_ADICITY == 1 {
                        assert!(
                            rv == p - 1,
                            "TWO_ADIC_ROOT at TWO_ADICITY == 1 must be p - 1"
                        );
                    }
                }
                let gen_arr: [u64; 1] = match S::GENERATOR {
                    Some(g) => [g as u64],
                    None => [0],
                };
                let gen_opt: Option<&[u64]> = if S::GENERATOR.is_some() {
                    Some(&gen_arr)
                } else {
                    None
                };
                let root_arr: [u64; 1] = match S::TWO_ADIC_ROOT {
                    Some(r) => [r as u64],
                    None => [0],
                };
                let root_opt: Option<&[u64]> = if S::TWO_ADIC_ROOT.is_some() {
                    Some(&root_arr)
                } else {
                    None
                };
                let fp = fingerprint_prime(
                    S::NAME.as_bytes(),
                    &[p],
                    $bits,
                    1,
                    classify_u64(p, $bits),
                    S::MONT_N0,
                    &[S::MONT_R as u64],
                    &[S::MONT_R2 as u64],
                    S::TWO_ADICITY,
                    gen_opt,
                    root_opt,
                );
                assert!(
                    fp == S::FINGERPRINT,
                    "Prime specification fingerprint mismatch"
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
            #[allow(clippy::cast_possible_truncation)]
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
                write!(f, "{}({})", S::NAME, storage)
            }

            fn fmt_display_storage(
                storage: &Self::Storage,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                write!(f, "{storage}")
            }

            #[inline]
            fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(left)
                    .add(Elem::<Self>::from_internal(right))
                    .raw
            }

            #[inline]
            fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(left)
                    .sub(Elem::<Self>::from_internal(right))
                    .raw
            }

            #[inline]
            fn neg_storage(value: Self::Storage) -> Self::Storage {
                Elem::<Self>::from_internal(value).neg().raw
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
            #[allow(clippy::cast_lossless)]
            fn to_residue_u64_or_limbs(storage: Self::Storage, out: &mut [u64]) -> Option<usize> {
                if storage == 0 {
                    Some(0)
                } else {
                    out[0] = storage as u64;
                    Some(1)
                }
            }

            #[inline]
            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage {
                rem_nat_u64(value, S::MODULUS as u64) as $w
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
            fn frobenius_storage(storage: Self::Storage, _power: u32) -> Self::Storage {
                storage
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                if storage == 0 {
                    0
                } else {
                    out[0] = storage as u64;
                    1
                }
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
                if storage == 0 {
                    0
                } else {
                    out[0] = storage as u64;
                    1
                }
            }
        }

        impl<S: PrimeSpec<$w>> FieldBuffer for Prime<S, $w>
        where
            Self: crate::field::dispatch::KernelDispatch,
        {
            const BYTES: usize = $bytes;
            const STORAGE_BITS: u32 = $bits;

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

        impl<S: PrimeSpec<$w> + GeneratorSpec<Self>> HasGeneratorRaw for Prime<S, $w> {
            const GENERATOR_ELEM: Elem<Self> = {
                let () = Validate::<Self>::OK;
                assert!(
                    <S as PrimeSpec<$w>>::GENERATOR.is_some(),
                    "HasGenerator requires GENERATOR on PrimeSpec"
                );
                let g = <S as GeneratorSpec<Self>>::GENERATOR;
                assert!(
                    g.raw == <S as PrimeSpec<$w>>::GENERATOR.unwrap(),
                    "GeneratorSpec::GENERATOR must match PrimeSpec::GENERATOR"
                );
                g
            };
        }

        impl<S: PrimeSpec<$w> + GeneratorSpec<Self>> HasGenerator for Prime<S, $w> {}

        impl<S: PrimeSpec<$w> + TwoAdicRootSpec<Self>> HasTwoAdicRootRaw for Prime<S, $w> {
            const TWO_ADIC_ROOT_ELEM: Elem<Self> = {
                let () = Validate::<Self>::OK;
                assert!(
                    <S as PrimeSpec<$w>>::TWO_ADIC_ROOT.is_some(),
                    "HasTwoAdicRoot requires TWO_ADIC_ROOT on PrimeSpec"
                );
                let r = <S as TwoAdicRootSpec<Self>>::TWO_ADIC_ROOT;
                assert!(
                    r.raw == <S as PrimeSpec<$w>>::TWO_ADIC_ROOT.unwrap(),
                    "TwoAdicRootSpec::TWO_ADIC_ROOT must match PrimeSpec::TWO_ADIC_ROOT"
                );
                r
            };
        }

        impl<S: PrimeSpec<$w> + TwoAdicRootSpec<Self>> HasTwoAdicRoot for Prime<S, $w> {}

        impl<S: PrimeSpec<$w>> ElemLiteral for Prime<S, $w> {
            const ZERO_LIT: Elem<Self> = Elem { raw: 0 };
            const ONE_LIT: Elem<Self> = {
                let () = Validate::<Self>::OK;
                Elem { raw: 1 }
            };
            const IS_BINARY_LIT: bool = false;

            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            fn from_signed_limbs(limbs: &[u64], negative: bool) -> Elem<Self> {
                let p = S::MODULUS as u64;
                let nat = Nat::from_limbs(limbs);
                assert!(
                    nat_cmp_limbs(&nat, &[p]) == Ordering::Less,
                    "prime literal out of range 0..p"
                );
                let v = nat.limb(0) as $w;
                let e = Elem::<Self>::from_raw(v);
                if negative { e.neg() } else { e }
            }
        }

        /// Inherent `const fn` surface for [`Elem<Prime<S, $w>>`].
        impl<S: PrimeSpec<$w>> Elem<Prime<S, $w>> {
            /// Canonicalizes a raw lane value into a field element (`raw mod p`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn from_raw(raw: $w) -> Self {
                let () = Validate::<Prime<S, $w>>::OK;
                let tag = classify_u64(S::MODULUS as u64, $bits);
                let reduced = match tag {
                    PrimePresentationTag::MersenneFold => reduce_mersenne31(raw as u32) as u64,
                    PrimePresentationTag::GoldilocksFold | PrimePresentationTag::Residue => {
                        let r = raw as u64;
                        let p = S::MODULUS as u64;
                        if r >= p { r % p } else { r }
                    }
                };
                Self { raw: reduced as $w }
            }

            /// Returns the canonical residue word in `0..p`.
            #[inline]
            #[must_use]
            pub const fn to_raw(self) -> $w {
                self.raw
            }

            /// Returns the prime-subfield residue (always `Some` for prime fields).
            #[inline]
            #[must_use]
            pub const fn to_residue(self) -> Option<$w> {
                Some(self.raw)
            }

            /// Returns the numeric presentation index (`0..p`).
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

            /// Field addition in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn add(self, rhs: Self) -> Self {
                Self {
                    raw: add_u64(self.raw as u64, rhs.raw as u64, S::MODULUS as u64) as $w,
                }
            }

            /// Field subtraction in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn sub(self, rhs: Self) -> Self {
                Self {
                    raw: sub_u64(self.raw as u64, rhs.raw as u64, S::MODULUS as u64) as $w,
                }
            }

            /// Field negation in `const` (`neg(0) == 0`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn neg(self) -> Self {
                Self {
                    raw: neg_u64(self.raw as u64, S::MODULUS as u64) as $w,
                }
            }

            /// Field multiplication in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn mul(self, rhs: Self) -> Self {
                let p = S::MODULUS as u64;
                Self {
                    raw: mul_u64(self.raw as u64, rhs.raw as u64, p, classify_u64(p, $bits)) as $w,
                }
            }

            /// Field squaring in `const`.
            #[inline]
            #[must_use]
            pub const fn square(self) -> Self {
                self.mul(self)
            }

            /// Total multiplicative inverse in `const` via binary extended GCD (`inv(0) == 0`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn inv(self) -> Self {
                Self {
                    raw: inv_u64(self.raw as u64, S::MODULUS as u64) as $w,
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
                let p = S::MODULUS as u64;
                Self {
                    raw: pow_nat_u64(self.raw as u64, &exponent, p, classify_u64(p, $bits)) as $w,
                }
            }

            /// Lifts a prime residue `< p` in `const`.
            ///
            /// # Errors
            /// Returns [`RangeError`] when `value >= p`.
            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn const_from_residue(value: Nat<'_>) -> Result<Self, RangeError> {
                let () = Validate::<Prime<S, $w>>::OK;
                let p = S::MODULUS as u64;
                if matches!(nat_cmp_limbs(&value, &[p]), Ordering::Less) {
                    Ok(Self {
                        raw: value.limb(0) as $w,
                    })
                } else {
                    Err(RangeError)
                }
            }

            /// Decodes a canonical presentation index `< p` in `const`.
            ///
            /// # Errors
            /// Returns [`RangeError`] when `index >= p`.
            #[inline]
            pub const fn const_from_index(index: Nat<'_>) -> Result<Self, RangeError> {
                Self::const_from_residue(index)
            }

            /// Decodes a fixed-width little-endian byte array into a canonical element.
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; $bytes]) -> Self {
                Self::from_raw(<$w>::from_le_bytes(bytes))
            }

            /// Encodes this element as a canonical little-endian byte array.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; $bytes] {
                self.raw.to_le_bytes()
            }
        }
    };
}

impl_prim_prime!(u8, 8, 1, 3);
impl_prim_prime!(u16, 16, 2, 1 << 8);
impl_prim_prime!(u32, 32, 4, 1 << 16);
impl_prim_prime!(u64, 64, 8, 1 << 32);

// ---------------------------------------------------------------------------
// Multi-limb `Prime<S, Uint<L>>` (`2 <= L <= 16`, internal Montgomery form)
// ---------------------------------------------------------------------------

#[inline]
const fn limbs_eq<const L: usize>(a: &[u64; L], b: &[u64; L]) -> bool {
    let mut i = 0;
    while i < L {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
const fn limbs_is_zero<const L: usize>(a: &[u64; L]) -> bool {
    let mut i = 0;
    while i < L {
        if a[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
const fn limbs_is_one<const L: usize>(a: &[u64; L]) -> bool {
    if a[0] != 1 {
        return false;
    }
    let mut i = 1;
    while i < L {
        if a[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
const fn limbs_add<const L: usize>(a: [u64; L], b: [u64; L]) -> ([u64; L], bool) {
    add_with_carry(a, b, false)
}

#[inline]
const fn limbs_sub<const L: usize>(a: [u64; L], b: [u64; L]) -> ([u64; L], bool) {
    sub_with_borrow(a, b, false)
}

/// Modular addition `(a + b) mod p` for canonical `a, b < p`.
#[inline]
const fn add_mod_limbs<const L: usize>(a: [u64; L], b: [u64; L], p: [u64; L]) -> [u64; L] {
    if L == 2 {
        let au = (a[0] as u128) | ((a[1] as u128) << 64);
        let bu = (b[0] as u128) | ((b[1] as u128) << 64);
        let pu = (p[0] as u128) | ((p[1] as u128) << 64);
        let (sum, carry) = au.overflowing_add(bu);
        let res = if carry || sum >= pu {
            sum.wrapping_sub(pu)
        } else {
            sum
        };
        #[allow(clippy::cast_possible_truncation)]
        {
            let mut out = [0u64; L];
            out[0] = res as u64;
            out[1] = (res >> 64) as u64;
            return out;
        }
    }
    let (sum, carry) = limbs_add(a, b);
    if carry || !matches!(cmp_limbs(&sum, &p), Ordering::Less) {
        limbs_sub(sum, p).0
    } else {
        sum
    }
}

/// Modular subtraction `(a - b) mod p` for canonical `a, b < p`.
#[inline]
const fn sub_mod_limbs<const L: usize>(a: [u64; L], b: [u64; L], p: [u64; L]) -> [u64; L] {
    if L == 2 {
        let au = (a[0] as u128) | ((a[1] as u128) << 64);
        let bu = (b[0] as u128) | ((b[1] as u128) << 64);
        let pu = (p[0] as u128) | ((p[1] as u128) << 64);
        let res = if au >= bu { au - bu } else { pu - (bu - au) };
        #[allow(clippy::cast_possible_truncation)]
        {
            let mut out = [0u64; L];
            out[0] = res as u64;
            out[1] = (res >> 64) as u64;
            return out;
        }
    }
    let (diff, borrow) = limbs_sub(a, b);
    if borrow { limbs_add(diff, p).0 } else { diff }
}

/// Modular negation `(-a) mod p` for canonical `a < p`.
#[inline]
const fn neg_mod_limbs<const L: usize>(a: [u64; L], p: [u64; L]) -> [u64; L] {
    if limbs_is_zero(&a) {
        [0u64; L]
    } else {
        limbs_sub(p, a).0
    }
}

/// CIOS Montgomery multiplication `(a * b * R^{-1}) mod p` where `R = 2^(64*L)`.
#[allow(clippy::many_single_char_names)]
const fn mont_mul_limbs<const L: usize>(
    a: [u64; L],
    b: [u64; L],
    p: [u64; L],
    n0: u64,
) -> [u64; L] {
    if L == 2 {
        let mut t0 = 0u64;
        let mut t1 = 0u64;
        let mut t2 = 0u64;

        // Round 0: a[0] * b
        let (lo, c) = mac(t0, a[0], b[0], 0);
        t0 = lo;
        let (lo, c) = mac(t1, a[0], b[1], c);
        t1 = lo;
        let (s2, t3) = adc(t2, c, false);
        t2 = s2;

        let m = t0.wrapping_mul(n0);
        let (_, c) = mac(t0, m, p[0], 0);
        let (lo, c) = mac(t1, m, p[1], c);
        t0 = lo;
        let (s1, c_hi) = adc(t2, c, false);
        t1 = s1;
        t2 = (if t3 { 1 } else { 0 }) + (if c_hi { 1 } else { 0 });

        // Round 1: a[1] * b
        let (lo, c) = mac(t0, a[1], b[0], 0);
        t0 = lo;
        let (lo, c) = mac(t1, a[1], b[1], c);
        t1 = lo;
        let (s2, t3) = adc(t2, c, false);
        t2 = s2;

        let m = t0.wrapping_mul(n0);
        let (_, c) = mac(t0, m, p[0], 0);
        let (lo, c) = mac(t1, m, p[1], c);
        t0 = lo;
        let (s1, c_hi) = adc(t2, c, false);
        t1 = s1;
        t2 = (if t3 { 1 } else { 0 }) + (if c_hi { 1 } else { 0 });

        let mut out = [0u64; L];
        out[0] = t0;
        out[1] = t1;
        if t2 != 0 || !matches!(cmp_limbs(&out, &p), Ordering::Less) {
            return limbs_sub(out, p).0;
        }
        return out;
    }

    let mut t = [0u64; L];
    let mut t_top = 0u64;
    let mut i = 0;
    while i < L {
        let ai = a[i];
        let mut c = 0u64;
        let mut j = 0;
        while j < L {
            let (lo, hi) = mac(t[j], ai, b[j], c);
            t[j] = lo;
            c = hi;
            j += 1;
        }
        let (s_top, s_hi) = adc(t_top, c, false);
        t_top = s_top;

        let m = t[0].wrapping_mul(n0);
        let (_, mut c2) = mac(t[0], m, p[0], 0);
        let mut k = 1;
        while k < L {
            let (lo, hi) = mac(t[k], m, p[k], c2);
            t[k - 1] = lo;
            c2 = hi;
            k += 1;
        }
        let (last_lo, c_last) = adc(t_top, c2, false);
        t[L - 1] = last_lo;
        t_top = (if s_hi { 1 } else { 0 }) + (if c_last { 1 } else { 0 });
        i += 1;
    }
    if t_top != 0 || !matches!(cmp_limbs(&t, &p), Ordering::Less) {
        limbs_sub(t, p).0
    } else {
        t
    }
}

/// Montgomery reduction `(a * R^{-1}) mod p` for canonical `a < p`.
#[allow(clippy::many_single_char_names)]
const fn mont_reduce_limbs<const L: usize>(mut t: [u64; L], p: [u64; L], n0: u64) -> [u64; L] {
    let mut i = 0;
    while i < L {
        let m = t[0].wrapping_mul(n0);
        let (_, mut c) = mac(t[0], m, p[0], 0);
        let mut j = 1;
        while j < L {
            let (lo, hi) = mac(t[j], m, p[j], c);
            t[j - 1] = lo;
            c = hi;
            j += 1;
        }
        t[L - 1] = c;
        i += 1;
    }
    if matches!(cmp_limbs(&t, &p), Ordering::Less) {
        t
    } else {
        limbs_sub(t, p).0
    }
}

/// Computes `2^(64 * L) mod p` via `64 * L` doublings mod `p` (zero division).
const fn compute_mont_r_limbs<const L: usize>(p: [u64; L]) -> [u64; L] {
    let mut acc = [0u64; L];
    acc[0] = 1;
    let total_bits = L * 64;
    let mut step = 0;
    while step < total_bits {
        acc = add_mod_limbs(acc, acc, p);
        step += 1;
    }
    acc
}

/// Halves `elem` modulo odd `p` by `shift_bits` (`1 <= shift_bits <= 64`) in place.
///
/// Requires `elem < p`. Uses `n0 = -p^{-1} mod 2^64` with zero overflow and no
/// final subtraction.
#[inline]
const fn mont_div_pow2<const L: usize>(
    elem: &mut [u64; L],
    p: &[u64; L],
    n0: u64,
    shift_bits: u32,
) {
    let mask = if shift_bits == 64 {
        u64::MAX
    } else {
        (1u64 << shift_bits) - 1
    };
    let factor = elem[0].wrapping_mul(n0) & mask;
    if factor == 0 {
        if shift_bits == 64 {
            let mut idx = 0;
            while idx + 1 < L {
                elem[idx] = elem[idx + 1];
                idx += 1;
            }
            elem[L - 1] = 0;
        } else {
            let inv = 64 - shift_bits;
            let mut idx = 0;
            while idx + 1 < L {
                elem[idx] = (elem[idx] >> shift_bits) | (elem[idx + 1] << inv);
                idx += 1;
            }
            elem[L - 1] >>= shift_bits;
        }
        return;
    }
    let (mut lo, mut carry) = mac(elem[0], factor, p[0], 0);
    if shift_bits == 64 {
        let mut idx = 1;
        while idx < L {
            let (sum_lo, sum_hi) = mac(elem[idx], factor, p[idx], carry);
            elem[idx - 1] = sum_lo;
            carry = sum_hi;
            idx += 1;
        }
        elem[L - 1] = carry;
    } else {
        let inv = 64 - shift_bits;
        let mut idx = 1;
        while idx < L {
            let (sum_lo, sum_hi) = mac(elem[idx], factor, p[idx], carry);
            elem[idx - 1] = (lo >> shift_bits) | (sum_lo << inv);
            lo = sum_lo;
            carry = sum_hi;
            idx += 1;
        }
        elem[L - 1] = (lo >> shift_bits) | (carry << inv);
    }
}

#[inline]
const fn trailing_zeros_limbs<const L: usize>(a: &[u64; L]) -> u32 {
    let mut i = 0;
    while i < L {
        if a[i] != 0 {
            #[allow(clippy::cast_possible_truncation)]
            return (i as u32) * 64 + a[i].trailing_zeros();
        }
        i += 1;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        (L as u32) * 64
    }
}

#[inline]
const fn shr_limbs_assign<const L: usize>(a: &mut [u64; L], shift_bits: u32) {
    if shift_bits == 64 {
        let mut i = 0;
        while i + 1 < L {
            a[i] = a[i + 1];
            i += 1;
        }
        a[L - 1] = 0;
    } else {
        let inv = 64 - shift_bits;
        let mut i = 0;
        while i + 1 < L {
            a[i] = (a[i] >> shift_bits) | (a[i + 1] << inv);
            i += 1;
        }
        a[L - 1] >>= shift_bits;
    }
}

/// Non-exponentiation Montgomery modular inverse `a^{-1} * R mod p` directly
/// from `a_mont = a * R mod p`, mapping `0` to `0`.
const fn mont_inv_limbs<const L: usize>(
    a_mont: [u64; L],
    p: [u64; L],
    n0: u64,
    r2: [u64; L],
) -> [u64; L] {
    if limbs_is_zero(&a_mont) {
        return [0u64; L];
    }
    let mut lhs = a_mont;
    let mut rhs = p;
    let mut coeff1 = r2;
    let mut coeff2 = [0u64; L];

    loop {
        loop {
            let tz = trailing_zeros_limbs(&lhs);
            if tz == 0 {
                break;
            }
            let step = if tz > 64 { 64 } else { tz };
            shr_limbs_assign(&mut lhs, step);
            mont_div_pow2(&mut coeff1, &p, n0, step);
        }
        loop {
            let tz = trailing_zeros_limbs(&rhs);
            if tz == 0 {
                break;
            }
            let step = if tz > 64 { 64 } else { tz };
            shr_limbs_assign(&mut rhs, step);
            mont_div_pow2(&mut coeff2, &p, n0, step);
        }
        if limbs_is_one(&lhs) {
            return coeff1;
        }
        if limbs_is_one(&rhs) {
            return coeff2;
        }
        match cmp_limbs(&lhs, &rhs) {
            Ordering::Equal => return [0u64; L],
            Ordering::Greater => {
                lhs = limbs_sub(lhs, rhs).0;
                coeff1 = sub_mod_limbs(coeff1, coeff2, p);
            }
            Ordering::Less => {
                rhs = limbs_sub(rhs, lhs).0;
                coeff2 = sub_mod_limbs(coeff2, coeff1, p);
            }
        }
    }
}

/// Computes `base_mont^exp mod p` in Montgomery form (`0^0 == R mod p`).
const fn mont_pow_nat_limbs<const L: usize>(
    base_mont: [u64; L],
    exp: &Nat<'_>,
    p: [u64; L],
    n0: u64,
    r_mont: [u64; L],
) -> [u64; L] {
    let bits = exp.bits();
    let mut res = r_mont;
    let mut cur = base_mont;
    let mut i = 0u32;
    while i < bits {
        if exp.bit(i) {
            res = mont_mul_limbs(res, cur, p, n0);
        }
        i += 1;
        if i < bits {
            cur = mont_mul_limbs(cur, cur, p, n0);
        }
    }
    res
}

struct WidePrimeConst<S, const L: usize>(PhantomData<fn() -> S>);

impl<S: PrimeSpec<Uint<L>>, const L: usize> WidePrimeConst<S, L> {
    const CHAR_LIMBS: [u64; L] = S::MODULUS.to_limbs();
}

impl<S: PrimeSpec<Uint<L>>, const L: usize> PrimeField for Prime<S, Uint<L>> {}

impl<S: PrimeSpec<Uint<L>>, const L: usize> Field for Prime<S, Uint<L>> {
    type Raw = Uint<L>;
    type Int = Uint<L>;
    type Prime = Self;

    const NAME: &'static str = S::NAME;
    const CHARACTERISTIC: Nat<'static> = Nat::from_limbs(&WidePrimeConst::<S, L>::CHAR_LIMBS);
    const DEGREE: u32 = 1;
    const ORDER: Nat<'static> = Nat::from_limbs(&WidePrimeConst::<S, L>::CHAR_LIMBS);
    const GROUP_ORDER: Self::Int = {
        let () = <Self as FieldOps>::VALID;
        let mut limbs = S::MODULUS.to_limbs();
        limbs[0] -= 1; // modulus is odd and >= 3, so no borrow from limb 1
        Uint::from_limbs(limbs)
    };
    const TWO_ADICITY: u32 = S::TWO_ADICITY;
}

impl<S: PrimeSpec<Uint<L>>, const L: usize> FieldDesc for Prime<S, Uint<L>> {
    #[allow(clippy::cast_possible_truncation)]
    const DESC: Descriptor = Descriptor::prime(
        &WidePrimeConst::<S, L>::CHAR_LIMBS,
        (L * 64) as u16,
        L as u8,
        PrimePresentationTag::Residue,
    );
    const IS_BINARY: bool = false;
    const BUFFER_BYTES_OPT: Option<usize> = Some(L * 8);
    #[allow(clippy::cast_possible_truncation)]
    const BUFFER_STORAGE_BITS_OPT: Option<u32> = Some((L as u32) * 64);

    #[inline]
    fn decode_elem_bytes(bytes: &[u8]) -> Elem<Self> {
        <Self as FieldBuffer>::decode(bytes)
    }

    #[inline]
    fn encode_elem_bytes(bytes: &mut [u8], elem: Elem<Self>) {
        <Self as FieldBuffer>::encode(bytes, elem);
    }

    fn elem_from_u64_words(words: &[u64]) -> Elem<Self> {
        let mut arr = [0u64; L];
        arr.copy_from_slice(&words[..L]);
        Elem::<Self>::from_raw(Uint::from_limbs(arr))
    }

    fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64]) {
        let limbs = elem.to_raw().to_limbs();
        out[..L].copy_from_slice(&limbs);
    }
}

impl<S: PrimeSpec<Uint<L>>, const L: usize> FieldOps for Prime<S, Uint<L>> {
    type Storage = Uint<L>;

    #[allow(clippy::cast_possible_truncation)]
    const VALID: () = {
        assert!(
            L >= 2 && L <= MAX_PRIME_LIMBS,
            "Uint<L> prime limb count must be in 2..=16"
        );
        let _ = Uint::<L>::LIMBS;
        let m = S::MODULUS.to_limbs();
        assert!((m[0] & 1) == 1, "Prime modulus must be odd");
        assert!(
            m[L - 1] != 0,
            "Prime modulus must use the narrowest Uint<L> width"
        );
        assert!(
            m[0].wrapping_mul(S::MONT_N0) == u64::MAX,
            "Prime MONT_N0 does not match modulus"
        );
        let mont_r = S::MONT_R.to_limbs();
        assert!(
            matches!(cmp_limbs(&mont_r, &m), Ordering::Less),
            "Prime MONT_R >= modulus"
        );
        let expected_r = compute_mont_r_limbs(m);
        assert!(
            limbs_eq(&mont_r, &expected_r),
            "Prime MONT_R does not match 2^(64*L) mod p"
        );
        let mont_r2 = S::MONT_R2.to_limbs();
        assert!(
            matches!(cmp_limbs(&mont_r2, &m), Ordering::Less),
            "Prime MONT_R2 >= modulus"
        );
        let mut one = [0u64; L];
        one[0] = 1;
        let check_r = mont_mul_limbs(one, mont_r2, m, S::MONT_N0);
        assert!(
            limbs_eq(&check_r, &mont_r),
            "Prime MONT_R2 does not match R^2 mod p"
        );
        let mut p_minus_1 = m;
        p_minus_1[0] -= 1;
        assert!(
            S::TWO_ADICITY == limb_trailing_zeros(&p_minus_1),
            "Prime TWO_ADICITY does not match trailing_zeros(p - 1)"
        );
        if let Some(g) = S::GENERATOR {
            let gl = g.to_limbs();
            assert!(!limbs_is_zero(&gl), "Prime GENERATOR cannot be zero");
            assert!(
                matches!(cmp_limbs(&gl, &m), Ordering::Less),
                "Prime GENERATOR >= modulus"
            );
        }
        if let Some(r) = S::TWO_ADIC_ROOT {
            let rl = r.to_limbs();
            assert!(
                S::TWO_ADICITY >= 1,
                "TWO_ADIC_ROOT requires TWO_ADICITY >= 1"
            );
            assert!(!limbs_is_zero(&rl), "Prime TWO_ADIC_ROOT cannot be zero");
            assert!(
                matches!(cmp_limbs(&rl, &m), Ordering::Less),
                "Prime TWO_ADIC_ROOT >= modulus"
            );
            if S::TWO_ADICITY == 1 {
                assert!(
                    limbs_eq(&rl, &p_minus_1),
                    "TWO_ADIC_ROOT at TWO_ADICITY == 1 must be p - 1"
                );
            }
        }
        let gen_opt: Option<&[u64]> = match &S::GENERATOR {
            Some(g) => Some(g.as_limbs()),
            None => None,
        };
        let root_opt: Option<&[u64]> = match &S::TWO_ADIC_ROOT {
            Some(r) => Some(r.as_limbs()),
            None => None,
        };
        let fp = fingerprint_prime(
            S::NAME.as_bytes(),
            &m,
            (L * 64) as u16,
            L as u8,
            PrimePresentationTag::Residue,
            S::MONT_N0,
            &mont_r,
            &mont_r2,
            S::TWO_ADICITY,
            gen_opt,
            root_opt,
        );
        assert!(
            fp == S::FINGERPRINT,
            "Prime specification fingerprint mismatch"
        );
    };

    const ZERO_STORAGE: Self::Storage = {
        let () = Self::VALID;
        Uint::ZERO
    };

    const ONE_STORAGE: Self::Storage = {
        let () = Self::VALID;
        S::MONT_R
    };

    #[inline]
    fn from_raw_storage(raw: <Self as Field>::Raw) -> Self::Storage {
        Elem::<Self>::from_raw(raw).raw
    }

    #[inline]
    fn to_raw_storage(storage: Self::Storage) -> <Self as Field>::Raw {
        Elem::<Self>::from_internal(storage).to_raw()
    }

    #[inline]
    fn eq_storage(left: &Self::Storage, right: &Self::Storage) -> bool {
        left == right
    }

    #[inline]
    fn cmp_storage(left: &Self::Storage, right: &Self::Storage) -> Ordering {
        if left == right {
            Ordering::Equal
        } else {
            Self::to_raw_storage(*left).cmp(&Self::to_raw_storage(*right))
        }
    }

    #[inline]
    fn hash_storage<H: Hasher>(storage: &Self::Storage, state: &mut H) {
        Self::to_raw_storage(*storage).hash(state);
    }

    fn fmt_debug_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}({})", S::NAME, Self::to_raw_storage(*storage))
    }

    fn fmt_display_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&Self::to_raw_storage(*storage), f)
    }

    #[inline]
    fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        Elem::<Self>::from_internal(left)
            .add(Elem::<Self>::from_internal(right))
            .raw
    }

    #[inline]
    fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        Elem::<Self>::from_internal(left)
            .sub(Elem::<Self>::from_internal(right))
            .raw
    }

    #[inline]
    fn neg_storage(value: Self::Storage) -> Self::Storage {
        Elem::<Self>::from_internal(value).neg().raw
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
        let canon = Self::to_raw_storage(storage).to_limbs();
        let len = norm_len(&canon);
        out[..len].copy_from_slice(&canon[..len]);
        Some(len)
    }

    #[inline]
    fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage {
        // Reduce `value` in `L`-limb chunks from most significant down using `R = 2^(64*L)`:
        // each chunk multiplies accumulator by `R` (via `mont_mul(acc, R^2)`) plus `to_mont(chunk mod p)`.
        let len = value.limb_len();
        if len <= L {
            let mut chunk = [0u64; L];
            let mut i = 0;
            while i < len {
                chunk[i] = value.limb(i);
                i += 1;
            }
            return Elem::<Self>::from_raw(Uint::from_limbs(chunk)).raw;
        }
        let m = S::MODULUS.to_limbs();
        let r2 = S::MONT_R2.to_limbs();
        let num_chunks = len.div_ceil(L);
        let mut acc = [0u64; L];
        let mut c = num_chunks;
        while c > 0 {
            c -= 1;
            let mut chunk = [0u64; L];
            let base = c * L;
            let mut j = 0;
            while j < L {
                chunk[j] = value.limb(base + j);
                j += 1;
            }
            let chunk_mont = Elem::<Self>::from_raw(Uint::from_limbs(chunk))
                .raw
                .to_limbs();
            let shifted = mont_mul_limbs(acc, r2, m, S::MONT_N0);
            acc = add_mod_limbs(shifted, chunk_mont, m);
        }
        Uint::from_limbs(acc)
    }

    #[inline]
    fn from_index_nat(index: &Nat<'_>) -> Result<Self::Storage, RangeError> {
        Elem::<Self>::const_from_index(*index).map(|e| e.raw)
    }

    #[inline]
    fn to_index_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        let canon = Self::to_raw_storage(storage).to_limbs();
        let len = norm_len(&canon);
        out[..len].copy_from_slice(&canon[..len]);
        len
    }

    #[inline]
    fn frobenius_storage(storage: Self::Storage, _power: u32) -> Self::Storage {
        storage
    }

    #[inline]
    fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        let canon = Self::to_raw_storage(storage).to_limbs();
        let len = norm_len(&canon);
        out[..len].copy_from_slice(&canon[..len]);
        len
    }

    #[inline]
    fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        let canon = Self::to_raw_storage(storage).to_limbs();
        let len = norm_len(&canon);
        out[..len].copy_from_slice(&canon[..len]);
        len
    }
}

impl<S: PrimeSpec<Uint<L>>, const L: usize> FieldBuffer for Prime<S, Uint<L>>
where
    Self: crate::field::dispatch::KernelDispatch,
{
    const BYTES: usize = L * 8;
    #[allow(clippy::cast_possible_truncation)]
    const STORAGE_BITS: u32 = (L as u32) * 64;

    #[inline]
    fn decode(bytes: &[u8]) -> Elem<Self> {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            Self::BYTES,
            "FieldBuffer::decode: expected {} bytes for {}, got {}",
            Self::BYTES,
            S::NAME,
            bytes.len()
        );
        let mut limbs = [0u64; L];
        for (slot, chunk) in limbs.iter_mut().zip(bytes.chunks_exact(8)) {
            *slot = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        Elem::<Self>::from_raw(Uint::from_limbs(limbs))
    }

    #[inline]
    fn encode(bytes: &mut [u8], value: Elem<Self>) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            Self::BYTES,
            "FieldBuffer::encode: expected {} bytes for {}, got {}",
            Self::BYTES,
            S::NAME,
            bytes.len()
        );
        value.to_raw().to_le_bytes_into(bytes);
    }
}

impl<S: PrimeSpec<Uint<L>> + GeneratorSpec<Self>, const L: usize> HasGeneratorRaw
    for Prime<S, Uint<L>>
{
    const GENERATOR_ELEM: Elem<Self> = {
        let () = Validate::<Self>::OK;
        assert!(
            <S as PrimeSpec<Uint<L>>>::GENERATOR.is_some(),
            "HasGenerator requires GENERATOR on PrimeSpec"
        );
        let g = <S as GeneratorSpec<Self>>::GENERATOR;
        assert!(
            limbs_eq(
                &g.to_raw().to_limbs(),
                &<S as PrimeSpec<Uint<L>>>::GENERATOR.unwrap().to_limbs()
            ),
            "GeneratorSpec::GENERATOR must match PrimeSpec::GENERATOR"
        );
        g
    };
}

impl<S: PrimeSpec<Uint<L>> + GeneratorSpec<Self>, const L: usize> HasGenerator
    for Prime<S, Uint<L>>
{
}

impl<S: PrimeSpec<Uint<L>> + TwoAdicRootSpec<Self>, const L: usize> HasTwoAdicRootRaw
    for Prime<S, Uint<L>>
{
    const TWO_ADIC_ROOT_ELEM: Elem<Self> = {
        let () = Validate::<Self>::OK;
        assert!(
            <S as PrimeSpec<Uint<L>>>::TWO_ADIC_ROOT.is_some(),
            "HasTwoAdicRoot requires TWO_ADIC_ROOT on PrimeSpec"
        );
        let r = <S as TwoAdicRootSpec<Self>>::TWO_ADIC_ROOT;
        assert!(
            limbs_eq(
                &r.to_raw().to_limbs(),
                &<S as PrimeSpec<Uint<L>>>::TWO_ADIC_ROOT.unwrap().to_limbs()
            ),
            "TwoAdicRootSpec::TWO_ADIC_ROOT must match PrimeSpec::TWO_ADIC_ROOT"
        );
        r
    };
}

impl<S: PrimeSpec<Uint<L>> + TwoAdicRootSpec<Self>, const L: usize> HasTwoAdicRoot
    for Prime<S, Uint<L>>
{
}

impl<S: PrimeSpec<Uint<L>>, const L: usize> ElemLiteral for Prime<S, Uint<L>> {
    const ZERO_LIT: Elem<Self> = Elem { raw: Uint::ZERO };
    const ONE_LIT: Elem<Self> = {
        let () = Validate::<Self>::OK;
        Elem { raw: S::MONT_R }
    };
    const IS_BINARY_LIT: bool = false;

    fn from_signed_limbs(limbs: &[u64], negative: bool) -> Elem<Self> {
        let nat = Nat::from_limbs(limbs);
        assert!(
            nat_cmp_limbs(&nat, &WidePrimeConst::<S, L>::CHAR_LIMBS) == Ordering::Less,
            "prime literal out of range 0..p"
        );
        let mut buf = [0u64; L];
        nat.to_le_limbs_into(&mut buf);
        let e = Elem::<Self>::from_raw(Uint::from_limbs(buf));
        if negative { e.neg() } else { e }
    }
}

/// Inherent `const fn` surface for [`Elem<Prime<S, Uint<L>>>`].
impl<S: PrimeSpec<Uint<L>>, const L: usize> Elem<Prime<S, Uint<L>>> {
    /// Canonicalizes a raw `Uint<L>` residue into internal Montgomery storage (`raw mod p`).
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: Uint<L>) -> Self {
        let () = Validate::<Prime<S, Uint<L>>>::OK;
        let canon = match cmp_limbs(raw.as_limbs(), S::MODULUS.as_limbs()) {
            Ordering::Less => raw.to_limbs(),
            _ => match raw.checked_rem(S::MODULUS) {
                Some(r) => r.to_limbs(),
                None => [0u64; L],
            },
        };
        let mont = mont_mul_limbs(
            canon,
            S::MONT_R2.to_limbs(),
            S::MODULUS.to_limbs(),
            S::MONT_N0,
        );
        Self {
            raw: Uint::from_limbs(mont),
        }
    }

    /// Converts internal Montgomery storage back to canonical `Uint<L>` in `0..p`.
    #[inline]
    #[must_use]
    pub const fn to_raw(self) -> Uint<L> {
        let canon = mont_reduce_limbs(self.raw.to_limbs(), S::MODULUS.to_limbs(), S::MONT_N0);
        Uint::from_limbs(canon)
    }

    /// Returns the prime-subfield canonical residue (always `Some` for prime fields).
    #[inline]
    #[must_use]
    pub const fn to_residue(self) -> Option<Uint<L>> {
        Some(self.to_raw())
    }

    /// Returns the numeric presentation index (`0..p`).
    #[inline]
    #[must_use]
    pub const fn to_index(self) -> Uint<L> {
        self.to_raw()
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
        self.raw.is_zero()
    }

    /// Returns `true` iff `self == ONE`.
    #[inline]
    #[must_use]
    pub const fn is_one(self) -> bool {
        self.raw.eq_const(S::MONT_R)
    }

    /// Field addition in `const`.
    #[inline]
    #[must_use]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            raw: Uint::from_limbs(add_mod_limbs(
                self.raw.to_limbs(),
                rhs.raw.to_limbs(),
                S::MODULUS.to_limbs(),
            )),
        }
    }

    /// Field subtraction in `const`.
    #[inline]
    #[must_use]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            raw: Uint::from_limbs(sub_mod_limbs(
                self.raw.to_limbs(),
                rhs.raw.to_limbs(),
                S::MODULUS.to_limbs(),
            )),
        }
    }

    /// Field negation in `const` (`neg(0) == 0`).
    #[inline]
    #[must_use]
    pub const fn neg(self) -> Self {
        Self {
            raw: Uint::from_limbs(neg_mod_limbs(self.raw.to_limbs(), S::MODULUS.to_limbs())),
        }
    }

    /// Field multiplication in `const`.
    #[inline]
    #[must_use]
    pub const fn mul(self, rhs: Self) -> Self {
        Self {
            raw: Uint::from_limbs(mont_mul_limbs(
                self.raw.to_limbs(),
                rhs.raw.to_limbs(),
                S::MODULUS.to_limbs(),
                S::MONT_N0,
            )),
        }
    }

    /// Field squaring in `const`.
    #[inline]
    #[must_use]
    pub const fn square(self) -> Self {
        self.mul(self)
    }

    /// Total multiplicative inverse in `const` via binary extended GCD (`inv(0) == 0`).
    #[inline]
    #[must_use]
    pub const fn inv(self) -> Self {
        Self {
            raw: Uint::from_limbs(mont_inv_limbs(
                self.raw.to_limbs(),
                S::MODULUS.to_limbs(),
                S::MONT_N0,
                S::MONT_R2.to_limbs(),
            )),
        }
    }

    /// Total field division in `const` (`x / 0 == 0`).
    #[inline]
    #[must_use]
    pub const fn div(self, rhs: Self) -> Self {
        if rhs.raw.is_zero() {
            Self { raw: Uint::ZERO }
        } else {
            self.mul(rhs.inv())
        }
    }

    /// Exponentiation in `const` (`0^0 == 1`).
    #[inline]
    #[must_use]
    pub const fn const_pow(self, exponent: Nat<'_>) -> Self {
        Self {
            raw: Uint::from_limbs(mont_pow_nat_limbs(
                self.raw.to_limbs(),
                &exponent,
                S::MODULUS.to_limbs(),
                S::MONT_N0,
                S::MONT_R.to_limbs(),
            )),
        }
    }

    /// Lifts a prime residue `< p` in `const`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `value >= p`.
    #[inline]
    pub const fn const_from_residue(value: Nat<'_>) -> Result<Self, RangeError> {
        let () = Validate::<Prime<S, Uint<L>>>::OK;
        if !matches!(nat_cmp_limbs(&value, S::MODULUS.as_limbs()), Ordering::Less) {
            return Err(RangeError);
        }
        let mut buf = [0u64; L];
        let mut i = 0;
        let len = value.limb_len();
        while i < len {
            buf[i] = value.limb(i);
            i += 1;
        }
        Ok(Self {
            raw: Uint::from_limbs(mont_mul_limbs(
                buf,
                S::MONT_R2.to_limbs(),
                S::MODULUS.to_limbs(),
                S::MONT_N0,
            )),
        })
    }

    /// Decodes a canonical presentation index `< p` in `const`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `index >= p`.
    #[inline]
    pub const fn const_from_index(index: Nat<'_>) -> Result<Self, RangeError> {
        Self::const_from_residue(index)
    }
}

#[cfg(test)]
mod tests {
    use core::fmt::Write as _;
    use core::hint::black_box;

    use super::*;
    use crate::field::{FieldBuffer, FieldElem};
    use crate::prime::{Goldilocks, Mersenne31};

    crate::field! {
        P8 = prime(11, generator = 2);
        P16 = prime(257, generator = 3);
        P128 = prime(
            0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FF61,
            probable_prime = true,
        );
        P255 = prime(
            0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFED,
            probable_prime = true,
        );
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
        let mut h1 = SimpleHasher(5);
        let mut h2 = SimpleHasher(5);
        a.hash(&mut h1);
        b.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());
        let mut dbg = StackBuf::new();
        write!(dbg, "{a:?}").unwrap();
        assert_ne!(dbg.as_str(), "");
    }

    fn neg_inv_u64(p0: u64) -> u64 {
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
        }
        inv.wrapping_neg()
    }

    #[test]
    fn single_word_prime_const_helpers() {
        assert_eq!(
            classify_u64(black_box(MERSENNE31_MODULUS), black_box(32)),
            PrimePresentationTag::MersenneFold
        );
        assert_eq!(
            classify_u64(black_box(GOLDILOCKS_MODULUS), black_box(64)),
            PrimePresentationTag::GoldilocksFold
        );
        assert_eq!(
            classify_u64(black_box(257), black_box(16)),
            PrimePresentationTag::Residue
        );
        assert_eq!(reduce_mersenne31(black_box(0x7FFF_FFFF)), 0);
        assert_eq!(reduce_mersenne31(black_box(0xFFFF_FFFF)), 1);
        assert_eq!(reduce_wide_goldilocks(black_box(0)), 0);
        assert_eq!(
            reduce_wide_goldilocks(black_box(u128::MAX)),
            u64::try_from(u128::MAX % u128::from(GOLDILOCKS_MODULUS)).unwrap()
        );
        assert_eq!(
            reduce_wide_goldilocks(black_box((1u128 << 96) + 1)),
            u64::try_from(((1u128 << 96) + 1) % u128::from(GOLDILOCKS_MODULUS)).unwrap()
        );
        assert_eq!(
            reduce_wide_goldilocks(black_box(u128::from(GOLDILOCKS_MODULUS))),
            0
        );
        assert_eq!(add_u64(black_box(9), black_box(5), 11), 3);
        assert_eq!(sub_u64(black_box(3), black_box(9), 11), 5);
        assert_eq!(neg_u64(black_box(0), 11), 0);
        assert_eq!(neg_u64(black_box(4), 11), 7);
        assert_eq!(inv_u64(black_box(0), 11), 0);
        assert_eq!(
            mul_u64(
                black_box(4),
                black_box(inv_u64(black_box(4), 11)),
                11,
                PrimePresentationTag::Residue
            ),
            1
        );
        assert_eq!(
            pow_nat_u64(
                black_box(0),
                black_box(&Nat::from_u64(0)),
                11,
                PrimePresentationTag::Residue
            ),
            1
        );
        assert_eq!(
            rem_nat_u64(black_box(&Nat::from_limbs(&[1, 1])), 11),
            u64::try_from(((1u128 << 64) + 1) % 11).unwrap()
        );
    }

    #[test]
    fn multi_limb_prime_const_helpers() {
        let p2: [u64; 2] = [0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF];
        let n0_2 = neg_inv_u64(p2[0]);
        let r_2 = compute_mont_r_limbs(black_box(p2));
        assert!(limbs_eq(black_box(&r_2), black_box(&[159, 0])));
        assert!(!limbs_eq(black_box(&r_2), black_box(&[160, 0])));
        assert!(limbs_is_zero(black_box(&[0u64; 2])));
        assert!(!limbs_is_zero(black_box(&r_2)));
        assert!(limbs_is_one(black_box(&[1u64, 0])));
        assert!(!limbs_is_one(black_box(&[2u64, 0])));
        assert!(!limbs_is_one(black_box(&[1u64, 1])));

        assert_eq!(trailing_zeros_limbs(black_box(&[0u64, 0])), 128);
        assert_eq!(trailing_zeros_limbs(black_box(&[0u64, 8])), 67);
        assert_eq!(trailing_zeros_limbs(black_box(&[4u64, 8])), 2);

        let mut s2 = [8u64, 16];
        shr_limbs_assign(black_box(&mut s2), black_box(3));
        assert_eq!(s2, [1, 2]);
        shr_limbs_assign(black_box(&mut s2), black_box(64));
        assert_eq!(s2, [2, 0]);

        let mut d2_zero_a = [0u64, 8];
        mont_div_pow2(black_box(&mut d2_zero_a), &p2, n0_2, black_box(3));
        assert_eq!(d2_zero_a, [0, 1]);
        let mut d2_zero_b = [0u64, 7];
        mont_div_pow2(black_box(&mut d2_zero_b), &p2, n0_2, black_box(64));
        assert_eq!(d2_zero_b, [7, 0]);
        let mut d2_nz_a = [3u64, 5];
        mont_div_pow2(black_box(&mut d2_nz_a), &p2, n0_2, black_box(3));
        assert_ne!(d2_nz_a, [0, 0]);
        let mut d2_nz_b = [3u64, 5];
        mont_div_pow2(black_box(&mut d2_nz_b), &p2, n0_2, black_box(64));
        assert_ne!(d2_nz_b, [0, 0]);

        assert_eq!(mont_reduce_limbs(black_box(p2), p2, n0_2), [0, 0]);
        assert_eq!(mont_reduce_limbs(black_box(r_2), p2, n0_2), [1, 0]);

        let p4: [u64; 4] = [
            0xFFFF_FFFF_FFFF_FFED,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        let n0_4 = neg_inv_u64(p4[0]);
        let r_4 = compute_mont_r_limbs(black_box(p4));
        assert_eq!(r_4, [38, 0, 0, 0]);
        assert!(!limbs_is_one(black_box(&[1u64, 0, 1, 0])));
        assert_eq!(trailing_zeros_limbs(black_box(&[0u64; 4])), 256);

        let mut sq_r4 = r_4;
        for _ in 0..256 {
            sq_r4 = add_mod_limbs(sq_r4, sq_r4, p4);
        }
        let a4 = add_mod_limbs(black_box(p4), black_box([5, 0, 0, 0]), p4);
        assert_eq!(a4, [5, 0, 0, 0]);
        let s4 = sub_mod_limbs(black_box([3, 0, 0, 0]), black_box([5, 0, 0, 0]), p4);
        assert_eq!(add_mod_limbs(s4, [5, 0, 0, 0], p4), [3, 0, 0, 0]);
        assert_eq!(neg_mod_limbs(black_box([0u64; 4]), p4), [0u64; 4]);
        let prod4 = mont_mul_limbs(
            black_box([p4[0] - 1, p4[1], p4[2], p4[3]]),
            black_box([p4[0] - 1, p4[1], p4[2], p4[3]]),
            p4,
            n0_4,
        );
        assert_ne!(prod4, [0u64; 4]);
        let a4_mont = mont_mul_limbs(black_box([7, 11, 13, 17]), black_box(sq_r4), p4, n0_4);
        let inv4 = mont_inv_limbs(black_box(a4_mont), p4, n0_4, sq_r4);
        let one4 = mont_mul_limbs(a4_mont, inv4, p4, n0_4);
        assert!(limbs_eq(&one4, &r_4));
        assert_eq!(
            mont_inv_limbs(black_box([0u64; 4]), p4, n0_4, sq_r4),
            [0u64; 4]
        );
        assert_eq!(mont_reduce_limbs(black_box(p4), p4, n0_4), [0u64; 4]);
    }

    #[test]
    fn prim_prime_markers_literals_and_const_fns() {
        exercise_marker::<P8>();
        exercise_marker::<P16>();
        exercise_marker::<Mersenne31>();
        exercise_marker::<Goldilocks>();

        let e8_a = Elem::<P8>::from_raw(black_box(15));
        let e8_b = Elem::<P8>::from_raw(black_box(7));
        assert_eq!(e8_a.to_raw(), 4);
        assert_eq!(e8_a.to_residue(), Some(4));
        assert_eq!(e8_a.to_index(), 4);
        assert_eq!(e8_a.canonical(), e8_a);
        assert!(!e8_a.is_zero());
        assert!(Elem::<P8>::from_raw(black_box(1)).is_one());
        assert_eq!(e8_a.add(e8_b).to_raw(), 0);
        assert_eq!(e8_a.sub(e8_b).to_raw(), 8);
        assert_eq!(e8_a.neg().to_raw(), 7);
        assert_eq!(e8_a.div(Elem::<P8>::ZERO), Elem::<P8>::ZERO);
        assert_eq!(e8_a.div(e8_b), e8_a.mul(e8_b.inv()));
        assert_eq!(e8_a.square(), e8_a.mul(e8_a));
        assert_eq!(
            Elem::<P8>::ZERO.const_pow(black_box(Nat::from_u64(0))),
            Elem::<P8>::ONE
        );
        assert_eq!(
            Elem::<P8>::const_from_residue(black_box(Nat::from_u64(11))),
            Err(RangeError)
        );
        assert_eq!(
            Elem::<P8>::const_from_index(black_box(Nat::from_u64(10))),
            Ok(Elem::<P8>::from_raw(10))
        );
        assert_eq!(Elem::<P8>::from_bytes(e8_a.to_bytes()), e8_a);
        assert_eq!(
            <P8 as ElemLiteral>::from_signed_limbs(black_box(&[]), false),
            Elem::<P8>::ZERO
        );
        assert_eq!(
            <P8 as ElemLiteral>::from_signed_limbs(black_box(&[4]), false),
            e8_a
        );
        assert_eq!(
            <P8 as ElemLiteral>::from_signed_limbs(black_box(&[4]), true),
            e8_a.neg()
        );

        let e16 = Elem::<P16>::from_raw(black_box(300));
        assert_eq!(e16.div(e16), Elem::<P16>::ONE);
        assert_eq!(e16.div(Elem::<P16>::ZERO), Elem::<P16>::ZERO);
        assert_eq!(
            <P16 as ElemLiteral>::from_signed_limbs(black_box(&[43]), true),
            e16.neg()
        );

        let e32 = Elem::<Mersenne31>::from_raw(black_box(0x8000_0005));
        assert_eq!(e32.to_raw(), 6);
        assert_eq!(e32.div(e32), Elem::<Mersenne31>::ONE);
        assert_eq!(e32.div(Elem::<Mersenne31>::ZERO), Elem::<Mersenne31>::ZERO);
        assert_eq!(
            <Mersenne31 as ElemLiteral>::from_signed_limbs(black_box(&[6]), true),
            e32.neg()
        );

        let e64 = Elem::<Goldilocks>::from_raw(black_box(0xFFFF_FFFF_0000_0006));
        assert_eq!(e64.to_raw(), 5);
        assert_eq!(e64.div(e64), Elem::<Goldilocks>::ONE);
        assert_eq!(e64.div(Elem::<Goldilocks>::ZERO), Elem::<Goldilocks>::ZERO);
        assert_eq!(
            <Goldilocks as ElemLiteral>::from_signed_limbs(black_box(&[5]), true),
            e64.neg()
        );
    }

    #[test]
    fn wide_prime_markers_literals_and_const_fns() {
        exercise_marker::<P128>();
        exercise_marker::<P255>();

        let w_zero = Elem::<P128>::from_raw(black_box(Uint::ZERO));
        let w_one = Elem::<P128>::from_raw(black_box(Uint::from_u64(1)));
        let w_a = Elem::<P128>::from_raw(black_box(Uint::from_limbs([42, 7])));
        let w_ge_p = Elem::<P128>::from_raw(black_box(Uint::from_limbs([
            0xFFFF_FFFF_FFFF_FF65,
            0xFFFF_FFFF_FFFF_FFFF,
        ])));
        assert_eq!(w_ge_p.to_raw(), Uint::from_u64(4));
        assert_eq!(w_a.to_residue(), Some(Uint::from_limbs([42, 7])));
        assert_eq!(w_a.to_index(), Uint::from_limbs([42, 7]));
        assert_eq!(w_a.canonical(), w_a);
        assert!(w_zero.is_zero());
        assert!(!w_a.is_zero());
        assert!(w_one.is_one());
        assert!(!w_a.is_one());
        assert_eq!(w_a.add(w_one).sub(w_one), w_a);
        assert_eq!(w_a.neg().add(w_a), w_zero);
        assert_eq!(w_a.square(), w_a.mul(w_a));
        assert_eq!(w_a.div(w_zero), w_zero);
        assert_eq!(w_a.div(w_a), w_one);
        assert_eq!(w_zero.inv(), w_zero);
        assert_eq!(w_zero.const_pow(black_box(Nat::from_u64(0))), w_one);
        assert_eq!(
            w_a.const_pow(black_box(Nat::from_u64(3))),
            w_a.square().mul(w_a)
        );
        assert_eq!(
            Elem::<P128>::const_from_residue(black_box(Nat::from_limbs(&[42, 7]))),
            Ok(w_a)
        );
        assert_eq!(
            Elem::<P128>::const_from_index(black_box(Nat::from_limbs(&[
                0xFFFF_FFFF_FFFF_FF61,
                0xFFFF_FFFF_FFFF_FFFF
            ]))),
            Err(RangeError)
        );

        assert_eq!(
            <P128 as ElemLiteral>::from_signed_limbs(black_box(&[]), false),
            w_zero
        );
        assert_eq!(
            <P128 as ElemLiteral>::from_signed_limbs(black_box(&[42, 7]), false),
            w_a
        );
        assert_eq!(
            <P128 as ElemLiteral>::from_signed_limbs(black_box(&[42, 7]), true),
            w_a.neg()
        );

        let big_nat = Nat::from_limbs(&[5, 6, 7]);
        let reduced = Elem::<P128>::from_nat_mod_char(big_nat);
        assert_eq!(
            reduced,
            Elem::<P128>::from_raw(Uint::from_u64(5))
                + Elem::<P128>::from_raw(Uint::from_limbs([0, 6]))
                + Elem::<P128>::from_raw(Uint::from_u64(7))
                    * Elem::<P128>::from_raw(Uint::from_u64(159))
        );
        let mut p128_bytes = [0u8; 16];
        P128::encode(&mut p128_bytes, w_a);
        assert_eq!(P128::decode(&p128_bytes), w_a);
        assert_eq!(w_a.cmp(&w_one), Ordering::Greater);
        let e8_a = Elem::<P8>::from_raw(4);
        let mut text = StackBuf::new();
        write!(text, "{w_a:?} {w_a} {e8_a:?} {e8_a}").unwrap();
        assert_ne!(text.as_str(), "");

        let w4 = Elem::<P255>::from_raw(black_box(Uint::from_limbs([9, 8, 7, 6])));
        assert_eq!(w4.div(w4), Elem::<P255>::ONE);
        assert_eq!(w4.div(Elem::<P255>::ZERO), Elem::<P255>::ZERO);
        assert!(Elem::<P255>::ONE.is_one());
    }

    #[test]
    #[should_panic(expected = "prime literal out of range")]
    fn wide_prime_from_signed_limbs_panics_out_of_range() {
        let _ = <P128 as ElemLiteral>::from_signed_limbs(
            black_box(&[0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF]),
            false,
        );
    }

    #[test]
    #[should_panic(expected = "prime literal out of range")]
    fn prim_prime_from_signed_limbs_panics_out_of_range() {
        let _ = <P8 as ElemLiteral>::from_signed_limbs(black_box(&[11]), false);
    }

    fn exercise_prime_field_ops<F: PrimeField + FieldBuffer>() {
        let zero = <Elem<F> as FieldElem>::ZERO;
        let one = <Elem<F> as FieldElem>::ONE;
        let val_a = one + one + one;
        let val_b = val_a + one;
        assert_eq!((val_a - val_b) + val_b, val_a);
        assert_eq!(-val_a + val_a, zero);
        assert_eq!(val_a.square(), val_a * val_a);
        assert_eq!(val_a * val_a.inv(), one);
        assert_eq!(zero.inv(), zero);
        assert_eq!(
            <Elem<F> as FieldElem>::pow(val_a, 5u64),
            val_a * val_a * val_a * val_a * val_a
        );
        assert_eq!(<Elem<F> as FieldElem>::from_residue(1u64), Ok(one));
        assert!(<Elem<F> as FieldElem>::to_residue(zero).is_some());
        assert!(<Elem<F> as FieldElem>::to_residue(val_a).is_some());
        assert_eq!(<Elem<F> as FieldElem>::from_nat_mod_char(3u64), val_a);
        let mut idx_buf = [0u64; MAX_PRIME_LIMBS];
        let z_len = F::to_index_limbs(zero.internal(), &mut idx_buf);
        assert_eq!(
            <Elem<F> as FieldElem>::from_index(Nat::from_limbs(&idx_buf[..z_len])),
            Ok(zero)
        );
        let a_len = F::to_index_limbs(val_a.internal(), &mut idx_buf);
        assert_eq!(
            <Elem<F> as FieldElem>::from_index(Nat::from_limbs(&idx_buf[..a_len])),
            Ok(val_a)
        );
        assert_eq!(val_a.frobenius(3), val_a);
        assert_eq!(zero.trace(), zero);
        assert_eq!(val_a.trace(), val_a);
        assert_eq!(zero.norm(), zero);
        assert_eq!(val_a.norm(), val_a);
        assert_eq!(val_a.cmp(&val_a), Ordering::Equal);
        assert_eq!(zero.cmp(&val_a), Ordering::Less);
        let mut hasher = SimpleHasher(17);
        val_a.hash(&mut hasher);
        assert_ne!(hasher.finish(), 17);
    }

    #[test]
    fn prime_trait_ops_cover_primitive_and_wide() {
        exercise_prime_field_ops::<P8>();
        exercise_prime_field_ops::<P16>();
        exercise_prime_field_ops::<Mersenne31>();
        exercise_prime_field_ops::<Goldilocks>();
        exercise_prime_field_ops::<P128>();
        exercise_prime_field_ops::<P255>();
    }
}
