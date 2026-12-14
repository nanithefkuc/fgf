#![allow(clippy::collapsible_if)]
//! Prime-field kernel engine: fold classification, [`PrimeWord`] routing,
//! and Montgomery wide-prime (`Uint<L>`) arithmetic.
//!
//! Specialized folds (`Mersenne31` for `p == 2^31 - 1`, `Goldilocks` for
//! `p == 2^64 - 2^32 + 1`) are selected strictly via [`classify`] from the
//! modulus limbs inside `fgf`, never from a spec-supplied strategy tag.

use core::cmp::Ordering;

use zlimb::Uint;
use zlimb::limb::{adc, add_with_carry, cmp_limbs, mac, sub_with_borrow};

use crate::__private::PrimeSpec;
use crate::field::dispatch::{
    ButterflyDir, Coeffs, KernelDispatch, Matrix, Radix2Dir, RawDispatch, RowAddr,
};
use crate::kernel::Backend;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use crate::kernel::aarch64::prime as arm_prime;
#[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
use crate::kernel::aarch64::sve2::prime as arm_sve2_prime;
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
use crate::kernel::matrix_provider::{AddrOffsets, Matrix as KernelMatrix};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::routing::{self, ResidueStrategy, VectorOp};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::x86_64::{
    Proof, goldilocks as x86_gld, mersenne31 as x86_m31, residue as x86_res,
};
use crate::prime::Prime;

const MERSENNE31_MODULUS: u64 = 0x7FFF_FFFF;
const GOLDILOCKS_MODULUS: u64 = 0xFFFF_FFFF_0000_0001;
const GOLDILOCKS_EPSILON: u64 = 0xFFFF_FFFF;

/// Internal specialized prime-field engine class derived solely from the modulus.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PrimeClass {
    /// Mersenne31 fold (`p == 2^31 - 1`).
    Mersenne31,
    /// Goldilocks fold (`p == 2^64 - 2^32 + 1`).
    Goldilocks,
    /// Generic unsigned residue (`u8`/`u16`/`u32`/`u64`) or multi-limb Montgomery (`Uint<L>`).
    Residue,
}

/// Classifies a prime field strictly from its little-endian modulus limbs inside `fgf`.
#[inline]
#[must_use]
pub(crate) const fn classify(modulus: &[u64]) -> PrimeClass {
    if modulus.is_empty() {
        return PrimeClass::Residue;
    }
    let mut i = 1;
    while i < modulus.len() {
        if modulus[i] != 0 {
            return PrimeClass::Residue;
        }
        i += 1;
    }
    match modulus[0] {
        MERSENNE31_MODULUS => PrimeClass::Mersenne31,
        GOLDILOCKS_MODULUS => PrimeClass::Goldilocks,
        _ => PrimeClass::Residue,
    }
}

/// Prepared coefficient for primitive-width prime fields (`u8`, `u16`, `u32`, `u64`).
///
/// Stores one `u64` word holding:
/// - canonical `c` for `Mersenne31` and `Goldilocks` folds;
/// - Shoup pair `c | (floor(c * 2^WBITS / p) << WBITS)` for generic `u8`/`u16`/`u32`;
/// - Montgomery word `c * 2^64 mod p` for generic `u64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrimPrimePrepared {
    pub(crate) word: u64,
}

/// Prepared coefficient for wide primes (`Prime<S, Uint<L>>`, `L >= 2`).
///
/// Holds the coefficient in Montgomery form `coeff * R mod p` (`< p`, where
/// `R = 2^(64 * L)`), matching `Elem<Prime<S, Uint<L>>>` internal storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WidePrimePrepared<const L: usize> {
    pub(crate) mont: [u64; L],
}

mod sealed {
    pub trait Sealed {}
}

/// Private word-width routing contract for `Prime<S, W>` bulk kernels.
pub(crate) trait PrimeWord: crate::__private::PrimeWord + sealed::Sealed {
    type Prepared: Clone + Send + Sync + core::fmt::Debug;

    fn prepare<S: PrimeSpec<Self>>(storage: Self) -> Self::Prepared;
    fn prepared_coeff<S: PrimeSpec<Self>>(prepared: &Self::Prepared) -> Self;
    fn backend<S: PrimeSpec<Self>>() -> Backend;

    fn add_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]);
    fn sub_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]);
    fn sub_into<S: PrimeSpec<Self>>(dst: &mut [u8], a: &[u8], b: &[u8]);
    fn add_gather_offsets<S: PrimeSpec<Self>>(region: &[u8], dst: &mut [u8], offsets: &[u32]);
    fn add_scalar<S: PrimeSpec<Self>, const SUB: bool>(dst: &mut [u8], value: &Self::Prepared);
    fn mul_assign<S: PrimeSpec<Self>>(dst: &mut [u8], coeff: &Self::Prepared);
    fn mul_row<S: PrimeSpec<Self>, const ACC: bool>(
        dst: &mut [u8],
        coeff: &Self::Prepared,
        src: &[u8],
    );
    fn scatter<S: PrimeSpec<Self>, const ACC: bool, C: Coeffs<Prime<S, Self>>>(
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>;
    fn gather<S: PrimeSpec<Self>, const ACC: bool, C: Coeffs<Prime<S, Self>>>(
        dst: &mut [u8],
        coeffs: &C,
        srcs: &[&[u8]],
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>;
    fn matrix<S: PrimeSpec<Self>, const ACC: bool, M: Matrix<Prime<S, Self>>, R: RowAddr>(
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>;
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<S: PrimeSpec<Self>, const ACC: bool>(
        dsts: &mut [&mut [u8]],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>;
    fn mul_elementwise_into<S: PrimeSpec<Self>>(dst: &mut [u8], a: &[u8], b: &[u8]);
    fn mul_elementwise_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]);
    fn butterfly_assign<S: PrimeSpec<Self>>(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    );
    fn butterfly_rows_assign<S: PrimeSpec<Self>, C: Coeffs<Prime<S, Self>>>(
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>;
    fn is_zero<S: PrimeSpec<Self>>(row: &[u8]) -> bool;
    fn is_equal<S: PrimeSpec<Self>>(left: &[u8], right: &[u8]) -> bool;
    fn canonicalize_assign<S: PrimeSpec<Self>>(dst: &mut [u8]);
}

// ---------------------------------------------------------------------------
// Primitive prime word helpers (`u8`, `u16`, `u32`, `u64`)
// ---------------------------------------------------------------------------

#[inline]
#[must_use]
const fn reduce_mersenne31_u64(x: u64) -> u64 {
    let lo = x & MERSENNE31_MODULUS;
    let hi = x >> 31;
    let s = lo + hi;
    let r = (s & MERSENNE31_MODULUS) + (s >> 31);
    if r >= MERSENNE31_MODULUS {
        r - MERSENNE31_MODULUS
    } else {
        r
    }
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
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
const fn redc64_word(t: u128, p: u64, n0: u64) -> u64 {
    let m = (t as u64).wrapping_mul(n0);
    let (num, carry) = t.overflowing_add((m as u128) * (p as u128));
    let u = (num >> 64) as u64;
    if carry || u >= p {
        u.wrapping_sub(p)
    } else {
        u
    }
}

#[inline]
#[must_use]
const fn add_mod_u64(a: u64, b: u64, p: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    if carry || sum >= p {
        sum.wrapping_sub(p)
    } else {
        sum
    }
}

#[inline]
#[must_use]
const fn sub_mod_u64(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { p - (b - a) }
}

#[inline]
#[must_use]
const fn neg_mod_u64(a: u64, p: u64) -> u64 {
    if a == 0 { 0 } else { p - a }
}

trait PrimOps: crate::__private::PrimeWord + sealed::Sealed {
    const BYTES: usize;
    const BITS: u32;
    fn modulus<S: PrimeSpec<Self>>() -> u64;
    fn mont_r<S: PrimeSpec<Self>>() -> u64;
    fn mont_r2<S: PrimeSpec<Self>>() -> u64;
    fn to_u64(self) -> u64;
    fn from_u64_trunc(v: u64) -> Self;
    fn load(bytes: &[u8]) -> u64;
    fn store(bytes: &mut [u8], v: u64);
}

impl sealed::Sealed for u8 {}
impl PrimOps for u8 {
    const BYTES: usize = 1;
    const BITS: u32 = 8;
    #[inline]
    fn modulus<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MODULUS)
    }
    #[inline]
    fn mont_r<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MONT_R)
    }
    #[inline]
    fn mont_r2<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MONT_R2)
    }
    #[inline]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_u64_trunc(v: u64) -> Self {
        v as u8
    }
    #[inline]
    fn load(bytes: &[u8]) -> u64 {
        u64::from(bytes[0])
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn store(bytes: &mut [u8], v: u64) {
        bytes[0] = v as u8;
    }
}

impl sealed::Sealed for u16 {}
impl PrimOps for u16 {
    const BYTES: usize = 2;
    const BITS: u32 = 16;
    #[inline]
    fn modulus<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MODULUS)
    }
    #[inline]
    fn mont_r<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MONT_R)
    }
    #[inline]
    fn mont_r2<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MONT_R2)
    }
    #[inline]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_u64_trunc(v: u64) -> Self {
        v as u16
    }
    #[inline]
    fn load(bytes: &[u8]) -> u64 {
        u64::from(u16::from_le_bytes(bytes.try_into().unwrap()))
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn store(bytes: &mut [u8], v: u64) {
        bytes.copy_from_slice(&(v as u16).to_le_bytes());
    }
}

impl sealed::Sealed for u32 {}
impl PrimOps for u32 {
    const BYTES: usize = 4;
    const BITS: u32 = 32;
    #[inline]
    fn modulus<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MODULUS)
    }
    #[inline]
    fn mont_r<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MONT_R)
    }
    #[inline]
    fn mont_r2<S: PrimeSpec<Self>>() -> u64 {
        u64::from(S::MONT_R2)
    }
    #[inline]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_u64_trunc(v: u64) -> Self {
        v as u32
    }
    #[inline]
    fn load(bytes: &[u8]) -> u64 {
        u64::from(u32::from_le_bytes(bytes.try_into().unwrap()))
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn store(bytes: &mut [u8], v: u64) {
        bytes.copy_from_slice(&(v as u32).to_le_bytes());
    }
}

impl sealed::Sealed for u64 {}
impl PrimOps for u64 {
    const BYTES: usize = 8;
    const BITS: u32 = 64;
    #[inline]
    fn modulus<S: PrimeSpec<Self>>() -> u64 {
        S::MODULUS
    }
    #[inline]
    fn mont_r<S: PrimeSpec<Self>>() -> u64 {
        S::MONT_R
    }
    #[inline]
    fn mont_r2<S: PrimeSpec<Self>>() -> u64 {
        S::MONT_R2
    }
    #[inline]
    fn to_u64(self) -> u64 {
        self
    }
    #[inline]
    fn from_u64_trunc(v: u64) -> Self {
        v
    }
    #[inline]
    fn load(bytes: &[u8]) -> u64 {
        u64::from_le_bytes(bytes.try_into().unwrap())
    }
    #[inline]
    fn store(bytes: &mut [u8], v: u64) {
        bytes.copy_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn prim_canon<W: PrimOps, S: PrimeSpec<W>>(raw: u64) -> u64 {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 => reduce_mersenne31_u64(raw),
        PrimeClass::Goldilocks => {
            if raw >= p {
                raw - p
            } else {
                raw
            }
        }
        PrimeClass::Residue => {
            if raw < p {
                raw
            } else if W::BITS == 64 {
                redc64_word(
                    u128::from(raw) * u128::from(W::mont_r::<S>()),
                    p,
                    S::MONT_N0,
                )
            } else {
                raw % p
            }
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn prim_prepare_word<W: PrimOps, S: PrimeSpec<W>>(c: u64) -> u64 {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 | PrimeClass::Goldilocks => c,
        PrimeClass::Residue => {
            if W::BITS < 64 {
                let q = (c << W::BITS) / p;
                c | (q << W::BITS)
            } else {
                ((u128::from(c) << 64) % u128::from(p)) as u64
            }
        }
    }
}

#[inline]
fn prim_prepared_to_canon<W: PrimOps, S: PrimeSpec<W>>(word: u64) -> u64 {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 | PrimeClass::Goldilocks => word,
        PrimeClass::Residue => {
            if W::BITS < 64 {
                let mask = if W::BITS == 32 {
                    u64::from(u32::MAX)
                } else {
                    (1u64 << W::BITS) - 1
                };
                word & mask
            } else {
                redc64_word(u128::from(word), p, S::MONT_N0)
            }
        }
    }
}

#[inline]
fn prim_mul_prepared<W: PrimOps, S: PrimeSpec<W>>(raw_x: u64, word: u64) -> u64 {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 => reduce_mersenne31_u64(raw_x * word),
        PrimeClass::Goldilocks => reduce_wide_goldilocks(u128::from(raw_x) * u128::from(word)),
        PrimeClass::Residue => {
            if W::BITS < 64 {
                let mask = if W::BITS == 32 {
                    u64::from(u32::MAX)
                } else {
                    (1u64 << W::BITS) - 1
                };
                let c = word & mask;
                let q = word >> W::BITS;
                let prod = c * raw_x;
                let approx = (raw_x * q) >> W::BITS;
                let rem = prod - approx * p;
                if rem >= p { rem - p } else { rem }
            } else {
                redc64_word(u128::from(raw_x) * u128::from(word), p, S::MONT_N0)
            }
        }
    }
}

#[inline]
fn prim_mul_elem<W: PrimOps, S: PrimeSpec<W>>(raw_a: u64, raw_b: u64) -> u64 {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 => reduce_mersenne31_u64(raw_a * raw_b),
        PrimeClass::Goldilocks => reduce_wide_goldilocks(u128::from(raw_a) * u128::from(raw_b)),
        PrimeClass::Residue => {
            if W::BITS < 64 {
                (prim_canon::<W, S>(raw_a) * prim_canon::<W, S>(raw_b)) % p
            } else {
                let a_mont = redc64_word(
                    u128::from(raw_a) * u128::from(W::mont_r2::<S>()),
                    p,
                    S::MONT_N0,
                );
                redc64_word(u128::from(raw_b) * u128::from(a_mont), p, S::MONT_N0)
            }
        }
    }
}

#[inline]
fn prim_is_zero_prepared<W: PrimOps, S: PrimeSpec<W>>(word: u64) -> bool {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 | PrimeClass::Goldilocks => word == 0,
        PrimeClass::Residue => {
            if W::BITS < 64 {
                let mask = if W::BITS == 32 {
                    u64::from(u32::MAX)
                } else {
                    (1u64 << W::BITS) - 1
                };
                (word & mask) == 0
            } else {
                word == 0
            }
        }
    }
}

#[inline]
fn prim_is_one_prepared<W: PrimOps, S: PrimeSpec<W>>(word: u64) -> bool {
    let p = W::modulus::<S>();
    match classify(&[p]) {
        PrimeClass::Mersenne31 | PrimeClass::Goldilocks => word == 1,
        PrimeClass::Residue => {
            if W::BITS < 64 {
                let mask = if W::BITS == 32 {
                    u64::from(u32::MAX)
                } else {
                    (1u64 << W::BITS) - 1
                };
                (word & mask) == 1
            } else {
                word == W::mont_r::<S>()
            }
        }
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn prim_elem_to_u64<W: PrimOps, S: PrimeSpec<W>>(elem: crate::field::Elem<Prime<S, W>>) -> u64
where
    Prime<S, W>: crate::field::FieldBuffer,
{
    let mut buf = [0u8; 8];
    <Prime<S, W> as crate::field::FieldBuffer>::encode(&mut buf[..W::BYTES], elem);
    u64::from_le_bytes(buf)
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
struct PrimeU32Coeffs<'a, W: PrimOps, S: PrimeSpec<W>, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<(W, S)>,
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>> PrimeU32Coeffs<'_, W, S, C>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn get_count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn get_u32(&self, index: usize) -> u32 {
        if let Some(p) = self.coeffs.prepared(index) {
            p.word as u32
        } else {
            prim_prepare_word::<W, S>(prim_elem_to_u64::<W, S>(self.coeffs.value(index))) as u32
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>> x86_m31::Coeffs
    for PrimeU32Coeffs<'_, W, S, C>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn count(&self) -> usize {
        self.get_count()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u32 {
        self.get_u32(index)
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>> arm_prime::mersenne31::Coeffs
    for PrimeU32Coeffs<'_, W, S, C>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn count(&self) -> usize {
        self.get_count()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u32 {
        self.get_u32(index)
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
struct PrimeU64Coeffs<'a, W: PrimOps, S: PrimeSpec<W>, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<(W, S)>,
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>> PrimeU64Coeffs<'_, W, S, C>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn get_count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    fn get_u64(&self, index: usize) -> u64 {
        if let Some(p) = self.coeffs.prepared(index) {
            p.word
        } else {
            prim_prepare_word::<W, S>(prim_elem_to_u64::<W, S>(self.coeffs.value(index)))
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>> x86_gld::Coeffs
    for PrimeU64Coeffs<'_, W, S, C>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn count(&self) -> usize {
        self.get_count()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u64 {
        self.get_u64(index)
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>> arm_prime::goldilocks::Coeffs
    for PrimeU64Coeffs<'_, W, S, C>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn count(&self) -> usize {
        self.get_count()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u64 {
        self.get_u64(index)
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
struct PrimeFoldMatrix<'a, W: PrimOps, S: PrimeSpec<W>, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<(W, S)>,
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl<W: PrimOps, S: PrimeSpec<W>, M: Matrix<Prime<S, W>>> KernelMatrix<u32>
    for PrimeFoldMatrix<'_, W, S, M>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> u32 {
        if let Some(p) = self.matrix.coeff_prepared(term, row) {
            p.word as u32
        } else {
            prim_prepare_word::<W, S>(prim_elem_to_u64::<W, S>(self.matrix.coeff_value(term, row)))
                as u32
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl<W: PrimOps, S: PrimeSpec<W>, M: Matrix<Prime<S, W>>> KernelMatrix<u64>
    for PrimeFoldMatrix<'_, W, S, M>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> u64 {
        if let Some(p) = self.matrix.coeff_prepared(term, row) {
            p.word
        } else {
            prim_prepare_word::<W, S>(prim_elem_to_u64::<W, S>(self.matrix.coeff_value(term, row)))
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct PrimeFoldRowsMatrix<'a> {
    coeffs: &'a [PrimPrimePrepared],
    nrows: usize,
    srcs: &'a [&'a [u8]],
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl KernelMatrix<u32> for PrimeFoldRowsMatrix<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> u32 {
        self.coeffs[term * self.nrows + row].word as u32
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl KernelMatrix<u64> for PrimeFoldRowsMatrix<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> u64 {
        self.coeffs[term * self.nrows + row].word
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn aarch64_butterfly_assign<W: PrimOps, S: PrimeSpec<W>>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    word: u64,
) -> bool {
    let len = low.len();
    if len != high.len() || !len.is_multiple_of(W::BYTES) {
        return false;
    }
    let p = W::modulus::<S>();
    #[cfg(all(feature = "sve2", target_endian = "little"))]
    if let Some(t) = crate::kernel::proof().sve2() {
        return match classify(&[p]) {
            PrimeClass::Mersenne31 if W::BITS == 32 => {
                arm_sve2_prime::mersenne31::butterfly_assign_sve2(t, low, high, dir, word as u32);
                true
            }
            PrimeClass::Goldilocks if W::BITS == 64 => {
                arm_sve2_prime::goldilocks::butterfly_assign_sve2(t, low, high, dir, word);
                true
            }
            _ => false,
        };
    }
    let Some(t) = crate::kernel::proof().neon() else {
        return false;
    };
    match classify(&[p]) {
        PrimeClass::Mersenne31 if W::BITS == 32 => {
            arm_prime::mersenne31::butterfly_assign_neon(t, low, high, dir, word as u32);
            true
        }
        PrimeClass::Goldilocks if W::BITS == 64 => {
            arm_prime::goldilocks::butterfly_assign_neon(t, low, high, dir, word);
            true
        }
        _ => false,
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn aarch64_butterfly_rows<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>>(
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    dir: Radix2Dir,
    twiddles: &C,
) -> bool
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    let n_rows = low.len() / row_len;
    if low.len() != high.len() || !row_len.is_multiple_of(W::BYTES) || low.len() != n_rows * row_len
    {
        return false;
    }
    let p = W::modulus::<S>();
    let get_word = |j: usize| -> u64 {
        if let Some(prep) = twiddles.prepared(j) {
            prep.word
        } else {
            prim_prepare_word::<W, S>(prim_elem_to_u64::<W, S>(twiddles.value(j)))
        }
    };
    #[cfg(all(feature = "sve2", target_endian = "little"))]
    if let Some(t) = crate::kernel::proof().sve2() {
        return match classify(&[p]) {
            PrimeClass::Mersenne31 if W::BITS == 32 => {
                arm_sve2_prime::mersenne31::butterfly_rows_assign_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| get_word(j) as u32,
                );
                true
            }
            PrimeClass::Goldilocks if W::BITS == 64 => {
                arm_sve2_prime::goldilocks::butterfly_rows_assign_sve2(
                    t, low, high, row_len, n_rows, dir, get_word,
                );
                true
            }
            _ => false,
        };
    }
    let Some(t) = crate::kernel::proof().neon() else {
        return false;
    };
    match classify(&[p]) {
        PrimeClass::Mersenne31 if W::BITS == 32 => {
            arm_prime::mersenne31::butterfly_rows_assign_neon(
                t,
                low,
                high,
                row_len,
                n_rows,
                dir,
                |j| get_word(j) as u32,
            );
            true
        }
        PrimeClass::Goldilocks if W::BITS == 64 => {
            arm_prime::goldilocks::butterfly_rows_assign_neon(
                t, low, high, row_len, n_rows, dir, get_word,
            );
            true
        }
        _ => false,
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct ResidueU32Matrix<'a, W: PrimOps, S: PrimeSpec<W>, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<(W, S)>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<W: PrimOps, S: PrimeSpec<W>, M: Matrix<Prime<S, W>>> KernelMatrix<u64>
    for ResidueU32Matrix<'_, W, S, M>
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> u64 {
        if let Some(p) = self.matrix.coeff_prepared(term, row) {
            p.word
        } else {
            prim_elem_to_u64::<W, S>(self.matrix.coeff_value(term, row))
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
fn residue_matrix_all_rows_active<W: PrimOps, S: PrimeSpec<W>, M: Matrix<Prime<S, W>>>(
    nrows: usize,
    matrix: &M,
) -> bool
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    let nsrcs = matrix.sources();
    (0..nrows).all(|j| {
        (0..nsrcs).any(|s| {
            if let Some(p) = matrix.coeff_prepared(s, j) {
                (p.word & 0xFFFF_FFFF) != 0
            } else {
                prim_elem_to_u64::<W, S>(matrix.coeff_value(s, j)) != 0
            }
        })
    })
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn x86_butterfly_rows<W: PrimOps, S: PrimeSpec<W>, C: Coeffs<Prime<S, W>>>(
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    dir: Radix2Dir,
    twiddles: &C,
) -> bool
where
    Prime<S, W>: KernelDispatch<Prepared = PrimPrimePrepared> + crate::field::FieldBuffer,
{
    let n_rows = low.len() / row_len;
    if low.len() != high.len() || !row_len.is_multiple_of(W::BYTES) || low.len() != n_rows * row_len
    {
        return false;
    }
    let p = W::modulus::<S>();
    let proof = crate::kernel::proof();
    let get_word = |j: usize| -> u64 {
        if let Some(prep) = twiddles.prepared(j) {
            prep.word
        } else {
            prim_prepare_word::<W, S>(prim_elem_to_u64::<W, S>(twiddles.value(j)))
        }
    };
    match classify(&[p]) {
        PrimeClass::Mersenne31 if W::BITS == 32 => {
            #[cfg(feature = "simd512")]
            if let Proof::V4x(t) = proof {
                if row_len >= 64 {
                    x86_m31::butterfly_rows_assign_avx512(
                        t.v4(),
                        low,
                        high,
                        row_len,
                        n_rows,
                        dir,
                        |j| get_word(j) as u32,
                    );
                    return true;
                }
            }
            if row_len >= 32 {
                if let Some(t) = proof.v3() {
                    x86_m31::butterfly_rows_assign_avx2(t, low, high, row_len, n_rows, dir, |j| {
                        get_word(j) as u32
                    });
                    return true;
                }
            }
            if row_len >= 16 {
                if let Some(t) = proof.v2() {
                    x86_m31::butterfly_rows_assign_sse42(t, low, high, row_len, n_rows, dir, |j| {
                        get_word(j) as u32
                    });
                    return true;
                }
            }
        }
        PrimeClass::Goldilocks if W::BITS == 64 => {
            #[cfg(feature = "simd512")]
            if let Proof::V4x(t) = proof {
                if row_len >= 64 {
                    x86_gld::butterfly_rows_assign_avx512(
                        t.v4(),
                        low,
                        high,
                        row_len,
                        n_rows,
                        dir,
                        get_word,
                    );
                    return true;
                }
            }
            if row_len >= 32 {
                if let Some(t) = proof.v3() {
                    x86_gld::butterfly_rows_assign_avx2(
                        t, low, high, row_len, n_rows, dir, get_word,
                    );
                    return true;
                }
            }
            if row_len >= 16 {
                if let Some(t) = proof.v2() {
                    x86_gld::butterfly_rows_assign_sse42(
                        t, low, high, row_len, n_rows, dir, get_word,
                    );
                    return true;
                }
            }
        }
        PrimeClass::Residue if W::BITS == 8 && p <= 127 => {
            let p8 = p as u8;
            match routing::butterfly_backend(row_len) {
                #[cfg(feature = "simd512")]
                ResidueStrategy::Avx512 => {
                    if let Some(t) = proof.v4() {
                        x86_res::avx512::single::u8::butterfly_rows_assign_avx512(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            |j| (get_word(j) & 0xFF) as u8,
                            p8,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Avx2 => {
                    if let Some(t) = proof.v3() {
                        x86_res::avx2::single::u8::butterfly_rows_assign_avx2(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            |j| (get_word(j) & 0xFF) as u8,
                            p8,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Scalar => {}
            }
        }
        PrimeClass::Residue if W::BITS == 32 => {
            let p32 = p as u32;
            match routing::butterfly_backend(row_len) {
                #[cfg(feature = "simd512")]
                ResidueStrategy::Avx512 => {
                    if let Some(t) = proof.v4() {
                        x86_res::avx512::single::u32::butterfly_rows_assign_avx512(
                            t, low, high, row_len, n_rows, dir, get_word, p32,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Avx2 => {
                    if let Some(t) = proof.v3() {
                        x86_res::avx2::single::u32::butterfly_rows_assign_avx2(
                            t, low, high, row_len, n_rows, dir, get_word, p32,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Scalar => {}
            }
        }
        PrimeClass::Residue if W::BITS == 64 && p % 2 == 1 => {
            match routing::butterfly_backend(row_len) {
                #[cfg(feature = "simd512")]
                ResidueStrategy::Avx512 => {
                    if let Some(t) = proof.v4() {
                        x86_res::avx512::single::u64::butterfly_rows_assign_avx512(
                            t, low, high, row_len, n_rows, dir, get_word, p,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Avx2 => {
                    if let Some(t) = proof.v3() {
                        x86_res::avx2::single::u64::butterfly_rows_assign_avx2(
                            t, low, high, row_len, n_rows, dir, get_word, p,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Scalar => {}
            }
        }
        _ => {}
    }
    false
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn x86_butterfly_assign<W: PrimOps, S: PrimeSpec<W>>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    word: u64,
) -> bool {
    let len = low.len();
    if len != high.len() || !len.is_multiple_of(W::BYTES) {
        return false;
    }
    let p = W::modulus::<S>();
    let proof = crate::kernel::proof();
    match classify(&[p]) {
        PrimeClass::Mersenne31 if W::BITS == 32 => {
            let w32 = word as u32;
            #[cfg(feature = "simd512")]
            if let Proof::V4x(t) = proof {
                if len >= 64 {
                    x86_m31::butterfly_assign_avx512(t.v4(), low, high, dir, w32);
                    return true;
                }
            }
            if len >= 32 {
                if let Some(t) = proof.v3() {
                    x86_m31::butterfly_assign_avx2(t, low, high, dir, w32);
                    return true;
                }
            }
            if len >= 16 {
                if let Some(t) = proof.v2() {
                    x86_m31::butterfly_assign_sse42(t, low, high, dir, w32);
                    return true;
                }
            }
        }
        PrimeClass::Goldilocks if W::BITS == 64 => {
            #[cfg(feature = "simd512")]
            if let Proof::V4x(t) = proof {
                if len >= 64 {
                    x86_gld::butterfly_assign_avx512(t.v4(), low, high, dir, word);
                    return true;
                }
            }
            if len >= 32 {
                if let Some(t) = proof.v3() {
                    x86_gld::butterfly_assign_avx2(t, low, high, dir, word);
                    return true;
                }
            }
            if len >= 16 {
                if let Some(t) = proof.v2() {
                    x86_gld::butterfly_assign_sse42(t, low, high, dir, word);
                    return true;
                }
            }
        }
        PrimeClass::Residue if W::BITS == 8 && p <= 127 => {
            let p8 = p as u8;
            let c8 = (word & 0xFF) as u8;
            match routing::butterfly_backend(len) {
                #[cfg(feature = "simd512")]
                ResidueStrategy::Avx512 => {
                    if let Some(t) = proof.v4() {
                        x86_res::avx512::single::u8::butterfly_assign_avx512(
                            t, low, high, dir, c8, p8,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Avx2 => {
                    if let Some(t) = proof.v3() {
                        x86_res::avx2::single::u8::butterfly_assign_avx2(t, low, high, dir, c8, p8);
                        return true;
                    }
                }
                ResidueStrategy::Scalar => {}
            }
        }
        PrimeClass::Residue if W::BITS == 32 => {
            let p32 = p as u32;
            let c32 = (word & 0xFFFF_FFFF) as u32;
            let q32 = (word >> 32) as u32;
            match routing::butterfly_backend(len) {
                #[cfg(feature = "simd512")]
                ResidueStrategy::Avx512 => {
                    if let Some(t) = proof.v4() {
                        x86_res::avx512::single::u32::butterfly_assign_avx512(
                            t, low, high, dir, c32, q32, p32,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Avx2 => {
                    if let Some(t) = proof.v3() {
                        x86_res::avx2::single::u32::butterfly_assign_avx2(
                            t, low, high, dir, c32, q32, p32,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Scalar => {}
            }
        }
        PrimeClass::Residue if W::BITS == 64 && p % 2 == 1 => {
            match routing::butterfly_backend(len) {
                #[cfg(feature = "simd512")]
                ResidueStrategy::Avx512 => {
                    if let Some(t) = proof.v4() {
                        x86_res::avx512::single::u64::butterfly_assign_avx512(
                            t, low, high, dir, word, p,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Avx2 => {
                    if let Some(t) = proof.v3() {
                        x86_res::avx2::single::u64::butterfly_assign_avx2(
                            t, low, high, dir, word, p,
                        );
                        return true;
                    }
                }
                ResidueStrategy::Scalar => {}
            }
        }
        _ => {}
    }
    false
}

macro_rules! impl_prim_prime_word {
    ($($w:ty),+ $(,)?) => {
        $(
            #[allow(clippy::too_many_lines)]
            impl PrimeWord for $w
            where
                Self: PrimOps,
            {
                type Prepared = PrimPrimePrepared;

                #[inline]
                fn prepare<S: PrimeSpec<Self>>(storage: Self) -> Self::Prepared {
                    PrimPrimePrepared {
                        word: prim_prepare_word::<Self, S>(storage.to_u64()),
                    }
                }

                #[inline]
                fn prepared_coeff<S: PrimeSpec<Self>>(prepared: &Self::Prepared) -> Self {
                    Self::from_u64_trunc(prim_prepared_to_canon::<Self, S>(prepared.word))
                }

                #[inline]
                fn backend<S: PrimeSpec<Self>>() -> Backend {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                return match proof {
                                    #[cfg(feature = "simd512")]
                                    Proof::V4x(_) => Backend::V4x,
                                    Proof::V3(_) | Proof::V3GfniCrypto(_) => Backend::V3,
                                    Proof::V2(_) => Backend::V2,
                                    Proof::Scalar => Backend::Scalar,
                                };
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                return match proof {
                                    #[cfg(feature = "simd512")]
                                    Proof::V4x(_) => Backend::V4x,
                                    Proof::V3(_) | Proof::V3GfniCrypto(_) => Backend::V3,
                                    Proof::V2(_) => Backend::V2,
                                    Proof::Scalar => Backend::Scalar,
                                };
                            }
                            PrimeClass::Residue if routing::routes_vector(Self::BYTES, p) => {
                                return match proof {
                                    #[cfg(feature = "simd512")]
                                    Proof::V4x(_) => Backend::V4x,
                                    Proof::V3(_) | Proof::V3GfniCrypto(_) => Backend::V3,
                                    Proof::V2(_) | Proof::Scalar => Backend::Scalar,
                                };
                            }
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        let p = Self::modulus::<S>();
                        let proof = crate::kernel::proof();
                        if proof.neon().is_some() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return proof.backend();
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return proof.backend();
                                }
                                _ => {}
                            }
                        }
                    }
                    Backend::Scalar
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn add_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]) {
                    let p = Self::modulus::<S>();
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::add_assign_avx512(t.v4(), dst, src);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::add_assign_avx2(t, dst, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::add_assign_sse42(t, dst, src);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::add_assign_avx512(t.v4(), dst, src);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::add_assign_avx2(t, dst, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::add_assign_sse42(t, dst, src);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::add_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::add_assign_avx2(
                                            t,
                                            dst,
                                            src,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u32::add_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u32::add_assign_avx2(
                                            t,
                                            dst,
                                            src,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::add_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::add_assign_avx2(
                                            t, dst, src, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::add_assign_sve2(t, dst, src);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::add_assign_sve2(t, dst, src);
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::add_assign_neon(t, dst, src);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::add_assign_neon(t, dst, src);
                                }
                                _ => {}
                            }
                        }
                    }
                    for (d, s) in dst
                        .chunks_exact_mut(Self::BYTES)
                        .zip(src.chunks_exact(Self::BYTES))
                    {
                        let a = prim_canon::<Self, S>(Self::load(d));
                        let b = prim_canon::<Self, S>(Self::load(s));
                        Self::store(d, add_mod_u64(a, b, p));
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn sub_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]) {
                    let p = Self::modulus::<S>();
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::sub_assign_avx512(t.v4(), dst, src);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::sub_assign_avx2(t, dst, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::sub_assign_sse42(t, dst, src);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::sub_assign_avx512(t.v4(), dst, src);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::sub_assign_avx2(t, dst, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::sub_assign_sse42(t, dst, src);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::sub_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::sub_assign_avx2(
                                            t,
                                            dst,
                                            src,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u32::sub_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u32::sub_assign_avx2(
                                            t,
                                            dst,
                                            src,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::sub_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::sub_assign_avx2(
                                            t, dst, src, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::sub_assign_sve2(t, dst, src);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::sub_assign_sve2(t, dst, src);
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::sub_assign_neon(t, dst, src);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::sub_assign_neon(t, dst, src);
                                }
                                _ => {}
                            }
                        }
                    }
                    for (d, s) in dst
                        .chunks_exact_mut(Self::BYTES)
                        .zip(src.chunks_exact(Self::BYTES))
                    {
                        let a = prim_canon::<Self, S>(Self::load(d));
                        let b = prim_canon::<Self, S>(Self::load(s));
                        Self::store(d, sub_mod_u64(a, b, p));
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn sub_into<S: PrimeSpec<Self>>(dst: &mut [u8], a: &[u8], b: &[u8]) {
                    let p = Self::modulus::<S>();
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::sub_into_avx512(t.v4(), dst, a, b);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::sub_into_avx2(t, dst, a, b);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::sub_into_sse42(t, dst, a, b);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::sub_into_avx512(t.v4(), dst, a, b);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::sub_into_avx2(t, dst, a, b);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::sub_into_sse42(t, dst, a, b);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::sub_into_avx512(
                                        t.v4(),
                                        dst,
                                        a,
                                        b,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::sub_into_avx2(
                                            t,
                                            dst,
                                            a,
                                            b,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u32::sub_into_avx512(
                                        t.v4(),
                                        dst,
                                        a,
                                        b,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u32::sub_into_avx2(
                                            t,
                                            dst,
                                            a,
                                            b,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::sub_into_avx512(
                                        t.v4(),
                                        dst,
                                        a,
                                        b,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::sub_into_avx2(
                                            t, dst, a, b, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::sub_into_sve2(t, dst, a, b);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::sub_into_sve2(t, dst, a, b);
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::sub_into_neon(t, dst, a, b);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::sub_into_neon(t, dst, a, b);
                                }
                                _ => {}
                            }
                        }
                    }
                    for ((d, x), y) in dst
                        .chunks_exact_mut(Self::BYTES)
                        .zip(a.chunks_exact(Self::BYTES))
                        .zip(b.chunks_exact(Self::BYTES))
                    {
                        let xv = prim_canon::<Self, S>(Self::load(x));
                        let yv = prim_canon::<Self, S>(Self::load(y));
                        Self::store(d, sub_mod_u64(xv, yv, p));
                    }
                }

                #[inline]
                fn add_gather_offsets<S: PrimeSpec<Self>>(
                    region: &[u8],
                    dst: &mut [u8],
                    offsets: &[u32],
                ) {
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::add_gather_offsets_sve2(
                                        t, region, dst, offsets,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::add_gather_offsets_sve2(
                                        t, region, dst, offsets,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::add_gather_offsets_neon(
                                        t, region, dst, offsets,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::add_gather_offsets_neon(
                                        t, region, dst, offsets,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    let live = dst.len();
                    for &start in offsets {
                        Self::add_assign::<S>(dst, &region[start as usize..start as usize + live]);
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn add_scalar<S: PrimeSpec<Self>, const SUB: bool>(
                    dst: &mut [u8],
                    value: &Self::Prepared,
                ) {
                    let p = Self::modulus::<S>();
                    let c = prim_prepared_to_canon::<Self, S>(value.word);
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        if SUB {
                                            return x86_m31::sub_assign_scalar_avx512(
                                                t.v4(),
                                                dst,
                                                c as u32,
                                            );
                                        }
                                        return x86_m31::add_assign_scalar_avx512(
                                            t.v4(),
                                            dst,
                                            c as u32,
                                        );
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        if SUB {
                                            return x86_m31::sub_assign_scalar_avx2(t, dst, c as u32);
                                        }
                                        return x86_m31::add_assign_scalar_avx2(t, dst, c as u32);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        if SUB {
                                            return x86_m31::sub_assign_scalar_sse42(t, dst, c as u32);
                                        }
                                        return x86_m31::add_assign_scalar_sse42(t, dst, c as u32);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        if SUB {
                                            return x86_gld::sub_assign_scalar_avx512(t.v4(), dst, c);
                                        }
                                        return x86_gld::add_assign_scalar_avx512(t.v4(), dst, c);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        if SUB {
                                            return x86_gld::sub_assign_scalar_avx2(t, dst, c);
                                        }
                                        return x86_gld::add_assign_scalar_avx2(t, dst, c);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        if SUB {
                                            return x86_gld::sub_assign_scalar_sse42(t, dst, c);
                                        }
                                        return x86_gld::add_assign_scalar_sse42(t, dst, c);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    if SUB {
                                        return x86_res::avx512::single::u8::sub_assign_scalar_avx512(
                                            t.v4(),
                                            dst,
                                            c as u8,
                                            p as u8,
                                        );
                                    }
                                    return x86_res::avx512::single::u8::add_assign_scalar_avx512(
                                        t.v4(),
                                        dst,
                                        c as u8,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        if SUB {
                                            return x86_res::avx2::single::u8::sub_assign_scalar_avx2(
                                                t,
                                                dst,
                                                c as u8,
                                                p as u8,
                                            );
                                        }
                                        return x86_res::avx2::single::u8::add_assign_scalar_avx2(
                                            t,
                                            dst,
                                            c as u8,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    if SUB {
                                        return x86_res::avx512::single::u32::sub_assign_scalar_avx512(
                                            t.v4(),
                                            dst,
                                            c as u32,
                                            p as u32,
                                        );
                                    }
                                    return x86_res::avx512::single::u32::add_assign_scalar_avx512(
                                        t.v4(),
                                        dst,
                                        c as u32,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        if SUB {
                                            return x86_res::avx2::single::u32::sub_assign_scalar_avx2(
                                                t,
                                                dst,
                                                c as u32,
                                                p as u32,
                                            );
                                        }
                                        return x86_res::avx2::single::u32::add_assign_scalar_avx2(
                                            t,
                                            dst,
                                            c as u32,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    if SUB {
                                        return x86_res::avx512::single::u64::sub_assign_scalar_avx512(
                                            t.v4(),
                                            dst,
                                            c,
                                            p,
                                        );
                                    }
                                    return x86_res::avx512::single::u64::add_assign_scalar_avx512(
                                        t.v4(),
                                        dst,
                                        c,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        if SUB {
                                            return x86_res::avx2::single::u64::sub_assign_scalar_avx2(
                                                t, dst, c, p,
                                            );
                                        }
                                        return x86_res::avx2::single::u64::add_assign_scalar_avx2(
                                            t, dst, c, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    if SUB {
                                        return arm_sve2_prime::mersenne31::sub_assign_scalar_sve2(
                                            t, dst, c as u32,
                                        );
                                    }
                                    return arm_sve2_prime::mersenne31::add_assign_scalar_sve2(
                                        t, dst, c as u32,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    if SUB {
                                        return arm_sve2_prime::goldilocks::sub_assign_scalar_sve2(
                                            t, dst, c,
                                        );
                                    }
                                    return arm_sve2_prime::goldilocks::add_assign_scalar_sve2(
                                        t, dst, c,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    if SUB {
                                        return arm_prime::mersenne31::sub_assign_scalar_neon(
                                            t, dst, c as u32,
                                        );
                                    }
                                    return arm_prime::mersenne31::add_assign_scalar_neon(
                                        t, dst, c as u32,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    if SUB {
                                        return arm_prime::goldilocks::sub_assign_scalar_neon(
                                            t, dst, c,
                                        );
                                    }
                                    return arm_prime::goldilocks::add_assign_scalar_neon(t, dst, c);
                                }
                                _ => {}
                            }
                        }
                    }
                    let delta = if SUB { neg_mod_u64(c, p) } else { c };
                    for d in dst.chunks_exact_mut(Self::BYTES) {
                        let a = prim_canon::<Self, S>(Self::load(d));
                        Self::store(d, add_mod_u64(a, delta, p));
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn mul_assign<S: PrimeSpec<Self>>(dst: &mut [u8], coeff: &Self::Prepared) {
                    if prim_is_one_prepared::<Self, S>(coeff.word) {
                        return;
                    }
                    if prim_is_zero_prepared::<Self, S>(coeff.word) {
                        dst.fill(0);
                        return;
                    }
                    let word = coeff.word;
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::mul_assign_avx512(t.v4(), dst, word as u32);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::mul_assign_avx2(t, dst, word as u32);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::mul_assign_sse42(t, dst, word as u32);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::mul_assign_avx512(t.v4(), dst, word);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::mul_assign_avx2(t, dst, word);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::mul_assign_sse42(t, dst, word);
                                    }
                                }
                            }
                            PrimeClass::Residue => {
                                match routing::single_row_backend(
                                    Self::BYTES,
                                    p,
                                    len,
                                    VectorOp::Assign,
                                ) {
                                    #[cfg(feature = "simd512")]
                                    ResidueStrategy::Avx512 => {
                                        if let Some(t) = proof.v4() {
                                            if Self::BITS == 8 {
                                                return x86_res::avx512::single::u8::mul_assign_avx512(
                                                    t,
                                                    dst,
                                                    (word & 0xFF) as u8,
                                                    p as u8,
                                                );
                                            }
                                            if Self::BITS == 32 {
                                                return x86_res::avx512::single::u32::mul_assign_avx512(
                                                    t,
                                                    dst,
                                                    (word & 0xFFFF_FFFF) as u32,
                                                    (word >> 32) as u32,
                                                    p as u32,
                                                );
                                            }
                                            if Self::BITS == 64 {
                                                return x86_res::avx512::single::u64::mul_assign_avx512(
                                                    t, dst, word, p,
                                                );
                                            }
                                        }
                                    }
                                    ResidueStrategy::Avx2 => {
                                        if let Some(t) = proof.v3() {
                                            if Self::BITS == 8 {
                                                return x86_res::avx2::single::u8::mul_assign_avx2(
                                                    t,
                                                    dst,
                                                    (word & 0xFF) as u8,
                                                    p as u8,
                                                );
                                            }
                                            if Self::BITS == 32 {
                                                return x86_res::avx2::single::u32::mul_assign_avx2(
                                                    t,
                                                    dst,
                                                    (word & 0xFFFF_FFFF) as u32,
                                                    (word >> 32) as u32,
                                                    p as u32,
                                                );
                                            }
                                            if Self::BITS == 64 {
                                                return x86_res::avx2::single::u64::mul_assign_avx2(
                                                    t, dst, word, p,
                                                );
                                            }
                                        }
                                    }
                                    ResidueStrategy::Scalar => {}
                                }
                            }
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::mul_assign_sve2(
                                        t,
                                        dst,
                                        word as u32,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::mul_assign_sve2(
                                        t, dst, word,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::mul_assign_neon(
                                        t,
                                        dst,
                                        word as u32,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::mul_assign_neon(t, dst, word);
                                }
                                _ => {}
                            }
                        }
                    }
                    for d in dst.chunks_exact_mut(Self::BYTES) {
                        let x = Self::load(d);
                        Self::store(d, prim_mul_prepared::<Self, S>(x, word));
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn mul_row<S: PrimeSpec<Self>, const ACC: bool>(
                    dst: &mut [u8],
                    coeff: &Self::Prepared,
                    src: &[u8],
                ) {
                    if prim_is_zero_prepared::<Self, S>(coeff.word) {
                        if !ACC {
                            dst.fill(0);
                        }
                        return;
                    }
                    if prim_is_one_prepared::<Self, S>(coeff.word) {
                        if ACC {
                            Self::add_assign::<S>(dst, src);
                        } else {
                            dst.copy_from_slice(src);
                        }
                        return;
                    }
                    let p = Self::modulus::<S>();
                    let word = coeff.word;
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        if ACC {
                                            return x86_m31::mul_add_avx512(
                                                t.v4(),
                                                dst,
                                                word as u32,
                                                src,
                                            );
                                        }
                                        return x86_m31::mul_into_avx512(
                                            t.v4(),
                                            dst,
                                            word as u32,
                                            src,
                                        );
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        if ACC {
                                            return x86_m31::mul_add_avx2(t, dst, word as u32, src);
                                        }
                                        return x86_m31::mul_into_avx2(t, dst, word as u32, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        if ACC {
                                            return x86_m31::mul_add_sse42(t, dst, word as u32, src);
                                        }
                                        return x86_m31::mul_into_sse42(t, dst, word as u32, src);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        if ACC {
                                            return x86_gld::mul_add_avx512(t.v4(), dst, word, src);
                                        }
                                        return x86_gld::mul_into_avx512(t.v4(), dst, word, src);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        if ACC {
                                            return x86_gld::mul_add_avx2(t, dst, word, src);
                                        }
                                        return x86_gld::mul_into_avx2(t, dst, word, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        if ACC {
                                            return x86_gld::mul_add_sse42(t, dst, word, src);
                                        }
                                        return x86_gld::mul_into_sse42(t, dst, word, src);
                                    }
                                }
                            }
                            PrimeClass::Residue => {
                                let op = if ACC { VectorOp::Add } else { VectorOp::Into };
                                match routing::single_row_backend(Self::BYTES, p, len, op) {
                                    #[cfg(feature = "simd512")]
                                    ResidueStrategy::Avx512 => {
                                        if let Some(t) = proof.v4() {
                                            if Self::BITS == 8 {
                                                let c = (word & 0xFF) as u8;
                                                let p8 = p as u8;
                                                if ACC {
                                                    return x86_res::avx512::single::u8::mul_add_avx512(
                                                        t, dst, src, c, p8,
                                                    );
                                                }
                                                return x86_res::avx512::single::u8::mul_into_avx512(
                                                    t, dst, src, c, p8,
                                                );
                                            }
                                            if Self::BITS == 32 {
                                                let c = (word & 0xFFFF_FFFF) as u32;
                                                let q = (word >> 32) as u32;
                                                let p32 = p as u32;
                                                if ACC {
                                                    return x86_res::avx512::single::u32::mul_add_avx512(
                                                        t, dst, src, c, q, p32,
                                                    );
                                                }
                                                return x86_res::avx512::single::u32::mul_into_avx512(
                                                    t, dst, src, c, q, p32,
                                                );
                                            }
                                            if Self::BITS == 64 {
                                                if ACC {
                                                    return x86_res::avx512::single::u64::mul_add_avx512(
                                                        t, dst, src, word, p,
                                                    );
                                                }
                                                return x86_res::avx512::single::u64::mul_into_avx512(
                                                    t, dst, src, word, p,
                                                );
                                            }
                                        }
                                    }
                                    ResidueStrategy::Avx2 => {
                                        if let Some(t) = proof.v3() {
                                            if Self::BITS == 8 {
                                                let c = (word & 0xFF) as u8;
                                                let p8 = p as u8;
                                                if ACC {
                                                    return x86_res::avx2::single::u8::mul_add_avx2(
                                                        t, dst, src, c, p8,
                                                    );
                                                }
                                                return x86_res::avx2::single::u8::mul_into_avx2(
                                                    t, dst, src, c, p8,
                                                );
                                            }
                                            if Self::BITS == 32 {
                                                let c = (word & 0xFFFF_FFFF) as u32;
                                                let q = (word >> 32) as u32;
                                                let p32 = p as u32;
                                                if ACC {
                                                    return x86_res::avx2::single::u32::mul_add_avx2(
                                                        t, dst, src, c, q, p32,
                                                    );
                                                }
                                                return x86_res::avx2::single::u32::mul_into_avx2(
                                                    t, dst, src, c, q, p32,
                                                );
                                            }
                                            if Self::BITS == 64 {
                                                if ACC {
                                                    return x86_res::avx2::single::u64::mul_add_avx2(
                                                        t, dst, src, word, p,
                                                    );
                                                }
                                                return x86_res::avx2::single::u64::mul_into_avx2(
                                                    t, dst, src, word, p,
                                                );
                                            }
                                        }
                                    }
                                    ResidueStrategy::Scalar => {}
                                }
                            }
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    if ACC {
                                        return arm_sve2_prime::mersenne31::mul_add_sve2(
                                            t,
                                            dst,
                                            word as u32,
                                            src,
                                        );
                                    }
                                    return arm_sve2_prime::mersenne31::mul_into_sve2(
                                        t,
                                        dst,
                                        word as u32,
                                        src,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    if ACC {
                                        return arm_sve2_prime::goldilocks::mul_add_sve2(
                                            t, dst, word, src,
                                        );
                                    }
                                    return arm_sve2_prime::goldilocks::mul_into_sve2(
                                        t, dst, word, src,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    if ACC {
                                        return arm_prime::mersenne31::mul_add_neon(
                                            t,
                                            dst,
                                            word as u32,
                                            src,
                                        );
                                    }
                                    return arm_prime::mersenne31::mul_into_neon(
                                        t,
                                        dst,
                                        word as u32,
                                        src,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    if ACC {
                                        return arm_prime::goldilocks::mul_add_neon(
                                            t, dst, word, src,
                                        );
                                    }
                                    return arm_prime::goldilocks::mul_into_neon(t, dst, word, src);
                                }
                                _ => {}
                            }
                        }
                    }
                    for (d, s) in dst
                        .chunks_exact_mut(Self::BYTES)
                        .zip(src.chunks_exact(Self::BYTES))
                    {
                        let prod = prim_mul_prepared::<Self, S>(Self::load(s), word);
                        let out = if ACC {
                            add_mod_u64(prim_canon::<Self, S>(Self::load(d)), prod, p)
                        } else {
                            prod
                        };
                        Self::store(d, out);
                    }
                }

                #[inline]
                fn scatter<S: PrimeSpec<Self>, const ACC: bool, C: Coeffs<Prime<S, Self>>>(
                    rows: &mut [u8],
                    row_len: usize,
                    coeffs: &C,
                    src: &[u8],
                ) where
                    Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
                {
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if row_len > 0 && coeffs.len() > 0 {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    let adapter = PrimeU32Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    return arm_sve2_prime::mersenne31::mul_scatter_sve2::<ACC>(
                                        t, rows, row_len, &adapter, src,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    let adapter = PrimeU64Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    return arm_sve2_prime::goldilocks::mul_scatter_sve2::<ACC>(
                                        t, rows, row_len, &adapter, src,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if row_len > 0 && coeffs.len() > 0 {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    let adapter = PrimeU32Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    return arm_prime::mersenne31::mul_scatter_neon::<ACC>(
                                        t, rows, row_len, &adapter, src,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    let adapter = PrimeU64Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    return arm_prime::goldilocks::mul_scatter_neon::<ACC>(
                                        t, rows, row_len, &adapter, src,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    for (j, row) in rows
                        .chunks_exact_mut(row_len)
                        .take(coeffs.len())
                        .enumerate()
                    {
                        if let Some(prep) = coeffs.prepared(j) {
                            Self::mul_row::<S, ACC>(row, prep, src);
                        } else {
                            let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                                RawDispatch,
                                coeffs.value(j),
                            );
                            Self::mul_row::<S, ACC>(row, &prep, src);
                        }
                    }
                }

                #[inline]
                fn gather<S: PrimeSpec<Self>, const ACC: bool, C: Coeffs<Prime<S, Self>>>(
                    dst: &mut [u8],
                    coeffs: &C,
                    srcs: &[&[u8]],
                ) where
                    Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
                {
                    if !ACC && coeffs.len() == 0 {
                        dst.fill(0);
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().v3() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    let adapter = PrimeU32Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    if ACC {
                                        x86_m31::mul_add_gather_avx2(t, dst, &adapter, srcs);
                                    } else {
                                        x86_m31::mul_into_gather_avx2(t, dst, &adapter, srcs);
                                    }
                                    return;
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    let adapter = PrimeU64Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    if ACC {
                                        x86_gld::mul_add_gather_avx2(t, dst, &adapter, srcs);
                                    } else {
                                        x86_gld::mul_into_gather_avx2(t, dst, &adapter, srcs);
                                    }
                                    return;
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    let adapter = PrimeU32Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    if ACC {
                                        return arm_sve2_prime::mersenne31::mul_add_gather_sve2(
                                            t, dst, &adapter, srcs,
                                        );
                                    }
                                    return arm_sve2_prime::mersenne31::mul_into_gather_sve2(
                                        t, dst, &adapter, srcs,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    let adapter = PrimeU64Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    if ACC {
                                        return arm_sve2_prime::goldilocks::mul_add_gather_sve2(
                                            t, dst, &adapter, srcs,
                                        );
                                    }
                                    return arm_sve2_prime::goldilocks::mul_into_gather_sve2(
                                        t, dst, &adapter, srcs,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    let adapter = PrimeU32Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    if ACC {
                                        return arm_prime::mersenne31::mul_add_gather_neon(
                                            t, dst, &adapter, srcs,
                                        );
                                    }
                                    return arm_prime::mersenne31::mul_into_gather_neon(
                                        t, dst, &adapter, srcs,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    let adapter = PrimeU64Coeffs {
                                        coeffs,
                                        _marker: core::marker::PhantomData,
                                    };
                                    if ACC {
                                        return arm_prime::goldilocks::mul_add_gather_neon(
                                            t, dst, &adapter, srcs,
                                        );
                                    }
                                    return arm_prime::goldilocks::mul_into_gather_neon(
                                        t, dst, &adapter, srcs,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    let start = if ACC {
                        0
                    } else {
                        if let Some(prep) = coeffs.prepared(0) {
                            Self::mul_row::<S, false>(dst, prep, srcs[0]);
                        } else {
                            let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                                RawDispatch,
                                coeffs.value(0),
                            );
                            Self::mul_row::<S, false>(dst, &prep, srcs[0]);
                        }
                        1
                    };
                    for (i, &src) in srcs.iter().enumerate().skip(start) {
                        if let Some(prep) = coeffs.prepared(i) {
                            Self::mul_row::<S, true>(dst, prep, src);
                        } else {
                            let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                                RawDispatch,
                                coeffs.value(i),
                            );
                            Self::mul_row::<S, true>(dst, &prep, src);
                        }
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn matrix<
                    S: PrimeSpec<Self>,
                    const ACC: bool,
                    M: Matrix<Prime<S, Self>>,
                    R: RowAddr,
                >(
                    dst: &mut [u8],
                    row_len: usize,
                    addr: &R,
                    matrix: &M,
                ) where
                    Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
                {
                    let nrows = addr.len();
                    let nsrcs = matrix.sources();
                    if nrows == 0 || row_len == 0 {
                        return;
                    }
                    if nsrcs == 0 {
                        if !ACC {
                            for j in 0..nrows {
                                let start = addr.row_start(j);
                                dst[start..start + row_len].fill(0);
                            }
                        }
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if Self::BITS == 32 {
                        let p = Self::modulus::<S>();
                        if classify(&[p]) == PrimeClass::Residue {
                            let k = ((1u128 << 32) / u128::from(p)) as u64;
                            let selected = routing::delayed_matrix_backend(
                                nrows, k, row_len, nsrcs, ACC,
                            );
                            if selected != ResidueStrategy::Scalar
                                && (!ACC || residue_matrix_all_rows_active::<Self, S, M>(nrows, matrix))
                            {
                                let terms = ResidueU32Matrix {
                                    matrix,
                                    _marker: core::marker::PhantomData,
                                };
                                let p32 = p as u32;
                                let proof = crate::kernel::proof();
                                match selected {
                                    #[cfg(feature = "simd512")]
                                    ResidueStrategy::Avx512 => {
                                        if let Some(t) = proof.v4() {
                                            if let Some(c_len) = addr.contiguous_row_len() {
                                                if ACC {
                                                    x86_res::avx512::matrix::mul_add_matrix_avx512_with(
                                                        t, dst, c_len, nrows, &terms, p32,
                                                    );
                                                } else {
                                                    x86_res::avx512::matrix::mul_into_matrix_avx512_with(
                                                        t, dst, c_len, nrows, &terms, p32,
                                                    );
                                                }
                                            } else {
                                                let offsets = AddrOffsets(addr);
                                                if ACC {
                                                    x86_res::avx512::matrix::mul_add_matrix_avx512_at(
                                                        t, dst, &offsets, row_len, &terms, p32,
                                                    );
                                                } else {
                                                    x86_res::avx512::matrix::mul_into_matrix_avx512_at(
                                                        t, dst, &offsets, row_len, &terms, p32,
                                                    );
                                                }
                                            }
                                            return;
                                        }
                                    }
                                    ResidueStrategy::Avx2 => {
                                        if let Some(t) = proof.v3() {
                                            if let Some(c_len) = addr.contiguous_row_len() {
                                                if ACC {
                                                    x86_res::avx2::matrix::mul_add_matrix_avx2_with(
                                                        t, dst, c_len, nrows, &terms, p32,
                                                    );
                                                } else {
                                                    x86_res::avx2::matrix::mul_into_matrix_avx2_with(
                                                        t, dst, c_len, nrows, &terms, p32,
                                                    );
                                                }
                                            } else {
                                                let offsets = AddrOffsets(addr);
                                                if ACC {
                                                    x86_res::avx2::matrix::mul_add_matrix_avx2_at(
                                                        t, dst, &offsets, row_len, &terms, p32,
                                                    );
                                                } else {
                                                    x86_res::avx2::matrix::mul_into_matrix_avx2_at(
                                                        t, dst, &offsets, row_len, &terms, p32,
                                                    );
                                                }
                                            }
                                            return;
                                        }
                                    }
                                    ResidueStrategy::Scalar => {}
                                }
                            }
                        }
                        if let Some(c_len) = addr.contiguous_row_len() {
                            if let Some(t) = crate::kernel::proof().v3() {
                                let terms = PrimeFoldMatrix {
                                    matrix,
                                    _marker: core::marker::PhantomData,
                                };
                                match classify(&[p]) {
                                    PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                        if ACC {
                                            x86_m31::mul_add_matrix_avx2(
                                                t, dst, c_len, nrows, &terms,
                                            );
                                        } else {
                                            x86_m31::mul_into_matrix_avx2(
                                                t, dst, c_len, nrows, &terms,
                                            );
                                        }
                                        return;
                                    }
                                    PrimeClass::Goldilocks if Self::BITS == 64 => {
                                        if ACC {
                                            x86_gld::mul_add_matrix_avx2(
                                                t, dst, c_len, nrows, &terms,
                                            );
                                        } else {
                                            x86_gld::mul_into_matrix_avx2(
                                                t, dst, c_len, nrows, &terms,
                                            );
                                        }
                                        return;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if let Some(t) = crate::kernel::proof().sve2() {
                        let p = Self::modulus::<S>();
                        let terms = PrimeFoldMatrix {
                            matrix,
                            _marker: core::marker::PhantomData,
                        };
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                if let Some(c_len) = addr.contiguous_row_len() {
                                    arm_sve2_prime::mersenne31::mul_matrix_sve2_with::<_, ACC>(
                                        t, dst, c_len, &terms,
                                    );
                                } else {
                                    let offsets = AddrOffsets(addr);
                                    arm_sve2_prime::mersenne31::mul_matrix_at_sve2_with::<_, _, ACC>(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                }
                                return;
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                if let Some(c_len) = addr.contiguous_row_len() {
                                    arm_sve2_prime::goldilocks::mul_matrix_sve2_with::<_, ACC>(
                                        t, dst, c_len, &terms,
                                    );
                                } else {
                                    let offsets = AddrOffsets(addr);
                                    arm_sve2_prime::goldilocks::mul_matrix_at_sve2_with::<_, _, ACC>(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                }
                                return;
                            }
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if let Some(t) = crate::kernel::proof().neon() {
                        let p = Self::modulus::<S>();
                        let terms = PrimeFoldMatrix {
                            matrix,
                            _marker: core::marker::PhantomData,
                        };
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                if let Some(c_len) = addr.contiguous_row_len() {
                                    arm_prime::mersenne31::mul_matrix_neon_with::<_, ACC>(
                                        t, dst, c_len, &terms,
                                    );
                                } else {
                                    let offsets = AddrOffsets(addr);
                                    arm_prime::mersenne31::mul_matrix_at_neon_with::<_, _, ACC>(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                }
                                return;
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                if let Some(c_len) = addr.contiguous_row_len() {
                                    arm_prime::goldilocks::mul_matrix_neon_with::<_, ACC>(
                                        t, dst, c_len, &terms,
                                    );
                                } else {
                                    let offsets = AddrOffsets(addr);
                                    arm_prime::goldilocks::mul_matrix_at_neon_with::<_, _, ACC>(
                                        t, dst, &offsets, row_len, &terms,
                                    );
                                }
                                return;
                            }
                            _ => {}
                        }
                    }
                    if !ACC {
                        let src0 = matrix.source_bytes(0);
                        for j in 0..nrows {
                            let start = addr.row_start(j);
                            let row = &mut dst[start..start + row_len];
                            if let Some(prep) = matrix.coeff_prepared(0, j) {
                                Self::mul_row::<S, false>(row, prep, src0);
                            } else {
                                let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                                    RawDispatch,
                                    matrix.coeff_value(0, j),
                                );
                                Self::mul_row::<S, false>(row, &prep, src0);
                            }
                        }
                    }
                    for s in usize::from(!ACC)..nsrcs {
                        let src = matrix.source_bytes(s);
                        for j in 0..nrows {
                            let start = addr.row_start(j);
                            let row = &mut dst[start..start + row_len];
                            if let Some(prep) = matrix.coeff_prepared(s, j) {
                                Self::mul_row::<S, true>(row, prep, src);
                            } else {
                                let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                                    RawDispatch,
                                    matrix.coeff_value(s, j),
                                );
                                Self::mul_row::<S, true>(row, &prep, src);
                            }
                        }
                    }
                }

                #[inline]
                #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<S: PrimeSpec<Self>, const ACC: bool>(
                    dsts: &mut [&mut [u8]],
                    coeffs: &[Self::Prepared],
                    srcs: &[&[u8]],
                ) where
                    Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
                {
                    if dsts.is_empty() || dsts[0].is_empty() {
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if let Some(t) = crate::kernel::proof().v3() {
                        let p = Self::modulus::<S>();
                        let terms = PrimeFoldRowsMatrix {
                            coeffs,
                            nrows: dsts.len(),
                            srcs,
                        };
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                if ACC {
                                    x86_m31::mul_add_matrix_rows_avx2(t, dsts, &terms);
                                } else {
                                    x86_m31::mul_into_matrix_rows_avx2(t, dsts, &terms);
                                }
                                return;
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                if ACC {
                                    x86_gld::mul_add_matrix_rows_avx2(t, dsts, &terms);
                                } else {
                                    x86_gld::mul_into_matrix_rows_avx2(t, dsts, &terms);
                                }
                                return;
                            }
                            _ => {}
                        }
                    }
                    crate::kernel::fallback::matrix_rows_plan::<Prime<S, Self>, ACC>(
                        dsts, coeffs, srcs,
                    );
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn mul_elementwise_into<S: PrimeSpec<Self>>(dst: &mut [u8], a: &[u8], b: &[u8]) {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::mul_elementwise_avx512(t.v4(), dst, a, b);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::mul_elementwise_avx2(t, dst, a, b);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::mul_elementwise_sse42(t, dst, a, b);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::mul_elementwise_avx512(t.v4(), dst, a, b);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::mul_elementwise_avx2(t, dst, a, b);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::mul_elementwise_sse42(t, dst, a, b);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::mul_elementwise_avx512(
                                        t.v4(),
                                        dst,
                                        a,
                                        b,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::mul_elementwise_avx2(
                                            t,
                                            dst,
                                            a,
                                            b,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => {
                                match routing::single_row_backend(
                                    Self::BYTES,
                                    p,
                                    len,
                                    VectorOp::Elementwise,
                                ) {
                                    #[cfg(feature = "simd512")]
                                    ResidueStrategy::Avx512 => {
                                        if let Some(t) = proof.v4() {
                                            return x86_res::avx512::single::u32::mul_elementwise_avx512(
                                                t,
                                                dst,
                                                a,
                                                b,
                                                x86_res::U32Params::new(p as u32),
                                            );
                                        }
                                    }
                                    ResidueStrategy::Avx2 => {
                                        if let Some(t) = proof.v3() {
                                            return x86_res::avx2::single::u32::mul_elementwise_avx2(
                                                t,
                                                dst,
                                                a,
                                                b,
                                                x86_res::U32Params::new(p as u32),
                                            );
                                        }
                                    }
                                    ResidueStrategy::Scalar => {}
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::mul_elementwise_avx512(
                                        t.v4(),
                                        dst,
                                        a,
                                        b,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::mul_elementwise_avx2(
                                            t, dst, a, b, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::mul_elementwise_sve2(
                                        t, dst, a, b,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::mul_elementwise_sve2(
                                        t, dst, a, b,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::mul_elementwise_neon(
                                        t, dst, a, b,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::mul_elementwise_neon(
                                        t, dst, a, b,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    for ((d, x), y) in dst
                        .chunks_exact_mut(Self::BYTES)
                        .zip(a.chunks_exact(Self::BYTES))
                        .zip(b.chunks_exact(Self::BYTES))
                    {
                        Self::store(d, prim_mul_elem::<Self, S>(Self::load(x), Self::load(y)));
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn mul_elementwise_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]) {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::mul_elementwise_assign_avx512(
                                            t.v4(),
                                            dst,
                                            src,
                                        );
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::mul_elementwise_assign_avx2(t, dst, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::mul_elementwise_assign_sse42(t, dst, src);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::mul_elementwise_assign_avx512(
                                            t.v4(),
                                            dst,
                                            src,
                                        );
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::mul_elementwise_assign_avx2(t, dst, src);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::mul_elementwise_assign_sse42(t, dst, src);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::mul_elementwise_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::mul_elementwise_assign_avx2(
                                            t,
                                            dst,
                                            src,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => {
                                match routing::single_row_backend(
                                    Self::BYTES,
                                    p,
                                    len,
                                    VectorOp::ElementwiseAssign,
                                ) {
                                    #[cfg(feature = "simd512")]
                                    ResidueStrategy::Avx512 => {
                                        if let Some(t) = proof.v4() {
                                            return x86_res::avx512::single::u32::mul_elementwise_assign_avx512(
                                                t,
                                                dst,
                                                src,
                                                x86_res::U32Params::new(p as u32),
                                            );
                                        }
                                    }
                                    ResidueStrategy::Avx2 => {
                                        if let Some(t) = proof.v3() {
                                            return x86_res::avx2::single::u32::mul_elementwise_assign_avx2(
                                                t,
                                                dst,
                                                src,
                                                x86_res::U32Params::new(p as u32),
                                            );
                                        }
                                    }
                                    ResidueStrategy::Scalar => {}
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::mul_elementwise_assign_avx512(
                                        t.v4(),
                                        dst,
                                        src,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::mul_elementwise_assign_avx2(
                                            t, dst, src, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::mul_elementwise_assign_sve2(
                                        t, dst, src,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::mul_elementwise_assign_sve2(
                                        t, dst, src,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::mul_elementwise_assign_neon(
                                        t, dst, src,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::mul_elementwise_assign_neon(
                                        t, dst, src,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    for (d, s) in dst
                        .chunks_exact_mut(Self::BYTES)
                        .zip(src.chunks_exact(Self::BYTES))
                    {
                        Self::store(d, prim_mul_elem::<Self, S>(Self::load(d), Self::load(s)));
                    }
                }

                #[inline]
                fn butterfly_assign<S: PrimeSpec<Self>>(
                    low: &mut [u8],
                    high: &mut [u8],
                    dir: ButterflyDir,
                    twiddle: &Self::Prepared,
                ) {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if x86_butterfly_assign::<Self, S>(low, high, dir, twiddle.word) {
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if aarch64_butterfly_assign::<Self, S>(low, high, dir, twiddle.word) {
                        return;
                    }
                    let p = Self::modulus::<S>();
                    if prim_is_zero_prepared::<Self, S>(twiddle.word) {
                        for (l, h) in low
                            .chunks_exact_mut(Self::BYTES)
                            .zip(high.chunks_exact_mut(Self::BYTES))
                        {
                            let u = prim_canon::<Self, S>(Self::load(l));
                            let v = prim_canon::<Self, S>(Self::load(h));
                            let (u_out, v_out) = match dir {
                                ButterflyDir::Dit => (u, u),
                                ButterflyDir::Dif => (add_mod_u64(u, v, p), 0),
                                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                                    (u, add_mod_u64(u, v, p))
                                }
                            };
                            Self::store(l, u_out);
                            Self::store(h, v_out);
                        }
                        return;
                    }
                    if prim_is_one_prepared::<Self, S>(twiddle.word) {
                        for (l, h) in low
                            .chunks_exact_mut(Self::BYTES)
                            .zip(high.chunks_exact_mut(Self::BYTES))
                        {
                            let u = prim_canon::<Self, S>(Self::load(l));
                            let v = prim_canon::<Self, S>(Self::load(h));
                            let (u_out, v_out) = match dir {
                                ButterflyDir::Dit | ButterflyDir::Dif => {
                                    (add_mod_u64(u, v, p), sub_mod_u64(u, v, p))
                                }
                                ButterflyDir::AdditiveForward => {
                                    let lo = add_mod_u64(u, v, p);
                                    (lo, add_mod_u64(v, lo, p))
                                }
                                ButterflyDir::AdditiveInverse => {
                                    let hi = add_mod_u64(v, u, p);
                                    (add_mod_u64(u, hi, p), hi)
                                }
                            };
                            Self::store(l, u_out);
                            Self::store(h, v_out);
                        }
                        return;
                    }
                    let word = twiddle.word;
                    for (l, h) in low
                        .chunks_exact_mut(Self::BYTES)
                        .zip(high.chunks_exact_mut(Self::BYTES))
                    {
                        let u = prim_canon::<Self, S>(Self::load(l));
                        let v_raw = Self::load(h);
                        let (u_out, v_out) = match dir {
                            ButterflyDir::Dit => {
                                let tv = prim_mul_prepared::<Self, S>(v_raw, word);
                                (add_mod_u64(u, tv, p), sub_mod_u64(u, tv, p))
                            }
                            ButterflyDir::Dif => {
                                let v = prim_canon::<Self, S>(v_raw);
                                let diff = sub_mod_u64(u, v, p);
                                (add_mod_u64(u, v, p), prim_mul_prepared::<Self, S>(diff, word))
                            }
                            ButterflyDir::AdditiveForward => {
                                let v = prim_canon::<Self, S>(v_raw);
                                let tv = prim_mul_prepared::<Self, S>(v, word);
                                let lo = add_mod_u64(u, tv, p);
                                (lo, add_mod_u64(v, lo, p))
                            }
                            ButterflyDir::AdditiveInverse => {
                                let v = prim_canon::<Self, S>(v_raw);
                                let hi = add_mod_u64(v, u, p);
                                let thi = prim_mul_prepared::<Self, S>(hi, word);
                                (add_mod_u64(u, thi, p), hi)
                            }
                        };
                        Self::store(l, u_out);
                        Self::store(h, v_out);
                    }
                }

                #[inline]
                fn butterfly_rows_assign<S: PrimeSpec<Self>, C: Coeffs<Prime<S, Self>>>(
                    low: &mut [u8],
                    high: &mut [u8],
                    row_len: usize,
                    dir: Radix2Dir,
                    twiddles: &C,
                ) where
                    Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
                {
                    if low.is_empty() || row_len == 0 {
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if x86_butterfly_rows::<Self, S, C>(low, high, row_len, dir, twiddles) {
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if aarch64_butterfly_rows::<Self, S, C>(low, high, row_len, dir, twiddles) {
                        return;
                    }
                    let bdir = match dir {
                        Radix2Dir::Dit => ButterflyDir::Dit,
                        Radix2Dir::Dif => ButterflyDir::Dif,
                    };
                    for (j, (lo_row, hi_row)) in low
                        .chunks_exact_mut(row_len)
                        .zip(high.chunks_exact_mut(row_len))
                        .enumerate()
                    {
                        if let Some(prep) = twiddles.prepared(j) {
                            Self::butterfly_assign::<S>(lo_row, hi_row, bdir, prep);
                        } else {
                            let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                                RawDispatch,
                                twiddles.value(j),
                            );
                            Self::butterfly_assign::<S>(lo_row, hi_row, bdir, &prep);
                        }
                    }
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn is_zero<S: PrimeSpec<Self>>(row: &[u8]) -> bool {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let len = row.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::is_zero_avx512(t.v4(), row);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::is_zero_avx2(t, row);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::is_zero_sse42(t, row);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::is_zero_avx512(t.v4(), row);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::is_zero_avx2(t, row);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::is_zero_sse42(t, row);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::is_zero_avx512(
                                        t.v4(),
                                        row,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::is_zero_avx2(
                                            t,
                                            row,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u32::is_zero_avx512(
                                        t.v4(),
                                        row,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u32::is_zero_avx2(
                                            t,
                                            row,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::is_zero_avx512(
                                        t.v4(),
                                        row,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::is_zero_avx2(
                                            t, row, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !row.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::is_zero_sve2(t, row);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::is_zero_sve2(t, row);
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !row.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::is_zero_neon(t, row);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::is_zero_neon(t, row);
                                }
                                _ => {}
                            }
                        }
                    }
                    row.chunks_exact(Self::BYTES)
                        .all(|lane| prim_canon::<Self, S>(Self::load(lane)) == 0)
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn is_equal<S: PrimeSpec<Self>>(left: &[u8], right: &[u8]) -> bool {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let len = left.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::is_equal_avx512(t.v4(), left, right);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::is_equal_avx2(t, left, right);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::is_equal_sse42(t, left, right);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::is_equal_avx512(t.v4(), left, right);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::is_equal_avx2(t, left, right);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::is_equal_sse42(t, left, right);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::is_equal_avx512(
                                        t.v4(),
                                        left,
                                        right,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::is_equal_avx2(
                                            t,
                                            left,
                                            right,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u32::is_equal_avx512(
                                        t.v4(),
                                        left,
                                        right,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u32::is_equal_avx2(
                                            t,
                                            left,
                                            right,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::is_equal_avx512(
                                        t.v4(),
                                        left,
                                        right,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::is_equal_avx2(
                                            t, left, right, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !left.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::is_equal_sve2(t, left, right);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::is_equal_sve2(t, left, right);
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !left.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::is_equal_neon(t, left, right);
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::is_equal_neon(t, left, right);
                                }
                                _ => {}
                            }
                        }
                    }
                    left.chunks_exact(Self::BYTES)
                        .zip(right.chunks_exact(Self::BYTES))
                        .all(|(a, b)| {
                            prim_canon::<Self, S>(Self::load(a))
                                == prim_canon::<Self, S>(Self::load(b))
                        })
                }

                #[inline]
                #[allow(clippy::cast_possible_truncation)]
                fn canonicalize_assign<S: PrimeSpec<Self>>(dst: &mut [u8]) {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let p = Self::modulus::<S>();
                        let len = dst.len();
                        let proof = crate::kernel::proof();
                        match classify(&[p]) {
                            PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_m31::canonicalize_assign_avx512(t.v4(), dst);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_m31::canonicalize_assign_avx2(t, dst);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_m31::canonicalize_assign_sse42(t, dst);
                                    }
                                }
                            }
                            PrimeClass::Goldilocks if Self::BITS == 64 => {
                                #[cfg(feature = "simd512")]
                                if let Proof::V4x(t) = proof {
                                    if len >= 64 {
                                        return x86_gld::canonicalize_assign_avx512(t.v4(), dst);
                                    }
                                }
                                if len >= 32 {
                                    if let Some(t) = proof.v3() {
                                        return x86_gld::canonicalize_assign_avx2(t, dst);
                                    }
                                }
                                if len >= 16 {
                                    if let Some(t) = proof.v2() {
                                        return x86_gld::canonicalize_assign_sse42(t, dst);
                                    }
                                }
                            }
                            PrimeClass::Residue if Self::BITS == 8 && p <= 127 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u8::canonicalize_assign_avx512(
                                        t.v4(),
                                        dst,
                                        p as u8,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u8::canonicalize_assign_avx2(
                                            t,
                                            dst,
                                            p as u8,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 32 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u32::canonicalize_assign_avx512(
                                        t.v4(),
                                        dst,
                                        p as u32,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u32::canonicalize_assign_avx2(
                                            t,
                                            dst,
                                            p as u32,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            PrimeClass::Residue if Self::BITS == 64 && p % 2 == 1 => match proof {
                                #[cfg(feature = "simd512")]
                                Proof::V4x(t) if len >= 64 => {
                                    return x86_res::avx512::single::u64::canonicalize_assign_avx512(
                                        t.v4(),
                                        dst,
                                        p,
                                    );
                                }
                                _ if len >= 32 => {
                                    if let Some(t) = proof.v3() {
                                        return x86_res::avx2::single::u64::canonicalize_assign_avx2(
                                            t, dst, p,
                                        );
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().sve2() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_sve2_prime::mersenne31::canonicalize_assign_sve2(
                                        t, dst,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_sve2_prime::goldilocks::canonicalize_assign_sve2(
                                        t, dst,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if !dst.is_empty() {
                        if let Some(t) = crate::kernel::proof().neon() {
                            let p = Self::modulus::<S>();
                            match classify(&[p]) {
                                PrimeClass::Mersenne31 if Self::BITS == 32 => {
                                    return arm_prime::mersenne31::canonicalize_assign_neon(
                                        t, dst,
                                    );
                                }
                                PrimeClass::Goldilocks if Self::BITS == 64 => {
                                    return arm_prime::goldilocks::canonicalize_assign_neon(
                                        t, dst,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    for lane in dst.chunks_exact_mut(Self::BYTES) {
                        let v = prim_canon::<Self, S>(Self::load(lane));
                        Self::store(lane, v);
                    }
                }
            }
        )+
    };
}

impl_prim_prime_word!(u8, u16, u32, u64);

// ---------------------------------------------------------------------------
// Wide prime helpers (`Uint<2>` fast 128-bit Montgomery + `L >= 3` CIOS)
// ---------------------------------------------------------------------------

#[inline]
fn load_limbs<const L: usize>(bytes: &[u8]) -> [u64; L] {
    let mut out = [0u64; L];
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *slot = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    out
}

#[inline]
fn store_limbs<const L: usize>(bytes: &mut [u8], limbs: &[u64; L]) {
    for (chunk, &w) in bytes.chunks_exact_mut(8).zip(limbs.iter()) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
}

#[inline]
fn load_u128(bytes: &[u8]) -> u128 {
    u128::from_le_bytes(bytes.try_into().unwrap())
}

#[inline]
fn store_u128(bytes: &mut [u8], v: u128) {
    bytes.copy_from_slice(&v.to_le_bytes());
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn u128_to_2limbs(x: u128) -> [u64; 2] {
    [x as u64, (x >> 64) as u64]
}

#[inline]
#[allow(clippy::cast_lossless)]
const fn limbs2_to_u128(l: [u64; 2]) -> u128 {
    (l[0] as u128) | ((l[1] as u128) << 64)
}

#[inline]
const fn add_mod_u128(a: u128, b: u128, p: u128) -> u128 {
    let (sum, carry) = a.overflowing_add(b);
    if carry || sum >= p {
        sum.wrapping_sub(p)
    } else {
        sum
    }
}

#[inline]
const fn sub_mod_u128(a: u128, b: u128, p: u128) -> u128 {
    if a >= b { a - b } else { p - (b - a) }
}

/// Dedicated 2-limb (128-bit) CIOS Montgomery multiplication `(a * b * R^{-1}) mod p`.
///
/// Valid for ANY unreduced `a < 2^128` and canonical `b < p`; always returns canonical `< p`.
#[inline]
fn mont_mul_u128(lhs: [u64; 2], rhs: [u64; 2], modulus: [u64; 2], n0: u64) -> [u64; 2] {
    let mut t0 = 0u64;
    let mut t1 = 0u64;
    let mut t2 = 0u64;

    // Round 0
    let (lo, carry) = mac(t0, lhs[0], rhs[0], 0);
    t0 = lo;
    let (lo, carry) = mac(t1, lhs[0], rhs[1], carry);
    t1 = lo;
    let (s2, t3) = adc(t2, carry, false);
    t2 = s2;

    let mont_factor = t0.wrapping_mul(n0);
    let (_, carry) = mac(t0, mont_factor, modulus[0], 0);
    let (lo, carry) = mac(t1, mont_factor, modulus[1], carry);
    t0 = lo;
    let (s1, c_hi) = adc(t2, carry, false);
    t1 = s1;
    t2 = u64::from(t3) + u64::from(c_hi);

    // Round 1
    let (lo, carry) = mac(t0, lhs[1], rhs[0], 0);
    t0 = lo;
    let (lo, carry) = mac(t1, lhs[1], rhs[1], carry);
    t1 = lo;
    let (s2, t3) = adc(t2, carry, false);
    t2 = s2;

    let mont_factor = t0.wrapping_mul(n0);
    let (_, carry) = mac(t0, mont_factor, modulus[0], 0);
    let (lo, carry) = mac(t1, mont_factor, modulus[1], carry);
    t0 = lo;
    let (s1, c_hi) = adc(t2, carry, false);
    t1 = s1;
    t2 = u64::from(t3) + u64::from(c_hi);

    let out = [t0, t1];
    if t2 != 0 || !matches!(cmp_limbs(&out, &modulus), Ordering::Less) {
        sub_with_borrow(out, modulus, false).0
    } else {
        out
    }
}

/// Fixed-limb (`L >= 3`) CIOS Montgomery multiplication `(a * b * R^{-1}) mod p`.
///
/// Valid for ANY unreduced `a < 2^(64*L)` and canonical `b < p`; always returns canonical `< p`.
#[inline]
#[allow(clippy::many_single_char_names)]
fn mont_mul_limbs<const L: usize>(a: &[u64; L], b: &[u64; L], p: &[u64; L], n0: u64) -> [u64; L] {
    if L == 2 {
        let res = mont_mul_u128([a[0], a[1]], [b[0], b[1]], [p[0], p[1]], n0);
        let mut out = [0u64; L];
        out[0] = res[0];
        out[1] = res[1];
        return out;
    }
    let mut t = [0u64; L];
    let mut t_top = 0u64;
    for &ai in a {
        let mut c = 0u64;
        for j in 0..L {
            let (lo, hi) = mac(t[j], ai, b[j], c);
            t[j] = lo;
            c = hi;
        }
        let (s_top, s_hi) = adc(t_top, c, false);
        t_top = s_top;

        let m = t[0].wrapping_mul(n0);
        let (_, mut c2) = mac(t[0], m, p[0], 0);
        for k in 1..L {
            let (lo, hi) = mac(t[k], m, p[k], c2);
            t[k - 1] = lo;
            c2 = hi;
        }
        let (last_lo, c_last) = adc(t_top, c2, false);
        t[L - 1] = last_lo;
        t_top = u64::from(s_hi) + u64::from(c_last);
    }
    if t_top != 0 || !matches!(cmp_limbs(&t, p), Ordering::Less) {
        sub_with_borrow(t, *p, false).0
    } else {
        t
    }
}

#[inline]
fn mont_reduce_limbs<const L: usize>(mut t: [u64; L], p: &[u64; L], n0: u64) -> [u64; L] {
    for _ in 0..L {
        let m = t[0].wrapping_mul(n0);
        let (_, mut c) = mac(t[0], m, p[0], 0);
        for j in 1..L {
            let (lo, hi) = mac(t[j], m, p[j], c);
            t[j - 1] = lo;
            c = hi;
        }
        t[L - 1] = c;
    }
    if matches!(cmp_limbs(&t, p), Ordering::Less) {
        t
    } else {
        sub_with_borrow(t, *p, false).0
    }
}

#[inline]
fn canon_u128(x: u128, p_u128: u128, p: [u64; 2], r: [u64; 2], n0: u64) -> u128 {
    if x < p_u128 {
        x
    } else {
        limbs2_to_u128(mont_mul_u128(u128_to_2limbs(x), r, p, n0))
    }
}

#[inline]
fn canon_limbs<const L: usize>(x: [u64; L], p: &[u64; L], r: &[u64; L], n0: u64) -> [u64; L] {
    if matches!(cmp_limbs(&x, p), Ordering::Less) {
        x
    } else {
        mont_mul_limbs(&x, r, p, n0)
    }
}

#[inline]
fn add_mod_limbs<const L: usize>(a: [u64; L], b: [u64; L], p: &[u64; L]) -> [u64; L] {
    let (sum, carry) = add_with_carry(a, b, false);
    if carry || !matches!(cmp_limbs(&sum, p), Ordering::Less) {
        sub_with_borrow(sum, *p, false).0
    } else {
        sum
    }
}

#[inline]
fn sub_mod_limbs<const L: usize>(a: [u64; L], b: [u64; L], p: &[u64; L]) -> [u64; L] {
    let (diff, borrow) = sub_with_borrow(a, b, false);
    if borrow {
        add_with_carry(diff, *p, false).0
    } else {
        diff
    }
}

#[inline]
fn neg_mod_limbs<const L: usize>(a: [u64; L], p: &[u64; L]) -> [u64; L] {
    if a.iter().all(|&w| w == 0) {
        [0u64; L]
    } else {
        sub_with_borrow(*p, a, false).0
    }
}

#[inline]
fn wide_is_zero<const L: usize>(limbs: &[u64; L]) -> bool {
    limbs.iter().all(|&w| w == 0)
}

#[inline]
fn wide_is_one<const L: usize>(mont: &[u64; L], r: &[u64; L]) -> bool {
    mont == r
}

#[inline]
fn wide_butterfly_u128<S: PrimeSpec<Uint<L>>, const L: usize>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: &WidePrimePrepared<L>,
) {
    let p = S::MODULUS.to_limbs();
    let r = S::MONT_R.to_limbs();
    let n0 = S::MONT_N0;
    let p2 = [p[0], p[1]];
    let r2 = [r[0], r[1]];
    let pu = limbs2_to_u128(p2);
    let w2 = [twiddle.mont[0], twiddle.mont[1]];
    if wide_is_zero(&twiddle.mont) {
        for (l, h) in low.chunks_exact_mut(16).zip(high.chunks_exact_mut(16)) {
            let u = canon_u128(load_u128(l), pu, p2, r2, n0);
            let v = canon_u128(load_u128(h), pu, p2, r2, n0);
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_mod_u128(u, v, pu), 0),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    (u, add_mod_u128(u, v, pu))
                }
            };
            store_u128(l, u_out);
            store_u128(h, v_out);
        }
        return;
    }
    if wide_is_one(&twiddle.mont, &r) {
        for (l, h) in low.chunks_exact_mut(16).zip(high.chunks_exact_mut(16)) {
            let u = canon_u128(load_u128(l), pu, p2, r2, n0);
            let v = canon_u128(load_u128(h), pu, p2, r2, n0);
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => {
                    (add_mod_u128(u, v, pu), sub_mod_u128(u, v, pu))
                }
                ButterflyDir::AdditiveForward => {
                    let lo = add_mod_u128(u, v, pu);
                    (lo, add_mod_u128(v, lo, pu))
                }
                ButterflyDir::AdditiveInverse => {
                    let hi = add_mod_u128(v, u, pu);
                    (add_mod_u128(u, hi, pu), hi)
                }
            };
            store_u128(l, u_out);
            store_u128(h, v_out);
        }
        return;
    }
    for (l, h) in low.chunks_exact_mut(16).zip(high.chunks_exact_mut(16)) {
        let u = canon_u128(load_u128(l), pu, p2, r2, n0);
        let v_raw = load_u128(h);
        let (u_out, v_out) = match dir {
            ButterflyDir::Dit => {
                let tv = limbs2_to_u128(mont_mul_u128(u128_to_2limbs(v_raw), w2, p2, n0));
                (add_mod_u128(u, tv, pu), sub_mod_u128(u, tv, pu))
            }
            ButterflyDir::Dif => {
                let v = canon_u128(v_raw, pu, p2, r2, n0);
                let diff = sub_mod_u128(u, v, pu);
                let prod = limbs2_to_u128(mont_mul_u128(u128_to_2limbs(diff), w2, p2, n0));
                (add_mod_u128(u, v, pu), prod)
            }
            ButterflyDir::AdditiveForward => {
                let v = canon_u128(v_raw, pu, p2, r2, n0);
                let tv = limbs2_to_u128(mont_mul_u128(u128_to_2limbs(v), w2, p2, n0));
                let lo = add_mod_u128(u, tv, pu);
                (lo, add_mod_u128(v, lo, pu))
            }
            ButterflyDir::AdditiveInverse => {
                let v = canon_u128(v_raw, pu, p2, r2, n0);
                let hi = add_mod_u128(v, u, pu);
                let thi = limbs2_to_u128(mont_mul_u128(u128_to_2limbs(hi), w2, p2, n0));
                (add_mod_u128(u, thi, pu), hi)
            }
        };
        store_u128(l, u_out);
        store_u128(h, v_out);
    }
}

#[inline]
fn wide_butterfly_limbs<S: PrimeSpec<Uint<L>>, const L: usize>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: &WidePrimePrepared<L>,
) {
    let p = S::MODULUS.to_limbs();
    let r = S::MONT_R.to_limbs();
    let n0 = S::MONT_N0;
    let lane_bytes = L * 8;
    if wide_is_zero(&twiddle.mont) {
        for (l, h) in low
            .chunks_exact_mut(lane_bytes)
            .zip(high.chunks_exact_mut(lane_bytes))
        {
            let u = canon_limbs(load_limbs::<L>(l), &p, &r, n0);
            let v = canon_limbs(load_limbs::<L>(h), &p, &r, n0);
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_mod_limbs(u, v, &p), [0u64; L]),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    (u, add_mod_limbs(u, v, &p))
                }
            };
            store_limbs(l, &u_out);
            store_limbs(h, &v_out);
        }
        return;
    }
    if wide_is_one(&twiddle.mont, &r) {
        for (l, h) in low
            .chunks_exact_mut(lane_bytes)
            .zip(high.chunks_exact_mut(lane_bytes))
        {
            let u = canon_limbs(load_limbs::<L>(l), &p, &r, n0);
            let v = canon_limbs(load_limbs::<L>(h), &p, &r, n0);
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => {
                    (add_mod_limbs(u, v, &p), sub_mod_limbs(u, v, &p))
                }
                ButterflyDir::AdditiveForward => {
                    let lo = add_mod_limbs(u, v, &p);
                    (lo, add_mod_limbs(v, lo, &p))
                }
                ButterflyDir::AdditiveInverse => {
                    let hi = add_mod_limbs(v, u, &p);
                    (add_mod_limbs(u, hi, &p), hi)
                }
            };
            store_limbs(l, &u_out);
            store_limbs(h, &v_out);
        }
        return;
    }
    for (l, h) in low
        .chunks_exact_mut(lane_bytes)
        .zip(high.chunks_exact_mut(lane_bytes))
    {
        let u = canon_limbs(load_limbs::<L>(l), &p, &r, n0);
        let v_raw = load_limbs::<L>(h);
        let (u_out, v_out) = match dir {
            ButterflyDir::Dit => {
                let tv = mont_mul_limbs(&v_raw, &twiddle.mont, &p, n0);
                (add_mod_limbs(u, tv, &p), sub_mod_limbs(u, tv, &p))
            }
            ButterflyDir::Dif => {
                let v = canon_limbs(v_raw, &p, &r, n0);
                let diff = sub_mod_limbs(u, v, &p);
                let prod = mont_mul_limbs(&diff, &twiddle.mont, &p, n0);
                (add_mod_limbs(u, v, &p), prod)
            }
            ButterflyDir::AdditiveForward => {
                let v = canon_limbs(v_raw, &p, &r, n0);
                let tv = mont_mul_limbs(&v, &twiddle.mont, &p, n0);
                let lo = add_mod_limbs(u, tv, &p);
                (lo, add_mod_limbs(v, lo, &p))
            }
            ButterflyDir::AdditiveInverse => {
                let v = canon_limbs(v_raw, &p, &r, n0);
                let hi = add_mod_limbs(v, u, &p);
                let thi = mont_mul_limbs(&hi, &twiddle.mont, &p, n0);
                (add_mod_limbs(u, thi, &p), hi)
            }
        };
        store_limbs(l, &u_out);
        store_limbs(h, &v_out);
    }
}

impl<const L: usize> sealed::Sealed for Uint<L> {}

impl<const L: usize> PrimeWord for Uint<L> {
    type Prepared = WidePrimePrepared<L>;

    #[inline]
    fn prepare<S: PrimeSpec<Self>>(storage: Self) -> Self::Prepared {
        WidePrimePrepared {
            mont: storage.to_limbs(),
        }
    }

    #[inline]
    fn prepared_coeff<S: PrimeSpec<Self>>(prepared: &Self::Prepared) -> Self {
        Uint::from_limbs(prepared.mont)
    }

    #[inline]
    fn backend<S: PrimeSpec<Self>>() -> Backend {
        Backend::Scalar
    }

    #[inline]
    fn add_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]) {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            for (d, s) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
                let a = canon_u128(load_u128(d), pu, p2, r2, n0);
                let b = canon_u128(load_u128(s), pu, p2, r2, n0);
                store_u128(d, add_mod_u128(a, b, pu));
            }
            return;
        }
        let lane_bytes = L * 8;
        for (d, s) in dst
            .chunks_exact_mut(lane_bytes)
            .zip(src.chunks_exact(lane_bytes))
        {
            let a = canon_limbs(load_limbs::<L>(d), &p, &r, n0);
            let b = canon_limbs(load_limbs::<L>(s), &p, &r, n0);
            store_limbs(d, &add_mod_limbs(a, b, &p));
        }
    }

    #[inline]
    fn sub_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]) {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            for (d, s) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
                let a = canon_u128(load_u128(d), pu, p2, r2, n0);
                let b = canon_u128(load_u128(s), pu, p2, r2, n0);
                store_u128(d, sub_mod_u128(a, b, pu));
            }
            return;
        }
        let lane_bytes = L * 8;
        for (d, s) in dst
            .chunks_exact_mut(lane_bytes)
            .zip(src.chunks_exact(lane_bytes))
        {
            let a = canon_limbs(load_limbs::<L>(d), &p, &r, n0);
            let b = canon_limbs(load_limbs::<L>(s), &p, &r, n0);
            store_limbs(d, &sub_mod_limbs(a, b, &p));
        }
    }

    #[inline]
    fn sub_into<S: PrimeSpec<Self>>(dst: &mut [u8], a: &[u8], b: &[u8]) {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            for ((d, x), y) in dst
                .chunks_exact_mut(16)
                .zip(a.chunks_exact(16))
                .zip(b.chunks_exact(16))
            {
                let xv = canon_u128(load_u128(x), pu, p2, r2, n0);
                let yv = canon_u128(load_u128(y), pu, p2, r2, n0);
                store_u128(d, sub_mod_u128(xv, yv, pu));
            }
            return;
        }
        let lane_bytes = L * 8;
        for ((d, x), y) in dst
            .chunks_exact_mut(lane_bytes)
            .zip(a.chunks_exact(lane_bytes))
            .zip(b.chunks_exact(lane_bytes))
        {
            let xv = canon_limbs(load_limbs::<L>(x), &p, &r, n0);
            let yv = canon_limbs(load_limbs::<L>(y), &p, &r, n0);
            store_limbs(d, &sub_mod_limbs(xv, yv, &p));
        }
    }

    #[inline]
    fn add_gather_offsets<S: PrimeSpec<Self>>(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        let live = dst.len();
        for &start in offsets {
            Self::add_assign::<S>(dst, &region[start as usize..start as usize + live]);
        }
    }

    #[inline]
    fn add_scalar<S: PrimeSpec<Self>, const SUB: bool>(dst: &mut [u8], value: &Self::Prepared) {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        let c = mont_reduce_limbs(value.mont, &p, n0);
        let delta = if SUB { neg_mod_limbs(c, &p) } else { c };
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            let du = limbs2_to_u128([delta[0], delta[1]]);
            for d in dst.chunks_exact_mut(16) {
                let a = canon_u128(load_u128(d), pu, p2, r2, n0);
                store_u128(d, add_mod_u128(a, du, pu));
            }
            return;
        }
        let lane_bytes = L * 8;
        for d in dst.chunks_exact_mut(lane_bytes) {
            let a = canon_limbs(load_limbs::<L>(d), &p, &r, n0);
            store_limbs(d, &add_mod_limbs(a, delta, &p));
        }
    }

    #[inline]
    fn mul_assign<S: PrimeSpec<Self>>(dst: &mut [u8], coeff: &Self::Prepared) {
        let r = S::MONT_R.to_limbs();
        if wide_is_one(&coeff.mont, &r) {
            return;
        }
        if wide_is_zero(&coeff.mont) {
            dst.fill(0);
            return;
        }
        let p = S::MODULUS.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let b2 = [coeff.mont[0], coeff.mont[1]];
            for d in dst.chunks_exact_mut(16) {
                let a2 = u128_to_2limbs(load_u128(d));
                let prod = mont_mul_u128(a2, b2, p2, n0);
                store_u128(d, limbs2_to_u128(prod));
            }
            return;
        }
        let lane_bytes = L * 8;
        for d in dst.chunks_exact_mut(lane_bytes) {
            let a = load_limbs::<L>(d);
            let prod = mont_mul_limbs(&a, &coeff.mont, &p, n0);
            store_limbs(d, &prod);
        }
    }

    #[inline]
    fn mul_row<S: PrimeSpec<Self>, const ACC: bool>(
        dst: &mut [u8],
        coeff: &Self::Prepared,
        src: &[u8],
    ) {
        let r = S::MONT_R.to_limbs();
        if wide_is_zero(&coeff.mont) {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if wide_is_one(&coeff.mont, &r) {
            if ACC {
                Self::add_assign::<S>(dst, src);
            } else {
                dst.copy_from_slice(src);
            }
            return;
        }
        let p = S::MODULUS.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            let b2 = [coeff.mont[0], coeff.mont[1]];
            for (d, s) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
                let prod = limbs2_to_u128(mont_mul_u128(u128_to_2limbs(load_u128(s)), b2, p2, n0));
                let out = if ACC {
                    let dv = canon_u128(load_u128(d), pu, p2, r2, n0);
                    add_mod_u128(dv, prod, pu)
                } else {
                    prod
                };
                store_u128(d, out);
            }
            return;
        }
        let lane_bytes = L * 8;
        for (d, s) in dst
            .chunks_exact_mut(lane_bytes)
            .zip(src.chunks_exact(lane_bytes))
        {
            let sv = load_limbs::<L>(s);
            let prod = mont_mul_limbs(&sv, &coeff.mont, &p, n0);
            let out = if ACC {
                let dv = canon_limbs(load_limbs::<L>(d), &p, &r, n0);
                add_mod_limbs(dv, prod, &p)
            } else {
                prod
            };
            store_limbs(d, &out);
        }
    }

    #[inline]
    fn scatter<S: PrimeSpec<Self>, const ACC: bool, C: Coeffs<Prime<S, Self>>>(
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
    {
        for (j, row) in rows
            .chunks_exact_mut(row_len)
            .take(coeffs.len())
            .enumerate()
        {
            if let Some(prep) = coeffs.prepared(j) {
                Self::mul_row::<S, ACC>(row, prep, src);
            } else {
                let prep =
                    <Prime<S, Self> as KernelDispatch>::prepare(RawDispatch, coeffs.value(j));
                Self::mul_row::<S, ACC>(row, &prep, src);
            }
        }
    }

    #[inline]
    fn gather<S: PrimeSpec<Self>, const ACC: bool, C: Coeffs<Prime<S, Self>>>(
        dst: &mut [u8],
        coeffs: &C,
        srcs: &[&[u8]],
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
    {
        if !ACC && coeffs.len() == 0 {
            dst.fill(0);
            return;
        }
        let start = if ACC {
            0
        } else {
            if let Some(prep) = coeffs.prepared(0) {
                Self::mul_row::<S, false>(dst, prep, srcs[0]);
            } else {
                let prep =
                    <Prime<S, Self> as KernelDispatch>::prepare(RawDispatch, coeffs.value(0));
                Self::mul_row::<S, false>(dst, &prep, srcs[0]);
            }
            1
        };
        for (i, &src) in srcs.iter().enumerate().skip(start) {
            if let Some(prep) = coeffs.prepared(i) {
                Self::mul_row::<S, true>(dst, prep, src);
            } else {
                let prep =
                    <Prime<S, Self> as KernelDispatch>::prepare(RawDispatch, coeffs.value(i));
                Self::mul_row::<S, true>(dst, &prep, src);
            }
        }
    }

    #[inline]
    fn matrix<S: PrimeSpec<Self>, const ACC: bool, M: Matrix<Prime<S, Self>>, R: RowAddr>(
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
    {
        let nrows = addr.len();
        let nsrcs = matrix.sources();
        if nrows == 0 || row_len == 0 {
            return;
        }
        if nsrcs == 0 {
            if !ACC {
                for j in 0..nrows {
                    let start = addr.row_start(j);
                    dst[start..start + row_len].fill(0);
                }
            }
            return;
        }
        if !ACC {
            let src0 = matrix.source_bytes(0);
            for j in 0..nrows {
                let start = addr.row_start(j);
                let row = &mut dst[start..start + row_len];
                if let Some(prep) = matrix.coeff_prepared(0, j) {
                    Self::mul_row::<S, false>(row, prep, src0);
                } else {
                    let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                        RawDispatch,
                        matrix.coeff_value(0, j),
                    );
                    Self::mul_row::<S, false>(row, &prep, src0);
                }
            }
        }
        for s in usize::from(!ACC)..nsrcs {
            let src = matrix.source_bytes(s);
            for j in 0..nrows {
                let start = addr.row_start(j);
                let row = &mut dst[start..start + row_len];
                if let Some(prep) = matrix.coeff_prepared(s, j) {
                    Self::mul_row::<S, true>(row, prep, src);
                } else {
                    let prep = <Prime<S, Self> as KernelDispatch>::prepare(
                        RawDispatch,
                        matrix.coeff_value(s, j),
                    );
                    Self::mul_row::<S, true>(row, &prep, src);
                }
            }
        }
    }

    #[inline]
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    fn matrix_rows_plan<S: PrimeSpec<Self>, const ACC: bool>(
        dsts: &mut [&mut [u8]],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
    {
        crate::kernel::fallback::matrix_rows_plan::<Prime<S, Self>, ACC>(dsts, coeffs, srcs);
    }

    #[inline]
    fn mul_elementwise_into<S: PrimeSpec<Self>>(dst: &mut [u8], a: &[u8], b: &[u8]) {
        let p = S::MODULUS.to_limbs();
        let r2 = S::MONT_R2.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2_2 = [r2[0], r2[1]];
            for ((d, x), y) in dst
                .chunks_exact_mut(16)
                .zip(a.chunks_exact(16))
                .zip(b.chunks_exact(16))
            {
                let x_mont = mont_mul_u128(u128_to_2limbs(load_u128(x)), r2_2, p2, n0);
                let prod = mont_mul_u128(u128_to_2limbs(load_u128(y)), x_mont, p2, n0);
                store_u128(d, limbs2_to_u128(prod));
            }
            return;
        }
        let lane_bytes = L * 8;
        for ((d, x), y) in dst
            .chunks_exact_mut(lane_bytes)
            .zip(a.chunks_exact(lane_bytes))
            .zip(b.chunks_exact(lane_bytes))
        {
            let x_mont = mont_mul_limbs(&load_limbs::<L>(x), &r2, &p, n0);
            let prod = mont_mul_limbs(&load_limbs::<L>(y), &x_mont, &p, n0);
            store_limbs(d, &prod);
        }
    }

    #[inline]
    fn mul_elementwise_assign<S: PrimeSpec<Self>>(dst: &mut [u8], src: &[u8]) {
        let p = S::MODULUS.to_limbs();
        let r2 = S::MONT_R2.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2_2 = [r2[0], r2[1]];
            for (d, s) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
                let d_mont = mont_mul_u128(u128_to_2limbs(load_u128(d)), r2_2, p2, n0);
                let prod = mont_mul_u128(u128_to_2limbs(load_u128(s)), d_mont, p2, n0);
                store_u128(d, limbs2_to_u128(prod));
            }
            return;
        }
        let lane_bytes = L * 8;
        for (d, s) in dst
            .chunks_exact_mut(lane_bytes)
            .zip(src.chunks_exact(lane_bytes))
        {
            let d_mont = mont_mul_limbs(&load_limbs::<L>(d), &r2, &p, n0);
            let prod = mont_mul_limbs(&load_limbs::<L>(s), &d_mont, &p, n0);
            store_limbs(d, &prod);
        }
    }

    #[inline]
    fn butterfly_assign<S: PrimeSpec<Self>>(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    ) {
        if L == 2 {
            wide_butterfly_u128::<S, L>(low, high, dir, twiddle);
        } else {
            wide_butterfly_limbs::<S, L>(low, high, dir, twiddle);
        }
    }

    #[inline]
    fn butterfly_rows_assign<S: PrimeSpec<Self>, C: Coeffs<Prime<S, Self>>>(
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) where
        Prime<S, Self>: KernelDispatch<Prepared = Self::Prepared>,
    {
        let bdir = match dir {
            Radix2Dir::Dit => ButterflyDir::Dit,
            Radix2Dir::Dif => ButterflyDir::Dif,
        };
        for (j, (lo_row, hi_row)) in low
            .chunks_exact_mut(row_len)
            .zip(high.chunks_exact_mut(row_len))
            .enumerate()
        {
            if let Some(prep) = twiddles.prepared(j) {
                Self::butterfly_assign::<S>(lo_row, hi_row, bdir, prep);
            } else {
                let prep =
                    <Prime<S, Self> as KernelDispatch>::prepare(RawDispatch, twiddles.value(j));
                Self::butterfly_assign::<S>(lo_row, hi_row, bdir, &prep);
            }
        }
    }

    #[inline]
    fn is_zero<S: PrimeSpec<Self>>(row: &[u8]) -> bool {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            return row
                .chunks_exact(16)
                .all(|lane| canon_u128(load_u128(lane), pu, p2, r2, n0) == 0);
        }
        let lane_bytes = L * 8;
        row.chunks_exact(lane_bytes)
            .all(|lane| wide_is_zero(&canon_limbs(load_limbs::<L>(lane), &p, &r, n0)))
    }

    #[inline]
    fn is_equal<S: PrimeSpec<Self>>(left: &[u8], right: &[u8]) -> bool {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            return left
                .chunks_exact(16)
                .zip(right.chunks_exact(16))
                .all(|(a, b)| {
                    canon_u128(load_u128(a), pu, p2, r2, n0)
                        == canon_u128(load_u128(b), pu, p2, r2, n0)
                });
        }
        let lane_bytes = L * 8;
        left.chunks_exact(lane_bytes)
            .zip(right.chunks_exact(lane_bytes))
            .all(|(a, b)| {
                canon_limbs(load_limbs::<L>(a), &p, &r, n0)
                    == canon_limbs(load_limbs::<L>(b), &p, &r, n0)
            })
    }

    #[inline]
    fn canonicalize_assign<S: PrimeSpec<Self>>(dst: &mut [u8]) {
        let p = S::MODULUS.to_limbs();
        let r = S::MONT_R.to_limbs();
        let n0 = S::MONT_N0;
        if L == 2 {
            let p2 = [p[0], p[1]];
            let r2 = [r[0], r[1]];
            let pu = limbs2_to_u128(p2);
            for lane in dst.chunks_exact_mut(16) {
                let v = canon_u128(load_u128(lane), pu, p2, r2, n0);
                store_u128(lane, v);
            }
            return;
        }
        let lane_bytes = L * 8;
        for lane in dst.chunks_exact_mut(lane_bytes) {
            let v = canon_limbs(load_limbs::<L>(lane), &p, &r, n0);
            store_limbs(lane, &v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Field;
    use crate::prime::{Goldilocks, Mersenne31};

    crate::field! {
        /// User-declared Mersenne31 alias.
        pub MyM31 = prime(0x7FFF_FFFF);
        /// User-declared Goldilocks alias.
        pub MyGoldilocks = prime(0xFFFF_FFFF_0000_0001);
        /// Generic 32-bit prime.
        pub MyGeneric32 = prime(1_000_000_007);
        /// Wide 128-bit prime (`2^128 - 159`).
        pub MyPrime128 = prime(0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FF61, probable_prime = true);
    }

    fn nat_to_limbs(n: &crate::Nat<'_>) -> [u64; 2] {
        [n.limb(0), n.limb(1)]
    }

    #[test]
    fn classify_derives_specialization_strictly_from_modulus() {
        assert_eq!(
            classify(&nat_to_limbs(&Mersenne31::CHARACTERISTIC)),
            PrimeClass::Mersenne31
        );
        assert_eq!(
            classify(&nat_to_limbs(&MyM31::CHARACTERISTIC)),
            PrimeClass::Mersenne31
        );
        assert_eq!(
            classify(&nat_to_limbs(&Goldilocks::CHARACTERISTIC)),
            PrimeClass::Goldilocks
        );
        assert_eq!(
            classify(&nat_to_limbs(&MyGoldilocks::CHARACTERISTIC)),
            PrimeClass::Goldilocks
        );
        assert_eq!(
            classify(&nat_to_limbs(&MyGeneric32::CHARACTERISTIC)),
            PrimeClass::Residue
        );
        assert_eq!(
            classify(&nat_to_limbs(&MyPrime128::CHARACTERISTIC)),
            PrimeClass::Residue
        );
        assert_eq!(classify(&[0x7FFF_FFFF, 0]), PrimeClass::Mersenne31);
        assert_eq!(classify(&[0x7FFF_FFFF, 1]), PrimeClass::Residue);
        assert_eq!(classify(&[]), PrimeClass::Residue);
    }
}
