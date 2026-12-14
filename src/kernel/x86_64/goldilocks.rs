//! Goldilocks (`p = 2^64 - 2^32 + 1`, `u64` lanes) kernels for `x86_64`.
//!
//! A `64×64 → 128` product is assembled from four 32-bit `vpmuludq`
//! half-products and reduced via `2^64 ≡ 2^32 - 1 (mod p)` and
//! `2^96 ≡ -1 (mod p)`. Sub-vector tails finish in single-pass scalar loops
//! using canonical arithmetic modulo `p`.

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod sse42;

pub use avx2::{
    add_assign_avx2, add_assign_scalar_avx2, butterfly_assign_avx2, butterfly_rows_assign_avx2,
    canonicalize_assign_avx2, is_equal_avx2, is_zero_avx2, mul_add_avx2, mul_add_gather_avx2,
    mul_add_matrix_avx2, mul_add_matrix_rows_avx2, mul_assign_avx2, mul_elementwise_assign_avx2,
    mul_elementwise_avx2, mul_into_avx2, mul_into_gather_avx2, mul_into_matrix_avx2,
    mul_into_matrix_rows_avx2, sub_assign_avx2, sub_assign_scalar_avx2, sub_into_avx2,
};
#[cfg(feature = "simd512")]
pub use avx512::{
    add_assign_avx512, add_assign_scalar_avx512, butterfly_assign_avx512,
    butterfly_rows_assign_avx512, canonicalize_assign_avx512, is_equal_avx512, is_zero_avx512,
    mul_add_avx512, mul_assign_avx512, mul_elementwise_assign_avx512, mul_elementwise_avx512,
    mul_into_avx512, sub_assign_avx512, sub_assign_scalar_avx512, sub_into_avx512,
};
pub use sse42::{
    add_assign_scalar_sse42, add_assign_sse42, butterfly_assign_sse42, butterfly_rows_assign_sse42,
    canonicalize_assign_sse42, is_equal_sse42, is_zero_sse42, mul_add_sse42, mul_assign_sse42,
    mul_elementwise_assign_sse42, mul_elementwise_sse42, mul_into_sse42, sub_assign_scalar_sse42,
    sub_assign_sse42, sub_into_sse42,
};

use crate::field::Elem;
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::prime::Goldilocks;

/// Random access to raw `u64` Goldilocks coefficients for AVX2 gather entries.
pub trait Coeffs {
    /// Number of coefficients in this sequence.
    fn count(&self) -> usize;

    /// Raw `u64` residue word at `index`.
    fn coeff(&self, index: usize) -> u64;
}

impl Coeffs for [u64] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u64 {
        self[index]
    }
}

impl<const N: usize> Coeffs for [u64; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn coeff(&self, index: usize) -> u64 {
        self[index]
    }
}

impl Coeffs for [Elem<Goldilocks>] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u64 {
        self[index].to_raw()
    }
}

#[cfg(feature = "alloc")]
impl<T> Coeffs for alloc::vec::Vec<T>
where
    [T]: Coeffs,
{
    #[inline]
    fn count(&self) -> usize {
        self.as_slice().count()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u64 {
        self.as_slice().coeff(index)
    }
}

/// Goldilocks prime `2^64 - 2^32 + 1`.
pub(super) const MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

/// `2^32 - 1`, the residue of `2^64 (mod p)`.
pub(super) const EPS_U64: u64 = 0xFFFF_FFFF;

/// Signed lane constant for `MODULUS`.
pub(super) const P: i64 = MODULUS.cast_signed();

/// Signed lane constant for `MODULUS - 1`.
pub(super) const PM1: i64 = (MODULUS - 1).cast_signed();

/// Signed lane constant for `EPS_U64`.
#[allow(clippy::cast_possible_wrap)]
pub(super) const EPS: i64 = EPS_U64 as i64;

/// Per-row twiddle classification for Goldilocks butterfly fast paths.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TwiddleKind {
    /// `tw == 0`.
    Zero,
    /// `tw == 1`.
    Unit,
    /// `tw == p - 1`.
    NegUnit,
    /// `tw == 2^k` with `1 <= k < 64`.
    Shift(u32),
    /// `tw == p - 2^k` with `1 <= k < 64`.
    NegShift(u32),
    /// Generic canonical twiddle.
    Generic,
}

/// Classify a canonical Goldilocks twiddle.
#[inline]
pub(super) const fn twiddle_kind(tw: u64) -> TwiddleKind {
    if tw == 0 {
        TwiddleKind::Zero
    } else if tw == 1 {
        TwiddleKind::Unit
    } else if tw == MODULUS - 1 {
        TwiddleKind::NegUnit
    } else if tw.is_power_of_two() {
        TwiddleKind::Shift(tw.trailing_zeros())
    } else if (MODULUS - tw).is_power_of_two() {
        TwiddleKind::NegShift((MODULUS - tw).trailing_zeros())
    } else {
        TwiddleKind::Generic
    }
}

/// Canonicalize an arbitrary `u64` modulo Goldilocks `p`.
#[inline]
pub(super) const fn canon_u64(raw: u64) -> u64 {
    if raw >= MODULUS { raw - MODULUS } else { raw }
}

/// Canonical `(a + b) mod p` for canonical `a, b < p`.
#[inline]
const fn add_u64(a: u64, b: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    let folded = if carry {
        sum.wrapping_add(EPS_U64)
    } else {
        sum
    };
    canon_u64(folded)
}

/// Canonical `(a - b) mod p` for canonical `a, b < p`.
#[inline]
const fn sub_u64(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        a.wrapping_sub(b).wrapping_sub(EPS_U64)
    }
}

/// Canonical `(a * b) mod p` for canonical `a, b < p`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn mul_u64(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = prod as u64;
    let hi = (prod >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & EPS_U64;
    let (t0, borrow) = lo.overflowing_sub(hi_hi);
    let t0 = if borrow { t0.wrapping_sub(EPS_U64) } else { t0 };
    let t1 = hi_lo * EPS_U64;
    let (res, carry) = t0.overflowing_add(t1);
    let res = if carry {
        res.wrapping_add(EPS_U64)
    } else {
        res
    };
    canon_u64(res)
}

#[inline]
fn load_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("8-byte Goldilocks lane"))
}

#[inline]
fn store_u64(bytes: &mut [u8], value: u64) {
    bytes.copy_from_slice(&value.to_le_bytes());
}

pub(super) fn tail_add_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_u64(d, add_u64(canon_u64(load_u64(d)), canon_u64(load_u64(s))));
    }
}

pub(super) fn tail_sub_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_u64(d, sub_u64(canon_u64(load_u64(d)), canon_u64(load_u64(s))));
    }
}

pub(super) fn tail_sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(8)
        .zip(a.chunks_exact(8))
        .zip(b.chunks_exact(8))
    {
        store_u64(d, sub_u64(canon_u64(load_u64(x)), canon_u64(load_u64(y))));
    }
}

pub(super) fn tail_mul_add(dst: &mut [u8], coeff: u64, src: &[u8]) {
    let c = canon_u64(coeff);
    if c == 0 {
        return;
    }
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let prod = mul_u64(c, canon_u64(load_u64(s)));
        store_u64(d, add_u64(canon_u64(load_u64(d)), prod));
    }
}

pub(super) fn tail_mul_assign(dst: &mut [u8], coeff: u64) {
    let c = canon_u64(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, mul_u64(c, canon_u64(load_u64(d))));
    }
}

pub(super) fn tail_mul_into(dst: &mut [u8], coeff: u64, src: &[u8]) {
    let c = canon_u64(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_u64(d, mul_u64(c, canon_u64(load_u64(s))));
    }
}

pub(super) fn tail_mul_elementwise(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(8)
        .zip(a.chunks_exact(8))
        .zip(b.chunks_exact(8))
    {
        store_u64(d, mul_u64(canon_u64(load_u64(x)), canon_u64(load_u64(y))));
    }
}

pub(super) fn tail_mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_u64(d, mul_u64(canon_u64(load_u64(d)), canon_u64(load_u64(s))));
    }
}

pub(super) fn tail_add_scalar(dst: &mut [u8], value: u64) {
    let c = canon_u64(value);
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, add_u64(canon_u64(load_u64(d)), c));
    }
}

pub(super) fn tail_sub_scalar(dst: &mut [u8], value: u64) {
    let c = canon_u64(value);
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, sub_u64(canon_u64(load_u64(d)), c));
    }
}

pub(super) fn tail_is_zero(row: &[u8]) -> bool {
    row.chunks_exact(8).all(|w| canon_u64(load_u64(w)) == 0)
}

pub(super) fn tail_is_equal(left: &[u8], right: &[u8]) -> bool {
    left.chunks_exact(8)
        .zip(right.chunks_exact(8))
        .all(|(l, r)| canon_u64(load_u64(l)) == canon_u64(load_u64(r)))
}

pub(super) fn tail_canonicalize_assign(dst: &mut [u8]) {
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, canon_u64(load_u64(d)));
    }
}

/// Scalar single-pass butterfly remainder over 8-byte Goldilocks lanes.
pub(super) fn tail_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: u64) {
    let w = canon_u64(twiddle);
    if w == 0 {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = canon_u64(load_u64(l));
            let v = canon_u64(load_u64(h));
            let (lo, hi) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_u64(u, v), 0),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, add_u64(u, v)),
            };
            store_u64(l, lo);
            store_u64(h, hi);
        }
        return;
    }
    if w == 1 {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = canon_u64(load_u64(l));
            let v = canon_u64(load_u64(h));
            let (lo, hi) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add_u64(u, v), sub_u64(u, v)),
                ButterflyDir::AdditiveForward => {
                    let s = add_u64(u, v);
                    (s, add_u64(s, v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u64(u, v);
                    (add_u64(u, s), s)
                }
            };
            store_u64(l, lo);
            store_u64(h, hi);
        }
        return;
    }
    for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
        let u = canon_u64(load_u64(l));
        let v = canon_u64(load_u64(h));
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let wb = mul_u64(w, v);
                (add_u64(u, wb), sub_u64(u, wb))
            }
            ButterflyDir::Dif => (add_u64(u, v), mul_u64(w, sub_u64(u, v))),
            ButterflyDir::AdditiveForward => {
                let s = add_u64(u, mul_u64(w, v));
                (s, add_u64(s, v))
            }
            ButterflyDir::AdditiveInverse => {
                let s = add_u64(u, v);
                (add_u64(u, mul_u64(w, s)), s)
            }
        };
        store_u64(l, lo);
        store_u64(h, hi);
    }
}

#[inline]
pub(super) const fn radix2_to_butterfly(dir: Radix2Dir) -> ButterflyDir {
    match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    }
}
