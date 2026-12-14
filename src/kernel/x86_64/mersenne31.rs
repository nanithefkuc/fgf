//! Mersenne31 (`u32` lanes, $p = 2^{31} - 1$) kernels for `x86_64`.
//!
//! $2^{31} \equiv 1 \pmod p$, so products fold via shift/mask/add and one
//! conditional subtract. Each submodule targets one ISA (`sse42`, `avx2`,
//! `avx512` under `simd512`), with single-pass register-resident fused
//! arithmetic and butterfly entries plus shared scalar remainder helpers.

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

pub(super) use avx2::min_chain_avx2;
pub(super) use sse42::min_chain_sse42;

use crate::field::Elem;
use crate::field::dispatch::ButterflyDir;
use crate::prime::Mersenne31;

/// Random access to raw `u32` Mersenne31 coefficients for AVX2 gather entries.
pub trait Coeffs {
    /// Number of coefficients in this sequence.
    fn count(&self) -> usize;

    /// Raw `u32` residue word at `index`.
    fn coeff(&self, index: usize) -> u32;
}

impl Coeffs for [u32] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u32 {
        self[index]
    }
}

impl<const N: usize> Coeffs for [u32; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn coeff(&self, index: usize) -> u32 {
        self[index]
    }
}

impl Coeffs for [Elem<Mersenne31>] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn coeff(&self, index: usize) -> u32 {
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
    fn coeff(&self, index: usize) -> u32 {
        self.as_slice().coeff(index)
    }
}

/// Mersenne31 prime `2^31 - 1`.
pub(super) const MODULUS: u32 = 0x7FFF_FFFF;

/// Mersenne31 modulus as a signed 32-bit lane constant.
#[allow(clippy::cast_possible_wrap)]
pub(super) const P: i32 = MODULUS as i32;

/// Canonicalizes an arbitrary `u32` modulo `2^31 - 1`.
#[inline]
#[must_use]
pub(super) const fn canon_u32(x: u32) -> u32 {
    let s = (x & MODULUS) + (x >> 31);
    if s >= MODULUS { s - MODULUS } else { s }
}

/// Canonical modular add over canonical `u32` limbs.
#[inline]
#[must_use]
pub(super) const fn add_u32(a: u32, b: u32) -> u32 {
    let s = a + b;
    if s >= MODULUS { s - MODULUS } else { s }
}

/// Canonical modular subtract over canonical `u32` limbs.
#[inline]
#[must_use]
pub(super) const fn sub_u32(a: u32, b: u32) -> u32 {
    if a >= b { a - b } else { a + (MODULUS - b) }
}

/// Canonical modular multiply over canonical (or `0..=p`) `u32` limbs.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(super) const fn mul_u32(a: u32, b: u32) -> u32 {
    let prod = (a as u64) * (b as u64);
    let s = ((prod as u32) & MODULUS) + ((prod >> 31) as u32);
    if s >= MODULUS { s - MODULUS } else { s }
}

#[inline]
pub(super) fn load_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("whole 4-byte lane"))
}

#[inline]
pub(super) fn store_u32(bytes: &mut [u8], v: u32) {
    bytes.copy_from_slice(&v.to_le_bytes());
}

pub(super) fn tail_add_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(d, add_u32(canon_u32(load_u32(d)), canon_u32(load_u32(s))));
    }
}

pub(super) fn tail_sub_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(d, sub_u32(canon_u32(load_u32(d)), canon_u32(load_u32(s))));
    }
}

pub(super) fn tail_sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4))
        .zip(b.chunks_exact(4))
    {
        store_u32(d, sub_u32(canon_u32(load_u32(x)), canon_u32(load_u32(y))));
    }
}

pub(super) fn tail_mul_add(dst: &mut [u8], coeff: u32, src: &[u8]) {
    let c = canon_u32(coeff);
    if c == 0 {
        return;
    }
    if c == 1 {
        tail_add_assign(dst, src);
        return;
    }
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let prod = mul_u32(c, canon_u32(load_u32(s)));
        store_u32(d, add_u32(canon_u32(load_u32(d)), prod));
    }
}

pub(super) fn tail_mul_assign(dst: &mut [u8], coeff: u32) {
    let c = canon_u32(coeff);
    if c == 1 {
        return;
    }
    if c == 0 {
        dst.fill(0);
        return;
    }
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, mul_u32(c, canon_u32(load_u32(d))));
    }
}

pub(super) fn tail_mul_into(dst: &mut [u8], coeff: u32, src: &[u8]) {
    let c = canon_u32(coeff);
    if c == 0 {
        dst.fill(0);
        return;
    }
    if c == 1 {
        dst.copy_from_slice(src);
        return;
    }
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(d, mul_u32(c, canon_u32(load_u32(s))));
    }
}

pub(super) fn tail_mul_elementwise(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4))
        .zip(b.chunks_exact(4))
    {
        store_u32(d, mul_u32(canon_u32(load_u32(x)), canon_u32(load_u32(y))));
    }
}

pub(super) fn tail_mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(d, mul_u32(canon_u32(load_u32(d)), canon_u32(load_u32(s))));
    }
}

pub(super) fn tail_add_scalar(dst: &mut [u8], value: u32) {
    let c = canon_u32(value);
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, add_u32(canon_u32(load_u32(d)), c));
    }
}

pub(super) fn tail_sub_scalar(dst: &mut [u8], value: u32) {
    let c = canon_u32(value);
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, sub_u32(canon_u32(load_u32(d)), c));
    }
}

pub(super) fn tail_is_zero(row: &[u8]) -> bool {
    row.chunks_exact(4).all(|w| canon_u32(load_u32(w)) == 0)
}

pub(super) fn tail_is_equal(left: &[u8], right: &[u8]) -> bool {
    left.chunks_exact(4)
        .zip(right.chunks_exact(4))
        .all(|(l, r)| canon_u32(load_u32(l)) == canon_u32(load_u32(r)))
}

pub(super) fn tail_canonicalize_assign(dst: &mut [u8]) {
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, canon_u32(load_u32(d)));
    }
}

/// Scalar single-pass butterfly remainder over 4-byte lanes.
///
/// Guarantees canonical outputs on both `low` and `high` for every raw lane
/// bit pattern and every twiddle including zero and one.
pub(super) fn tail_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: u32) {
    let w = canon_u32(twiddle);
    if w == 0 {
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = canon_u32(load_u32(l));
            let v = canon_u32(load_u32(h));
            let (lo, hi) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_u32(u, v), 0),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, add_u32(u, v)),
            };
            store_u32(l, lo);
            store_u32(h, hi);
        }
        return;
    }
    if w == 1 {
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = canon_u32(load_u32(l));
            let v = canon_u32(load_u32(h));
            let (lo, hi) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add_u32(u, v), sub_u32(u, v)),
                ButterflyDir::AdditiveForward => {
                    let s = add_u32(u, v);
                    (s, add_u32(s, v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u32(u, v);
                    (add_u32(u, s), s)
                }
            };
            store_u32(l, lo);
            store_u32(h, hi);
        }
        return;
    }
    for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
        let u = canon_u32(load_u32(l));
        let v = canon_u32(load_u32(h));
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let wb = mul_u32(w, v);
                (add_u32(u, wb), sub_u32(u, wb))
            }
            ButterflyDir::Dif => (add_u32(u, v), mul_u32(w, sub_u32(u, v))),
            ButterflyDir::AdditiveForward => {
                let s = add_u32(u, mul_u32(w, v));
                (s, add_u32(s, v))
            }
            ButterflyDir::AdditiveInverse => {
                let s = add_u32(u, v);
                (add_u32(u, mul_u32(w, s)), s)
            }
        };
        store_u32(l, lo);
        store_u32(h, hi);
    }
}
