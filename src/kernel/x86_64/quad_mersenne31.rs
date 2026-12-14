//! `QuadMersenne31` (`(re, im)` Mersenne31 limb pairs, `p^2` over `i^2 + 1 = 0`) kernels for `x86_64`.
//!
//! Each complex element occupies 8 little-endian bytes (`[re: u32, im: u32]`).
//! Sub-vector tails finish in single-pass scalar loops with canonical `(re, im)`
//! limb arithmetic.

mod avx2;
#[cfg(feature = "simd512")]
mod avx512;
mod sse42;

pub use avx2::{
    add_assign_avx2, add_assign_scalar_avx2, butterfly_assign_avx2, butterfly_rows_assign_avx2,
    canonicalize_assign_avx2, is_equal_avx2, is_zero_avx2, mul_add_avx2, mul_assign_avx2,
    mul_elementwise_assign_avx2, mul_elementwise_avx2, mul_into_avx2, sub_assign_avx2,
    sub_assign_scalar_avx2, sub_into_avx2,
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

use super::mersenne31::{MODULUS as M31_MOD, add_u32, canon_u32, mul_u32, sub_u32};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};

/// Per-row twiddle classification for `QuadMersenne31` butterfly fast paths.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TwiddleKind {
    /// `tw == 0 + 0i`.
    Zero,
    /// `tw == 1 + 0i`.
    Unit,
    /// `tw == (p - 1) + 0i`.
    NegUnit,
    /// `tw == i`.
    PosI,
    /// `tw == -i`.
    NegI,
    /// Generic canonical twiddle.
    Generic,
}

/// Classify a canonical `QuadMersenne31` twiddle.
#[inline]
pub(super) const fn twiddle_kind(tw: [u32; 2]) -> TwiddleKind {
    const NEG_ONE: u32 = M31_MOD - 1;
    match tw {
        [0, 0] => TwiddleKind::Zero,
        [1, 0] => TwiddleKind::Unit,
        [NEG_ONE, 0] => TwiddleKind::NegUnit,
        [0, 1] => TwiddleKind::PosI,
        [0, NEG_ONE] => TwiddleKind::NegI,
        _ => TwiddleKind::Generic,
    }
}

#[inline]
pub(super) const fn canon_pair(raw: [u32; 2]) -> [u32; 2] {
    [canon_u32(raw[0]), canon_u32(raw[1])]
}

#[inline]
const fn add_pair(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    [add_u32(a[0], b[0]), add_u32(a[1], b[1])]
}

#[inline]
const fn sub_pair(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    [sub_u32(a[0], b[0]), sub_u32(a[1], b[1])]
}

#[inline]
const fn mul_pair(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    let ac = mul_u32(a[0], b[0]);
    let bd = mul_u32(a[1], b[1]);
    let ad = mul_u32(a[0], b[1]);
    let bc = mul_u32(a[1], b[0]);
    [sub_u32(ac, bd), add_u32(ad, bc)]
}

#[inline]
fn load_pair(bytes: &[u8]) -> [u32; 2] {
    [
        u32::from_le_bytes(bytes[0..4].try_into().expect("re limb")),
        u32::from_le_bytes(bytes[4..8].try_into().expect("im limb")),
    ]
}

#[inline]
fn store_pair(bytes: &mut [u8], value: [u32; 2]) {
    bytes[0..4].copy_from_slice(&value[0].to_le_bytes());
    bytes[4..8].copy_from_slice(&value[1].to_le_bytes());
}

#[inline]
pub(super) fn pair_to_i64(c: [u32; 2]) -> i64 {
    ((u64::from(c[1]) << 32) | u64::from(c[0])).cast_signed()
}

pub(super) fn tail_add_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_pair(
            d,
            add_pair(canon_pair(load_pair(d)), canon_pair(load_pair(s))),
        );
    }
}

pub(super) fn tail_sub_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_pair(
            d,
            sub_pair(canon_pair(load_pair(d)), canon_pair(load_pair(s))),
        );
    }
}

pub(super) fn tail_sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(8)
        .zip(a.chunks_exact(8))
        .zip(b.chunks_exact(8))
    {
        store_pair(
            d,
            sub_pair(canon_pair(load_pair(x)), canon_pair(load_pair(y))),
        );
    }
}

pub(super) fn tail_mul_add(dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    let c = canon_pair(coeff);
    if c == [0, 0] {
        return;
    }
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let prod = mul_pair(c, canon_pair(load_pair(s)));
        store_pair(d, add_pair(canon_pair(load_pair(d)), prod));
    }
}

pub(super) fn tail_mul_assign(dst: &mut [u8], coeff: [u32; 2]) {
    let c = canon_pair(coeff);
    if c == [1, 0] {
        return;
    }
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    for d in dst.chunks_exact_mut(8) {
        store_pair(d, mul_pair(c, canon_pair(load_pair(d))));
    }
}

pub(super) fn tail_mul_into(dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
    let c = canon_pair(coeff);
    if c == [0, 0] {
        dst.fill(0);
        return;
    }
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_pair(d, mul_pair(c, canon_pair(load_pair(s))));
    }
}

pub(super) fn tail_mul_elementwise(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(8)
        .zip(a.chunks_exact(8))
        .zip(b.chunks_exact(8))
    {
        store_pair(
            d,
            mul_pair(canon_pair(load_pair(x)), canon_pair(load_pair(y))),
        );
    }
}

pub(super) fn tail_mul_elementwise_assign(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_pair(
            d,
            mul_pair(canon_pair(load_pair(d)), canon_pair(load_pair(s))),
        );
    }
}

pub(super) fn tail_add_scalar(dst: &mut [u8], value: [u32; 2]) {
    let c = canon_pair(value);
    for d in dst.chunks_exact_mut(8) {
        store_pair(d, add_pair(canon_pair(load_pair(d)), c));
    }
}

pub(super) fn tail_sub_scalar(dst: &mut [u8], value: [u32; 2]) {
    let c = canon_pair(value);
    for d in dst.chunks_exact_mut(8) {
        store_pair(d, sub_pair(canon_pair(load_pair(d)), c));
    }
}

pub(super) fn tail_is_zero(row: &[u8]) -> bool {
    row.chunks_exact(8)
        .all(|w| canon_pair(load_pair(w)) == [0, 0])
}

pub(super) fn tail_is_equal(left: &[u8], right: &[u8]) -> bool {
    left.chunks_exact(8)
        .zip(right.chunks_exact(8))
        .all(|(l, r)| canon_pair(load_pair(l)) == canon_pair(load_pair(r)))
}

pub(super) fn tail_canonicalize_assign(dst: &mut [u8]) {
    for d in dst.chunks_exact_mut(8) {
        store_pair(d, canon_pair(load_pair(d)));
    }
}

/// Scalar single-pass butterfly remainder over 8-byte `QuadMersenne31` elements.
pub(super) fn tail_butterfly(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: [u32; 2],
) {
    let w = canon_pair(twiddle);
    if w == [0, 0] {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = canon_pair(load_pair(l));
            let v = canon_pair(load_pair(h));
            let (lo, hi) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_pair(u, v), [0, 0]),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    (u, add_pair(u, v))
                }
            };
            store_pair(l, lo);
            store_pair(h, hi);
        }
        return;
    }
    if w == [1, 0] {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = canon_pair(load_pair(l));
            let v = canon_pair(load_pair(h));
            let (lo, hi) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add_pair(u, v), sub_pair(u, v)),
                ButterflyDir::AdditiveForward => {
                    let s = add_pair(u, v);
                    (s, add_pair(s, v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_pair(u, v);
                    (add_pair(u, s), s)
                }
            };
            store_pair(l, lo);
            store_pair(h, hi);
        }
        return;
    }
    for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
        let u = canon_pair(load_pair(l));
        let v = canon_pair(load_pair(h));
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let wb = mul_pair(w, v);
                (add_pair(u, wb), sub_pair(u, wb))
            }
            ButterflyDir::Dif => (add_pair(u, v), mul_pair(w, sub_pair(u, v))),
            ButterflyDir::AdditiveForward => {
                let s = add_pair(u, mul_pair(w, v));
                (s, add_pair(s, v))
            }
            ButterflyDir::AdditiveInverse => {
                let s = add_pair(u, v);
                (add_pair(u, mul_pair(w, s)), s)
            }
        };
        store_pair(l, lo);
        store_pair(h, hi);
    }
}

#[inline]
pub(super) const fn radix2_to_butterfly(dir: Radix2Dir) -> ButterflyDir {
    match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    }
}
