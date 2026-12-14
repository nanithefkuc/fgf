//! Generic prime-residue (`Prime`) lane kernels for `x86_64`.
//!
//! Covers three lane classes:
//! - `u8` (`P <= 127`): two-table `vpshufb` nibble multiplication and 8-bit modular add/sub.
//! - `u32`: Shoup fixed-coefficient and narrow-Barrett elementwise / delayed matrix products.
//! - `u64` (odd `P`): Montgomery REDC fixed-coefficient / elementwise / butterfly products.
//!
//! Sub-vector tails share single-pass scalar helpers defined in this module.

pub mod avx2;
#[cfg(feature = "simd512")]
pub mod avx512;

use super::check_equal;
use crate::field::dispatch::ButterflyDir;
use crate::kernel::matrix_provider::{Matrix, RowOffsets};

/// Reduction parameters for a four-byte modulus `p` (`2 <= p < 2^32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct U32Params {
    /// Four-byte modulus.
    pub p: u32,
    /// `floor(2^32 / p)` for normalizing raw 32-bit lanes.
    pub norm_mu: u32,
    /// `floor(2^s / p)` with `s = floor(log2 p) + 32` for narrow Barrett.
    pub barrett_mu: u32,
    /// `s - 32 = floor(log2 p)`.
    pub shift: u32,
}

impl U32Params {
    /// Construct narrow-Barrett and normalization constants for `p` (`1 < p < 2^32`).
    ///
    /// # Panics
    /// Panics if `p <= 1`.
    #[allow(clippy::cast_possible_truncation)]
    #[must_use]
    pub const fn new(p: u32) -> Self {
        assert!(p > 1, "residue u32: modulus must exceed 1");
        let shift = p.ilog2();
        let s = shift + 32;
        Self {
            p,
            norm_mu: ((1u128 << 32) / (p as u128)) as u32,
            barrett_mu: ((1u128 << s) / (p as u128)) as u32,
            shift,
        }
    }
}

/// Borrowed slice window over a [`Matrix<u64>`] for delayed reduction groups.
pub(super) struct SourceGroup<'a, M: Matrix<u64> + ?Sized> {
    pub(super) terms: &'a M,
    pub(super) base: usize,
    pub(super) len: usize,
}

impl<M: Matrix<u64> + ?Sized> Matrix<u64> for SourceGroup<'_, M> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> u64 {
        self.terms.coefficient(self.base + term, row)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.terms.source(self.base + term)
    }
}

pub(super) struct ContiguousOffsets {
    pub(super) nrows: usize,
    pub(super) row_len: usize,
}

impl RowOffsets for ContiguousOffsets {
    #[inline]
    fn len(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn row_start(&self, row: usize) -> usize {
        row * self.row_len
    }
}

pub(super) fn check_matrix_terms<M: Matrix<u64> + ?Sized>(name: &str, row_len: usize, terms: &M) {
    for term in 0..terms.len() {
        check_equal(
            name,
            "term source",
            terms.source(term).len(),
            "row_len",
            row_len,
        );
    }
}

pub(super) fn check_contiguous_matrix(name: &str, rows_bytes: usize, row_len: usize, nrows: usize) {
    assert!(
        row_len.is_multiple_of(4),
        "{name}: row lane width is 4 bytes but row_len is {row_len}"
    );
    let used = nrows
        .checked_mul(row_len)
        .unwrap_or_else(|| panic!("{name}: row geometry overflows"));
    assert!(
        rows_bytes >= used,
        "{name}: rows is {rows_bytes} bytes but {nrows} rows of {row_len} bytes need {used}"
    );
}

// ---------------------------------------------------------------------------
// u8 (P <= 127) shared nibble tables & scalar tails
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn check_u8_modulus(p: u8) {
    assert!(
        (2..=127).contains(&p),
        "residue u8: modulus {p} must be in 2..=127"
    );
}

#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn tables_u8(c: u8, p: u8) -> ([u8; 32], [u8; 32]) {
    let mut lo = [0u8; 32];
    let mut hi = [0u8; 32];
    let wide = u32::from(p);
    let cred = u32::from(c % p);
    for i in 0..16u32 {
        let l = (cred * i % wide) as u8;
        let h = (cred * 16 * i % wide) as u8;
        lo[i as usize] = l;
        lo[i as usize + 16] = l;
        hi[i as usize] = h;
        hi[i as usize + 16] = h;
    }
    (lo, hi)
}

#[inline]
pub(super) const fn add_u8(a: u8, b: u8, p: u8) -> u8 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

#[inline]
pub(super) const fn sub_u8(a: u8, b: u8, p: u8) -> u8 {
    if a >= b { a - b } else { a + p - b }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn mul_u8(a: u8, b: u8, p: u8) -> u8 {
    ((u16::from(a) * u16::from(b)) % u16::from(p)) as u8
}

pub(super) fn tail_u8_add_assign(dst: &mut [u8], src: &[u8], p: u8) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = add_u8(*d % p, s % p, p);
    }
}

pub(super) fn tail_u8_sub_assign(dst: &mut [u8], src: &[u8], p: u8) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = sub_u8(*d % p, s % p, p);
    }
}

pub(super) fn tail_u8_sub_into(dst: &mut [u8], a: &[u8], b: &[u8], p: u8) {
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = sub_u8(x % p, y % p, p);
    }
}

pub(super) fn tail_u8_mul_into(dst: &mut [u8], src: &[u8], c: u8, p: u8) {
    let c = c % p;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = mul_u8(s % p, c, p);
    }
}

pub(super) fn tail_u8_mul_add(dst: &mut [u8], src: &[u8], c: u8, p: u8) {
    let c = c % p;
    if c == 0 {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = add_u8(*d % p, mul_u8(s % p, c, p), p);
    }
}

pub(super) fn tail_u8_mul_assign(dst: &mut [u8], c: u8, p: u8) {
    let c = c % p;
    for d in dst.iter_mut() {
        *d = mul_u8(*d % p, c, p);
    }
}

pub(super) fn tail_u8_mul_elementwise(dst: &mut [u8], a: &[u8], b: &[u8], p: u8) {
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = mul_u8(x % p, y % p, p);
    }
}

pub(super) fn tail_u8_mul_elementwise_assign(dst: &mut [u8], src: &[u8], p: u8) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = mul_u8(*d % p, s % p, p);
    }
}

pub(super) fn tail_u8_add_scalar(dst: &mut [u8], value: u8, p: u8) {
    let c = value % p;
    for d in dst.iter_mut() {
        *d = add_u8(*d % p, c, p);
    }
}

pub(super) fn tail_u8_sub_scalar(dst: &mut [u8], value: u8, p: u8) {
    let c = value % p;
    for d in dst.iter_mut() {
        *d = sub_u8(*d % p, c, p);
    }
}

#[allow(clippy::many_single_char_names)]
pub(super) fn tail_u8_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, c: u8, p: u8) {
    let w = c % p;
    if w == 0 {
        for (l, h) in low.iter_mut().zip(high.iter_mut()) {
            let u = *l % p;
            let v = *h % p;
            (*l, *h) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_u8(u, v, p), 0),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    (u, add_u8(u, v, p))
                }
            };
        }
        return;
    }
    if w == 1 {
        for (l, h) in low.iter_mut().zip(high.iter_mut()) {
            let u = *l % p;
            let v = *h % p;
            (*l, *h) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add_u8(u, v, p), sub_u8(u, v, p)),
                ButterflyDir::AdditiveForward => {
                    let s = add_u8(u, v, p);
                    (s, add_u8(s, v, p))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u8(u, v, p);
                    (add_u8(u, s, p), s)
                }
            };
        }
        return;
    }
    for (l, h) in low.iter_mut().zip(high.iter_mut()) {
        let u = *l % p;
        let v = *h % p;
        (*l, *h) = match dir {
            ButterflyDir::Dit => {
                let wb = mul_u8(w, v, p);
                (add_u8(u, wb, p), sub_u8(u, wb, p))
            }
            ButterflyDir::Dif => (add_u8(u, v, p), mul_u8(w, sub_u8(u, v, p), p)),
            ButterflyDir::AdditiveForward => {
                let s = add_u8(u, mul_u8(w, v, p), p);
                (s, add_u8(s, v, p))
            }
            ButterflyDir::AdditiveInverse => {
                let s = add_u8(u, v, p);
                (add_u8(u, mul_u8(w, s, p), p), s)
            }
        };
    }
}

pub(super) fn tail_u8_is_zero(row: &[u8], p: u8) -> bool {
    row.iter().all(|&b| b % p == 0)
}

pub(super) fn tail_u8_is_equal(left: &[u8], right: &[u8], p: u8) -> bool {
    left.iter().zip(right).all(|(&a, &b)| a % p == b % p)
}

pub(super) fn tail_u8_canonicalize_assign(dst: &mut [u8], p: u8) {
    for d in dst.iter_mut() {
        *d %= p;
    }
}

// ---------------------------------------------------------------------------
// u32 (Shoup & Barrett) shared scalar tails
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation)]
#[inline]
#[must_use]
pub(super) const fn norm_mu32(p: u32) -> u32 {
    ((1u128 << 32) / (p as u128)) as u32
}

#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
#[inline]
#[must_use]
pub(super) const fn shoup32(x: u32, c: u32, q: u32, p: u32) -> u32 {
    let v = (x as u64) * (c as u64) - (((x as u64) * (q as u64)) >> 32) * (p as u64);
    if v >= p as u64 {
        (v - (p as u64)) as u32
    } else {
        v as u32
    }
}

#[inline]
fn load_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("4-byte residue lane"))
}

#[inline]
fn store_u32(bytes: &mut [u8], value: u32) {
    bytes.copy_from_slice(&value.to_le_bytes());
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
const fn canon_u32(x: u32, p: u32) -> u32 {
    x % p
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
const fn add_u32(a: u32, b: u32, p: u32) -> u32 {
    let s = (a as u64) + (b as u64);
    (if s >= p as u64 { s - p as u64 } else { s }) as u32
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
const fn sub_u32(a: u32, b: u32, p: u32) -> u32 {
    if a >= b {
        a - b
    } else {
        ((a as u64) + (p as u64) - (b as u64)) as u32
    }
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
const fn mul_u32(a: u32, b: u32, p: u32) -> u32 {
    (((a as u64) * (b as u64)) % (p as u64)) as u32
}

pub(super) fn tail_u32_add_assign(dst: &mut [u8], src: &[u8], p: u32) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(
            d,
            add_u32(canon_u32(load_u32(d), p), canon_u32(load_u32(s), p), p),
        );
    }
}

pub(super) fn tail_u32_sub_assign(dst: &mut [u8], src: &[u8], p: u32) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(
            d,
            sub_u32(canon_u32(load_u32(d), p), canon_u32(load_u32(s), p), p),
        );
    }
}

pub(super) fn tail_u32_sub_into(dst: &mut [u8], a: &[u8], b: &[u8], p: u32) {
    for ((d, x), y) in dst
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4))
        .zip(b.chunks_exact(4))
    {
        store_u32(
            d,
            sub_u32(canon_u32(load_u32(x), p), canon_u32(load_u32(y), p), p),
        );
    }
}

pub(super) fn tail_u32_mul_into(dst: &mut [u8], src: &[u8], c: u32, q: u32, p: u32) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(d, shoup32(load_u32(s), c, q, p));
    }
}

pub(super) fn tail_u32_mul_add(dst: &mut [u8], src: &[u8], c: u32, q: u32, p: u32) {
    if c == 0 {
        return;
    }
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let acc = canon_u32(load_u32(d), p);
        let prod = shoup32(load_u32(s), c, q, p);
        store_u32(d, add_u32(acc, prod, p));
    }
}

pub(super) fn tail_u32_mul_assign(dst: &mut [u8], c: u32, q: u32, p: u32) {
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, shoup32(load_u32(d), c, q, p));
    }
}

pub(super) fn tail_u32_mul_elementwise(dst: &mut [u8], a: &[u8], b: &[u8], p: u32) {
    for ((d, x), y) in dst
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4))
        .zip(b.chunks_exact(4))
    {
        store_u32(
            d,
            mul_u32(canon_u32(load_u32(x), p), canon_u32(load_u32(y), p), p),
        );
    }
}

pub(super) fn tail_u32_mul_elementwise_assign(dst: &mut [u8], src: &[u8], p: u32) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        store_u32(
            d,
            mul_u32(canon_u32(load_u32(d), p), canon_u32(load_u32(s), p), p),
        );
    }
}

pub(super) fn tail_u32_add_scalar(dst: &mut [u8], value: u32, p: u32) {
    let c = canon_u32(value, p);
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, add_u32(canon_u32(load_u32(d), p), c, p));
    }
}

pub(super) fn tail_u32_sub_scalar(dst: &mut [u8], value: u32, p: u32) {
    let c = canon_u32(value, p);
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, sub_u32(canon_u32(load_u32(d), p), c, p));
    }
}

#[allow(clippy::many_single_char_names)]
pub(super) fn tail_u32_butterfly(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u32,
    q: u32,
    p: u32,
) {
    if c == 0 {
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = canon_u32(load_u32(l), p);
            let v = canon_u32(load_u32(h), p);
            let (lo, hi) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_u32(u, v, p), 0),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    (u, add_u32(u, v, p))
                }
            };
            store_u32(l, lo);
            store_u32(h, hi);
        }
        return;
    }
    if c == 1 {
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = canon_u32(load_u32(l), p);
            let v = canon_u32(load_u32(h), p);
            let (lo, hi) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add_u32(u, v, p), sub_u32(u, v, p)),
                ButterflyDir::AdditiveForward => {
                    let s = add_u32(u, v, p);
                    (s, add_u32(s, v, p))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u32(u, v, p);
                    (add_u32(u, s, p), s)
                }
            };
            store_u32(l, lo);
            store_u32(h, hi);
        }
        return;
    }
    for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
        let u = canon_u32(load_u32(l), p);
        let v_raw = load_u32(h);
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let w = shoup32(v_raw, c, q, p);
                (add_u32(u, w, p), sub_u32(u, w, p))
            }
            ButterflyDir::Dif => {
                let v = canon_u32(v_raw, p);
                (add_u32(u, v, p), shoup32(sub_u32(u, v, p), c, q, p))
            }
            ButterflyDir::AdditiveForward => {
                let v = canon_u32(v_raw, p);
                let s = add_u32(u, shoup32(v, c, q, p), p);
                (s, add_u32(s, v, p))
            }
            ButterflyDir::AdditiveInverse => {
                let v = canon_u32(v_raw, p);
                let s = add_u32(u, v, p);
                (add_u32(u, shoup32(s, c, q, p), p), s)
            }
        };
        store_u32(l, lo);
        store_u32(h, hi);
    }
}

pub(super) fn tail_u32_is_zero(row: &[u8], p: u32) -> bool {
    row.chunks_exact(4).all(|w| canon_u32(load_u32(w), p) == 0)
}

pub(super) fn tail_u32_is_equal(left: &[u8], right: &[u8], p: u32) -> bool {
    left.chunks_exact(4)
        .zip(right.chunks_exact(4))
        .all(|(l, r)| canon_u32(load_u32(l), p) == canon_u32(load_u32(r), p))
}

pub(super) fn tail_u32_canonicalize_assign(dst: &mut [u8], p: u32) {
    for d in dst.chunks_exact_mut(4) {
        store_u32(d, canon_u32(load_u32(d), p));
    }
}

// ---------------------------------------------------------------------------
// u64 (odd P, Montgomery REDC) shared scalar tails
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn check_u64_odd(p: u64) {
    assert!(
        p >= 3 && p % 2 == 1,
        "residue u64: modulus {p} must be odd and >= 3"
    );
}

#[must_use]
pub(super) const fn neg_inv_mod2_64(p: u64) -> u64 {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg()
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
#[must_use]
pub(super) const fn redc64_scalar(t: u128, p: u64, ninv: u64) -> u64 {
    let m = (t as u64).wrapping_mul(ninv);
    let (num, carry) = t.overflowing_add((m as u128) * (p as u128));
    let u = (num >> 64) as u64;
    if carry || u >= p {
        u.wrapping_sub(p)
    } else {
        u
    }
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
#[must_use]
pub(super) const fn mont_r_u64(p: u64) -> u64 {
    ((1u128 << 64) % (p as u128)) as u64
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
#[must_use]
pub(super) const fn mont_r2_u64(p: u64) -> u64 {
    let r = mont_r_u64(p) as u128;
    ((r * r) % (p as u128)) as u64
}

#[inline]
fn load_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("8-byte residue lane"))
}

#[inline]
fn store_u64(bytes: &mut [u8], value: u64) {
    bytes.copy_from_slice(&value.to_le_bytes());
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
const fn add_u64(a: u64, b: u64, p: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    (if s >= p as u128 { s - p as u128 } else { s }) as u64
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
const fn sub_u64(a: u64, b: u64, p: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        ((a as u128) + (p as u128) - (b as u128)) as u64
    }
}

pub(super) fn tail_u64_add_assign(dst: &mut [u8], src: &[u8], p: u64) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_u64(d, add_u64(load_u64(d) % p, load_u64(s) % p, p));
    }
}

pub(super) fn tail_u64_sub_assign(dst: &mut [u8], src: &[u8], p: u64) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        store_u64(d, sub_u64(load_u64(d) % p, load_u64(s) % p, p));
    }
}

pub(super) fn tail_u64_sub_into(dst: &mut [u8], a: &[u8], b: &[u8], p: u64) {
    for ((d, x), y) in dst
        .chunks_exact_mut(8)
        .zip(a.chunks_exact(8))
        .zip(b.chunks_exact(8))
    {
        store_u64(d, sub_u64(load_u64(x) % p, load_u64(y) % p, p));
    }
}

pub(super) fn tail_u64_mul_into(dst: &mut [u8], src: &[u8], c_mont: u64, p: u64, ninv: u64) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let t = u128::from(load_u64(s)) * u128::from(c_mont);
        store_u64(d, redc64_scalar(t, p, ninv));
    }
}

pub(super) fn tail_u64_mul_add(dst: &mut [u8], src: &[u8], c_mont: u64, p: u64, ninv: u64) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let acc = load_u64(d) % p;
        let t = u128::from(load_u64(s)) * u128::from(c_mont);
        let prod = redc64_scalar(t, p, ninv);
        store_u64(d, add_u64(acc, prod, p));
    }
}

pub(super) fn tail_u64_mul_assign(dst: &mut [u8], c_mont: u64, p: u64, ninv: u64) {
    for d in dst.chunks_exact_mut(8) {
        let t = u128::from(load_u64(d)) * u128::from(c_mont);
        store_u64(d, redc64_scalar(t, p, ninv));
    }
}

pub(super) fn tail_u64_mul_elementwise(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    r2: u64,
    p: u64,
    ninv: u64,
) {
    for ((d, x), y) in dst
        .chunks_exact_mut(8)
        .zip(a.chunks_exact(8))
        .zip(b.chunks_exact(8))
    {
        let xm = redc64_scalar(u128::from(load_u64(x)) * u128::from(r2), p, ninv);
        store_u64(
            d,
            redc64_scalar(u128::from(xm) * u128::from(load_u64(y)), p, ninv),
        );
    }
}

pub(super) fn tail_u64_mul_elementwise_assign(
    dst: &mut [u8],
    src: &[u8],
    r2: u64,
    p: u64,
    ninv: u64,
) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let dm = redc64_scalar(u128::from(load_u64(d)) * u128::from(r2), p, ninv);
        store_u64(
            d,
            redc64_scalar(u128::from(dm) * u128::from(load_u64(s)), p, ninv),
        );
    }
}

pub(super) fn tail_u64_add_scalar(dst: &mut [u8], value: u64, p: u64) {
    let c = value % p;
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, add_u64(load_u64(d) % p, c, p));
    }
}

pub(super) fn tail_u64_sub_scalar(dst: &mut [u8], value: u64, p: u64) {
    let c = value % p;
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, sub_u64(load_u64(d) % p, c, p));
    }
}

#[allow(clippy::many_single_char_names)]
pub(super) fn tail_u64_butterfly(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c_mont: u64,
    r_mont: u64,
    p: u64,
    ninv: u64,
) {
    if c_mont == 0 {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = load_u64(l) % p;
            let v = load_u64(h) % p;
            let (lo, hi) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (add_u64(u, v, p), 0),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                    (u, add_u64(u, v, p))
                }
            };
            store_u64(l, lo);
            store_u64(h, hi);
        }
        return;
    }
    if c_mont == r_mont {
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = load_u64(l) % p;
            let v = load_u64(h) % p;
            let (lo, hi) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (add_u64(u, v, p), sub_u64(u, v, p)),
                ButterflyDir::AdditiveForward => {
                    let s = add_u64(u, v, p);
                    (s, add_u64(s, v, p))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u64(u, v, p);
                    (add_u64(u, s, p), s)
                }
            };
            store_u64(l, lo);
            store_u64(h, hi);
        }
        return;
    }
    for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
        let u = load_u64(l) % p;
        let v_raw = load_u64(h);
        let (lo, hi) = match dir {
            ButterflyDir::Dit => {
                let w = redc64_scalar(u128::from(v_raw) * u128::from(c_mont), p, ninv);
                (add_u64(u, w, p), sub_u64(u, w, p))
            }
            ButterflyDir::Dif => {
                let v = v_raw % p;
                let diff = sub_u64(u, v, p);
                let w = redc64_scalar(u128::from(diff) * u128::from(c_mont), p, ninv);
                (add_u64(u, v, p), w)
            }
            ButterflyDir::AdditiveForward => {
                let v = v_raw % p;
                let w = redc64_scalar(u128::from(v) * u128::from(c_mont), p, ninv);
                let s = add_u64(u, w, p);
                (s, add_u64(s, v, p))
            }
            ButterflyDir::AdditiveInverse => {
                let v = v_raw % p;
                let s = add_u64(u, v, p);
                let w = redc64_scalar(u128::from(s) * u128::from(c_mont), p, ninv);
                (add_u64(u, w, p), s)
            }
        };
        store_u64(l, lo);
        store_u64(h, hi);
    }
}

pub(super) fn tail_u64_is_zero(row: &[u8], p: u64) -> bool {
    row.chunks_exact(8).all(|w| load_u64(w).is_multiple_of(p))
}

pub(super) fn tail_u64_is_equal(left: &[u8], right: &[u8], p: u64) -> bool {
    left.chunks_exact(8)
        .zip(right.chunks_exact(8))
        .all(|(l, r)| load_u64(l) % p == load_u64(r) % p)
}

pub(super) fn tail_u64_canonicalize_assign(dst: &mut [u8], p: u64) {
    for d in dst.chunks_exact_mut(8) {
        store_u64(d, load_u64(d) % p);
    }
}
