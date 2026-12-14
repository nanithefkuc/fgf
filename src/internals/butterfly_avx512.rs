//! Direct AVX-512 butterfly entries for `x86_64` verification and benchmarks.

use super::kernel::{ButterflyDir, Radix2Dir, tables};
use crate::kernel::x86_64::{gf8, gf16, goldilocks, mersenne31, quad_mersenne31, residue};

/// Direct Mersenne31 AVX-512 single-pair butterfly.
#[inline]
pub fn mersenne31_assign_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u32,
) {
    mersenne31::butterfly_assign_avx512(token, low, high, dir.into(), twiddle);
}

/// Direct Mersenne31 AVX-512 batched radix-2 butterfly.
#[inline]
pub fn mersenne31_rows_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u32,
) {
    mersenne31::butterfly_rows_assign_avx512(
        token,
        low,
        high,
        row_len,
        n_rows,
        dir.into(),
        twiddle,
    );
}

/// Direct Goldilocks AVX-512 single-pair butterfly.
#[inline]
pub fn goldilocks_assign_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: u64,
) {
    goldilocks::butterfly_assign_avx512(token, low, high, dir.into(), twiddle);
}

/// Direct Goldilocks AVX-512 batched radix-2 butterfly.
#[inline]
pub fn goldilocks_rows_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
) {
    goldilocks::butterfly_rows_assign_avx512(
        token,
        low,
        high,
        row_len,
        n_rows,
        dir.into(),
        twiddle,
    );
}

/// Direct `QuadMersenne31` AVX-512 single-pair butterfly.
#[inline]
pub fn quad_mersenne31_assign_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: [u32; 2],
) {
    quad_mersenne31::butterfly_assign_avx512(token, low, high, dir.into(), twiddle);
}

/// Direct `QuadMersenne31` AVX-512 batched radix-2 butterfly.
#[inline]
pub fn quad_mersenne31_rows_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> [u32; 2],
) {
    quad_mersenne31::butterfly_rows_assign_avx512(
        token,
        low,
        high,
        row_len,
        n_rows,
        dir.into(),
        twiddle,
    );
}

/// Direct 8-bit residue AVX-512 single-pair butterfly (`p <= 127`).
#[inline]
pub fn residue_u8_assign_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u8,
    p: u8,
) {
    residue::avx512::single::u8::butterfly_assign_avx512(token, low, high, dir.into(), c, p);
}

/// Direct 8-bit residue AVX-512 batched radix-2 butterfly (`p <= 127`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn residue_u8_rows_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u8,
    p: u8,
) {
    residue::avx512::single::u8::butterfly_rows_assign_avx512(
        token,
        low,
        high,
        row_len,
        n_rows,
        dir.into(),
        twiddle,
        p,
    );
}

/// Direct 32-bit residue AVX-512 single-pair butterfly (Shoup pair `(c, q)`).
#[inline]
pub fn residue_u32_assign_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c: u32,
    q: u32,
    p: u32,
) {
    residue::avx512::single::u32::butterfly_assign_avx512(token, low, high, dir.into(), c, q, p);
}

/// Direct 32-bit residue AVX-512 batched radix-2 butterfly (packed Shoup words).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn residue_u32_rows_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: u32,
) {
    residue::avx512::single::u32::butterfly_rows_assign_avx512(
        token,
        low,
        high,
        row_len,
        n_rows,
        dir.into(),
        twiddle,
        p,
    );
}

/// Direct 64-bit odd-modulus residue AVX-512 single-pair butterfly.
#[inline]
pub fn residue_u64_assign_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    c_mont: u64,
    p: u64,
) {
    residue::avx512::single::u64::butterfly_assign_avx512(token, low, high, dir.into(), c_mont, p);
}

/// Direct 64-bit odd-modulus residue AVX-512 batched radix-2 butterfly.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn residue_u64_rows_avx512(
    token: archmage::X64V4Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> u64,
    p: u64,
) {
    residue::avx512::single::u64::butterfly_rows_assign_avx512(
        token,
        low,
        high,
        row_len,
        n_rows,
        dir.into(),
        twiddle,
        p,
    );
}

/// Direct GF(2^8) AVX-512 single-pair butterfly.
#[inline]
pub fn gf8_assign_avx512(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: gf8::Prepared,
) {
    gf8::butterfly_assign_avx512(token, low, high, dir.into(), coeff);
}

/// Direct GF(2^8) AVX-512 batched radix-2 butterfly.
#[inline]
pub fn gf8_rows_avx512(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> gf8::Prepared,
) {
    gf8::butterfly_rows_assign_avx512(token, low, high, row_len, n_rows, dir.into(), twiddle);
}

/// Direct `Rijndael16` AVX-512 single-pair butterfly.
#[inline]
pub fn gf16_assign_avx512(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    coeff: tables::TowerCoeff,
) {
    gf16::butterfly_assign_avx512(token, low, high, dir.into(), coeff);
}

/// Direct `Rijndael16` AVX-512 batched radix-2 butterfly.
#[inline]
pub fn gf16_rows_avx512(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> tables::TowerCoeff,
) {
    gf16::butterfly_rows_assign_avx512(token, low, high, row_len, n_rows, dir.into(), twiddle);
}
