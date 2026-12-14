//! Differential tests for all `residue` AVX2 and AVX-512 kernels:
//! - Delayed-reduction `u32` matrix kernels (`with` and `at`)
//! - `u8` (`P <= 127`), `u32` (Shoup + narrow Barrett), and `u64` (odd `P`, Montgomery REDC)
//!   single-row and butterfly operations checked against independent `u128 % p` arithmetic.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::tests::tier_gate;
use crate::kernel::x86_64 as x86;
use crate::kernel::x86_64::residue::U32Params;
use archmage::X64V3Token;
#[cfg(feature = "simd512")]
use archmage::X64V4Token;

use super::{
    ALL_BUTTERFLY_DIRS, ALL_RADIX2_DIRS, OwnedMatrix, radix2_to_butterfly_dir, scattered_row_buf,
};

const U8_MODS: &[u8] = &[17, 101, 127];
const U8_LENS: &[usize] = &[0, 1, 15, 31, 32, 33, 64, 65, 97];
const U32_MODS: &[u32] = &[17, 65_521, 1_000_000_007];
const U32_LENS: &[usize] = &[0, 4, 16, 20, 32, 36, 64, 68, 132];
const U64_MODS: &[u64] = &[3, 65_537, (1u64 << 61) - 1, u64::MAX - 58];
const U64_LENS: &[usize] = &[0, 8, 16, 24, 32, 40, 64, 72, 136];

#[allow(clippy::cast_possible_truncation)]
fn tw_u8_17(r: usize) -> u8 {
    ((r as u32 * 11 + 1) % 17) as u8
}
#[allow(clippy::cast_possible_truncation)]
fn tw_u8_101(r: usize) -> u8 {
    ((r as u32 * 11 + 1) % 101) as u8
}
#[allow(clippy::cast_possible_truncation)]
fn tw_u8_127(r: usize) -> u8 {
    ((r as u32 * 11 + 1) % 127) as u8
}
const U8_TW: [fn(usize) -> u8; 3] = [tw_u8_17, tw_u8_101, tw_u8_127];

#[allow(clippy::cast_possible_truncation)]
fn shoup_pack_u32(r: usize, p: u32) -> u64 {
    let c = (r as u32 * 11 + 1) % p;
    u64::from(c) | (u64::from(shoup_q32(c, p)) << 32)
}
fn tw_u32_0(r: usize) -> u64 {
    shoup_pack_u32(r, U32_MODS[0])
}
fn tw_u32_1(r: usize) -> u64 {
    shoup_pack_u32(r, U32_MODS[1])
}
fn tw_u32_2(r: usize) -> u64 {
    shoup_pack_u32(r, U32_MODS[2])
}
const U32_TW: [fn(usize) -> u64; 3] = [tw_u32_0, tw_u32_1, tw_u32_2];

fn tw_u64_0(r: usize) -> u64 {
    mont_c64((r as u64 * 11 + 1) % U64_MODS[0], U64_MODS[0])
}
fn tw_u64_1(r: usize) -> u64 {
    mont_c64((r as u64 * 11 + 1) % U64_MODS[1], U64_MODS[1])
}
fn tw_u64_2(r: usize) -> u64 {
    mont_c64((r as u64 * 11 + 1) % U64_MODS[2], U64_MODS[2])
}
fn tw_u64_3(r: usize) -> u64 {
    mont_c64((r as u64 * 11 + 1) % U64_MODS[3], U64_MODS[3])
}
const U64_TW: [fn(usize) -> u64; 4] = [tw_u64_0, tw_u64_1, tw_u64_2, tw_u64_3];

#[allow(clippy::cast_possible_truncation)]
fn shoup_q32(c: u32, p: u32) -> u32 {
    ((u64::from(c) << 32) / u64::from(p)) as u32
}

#[allow(clippy::cast_possible_truncation)]
fn mont_c64(c: u64, p: u64) -> u64 {
    ((u128::from(c % p) << 64) % u128::from(p)) as u64
}

fn load_u32_at(b: &[u8], i: usize) -> u128 {
    u128::from(u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn load_u64_at(b: &[u8], i: usize) -> u128 {
    u128::from(u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap()))
}

fn fill_u8(len: usize, p: u8, seed: usize, canon_only: bool) -> Vec<u8> {
    let vals = if canon_only {
        [0, 1, p - 1, p / 2, 7 % p, 13 % p]
    } else {
        [0, 1, p - 1, p, p.saturating_add(1), 255]
    };
    (0..len)
        .map(|i| vals[(i * 5 + seed) % vals.len()])
        .collect()
}

fn fill_u32(byte_len: usize, p: u32, seed: usize, canon_only: bool) -> Vec<u8> {
    let vals = if canon_only {
        [0, 1, 2, p - 1, p / 2, 0x53 % p]
    } else {
        [0, 1, p - 1, p, p.wrapping_add(1), u32::MAX]
    };
    let n = byte_len / 4;
    let mut out = Vec::with_capacity(byte_len);
    for i in 0..n {
        out.extend_from_slice(&vals[(i * 3 + seed) % vals.len()].to_le_bytes());
    }
    out
}

fn fill_u64(byte_len: usize, p: u64, seed: usize, canon_only: bool) -> Vec<u8> {
    let vals = if canon_only {
        [0, 1, 2, p - 1, p / 2, 0x53 % p]
    } else {
        [0, 1, p - 1, p, p.wrapping_add(1), u64::MAX]
    };
    let n = byte_len / 8;
    let mut out = Vec::with_capacity(byte_len);
    for i in 0..n {
        out.extend_from_slice(&vals[(i * 3 + seed) % vals.len()].to_le_bytes());
    }
    out
}

fn ref_butterfly_word(
    lo: u128,
    hi: u128,
    twiddle: u128,
    modulus: u128,
    dir: ButterflyDir,
) -> (u128, u128) {
    let add = |x: u128, y: u128| (x + y) % modulus;
    let sub = |x: u128, y: u128| (x + modulus - y) % modulus;
    let mul = |x: u128, y: u128| (x * y) % modulus;
    match dir {
        ButterflyDir::Dit => {
            let prod = mul(twiddle, hi);
            (add(lo, prod), sub(lo, prod))
        }
        ButterflyDir::Dif => (add(lo, hi), mul(twiddle, sub(lo, hi))),
        ButterflyDir::AdditiveForward => {
            let out_lo = add(lo, mul(twiddle, hi));
            (out_lo, add(out_lo, hi))
        }
        ButterflyDir::AdditiveInverse => {
            let out_hi = add(lo, hi);
            (add(lo, mul(twiddle, out_hi)), out_hi)
        }
    }
}

fn ref_matrix_u32(
    want: &mut [u8],
    offsets: &[usize],
    row_len: usize,
    srcs: &[&[u8]],
    coeffs: &[u64],
    p: u32,
    overwrite: bool,
) {
    if !overwrite && srcs.is_empty() {
        return;
    }
    let nrows = offsets.len();
    let pw = u64::from(p);
    for (r, &start) in offsets.iter().enumerate() {
        let dst = &mut want[start..start + row_len];
        for (idx, lane) in dst.chunks_exact_mut(4).enumerate() {
            let mut acc = if overwrite {
                0u64
            } else {
                u64::from(u32::from_le_bytes(lane.try_into().unwrap())) % pw
            };
            for (s, src) in srcs.iter().enumerate() {
                let off = idx * 4;
                let x = u64::from(u32::from_le_bytes(src[off..off + 4].try_into().unwrap())) % pw;
                let c = coeffs[s * nrows + r] % pw;
                acc = (acc + x * c) % pw;
            }
            #[allow(clippy::cast_possible_truncation)]
            lane.copy_from_slice(&(acc as u32).to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_lines)]
fn drive_u32_matrix(
    label: &str,
    overwrite: bool,
    scattered: bool,
    run: impl Fn(&mut [u8], usize, &[usize], &OwnedMatrix<u64>, u32),
) {
    for &p in &[65_521u32, 1_000_000_007u32] {
        for &row_len in &[0usize, 4, 16, 32, 36, 64, 68, 132] {
            for nrows in [1usize, 3, 5] {
                for nsrcs in [0usize, 1, 3, 7] {
                    let srcs_owned: Vec<Vec<u8>> = (0..nsrcs)
                        .map(|s| fill_u32(row_len, p, s + 2, false))
                        .collect();
                    let mut coeffs = Vec::with_capacity(nsrcs * nrows);
                    for s in 0..nsrcs {
                        for r in 0..nrows {
                            coeffs.push(
                                (u64::from(p) - 1 - ((s * 7 + r * 11) as u64)) % u64::from(p),
                            );
                        }
                    }
                    let matrix = OwnedMatrix {
                        nrows,
                        coeffs: coeffs.clone(),
                        srcs: srcs_owned,
                    };
                    let src_refs: Vec<&[u8]> = matrix.srcs.iter().map(Vec::as_slice).collect();
                    let (mut got, offsets) = if scattered {
                        scattered_row_buf(nrows, row_len, 12, 0xB0_00 + row_len as u64)
                    } else {
                        let b = fill_u32(nrows * row_len, p, 5, false);
                        let offs: Vec<usize> = (0..nrows).map(|r| r * row_len).collect();
                        (b, offs)
                    };
                    let mut want = got.clone();
                    run(&mut got, row_len, &offsets, &matrix, p);
                    ref_matrix_u32(
                        &mut want, &offsets, row_len, &src_refs, &coeffs, p, overwrite,
                    );
                    assert_eq!(
                        got, want,
                        "{label} p={p} rl={row_len} nr={nrows} ns={nsrcs}"
                    );
                }
            }
        }
    }
}

#[test]
fn residue_avx2_matrix_entries_match_u128_oracle() {
    tier_gate::run_entry(
        x86::residue::avx2::matrix::mul_add_matrix_avx2_with,
        |t: X64V3Token, e| {
            drive_u32_matrix("res avx2 add_with", false, false, |d, rl, o, m, p| {
                e(t, d, rl, o.len(), m, p);
            });
        },
    );
    tier_gate::run_entry(
        x86::residue::avx2::matrix::mul_into_matrix_avx2_with,
        |t: X64V3Token, e| {
            drive_u32_matrix("res avx2 into_with", true, false, |d, rl, o, m, p| {
                e(t, d, rl, o.len(), m, p);
            });
        },
    );
    tier_gate::run_entry(
        x86::residue::avx2::matrix::mul_add_matrix_avx2_at,
        |t: X64V3Token, e| {
            drive_u32_matrix("res avx2 add_at", false, true, |d, rl, o, m, p| {
                e(t, d, o, rl, m, p);
            });
        },
    );
    tier_gate::run_entry(
        x86::residue::avx2::matrix::mul_into_matrix_avx2_at,
        |t: X64V3Token, e| {
            drive_u32_matrix("res avx2 into_at", true, true, |d, rl, o, m, p| {
                e(t, d, o, rl, m, p);
            });
        },
    );
}

#[cfg(feature = "simd512")]
#[test]
fn residue_avx512_matrix_entries_match_u128_oracle() {
    tier_gate::run_entry(
        x86::residue::avx512::matrix::mul_add_matrix_avx512_with,
        |t: X64V4Token, e| {
            drive_u32_matrix("res avx512 add_with", false, false, |d, rl, o, m, p| {
                e(t, d, rl, o.len(), m, p);
            });
        },
    );
    tier_gate::run_entry(
        x86::residue::avx512::matrix::mul_into_matrix_avx512_with,
        |t: X64V4Token, e| {
            drive_u32_matrix("res avx512 into_with", true, false, |d, rl, o, m, p| {
                e(t, d, rl, o.len(), m, p);
            });
        },
    );
    tier_gate::run_entry(
        x86::residue::avx512::matrix::mul_add_matrix_avx512_at,
        |t: X64V4Token, e| {
            drive_u32_matrix("res avx512 add_at", false, true, |d, rl, o, m, p| {
                e(t, d, o, rl, m, p);
            });
        },
    );
    tier_gate::run_entry(
        x86::residue::avx512::matrix::mul_into_matrix_avx512_at,
        |t: X64V4Token, e| {
            drive_u32_matrix("res avx512 into_at", true, true, |d, rl, o, m, p| {
                e(t, d, o, rl, m, p);
            });
        },
    );
}

// ---------------------------------------------------------------------------
// u8 single-row differential helpers
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_bin(kernel: impl Fn(&mut [u8], &[u8], u8), add: bool) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            let b = fill_u8(len, p, 3, false);
            let mut got = a.clone();
            kernel(&mut got, &b, p);
            let want: Vec<u8> = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| {
                    let xr = u16::from(x % p);
                    let yr = u16::from(y % p);
                    ((if add { xr + yr } else { xr + pw - yr }) % pw) as u8
                })
                .collect();
            assert_eq!(got, want, "u8 bin add={add} p={p} len={len}");
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_sub_into(kernel: impl Fn(&mut [u8], &[u8], &[u8], u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            let b = fill_u8(len, p, 4, false);
            let mut got = vec![0xFFu8; len];
            kernel(&mut got, &a, &b, p);
            let want: Vec<u8> = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| ((u16::from(x % p) + pw - u16::from(y % p)) % pw) as u8)
                .collect();
            assert_eq!(got, want, "u8 sub_into p={p} len={len}");
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_mul_into(kernel: impl Fn(&mut [u8], &[u8], u8, u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let b = fill_u8(len, p, 3, false);
            for &c in &[0u8, 1, 7 % p, p - 1, p, 250] {
                let cc = u16::from(c % p);
                let mut got = vec![0xFFu8; len];
                kernel(&mut got, &b, c, p);
                let want: Vec<u8> = b
                    .iter()
                    .map(|&y| ((u16::from(y % p) * cc) % pw) as u8)
                    .collect();
                assert_eq!(got, want, "u8 mul_into p={p} len={len} c={c}");
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_mul_add(kernel: impl Fn(&mut [u8], &[u8], u8, u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            let a_can = fill_u8(len, p, 1, true);
            let b = fill_u8(len, p, 3, false);
            for &c in &[0u8, 1, 7 % p, p - 1, p, 250] {
                let cc = u16::from(c % p);
                let dst_src = if c % p == 0 { &a_can } else { &a };
                let mut got = dst_src.clone();
                kernel(&mut got, &b, c, p);
                let want: Vec<u8> = dst_src
                    .iter()
                    .zip(&b)
                    .map(|(&x, &y)| ((u16::from(x % p) + u16::from(y % p) * cc) % pw) as u8)
                    .collect();
                assert_eq!(got, want, "u8 mul_add p={p} len={len} c={c}");
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_mul_assign(kernel: impl Fn(&mut [u8], u8, u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            for &c in &[0u8, 1, 7 % p, p - 1, p, 250] {
                let cc = u16::from(c % p);
                let mut got = a.clone();
                kernel(&mut got, c, p);
                let want: Vec<u8> = a
                    .iter()
                    .map(|&x| ((u16::from(x % p) * cc) % pw) as u8)
                    .collect();
                assert_eq!(got, want, "u8 mul_assign p={p} len={len} c={c}");
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_elemwise(kernel: impl Fn(&mut [u8], &[u8], &[u8], u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 2, false);
            let b = fill_u8(len, p, 5, false);
            let mut got = vec![0xFFu8; len];
            kernel(&mut got, &a, &b, p);
            let want: Vec<u8> = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| ((u16::from(x % p) * u16::from(y % p)) % pw) as u8)
                .collect();
            assert_eq!(got, want, "u8 elem p={p} len={len}");
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_elemwise_assign(kernel: impl Fn(&mut [u8], &[u8], u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 2, false);
            let b = fill_u8(len, p, 5, false);
            let mut got = a.clone();
            kernel(&mut got, &b, p);
            let want: Vec<u8> = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| ((u16::from(x % p) * u16::from(y % p)) % pw) as u8)
                .collect();
            assert_eq!(got, want, "u8 elem_assign p={p} len={len}");
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn diff_u8_scalar(add: bool, kernel: impl Fn(&mut [u8], u8, u8)) {
    for &p in U8_MODS {
        let pw = u16::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            for &c in &[0u8, 1, p - 1, p, 250] {
                let cc = u16::from(c % p);
                let mut got = a.clone();
                kernel(&mut got, c, p);
                let want: Vec<u8> = a
                    .iter()
                    .map(|&x| {
                        let xr = u16::from(x % p);
                        ((if add { xr + cc } else { xr + pw - cc }) % pw) as u8
                    })
                    .collect();
                assert_eq!(got, want, "u8 scalar add={add} p={p} len={len} c={c}");
            }
        }
    }
}

fn diff_u8_bfly(kernel: impl Fn(&mut [u8], &mut [u8], ButterflyDir, u8, u8)) {
    for &p in U8_MODS {
        let pw = u128::from(p);
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            let b = fill_u8(len, p, 4, false);
            for &c in &[0u8, 1, 7 % p, p - 1, p, 250] {
                for &dir in &ALL_BUTTERFLY_DIRS {
                    let mut lo = a.clone();
                    let mut hi = b.clone();
                    kernel(&mut lo, &mut hi, dir, c, p);
                    for (i, (&ul, &vh)) in lo.iter().zip(&hi).enumerate() {
                        let (el, eh) = ref_butterfly_word(
                            u128::from(a[i] % p),
                            u128::from(b[i] % p),
                            u128::from(c % p),
                            pw,
                            dir,
                        );
                        assert_eq!(u128::from(ul), el);
                        assert_eq!(u128::from(vh), eh);
                    }
                }
            }
        }
    }
}

fn diff_u8_bfly_rows(
    kernel: impl Fn(&mut [u8], &mut [u8], usize, usize, Radix2Dir, fn(usize) -> u8, u8),
) {
    for (&p, &tw) in U8_MODS.iter().zip(&U8_TW) {
        let pw = u128::from(p);
        for &rl in &[1usize, 17, 33, 65] {
            let nrows = 4usize;
            for &dir in &ALL_RADIX2_DIRS {
                let mut lo = fill_u8(rl * nrows, p, 2, false);
                let mut hi = fill_u8(rl * nrows, p, 5, false);
                let orig_lo = lo.clone();
                let orig_hi = hi.clone();
                kernel(&mut lo, &mut hi, rl, nrows, dir, tw, p);
                let bdir = radix2_to_butterfly_dir(dir);
                for r in 0..nrows {
                    let w = u128::from(tw(r));
                    for c in 0..rl {
                        let idx = r * rl + c;
                        let (el, eh) = ref_butterfly_word(
                            u128::from(orig_lo[idx] % p),
                            u128::from(orig_hi[idx] % p),
                            w,
                            pw,
                            bdir,
                        );
                        assert_eq!(u128::from(lo[idx]), el);
                        assert_eq!(u128::from(hi[idx]), eh);
                    }
                }
            }
        }
    }
}

fn diff_u8_is_zero(kernel: impl Fn(&[u8], u8) -> bool) {
    for &p in U8_MODS {
        for &len in U8_LENS {
            let mut zeros: Vec<u8> = (0..len).map(|i| if i % 2 == 0 { p } else { 0 }).collect();
            assert!(kernel(&zeros, p));
            if len > 0 {
                zeros[len - 1] = 1;
                assert!(!kernel(&zeros, p));
            }
        }
    }
}

fn diff_u8_is_equal(kernel: impl Fn(&[u8], &[u8], u8) -> bool) {
    for &p in U8_MODS {
        for &len in U8_LENS {
            let a = fill_u8(len, p, 1, false);
            let a_canon: Vec<u8> = a.iter().map(|&x| x % p).collect();
            assert!(kernel(&a, &a_canon, p));
            if len > 0 {
                let mut diff = a_canon;
                diff[len - 1] = (diff[len - 1] + 1) % p;
                assert!(!kernel(&a, &diff, p));
            }
        }
    }
}

fn diff_u8_canon(kernel: impl Fn(&mut [u8], u8)) {
    for &p in U8_MODS {
        for &len in U8_LENS {
            let mut got = fill_u8(len, p, 1, false);
            let want: Vec<u8> = got.iter().map(|&x| x % p).collect();
            kernel(&mut got, p);
            assert_eq!(got, want);
        }
    }
}

// ---------------------------------------------------------------------------
// u32 single-row differential helpers
// ---------------------------------------------------------------------------

fn diff_u32_bin(kernel: impl Fn(&mut [u8], &[u8], u32), add: bool) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            let b = fill_u32(len, p, 4, false);
            let mut got = a.clone();
            kernel(&mut got, &b, p);
            for i in 0..n {
                let xr = load_u32_at(&a, i) % pw;
                let yr = load_u32_at(&b, i) % pw;
                let exp = if add {
                    (xr + yr) % pw
                } else {
                    (xr + pw - yr) % pw
                };
                assert_eq!(load_u32_at(&got, i), exp);
            }
        }
    }
}

fn diff_u32_sub_into(kernel: impl Fn(&mut [u8], &[u8], &[u8], u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 2, false);
            let b = fill_u32(len, p, 5, false);
            let mut got = vec![0xFFu8; len];
            kernel(&mut got, &a, &b, p);
            for i in 0..n {
                assert_eq!(
                    load_u32_at(&got, i),
                    (load_u32_at(&a, i) % pw + pw - load_u32_at(&b, i) % pw) % pw
                );
            }
        }
    }
}

fn diff_u32_mul_into(kernel: impl Fn(&mut [u8], &[u8], u32, u32, u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let b = fill_u32(len, p, 4, false);
            for &c in &[0u32, 1, 7 % p, p - 1] {
                let q = shoup_q32(c, p);
                let mut got = vec![0xFFu8; len];
                kernel(&mut got, &b, c, q, p);
                for i in 0..n {
                    assert_eq!(
                        load_u32_at(&got, i),
                        ((load_u32_at(&b, i) % pw) * u128::from(c)) % pw
                    );
                }
            }
        }
    }
}

fn diff_u32_mul_add(kernel: impl Fn(&mut [u8], &[u8], u32, u32, u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            let a_can = fill_u32(len, p, 2, true);
            let b = fill_u32(len, p, 4, false);
            for &c in &[0u32, 1, 7 % p, p - 1] {
                let q = shoup_q32(c, p);
                let dst_src = if c == 0 { &a_can } else { &a };
                let mut got = dst_src.clone();
                kernel(&mut got, &b, c, q, p);
                for i in 0..n {
                    assert_eq!(
                        load_u32_at(&got, i),
                        (load_u32_at(dst_src, i) + load_u32_at(&b, i) * u128::from(c)) % pw
                    );
                }
            }
        }
    }
}

fn diff_u32_mul_assign(kernel: impl Fn(&mut [u8], u32, u32, u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            for &c in &[0u32, 1, 7 % p, p - 1] {
                let q = shoup_q32(c, p);
                let mut got = a.clone();
                kernel(&mut got, c, q, p);
                for i in 0..n {
                    assert_eq!(
                        load_u32_at(&got, i),
                        ((load_u32_at(&a, i) % pw) * u128::from(c)) % pw
                    );
                }
            }
        }
    }
}

fn diff_u32_elemwise(kernel: impl Fn(&mut [u8], &[u8], &[u8], U32Params)) {
    for &p in U32_MODS {
        let params = U32Params::new(p);
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            let b = fill_u32(len, p, 4, false);
            let mut got = vec![0xFFu8; len];
            kernel(&mut got, &a, &b, params);
            for i in 0..n {
                assert_eq!(
                    load_u32_at(&got, i),
                    ((load_u32_at(&a, i) % pw) * (load_u32_at(&b, i) % pw)) % pw
                );
            }
        }
    }
}

fn diff_u32_elemwise_assign(kernel: impl Fn(&mut [u8], &[u8], U32Params)) {
    for &p in U32_MODS {
        let params = U32Params::new(p);
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            let b = fill_u32(len, p, 4, false);
            let mut got = a.clone();
            kernel(&mut got, &b, params);
            for i in 0..n {
                assert_eq!(
                    load_u32_at(&got, i),
                    ((load_u32_at(&a, i) % pw) * (load_u32_at(&b, i) % pw)) % pw
                );
            }
        }
    }
}

fn diff_u32_scalar(add: bool, kernel: impl Fn(&mut [u8], u32, u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            for &sc in &[0u32, 1, p.wrapping_add(5), u32::MAX] {
                let s = u128::from(sc % p);
                let mut got = a.clone();
                kernel(&mut got, sc, p);
                for i in 0..n {
                    let xr = load_u32_at(&a, i) % pw;
                    let exp = if add {
                        (xr + s) % pw
                    } else {
                        (xr + pw - s) % pw
                    };
                    assert_eq!(load_u32_at(&got, i), exp);
                }
            }
        }
    }
}

fn diff_u32_bfly(kernel: impl Fn(&mut [u8], &mut [u8], ButterflyDir, u32, u32, u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            let b = fill_u32(len, p, 4, false);
            for &c in &[0u32, 1, 7 % p, p - 1] {
                let q = shoup_q32(c, p);
                let cw = u128::from(c);
                for &dir in &ALL_BUTTERFLY_DIRS {
                    let mut lo = a.clone();
                    let mut hi = b.clone();
                    kernel(&mut lo, &mut hi, dir, c, q, p);
                    for i in 0..n {
                        let (el, eh) = ref_butterfly_word(
                            load_u32_at(&a, i) % pw,
                            load_u32_at(&b, i) % pw,
                            cw,
                            pw,
                            dir,
                        );
                        assert_eq!(load_u32_at(&lo, i), el);
                        assert_eq!(load_u32_at(&hi, i), eh);
                    }
                }
            }
        }
    }
}

fn diff_u32_bfly_rows(
    kernel: impl Fn(&mut [u8], &mut [u8], usize, usize, Radix2Dir, fn(usize) -> u64, u32),
) {
    for (&p, &tw) in U32_MODS.iter().zip(&U32_TW) {
        let pw = u128::from(p);
        for &rl in &[4usize, 20, 36, 68] {
            let nrows = 4usize;
            for &dir in &ALL_RADIX2_DIRS {
                let mut lo = fill_u32(rl * nrows, p, 2, false);
                let mut hi = fill_u32(rl * nrows, p, 6, false);
                let orig_lo = lo.clone();
                let orig_hi = hi.clone();
                kernel(&mut lo, &mut hi, rl, nrows, dir, tw, p);
                let bdir = radix2_to_butterfly_dir(dir);
                let elems = rl / 4;
                for r in 0..nrows {
                    let w = u128::from(tw(r) & 0xFFFF_FFFF);
                    for c in 0..elems {
                        let i = r * elems + c;
                        let (el, eh) = ref_butterfly_word(
                            load_u32_at(&orig_lo, i) % pw,
                            load_u32_at(&orig_hi, i) % pw,
                            w,
                            pw,
                            bdir,
                        );
                        assert_eq!(load_u32_at(&lo, i), el);
                        assert_eq!(load_u32_at(&hi, i), eh);
                    }
                }
            }
        }
    }
}

fn diff_u32_is_zero(kernel: impl Fn(&[u8], u32) -> bool) {
    for &p in U32_MODS {
        for &len in U32_LENS {
            let n = len / 4;
            let mut zeros = vec![0u8; len];
            for i in 0..n {
                let w = if i % 2 == 0 { p } else { 0 };
                zeros[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            assert!(kernel(&zeros, p));
            if n > 0 {
                zeros[len - 4..].copy_from_slice(&1u32.to_le_bytes());
                assert!(!kernel(&zeros, p));
            }
        }
    }
}

fn diff_u32_is_equal(kernel: impl Fn(&[u8], &[u8], u32) -> bool) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let a = fill_u32(len, p, 1, false);
            let mut a_canon = vec![0u8; len];
            for i in 0..n {
                #[allow(clippy::cast_possible_truncation)]
                let w = (load_u32_at(&a, i) % pw) as u32;
                a_canon[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            assert!(kernel(&a, &a_canon, p));
            if n > 0 {
                let mut diff = a_canon;
                #[allow(clippy::cast_possible_truncation)]
                diff[len - 4..]
                    .copy_from_slice(&(((load_u32_at(&a, n - 1) + 1) % pw) as u32).to_le_bytes());
                assert!(!kernel(&a, &diff, p));
            }
        }
    }
}

fn diff_u32_canon(kernel: impl Fn(&mut [u8], u32)) {
    for &p in U32_MODS {
        let pw = u128::from(p);
        for &len in U32_LENS {
            let n = len / 4;
            let mut got = fill_u32(len, p, 1, false);
            let orig = got.clone();
            kernel(&mut got, p);
            for i in 0..n {
                assert_eq!(load_u32_at(&got, i), load_u32_at(&orig, i) % pw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// u64 single-row differential helpers
// ---------------------------------------------------------------------------

fn diff_u64_bin(kernel: impl Fn(&mut [u8], &[u8], u64), add: bool) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 1, false);
            let b = fill_u64(len, p, 4, false);
            let mut got = a.clone();
            kernel(&mut got, &b, p);
            for i in 0..n {
                let xr = load_u64_at(&a, i) % pw;
                let yr = load_u64_at(&b, i) % pw;
                let exp = if add {
                    (xr + yr) % pw
                } else {
                    (xr + pw - yr) % pw
                };
                assert_eq!(load_u64_at(&got, i), exp);
            }
        }
    }
}

fn diff_u64_sub_into(kernel: impl Fn(&mut [u8], &[u8], &[u8], u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 2, false);
            let b = fill_u64(len, p, 5, false);
            let mut got = vec![0xFFu8; len];
            kernel(&mut got, &a, &b, p);
            for i in 0..n {
                assert_eq!(
                    load_u64_at(&got, i),
                    (load_u64_at(&a, i) % pw + pw - load_u64_at(&b, i) % pw) % pw
                );
            }
        }
    }
}

fn diff_u64_mul_into(kernel: impl Fn(&mut [u8], &[u8], u64, u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let b_can = fill_u64(len, p, 3, true);
            for &c in &[0u64, 1, 7 % p, p - 1] {
                let cm = mont_c64(c, p);
                let mut got = vec![0xFFu8; len];
                kernel(&mut got, &b_can, cm, p);
                for i in 0..n {
                    assert_eq!(
                        load_u64_at(&got, i),
                        (load_u64_at(&b_can, i) * u128::from(c)) % pw
                    );
                }
            }
        }
    }
}

fn diff_u64_mul_add(kernel: impl Fn(&mut [u8], &[u8], u64, u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 1, false);
            let b_can = fill_u64(len, p, 3, true);
            for &c in &[0u64, 1, 7 % p, p - 1] {
                let cm = mont_c64(c, p);
                let mut got = a.clone();
                kernel(&mut got, &b_can, cm, p);
                for i in 0..n {
                    assert_eq!(
                        load_u64_at(&got, i),
                        (load_u64_at(&a, i) + load_u64_at(&b_can, i) * u128::from(c)) % pw
                    );
                }
            }
        }
    }
}

fn diff_u64_mul_assign(kernel: impl Fn(&mut [u8], u64, u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let b_can = fill_u64(len, p, 3, true);
            for &c in &[0u64, 1, 7 % p, p - 1] {
                let cm = mont_c64(c, p);
                let mut got = b_can.clone();
                kernel(&mut got, cm, p);
                for i in 0..n {
                    assert_eq!(
                        load_u64_at(&got, i),
                        (load_u64_at(&b_can, i) * u128::from(c)) % pw
                    );
                }
            }
        }
    }
}

fn diff_u64_elemwise(kernel: impl Fn(&mut [u8], &[u8], &[u8], u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 1, false);
            let b = fill_u64(len, p, 4, false);
            let mut got = vec![0xFFu8; len];
            kernel(&mut got, &a, &b, p);
            for i in 0..n {
                assert_eq!(
                    load_u64_at(&got, i),
                    ((load_u64_at(&a, i) % pw) * (load_u64_at(&b, i) % pw)) % pw
                );
            }
        }
    }
}

fn diff_u64_elemwise_assign(kernel: impl Fn(&mut [u8], &[u8], u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 1, false);
            let b = fill_u64(len, p, 4, false);
            let mut got = a.clone();
            kernel(&mut got, &b, p);
            for i in 0..n {
                assert_eq!(
                    load_u64_at(&got, i),
                    ((load_u64_at(&a, i) % pw) * (load_u64_at(&b, i) % pw)) % pw
                );
            }
        }
    }
}

fn diff_u64_scalar(add: bool, kernel: impl Fn(&mut [u8], u64, u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 1, false);
            for &sc in &[0u64, 1, p.wrapping_add(5), u64::MAX] {
                let s = u128::from(sc % p);
                let mut got = a.clone();
                kernel(&mut got, sc, p);
                for i in 0..n {
                    let xr = load_u64_at(&a, i) % pw;
                    let exp = if add {
                        (xr + s) % pw
                    } else {
                        (xr + pw - s) % pw
                    };
                    assert_eq!(load_u64_at(&got, i), exp);
                }
            }
        }
    }
}

fn diff_u64_bfly(kernel: impl Fn(&mut [u8], &mut [u8], ButterflyDir, u64, u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a_can = fill_u64(len, p, 2, true);
            let b_can = fill_u64(len, p, 4, true);
            for &c in &[0u64, 1, 7 % p, p - 1] {
                let cm = mont_c64(c, p);
                let cw = u128::from(c);
                for &dir in &ALL_BUTTERFLY_DIRS {
                    let mut lo = a_can.clone();
                    let mut hi = b_can.clone();
                    kernel(&mut lo, &mut hi, dir, cm, p);
                    for i in 0..n {
                        let (el, eh) = ref_butterfly_word(
                            load_u64_at(&a_can, i),
                            load_u64_at(&b_can, i),
                            cw,
                            pw,
                            dir,
                        );
                        assert_eq!(load_u64_at(&lo, i), el);
                        assert_eq!(load_u64_at(&hi, i), eh);
                    }
                }
            }
        }
    }
}

fn diff_u64_bfly_rows(
    kernel: impl Fn(&mut [u8], &mut [u8], usize, usize, Radix2Dir, fn(usize) -> u64, u64),
) {
    for (&p, &tw) in U64_MODS.iter().zip(&U64_TW) {
        let pw = u128::from(p);
        for &rl in &[8usize, 24, 40, 72] {
            let nrows = 4usize;
            for &dir in &ALL_RADIX2_DIRS {
                let mut lo = fill_u64(rl * nrows, p, 2, true);
                let mut hi = fill_u64(rl * nrows, p, 6, true);
                let orig_lo = lo.clone();
                let orig_hi = hi.clone();
                kernel(&mut lo, &mut hi, rl, nrows, dir, tw, p);
                let bdir = radix2_to_butterfly_dir(dir);
                let elems = rl / 8;
                for r in 0..nrows {
                    let w = u128::from((r as u64 * 11 + 1) % p);
                    for c in 0..elems {
                        let i = r * elems + c;
                        let (el, eh) = ref_butterfly_word(
                            load_u64_at(&orig_lo, i),
                            load_u64_at(&orig_hi, i),
                            w,
                            pw,
                            bdir,
                        );
                        assert_eq!(load_u64_at(&lo, i), el);
                        assert_eq!(load_u64_at(&hi, i), eh);
                    }
                }
            }
        }
    }
}

fn diff_u64_is_zero(kernel: impl Fn(&[u8], u64) -> bool) {
    for &p in U64_MODS {
        for &len in U64_LENS {
            let n = len / 8;
            let mut zeros = vec![0u8; len];
            for i in 0..n {
                let w = if i % 2 == 0 { p } else { 0 };
                zeros[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
            assert!(kernel(&zeros, p));
            if n > 0 {
                zeros[len - 8..].copy_from_slice(&1u64.to_le_bytes());
                assert!(!kernel(&zeros, p));
            }
        }
    }
}

fn diff_u64_is_equal(kernel: impl Fn(&[u8], &[u8], u64) -> bool) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let a = fill_u64(len, p, 1, false);
            let mut a_canon = vec![0u8; len];
            for i in 0..n {
                #[allow(clippy::cast_possible_truncation)]
                let w = (load_u64_at(&a, i) % pw) as u64;
                a_canon[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
            assert!(kernel(&a, &a_canon, p));
            if n > 0 {
                let mut diff = a_canon;
                #[allow(clippy::cast_possible_truncation)]
                diff[len - 8..]
                    .copy_from_slice(&(((load_u64_at(&a, n - 1) + 1) % pw) as u64).to_le_bytes());
                assert!(!kernel(&a, &diff, p));
            }
        }
    }
}

fn diff_u64_canon(kernel: impl Fn(&mut [u8], u64)) {
    for &p in U64_MODS {
        let pw = u128::from(p);
        for &len in U64_LENS {
            let n = len / 8;
            let mut got = fill_u64(len, p, 1, false);
            let orig = got.clone();
            kernel(&mut got, p);
            for i in 0..n {
                assert_eq!(load_u64_at(&got, i), load_u64_at(&orig, i) % pw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Explicit per-entry tests across AVX2 (v3) and AVX-512 (v4)
// ---------------------------------------------------------------------------

#[test]
fn residue_avx2_u8_entries_match_u128_oracle() {
    use x86::residue::avx2::single::u8 as u8k;
    tier_gate::run_entry(u8k::add_assign_avx2, |t: X64V3Token, e| {
        diff_u8_bin(|d, s, p| e(t, d, s, p), true);
    });
    tier_gate::run_entry(u8k::sub_assign_avx2, |t: X64V3Token, e| {
        diff_u8_bin(|d, s, p| e(t, d, s, p), false);
    });
    tier_gate::run_entry(u8k::sub_into_avx2, |t: X64V3Token, e| {
        diff_u8_sub_into(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u8k::mul_into_avx2, |t: X64V3Token, e| {
        diff_u8_mul_into(|d, s, c, p| e(t, d, s, c, p));
    });
    tier_gate::run_entry(u8k::mul_add_avx2, |t: X64V3Token, e| {
        diff_u8_mul_add(|d, s, c, p| e(t, d, s, c, p));
    });
    tier_gate::run_entry(u8k::mul_assign_avx2, |t: X64V3Token, e| {
        diff_u8_mul_assign(|d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u8k::mul_elementwise_avx2, |t: X64V3Token, e| {
        diff_u8_elemwise(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u8k::mul_elementwise_assign_avx2, |t: X64V3Token, e| {
        diff_u8_elemwise_assign(|d, s, p| e(t, d, s, p));
    });
    tier_gate::run_entry(u8k::add_assign_scalar_avx2, |t: X64V3Token, e| {
        diff_u8_scalar(true, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u8k::sub_assign_scalar_avx2, |t: X64V3Token, e| {
        diff_u8_scalar(false, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u8k::butterfly_assign_avx2, |t: X64V3Token, e| {
        diff_u8_bfly(|l, h, dir, c, p| e(t, l, h, dir, c, p));
    });
    tier_gate::run_entry(u8k::butterfly_rows_assign_avx2, |t: X64V3Token, e| {
        diff_u8_bfly_rows(|l, h, rl, nr, dir, tw, p| e(t, l, h, rl, nr, dir, tw, p));
    });
    tier_gate::run_entry(u8k::is_zero_avx2, |t: X64V3Token, e| {
        diff_u8_is_zero(|r, p| e(t, r, p));
    });
    tier_gate::run_entry(u8k::is_equal_avx2, |t: X64V3Token, e| {
        diff_u8_is_equal(|l, r, p| e(t, l, r, p));
    });
    tier_gate::run_entry(u8k::canonicalize_assign_avx2, |t: X64V3Token, e| {
        diff_u8_canon(|d, p| e(t, d, p));
    });
}

#[test]
fn residue_avx2_u32_entries_match_u128_oracle() {
    use x86::residue::avx2::single::u32 as u32k;
    tier_gate::run_entry(u32k::add_assign_avx2, |t: X64V3Token, e| {
        diff_u32_bin(|d, s, p| e(t, d, s, p), true);
    });
    tier_gate::run_entry(u32k::sub_assign_avx2, |t: X64V3Token, e| {
        diff_u32_bin(|d, s, p| e(t, d, s, p), false);
    });
    tier_gate::run_entry(u32k::sub_into_avx2, |t: X64V3Token, e| {
        diff_u32_sub_into(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u32k::mul_into_avx2, |t: X64V3Token, e| {
        diff_u32_mul_into(|d, s, c, q, p| e(t, d, s, c, q, p));
    });
    tier_gate::run_entry(u32k::mul_add_avx2, |t: X64V3Token, e| {
        diff_u32_mul_add(|d, s, c, q, p| e(t, d, s, c, q, p));
    });
    tier_gate::run_entry(u32k::mul_assign_avx2, |t: X64V3Token, e| {
        diff_u32_mul_assign(|d, c, q, p| e(t, d, c, q, p));
    });
    tier_gate::run_entry(u32k::mul_elementwise_avx2, |t: X64V3Token, e| {
        diff_u32_elemwise(|d, a, b, pr| e(t, d, a, b, pr));
    });
    tier_gate::run_entry(u32k::mul_elementwise_assign_avx2, |t: X64V3Token, e| {
        diff_u32_elemwise_assign(|d, s, pr| e(t, d, s, pr));
    });
    tier_gate::run_entry(u32k::add_assign_scalar_avx2, |t: X64V3Token, e| {
        diff_u32_scalar(true, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u32k::sub_assign_scalar_avx2, |t: X64V3Token, e| {
        diff_u32_scalar(false, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u32k::butterfly_assign_avx2, |t: X64V3Token, e| {
        diff_u32_bfly(|l, h, dir, c, q, p| e(t, l, h, dir, c, q, p));
    });
    tier_gate::run_entry(u32k::butterfly_rows_assign_avx2, |t: X64V3Token, e| {
        diff_u32_bfly_rows(|l, h, rl, nr, dir, tw, p| e(t, l, h, rl, nr, dir, tw, p));
    });
    tier_gate::run_entry(u32k::is_zero_avx2, |t: X64V3Token, e| {
        diff_u32_is_zero(|r, p| e(t, r, p));
    });
    tier_gate::run_entry(u32k::is_equal_avx2, |t: X64V3Token, e| {
        diff_u32_is_equal(|l, r, p| e(t, l, r, p));
    });
    tier_gate::run_entry(u32k::canonicalize_assign_avx2, |t: X64V3Token, e| {
        diff_u32_canon(|d, p| e(t, d, p));
    });
}

#[test]
fn residue_avx2_u64_entries_match_u128_oracle() {
    use x86::residue::avx2::single::u64 as u64k;
    tier_gate::run_entry(u64k::add_assign_avx2, |t: X64V3Token, e| {
        diff_u64_bin(|d, s, p| e(t, d, s, p), true);
    });
    tier_gate::run_entry(u64k::sub_assign_avx2, |t: X64V3Token, e| {
        diff_u64_bin(|d, s, p| e(t, d, s, p), false);
    });
    tier_gate::run_entry(u64k::sub_into_avx2, |t: X64V3Token, e| {
        diff_u64_sub_into(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u64k::mul_into_avx2, |t: X64V3Token, e| {
        diff_u64_mul_into(|d, s, cm, p| e(t, d, s, cm, p));
    });
    tier_gate::run_entry(u64k::mul_add_avx2, |t: X64V3Token, e| {
        diff_u64_mul_add(|d, s, cm, p| e(t, d, s, cm, p));
    });
    tier_gate::run_entry(u64k::mul_assign_avx2, |t: X64V3Token, e| {
        diff_u64_mul_assign(|d, cm, p| e(t, d, cm, p));
    });
    tier_gate::run_entry(u64k::mul_elementwise_avx2, |t: X64V3Token, e| {
        diff_u64_elemwise(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u64k::mul_elementwise_assign_avx2, |t: X64V3Token, e| {
        diff_u64_elemwise_assign(|d, s, p| e(t, d, s, p));
    });
    tier_gate::run_entry(u64k::add_assign_scalar_avx2, |t: X64V3Token, e| {
        diff_u64_scalar(true, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u64k::sub_assign_scalar_avx2, |t: X64V3Token, e| {
        diff_u64_scalar(false, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u64k::butterfly_assign_avx2, |t: X64V3Token, e| {
        diff_u64_bfly(|l, h, dir, cm, p| e(t, l, h, dir, cm, p));
    });
    tier_gate::run_entry(u64k::butterfly_rows_assign_avx2, |t: X64V3Token, e| {
        diff_u64_bfly_rows(|l, h, rl, nr, dir, tw, p| e(t, l, h, rl, nr, dir, tw, p));
    });
    tier_gate::run_entry(u64k::is_zero_avx2, |t: X64V3Token, e| {
        diff_u64_is_zero(|r, p| e(t, r, p));
    });
    tier_gate::run_entry(u64k::is_equal_avx2, |t: X64V3Token, e| {
        diff_u64_is_equal(|l, r, p| e(t, l, r, p));
    });
    tier_gate::run_entry(u64k::canonicalize_assign_avx2, |t: X64V3Token, e| {
        diff_u64_canon(|d, p| e(t, d, p));
    });
}

#[cfg(feature = "simd512")]
#[test]
fn residue_avx512_u8_entries_match_u128_oracle() {
    use x86::residue::avx512::single::u8 as u8k;
    tier_gate::run_entry(u8k::add_assign_avx512, |t: X64V4Token, e| {
        diff_u8_bin(|d, s, p| e(t, d, s, p), true);
    });
    tier_gate::run_entry(u8k::sub_assign_avx512, |t: X64V4Token, e| {
        diff_u8_bin(|d, s, p| e(t, d, s, p), false);
    });
    tier_gate::run_entry(u8k::sub_into_avx512, |t: X64V4Token, e| {
        diff_u8_sub_into(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u8k::mul_into_avx512, |t: X64V4Token, e| {
        diff_u8_mul_into(|d, s, c, p| e(t, d, s, c, p));
    });
    tier_gate::run_entry(u8k::mul_add_avx512, |t: X64V4Token, e| {
        diff_u8_mul_add(|d, s, c, p| e(t, d, s, c, p));
    });
    tier_gate::run_entry(u8k::mul_assign_avx512, |t: X64V4Token, e| {
        diff_u8_mul_assign(|d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u8k::mul_elementwise_avx512, |t: X64V4Token, e| {
        diff_u8_elemwise(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u8k::mul_elementwise_assign_avx512, |t: X64V4Token, e| {
        diff_u8_elemwise_assign(|d, s, p| e(t, d, s, p));
    });
    tier_gate::run_entry(u8k::add_assign_scalar_avx512, |t: X64V4Token, e| {
        diff_u8_scalar(true, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u8k::sub_assign_scalar_avx512, |t: X64V4Token, e| {
        diff_u8_scalar(false, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u8k::butterfly_assign_avx512, |t: X64V4Token, e| {
        diff_u8_bfly(|l, h, dir, c, p| e(t, l, h, dir, c, p));
    });
    tier_gate::run_entry(u8k::butterfly_rows_assign_avx512, |t: X64V4Token, e| {
        diff_u8_bfly_rows(|l, h, rl, nr, dir, tw, p| e(t, l, h, rl, nr, dir, tw, p));
    });
    tier_gate::run_entry(u8k::is_zero_avx512, |t: X64V4Token, e| {
        diff_u8_is_zero(|r, p| e(t, r, p));
    });
    tier_gate::run_entry(u8k::is_equal_avx512, |t: X64V4Token, e| {
        diff_u8_is_equal(|l, r, p| e(t, l, r, p));
    });
    tier_gate::run_entry(u8k::canonicalize_assign_avx512, |t: X64V4Token, e| {
        diff_u8_canon(|d, p| e(t, d, p));
    });
}

#[cfg(feature = "simd512")]
#[test]
fn residue_avx512_u32_entries_match_u128_oracle() {
    use x86::residue::avx512::single::u32 as u32k;
    tier_gate::run_entry(u32k::add_assign_avx512, |t: X64V4Token, e| {
        diff_u32_bin(|d, s, p| e(t, d, s, p), true);
    });
    tier_gate::run_entry(u32k::sub_assign_avx512, |t: X64V4Token, e| {
        diff_u32_bin(|d, s, p| e(t, d, s, p), false);
    });
    tier_gate::run_entry(u32k::sub_into_avx512, |t: X64V4Token, e| {
        diff_u32_sub_into(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u32k::mul_into_avx512, |t: X64V4Token, e| {
        diff_u32_mul_into(|d, s, c, q, p| e(t, d, s, c, q, p));
    });
    tier_gate::run_entry(u32k::mul_add_avx512, |t: X64V4Token, e| {
        diff_u32_mul_add(|d, s, c, q, p| e(t, d, s, c, q, p));
    });
    tier_gate::run_entry(u32k::mul_assign_avx512, |t: X64V4Token, e| {
        diff_u32_mul_assign(|d, c, q, p| e(t, d, c, q, p));
    });
    tier_gate::run_entry(u32k::mul_elementwise_avx512, |t: X64V4Token, e| {
        diff_u32_elemwise(|d, a, b, pr| e(t, d, a, b, pr));
    });
    tier_gate::run_entry(u32k::mul_elementwise_assign_avx512, |t: X64V4Token, e| {
        diff_u32_elemwise_assign(|d, s, pr| e(t, d, s, pr));
    });
    tier_gate::run_entry(u32k::add_assign_scalar_avx512, |t: X64V4Token, e| {
        diff_u32_scalar(true, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u32k::sub_assign_scalar_avx512, |t: X64V4Token, e| {
        diff_u32_scalar(false, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u32k::butterfly_assign_avx512, |t: X64V4Token, e| {
        diff_u32_bfly(|l, h, dir, c, q, p| e(t, l, h, dir, c, q, p));
    });
    tier_gate::run_entry(u32k::butterfly_rows_assign_avx512, |t: X64V4Token, e| {
        diff_u32_bfly_rows(|l, h, rl, nr, dir, tw, p| e(t, l, h, rl, nr, dir, tw, p));
    });
    tier_gate::run_entry(u32k::is_zero_avx512, |t: X64V4Token, e| {
        diff_u32_is_zero(|r, p| e(t, r, p));
    });
    tier_gate::run_entry(u32k::is_equal_avx512, |t: X64V4Token, e| {
        diff_u32_is_equal(|l, r, p| e(t, l, r, p));
    });
    tier_gate::run_entry(u32k::canonicalize_assign_avx512, |t: X64V4Token, e| {
        diff_u32_canon(|d, p| e(t, d, p));
    });
}

#[cfg(feature = "simd512")]
#[test]
fn residue_avx512_u64_entries_match_u128_oracle() {
    use x86::residue::avx512::single::u64 as u64k;
    tier_gate::run_entry(u64k::add_assign_avx512, |t: X64V4Token, e| {
        diff_u64_bin(|d, s, p| e(t, d, s, p), true);
    });
    tier_gate::run_entry(u64k::sub_assign_avx512, |t: X64V4Token, e| {
        diff_u64_bin(|d, s, p| e(t, d, s, p), false);
    });
    tier_gate::run_entry(u64k::sub_into_avx512, |t: X64V4Token, e| {
        diff_u64_sub_into(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u64k::mul_into_avx512, |t: X64V4Token, e| {
        diff_u64_mul_into(|d, s, cm, p| e(t, d, s, cm, p));
    });
    tier_gate::run_entry(u64k::mul_add_avx512, |t: X64V4Token, e| {
        diff_u64_mul_add(|d, s, cm, p| e(t, d, s, cm, p));
    });
    tier_gate::run_entry(u64k::mul_assign_avx512, |t: X64V4Token, e| {
        diff_u64_mul_assign(|d, cm, p| e(t, d, cm, p));
    });
    tier_gate::run_entry(u64k::mul_elementwise_avx512, |t: X64V4Token, e| {
        diff_u64_elemwise(|d, a, b, p| e(t, d, a, b, p));
    });
    tier_gate::run_entry(u64k::mul_elementwise_assign_avx512, |t: X64V4Token, e| {
        diff_u64_elemwise_assign(|d, s, p| e(t, d, s, p));
    });
    tier_gate::run_entry(u64k::add_assign_scalar_avx512, |t: X64V4Token, e| {
        diff_u64_scalar(true, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u64k::sub_assign_scalar_avx512, |t: X64V4Token, e| {
        diff_u64_scalar(false, |d, c, p| e(t, d, c, p));
    });
    tier_gate::run_entry(u64k::butterfly_assign_avx512, |t: X64V4Token, e| {
        diff_u64_bfly(|l, h, dir, cm, p| e(t, l, h, dir, cm, p));
    });
    tier_gate::run_entry(u64k::butterfly_rows_assign_avx512, |t: X64V4Token, e| {
        diff_u64_bfly_rows(|l, h, rl, nr, dir, tw, p| e(t, l, h, rl, nr, dir, tw, p));
    });
    tier_gate::run_entry(u64k::is_zero_avx512, |t: X64V4Token, e| {
        diff_u64_is_zero(|r, p| e(t, r, p));
    });
    tier_gate::run_entry(u64k::is_equal_avx512, |t: X64V4Token, e| {
        diff_u64_is_equal(|l, r, p| e(t, l, r, p));
    });
    tier_gate::run_entry(u64k::canonicalize_assign_avx512, |t: X64V4Token, e| {
        diff_u64_canon(|d, p| e(t, d, p));
    });
}
