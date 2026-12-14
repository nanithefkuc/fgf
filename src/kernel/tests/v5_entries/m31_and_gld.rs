//! Differential tests for `mersenne31` and `goldilocks` `v5` entries
//! (`sub_into_*`, butterflies, and AVX-512 comparisons/canonicalization).

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{Elem, FieldBuffer};
use crate::kernel::fallback;
use crate::kernel::tests::tier_gate;
use crate::kernel::x86_64 as x86;
use crate::prime::{Goldilocks, Mersenne31};
#[cfg(feature = "simd512")]
use archmage::X64V4Token;
use archmage::{X64V2Token, X64V3Token};

use super::{ALL_BUTTERFLY_DIRS, ALL_RADIX2_DIRS, radix2_to_butterfly_dir};

const M31_P: u32 = 0x7FFF_FFFF;
const GLD_P: u64 = 0xFFFF_FFFF_0000_0001;

fn m31_pattern(byte_len: usize, seed: usize) -> Vec<u8> {
    const WORDS: [u32; 8] = [0, 1, 2, M31_P - 1, M31_P, M31_P + 1, 2 * M31_P, u32::MAX];
    let n = byte_len / 4;
    let mut out = Vec::with_capacity(byte_len);
    for i in 0..n {
        out.extend_from_slice(&WORDS[(i * 3 + seed) % WORDS.len()].to_le_bytes());
    }
    out
}

fn gld_pattern(byte_len: usize, seed: usize) -> Vec<u8> {
    const WORDS: [u64; 8] = [
        0,
        1,
        2,
        GLD_P - 1,
        GLD_P,
        GLD_P + 1,
        0x1_0000_0000,
        u64::MAX,
    ];
    let n = byte_len / 8;
    let mut out = Vec::with_capacity(byte_len);
    for i in 0..n {
        out.extend_from_slice(&WORDS[(i * 3 + seed) % WORDS.len()].to_le_bytes());
    }
    out
}

fn check_sub_into<F: FieldBuffer>(
    label: &str,
    lens: &[usize],
    mk: impl Fn(usize, usize) -> Vec<u8>,
    kernel: impl Fn(&mut [u8], &[u8], &[u8]),
) {
    for &len in lens {
        let a = mk(len, 1);
        let b = mk(len, 4);
        let mut got = vec![0xFFu8; len];
        let mut want = vec![0u8; len];
        kernel(&mut got, &a, &b);
        fallback::sub_into::<F>(&mut want, &a, &b);
        assert_eq!(got, want, "{label} len={len}");
    }
}

fn check_bfly_u32(
    label: &str,
    kernel: impl Fn(&mut [u8], &mut [u8], crate::field::dispatch::ButterflyDir, u32),
) {
    const TWIDDLES: [u32; 7] = [0, 1, 2, 0x53, M31_P - 1, M31_P, u32::MAX];
    const LENS: &[usize] = &[0, 4, 12, 16, 20, 32, 36, 64, 68, 132];
    for &len in LENS {
        for &tw in &TWIDDLES {
            for &dir in &ALL_BUTTERFLY_DIRS {
                let mut got_lo = m31_pattern(len, tw as usize + 1);
                let mut got_hi = m31_pattern(len, tw as usize + 5);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, dir, tw);
                fallback::butterfly_assign::<Mersenne31>(
                    &mut want_lo,
                    &mut want_hi,
                    dir,
                    Elem::<Mersenne31>::from_raw(tw),
                );
                assert_eq!(
                    got_lo, want_lo,
                    "{label} lo len={len} tw={tw:#x} dir={dir:?}"
                );
                assert_eq!(
                    got_hi, want_hi,
                    "{label} hi len={len} tw={tw:#x} dir={dir:?}"
                );
            }
        }
    }
}

fn tw_m31(r: usize) -> u32 {
    const TWIDDLES: [u32; 6] = [0, 1, 0x19, M31_P - 1, M31_P, M31_P + 7];
    TWIDDLES[r % TWIDDLES.len()]
}

fn check_bfly_rows_u32(
    label: &str,
    kernel: impl Fn(
        &mut [u8],
        &mut [u8],
        usize,
        usize,
        crate::field::dispatch::Radix2Dir,
        fn(usize) -> u32,
    ),
) {
    for &row_len in &[4usize, 16, 20, 36, 68] {
        for nrows in [1usize, 3, 5] {
            for &dir in &ALL_RADIX2_DIRS {
                let mut got_lo = m31_pattern(row_len * nrows, 2);
                let mut got_hi = m31_pattern(row_len * nrows, 5);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, row_len, nrows, dir, tw_m31);
                let bdir = radix2_to_butterfly_dir(dir);
                for (j, (wl, wh)) in want_lo
                    .chunks_exact_mut(row_len)
                    .zip(want_hi.chunks_exact_mut(row_len))
                    .enumerate()
                {
                    fallback::butterfly_assign::<Mersenne31>(
                        wl,
                        wh,
                        bdir,
                        Elem::<Mersenne31>::from_raw(tw_m31(j)),
                    );
                }
                assert_eq!(got_lo, want_lo, "{label} lo rl={row_len} nr={nrows}");
                assert_eq!(got_hi, want_hi, "{label} hi rl={row_len} nr={nrows}");
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn check_bfly_u64(
    label: &str,
    kernel: impl Fn(&mut [u8], &mut [u8], crate::field::dispatch::ButterflyDir, u64),
) {
    const TWIDDLES: [u64; 7] = [0, 1, 2, 0x53, GLD_P - 1, GLD_P, u64::MAX];
    const LENS: &[usize] = &[0, 8, 16, 24, 32, 40, 64, 72, 136];
    for &len in LENS {
        for &tw in &TWIDDLES {
            for &dir in &ALL_BUTTERFLY_DIRS {
                let mut got_lo = gld_pattern(len, (tw as usize).wrapping_add(2));
                let mut got_hi = gld_pattern(len, (tw as usize).wrapping_add(6));
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, dir, tw);
                fallback::butterfly_assign::<Goldilocks>(
                    &mut want_lo,
                    &mut want_hi,
                    dir,
                    Elem::<Goldilocks>::from_raw(tw),
                );
                assert_eq!(
                    got_lo, want_lo,
                    "{label} lo len={len} tw={tw:#x} dir={dir:?}"
                );
                assert_eq!(
                    got_hi, want_hi,
                    "{label} hi len={len} tw={tw:#x} dir={dir:?}"
                );
            }
        }
    }
}

fn tw_gld(r: usize) -> u64 {
    const TWIDDLES: [u64; 6] = [0, 1, 0x19, GLD_P - 1, GLD_P, GLD_P + 7];
    TWIDDLES[r % TWIDDLES.len()]
}

fn check_bfly_rows_u64(
    label: &str,
    kernel: impl Fn(
        &mut [u8],
        &mut [u8],
        usize,
        usize,
        crate::field::dispatch::Radix2Dir,
        fn(usize) -> u64,
    ),
) {
    for &row_len in &[8usize, 16, 24, 40, 72] {
        for nrows in [1usize, 3, 5] {
            for &dir in &ALL_RADIX2_DIRS {
                let mut got_lo = gld_pattern(row_len * nrows, 3);
                let mut got_hi = gld_pattern(row_len * nrows, 6);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, row_len, nrows, dir, tw_gld);
                let bdir = radix2_to_butterfly_dir(dir);
                for (j, (wl, wh)) in want_lo
                    .chunks_exact_mut(row_len)
                    .zip(want_hi.chunks_exact_mut(row_len))
                    .enumerate()
                {
                    fallback::butterfly_assign::<Goldilocks>(
                        wl,
                        wh,
                        bdir,
                        Elem::<Goldilocks>::from_raw(tw_gld(j)),
                    );
                }
                assert_eq!(got_lo, want_lo, "{label} lo rl={row_len} nr={nrows}");
                assert_eq!(got_hi, want_hi, "{label} hi rl={row_len} nr={nrows}");
            }
        }
    }
}

#[test]
fn mersenne31_and_goldilocks_v5_entries_match_fallback() {
    let m31_lens = &[0usize, 4, 16, 20, 32, 36, 64, 68, 132];
    let gld_lens = &[0usize, 8, 16, 24, 32, 40, 64, 72, 136];

    tier_gate::run_entry(x86::mersenne31::sub_into_sse42, |t: X64V2Token, e| {
        check_sub_into::<Mersenne31>("m31 sub_into_sse42", m31_lens, m31_pattern, |d, a, b| {
            e(t, d, a, b);
        });
    });
    tier_gate::run_entry(
        x86::mersenne31::butterfly_assign_sse42,
        |t: X64V2Token, e| {
            check_bfly_u32("m31 bfly_sse42", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::butterfly_rows_assign_sse42,
        |t: X64V2Token, e| {
            check_bfly_rows_u32("m31 bfly_rows_sse42", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );

    tier_gate::run_entry(x86::mersenne31::sub_into_avx2, |t: X64V3Token, e| {
        check_sub_into::<Mersenne31>("m31 sub_into_avx2", m31_lens, m31_pattern, |d, a, b| {
            e(t, d, a, b);
        });
    });
    tier_gate::run_entry(
        x86::mersenne31::butterfly_assign_avx2,
        |t: X64V3Token, e| {
            check_bfly_u32("m31 bfly_avx2", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::butterfly_rows_assign_avx2,
        |t: X64V3Token, e| {
            check_bfly_rows_u32("m31 bfly_rows_avx2", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );

    tier_gate::run_entry(x86::goldilocks::sub_into_sse42, |t: X64V2Token, e| {
        check_sub_into::<Goldilocks>("gld sub_into_sse42", gld_lens, gld_pattern, |d, a, b| {
            e(t, d, a, b);
        });
    });
    tier_gate::run_entry(
        x86::goldilocks::butterfly_assign_sse42,
        |t: X64V2Token, e| {
            check_bfly_u64("gld bfly_sse42", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::butterfly_rows_assign_sse42,
        |t: X64V2Token, e| {
            check_bfly_rows_u64("gld bfly_rows_sse42", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );

    tier_gate::run_entry(x86::goldilocks::sub_into_avx2, |t: X64V3Token, e| {
        check_sub_into::<Goldilocks>("gld sub_into_avx2", gld_lens, gld_pattern, |d, a, b| {
            e(t, d, a, b);
        });
    });
    tier_gate::run_entry(
        x86::goldilocks::butterfly_assign_avx2,
        |t: X64V3Token, e| {
            check_bfly_u64("gld bfly_avx2", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::butterfly_rows_assign_avx2,
        |t: X64V3Token, e| {
            check_bfly_rows_u64("gld bfly_rows_avx2", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );
}

#[cfg(feature = "simd512")]
#[test]
#[allow(clippy::too_many_lines)]
fn mersenne31_and_goldilocks_avx512_v5_entries_match_fallback() {
    let m31_lens = &[0usize, 4, 16, 20, 64, 68, 132];
    let gld_lens = &[0usize, 8, 16, 24, 64, 72, 136];

    tier_gate::run_entry(x86::mersenne31::sub_into_avx512, |t: X64V4Token, e| {
        check_sub_into::<Mersenne31>("m31 sub_into_avx512", m31_lens, m31_pattern, |d, a, b| {
            e(t, d, a, b);
        });
    });
    tier_gate::run_entry(
        x86::mersenne31::canonicalize_assign_avx512,
        |t: X64V4Token, e| {
            for &len in m31_lens {
                let mut got = m31_pattern(len, 2);
                let mut want = got.clone();
                e(t, &mut got);
                fallback::canonicalize_assign::<Mersenne31>(&mut want);
                assert_eq!(got, want, "m31 canon avx512 len={len}");
            }
        },
    );
    tier_gate::run_entry(x86::mersenne31::is_zero_avx512, |t: X64V4Token, e| {
        for &len in m31_lens {
            let mut row = vec![0u8; len];
            for (i, chunk) in row.chunks_exact_mut(4).enumerate() {
                let w = if i % 3 == 0 { M31_P } else { 0 };
                chunk.copy_from_slice(&w.to_le_bytes());
            }
            assert_eq!(e(t, &row), fallback::is_zero::<Mersenne31>(&row));
            if len >= 4 {
                row[len - 4..].copy_from_slice(&1u32.to_le_bytes());
                assert!(!e(t, &row));
            }
        }
    });
    tier_gate::run_entry(x86::mersenne31::is_equal_avx512, |t: X64V4Token, e| {
        for &len in m31_lens {
            let a = m31_pattern(len, 1);
            let mut b = a.clone();
            fallback::canonicalize_assign::<Mersenne31>(&mut b);
            assert_eq!(e(t, &a, &b), fallback::is_equal::<Mersenne31>(&a, &b));
            if len >= 4 {
                b[len - 4..].copy_from_slice(&(M31_P - 1).to_le_bytes());
                assert_eq!(e(t, &a, &b), fallback::is_equal::<Mersenne31>(&a, &b));
            }
        }
    });
    tier_gate::run_entry(
        x86::mersenne31::butterfly_assign_avx512,
        |t: X64V4Token, e| {
            check_bfly_u32("m31 bfly_avx512", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::butterfly_rows_assign_avx512,
        |t: X64V4Token, e| {
            check_bfly_rows_u32("m31 bfly_rows_avx512", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );

    tier_gate::run_entry(x86::goldilocks::sub_into_avx512, |t: X64V4Token, e| {
        check_sub_into::<Goldilocks>("gld sub_into_avx512", gld_lens, gld_pattern, |d, a, b| {
            e(t, d, a, b);
        });
    });
    tier_gate::run_entry(
        x86::goldilocks::canonicalize_assign_avx512,
        |t: X64V4Token, e| {
            for &len in gld_lens {
                let mut got = gld_pattern(len, 3);
                let mut want = got.clone();
                e(t, &mut got);
                fallback::canonicalize_assign::<Goldilocks>(&mut want);
                assert_eq!(got, want, "gld canon avx512 len={len}");
            }
        },
    );
    tier_gate::run_entry(x86::goldilocks::is_zero_avx512, |t: X64V4Token, e| {
        for &len in gld_lens {
            let mut row = vec![0u8; len];
            for (i, chunk) in row.chunks_exact_mut(8).enumerate() {
                let w = if i % 2 == 0 { GLD_P } else { 0 };
                chunk.copy_from_slice(&w.to_le_bytes());
            }
            assert_eq!(e(t, &row), fallback::is_zero::<Goldilocks>(&row));
            if len >= 8 {
                row[len - 8..].copy_from_slice(&5u64.to_le_bytes());
                assert!(!e(t, &row));
            }
        }
    });
    tier_gate::run_entry(x86::goldilocks::is_equal_avx512, |t: X64V4Token, e| {
        for &len in gld_lens {
            let a = gld_pattern(len, 2);
            let mut b = a.clone();
            fallback::canonicalize_assign::<Goldilocks>(&mut b);
            assert_eq!(e(t, &a, &b), fallback::is_equal::<Goldilocks>(&a, &b));
            if len >= 8 {
                b[len - 8..].copy_from_slice(&123u64.to_le_bytes());
                assert_eq!(e(t, &a, &b), fallback::is_equal::<Goldilocks>(&a, &b));
            }
        }
    });
    tier_gate::run_entry(
        x86::goldilocks::butterfly_assign_avx512,
        |t: X64V4Token, e| {
            check_bfly_u64("gld bfly_avx512", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::butterfly_rows_assign_avx512,
        |t: X64V4Token, e| {
            check_bfly_rows_u64("gld bfly_rows_avx512", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );
}
