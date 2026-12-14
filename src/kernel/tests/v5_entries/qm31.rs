//! Differential tests for `quad_mersenne31` `v5` entries (`sse42`, remaining
//! `avx2`, and `avx512` over `Extension<Mersenne31, 2>`).

use alloc::vec;
use alloc::vec::Vec;

use crate::extension::QuadMersenne31;
use crate::field::Elem;
use crate::kernel::fallback;
use crate::kernel::tests::tier_gate;
use crate::kernel::x86_64 as x86;
#[cfg(feature = "simd512")]
use archmage::X64V4Token;
use archmage::{X64V2Token, X64V3Token};

use super::{ALL_BUTTERFLY_DIRS, ALL_RADIX2_DIRS, radix2_to_butterfly_dir};

const M31_P: u32 = 0x7FFF_FFFF;
const QM31_LENS: &[usize] = &[0, 8, 16, 24, 32, 40, 64, 72, 136, 264];

fn qm31_pattern(byte_len: usize, seed: usize, bounded_mul: bool) -> Vec<u8> {
    const ALL_WORDS: [u32; 8] = [0, 1, 2, M31_P - 1, M31_P, M31_P + 1, 2 * M31_P, u32::MAX];
    const MUL_WORDS: [u32; 6] = [0, 1, 2, M31_P - 1, M31_P, 2 * M31_P];
    let table: &[u32] = if bounded_mul { &MUL_WORDS } else { &ALL_WORDS };
    let n = byte_len / 8;
    let mut out = Vec::with_capacity(byte_len);
    for i in 0..n {
        let re = table[(i * 3 + seed) % table.len()];
        let im = table[(i * 5 + seed + 1) % table.len()];
        out.extend_from_slice(&re.to_le_bytes());
        out.extend_from_slice(&im.to_le_bytes());
    }
    out
}

fn check_sub_into(label: &str, kernel: impl Fn(&mut [u8], &[u8], &[u8])) {
    for &len in QM31_LENS {
        let a = qm31_pattern(len, 1, false);
        let b = qm31_pattern(len, 4, false);
        let mut got = vec![0xFFu8; len];
        let mut want = vec![0u8; len];
        kernel(&mut got, &a, &b);
        fallback::sub_into::<QuadMersenne31>(&mut want, &a, &b);
        assert_eq!(got, want, "{label} len={len}");
    }
}

fn check_canon(label: &str, kernel: impl Fn(&mut [u8])) {
    for &len in QM31_LENS {
        let mut got = qm31_pattern(len, 2, false);
        let mut want = got.clone();
        kernel(&mut got);
        fallback::canonicalize_assign::<QuadMersenne31>(&mut want);
        assert_eq!(got, want, "{label} len={len}");
    }
}

fn check_is_zero(label: &str, kernel: impl Fn(&[u8]) -> bool) {
    for &len in QM31_LENS {
        let mut row = vec![0u8; len];
        for (i, chunk) in row.chunks_exact_mut(8).enumerate() {
            let w = if i % 2 == 0 { M31_P } else { 0 };
            chunk[..4].copy_from_slice(&w.to_le_bytes());
            chunk[4..].copy_from_slice(&w.to_le_bytes());
        }
        assert_eq!(
            kernel(&row),
            fallback::is_zero::<QuadMersenne31>(&row),
            "{label} zero len={len}"
        );
        if len >= 8 {
            row[len - 4..].copy_from_slice(&9u32.to_le_bytes());
            assert!(!kernel(&row), "{label} nonzero len={len}");
        }
    }
}

fn check_is_equal(label: &str, kernel: impl Fn(&[u8], &[u8]) -> bool) {
    for &len in QM31_LENS {
        let a = qm31_pattern(len, 3, false);
        let mut b = a.clone();
        fallback::canonicalize_assign::<QuadMersenne31>(&mut b);
        assert_eq!(
            kernel(&a, &b),
            fallback::is_equal::<QuadMersenne31>(&a, &b),
            "{label} eq len={len}"
        );
        if len >= 8 {
            b[len - 4..].copy_from_slice(&(M31_P - 1).to_le_bytes());
            assert_eq!(
                kernel(&a, &b),
                fallback::is_equal::<QuadMersenne31>(&a, &b),
                "{label} neq len={len}"
            );
        }
    }
}

fn check_bfly(
    label: &str,
    kernel: impl Fn(&mut [u8], &mut [u8], crate::field::dispatch::ButterflyDir, [u32; 2]),
) {
    const TWIDDLES: [[u32; 2]; 8] = [
        [0, 0],
        [1, 0],
        [M31_P - 1, 0],
        [0, 1],
        [0, M31_P - 1],
        [7, 11],
        [M31_P, 1],
        [M31_P + 3, M31_P + 5],
    ];
    for &len in &[0usize, 8, 16, 24, 32, 40, 64, 72] {
        for &tw in &TWIDDLES {
            for &dir in &ALL_BUTTERFLY_DIRS {
                let mut got_lo = qm31_pattern(len, tw[0].wrapping_add(tw[1]) as usize + 1, true);
                let mut got_hi = qm31_pattern(len, tw[0].wrapping_add(tw[1]) as usize + 4, true);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, dir, tw);
                fallback::butterfly_assign::<QuadMersenne31>(
                    &mut want_lo,
                    &mut want_hi,
                    dir,
                    Elem::<QuadMersenne31>::from_raw(tw),
                );
                assert_eq!(
                    got_lo, want_lo,
                    "{label} lo len={len} tw={tw:?} dir={dir:?}"
                );
                assert_eq!(
                    got_hi, want_hi,
                    "{label} hi len={len} tw={tw:?} dir={dir:?}"
                );
            }
        }
    }
}

fn tw_qm31(r: usize) -> [u32; 2] {
    const TWIDDLES: [[u32; 2]; 6] = [
        [0, 0],
        [1, 0],
        [M31_P - 1, 0],
        [0, 1],
        [0, M31_P - 1],
        [13, 29],
    ];
    TWIDDLES[r % TWIDDLES.len()]
}

fn check_bfly_rows(
    label: &str,
    kernel: impl Fn(
        &mut [u8],
        &mut [u8],
        usize,
        usize,
        crate::field::dispatch::Radix2Dir,
        fn(usize) -> [u32; 2],
    ),
) {
    for &row_len in &[8usize, 16, 24, 40, 72] {
        for nrows in [1usize, 3, 5] {
            for &dir in &ALL_RADIX2_DIRS {
                let mut got_lo = qm31_pattern(row_len * nrows, 2, true);
                let mut got_hi = qm31_pattern(row_len * nrows, 5, true);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, row_len, nrows, dir, tw_qm31);
                let bdir = radix2_to_butterfly_dir(dir);
                for (j, (wl, wh)) in want_lo
                    .chunks_exact_mut(row_len)
                    .zip(want_hi.chunks_exact_mut(row_len))
                    .enumerate()
                {
                    fallback::butterfly_assign::<QuadMersenne31>(
                        wl,
                        wh,
                        bdir,
                        Elem::<QuadMersenne31>::from_raw(tw_qm31(j)),
                    );
                }
                assert_eq!(got_lo, want_lo, "{label} rows lo rl={row_len} nr={nrows}");
                assert_eq!(got_hi, want_hi, "{label} rows hi rl={row_len} nr={nrows}");
            }
        }
    }
}

#[test]
fn quad_mersenne31_sse42_mul_entries_match_fallback() {
    const COEFFS: [[u32; 2]; 5] = [[0, 0], [1, 0], [0, 1], [0x53, 0xCA], [M31_P, M31_P + 2]];

    tier_gate::run_entry(x86::quad_mersenne31::mul_add_sse42, |t: X64V2Token, e| {
        for &len in QM31_LENS {
            let src = qm31_pattern(len, 1, false);
            for &c in &COEFFS {
                let mut got = qm31_pattern(len, 3, false);
                let mut want = got.clone();
                e(t, &mut got, c, &src);
                fallback::mul_row::<QuadMersenne31, true>(
                    &mut want,
                    Elem::<QuadMersenne31>::from_raw(c),
                    &src,
                );
                assert_eq!(got, want, "qm31 sse42 mul_add len={len} c={c:?}");
            }
        }
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::mul_assign_sse42,
        |t: X64V2Token, e| {
            for &len in QM31_LENS {
                for &c in &COEFFS {
                    let mut got = qm31_pattern(len, 2, false);
                    let mut want = got.clone();
                    e(t, &mut got, c);
                    fallback::mul_assign::<QuadMersenne31>(
                        &mut want,
                        Elem::<QuadMersenne31>::from_raw(c),
                    );
                    assert_eq!(got, want, "qm31 sse42 mul_assign len={len} c={c:?}");
                }
            }
        },
    );
    tier_gate::run_entry(x86::quad_mersenne31::mul_into_sse42, |t: X64V2Token, e| {
        for &len in QM31_LENS {
            let src = qm31_pattern(len, 4, false);
            for &c in &COEFFS {
                let mut got = vec![0u8; len];
                let mut want = vec![0u8; len];
                e(t, &mut got, c, &src);
                fallback::mul_row::<QuadMersenne31, false>(
                    &mut want,
                    Elem::<QuadMersenne31>::from_raw(c),
                    &src,
                );
                if Elem::<QuadMersenne31>::from_raw(c) == Elem::<QuadMersenne31>::ONE {
                    fallback::canonicalize_assign::<QuadMersenne31>(&mut want);
                }
                assert_eq!(got, want, "qm31 sse42 mul_into len={len} c={c:?}");
            }
        }
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::mul_elementwise_sse42,
        |t: X64V2Token, e| {
            for &len in QM31_LENS {
                let a = qm31_pattern(len, 1, false);
                let b = qm31_pattern(len, 5, false);
                let mut got = vec![0u8; len];
                let mut want = vec![0u8; len];
                e(t, &mut got, &a, &b);
                fallback::mul_elementwise_into::<QuadMersenne31>(&mut want, &a, &b);
                assert_eq!(got, want, "qm31 sse42 mul_elementwise len={len}");
            }
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::mul_elementwise_assign_sse42,
        |t: X64V2Token, e| {
            for &len in QM31_LENS {
                let src = qm31_pattern(len, 5, false);
                let mut got = qm31_pattern(len, 2, false);
                let mut want = got.clone();
                e(t, &mut got, &src);
                fallback::mul_elementwise_assign::<QuadMersenne31>(&mut want, &src);
                assert_eq!(got, want, "qm31 sse42 mul_elementwise_assign len={len}");
            }
        },
    );
}

#[test]
fn quad_mersenne31_sse42_bfly_and_cmp_entries_match_fallback() {
    tier_gate::run_entry(x86::quad_mersenne31::sub_into_sse42, |t: X64V2Token, e| {
        check_sub_into("qm31 sub_into_sse42", |d, a, b| e(t, d, a, b));
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::canonicalize_assign_sse42,
        |t: X64V2Token, e| {
            check_canon("qm31 canon_sse42", |d| e(t, d));
        },
    );
    tier_gate::run_entry(x86::quad_mersenne31::is_zero_sse42, |t: X64V2Token, e| {
        check_is_zero("qm31 is_zero_sse42", |r| e(t, r));
    });
    tier_gate::run_entry(x86::quad_mersenne31::is_equal_sse42, |t: X64V2Token, e| {
        check_is_equal("qm31 is_equal_sse42", |l, r| e(t, l, r));
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::butterfly_assign_sse42,
        |t: X64V2Token, e| {
            check_bfly("qm31 bfly_sse42", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::butterfly_rows_assign_sse42,
        |t: X64V2Token, e| {
            check_bfly_rows("qm31 bfly_rows_sse42", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );
}

#[test]
fn quad_mersenne31_avx2_v5_entries_match_fallback() {
    tier_gate::run_entry(x86::quad_mersenne31::sub_into_avx2, |t: X64V3Token, e| {
        check_sub_into("qm31 sub_into_avx2", |d, a, b| e(t, d, a, b));
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::canonicalize_assign_avx2,
        |t: X64V3Token, e| {
            check_canon("qm31 canon_avx2", |d| e(t, d));
        },
    );
    tier_gate::run_entry(x86::quad_mersenne31::is_zero_avx2, |t: X64V3Token, e| {
        check_is_zero("qm31 is_zero_avx2", |r| e(t, r));
    });
    tier_gate::run_entry(x86::quad_mersenne31::is_equal_avx2, |t: X64V3Token, e| {
        check_is_equal("qm31 is_equal_avx2", |l, r| e(t, l, r));
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::butterfly_assign_avx2,
        |t: X64V3Token, e| {
            check_bfly("qm31 bfly_avx2", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::butterfly_rows_assign_avx2,
        |t: X64V3Token, e| {
            check_bfly_rows("qm31 bfly_rows_avx2", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );
}

#[cfg(feature = "simd512")]
#[test]
#[allow(clippy::too_many_lines)]
fn quad_mersenne31_avx512_v5_entries_match_fallback() {
    const COEFFS: [[u32; 2]; 5] = [[0, 0], [1, 0], [0, 1], [0x53, 0xCA], [M31_P, M31_P + 2]];

    tier_gate::run_entry(
        x86::quad_mersenne31::add_assign_avx512,
        |t: X64V4Token, e| {
            for &len in QM31_LENS {
                let src = qm31_pattern(len, 1, false);
                let mut got = qm31_pattern(len, 4, false);
                let mut want = got.clone();
                e(t, &mut got, &src);
                fallback::add_assign::<QuadMersenne31>(&mut want, &src);
                assert_eq!(got, want, "qm31 avx512 add_assign len={len}");
            }
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::sub_assign_avx512,
        |t: X64V4Token, e| {
            for &len in QM31_LENS {
                let src = qm31_pattern(len, 2, false);
                let mut got = qm31_pattern(len, 5, false);
                let mut want = got.clone();
                e(t, &mut got, &src);
                fallback::sub_assign::<QuadMersenne31>(&mut want, &src);
                assert_eq!(got, want, "qm31 avx512 sub_assign len={len}");
            }
        },
    );
    tier_gate::run_entry(x86::quad_mersenne31::sub_into_avx512, |t: X64V4Token, e| {
        check_sub_into("qm31 sub_into_avx512", |d, a, b| e(t, d, a, b));
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::mul_assign_avx512,
        |t: X64V4Token, e| {
            for &len in QM31_LENS {
                for &c in &COEFFS {
                    let mut got = qm31_pattern(len, 3, false);
                    let mut want = got.clone();
                    e(t, &mut got, c);
                    fallback::mul_assign::<QuadMersenne31>(
                        &mut want,
                        Elem::<QuadMersenne31>::from_raw(c),
                    );
                    assert_eq!(got, want, "qm31 avx512 mul_assign len={len} c={c:?}");
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::mul_elementwise_assign_avx512,
        |t: X64V4Token, e| {
            for &len in QM31_LENS {
                let src = qm31_pattern(len, 2, false);
                let mut got = qm31_pattern(len, 5, false);
                let mut want = got.clone();
                e(t, &mut got, &src);
                fallback::mul_elementwise_assign::<QuadMersenne31>(&mut want, &src);
                assert_eq!(got, want, "qm31 avx512 mul_elementwise_assign len={len}");
            }
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::add_assign_scalar_avx512,
        |t: X64V4Token, e| {
            for &len in QM31_LENS {
                for &c in &COEFFS {
                    let mut got = qm31_pattern(len, 1, false);
                    let mut want = got.clone();
                    e(t, &mut got, c);
                    fallback::add_scalar::<QuadMersenne31, false>(
                        &mut want,
                        Elem::<QuadMersenne31>::from_raw(c),
                    );
                    assert_eq!(got, want, "qm31 avx512 add_scalar len={len}");
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::sub_assign_scalar_avx512,
        |t: X64V4Token, e| {
            for &len in QM31_LENS {
                for &c in &COEFFS {
                    let mut got = qm31_pattern(len, 4, false);
                    let mut want = got.clone();
                    e(t, &mut got, c);
                    fallback::add_scalar::<QuadMersenne31, true>(
                        &mut want,
                        Elem::<QuadMersenne31>::from_raw(c),
                    );
                    assert_eq!(got, want, "qm31 avx512 sub_scalar len={len}");
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::canonicalize_assign_avx512,
        |t: X64V4Token, e| {
            check_canon("qm31 canon_avx512", |d| e(t, d));
        },
    );
    tier_gate::run_entry(x86::quad_mersenne31::is_zero_avx512, |t: X64V4Token, e| {
        check_is_zero("qm31 is_zero_avx512", |r| e(t, r));
    });
    tier_gate::run_entry(x86::quad_mersenne31::is_equal_avx512, |t: X64V4Token, e| {
        check_is_equal("qm31 is_equal_avx512", |l, r| e(t, l, r));
    });
    tier_gate::run_entry(
        x86::quad_mersenne31::butterfly_assign_avx512,
        |t: X64V4Token, e| {
            check_bfly("qm31 bfly_avx512", |l, h, d, tw| e(t, l, h, d, tw));
        },
    );
    tier_gate::run_entry(
        x86::quad_mersenne31::butterfly_rows_assign_avx512,
        |t: X64V4Token, e| {
            check_bfly_rows("qm31 bfly_rows_avx512", |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            });
        },
    );
}
