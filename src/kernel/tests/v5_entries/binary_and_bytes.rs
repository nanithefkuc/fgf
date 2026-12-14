//! Differential tests for `bytes::xor_into_*`, GF(2^8)/GF(2^16) remaining
//! matrix entries, and char-2 butterflies (`gf8`, `gf16`, `gf32`, `gf64`, `fan_paar`).

use alloc::vec;
use alloc::vec::Vec;

use crate::binary::{
    Aes8, FanPaar16, FanPaar32, FanPaar64, Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use crate::field::{Elem, FieldBuffer, FieldElem};
use crate::kernel::fallback;
use crate::kernel::tables::{
    FpTowerTables, ScaleTable, TowerCoeff, TowerTables, gf32_tiles_raw, gf64_tiles_raw,
};
#[cfg(feature = "simd512")]
use crate::kernel::tests::X64V4xToken;
use crate::kernel::tests::{TestGf8Poly, prepare_gf8, scale_table, tier_gate};
use crate::kernel::x86_64 as x86;
use crate::kernel::x86_64::gf8::Prepared;
#[cfg(feature = "simd512")]
use archmage::X64V4Token;
use archmage::{X64V1Token, X64V2Token, X64V3GfniCryptoToken, X64V3Token};

use super::{
    ALL_BUTTERFLY_DIRS, ALL_RADIX2_DIRS, OwnedMatrix, radix2_to_butterfly_dir, scattered_row_buf,
    seeded_bytes,
};

const GF8_COEFFS: [u8; 6] = [0u8, 1, 2, 0x53, 0xCA, 0xFF];
const GF16_COEFFS: [u16; 6] = [0u16, 1, 2, 0x53A7, 0x8001, 0xFFFF];
const GF32_COEFFS: [u32; 5] = [0u32, 1, 2, 0xDEAD_BEEF, 0x1234_5678];
const GF64_COEFFS: [u64; 5] = [0u64, 1, 2, 0x0123_4567_89AB_CDEF, 0xCAFE_BABE_1122_3344];

fn tw_aes8_tbl(r: usize) -> &'static ScaleTable {
    scale_table::<Aes8>(Elem::<Aes8>::from_raw(GF8_COEFFS[r % GF8_COEFFS.len()]))
}

fn tw_rs8_tbl(r: usize) -> &'static ScaleTable {
    scale_table::<Rs8>(Elem::<Rs8>::from_raw(GF8_COEFFS[r % GF8_COEFFS.len()]))
}

fn tw_aes8_prep(r: usize) -> Prepared {
    prepare_gf8::<Aes8>(Elem::<Aes8>::from_raw(GF8_COEFFS[r % GF8_COEFFS.len()]))
}

fn tw_rs8_prep(r: usize) -> Prepared {
    prepare_gf8::<Rs8>(Elem::<Rs8>::from_raw(GF8_COEFFS[r % GF8_COEFFS.len()]))
}

fn tw_gf16_tbl(r: usize) -> TowerTables {
    TowerTables::from_raw(GF16_COEFFS[r % GF16_COEFFS.len()])
}

fn tw_gf16_tc(r: usize) -> TowerCoeff {
    TowerCoeff::from_raw(GF16_COEFFS[r % GF16_COEFFS.len()])
}

fn tw_fp16(r: usize) -> FpTowerTables {
    FpTowerTables::from_raw(GF16_COEFFS[r % GF16_COEFFS.len()])
}

fn tw_gf32(r: usize) -> Elem<Rijndael32> {
    Elem::<Rijndael32>::from_raw(GF32_COEFFS[r % GF32_COEFFS.len()])
}

fn tw_gf64(r: usize) -> Elem<Rijndael64> {
    Elem::<Rijndael64>::from_raw(GF64_COEFFS[r % GF64_COEFFS.len()])
}

fn tw_fp32(r: usize) -> Elem<FanPaar32> {
    Elem::<FanPaar32>::from_raw(GF32_COEFFS[r % GF32_COEFFS.len()])
}

fn tw_fp64(r: usize) -> Elem<FanPaar64> {
    Elem::<FanPaar64>::from_raw(GF64_COEFFS[r % GF64_COEFFS.len()])
}

fn xor_into_ref(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = x ^ y;
    }
}

fn check_xor_into(label: &str, kernel: impl Fn(&mut [u8], &[u8], &[u8])) {
    const LENS: &[usize] = &[0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257, 385];
    for &len in LENS {
        let a_raw = seeded_bytes(len + 64, 0x11_00 + len as u64);
        let b_raw = seeded_bytes(len + 64, 0x22_00 + len as u64);
        for peel in [0usize, 1, 16, 32] {
            let mut dst_backing = vec![0xA5u8; len + 64];
            let a = &a_raw[peel..peel + len];
            let b = &b_raw[peel..peel + len];
            let dst = &mut dst_backing[peel..peel + len];
            let mut want = vec![0x5Au8; len];
            kernel(dst, a, b);
            xor_into_ref(&mut want, a, b);
            assert_eq!(dst, want.as_slice(), "{label} len={len} peel={peel}");
        }
    }
}

#[test]
fn xor_into_entries_match_scalar() {
    tier_gate::run_entry(x86::bytes::xor_into_sse2, |token: X64V1Token, entry| {
        check_xor_into("xor_into_sse2", |dst, a, b| entry(token, dst, a, b));
    });
    tier_gate::run_entry(x86::bytes::xor_into_avx2, |token: X64V3Token, entry| {
        check_xor_into("xor_into_avx2", |dst, a, b| entry(token, dst, a, b));
    });
    #[cfg(feature = "simd512")]
    tier_gate::run_entry(x86::bytes::xor_into_avx512, |token: X64V4Token, entry| {
        check_xor_into("xor_into_avx512", |dst, a, b| entry(token, dst, a, b));
    });
}

fn check_butterfly_pair_against_fallback<F: FieldBuffer>(
    label: &str,
    byte_lens: &[usize],
    coeffs: &[Elem<F>],
    kernel: impl Fn(&mut [u8], &mut [u8], crate::field::dispatch::ButterflyDir, Elem<F>),
) {
    for &len in byte_lens {
        for (ci, &coeff) in coeffs.iter().enumerate() {
            for &dir in &ALL_BUTTERFLY_DIRS {
                let mut got_lo = seeded_bytes(len, 0x30_00 + (len + ci) as u64);
                let mut got_hi = seeded_bytes(len, 0x40_00 + (len + ci) as u64);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, dir, coeff);
                fallback::butterfly_assign::<F>(&mut want_lo, &mut want_hi, dir, coeff);
                assert_eq!(got_lo, want_lo, "{label} lo len={len} ci={ci} dir={dir:?}");
                assert_eq!(got_hi, want_hi, "{label} hi len={len} ci={ci} dir={dir:?}");
            }
        }
    }
}

fn check_butterfly_rows_against_fallback<F: FieldBuffer, T>(
    label: &str,
    row_lens: &[usize],
    tw_fn: fn(usize) -> T,
    to_elem: fn(usize) -> Elem<F>,
    kernel: impl Fn(
        &mut [u8],
        &mut [u8],
        usize,
        usize,
        crate::field::dispatch::Radix2Dir,
        fn(usize) -> T,
    ),
) {
    for &row_len in row_lens {
        for nrows in [1usize, 3, 5] {
            let total = row_len * nrows;
            for &dir in &ALL_RADIX2_DIRS {
                let mut got_lo = seeded_bytes(total, 0x50_00 + (row_len * 7 + nrows) as u64);
                let mut got_hi = seeded_bytes(total, 0x60_00 + (row_len * 7 + nrows) as u64);
                let mut want_lo = got_lo.clone();
                let mut want_hi = got_hi.clone();
                kernel(&mut got_lo, &mut got_hi, row_len, nrows, dir, tw_fn);
                let bdir = radix2_to_butterfly_dir(dir);
                for (j, (wl, wh)) in want_lo
                    .chunks_exact_mut(row_len)
                    .zip(want_hi.chunks_exact_mut(row_len))
                    .enumerate()
                {
                    fallback::butterfly_assign::<F>(wl, wh, bdir, to_elem(j));
                }
                assert_eq!(
                    got_lo, want_lo,
                    "{label} rows lo row_len={row_len} nrows={nrows} dir={dir:?}"
                );
                assert_eq!(
                    got_hi, want_hi,
                    "{label} rows hi row_len={row_len} nrows={nrows} dir={dir:?}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn check_gf8_matrix_with_and_at<F: TestGf8Poly>(
    label: &str,
    overwrite: bool,
    scattered: bool,
    run: impl Fn(&mut [u8], usize, &[usize], &OwnedMatrix<Prepared>),
) {
    let raw_coeffs = [0u8, 1, 2, 0x53, 0xCA, 0xFF, 0x17, 0x8E];
    for &row_len in &[0usize, 1, 15, 16, 17, 63, 64, 65, 129] {
        for nrows in [1usize, 3, 5] {
            for nsrcs in [0usize, 1, 3, 5] {
                let srcs_owned: Vec<Vec<u8>> = (0..nsrcs)
                    .map(|s| seeded_bytes(row_len, 0x70_00 + (s * 31 + row_len) as u64))
                    .collect();
                let mut coeffs_prep = Vec::with_capacity(nsrcs * nrows);
                let mut coeffs_elem = Vec::with_capacity(nsrcs * nrows);
                for s in 0..nsrcs {
                    for r in 0..nrows {
                        let e = Elem::<F>::from_raw(raw_coeffs[(s * 5 + r * 3) % raw_coeffs.len()]);
                        coeffs_elem.push(e);
                        coeffs_prep.push(prepare_gf8::<F>(e));
                    }
                }
                let matrix = OwnedMatrix {
                    nrows,
                    coeffs: coeffs_prep,
                    srcs: srcs_owned,
                };
                let (mut got, offsets) = if scattered {
                    scattered_row_buf(nrows, row_len, 7, 0x80_00 + row_len as u64)
                } else {
                    let b = seeded_bytes(nrows * row_len, 0x80_00 + row_len as u64);
                    let offs: Vec<usize> = (0..nrows).map(|r| r * row_len).collect();
                    (b, offs)
                };
                let mut want = got.clone();
                run(&mut got, row_len, &offsets, &matrix);
                for (r, &start) in offsets.iter().enumerate() {
                    let slice = &mut want[start..start + row_len];
                    if nsrcs == 0 {
                        if overwrite {
                            slice.fill(0);
                        }
                    } else if overwrite {
                        fallback::mul_row::<F, false>(slice, coeffs_elem[r], &matrix.srcs[0]);
                        for s in 1..nsrcs {
                            fallback::mul_row::<F, true>(
                                slice,
                                coeffs_elem[s * nrows + r],
                                &matrix.srcs[s],
                            );
                        }
                    } else {
                        for (s, src) in matrix.srcs.iter().enumerate() {
                            fallback::mul_row::<F, true>(slice, coeffs_elem[s * nrows + r], src);
                        }
                    }
                }
                assert_eq!(
                    got, want,
                    "{label} len={row_len} nrows={nrows} nsrcs={nsrcs}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn check_gf16_matrix_with_and_at<C: Clone>(
    label: &str,
    overwrite: bool,
    scattered: bool,
    prep: impl Fn(Elem<Rijndael16>) -> C,
    run: impl Fn(&mut [u8], usize, &[usize], &OwnedMatrix<C>),
) {
    let raw_coeffs: [u16; 6] = [0, 1, 2, 0x53A7, 0x8001, 0xFFFF];
    for &row_len in &[0usize, 2, 16, 18, 32, 34, 64, 66, 130] {
        for nrows in [1usize, 3, 5] {
            for nsrcs in [0usize, 1, 4, 9] {
                let srcs_owned: Vec<Vec<u8>> = (0..nsrcs)
                    .map(|s| seeded_bytes(row_len, 0x90_00 + (s * 19 + row_len) as u64))
                    .collect();
                let mut coeffs_prep = Vec::with_capacity(nsrcs * nrows);
                let mut coeffs_elem = Vec::with_capacity(nsrcs * nrows);
                for s in 0..nsrcs {
                    for r in 0..nrows {
                        let e = Elem::<Rijndael16>::from_raw(
                            raw_coeffs[(s * 3 + r * 5) % raw_coeffs.len()],
                        );
                        coeffs_elem.push(e);
                        coeffs_prep.push(prep(e));
                    }
                }
                let matrix = OwnedMatrix {
                    nrows,
                    coeffs: coeffs_prep,
                    srcs: srcs_owned,
                };
                let (mut got, offsets) = if scattered {
                    scattered_row_buf(nrows, row_len, 8, 0xA0_00 + row_len as u64)
                } else {
                    let b = seeded_bytes(nrows * row_len, 0xA0_00 + row_len as u64);
                    let offs: Vec<usize> = (0..nrows).map(|r| r * row_len).collect();
                    (b, offs)
                };
                let mut want = got.clone();
                run(&mut got, row_len, &offsets, &matrix);
                for (r, &start) in offsets.iter().enumerate() {
                    let slice = &mut want[start..start + row_len];
                    if nsrcs == 0 {
                        if overwrite {
                            slice.fill(0);
                        }
                    } else if overwrite {
                        fallback::mul_row::<Rijndael16, false>(
                            slice,
                            coeffs_elem[r],
                            &matrix.srcs[0],
                        );
                        for s in 1..nsrcs {
                            fallback::mul_row::<Rijndael16, true>(
                                slice,
                                coeffs_elem[s * nrows + r],
                                &matrix.srcs[s],
                            );
                        }
                    } else {
                        for (s, src) in matrix.srcs.iter().enumerate() {
                            fallback::mul_row::<Rijndael16, true>(
                                slice,
                                coeffs_elem[s * nrows + r],
                                src,
                            );
                        }
                    }
                }
                assert_eq!(
                    got, want,
                    "{label} len={row_len} nrows={nrows} nsrcs={nsrcs}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn gf8_remaining_matrices_and_butterflies_match_fallback() {
    let gf8_coeffs: Vec<Elem<Aes8>> = GF8_COEFFS.into_iter().map(Elem::<Aes8>::from_raw).collect();
    let rs_coeffs: Vec<Elem<Rs8>> = GF8_COEFFS.into_iter().map(Elem::<Rs8>::from_raw).collect();
    let lens = &[0usize, 1, 15, 16, 17, 31, 32, 33, 64, 65, 129];
    let row_lens = &[1usize, 16, 17, 33, 65];
    let elem_aes = |r: usize| Elem::<Aes8>::from_raw(GF8_COEFFS[r % GF8_COEFFS.len()]);
    let elem_rs = |r: usize| Elem::<Rs8>::from_raw(GF8_COEFFS[r % GF8_COEFFS.len()]);

    tier_gate::run_entry(x86::gf8::mul_into_matrix_ssse3_with, |t: X64V2Token, e| {
        check_gf8_matrix_with_and_at::<Aes8>(
            "gf8 ssse3 into_matrix",
            true,
            false,
            |dst, rl, offs, m| {
                e(t, dst, rl, offs.len(), m);
            },
        );
    });
    tier_gate::run_entry(
        x86::gf8::mul_add_matrix_at_ssse3_with,
        |t: X64V2Token, e| {
            check_gf8_matrix_with_and_at::<Rs8>(
                "gf8 ssse3 add_matrix_at",
                false,
                true,
                |dst, rl, offs, m| {
                    e(t, dst, rl, offs, m);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf8::mul_into_matrix_at_ssse3_with,
        |t: X64V2Token, e| {
            check_gf8_matrix_with_and_at::<Aes8>(
                "gf8 ssse3 into_matrix_at",
                true,
                true,
                |dst, rl, offs, m| {
                    e(t, dst, rl, offs, m);
                },
            );
        },
    );
    tier_gate::run_entry(x86::gf8::butterfly_assign_ssse3, |t: X64V2Token, e| {
        check_butterfly_pair_against_fallback("gf8 ssse3 bfly", lens, &gf8_coeffs, |l, h, d, c| {
            e(t, l, h, d, scale_table::<Aes8>(c));
        });
    });
    tier_gate::run_entry(x86::gf8::butterfly_rows_assign_ssse3, |t: X64V2Token, e| {
        check_butterfly_rows_against_fallback(
            "gf8 ssse3 bfly_rows",
            row_lens,
            tw_aes8_tbl,
            elem_aes,
            |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            },
        );
    });

    tier_gate::run_entry(x86::gf8::mul_into_matrix_avx2_with, |t: X64V3Token, e| {
        check_gf8_matrix_with_and_at::<Aes8>(
            "gf8 avx2 into_matrix",
            true,
            false,
            |dst, rl, offs, m| {
                e(t, dst, rl, offs.len(), m);
            },
        );
    });
    tier_gate::run_entry(x86::gf8::mul_add_matrix_at_avx2_with, |t: X64V3Token, e| {
        check_gf8_matrix_with_and_at::<Rs8>(
            "gf8 avx2 add_matrix_at",
            false,
            true,
            |dst, rl, offs, m| {
                e(t, dst, rl, offs, m);
            },
        );
    });
    tier_gate::run_entry(
        x86::gf8::mul_into_matrix_at_avx2_with,
        |t: X64V3Token, e| {
            check_gf8_matrix_with_and_at::<Aes8>(
                "gf8 avx2 into_matrix_at",
                true,
                true,
                |dst, rl, offs, m| {
                    e(t, dst, rl, offs, m);
                },
            );
        },
    );
    tier_gate::run_entry(x86::gf8::butterfly_assign_avx2, |t: X64V3Token, e| {
        check_butterfly_pair_against_fallback("gf8 avx2 bfly", lens, &gf8_coeffs, |l, h, d, c| {
            e(t, l, h, d, scale_table::<Aes8>(c));
        });
    });
    tier_gate::run_entry(x86::gf8::butterfly_rows_assign_avx2, |t: X64V3Token, e| {
        check_butterfly_rows_against_fallback(
            "gf8 avx2 bfly_rows",
            row_lens,
            tw_rs8_tbl,
            elem_rs,
            |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            },
        );
    });

    tier_gate::run_entry(
        x86::gf8::butterfly_assign_gfni::<true>,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_pair_against_fallback(
                "gf8 gfni aes bfly",
                lens,
                &gf8_coeffs,
                |l, h, d, c| {
                    e(t, l, h, d, prepare_gf8::<Aes8>(c));
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf8::butterfly_assign_gfni::<false>,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_pair_against_fallback(
                "gf8 gfni rs bfly",
                lens,
                &rs_coeffs,
                |l, h, d, c| {
                    e(t, l, h, d, prepare_gf8::<Rs8>(c));
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf8::butterfly_rows_assign_gfni::<true>,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_rows_against_fallback(
                "gf8 gfni aes bfly_rows",
                row_lens,
                tw_aes8_prep,
                elem_aes,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf8::butterfly_rows_assign_gfni::<false>,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_rows_against_fallback(
                "gf8 gfni rs bfly_rows",
                row_lens,
                tw_rs8_prep,
                elem_rs,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );

    #[cfg(feature = "simd512")]
    {
        tier_gate::run_entry(x86::gf8::butterfly_assign_avx512, |t: X64V4xToken, e| {
            check_butterfly_pair_against_fallback(
                "gf8 avx512 aes bfly",
                lens,
                &gf8_coeffs,
                |l, h, d, c| {
                    e(t, l, h, d, prepare_gf8::<Aes8>(c));
                },
            );
            check_butterfly_pair_against_fallback(
                "gf8 avx512 rs bfly",
                lens,
                &rs_coeffs,
                |l, h, d, c| {
                    e(t, l, h, d, prepare_gf8::<Rs8>(c));
                },
            );
        });
        tier_gate::run_entry(
            x86::gf8::butterfly_rows_assign_avx512,
            |t: X64V4xToken, e| {
                check_butterfly_rows_against_fallback(
                    "gf8 avx512 rs bfly_rows",
                    row_lens,
                    tw_rs8_prep,
                    elem_rs,
                    |l, h, rl, nr, d, tw| {
                        e(t, l, h, rl, nr, d, tw);
                    },
                );
            },
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn gf16_remaining_matrices_and_butterflies_match_fallback() {
    let coeffs: Vec<Elem<Rijndael16>> = GF16_COEFFS
        .into_iter()
        .map(Elem::<Rijndael16>::from_raw)
        .collect();
    let lens = &[0usize, 2, 16, 18, 32, 34, 64, 66, 130];
    let row_lens = &[2usize, 16, 18, 34, 66];
    let elem_gf16 = |r: usize| Elem::<Rijndael16>::from_raw(GF16_COEFFS[r % GF16_COEFFS.len()]);

    tier_gate::run_entry(x86::gf16::mul_into_matrix_ssse3_with, |t: X64V2Token, e| {
        check_gf16_matrix_with_and_at(
            "gf16 ssse3 into_matrix",
            true,
            false,
            TowerTables::new,
            |d, rl, o, m| {
                e(t, d, rl, o.len(), m);
            },
        );
    });
    tier_gate::run_entry(
        x86::gf16::mul_add_matrix_at_ssse3_with,
        |t: X64V2Token, e| {
            check_gf16_matrix_with_and_at(
                "gf16 ssse3 add_matrix_at",
                false,
                true,
                TowerTables::new,
                |d, rl, o, m| {
                    e(t, d, rl, o, m);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_at_ssse3_with,
        |t: X64V2Token, e| {
            check_gf16_matrix_with_and_at(
                "gf16 ssse3 into_matrix_at",
                true,
                true,
                TowerTables::new,
                |d, rl, o, m| {
                    e(t, d, rl, o, m);
                },
            );
        },
    );
    tier_gate::run_entry(x86::gf16::butterfly_assign_ssse3, |t: X64V2Token, e| {
        check_butterfly_pair_against_fallback("gf16 ssse3 bfly", lens, &coeffs, |l, h, d, c| {
            e(t, l, h, d, &TowerTables::new(c));
        });
    });
    tier_gate::run_entry(
        x86::gf16::butterfly_rows_assign_ssse3,
        |t: X64V2Token, e| {
            check_butterfly_rows_against_fallback(
                "gf16 ssse3 bfly_rows",
                row_lens,
                tw_gf16_tbl,
                elem_gf16,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );

    tier_gate::run_entry(x86::gf16::mul_add_matrix_avx2_with, |t: X64V3Token, e| {
        check_gf16_matrix_with_and_at(
            "gf16 avx2 add_matrix",
            false,
            false,
            TowerTables::new,
            |d, rl, o, m| {
                e(t, d, rl, o.len(), m);
            },
        );
    });
    tier_gate::run_entry(x86::gf16::mul_into_matrix_avx2_with, |t: X64V3Token, e| {
        check_gf16_matrix_with_and_at(
            "gf16 avx2 into_matrix",
            true,
            false,
            TowerTables::new,
            |d, rl, o, m| {
                e(t, d, rl, o.len(), m);
            },
        );
    });
    tier_gate::run_entry(
        x86::gf16::mul_add_matrix_at_avx2_with,
        |t: X64V3Token, e| {
            check_gf16_matrix_with_and_at(
                "gf16 avx2 add_matrix_at",
                false,
                true,
                TowerTables::new,
                |d, rl, o, m| {
                    e(t, d, rl, o, m);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_at_avx2_with,
        |t: X64V3Token, e| {
            check_gf16_matrix_with_and_at(
                "gf16 avx2 into_matrix_at",
                true,
                true,
                TowerTables::new,
                |d, rl, o, m| {
                    e(t, d, rl, o, m);
                },
            );
        },
    );
    tier_gate::run_entry(x86::gf16::butterfly_assign_avx2, |t: X64V3Token, e| {
        check_butterfly_pair_against_fallback("gf16 avx2 bfly", lens, &coeffs, |l, h, d, c| {
            e(t, l, h, d, &TowerTables::new(c));
        });
    });
    tier_gate::run_entry(x86::gf16::butterfly_rows_assign_avx2, |t: X64V3Token, e| {
        check_butterfly_rows_against_fallback(
            "gf16 avx2 bfly_rows",
            row_lens,
            tw_gf16_tbl,
            elem_gf16,
            |l, h, rl, nr, d, tw| {
                e(t, l, h, rl, nr, d, tw);
            },
        );
    });

    tier_gate::run_entry(
        x86::gf16::mul_add_matrix_at_gfni_with,
        |t: X64V3GfniCryptoToken, e| {
            check_gf16_matrix_with_and_at(
                "gf16 gfni add_matrix_at",
                false,
                true,
                TowerCoeff::new,
                |d, rl, o, m| {
                    e(t, d, rl, o, m);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_at_gfni_with,
        |t: X64V3GfniCryptoToken, e| {
            check_gf16_matrix_with_and_at(
                "gf16 gfni into_matrix_at",
                true,
                true,
                TowerCoeff::new,
                |d, rl, o, m| {
                    e(t, d, rl, o, m);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::gf16::butterfly_assign_gfni,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_pair_against_fallback("gf16 gfni bfly", lens, &coeffs, |l, h, d, c| {
                e(t, l, h, d, TowerCoeff::new(c));
            });
        },
    );
    tier_gate::run_entry(
        x86::gf16::butterfly_rows_assign_gfni,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_rows_against_fallback(
                "gf16 gfni bfly_rows",
                row_lens,
                tw_gf16_tc,
                elem_gf16,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );

    #[cfg(feature = "simd512")]
    {
        tier_gate::run_entry(
            x86::gf16::mul_add_matrix_at_avx512_with,
            |t: X64V4xToken, e| {
                check_gf16_matrix_with_and_at(
                    "gf16 avx512 add_matrix_at",
                    false,
                    true,
                    TowerCoeff::new,
                    |d, rl, o, m| {
                        e(t, d, rl, o, m);
                    },
                );
            },
        );
        tier_gate::run_entry(
            x86::gf16::mul_into_matrix_at_avx512_with,
            |t: X64V4xToken, e| {
                check_gf16_matrix_with_and_at(
                    "gf16 avx512 into_matrix_at",
                    true,
                    true,
                    TowerCoeff::new,
                    |d, rl, o, m| {
                        e(t, d, rl, o, m);
                    },
                );
            },
        );
        tier_gate::run_entry(x86::gf16::butterfly_assign_avx512, |t: X64V4xToken, e| {
            check_butterfly_pair_against_fallback(
                "gf16 avx512 bfly",
                lens,
                &coeffs,
                |l, h, d, c| {
                    e(t, l, h, d, TowerCoeff::new(c));
                },
            );
        });
        tier_gate::run_entry(
            x86::gf16::butterfly_rows_assign_avx512,
            |t: X64V4xToken, e| {
                check_butterfly_rows_against_fallback(
                    "gf16 avx512 bfly_rows",
                    row_lens,
                    tw_gf16_tc,
                    elem_gf16,
                    |l, h, rl, nr, d, tw| {
                        e(t, l, h, rl, nr, d, tw);
                    },
                );
            },
        );
    }
}

#[test]
fn gf32_and_gf64_gfni_butterflies_match_fallback() {
    let c32: Vec<Elem<Rijndael32>> = GF32_COEFFS
        .into_iter()
        .map(Elem::<Rijndael32>::from_raw)
        .collect();
    let c64: Vec<Elem<Rijndael64>> = GF64_COEFFS
        .into_iter()
        .map(Elem::<Rijndael64>::from_raw)
        .collect();

    let lens32 = &[0usize, 4, 16, 20, 32, 36, 68];
    let rows32 = &[4usize, 20, 36];
    let lens64 = &[0usize, 8, 16, 24, 32, 40, 72];
    let rows64 = &[8usize, 24, 40];

    tier_gate::run_entry(
        x86::gf32::butterfly_assign_gfni,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_pair_against_fallback("gf32 gfni bfly", lens32, &c32, |l, h, d, c| {
                e(t, l, h, d, c, gf32_tiles_raw(c.to_raw()));
            });
        },
    );
    tier_gate::run_entry(
        x86::gf32::butterfly_rows_assign_gfni,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_rows_against_fallback(
                "gf32 gfni bfly_rows",
                rows32,
                tw_gf32,
                tw_gf32,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );

    tier_gate::run_entry(
        x86::gf64::butterfly_assign_gfni,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_pair_against_fallback("gf64 gfni bfly", lens64, &c64, |l, h, d, c| {
                e(t, l, h, d, c, gf64_tiles_raw(c.to_raw()));
            });
        },
    );
    tier_gate::run_entry(
        x86::gf64::butterfly_rows_assign_gfni,
        |t: X64V3GfniCryptoToken, e| {
            check_butterfly_rows_against_fallback(
                "gf64 gfni bfly_rows",
                rows64,
                tw_gf64,
                tw_gf64,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );
}

#[test]
fn fan_paar_gf16_butterflies_match_fallback() {
    let fp16_c: Vec<Elem<FanPaar16>> = GF16_COEFFS
        .into_iter()
        .map(Elem::<FanPaar16>::from_raw)
        .collect();
    let lens16 = &[0usize, 2, 16, 18, 32, 34, 66];
    let rows16 = &[2usize, 18, 34];
    let elem_fp16 = |r: usize| Elem::<FanPaar16>::from_raw(GF16_COEFFS[r % GF16_COEFFS.len()]);

    tier_gate::run_entry(
        x86::fan_paar::gf16::butterfly_assign_ssse3,
        |t: X64V2Token, e| {
            check_butterfly_pair_against_fallback(
                "fp16 ssse3 bfly",
                lens16,
                &fp16_c,
                |l, h, d, c| {
                    e(t, l, h, d, &FpTowerTables::new(c));
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf16::butterfly_rows_assign_ssse3,
        |t: X64V2Token, e| {
            check_butterfly_rows_against_fallback(
                "fp16 ssse3 bfly_rows",
                rows16,
                tw_fp16,
                elem_fp16,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );

    tier_gate::run_entry(
        x86::fan_paar::gf16::butterfly_assign_avx2,
        |t: X64V3Token, e| {
            check_butterfly_pair_against_fallback(
                "fp16 avx2 bfly",
                lens16,
                &fp16_c,
                |l, h, d, c| {
                    e(t, l, h, d, &FpTowerTables::new(c));
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf16::butterfly_rows_assign_avx2,
        |t: X64V3Token, e| {
            check_butterfly_rows_against_fallback(
                "fp16 avx2 bfly_rows",
                rows16,
                tw_fp16,
                elem_fp16,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );
}

#[test]
fn fan_paar_gf32_and_gf64_butterflies_match_fallback() {
    let fp32_c: Vec<Elem<FanPaar32>> = GF32_COEFFS
        .into_iter()
        .map(Elem::<FanPaar32>::from_raw)
        .collect();
    let fp64_c: Vec<Elem<FanPaar64>> = GF64_COEFFS
        .into_iter()
        .map(Elem::<FanPaar64>::from_raw)
        .collect();
    let lens32 = &[0usize, 4, 16, 20, 32, 36, 68];
    let rows32 = &[4usize, 20, 36];
    let lens64 = &[0usize, 8, 16, 24, 32, 40, 72];
    let rows64 = &[8usize, 24, 40];

    tier_gate::run_entry(
        x86::fan_paar::gf32::butterfly_assign_avx2,
        |t: X64V3Token, e| {
            check_butterfly_pair_against_fallback(
                "fp32 avx2 bfly",
                lens32,
                &fp32_c,
                |l, h, d, c| {
                    e(t, l, h, d, c);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf32::butterfly_rows_assign_avx2,
        |t: X64V3Token, e| {
            check_butterfly_rows_against_fallback(
                "fp32 avx2 bfly_rows",
                rows32,
                tw_fp32,
                tw_fp32,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );

    tier_gate::run_entry(
        x86::fan_paar::gf64::butterfly_assign_avx2,
        |t: X64V3Token, e| {
            check_butterfly_pair_against_fallback(
                "fp64 avx2 bfly",
                lens64,
                &fp64_c,
                |l, h, d, c| {
                    e(t, l, h, d, c);
                },
            );
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf64::butterfly_rows_assign_avx2,
        |t: X64V3Token, e| {
            check_butterfly_rows_against_fallback(
                "fp64 avx2 bfly_rows",
                rows64,
                tw_fp64,
                tw_fp64,
                |l, h, rl, nr, d, tw| {
                    e(t, l, h, rl, nr, d, tw);
                },
            );
        },
    );
}
