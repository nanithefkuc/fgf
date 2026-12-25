//! Fan-Paar tower differentials outside the cross-family suites: the
//! prepared matrix plan against one dispatched row application per term.

#[cfg(feature = "alloc")]
use super::*;

#[cfg(feature = "alloc")]
#[test]
fn macro_kernels_matrix_plan_matches_per_row_application() {
    // The prepared matrix plan applies the same prepared coefficients row by
    // row; compare against one `mul_add` per row and term.
    let row_len = 8;
    let srcs: Vec<Vec<u8>> = vec![noise(row_len, 0x71), noise(row_len, 0x72)];
    let coeffs = [
        Elem::<FanPaar8Field>::from_raw(1),
        Elem::<FanPaar8Field>::from_raw(0x8d),
    ];
    let prepared: Vec<_> = coeffs
        .iter()
        .copied()
        .map(|coeff| <FanPaar8Field>::prepare(RawDispatch, coeff))
        .collect();
    // Source-major layout: term 0 uses (prepared[0], prepared[1]), term 1
    // uses (prepared[1], prepared[0]).
    let values = [coeffs[0], coeffs[1], coeffs[1], coeffs[0]];
    let flat = [prepared[0], prepared[1], prepared[1], prepared[0]];

    let mut got = noise(2 * row_len, 0x73);
    let mut want = got.clone();
    <FanPaar8Field as KernelDispatch>::mul_add_matrix_plan(
        RawDispatch,
        &mut got,
        row_len,
        2,
        &values,
        &flat,
        &[&srcs[0], &srcs[1]],
    );
    for (term, src) in srcs.iter().enumerate() {
        let row_coeffs = if term == 0 {
            [&prepared[0], &prepared[1]]
        } else {
            [&prepared[1], &prepared[0]]
        };
        for (row, coeff) in want.chunks_exact_mut(row_len).zip(row_coeffs) {
            <FanPaar8Field as KernelDispatch>::mul_add(RawDispatch, row, coeff, src);
        }
    }
    assert_eq!(got, want, "prepared matrix");
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_byte_shuffle_matches_descriptor() {
    use super::*;
    use crate::field::binary::tower::{FANPAAR8_DESC, FanPaar8Field};
    use crate::kernel::tables::{FpScaleTable, fp_scale_table};
    use crate::kernel::x86;

    /// The descriptor product of one coefficient over each source byte.
    fn expected(coeff: u8, src: &[u8]) -> Vec<u8> {
        src.iter()
            .map(|&x| {
                FANPAAR8_DESC
                    .mul(u64::from(coeff), u64::from(x))
                    .to_le_bytes()[0]
            })
            .collect()
    }

    fn check_add(add: impl Fn(&mut [u8], &FpScaleTable, &[u8])) {
        for &len in XOR_LENGTHS {
            let src = noise(len, 0x4de);
            let initial = noise(len, 0xf04);
            for coeff in [0, 1, 0x10, 0x2d, 0x80, 0xff] {
                let table = fp_scale_table(Elem::<FanPaar8Field>::from_raw(coeff));
                let product = expected(coeff, &src);
                let mut dst = initial.clone();
                add(&mut dst, table, &src);
                for ((&out, &before), &p) in dst.iter().zip(&initial).zip(&product) {
                    assert_eq!(out, before ^ p);
                }
            }
        }
    }

    fn check_into(into: impl Fn(&mut [u8], &FpScaleTable, &[u8])) {
        for &len in XOR_LENGTHS {
            let src = noise(len, 0x4de);
            for coeff in [0, 1, 0x10, 0x2d, 0x80, 0xff] {
                let table = fp_scale_table(Elem::<FanPaar8Field>::from_raw(coeff));
                let product = expected(coeff, &src);
                let mut dst = noise(len, 0xf04);
                into(&mut dst, table, &src);
                assert_eq!(dst, product);
            }
        }
    }

    fn check_assign(assign: impl Fn(&mut [u8], &FpScaleTable)) {
        for &len in XOR_LENGTHS {
            let src = noise(len, 0x4de);
            for coeff in [0, 1, 0x10, 0x2d, 0x80, 0xff] {
                let table = fp_scale_table(Elem::<FanPaar8Field>::from_raw(coeff));
                let product = expected(coeff, &src);
                let mut dst = src.clone();
                assign(&mut dst, table);
                assert_eq!(dst, product);
            }
        }
    }

    tier_gate::run_entry(x86::gf8::mul_add_avx2, |token, entry| {
        check_add(|dst, table, src| entry(token, dst, table, src));
    });
    tier_gate::run_entry(x86::gf8::mul_into_avx2, |token, entry| {
        check_into(|dst, table, src| entry(token, dst, table, src));
    });
    tier_gate::run_entry(x86::gf8::mul_assign_avx2, |token, entry| {
        check_assign(|dst, table| entry(token, dst, table));
    });
    tier_gate::run_entry(x86::gf8::mul_add_ssse3, |token, entry| {
        check_add(|dst, table, src| entry(token, dst, table, src));
    });
    tier_gate::run_entry(x86::gf8::mul_into_ssse3, |token, entry| {
        check_into(|dst, table, src| entry(token, dst, table, src));
    });
    tier_gate::run_entry(x86::gf8::mul_assign_ssse3, |token, entry| {
        check_assign(|dst, table| entry(token, dst, table));
    });
}

// The fused multi-row shuffle entries over the Fan-Paar byte field: the
// bank entry is one coefficient's tables, and the kernels consume it
// through the same `Coeffs` and `Matrix` providers as the Rijndael rows.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_scatter_matches_descriptor_on_avx2() {
    use super::*;
    use crate::field::binary::tower::FANPAAR8_DESC;
    use crate::kernel::x86;

    const FP_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let prepared_at = |j: usize| Prepared::fan_paar(FP_COEFFS[j % FP_COEFFS.len()]);
    let reference = |row: &mut [u8], coeff: Prepared, src: &[u8]| {
        let byte = u64::from(coeff.byte());
        for (d, &s) in row.iter_mut().zip(src) {
            *d ^= FANPAAR8_DESC.mul(byte, u64::from(s)).to_le_bytes()[0];
        }
    };
    tier_gate::run_entry(x86::gf8::mul_add_scatter_avx2, |token, entry| {
        check_scatter(
            "fan-paar8 avx2 scatter",
            prepared_at,
            reference,
            |rows, row_len, coeffs, src| entry(token, rows, row_len, coeffs, src),
        );
    });
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_scatter_matches_descriptor_on_ssse3() {
    use super::*;
    use crate::field::binary::tower::FANPAAR8_DESC;
    use crate::kernel::x86;

    const FP_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let prepared_at = |j: usize| Prepared::fan_paar(FP_COEFFS[j % FP_COEFFS.len()]);
    let reference = |row: &mut [u8], coeff: Prepared, src: &[u8]| {
        let byte = u64::from(coeff.byte());
        for (d, &s) in row.iter_mut().zip(src) {
            *d ^= FANPAAR8_DESC.mul(byte, u64::from(s)).to_le_bytes()[0];
        }
    };
    tier_gate::run_entry(x86::gf8::mul_add_scatter_ssse3, |token, entry| {
        check_scatter(
            "fan-paar8 ssse3 scatter",
            prepared_at,
            reference,
            |rows, row_len, coeffs, src| entry(token, rows, row_len, coeffs, src),
        );
    });
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_gather_matches_descriptor_on_avx2() {
    use super::*;
    use crate::field::binary::tower::FANPAAR8_DESC;
    use crate::kernel::x86;

    const FP_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let prepared_at = |j: usize| Prepared::fan_paar(FP_COEFFS[j % FP_COEFFS.len()]);
    let reference = |row: &mut [u8], coeff: Prepared, src: &[u8]| {
        let byte = u64::from(coeff.byte());
        for (d, &s) in row.iter_mut().zip(src) {
            *d ^= FANPAAR8_DESC.mul(byte, u64::from(s)).to_le_bytes()[0];
        }
    };
    tier_gate::run_entry(x86::gf8::mul_add_gather_avx2, |token, entry| {
        check_gather(
            "fan-paar8 avx2 gather",
            prepared_at,
            reference,
            |dst, coeffs, srcs| entry(token, dst, coeffs, srcs),
        );
    });
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_gather_matches_descriptor_on_ssse3() {
    use super::*;
    use crate::field::binary::tower::FANPAAR8_DESC;
    use crate::kernel::x86;

    const FP_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let prepared_at = |j: usize| Prepared::fan_paar(FP_COEFFS[j % FP_COEFFS.len()]);
    let reference = |row: &mut [u8], coeff: Prepared, src: &[u8]| {
        let byte = u64::from(coeff.byte());
        for (d, &s) in row.iter_mut().zip(src) {
            *d ^= FANPAAR8_DESC.mul(byte, u64::from(s)).to_le_bytes()[0];
        }
    };
    tier_gate::run_entry(x86::gf8::mul_add_gather_ssse3, |token, entry| {
        check_gather(
            "fan-paar8 ssse3 gather",
            prepared_at,
            reference,
            |dst, coeffs, srcs| entry(token, dst, coeffs, srcs),
        );
    });
}

// The matrix entries run inside the per-case closure so the borrowed term
// view stays alive across the receipt: the same shape
// `check_prepared_matrix!` uses for the Rijndael rows.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_matrix_matches_descriptor_on_avx2() {
    use super::*;
    use crate::field::binary::tower::FANPAAR8_DESC;
    use crate::kernel::x86;

    const FP_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let coeff_at = |t: usize, j: usize| FP_COEFFS[(t * 7 + j) % FP_COEFFS.len()];
    let reference = |row: &mut [u8], coeff: u8, src: &[u8]| {
        let byte = u64::from(coeff);
        for (d, &s) in row.iter_mut().zip(src) {
            *d ^= FANPAAR8_DESC.mul(byte, u64::from(s)).to_le_bytes()[0];
        }
    };
    if tier_gate::summon::<X64V3Token>().is_none() {
        return;
    }
    check_matrix(
        "fan-paar8 avx2 matrix",
        coeff_at,
        reference,
        |rows, row_len, nrows, terms, want| {
            let sets: Vec<Vec<Prepared>> = terms
                .iter()
                .map(|(coeffs, _)| coeffs.iter().map(|&c| Prepared::fan_paar(c)).collect())
                .collect();
            let pairs: Vec<(&[Prepared], &[u8])> = sets
                .iter()
                .zip(terms.iter().map(|&(_, src)| src))
                .map(|(set, src)| (set.as_slice(), src))
                .collect();
            tier_gate::run_entry(x86::gf8::mul_add_matrix_avx2_with, |token, entry| {
                entry(token, rows, row_len, nrows, &pairs[..]);
                assert_eq!(rows, want, "fan-paar8 avx2 matrix");
            });
        },
    );
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn fan_paar_matrix_matches_descriptor_on_ssse3() {
    use super::*;
    use crate::field::binary::tower::FANPAAR8_DESC;
    use crate::kernel::x86;

    const FP_COEFFS: [u8; 10] = [0, 1, 2, 3, 0x10, 0x53, 0x8d, 0xa5, 0xd3, 0xff];
    let coeff_at = |t: usize, j: usize| FP_COEFFS[(t * 7 + j) % FP_COEFFS.len()];
    let reference = |row: &mut [u8], coeff: u8, src: &[u8]| {
        let byte = u64::from(coeff);
        for (d, &s) in row.iter_mut().zip(src) {
            *d ^= FANPAAR8_DESC.mul(byte, u64::from(s)).to_le_bytes()[0];
        }
    };
    if tier_gate::summon::<X64V2Token>().is_none() {
        return;
    }
    check_matrix(
        "fan-paar8 ssse3 matrix",
        coeff_at,
        reference,
        |rows, row_len, nrows, terms, want| {
            let sets: Vec<Vec<Prepared>> = terms
                .iter()
                .map(|(coeffs, _)| coeffs.iter().map(|&c| Prepared::fan_paar(c)).collect())
                .collect();
            let pairs: Vec<(&[Prepared], &[u8])> = sets
                .iter()
                .zip(terms.iter().map(|&(_, src)| src))
                .map(|(set, src)| (set.as_slice(), src))
                .collect();
            tier_gate::run_entry(x86::gf8::mul_add_matrix_ssse3_with, |token, entry| {
                entry(token, rows, row_len, nrows, &pairs[..]);
                assert_eq!(rows, want, "fan-paar8 ssse3 matrix");
            });
        },
    );
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn fan_paar16_gfni_kernels_match_scalar() {
    use super::*;
    use crate::field::binary::tower::{FanPaar16Field, fanpaar16_mul};
    use crate::kernel::tables::TowerCoeff;
    use crate::kernel::x86;

    const LENS: &[usize] = &[
        0, 2, 4, 14, 16, 18, 30, 32, 34, 62, 64, 66, 94, 126, 128, 130, 254, 256, 258, 514,
    ];
    const COEFFS: &[u16] = &[0, 1, 0x0002, 0x0010, 0x0100, 0x53a7, 0xbeef, 0xffff];

    let fp_mul_add_ref = |dst: &mut [u8], coeff: u16, src: &[u8]| {
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let p = fanpaar16_mul(coeff, u16::from_le_bytes([s[0], s[1]]));
            let out = u16::from_le_bytes([d[0], d[1]]) ^ p;
            d.copy_from_slice(&out.to_le_bytes());
        }
    };

    tier_gate::run_entry(x86::fan_paar::gf16::mul_add_gfni, |token, entry| {
        for &len in LENS {
            for off in [0usize, 1, 15, 16] {
                let s_buf = noise(len + off, 0xa10 + len as u64);
                let init_buf = noise(len + off, 0xa11 + len as u64);
                let src = &s_buf[off..];
                for &coeff in COEFFS {
                    let mut got = init_buf[off..].to_vec();
                    let mut want = got.clone();
                    entry(token, &mut got, coeff, src);
                    fp_mul_add_ref(&mut want, coeff, src);
                    assert_eq!(
                        got, want,
                        "fp16 mul_add_gfni len={len} off={off} c={coeff:#x}"
                    );
                }
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_assign_gfni, |token, entry| {
        for &len in LENS {
            let init = noise(len, 0xa20 + len as u64);
            for &coeff in COEFFS {
                let mut got = init.clone();
                let mut want = init.clone();
                entry(token, &mut got, coeff);
                scalar::mul_assign::<FanPaar16Field>(
                    &mut want,
                    Elem::<FanPaar16Field>::from_raw(coeff),
                );
                assert_eq!(got, want, "fp16 mul_assign_gfni len={len} c={coeff:#x}");
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_into_gfni, |token, entry| {
        for &len in LENS {
            let src = noise(len, 0xa30 + len as u64);
            for &coeff in COEFFS {
                let mut got = noise(len, 0xa31 + len as u64);
                let mut want = vec![0u8; len];
                entry(token, &mut got, coeff, &src);
                fp_mul_add_ref(&mut want, coeff, &src);
                assert_eq!(got, want, "fp16 mul_into_gfni len={len} c={coeff:#x}");
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_add_scatter_gfni, |token, entry| {
        for &row_len in &[0usize, 2, 16, 30, 32, 34, 62, 64, 94, 130] {
            for &nrows in &[0usize, 1, 2, 3, 4, 5, 7] {
                let src = noise(row_len, 0xa40 + row_len as u64);
                let coeffs: Vec<u16> = (0..nrows).map(|j| COEFFS[j % COEFFS.len()]).collect();
                let mut got = noise(row_len * nrows + 6, 0xa41);
                let mut want = got.clone();
                entry(token, &mut got, row_len, coeffs.as_slice(), &src);
                if row_len > 0 {
                    for (row, &c) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                        fp_mul_add_ref(row, c, &src);
                    }
                }
                assert_eq!(got, want, "fp16 scatter gfni len={row_len} nrows={nrows}");
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_add_gather_gfni, |token, entry| {
        for &row_len in &[0usize, 2, 16, 30, 32, 34, 62, 64, 94, 130] {
            for &nsrcs in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 10, 16] {
                let sources: Vec<Vec<u8>> = (0..nsrcs)
                    .map(|t| noise(row_len, 0xa50 + t as u64))
                    .collect();
                let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                let coeffs: Vec<u16> = (0..nsrcs)
                    .map(|t| COEFFS[(t * 3 + 1) % COEFFS.len()])
                    .collect();
                let mut got = noise(row_len, 0xa51);
                let mut want = got.clone();
                entry(token, &mut got, coeffs.as_slice(), &srcs);
                for (&c, &s) in coeffs.iter().zip(&srcs) {
                    fp_mul_add_ref(&mut want, c, s);
                }
                assert_eq!(
                    got, want,
                    "fp16 add_gather gfni len={row_len} nsrcs={nsrcs}"
                );
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_into_gather_gfni, |token, entry| {
        for &row_len in &[0usize, 2, 16, 30, 32, 34, 62, 64, 94, 130] {
            for &nsrcs in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 10, 16] {
                let sources: Vec<Vec<u8>> = (0..nsrcs)
                    .map(|t| noise(row_len, 0xa60 + t as u64))
                    .collect();
                let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                let coeffs: Vec<u16> = (0..nsrcs)
                    .map(|t| COEFFS[(t * 5 + 2) % COEFFS.len()])
                    .collect();
                let mut got = noise(row_len, 0xa61);
                let mut want = vec![0u8; row_len];
                entry(token, &mut got, coeffs.as_slice(), &srcs);
                for (&c, &s) in coeffs.iter().zip(&srcs) {
                    fp_mul_add_ref(&mut want, c, s);
                }
                assert_eq!(
                    got, want,
                    "fp16 into_gather gfni len={row_len} nsrcs={nsrcs}"
                );
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_elementwise_gfni, |token, entry| {
        for &len in LENS {
            let a = noise(len, 0xa70 + len as u64);
            let b = noise(len, 0xa71 + len as u64);
            let mut got = noise(len, 0xa72 + len as u64);
            let mut want = vec![0u8; len];
            entry(token, &mut got, &a, &b);
            scalar::mul_elementwise::<FanPaar16Field>(&mut want, &a, &b);
            assert_eq!(got, want, "fp16 elem_mul gfni len={len}");
        }
    });
    tier_gate::run_entry(
        x86::fan_paar::gf16::mul_elementwise_assign_gfni,
        |token, entry| {
            for &len in LENS {
                let mut got = noise(len, 0xa80 + len as u64);
                let b = noise(len, 0xa81 + len as u64);
                let mut want = got.clone();
                entry(token, &mut got, &b);
                scalar::mul_elementwise_assign::<FanPaar16Field>(&mut want, &b);
                assert_eq!(got, want, "fp16 elem_assign gfni len={len}");
            }
        },
    );
    if tier_gate::summon::<X64V3GfniCryptoToken>().is_some() {
        for &row_len in &[0usize, 2, 30, 32, 34, 62, 64, 94, 128, 130] {
            for &nrows in &[0usize, 1, 2, 3, 4, 5, 7] {
                for &nterms in &[0usize, 1, 4, 10, 33] {
                    let sources: Vec<Vec<u8>> = (0..nterms)
                        .map(|t| noise(row_len, 0xa90 + t as u64))
                        .collect();
                    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                    let raw_coeffs: Vec<u16> = (0..nterms * nrows)
                        .map(|i| ((i * 0x1337 + 0x25) & 0xffff) as u16)
                        .collect();
                    let compact: Vec<TowerCoeff> = raw_coeffs
                        .iter()
                        .map(|&c| x86::fan_paar::gf16::fp_tower_coeff(c))
                        .collect();
                    let matrix = crate::kernel::FlatMatrix {
                        coefficients: &compact,
                        nrows,
                        sources: &src_refs,
                    };
                    let init = noise(row_len * nrows + 6, 0xa91);
                    let mut want_add = init.clone();
                    let mut want_into = init.clone();
                    want_into[..row_len * nrows].fill(0);
                    if row_len > 0 {
                        for (t, &src) in src_refs.iter().enumerate() {
                            for r in 0..nrows {
                                let c = raw_coeffs[t * nrows + r];
                                fp_mul_add_ref(
                                    &mut want_add[r * row_len..(r + 1) * row_len],
                                    c,
                                    src,
                                );
                                fp_mul_add_ref(
                                    &mut want_into[r * row_len..(r + 1) * row_len],
                                    c,
                                    src,
                                );
                            }
                        }
                    }
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_add_matrix_gfni_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut got = init.clone();
                            entry(token, &mut got, row_len, nrows, &matrix);
                            assert_eq!(got, want_add);
                        },
                    );
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_into_matrix_gfni_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut got = init.clone();
                            entry(token, &mut got, row_len, nrows, &matrix);
                            assert_eq!(got, want_into);
                        },
                    );
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_add_matrix_rows_gfni_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut rows_buf: Vec<Vec<u8>> = (0..nrows)
                                .map(|r| init[r * row_len..(r + 1) * row_len].to_vec())
                                .collect();
                            let mut refs: Vec<&mut [u8]> =
                                rows_buf.iter_mut().map(Vec::as_mut_slice).collect();
                            entry(token, &mut refs, &matrix);
                            for r in 0..nrows {
                                assert_eq!(rows_buf[r], want_add[r * row_len..(r + 1) * row_len]);
                            }
                        },
                    );
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_into_matrix_rows_gfni_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut rows_buf: Vec<Vec<u8>> = (0..nrows)
                                .map(|r| init[r * row_len..(r + 1) * row_len].to_vec())
                                .collect();
                            let mut refs: Vec<&mut [u8]> =
                                rows_buf.iter_mut().map(Vec::as_mut_slice).collect();
                            entry(token, &mut refs, &matrix);
                            for r in 0..nrows {
                                assert_eq!(rows_buf[r], want_into[r * row_len..(r + 1) * row_len]);
                            }
                        },
                    );
                }
            }
        }
    }
    #[cfg(feature = "simd512")]
    fan_paar16_avx512_kernels_match_scalar();
}

#[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn fan_paar16_avx512_kernels_match_scalar() {
    use super::*;
    use crate::field::binary::tower::{FanPaar16Field, fanpaar16_mul};
    use crate::kernel::tables::TowerCoeff;
    use crate::kernel::x86;

    const LENS: &[usize] = &[0, 2, 30, 32, 62, 64, 66, 126, 128, 130, 256, 258, 514];
    const COEFFS: &[u16] = &[0, 1, 0x0010, 0x0100, 0x53a7, 0xbeef, 0xffff];

    let fp_mul_add_ref = |dst: &mut [u8], coeff: u16, src: &[u8]| {
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let p = fanpaar16_mul(coeff, u16::from_le_bytes([s[0], s[1]]));
            let out = u16::from_le_bytes([d[0], d[1]]) ^ p;
            d.copy_from_slice(&out.to_le_bytes());
        }
    };

    tier_gate::run_entry(x86::fan_paar::gf16::mul_add_avx512, |token, entry| {
        for &len in LENS {
            let src = noise(len, 0xb10 + len as u64);
            let init = noise(len, 0xb11 + len as u64);
            for &coeff in COEFFS {
                let mut got = init.clone();
                let mut want = init.clone();
                entry(token, &mut got, coeff, &src);
                fp_mul_add_ref(&mut want, coeff, &src);
                assert_eq!(got, want, "fp16 mul_add_avx512 len={len} c={coeff:#x}");
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_assign_avx512, |token, entry| {
        for &len in LENS {
            let init = noise(len, 0xb20 + len as u64);
            for &coeff in COEFFS {
                let mut got = init.clone();
                let mut want = init.clone();
                entry(token, &mut got, coeff);
                scalar::mul_assign::<FanPaar16Field>(
                    &mut want,
                    Elem::<FanPaar16Field>::from_raw(coeff),
                );
                assert_eq!(got, want, "fp16 mul_assign_avx512 len={len} c={coeff:#x}");
            }
        }
    });
    tier_gate::run_entry(x86::fan_paar::gf16::mul_into_avx512, |token, entry| {
        for &len in LENS {
            let src = noise(len, 0xb30 + len as u64);
            for &coeff in COEFFS {
                let mut got = noise(len, 0xb31 + len as u64);
                let mut want = vec![0u8; len];
                entry(token, &mut got, coeff, &src);
                fp_mul_add_ref(&mut want, coeff, &src);
                assert_eq!(got, want, "fp16 mul_into_avx512 len={len} c={coeff:#x}");
            }
        }
    });
    tier_gate::run_entry(
        x86::fan_paar::gf16::mul_add_scatter_avx512,
        |token, entry| {
            for &row_len in &[0usize, 2, 32, 62, 64, 66, 130] {
                for &nrows in &[0usize, 1, 2, 3, 4, 5, 7] {
                    let src = noise(row_len, 0xb40 + row_len as u64);
                    let coeffs: Vec<u16> = (0..nrows).map(|j| COEFFS[j % COEFFS.len()]).collect();
                    let mut got = noise(row_len * nrows + 6, 0xb41);
                    let mut want = got.clone();
                    entry(token, &mut got, row_len, coeffs.as_slice(), &src);
                    if row_len > 0 {
                        for (row, &c) in want.chunks_exact_mut(row_len).zip(&coeffs) {
                            fp_mul_add_ref(row, c, &src);
                        }
                    }
                    assert_eq!(got, want, "fp16 scatter avx512 len={row_len} nrows={nrows}");
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf16::mul_add_gather_avx512,
        |token, entry| {
            for &row_len in &[0usize, 2, 32, 62, 64, 66, 130] {
                for &nsrcs in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 10, 16] {
                    let sources: Vec<Vec<u8>> = (0..nsrcs)
                        .map(|t| noise(row_len, 0xb50 + t as u64))
                        .collect();
                    let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                    let coeffs: Vec<u16> = (0..nsrcs)
                        .map(|t| COEFFS[(t * 3 + 1) % COEFFS.len()])
                        .collect();
                    let mut got = noise(row_len, 0xb51);
                    let mut want = got.clone();
                    entry(token, &mut got, coeffs.as_slice(), &srcs);
                    for (&c, &s) in coeffs.iter().zip(&srcs) {
                        fp_mul_add_ref(&mut want, c, s);
                    }
                    assert_eq!(
                        got, want,
                        "fp16 add_gather avx512 len={row_len} nsrcs={nsrcs}"
                    );
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf16::mul_into_gather_avx512,
        |token, entry| {
            for &row_len in &[0usize, 2, 32, 62, 64, 66, 130] {
                for &nsrcs in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 10, 16] {
                    let sources: Vec<Vec<u8>> = (0..nsrcs)
                        .map(|t| noise(row_len, 0xb60 + t as u64))
                        .collect();
                    let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                    let coeffs: Vec<u16> = (0..nsrcs)
                        .map(|t| COEFFS[(t * 5 + 2) % COEFFS.len()])
                        .collect();
                    let mut got = noise(row_len, 0xb61);
                    let mut want = vec![0u8; row_len];
                    entry(token, &mut got, coeffs.as_slice(), &srcs);
                    for (&c, &s) in coeffs.iter().zip(&srcs) {
                        fp_mul_add_ref(&mut want, c, s);
                    }
                    assert_eq!(
                        got, want,
                        "fp16 into_gather avx512 len={row_len} nsrcs={nsrcs}"
                    );
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf16::mul_elementwise_avx512,
        |token, entry| {
            for &len in LENS {
                let a = noise(len, 0xb70 + len as u64);
                let b = noise(len, 0xb71 + len as u64);
                let mut got = noise(len, 0xb72 + len as u64);
                let mut want = vec![0u8; len];
                entry(token, &mut got, &a, &b);
                scalar::mul_elementwise::<FanPaar16Field>(&mut want, &a, &b);
                assert_eq!(got, want, "fp16 elem_mul avx512 len={len}");
            }
        },
    );
    tier_gate::run_entry(
        x86::fan_paar::gf16::mul_elementwise_assign_avx512,
        |token, entry| {
            for &len in LENS {
                let mut got = noise(len, 0xb80 + len as u64);
                let b = noise(len, 0xb81 + len as u64);
                let mut want = got.clone();
                entry(token, &mut got, &b);
                scalar::mul_elementwise_assign::<FanPaar16Field>(&mut want, &b);
                assert_eq!(got, want, "fp16 elem_assign avx512 len={len}");
            }
        },
    );
    if tier_gate::summon::<X64V4xToken>().is_some() {
        for &row_len in &[0usize, 2, 62, 64, 66, 128, 130, 258] {
            for &nrows in &[0usize, 1, 2, 3, 4, 5, 7] {
                for &nterms in &[0usize, 1, 4, 10, 33] {
                    let sources: Vec<Vec<u8>> = (0..nterms)
                        .map(|t| noise(row_len, 0xb90 + t as u64))
                        .collect();
                    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                    let raw_coeffs: Vec<u16> = (0..nterms * nrows)
                        .map(|i| ((i * 0x1337 + 0x25) & 0xffff) as u16)
                        .collect();
                    let compact: Vec<TowerCoeff> = raw_coeffs
                        .iter()
                        .map(|&c| x86::fan_paar::gf16::fp_tower_coeff(c))
                        .collect();
                    let matrix = crate::kernel::FlatMatrix {
                        coefficients: &compact,
                        nrows,
                        sources: &src_refs,
                    };
                    let init = noise(row_len * nrows + 6, 0xb91);
                    let mut want_add = init.clone();
                    let mut want_into = init.clone();
                    want_into[..row_len * nrows].fill(0);
                    if row_len > 0 {
                        for (t, &src) in src_refs.iter().enumerate() {
                            for r in 0..nrows {
                                let c = raw_coeffs[t * nrows + r];
                                fp_mul_add_ref(
                                    &mut want_add[r * row_len..(r + 1) * row_len],
                                    c,
                                    src,
                                );
                                fp_mul_add_ref(
                                    &mut want_into[r * row_len..(r + 1) * row_len],
                                    c,
                                    src,
                                );
                            }
                        }
                    }
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_add_matrix_avx512_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut got = init.clone();
                            entry(token, &mut got, row_len, nrows, &matrix);
                            assert_eq!(got, want_add);
                        },
                    );
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_into_matrix_avx512_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut got = init.clone();
                            entry(token, &mut got, row_len, nrows, &matrix);
                            assert_eq!(got, want_into);
                        },
                    );
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_add_matrix_rows_avx512_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut rows_buf: Vec<Vec<u8>> = (0..nrows)
                                .map(|r| init[r * row_len..(r + 1) * row_len].to_vec())
                                .collect();
                            let mut refs: Vec<&mut [u8]> =
                                rows_buf.iter_mut().map(Vec::as_mut_slice).collect();
                            entry(token, &mut refs, &matrix);
                            for r in 0..nrows {
                                assert_eq!(rows_buf[r], want_add[r * row_len..(r + 1) * row_len]);
                            }
                        },
                    );
                    tier_gate::run_entry(
                        x86::fan_paar::gf16::mul_into_matrix_rows_avx512_with::<
                            crate::kernel::FlatMatrix<'_, TowerCoeff>,
                        >,
                        |token, entry| {
                            let mut rows_buf: Vec<Vec<u8>> = (0..nrows)
                                .map(|r| init[r * row_len..(r + 1) * row_len].to_vec())
                                .collect();
                            let mut refs: Vec<&mut [u8]> =
                                rows_buf.iter_mut().map(Vec::as_mut_slice).collect();
                            entry(token, &mut refs, &matrix);
                            for r in 0..nrows {
                                assert_eq!(rows_buf[r], want_into[r * row_len..(r + 1) * row_len]);
                            }
                        },
                    );
                }
            }
        }
    }
}

/// Dispatched `ops::*` end-to-end differential for `FanPaar16` across every
/// runtime backend tier (AVX-512, GFNI, AVX2, SSSE3, scalar).
#[cfg(feature = "alloc")]
#[test]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn fan_paar16_dispatched_ops_match_scalar() {
    use crate::field::binary::tower::fanpaar16_mul;
    use crate::ops;

    let fp_mul_add_ref = |dst: &mut [u8], coeff: u16, src: &[u8]| {
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let p = fanpaar16_mul(coeff, u16::from_le_bytes([s[0], s[1]]));
            let out = u16::from_le_bytes([d[0], d[1]]) ^ p;
            d.copy_from_slice(&out.to_le_bytes());
        }
    };

    for &len in &[0usize, 2, 16, 30, 32, 34, 62, 64, 66, 128, 130, 258] {
        let src = noise(len, 0xc10 + len as u64);
        let init = noise(len, 0xc11 + len as u64);
        for &raw in &[0u16, 1, 0x0010, 0x53a7, 0xffff] {
            let c = Elem::<FanPaar16Field>::from_raw(raw);
            let prepared = ops::Coeff::new(c);
            let mut got = init.clone();
            let mut want = init.clone();
            ops::mul_add(&mut got, c, &src);
            fp_mul_add_ref(&mut want, raw, &src);
            assert_eq!(got, want);

            let mut got_w = init.clone();
            ops::mul_add_with(&mut got_w, &prepared, &src);
            assert_eq!(got_w, want);

            let mut got_a = init.clone();
            let mut want_a = init.clone();
            ops::mul_assign(&mut got_a, c);
            scalar::mul_assign::<FanPaar16Field>(&mut want_a, c);
            assert_eq!(got_a, want_a);

            let mut got_i = init.clone();
            let mut want_i = vec![0u8; len];
            ops::mul_into(&mut got_i, c, &src);
            fp_mul_add_ref(&mut want_i, raw, &src);
            assert_eq!(got_i, want_i);
        }

        let b = noise(len, 0xc12 + len as u64);
        let mut got_e = noise(len, 0xc13);
        let mut want_e = vec![0u8; len];
        ops::mul_elementwise_into::<FanPaar16Field>(&mut got_e, &src, &b);
        scalar::mul_elementwise::<FanPaar16Field>(&mut want_e, &src, &b);
        assert_eq!(got_e, want_e);

        let mut got_ea = src.clone();
        ops::mul_elementwise_assign::<FanPaar16Field>(&mut got_ea, &b);
        assert_eq!(got_ea, want_e);

        let nrows = 4usize;
        let nsrcs = 10usize;
        let sources: Vec<Vec<u8>> = (0..nsrcs).map(|t| noise(len, 0xc20 + t as u64)).collect();
        let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let row_coeffs: Vec<Elem<FanPaar16Field>> = (0..nrows)
            .map(|r| Elem::<FanPaar16Field>::from_raw((r * 0x1235 + 1) as u16))
            .collect();
        let gather_coeffs: Vec<Elem<FanPaar16Field>> = (0..nsrcs)
            .map(|t| Elem::<FanPaar16Field>::from_raw((t * 0x2347 + 3) as u16))
            .collect();
        let flat_coeffs: Vec<Elem<FanPaar16Field>> = (0..nsrcs * nrows)
            .map(|i| Elem::<FanPaar16Field>::from_raw((i * 0x3459 + 5) as u16))
            .collect();

        // Scatter
        let mut got_scatter = noise(len * nrows, 0xc30);
        let mut want_scatter = got_scatter.clone();
        ops::mul_add_scatter(&mut got_scatter, len, &row_coeffs, &src);
        if len > 0 {
            for (r, &c) in row_coeffs.iter().enumerate() {
                fp_mul_add_ref(&mut want_scatter[r * len..(r + 1) * len], c.to_raw(), &src);
            }
        }
        assert_eq!(got_scatter, want_scatter);
        let mut got_scatter_plan = noise(len * nrows, 0xc30);
        let splan = ops::CoeffVec::new(&row_coeffs);
        ops::mul_add_scatter_with(&mut got_scatter_plan, len, splan.as_ref(), &src);
        assert_eq!(got_scatter_plan, want_scatter);

        // Gather (add and into, raw and prepared)
        let mut got_gadd = init.clone();
        let mut want_gadd = init.clone();
        ops::mul_add_gather(&mut got_gadd, &gather_coeffs, &src_refs);
        for (&c, &s) in gather_coeffs.iter().zip(&src_refs) {
            fp_mul_add_ref(&mut want_gadd, c.to_raw(), s);
        }
        assert_eq!(got_gadd, want_gadd);
        let gplan = ops::CoeffVec::new(&gather_coeffs);
        let mut got_gadd_plan = init.clone();
        ops::mul_add_gather_with(&mut got_gadd_plan, gplan.as_ref(), &src_refs);
        assert_eq!(got_gadd_plan, want_gadd);

        let mut got_ginto = init.clone();
        let mut want_ginto = vec![0u8; len];
        ops::mul_into_gather(&mut got_ginto, &gather_coeffs, &src_refs);
        for (&c, &s) in gather_coeffs.iter().zip(&src_refs) {
            fp_mul_add_ref(&mut want_ginto, c.to_raw(), s);
        }
        assert_eq!(got_ginto, want_ginto);
        let mut got_ginto_plan = init.clone();
        ops::mul_into_gather_with(&mut got_ginto_plan, gplan.as_ref(), &src_refs);
        assert_eq!(got_ginto_plan, want_ginto);

        // Matrix (add/into contiguous and row-slice plans)
        let mplan = ops::CoeffMatrix::from_source_major(nsrcs, nrows, &flat_coeffs);
        let terms: Vec<(&[Elem<FanPaar16Field>], &[u8])> = (0..nsrcs)
            .map(|t| (&flat_coeffs[t * nrows..(t + 1) * nrows], src_refs[t]))
            .collect();
        let mut expected_mat_add = noise(len * nrows, 0xc40);
        let mut expected_mat_into = vec![0u8; len * nrows];
        if len > 0 {
            for (t, &s) in src_refs.iter().enumerate() {
                for r in 0..nrows {
                    let c = flat_coeffs[t * nrows + r].to_raw();
                    fp_mul_add_ref(&mut expected_mat_add[r * len..(r + 1) * len], c, s);
                    fp_mul_add_ref(&mut expected_mat_into[r * len..(r + 1) * len], c, s);
                }
            }
        }
        let mut actual_mat_add = noise(len * nrows, 0xc40);
        ops::mul_add_matrix(&mut actual_mat_add, len, nrows, &terms);
        assert_eq!(actual_mat_add, expected_mat_add);
        let mut actual_mat_add_plan = noise(len * nrows, 0xc40);
        ops::mul_add_matrix_with(&mut actual_mat_add_plan, len, &mplan, &src_refs);
        assert_eq!(actual_mat_add_plan, expected_mat_add);
        let mut actual_mat_into_plan = noise(len * nrows, 0xc40);
        ops::mul_into_matrix_with(&mut actual_mat_into_plan, len, &mplan, &src_refs);
        assert_eq!(actual_mat_into_plan, expected_mat_into);

        let mut rows_add: Vec<Vec<u8>> = (0..nrows)
            .map(|r| noise(len * nrows, 0xc40)[r * len..(r + 1) * len].to_vec())
            .collect();
        let mut refs_add: Vec<&mut [u8]> = rows_add.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_add_matrix_rows_with(&mut refs_add, &mplan, &src_refs);
        for r in 0..nrows {
            assert_eq!(rows_add[r], expected_mat_add[r * len..(r + 1) * len]);
        }
        let mut rows_into: Vec<Vec<u8>> = (0..nrows).map(|_| vec![0xA5u8; len]).collect();
        let mut refs_into: Vec<&mut [u8]> = rows_into.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_into_matrix_rows_with(&mut refs_into, &mplan, &src_refs);
        for r in 0..nrows {
            assert_eq!(rows_into[r], expected_mat_into[r * len..(r + 1) * len]);
        }
    }
}
