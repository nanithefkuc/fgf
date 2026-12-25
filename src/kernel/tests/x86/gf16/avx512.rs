//! AVX-512 GF(2^16) differentials: the token-proven wide lanes, the
//! misalignment peels on both sides of the floor, and the wide matrices.

use super::*;
use crate::kernel::tests::tier_gate;

/// Checks the token-proven tower lanes directly against scalar arithmetic.
#[test]
fn kernels_avx512_match_reference() {
    tier_gate::run_entry(x86::gf16::mul_add_avx512, |token, entry| {
        check_gf16_mul_add_tables("gf16 wide", |dst, tables, src| {
            entry(token, dst, tables.compact(), src);
        });
    });
    tier_gate::run_entry(x86::gf16::mul_assign_avx512, |token, entry| {
        check_gf16_mul_assign_tables("gf16 wide", |dst, tables| {
            entry(token, dst, tables.compact());
        });
    });
    tier_gate::run_entry(x86::gf16::mul_into_avx512, |token, entry| {
        for &len in LENGTHS {
            let src = noise(len, 0xb51);
            for coeff in gf16_coeffs() {
                let mut expected = vec![0u8; len];
                scalar::mul_add::<Rijndael16Field>(&mut expected, coeff, &src);
                let mut got = noise(len, 0xb52);
                entry(token, &mut got, TowerCoeff::new(coeff), &src);
                assert_eq!(
                    got, expected,
                    "gf16 wide mul_into len {len} coeff {coeff:?}"
                );
            }
        }
    });
    tier_gate::run_entry(x86::gf16::mul_elementwise_avx512, |token, entry| {
        check_gf16_elementwise("gf16 wide elementwise", |dst, a, b| {
            entry(token, dst, a, b, DELTA_BYTE, AES_REDUCTION);
        });
    });
    tier_gate::run_entry(x86::gf16::mul_elementwise_assign_avx512, |token, entry| {
        check_elementwise_assign::<Rijndael16Field>("gf16 wide elementwise assign", |dst, src| {
            entry(token, dst, src, DELTA_BYTE, AES_REDUCTION);
        });
    });
    tier_gate::run_entry(x86::gf16::dot_product_avx512, |token, entry| {
        check_gf16_dot_product("gf16 wide dot_product", |a, b| {
            entry(token, a, b, DELTA_BYTE, AES_REDUCTION)
        });
    });
}

/// Misaligned destinations on both sides of the `mul_add` peel floor,
/// with even (peelable) and odd (unpeelable) heads.
#[test]
fn mul_add_avx512_peels_misaligned_rows() {
    let floor = crate::kernel::routing::MUL_ADD_PEEL_MIN;
    tier_gate::run_entry(x86::gf16::mul_add_avx512, |token, entry| {
        for len in [floor - 2, floor, floor + 2, floor + 130, 4096 + 66] {
            for offset in [0usize, 1, 2, 16, 34, 62] {
                let src_storage = noise(len + 64, 0xb61);
                let mut dst_storage = noise(len + 128, 0xb62);
                let base = dst_storage.as_ptr().align_offset(64);
                let dst = &mut dst_storage[base + offset..base + offset + len];
                let src = &src_storage[offset..offset + len];
                for coeff in gf16_coeffs() {
                    let mut want = dst.to_vec();
                    scalar::mul_add::<Rijndael16Field>(&mut want, coeff, src);
                    entry(token, dst, TowerCoeff::new(coeff), src);
                    assert_eq!(
                        &*dst, want,
                        "gf16 mul_add_avx512: len {len}, offset {offset}"
                    );
                }
            }
        }
    });
}

/// Misaligned destinations across the shared 64-byte peel floor for the
/// wide overwrite body, beside the `mul_add` coverage above.
#[test]
fn mul_into_avx512_peels_misaligned_rows() {
    let floor = crate::kernel::routing::MUL_ADD_PEEL_MIN;
    tier_gate::run_entry(x86::gf16::mul_into_avx512, |token, entry| {
        for len in [floor - 2, floor, floor + 2, floor + 130, 4096 + 66] {
            for offset in [0usize, 1, 2, 16, 34, 62] {
                let src_storage = noise(len + 64, 0xb65);
                let mut dst_storage = noise(len + 128, 0xb66);
                let base = dst_storage.as_ptr().align_offset(64);
                let dst = &mut dst_storage[base + offset..base + offset + len];
                let src = &src_storage[offset..offset + len];
                for coeff in gf16_coeffs() {
                    let mut want = src.to_vec();
                    scalar::mul_assign::<Rijndael16Field>(&mut want, coeff);
                    entry(token, dst, TowerCoeff::new(coeff), src);
                    assert_eq!(
                        &*dst, want,
                        "gf16 mul_into_avx512: len {len}, offset {offset}"
                    );
                }
            }
        }
    });
}

/// Compares wide matrix tiles and their remainders with independent row sums.
#[test]
fn mul_add_matrix_avx512_with_matches_reference() {
    if tier_gate::summon::<X64V4xToken>().is_none() {
        return;
    }
    tier_gate::run_entry(x86::gf16::mul_add_matrix_avx512, |token, entry| {
        check_matrix(
            "gf16 wide matrix",
            gf16_coeff_at2,
            gf16_reference,
            |rows, len, nrows, terms, _want| {
                entry(token, rows, len, nrows, terms);
            },
        );
    });
    check_matrix(
        "gf16 wide matrix provider",
        gf16_coeff_at2,
        gf16_reference,
        |rows, row_len, nrows, terms, want| {
            let flat: Vec<TowerCoeff> = terms
                .iter()
                .flat_map(|(coeffs, _)| coeffs.iter().copied().map(TowerCoeff::new))
                .collect();
            let flat_srcs: Vec<&[u8]> = terms.iter().map(|(_, src)| *src).collect();
            let matrix = crate::kernel::FlatMatrix {
                coefficients: &flat,
                nrows,
                sources: &flat_srcs,
            };
            tier_gate::run_entry(x86::gf16::mul_add_matrix_avx512_with, |token, entry| {
                entry(token, rows, row_len, nrows, &matrix);
                assert_eq!(rows, want, "gf16 wide matrix provider");
            });
        },
    );
}

#[test]
#[allow(clippy::cast_possible_truncation)]
fn gf16_avx512_matrix_into_and_rows_match_reference() {
    let row_len = 158usize;
    let nrows = 3usize;
    let nsrcs = 4usize;
    let srcs: Vec<Vec<u8>> = (0..nsrcs)
        .map(|s| noise(row_len, 0x9e0 + s as u64))
        .collect();
    let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
    let coeffs_elem: Vec<Elem<Rijndael16Field>> = (0..nsrcs * nrows)
        .map(|i| Elem::<Rijndael16Field>::from_raw(((i * 0x2469 + 0x11) & 0xffff) as u16))
        .collect();
    let coeffs_tower: Vec<TowerCoeff> = coeffs_elem.iter().copied().map(TowerCoeff::new).collect();
    let matrix = crate::kernel::FlatMatrix {
        coefficients: &coeffs_tower,
        nrows,
        sources: &src_refs,
    };

    let init: Vec<Vec<u8>> = (0..nrows)
        .map(|r| noise(row_len, 0x9f0 + r as u64))
        .collect();
    let mut want_add = init.clone();
    let mut want_into = vec![vec![0u8; row_len]; nrows];
    for (t, src) in srcs.iter().enumerate() {
        for r in 0..nrows {
            let c = coeffs_elem[t * nrows + r];
            gf16_reference(&mut want_add[r], c, src);
            gf16_reference(&mut want_into[r], c, src);
        }
    }
    let want_into_flat: Vec<u8> = want_into.iter().flatten().copied().collect();

    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_avx512_with::<crate::kernel::FlatMatrix<'_, TowerCoeff>>,
        |token, entry| {
            let mut got = noise(row_len * nrows, 0x9f8);
            entry(token, &mut got, row_len, nrows, &matrix);
            assert_eq!(got, want_into_flat);
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_add_matrix_rows_avx512_with::<crate::kernel::FlatMatrix<'_, TowerCoeff>>,
        |token, entry| {
            let mut got = init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &matrix);
            assert_eq!(got, want_add);
        },
    );
    tier_gate::run_entry(
        x86::gf16::mul_into_matrix_rows_avx512_with::<crate::kernel::FlatMatrix<'_, TowerCoeff>>,
        |token, entry| {
            let mut got = init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &matrix);
            assert_eq!(got, want_into);
        },
    );
}

#[test]
fn gf16_avx512_horner_lanes_matches_reference() {
    tier_gate::run_entry(x86::gf16::horner_lanes_avx512, |token, entry| {
        for &len in &[
            0usize, 2, 30, 32, 34, 62, 64, 66, 126, 128, 130, 190, 254, 256, 258, 384, 448, 2046,
            2050,
        ] {
            for &deg_coeffs in &[0usize, 1, 2, 3, 4, 5, 61] {
                let points = noise(len, 0x9e8 ^ len as u64);
                let coeffs = noise(deg_coeffs * 2, 0x9e9 ^ deg_coeffs as u64);
                let mut want = vec![0u8; len];
                for (dst, pt) in want.chunks_exact_mut(2).zip(points.chunks_exact(2)) {
                    let x = Elem::<Rijndael16Field>::from_raw(u16::from_le_bytes([pt[0], pt[1]]));
                    let mut acc = Elem::<Rijndael16Field>::ZERO;
                    for c_bytes in coeffs.chunks_exact(2).rev() {
                        let c = Elem::<Rijndael16Field>::from_raw(u16::from_le_bytes([
                            c_bytes[0], c_bytes[1],
                        ]));
                        acc = acc * x + c;
                    }
                    dst.copy_from_slice(&acc.to_raw().to_le_bytes());
                }
                let mut got = noise(len, 0x9ea ^ len as u64);
                entry(token, &mut got, &points, &coeffs, DELTA_BYTE);
                assert_eq!(
                    got, want,
                    "gf16 horner_lanes_avx512 len={len} ncoeffs={deg_coeffs}"
                );
                if len == 2046 && deg_coeffs == 61 {
                    let mut p_unaligned = vec![0u8; len + 5];
                    p_unaligned[5..].copy_from_slice(&points);
                    let mut g_unaligned = vec![0x5Au8; len + 3];
                    entry(
                        token,
                        &mut g_unaligned[3..],
                        &p_unaligned[5..],
                        &coeffs,
                        DELTA_BYTE,
                    );
                    assert_eq!(
                        &g_unaligned[3..],
                        want.as_slice(),
                        "gf16 horner_lanes_avx512 unaligned"
                    );
                }
            }
        }
    });
}
