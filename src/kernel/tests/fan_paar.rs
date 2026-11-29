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
