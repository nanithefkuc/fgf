//! Exhaustive differential tests for `x86::small_binary` (`GF(4)`, `GF(8)`,
//! `GF(16)`) across SSSE3, AVX2, and AVX-512.
//!
//! Every kernel is checked against the descriptor oracle with ALL 256 dirty
//! byte values `0x00..=0xFF`, lengths straddling every lane boundary
//! (`0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128`), and every
//! `(a, b)` operand pair across `Polynomial`, `Normal`, and `Cantor` bases.
//! Scatter, gather, and matrix checks mix `0`, `one`, and nontrivial
//! coefficients with dirty padding on both destinations and sources.

use super::*;
use crate::field::binary::small::{SmallBinaryTables, SmallTables2, SmallTables3, SmallTables4};
use crate::field::binary::{Cantor, Normal, Polynomial};
use crate::kernel::x86;

const SMALL_LENGTHS: &[usize] = &[0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128];

fn dirty_bytes(len: usize, seed: u64) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let mut out = noise(len, seed);
    if len == 128 {
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::try_from(i).unwrap();
        }
    }
    out
}

fn all_bytes_rotated(shift: u8) -> Vec<u8> {
    (0..=u8::MAX).map(|b| b.wrapping_add(shift)).collect()
}

fn ref_mul_add<const ORDER: usize>(
    dst: &mut [u8],
    coeff: u8,
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    let mask = tables.mask;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (*d & mask) ^ tables.mul[usize::from(coeff)][usize::from(s & mask)];
    }
}

fn ref_mul_assign<const ORDER: usize>(
    dst: &mut [u8],
    coeff: u8,
    tables: &SmallBinaryTables<ORDER>,
) {
    let mask = tables.mask;
    for d in dst.iter_mut() {
        *d = tables.mul[usize::from(coeff)][usize::from(*d & mask)];
    }
}

fn ref_mul_into<const ORDER: usize>(
    dst: &mut [u8],
    coeff: u8,
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    let mask = tables.mask;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = tables.mul[usize::from(coeff)][usize::from(s & mask)];
    }
}

fn ref_scatter<const ORDER: usize>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
    overwrite: bool,
) {
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
        if coeff == 0 {
            if overwrite {
                row.fill(0);
            }
            continue;
        }
        if coeff == tables.one {
            if overwrite {
                row.copy_from_slice(src);
            } else {
                for (d, &s) in row.iter_mut().zip(src) {
                    *d ^= s;
                }
            }
            continue;
        }
        if overwrite {
            ref_mul_into(row, coeff, src, tables);
        } else {
            ref_mul_add(row, coeff, src, tables);
        }
    }
}

fn ref_gather<const ORDER: usize>(
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    tables: &SmallBinaryTables<ORDER>,
    overwrite: bool,
) {
    if overwrite {
        dst.fill(0);
    }
    for (&coeff, &src) in coeffs.iter().zip(srcs) {
        if coeff == 0 {
            continue;
        }
        if coeff == tables.one {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d ^= s;
            }
        } else {
            ref_mul_add(dst, coeff, src, tables);
        }
    }
}

fn ref_matrix<const ORDER: usize>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    tables: &SmallBinaryTables<ORDER>,
    overwrite: bool,
) {
    if nrows == 0 || row_len == 0 {
        return;
    }
    if overwrite {
        rows[..nrows * row_len].fill(0);
    }
    for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
        ref_scatter(rows, row_len, coeffs, src, tables, false);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_single_and_elem<const ORDER: usize>(
    label: &str,
    tables: &SmallBinaryTables<ORDER>,
    mul_add: impl Fn(&mut [u8], &[u8; 16], u8, &[u8]),
    mul_assign: impl Fn(&mut [u8], &[u8; 16], u8),
    mul_into: impl Fn(&mut [u8], &[u8; 16], u8, &[u8]),
    mul_elem: impl Fn(&mut [u8], &[u8], &[u8], &SmallBinaryTables<ORDER>),
    mul_elem_assign: impl Fn(&mut [u8], &[u8], &SmallBinaryTables<ORDER>),
    dot: impl Fn(&[u8], &[u8], &SmallBinaryTables<ORDER>) -> u8,
) {
    let all0 = all_bytes_rotated(0);
    for coeff in 0..ORDER {
        let tbl = &tables.mul_16[coeff];
        let coeff_u8 = u8::try_from(coeff).unwrap();
        // All 256 dirty-byte inputs for single-row kernels.
        let mut got_add = all_bytes_rotated(0x5A);
        let mut want_add = got_add.clone();
        mul_add(&mut got_add, tbl, tables.mask, &all0);
        ref_mul_add(&mut want_add, coeff_u8, &all0, tables);
        assert_eq!(got_add, want_add, "{label} mul_add 256B c={coeff}");

        let mut got_assign = all_bytes_rotated(0);
        let mut want_assign = got_assign.clone();
        mul_assign(&mut got_assign, tbl, tables.mask);
        ref_mul_assign(&mut want_assign, coeff_u8, tables);
        assert_eq!(got_assign, want_assign, "{label} mul_assign 256B c={coeff}");

        let mut got_into = vec![0xFFu8; 256];
        let mut want_into = vec![0xFFu8; 256];
        mul_into(&mut got_into, tbl, tables.mask, &all0);
        ref_mul_into(&mut want_into, coeff_u8, &all0, tables);
        assert_eq!(got_into, want_into, "{label} mul_into 256B c={coeff}");

        for &len in SMALL_LENGTHS {
            let src = dirty_bytes(len, 0x100 + len as u64);
            let mut got = dirty_bytes(len, 0x200 + len as u64);
            let mut want = got.clone();
            mul_add(&mut got, tbl, tables.mask, &src);
            ref_mul_add(&mut want, coeff_u8, &src, tables);
            assert_eq!(got, want, "{label} mul_add len={len} c={coeff}");

            let mut got = dirty_bytes(len, 0x300 + len as u64);
            let mut want = got.clone();
            mul_assign(&mut got, tbl, tables.mask);
            ref_mul_assign(&mut want, coeff_u8, tables);
            assert_eq!(got, want, "{label} mul_assign len={len} c={coeff}");

            let mut got = vec![0xA5u8; len];
            let mut want = vec![0xA5u8; len];
            mul_into(&mut got, tbl, tables.mask, &src);
            ref_mul_into(&mut want, coeff_u8, &src, tables);
            assert_eq!(got, want, "{label} mul_into len={len} c={coeff}");
        }
    }

    // Exhaustive all (a, b) operand pairs with dirty padding in high bits.
    let mut pairs_a = Vec::with_capacity(ORDER * ORDER);
    let mut pairs_b = Vec::with_capacity(ORDER * ORDER);
    for a in 0..ORDER {
        for b in 0..ORDER {
            let pad_a = (u8::try_from((a * 37 + b * 13) & 0xFF).unwrap()) & !tables.mask;
            let pad_b = (u8::try_from((a * 17 + b * 53) & 0xFF).unwrap()) & !tables.mask;
            pairs_a.push(u8::try_from(a).unwrap() | pad_a);
            pairs_b.push(u8::try_from(b).unwrap() | pad_b);
        }
    }
    let mut got_e = vec![0xFFu8; pairs_a.len()];
    mul_elem(&mut got_e, &pairs_a, &pairs_b, tables);
    let mut got_ea = pairs_a.clone();
    mul_elem_assign(&mut got_ea, &pairs_b, tables);
    for (i, (&x, &y)) in pairs_a.iter().zip(&pairs_b).enumerate() {
        let want = tables.mul[usize::from(x & tables.mask)][usize::from(y & tables.mask)];
        assert_eq!(got_e[i], want, "{label} elem pair {i}");
        assert_eq!(got_ea[i], want, "{label} elem_assign pair {i}");
    }

    for &len in SMALL_LENGTHS {
        let a = dirty_bytes(len, 0x400 + len as u64);
        let b = dirty_bytes(len, 0x500 + len as u64);
        let mut got_e = vec![0xFFu8; len];
        mul_elem(&mut got_e, &a, &b, tables);
        let mut got_ea = a.clone();
        mul_elem_assign(&mut got_ea, &b, tables);
        let mut want_dot = 0u8;
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            let want = tables.mul[usize::from(x & tables.mask)][usize::from(y & tables.mask)];
            assert_eq!(got_e[i], want, "{label} elem len={len} i={i}");
            assert_eq!(got_ea[i], want, "{label} elem_assign len={len} i={i}");
            want_dot ^= want;
        }
        assert_eq!(dot(&a, &b, tables), want_dot, "{label} dot len={len}");
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_multi<const ORDER: usize>(
    label: &str,
    tables: &SmallBinaryTables<ORDER>,
    add_scatter: impl Fn(&mut [u8], usize, &[u8], &[[u8; 16]], u8, u8, &[u8]),
    into_scatter: impl Fn(&mut [u8], usize, &[u8], &[[u8; 16]], u8, u8, &[u8]),
    add_gather: impl Fn(&mut [u8], &[u8], &[&[u8]], &[[u8; 16]], u8, u8),
    into_gather: impl Fn(&mut [u8], &[u8], &[&[u8]], &[[u8; 16]], u8, u8),
    add_matrix: impl Fn(&mut [u8], usize, usize, &[&[u8]], &[&[u8]], &[[u8; 16]], u8, u8),
    into_matrix: impl Fn(&mut [u8], usize, usize, &[&[u8]], &[&[u8]], &[[u8; 16]], u8, u8),
) {
    let one = tables.one;
    let nontrivial = (1u8..u8::try_from(ORDER).unwrap())
        .find(|&c| c != one)
        .unwrap();
    let other = (1u8..u8::try_from(ORDER).unwrap())
        .find(|&c| c != one && c != nontrivial)
        .unwrap_or(nontrivial);
    let coeff_sets: &[&[u8]] = &[
        &[],
        &[0],
        &[one],
        &[nontrivial],
        &[one, 0],
        &[0, one],
        &[one, nontrivial],
        &[nontrivial, one],
        &[nontrivial, other, nontrivial, other],
        &[0, one, nontrivial, other, one, 0, nontrivial],
    ];

    for &len in SMALL_LENGTHS {
        let src = dirty_bytes(len, 0x600 + len as u64);
        for &coeffs in coeff_sets {
            let nrows = coeffs.len();
            let mut got = dirty_bytes(nrows * len, 0x700 + len as u64);
            let mut want = got.clone();
            add_scatter(
                &mut got,
                len,
                coeffs,
                &tables.mul_16,
                tables.mask,
                one,
                &src,
            );
            ref_scatter(&mut want, len, coeffs, &src, tables, false);
            assert_eq!(got, want, "{label} add_scatter len={len} c={coeffs:?}");

            let mut got = dirty_bytes(nrows * len, 0x800 + len as u64);
            let mut want = got.clone();
            into_scatter(
                &mut got,
                len,
                coeffs,
                &tables.mul_16,
                tables.mask,
                one,
                &src,
            );
            ref_scatter(&mut want, len, coeffs, &src, tables, true);
            assert_eq!(got, want, "{label} into_scatter len={len} c={coeffs:?}");

            let sources: Vec<Vec<u8>> = (0..nrows)
                .map(|i| dirty_bytes(len, 0x900 + i as u64 + len as u64))
                .collect();
            let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
            let mut got = dirty_bytes(len, 0xA00 + len as u64);
            let mut want = got.clone();
            add_gather(
                &mut got,
                coeffs,
                &src_refs,
                &tables.mul_16,
                tables.mask,
                one,
            );
            ref_gather(&mut want, coeffs, &src_refs, tables, false);
            assert_eq!(got, want, "{label} add_gather len={len} c={coeffs:?}");

            let mut got = dirty_bytes(len, 0xB00 + len as u64);
            let mut want = got.clone();
            into_gather(
                &mut got,
                coeffs,
                &src_refs,
                &tables.mul_16,
                tables.mask,
                one,
            );
            ref_gather(&mut want, coeffs, &src_refs, tables, true);
            assert_eq!(got, want, "{label} into_gather len={len} c={coeffs:?}");
        }

        // Matrix checks across row counts straddling 4-row groups and mixed/nontrivial coeffs.
        for nrows in [0usize, 1, 3, 4, 5, 7] {
            for nterms in [0usize, 1, 3, 5] {
                let mut coeff_vecs = Vec::new();
                for t in 0..nterms {
                    let v: Vec<u8> = (0..nrows)
                        .map(|j| {
                            if t == 1 && j == 0 {
                                one
                            } else if t == 2 && j == 1 {
                                0
                            } else if (t + j) % 2 == 0 {
                                nontrivial
                            } else {
                                other
                            }
                        })
                        .collect();
                    coeff_vecs.push(v);
                }
                let coeff_rows: Vec<&[u8]> = coeff_vecs.iter().map(Vec::as_slice).collect();
                let sources: Vec<Vec<u8>> = (0..nterms)
                    .map(|t| dirty_bytes(len, 0xC00 + t as u64 + len as u64))
                    .collect();
                let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

                let mut got = dirty_bytes(nrows * len, 0xD00 + len as u64);
                let mut want = got.clone();
                add_matrix(
                    &mut got,
                    len,
                    nrows,
                    &coeff_rows,
                    &src_refs,
                    &tables.mul_16,
                    tables.mask,
                    one,
                );
                ref_matrix(&mut want, len, nrows, &coeff_rows, &src_refs, tables, false);
                assert_eq!(
                    got, want,
                    "{label} add_matrix len={len} rows={nrows} terms={nterms}"
                );

                let mut got = dirty_bytes(nrows * len, 0xE00 + len as u64);
                let mut want = got.clone();
                into_matrix(
                    &mut got,
                    len,
                    nrows,
                    &coeff_rows,
                    &src_refs,
                    &tables.mul_16,
                    tables.mask,
                    one,
                );
                ref_matrix(&mut want, len, nrows, &coeff_rows, &src_refs, tables, true);
                assert_eq!(
                    got, want,
                    "{label} into_matrix len={len} rows={nrows} terms={nterms}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_recip_and_div<const ORDER: usize>(
    label: &str,
    tables: &SmallBinaryTables<ORDER>,
    inv_into: impl Fn(&mut [u8], &[u8], &[u8; 16], u8),
    inv_assign: impl Fn(&mut [u8], &[u8; 16], u8),
    div_into: impl Fn(&mut [u8], &[u8], &[u8], &SmallBinaryTables<ORDER>),
    div_assign: impl Fn(&mut [u8], &[u8], &SmallBinaryTables<ORDER>),
) {
    let all0 = all_bytes_rotated(0);
    let mut got_inv = vec![0xFFu8; 256];
    inv_into(&mut got_inv, &all0, &tables.inv_16, tables.mask);
    let mut got_inva = all0.clone();
    inv_assign(&mut got_inva, &tables.inv_16, tables.mask);
    for (i, &x) in all0.iter().enumerate() {
        let want = tables.inv[usize::from(x & tables.mask)];
        assert_eq!(got_inv[i], want, "{label} inv_into 256B i={i}");
        assert_eq!(got_inva[i], want, "{label} inv_assign 256B i={i}");
    }

    // Exhaustive all (a, b) operand pairs with dirty padding in high bits,
    // including zero numerator and zero denominator.
    let mut pairs_a = Vec::with_capacity(ORDER * ORDER);
    let mut pairs_b = Vec::with_capacity(ORDER * ORDER);
    for a in 0..ORDER {
        for b in 0..ORDER {
            let pad_a = (u8::try_from((a * 41 + b * 19) & 0xFF).unwrap()) & !tables.mask;
            let pad_b = (u8::try_from((a * 23 + b * 59) & 0xFF).unwrap()) & !tables.mask;
            pairs_a.push(u8::try_from(a).unwrap() | pad_a);
            pairs_b.push(u8::try_from(b).unwrap() | pad_b);
        }
    }
    let mut got_d = vec![0xFFu8; pairs_a.len()];
    div_into(&mut got_d, &pairs_a, &pairs_b, tables);
    let mut got_da = pairs_a.clone();
    div_assign(&mut got_da, &pairs_b, tables);
    for (i, (&x, &y)) in pairs_a.iter().zip(&pairs_b).enumerate() {
        let inv_y = tables.inv[usize::from(y & tables.mask)];
        let want = tables.mul[usize::from(x & tables.mask)][usize::from(inv_y)];
        assert_eq!(got_d[i], want, "{label} div_into pair {i}");
        assert_eq!(got_da[i], want, "{label} div_assign pair {i}");
    }

    for &len in SMALL_LENGTHS {
        let a = dirty_bytes(len, 0xF100 + len as u64);
        let b = dirty_bytes(len, 0xF200 + len as u64);
        let mut got_inv = vec![0xA5u8; len];
        inv_into(&mut got_inv, &a, &tables.inv_16, tables.mask);
        let mut got_inva = a.clone();
        inv_assign(&mut got_inva, &tables.inv_16, tables.mask);
        let mut got_d = vec![0x5Au8; len];
        div_into(&mut got_d, &a, &b, tables);
        let mut got_da = a.clone();
        div_assign(&mut got_da, &b, tables);
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            let want_inv = tables.inv[usize::from(x & tables.mask)];
            assert_eq!(got_inv[i], want_inv, "{label} inv_into len={len} i={i}");
            assert_eq!(got_inva[i], want_inv, "{label} inv_assign len={len} i={i}");
            let inv_y = tables.inv[usize::from(y & tables.mask)];
            let want_div = tables.mul[usize::from(x & tables.mask)][usize::from(inv_y)];
            assert_eq!(got_d[i], want_div, "{label} div_into len={len} i={i}");
            assert_eq!(got_da[i], want_div, "{label} div_assign len={len} i={i}");
        }
    }
}

macro_rules! suite_fns {
    (
        $tier:ty, $label:expr, $tables:expr,
        $mul_add:path, $mul_assign:path, $mul_into:path,
        $mul_elem:path, $mul_elem_assign:path, $dot:path,
        $inv_into:path, $inv_assign:path,
        $div_into:path, $div_assign:path,
        $add_scatter:path, $into_scatter:path,
        $add_gather:path, $into_gather:path,
        $add_matrix:path, $into_matrix:path
    ) => {{
        if tier_gate::summon::<$tier>().is_some() {
            tier_gate::run_entry($mul_add, |t: $tier, e_add| {
                tier_gate::run_entry($mul_assign, |t2: $tier, e_assign| {
                    tier_gate::run_entry($mul_into, |t3: $tier, e_into| {
                        tier_gate::run_entry($mul_elem, |t4: $tier, e_elem| {
                            tier_gate::run_entry($mul_elem_assign, |t5: $tier, e_elem_a| {
                                tier_gate::run_entry($dot, |t6: $tier, e_dot| {
                                    check_single_and_elem(
                                        $label,
                                        $tables,
                                        |d, tbl, m, s| e_add(t, d, tbl, m, s),
                                        |d, tbl, m| e_assign(t2, d, tbl, m),
                                        |d, tbl, m, s| e_into(t3, d, tbl, m, s),
                                        |d, a, b, tbl| e_elem(t4, d, a, b, tbl),
                                        |d, s, tbl| e_elem_a(t5, d, s, tbl),
                                        |a, b, tbl| e_dot(t6, a, b, tbl),
                                    );
                                });
                            });
                        });
                    });
                });
            });
            tier_gate::run_entry($inv_into, |t: $tier, e_ii| {
                tier_gate::run_entry($inv_assign, |t2: $tier, e_ia| {
                    tier_gate::run_entry($div_into, |t3: $tier, e_di| {
                        tier_gate::run_entry($div_assign, |t4: $tier, e_da| {
                            check_recip_and_div(
                                $label,
                                $tables,
                                |d, s, tbl, m| e_ii(t, d, s, tbl, m),
                                |d, tbl, m| e_ia(t2, d, tbl, m),
                                |d, a, b, tbl| e_di(t3, d, a, b, tbl),
                                |d, s, tbl| e_da(t4, d, s, tbl),
                            );
                        });
                    });
                });
            });
            tier_gate::run_entry($add_scatter, |t: $tier, e_as| {
                tier_gate::run_entry($into_scatter, |t2: $tier, e_is| {
                    tier_gate::run_entry($add_gather, |t3: $tier, e_ag| {
                        tier_gate::run_entry($into_gather, |t4: $tier, e_ig| {
                            tier_gate::run_entry($add_matrix, |t5: $tier, e_am| {
                                tier_gate::run_entry($into_matrix, |t6: $tier, e_im| {
                                    check_multi(
                                        $label,
                                        $tables,
                                        |r, rl, c, m16, m, o, s| e_as(t, r, rl, c, m16, m, o, s),
                                        |r, rl, c, m16, m, o, s| e_is(t2, r, rl, c, m16, m, o, s),
                                        |d, c, s, m16, m, o| e_ag(t3, d, c, s, m16, m, o),
                                        |d, c, s, m16, m, o| e_ig(t4, d, c, s, m16, m, o),
                                        |r, rl, nr, cr, s, m16, m, o| {
                                            e_am(t5, r, rl, nr, cr, s, m16, m, o)
                                        },
                                        |r, rl, nr, cr, s, m16, m, o| {
                                            e_im(t6, r, rl, nr, cr, s, m16, m, o)
                                        },
                                    );
                                });
                            });
                        });
                    });
                });
            });
        }
    }};
}

#[test]
fn small_binary_ssse3_matches_reference() {
    let tables_list_4 = [
        ("gf4 poly ssse3", SmallTables2::<Polynomial<0x7>>::TABLES),
        ("gf4 normal ssse3", SmallTables2::<Normal<0x7, 2>>::TABLES),
        ("gf4 cantor ssse3", SmallTables2::<Cantor<0x7, 2>>::TABLES),
    ];
    for (label, tables) in tables_list_4 {
        suite_fns!(
            X64V2Token,
            label,
            tables,
            x86::small_binary::mul_add_ssse3,
            x86::small_binary::mul_assign_ssse3,
            x86::small_binary::mul_into_ssse3,
            x86::small_binary::mul_elementwise_ssse3::<4>,
            x86::small_binary::mul_elementwise_assign_ssse3::<4>,
            x86::small_binary::dot_product_ssse3::<4>,
            x86::small_binary::inv_into_ssse3,
            x86::small_binary::inv_assign_ssse3,
            x86::small_binary::div_elementwise_into_ssse3::<4>,
            x86::small_binary::div_elementwise_assign_ssse3::<4>,
            x86::small_binary::mul_add_scatter_ssse3,
            x86::small_binary::mul_into_scatter_ssse3,
            x86::small_binary::mul_add_gather_ssse3,
            x86::small_binary::mul_into_gather_ssse3,
            x86::small_binary::mul_add_matrix_ssse3,
            x86::small_binary::mul_into_matrix_ssse3
        );
    }
    suite_fns!(
        X64V2Token,
        "gf8 poly ssse3",
        SmallTables3::<Polynomial<0xB>>::TABLES,
        x86::small_binary::mul_add_ssse3,
        x86::small_binary::mul_assign_ssse3,
        x86::small_binary::mul_into_ssse3,
        x86::small_binary::mul_elementwise_ssse3::<8>,
        x86::small_binary::mul_elementwise_assign_ssse3::<8>,
        x86::small_binary::dot_product_ssse3::<8>,
        x86::small_binary::inv_into_ssse3,
        x86::small_binary::inv_assign_ssse3,
        x86::small_binary::div_elementwise_into_ssse3::<8>,
        x86::small_binary::div_elementwise_assign_ssse3::<8>,
        x86::small_binary::mul_add_scatter_ssse3,
        x86::small_binary::mul_into_scatter_ssse3,
        x86::small_binary::mul_add_gather_ssse3,
        x86::small_binary::mul_into_gather_ssse3,
        x86::small_binary::mul_add_matrix_ssse3,
        x86::small_binary::mul_into_matrix_ssse3
    );
    let tables_list_16 = [
        ("gf16 poly ssse3", SmallTables4::<Polynomial<0x13>>::TABLES),
        ("gf16 normal ssse3", SmallTables4::<Normal<0x13, 8>>::TABLES),
        ("gf16 cantor ssse3", SmallTables4::<Cantor<0x13, 8>>::TABLES),
    ];
    for (label, tables) in tables_list_16 {
        suite_fns!(
            X64V2Token,
            label,
            tables,
            x86::small_binary::mul_add_ssse3,
            x86::small_binary::mul_assign_ssse3,
            x86::small_binary::mul_into_ssse3,
            x86::small_binary::mul_elementwise_ssse3::<16>,
            x86::small_binary::mul_elementwise_assign_ssse3::<16>,
            x86::small_binary::dot_product_ssse3::<16>,
            x86::small_binary::inv_into_ssse3,
            x86::small_binary::inv_assign_ssse3,
            x86::small_binary::div_elementwise_into_ssse3::<16>,
            x86::small_binary::div_elementwise_assign_ssse3::<16>,
            x86::small_binary::mul_add_scatter_ssse3,
            x86::small_binary::mul_into_scatter_ssse3,
            x86::small_binary::mul_add_gather_ssse3,
            x86::small_binary::mul_into_gather_ssse3,
            x86::small_binary::mul_add_matrix_ssse3,
            x86::small_binary::mul_into_matrix_ssse3
        );
    }
}

#[test]
fn small_binary_avx2_matches_reference() {
    let tables_list_4 = [
        ("gf4 poly avx2", SmallTables2::<Polynomial<0x7>>::TABLES),
        ("gf4 normal avx2", SmallTables2::<Normal<0x7, 2>>::TABLES),
        ("gf4 cantor avx2", SmallTables2::<Cantor<0x7, 2>>::TABLES),
    ];
    for (label, tables) in tables_list_4 {
        suite_fns!(
            X64V3Token,
            label,
            tables,
            x86::small_binary::mul_add_avx2,
            x86::small_binary::mul_assign_avx2,
            x86::small_binary::mul_into_avx2,
            x86::small_binary::mul_elementwise_avx2::<4>,
            x86::small_binary::mul_elementwise_assign_avx2::<4>,
            x86::small_binary::dot_product_avx2::<4>,
            x86::small_binary::inv_into_avx2,
            x86::small_binary::inv_assign_avx2,
            x86::small_binary::div_elementwise_into_avx2::<4>,
            x86::small_binary::div_elementwise_assign_avx2::<4>,
            x86::small_binary::mul_add_scatter_avx2,
            x86::small_binary::mul_into_scatter_avx2,
            x86::small_binary::mul_add_gather_avx2,
            x86::small_binary::mul_into_gather_avx2,
            x86::small_binary::mul_add_matrix_avx2,
            x86::small_binary::mul_into_matrix_avx2
        );
    }
    suite_fns!(
        X64V3Token,
        "gf8 poly avx2",
        SmallTables3::<Polynomial<0xB>>::TABLES,
        x86::small_binary::mul_add_avx2,
        x86::small_binary::mul_assign_avx2,
        x86::small_binary::mul_into_avx2,
        x86::small_binary::mul_elementwise_avx2::<8>,
        x86::small_binary::mul_elementwise_assign_avx2::<8>,
        x86::small_binary::dot_product_avx2::<8>,
        x86::small_binary::inv_into_avx2,
        x86::small_binary::inv_assign_avx2,
        x86::small_binary::div_elementwise_into_avx2::<8>,
        x86::small_binary::div_elementwise_assign_avx2::<8>,
        x86::small_binary::mul_add_scatter_avx2,
        x86::small_binary::mul_into_scatter_avx2,
        x86::small_binary::mul_add_gather_avx2,
        x86::small_binary::mul_into_gather_avx2,
        x86::small_binary::mul_add_matrix_avx2,
        x86::small_binary::mul_into_matrix_avx2
    );
    let tables_list_16 = [
        ("gf16 poly avx2", SmallTables4::<Polynomial<0x13>>::TABLES),
        ("gf16 normal avx2", SmallTables4::<Normal<0x13, 8>>::TABLES),
        ("gf16 cantor avx2", SmallTables4::<Cantor<0x13, 8>>::TABLES),
    ];
    for (label, tables) in tables_list_16 {
        suite_fns!(
            X64V3Token,
            label,
            tables,
            x86::small_binary::mul_add_avx2,
            x86::small_binary::mul_assign_avx2,
            x86::small_binary::mul_into_avx2,
            x86::small_binary::mul_elementwise_avx2::<16>,
            x86::small_binary::mul_elementwise_assign_avx2::<16>,
            x86::small_binary::dot_product_avx2::<16>,
            x86::small_binary::inv_into_avx2,
            x86::small_binary::inv_assign_avx2,
            x86::small_binary::div_elementwise_into_avx2::<16>,
            x86::small_binary::div_elementwise_assign_avx2::<16>,
            x86::small_binary::mul_add_scatter_avx2,
            x86::small_binary::mul_into_scatter_avx2,
            x86::small_binary::mul_add_gather_avx2,
            x86::small_binary::mul_into_gather_avx2,
            x86::small_binary::mul_add_matrix_avx2,
            x86::small_binary::mul_into_matrix_avx2
        );
    }
}

#[cfg(feature = "simd512")]
#[test]
fn small_binary_avx512_matches_reference() {
    let tables_list_4 = [
        ("gf4 poly avx512", SmallTables2::<Polynomial<0x7>>::TABLES),
        ("gf4 normal avx512", SmallTables2::<Normal<0x7, 2>>::TABLES),
        ("gf4 cantor avx512", SmallTables2::<Cantor<0x7, 2>>::TABLES),
    ];
    for (label, tables) in tables_list_4 {
        suite_fns!(
            X64V4xToken,
            label,
            tables,
            x86::small_binary::mul_add_avx512,
            x86::small_binary::mul_assign_avx512,
            x86::small_binary::mul_into_avx512,
            x86::small_binary::mul_elementwise_avx512::<4>,
            x86::small_binary::mul_elementwise_assign_avx512::<4>,
            x86::small_binary::dot_product_avx512::<4>,
            x86::small_binary::inv_into_avx512,
            x86::small_binary::inv_assign_avx512,
            x86::small_binary::div_elementwise_into_avx512::<4>,
            x86::small_binary::div_elementwise_assign_avx512::<4>,
            x86::small_binary::mul_add_scatter_avx512,
            x86::small_binary::mul_into_scatter_avx512,
            x86::small_binary::mul_add_gather_avx512,
            x86::small_binary::mul_into_gather_avx512,
            x86::small_binary::mul_add_matrix_avx512,
            x86::small_binary::mul_into_matrix_avx512
        );
    }
    suite_fns!(
        X64V4xToken,
        "gf8 poly avx512",
        SmallTables3::<Polynomial<0xB>>::TABLES,
        x86::small_binary::mul_add_avx512,
        x86::small_binary::mul_assign_avx512,
        x86::small_binary::mul_into_avx512,
        x86::small_binary::mul_elementwise_avx512::<8>,
        x86::small_binary::mul_elementwise_assign_avx512::<8>,
        x86::small_binary::dot_product_avx512::<8>,
        x86::small_binary::inv_into_avx512,
        x86::small_binary::inv_assign_avx512,
        x86::small_binary::div_elementwise_into_avx512::<8>,
        x86::small_binary::div_elementwise_assign_avx512::<8>,
        x86::small_binary::mul_add_scatter_avx512,
        x86::small_binary::mul_into_scatter_avx512,
        x86::small_binary::mul_add_gather_avx512,
        x86::small_binary::mul_into_gather_avx512,
        x86::small_binary::mul_add_matrix_avx512,
        x86::small_binary::mul_into_matrix_avx512
    );
    let tables_list_16 = [
        ("gf16 poly avx512", SmallTables4::<Polynomial<0x13>>::TABLES),
        (
            "gf16 normal avx512",
            SmallTables4::<Normal<0x13, 8>>::TABLES,
        ),
        (
            "gf16 cantor avx512",
            SmallTables4::<Cantor<0x13, 8>>::TABLES,
        ),
    ];
    for (label, tables) in tables_list_16 {
        suite_fns!(
            X64V4xToken,
            label,
            tables,
            x86::small_binary::mul_add_avx512,
            x86::small_binary::mul_assign_avx512,
            x86::small_binary::mul_into_avx512,
            x86::small_binary::mul_elementwise_avx512::<16>,
            x86::small_binary::mul_elementwise_assign_avx512::<16>,
            x86::small_binary::dot_product_avx512::<16>,
            x86::small_binary::inv_into_avx512,
            x86::small_binary::inv_assign_avx512,
            x86::small_binary::div_elementwise_into_avx512::<16>,
            x86::small_binary::div_elementwise_assign_avx512::<16>,
            x86::small_binary::mul_add_scatter_avx512,
            x86::small_binary::mul_into_scatter_avx512,
            x86::small_binary::mul_add_gather_avx512,
            x86::small_binary::mul_into_gather_avx512,
            x86::small_binary::mul_add_matrix_avx512,
            x86::small_binary::mul_into_matrix_avx512
        );
    }
}
