//! SSSE3 small binary field kernels (`X64V2Token`, 16-byte `PSHUFB` lanes).

use super::{
    check_gather_args, check_matrix_args, check_scatter_args, div_elementwise_assign_lut,
    div_elementwise_lut, dot_product_lut, gather_lut, matrix_row_lut, mul_add_lut, mul_assign_lut,
    mul_elementwise_assign_lut, mul_elementwise_lut, mul_into_lut, scatter_row_lut,
    split_rows_mut_4,
};
use crate::field::binary::small::SmallBinaryTables;
use crate::kernel::x86::gf8::hxor_128_to_u8;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `dst[i] = (dst[i] & mask) ^ tbl[src[i] & mask]` over 16-byte lanes.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    tbl: &[u8; 16],
    mask: u8,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len(), "mul_add_ssse3: length mismatch");
    mul_add_ssse3_body(dst, tbl, mask, src);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn mul_add_ssse3_body(dst: &mut [u8], tbl: &[u8; 16], mask: u8, src: &[u8]) {
    if dst.len() >= 16 {
        let tbl_v = _mm_loadu_si128(tbl);
        let mask_v = _mm_set1_epi8(mask.cast_signed());
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
        let (src_lanes, src_rest) = src.as_chunks::<16>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = _mm_and_si128(_mm_loadu_si128(slane), mask_v);
            let d = _mm_and_si128(_mm_loadu_si128(&*dlane), mask_v);
            let prod = _mm_shuffle_epi8(tbl_v, s);
            _mm_storeu_si128(dlane, _mm_xor_si128(d, prod));
        }
        if !dst_rest.is_empty() {
            mul_add_lut(dst_rest, tbl, mask, src_rest);
        }
        return;
    }
    mul_add_lut(dst, tbl, mask, src);
}

/// `dst[i] = tbl[dst[i] & mask]` over 16-byte lanes.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_ssse3(_token: archmage::X64V2Token, dst: &mut [u8], tbl: &[u8; 16], mask: u8) {
    mul_assign_ssse3_body(dst, tbl, mask);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn mul_assign_ssse3_body(dst: &mut [u8], tbl: &[u8; 16], mask: u8) {
    if dst.len() >= 16 {
        let tbl_v = _mm_loadu_si128(tbl);
        let mask_v = _mm_set1_epi8(mask.cast_signed());
        let (lanes, rest) = dst.as_chunks_mut::<16>();
        for lane in lanes {
            let x = _mm_and_si128(_mm_loadu_si128(&*lane), mask_v);
            _mm_storeu_si128(lane, _mm_shuffle_epi8(tbl_v, x));
        }
        if !rest.is_empty() {
            mul_assign_lut(rest, tbl, mask);
        }
        return;
    }
    mul_assign_lut(dst, tbl, mask);
}

/// `dst[i] = tbl[src[i] & mask]` over 16-byte lanes.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    tbl: &[u8; 16],
    mask: u8,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len(), "mul_into_ssse3: length mismatch");
    mul_into_ssse3_body(dst, tbl, mask, src);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn mul_into_ssse3_body(dst: &mut [u8], tbl: &[u8; 16], mask: u8, src: &[u8]) {
    if dst.len() >= 16 {
        let tbl_v = _mm_loadu_si128(tbl);
        let mask_v = _mm_set1_epi8(mask.cast_signed());
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
        let (src_lanes, src_rest) = src.as_chunks::<16>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = _mm_and_si128(_mm_loadu_si128(slane), mask_v);
            _mm_storeu_si128(dlane, _mm_shuffle_epi8(tbl_v, s));
        }
        if !dst_rest.is_empty() {
            mul_into_lut(dst_rest, tbl, mask, src_rest);
        }
        return;
    }
    mul_into_lut(dst, tbl, mask, src);
}

/// `dst[i] = 1 / src[i]` (`1 / 0 == 0`) over 16-byte lanes.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_into_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    src: &[u8],
    inv_16: &[u8; 16],
    mask: u8,
) {
    assert_eq!(dst.len(), src.len(), "inv_into_ssse3: length mismatch");
    mul_into_ssse3_body(dst, inv_16, mask, src);
}

/// `dst[i] = 1 / dst[i]` (`1 / 0 == 0`) over 16-byte lanes.
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_assign_ssse3(_token: archmage::X64V2Token, dst: &mut [u8], inv_16: &[u8; 16], mask: u8) {
    mul_assign_ssse3_body(dst, inv_16, mask);
}

/// Multiply or divide two 16-byte lanes elementwise for `ORDER ∈ {4, 8, 16}`.
///
/// For `ORDER == 4`, `t_a` holds the flat 16-entry table (`mul_flat_16` or
/// `div_flat_16`). For `ORDER ∈ {8, 16}`, `t_a` holds `log_16`, `t_b` holds
/// `log_16` (multiply) or `log_inv_16` (divide), and `t_exp` holds `exp_16`.
#[inline]
#[archmage::attune(v2, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn log_op_lanes_ssse3<const ORDER: usize>(
    a: __m128i,
    b: __m128i,
    mask_v: __m128i,
    t_a: __m128i,
    t_b: __m128i,
    t_exp: __m128i,
    fourteen: __m128i,
    fifteen: __m128i,
) -> __m128i {
    let am = _mm_and_si128(a, mask_v);
    let bm = _mm_and_si128(b, mask_v);
    if ORDER == 4 {
        let idx = _mm_or_si128(am, _mm_slli_epi16::<2>(bm));
        return _mm_shuffle_epi8(t_a, idx);
    }
    let la = _mm_shuffle_epi8(t_a, am);
    let lb = _mm_shuffle_epi8(t_b, bm);
    let mut sum = _mm_adds_epu8(la, lb);
    if ORDER == 16 {
        // Signed comparison keeps 0x80..=0xFF zero sentinels <= 14.
        let gt = _mm_cmpgt_epi8(sum, fourteen);
        sum = _mm_sub_epi8(sum, _mm_and_si128(gt, fifteen));
    }
    _mm_shuffle_epi8(t_exp, sum)
}

/// `dst[i] = a[i] / b[i]` (`x / 0 == 0`) over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_into_ssse3<const ORDER: usize>(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(dst.len(), a.len(), "div_elementwise_into_ssse3: a mismatch");
    assert_eq!(dst.len(), b.len(), "div_elementwise_into_ssse3: b mismatch");
    div_elementwise_into_ssse3_body(dst, a, b, tables);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn div_elementwise_into_ssse3_body<const ORDER: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if dst.len() >= 16 {
        let mask_v = _mm_set1_epi8(tables.mask.cast_signed());
        let (t_a, t_b, t_exp) = if ORDER == 4 {
            let z = _mm_setzero_si128();
            (_mm_loadu_si128(&tables.div_flat_16), z, z)
        } else {
            (
                _mm_loadu_si128(&tables.log_16),
                _mm_loadu_si128(&tables.log_inv_16),
                _mm_loadu_si128(&tables.exp_16),
            )
        };
        let fourteen = _mm_set1_epi8(14);
        let fifteen = _mm_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
        let (a_lanes, a_rest) = a.as_chunks::<16>();
        let (b_lanes, b_rest) = b.as_chunks::<16>();
        for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let av = _mm_loadu_si128(alane);
            let bv = _mm_loadu_si128(blane);
            _mm_storeu_si128(
                dlane,
                log_op_lanes_ssse3::<ORDER>(av, bv, mask_v, t_a, t_b, t_exp, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            div_elementwise_lut(dst_rest, a_rest, b_rest, tables);
        }
        return;
    }
    div_elementwise_lut(dst, a, b, tables);
}

/// `dst[i] /= src[i]` (`x / 0 == 0`) over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_assign_ssse3<const ORDER: usize>(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "div_elementwise_assign_ssse3: length mismatch"
    );
    div_elementwise_assign_ssse3_body(dst, src, tables);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn div_elementwise_assign_ssse3_body<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if dst.len() >= 16 {
        let mask_v = _mm_set1_epi8(tables.mask.cast_signed());
        let (t_a, t_b, t_exp) = if ORDER == 4 {
            let z = _mm_setzero_si128();
            (_mm_loadu_si128(&tables.div_flat_16), z, z)
        } else {
            (
                _mm_loadu_si128(&tables.log_16),
                _mm_loadu_si128(&tables.log_inv_16),
                _mm_loadu_si128(&tables.exp_16),
            )
        };
        let fourteen = _mm_set1_epi8(14);
        let fifteen = _mm_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
        let (src_lanes, src_rest) = src.as_chunks::<16>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let av = _mm_loadu_si128(&*dlane);
            let bv = _mm_loadu_si128(slane);
            _mm_storeu_si128(
                dlane,
                log_op_lanes_ssse3::<ORDER>(av, bv, mask_v, t_a, t_b, t_exp, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            div_elementwise_assign_lut(dst_rest, src_rest, tables);
        }
        return;
    }
    div_elementwise_assign_lut(dst, src, tables);
}

/// Multiply two 16-byte lanes elementwise for `ORDER ∈ {4, 8, 16}`.
#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn mul_lanes_ssse3<const ORDER: usize>(
    a: __m128i,
    b: __m128i,
    mask_v: __m128i,
    t0: __m128i,
    t1: __m128i,
    fourteen: __m128i,
    fifteen: __m128i,
) -> __m128i {
    log_op_lanes_ssse3::<ORDER>(a, b, mask_v, t0, t0, t1, fourteen, fifteen)
}

/// `dst[i] = a[i] * b[i]` over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_ssse3<const ORDER: usize>(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(dst.len(), a.len(), "mul_elementwise_ssse3: a mismatch");
    assert_eq!(dst.len(), b.len(), "mul_elementwise_ssse3: b mismatch");
    mul_elementwise_ssse3_body(dst, a, b, tables);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn mul_elementwise_ssse3_body<const ORDER: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if dst.len() >= 16 {
        let mask_v = _mm_set1_epi8(tables.mask.cast_signed());
        let (t0, t1) = if ORDER == 4 {
            (_mm_loadu_si128(&tables.mul_flat_16), _mm_setzero_si128())
        } else {
            (
                _mm_loadu_si128(&tables.log_16),
                _mm_loadu_si128(&tables.exp_16),
            )
        };
        let fourteen = _mm_set1_epi8(14);
        let fifteen = _mm_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
        let (a_lanes, a_rest) = a.as_chunks::<16>();
        let (b_lanes, b_rest) = b.as_chunks::<16>();
        for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let av = _mm_loadu_si128(alane);
            let bv = _mm_loadu_si128(blane);
            _mm_storeu_si128(
                dlane,
                mul_lanes_ssse3::<ORDER>(av, bv, mask_v, t0, t1, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            mul_elementwise_lut(dst_rest, a_rest, b_rest, tables);
        }
        return;
    }
    mul_elementwise_lut(dst, a, b, tables);
}

/// `dst[i] *= src[i]` over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_ssse3<const ORDER: usize>(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_elementwise_assign_ssse3: length mismatch"
    );
    mul_elementwise_assign_ssse3_body(dst, src, tables);
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn mul_elementwise_assign_ssse3_body<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if dst.len() >= 16 {
        let mask_v = _mm_set1_epi8(tables.mask.cast_signed());
        let (t0, t1) = if ORDER == 4 {
            (_mm_loadu_si128(&tables.mul_flat_16), _mm_setzero_si128())
        } else {
            (
                _mm_loadu_si128(&tables.log_16),
                _mm_loadu_si128(&tables.exp_16),
            )
        };
        let fourteen = _mm_set1_epi8(14);
        let fifteen = _mm_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
        let (src_lanes, src_rest) = src.as_chunks::<16>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let av = _mm_loadu_si128(&*dlane);
            let bv = _mm_loadu_si128(slane);
            _mm_storeu_si128(
                dlane,
                mul_lanes_ssse3::<ORDER>(av, bv, mask_v, t0, t1, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            mul_elementwise_assign_lut(dst_rest, src_rest, tables);
        }
        return;
    }
    mul_elementwise_assign_lut(dst, src, tables);
}

/// Inner product `sum(a[i] * b[i])` over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_ssse3<const ORDER: usize>(
    _token: archmage::X64V2Token,
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) -> u8 {
    assert_eq!(a.len(), b.len(), "dot_product_ssse3: length mismatch");
    dot_product_ssse3_body(a, b, tables)
}

#[archmage::attune(v2, import_intrinsics)]
pub(super) fn dot_product_ssse3_body<const ORDER: usize>(
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) -> u8 {
    if a.len() >= 16 {
        let mask_v = _mm_set1_epi8(tables.mask.cast_signed());
        let (t0, t1) = if ORDER == 4 {
            (_mm_loadu_si128(&tables.mul_flat_16), _mm_setzero_si128())
        } else {
            (
                _mm_loadu_si128(&tables.log_16),
                _mm_loadu_si128(&tables.exp_16),
            )
        };
        let fourteen = _mm_set1_epi8(14);
        let fifteen = _mm_set1_epi8(15);
        let mut acc = _mm_setzero_si128();
        let (a_lanes, a_rest) = a.as_chunks::<16>();
        let (b_lanes, b_rest) = b.as_chunks::<16>();
        for (alane, blane) in a_lanes.iter().zip(b_lanes) {
            let av = _mm_loadu_si128(alane);
            let bv = _mm_loadu_si128(blane);
            acc = _mm_xor_si128(
                acc,
                mul_lanes_ssse3::<ORDER>(av, bv, mask_v, t0, t1, fourteen, fifteen),
            );
        }
        let mut sum = hxor_128_to_u8(acc);
        if !a_rest.is_empty() {
            sum ^= dot_product_lut(a_rest, b_rest, tables);
        }
        return sum;
    }
    dot_product_lut(a, b, tables)
}

#[archmage::attune(v2, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn scatter_group_ssse3<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    let mut rem = rows;
    let mut offset = 0usize;
    while offset + 4 <= coeffs.len() {
        let (group, rest) = rem.split_at_mut(4 * row_len);
        let c = [
            coeffs[offset],
            coeffs[offset + 1],
            coeffs[offset + 2],
            coeffs[offset + 3],
        ];
        if c.iter().all(|&v| v != 0 && v != one) {
            let [r0, r1, r2, r3] = split_rows_mut_4(group, row_len);
            let tbls = [
                _mm_loadu_si128(&mul_16[usize::from(c[0])]),
                _mm_loadu_si128(&mul_16[usize::from(c[1])]),
                _mm_loadu_si128(&mul_16[usize::from(c[2])]),
                _mm_loadu_si128(&mul_16[usize::from(c[3])]),
            ];
            let mask_v = _mm_set1_epi8(mask.cast_signed());
            let (slanes, stail) = src.as_chunks::<16>();
            let (l0, t0) = r0.as_chunks_mut::<16>();
            let (l1, t1) = r1.as_chunks_mut::<16>();
            let (l2, t2) = r2.as_chunks_mut::<16>();
            let (l3, t3) = r3.as_chunks_mut::<16>();
            for (sl, (((d0, d1), d2), d3)) in
                slanes.iter().zip(l0.iter_mut().zip(l1).zip(l2).zip(l3))
            {
                let x = _mm_and_si128(_mm_loadu_si128(sl), mask_v);
                for (dl, tbl) in [(d0, tbls[0]), (d1, tbls[1]), (d2, tbls[2]), (d3, tbls[3])] {
                    let prod = _mm_shuffle_epi8(tbl, x);
                    let out = if OVERWRITE {
                        prod
                    } else {
                        _mm_xor_si128(_mm_and_si128(_mm_loadu_si128(&*dl), mask_v), prod)
                    };
                    _mm_storeu_si128(dl, out);
                }
            }
            if !stail.is_empty() {
                for (tail, &coeff) in [(t0, &c[0]), (t1, &c[1]), (t2, &c[2]), (t3, &c[3])] {
                    mul_into_or_add_lut::<OVERWRITE>(
                        tail,
                        &mul_16[usize::from(coeff)],
                        mask,
                        stail,
                    );
                }
            }
        } else {
            for (row, &coeff) in group.chunks_exact_mut(row_len).zip(&c) {
                scatter_one_ssse3::<OVERWRITE>(row, coeff, mul_16, mask, one, src);
            }
        }
        rem = rest;
        offset += 4;
    }
    for (row, &coeff) in rem.chunks_exact_mut(row_len).zip(&coeffs[offset..]) {
        scatter_one_ssse3::<OVERWRITE>(row, coeff, mul_16, mask, one, src);
    }
}

#[inline]
fn mul_into_or_add_lut<const OVERWRITE: bool>(
    dst: &mut [u8],
    tbl: &[u8; 16],
    mask: u8,
    src: &[u8],
) {
    if OVERWRITE {
        mul_into_lut(dst, tbl, mask, src);
    } else {
        mul_add_lut(dst, tbl, mask, src);
    }
}

#[archmage::attune(v2, import_intrinsics)]
fn scatter_one_ssse3<const OVERWRITE: bool>(
    row: &mut [u8],
    coeff: u8,
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    if coeff == 0 || coeff == one {
        scatter_row_lut::<OVERWRITE>(row, coeff, mul_16, mask, one, src);
        return;
    }
    let tbl = &mul_16[usize::from(coeff)];
    if OVERWRITE {
        mul_into_ssse3_body(row, tbl, mask, src);
    } else {
        mul_add_ssse3_body(row, tbl, mask, src);
    }
}

/// `rows[j] += coeffs[j] * src` over 16-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_add_scatter_ssse3(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    check_scatter_args(
        "mul_add_scatter_ssse3",
        rows.len(),
        row_len,
        coeffs.len(),
        src.len(),
    );
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    let used = coeffs.len() * row_len;
    if row_len < 16 {
        for (row, &coeff) in rows[..used].chunks_exact_mut(row_len).zip(coeffs) {
            scatter_row_lut::<false>(row, coeff, mul_16, mask, one, src);
        }
        return;
    }
    scatter_group_ssse3::<false>(&mut rows[..used], row_len, coeffs, mul_16, mask, one, src);
}

/// `rows[j] = coeffs[j] * src` over 16-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_into_scatter_ssse3(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    check_scatter_args(
        "mul_into_scatter_ssse3",
        rows.len(),
        row_len,
        coeffs.len(),
        src.len(),
    );
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    let used = coeffs.len() * row_len;
    if row_len < 16 {
        for (row, &coeff) in rows[..used].chunks_exact_mut(row_len).zip(coeffs) {
            scatter_row_lut::<true>(row, coeff, mul_16, mask, one, src);
        }
        return;
    }
    scatter_group_ssse3::<true>(&mut rows[..used], row_len, coeffs, mul_16, mask, one, src);
}

#[archmage::attune(v2, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gather_ssse3_body<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    start: usize,
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    if dst.is_empty() {
        return;
    }
    if srcs.is_empty() {
        if OVERWRITE {
            dst.fill(0);
        }
        return;
    }
    if dst.len() < 16 {
        gather_lut::<OVERWRITE>(dst, coeffs, srcs, start, mul_16, mask, one);
        return;
    }
    let all_nontrivial = coeffs.iter().all(|&c| c != 0 && c != one);
    let mask_v = _mm_set1_epi8(mask.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
    for (lane_idx, dlane) in dst_lanes.iter_mut().enumerate() {
        let pos = start + lane_idx * 16;
        let mut acc = if OVERWRITE {
            _mm_setzero_si128()
        } else if all_nontrivial {
            _mm_and_si128(_mm_loadu_si128(&*dlane), mask_v)
        } else {
            _mm_loadu_si128(&*dlane)
        };
        if all_nontrivial {
            for (&coeff, &src) in coeffs.iter().zip(srcs) {
                let s_arr: &[u8; 16] = src[pos..pos + 16].try_into().expect("validated lane");
                let tbl = _mm_loadu_si128(&mul_16[usize::from(coeff)]);
                let x = _mm_and_si128(_mm_loadu_si128(s_arr), mask_v);
                acc = _mm_xor_si128(acc, _mm_shuffle_epi8(tbl, x));
            }
        } else {
            for (&coeff, &src) in coeffs.iter().zip(srcs) {
                if coeff == 0 {
                    continue;
                }
                let s_arr: &[u8; 16] = src[pos..pos + 16].try_into().expect("validated lane");
                let xr = _mm_loadu_si128(s_arr);
                if coeff == one {
                    acc = _mm_xor_si128(acc, xr);
                } else {
                    let tbl = _mm_loadu_si128(&mul_16[usize::from(coeff)]);
                    let x = _mm_and_si128(xr, mask_v);
                    acc = _mm_xor_si128(_mm_and_si128(acc, mask_v), _mm_shuffle_epi8(tbl, x));
                }
            }
        }
        _mm_storeu_si128(dlane, acc);
    }
    if !dst_rest.is_empty() {
        let tail_start = start + dst_lanes.len() * 16;
        gather_lut::<OVERWRITE>(dst_rest, coeffs, srcs, tail_start, mul_16, mask, one);
    }
}

/// `dst += sum(coeffs[i] * srcs[i])` over 16-byte lanes.
///
/// # Panics
/// Panics if `coeffs` and `srcs` differ in length or any source mismatches `dst`.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_add_gather_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    check_gather_args("mul_add_gather_ssse3", dst.len(), coeffs.len(), srcs);
    gather_ssse3_body::<false>(dst, coeffs, srcs, 0, mul_16, mask, one);
}

/// `dst = sum(coeffs[i] * srcs[i])` over 16-byte lanes.
///
/// # Panics
/// Panics if `coeffs` and `srcs` differ in length or any source mismatches `dst`.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_into_gather_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    check_gather_args("mul_into_gather_ssse3", dst.len(), coeffs.len(), srcs);
    gather_ssse3_body::<true>(dst, coeffs, srcs, 0, mul_16, mask, one);
}

#[archmage::attune(v2, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn matrix_ssse3_body<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    if nrows == 0 || row_len == 0 {
        return;
    }
    let used = nrows * row_len;
    if srcs.is_empty() {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    if row_len < 16 {
        for (row_index, row) in rows[..used].chunks_exact_mut(row_len).enumerate() {
            matrix_row_lut::<OVERWRITE>(row, row_index, coeff_rows, srcs, 0, mul_16, mask, one);
        }
        return;
    }
    let mask_v = _mm_set1_epi8(mask.cast_signed());
    let mut rem = &mut rows[..used];
    let mut r0 = 0usize;
    while r0 + 4 <= nrows {
        let (group, rest) = rem.split_at_mut(4 * row_len);
        let [d0, d1, d2, d3] = split_rows_mut_4(group, row_len);
        let (l0, t0) = d0.as_chunks_mut::<16>();
        let (l1, t1) = d1.as_chunks_mut::<16>();
        let (l2, t2) = d2.as_chunks_mut::<16>();
        let (l3, t3) = d3.as_chunks_mut::<16>();
        let all_nontrivial = coeff_rows
            .iter()
            .all(|c| c[r0..r0 + 4].iter().all(|&v| v != 0 && v != one));
        for (lane_idx, (((v0, v1), v2), v3)) in l0.iter_mut().zip(l1).zip(l2).zip(l3).enumerate() {
            let pos = lane_idx * 16;
            let mut acc = if OVERWRITE {
                [_mm_setzero_si128(); 4]
            } else if all_nontrivial {
                [
                    _mm_and_si128(_mm_loadu_si128(&*v0), mask_v),
                    _mm_and_si128(_mm_loadu_si128(&*v1), mask_v),
                    _mm_and_si128(_mm_loadu_si128(&*v2), mask_v),
                    _mm_and_si128(_mm_loadu_si128(&*v3), mask_v),
                ]
            } else {
                [
                    _mm_loadu_si128(&*v0),
                    _mm_loadu_si128(&*v1),
                    _mm_loadu_si128(&*v2),
                    _mm_loadu_si128(&*v3),
                ]
            };
            for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
                let s_arr: &[u8; 16] = src[pos..pos + 16].try_into().expect("validated lane");
                let xr = _mm_loadu_si128(s_arr);
                let x = _mm_and_si128(xr, mask_v);
                if all_nontrivial {
                    for (slot, &c) in acc.iter_mut().zip(&coeffs[r0..r0 + 4]) {
                        let tbl = _mm_loadu_si128(&mul_16[usize::from(c)]);
                        *slot = _mm_xor_si128(*slot, _mm_shuffle_epi8(tbl, x));
                    }
                } else {
                    for (slot, &c) in acc.iter_mut().zip(&coeffs[r0..r0 + 4]) {
                        if c == 0 {
                            continue;
                        }
                        if c == one {
                            *slot = _mm_xor_si128(*slot, xr);
                        } else {
                            let tbl = _mm_loadu_si128(&mul_16[usize::from(c)]);
                            *slot = _mm_xor_si128(
                                _mm_and_si128(*slot, mask_v),
                                _mm_shuffle_epi8(tbl, x),
                            );
                        }
                    }
                }
            }
            _mm_storeu_si128(v0, acc[0]);
            _mm_storeu_si128(v1, acc[1]);
            _mm_storeu_si128(v2, acc[2]);
            _mm_storeu_si128(v3, acc[3]);
        }
        if !t0.is_empty() {
            let tail_start = l0.len() * 16;
            for (j, tail) in [t0, t1, t2, t3].into_iter().enumerate() {
                matrix_row_lut::<OVERWRITE>(
                    tail,
                    r0 + j,
                    coeff_rows,
                    srcs,
                    tail_start,
                    mul_16,
                    mask,
                    one,
                );
            }
        }
        rem = rest;
        r0 += 4;
    }
    for (j, row) in rem.chunks_exact_mut(row_len).enumerate() {
        matrix_row_ssse3::<OVERWRITE>(row, r0 + j, coeff_rows, srcs, 0, mul_16, mask, one);
    }
}

#[archmage::attune(v2, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn matrix_row_ssse3<const OVERWRITE: bool>(
    row: &mut [u8],
    row_index: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    start: usize,
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    if row.len() < 16 {
        matrix_row_lut::<OVERWRITE>(row, row_index, coeff_rows, srcs, start, mul_16, mask, one);
        return;
    }
    let all_nontrivial = coeff_rows.iter().all(|c| {
        let v = c[row_index];
        v != 0 && v != one
    });
    let mask_v = _mm_set1_epi8(mask.cast_signed());
    let (lanes, rest) = row.as_chunks_mut::<16>();
    for (lane_idx, dlane) in lanes.iter_mut().enumerate() {
        let pos = start + lane_idx * 16;
        let mut acc = if OVERWRITE {
            _mm_setzero_si128()
        } else if all_nontrivial {
            _mm_and_si128(_mm_loadu_si128(&*dlane), mask_v)
        } else {
            _mm_loadu_si128(&*dlane)
        };
        if all_nontrivial {
            for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
                let s_arr: &[u8; 16] = src[pos..pos + 16].try_into().expect("validated lane");
                let tbl = _mm_loadu_si128(&mul_16[usize::from(coeffs[row_index])]);
                let x = _mm_and_si128(_mm_loadu_si128(s_arr), mask_v);
                acc = _mm_xor_si128(acc, _mm_shuffle_epi8(tbl, x));
            }
        } else {
            for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
                let c = coeffs[row_index];
                if c == 0 {
                    continue;
                }
                let s_arr: &[u8; 16] = src[pos..pos + 16].try_into().expect("validated lane");
                let xr = _mm_loadu_si128(s_arr);
                if c == one {
                    acc = _mm_xor_si128(acc, xr);
                } else {
                    let tbl = _mm_loadu_si128(&mul_16[usize::from(c)]);
                    let x = _mm_and_si128(xr, mask_v);
                    acc = _mm_xor_si128(_mm_and_si128(acc, mask_v), _mm_shuffle_epi8(tbl, x));
                }
            }
        }
        _mm_storeu_si128(dlane, acc);
    }
    if !rest.is_empty() {
        let tail_start = start + lanes.len() * 16;
        matrix_row_lut::<OVERWRITE>(
            rest, row_index, coeff_rows, srcs, tail_start, mul_16, mask, one,
        );
    }
}

/// `rows[j] += sum_t coeff_rows[t][j] * srcs[t]` over 16-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_add_matrix_ssse3(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    check_matrix_args(
        "mul_add_matrix_ssse3",
        rows.len(),
        row_len,
        nrows,
        coeff_rows,
        srcs,
    );
    matrix_ssse3_body::<false>(rows, row_len, nrows, coeff_rows, srcs, mul_16, mask, one);
}

/// `rows[j] = sum_t coeff_rows[t][j] * srcs[t]` over 16-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_into_matrix_ssse3(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    check_matrix_args(
        "mul_into_matrix_ssse3",
        rows.len(),
        row_len,
        nrows,
        coeff_rows,
        srcs,
    );
    matrix_ssse3_body::<true>(rows, row_len, nrows, coeff_rows, srcs, mul_16, mask, one);
}
