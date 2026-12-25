//! AVX-512 small binary field kernels (`X64V4xToken`, 64-byte `VPSHUFB` lanes).

use super::avx2::{
    div_elementwise_assign_avx2_body, div_elementwise_into_avx2_body, dot_product_avx2_body,
    gather_avx2_body, matrix_avx2_body, matrix_row_avx2, mul_add_avx2_body, mul_assign_avx2_body,
    mul_elementwise_assign_avx2_body, mul_elementwise_avx2_body, mul_into_avx2_body,
};
use super::{
    check_gather_args, check_matrix_args, check_scatter_args, scatter_row_lut, split_rows_mut_4,
};
use crate::field::binary::small::SmallBinaryTables;
use crate::kernel::x86::gf8::hxor_128_to_u8;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `dst[i] = (dst[i] & mask) ^ tbl[src[i] & mask]` over 64-byte lanes.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    tbl: &[u8; 16],
    mask: u8,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len(), "mul_add_avx512: length mismatch");
    if dst.len() >= 64 {
        let tbl_v = _mm512_broadcast_i32x4(_mm_loadu_si128(tbl));
        let mask_v = _mm512_set1_epi8(mask.cast_signed());
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
        let (src_lanes, src_rest) = src.as_chunks::<64>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = _mm512_and_si512(_mm512_loadu_si512(slane), mask_v);
            let d = _mm512_and_si512(_mm512_loadu_si512(&*dlane), mask_v);
            let prod = _mm512_shuffle_epi8(tbl_v, s);
            _mm512_storeu_si512(dlane, _mm512_xor_si512(d, prod));
        }
        if !dst_rest.is_empty() {
            mul_add_avx2_body(dst_rest, tbl, mask, src_rest);
        }
        return;
    }
    mul_add_avx2_body(dst, tbl, mask, src);
}

/// `dst[i] = tbl[dst[i] & mask]` over 64-byte lanes.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(_token: archmage::X64V4xToken, dst: &mut [u8], tbl: &[u8; 16], mask: u8) {
    if dst.len() >= 64 {
        let tbl_v = _mm512_broadcast_i32x4(_mm_loadu_si128(tbl));
        let mask_v = _mm512_set1_epi8(mask.cast_signed());
        let (lanes, rest) = dst.as_chunks_mut::<64>();
        for lane in lanes {
            let x = _mm512_and_si512(_mm512_loadu_si512(&*lane), mask_v);
            _mm512_storeu_si512(lane, _mm512_shuffle_epi8(tbl_v, x));
        }
        if !rest.is_empty() {
            mul_assign_avx2_body(rest, tbl, mask);
        }
        return;
    }
    mul_assign_avx2_body(dst, tbl, mask);
}

/// `dst[i] = tbl[src[i] & mask]` over 64-byte lanes.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    tbl: &[u8; 16],
    mask: u8,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len(), "mul_into_avx512: length mismatch");
    if dst.len() >= 64 {
        let tbl_v = _mm512_broadcast_i32x4(_mm_loadu_si128(tbl));
        let mask_v = _mm512_set1_epi8(mask.cast_signed());
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
        let (src_lanes, src_rest) = src.as_chunks::<64>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = _mm512_and_si512(_mm512_loadu_si512(slane), mask_v);
            _mm512_storeu_si512(dlane, _mm512_shuffle_epi8(tbl_v, s));
        }
        if !dst_rest.is_empty() {
            mul_into_avx2_body(dst_rest, tbl, mask, src_rest);
        }
        return;
    }
    mul_into_avx2_body(dst, tbl, mask, src);
}

/// `dst[i] = 1 / src[i]` (`1 / 0 == 0`) over 64-byte lanes.
///
/// # Panics
/// Panics if `dst` and `src` differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_into_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    inv_16: &[u8; 16],
    mask: u8,
) {
    mul_into_avx512(token, dst, inv_16, mask, src);
}

/// `dst[i] = 1 / dst[i]` (`1 / 0 == 0`) over 64-byte lanes.
#[archmage::attune(wrap, import_intrinsics)]
pub fn inv_assign_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    inv_16: &[u8; 16],
    mask: u8,
) {
    mul_assign_avx512(token, dst, inv_16, mask);
}

/// Multiply or divide two 64-byte lanes elementwise for `ORDER ∈ {4, 8, 16}`.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn log_op_lanes_avx512<const ORDER: usize>(
    a: __m512i,
    b: __m512i,
    mask_v: __m512i,
    t_a: __m512i,
    t_b: __m512i,
    t_exp: __m512i,
    fourteen: __m512i,
    fifteen: __m512i,
) -> __m512i {
    let am = _mm512_and_si512(a, mask_v);
    let bm = _mm512_and_si512(b, mask_v);
    if ORDER == 4 {
        let idx = _mm512_or_si512(am, _mm512_slli_epi16::<2>(bm));
        return _mm512_shuffle_epi8(t_a, idx);
    }
    let la = _mm512_shuffle_epi8(t_a, am);
    let lb = _mm512_shuffle_epi8(t_b, bm);
    let mut sum = _mm512_adds_epu8(la, lb);
    if ORDER == 16 {
        // Signed comparison keeps 0x80..=0xFF zero sentinels <= 14.
        let gt = _mm512_cmpgt_epi8_mask(sum, fourteen);
        sum = _mm512_mask_sub_epi8(sum, gt, sum, fifteen);
    }
    _mm512_shuffle_epi8(t_exp, sum)
}

/// `dst[i] = a[i] / b[i]` (`x / 0 == 0`) over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_into_avx512<const ORDER: usize>(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "div_elementwise_into_avx512: a mismatch"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "div_elementwise_into_avx512: b mismatch"
    );
    if dst.len() >= 64 {
        let mask_v = _mm512_set1_epi8(tables.mask.cast_signed());
        let (t_a, t_b, t_exp) = if ORDER == 4 {
            let z = _mm512_setzero_si512();
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.div_flat_16)),
                z,
                z,
            )
        } else {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_inv_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.exp_16)),
            )
        };
        let fourteen = _mm512_set1_epi8(14);
        let fifteen = _mm512_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
        let (a_lanes, a_rest) = a.as_chunks::<64>();
        let (b_lanes, b_rest) = b.as_chunks::<64>();
        for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let av = _mm512_loadu_si512(alane);
            let bv = _mm512_loadu_si512(blane);
            _mm512_storeu_si512(
                dlane,
                log_op_lanes_avx512::<ORDER>(av, bv, mask_v, t_a, t_b, t_exp, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            div_elementwise_into_avx2_body(dst_rest, a_rest, b_rest, tables);
        }
        return;
    }
    div_elementwise_into_avx2_body(dst, a, b, tables);
}

/// `dst[i] /= src[i]` (`x / 0 == 0`) over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn div_elementwise_assign_avx512<const ORDER: usize>(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "div_elementwise_assign_avx512: length mismatch"
    );
    if dst.len() >= 64 {
        let mask_v = _mm512_set1_epi8(tables.mask.cast_signed());
        let (t_a, t_b, t_exp) = if ORDER == 4 {
            let z = _mm512_setzero_si512();
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.div_flat_16)),
                z,
                z,
            )
        } else {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_inv_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.exp_16)),
            )
        };
        let fourteen = _mm512_set1_epi8(14);
        let fifteen = _mm512_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
        let (src_lanes, src_rest) = src.as_chunks::<64>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let av = _mm512_loadu_si512(&*dlane);
            let bv = _mm512_loadu_si512(slane);
            _mm512_storeu_si512(
                dlane,
                log_op_lanes_avx512::<ORDER>(av, bv, mask_v, t_a, t_b, t_exp, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            div_elementwise_assign_avx2_body(dst_rest, src_rest, tables);
        }
        return;
    }
    div_elementwise_assign_avx2_body(dst, src, tables);
}

/// Multiply two 64-byte lanes elementwise for `ORDER ∈ {4, 8, 16}`.
#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn mul_lanes_avx512<const ORDER: usize>(
    a: __m512i,
    b: __m512i,
    mask_v: __m512i,
    t0: __m512i,
    t1: __m512i,
    fourteen: __m512i,
    fifteen: __m512i,
) -> __m512i {
    log_op_lanes_avx512::<ORDER>(a, b, mask_v, t0, t0, t1, fourteen, fifteen)
}

/// `dst[i] = a[i] * b[i]` over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512<const ORDER: usize>(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(dst.len(), a.len(), "mul_elementwise_avx512: a mismatch");
    assert_eq!(dst.len(), b.len(), "mul_elementwise_avx512: b mismatch");
    if dst.len() >= 64 {
        let mask_v = _mm512_set1_epi8(tables.mask.cast_signed());
        let (t0, t1) = if ORDER == 4 {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.mul_flat_16)),
                _mm512_setzero_si512(),
            )
        } else {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.exp_16)),
            )
        };
        let fourteen = _mm512_set1_epi8(14);
        let fifteen = _mm512_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
        let (a_lanes, a_rest) = a.as_chunks::<64>();
        let (b_lanes, b_rest) = b.as_chunks::<64>();
        for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
            let av = _mm512_loadu_si512(alane);
            let bv = _mm512_loadu_si512(blane);
            _mm512_storeu_si512(
                dlane,
                mul_lanes_avx512::<ORDER>(av, bv, mask_v, t0, t1, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            mul_elementwise_avx2_body(dst_rest, a_rest, b_rest, tables);
        }
        return;
    }
    mul_elementwise_avx2_body(dst, a, b, tables);
}

/// `dst[i] *= src[i]` over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512<const ORDER: usize>(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_elementwise_assign_avx512: length mismatch"
    );
    if dst.len() >= 64 {
        let mask_v = _mm512_set1_epi8(tables.mask.cast_signed());
        let (t0, t1) = if ORDER == 4 {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.mul_flat_16)),
                _mm512_setzero_si512(),
            )
        } else {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.exp_16)),
            )
        };
        let fourteen = _mm512_set1_epi8(14);
        let fifteen = _mm512_set1_epi8(15);
        let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
        let (src_lanes, src_rest) = src.as_chunks::<64>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let av = _mm512_loadu_si512(&*dlane);
            let bv = _mm512_loadu_si512(slane);
            _mm512_storeu_si512(
                dlane,
                mul_lanes_avx512::<ORDER>(av, bv, mask_v, t0, t1, fourteen, fifteen),
            );
        }
        if !dst_rest.is_empty() {
            mul_elementwise_assign_avx2_body(dst_rest, src_rest, tables);
        }
        return;
    }
    mul_elementwise_assign_avx2_body(dst, src, tables);
}

/// Inner product `sum(a[i] * b[i])` over 64-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512<const ORDER: usize>(
    _token: archmage::X64V4xToken,
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) -> u8 {
    assert_eq!(a.len(), b.len(), "dot_product_avx512: length mismatch");
    if a.len() >= 64 {
        let mask_v = _mm512_set1_epi8(tables.mask.cast_signed());
        let (t0, t1) = if ORDER == 4 {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.mul_flat_16)),
                _mm512_setzero_si512(),
            )
        } else {
            (
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.log_16)),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&tables.exp_16)),
            )
        };
        let fourteen = _mm512_set1_epi8(14);
        let fifteen = _mm512_set1_epi8(15);
        let mut acc = _mm512_setzero_si512();
        let (a_lanes, a_rest) = a.as_chunks::<64>();
        let (b_lanes, b_rest) = b.as_chunks::<64>();
        for (alane, blane) in a_lanes.iter().zip(b_lanes) {
            let av = _mm512_loadu_si512(alane);
            let bv = _mm512_loadu_si512(blane);
            acc = _mm512_xor_si512(
                acc,
                mul_lanes_avx512::<ORDER>(av, bv, mask_v, t0, t1, fourteen, fifteen),
            );
        }
        let acc256 = _mm256_xor_si256(
            _mm512_castsi512_si256(acc),
            _mm512_extracti64x4_epi64::<1>(acc),
        );
        let acc128 = _mm_xor_si128(
            _mm256_castsi256_si128(acc256),
            _mm256_extracti128_si256::<1>(acc256),
        );
        let mut sum = hxor_128_to_u8(acc128);
        if !a_rest.is_empty() {
            sum ^= dot_product_avx2_body(a_rest, b_rest, tables);
        }
        return sum;
    }
    dot_product_avx2_body(a, b, tables)
}

#[archmage::attune(v4x, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn scatter_group_avx512<const OVERWRITE: bool>(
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
                _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c[0])])),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c[1])])),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c[2])])),
                _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c[3])])),
            ];
            let mask_v = _mm512_set1_epi8(mask.cast_signed());
            let (slanes, stail) = src.as_chunks::<64>();
            let (l0, t0) = r0.as_chunks_mut::<64>();
            let (l1, t1) = r1.as_chunks_mut::<64>();
            let (l2, t2) = r2.as_chunks_mut::<64>();
            let (l3, t3) = r3.as_chunks_mut::<64>();
            for (sl, (((d0, d1), d2), d3)) in
                slanes.iter().zip(l0.iter_mut().zip(l1).zip(l2).zip(l3))
            {
                let x = _mm512_and_si512(_mm512_loadu_si512(sl), mask_v);
                for (dl, tbl) in [(d0, tbls[0]), (d1, tbls[1]), (d2, tbls[2]), (d3, tbls[3])] {
                    let prod = _mm512_shuffle_epi8(tbl, x);
                    let out = if OVERWRITE {
                        prod
                    } else {
                        _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(&*dl), mask_v), prod)
                    };
                    _mm512_storeu_si512(dl, out);
                }
            }
            if !stail.is_empty() {
                for (tail, &coeff) in [(t0, &c[0]), (t1, &c[1]), (t2, &c[2]), (t3, &c[3])] {
                    scatter_one_avx512::<OVERWRITE>(tail, coeff, mul_16, mask, one, stail);
                }
            }
        } else {
            for (row, &coeff) in group.chunks_exact_mut(row_len).zip(&c) {
                scatter_one_avx512::<OVERWRITE>(row, coeff, mul_16, mask, one, src);
            }
        }
        rem = rest;
        offset += 4;
    }
    for (row, &coeff) in rem.chunks_exact_mut(row_len).zip(&coeffs[offset..]) {
        scatter_one_avx512::<OVERWRITE>(row, coeff, mul_16, mask, one, src);
    }
}

#[archmage::attune(v4x, import_intrinsics)]
fn scatter_one_avx512<const OVERWRITE: bool>(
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
    if row.len() >= 64 {
        let tbl_v = _mm512_broadcast_i32x4(_mm_loadu_si128(tbl));
        let mask_v = _mm512_set1_epi8(mask.cast_signed());
        let (dst_lanes, dst_rest) = row.as_chunks_mut::<64>();
        let (src_lanes, src_rest) = src.as_chunks::<64>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let s = _mm512_and_si512(_mm512_loadu_si512(slane), mask_v);
            let prod = _mm512_shuffle_epi8(tbl_v, s);
            let out = if OVERWRITE {
                prod
            } else {
                _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(&*dlane), mask_v), prod)
            };
            _mm512_storeu_si512(dlane, out);
        }
        if !dst_rest.is_empty() {
            if OVERWRITE {
                mul_into_avx2_body(dst_rest, tbl, mask, src_rest);
            } else {
                mul_add_avx2_body(dst_rest, tbl, mask, src_rest);
            }
        }
        return;
    }
    if OVERWRITE {
        mul_into_avx2_body(row, tbl, mask, src);
    } else {
        mul_add_avx2_body(row, tbl, mask, src);
    }
}

/// `rows[j] += coeffs[j] * src` over 64-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_add_scatter_avx512(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    check_scatter_args(
        "mul_add_scatter_avx512",
        rows.len(),
        row_len,
        coeffs.len(),
        src.len(),
    );
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    if row_len < 64 {
        super::avx2::mul_add_scatter_avx2(
            token.v3(),
            rows,
            row_len,
            coeffs,
            mul_16,
            mask,
            one,
            src,
        );
        return;
    }
    let used = coeffs.len() * row_len;
    scatter_group_avx512::<false>(&mut rows[..used], row_len, coeffs, mul_16, mask, one, src);
}

/// `rows[j] = coeffs[j] * src` over 64-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_into_scatter_avx512(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    check_scatter_args(
        "mul_into_scatter_avx512",
        rows.len(),
        row_len,
        coeffs.len(),
        src.len(),
    );
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    if row_len < 64 {
        super::avx2::mul_into_scatter_avx2(
            token.v3(),
            rows,
            row_len,
            coeffs,
            mul_16,
            mask,
            one,
            src,
        );
        return;
    }
    let used = coeffs.len() * row_len;
    scatter_group_avx512::<true>(&mut rows[..used], row_len, coeffs, mul_16, mask, one, src);
}

#[archmage::attune(v4x, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn gather_avx512_body<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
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
    if dst.len() < 64 {
        gather_avx2_body::<OVERWRITE>(dst, coeffs, srcs, 0, mul_16, mask, one);
        return;
    }
    let all_nontrivial = coeffs.iter().all(|&c| c != 0 && c != one);
    let mask_v = _mm512_set1_epi8(mask.cast_signed());
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<64>();
    for (lane_idx, dlane) in dst_lanes.iter_mut().enumerate() {
        let pos = lane_idx * 64;
        let mut acc = if OVERWRITE {
            _mm512_setzero_si512()
        } else if all_nontrivial {
            _mm512_and_si512(_mm512_loadu_si512(&*dlane), mask_v)
        } else {
            _mm512_loadu_si512(&*dlane)
        };
        if all_nontrivial {
            for (&coeff, &src) in coeffs.iter().zip(srcs) {
                let s_arr: &[u8; 64] = src[pos..pos + 64].try_into().expect("validated lane");
                let tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(coeff)]));
                let x = _mm512_and_si512(_mm512_loadu_si512(s_arr), mask_v);
                acc = _mm512_xor_si512(acc, _mm512_shuffle_epi8(tbl, x));
            }
        } else {
            for (&coeff, &src) in coeffs.iter().zip(srcs) {
                if coeff == 0 {
                    continue;
                }
                let s_arr: &[u8; 64] = src[pos..pos + 64].try_into().expect("validated lane");
                let xr = _mm512_loadu_si512(s_arr);
                if coeff == one {
                    acc = _mm512_xor_si512(acc, xr);
                } else {
                    let tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(coeff)]));
                    let x = _mm512_and_si512(xr, mask_v);
                    acc = _mm512_xor_si512(
                        _mm512_and_si512(acc, mask_v),
                        _mm512_shuffle_epi8(tbl, x),
                    );
                }
            }
        }
        _mm512_storeu_si512(dlane, acc);
    }
    if !dst_rest.is_empty() {
        let tail_start = dst_lanes.len() * 64;
        gather_avx2_body::<OVERWRITE>(dst_rest, coeffs, srcs, tail_start, mul_16, mask, one);
    }
}

/// `dst += sum(coeffs[i] * srcs[i])` over 64-byte lanes.
///
/// # Panics
/// Panics if `coeffs` and `srcs` differ in length or any source mismatches `dst`.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_add_gather_avx512(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    check_gather_args("mul_add_gather_avx512", dst.len(), coeffs.len(), srcs);
    gather_avx512_body::<false>(dst, coeffs, srcs, mul_16, mask, one);
}

/// `dst = sum(coeffs[i] * srcs[i])` over 64-byte lanes.
///
/// # Panics
/// Panics if `coeffs` and `srcs` differ in length or any source mismatches `dst`.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_into_gather_avx512(
    _token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    check_gather_args("mul_into_gather_avx512", dst.len(), coeffs.len(), srcs);
    gather_avx512_body::<true>(dst, coeffs, srcs, mul_16, mask, one);
}

#[archmage::attune(v4x, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn matrix_avx512_body<const OVERWRITE: bool>(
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
    if row_len < 64 {
        matrix_avx2_body::<OVERWRITE>(rows, row_len, nrows, coeff_rows, srcs, mul_16, mask, one);
        return;
    }
    let mask_v = _mm512_set1_epi8(mask.cast_signed());
    let mut rem = &mut rows[..used];
    let mut r0 = 0usize;
    while r0 + 4 <= nrows {
        let (group, rest) = rem.split_at_mut(4 * row_len);
        let [d0, d1, d2, d3] = split_rows_mut_4(group, row_len);
        let (l0, t0) = d0.as_chunks_mut::<64>();
        let (l1, t1) = d1.as_chunks_mut::<64>();
        let (l2, t2) = d2.as_chunks_mut::<64>();
        let (l3, t3) = d3.as_chunks_mut::<64>();
        let all_nontrivial = coeff_rows
            .iter()
            .all(|c| c[r0..r0 + 4].iter().all(|&v| v != 0 && v != one));
        for (lane_idx, (((v0, v1), v2), v3)) in l0.iter_mut().zip(l1).zip(l2).zip(l3).enumerate() {
            let pos = lane_idx * 64;
            let mut acc = if OVERWRITE {
                [_mm512_setzero_si512(); 4]
            } else if all_nontrivial {
                [
                    _mm512_and_si512(_mm512_loadu_si512(&*v0), mask_v),
                    _mm512_and_si512(_mm512_loadu_si512(&*v1), mask_v),
                    _mm512_and_si512(_mm512_loadu_si512(&*v2), mask_v),
                    _mm512_and_si512(_mm512_loadu_si512(&*v3), mask_v),
                ]
            } else {
                [
                    _mm512_loadu_si512(&*v0),
                    _mm512_loadu_si512(&*v1),
                    _mm512_loadu_si512(&*v2),
                    _mm512_loadu_si512(&*v3),
                ]
            };
            for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
                let s_arr: &[u8; 64] = src[pos..pos + 64].try_into().expect("validated lane");
                let xr = _mm512_loadu_si512(s_arr);
                let x = _mm512_and_si512(xr, mask_v);
                if all_nontrivial {
                    for (slot, &c) in acc.iter_mut().zip(&coeffs[r0..r0 + 4]) {
                        let tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c)]));
                        *slot = _mm512_xor_si512(*slot, _mm512_shuffle_epi8(tbl, x));
                    }
                } else {
                    for (slot, &c) in acc.iter_mut().zip(&coeffs[r0..r0 + 4]) {
                        if c == 0 {
                            continue;
                        }
                        if c == one {
                            *slot = _mm512_xor_si512(*slot, xr);
                        } else {
                            let tbl =
                                _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c)]));
                            *slot = _mm512_xor_si512(
                                _mm512_and_si512(*slot, mask_v),
                                _mm512_shuffle_epi8(tbl, x),
                            );
                        }
                    }
                }
            }
            _mm512_storeu_si512(v0, acc[0]);
            _mm512_storeu_si512(v1, acc[1]);
            _mm512_storeu_si512(v2, acc[2]);
            _mm512_storeu_si512(v3, acc[3]);
        }
        if !t0.is_empty() {
            let tail_start = l0.len() * 64;
            for (j, tail) in [t0, t1, t2, t3].into_iter().enumerate() {
                matrix_row_avx2::<OVERWRITE>(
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
        let row_index = r0 + j;
        let all_nontrivial = coeff_rows.iter().all(|c| {
            let v = c[row_index];
            v != 0 && v != one
        });
        let (lanes, rest) = row.as_chunks_mut::<64>();
        for (lane_idx, dlane) in lanes.iter_mut().enumerate() {
            let pos = lane_idx * 64;
            let mut acc = if OVERWRITE {
                _mm512_setzero_si512()
            } else if all_nontrivial {
                _mm512_and_si512(_mm512_loadu_si512(&*dlane), mask_v)
            } else {
                _mm512_loadu_si512(&*dlane)
            };
            if all_nontrivial {
                for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
                    let s_arr: &[u8; 64] = src[pos..pos + 64].try_into().expect("validated lane");
                    let tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(
                        &mul_16[usize::from(coeffs[row_index])],
                    ));
                    let x = _mm512_and_si512(_mm512_loadu_si512(s_arr), mask_v);
                    acc = _mm512_xor_si512(acc, _mm512_shuffle_epi8(tbl, x));
                }
            } else {
                for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
                    let c = coeffs[row_index];
                    if c == 0 {
                        continue;
                    }
                    let s_arr: &[u8; 64] = src[pos..pos + 64].try_into().expect("validated lane");
                    let xr = _mm512_loadu_si512(s_arr);
                    if c == one {
                        acc = _mm512_xor_si512(acc, xr);
                    } else {
                        let tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(&mul_16[usize::from(c)]));
                        let x = _mm512_and_si512(xr, mask_v);
                        acc = _mm512_xor_si512(
                            _mm512_and_si512(acc, mask_v),
                            _mm512_shuffle_epi8(tbl, x),
                        );
                    }
                }
            }
            _mm512_storeu_si512(dlane, acc);
        }
        if !rest.is_empty() {
            let tail_start = lanes.len() * 64;
            matrix_row_avx2::<OVERWRITE>(
                rest, row_index, coeff_rows, srcs, tail_start, mul_16, mask, one,
            );
        }
    }
}

/// `rows[j] += sum_t coeff_rows[t][j] * srcs[t]` over 64-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_add_matrix_avx512(
    _token: archmage::X64V4xToken,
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
        "mul_add_matrix_avx512",
        rows.len(),
        row_len,
        nrows,
        coeff_rows,
        srcs,
    );
    matrix_avx512_body::<false>(rows, row_len, nrows, coeff_rows, srcs, mul_16, mask, one);
}

/// `rows[j] = sum_t coeff_rows[t][j] * srcs[t]` over 64-byte lanes.
///
/// # Panics
/// Panics on mismatched lengths or insufficient `rows` capacity.
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub fn mul_into_matrix_avx512(
    _token: archmage::X64V4xToken,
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
        "mul_into_matrix_avx512",
        rows.len(),
        row_len,
        nrows,
        coeff_rows,
        srcs,
    );
    matrix_avx512_body::<true>(rows, row_len, nrows, coeff_rows, srcs, mul_16, mask, one);
}
