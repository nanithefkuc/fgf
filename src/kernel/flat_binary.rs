//! Flat binary rows at degrees two through sixty-four.
//!
//! Degrees two, three, and four (`GF(4)`, `GF(8)`, `GF(16)`) dispatch through
//! the single-table `PSHUFB` kernels in `x86::small_binary` (AVX-512, AVX2,
//! SSSE3) and fall back to the promoted `SmallBinaryTables` LUT loops on
//! scalar targets; every padding bit above `mask = (1 << N) - 1` is masked
//! before lookup, and accumulating nontrivial terms mask destination bytes
//! while `0` and `one` preserve raw-byte semantics.
//!
//! Every flat row outside degrees two, three, four, and eight shares one
//! portable dispatch: the row's raw word is the little-endian coordinate
//! storage, so addition is the field-independent byte XOR, and scaling
//! decodes, multiplies, and encodes through the field's own scalar
//! arithmetic. Degree eight keeps its own module because the split-nibble
//! and GFNI strategies apply to its one-byte lanes; degree one carries no
//! byte buffer.

use crate::field::binary::BinaryRepr;
use crate::field::binary::small::{SmallBinaryTables, SmallTables2, SmallTables3, SmallTables4};
use crate::field::dispatch::{KernelDispatch, RawDispatch};
use crate::field::{Elem, FieldBuffer, FiniteField};
use crate::kernel::{Backend, scalar};

/// `dst[i] = (dst[i] & mask) ^ tbl[src[i] & mask]`.
#[inline]
pub(crate) fn mul_add_lut(dst: &mut [u8], tbl: &[u8; 16], mask: u8, src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (*d & mask) ^ tbl[(s & mask) as usize];
    }
}

/// `dst[i] = tbl[dst[i] & mask]`.
#[inline]
pub(crate) fn mul_assign_lut(dst: &mut [u8], tbl: &[u8; 16], mask: u8) {
    for d in dst.iter_mut() {
        *d = tbl[(*d & mask) as usize];
    }
}

/// `dst[i] = tbl[src[i] & mask]`.
#[inline]
pub(crate) fn mul_into_lut(dst: &mut [u8], tbl: &[u8; 16], mask: u8, src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = tbl[(s & mask) as usize];
    }
}

/// Elementwise product using the scalar LUT (flat 16-entry table for GF(4)).
#[inline]
pub(crate) fn mul_elementwise_lut<const ORDER: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if ORDER == 4 {
        let flat = &tables.mul_flat_16;
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            *d = flat[((x & 3) | ((y & 3) << 2)) as usize];
        }
    } else {
        let mask = tables.mask;
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            *d = tables.mul[(x & mask) as usize][(y & mask) as usize];
        }
    }
}

/// In-place elementwise product using the scalar LUT.
#[inline]
pub(crate) fn mul_elementwise_assign_lut<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if ORDER == 4 {
        let flat = &tables.mul_flat_16;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = flat[((*d & 3) | ((s & 3) << 2)) as usize];
        }
    } else {
        let mask = tables.mask;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = tables.mul[(*d & mask) as usize][(s & mask) as usize];
        }
    }
}

/// Elementwise total division (`x / 0 == 0`) using the scalar LUT.
#[inline]
pub(crate) fn div_elementwise_lut<const ORDER: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if ORDER == 4 {
        let flat = &tables.div_flat_16;
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            *d = flat[((x & 3) | ((y & 3) << 2)) as usize];
        }
    } else {
        let mask = tables.mask;
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            let inv_y = tables.inv[(y & mask) as usize] as usize;
            *d = tables.mul[(x & mask) as usize][inv_y];
        }
    }
}

/// In-place elementwise total division (`x / 0 == 0`) using the scalar LUT.
#[inline]
pub(crate) fn div_elementwise_assign_lut<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if ORDER == 4 {
        let flat = &tables.div_flat_16;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = flat[((*d & 3) | ((s & 3) << 2)) as usize];
        }
    } else {
        let mask = tables.mask;
        for (d, &s) in dst.iter_mut().zip(src) {
            let inv_s = tables.inv[(s & mask) as usize] as usize;
            *d = tables.mul[(*d & mask) as usize][inv_s];
        }
    }
}

/// Inner product using the scalar LUT.
#[inline]
pub(crate) fn dot_product_lut<const ORDER: usize>(
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) -> u8 {
    let mask = tables.mask;
    let mut acc = 0u8;
    for (&x, &y) in a.iter().zip(b) {
        acc ^= tables.mul[(x & mask) as usize][(y & mask) as usize];
    }
    acc
}

/// Scalar scatter row preserving exact `0` and `one` raw-byte semantics.
#[inline]
pub(crate) fn scatter_row_lut<const OVERWRITE: bool>(
    row: &mut [u8],
    coeff: u8,
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    if coeff == 0 {
        if OVERWRITE {
            row.fill(0);
        }
        return;
    }
    if coeff == one {
        if OVERWRITE {
            row.copy_from_slice(src);
        } else {
            crate::kernel::xor(row, src);
        }
        return;
    }
    let tbl = &mul_16[usize::from(coeff)];
    if OVERWRITE {
        mul_into_lut(row, tbl, mask, src);
    } else {
        mul_add_lut(row, tbl, mask, src);
    }
}

/// Scalar gather preserving exact `0` and `one` raw-byte semantics in term
/// order.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_lut<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    start: usize,
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    if OVERWRITE {
        dst.fill(0);
    }
    for (&coeff, &src) in coeffs.iter().zip(srcs) {
        if coeff == 0 {
            continue;
        }
        let s = &src[start..start + dst.len()];
        if coeff == one {
            for (d, &x) in dst.iter_mut().zip(s) {
                *d ^= x;
            }
        } else {
            mul_add_lut(dst, &mul_16[usize::from(coeff)], mask, s);
        }
    }
}

/// Scalar matrix row preserving exact `0` and `one` raw-byte semantics in term
/// order.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn matrix_row_lut<const OVERWRITE: bool>(
    dst: &mut [u8],
    row_index: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    start: usize,
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    if OVERWRITE {
        dst.fill(0);
    }
    for (&coeffs, &src) in coeff_rows.iter().zip(srcs) {
        let coeff = coeffs[row_index];
        if coeff == 0 {
            continue;
        }
        let s = &src[start..start + dst.len()];
        if coeff == one {
            for (d, &x) in dst.iter_mut().zip(s) {
                *d ^= x;
            }
        } else {
            mul_add_lut(dst, &mul_16[usize::from(coeff)], mask, s);
        }
    }
}

fn small_mul_add<const ORDER: usize>(
    dst: &mut [u8],
    coeff: u8,
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if coeff == 0 {
        return;
    }
    if coeff == tables.one {
        crate::kernel::xor(dst, src);
        return;
    }
    let tbl = &tables.mul_16[usize::from(coeff)];
    let mask = tables.mask;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::mul_add_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                tbl,
                mask,
                src,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::mul_add_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                tbl,
                mask,
                src,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::mul_add_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                tbl,
                mask,
                src,
            );
            return;
        }
    }
    mul_add_lut(dst, tbl, mask, src);
}

fn small_mul_into<const ORDER: usize>(
    dst: &mut [u8],
    coeff: u8,
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == tables.one {
        dst.copy_from_slice(src);
        return;
    }
    let tbl = &tables.mul_16[usize::from(coeff)];
    let mask = tables.mask;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::mul_into_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                tbl,
                mask,
                src,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::mul_into_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                tbl,
                mask,
                src,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::mul_into_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                tbl,
                mask,
                src,
            );
            return;
        }
    }
    mul_into_lut(dst, tbl, mask, src);
}

fn small_mul_assign<const ORDER: usize>(
    dst: &mut [u8],
    coeff: u8,
    tables: &SmallBinaryTables<ORDER>,
) {
    if coeff == tables.one {
        return;
    }
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    let tbl = &tables.mul_16[usize::from(coeff)];
    let mask = tables.mask;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::mul_assign_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                tbl,
                mask,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::mul_assign_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                tbl,
                mask,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::mul_assign_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                tbl,
                mask,
            );
            return;
        }
    }
    mul_assign_lut(dst, tbl, mask);
}

fn small_mul_elementwise<const ORDER: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::mul_elementwise_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                a,
                b,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::mul_elementwise_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                a,
                b,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::mul_elementwise_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                a,
                b,
                tables,
            );
            return;
        }
    }
    mul_elementwise_lut(dst, a, b, tables);
}

fn small_mul_elementwise_assign<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::mul_elementwise_assign_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                src,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::mul_elementwise_assign_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                src,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::mul_elementwise_assign_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                src,
                tables,
            );
            return;
        }
    }
    mul_elementwise_assign_lut(dst, src, tables);
}

fn small_inv_into<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    let inv_16 = &tables.inv_16;
    let mask = tables.mask;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::inv_into_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                src,
                inv_16,
                mask,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::inv_into_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                src,
                inv_16,
                mask,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::inv_into_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                src,
                inv_16,
                mask,
            );
            return;
        }
    }
    mul_into_lut(dst, inv_16, mask, src);
}

fn small_inv_assign<const ORDER: usize>(dst: &mut [u8], tables: &SmallBinaryTables<ORDER>) {
    let inv_16 = &tables.inv_16;
    let mask = tables.mask;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::inv_assign_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                inv_16,
                mask,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::inv_assign_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                inv_16,
                mask,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::inv_assign_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                inv_16,
                mask,
            );
            return;
        }
    }
    mul_assign_lut(dst, inv_16, mask);
}

fn small_div_elementwise_into<const ORDER: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::div_elementwise_into_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                a,
                b,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::div_elementwise_into_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                a,
                b,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::div_elementwise_into_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                a,
                b,
                tables,
            );
            return;
        }
    }
    div_elementwise_lut(dst, a, b, tables);
}

fn small_div_elementwise_assign<const ORDER: usize>(
    dst: &mut [u8],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            crate::kernel::x86::small_binary::div_elementwise_assign_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                src,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            crate::kernel::x86::small_binary::div_elementwise_assign_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                src,
                tables,
            );
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            crate::kernel::x86::small_binary::div_elementwise_assign_ssse3(
                crate::kernel::x86_v2_token(),
                dst,
                src,
                tables,
            );
            return;
        }
    }
    div_elementwise_assign_lut(dst, src, tables);
}

fn small_dot_product<const ORDER: usize>(
    a: &[u8],
    b: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) -> u8 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            return crate::kernel::x86::small_binary::dot_product_avx512(
                crate::kernel::x86_v4x_token(),
                a,
                b,
                tables,
            );
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            return crate::kernel::x86::small_binary::dot_product_avx2(
                crate::kernel::x86_v3_token(),
                a,
                b,
                tables,
            );
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            return crate::kernel::x86::small_binary::dot_product_ssse3(
                crate::kernel::x86_v2_token(),
                a,
                b,
                tables,
            );
        }
    }
    dot_product_lut(a, b, tables)
}

fn small_scatter<F: FieldBuffer<Raw = u8>, const OVERWRITE: bool, const ORDER: usize>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[Elem<F>],
    src: &[u8],
    tables: &SmallBinaryTables<ORDER>,
) {
    const ROW_CHUNK: usize = 16;
    if row_len == 0 || coeffs.is_empty() {
        return;
    }
    let mut rem = &mut rows[..coeffs.len() * row_len];
    let mut raw = [0u8; ROW_CHUNK];
    for chunk in coeffs.chunks(ROW_CHUNK) {
        let count = chunk.len();
        let (group, rest) = rem.split_at_mut(count * row_len);
        for (slot, &coeff) in raw[..count].iter_mut().zip(chunk) {
            *slot = coeff.to_raw();
        }
        small_scatter_raw::<OVERWRITE>(
            group,
            row_len,
            &raw[..count],
            &tables.mul_16,
            tables.mask,
            tables.one,
            src,
        );
        rem = rest;
    }
}

fn small_scatter_raw<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[u8],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
    src: &[u8],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_scatter_avx512(
                    crate::kernel::x86_v4x_token(),
                    rows,
                    row_len,
                    coeffs,
                    mul_16,
                    mask,
                    one,
                    src,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_scatter_avx512(
                    crate::kernel::x86_v4x_token(),
                    rows,
                    row_len,
                    coeffs,
                    mul_16,
                    mask,
                    one,
                    src,
                );
            }
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_scatter_avx2(
                    crate::kernel::x86_v3_token(),
                    rows,
                    row_len,
                    coeffs,
                    mul_16,
                    mask,
                    one,
                    src,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_scatter_avx2(
                    crate::kernel::x86_v3_token(),
                    rows,
                    row_len,
                    coeffs,
                    mul_16,
                    mask,
                    one,
                    src,
                );
            }
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_scatter_ssse3(
                    crate::kernel::x86_v2_token(),
                    rows,
                    row_len,
                    coeffs,
                    mul_16,
                    mask,
                    one,
                    src,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_scatter_ssse3(
                    crate::kernel::x86_v2_token(),
                    rows,
                    row_len,
                    coeffs,
                    mul_16,
                    mask,
                    one,
                    src,
                );
            }
            return;
        }
    }
    for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
        scatter_row_lut::<OVERWRITE>(row, coeff, mul_16, mask, one, src);
    }
}

fn small_gather<F: FieldBuffer<Raw = u8>, const OVERWRITE: bool, const ORDER: usize>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    srcs: &[&[u8]],
    tables: &SmallBinaryTables<ORDER>,
) {
    const TERM_CHUNK: usize = 16;
    if dst.is_empty() {
        return;
    }
    if srcs.is_empty() || coeffs.is_empty() {
        if OVERWRITE {
            dst.fill(0);
        }
        return;
    }
    let mut raw = [0u8; TERM_CHUNK];
    let mut start = 0usize;
    while start < coeffs.len() {
        let end = (start + TERM_CHUNK).min(coeffs.len());
        let count = end - start;
        for (slot, &coeff) in raw[..count].iter_mut().zip(&coeffs[start..end]) {
            *slot = coeff.to_raw();
        }
        if OVERWRITE && start == 0 {
            small_gather_raw::<true>(
                dst,
                &raw[..count],
                &srcs[start..end],
                &tables.mul_16,
                tables.mask,
                tables.one,
            );
        } else {
            small_gather_raw::<false>(
                dst,
                &raw[..count],
                &srcs[start..end],
                &tables.mul_16,
                tables.mask,
                tables.one,
            );
        }
        start = end;
    }
}

fn small_gather_raw<const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: &[u8],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_gather_avx512(
                    crate::kernel::x86_v4x_token(),
                    dst,
                    coeffs,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_gather_avx512(
                    crate::kernel::x86_v4x_token(),
                    dst,
                    coeffs,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            }
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_gather_avx2(
                    crate::kernel::x86_v3_token(),
                    dst,
                    coeffs,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_gather_avx2(
                    crate::kernel::x86_v3_token(),
                    dst,
                    coeffs,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            }
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_gather_ssse3(
                    crate::kernel::x86_v2_token(),
                    dst,
                    coeffs,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_gather_ssse3(
                    crate::kernel::x86_v2_token(),
                    dst,
                    coeffs,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            }
            return;
        }
    }
    gather_lut::<OVERWRITE>(dst, coeffs, srcs, 0, mul_16, mask, one);
}

fn small_matrix<F: FieldBuffer<Raw = u8>, const OVERWRITE: bool, const ORDER: usize>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[Elem<F>], &[u8])],
    tables: &SmallBinaryTables<ORDER>,
) {
    const ROW_GROUP: usize = 4;
    const TERM_CHUNK: usize = 16;
    if nrows == 0 || row_len == 0 {
        return;
    }
    let used = nrows * row_len;
    if terms.is_empty() {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let mut rem = &mut rows[..used];
    let mut r0 = 0usize;
    while r0 < nrows {
        let count = (nrows - r0).min(ROW_GROUP);
        let (group, rest) = rem.split_at_mut(count * row_len);
        let mut t0 = 0usize;
        while t0 < terms.len() {
            let tcount = (terms.len() - t0).min(TERM_CHUNK);
            let mut coeff_buf = [[0u8; ROW_GROUP]; TERM_CHUNK];
            let mut src_buf: [&[u8]; TERM_CHUNK] = [&[]; TERM_CHUNK];
            for (t, &(coeffs, src)) in terms[t0..t0 + tcount].iter().enumerate() {
                for (slot, &coeff) in coeff_buf[t][..count]
                    .iter_mut()
                    .zip(&coeffs[r0..r0 + count])
                {
                    *slot = coeff.to_raw();
                }
                src_buf[t] = src;
            }
            let mut coeff_slices: [&[u8]; TERM_CHUNK] = [&[]; TERM_CHUNK];
            for (slot, buf) in coeff_slices[..tcount].iter_mut().zip(&coeff_buf[..tcount]) {
                *slot = &buf[..count];
            }
            if OVERWRITE && t0 == 0 {
                small_matrix_raw::<true>(
                    group,
                    row_len,
                    count,
                    &coeff_slices[..tcount],
                    &src_buf[..tcount],
                    &tables.mul_16,
                    tables.mask,
                    tables.one,
                );
            } else {
                small_matrix_raw::<false>(
                    group,
                    row_len,
                    count,
                    &coeff_slices[..tcount],
                    &src_buf[..tcount],
                    &tables.mul_16,
                    tables.mask,
                    tables.one,
                );
            }
            t0 += tcount;
        }
        rem = rest;
        r0 += count;
    }
}

#[allow(clippy::too_many_arguments)]
fn small_matrix_raw<const OVERWRITE: bool>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    coeff_rows: &[&[u8]],
    srcs: &[&[u8]],
    mul_16: &[[u8; 16]],
    mask: u8,
    one: u8,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let strategy = crate::kernel::small_binary_strategy();
        #[cfg(feature = "simd512")]
        if strategy == crate::kernel::SmallBinaryStrategy::Avx512 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_matrix_avx512(
                    crate::kernel::x86_v4x_token(),
                    rows,
                    row_len,
                    nrows,
                    coeff_rows,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_matrix_avx512(
                    crate::kernel::x86_v4x_token(),
                    rows,
                    row_len,
                    nrows,
                    coeff_rows,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            }
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Avx2 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_matrix_avx2(
                    crate::kernel::x86_v3_token(),
                    rows,
                    row_len,
                    nrows,
                    coeff_rows,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_matrix_avx2(
                    crate::kernel::x86_v3_token(),
                    rows,
                    row_len,
                    nrows,
                    coeff_rows,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            }
            return;
        }
        if strategy == crate::kernel::SmallBinaryStrategy::Ssse3 {
            if OVERWRITE {
                crate::kernel::x86::small_binary::mul_into_matrix_ssse3(
                    crate::kernel::x86_v2_token(),
                    rows,
                    row_len,
                    nrows,
                    coeff_rows,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            } else {
                crate::kernel::x86::small_binary::mul_add_matrix_ssse3(
                    crate::kernel::x86_v2_token(),
                    rows,
                    row_len,
                    nrows,
                    coeff_rows,
                    srcs,
                    mul_16,
                    mask,
                    one,
                );
            }
            return;
        }
    }
    for (row_index, row) in rows[..nrows * row_len]
        .chunks_exact_mut(row_len)
        .enumerate()
    {
        matrix_row_lut::<OVERWRITE>(row, row_index, coeff_rows, srcs, 0, mul_16, mask, one);
    }
}

/// Emit the SIMD-dispatched `KernelDispatch` for `GF(4)`, `GF(8)`, and
/// `GF(16)`.
macro_rules! small_binary_dispatch {
    ($n:literal, $order:literal, $tables:ident) => {
        impl<R: BinaryRepr<$n>> KernelDispatch for FiniteField<2, $n, R> {
            type Prepared = Elem<Self>;

            fallback_entries!(
                row: add_assign_rows, sub_assign_rows, sub_into,
                mul_add_scatter_with, mul_add_gather_with, mul_into_gather_with,
                mul_add_matrix_at_rows, mul_add_matrix_at, mul_into_matrix_at,
                mul_add_scatter_plan, mul_add_gather_plan, mul_into_gather_plan,
                mul_add_matrix_plan, mul_into_matrix_plan, mul_add_matrix_at_plan,
                mul_into_matrix_at_plan, add_assign_scalar, sub_assign_scalar,
                is_zero, is_equal, canonicalize_assign, butterfly_dit_stage,
                butterfly_dit_stage_with,
            );

            #[inline]
            fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
                coeff
            }

            #[inline]
            fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
                *prepared
            }

            #[inline]
            fn backend(_proof: RawDispatch) -> Backend {
                crate::kernel::small_binary_strategy().report()
            }

            #[inline]
            fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::bytes::xor_validated(dst, src);
            }

            #[inline]
            fn add_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn add_gather_slices(_proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
                crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
            }

            #[inline]
            fn sub_gather_slices(_proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
                crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
            }

            #[inline]
            fn sub_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::bytes::xor_validated(dst, src);
            }

            #[inline]
            fn mul_add(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                small_mul_add::<$order>(dst, coeff.to_raw(), src, $tables::<R>::TABLES);
            }

            #[inline]
            fn mul_into(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                small_mul_into::<$order>(dst, coeff.to_raw(), src, $tables::<R>::TABLES);
            }

            #[inline]
            fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
                small_mul_assign::<$order>(dst, coeff.to_raw(), $tables::<R>::TABLES);
            }

            #[inline]
            fn mul_add_scatter(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &[Elem<Self>],
                src: &[u8],
            ) {
                small_scatter::<Self, false, $order>(
                    rows,
                    row_len,
                    coeffs,
                    src,
                    $tables::<R>::TABLES,
                );
            }

            #[inline]
            fn mul_into_scatter(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &[Elem<Self>],
                src: &[u8],
            ) {
                small_scatter::<Self, true, $order>(
                    rows,
                    row_len,
                    coeffs,
                    src,
                    $tables::<R>::TABLES,
                );
            }

            #[inline]
            fn mul_add_gather(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &[Elem<Self>],
                srcs: &[&[u8]],
            ) {
                small_gather::<Self, false, $order>(dst, coeffs, srcs, $tables::<R>::TABLES);
            }

            #[inline]
            fn mul_into_gather(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &[Elem<Self>],
                srcs: &[&[u8]],
            ) {
                small_gather::<Self, true, $order>(dst, coeffs, srcs, $tables::<R>::TABLES);
            }

            #[inline]
            fn mul_add_matrix(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                nrows: usize,
                terms: &[(&[Elem<Self>], &[u8])],
            ) {
                small_matrix::<Self, false, $order>(
                    rows,
                    row_len,
                    nrows,
                    terms,
                    $tables::<R>::TABLES,
                );
            }

            #[inline]
            fn mul_into_matrix(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                nrows: usize,
                terms: &[(&[Elem<Self>], &[u8])],
            ) {
                small_matrix::<Self, true, $order>(
                    rows,
                    row_len,
                    nrows,
                    terms,
                    $tables::<R>::TABLES,
                );
            }

            #[inline]
            fn mul_elementwise(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                small_mul_elementwise::<$order>(dst, a, b, $tables::<R>::TABLES);
            }

            #[inline]
            fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                small_mul_elementwise_assign::<$order>(dst, src, $tables::<R>::TABLES);
            }

            #[inline]
            fn inv_into(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                small_inv_into::<$order>(dst, src, $tables::<R>::TABLES);
            }

            #[inline]
            fn inv_assign(_proof: RawDispatch, dst: &mut [u8]) {
                small_inv_assign::<$order>(dst, $tables::<R>::TABLES);
            }

            #[inline]
            fn div_elementwise_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                small_div_elementwise_into::<$order>(dst, a, b, $tables::<R>::TABLES);
            }

            #[inline]
            fn div_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                small_div_elementwise_assign::<$order>(dst, src, $tables::<R>::TABLES);
            }

            #[inline]
            fn dot_product(_proof: RawDispatch, a: &[u8], b: &[u8]) -> Elem<Self> {
                Elem::<Self>::from_raw(small_dot_product::<$order>(a, b, $tables::<R>::TABLES))
            }
        }
    };
}

/// Emit the portable dispatch of one flat degree outside `{2, 3, 4, 8}`.
macro_rules! flat_dispatch {
    ($n:literal) => {
        impl<R: BinaryRepr<$n>> KernelDispatch for FiniteField<2, $n, R> {
            type Prepared = Elem<Self>;

            fallback_defaults!(
                row: mul_into_gather, mul_into_matrix, mul_add_matrix_at, mul_into_matrix_at,
                mul_add_scatter_plan, mul_add_gather_plan, mul_into_gather_plan,
                mul_add_matrix_plan, mul_into_matrix_plan, mul_add_matrix_at_plan,
                mul_into_matrix_at_plan, add_assign_scalar, sub_assign_scalar,
                is_zero, is_equal, canonicalize_assign, butterfly_dit_stage,
                butterfly_dit_stage_with, dot_product,
            );

            #[inline]
            fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
                coeff
            }

            #[inline]
            fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
                *prepared
            }

            #[inline]
            fn backend(_proof: RawDispatch) -> Backend {
                Backend::Scalar
            }

            #[inline]
            fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::bytes::xor_validated(dst, src);
            }

            #[inline]
            fn add_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn add_gather_slices(_proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
                crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
            }

            #[inline]
            fn sub_gather_slices(_proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
                crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
            }

            #[inline]
            fn sub_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::bytes::xor_validated(dst, src);
            }

            #[inline]
            fn mul_add(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                scalar::mul_add::<Self>(dst, *coeff, src);
            }

            #[inline]
            fn mul_into(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                if coeff.is_zero() {
                    dst.fill(0);
                    return;
                }
                if coeff.is_one() {
                    dst.copy_from_slice(src);
                    return;
                }
                for (d, s) in dst
                    .chunks_exact_mut(Self::BYTES)
                    .zip(src.chunks_exact(Self::BYTES))
                {
                    Self::encode(d, Self::decode(s).mul(*coeff));
                }
            }

            #[inline]
            fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
                scalar::mul_assign::<Self>(dst, *coeff);
            }

            #[inline]
            fn mul_add_scatter(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &[Elem<Self>],
                src: &[u8],
            ) {
                scalar::mul_add_scatter::<Self>(rows, row_len, coeffs, src);
            }

            #[inline]
            fn mul_add_gather(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &[Elem<Self>],
                srcs: &[&[u8]],
            ) {
                scalar::mul_add_gather::<Self>(dst, coeffs, srcs);
            }

            #[inline]
            fn mul_add_matrix(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                nrows: usize,
                terms: &[(&[Elem<Self>], &[u8])],
            ) {
                scalar::mul_add_matrix::<Self>(rows, row_len, nrows, terms);
            }

            #[inline]
            fn mul_elementwise(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                scalar::mul_elementwise::<Self>(dst, a, b);
            }

            #[inline]
            fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                scalar::mul_elementwise_assign::<Self>(dst, src);
            }
        }
    };
}

small_binary_dispatch!(2, 4, SmallTables2);
small_binary_dispatch!(3, 8, SmallTables3);
small_binary_dispatch!(4, 16, SmallTables4);
flat_dispatch!(5);
flat_dispatch!(6);
flat_dispatch!(7);
flat_dispatch!(9);
flat_dispatch!(10);
flat_dispatch!(11);
flat_dispatch!(12);
flat_dispatch!(13);
flat_dispatch!(14);
flat_dispatch!(15);
flat_dispatch!(16);
flat_dispatch!(17);
flat_dispatch!(18);
flat_dispatch!(19);
flat_dispatch!(20);
flat_dispatch!(21);
flat_dispatch!(22);
flat_dispatch!(23);
flat_dispatch!(24);
flat_dispatch!(25);
flat_dispatch!(26);
flat_dispatch!(27);
flat_dispatch!(28);
flat_dispatch!(29);
flat_dispatch!(30);
flat_dispatch!(31);
flat_dispatch!(32);
flat_dispatch!(33);
flat_dispatch!(34);
flat_dispatch!(35);
flat_dispatch!(36);
flat_dispatch!(37);
flat_dispatch!(38);
flat_dispatch!(39);
flat_dispatch!(40);
flat_dispatch!(41);
flat_dispatch!(42);
flat_dispatch!(43);
flat_dispatch!(44);
flat_dispatch!(45);
flat_dispatch!(46);
flat_dispatch!(47);
flat_dispatch!(48);
flat_dispatch!(49);
flat_dispatch!(50);
flat_dispatch!(51);
flat_dispatch!(52);
flat_dispatch!(53);
flat_dispatch!(54);
flat_dispatch!(55);
flat_dispatch!(56);
flat_dispatch!(57);
flat_dispatch!(58);
flat_dispatch!(59);
flat_dispatch!(60);
flat_dispatch!(61);
flat_dispatch!(62);
flat_dispatch!(63);
flat_dispatch!(64);
