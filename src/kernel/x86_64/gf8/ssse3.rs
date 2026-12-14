//! SSSE3 GF(2^8) kernels over 16-byte lanes, on the nibble-shuffle multiply.
//!
//! Every public entry takes an [`archmage::X64V2Token`].

use super::super::{
    check_butterfly_pair, check_butterfly_rows, check_gather, check_scattered_offsets, nt_split,
    radix2_dir_to_butterfly, store_sse2,
};
use super::{
    Coeffs, Prepared, mul_add_nibble, mul_assign_nibble, mul_into_nibble, tail_butterfly_nibble,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::NibbleTable;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `dst ^= coeff * src` by nibble shuffle over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    let (lo, hi) = table.halves();
    let lo_tbl = _mm_loadu_si128(lo);
    let hi_tbl = _mm_loadu_si128(hi);
    let mask = _mm_set1_epi8(0x0f);
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_rest) = src.as_chunks::<16>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm_loadu_si128(slane);
        let d = _mm_loadu_si128(dlane);
        let lo = _mm_shuffle_epi8(lo_tbl, _mm_and_si128(x, mask));
        let hi = _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(x), mask));
        let product = _mm_xor_si128(lo, hi);
        _mm_storeu_si128(dlane, _mm_xor_si128(d, product));
    }

    mul_add_nibble(dst_rest, table, src_rest);
}

/// `dst = coeff * dst` by nibble shuffle over 16-byte lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_ssse3(_token: archmage::X64V2Token, dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    let lo_tbl = _mm_loadu_si128(lo);
    let hi_tbl = _mm_loadu_si128(hi);
    let mask = _mm_set1_epi8(0x0f);
    let (lanes, rest) = dst.as_chunks_mut::<16>();
    for lane in lanes {
        let x = _mm_loadu_si128(&*lane);
        let lo = _mm_shuffle_epi8(lo_tbl, _mm_and_si128(x, mask));
        let hi = _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(x), mask));
        _mm_storeu_si128(lane, _mm_xor_si128(lo, hi));
    }

    mul_assign_nibble(rest, table);
}

/// `dst = coeff * src` by nibble shuffle over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_ssse3(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    match nt_split(dst, 1) {
        Some(peel) => {
            let (head, body) = dst.split_at_mut(peel);
            let (src_head, src_body) = src.split_at(peel);
            mul_into_ssse3_impl::<false>(head, table, src_head);
            mul_into_ssse3_impl::<true>(body, table, src_body);
            _mm_sfence();
        }
        None => mul_into_ssse3_impl::<false>(dst, table, src),
    }
}

/// Fused nibble-shuffle body over equal-length slices, 16-byte lanes with `NT`-selected stores.
#[archmage::rite(v2, import_intrinsics)]
#[allow(unsafe_code)]
pub(super) fn mul_into_ssse3_impl<const NT: bool>(
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    let (lo, hi) = table.halves();
    let lo_tbl = _mm_loadu_si128(lo);
    let hi_tbl = _mm_loadu_si128(hi);
    let mask = _mm_set1_epi8(0x0f);
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_rest) = src.as_chunks::<16>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm_loadu_si128(slane);
        let lo = _mm_shuffle_epi8(lo_tbl, _mm_and_si128(x, mask));
        let hi = _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(x), mask));
        let product = _mm_xor_si128(lo, hi);
        if NT {
            // SAFETY:
            // NON-TEMPORAL STORE
            // SINCE: the entry selected `NT` only after `nt_split` peeled the
            //        destination to a 32-byte boundary, so every 16-byte lane
            //        of the peeled body starts on that boundary's grid.
            // THUS: the streaming store writes a 16-byte-aligned destination
            //       window that lies wholly inside `dst`.
            unsafe {
                store_sse2::<true>(dlane.as_mut_ptr(), product);
            }
        } else {
            _mm_storeu_si128(dlane, product);
        }
    }

    mul_into_nibble(dst_rest, table, src_rest);
}

/// One source into many rows using one SSSE3 source load per tile.
///
/// # Panics
/// Panics unless `src.len() == row_len` and `rows` holds `coeffs.count()` rows of `row_len` bytes.
#[allow(clippy::used_underscore_binding)]
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_scatter_ssse3(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    assert_eq!(row_len, src.len());
    assert!(
        coeffs
            .count()
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_add_scatter_ssse3: rows buffer does not hold {} rows of {row_len} bytes",
        coeffs.count()
    );
    if row_len == 0 {
        return;
    }
    let vector_len = row_len & !15;
    let base = rows.as_mut_ptr();
    let mask = _mm_set1_epi8(0x0f);
    for group in (0..coeffs.count()).step_by(4) {
        let count = (coeffs.count() - group).min(4);
        let mut lo = [_mm_setzero_si128(); 4];
        let mut hi = [_mm_setzero_si128(); 4];
        for slot in 0..count {
            let table = coeffs.table(group + slot);
            lo[slot] = _mm_loadu_si128(&table.lo);
            hi[slot] = _mm_loadu_si128(&table.hi);
        }
        let (src_lanes, src_tail) = src.as_chunks::<16>();
        for (l, slane) in src_lanes.iter().enumerate() {
            let offset = l * 16;
            let x = _mm_loadu_si128(slane);
            let indices_lo = _mm_and_si128(x, mask);
            let indices_hi = _mm_and_si128(_mm_srli_epi16::<4>(x), mask);
            for slot in 0..count {
                let product = _mm_xor_si128(
                    _mm_shuffle_epi8(lo[slot], indices_lo),
                    _mm_shuffle_epi8(hi[slot], indices_hi),
                );
                // SAFETY:
                // MEMORY VALIDITY
                // SINCE: `(group + slot) * row_len + offset + 16 <= coeffs.count() * row_len <= rows.len()`,
                //        and `offset + 16 <= vector_len <= row_len == src.len()`.
                // THUS: load and store stay inside the selected row window.
                //
                // ALIASING
                // SINCE: distinct slots address rows `row_len` apart in one region.
                // THUS: no store conflicts with another live row window.
                unsafe {
                    let ptr = base.add((group + slot) * row_len + offset);
                    core::arch::x86_64::_mm_storeu_si128(
                        ptr.cast(),
                        _mm_xor_si128(core::arch::x86_64::_mm_loadu_si128(ptr.cast()), product),
                    );
                }
            }
        }
        for slot in 0..count {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `vector_len <= row_len` and `(group + slot + 1) * row_len <= rows.len()`.
            // THUS: the tail slice lies wholly within its originating row.
            //
            // ALIASING
            // SINCE: rows are `row_len` apart and only one tail borrow is live at a time.
            // THUS: the mutable borrow conflicts with no live row window.
            let tail = unsafe {
                core::slice::from_raw_parts_mut(
                    base.add((group + slot) * row_len + vector_len),
                    row_len - vector_len,
                )
            };
            mul_add_nibble(tail, coeffs.table(group + slot), src_tail);
        }
    }
}

/// Shared contiguous/scattered matrix walk over up to 4 rows at a time on SSSE3.
#[allow(unsafe_code)]
#[archmage::rite(v2, import_intrinsics)]
fn matrix_ssse3_impl<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    base: *mut u8,
    row_offsets: impl Fn(usize) -> usize,
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    if row_len == 0 || nrows == 0 {
        return;
    }
    let vector_len = row_len & !15;
    let mask = _mm_set1_epi8(0x0f);
    let mut group = 0;
    while group < nrows {
        let count = (nrows - group).min(4);
        let mut ptrs = [core::ptr::null_mut::<u8>(); 4];
        for (slot, dst_ptr) in ptrs.iter_mut().take(count).enumerate() {
            // SAFETY: caller asserted every `row_offsets(row) + row_len <= buf.len()` and disjoint.
            *dst_ptr = unsafe { base.add(row_offsets(group + slot)) };
        }
        let mut offset = 0;
        while offset < vector_len {
            let mut acc = [_mm_setzero_si128(); 4];
            if !OVERWRITE {
                // SAFETY: `offset + 16 <= vector_len <= row_len`, each `ptrs[slot]` spans `row_len`.
                unsafe {
                    for (slot, value) in acc.iter_mut().take(count).enumerate() {
                        *value = core::arch::x86_64::_mm_loadu_si128(ptrs[slot].add(offset).cast());
                    }
                }
            }
            for term in 0..terms.len() {
                let src = terms.source(term);
                // SAFETY: caller asserted `src.len() == row_len` and `offset + 16 <= vector_len`.
                let x =
                    unsafe { core::arch::x86_64::_mm_loadu_si128(src.as_ptr().add(offset).cast()) };
                let idx_lo = _mm_and_si128(x, mask);
                let idx_hi = _mm_and_si128(_mm_srli_epi16::<4>(x), mask);
                for (slot, value) in acc.iter_mut().take(count).enumerate() {
                    let table = terms.coefficient(term, group + slot).table;
                    let lo = _mm_loadu_si128(&table.lo);
                    let hi = _mm_loadu_si128(&table.hi);
                    let product =
                        _mm_xor_si128(_mm_shuffle_epi8(lo, idx_lo), _mm_shuffle_epi8(hi, idx_hi));
                    *value = _mm_xor_si128(*value, product);
                }
            }
            // SAFETY: same disjoint in-bounds row windows as loads above.
            unsafe {
                for (slot, &value) in acc.iter().take(count).enumerate() {
                    core::arch::x86_64::_mm_storeu_si128(ptrs[slot].add(offset).cast(), value);
                }
            }
            offset += 16;
        }
        for (slot, &row_ptr) in ptrs.iter().take(count).enumerate() {
            // SAFETY: `vector_len..row_len` lies strictly inside disjoint row `group + slot`.
            let tail = unsafe {
                core::slice::from_raw_parts_mut(row_ptr.add(vector_len), row_len - vector_len)
            };
            if OVERWRITE {
                tail.fill(0);
            }
            for term in 0..terms.len() {
                let src = terms.source(term);
                let table = terms.coefficient(term, group + slot).table;
                mul_add_nibble(tail, table, &src[vector_len..]);
            }
        }
        group += count;
    }
}

/// Many sources accumulated into many contiguous rows, SSSE3 backend.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes and every term source has length `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_ssse3_with<M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_add_matrix_ssse3_with: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if terms.len() == 0 {
        return;
    }
    matrix_ssse3_impl::<M, false>(rows.as_mut_ptr(), |r| r * row_len, row_len, nrows, terms);
}

/// Many sources overwriting many contiguous rows, SSSE3 backend.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes and every term source has length `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_ssse3_with<M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V2Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_into_matrix_ssse3_with: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    matrix_ssse3_impl::<M, true>(rows.as_mut_ptr(), |r| r * row_len, row_len, nrows, terms);
}

/// Many sources accumulated into scattered disjoint destination rows, SSSE3 backend.
///
/// # Panics
/// Panics unless all offsets are in bounds and pairwise disjoint, and every term source has length `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_ssse3_with<M: Matrix<Prepared> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_scattered_offsets("mul_add_matrix_at_ssse3", dst.len(), row_len, row_starts);
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if terms.len() == 0 {
        return;
    }
    matrix_ssse3_impl::<M, false>(
        dst.as_mut_ptr(),
        |r| row_starts.row_start(r),
        row_len,
        row_starts.len(),
        terms,
    );
}

/// Many sources overwriting scattered disjoint destination rows, SSSE3 backend.
///
/// # Panics
/// Panics unless all offsets are in bounds and pairwise disjoint, and every term source has length `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_ssse3_with<M: Matrix<Prepared> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V2Token,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_scattered_offsets("mul_into_matrix_at_ssse3", dst.len(), row_len, row_starts);
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    matrix_ssse3_impl::<M, true>(
        dst.as_mut_ptr(),
        |r| row_starts.row_start(r),
        row_len,
        row_starts.len(),
        terms,
    );
}

/// Many sources into one destination using SSSE3 nibble shuffles.
///
/// # Panics
/// Panics unless `srcs.len() == coeffs.count()` and every source matches `dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gather_ssse3(
    token: archmage::X64V2Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("mul_add_gather_ssse3", dst, coeffs.count(), srcs);
    let len = dst.len() & !63;
    let mask = _mm_set1_epi8(0x0f);
    for group in (0..coeffs.count()).step_by(4) {
        let count = (coeffs.count() - group).min(4);
        let mut lo = [_mm_setzero_si128(); 4];
        let mut hi = [_mm_setzero_si128(); 4];
        for slot in 0..count {
            let table = coeffs.table(group + slot);
            lo[slot] = _mm_loadu_si128(&table.lo);
            hi[slot] = _mm_loadu_si128(&table.hi);
        }
        let (tiles, rest) = dst.as_chunks_mut::<64>();
        for (t, dtile) in tiles.iter_mut().enumerate() {
            let offset = t * 64;
            let (d4, _) = dtile.as_chunks_mut::<16>();
            let mut acc = [
                _mm_loadu_si128(&d4[0]),
                _mm_loadu_si128(&d4[1]),
                _mm_loadu_si128(&d4[2]),
                _mm_loadu_si128(&d4[3]),
            ];
            for slot in 0..count {
                let (s4, _) = srcs[group + slot][offset..offset + 64].as_chunks::<16>();
                for (lane, value) in acc.iter_mut().enumerate() {
                    let x = _mm_loadu_si128(&s4[lane]);
                    let product = _mm_xor_si128(
                        _mm_shuffle_epi8(lo[slot], _mm_and_si128(x, mask)),
                        _mm_shuffle_epi8(hi[slot], _mm_and_si128(_mm_srli_epi16::<4>(x), mask)),
                    );
                    *value = _mm_xor_si128(*value, product);
                }
            }
            for (lane, &value) in acc.iter().enumerate() {
                _mm_storeu_si128(&mut d4[lane], value);
            }
        }
        for slot in 0..count {
            mul_add_ssse3(
                token,
                rest,
                coeffs.table(group + slot),
                &srcs[group + slot][len..],
            );
        }
    }
}

/// Reference GF(2^8) product under the reduction byte `reduction`, for sub-lane elementwise tails.
#[inline]
pub(super) fn gf_mul_ref(mut a: u8, mut b: u8, reduction: u8) -> u8 {
    let mut product = 0u8;
    for _ in 0..8 {
        if b & 1 != 0 {
            product ^= a;
        }
        let carry = a & 0x80 != 0;
        a <<= 1;
        if carry {
            a ^= reduction;
        }
        b >>= 1;
    }
    product
}

/// 16-byte lane-parallel GF(2^8) multiplication of two varying byte vectors.
#[archmage::rite(v2)]
pub(crate) fn multiply_vectors_ssse3(mut a: __m128i, mut b: __m128i, reduction: u8) -> __m128i {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi8(1);
    let reduction = _mm_set1_epi8(reduction.cast_signed());
    let low7 = _mm_set1_epi8(0x7f);
    let mut product = zero;
    for round in 0..8 {
        let active = _mm_cmpeq_epi8(_mm_and_si128(b, one), one);
        product = _mm_xor_si128(product, _mm_and_si128(a, active));
        if round == 7 {
            break;
        }
        let carry = _mm_cmpgt_epi8(zero, a);
        a = _mm_xor_si128(_mm_add_epi8(a, a), _mm_and_si128(reduction, carry));
        b = _mm_and_si128(_mm_srli_epi16::<1>(b), low7);
    }
    product
}

/// `dst[i] = a[i] * b[i]` by branchless shift/reduce over 16-byte lanes.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_ssse3(
    _token: archmage::X64V2Token,
    reduction: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "mul_elementwise_ssse3: dst and a differ in length"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "mul_elementwise_ssse3: dst and b differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
    let (a_lanes, a_rest) = a.as_chunks::<16>();
    let (b_lanes, b_rest) = b.as_chunks::<16>();
    for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm_loadu_si128(alane);
        let y = _mm_loadu_si128(blane);
        _mm_storeu_si128(dlane, multiply_vectors_ssse3(x, y, reduction));
    }
    for ((d, &x), &y) in dst_rest.iter_mut().zip(a_rest).zip(b_rest) {
        *d = gf_mul_ref(x, y, reduction);
    }
}

/// `dst[i] = dst[i] * src[i]` by branchless shift/reduce over 16-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_ssse3(
    _token: archmage::X64V2Token,
    reduction: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_elementwise_assign_ssse3: dst and src differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<16>();
    let (src_lanes, src_rest) = src.as_chunks::<16>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm_loadu_si128(&*dlane);
        let y = _mm_loadu_si128(slane);
        _mm_storeu_si128(dlane, multiply_vectors_ssse3(x, y, reduction));
    }
    for (d, &s) in dst_rest.iter_mut().zip(src_rest) {
        *d = gf_mul_ref(*d, s, reduction);
    }
}

/// Single-pass 16-byte nibble-shuffle butterfly step over equal-length slices.
#[archmage::rite(v2, import_intrinsics)]
pub(super) fn butterfly_slice_ssse3(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
) {
    let (lo, hi) = table.halves();
    if *lo == [0; 16] && *hi == [0; 16] {
        match dir {
            ButterflyDir::Dit => high.copy_from_slice(low),
            ButterflyDir::Dif => {
                let zero = _mm_setzero_si128();
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<16>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<16>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm_loadu_si128(&*dl);
                    let b = _mm_loadu_si128(&*dh);
                    _mm_storeu_si128(dl, _mm_xor_si128(a, b));
                    _mm_storeu_si128(dh, zero);
                }
                for (a, b) in lo_rest.iter_mut().zip(hi_rest) {
                    *a ^= *b;
                    *b = 0;
                }
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks::<16>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<16>();
                for (dl, dh) in lo_lanes.iter().zip(hi_lanes) {
                    let a = _mm_loadu_si128(dl);
                    let b = _mm_loadu_si128(&*dh);
                    _mm_storeu_si128(dh, _mm_xor_si128(a, b));
                }
                for (&a, b) in lo_rest.iter().zip(hi_rest) {
                    *b ^= a;
                }
            }
        }
        return;
    }

    let lo_tbl = _mm_loadu_si128(lo);
    let hi_tbl = _mm_loadu_si128(hi);
    let mask = _mm_set1_epi8(0x0f);
    let (lo_lanes, lo_rest) = low.as_chunks_mut::<16>();
    let (hi_lanes, hi_rest) = high.as_chunks_mut::<16>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let prod = _mm_xor_si128(
                    _mm_shuffle_epi8(lo_tbl, _mm_and_si128(b, mask)),
                    _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(b), mask)),
                );
                let out = _mm_xor_si128(a, prod);
                _mm_storeu_si128(dl, out);
                _mm_storeu_si128(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let diff = _mm_xor_si128(a, b);
                let out_hi = _mm_xor_si128(
                    _mm_shuffle_epi8(lo_tbl, _mm_and_si128(diff, mask)),
                    _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(diff), mask)),
                );
                _mm_storeu_si128(dl, diff);
                _mm_storeu_si128(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let prod = _mm_xor_si128(
                    _mm_shuffle_epi8(lo_tbl, _mm_and_si128(b, mask)),
                    _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(b), mask)),
                );
                let out_lo = _mm_xor_si128(a, prod);
                let out_hi = _mm_xor_si128(out_lo, b);
                _mm_storeu_si128(dl, out_lo);
                _mm_storeu_si128(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm_loadu_si128(&*dl);
                let b = _mm_loadu_si128(&*dh);
                let out_hi = _mm_xor_si128(a, b);
                let prod = _mm_xor_si128(
                    _mm_shuffle_epi8(lo_tbl, _mm_and_si128(out_hi, mask)),
                    _mm_shuffle_epi8(hi_tbl, _mm_and_si128(_mm_srli_epi16::<4>(out_hi), mask)),
                );
                _mm_storeu_si128(dl, _mm_xor_si128(a, prod));
                _mm_storeu_si128(dh, out_hi);
            }
        }
    }
    tail_butterfly_nibble(lo_rest, hi_rest, dir, table);
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^8), SSSE3.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
) {
    check_butterfly_pair("gf8::butterfly_assign_ssse3", low.len(), high.len(), 1);
    butterfly_slice_ssse3(low, high, dir, table);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^8), SSSE3.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_ssse3<T: NibbleTable>(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_ssse3",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        1,
    );
    let bdir = radix2_dir_to_butterfly(dir);
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        let tbl = twiddle(j);
        butterfly_slice_ssse3(lo_row, hi_row, bdir, &tbl);
    }
}
