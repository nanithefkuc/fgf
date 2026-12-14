//! AVX2 GF(2^8) kernels over 32-byte lanes, on the nibble-shuffle multiply.
//!
//! Every public entry takes an [`archmage::X64V3Token`].

use super::super::{
    PREFETCH_AHEAD, check_butterfly_pair, check_butterfly_rows, check_gather,
    check_scattered_offsets, nt_split, prefetch_dst, prefetch_line, radix2_dir_to_butterfly,
    store_avx2,
};
use super::ssse3::{
    butterfly_slice_ssse3, mul_add_ssse3, mul_assign_ssse3, mul_elementwise_assign_ssse3,
    mul_elementwise_ssse3, mul_into_ssse3_impl,
};
use super::{Coeffs, Prepared, mul_add_nibble};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::NibbleTable;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `dst ^= coeff * src` by nibble shuffle over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    let (lo, hi) = table.halves();
    let lo_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo));
    let hi_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi));
    let mask = _mm256_set1_epi8(0x0f);
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(slane);
        let d = _mm256_loadu_si256(dlane);
        let lo = _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x, mask));
        let hi = _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask));
        let product = _mm256_xor_si256(lo, hi);
        _mm256_storeu_si256(dlane, _mm256_xor_si256(d, product));
    }

    mul_add_ssse3(_token.v2(), dst_rest, table, src_rest);
}

/// `dst = coeff * dst` by nibble shuffle over 32-byte lanes.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    let lo_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo));
    let hi_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi));
    let mask = _mm256_set1_epi8(0x0f);
    let (lanes, rest) = dst.as_chunks_mut::<32>();
    for lane in lanes {
        let x = _mm256_loadu_si256(&*lane);
        let lo = _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x, mask));
        let hi = _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask));
        _mm256_storeu_si256(lane, _mm256_xor_si256(lo, hi));
    }

    mul_assign_ssse3(_token.v2(), rest, table);
}

/// `dst = coeff * src` by nibble shuffle over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    table: &impl NibbleTable,
    src: &[u8],
) {
    assert_eq!(dst.len(), src.len());
    match nt_split(dst, 1) {
        Some(peel) => {
            let (head, body) = dst.split_at_mut(peel);
            let (src_head, src_body) = src.split_at(peel);
            mul_into_impl::<false>(head, table, src_head);
            mul_into_impl::<true>(body, table, src_body);
            _mm_sfence();
        }
        None => mul_into_impl::<false>(dst, table, src),
    }
}

/// Fused nibble-shuffle body over equal-length slices, 32-byte lanes with `NT`-selected stores.
#[archmage::rite(v3, import_intrinsics)]
#[allow(unsafe_code)]
fn mul_into_impl<const NT: bool>(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    let (lo, hi) = table.halves();
    let lo_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo));
    let hi_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi));
    let mask = _mm256_set1_epi8(0x0f);
    let prefetch = prefetch_dst(dst, NT);
    let pairs = dst.len() / 64 * 64;
    let (mut drest, dst_rest) = dst.split_at_mut(pairs);
    let (mut srest, src_rest) = src.split_at(pairs);
    while !drest.is_empty() {
        if prefetch && drest.len() >= PREFETCH_AHEAD + 64 {
            prefetch_line(&drest[PREFETCH_AHEAD]);
        }
        let (dpair, dnext) = drest.split_at_mut(64);
        let (spair, snext) = srest.split_at(64);
        let (dst_lanes, _) = dpair.as_chunks_mut::<32>();
        let (src_lanes, _) = spair.as_chunks::<32>();
        for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
            let x = _mm256_loadu_si256(slane);
            let lo = _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x, mask));
            let hi = _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask));
            let product = _mm256_xor_si256(lo, hi);
            if NT {
                // SAFETY:
                // NON-TEMPORAL STORE
                // SINCE: `nt_split` peeled `dst` to a 32-byte boundary and every lane advances by 32.
                // THUS: the streaming store writes a 32-byte-aligned destination window inside `dst`.
                unsafe {
                    store_avx2::<true>(dlane.as_mut_ptr(), product);
                }
            } else {
                _mm256_storeu_si256(dlane, product);
            }
        }
        drest = dnext;
        srest = snext;
    }
    let (dst_lanes, dst_rest) = dst_rest.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src_rest.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(slane);
        let lo = _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x, mask));
        let hi = _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask));
        let product = _mm256_xor_si256(lo, hi);
        if NT {
            // SAFETY:
            // NON-TEMPORAL STORE
            // SINCE: as above — `nt_split` aligned the body's base and lanes step by 32 bytes.
            // THUS: the streaming store writes a 32-byte-aligned window inside `dst`.
            unsafe {
                store_avx2::<true>(dlane.as_mut_ptr(), product);
            }
        } else {
            _mm256_storeu_si256(dlane, product);
        }
    }

    mul_into_ssse3_impl::<false>(dst_rest, table, src_rest);
}

/// One source into many rows using one AVX2 source load per tile.
///
/// # Panics
/// Panics unless `src.len() == row_len` and `rows` holds `coeffs.count()` rows of `row_len` bytes.
#[allow(clippy::used_underscore_binding)]
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_scatter_avx2(
    token: archmage::X64V3Token,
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
        "mul_add_scatter_avx2: rows buffer does not hold {} rows of {row_len} bytes",
        coeffs.count()
    );
    if row_len == 0 {
        return;
    }
    let vector_len = row_len & !31;
    let base = rows.as_mut_ptr();
    let mask = _mm256_set1_epi8(0x0f);
    for group in (0..coeffs.count()).step_by(4) {
        let count = (coeffs.count() - group).min(4);
        let mut lo = [_mm256_setzero_si256(); 4];
        let mut hi = [_mm256_setzero_si256(); 4];
        for slot in 0..count {
            let table = coeffs.table(group + slot);
            lo[slot] = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.lo));
            hi[slot] = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.hi));
        }
        let (src_lanes, src_tail) = src.as_chunks::<32>();
        for (l, slane) in src_lanes.iter().enumerate() {
            let offset = l * 32;
            let x = _mm256_loadu_si256(slane);
            let indices_lo = _mm256_and_si256(x, mask);
            let indices_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask);
            for slot in 0..count {
                let product = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo[slot], indices_lo),
                    _mm256_shuffle_epi8(hi[slot], indices_hi),
                );
                // SAFETY:
                // MEMORY VALIDITY
                // SINCE: `(group + slot) * row_len + offset + 32 <= coeffs.count() * row_len <= rows.len()`
                //        and `offset + 32 <= vector_len <= row_len == src.len()`.
                // THUS: row load and store stay inside the selected row window.
                //
                // ALIASING
                // SINCE: distinct slots address rows `row_len` apart in one region.
                // THUS: no store conflicts with another live row window.
                unsafe {
                    let ptr = base.add((group + slot) * row_len + offset);
                    core::arch::x86_64::_mm256_storeu_si256(
                        ptr.cast(),
                        _mm256_xor_si256(
                            core::arch::x86_64::_mm256_loadu_si256(ptr.cast()),
                            product,
                        ),
                    );
                }
            }
        }
        for slot in 0..count {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `(group + slot + 1) * row_len <= rows.len()` bounds this tail.
            // THUS: the tail slice lies wholly within its originating row.
            //
            // ALIASING
            // SINCE: rows are disjoint and only one tail borrow is live at a time.
            // THUS: the mutable borrow conflicts with no live row window.
            let tail = unsafe {
                core::slice::from_raw_parts_mut(
                    base.add((group + slot) * row_len + vector_len),
                    row_len - vector_len,
                )
            };
            mul_add_ssse3(token.v2(), tail, coeffs.table(group + slot), src_tail);
        }
    }
}

/// Shared contiguous/scattered matrix walk over up to 4 rows at a time on AVX2.
#[allow(unsafe_code)]
#[archmage::rite(v3, import_intrinsics)]
fn matrix_avx2_impl<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    base: *mut u8,
    row_offsets: impl Fn(usize) -> usize,
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    if row_len == 0 || nrows == 0 {
        return;
    }
    let vector_len = row_len & !31;
    let tile_len = row_len & !63;
    let mut group = 0;
    while group < nrows {
        let count = (nrows - group).min(4);
        let mut ptrs = [core::ptr::null_mut::<u8>(); 4];
        for (slot, dst_ptr) in ptrs.iter_mut().take(count).enumerate() {
            // SAFETY: caller asserted every `row_offsets(row) + row_len <= buf.len()` and disjoint.
            *dst_ptr = unsafe { base.add(row_offsets(group + slot)) };
        }
        matrix_tiles::<M, OVERWRITE>(&ptrs[..count], group, tile_len, terms);
        if tile_len < vector_len {
            matrix_vector::<M, OVERWRITE>(&ptrs[..count], group, tile_len, terms);
        }
        for (slot, &row_ptr) in ptrs.iter().take(count).enumerate() {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `vector_len..row_len` stays inside this row's checked `row_len` span.
            // THUS: the tail slice lies wholly within its originating row.
            //
            // ALIASING
            // SINCE: staged row pointers are pairwise disjoint and only one borrow is live at a time.
            // THUS: the mutable borrow conflicts with no live row window.
            let tail = unsafe {
                core::slice::from_raw_parts_mut(row_ptr.add(vector_len), row_len - vector_len)
            };
            if OVERWRITE {
                tail.fill(0);
            }
            for term in 0..terms.len() {
                let src = terms.source(term);
                let table = terms.coefficient(term, group + slot).table;
                if src.len() - vector_len >= 16 {
                    let (lo_t, hi_t) = table.halves();
                    let lo_v = _mm_loadu_si128(lo_t);
                    let hi_v = _mm_loadu_si128(hi_t);
                    let mask = _mm_set1_epi8(0x0f);
                    let (d16, d_rest) = tail.as_chunks_mut::<16>();
                    let (s16, s_rest) = src[vector_len..].as_chunks::<16>();
                    for (dl, sl) in d16.iter_mut().zip(s16) {
                        let x = _mm_loadu_si128(sl);
                        let d = _mm_loadu_si128(&*dl);
                        let p = _mm_xor_si128(
                            _mm_shuffle_epi8(lo_v, _mm_and_si128(x, mask)),
                            _mm_shuffle_epi8(hi_v, _mm_and_si128(_mm_srli_epi16::<4>(x), mask)),
                        );
                        _mm_storeu_si128(dl, _mm_xor_si128(d, p));
                    }
                    mul_add_nibble(d_rest, table, s_rest);
                } else {
                    mul_add_nibble(tail, table, &src[vector_len..]);
                }
            }
        }
        group += count;
    }
}

/// Many sources accumulated into many contiguous rows, AVX2 backend.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes and every term supplies a `row_len`-byte source.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_avx2_with<M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_add_matrix_avx2_with: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if terms.len() == 0 {
        return;
    }
    matrix_avx2_impl::<M, false>(rows.as_mut_ptr(), |r| r * row_len, row_len, nrows, terms);
}

/// Many sources overwriting many contiguous rows, AVX2 backend.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes and every term supplies a `row_len`-byte source.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_avx2_with<M: Matrix<Prepared> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    assert!(
        nrows
            .checked_mul(row_len)
            .is_some_and(|needed| needed <= rows.len()),
        "mul_into_matrix_avx2_with: rows buffer does not hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    matrix_avx2_impl::<M, true>(rows.as_mut_ptr(), |r| r * row_len, row_len, nrows, terms);
}

/// Many sources accumulated into scattered disjoint destination rows, AVX2 backend.
///
/// # Panics
/// Panics unless all offsets are in bounds and pairwise disjoint, and every term source has length `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_avx2_with<M: Matrix<Prepared> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_scattered_offsets("mul_add_matrix_at_avx2", dst.len(), row_len, row_starts);
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if terms.len() == 0 {
        return;
    }
    matrix_avx2_impl::<M, false>(
        dst.as_mut_ptr(),
        |r| row_starts.row_start(r),
        row_len,
        row_starts.len(),
        terms,
    );
}

/// Many sources overwriting scattered disjoint destination rows, AVX2 backend.
///
/// # Panics
/// Panics unless all offsets are in bounds and pairwise disjoint, and every term source has length `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_avx2_with<M: Matrix<Prepared> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_scattered_offsets("mul_into_matrix_at_avx2", dst.len(), row_len, row_starts);
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    matrix_avx2_impl::<M, true>(
        dst.as_mut_ptr(),
        |r| row_starts.row_start(r),
        row_len,
        row_starts.len(),
        terms,
    );
}

/// Fold every term into a group of up to four rows, 64 bytes of each row at a time.
#[allow(unsafe_code)]
#[archmage::rite(v3, import_intrinsics)]
fn matrix_tiles<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    ptrs: &[*mut u8],
    group: usize,
    tile_len: usize,
    terms: &M,
) {
    let count = ptrs.len();
    let mask = _mm256_set1_epi8(0x0f);
    let mut offset = 0;
    while offset < tile_len {
        let mut acc = [[_mm256_setzero_si256(); 2]; 4];
        if !OVERWRITE {
            // SAFETY:
            // MEMORY VALIDITY
            // SINCE: `offset + 64 <= tile_len <= row_len` for every staged row pointer.
            // THUS: each 64-byte window load stays inside its originating row.
            //
            // ALIASING
            // SINCE: staged row pointers are pairwise disjoint.
            // THUS: no two loaded windows overlap.
            unsafe {
                for (&ptr, value) in ptrs.iter().zip(acc.iter_mut()) {
                    let wp = ptr.add(offset);
                    value[0] = core::arch::x86_64::_mm256_loadu_si256(wp.cast());
                    value[1] = core::arch::x86_64::_mm256_loadu_si256(wp.add(32).cast());
                }
            }
        }
        for term in 0..terms.len() {
            let src = terms.source(term);
            // SAFETY: caller asserted `src.len() == row_len >= tile_len >= offset + 64`.
            let (x0, x1) = unsafe {
                let sp = src.as_ptr().add(offset);
                (
                    core::arch::x86_64::_mm256_loadu_si256(sp.cast()),
                    core::arch::x86_64::_mm256_loadu_si256(sp.add(32).cast()),
                )
            };
            let indices = [
                _mm256_and_si256(x0, mask),
                _mm256_and_si256(_mm256_srli_epi16::<4>(x0), mask),
                _mm256_and_si256(x1, mask),
                _mm256_and_si256(_mm256_srli_epi16::<4>(x1), mask),
            ];
            for (slot, value) in acc.iter_mut().take(count).enumerate() {
                let table = terms.coefficient(term, group + slot).table;
                let lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.lo));
                let hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.hi));
                value[0] = _mm256_xor_si256(
                    value[0],
                    _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, indices[0]),
                        _mm256_shuffle_epi8(hi, indices[1]),
                    ),
                );
                value[1] = _mm256_xor_si256(
                    value[1],
                    _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, indices[2]),
                        _mm256_shuffle_epi8(hi, indices[3]),
                    ),
                );
            }
        }
        // SAFETY: same disjoint in-bounds row windows as loads above.
        unsafe {
            for (&ptr, value) in ptrs.iter().zip(&acc) {
                let wp = ptr.add(offset);
                core::arch::x86_64::_mm256_storeu_si256(wp.cast(), value[0]);
                core::arch::x86_64::_mm256_storeu_si256(wp.add(32).cast(), value[1]);
            }
        }
        offset += 64;
    }
}

/// Fold every term into one 32-byte window of a group of up to four rows.
#[allow(unsafe_code)]
#[archmage::rite(v3, import_intrinsics)]
fn matrix_vector<M: Matrix<Prepared> + ?Sized, const OVERWRITE: bool>(
    ptrs: &[*mut u8],
    group: usize,
    offset: usize,
    terms: &M,
) {
    let count = ptrs.len();
    let mask = _mm256_set1_epi8(0x0f);
    let mut acc = [_mm256_setzero_si256(); 4];
    if !OVERWRITE {
        // SAFETY: `offset + 32 <= row_len` for every disjoint row pointer.
        unsafe {
            for (&ptr, value) in ptrs.iter().zip(acc.iter_mut()) {
                *value = core::arch::x86_64::_mm256_loadu_si256(ptr.add(offset).cast());
            }
        }
    }
    for term in 0..terms.len() {
        let src = terms.source(term);
        // SAFETY: caller asserted `src.len() == row_len >= offset + 32`.
        let x = unsafe { core::arch::x86_64::_mm256_loadu_si256(src.as_ptr().add(offset).cast()) };
        let indices_lo = _mm256_and_si256(x, mask);
        let indices_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask);
        for (slot, value) in acc.iter_mut().take(count).enumerate() {
            let table = terms.coefficient(term, group + slot).table;
            let lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.lo));
            let hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.hi));
            *value = _mm256_xor_si256(
                *value,
                _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo, indices_lo),
                    _mm256_shuffle_epi8(hi, indices_hi),
                ),
            );
        }
    }
    // SAFETY: same disjoint in-bounds row windows as loads above.
    unsafe {
        for (&ptr, &value) in ptrs.iter().zip(&acc) {
            core::arch::x86_64::_mm256_storeu_si256(ptr.add(offset).cast(), value);
        }
    }
}

/// Many sources into one destination using AVX2 nibble shuffles.
///
/// # Panics
/// Panics unless `srcs.len() == coeffs.count()` and every source matches `dst.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_gather_avx2(
    token: archmage::X64V3Token,
    dst: &mut [u8],
    coeffs: &(impl Coeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_gather("mul_add_gather_avx2", dst, coeffs.count(), srcs);
    let len = dst.len() & !63;
    let mask = _mm256_set1_epi8(0x0f);
    for group in (0..coeffs.count()).step_by(4) {
        let count = (coeffs.count() - group).min(4);
        let mut lo = [_mm256_setzero_si256(); 4];
        let mut hi = [_mm256_setzero_si256(); 4];
        for slot in 0..count {
            let table = coeffs.table(group + slot);
            lo[slot] = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.lo));
            hi[slot] = _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.hi));
        }
        let (tiles, rest) = dst.as_chunks_mut::<64>();
        for (t, dtile) in tiles.iter_mut().enumerate() {
            let offset = t * 64;
            let (d2, _) = dtile.as_chunks_mut::<32>();
            let mut acc0 = _mm256_loadu_si256(&d2[0]);
            let mut acc1 = _mm256_loadu_si256(&d2[1]);
            for slot in 0..count {
                let (s2, _) = srcs[group + slot][offset..offset + 64].as_chunks::<32>();
                let x0 = _mm256_loadu_si256(&s2[0]);
                let x1 = _mm256_loadu_si256(&s2[1]);
                let p0 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo[slot], _mm256_and_si256(x0, mask)),
                    _mm256_shuffle_epi8(
                        hi[slot],
                        _mm256_and_si256(_mm256_srli_epi16::<4>(x0), mask),
                    ),
                );
                let p1 = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo[slot], _mm256_and_si256(x1, mask)),
                    _mm256_shuffle_epi8(
                        hi[slot],
                        _mm256_and_si256(_mm256_srli_epi16::<4>(x1), mask),
                    ),
                );
                acc0 = _mm256_xor_si256(acc0, p0);
                acc1 = _mm256_xor_si256(acc1, p1);
            }
            _mm256_storeu_si256(&mut d2[0], acc0);
            _mm256_storeu_si256(&mut d2[1], acc1);
        }
        for slot in 0..count {
            mul_add_avx2(
                token,
                rest,
                coeffs.table(group + slot),
                &srcs[group + slot][len..],
            );
        }
    }
}

/// Lane-parallel GF(2^8) multiplication of two varying byte vectors over 32-byte AVX2 lanes.
#[archmage::rite(v3)]
pub(crate) fn multiply_vectors_avx2(mut a: __m256i, mut b: __m256i, reduction: u8) -> __m256i {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let reduction = _mm256_set1_epi8(reduction.cast_signed());
    let low7 = _mm256_set1_epi8(0x7f);
    let mut product = zero;
    for round in 0..8 {
        let active = _mm256_cmpeq_epi8(_mm256_and_si256(b, one), one);
        product = _mm256_xor_si256(product, _mm256_and_si256(a, active));
        if round == 7 {
            break;
        }
        let carry = _mm256_cmpgt_epi8(zero, a);
        a = _mm256_xor_si256(_mm256_add_epi8(a, a), _mm256_and_si256(reduction, carry));
        b = _mm256_and_si256(_mm256_srli_epi16::<1>(b), low7);
    }
    product
}

/// `dst[i] = a[i] * b[i]` by branchless shift/reduce over 32-byte lanes.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx2(
    token: archmage::X64V3Token,
    reduction: u8,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    assert_eq!(
        dst.len(),
        a.len(),
        "mul_elementwise_avx2: dst and a differ in length"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "mul_elementwise_avx2: dst and b differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for ((dlane, alane), blane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm256_loadu_si256(alane);
        let y = _mm256_loadu_si256(blane);
        _mm256_storeu_si256(dlane, multiply_vectors_avx2(x, y, reduction));
    }

    mul_elementwise_ssse3(token.v2(), reduction, dst_rest, a_rest, b_rest);
}

/// `dst[i] = dst[i] * src[i]` by branchless shift/reduce over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx2(
    token: archmage::X64V3Token,
    reduction: u8,
    dst: &mut [u8],
    src: &[u8],
) {
    assert_eq!(
        dst.len(),
        src.len(),
        "mul_elementwise_assign_avx2: dst and src differ in length"
    );
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dlane, slane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(&*dlane);
        let y = _mm256_loadu_si256(slane);
        _mm256_storeu_si256(dlane, multiply_vectors_avx2(x, y, reduction));
    }

    mul_elementwise_assign_ssse3(token.v2(), reduction, dst_rest, src_rest);
}

/// Single-pass 32-byte nibble-shuffle butterfly step over equal-length slices.
#[archmage::rite(v3, import_intrinsics)]
fn butterfly_slice_avx2(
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
                let zero = _mm256_setzero_si256();
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(&*dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dl, _mm256_xor_si256(a, b));
                    _mm256_storeu_si256(dh, zero);
                }
                butterfly_slice_ssse3(lo_rest, hi_rest, dir, table);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(&*dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dh, _mm256_xor_si256(a, b));
                }
                butterfly_slice_ssse3(lo_rest, hi_rest, dir, table);
            }
        }
        return;
    }

    let lo_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo));
    let hi_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi));
    let mask = _mm256_set1_epi8(0x0f);
    let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let prod = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(b, mask)),
                    _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16::<4>(b), mask)),
                );
                let out = _mm256_xor_si256(a, prod);
                _mm256_storeu_si256(dl, out);
                _mm256_storeu_si256(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let diff = _mm256_xor_si256(a, b);
                let out_hi = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(diff, mask)),
                    _mm256_shuffle_epi8(
                        hi_tbl,
                        _mm256_and_si256(_mm256_srli_epi16::<4>(diff), mask),
                    ),
                );
                _mm256_storeu_si256(dl, diff);
                _mm256_storeu_si256(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let prod = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(b, mask)),
                    _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16::<4>(b), mask)),
                );
                let out_lo = _mm256_xor_si256(a, prod);
                let out_hi = _mm256_xor_si256(out_lo, b);
                _mm256_storeu_si256(dl, out_lo);
                _mm256_storeu_si256(dh, out_hi);
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_hi = _mm256_xor_si256(a, b);
                let prod = _mm256_xor_si256(
                    _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(out_hi, mask)),
                    _mm256_shuffle_epi8(
                        hi_tbl,
                        _mm256_and_si256(_mm256_srli_epi16::<4>(out_hi), mask),
                    ),
                );
                _mm256_storeu_si256(dl, _mm256_xor_si256(a, prod));
                _mm256_storeu_si256(dh, out_hi);
            }
        }
    }
    butterfly_slice_ssse3(lo_rest, hi_rest, dir, table);
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^8), AVX2.
///
/// # Panics
/// Panics if `low.len() != high.len()`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    table: &impl NibbleTable,
) {
    check_butterfly_pair("gf8::butterfly_assign_avx2", low.len(), high.len(), 1);
    butterfly_slice_avx2(low, high, dir, table);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^8), AVX2.
///
/// # Panics
/// Panics if `row_len` is zero, `low.len() != high.len()`, or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx2<T: NibbleTable>(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> T,
) {
    check_butterfly_rows(
        "gf8::butterfly_rows_assign_avx2",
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
        butterfly_slice_avx2(lo_row, hi_row, bdir, &tbl);
    }
}
