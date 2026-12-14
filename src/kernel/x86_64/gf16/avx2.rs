//! AVX2 GF(2^16) kernels over 32-byte lanes, on split-nibble `PSHUFB` lookups.

use super::super::{
    align_spill_slots, check_butterfly_pair, check_butterfly_rows, check_scattered_offsets,
    nt_split, peel_to_align, radix2_dir_to_butterfly, store_avx2,
};
use super::ssse3::{
    butterfly_slice_ssse3, mul_elementwise_assign_ssse3, mul_elementwise_ssse3, nibble_ssse3,
    scale_ssse3,
};
use super::{
    Coeffs, check_elements, mul_add_scalar, mul_assign_scalar, mul_into_scalar,
    nibble_factors_zero, swap_mask_avx2, tail_butterfly_scalar,
};
use crate::field::dispatch::{ButterflyDir, Radix2Dir};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};
use crate::kernel::tables::{NibbleFactors, ScaleTable, TowerTables};
use crate::kernel::x86_64::gf8;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Nibble tables and lane masks for one GF(2^16) coefficient, held in AVX2 registers.
pub(in crate::kernel::x86_64) struct NibbleAvx2 {
    pub(crate) lo: [__m256i; 4],
    pub(crate) hi: [__m256i; 4],
    pub(crate) nibble: __m256i,
    pub(crate) even: __m256i,
    pub(crate) swap: __m256i,
}

/// Widen the 16-byte factor tables of `tables` into AVX2 registers.
#[archmage::rite(v3, import_intrinsics)]
pub(in crate::kernel::x86_64) fn nibble_avx2<T: NibbleFactors>(tables: &T) -> NibbleAvx2 {
    let mut lo = [_mm256_setzero_si256(); 4];
    let mut hi = [_mm256_setzero_si256(); 4];
    for slot in 0..4 {
        lo[slot] = _mm256_broadcastsi128_si256(_mm_loadu_si128(tables.lo(slot)));
        hi[slot] = _mm256_broadcastsi128_si256(_mm_loadu_si128(tables.hi(slot)));
    }
    NibbleAvx2 {
        lo,
        hi,
        nibble: _mm256_set1_epi8(0x0f),
        even: _mm256_set1_epi16(0x00ff),
        swap: swap_mask_avx2(),
    }
}

#[archmage::rite(v3)]
fn split(value: __m256i, nibble: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_and_si256(value, nibble),
        _mm256_and_si256(_mm256_srli_epi16(value, 4), nibble),
    )
}

#[archmage::rite(v3)]
fn lookup(lo: __m256i, hi: __m256i, split: (__m256i, __m256i)) -> __m256i {
    _mm256_xor_si256(
        _mm256_shuffle_epi8(lo, split.0),
        _mm256_shuffle_epi8(hi, split.1),
    )
}

/// `coeff * src` for one 32-byte lane, via four nibble-shuffle multiplies.
#[archmage::rite(v3)]
pub(in crate::kernel::x86_64) fn scale_avx2(src: __m256i, tables: &NibbleAvx2) -> __m256i {
    let swapped = _mm256_shuffle_epi8(src, tables.swap);
    let direct = split(src, tables.nibble);
    let crossed = split(swapped, tables.nibble);
    let even = _mm256_xor_si256(
        lookup(tables.lo[0], tables.hi[0], direct),
        lookup(tables.lo[2], tables.hi[2], crossed),
    );
    let odd = _mm256_xor_si256(
        lookup(tables.lo[1], tables.hi[1], direct),
        lookup(tables.lo[3], tables.hi[3], crossed),
    );
    _mm256_xor_si256(
        _mm256_and_si256(even, tables.even),
        _mm256_andnot_si256(tables.even, odd),
    )
}

#[archmage::rite(v3, import_intrinsics)]
fn mul_add_avx2_impl(dst: &mut [u8], tables: &TowerTables, src: &[u8]) {
    let vectors = nibble_avx2(tables);
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        let d = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, _mm256_xor_si256(d, scale_avx2(x, &vectors)));
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    if !(dst_lanes.is_empty() && src_lanes.is_empty()) {
        let narrow = nibble_ssse3(tables);
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let x = _mm_loadu_si128(src_lane);
            let d = _mm_loadu_si128(&*dst_lane);
            _mm_storeu_si128(dst_lane, _mm_xor_si128(d, scale_ssse3(x, &narrow)));
        }
    }
    mul_add_scalar(dst_tail, tables, src_tail);
}

/// `dst ^= coeff * src` with `PSHUFB` lookups over 32-byte lanes.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    tables: &TowerTables,
    src: &[u8],
) {
    check_elements("gf16::mul_add_avx2", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_add_avx2: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    mul_add_avx2_impl(dst, tables, src);
}

/// `dst = coeff * dst` with `PSHUFB` lookups over 32-byte lanes.
///
/// # Panics
/// Panics on a partial trailing element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_assign_avx2(_token: archmage::X64V3Token, dst: &mut [u8], tables: &TowerTables) {
    check_elements("gf16::mul_assign_avx2", dst.len());
    let vectors = nibble_avx2(tables);
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    for dst_lane in dst_lanes {
        let x = _mm256_loadu_si256(&*dst_lane);
        _mm256_storeu_si256(dst_lane, scale_avx2(x, &vectors));
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    if !dst_lanes.is_empty() {
        let narrow = nibble_ssse3(tables);
        for dst_lane in dst_lanes {
            let x = _mm_loadu_si128(&*dst_lane);
            _mm_storeu_si128(dst_lane, scale_ssse3(x, &narrow));
        }
    }
    mul_assign_scalar(dst_tail, tables);
}

/// `dst = coeff * src` with `PSHUFB` lookups over 32-byte lanes, out of place.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_avx2(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    tables: &TowerTables,
    src: &[u8],
) {
    check_elements("gf16::mul_into_avx2", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_into_avx2: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    match nt_split(dst, 2) {
        Some(peel) => {
            let (head, body) = dst.split_at_mut(peel);
            let (src_head, src_body) = src.split_at(peel);
            mul_into_impl::<false>(head, tables, src_head);
            mul_into_impl::<true>(body, tables, src_body);
            _mm_sfence();
        }
        None => mul_into_impl::<false>(dst, tables, src),
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v3, import_intrinsics)]
fn mul_into_impl<const NT: bool>(dst: &mut [u8], tables: &TowerTables, src: &[u8]) {
    let vectors = nibble_avx2(tables);
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(src_lane);
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `NT` bodies start on a 32-byte boundary via `nt_split` and advance in 32-byte lanes.
        // THUS: `store_avx2::<NT>` writes a live 32-byte window aligned when `NT`.
        unsafe { store_avx2::<NT>(dst_lane.as_mut_ptr(), scale_avx2(x, &vectors)) };
    }
    let (dst_lanes, dst_tail) = dst_rest.as_chunks_mut::<16>();
    let (src_lanes, src_tail) = src_rest.as_chunks::<16>();
    if !(dst_lanes.is_empty() && src_lanes.is_empty()) {
        let narrow = nibble_ssse3(tables);
        for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
            let x = _mm_loadu_si128(src_lane);
            _mm_storeu_si128(dst_lane, scale_ssse3(x, &narrow));
        }
    }
    mul_into_scalar(dst_tail, tables, src_tail);
}

/// One source into many rows using four AVX2 table sets at a time.
///
/// # Panics
/// Panics unless `src.len() == row_len`, `row_len` is even, and `rows` holds `coeffs.count()` rows.
#[allow(unsafe_code)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_scatter_avx2(
    token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    check_elements("gf16::mul_add_scatter_avx2", row_len);
    assert_eq!(
        row_len,
        src.len(),
        "gf16::mul_add_scatter_avx2: row_len is {row_len} bytes but src is {} bytes",
        src.len(),
    );
    let used = coeffs
        .count()
        .checked_mul(row_len)
        .expect("gf16::mul_add_scatter_avx2: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_add_scatter_avx2: rows is {} bytes but {} rows of {row_len} bytes need {used}",
        rows.len(),
        coeffs.count(),
    );
    if row_len == 0 || coeffs.count() == 0 {
        return;
    }
    // SAFETY: `rows.len() >= coeffs.count() * row_len` and `src.len() == row_len` asserted above.
    unsafe { scatter_rows(token, rows, row_len, coeffs, src) };
}

#[allow(unsafe_code)]
#[archmage::rite(v3)]
unsafe fn scatter_rows(
    token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl Coeffs + ?Sized),
    src: &[u8],
) {
    let base = rows.as_mut_ptr();
    let src_ptr = src.as_ptr();
    align_spill_slots();
    for group in (0..coeffs.count()).step_by(4) {
        let count = (coeffs.count() - group).min(4);
        let vectors: [NibbleAvx2; 4] =
            core::array::from_fn(|i| nibble_avx2(&coeffs.resolved(group + i.min(count - 1))));
        // SAFETY: `group * row_len < rows.len()` since `group < coeffs.count()`.
        let head = peel_to_align(unsafe { base.add(group * row_len) }, row_len, 2);
        for slot in 0..count {
            // SAFETY: `head <= row_len` stays inside disjoint row `group + slot`.
            unsafe {
                let lead =
                    core::slice::from_raw_parts_mut(base.add((group + slot) * row_len), head);
                mul_add_avx2(token, lead, &coeffs.resolved(group + slot), &src[..head]);
            }
        }
        let mut offset = head;
        while offset + 32 <= row_len {
            // SAFETY: `offset + 32 <= row_len == src.len()`, rows are disjoint `row_len` apart.
            unsafe {
                let source = _mm256_loadu_si256(src_ptr.add(offset).cast());
                for (slot, vector) in vectors.iter().take(count).enumerate() {
                    let ptr = base.add((group + slot) * row_len + offset);
                    _mm256_storeu_si256(
                        ptr.cast(),
                        _mm256_xor_si256(
                            _mm256_loadu_si256(ptr.cast()),
                            scale_avx2(source, vector),
                        ),
                    );
                }
            }
            offset += 32;
        }
        for slot in 0..count {
            // SAFETY: `offset..row_len` lies strictly inside disjoint row `group + slot`.
            let tail = unsafe {
                core::slice::from_raw_parts_mut(
                    base.add((group + slot) * row_len + offset),
                    row_len - offset,
                )
            };
            mul_add_scalar(tail, &coeffs.resolved(group + slot), &src[offset..]);
        }
    }
}

#[allow(unsafe_code)]
#[archmage::rite(v3, import_intrinsics)]
fn matrix_avx2_impl<M: Matrix<TowerTables> + ?Sized, const OVERWRITE: bool>(
    base: *mut u8,
    row_offsets: impl Fn(usize) -> usize,
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    for row in 0..nrows {
        // SAFETY: caller asserted every row offset lies in bounds and is disjoint.
        let dst_row =
            unsafe { core::slice::from_raw_parts_mut(base.add(row_offsets(row)), row_len) };
        if OVERWRITE {
            if terms.len() == 0 {
                dst_row.fill(0);
                continue;
            }
            let first = terms.coefficient(0, row);
            mul_into_impl::<false>(dst_row, &first, terms.source(0));
            for term in 1..terms.len() {
                let coeff = terms.coefficient(term, row);
                mul_add_avx2_impl(dst_row, &coeff, terms.source(term));
            }
        } else {
            for term in 0..terms.len() {
                let coeff = terms.coefficient(term, row);
                mul_add_avx2_impl(dst_row, &coeff, terms.source(term));
            }
        }
    }
}

/// Many sources accumulated into many contiguous rows, AVX2 backend.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes, `row_len` is even, and every term source matches `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_avx2_with<M: Matrix<TowerTables> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("gf16::mul_add_matrix_avx2_with", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_add_matrix_avx2_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_add_matrix_avx2_with: rows cannot hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || nrows == 0 || terms.len() == 0 {
        return;
    }
    matrix_avx2_impl::<M, false>(rows.as_mut_ptr(), |r| r * row_len, row_len, nrows, terms);
}

/// Many sources overwriting many contiguous rows, AVX2 backend.
///
/// # Panics
/// Panics unless `rows` holds `nrows` rows of `row_len` bytes, `row_len` is even, and every term source matches `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_avx2_with<M: Matrix<TowerTables> + ?Sized>(
    _token: archmage::X64V3Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("gf16::mul_into_matrix_avx2_with", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("gf16::mul_into_matrix_avx2_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "gf16::mul_into_matrix_avx2_with: rows cannot hold {nrows} rows of {row_len} bytes"
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || nrows == 0 {
        return;
    }
    matrix_avx2_impl::<M, true>(rows.as_mut_ptr(), |r| r * row_len, row_len, nrows, terms);
}

/// Many sources accumulated into scattered disjoint destination rows, AVX2 backend.
///
/// # Panics
/// Panics unless offsets are in bounds and pairwise disjoint, `row_len` is even, and every term source matches `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_at_avx2_with<M: Matrix<TowerTables> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_elements("gf16::mul_add_matrix_at_avx2_with", row_len);
    check_scattered_offsets(
        "gf16::mul_add_matrix_at_avx2",
        dst.len(),
        row_len,
        row_starts,
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || row_starts.len() == 0 || terms.len() == 0 {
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
/// Panics unless offsets are in bounds and pairwise disjoint, `row_len` is even, and every term source matches `row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_at_avx2_with<M: Matrix<TowerTables> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V3Token,
    dst: &mut [u8],
    row_len: usize,
    row_starts: &O,
    terms: &M,
) {
    check_elements("gf16::mul_into_matrix_at_avx2_with", row_len);
    check_scattered_offsets(
        "gf16::mul_into_matrix_at_avx2",
        dst.len(),
        row_len,
        row_starts,
    );
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 || row_starts.len() == 0 {
        return;
    }
    matrix_avx2_impl::<M, true>(
        dst.as_mut_ptr(),
        |r| row_starts.row_start(r),
        row_len,
        row_starts.len(),
        terms,
    );
}

#[archmage::rite(v3)]
fn scale_delta(v: __m256i, lo: __m256i, hi: __m256i, nibble: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_shuffle_epi8(lo, _mm256_and_si256(v, nibble)),
        _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble)),
    )
}

/// `dst[i] = a[i] * b[i]` over interleaved tower elements, AVX2.
///
/// # Panics
/// Panics unless all three buffers match in length and contain whole elements.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_avx2(
    token: archmage::X64V3Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    check_elements("gf16::mul_elementwise_avx2", dst.len());
    assert_eq!(
        dst.len(),
        a.len(),
        "gf16::mul_elementwise_avx2: dst is {} bytes but a is {} bytes",
        dst.len(),
        a.len(),
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "gf16::mul_elementwise_avx2: dst is {} bytes but b is {} bytes",
        dst.len(),
        b.len(),
    );
    let swap = swap_mask_avx2();
    let even = _mm256_set1_epi16(0x00ff);
    let nibble = _mm256_set1_epi8(0x0f);

    let (delta_lo, delta_hi) = (
        _mm256_broadcastsi128_si256(_mm_loadu_si128(&delta.lo)),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(&delta.hi)),
    );
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    for ((dst_lane, x_lane), y_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let x = _mm256_loadu_si256(x_lane);
        let y = _mm256_loadu_si256(y_lane);
        let direct = gf8::multiply_vectors_avx2(x, y, reduction);
        let crossed = gf8::multiply_vectors_avx2(x, _mm256_shuffle_epi8(y, swap), reduction);
        let delta_bd = scale_delta(
            _mm256_shuffle_epi8(direct, swap),
            delta_lo,
            delta_hi,
            nibble,
        );
        let constant = _mm256_xor_si256(direct, delta_bd);
        let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
        let extension = _mm256_xor_si256(cross_sum, direct);
        let product = _mm256_xor_si256(
            _mm256_and_si256(constant, even),
            _mm256_andnot_si256(even, extension),
        );
        _mm256_storeu_si256(dst_lane, product);
    }
    mul_elementwise_ssse3(token.v2(), dst_rest, a_rest, b_rest, delta, reduction);
}

/// `dst[i] = dst[i] * src[i]` over interleaved tower elements, AVX2.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial element.
#[archmage::arcane(import_intrinsics)]
pub fn mul_elementwise_assign_avx2(
    token: archmage::X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    delta: &'static ScaleTable,
    reduction: u8,
) {
    check_elements("gf16::mul_elementwise_assign_avx2", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_elementwise_assign_avx2: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    let swap = swap_mask_avx2();
    let even = _mm256_set1_epi16(0x00ff);
    let nibble = _mm256_set1_epi8(0x0f);

    let (delta_lo, delta_hi) = (
        _mm256_broadcastsi128_si256(_mm_loadu_si128(&delta.lo)),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(&delta.hi)),
    );
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    for (dst_lane, y_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(&*dst_lane);
        let y = _mm256_loadu_si256(y_lane);
        let direct = gf8::multiply_vectors_avx2(x, y, reduction);
        let crossed = gf8::multiply_vectors_avx2(x, _mm256_shuffle_epi8(y, swap), reduction);
        let delta_bd = scale_delta(
            _mm256_shuffle_epi8(direct, swap),
            delta_lo,
            delta_hi,
            nibble,
        );
        let constant = _mm256_xor_si256(direct, delta_bd);
        let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
        let extension = _mm256_xor_si256(cross_sum, direct);
        let product = _mm256_xor_si256(
            _mm256_and_si256(constant, even),
            _mm256_andnot_si256(even, extension),
        );
        _mm256_storeu_si256(dst_lane, product);
    }
    mul_elementwise_assign_ssse3(token.v2(), dst_rest, src_rest, delta, reduction);
}

/// Single-pass 32-byte nibble-shuffle butterfly body over GF(2^16) tower elements.
#[archmage::rite(v3, import_intrinsics)]
pub(in crate::kernel::x86_64) fn butterfly_slice_avx2<T: NibbleFactors>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &T,
) {
    if nibble_factors_zero(tables) {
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
                butterfly_slice_ssse3(lo_rest, hi_rest, dir, tables);
            }
            ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => {
                let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
                let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
                for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                    let a = _mm256_loadu_si256(&*dl);
                    let b = _mm256_loadu_si256(&*dh);
                    _mm256_storeu_si256(dh, _mm256_xor_si256(a, b));
                }
                butterfly_slice_ssse3(lo_rest, hi_rest, dir, tables);
            }
        }
        return;
    }

    let vectors = nibble_avx2(tables);
    let (lo_lanes, lo_rest) = low.as_chunks_mut::<32>();
    let (hi_lanes, hi_rest) = high.as_chunks_mut::<32>();
    match dir {
        ButterflyDir::Dit => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out = _mm256_xor_si256(a, scale_avx2(b, &vectors));
                _mm256_storeu_si256(dl, out);
                _mm256_storeu_si256(dh, out);
            }
        }
        ButterflyDir::Dif => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let diff = _mm256_xor_si256(a, b);
                _mm256_storeu_si256(dl, diff);
                _mm256_storeu_si256(dh, scale_avx2(diff, &vectors));
            }
        }
        ButterflyDir::AdditiveForward => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_lo = _mm256_xor_si256(a, scale_avx2(b, &vectors));
                _mm256_storeu_si256(dl, out_lo);
                _mm256_storeu_si256(dh, _mm256_xor_si256(out_lo, b));
            }
        }
        ButterflyDir::AdditiveInverse => {
            for (dl, dh) in lo_lanes.iter_mut().zip(hi_lanes) {
                let a = _mm256_loadu_si256(&*dl);
                let b = _mm256_loadu_si256(&*dh);
                let out_hi = _mm256_xor_si256(a, b);
                _mm256_storeu_si256(dl, _mm256_xor_si256(a, scale_avx2(out_hi, &vectors)));
                _mm256_storeu_si256(dh, out_hi);
            }
        }
    }
    let (lo16, lo_tail) = lo_rest.as_chunks_mut::<16>();
    let (hi16, hi_tail) = hi_rest.as_chunks_mut::<16>();
    if lo16.is_empty() && hi16.is_empty() {
        tail_butterfly_scalar(lo_tail, hi_tail, dir, tables);
    } else {
        butterfly_slice_ssse3(lo_rest, hi_rest, dir, tables);
    }
}

/// Fused single-pass butterfly over `(low, high)` in GF(2^16), AVX2.
///
/// # Panics
/// Panics if `low.len() != high.len()` or either buffer holds a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    tables: &TowerTables,
) {
    check_butterfly_pair("gf16::butterfly_assign_avx2", low.len(), high.len(), 2);
    butterfly_slice_avx2(low, high, dir, tables);
}

/// Row-batched single-pass radix-2 butterfly over `(low, high)` in GF(2^16), AVX2.
///
/// # Panics
/// Panics if `row_len` is zero or not a multiple of 2, `low.len() != high.len()`,
/// or buffers do not match `n_rows * row_len`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn butterfly_rows_assign_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    n_rows: usize,
    dir: Radix2Dir,
    twiddle: impl Fn(usize) -> TowerTables,
) {
    check_butterfly_rows(
        "gf16::butterfly_rows_assign_avx2",
        low.len(),
        high.len(),
        row_len,
        n_rows,
        2,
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
