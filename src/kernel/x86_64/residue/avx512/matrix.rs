//! Delayed-reduction matrix AVX-512 kernels for four-byte residue rows (`X64V4Token`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::super::super::{check_elem_multiple, check_scattered_offsets};
use super::super::{
    ContiguousOffsets, SourceGroup, U32Params, check_contiguous_matrix, check_matrix_terms,
};
use super::{add_mod_avx512, combine_halves_avx512, narrow_avx512, normalize_avx512};
use crate::kernel::matrix_provider::{Matrix, RowOffsets};

const TILE: usize = 4;

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
#[archmage::rite(v4, import_intrinsics)]
fn tile_group<M: Matrix<u64> + ?Sized>(
    running: &mut [__m512i; TILE],
    terms: &M,
    group: usize,
    count: usize,
    offset: usize,
    norm_mu: __m512i,
    p32: __m512i,
    barrett_mu: __m512i,
    p64: __m512i,
    p64_m1: __m512i,
    shift: i32,
) {
    let mut acc_e = [_mm512_setzero_si512(); TILE];
    let mut acc_o = [_mm512_setzero_si512(); TILE];
    for t in 0..terms.len() {
        let column: &[u8; 64] = terms.source(t)[offset..offset + 64]
            .try_into()
            .expect("residue delayed: column lies inside its source");
        let v = _mm512_loadu_si512(column);
        let x = normalize_avx512(v, norm_mu, p32);
        let xe = _mm512_mul_epu32(x, _mm512_set1_epi64(1));
        let xo = _mm512_mul_epu32(_mm512_shuffle_epi32::<0xB1>(x), _mm512_set1_epi64(1));
        for (slot, (even, odd)) in acc_e
            .iter_mut()
            .zip(acc_o.iter_mut())
            .take(count)
            .enumerate()
        {
            let c = _mm512_set1_epi64(i64::from(
                (terms.coefficient(t, group + slot) & 0xFFFF_FFFF) as u32,
            ));
            *even = _mm512_add_epi64(*even, _mm512_mul_epu32(xe, c));
            *odd = _mm512_add_epi64(*odd, _mm512_mul_epu32(xo, c));
        }
    }
    for (slot, sum) in running.iter_mut().take(count).enumerate() {
        let reduced = combine_halves_avx512(
            narrow_avx512(acc_e[slot], barrett_mu, p64, shift),
            narrow_avx512(acc_o[slot], barrett_mu, p64, shift),
        );
        *sum = add_mod_avx512(*sum, reduced, p64, p64_m1);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
#[archmage::rite(v4, import_intrinsics)]
fn run_delayed<M: Matrix<u64> + ?Sized, O: RowOffsets + ?Sized, const ADD: bool>(
    name: &str,
    rows: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
    p: u32,
) {
    let nrows = offsets.len();
    check_matrix_terms(name, row_len, terms);
    assert!(
        p > 1 && p % 2 == 1,
        "{name}: modulus {p} must be odd and > 1"
    );
    let params = U32Params::new(p);
    let k = u64::from(params.norm_mu) as usize;
    assert!(
        k >= 2,
        "{name}: modulus {p} has delay depth {k} but delayed reduction needs at least 2"
    );
    for t in 0..terms.len() {
        for row in 0..nrows {
            let c = (terms.coefficient(t, row) & 0xFFFF_FFFF) as u32;
            assert!(
                c < p,
                "residue delayed: prepared coefficient {c} reaches modulus {p}"
            );
        }
    }
    if row_len == 0 || nrows == 0 || terms.len() == 0 {
        if !ADD {
            for row in 0..nrows {
                let start = offsets.row_start(row);
                rows[start..start + row_len].fill(0);
            }
        }
        return;
    }
    let k = k.min(terms.len()).max(1);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p64_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let p32 = _mm512_set1_epi32(p.cast_signed());
    let norm_mu = _mm512_set1_epi64(i64::from(params.norm_mu));
    let barrett_mu = _mm512_set1_epi64(i64::from(params.barrett_mu));
    let shift = params.shift.cast_signed();
    let vector_len = row_len & !63;
    let modulus = u64::from(p);
    let mut group = 0;
    while group < nrows {
        let count = (nrows - group).min(TILE);
        let mut offset = 0;
        while offset < vector_len {
            let mut running = [_mm512_setzero_si512(); TILE];
            if ADD {
                for (slot, sum) in running.iter_mut().take(count).enumerate() {
                    let start = offsets.row_start(group + slot) + offset;
                    let lane: &[u8; 64] = rows[start..start + 64]
                        .try_into()
                        .expect("residue delayed: column lies inside its row");
                    *sum = normalize_avx512(_mm512_loadu_si512(lane), norm_mu, p32);
                }
            }
            let mut base = 0;
            while base < terms.len() {
                let len = (terms.len() - base).min(k);
                let window = SourceGroup { terms, base, len };
                tile_group(
                    &mut running,
                    &window,
                    group,
                    count,
                    offset,
                    norm_mu,
                    p32,
                    barrett_mu,
                    p64,
                    p64_m1,
                    shift,
                );
                base += len;
            }
            for (slot, sum) in running.iter().take(count).enumerate() {
                let start = offsets.row_start(group + slot) + offset;
                let lane: &mut [u8; 64] = (&mut rows[start..start + 64])
                    .try_into()
                    .expect("residue delayed: column lies inside its row");
                _mm512_storeu_si512(lane, *sum);
            }
            offset += 64;
        }
        for slot in 0..count {
            let row_start = offsets.row_start(group + slot);
            let row = &mut rows[row_start..row_start + row_len];
            let tail_lanes = row[vector_len..].len() / 4;
            let mut lane_sums = [0u64; 15];
            for (lane_sum, lane) in lane_sums.iter_mut().zip(row[vector_len..].chunks_exact(4)) {
                *lane_sum = if ADD {
                    u64::from(u32::from_le_bytes(lane.try_into().unwrap())) % modulus
                } else {
                    0
                };
            }
            let mut base = 0;
            while base < terms.len() {
                let len = (terms.len() - base).min(k);
                for t in base..base + len {
                    let c = u64::from((terms.coefficient(t, group + slot) & 0xFFFF_FFFF) as u32);
                    for (lane_sum, lane) in lane_sums[..tail_lanes]
                        .iter_mut()
                        .zip(terms.source(t)[vector_len..].chunks_exact(4))
                    {
                        let x = u64::from(u32::from_le_bytes(lane.try_into().unwrap())) % modulus;
                        *lane_sum += x * c;
                    }
                }
                for lane_sum in &mut lane_sums[..tail_lanes] {
                    *lane_sum %= modulus;
                }
                base += len;
            }
            for (lane, lane_sum) in row[vector_len..].chunks_exact_mut(4).zip(lane_sums.iter()) {
                lane.copy_from_slice(&(*lane_sum as u32).to_le_bytes());
            }
        }
        group += count;
    }
}

/// Overwrite contiguous 4-byte matrix rows with delayed reduction, AVX-512.
///
/// # Panics
/// Panics if geometry is invalid, `p` is even/`<= 1`/delay-depth `< 2`, or any coefficient `>= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_avx512_with<M: Matrix<u64> + ?Sized>(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
    p: u32,
) {
    let name = "residue::avx512::matrix::mul_into_matrix_avx512_with";
    check_contiguous_matrix(name, rows.len(), row_len, nrows);
    let offsets = ContiguousOffsets { nrows, row_len };
    run_delayed::<M, _, false>(name, rows, &offsets, row_len, terms, p);
}

/// Accumulate contiguous 4-byte matrix rows with delayed reduction, AVX-512.
///
/// # Panics
/// Panics if geometry is invalid, `p` is even/`<= 1`/delay-depth `< 2`, or any coefficient `>= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_avx512_with<M: Matrix<u64> + ?Sized>(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
    p: u32,
) {
    let name = "residue::avx512::matrix::mul_add_matrix_avx512_with";
    check_contiguous_matrix(name, rows.len(), row_len, nrows);
    let offsets = ContiguousOffsets { nrows, row_len };
    run_delayed::<M, _, true>(name, rows, &offsets, row_len, terms, p);
}

/// Overwrite scattered 4-byte matrix rows with delayed reduction, AVX-512.
///
/// # Panics
/// Panics if offsets overlap/overflow `rows`, `row_len` is not 4-byte aligned,
/// `p` is even/`<= 1`/delay-depth `< 2`, or any coefficient `>= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_into_matrix_avx512_at<M: Matrix<u64> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
    p: u32,
) {
    let name = "residue::avx512::matrix::mul_into_matrix_avx512_at";
    check_elem_multiple(name, row_len, 4);
    check_scattered_offsets(name, rows.len(), row_len, offsets);
    run_delayed::<M, O, false>(name, rows, offsets, row_len, terms, p);
}

/// Accumulate scattered 4-byte matrix rows with delayed reduction, AVX-512.
///
/// # Panics
/// Panics if offsets overlap/overflow `rows`, `row_len` is not 4-byte aligned,
/// `p` is even/`<= 1`/delay-depth `< 2`, or any coefficient `>= p`.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub fn mul_add_matrix_avx512_at<M: Matrix<u64> + ?Sized, O: RowOffsets + ?Sized>(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    offsets: &O,
    row_len: usize,
    terms: &M,
    p: u32,
) {
    let name = "residue::avx512::matrix::mul_add_matrix_avx512_at";
    check_elem_multiple(name, row_len, 4);
    check_scattered_offsets(name, rows.len(), row_len, offsets);
    run_delayed::<M, O, true>(name, rows, offsets, row_len, terms, p);
}
