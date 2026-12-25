//! AVX-512 + GFNI `FanPaar16` kernels over 64-byte lanes (`simd512`).
//!
//! Uses the exact same compile-time `FanPaar8 <-> AES` isomorphism as
//! [`super::gfni`], widened to 512-bit ZMM registers. Remainders below 64 bytes
//! descend into [`super::gfni`]. All entries are 100% safe
//! `#[archmage::attune]` code with zero `unsafe`.

use super::super::super::gf16::{broadcast_words, check_elements};
use super::gfni::{self, FP_ALPHA_AES, FP_TO_AES_FWD, FP_TO_AES_INV, FpCoeffs, fp_tower_coeff};
use crate::kernel::Matrix;
use crate::kernel::tables::TowerCoeff;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[allow(clippy::cast_possible_truncation)]
const SWAP_ADJACENT_512: [u8; 64] = {
    let mut mask = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        mask[i] = if i % 2 == 0 {
            (i as u8) + 1
        } else {
            (i as u8) - 1
        };
        mask[i] %= 16;
        i += 1;
    }
    mask
};

#[inline]
#[archmage::attune(v4x, import_intrinsics)]
fn swap_mask_512() -> __m512i {
    _mm512_loadu_si512(&SWAP_ADJACENT_512)
}

#[inline]
#[archmage::attune(v4x)]
fn scale_aes_512(x_aes: __m512i, sw_aes: __m512i, same: __m512i, cross: __m512i) -> __m512i {
    _mm512_xor_si512(
        _mm512_gf2p8mul_epi8(x_aes, same),
        _mm512_gf2p8mul_epi8(sw_aes, cross),
    )
}

/// `dst ^= coeff * src` over `FanPaar16` using 64-byte AVX-512 + GFNI lanes.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(token: archmage::X64V4xToken, dst: &mut [u8], coeff: u16, src: &[u8]) {
    check_elements("fan_paar::gf16::mul_add_avx512", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf16::mul_add_avx512: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if dst.is_empty() || coeff == 0 {
        return;
    }
    if coeff == 1 {
        crate::kernel::x86::bytes::xor_avx512_validated(token.v4(), dst, src);
        return;
    }
    if dst.len() < 64 {
        return gfni::mul_add_gfni(token.v3_gfni_crypto(), dst, coeff, src);
    }
    let (same_w, cross_w) = broadcast_words(fp_tower_coeff(coeff));
    let same = _mm512_set1_epi16(same_w);
    let cross = _mm512_set1_epi16(cross_w);
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();

    let (dtiles, drest) = dst.as_chunks_mut::<256>();
    let (stiles, srest) = src.as_chunks::<256>();
    for (dtile, stile) in dtiles.iter_mut().zip(stiles) {
        let (dl, _) = dtile.as_chunks_mut::<64>();
        let (sl, _) = stile.as_chunks::<64>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s), fwd);
            let p_aes = scale_aes_512(x_aes, _mm512_shuffle_epi8(x_aes, swap), same, cross);
            let p = _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
            let old = _mm512_loadu_si512(&*d);
            _mm512_storeu_si512(d, _mm512_xor_si512(old, p));
        }
    }
    let (dlanes, drest) = drest.as_chunks_mut::<64>();
    let (slanes, srest) = srest.as_chunks::<64>();
    for (d, s) in dlanes.iter_mut().zip(slanes) {
        let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s), fwd);
        let p_aes = scale_aes_512(x_aes, _mm512_shuffle_epi8(x_aes, swap), same, cross);
        let p = _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
        let old = _mm512_loadu_si512(&*d);
        _mm512_storeu_si512(d, _mm512_xor_si512(old, p));
    }
    if !drest.is_empty() {
        gfni::mul_add_gfni(token.v3_gfni_crypto(), drest, coeff, srest);
    }
}

/// `dst = coeff * dst` over `FanPaar16` using 64-byte AVX-512 + GFNI lanes.
///
/// # Panics
/// Panics if `dst` contains a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(token: archmage::X64V4xToken, dst: &mut [u8], coeff: u16) {
    check_elements("fan_paar::gf16::mul_assign_avx512", dst.len());
    if dst.is_empty() || coeff == 1 {
        return;
    }
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if dst.len() < 64 {
        return gfni::mul_assign_gfni(token.v3_gfni_crypto(), dst, coeff);
    }
    let (same_w, cross_w) = broadcast_words(fp_tower_coeff(coeff));
    let same = _mm512_set1_epi16(same_w);
    let cross = _mm512_set1_epi16(cross_w);
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();

    let (dtiles, drest) = dst.as_chunks_mut::<256>();
    for dtile in dtiles {
        let (dl, _) = dtile.as_chunks_mut::<64>();
        for d in dl {
            let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(&*d), fwd);
            let p_aes = scale_aes_512(x_aes, _mm512_shuffle_epi8(x_aes, swap), same, cross);
            _mm512_storeu_si512(d, _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
        }
    }
    let (dlanes, drest) = drest.as_chunks_mut::<64>();
    for d in dlanes {
        let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(&*d), fwd);
        let p_aes = scale_aes_512(x_aes, _mm512_shuffle_epi8(x_aes, swap), same, cross);
        _mm512_storeu_si512(d, _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
    }
    if !drest.is_empty() {
        gfni::mul_assign_gfni(token.v3_gfni_crypto(), drest, coeff);
    }
}

/// `dst = coeff * src` over `FanPaar16` using 64-byte AVX-512 + GFNI lanes.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(token: archmage::X64V4xToken, dst: &mut [u8], coeff: u16, src: &[u8]) {
    check_elements("fan_paar::gf16::mul_into_avx512", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf16::mul_into_avx512: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if dst.is_empty() {
        return;
    }
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == 1 {
        dst.copy_from_slice(src);
        return;
    }
    if dst.len() < 64 {
        return gfni::mul_into_gfni(token.v3_gfni_crypto(), dst, coeff, src);
    }
    let (same_w, cross_w) = broadcast_words(fp_tower_coeff(coeff));
    let same = _mm512_set1_epi16(same_w);
    let cross = _mm512_set1_epi16(cross_w);
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();

    let (dtiles, drest) = dst.as_chunks_mut::<256>();
    let (stiles, srest) = src.as_chunks::<256>();
    for (dtile, stile) in dtiles.iter_mut().zip(stiles) {
        let (dl, _) = dtile.as_chunks_mut::<64>();
        let (sl, _) = stile.as_chunks::<64>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s), fwd);
            let p_aes = scale_aes_512(x_aes, _mm512_shuffle_epi8(x_aes, swap), same, cross);
            _mm512_storeu_si512(d, _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
        }
    }
    let (dlanes, drest) = drest.as_chunks_mut::<64>();
    let (slanes, srest) = srest.as_chunks::<64>();
    for (d, s) in dlanes.iter_mut().zip(slanes) {
        let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s), fwd);
        let p_aes = scale_aes_512(x_aes, _mm512_shuffle_epi8(x_aes, swap), same, cross);
        _mm512_storeu_si512(d, _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv));
    }
    if !drest.is_empty() {
        gfni::mul_into_gfni(token.v3_gfni_crypto(), drest, coeff, srest);
    }
}

#[archmage::attune(v4x, import_intrinsics)]
fn scatter_group_512<const N: usize>(
    rows: [&mut [u8]; N],
    row_len: usize,
    coeffs: [TowerCoeff; N],
    src: &[u8],
    fwd: __m512i,
    inv: __m512i,
    swap: __m512i,
) {
    let mut same = [_mm512_setzero_si512(); N];
    let mut cross = [_mm512_setzero_si512(); N];
    for (k, coeff) in coeffs.iter().enumerate() {
        let (same_w, cross_w) = broadcast_words(*coeff);
        same[k] = _mm512_set1_epi16(same_w);
        cross[k] = _mm512_set1_epi16(cross_w);
    }
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    let tail_start = src_lanes.len() * 64;
    for (w, src_lane) in src_lanes.iter().enumerate() {
        let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(src_lane), fwd);
        let sw_aes = _mm512_shuffle_epi8(x_aes, swap);
        let offset = w * 64;
        for k in 0..N {
            let p_aes = scale_aes_512(x_aes, sw_aes, same[k], cross[k]);
            let p = _mm512_gf2p8affine_epi64_epi8::<0>(p_aes, inv);
            let dst_lane: &mut [u8; 64] = (&mut rows[k][offset..offset + 64])
                .try_into()
                .expect("64-byte scatter lane");
            let d = _mm512_loadu_si512(&*dst_lane);
            _mm512_storeu_si512(dst_lane, _mm512_xor_si512(d, p));
        }
    }
    if !src_tail.is_empty() {
        for (k, coeff) in coeffs.iter().enumerate() {
            gfni::mul_add_gfni_compact(&mut rows[k][tail_start..row_len], *coeff, src_tail);
        }
    }
}

/// `rows[j] ^= coeffs[j] * src` over `FanPaar16` using 64-byte AVX-512 + GFNI lanes.
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.count()` rows of `row_len`
/// even bytes and `row_len == src.len()`.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_scatter_avx512(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    coeffs: &(impl FpCoeffs + ?Sized),
    src: &[u8],
) {
    check_elements("fan_paar::gf16::mul_add_scatter_avx512", row_len);
    assert_eq!(
        row_len,
        src.len(),
        "fan_paar::gf16::mul_add_scatter_avx512: row_len is {row_len} bytes but src is {} bytes",
        src.len(),
    );
    let count = coeffs.count();
    let used = count
        .checked_mul(row_len)
        .expect("fan_paar::gf16::mul_add_scatter_avx512: row geometry overflows");
    assert!(
        rows.len() >= used,
        "fan_paar::gf16::mul_add_scatter_avx512: rows is {} bytes but {count} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    if row_len == 0 || count == 0 {
        return;
    }
    if row_len < 64 {
        return gfni::mul_add_scatter_gfni(token.v3_gfni_crypto(), rows, row_len, coeffs, src);
    }
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut j = 0;
    while j + 4 <= count {
        let group_rows: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        let group_coeffs: [TowerCoeff; 4] = core::array::from_fn(|k| coeffs.compact(j + k));
        scatter_group_512::<4>(group_rows, row_len, group_coeffs, src, fwd, inv, swap);
        j += 4;
    }
    if j + 2 <= count {
        let group_rows: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        let group_coeffs: [TowerCoeff; 2] = core::array::from_fn(|k| coeffs.compact(j + k));
        scatter_group_512::<2>(group_rows, row_len, group_coeffs, src, fwd, inv, swap);
        j += 2;
    }
    if j < count {
        let row = iter.next().expect("checked row span");
        mul_add_avx512(token, row, coeffs.compact(j).coeff, src);
    }
}

/// Fold `N` sources into `dst` in AES basis over 64-byte ZMM lanes.
#[archmage::attune(v4x, import_intrinsics)]
fn gather_group_512<const N: usize, const OVERWRITE: bool>(
    dst: &mut [u8],
    coeffs: [TowerCoeff; N],
    srcs: [&[u8]; N],
    fwd: __m512i,
    inv: __m512i,
    swap: __m512i,
) {
    let mut same = [_mm512_setzero_si512(); N];
    let mut cross = [_mm512_setzero_si512(); N];
    for (k, coeff) in coeffs.iter().enumerate() {
        let (same_w, cross_w) = broadcast_words(*coeff);
        same[k] = _mm512_set1_epi16(same_w);
        cross[k] = _mm512_set1_epi16(cross_w);
    }
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let tail_start = dst_lanes.len() * 64;
    for (w, dst_lane) in dst_lanes.iter_mut().enumerate() {
        let mut acc_aes = _mm512_setzero_si512();
        for (k, &src) in srcs.iter().enumerate() {
            let (src_lanes, _) = src.as_chunks::<64>();
            let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(&src_lanes[w]), fwd);
            let sw_aes = _mm512_shuffle_epi8(x_aes, swap);
            acc_aes = _mm512_xor_si512(acc_aes, scale_aes_512(x_aes, sw_aes, same[k], cross[k]));
        }
        let sum = _mm512_gf2p8affine_epi64_epi8::<0>(acc_aes, inv);
        let out = if OVERWRITE {
            sum
        } else {
            _mm512_xor_si512(_mm512_loadu_si512(&*dst_lane), sum)
        };
        _mm512_storeu_si512(dst_lane, out);
    }
    if !dst_tail.is_empty() {
        if OVERWRITE {
            dst_tail.fill(0);
        }
        for (k, coeff) in coeffs.iter().enumerate() {
            gfni::mul_add_gfni_compact(dst_tail, *coeff, &srcs[k][tail_start..]);
        }
    }
}

#[archmage::attune(v4x, import_intrinsics)]
fn gather_dispatch_512<const OVERWRITE: bool>(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeffs: &(impl FpCoeffs + ?Sized),
    srcs: &[&[u8]],
) {
    let count = coeffs.count();
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();
    let mut i = 0;
    let mut first = OVERWRITE;
    // ZMM gives 32 registers: 8 sources keep 16 broadcast regs plus acc/fwd/inv/swap.
    while i + 8 <= count {
        let group: [TowerCoeff; 8] = core::array::from_fn(|k| coeffs.compact(i + k));
        let mut sources: [&[u8]; 8] = [&[]; 8];
        sources.copy_from_slice(&srcs[i..i + 8]);
        if first {
            gather_group_512::<8, true>(dst, group, sources, fwd, inv, swap);
            first = false;
        } else {
            gather_group_512::<8, false>(dst, group, sources, fwd, inv, swap);
        }
        i += 8;
    }
    if i + 4 <= count {
        let group: [TowerCoeff; 4] = core::array::from_fn(|k| coeffs.compact(i + k));
        let mut sources: [&[u8]; 4] = [&[]; 4];
        sources.copy_from_slice(&srcs[i..i + 4]);
        if first {
            gather_group_512::<4, true>(dst, group, sources, fwd, inv, swap);
            first = false;
        } else {
            gather_group_512::<4, false>(dst, group, sources, fwd, inv, swap);
        }
        i += 4;
    }
    if i + 2 <= count {
        let group: [TowerCoeff; 2] = core::array::from_fn(|k| coeffs.compact(i + k));
        let mut sources: [&[u8]; 2] = [&[]; 2];
        sources.copy_from_slice(&srcs[i..i + 2]);
        if first {
            gather_group_512::<2, true>(dst, group, sources, fwd, inv, swap);
            first = false;
        } else {
            gather_group_512::<2, false>(dst, group, sources, fwd, inv, swap);
        }
        i += 2;
    }
    if i < count {
        if first {
            mul_into_avx512(token, dst, coeffs.compact(i).coeff, srcs[i]);
        } else {
            mul_add_avx512(token, dst, coeffs.compact(i).coeff, srcs[i]);
        }
    }
}

/// `dst ^= sum(coeffs[i] * srcs[i])` over `FanPaar16` using AVX-512 + GFNI (8-source groups).
///
/// # Panics
/// Panics unless `coeffs.count() == srcs.len()` and every source matches `dst`
/// in length with an even byte count.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_gather_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeffs: &(impl FpCoeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_elements("fan_paar::gf16::mul_add_gather_avx512", dst.len());
    assert_eq!(
        coeffs.count(),
        srcs.len(),
        "fan_paar::gf16::mul_add_gather_avx512: coefficients is {} but sources is {}",
        coeffs.count(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "fan_paar::gf16::mul_add_gather_avx512: dst is {} bytes but source {index} is {} bytes",
            dst.len(),
            src.len(),
        );
    }
    if dst.is_empty() || srcs.is_empty() {
        return;
    }
    if dst.len() < 64 {
        return gfni::mul_add_gather_gfni(token.v3_gfni_crypto(), dst, coeffs, srcs);
    }
    gather_dispatch_512::<false>(token, dst, coeffs, srcs);
}

/// `dst = sum(coeffs[i] * srcs[i])` over `FanPaar16` using AVX-512 + GFNI (8-source groups).
///
/// # Panics
/// Panics unless `coeffs.count() == srcs.len()` and every source matches `dst`
/// in length with an even byte count.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_gather_avx512(
    token: archmage::X64V4xToken,
    dst: &mut [u8],
    coeffs: &(impl FpCoeffs + ?Sized),
    srcs: &[&[u8]],
) {
    check_elements("fan_paar::gf16::mul_into_gather_avx512", dst.len());
    assert_eq!(
        coeffs.count(),
        srcs.len(),
        "fan_paar::gf16::mul_into_gather_avx512: coefficients is {} but sources is {}",
        coeffs.count(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            dst.len(),
            src.len(),
            "fan_paar::gf16::mul_into_gather_avx512: dst is {} bytes but source {index} is {} bytes",
            dst.len(),
            src.len(),
        );
    }
    if dst.is_empty() {
        return;
    }
    if srcs.is_empty() {
        dst.fill(0);
        return;
    }
    if dst.len() < 64 {
        return gfni::mul_into_gather_gfni(token.v3_gfni_crypto(), dst, coeffs, srcs);
    }
    gather_dispatch_512::<true>(token, dst, coeffs, srcs);
}

/// Safe `N`-row AVX-512 matrix group over 128-byte (two-ZMM-lane) tiles.
#[archmage::attune(v4x, import_intrinsics)]
fn matrix_group_512<const N: usize, const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    mut rows: [&mut [u8]; N],
    first: usize,
    span: usize,
    terms: &M,
    fwd: __m512i,
    inv: __m512i,
    swap: __m512i,
) {
    const TERM_BLOCK: usize = 32;
    let full = span / 64 * 64;
    let full2 = span / 128 * 128;
    for block_start in (0..terms.len()).step_by(TERM_BLOCK) {
        let block_len = (terms.len() - block_start).min(TERM_BLOCK);
        let overwrite_block = OVERWRITE && block_start == 0;
        let mut factors: [[(__m512i, __m512i); N]; TERM_BLOCK] =
            core::array::from_fn(|_| [(_mm512_setzero_si512(), _mm512_setzero_si512()); N]);
        for (t, group) in factors.iter_mut().enumerate().take(block_len) {
            for (k, pair) in group.iter_mut().enumerate() {
                let (same, cross) = broadcast_words(terms.coefficient(block_start + t, first + k));
                *pair = (_mm512_set1_epi16(same), _mm512_set1_epi16(cross));
            }
        }
        for offset in (0..full2).step_by(128) {
            let mut acc0 = [_mm512_setzero_si512(); N];
            let mut acc1 = [_mm512_setzero_si512(); N];
            for (t, group) in factors.iter().enumerate().take(block_len) {
                let src = terms.source(block_start + t);
                let s0: &[u8; 64] = src[offset..offset + 64].try_into().expect("64-byte lane");
                let s1: &[u8; 64] = src[offset + 64..offset + 128]
                    .try_into()
                    .expect("64-byte lane");
                let x0 = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s0), fwd);
                let x1 = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s1), fwd);
                let sw0 = _mm512_shuffle_epi8(x0, swap);
                let sw1 = _mm512_shuffle_epi8(x1, swap);
                for (k, &(same, cross)) in group.iter().enumerate() {
                    acc0[k] = _mm512_xor_si512(acc0[k], scale_aes_512(x0, sw0, same, cross));
                    acc1[k] = _mm512_xor_si512(acc1[k], scale_aes_512(x1, sw1, same, cross));
                }
            }
            for k in 0..N {
                let p0 = _mm512_gf2p8affine_epi64_epi8::<0>(acc0[k], inv);
                let p1 = _mm512_gf2p8affine_epi64_epi8::<0>(acc1[k], inv);
                let d0: &mut [u8; 64] = (&mut rows[k][offset..offset + 64])
                    .try_into()
                    .expect("64-byte lane");
                let out0 = if overwrite_block {
                    p0
                } else {
                    _mm512_xor_si512(_mm512_loadu_si512(&*d0), p0)
                };
                _mm512_storeu_si512(d0, out0);
                let d1: &mut [u8; 64] = (&mut rows[k][offset + 64..offset + 128])
                    .try_into()
                    .expect("64-byte lane");
                let out1 = if overwrite_block {
                    p1
                } else {
                    _mm512_xor_si512(_mm512_loadu_si512(&*d1), p1)
                };
                _mm512_storeu_si512(d1, out1);
            }
        }
        if full2 < full {
            let offset = full2;
            let mut acc = [_mm512_setzero_si512(); N];
            for (t, group) in factors.iter().enumerate().take(block_len) {
                let src = terms.source(block_start + t);
                let s: &[u8; 64] = src[offset..offset + 64].try_into().expect("64-byte lane");
                let x = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_loadu_si512(s), fwd);
                let sw = _mm512_shuffle_epi8(x, swap);
                for (k, &(same, cross)) in group.iter().enumerate() {
                    acc[k] = _mm512_xor_si512(acc[k], scale_aes_512(x, sw, same, cross));
                }
            }
            for k in 0..N {
                let p = _mm512_gf2p8affine_epi64_epi8::<0>(acc[k], inv);
                let d: &mut [u8; 64] = (&mut rows[k][offset..offset + 64])
                    .try_into()
                    .expect("64-byte lane");
                let out = if overwrite_block {
                    p
                } else {
                    _mm512_xor_si512(_mm512_loadu_si512(&*d), p)
                };
                _mm512_storeu_si512(d, out);
            }
        }
        if full < span {
            for (k, row) in rows.iter_mut().enumerate() {
                let tail = &mut row[full..span];
                if overwrite_block {
                    tail.fill(0);
                }
                for term in block_start..block_start + block_len {
                    gfni::mul_add_gfni_compact(
                        tail,
                        terms.coefficient(term, first + k),
                        &terms.source(term)[full..span],
                    );
                }
            }
        }
    }
}

/// Accumulate a `Matrix<TowerCoeff>` provider into contiguous `FanPaar16` rows (AVX-512).
///
/// # Panics
/// Panics if `row_len` is odd, `nrows * row_len` overflows, or `rows` is too short.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_512::<false, M>(token, rows, row_len, nrows, terms);
}

/// Overwrite counterpart of [`mul_add_matrix_avx512_with`].
///
/// # Panics
/// Panics if `row_len` is odd, `nrows * row_len` overflows, or `rows` is too short.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    mul_matrix_contiguous_512::<true, M>(token, rows, row_len, nrows, terms);
}

#[archmage::attune(v4x, import_intrinsics)]
fn mul_matrix_contiguous_512<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &M,
) {
    check_elements("fan_paar::gf16::mul_matrix_avx512_with", row_len);
    if row_len == 0 || nrows == 0 || (!OVERWRITE && terms.len() == 0) {
        return;
    }
    let used = nrows
        .checked_mul(row_len)
        .expect("fan_paar::gf16::mul_matrix_avx512_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "fan_paar::gf16::mul_matrix_avx512_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    if terms.len() == 0 {
        if OVERWRITE {
            rows[..used].fill(0);
        }
        return;
    }
    let mut span = row_len;
    for term in 0..terms.len() {
        span = span.min(terms.source(term).len());
    }
    if span == 0 {
        return;
    }
    if span < 64 {
        if OVERWRITE {
            return gfni::mul_into_matrix_gfni_with(
                token.v3_gfni_crypto(),
                rows,
                row_len,
                nrows,
                terms,
            );
        }
        return gfni::mul_add_matrix_gfni_with(token.v3_gfni_crypto(), rows, row_len, nrows, terms);
    }
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();
    let mut iter = rows[..used].chunks_exact_mut(row_len);
    let mut first = 0;
    while first + 4 <= nrows {
        let group: [&mut [u8]; 4] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        matrix_group_512::<4, OVERWRITE, M>(group, first, span, terms, fwd, inv, swap);
        first += 4;
    }
    if first + 2 <= nrows {
        let group: [&mut [u8]; 2] =
            core::array::from_fn(|_| iter.next().expect("checked row span"));
        matrix_group_512::<2, OVERWRITE, M>(group, first, span, terms, fwd, inv, swap);
        first += 2;
    }
    if first < nrows {
        let group: [&mut [u8]; 1] = [iter.next().expect("checked row span")];
        matrix_group_512::<1, OVERWRITE, M>(group, first, span, terms, fwd, inv, swap);
    }
}

/// Accumulate a `Matrix<TowerCoeff>` provider into independent `FanPaar16` row slices (AVX-512).
///
/// # Panics
/// Panics unless every destination and source slice shares the same even length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_matrix_rows_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_512::<false, M>(token, dsts, terms);
}

/// Overwrite counterpart of [`mul_add_matrix_rows_avx512_with`].
///
/// # Panics
/// Panics unless every destination and source slice shares the same even length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_matrix_rows_avx512_with<M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    mul_matrix_rows_512::<true, M>(token, dsts, terms);
}

#[archmage::attune(v4x, import_intrinsics)]
fn mul_matrix_rows_512<const OVERWRITE: bool, M: Matrix<TowerCoeff> + ?Sized>(
    token: archmage::X64V4xToken,
    dsts: &mut [&mut [u8]],
    terms: &M,
) {
    if dsts.is_empty() {
        return;
    }
    let row_len = dsts[0].len();
    check_elements("fan_paar::gf16::mul_matrix_rows_avx512_with", row_len);
    for dst in dsts.iter() {
        assert_eq!(dst.len(), row_len);
    }
    for term in 0..terms.len() {
        assert_eq!(terms.source(term).len(), row_len);
    }
    if row_len == 0 {
        return;
    }
    if terms.len() == 0 {
        if OVERWRITE {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
        }
        return;
    }
    if row_len < 64 {
        if OVERWRITE {
            return gfni::mul_into_matrix_rows_gfni_with(token.v3_gfni_crypto(), dsts, terms);
        }
        return gfni::mul_add_matrix_rows_gfni_with(token.v3_gfni_crypto(), dsts, terms);
    }
    let nrows = dsts.len();
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();
    let mut rest: &mut [&mut [u8]] = dsts;
    let mut first = 0;
    while first + 4 <= nrows {
        let (head, tail) = rest.split_at_mut(4);
        let [r0, r1, r2, r3] = head else {
            unreachable!()
        };
        matrix_group_512::<4, OVERWRITE, M>(
            [r0, r1, r2, r3],
            first,
            row_len,
            terms,
            fwd,
            inv,
            swap,
        );
        rest = tail;
        first += 4;
    }
    if first + 2 <= nrows {
        let (head, tail) = rest.split_at_mut(2);
        let [r0, r1] = head else { unreachable!() };
        matrix_group_512::<2, OVERWRITE, M>([r0, r1], first, row_len, terms, fwd, inv, swap);
        rest = tail;
        first += 2;
    }
    if first < nrows {
        let [r0] = rest else { unreachable!() };
        matrix_group_512::<1, OVERWRITE, M>([r0], first, row_len, terms, fwd, inv, swap);
    }
}

#[inline]
#[archmage::attune(v4x)]
fn elem_mul_512(
    x: __m512i,
    y: __m512i,
    fwd: __m512i,
    inv: __m512i,
    swap: __m512i,
    even: __m512i,
    alpha_odd: __m512i,
) -> __m512i {
    let x_aes = _mm512_gf2p8affine_epi64_epi8::<0>(x, fwd);
    let y_aes = _mm512_gf2p8affine_epi64_epi8::<0>(y, fwd);
    let direct = _mm512_gf2p8mul_epi8(x_aes, y_aes);
    let crossed = _mm512_gf2p8mul_epi8(x_aes, _mm512_shuffle_epi8(y_aes, swap));
    let constant = _mm512_xor_si512(direct, _mm512_shuffle_epi8(direct, swap));
    let alpha_bd = _mm512_gf2p8mul_epi8(direct, alpha_odd);
    let extension = _mm512_xor_si512(
        _mm512_xor_si512(crossed, _mm512_shuffle_epi8(crossed, swap)),
        alpha_bd,
    );
    let prod_aes = _mm512_xor_si512(
        _mm512_and_si512(constant, even),
        _mm512_andnot_si512(even, extension),
    );
    _mm512_gf2p8affine_epi64_epi8::<0>(prod_aes, inv)
}

/// `dst[i] = a[i] * b[i]` over `FanPaar16` using 64-byte AVX-512 + GFNI lanes.
///
/// # Panics
/// Panics unless all three slices share the same even byte length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(token: archmage::X64V4xToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_elements("fan_paar::gf16::mul_elementwise_avx512", dst.len());
    assert_eq!(
        dst.len(),
        a.len(),
        "fan_paar::gf16::mul_elementwise_avx512: dst is {} bytes but a is {} bytes",
        dst.len(),
        a.len(),
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "fan_paar::gf16::mul_elementwise_avx512: dst is {} bytes but b is {} bytes",
        dst.len(),
        b.len(),
    );
    if dst.len() < 64 {
        return gfni::mul_elementwise_gfni(token.v3_gfni_crypto(), dst, a, b);
    }
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();
    let even = _mm512_set1_epi16(0x00ff);
    let alpha_odd = _mm512_set1_epi16(i16::from_ne_bytes([0, FP_ALPHA_AES]));
    let (dlanes, drest) = dst.as_chunks_mut::<64>();
    let (alanes, arest) = a.as_chunks::<64>();
    let (blanes, brest) = b.as_chunks::<64>();
    for ((dl, al), bl) in dlanes.iter_mut().zip(alanes).zip(blanes) {
        let p = elem_mul_512(
            _mm512_loadu_si512(al),
            _mm512_loadu_si512(bl),
            fwd,
            inv,
            swap,
            even,
            alpha_odd,
        );
        _mm512_storeu_si512(dl, p);
    }
    if !drest.is_empty() {
        gfni::mul_elementwise_gfni(token.v3_gfni_crypto(), drest, arest, brest);
    }
}

/// `dst[i] *= src[i]` over `FanPaar16` using 64-byte AVX-512 + GFNI lanes.
///
/// # Panics
/// Panics unless both slices share the same even byte length.
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(token: archmage::X64V4xToken, dst: &mut [u8], src: &[u8]) {
    check_elements("fan_paar::gf16::mul_elementwise_assign_avx512", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "fan_paar::gf16::mul_elementwise_assign_avx512: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    if dst.len() < 64 {
        return gfni::mul_elementwise_assign_gfni(token.v3_gfni_crypto(), dst, src);
    }
    let fwd = _mm512_set1_epi64(FP_TO_AES_FWD.cast_signed());
    let inv = _mm512_set1_epi64(FP_TO_AES_INV.cast_signed());
    let swap = swap_mask_512();
    let even = _mm512_set1_epi16(0x00ff);
    let alpha_odd = _mm512_set1_epi16(i16::from_ne_bytes([0, FP_ALPHA_AES]));
    let (dlanes, drest) = dst.as_chunks_mut::<64>();
    let (slanes, srest) = src.as_chunks::<64>();
    for (dl, sl) in dlanes.iter_mut().zip(slanes) {
        let p = elem_mul_512(
            _mm512_loadu_si512(&*dl),
            _mm512_loadu_si512(sl),
            fwd,
            inv,
            swap,
            even,
            alpha_odd,
        );
        _mm512_storeu_si512(dl, p);
    }
    if !drest.is_empty() {
        gfni::mul_elementwise_assign_gfni(token.v3_gfni_crypto(), drest, srest);
    }
}
