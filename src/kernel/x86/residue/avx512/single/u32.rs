//! Four-byte-lane single-row AVX-512 kernels for the generic residue rows.
//!
//! Narrow-Barrett elementwise products and Shoup fixed-coefficient
//! products over four-byte lanes: sixteen lanes per 64-byte vector body,
//! scalar tails past the body. The shared vector helpers
//! (`normalize_avx512`, `narrow_avx512`, `combine_halves_avx512`,
//! `add_mod_avx512`) live in the parent module. Entries are safe
//! capability-token functions taking an `X64V4Token` and validating their
//! own geometry.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::super::{
    add_mod_avx512, combine_halves_avx512, narrow_avx512, normalize_avx512, sub_mod_avx512,
};
use crate::kernel::proven_checks::check_equal;
use crate::kernel::residue::PreparedResidue;
use crate::kernel::x86::residue::U32Params;

// ---------------------------------------------------------------------------
// u32 elementwise (narrow Barrett)
// ---------------------------------------------------------------------------

/// `dst[i] = a[i] * b[i] (mod p)` over four-byte residue lanes, AVX-512.
///
/// Sixteen lanes per vector through the narrow Barrett form. Each product's
/// low and high 32-bit halves come from `vpmuludq` on the even and odd
/// lanes, the `b` factor normalizes once per vector so every product sits
/// below `2^32 * P`, and each product reduces before recombination.
/// Every input lane bit pattern is legal: the `b` lanes normalize on load
/// and every stored lane is canonical.
///
/// # Panics
///
/// Panics unless all three buffers match in length (whole four-byte lanes).
#[allow(
    clippy::used_underscore_binding,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_possible_truncation
)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_avx512(
    _token: archmage::X64V4Token,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    params: U32Params,
) {
    check_geometry_u32(
        "residue::avx512::single::u32::mul_elementwise_avx512",
        dst.len(),
        "a",
        a.len(),
    );
    check_geometry_u32(
        "residue::avx512::single::u32::mul_elementwise_avx512",
        dst.len(),
        "b",
        b.len(),
    );
    let p = _mm512_set1_epi64(params.p as u64 as i64);
    let mu = _mm512_set1_epi64(params.barrett_mu as u64 as i64);
    let norm_mu = _mm512_set1_epi64(u64::from(params.norm_mu) as i64);
    let p32 = _mm512_set1_epi32(params.p as i32);
    let shift = params.shift as i32;
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for ((dst_lane, a_lane), b_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        let va = _mm512_loadu_si512(a_lane);
        let vb = normalize_avx512(_mm512_loadu_si512(b_lane), norm_mu, p32);
        _mm512_storeu_si512(dst_lane, multiply(va, vb, mu, p, shift));
    }
    tail_mul(dst_tail, a_tail, b_tail, params.p);
}

/// `dst[i] = dst[i] * src[i] (mod p)` over four-byte residue lanes, AVX-512.
///
/// The in-place form of [`mul_elementwise_avx512`]: the `src` lanes
/// normalize on load and every stored lane is canonical.
///
/// # Panics
///
/// Panics if the slices differ in length or hold a partial four-byte lane
/// width.
#[allow(
    clippy::used_underscore_binding,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_possible_truncation
)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_avx512(
    _token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    params: U32Params,
) {
    check_geometry_u32(
        "residue::avx512::single::u32::mul_elementwise_assign_avx512",
        dst.len(),
        "src",
        src.len(),
    );
    let p = _mm512_set1_epi64(params.p as u64 as i64);
    let mu = _mm512_set1_epi64(params.barrett_mu as u64 as i64);
    let norm_mu = _mm512_set1_epi64(u64::from(params.norm_mu) as i64);
    let p32 = _mm512_set1_epi32(params.p as i32);
    let shift = params.shift as i32;
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (dst_lane, src_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let vd = _mm512_loadu_si512(&*dst_lane);
        let vs = normalize_avx512(_mm512_loadu_si512(src_lane), norm_mu, p32);
        _mm512_storeu_si512(dst_lane, multiply(vd, vs, mu, p, shift));
    }
    tail_mul_assign(dst_tail, src_tail, params.p);
}

/// Inner product `sum(a[i] * b[i]) (mod p)` over four-byte residue lanes, AVX-512.
///
/// Sixteen lanes per vector through the narrow Barrett form and modular lane
/// accumulator. Every input lane bit pattern is legal and the scalar result
/// is canonical `< p`.
///
/// # Panics
/// Panics if the slices differ in length or hold a partial four-byte lane.
#[allow(
    clippy::used_underscore_binding,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_possible_truncation
)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_avx512(
    _token: archmage::X64V4Token,
    a: &[u8],
    b: &[u8],
    params: U32Params,
) -> u32 {
    check_equal(
        "residue::avx512::single::u32::dot_product_avx512",
        "a",
        a.len(),
        "b",
        b.len(),
    );
    assert!(
        a.len().is_multiple_of(4),
        "residue::avx512::single::u32::dot_product_avx512: lane width is 4 bytes but the buffer is {} bytes",
        a.len()
    );
    let wide = u64::from(params.p);
    let p64 = _mm512_set1_epi64(wide as i64);
    let p_m1 = _mm512_set1_epi64((wide - 1) as i64);
    let mu = _mm512_set1_epi64(params.barrett_mu as u64 as i64);
    let norm_mu = _mm512_set1_epi64(u64::from(params.norm_mu) as i64);
    let p32 = _mm512_set1_epi32(params.p as i32);
    let shift = params.shift as i32;
    let mut acc = _mm512_setzero_si512();
    let (a_lanes, a_tail) = a.as_chunks::<64>();
    let (b_lanes, b_tail) = b.as_chunks::<64>();
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        let va = _mm512_loadu_si512(a_lane);
        let vb = normalize_avx512(_mm512_loadu_si512(b_lane), norm_mu, p32);
        let prod = multiply(va, vb, mu, p64, shift);
        acc = add_mod_avx512(acc, prod, p64, p_m1);
    }
    let mut lanes = [0u8; 64];
    _mm512_storeu_si512(&mut lanes, acc);
    let mut sum = 0u64;
    for chunk in lanes.chunks_exact(4) {
        sum += u64::from(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    for (x, y) in a_tail.chunks_exact(4).zip(b_tail.chunks_exact(4)) {
        let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % wide;
        let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % wide;
        sum += (x * y) % wide;
    }
    (sum % wide) as u32
}

// ---------------------------------------------------------------------------
// u32 fixed-coefficient (Shoup)
// ---------------------------------------------------------------------------

/// `dst[i] = src[i] * c mod P` from the Shoup quotient
/// `q = floor(c * 2^32 / P)`, over four-byte lanes.
///
/// The widened 64-bit path keeps the remainder exact in `[0, 2P)` for
/// arbitrary raw lanes; eight widened lanes per set combine back to sixteen
/// `u32` outputs. Serves every four-byte modulus.
///
/// # Panics
///
/// Panics unless `dst` and `src` have equal lengths holding whole
/// four-byte lanes.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_into_avx512(
    _token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    c: u32,
    q: u32,
    p: u32,
) {
    check_geometry_u32(
        "residue::avx512::single::u32::mul_into_avx512",
        dst.len(),
        "src",
        src.len(),
    );
    let cv = _mm512_set1_epi32(c as i32);
    let qv = _mm512_set1_epi32(q as i32);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, _) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let v = _mm512_loadu_si512(s);
        let vo = _mm512_shuffle_epi32::<0xB1>(v);
        let re = shoup64(_mm512_mul_epu32(v, cv), _mm512_mul_epu32(v, qv), p64, p_m1);
        let ro = shoup64(
            _mm512_mul_epu32(vo, cv),
            _mm512_mul_epu32(vo, qv),
            p64,
            p_m1,
        );
        _mm512_storeu_si512(d, combine_halves_avx512(re, ro));
    }
    for (d, s) in dst_tail.chunks_exact_mut(4).zip(src_tail_u32(src)) {
        let x = u32::from_le_bytes(s.as_ref().try_into().unwrap());
        d.copy_from_slice(&scalar_shoup32(x, c, q, p).to_le_bytes());
    }
}

/// `dst[i] += src[i] * c mod P` through the Shoup pair.
///
/// The raw destination lane normalizes through one Barrett quotient
/// estimate and joins the canonical product in 64-bit lanes, where the
/// sum cannot wrap; the output is canonical. Serves every four-byte
/// modulus.
///
/// # Panics
///
/// Panics unless `dst` and `src` have equal lengths holding whole
/// four-byte lanes.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_add_avx512(
    _token: archmage::X64V4Token,
    dst: &mut [u8],
    src: &[u8],
    c: u32,
    q: u32,
    p: u32,
) {
    check_geometry_u32(
        "residue::avx512::single::u32::mul_add_avx512",
        dst.len(),
        "src",
        src.len(),
    );
    let cv = _mm512_set1_epi32(c as i32);
    let qv = _mm512_set1_epi32(q as i32);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p as i32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, _) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let normed = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        let v = _mm512_loadu_si512(s);
        let vo = _mm512_shuffle_epi32::<0xB1>(v);
        let re = shoup64(_mm512_mul_epu32(v, cv), _mm512_mul_epu32(v, qv), p64, p_m1);
        let ro = shoup64(
            _mm512_mul_epu32(vo, cv),
            _mm512_mul_epu32(vo, qv),
            p64,
            p_m1,
        );
        let prod = combine_halves_avx512(re, ro);
        // Both halves are canonical, so one carry-aware 32-bit add
        // canonicalizes their sum.
        _mm512_storeu_si512(d, add_mod_avx512(normed, prod, p64, p_m1));
    }
    let wide = u64::from(p);
    for (d, s) in dst_tail.chunks_exact_mut(4).zip(src_tail_u32(src)) {
        let acc = u64::from(u32::from_le_bytes(d.as_ref().try_into().unwrap())) % wide;
        let x = u32::from_le_bytes(s.as_ref().try_into().unwrap());
        let sum = acc + u64::from(scalar_shoup32(x, c, q, p));
        d.copy_from_slice(
            &u32::try_from(if sum >= wide { sum - wide } else { sum })
                .expect("shoup tail below P")
                .to_le_bytes(),
        );
    }
}

/// `dst[i] = dst[i] * c mod P` through the Shoup pair.
///
/// Arbitrary raw lanes reduce in place; the output is canonical. Serves
/// every four-byte modulus.
///
/// # Panics
///
/// Panics if `dst` holds a partial four-byte lane.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_assign_avx512(_token: archmage::X64V4Token, dst: &mut [u8], c: u32, q: u32, p: u32) {
    assert!(
        dst.len().is_multiple_of(4),
        "residue::avx512::single::u32::mul_assign_avx512: dst lane width is 4 bytes but the buffer is {} bytes",
        dst.len()
    );
    let cv = _mm512_set1_epi32(c as i32);
    let qv = _mm512_set1_epi32(q as i32);
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    for d in dst_lanes.iter_mut() {
        let v = _mm512_loadu_si512(&*d);
        let vo = _mm512_shuffle_epi32::<0xB1>(v);
        let re = shoup64(_mm512_mul_epu32(v, cv), _mm512_mul_epu32(v, qv), p64, p_m1);
        let ro = shoup64(
            _mm512_mul_epu32(vo, cv),
            _mm512_mul_epu32(vo, qv),
            p64,
            p_m1,
        );
        _mm512_storeu_si512(d, combine_halves_avx512(re, ro));
    }
    for d in dst_tail.chunks_exact_mut(4) {
        let x = u32::from_le_bytes(d.as_ref().try_into().unwrap());
        d.copy_from_slice(&scalar_shoup32(x, c, q, p).to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// Word modular add/sub
// ---------------------------------------------------------------------------

/// The portable tail: canonicalize both raw words, then modular add.
#[allow(clippy::cast_possible_truncation)]
fn tail_add(dest: &mut [u8], src: &[u8], modulus: u32) {
    let wide = u64::from(modulus);
    for (lane, word) in dest.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let a = u64::from(u32::from_le_bytes(lane.try_into().unwrap())) % wide;
        let b = u64::from(u32::from_le_bytes(word.try_into().unwrap())) % wide;
        let sum = a + b;
        lane.copy_from_slice(
            &u32::try_from(if sum >= wide { sum - wide } else { sum })
                .expect("modular tail below P")
                .to_le_bytes(),
        );
    }
}

/// The portable tail: canonicalize both raw words, then modular subtract.
#[allow(clippy::cast_possible_truncation)]
fn tail_sub(dest: &mut [u8], src: &[u8], modulus: u32) {
    let wide = u64::from(modulus);
    for (lane, word) in dest.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let a = u64::from(u32::from_le_bytes(lane.try_into().unwrap())) % wide;
        let b = u64::from(u32::from_le_bytes(word.try_into().unwrap())) % wide;
        let diff = if a >= b { a - b } else { a + wide - b };
        lane.copy_from_slice(
            &u32::try_from(diff)
                .expect("modular tail below P")
                .to_le_bytes(),
        );
    }
}

/// `dst[i] = dst[i] + src[i] (mod p)` over four-byte residue lanes, AVX-512.
///
/// Sixteen lanes per vector. Both operands canonicalize on load through the
/// portable Barrett quotient estimate, so every raw lane bit pattern is
/// legal; one carry-aware 32-bit add and unsigned comparison canonicalize
/// each sum. Every stored lane is canonical.
///
/// # Panics
///
/// Panics unless `dst` and `src` have equal lengths holding whole
/// four-byte lanes.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn add_assign_avx512(_token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u32) {
    check_geometry_u32(
        "residue::avx512::single::u32::add_assign_avx512",
        dst.len(),
        "src",
        src.len(),
    );
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p as i32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        let b = normalize_avx512(_mm512_loadu_si512(s), norm_mu, p32);
        _mm512_storeu_si512(d, add_mod_avx512(a, b, p64, p_m1));
    }
    tail_add(dst_tail, src_tail, p);
}

/// `dst[i] = dst[i] - src[i] (mod p)` over four-byte residue lanes, AVX-512.
///
/// Sixteen lanes per vector. Both operands canonicalize on load through the
/// portable Barrett quotient estimate, so every raw lane bit pattern is
/// legal; each 32-bit difference borrows exactly when the source lane
/// exceeds the destination lane, and one unsigned comparison adds `p`
/// back. Every stored lane is canonical.
///
/// # Panics
///
/// Panics unless `dst` and `src` have equal lengths holding whole
/// four-byte lanes.
#[allow(clippy::cast_possible_wrap, clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn sub_assign_avx512(_token: archmage::X64V4Token, dst: &mut [u8], src: &[u8], p: u32) {
    check_geometry_u32(
        "residue::avx512::single::u32::sub_assign_avx512",
        dst.len(),
        "src",
        src.len(),
    );
    let p64 = _mm512_set1_epi64(i64::from(p));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p as i32);
    let (dst_lanes, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_lanes, src_tail) = src.as_chunks::<64>();
    for (d, s) in dst_lanes.iter_mut().zip(src_lanes) {
        let a = normalize_avx512(_mm512_loadu_si512(&*d), norm_mu, p32);
        let b = normalize_avx512(_mm512_loadu_si512(s), norm_mu, p32);
        _mm512_storeu_si512(d, sub_mod_avx512(a, b, p64));
    }
    tail_sub(dst_tail, src_tail, p);
}

/// Whole-lane geometry: paired equality plus the four-byte lane width.
fn check_geometry_u32(name: &str, dst_len: usize, other_name: &str, other_len: usize) {
    check_equal(name, "dst", dst_len, other_name, other_len);
    assert!(
        dst_len.is_multiple_of(4),
        "{name}: dst lane width is 4 bytes but the buffer is {dst_len} bytes"
    );
}

/// The sub-vector tail of whole four-byte lanes past the 64-byte vector body.
fn src_tail_u32(src: &[u8]) -> impl Iterator<Item = &[u8; 4]> {
    let (_, tail) = src.as_chunks::<64>();
    tail.chunks_exact(4).map(|lane| {
        lane.try_into()
            .expect("residue u32: tail holds whole four-byte lanes")
    })
}

/// `a * b (mod p)` over sixteen lanes, `b` canonical, products exact.
#[archmage::attune(v4)]
fn multiply(a: __m512i, b: __m512i, mu: __m512i, p: __m512i, shift: i32) -> __m512i {
    let e = _mm512_mul_epu32(a, b);
    let o = _mm512_mul_epu32(_mm512_srli_epi64::<32>(a), _mm512_srli_epi64::<32>(b));
    let re = narrow_avx512(e, mu, p, shift);
    let ro = narrow_avx512(o, mu, p, shift);
    _mm512_or_si512(re, _mm512_slli_epi64::<32>(ro))
}

#[allow(clippy::many_single_char_names, clippy::cast_possible_truncation)]
#[must_use]
fn scalar_shoup32(x: u32, c: u32, q: u32, p: u32) -> u32 {
    let v = u64::from(x) * u64::from(c) - ((u64::from(x) * u64::from(q)) >> 32) * u64::from(p);
    (if v >= u64::from(p) {
        v - u64::from(p)
    } else {
        v
    }) as u32
}

/// Shoup reduction of one 64-bit widened lane set: `U = xq >> 32`,
/// `v = xc - U*P` in `[0, 2P)`, one conditional subtract.
#[archmage::attune(v4)]
#[must_use]
fn shoup64(xc: __m512i, xq: __m512i, p64: __m512i, p_m1: __m512i) -> __m512i {
    let u = _mm512_srli_epi64::<32>(xq);
    let v = _mm512_sub_epi64(xc, _mm512_mul_epu32(u, p64));
    _mm512_mask_sub_epi64(
        v,
        _mm512_cmp_epu64_mask::<{ _MM_CMPINT_NLE }>(v, p_m1),
        v,
        p64,
    )
}

/// Truncated quotient helper: `floor(2^32 / p)`.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
fn norm_mu32(p: u32) -> u32 {
    ((1u128 << 32) / u128::from(p)) as u32
}

/// The portable elementwise tail: reduce both raw u32 lanes, multiply, reduce.
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn tail_mul(dest: &mut [u8], left: &[u8], right: &[u8], modulus: u32) {
    let wide = u64::from(modulus);
    for ((lane, x), y) in dest
        .chunks_exact_mut(4)
        .zip(left.chunks_exact(4))
        .zip(right.chunks_exact(4))
    {
        let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % wide;
        let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % wide;
        lane.copy_from_slice(&((x * y % wide) as u32).to_le_bytes());
    }
}

/// The portable in-place elementwise tail: `dst[i] = dst[i] * src[i]`.
#[allow(clippy::cast_possible_truncation)]
fn tail_mul_assign(dest: &mut [u8], src: &[u8], modulus: u32) {
    let wide = u64::from(modulus);
    for (lane, word) in dest.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let x = u64::from(u32::from_le_bytes(lane.try_into().unwrap())) % wide;
        let y = u64::from(u32::from_le_bytes(word.try_into().unwrap())) % wide;
        lane.copy_from_slice(&((x * y % wide) as u32).to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// u32 radix-2 DIT butterfly stage
// ---------------------------------------------------------------------------

/// Whole-block butterfly geometry: a positive whole-lane row width, a
/// nonempty twiddle table, and a whole number of `2 * half`-row blocks.
fn check_stage_geometry(name: &str, rows_len: usize, row_width: usize, half: usize) {
    assert!(
        row_width > 0 && row_width.is_multiple_of(4),
        "{name}: row_width is {row_width}, not a positive whole four-byte lane width"
    );
    assert!(half > 0, "{name}: twiddles is empty");
    let block = half
        .checked_mul(row_width)
        .and_then(|bytes| bytes.checked_mul(2))
        .unwrap_or_else(|| panic!("{name}: the block byte length overflows usize"));
    assert!(
        rows_len.is_multiple_of(block),
        "{name}: rows of {rows_len} bytes is not a whole number of {block}-byte blocks"
    );
}

/// The portable tail of one butterfly row pair: reduce both raw words, take
/// the high lane's Shoup product, then modular add and subtract.
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn tail_butterfly(low: &mut [u8], high: &mut [u8], c: u32, q: u32, modulus: u32) {
    let wide = u64::from(modulus);
    for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
        let u = u64::from(u32::from_le_bytes(l.as_ref().try_into().unwrap())) % wide;
        let v = u32::from_le_bytes(h.as_ref().try_into().unwrap());
        let w = u64::from(scalar_shoup32(v, c, q, modulus));
        let sum = u + w;
        l.copy_from_slice(
            &u32::try_from(if sum >= wide { sum - wide } else { sum })
                .expect("butterfly tail below P")
                .to_le_bytes(),
        );
        let diff = if u >= w { u - w } else { u + wide - w };
        h.copy_from_slice(
            &u32::try_from(diff)
                .expect("butterfly tail below P")
                .to_le_bytes(),
        );
    }
}

/// One radix-2 DIT butterfly stage over four-byte residue lanes, AVX-512.
///
/// `rows` holds whole blocks of `2 * twiddles.len()` contiguous
/// `row_len`-byte rows: `twiddles.len()` low rows followed by
/// `twiddles.len()` high rows. For every block and every `j`, the low row
/// `j` becomes `low[j] + twiddles[j] * high[j]` and the high row `j`
/// becomes `low[j] - twiddles[j] * high[j]`, all modulo `p`. Sixteen lanes
/// per vector share the fused single-pass body of [`mul_into_avx512`]: the
/// raw low lane normalizes once through the Barrett quotient estimate, the
/// raw high lane joins the Shoup product without normalizing (the widened
/// pair keeps the remainder exact for arbitrary raw lanes), and one
/// carry-aware 32-bit add and borrow-aware subtract canonicalize both
/// outputs. Every raw lane bit pattern is legal, and every stored lane is
/// canonical — zero and unit twiddles included.
///
/// # Panics
///
/// Panics if `row_len` is zero or holds a partial four-byte lane, if
/// `twiddles` is empty, or if `rows.len()` is not a whole number of
/// `2 * twiddles.len() * row_len`-byte blocks.
#[allow(
    clippy::cast_possible_wrap,
    clippy::used_underscore_binding,
    clippy::cast_possible_truncation
)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn butterfly_dit_stage_avx512(
    _token: archmage::X64V4Token,
    rows: &mut [u8],
    row_len: usize,
    twiddles: &[PreparedResidue],
    p: u32,
) {
    check_stage_geometry(
        "residue::avx512::single::u32::butterfly_dit_stage_avx512",
        rows.len(),
        row_len,
        twiddles.len(),
    );
    let p64 = _mm512_set1_epi64(i64::from(p));
    let p_m1 = _mm512_set1_epi64(i64::from(p.wrapping_sub(1)));
    let norm_mu = _mm512_set1_epi64(i64::from(norm_mu32(p)));
    let p32 = _mm512_set1_epi32(p as i32);
    let half_bytes = twiddles.len() * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        for ((low, high), &tw) in lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .zip(twiddles)
        {
            let c = tw.word as u32;
            let q = (tw.word >> 32) as u32;
            let cv = _mm512_set1_epi32(c as i32);
            let qv = _mm512_set1_epi32(q as i32);
            let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
            let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
            for (dl, dh) in low_lanes.iter_mut().zip(high_lanes.iter_mut()) {
                let u = normalize_avx512(_mm512_loadu_si512(&*dl), norm_mu, p32);
                let vh = _mm512_loadu_si512(&*dh);
                let vo = _mm512_shuffle_epi32::<0xB1>(vh);
                let re = shoup64(
                    _mm512_mul_epu32(vh, cv),
                    _mm512_mul_epu32(vh, qv),
                    p64,
                    p_m1,
                );
                let ro = shoup64(
                    _mm512_mul_epu32(vo, cv),
                    _mm512_mul_epu32(vo, qv),
                    p64,
                    p_m1,
                );
                let w = combine_halves_avx512(re, ro);
                _mm512_storeu_si512(dl, add_mod_avx512(u, w, p64, p_m1));
                _mm512_storeu_si512(dh, sub_mod_avx512(u, w, p64));
            }
            tail_butterfly(low_tail, high_tail, c, q, p);
        }
    }
}
