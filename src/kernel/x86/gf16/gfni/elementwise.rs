//! `dst[i] = a[i] * b[i]` over interleaved GF(2^16) elements.
//!
//! Both operands vary, so no coefficient becomes a table first: the base
//! field multiplies directly with `GF2P8MULB`.

use super::super::{check_elements, swap_mask_avx2};

/// `dst[i] = a[i] * b[i]` over interleaved tower elements using GFNI.
///
/// # Panics
/// Panics unless all three buffers match in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    b_raw: u8,
    _reduction: u8,
) {
    check_elements("gf16::mul_elementwise_gfni", dst.len());
    assert_eq!(
        dst.len(),
        a.len(),
        "gf16::mul_elementwise_gfni: dst is {} bytes but a is {} bytes",
        dst.len(),
        a.len(),
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "gf16::mul_elementwise_gfni: dst is {} bytes but b is {} bytes",
        dst.len(),
        b.len(),
    );
    let swap = swap_mask_avx2();
    let even = _mm256_set1_epi16(0x00ff);
    let delta_even = _mm256_set1_epi16(i16::from_ne_bytes([b_raw, 0]));
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    for ((dst_lane, x_lane), y_lane) in dst_lanes.iter_mut().zip(a_lanes).zip(b_lanes) {
        // For x=[a,b], y=[c,d]:
        // constant = ac ^ DELTA*bd
        // extension = ad ^ bc ^ bd.
        let x = _mm256_loadu_si256(x_lane);
        let y = _mm256_loadu_si256(y_lane);
        let direct = _mm256_gf2p8mul_epi8(x, y); // [ac, bd]
        let crossed = _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, swap)); // [ad, bc]
        let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, swap), delta_even);
        let constant = _mm256_xor_si256(direct, delta_bd);
        let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
        let extension = _mm256_xor_si256(cross_sum, direct);
        let product = _mm256_xor_si256(
            _mm256_and_si256(constant, even),
            _mm256_andnot_si256(even, extension),
        );
        _mm256_storeu_si256(dst_lane, product);
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(a_rest);
        y_buf[..len].copy_from_slice(b_rest);
        let x = _mm256_loadu_si256(&x_buf);
        let y = _mm256_loadu_si256(&y_buf);
        let direct = _mm256_gf2p8mul_epi8(x, y);
        let crossed = _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, swap));
        let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, swap), delta_even);
        let constant = _mm256_xor_si256(direct, delta_bd);
        let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
        let extension = _mm256_xor_si256(cross_sum, direct);
        let product = _mm256_xor_si256(
            _mm256_and_si256(constant, even),
            _mm256_andnot_si256(even, extension),
        );
        _mm256_storeu_si256(&mut out_buf, product);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// `dst[i] = dst[i] * src[i]` over interleaved tower elements using GFNI.
///
/// # Panics
/// Panics if the slices differ in length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn mul_elementwise_assign_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    src: &[u8],
    b_raw: u8,
    _reduction: u8,
) {
    check_elements("gf16::mul_elementwise_assign_gfni", dst.len());
    assert_eq!(
        dst.len(),
        src.len(),
        "gf16::mul_elementwise_assign_gfni: dst is {} bytes but src is {} bytes",
        dst.len(),
        src.len(),
    );
    let swap = swap_mask_avx2();
    let even = _mm256_set1_epi16(0x00ff);
    let delta_even = _mm256_set1_epi16(i16::from_ne_bytes([b_raw, 0]));
    let (src_lanes, src_rest) = src.as_chunks::<32>();
    let (dst_lanes, dst_rest) = dst.as_chunks_mut::<32>();
    for (dst_lane, y_lane) in dst_lanes.iter_mut().zip(src_lanes) {
        let x = _mm256_loadu_si256(&*dst_lane);
        let y = _mm256_loadu_si256(y_lane);
        let direct = _mm256_gf2p8mul_epi8(x, y); // [ac, bd]
        let crossed = _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, swap)); // [ad, bc]
        let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, swap), delta_even);
        let constant = _mm256_xor_si256(direct, delta_bd);
        let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
        let extension = _mm256_xor_si256(cross_sum, direct);
        let product = _mm256_xor_si256(
            _mm256_and_si256(constant, even),
            _mm256_andnot_si256(even, extension),
        );
        _mm256_storeu_si256(dst_lane, product);
    }
    if !dst_rest.is_empty() {
        let len = dst_rest.len();
        let mut x_buf = [0u8; 32];
        let mut y_buf = [0u8; 32];
        let mut out_buf = [0u8; 32];
        x_buf[..len].copy_from_slice(dst_rest);
        y_buf[..len].copy_from_slice(src_rest);
        let x = _mm256_loadu_si256(&x_buf);
        let y = _mm256_loadu_si256(&y_buf);
        let direct = _mm256_gf2p8mul_epi8(x, y);
        let crossed = _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, swap));
        let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, swap), delta_even);
        let constant = _mm256_xor_si256(direct, delta_bd);
        let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
        let extension = _mm256_xor_si256(cross_sum, direct);
        let product = _mm256_xor_si256(
            _mm256_and_si256(constant, even),
            _mm256_andnot_si256(even, extension),
        );
        _mm256_storeu_si256(&mut out_buf, product);
        dst_rest.copy_from_slice(&out_buf[..len]);
    }
}

/// Multiply two AES-basis `GF(2^8)` bytes using one GFNI instruction.
#[inline]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(in crate::kernel::x86::gf16) fn aes_mul_byte(a: u8, b: u8) -> u8 {
    let prod = _mm_gf2p8mul_epi8(
        _mm_cvtsi32_si128(i32::from(a)),
        _mm_cvtsi32_si128(i32::from(b)),
    );
    _mm_cvtsi128_si32(prod).to_le_bytes()[0]
}

/// Inner product `sum(a[i] * b[i])` over interleaved `GF(2^16)` elements
/// using GFNI.
///
/// Accumulates `[ac, bd]` and `[ad, bc]` separately across 32-byte and 16-byte
/// lanes and computes the single `DELTA * bd` factor at horizontal reduction.
///
/// # Panics
/// Panics if the slices differ in length or contain a partial element.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn dot_product_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    a: &[u8],
    b: &[u8],
    b_raw: u8,
    _reduction: u8,
) -> u16 {
    check_elements("gf16::dot_product_gfni", a.len());
    assert_eq!(
        a.len(),
        b.len(),
        "gf16::dot_product_gfni: a is {} bytes but b is {} bytes",
        a.len(),
        b.len(),
    );
    let swap256 = swap_mask_avx2();
    let swap128 = _mm256_castsi256_si128(swap256);
    let mut direct256 = _mm256_setzero_si256();
    let mut crossed256 = _mm256_setzero_si256();
    let (a_lanes, a_rest) = a.as_chunks::<32>();
    let (b_lanes, b_rest) = b.as_chunks::<32>();
    for (x_lane, y_lane) in a_lanes.iter().zip(b_lanes) {
        let x = _mm256_loadu_si256(x_lane);
        let y = _mm256_loadu_si256(y_lane);
        direct256 = _mm256_xor_si256(direct256, _mm256_gf2p8mul_epi8(x, y));
        crossed256 = _mm256_xor_si256(
            crossed256,
            _mm256_gf2p8mul_epi8(x, _mm256_shuffle_epi8(y, swap256)),
        );
    }
    let mut direct128 = _mm_xor_si128(
        _mm256_castsi256_si128(direct256),
        _mm256_extracti128_si256::<1>(direct256),
    );
    let mut crossed128 = _mm_xor_si128(
        _mm256_castsi256_si128(crossed256),
        _mm256_extracti128_si256::<1>(crossed256),
    );
    let (a16, a_tail) = a_rest.as_chunks::<16>();
    let (b16, b_tail) = b_rest.as_chunks::<16>();
    for (x_lane, y_lane) in a16.iter().zip(b16) {
        let x = _mm_loadu_si128(x_lane);
        let y = _mm_loadu_si128(y_lane);
        direct128 = _mm_xor_si128(direct128, _mm_gf2p8mul_epi8(x, y));
        crossed128 = _mm_xor_si128(
            crossed128,
            _mm_gf2p8mul_epi8(x, _mm_shuffle_epi8(y, swap128)),
        );
    }
    if !a_tail.is_empty() {
        let len = a_tail.len();
        let mut x_buf = [0u8; 16];
        let mut y_buf = [0u8; 16];
        x_buf[..len].copy_from_slice(a_tail);
        y_buf[..len].copy_from_slice(b_tail);
        let x = _mm_loadu_si128(&x_buf);
        let y = _mm_loadu_si128(&y_buf);
        direct128 = _mm_xor_si128(direct128, _mm_gf2p8mul_epi8(x, y));
        crossed128 = _mm_xor_si128(
            crossed128,
            _mm_gf2p8mul_epi8(x, _mm_shuffle_epi8(y, swap128)),
        );
    }
    let [ac, bd] = super::super::ssse3::hxor_128_to_pair(direct128);
    let [ad, bc] = super::super::ssse3::hxor_128_to_pair(crossed128);
    let delta_bd = aes_mul_byte(bd, b_raw);
    u16::from_le_bytes([ac ^ delta_bd, ad ^ bc ^ bd])
}

/// Fused register-resident lane-Horner evaluation over interleaved `GF(2^16)`
/// tower elements using GFNI.
///
/// Keeps point vectors, swapped point vectors, and accumulators in registers
/// across all Horner steps, processing two 32-byte lanes (32 elements) per
/// pass and handling trailing elements via a bounded 32-byte stack buffer.
///
/// # Panics
/// Panics unless `dst` and `points` have equal even byte lengths and `coeffs`
/// has an even byte length.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub fn horner_lanes_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: &mut [u8],
    points: &[u8],
    coeffs: &[u8],
    b_raw: u8,
) {
    check_elements("gf16::horner_lanes_gfni", dst.len());
    check_elements("gf16::horner_lanes_gfni", coeffs.len());
    assert_eq!(
        dst.len(),
        points.len(),
        "gf16::horner_lanes_gfni: dst is {} bytes but points is {} bytes",
        dst.len(),
        points.len(),
    );
    if dst.is_empty() {
        return;
    }
    if coeffs.is_empty() {
        dst.fill(0);
        return;
    }
    let swap = swap_mask_avx2();
    let even = _mm256_set1_epi16(0x00ff);
    let delta_even = _mm256_set1_epi16(i16::from_ne_bytes([b_raw, 0]));
    let (lower, lead_bytes) = coeffs.split_at(coeffs.len() - 2);
    let lead_word = i16::from_le_bytes([lead_bytes[0], lead_bytes[1]]);
    let lead_vec = _mm256_set1_epi16(lead_word);

    let (dst64, dst_rem) = dst.as_chunks_mut::<64>();
    let (pts64, pts_rem) = points.as_chunks::<64>();
    for (d64, p64) in dst64.iter_mut().zip(pts64) {
        let (p0, p1) = p64.split_at(32);
        let p0: &[u8; 32] = p0.try_into().expect("32-byte half");
        let p1: &[u8; 32] = p1.try_into().expect("32-byte half");
        let y0 = _mm256_loadu_si256(p0);
        let y1 = _mm256_loadu_si256(p1);
        let ysw0 = _mm256_shuffle_epi8(y0, swap);
        let ysw1 = _mm256_shuffle_epi8(y1, swap);
        let mut acc0 = lead_vec;
        let mut acc1 = lead_vec;
        for c_bytes in lower.chunks_exact(2).rev() {
            let c_vec = _mm256_set1_epi16(i16::from_le_bytes([c_bytes[0], c_bytes[1]]));

            let direct0 = _mm256_gf2p8mul_epi8(acc0, y0);
            let crossed0 = _mm256_gf2p8mul_epi8(acc0, ysw0);
            let delta_bd0 = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct0, swap), delta_even);
            let constant0 = _mm256_xor_si256(direct0, delta_bd0);
            let cross_sum0 = _mm256_xor_si256(crossed0, _mm256_shuffle_epi8(crossed0, swap));
            let extension0 = _mm256_xor_si256(cross_sum0, direct0);
            let prod0 = _mm256_xor_si256(
                _mm256_and_si256(constant0, even),
                _mm256_andnot_si256(even, extension0),
            );
            acc0 = _mm256_xor_si256(prod0, c_vec);

            let direct1 = _mm256_gf2p8mul_epi8(acc1, y1);
            let crossed1 = _mm256_gf2p8mul_epi8(acc1, ysw1);
            let delta_bd1 = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct1, swap), delta_even);
            let constant1 = _mm256_xor_si256(direct1, delta_bd1);
            let cross_sum1 = _mm256_xor_si256(crossed1, _mm256_shuffle_epi8(crossed1, swap));
            let extension1 = _mm256_xor_si256(cross_sum1, direct1);
            let prod1 = _mm256_xor_si256(
                _mm256_and_si256(constant1, even),
                _mm256_andnot_si256(even, extension1),
            );
            acc1 = _mm256_xor_si256(prod1, c_vec);
        }
        let (d0, d1) = d64.split_at_mut(32);
        let d0: &mut [u8; 32] = d0.try_into().expect("32-byte half");
        let d1: &mut [u8; 32] = d1.try_into().expect("32-byte half");
        _mm256_storeu_si256(d0, acc0);
        _mm256_storeu_si256(d1, acc1);
    }

    let (dst32, dst_tail) = dst_rem.as_chunks_mut::<32>();
    let (pts32, pts_tail) = pts_rem.as_chunks::<32>();
    for (d32, p32) in dst32.iter_mut().zip(pts32) {
        let y = _mm256_loadu_si256(p32);
        let ysw = _mm256_shuffle_epi8(y, swap);
        let mut acc = lead_vec;
        for c_bytes in lower.chunks_exact(2).rev() {
            let c_vec = _mm256_set1_epi16(i16::from_le_bytes([c_bytes[0], c_bytes[1]]));
            let direct = _mm256_gf2p8mul_epi8(acc, y);
            let crossed = _mm256_gf2p8mul_epi8(acc, ysw);
            let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, swap), delta_even);
            let constant = _mm256_xor_si256(direct, delta_bd);
            let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
            let extension = _mm256_xor_si256(cross_sum, direct);
            let prod = _mm256_xor_si256(
                _mm256_and_si256(constant, even),
                _mm256_andnot_si256(even, extension),
            );
            acc = _mm256_xor_si256(prod, c_vec);
        }
        _mm256_storeu_si256(d32, acc);
    }

    if !dst_tail.is_empty() {
        let len = dst_tail.len();
        let mut p_buf = [0u8; 32];
        let mut d_buf = [0u8; 32];
        p_buf[..len].copy_from_slice(pts_tail);
        let y = _mm256_loadu_si256(&p_buf);
        let ysw = _mm256_shuffle_epi8(y, swap);
        let mut acc = lead_vec;
        for c_bytes in lower.chunks_exact(2).rev() {
            let c_vec = _mm256_set1_epi16(i16::from_le_bytes([c_bytes[0], c_bytes[1]]));
            let direct = _mm256_gf2p8mul_epi8(acc, y);
            let crossed = _mm256_gf2p8mul_epi8(acc, ysw);
            let delta_bd = _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(direct, swap), delta_even);
            let constant = _mm256_xor_si256(direct, delta_bd);
            let cross_sum = _mm256_xor_si256(crossed, _mm256_shuffle_epi8(crossed, swap));
            let extension = _mm256_xor_si256(cross_sum, direct);
            let prod = _mm256_xor_si256(
                _mm256_and_si256(constant, even),
                _mm256_andnot_si256(even, extension),
            );
            acc = _mm256_xor_si256(prod, c_vec);
        }
        _mm256_storeu_si256(&mut d_buf, acc);
        dst_tail.copy_from_slice(&d_buf[..len]);
    }
}
