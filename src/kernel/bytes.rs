//! Field-independent byte XOR operations dispatched through [`crate::kernel::proof`].

use super::routing::XOR_INLINE_MAX;
use super::scalar;

/// `dst ^= src` over raw bytes.
///
/// # Panics
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn xor(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "fgf::xor: length mismatch");
    if dst.len() <= XOR_INLINE_MAX {
        scalar::xor(dst, src);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match super::proof() {
        #[cfg(feature = "simd512")]
        super::x86_64::Proof::V4x(token) => {
            if dst.len() >= super::routing::XOR_AVX512_MIN {
                super::x86_64::bytes::xor_avx512(token.v4(), dst, src);
            } else {
                super::x86_64::bytes::xor_avx2(token.v4().v3(), dst, src);
            }
            return;
        }
        super::x86_64::Proof::V3(token) => {
            super::x86_64::bytes::xor_avx2(token, dst, src);
            return;
        }
        super::x86_64::Proof::V3GfniCrypto(token) => {
            super::x86_64::bytes::xor_avx2(token.v3(), dst, src);
            return;
        }
        super::x86_64::Proof::V2(token) => {
            super::x86_64::bytes::xor_sse2(token.v1(), dst, src);
            return;
        }
        super::x86_64::Proof::Scalar => {}
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = super::proof().sve2() {
        super::aarch64::sve2::bytes::xor_sve2(token, dst, src);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(token) = super::proof().neon() {
        super::aarch64::bytes::xor_neon(token, dst, src);
        return;
    }
    scalar::xor(dst, src);
}

/// `dst = a ^ b` over raw bytes.
///
/// # Panics
/// Panics if `dst.len() != a.len()` or `dst.len() != b.len()`.
#[inline]
pub(crate) fn sub_into_xor(dst: &mut [u8], a: &[u8], b: &[u8]) {
    assert_eq!(
        dst.len(),
        a.len(),
        "fgf::sub_into_xor: dst/a length mismatch"
    );
    assert_eq!(
        dst.len(),
        b.len(),
        "fgf::sub_into_xor: dst/b length mismatch"
    );
    if dst.len() <= XOR_INLINE_MAX {
        scalar::sub_into_xor(dst, a, b);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match super::proof() {
        #[cfg(feature = "simd512")]
        super::x86_64::Proof::V4x(token) => {
            if dst.len() >= super::routing::XOR_AVX512_MIN {
                super::x86_64::bytes::xor_into_avx512(token.v4(), dst, a, b);
            } else {
                super::x86_64::bytes::xor_into_avx2(token.v4().v3(), dst, a, b);
            }
            return;
        }
        super::x86_64::Proof::V3(token) => {
            super::x86_64::bytes::xor_into_avx2(token, dst, a, b);
            return;
        }
        super::x86_64::Proof::V3GfniCrypto(token) => {
            super::x86_64::bytes::xor_into_avx2(token.v3(), dst, a, b);
            return;
        }
        super::x86_64::Proof::V2(token) => {
            super::x86_64::bytes::xor_into_sse2(token.v1(), dst, a, b);
            return;
        }
        super::x86_64::Proof::Scalar => {}
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = super::proof().sve2() {
        super::aarch64::sve2::bytes::xor_into_sve2(token, dst, a, b);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(token) = super::proof().neon() {
        super::aarch64::bytes::xor_into_neon(token, dst, a, b);
        return;
    }
    scalar::sub_into_xor(dst, a, b);
}

/// `dst ^= sum(region[off..off + dst.len()])` over byte offsets into `region`.
///
/// # Panics
/// Panics if any `offset + dst.len()` overflows or exceeds `region.len()`.
pub(crate) fn xor_gather(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let end = (start as usize)
            .checked_add(live)
            .expect("xor_gather: offset + length overflows");
        assert!(
            end <= region.len(),
            "xor_gather: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(token) = super::proof().v3() {
        super::x86_64::bytes::xor_gather_avx2(token, region, dst, offsets);
        return;
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = super::proof().sve2() {
        super::aarch64::sve2::bytes::xor_gather_sve2(token, region, dst, offsets);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(token) = super::proof().neon() {
        super::aarch64::bytes::xor_gather_neon(token, region, dst, offsets);
        return;
    }
    for &start in offsets {
        xor(dst, &region[start as usize..start as usize + live]);
    }
}

/// `dst[i] ^= value_bytes[i % value_bytes.len()]`.
#[allow(dead_code)]
#[inline]
pub fn xor_broadcast(dst: &mut [u8], value_bytes: &[u8]) {
    if dst.len() <= XOR_INLINE_MAX || value_bytes.len() > 16 {
        scalar::xor_broadcast_bytes(dst, value_bytes);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match super::proof() {
        #[cfg(feature = "simd512")]
        super::x86_64::Proof::V4x(token) => {
            super::x86_64::bytes::xor_broadcast_avx2(token.v4().v3(), dst, value_bytes);
            return;
        }
        super::x86_64::Proof::V3(token) => {
            super::x86_64::bytes::xor_broadcast_avx2(token, dst, value_bytes);
            return;
        }
        super::x86_64::Proof::V3GfniCrypto(token) => {
            super::x86_64::bytes::xor_broadcast_avx2(token.v3(), dst, value_bytes);
            return;
        }
        super::x86_64::Proof::V2(token) => {
            super::x86_64::bytes::xor_broadcast_sse2(token.v1(), dst, value_bytes);
            return;
        }
        super::x86_64::Proof::Scalar => {}
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = super::proof().sve2() {
        super::aarch64::sve2::bytes::xor_broadcast_sve2(token, dst, value_bytes);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(token) = super::proof().neon() {
        super::aarch64::bytes::xor_broadcast_neon(token, dst, value_bytes);
        return;
    }
    scalar::xor_broadcast_bytes(dst, value_bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_pattern(buf: &mut [u8], seed: u8) {
        for (i, b) in buf.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *b = seed.wrapping_add((i as u8).wrapping_mul(37)) ^ ((i >> 3) as u8);
            }
        }
    }

    #[test]
    fn xor_and_sub_into_xor_cover_inline_and_simd_lengths() {
        for len in [0usize, 1, 17, XOR_INLINE_MAX, XOR_INLINE_MAX + 1, 128, 300] {
            let mut dst = [0u8; 300];
            let mut a = [0u8; 300];
            let mut b = [0u8; 300];
            fill_pattern(&mut dst[..len], 0x11);
            fill_pattern(&mut a[..len], 0x45);
            fill_pattern(&mut b[..len], 0x99);

            let mut want_xor = dst;
            for i in 0..len {
                want_xor[i] ^= a[i];
            }
            xor(&mut dst[..len], &a[..len]);
            assert_eq!(&dst[..len], &want_xor[..len]);

            let mut out = [0u8; 300];
            let mut want_sub = [0u8; 300];
            for i in 0..len {
                want_sub[i] = a[i] ^ b[i];
            }
            sub_into_xor(&mut out[..len], &a[..len], &b[..len]);
            assert_eq!(&out[..len], &want_sub[..len]);
        }
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn xor_rejects_mismatched_lengths() {
        let mut dst = [0u8; 16];
        let src = [0u8; 15];
        xor(&mut dst, &src);
    }

    #[test]
    #[should_panic(expected = "dst/a length mismatch")]
    fn sub_into_xor_rejects_a_mismatch() {
        let mut dst = [0u8; 16];
        let a = [0u8; 15];
        let b = [0u8; 16];
        sub_into_xor(&mut dst, &a, &b);
    }

    #[test]
    #[should_panic(expected = "dst/b length mismatch")]
    fn sub_into_xor_rejects_b_mismatch() {
        let mut dst = [0u8; 16];
        let a = [0u8; 16];
        let b = [0u8; 15];
        sub_into_xor(&mut dst, &a, &b);
    }

    #[test]
    fn xor_gather_matches_reference_short_and_simd() {
        let mut region = [0u8; 512];
        fill_pattern(&mut region, 0x5A);
        let offsets = [0u32, 13, 64, 177, 256];

        for len in [0usize, 17, 128] {
            let mut got = [0u8; 128];
            fill_pattern(&mut got[..len], 0x22);
            let mut want = got;
            for &off in &offsets {
                let start = off as usize;
                for i in 0..len {
                    want[i] ^= region[start + i];
                }
            }
            xor_gather(&region, &mut got[..len], &offsets);
            assert_eq!(&got[..len], &want[..len]);
        }
    }

    #[test]
    #[should_panic(expected = "exceeds region")]
    fn xor_gather_oob_panics() {
        let region = [0u8; 64];
        let mut dst = [0u8; 32];
        xor_gather(&region, &mut dst, &[40]);
    }

    #[test]
    fn xor_broadcast_covers_short_simd_and_wide_values() {
        let val_short = [0x12u8, 0x34, 0x56];
        let val_8 = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let val_wide = [
            1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ];

        for len in [17usize, 128] {
            for val in [&val_short[..], &val_8[..], &val_wide[..]] {
                let mut got = [0u8; 128];
                fill_pattern(&mut got[..len], 0x77);
                let mut want = got;
                for (i, b) in want[..len].iter_mut().enumerate() {
                    *b ^= val[i % val.len()];
                }
                xor_broadcast(&mut got[..len], val);
                assert_eq!(&got[..len], &want[..len]);
            }
        }
    }
}
