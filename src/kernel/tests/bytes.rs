//! Field-independent byte-lane kernel differentials.
//!
//! The direct SSE2 and AVX2 byte suites here span two instruction sets in
//! one differential; the per-set suites live in the ISA modules.

use super::*;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::tests::tier_gate;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::x86;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2;
#[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
mod avx512;

#[test]
#[should_panic(expected = "xor_gather: offset 1")]
fn xor_gather_rejects_a_source_past_the_region() {
    // Offset 1 leaves the 8-byte window one byte short of the region's end.
    let region = noise(16, 0x5c);
    let mut dst = noise(8, 0x5d);
    crate::kernel::xor_gather(&region, &mut dst, &[8, 9]);
}

#[test]
#[should_panic(expected = "fgf::xor: length mismatch")]
fn public_xor_rejects_length_mismatch() {
    let mut dst = [0u8; 8];
    let src = [0u8; 7];
    crate::kernel::bytes::xor(&mut dst, &src);
}

#[test]
fn xor_gather_offsets_and_slices_cover_all_tile_boundaries() {
    const LENS: &[usize] = &[
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1024,
    ];
    for &len in LENS {
        let region = noise(len + 320, 0x7a1 + len as u64);
        for offsets in [
            vec![],
            vec![0u32],
            vec![1, 17, 63, 129, 255, 319],
            vec![13, 13, 13],
        ] {
            let mut got_off = noise(len, 0x7b2);
            let mut got_slice = got_off.clone();
            let mut want = got_off.clone();
            let mut srcs = Vec::with_capacity(offsets.len());
            for &start in &offsets {
                let s = &region[start as usize..start as usize + len];
                scalar::xor(&mut want, s);
                srcs.push(s);
            }
            crate::kernel::bytes::xor_gather_validated(&region, &mut got_off, &offsets);
            crate::kernel::bytes::xor_gather_slices_validated(&mut got_slice, &srcs);
            assert_eq!(got_off, want, "offsets len {len} offsets {offsets:?}");
            assert_eq!(got_slice, want, "slices len {len} offsets {offsets:?}");

            // Also verify the scalar fold directly across every tail width.
            let mut got_sc_off = noise(len, 0x7b2);
            let mut got_sc_slice = got_sc_off.clone();
            if !offsets.is_empty() {
                crate::kernel::bytes::xor_gather_offsets_scalar(
                    &region,
                    &mut got_sc_off,
                    &offsets,
                    0,
                );
                crate::kernel::bytes::xor_gather_slices_scalar(&mut got_sc_slice, &srcs, 0);
                assert_eq!(got_sc_off, want, "scalar offsets len {len}");
                assert_eq!(got_sc_slice, want, "scalar slices len {len}");
            }
        }
        // Unaligned destination slice against unaligned sources.
        let mut dst_buf = noise(len + 17, 0x7c3);
        let src_a = noise(len + 3, 0x7c4);
        let src_b = noise(len + 11, 0x7c5);
        let dst = &mut dst_buf[17..17 + len];
        let sa = &src_a[3..3 + len];
        let sb = &src_b[11..11 + len];
        let mut want = dst.to_vec();
        scalar::xor(&mut want, sa);
        scalar::xor(&mut want, sb);
        crate::kernel::bytes::xor_gather_slices_validated(dst, &[sa, sb]);
        assert_eq!(dst, want.as_slice(), "unaligned slices len {len}");
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn sse2_xor_gather_matches_scalar() {
    const LENS: &[usize] = &[
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1024,
    ];
    let Some(token) = tier_gate::summon::<X64V1Token>() else {
        return;
    };
    for &len in LENS {
        let region = noise(len + 193, 0x8a1 + len as u64);
        for offsets in [vec![], vec![0u32], vec![3, 17, 65, 192], vec![5, 5, 5]] {
            let mut got_off = noise(len, 0x8b2);
            let mut got_slice = got_off.clone();
            let mut want = got_off.clone();
            let srcs: Vec<&[u8]> = offsets
                .iter()
                .map(|&s| &region[s as usize..s as usize + len])
                .collect();
            for &src in &srcs {
                scalar::xor(&mut want, src);
            }
            x86::bytes::xor_gather_sse2_validated(token, &region, &mut got_off, &offsets);
            x86::bytes::xor_gather_slices_sse2_validated(token, &mut got_slice, &srcs);
            assert_eq!(got_off, want, "sse2 offsets len {len}");
            assert_eq!(got_slice, want, "sse2 slices len {len}");
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn x86_public_xor_entries_reject_length_mismatch() {
    let mut dst = [0u8; 32];
    let src = [0u8; 31];
    if let Some(v3) = tier_gate::summon::<X64V3Token>() {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                x86::bytes::xor_avx2(v3, &mut dst, &src);
            }))
            .is_err()
        );
    }
    if let Some(v1) = tier_gate::summon::<X64V1Token>() {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                x86::bytes::xor_sse2(v1, &mut dst, &src);
            }))
            .is_err()
        );
    }
    #[cfg(feature = "simd512")]
    if let Some(v4x) = tier_gate::summon::<X64V4xToken>() {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                x86::bytes::xor_avx512(v4x.v4(), &mut dst, &src);
            }))
            .is_err()
        );
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn vector_xor_matches_scalar_xor() {
    tier_gate::run_entry(x86::bytes::xor_avx2, |token, entry| {
        for &len in XOR_LENGTHS {
            for &(dst_prefix, src_prefix) in &[(0usize, 0usize), (1, 3), (15, 17), (31, 7)] {
                let mut dst_storage = noise(dst_prefix + len, 0x2d);
                let src_storage = noise(src_prefix + len, 0x1c);
                let dst = &mut dst_storage[dst_prefix..];
                let src = &src_storage[src_prefix..];
                let mut want = dst.to_vec();
                scalar::xor(&mut want, src);
                entry(token, dst, src);
                assert_eq!(
                    &*dst, want,
                    "avx2 xor: len {len}, dst prefix {dst_prefix}, src prefix {src_prefix}",
                );
            }
        }
    });
    tier_gate::run_entry(x86::xor_sse2, |token, entry| {
        for &len in XOR_LENGTHS {
            for &(dst_prefix, src_prefix) in &[(0usize, 0usize), (1, 3), (15, 17), (31, 7)] {
                let mut dst_storage = noise(dst_prefix + len, 0x2d);
                let src_storage = noise(src_prefix + len, 0x1c);
                let dst = &mut dst_storage[dst_prefix..];
                let src = &src_storage[src_prefix..];
                let mut want = dst.to_vec();
                scalar::xor(&mut want, src);
                entry(token, dst, src);
                assert_eq!(
                    &*dst, want,
                    "sse2 xor: len {len}, dst prefix {dst_prefix}, src prefix {src_prefix}",
                );
            }
        }
    });
}

/// The broadcast XOR kernels directly — every value width the dispatch
/// can produce (1-byte GF(2^8), 2-byte GF(2^16), 4-byte GF(2^32),
/// 8-byte GF(2^64), and a 16-byte width), plus the zero value and a
/// width that divides neither lane, against the portable byte-cyclic
/// reference.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn xor_broadcast_matches_scalar_reference() {
    const VALUES: [&[u8]; 8] = [
        &[0x00],
        &[0x53],
        &[0xa7, 0x53],
        &[0x01, 0x00],
        &[0x1a, 0x2b, 0x3c, 0x4d],
        &[0x0f, 0x1e, 0x2d, 0x3c, 0x4b, 0x5a, 0x69, 0x78],
        &[
            0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ],
        // A width that divides neither lane, exercising the portable
        // fallback in both kernels.
        &[0x11, 0x22, 0x33],
    ];
    tier_gate::run_entry(x86::bytes::xor_broadcast_avx2, |token, entry| {
        for &len in XOR_LENGTHS {
            for value in VALUES {
                let dst = &mut noise(len, 0x2e);
                let mut want = dst.clone();
                for (w, &b) in want.iter_mut().zip(value.iter().cycle()) {
                    *w ^= b;
                }
                entry(token, dst, value);
                assert_eq!(
                    &**dst,
                    want.as_slice(),
                    "avx2 xor_broadcast: len {len}, value {value:?}"
                );
            }
        }
    });
    tier_gate::run_entry(x86::bytes::xor_broadcast_sse2, |token, entry| {
        for &len in XOR_LENGTHS {
            for value in VALUES {
                let dst = &mut noise(len, 0x2e);
                let mut want = dst.clone();
                for (w, &b) in want.iter_mut().zip(value.iter().cycle()) {
                    *w ^= b;
                }
                entry(token, dst, value);
                assert_eq!(
                    &**dst,
                    want.as_slice(),
                    "sse2 xor_broadcast: len {len}, value {value:?}"
                );
            }
        }
    });
}

/// The documented value-width contract of the direct broadcast entries:
/// an empty value and a 17-byte value both panic, and the panic message
/// names the operation.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn xor_broadcast_entries_reject_invalid_value_widths() {
    let mut dst = [0u8; 32];
    let Some(sse) = tier_gate::summon::<X64V1Token>() else {
        eprintln!("skipping: no SSE2 on this host");
        return;
    };
    for bad in [&[][..], &[0u8; 17][..]] {
        if let Some(token) = tier_gate::summon::<X64V3Token>() {
            let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                x86::bytes::xor_broadcast_avx2(token, &mut dst, bad);
            }))
            .expect_err("xor_broadcast_avx2 must reject an invalid value width");
            let msg = err.downcast_ref::<String>().expect("string panic payload");
            assert!(
                msg.starts_with("xor_broadcast_avx2: value is"),
                "panic must name the operation: {msg}"
            );
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            x86::bytes::xor_broadcast_sse2(sse, &mut dst, bad);
        }))
        .expect_err("xor_broadcast_sse2 must reject an invalid value width");
        let msg = err.downcast_ref::<String>().expect("string panic payload");
        assert!(
            msg.starts_with("xor_broadcast_sse2: value is"),
            "panic must name the operation: {msg}"
        );
    }
}
