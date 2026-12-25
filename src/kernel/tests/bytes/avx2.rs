//! AVX2 byte-kernel differentials.

use super::*;
use crate::kernel::tests::tier_gate;

/// Field-independent XOR across the half-lane peel floor: the 16-mod-32
/// residues that peel, their odd neighbours that decline, and every
/// destination offset against the byte-wise reference.
#[test]
fn xor_avx2_peels_half_lane() {
    tier_gate::run_entry(x86::bytes::xor_avx2, |token, entry| {
        let floor = crate::kernel::routing::HALF_LANE_PEEL_MIN;
        for len in [floor - 2, floor - 1, floor, floor + 1, floor + 130, 1152] {
            for offset in [0usize, 1, 2, 15, 16, 17, 31, 32, 47] {
                let src_storage = noise(len + 64, 0x2c1);
                let mut dst_storage = noise(len + 128, 0x2c2);
                let base = dst_storage.as_ptr().align_offset(64);
                let dst = &mut dst_storage[base + offset..base + offset + len];
                let src = &src_storage[offset..offset + len];
                let mut want = dst.to_vec();
                scalar::xor(&mut want, src);
                entry(token, dst, src);
                assert_eq!(&*dst, want, "xor_avx2: len {len}, offset {offset}");
            }
        }
    });
}

/// Offset and slice gathers cover partial lanes, every fixed-tile boundary,
/// unaligned slices, duplicates, and empty folds.
#[test]
fn xor_gather_avx2_matches_scalar() {
    const LENS: &[usize] = &[
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1024, 4097,
    ];
    tier_gate::run_entry(x86::xor_gather_avx2, |token, entry| {
        for &live in LENS {
            let region = noise(live + 412, 0x2d1);
            for offsets in [
                vec![],
                vec![0u32],
                vec![7, 131, 260, 411],
                vec![7, 7],
                vec![7, 7, 7],
            ] {
                let mut got = noise(live, 0x2d2);
                let mut got_slices = got.clone();
                let mut want = got.clone();
                let srcs: Vec<&[u8]> = offsets
                    .iter()
                    .map(|&start| &region[start as usize..start as usize + live])
                    .collect();
                for &src in &srcs {
                    scalar::xor(&mut want, src);
                }
                entry(token, &region, &mut got, &offsets);
                x86::bytes::xor_gather_slices_avx2_validated(token, &mut got_slices, &srcs);
                assert_eq!(got, want, "offsets live {live}, offsets {offsets:?}");
                assert_eq!(got_slices, want, "slices live {live}, offsets {offsets:?}");
            }
            let mut got = noise(live, 0x2d2);
            let before = got.clone();
            let invalid = [0, u32::try_from(region.len() + 1).unwrap()];
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    entry(token, &region, &mut got, &invalid);
                }))
                .is_err()
            );
            assert_eq!(got, before);
        }
    });
}

/// Bitwise, Harley–Seal popcount, parity, and movemask-pack AVX2 kernels
/// against scalar byte-by-byte oracles across lengths `0..=2051` (sub-lane,
/// exact, unaligned, and multi-tile boundaries).
#[test]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn gf1_bytes_avx2_match_scalar() {
    let lens: Vec<usize> = (0..=68)
        .chain([
            95, 96, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2051,
        ])
        .collect();
    tier_gate::run_entry(x86::bytes::count_ones_avx2, |token, entry| {
        assert_eq!(entry(token, &[]), 0);
        for &len in &lens {
            for off in [0usize, 1, 7, 16, 31] {
                let storage = noise(len + off, 0x710 + len as u64 + off as u64);
                let buf = &storage[off..];
                let want: u64 = buf.iter().map(|b| u64::from(b.count_ones())).sum();
                assert_eq!(
                    entry(token, buf),
                    want,
                    "count_ones_avx2 len={len} off={off}"
                );
            }
        }
        assert_eq!(entry(token, &[0xff; 1025]), 8200);
        assert_eq!(entry(token, &[0x00; 1025]), 0);
    });
    tier_gate::run_entry(x86::bytes::and_into_avx2, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 15, 16] {
                let a_buf = noise(len + off, 0x720 + len as u64);
                let b_buf = noise(len + off, 0x721 + len as u64);
                let mut d_buf = noise(len + off, 0x722 + len as u64);
                let (a, b, d) = (&a_buf[off..], &b_buf[off..], &mut d_buf[off..]);
                let want: Vec<u8> = a.iter().zip(b).map(|(&x, &y)| x & y).collect();
                entry(token, d, a, b);
                assert_eq!(d, want.as_slice(), "and_into_avx2 len={len} off={off}");
            }
        }
        let mut d = [0u8; 4];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                entry(token, &mut d, &[0u8; 3], &[0u8; 4]);
            }))
            .is_err()
        );
    });
    tier_gate::run_entry(x86::bytes::and_assign_avx2, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 15, 16] {
                let s_buf = noise(len + off, 0x730 + len as u64);
                let mut d_buf = noise(len + off, 0x731 + len as u64);
                let (s, d) = (&s_buf[off..], &mut d_buf[off..]);
                let want: Vec<u8> = d.iter().zip(s).map(|(&x, &y)| x & y).collect();
                entry(token, d, s);
                assert_eq!(d, want.as_slice(), "and_assign_avx2 len={len} off={off}");
            }
        }
        let mut d = [0u8; 4];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                entry(token, &mut d, &[0u8; 5]);
            }))
            .is_err()
        );
    });
    tier_gate::run_entry(x86::bytes::andnot_assign_avx2, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 15, 16] {
                let m_buf = noise(len + off, 0x740 + len as u64);
                let mut d_buf = noise(len + off, 0x741 + len as u64);
                let (m, d) = (&m_buf[off..], &mut d_buf[off..]);
                let want: Vec<u8> = d.iter().zip(m).map(|(&x, &y)| x & !y).collect();
                entry(token, d, m);
                assert_eq!(d, want.as_slice(), "andnot_assign_avx2 len={len} off={off}");
            }
        }
        // Asymmetric sanity check catches swapped `_mm256_andnot_si256` operands.
        let mut dst = [0b1100_1100u8; 40];
        let mask = [0b1010_1010u8; 40];
        entry(token, &mut dst, &mask);
        assert_eq!(dst, [0b0100_0100u8; 40]);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                entry(token, &mut dst, &[0u8; 39]);
            }))
            .is_err()
        );
    });
    tier_gate::run_entry(x86::bytes::parity_avx2, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 15, 16] {
                let a_buf = noise(len + off, 0x750 + len as u64);
                let b_buf = noise(len + off, 0x751 + len as u64);
                let (a, b) = (&a_buf[off..], &b_buf[off..]);
                let want = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| (x & y).count_ones())
                    .sum::<u32>()
                    & 1;
                assert_eq!(entry(token, a, b), want, "parity_avx2 len={len} off={off}");
            }
        }
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = entry(token, &[0u8; 4], &[0u8; 5]);
            }))
            .is_err()
        );
    });
    tier_gate::run_entry(x86::bytes::pack_avx2, |token, entry| {
        let nonzero = [0x00u8, 0x01, 0x02, 0x7f, 0x80, 0xfe, 0xff, 0x00];
        for &len in &lens {
            let src: Vec<u8> = (0..len)
                .map(|i| nonzero[(i * 3 + len) % nonzero.len()])
                .collect();
            let needed = len.div_ceil(8);
            let mut got = vec![0xA5u8; needed + 3];
            let mut want = vec![0xA5u8; needed + 3];
            for (i, &b) in src.iter().enumerate() {
                if i % 8 == 0 {
                    want[i / 8] = 0;
                }
                if b != 0 {
                    want[i / 8] |= 1u8 << (i % 8);
                }
            }
            entry(token, &mut got, &src);
            assert_eq!(got, want, "pack_avx2 len={len}");
        }
        let mut short = [0u8; 1];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                entry(token, &mut short, &[1u8; 9]);
            }))
            .is_err()
        );
    });
}
