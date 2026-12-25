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
