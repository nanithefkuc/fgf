//! AVX-512 byte-kernel differentials.

use super::*;
use crate::kernel::tests::tier_gate;

/// The 64-byte byte kernels: XOR over every lane boundary and mismatched
/// source/destination offsets, and `VPOPCNTQ` counts against `count_ones`.
#[test]
fn kernels_avx512_match_scalar() {
    let peel = crate::kernel::routing::XOR_PEEL_MIN;
    let edges = [peel - 1, peel, peel + 1, peel + 63, 1024 + 255, 4096 + 63];
    tier_gate::run_entry(x86::bytes::xor_avx512, |token: X64V4xToken, entry| {
        for &len in XOR_LENGTHS.iter().chain(&edges) {
            for &(dst_prefix, src_prefix) in &[(0usize, 0usize), (1, 3), (16, 16), (31, 7), (63, 0)]
            {
                let mut dst_storage = noise(dst_prefix + len, 0x2e);
                let src_storage = noise(src_prefix + len, 0x1d);
                let dst = &mut dst_storage[dst_prefix..];
                let src = &src_storage[src_prefix..];
                let mut want = dst.to_vec();
                scalar::xor(&mut want, src);
                entry(token.v4(), dst, src);
                assert_eq!(
                    &*dst, want,
                    "xor_avx512: len {len}, dst prefix {dst_prefix}, src prefix {src_prefix}",
                );
            }
            // The dispatched entry routes on the short-buffer threshold.
            for prefix in [0usize, 16] {
                let mut dst_storage = noise(prefix + len, 0x4e);
                let src_storage = noise(prefix + len, 0x4d);
                let dst = &mut dst_storage[prefix..];
                let src = &src_storage[prefix..];
                let mut want = dst.to_vec();
                scalar::xor(&mut want, src);
                crate::kernel::xor(dst, src);
                assert_eq!(&*dst, want, "dispatched xor: len {len}, prefix {prefix}");
            }
        }
    });
    tier_gate::run_entry(x86::bytes::count_ones_avx512, |token, entry| {
        for &len in XOR_LENGTHS.iter().chain(&edges) {
            for prefix in [0usize, 5, 17] {
                let storage = noise(prefix + len, 0x3f);
                let buf = &storage[prefix..];
                let want: u64 = buf.iter().map(|b| u64::from(b.count_ones())).sum();
                assert_eq!(
                    entry(token, buf),
                    want,
                    "count_ones_avx512: len {len}, prefix {prefix}",
                );
            }
        }
        assert_eq!(entry(token, &[0xff; 1000]), 8000);
    });
}

#[test]
fn xor_avx512_all_alignments_and_lengths_match_scalar() {
    let lens = [
        0usize, 1, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 256, 512, 2047, 2048, 2049,
    ];
    tier_gate::run_entry(x86::bytes::xor_avx512, |token: X64V4xToken, entry| {
        for &len in &lens {
            for offset in 0..64 {
                let mut dst_buf = noise(len + offset + 64, 0x951 + len as u64);
                let src_buf = noise(len + offset + 64, 0x952 + len as u64);
                let start = dst_buf.as_ptr().align_offset(64) + offset;
                let dst = &mut dst_buf[start..start + len];
                let src = &src_buf[start..start + len];
                let mut want = dst.to_vec();
                scalar::xor(&mut want, src);
                entry(token.v4(), dst, src);
                assert_eq!(dst, &want[..], "xor_avx512 len {len} offset {offset}");
            }
        }
    });
}

#[test]
fn xor_gather_avx512_matches_scalar() {
    const LENS: &[usize] = &[
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1024, 4097,
    ];
    tier_gate::run_entry(
        x86::bytes::xor_gather_avx512,
        |token: X64V4xToken, entry| {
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
                    entry(token.v4(), &region, &mut got, &offsets);
                    x86::bytes::xor_gather_slices_avx512_validated(
                        token.v4(),
                        &mut got_slices,
                        &srcs,
                    );
                    assert_eq!(got, want, "offsets live {live}, offsets {offsets:?}");
                    assert_eq!(got_slices, want, "slices live {live}, offsets {offsets:?}");
                }
                let mut got = noise(live, 0x2d2);
                let before = got.clone();
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        entry(
                            token.v4(),
                            &region,
                            &mut got,
                            &[0, u32::try_from(region.len() + 1).unwrap()],
                        );
                    }))
                    .is_err()
                );
                assert_eq!(got, before);
            }
        },
    );
}

/// Bitwise, parity, and `VPTERNLOG`/`VPTESTMB` pack AVX-512 kernels against
/// scalar byte-by-byte oracles across lengths `0..=2051` and unaligned offsets.
#[test]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn gf1_bytes_avx512_match_scalar() {
    let lens: Vec<usize> = (0..=132)
        .chain([
            255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2051,
        ])
        .collect();
    tier_gate::run_entry(x86::bytes::and_into_avx512, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 31, 32] {
                let a_buf = noise(len + off, 0x820 + len as u64);
                let b_buf = noise(len + off, 0x821 + len as u64);
                let mut d_buf = noise(len + off, 0x822 + len as u64);
                let (a, b, d) = (&a_buf[off..], &b_buf[off..], &mut d_buf[off..]);
                let want: Vec<u8> = a.iter().zip(b).map(|(&x, &y)| x & y).collect();
                entry(token, d, a, b);
                assert_eq!(d, want.as_slice(), "and_into_avx512 len={len} off={off}");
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
    tier_gate::run_entry(x86::bytes::and_assign_avx512, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 31, 32] {
                let s_buf = noise(len + off, 0x830 + len as u64);
                let mut d_buf = noise(len + off, 0x831 + len as u64);
                let (s, d) = (&s_buf[off..], &mut d_buf[off..]);
                let want: Vec<u8> = d.iter().zip(s).map(|(&x, &y)| x & y).collect();
                entry(token, d, s);
                assert_eq!(d, want.as_slice(), "and_assign_avx512 len={len} off={off}");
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
    tier_gate::run_entry(x86::bytes::andnot_assign_avx512, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 31, 32] {
                let m_buf = noise(len + off, 0x840 + len as u64);
                let mut d_buf = noise(len + off, 0x841 + len as u64);
                let (m, d) = (&m_buf[off..], &mut d_buf[off..]);
                let want: Vec<u8> = d.iter().zip(m).map(|(&x, &y)| x & !y).collect();
                entry(token, d, m);
                assert_eq!(
                    d,
                    want.as_slice(),
                    "andnot_assign_avx512 len={len} off={off}"
                );
            }
        }
        let mut dst = [0b1100_1100u8; 72];
        let mask = [0b1010_1010u8; 72];
        entry(token, &mut dst, &mask);
        assert_eq!(dst, [0b0100_0100u8; 72]);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                entry(token, &mut dst, &[0u8; 71]);
            }))
            .is_err()
        );
    });
    tier_gate::run_entry(x86::bytes::parity_avx512, |token, entry| {
        for &len in &lens {
            for off in [0usize, 1, 31, 32] {
                let a_buf = noise(len + off, 0x850 + len as u64);
                let b_buf = noise(len + off, 0x851 + len as u64);
                let (a, b) = (&a_buf[off..], &b_buf[off..]);
                let want = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| (x & y).count_ones())
                    .sum::<u32>()
                    & 1;
                assert_eq!(
                    entry(token, a, b),
                    want,
                    "parity_avx512 len={len} off={off}"
                );
            }
        }
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = entry(token, &[0u8; 4], &[0u8; 5]);
            }))
            .is_err()
        );
    });
    tier_gate::run_entry(x86::bytes::pack_avx512, |token, entry| {
        let nonzero = [0x00u8, 0x01, 0x02, 0x7f, 0x80, 0xfe, 0xff, 0x00];
        for &len in &lens {
            let src: Vec<u8> = (0..len)
                .map(|i| nonzero[(i * 5 + len) % nonzero.len()])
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
            assert_eq!(got, want, "pack_avx512 len={len}");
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
