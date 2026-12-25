//! Prime-field integer-SIMD differentials for the Mersenne31 and
//! Goldilocks entries: the portable-reference drives per tier, the
//! non-canonical lane canonicalization table, and the AVX-512 alias
//! screen.

use super::*;
use crate::field::goldilocks::{self, Goldilocks};
use crate::field::mersenne31::Mersenne31;
use crate::field::{FieldBuffer, FieldElem};
use crate::kernel::prime;
use crate::kernel::tests::tier_gate;
use crate::kernel::x86;

// Multiples of 4 (Mersenne31) / 8 (Goldilocks) straddling the 16-byte SSE
// and 32-byte AVX2 lanes, with odd element tails.
const M31_LENS: &[usize] = &[0, 4, 8, 16, 20, 32, 36, 64, 68, 128, 260, 1020];
const GLD_LENS: &[usize] = &[0, 8, 16, 24, 32, 40, 64, 72, 128, 264, 1024];
const M31_COEFFS: [u32; 8] = [
    0,
    1,
    2,
    7,
    0x5555_5555,
    0x7FFF_FFFE,
    0x7FFF_FFFF, // non-canonical zero
    0xFFFF_FFFF, // non-canonical one
];
const GLD_COEFFS: [u64; 8] = [
    0,
    1,
    2,
    7,
    0x5555_5555_5555_5555,
    goldilocks::MODULUS - 1,
    goldilocks::MODULUS, // non-canonical zero
    u64::MAX,
];

// Lane counts sweeping every SIMD boundary: empty, partial vectors, the
// eight-lane AVX2 tile and its upper 16 bytes, the four-lane SSE tail, and odd
// scalar tails. The Goldilocks set adds 34 and 35 so an AVX2 pass leaves a
// 16- and 24-byte SSE remainder.
const M31_QUERY_LANES: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 36, 37, 38, 39];
const GLD_QUERY_LANES: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 34, 35];
const DOT_ELEM_COUNTS: &[usize] = &[
    0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
];

const M31_P: u64 = 0x7FFF_FFFF;
const GLD_P: u64 = 0xFFFF_FFFF_0000_0001;

/// Non-canonical encodings of zero: `p` and `2p`.
const M31_ZERO_ALIASES: &[u64] = &[0, M31_P, 2 * M31_P];
/// Non-canonical encodings of one: `p + 1` and `u32::MAX`.
const M31_ONE_ALIASES: &[u64] = &[1, M31_P + 1, 0xFFFF_FFFF];
const M31_ROTATED_ONE_ALIASES: &[u64] = &[M31_P + 1, 0xFFFF_FFFF, 1];
/// Non-canonical encodings of `p - 1`: `2p - 1`.
const M31_PM1_ALIASES: &[u64] = &[M31_P - 1, 2 * M31_P - 1];

/// Non-canonical encodings of zero for Goldilocks.
const GLD_ZERO_ALIASES: &[u64] = &[0, GLD_P];
/// Non-canonical encodings of one for Goldilocks.
const GLD_ONE_ALIASES: &[u64] = &[1, GLD_P + 1];
const GLD_ROTATED_ONE_ALIASES: &[u64] = &[GLD_P + 1, 1];
/// `u64::MAX` and `u64::MAX - p`, both congruent to `2^32 - 2`.
const GLD_MAX_ALIASES: &[u64] = &[u64::MAX, u64::MAX - GLD_P];

const ZERO_LANE: &[u64] = &[0];
const DISTINCT_LANES: &[u64] = &[1, 2, 3, 4, 5, 6, 7, 8];

/// Independent scalar zero query over the stable codec.
fn scalar_zero<F: FieldBuffer>(row: &[u8]) -> bool {
    row.chunks_exact(F::BYTES)
        .all(|lane| F::decode(lane).is_zero())
}

/// Independent scalar equality query over the stable codec.
fn scalar_equal<F: FieldBuffer>(left: &[u8], right: &[u8]) -> bool {
    left.chunks_exact(F::BYTES)
        .zip(right.chunks_exact(F::BYTES))
        .all(|(a, b)| F::decode(a) == F::decode(b))
}

/// Independent scalar canonical bytes, built from the stable codec.
fn scalar_canonical<F: FieldBuffer>(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len());
    for lane in row.chunks_exact(F::BYTES) {
        let mut encoded = vec![0u8; F::BYTES];
        F::encode(&mut encoded, F::decode(lane));
        out.extend_from_slice(&encoded);
    }
    out
}

/// Cycles `values` across `count` whole lanes.
fn packed_row<F: FieldBuffer>(values: &[u64], count: usize) -> Vec<u8> {
    let mut row = Vec::with_capacity(count * F::BYTES);
    for index in 0..count {
        row.extend_from_slice(&values[index % values.len()].to_le_bytes()[..F::BYTES]);
    }
    row
}

/// Lane positions spanning the first lane, both 16-byte halves of an AVX2
/// tile, the SSE boundary, the middle, and the last lane.
fn mismatch_positions(count: usize) -> Vec<usize> {
    let mut positions = Vec::new();
    for candidate in [0, 1, 3, 4, 7, 8, 15, 16, count / 2, count.saturating_sub(1)] {
        if candidate < count && !positions.contains(&candidate) {
            positions.push(candidate);
        }
    }
    positions
}

fn drive_zero<F: FieldBuffer>(lanes: &[usize], aliases: &[&[u64]], run: impl Fn(&[u8]) -> bool) {
    for &count in lanes {
        for &values in aliases {
            let row = packed_row::<F>(values, count);
            assert_eq!(
                run(&row),
                scalar_zero::<F>(&row),
                "{count} lanes of {values:?}"
            );
        }
        let canonical = vec![0u8; count * F::BYTES];
        assert!(scalar_zero::<F>(&canonical));
        assert!(run(&canonical), "{count} canonical zero lanes");
    }
}

fn drive_equal<F: FieldBuffer>(
    lanes: &[usize],
    pairs: &[(&[u64], &[u64])],
    run: impl Fn(&[u8], &[u8]) -> bool,
) {
    for &count in lanes {
        for &(left_values, right_values) in pairs {
            let left = packed_row::<F>(left_values, count);
            let right = packed_row::<F>(right_values, count);
            assert_eq!(
                run(&left, &right),
                scalar_equal::<F>(&left, &right),
                "{count} lanes of {left_values:?} against {right_values:?}"
            );
            assert_eq!(run(&right, &left), scalar_equal::<F>(&right, &left));
        }
        let distinct = packed_row::<F>(DISTINCT_LANES, count);
        assert!(run(&distinct, &distinct), "{count} identical lanes");
        for position in mismatch_positions(count) {
            let mut mismatched = distinct.clone();
            let replacement = DISTINCT_LANES[position % DISTINCT_LANES.len()] + 1;
            let start = position * F::BYTES;
            mismatched[start..start + F::BYTES]
                .copy_from_slice(&replacement.to_le_bytes()[..F::BYTES]);
            assert!(!scalar_equal::<F>(&distinct, &mismatched));
            assert!(
                !run(&distinct, &mismatched),
                "mismatch at lane {position} of {count}"
            );
        }
    }
}

fn drive_canonicalize<F: FieldBuffer>(
    lanes: &[usize],
    aliases: &[&[u64]],
    run: impl Fn(&mut [u8]),
) {
    for &count in lanes {
        for &values in aliases {
            let row = packed_row::<F>(values, count);
            let expected = scalar_canonical::<F>(&row);
            let mut got = row.clone();
            run(&mut got);
            assert_eq!(got, expected, "{count} lanes of {values:?}");
        }
        let row = packed_row::<F>(DISTINCT_LANES, count);
        let expected = scalar_canonical::<F>(&row);
        let mut got = row.clone();
        run(&mut got);
        assert_eq!(got, expected, "{count} distinct lanes");
    }
}

fn drive_dot<F: FieldBuffer>(
    aliases: &[&[u64]],
    label: &str,
    run: impl Fn(&[u8], &[u8]) -> Elem<F>,
) {
    for &count in DOT_ELEM_COUNTS {
        let byte_len = count * F::BYTES;
        let a = noise(byte_len, 0x3a00 + count as u64);
        let b = noise(byte_len, 0x7b00 + count as u64);
        let want = scalar::dot_product::<F>(&a, &b);
        assert_eq!(run(&a, &b), want, "{label}: noise {count}");
        for &values in aliases {
            let lhs = packed_row::<F>(values, count);
            let rhs = packed_row::<F>(values, count);
            let want_edge = scalar::dot_product::<F>(&lhs, &rhs);
            assert_eq!(
                run(&lhs, &rhs),
                want_edge,
                "{label}: alias {count} {values:?}"
            );
            if count > 0 {
                // Canonical body with a single non-canonical final element.
                let mut tail_a = packed_row::<F>(DISTINCT_LANES, count);
                let mut tail_b = packed_row::<F>(DISTINCT_LANES, count);
                let tail_off = (count - 1) * F::BYTES;
                tail_a[tail_off..].copy_from_slice(&values[0].to_le_bytes()[..F::BYTES]);
                tail_b[tail_off..]
                    .copy_from_slice(&values[values.len() - 1].to_le_bytes()[..F::BYTES]);
                let want_tail = scalar::dot_product::<F>(&tail_a, &tail_b);
                assert_eq!(
                    run(&tail_a, &tail_b),
                    want_tail,
                    "{label}: tail alias {count} {values:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn packed_queries_match_scalar_edges() {
    tier_gate::run_entry(x86::mersenne31::is_zero_avx2, |token, entry| {
        drive_zero::<Mersenne31>(
            M31_QUERY_LANES,
            &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
            |row| entry(token, row),
        );
    });
    tier_gate::run_entry(x86::mersenne31::is_equal_avx2, |token, entry| {
        drive_equal::<Mersenne31>(
            M31_QUERY_LANES,
            &[
                (M31_ONE_ALIASES, M31_ROTATED_ONE_ALIASES),
                (M31_ZERO_ALIASES, ZERO_LANE),
                (M31_PM1_ALIASES, M31_PM1_ALIASES),
            ],
            |left, right| entry(token, left, right),
        );
    });
    tier_gate::run_entry(x86::mersenne31::canonicalize_assign_avx2, |token, entry| {
        drive_canonicalize::<Mersenne31>(
            M31_QUERY_LANES,
            &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
            |dst| entry(token, dst),
        );
    });
    tier_gate::run_entry(x86::mersenne31::is_zero_sse42, |token, entry| {
        drive_zero::<Mersenne31>(
            M31_QUERY_LANES,
            &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
            |row| entry(token, row),
        );
    });
    tier_gate::run_entry(x86::mersenne31::is_equal_sse42, |token, entry| {
        drive_equal::<Mersenne31>(
            M31_QUERY_LANES,
            &[
                (M31_ONE_ALIASES, M31_ROTATED_ONE_ALIASES),
                (M31_ZERO_ALIASES, ZERO_LANE),
                (M31_PM1_ALIASES, M31_PM1_ALIASES),
            ],
            |left, right| entry(token, left, right),
        );
    });
    tier_gate::run_entry(
        x86::mersenne31::canonicalize_assign_sse42,
        |token, entry| {
            drive_canonicalize::<Mersenne31>(
                M31_QUERY_LANES,
                &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
                |dst| entry(token, dst),
            );
        },
    );

    tier_gate::run_entry(x86::goldilocks::is_zero_avx2, |token, entry| {
        drive_zero::<Goldilocks>(
            GLD_QUERY_LANES,
            &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
            |row| entry(token, row),
        );
    });
    tier_gate::run_entry(x86::goldilocks::is_equal_avx2, |token, entry| {
        drive_equal::<Goldilocks>(
            GLD_QUERY_LANES,
            &[
                (GLD_ONE_ALIASES, GLD_ROTATED_ONE_ALIASES),
                (GLD_ZERO_ALIASES, ZERO_LANE),
                (GLD_MAX_ALIASES, GLD_MAX_ALIASES),
            ],
            |left, right| entry(token, left, right),
        );
    });
    tier_gate::run_entry(x86::goldilocks::canonicalize_assign_avx2, |token, entry| {
        drive_canonicalize::<Goldilocks>(
            GLD_QUERY_LANES,
            &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
            |dst| entry(token, dst),
        );
    });
    tier_gate::run_entry(x86::goldilocks::is_zero_sse42, |token, entry| {
        drive_zero::<Goldilocks>(
            GLD_QUERY_LANES,
            &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
            |row| entry(token, row),
        );
    });
    tier_gate::run_entry(x86::goldilocks::is_equal_sse42, |token, entry| {
        drive_equal::<Goldilocks>(
            GLD_QUERY_LANES,
            &[
                (GLD_ONE_ALIASES, GLD_ROTATED_ONE_ALIASES),
                (GLD_ZERO_ALIASES, ZERO_LANE),
                (GLD_MAX_ALIASES, GLD_MAX_ALIASES),
            ],
            |left, right| entry(token, left, right),
        );
    });
    tier_gate::run_entry(
        x86::goldilocks::canonicalize_assign_sse42,
        |token, entry| {
            drive_canonicalize::<Goldilocks>(
                GLD_QUERY_LANES,
                &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
                |dst| entry(token, dst),
            );
        },
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn kernels_avx2_match_reference() {
    tier_gate::run_entry(x86::mersenne31::add_assign_avx2, |token, entry| {
        drive_prime_len::<Mersenne31>(
            M31_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::add_assign::<Mersenne31>(want, src);
            },
            "m31 avx2",
            "add_assign",
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_avx2, |token, entry| {
        drive_prime_len::<Mersenne31>(
            M31_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::sub_assign::<Mersenne31>(want, src);
            },
            "m31 avx2",
            "sub_assign",
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_elementwise_avx2, |token, entry| {
        drive_prime_len::<Mersenne31>(
            M31_LENS,
            |got, want, _, src, b2| {
                *got = vec![0u8; src.len()];
                *want = vec![0u8; src.len()];
                entry(token, got, src, b2);
                prime::mul_elementwise::<Mersenne31>(want, src, b2);
            },
            "m31 avx2",
            "mul_elementwise",
        );
    });
    tier_gate::run_entry(
        x86::mersenne31::mul_elementwise_assign_avx2,
        |token, entry| {
            drive_prime_len::<Mersenne31>(
                M31_LENS,
                |got, want, base, src, _| {
                    entry(token, got, src);
                    prime::mul_elementwise::<Mersenne31>(want, base, src);
                },
                "m31 avx2",
                "mul_elementwise_assign",
            );
        },
    );
    tier_gate::run_entry(x86::mersenne31::dot_product_avx2, |token, entry| {
        drive_dot::<Mersenne31>(
            &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
            "m31 avx2 dot_product",
            |a, b| Elem::<Mersenne31>::from_raw(entry(token, a, b)),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_add_avx2, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, src| {
                entry(token, got, c, src);
                prime::mul_add::<Mersenne31>(want, *e, src);
            },
            "m31 avx2",
            "mul_add",
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_avx2, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, src| {
                *want = src.to_vec();
                entry(token, got, c, src);
                prime::mul_assign::<Mersenne31>(want, *e);
            },
            "m31 avx2",
            "mul_into",
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_assign_avx2, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::mul_assign::<Mersenne31>(want, *e);
            },
            "m31 avx2",
            "mul_assign",
        );
    });
    tier_gate::run_entry(x86::mersenne31::add_assign_scalar_avx2, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::add_assign_scalar::<Mersenne31>(want, *e);
            },
            "m31 avx2",
            "add_assign_scalar",
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_scalar_avx2, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::sub_assign_scalar::<Mersenne31>(want, *e);
            },
            "m31 avx2",
            "sub_assign_scalar",
        );
    });
    tier_gate::run_entry(x86::goldilocks::add_assign_avx2, |token, entry| {
        drive_prime_len::<Goldilocks>(
            GLD_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::add_assign::<Goldilocks>(want, src);
            },
            "gld avx2",
            "add_assign",
        );
    });
    tier_gate::run_entry(x86::goldilocks::sub_assign_avx2, |token, entry| {
        drive_prime_len::<Goldilocks>(
            GLD_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::sub_assign::<Goldilocks>(want, src);
            },
            "gld avx2",
            "sub_assign",
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_elementwise_avx2, |token, entry| {
        drive_prime_len::<Goldilocks>(
            GLD_LENS,
            |got, want, _, src, b2| {
                *got = vec![0u8; src.len()];
                *want = vec![0u8; src.len()];
                entry(token, got, src, b2);
                prime::mul_elementwise::<Goldilocks>(want, src, b2);
            },
            "gld avx2",
            "mul_elementwise",
        );
    });
    tier_gate::run_entry(
        x86::goldilocks::mul_elementwise_assign_avx2,
        |token, entry| {
            drive_prime_len::<Goldilocks>(
                GLD_LENS,
                |got, want, base, src, _| {
                    entry(token, got, src);
                    prime::mul_elementwise::<Goldilocks>(want, base, src);
                },
                "gld avx2",
                "mul_elementwise_assign",
            );
        },
    );
    tier_gate::run_entry(x86::goldilocks::dot_product_avx2, |token, entry| {
        drive_dot::<Goldilocks>(
            &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
            "gld avx2 dot_product",
            |a, b| Elem::<Goldilocks>::from_raw(entry(token, a, b)),
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_add_avx2, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, src| {
                entry(token, got, c, src);
                prime::mul_add::<Goldilocks>(want, *e, src);
            },
            "gld avx2",
            "mul_add",
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_into_avx2, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, src| {
                *want = src.to_vec();
                entry(token, got, c, src);
                prime::mul_assign::<Goldilocks>(want, *e);
            },
            "gld avx2",
            "mul_into",
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_assign_avx2, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::mul_assign::<Goldilocks>(want, *e);
            },
            "gld avx2",
            "mul_assign",
        );
    });
    tier_gate::run_entry(x86::goldilocks::add_assign_scalar_avx2, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::add_assign_scalar::<Goldilocks>(want, *e);
            },
            "gld avx2",
            "add_assign_scalar",
        );
    });
    tier_gate::run_entry(x86::goldilocks::sub_assign_scalar_avx2, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::sub_assign_scalar::<Goldilocks>(want, *e);
            },
            "gld avx2",
            "sub_assign_scalar",
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn kernels_sse42_match_reference() {
    tier_gate::run_entry(x86::mersenne31::add_assign_sse42, |token, entry| {
        drive_prime_len::<Mersenne31>(
            M31_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::add_assign::<Mersenne31>(want, src);
            },
            "m31 sse4.2",
            "add_assign",
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_sse42, |token, entry| {
        drive_prime_len::<Mersenne31>(
            M31_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::sub_assign::<Mersenne31>(want, src);
            },
            "m31 sse4.2",
            "sub_assign",
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_elementwise_sse42, |token, entry| {
        drive_prime_len::<Mersenne31>(
            M31_LENS,
            |got, want, _, src, b2| {
                *got = vec![0u8; src.len()];
                *want = vec![0u8; src.len()];
                entry(token, got, src, b2);
                prime::mul_elementwise::<Mersenne31>(want, src, b2);
            },
            "m31 sse4.2",
            "mul_elementwise",
        );
    });
    tier_gate::run_entry(
        x86::mersenne31::mul_elementwise_assign_sse42,
        |token, entry| {
            drive_prime_len::<Mersenne31>(
                M31_LENS,
                |got, want, base, src, _| {
                    entry(token, got, src);
                    prime::mul_elementwise::<Mersenne31>(want, base, src);
                },
                "m31 sse4.2",
                "mul_elementwise_assign",
            );
        },
    );
    tier_gate::run_entry(x86::mersenne31::dot_product_sse42, |token, entry| {
        drive_dot::<Mersenne31>(
            &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
            "m31 sse4.2 dot_product",
            |a, b| Elem::<Mersenne31>::from_raw(entry(token, a, b)),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_add_sse42, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, src| {
                entry(token, got, c, src);
                prime::mul_add::<Mersenne31>(want, *e, src);
            },
            "m31 sse4.2",
            "mul_add",
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_sse42, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, src| {
                *want = src.to_vec();
                entry(token, got, c, src);
                prime::mul_assign::<Mersenne31>(want, *e);
            },
            "m31 sse4.2",
            "mul_into",
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_assign_sse42, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::mul_assign::<Mersenne31>(want, *e);
            },
            "m31 sse4.2",
            "mul_assign",
        );
    });
    tier_gate::run_entry(x86::mersenne31::add_assign_scalar_sse42, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::add_assign_scalar::<Mersenne31>(want, *e);
            },
            "m31 sse4.2",
            "add_assign_scalar",
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_scalar_sse42, |token, entry| {
        drive_prime_scalar::<Mersenne31, u32>(
            M31_LENS,
            &M31_COEFFS,
            Elem::<Mersenne31>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::sub_assign_scalar::<Mersenne31>(want, *e);
            },
            "m31 sse4.2",
            "sub_assign_scalar",
        );
    });
    tier_gate::run_entry(x86::goldilocks::add_assign_sse42, |token, entry| {
        drive_prime_len::<Goldilocks>(
            GLD_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::add_assign::<Goldilocks>(want, src);
            },
            "gld sse4.2",
            "add_assign",
        );
    });
    tier_gate::run_entry(x86::goldilocks::sub_assign_sse42, |token, entry| {
        drive_prime_len::<Goldilocks>(
            GLD_LENS,
            |got, want, _, src, _| {
                entry(token, got, src);
                prime::sub_assign::<Goldilocks>(want, src);
            },
            "gld sse4.2",
            "sub_assign",
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_elementwise_sse42, |token, entry| {
        drive_prime_len::<Goldilocks>(
            GLD_LENS,
            |got, want, _, src, b2| {
                *got = vec![0u8; src.len()];
                *want = vec![0u8; src.len()];
                entry(token, got, src, b2);
                prime::mul_elementwise::<Goldilocks>(want, src, b2);
            },
            "gld sse4.2",
            "mul_elementwise",
        );
    });
    tier_gate::run_entry(
        x86::goldilocks::mul_elementwise_assign_sse42,
        |token, entry| {
            drive_prime_len::<Goldilocks>(
                GLD_LENS,
                |got, want, base, src, _| {
                    entry(token, got, src);
                    prime::mul_elementwise::<Goldilocks>(want, base, src);
                },
                "gld sse4.2",
                "mul_elementwise_assign",
            );
        },
    );
    tier_gate::run_entry(x86::goldilocks::dot_product_sse42, |token, entry| {
        drive_dot::<Goldilocks>(
            &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
            "gld sse4.2 dot_product",
            |a, b| Elem::<Goldilocks>::from_raw(entry(token, a, b)),
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_add_sse42, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, src| {
                entry(token, got, c, src);
                prime::mul_add::<Goldilocks>(want, *e, src);
            },
            "gld sse4.2",
            "mul_add",
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_into_sse42, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, src| {
                *want = src.to_vec();
                entry(token, got, c, src);
                prime::mul_assign::<Goldilocks>(want, *e);
            },
            "gld sse4.2",
            "mul_into",
        );
    });
    tier_gate::run_entry(x86::goldilocks::mul_assign_sse42, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::mul_assign::<Goldilocks>(want, *e);
            },
            "gld sse4.2",
            "mul_assign",
        );
    });
    tier_gate::run_entry(x86::goldilocks::add_assign_scalar_sse42, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::add_assign_scalar::<Goldilocks>(want, *e);
            },
            "gld sse4.2",
            "add_assign_scalar",
        );
    });
    tier_gate::run_entry(x86::goldilocks::sub_assign_scalar_sse42, |token, entry| {
        drive_prime_scalar::<Goldilocks, u64>(
            GLD_LENS,
            &GLD_COEFFS,
            Elem::<Goldilocks>::from_raw,
            |got, want, c, e, _| {
                entry(token, got, c);
                prime::sub_assign_scalar::<Goldilocks>(want, *e);
            },
            "gld sse4.2",
            "sub_assign_scalar",
        );
    });
}

/// Lane-straddling lengths past the 64-byte vector, each ending in an
/// AVX2 and a scalar remainder.
#[cfg(feature = "simd512")]
const M31_WIDE: &[usize] = &[0, 4, 60, 64, 68, 96, 128, 196, 260, 1020, 1028];
#[cfg(feature = "simd512")]
const GLD_WIDE: &[usize] = &[0, 8, 56, 64, 72, 96, 128, 200, 264, 1024, 1032];

#[cfg(feature = "simd512")]
#[test]
#[allow(clippy::too_many_lines)]
fn kernels_avx512_match_reference() {
    tier_gate::run_entry(
        x86::mersenne31::add_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Mersenne31>(
                M31_WIDE,
                |got, want, _, src, _| {
                    entry(token.v4(), got, src);
                    prime::add_assign::<Mersenne31>(want, src);
                },
                "m31 avx512",
                "add_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::sub_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Mersenne31>(
                M31_WIDE,
                |got, want, _, src, _| {
                    entry(token.v4(), got, src);
                    prime::sub_assign::<Mersenne31>(want, src);
                },
                "m31 avx512",
                "sub_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_elementwise_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Mersenne31>(
                M31_WIDE,
                |got, want, _, src, b2| {
                    *got = vec![0u8; src.len()];
                    *want = vec![0u8; src.len()];
                    entry(token.v4(), got, src, b2);
                    prime::mul_elementwise::<Mersenne31>(want, src, b2);
                },
                "m31 avx512",
                "mul_elementwise",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_elementwise_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Mersenne31>(
                M31_WIDE,
                |got, want, base, src, _| {
                    entry(token.v4(), got, src);
                    prime::mul_elementwise::<Mersenne31>(want, base, src);
                },
                "m31 avx512",
                "mul_elementwise_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::dot_product_avx512,
        |token: X64V4xToken, entry| {
            drive_dot::<Mersenne31>(
                &[M31_ZERO_ALIASES, M31_ONE_ALIASES, M31_PM1_ALIASES],
                "m31 avx512 dot_product",
                |a, b| Elem::<Mersenne31>::from_raw(entry(token.v4(), a, b)),
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_add_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Mersenne31, u32>(
                M31_WIDE,
                &M31_COEFFS,
                Elem::<Mersenne31>::from_raw,
                |got, want, c, e, src| {
                    entry(token.v4(), got, c, src);
                    prime::mul_add::<Mersenne31>(want, *e, src);
                },
                "m31 avx512",
                "mul_add",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_into_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Mersenne31, u32>(
                M31_WIDE,
                &M31_COEFFS,
                Elem::<Mersenne31>::from_raw,
                |got, want, c, e, src| {
                    *want = src.to_vec();
                    entry(token.v4(), got, c, src);
                    prime::mul_assign::<Mersenne31>(want, *e);
                },
                "m31 avx512",
                "mul_into",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Mersenne31, u32>(
                M31_WIDE,
                &M31_COEFFS,
                Elem::<Mersenne31>::from_raw,
                |got, want, c, e, _| {
                    entry(token.v4(), got, c);
                    prime::mul_assign::<Mersenne31>(want, *e);
                },
                "m31 avx512",
                "mul_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::add_assign_scalar_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Mersenne31, u32>(
                M31_WIDE,
                &M31_COEFFS,
                Elem::<Mersenne31>::from_raw,
                |got, want, c, e, _| {
                    entry(token.v4(), got, c);
                    prime::add_assign_scalar::<Mersenne31>(want, *e);
                },
                "m31 avx512",
                "add_assign_scalar",
            );
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::sub_assign_scalar_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Mersenne31, u32>(
                M31_WIDE,
                &M31_COEFFS,
                Elem::<Mersenne31>::from_raw,
                |got, want, c, e, _| {
                    entry(token.v4(), got, c);
                    prime::sub_assign_scalar::<Mersenne31>(want, *e);
                },
                "m31 avx512",
                "sub_assign_scalar",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::add_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Goldilocks>(
                GLD_WIDE,
                |got, want, _, src, _| {
                    entry(token.v4(), got, src);
                    prime::add_assign::<Goldilocks>(want, src);
                },
                "gld avx512",
                "add_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::sub_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Goldilocks>(
                GLD_WIDE,
                |got, want, _, src, _| {
                    entry(token.v4(), got, src);
                    prime::sub_assign::<Goldilocks>(want, src);
                },
                "gld avx512",
                "sub_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_elementwise_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Goldilocks>(
                GLD_WIDE,
                |got, want, _, src, b2| {
                    *got = vec![0u8; src.len()];
                    *want = vec![0u8; src.len()];
                    entry(token.v4(), got, src, b2);
                    prime::mul_elementwise::<Goldilocks>(want, src, b2);
                },
                "gld avx512",
                "mul_elementwise",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_elementwise_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_len::<Goldilocks>(
                GLD_WIDE,
                |got, want, base, src, _| {
                    entry(token.v4(), got, src);
                    prime::mul_elementwise::<Goldilocks>(want, base, src);
                },
                "gld avx512",
                "mul_elementwise_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::dot_product_avx512,
        |token: X64V4xToken, entry| {
            drive_dot::<Goldilocks>(
                &[GLD_ZERO_ALIASES, GLD_ONE_ALIASES, GLD_MAX_ALIASES],
                "gld avx512 dot_product",
                |a, b| Elem::<Goldilocks>::from_raw(entry(token.v4(), a, b)),
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_add_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Goldilocks, u64>(
                GLD_WIDE,
                &GLD_COEFFS,
                Elem::<Goldilocks>::from_raw,
                |got, want, c, e, src| {
                    entry(token.v4(), got, c, src);
                    prime::mul_add::<Goldilocks>(want, *e, src);
                },
                "gld avx512",
                "mul_add",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_into_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Goldilocks, u64>(
                GLD_WIDE,
                &GLD_COEFFS,
                Elem::<Goldilocks>::from_raw,
                |got, want, c, e, src| {
                    *want = src.to_vec();
                    entry(token.v4(), got, c, src);
                    prime::mul_assign::<Goldilocks>(want, *e);
                },
                "gld avx512",
                "mul_into",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_assign_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Goldilocks, u64>(
                GLD_WIDE,
                &GLD_COEFFS,
                Elem::<Goldilocks>::from_raw,
                |got, want, c, e, _| {
                    entry(token.v4(), got, c);
                    prime::mul_assign::<Goldilocks>(want, *e);
                },
                "gld avx512",
                "mul_assign",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::add_assign_scalar_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Goldilocks, u64>(
                GLD_WIDE,
                &GLD_COEFFS,
                Elem::<Goldilocks>::from_raw,
                |got, want, c, e, _| {
                    entry(token.v4(), got, c);
                    prime::add_assign_scalar::<Goldilocks>(want, *e);
                },
                "gld avx512",
                "add_assign_scalar",
            );
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::sub_assign_scalar_avx512,
        |token: X64V4xToken, entry| {
            drive_prime_scalar::<Goldilocks, u64>(
                GLD_WIDE,
                &GLD_COEFFS,
                Elem::<Goldilocks>::from_raw,
                |got, want, c, e, _| {
                    entry(token.v4(), got, c);
                    prime::sub_assign_scalar::<Goldilocks>(want, *e);
                },
                "gld avx512",
                "sub_assign_scalar",
            );
        },
    );
}
/// Non-canonical lanes through every prime entry: buffers whose lanes
/// hold `p`, wider aliases, and all-ones words must match the portable
/// prime reference lane for lane, and every stored lane must be
/// canonical — accumulate, in-place, overwrite, elementwise, broadcast,
/// and tails included, at lane-straddling lengths.
#[test]
// Nine entries times three tiers at a dozen lengths each: a table by nature.
#[allow(clippy::too_many_lines)]
fn prime_entries_canonicalize_noncanonical_lanes() {
    // Cycle lane words across a buffer, little-endian lanes.
    fn fill(len: usize, words: &[u64], lane_bytes: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut i = 0;
        while out.len() < len {
            out.extend_from_slice(&words[i % words.len()].to_le_bytes()[..lane_bytes]);
            i += 1;
        }
        out.truncate(len);
        out
    }
    // Every lane-sized chunk holds a value below the modulus.
    fn assert_canonical(label: &str, buf: &[u8], lane_bytes: usize, modulus: u64) {
        for (i, lane) in buf.chunks_exact(lane_bytes).enumerate() {
            let mut word = 0u64;
            for (j, &b) in lane.iter().enumerate() {
                word |= u64::from(b) << (8 * j);
            }
            assert!(
                word < modulus,
                "{label}: lane {i} holds {word:#x}, want < {modulus:#x}"
            );
        }
    }

    const P31: u64 = crate::field::mersenne31::MODULUS as u64;
    const PGLD: u64 = crate::field::goldilocks::MODULUS;
    const L32: &[u64] = &[
        0,
        1,
        P31 - 1,
        P31,
        P31 + 1,
        0x8000_0000,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ];
    const C32: &[u64] = &[0, 1, 2, 0x53, P31, 0xFFFF_FFFF];
    const L64: &[u64] = &[
        0,
        1,
        PGLD - 1,
        PGLD,
        PGLD + 1,
        0x1_0000_0000,
        u64::MAX - 1,
        u64::MAX,
    ];
    const C64: &[u64] = &[0, 1, 2, 0x53, PGLD, u64::MAX];

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::cast_possible_truncation)]
    fn drive_m31(
        label: &str,
        add: impl Fn(&mut [u8], &[u8]),
        sub: impl Fn(&mut [u8], &[u8]),
        muladd: impl Fn(&mut [u8], u32, &[u8]),
        mulinto: impl Fn(&mut [u8], u32, &[u8]),
        mulassign: impl Fn(&mut [u8], u32),
        elemwise: impl Fn(&mut [u8], &[u8], &[u8]),
        elemwise_assign: impl Fn(&mut [u8], &[u8]),
        addscalar: impl Fn(&mut [u8], u32),
        subscalar: impl Fn(&mut [u8], u32),
    ) {
        use crate::field::FieldElem as _;
        use crate::field::mersenne31::Mersenne31;
        for &len in M31_LENS {
            let src = fill(len, L32, 4);
            let base = fill(len, &L32[3..], 4);
            let other = fill(len, &L32[5..], 4);

            let mut got = base.clone();
            let mut want = base.clone();
            add(&mut got, &src);
            prime::add_assign::<Mersenne31>(&mut want, &src);
            assert_eq!(got, want, "{label} add_assign len {len}");
            assert_canonical(label, &got, 4, P31);

            let mut got = base.clone();
            let mut want = base.clone();
            sub(&mut got, &src);
            prime::sub_assign::<Mersenne31>(&mut want, &src);
            assert_eq!(got, want, "{label} sub_assign len {len}");
            assert_canonical(label, &got, 4, P31);

            // A small-minuend, aliased-subtrahend pair the rotation
            // above never aligns: `0 - 0xFFFF_FFFF` must be `p - 1`.
            let sub_base = fill(len, &L32[1..], 4);
            let mut got = sub_base.clone();
            let mut want = sub_base.clone();
            sub(&mut got, &src);
            prime::sub_assign::<Mersenne31>(&mut want, &src);
            assert_eq!(got, want, "{label} sub_assign shifted len {len}");
            assert_canonical(label, &got, 4, P31);

            let mut got = vec![0u8; len];
            let mut want = vec![0u8; len];
            elemwise(&mut got, &src, &other);
            prime::mul_elementwise::<Mersenne31>(&mut want, &src, &other);
            assert_eq!(got, want, "{label} mul_elementwise len {len}");
            assert_canonical(label, &got, 4, P31);

            let mut got = base.clone();
            let mut want = base.clone();
            elemwise_assign(&mut got, &src);
            prime::mul_elementwise::<Mersenne31>(&mut want, &base, &src);
            assert_eq!(got, want, "{label} mul_elementwise_assign len {len}");
            assert_canonical(label, &got, 4, P31);

            for &c in C32 {
                let c32 = c as u32;
                let e = Elem::<Mersenne31>::from_raw(c32);
                let mut got = base.clone();
                let mut want = base.clone();
                muladd(&mut got, c32, &src);
                prime::mul_add::<Mersenne31>(&mut want, e, &src);
                assert_eq!(got, want, "{label} mul_add len {len} coeff {c:#x}");
                // A zero coefficient is a defined no-op at every level
                // (ops fast path, scalar reference, kernel entry), so
                // untouched input lanes are preserved, not canonicalized.
                if !e.is_zero() {
                    assert_canonical(label, &got, 4, P31);
                }

                let mut got = vec![0u8; len];
                let mut want = vec![0u8; len];
                mulinto(&mut got, c32, &src);
                prime::mul_add::<Mersenne31>(&mut want, e, &src);
                // Overwrite of a zero buffer is the product itself.
                assert_eq!(got, want, "{label} mul_into len {len} coeff {c:#x}");
                assert_canonical(label, &got, 4, P31);

                let mut got = base.clone();
                let mut want = base.clone();
                mulassign(&mut got, c32);
                prime::mul_assign::<Mersenne31>(&mut want, e);
                assert_eq!(got, want, "{label} mul_assign len {len} coeff {c:#x}");
                // A unit coefficient is a defined no-op, preserving
                // untouched input lanes.
                if !e.is_one() {
                    assert_canonical(label, &got, 4, P31);
                }

                let mut got = base.clone();
                let mut want = base.clone();
                addscalar(&mut got, c32);
                prime::add_assign_scalar::<Mersenne31>(&mut want, e);
                assert_eq!(
                    got, want,
                    "{label} add_assign_scalar len {len} coeff {c:#x}"
                );
                assert_canonical(label, &got, 4, P31);

                let mut got = base.clone();
                let mut want = base.clone();
                subscalar(&mut got, c32);
                prime::sub_assign_scalar::<Mersenne31>(&mut want, e);
                assert_eq!(
                    got, want,
                    "{label} sub_assign_scalar len {len} coeff {c:#x}"
                );
                assert_canonical(label, &got, 4, P31);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_gld(
        label: &str,
        add: impl Fn(&mut [u8], &[u8]),
        sub: impl Fn(&mut [u8], &[u8]),
        muladd: impl Fn(&mut [u8], u64, &[u8]),
        mulinto: impl Fn(&mut [u8], u64, &[u8]),
        mulassign: impl Fn(&mut [u8], u64),
        elemwise: impl Fn(&mut [u8], &[u8], &[u8]),
        elemwise_assign: impl Fn(&mut [u8], &[u8]),
        addscalar: impl Fn(&mut [u8], u64),
        subscalar: impl Fn(&mut [u8], u64),
    ) {
        use crate::field::FieldElem as _;
        use crate::field::goldilocks::Goldilocks;
        for &len in GLD_LENS {
            let src = fill(len, L64, 8);
            let base = fill(len, &L64[3..], 8);
            let other = fill(len, &L64[5..], 8);

            let mut got = base.clone();
            let mut want = base.clone();
            add(&mut got, &src);
            prime::add_assign::<Goldilocks>(&mut want, &src);
            assert_eq!(got, want, "{label} add_assign len {len}");
            assert_canonical(label, &got, 8, PGLD);

            let mut got = base.clone();
            let mut want = base.clone();
            sub(&mut got, &src);
            prime::sub_assign::<Goldilocks>(&mut want, &src);
            assert_eq!(got, want, "{label} sub_assign len {len}");
            assert_canonical(label, &got, 8, PGLD);

            let mut got = vec![0u8; len];
            let mut want = vec![0u8; len];
            elemwise(&mut got, &src, &other);
            prime::mul_elementwise::<Goldilocks>(&mut want, &src, &other);
            assert_eq!(got, want, "{label} mul_elementwise len {len}");
            assert_canonical(label, &got, 8, PGLD);

            let mut got = base.clone();
            let mut want = base.clone();
            elemwise_assign(&mut got, &src);
            prime::mul_elementwise::<Goldilocks>(&mut want, &base, &src);
            assert_eq!(got, want, "{label} mul_elementwise_assign len {len}");
            assert_canonical(label, &got, 8, PGLD);

            for &c in C64 {
                let e = Elem::<Goldilocks>::from_raw(c);
                let mut got = base.clone();
                let mut want = base.clone();
                muladd(&mut got, c, &src);
                prime::mul_add::<Goldilocks>(&mut want, e, &src);
                assert_eq!(got, want, "{label} mul_add len {len} coeff {c:#x}");
                // A zero coefficient is a defined no-op at every level
                // (ops fast path, scalar reference, kernel entry), so
                // untouched input lanes are preserved, not canonicalized.
                if !e.is_zero() {
                    assert_canonical(label, &got, 8, PGLD);
                }

                let mut got = vec![0u8; len];
                let mut want = vec![0u8; len];
                mulinto(&mut got, c, &src);
                prime::mul_add::<Goldilocks>(&mut want, e, &src);
                assert_eq!(got, want, "{label} mul_into len {len} coeff {c:#x}");
                assert_canonical(label, &got, 8, PGLD);

                let mut got = base.clone();
                let mut want = base.clone();
                mulassign(&mut got, c);
                prime::mul_assign::<Goldilocks>(&mut want, e);
                assert_eq!(got, want, "{label} mul_assign len {len} coeff {c:#x}");
                // A unit coefficient is a defined no-op, preserving
                // untouched input lanes.
                if !e.is_one() {
                    assert_canonical(label, &got, 8, PGLD);
                }

                let mut got = base.clone();
                let mut want = base.clone();
                addscalar(&mut got, c);
                prime::add_assign_scalar::<Goldilocks>(&mut want, e);
                assert_eq!(
                    got, want,
                    "{label} add_assign_scalar len {len} coeff {c:#x}"
                );
                assert_canonical(label, &got, 8, PGLD);

                let mut got = base.clone();
                let mut want = base.clone();
                subscalar(&mut got, c);
                prime::sub_assign_scalar::<Goldilocks>(&mut want, e);
                assert_eq!(
                    got, want,
                    "{label} sub_assign_scalar len {len} coeff {c:#x}"
                );
                assert_canonical(label, &got, 8, PGLD);
            }
        }
    }

    /// Exhaustive boundary-word pairs for the Mersenne31 entries: for
    /// every ordered pair of the seven boundary words `0, 1, p-1, p,
    /// p+1, 2p, 2p+1 (= u32::MAX)`, one operand holds `x` in every
    /// lane and the other holds `y`, so every lane position sees every
    /// boundary value against every other in both operand roles. The
    /// expectations come from an independent `u128 % p` model, not the
    /// crate's reference.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn drive_m31_pairs(
        label: &str,
        add: impl Fn(&mut [u8], &[u8]),
        sub: impl Fn(&mut [u8], &[u8]),
        muladd: impl Fn(&mut [u8], u32, &[u8]),
        mulinto: impl Fn(&mut [u8], u32, &[u8]),
        mulassign: impl Fn(&mut [u8], u32),
        elemwise: impl Fn(&mut [u8], &[u8], &[u8]),
        elemwise_assign: impl Fn(&mut [u8], &[u8]),
        addscalar: impl Fn(&mut [u8], u32),
        subscalar: impl Fn(&mut [u8], u32),
    ) {
        const P: u32 = crate::field::mersenne31::MODULUS;
        const WORDS: [u32; 7] = [0, 1, P - 1, P, P + 1, 2 * P, u32::MAX];
        // Lengths straddling the SSE4.2 lane/tile (16/64 bytes), the
        // AVX2 lane/tile (32/128), and the AVX-512 lane (64), each
        // ending in a vector or scalar tail somewhere.
        const LENS: &[usize] = &[16, 20, 32, 64, 68, 128, 132];
        const COEFFS: [u32; 6] = [0, 1, 2, 0x53, P, u32::MAX];
        let wide = u128::from(P);
        let canon = |v: u32| u128::from(v) % wide;
        let word = |v: u128| u32::try_from(v).unwrap();
        let fill = |len: usize, w: u32| -> Vec<u8> {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };

        for &len in LENS {
            let pairs = WORDS
                .iter()
                .flat_map(|&x| WORDS.iter().map(move |&y| (x, y)));
            for (x, y) in pairs {
                let (cx, cy) = (canon(x), canon(y));
                let dst_x = fill(len, x);
                let src_y = fill(len, y);

                let mut got = dst_x.clone();
                add(&mut got, &src_y);
                let want = fill(len, word((cx + cy) % wide));
                assert_eq!(got, want, "{label} pair add {x:#x} {y:#x} len {len}");

                let mut got = dst_x.clone();
                sub(&mut got, &src_y);
                let want = fill(len, word((cx + wide - cy) % wide));
                assert_eq!(got, want, "{label} pair sub {x:#x} {y:#x} len {len}");

                let mut got = vec![0u8; len];
                elemwise(&mut got, &dst_x, &src_y);
                let want = fill(len, word(cx * cy % wide));
                assert_eq!(got, want, "{label} pair elemwise {x:#x} {y:#x} len {len}");

                let mut got = dst_x.clone();
                elemwise_assign(&mut got, &src_y);
                assert_eq!(
                    got,
                    fill(len, word(cx * cy % wide)),
                    "{label} pair elemwise_assign {x:#x} {y:#x} len {len}"
                );

                for &cv in &COEFFS {
                    let c = canon(cv);
                    let mut got = dst_x.clone();
                    muladd(&mut got, cv, &src_y);
                    // A zero-valued coefficient is a defined no-op that
                    // preserves the untouched lanes byte for byte.
                    let expected = if c == 0 {
                        x
                    } else {
                        word((cx + c * cy) % wide)
                    };
                    assert_eq!(
                        got,
                        fill(len, expected),
                        "{label} pair mul_add {x:#x} {y:#x} coeff {cv:#x} len {len}"
                    );

                    let mut got = vec![0u8; len];
                    mulinto(&mut got, cv, &src_y);
                    let expected = if c == 0 { 0 } else { word(c * cy % wide) };
                    assert_eq!(
                        got,
                        fill(len, expected),
                        "{label} pair mul_into {x:#x} {y:#x} coeff {cv:#x} len {len}"
                    );

                    let mut got = dst_x.clone();
                    mulassign(&mut got, cv);
                    // A unit-valued coefficient is a defined no-op; a
                    // zero-valued one zeroes the buffer.
                    let expected = if c == 0 {
                        0
                    } else if c == 1 {
                        x
                    } else {
                        word(c * cx % wide)
                    };
                    assert_eq!(
                        got,
                        fill(len, expected),
                        "{label} pair mul_assign {x:#x} coeff {cv:#x} len {len}"
                    );
                }

                for &v in &WORDS {
                    let cv = canon(v);
                    let mut got = dst_x.clone();
                    addscalar(&mut got, v);
                    assert_eq!(
                        got,
                        fill(len, word((cx + cv) % wide)),
                        "{label} pair add_scalar {x:#x} value {v:#x} len {len}"
                    );

                    let mut got = dst_x.clone();
                    subscalar(&mut got, v);
                    assert_eq!(
                        got,
                        fill(len, word((cx + wide - cv) % wide)),
                        "{label} pair sub_scalar {x:#x} value {v:#x} len {len}"
                    );
                }
            }
        }
    }

    macro_rules! canonicalize_tier {
        ($m31_add:path, $m31_sub:path, $m31_muladd:path, $m31_mulinto:path,
         $m31_mulassign:path, $m31_elemwise:path, $m31_elemwise_assign:path,
         $m31_addscalar:path, $m31_subscalar:path, $gld_add:path, $gld_sub:path,
         $gld_muladd:path, $gld_mulinto:path, $gld_mulassign:path, $gld_elemwise:path,
         $gld_elemwise_assign:path, $gld_addscalar:path, $gld_subscalar:path,
         $m31_label:literal, $gld_label:literal, $wide:expr) => {
            tier_gate::run_entry($m31_add, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| entry($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_sub, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| entry($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_muladd, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| entry($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_mulinto, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| entry($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_mulassign, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| entry($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_elemwise, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| entry($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_elemwise_assign, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| entry($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_addscalar, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| entry($wide(token), dst, c),
                    |dst, c| $m31_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($m31_subscalar, |token, entry| {
                drive_m31(
                    $m31_label,
                    |dst, src| $m31_add($wide(token), dst, src),
                    |dst, src| $m31_sub($wide(token), dst, src),
                    |dst, c, src| $m31_muladd($wide(token), dst, c, src),
                    |dst, c, src| $m31_mulinto($wide(token), dst, c, src),
                    |dst, c| $m31_mulassign($wide(token), dst, c),
                    |dst, a, b| $m31_elemwise($wide(token), dst, a, b),
                    |dst, s| $m31_elemwise_assign($wide(token), dst, s),
                    |dst, c| $m31_addscalar($wide(token), dst, c),
                    |dst, c| entry($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_add, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| entry($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_sub, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| entry($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_muladd, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| entry($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_mulinto, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| entry($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_mulassign, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| entry($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_elemwise, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| entry($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_elemwise_assign, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| entry($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_addscalar, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| entry($wide(token), dst, c),
                    |dst, c| $gld_subscalar($wide(token), dst, c),
                );
            });
            tier_gate::run_entry($gld_subscalar, |token, entry| {
                drive_gld(
                    $gld_label,
                    |dst, src| $gld_add($wide(token), dst, src),
                    |dst, src| $gld_sub($wide(token), dst, src),
                    |dst, c, src| $gld_muladd($wide(token), dst, c, src),
                    |dst, c, src| $gld_mulinto($wide(token), dst, c, src),
                    |dst, c| $gld_mulassign($wide(token), dst, c),
                    |dst, a, b| $gld_elemwise($wide(token), dst, a, b),
                    |dst, s| $gld_elemwise_assign($wide(token), dst, s),
                    |dst, c| $gld_addscalar($wide(token), dst, c),
                    |dst, c| entry($wide(token), dst, c),
                );
            });
        };
    }

    canonicalize_tier!(
        x86::mersenne31::add_assign_avx2,
        x86::mersenne31::sub_assign_avx2,
        x86::mersenne31::mul_add_avx2,
        x86::mersenne31::mul_into_avx2,
        x86::mersenne31::mul_assign_avx2,
        x86::mersenne31::mul_elementwise_avx2,
        x86::mersenne31::mul_elementwise_assign_avx2,
        x86::mersenne31::add_assign_scalar_avx2,
        x86::mersenne31::sub_assign_scalar_avx2,
        x86::goldilocks::add_assign_avx2,
        x86::goldilocks::sub_assign_avx2,
        x86::goldilocks::mul_add_avx2,
        x86::goldilocks::mul_into_avx2,
        x86::goldilocks::mul_assign_avx2,
        x86::goldilocks::mul_elementwise_avx2,
        x86::goldilocks::mul_elementwise_assign_avx2,
        x86::goldilocks::add_assign_scalar_avx2,
        x86::goldilocks::sub_assign_scalar_avx2,
        "m31 avx2 noncanonical",
        "gld avx2 noncanonical",
        |token: X64V3Token| token
    );
    tier_gate::run_entry(x86::mersenne31::add_assign_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| entry(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| entry(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_add_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| entry(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| entry(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_assign_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| entry(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_elementwise_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| entry(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(
        x86::mersenne31::mul_elementwise_assign_avx2,
        |token, entry| {
            drive_m31_pairs(
                "m31 avx2 pairs",
                |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
                |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
                |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
                |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
                |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
                |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
                |dst, s| entry(token, dst, s),
                |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
                |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
            );
        },
    );
    tier_gate::run_entry(x86::mersenne31::add_assign_scalar_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| entry(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_avx2(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_scalar_avx2, |token, entry| {
        drive_m31_pairs(
            "m31 avx2 pairs",
            |dst, src| x86::mersenne31::add_assign_avx2(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_avx2(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_avx2(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_avx2(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_avx2(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_avx2(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_avx2(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_avx2(token, dst, c),
            |dst, c| entry(token, dst, c),
        );
    });

    canonicalize_tier!(
        x86::mersenne31::add_assign_sse42,
        x86::mersenne31::sub_assign_sse42,
        x86::mersenne31::mul_add_sse42,
        x86::mersenne31::mul_into_sse42,
        x86::mersenne31::mul_assign_sse42,
        x86::mersenne31::mul_elementwise_sse42,
        x86::mersenne31::mul_elementwise_assign_sse42,
        x86::mersenne31::add_assign_scalar_sse42,
        x86::mersenne31::sub_assign_scalar_sse42,
        x86::goldilocks::add_assign_sse42,
        x86::goldilocks::sub_assign_sse42,
        x86::goldilocks::mul_add_sse42,
        x86::goldilocks::mul_into_sse42,
        x86::goldilocks::mul_assign_sse42,
        x86::goldilocks::mul_elementwise_sse42,
        x86::goldilocks::mul_elementwise_assign_sse42,
        x86::goldilocks::add_assign_scalar_sse42,
        x86::goldilocks::sub_assign_scalar_sse42,
        "m31 sse4.2 noncanonical",
        "gld sse4.2 noncanonical",
        |token: X64V2Token| token
    );
    tier_gate::run_entry(x86::mersenne31::add_assign_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| entry(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| entry(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_add_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| entry(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| entry(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_assign_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| entry(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::mul_elementwise_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| entry(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(
        x86::mersenne31::mul_elementwise_assign_sse42,
        |token, entry| {
            drive_m31_pairs(
                "m31 sse4.2 pairs",
                |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
                |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
                |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
                |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
                |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
                |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
                |dst, s| entry(token, dst, s),
                |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
                |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
            );
        },
    );
    tier_gate::run_entry(x86::mersenne31::add_assign_scalar_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| entry(token, dst, c),
            |dst, c| x86::mersenne31::sub_assign_scalar_sse42(token, dst, c),
        );
    });
    tier_gate::run_entry(x86::mersenne31::sub_assign_scalar_sse42, |token, entry| {
        drive_m31_pairs(
            "m31 sse4.2 pairs",
            |dst, src| x86::mersenne31::add_assign_sse42(token, dst, src),
            |dst, src| x86::mersenne31::sub_assign_sse42(token, dst, src),
            |dst, c, src| x86::mersenne31::mul_add_sse42(token, dst, c, src),
            |dst, c, src| x86::mersenne31::mul_into_sse42(token, dst, c, src),
            |dst, c| x86::mersenne31::mul_assign_sse42(token, dst, c),
            |dst, a, b| x86::mersenne31::mul_elementwise_sse42(token, dst, a, b),
            |dst, s| x86::mersenne31::mul_elementwise_assign_sse42(token, dst, s),
            |dst, c| x86::mersenne31::add_assign_scalar_sse42(token, dst, c),
            |dst, c| entry(token, dst, c),
        );
    });
    #[cfg(feature = "simd512")]
    {
        canonicalize_tier!(
            x86::mersenne31::add_assign_avx512,
            x86::mersenne31::sub_assign_avx512,
            x86::mersenne31::mul_add_avx512,
            x86::mersenne31::mul_into_avx512,
            x86::mersenne31::mul_assign_avx512,
            x86::mersenne31::mul_elementwise_avx512,
            x86::mersenne31::mul_elementwise_assign_avx512,
            x86::mersenne31::add_assign_scalar_avx512,
            x86::mersenne31::sub_assign_scalar_avx512,
            x86::goldilocks::add_assign_avx512,
            x86::goldilocks::sub_assign_avx512,
            x86::goldilocks::mul_add_avx512,
            x86::goldilocks::mul_into_avx512,
            x86::goldilocks::mul_assign_avx512,
            x86::goldilocks::mul_elementwise_avx512,
            x86::goldilocks::mul_elementwise_assign_avx512,
            x86::goldilocks::add_assign_scalar_avx512,
            x86::goldilocks::sub_assign_scalar_avx512,
            "m31 avx512 noncanonical",
            "gld avx512 noncanonical",
            |token: X64V4xToken| token.v4()
        );
        tier_gate::run_entry(
            x86::mersenne31::add_assign_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| entry(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::sub_assign_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| entry(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::mul_add_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| entry(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::mul_into_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| entry(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::mul_assign_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| entry(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::mul_elementwise_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| entry(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::mul_elementwise_assign_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| entry(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::add_assign_scalar_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| entry(token.v4(), dst, c),
                    |dst, c| x86::mersenne31::sub_assign_scalar_avx512(token.v4(), dst, c),
                );
            },
        );
        tier_gate::run_entry(
            x86::mersenne31::sub_assign_scalar_avx512,
            |token: X64V4xToken, entry| {
                drive_m31_pairs(
                    "m31 avx512 pairs",
                    |dst, src| x86::mersenne31::add_assign_avx512(token.v4(), dst, src),
                    |dst, src| x86::mersenne31::sub_assign_avx512(token.v4(), dst, src),
                    |dst, c, src| x86::mersenne31::mul_add_avx512(token.v4(), dst, c, src),
                    |dst, c, src| x86::mersenne31::mul_into_avx512(token.v4(), dst, c, src),
                    |dst, c| x86::mersenne31::mul_assign_avx512(token.v4(), dst, c),
                    |dst, a, b| x86::mersenne31::mul_elementwise_avx512(token.v4(), dst, a, b),
                    |dst, s| x86::mersenne31::mul_elementwise_assign_avx512(token.v4(), dst, s),
                    |dst, c| x86::mersenne31::add_assign_scalar_avx512(token.v4(), dst, c),
                    |dst, c| entry(token.v4(), dst, c),
                );
            },
        );
    }
}
/// The AVX-512 Mersenne multiplies screen operand lanes for bit 31:
/// per register group for the in-place entries, per call for the
/// out-of-place entries. A single high-bit alias at every dword lane
/// of one complete screened group, swept across the group's registers
/// in each operand role, plus a lane past the last whole group, the
/// sub-lane tail, and raw-alias coefficients for the M31 scalar
/// multiplies, must leave every lane equal to the portable reference
/// and canonical.
#[cfg(feature = "simd512")]
#[test]
// Five m31 and three qm31 entries per alias placement: a table by nature.
#[allow(clippy::too_many_lines)]
fn mersenne_kernels_avx512_screen_reaches_every_lane() {
    use crate::field::quad_mersenne31::QuadMersenne31;
    const P: u32 = crate::field::mersenne31::MODULUS;
    // Forty-nine 64-byte lanes and a sub-lane tail of one QM31 element.
    const LEN: usize = 3 * 1024 + 72;
    // Word positions: one complete screened group (64 dword lanes,
    // registers 0-3) swept lane by lane, the lane past the last whole
    // group, and the tail word; `None` is the all-canonical control.
    // Positions 300 and 767 from the earlier spot sweep lie inside that
    // group and stay covered by the sweep.
    const GROUP_WORDS: usize = 64;
    const AT_EXTRA: [Option<usize>; 3] = [None, Some(770), Some(784)];
    // `p`, then patterns whose bit 31 breaks the doubled operand or,
    // against a large partner, overflows the product split.
    const ALIASES: [u32; 5] = [P, 0x8000_0000, 0xE000_0000, 0xFFFF_FFFE, u32::MAX];
    const RAW_COEFFS: [u32; 5] = [P, 0x8000_0000, 0xE000_0000, 0xFFFF_FFFE, u32::MAX];
    let canonical = |seed: u64| -> Vec<u8> {
        let mut out = noise(LEN, seed);
        for lane in out.chunks_exact_mut(4) {
            let word = u32::from_le_bytes(lane.try_into().unwrap());
            lane.copy_from_slice(&Elem::<Mersenne31>::from_raw(word).to_raw().to_le_bytes());
        }
        out
    };
    // The alias lane meets the largest canonical word in the other
    // operand, the partner that drives the product split highest.
    let place = |mut buf: Vec<u8>, at: Option<usize>, word: u32| -> Vec<u8> {
        if let Some(index) = at {
            buf[4 * index..4 * index + 4].copy_from_slice(&word.to_le_bytes());
        }
        buf
    };
    let check = |label: &str, got: &[u8], want: &[u8]| {
        assert_eq!(got, want, "{label}");
        for (i, lane) in got.chunks_exact(4).enumerate() {
            let word = u32::from_le_bytes(lane.try_into().unwrap());
            assert!(word < P, "{label}: lane {i} holds {word:#x}");
        }
    };
    let coeff = P - 1;
    let m31 = Elem::<Mersenne31>::from_raw(coeff);
    let qm31 = Elem::<QuadMersenne31>::from_raw([coeff, P - 2]);
    for at in AT_EXTRA.into_iter().chain((0..GROUP_WORDS).map(Some)) {
        for alias in ALIASES {
            for (role, (x, y)) in [
                (
                    "first",
                    (
                        place(canonical(0x51), at, alias),
                        place(canonical(0x52), at, P - 1),
                    ),
                ),
                (
                    "second",
                    (
                        place(canonical(0x51), at, P - 1),
                        place(canonical(0x52), at, alias),
                    ),
                ),
            ] {
                let label = |op: &str| format!("{op} alias {alias:#x} at {at:?} in {role}");

                let mut want = x.clone();
                tier_gate::run_entry(
                    x86::mersenne31::mul_add_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = x.clone();
                        entry(token.v4(), &mut got, coeff, &y);
                        prime::mul_add::<Mersenne31>(&mut want, m31, &y);
                        check(&label("m31 mul_add"), &got, &want);
                    },
                );
                tier_gate::run_entry(
                    x86::mersenne31::mul_into_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = vec![0u8; LEN];
                        let mut want = vec![0u8; LEN];
                        entry(token.v4(), &mut got, coeff, &y);
                        prime::mul_add::<Mersenne31>(&mut want, m31, &y);
                        check(&label("m31 mul_into"), &got, &want);
                    },
                );
                tier_gate::run_entry(
                    x86::mersenne31::mul_assign_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = x.clone();
                        let mut want = x.clone();
                        entry(token.v4(), &mut got, coeff);
                        prime::mul_assign::<Mersenne31>(&mut want, m31);
                        check(&label("m31 mul_assign"), &got, &want);
                    },
                );
                tier_gate::run_entry(
                    x86::mersenne31::mul_elementwise_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = vec![0u8; LEN];
                        let mut want = vec![0u8; LEN];
                        entry(token.v4(), &mut got, &x, &y);
                        prime::mul_elementwise::<Mersenne31>(&mut want, &x, &y);
                        check(&label("m31 mul_elementwise"), &got, &want);
                    },
                );
                let mut want = x.clone();
                prime::mul_elementwise::<Mersenne31>(&mut want, &x, &y);
                tier_gate::run_entry(
                    x86::mersenne31::mul_elementwise_assign_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = x.clone();
                        entry(token.v4(), &mut got, &y);
                        check(&label("m31 mul_elementwise_assign"), &got, &want);
                    },
                );
                let mut want = x.clone();
                tier_gate::run_entry(
                    x86::quad_mersenne31::mul_add_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = x.clone();
                        entry(token.v4(), &mut got, qm31, &y);
                        prime::mul_add::<QuadMersenne31>(&mut want, qm31, &y);
                        check(&label("qm31 mul_add"), &got, &want);
                    },
                );
                tier_gate::run_entry(
                    x86::quad_mersenne31::mul_into_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = vec![0u8; LEN];
                        let mut want = vec![0u8; LEN];
                        entry(token.v4(), &mut got, qm31, &y);
                        prime::mul_add::<QuadMersenne31>(&mut want, qm31, &y);
                        check(&label("qm31 mul_into"), &got, &want);
                    },
                );
                let mut want = vec![0u8; LEN];
                prime::mul_elementwise::<QuadMersenne31>(&mut want, &x, &y);
                tier_gate::run_entry(
                    x86::quad_mersenne31::mul_elementwise_avx512,
                    |token: X64V4xToken, entry| {
                        let mut got = vec![0u8; LEN];
                        entry(token.v4(), &mut got, &x, &y);
                        check(&label("qm31 mul_elementwise"), &got, &want);
                    },
                );

                for raw in RAW_COEFFS {
                    let rc = Elem::<Mersenne31>::from_raw(raw);
                    // A zero- or unit-valued raw coefficient is a defined
                    // no-op mirroring the portable reference (`mul_assign`
                    // preserves the buffer byte for byte, `mul_into`
                    // zeroes or copies it), so only equality applies.
                    // Otherwise every stored lane must be canonical.
                    let check_canonical = !rc.is_zero() && !rc.is_one();
                    let run_coeff = |op: &str, got: &[u8], want: &[u8]| {
                        let coined = label(&format!("{op} coeff {raw:#x}"));
                        assert_eq!(got, want, "{coined}");
                        if check_canonical {
                            for (i, lane) in got.chunks_exact(4).enumerate() {
                                let word = u32::from_le_bytes(lane.try_into().unwrap());
                                assert!(word < P, "{coined}: lane {i} holds {word:#x}");
                            }
                        }
                    };
                    tier_gate::run_entry(
                        x86::mersenne31::mul_assign_avx512,
                        |token: X64V4xToken, entry| {
                            let mut got = x.clone();
                            let mut want = x.clone();
                            entry(token.v4(), &mut got, raw);
                            prime::mul_assign::<Mersenne31>(&mut want, rc);
                            run_coeff("m31 mul_assign", &got, &want);
                        },
                    );
                    tier_gate::run_entry(
                        x86::mersenne31::mul_into_avx512,
                        |token: X64V4xToken, entry| {
                            let mut got = vec![0u8; LEN];
                            let mut want = vec![0u8; LEN];
                            entry(token.v4(), &mut got, raw, &y);
                            prime::mul_add::<Mersenne31>(&mut want, rc, &y);
                            run_coeff("m31 mul_into", &got, &want);
                        },
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn prime_avx2_gather_and_matrix_entries_match_scalar() {
    let nsrcs = 4usize;
    let nrows = 3usize;

    // Mersenne31 (4 bytes/lane; 76 bytes = 19 lanes = 2 AVX2 vectors + 3 scalar tail)
    let m31_row = 76usize;
    let m31_srcs: Vec<Vec<u8>> = (0..nsrcs)
        .map(|s| {
            (0..m31_row / 4)
                .flat_map(|i| {
                    (((i * 1_234_567 + s * 99991 + 17) as u32) % 0x7fff_ffff).to_le_bytes()
                })
                .collect()
        })
        .collect();
    let m31_src_refs: Vec<&[u8]> = m31_srcs.iter().map(Vec::as_slice).collect();
    let m31_gather_coeffs: Vec<Elem<Mersenne31>> = (0..nsrcs)
        .map(|s| Elem::<Mersenne31>::from_raw(((s * 77773 + 5) as u32) % 0x7fff_ffff))
        .collect();
    let m31_mat_coeffs: Vec<Elem<Mersenne31>> = (0..nsrcs * nrows)
        .map(|i| Elem::<Mersenne31>::from_raw(((i * 55553 + 13) as u32) % 0x7fff_ffff))
        .collect();
    let m31_init: Vec<Vec<u8>> = (0..nrows)
        .map(|r| {
            (0..m31_row / 4)
                .flat_map(|i| (((i * 314_159 + r * 27182 + 3) as u32) % 0x7fff_ffff).to_le_bytes())
                .collect()
        })
        .collect();

    let mut m31_want_gather_add = m31_init[0].clone();
    let mut m31_want_gather_into = vec![0u8; m31_row];
    for (c, src) in m31_gather_coeffs.iter().zip(&m31_srcs) {
        prime::mul_add::<Mersenne31>(&mut m31_want_gather_add, *c, src);
        prime::mul_add::<Mersenne31>(&mut m31_want_gather_into, *c, src);
    }
    let mut m31_want_mat_add = m31_init.clone();
    let mut m31_want_mat_into = vec![vec![0u8; m31_row]; nrows];
    for (t, src) in m31_srcs.iter().enumerate() {
        for r in 0..nrows {
            let c = m31_mat_coeffs[t * nrows + r];
            prime::mul_add::<Mersenne31>(&mut m31_want_mat_add[r], c, src);
            prime::mul_add::<Mersenne31>(&mut m31_want_mat_into[r], c, src);
        }
    }
    let m31_want_mat_add_flat: Vec<u8> = m31_want_mat_add.iter().flatten().copied().collect();
    let m31_want_mat_into_flat: Vec<u8> = m31_want_mat_into.iter().flatten().copied().collect();

    tier_gate::run_entry(x86::mersenne31::mul_add_gather_avx2, |token, entry| {
        let mut got = m31_init[0].clone();
        entry(token, &mut got, &m31_gather_coeffs, &m31_src_refs);
        assert_eq!(got, m31_want_gather_add);
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_gather_avx2, |token, entry| {
        let mut got = m31_init[0].clone();
        entry(token, &mut got, &m31_gather_coeffs, &m31_src_refs);
        assert_eq!(got, m31_want_gather_into);
    });
    tier_gate::run_entry(x86::mersenne31::mul_add_matrix_avx2, |token, entry| {
        let mut got: Vec<u8> = m31_init.iter().flatten().copied().collect();
        entry(
            token,
            &mut got,
            m31_row,
            nrows,
            &m31_mat_coeffs,
            &m31_src_refs,
        );
        assert_eq!(got, m31_want_mat_add_flat);
    });
    tier_gate::run_entry(x86::mersenne31::mul_into_matrix_avx2, |token, entry| {
        let mut got: Vec<u8> = m31_init.iter().flatten().copied().collect();
        entry(
            token,
            &mut got,
            m31_row,
            nrows,
            &m31_mat_coeffs,
            &m31_src_refs,
        );
        assert_eq!(got, m31_want_mat_into_flat);
    });
    tier_gate::run_entry(x86::mersenne31::mul_add_matrix_rows_avx2, |token, entry| {
        let mut got = m31_init.clone();
        let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
        entry(token, &mut refs, &m31_mat_coeffs, &m31_src_refs);
        assert_eq!(got, m31_want_mat_add);
    });
    tier_gate::run_entry(
        x86::mersenne31::mul_into_matrix_rows_avx2,
        |token, entry| {
            let mut got = m31_init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &m31_mat_coeffs, &m31_src_refs);
            assert_eq!(got, m31_want_mat_into);
        },
    );

    // Goldilocks (8 bytes/lane; 88 bytes = 11 lanes = 2 AVX2 vectors + 3 scalar tail)
    let gld_row = 88usize;
    let gld_p = crate::field::goldilocks::MODULUS;
    let gld_srcs: Vec<Vec<u8>> = (0..nsrcs)
        .map(|s| {
            (0..gld_row / 8)
                .flat_map(|i| {
                    (((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ ((s as u64 + 1) * 0x1000_0000_0001))
                        % gld_p)
                        .to_le_bytes()
                })
                .collect()
        })
        .collect();
    let gld_src_refs: Vec<&[u8]> = gld_srcs.iter().map(Vec::as_slice).collect();
    let gld_gather_coeffs: Vec<Elem<Goldilocks>> = (0..nsrcs)
        .map(|s| Elem::<Goldilocks>::from_raw(((s as u64 + 1) * 0x1234_5678_9abc) % gld_p))
        .collect();
    let gld_mat_coeffs: Vec<Elem<Goldilocks>> = (0..nsrcs * nrows)
        .map(|i| Elem::<Goldilocks>::from_raw(((i as u64 + 1) * 0xfedc_ba98_7654) % gld_p))
        .collect();
    let gld_init: Vec<Vec<u8>> = (0..nrows)
        .map(|r| {
            (0..gld_row / 8)
                .flat_map(|i| {
                    (((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95) + (r as u64 + 3) * 19) % gld_p)
                        .to_le_bytes()
                })
                .collect()
        })
        .collect();

    let mut gld_want_gather_add = gld_init[0].clone();
    let mut gld_want_gather_into = vec![0u8; gld_row];
    for (c, src) in gld_gather_coeffs.iter().zip(&gld_srcs) {
        prime::mul_add::<Goldilocks>(&mut gld_want_gather_add, *c, src);
        prime::mul_add::<Goldilocks>(&mut gld_want_gather_into, *c, src);
    }
    let mut gld_want_mat_add = gld_init.clone();
    let mut gld_want_mat_into = vec![vec![0u8; gld_row]; nrows];
    for (t, src) in gld_srcs.iter().enumerate() {
        for r in 0..nrows {
            let c = gld_mat_coeffs[t * nrows + r];
            prime::mul_add::<Goldilocks>(&mut gld_want_mat_add[r], c, src);
            prime::mul_add::<Goldilocks>(&mut gld_want_mat_into[r], c, src);
        }
    }
    let gld_want_mat_add_flat: Vec<u8> = gld_want_mat_add.iter().flatten().copied().collect();
    let gld_want_mat_into_flat: Vec<u8> = gld_want_mat_into.iter().flatten().copied().collect();

    tier_gate::run_entry(x86::goldilocks::mul_add_gather_avx2, |token, entry| {
        let mut got = gld_init[0].clone();
        entry(token, &mut got, &gld_gather_coeffs, &gld_src_refs);
        assert_eq!(got, gld_want_gather_add);
    });
    tier_gate::run_entry(x86::goldilocks::mul_into_gather_avx2, |token, entry| {
        let mut got = gld_init[0].clone();
        entry(token, &mut got, &gld_gather_coeffs, &gld_src_refs);
        assert_eq!(got, gld_want_gather_into);
    });
    tier_gate::run_entry(x86::goldilocks::mul_add_matrix_avx2, |token, entry| {
        let mut got: Vec<u8> = gld_init.iter().flatten().copied().collect();
        entry(
            token,
            &mut got,
            gld_row,
            nrows,
            &gld_mat_coeffs,
            &gld_src_refs,
        );
        assert_eq!(got, gld_want_mat_add_flat);
    });
    tier_gate::run_entry(x86::goldilocks::mul_into_matrix_avx2, |token, entry| {
        let mut got: Vec<u8> = gld_init.iter().flatten().copied().collect();
        entry(
            token,
            &mut got,
            gld_row,
            nrows,
            &gld_mat_coeffs,
            &gld_src_refs,
        );
        assert_eq!(got, gld_want_mat_into_flat);
    });
    tier_gate::run_entry(x86::goldilocks::mul_add_matrix_rows_avx2, |token, entry| {
        let mut got = gld_init.clone();
        let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
        entry(token, &mut refs, &gld_mat_coeffs, &gld_src_refs);
        assert_eq!(got, gld_want_mat_add);
    });
    tier_gate::run_entry(
        x86::goldilocks::mul_into_matrix_rows_avx2,
        |token, entry| {
            let mut got = gld_init.clone();
            let mut refs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            entry(token, &mut refs, &gld_mat_coeffs, &gld_src_refs);
            assert_eq!(got, gld_want_mat_into);
        },
    );
}

#[cfg(feature = "simd512")]
#[test]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn prime_gather_and_matrix_avx512_match_scalar() {
    use crate::field::goldilocks::Goldilocks;
    use crate::field::mersenne31::Mersenne31;

    let m31_p = crate::field::mersenne31::MODULUS;
    let m31_lens = [0usize, 4, 32, 60, 64, 68, 128, 132, 256, 260, 512, 516];
    let m31_nrows_list = [0usize, 1, 2, 3, 4, 5, 7, 8, 9];
    let m31_nterms_list = [0usize, 1, 2, 16, 17, 33];

    let make_m31_src = |len: usize, seed: u32| -> Vec<u8> {
        (0..len / 4)
            .flat_map(|i| {
                let v = match i % 11 {
                    0 => 0,
                    1 => 1,
                    2 => m31_p - 1,
                    3 => m31_p,
                    4 => m31_p + 1,
                    5 => u32::MAX,
                    _ => (i as u32)
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(seed.wrapping_mul(97)),
                };
                v.to_le_bytes()
            })
            .collect()
    };
    let m31_coeff = |idx: usize, mode: usize| -> Elem<Mersenne31> {
        let raw = match mode {
            0 => 0,
            1 if idx < 16 => 0,
            _ => match idx % 7 {
                0 => 0,
                1 => 1,
                2 => m31_p - 1,
                _ => ((idx as u32).wrapping_mul(1_103_515_245).wrapping_add(12345)) % m31_p,
            },
        };
        Elem::<Mersenne31>::from_raw(raw)
    };

    // Gather (all lengths, term counts including block boundaries & all-zero block 0)
    tier_gate::run_entry(
        x86::mersenne31::mul_add_gather_avx512,
        |token: X64V4xToken, entry| {
            for &len in &m31_lens {
                for &nterms in &m31_nterms_list {
                    for mode in [0usize, 1, 2] {
                        let srcs: Vec<Vec<u8>> = (0..nterms)
                            .map(|t| make_m31_src(len, t as u32 + 1))
                            .collect();
                        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                        let coeffs: Vec<Elem<Mersenne31>> =
                            (0..nterms).map(|t| m31_coeff(t, mode)).collect();
                        let mut got = make_m31_src(len, 99);
                        let mut want = got.clone();
                        for (&c, src) in coeffs.iter().zip(&srcs) {
                            prime::mul_add::<Mersenne31>(&mut want, c, src);
                        }
                        entry(token.v4(), &mut got, &coeffs, &src_refs);
                        assert_eq!(got, want, "m31 add_gather len {len} t {nterms} mode {mode}");
                    }
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_into_gather_avx512,
        |token: X64V4xToken, entry| {
            for &len in &m31_lens {
                for &nterms in &m31_nterms_list {
                    for mode in [0usize, 1, 2] {
                        let srcs: Vec<Vec<u8>> = (0..nterms)
                            .map(|t| make_m31_src(len, t as u32 + 3))
                            .collect();
                        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                        let coeffs: Vec<Elem<Mersenne31>> =
                            (0..nterms).map(|t| m31_coeff(t, mode)).collect();
                        let mut got = make_m31_src(len, 77);
                        let mut want = vec![0u8; len];
                        for (&c, src) in coeffs.iter().zip(&srcs) {
                            prime::mul_add::<Mersenne31>(&mut want, c, src);
                        }
                        entry(token.v4(), &mut got, &coeffs, &src_refs);
                        assert_eq!(
                            got, want,
                            "m31 into_gather len {len} t {nterms} mode {mode}"
                        );
                    }
                }
            }
        },
    );

    let m31_mat_lens = [0usize, 4, 60, 64, 68, 128, 260, 516];
    let check_m31_matrix = |overwrite: bool, contiguous: bool, token: X64V4xToken| {
        for &len in &m31_mat_lens {
            for &nrows in &m31_nrows_list {
                for &nterms in &[0usize, 1, 2, 16, 17] {
                    for mode in [0usize, 1, 2] {
                        let srcs: Vec<Vec<u8>> = (0..nterms)
                            .map(|t| make_m31_src(len, t as u32 + 5))
                            .collect();
                        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                        let coeffs: Vec<Elem<Mersenne31>> =
                            (0..nterms * nrows).map(|i| m31_coeff(i, mode)).collect();
                        let init: Vec<Vec<u8>> = (0..nrows)
                            .map(|r| make_m31_src(len, r as u32 + 50))
                            .collect();
                        let mut want = if overwrite {
                            vec![vec![0u8; len]; nrows]
                        } else {
                            init.clone()
                        };
                        for (t, src) in srcs.iter().enumerate() {
                            for (r, row) in want.iter_mut().enumerate() {
                                prime::mul_add::<Mersenne31>(row, coeffs[t * nrows + r], src);
                            }
                        }
                        if contiguous {
                            let mut got: Vec<u8> = init.iter().flatten().copied().collect();
                            if overwrite {
                                x86::mersenne31::mul_into_matrix_avx512(
                                    token.v4(),
                                    &mut got,
                                    len,
                                    nrows,
                                    &coeffs,
                                    &src_refs,
                                );
                            } else {
                                x86::mersenne31::mul_add_matrix_avx512(
                                    token.v4(),
                                    &mut got,
                                    len,
                                    nrows,
                                    &coeffs,
                                    &src_refs,
                                );
                            }
                            let want_flat: Vec<u8> = want.iter().flatten().copied().collect();
                            assert_eq!(got, want_flat);
                        } else {
                            let mut got = init;
                            let mut refs: Vec<&mut [u8]> =
                                got.iter_mut().map(Vec::as_mut_slice).collect();
                            if overwrite {
                                x86::mersenne31::mul_into_matrix_rows_avx512(
                                    token.v4(),
                                    &mut refs,
                                    &coeffs,
                                    &src_refs,
                                );
                            } else {
                                x86::mersenne31::mul_add_matrix_rows_avx512(
                                    token.v4(),
                                    &mut refs,
                                    &coeffs,
                                    &src_refs,
                                );
                            }
                            assert_eq!(got, want);
                        }
                    }
                }
            }
        }
    };
    tier_gate::run_entry(
        x86::mersenne31::mul_add_matrix_avx512,
        |token: X64V4xToken, _| check_m31_matrix(false, true, token),
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_into_matrix_avx512,
        |token: X64V4xToken, _| check_m31_matrix(true, true, token),
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_add_matrix_rows_avx512,
        |token: X64V4xToken, _| check_m31_matrix(false, false, token),
    );
    tier_gate::run_entry(
        x86::mersenne31::mul_into_matrix_rows_avx512,
        |token: X64V4xToken, _| check_m31_matrix(true, false, token),
    );

    // Goldilocks
    let gld_p = crate::field::goldilocks::MODULUS;
    let gld_lens = [0usize, 8, 32, 56, 64, 72, 128, 136, 256, 264, 512, 520];
    let make_gld_src = |len: usize, seed: u64| -> Vec<u8> {
        (0..len / 8)
            .flat_map(|i| {
                let v = match i % 11 {
                    0 => 0,
                    1 => 1,
                    2 => gld_p - 1,
                    3 => gld_p,
                    4 => gld_p + 1,
                    5 => u64::MAX,
                    _ => (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(seed.wrapping_mul(0x1_0000_0001)),
                };
                v.to_le_bytes()
            })
            .collect()
    };
    let gld_coeff = |idx: usize, mode: usize| -> Elem<Goldilocks> {
        let raw = match mode {
            0 => 0,
            1 if idx < 16 => 0,
            _ => match idx % 7 {
                0 => 0,
                1 => 1,
                2 => gld_p - 1,
                _ => {
                    ((idx as u64)
                        .wrapping_mul(0xfeed_face_cafe_babe)
                        .wrapping_add(17))
                        % gld_p
                }
            },
        };
        Elem::<Goldilocks>::from_raw(raw)
    };
    tier_gate::run_entry(
        x86::goldilocks::mul_add_gather_avx512,
        |token: X64V4xToken, entry| {
            for &len in &gld_lens {
                for &nterms in &m31_nterms_list {
                    for mode in [0usize, 1, 2] {
                        let srcs: Vec<Vec<u8>> = (0..nterms)
                            .map(|t| make_gld_src(len, t as u64 + 1))
                            .collect();
                        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                        let coeffs: Vec<Elem<Goldilocks>> =
                            (0..nterms).map(|t| gld_coeff(t, mode)).collect();
                        let mut got = make_gld_src(len, 99);
                        let mut want = got.clone();
                        for (&c, src) in coeffs.iter().zip(&srcs) {
                            prime::mul_add::<Goldilocks>(&mut want, c, src);
                        }
                        entry(token.v4(), &mut got, &coeffs, &src_refs);
                        assert_eq!(got, want, "gld add_gather len {len} t {nterms} mode {mode}");
                    }
                }
            }
        },
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_into_gather_avx512,
        |token: X64V4xToken, entry| {
            for &len in &gld_lens {
                for &nterms in &m31_nterms_list {
                    for mode in [0usize, 1, 2] {
                        let srcs: Vec<Vec<u8>> = (0..nterms)
                            .map(|t| make_gld_src(len, t as u64 + 3))
                            .collect();
                        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                        let coeffs: Vec<Elem<Goldilocks>> =
                            (0..nterms).map(|t| gld_coeff(t, mode)).collect();
                        let mut got = make_gld_src(len, 77);
                        let mut want = vec![0u8; len];
                        for (&c, src) in coeffs.iter().zip(&srcs) {
                            prime::mul_add::<Goldilocks>(&mut want, c, src);
                        }
                        entry(token.v4(), &mut got, &coeffs, &src_refs);
                        assert_eq!(
                            got, want,
                            "gld into_gather len {len} t {nterms} mode {mode}"
                        );
                    }
                }
            }
        },
    );
    let gld_mat_lens = [0usize, 8, 56, 64, 72, 128, 264, 520];
    let check_gld_matrix = |overwrite: bool, contiguous: bool, token: X64V4xToken| {
        for &len in &gld_mat_lens {
            for &nrows in &m31_nrows_list {
                for &nterms in &[0usize, 1, 2, 16, 17] {
                    for mode in [0usize, 1, 2] {
                        let srcs: Vec<Vec<u8>> = (0..nterms)
                            .map(|t| make_gld_src(len, t as u64 + 5))
                            .collect();
                        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
                        let coeffs: Vec<Elem<Goldilocks>> =
                            (0..nterms * nrows).map(|i| gld_coeff(i, mode)).collect();
                        let init: Vec<Vec<u8>> = (0..nrows)
                            .map(|r| make_gld_src(len, r as u64 + 50))
                            .collect();
                        let mut want = if overwrite {
                            vec![vec![0u8; len]; nrows]
                        } else {
                            init.clone()
                        };
                        for (t, src) in srcs.iter().enumerate() {
                            for (r, row) in want.iter_mut().enumerate() {
                                prime::mul_add::<Goldilocks>(row, coeffs[t * nrows + r], src);
                            }
                        }
                        if contiguous {
                            let mut got: Vec<u8> = init.iter().flatten().copied().collect();
                            if overwrite {
                                x86::goldilocks::mul_into_matrix_avx512(
                                    token.v4(),
                                    &mut got,
                                    len,
                                    nrows,
                                    &coeffs,
                                    &src_refs,
                                );
                            } else {
                                x86::goldilocks::mul_add_matrix_avx512(
                                    token.v4(),
                                    &mut got,
                                    len,
                                    nrows,
                                    &coeffs,
                                    &src_refs,
                                );
                            }
                            let want_flat: Vec<u8> = want.iter().flatten().copied().collect();
                            assert_eq!(got, want_flat);
                        } else {
                            let mut got = init;
                            let mut refs: Vec<&mut [u8]> =
                                got.iter_mut().map(Vec::as_mut_slice).collect();
                            if overwrite {
                                x86::goldilocks::mul_into_matrix_rows_avx512(
                                    token.v4(),
                                    &mut refs,
                                    &coeffs,
                                    &src_refs,
                                );
                            } else {
                                x86::goldilocks::mul_add_matrix_rows_avx512(
                                    token.v4(),
                                    &mut refs,
                                    &coeffs,
                                    &src_refs,
                                );
                            }
                            assert_eq!(got, want);
                        }
                    }
                }
            }
        }
    };
    tier_gate::run_entry(
        x86::goldilocks::mul_add_matrix_avx512,
        |token: X64V4xToken, _| check_gld_matrix(false, true, token),
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_into_matrix_avx512,
        |token: X64V4xToken, _| check_gld_matrix(true, true, token),
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_add_matrix_rows_avx512,
        |token: X64V4xToken, _| check_gld_matrix(false, false, token),
    );
    tier_gate::run_entry(
        x86::goldilocks::mul_into_matrix_rows_avx512,
        |token: X64V4xToken, _| check_gld_matrix(true, false, token),
    );

    // Unprepared prime ops dispatch through SIMD and match scalar reference.
    let m31_len = 264usize;
    let m31_srcs: Vec<Vec<u8>> = (0..5).map(|t| make_m31_src(m31_len, t + 10)).collect();
    let m31_refs: Vec<&[u8]> = m31_srcs.iter().map(Vec::as_slice).collect();
    let m31_coeffs: Vec<Elem<Mersenne31>> = (0..5).map(|t| m31_coeff(t, 2)).collect();
    let m31_mat_coeffs: Vec<Vec<Elem<Mersenne31>>> = (0..5)
        .map(|t| (0..6).map(|r| m31_coeff(t * 6 + r, 2)).collect())
        .collect();
    let m31_terms: Vec<(&[Elem<Mersenne31>], &[u8])> = m31_mat_coeffs
        .iter()
        .zip(&m31_srcs)
        .map(|(c, s)| (c.as_slice(), s.as_slice()))
        .collect();
    let mut got_g = make_m31_src(m31_len, 1);
    let mut want_g = got_g.clone();
    crate::ops::mul_add_gather::<Mersenne31>(&mut got_g, &m31_coeffs, &m31_refs);
    prime::mul_add_gather::<Mersenne31>(&mut want_g, &m31_coeffs, &m31_refs);
    assert_eq!(got_g, want_g);
    let mut got_gi = make_m31_src(m31_len, 2);
    let mut want_gi = vec![0u8; m31_len];
    crate::ops::mul_into_gather::<Mersenne31>(&mut got_gi, &m31_coeffs, &m31_refs);
    prime::mul_add_gather::<Mersenne31>(&mut want_gi, &m31_coeffs, &m31_refs);
    assert_eq!(got_gi, want_gi);
    let mut got_s = vec![0u8; 6 * m31_len];
    let mut want_s = vec![0u8; 6 * m31_len];
    crate::ops::mul_add_scatter::<Mersenne31>(
        &mut got_s,
        m31_len,
        &m31_mat_coeffs[0],
        &m31_srcs[0],
    );
    prime::mul_add_scatter::<Mersenne31>(&mut want_s, m31_len, &m31_mat_coeffs[0], &m31_srcs[0]);
    assert_eq!(got_s, want_s);
    let mut got_m = vec![0u8; 6 * m31_len];
    let mut want_m = vec![0u8; 6 * m31_len];
    crate::ops::mul_add_matrix::<Mersenne31>(&mut got_m, m31_len, 6, &m31_terms);
    prime::mul_add_matrix::<Mersenne31>(&mut want_m, m31_len, 6, &m31_terms);
    assert_eq!(got_m, want_m);
    let mut got_mat_into = vec![0x55u8; 6 * m31_len];
    crate::ops::mul_into_matrix::<Mersenne31>(&mut got_mat_into, m31_len, 6, &m31_terms);
    assert_eq!(got_mat_into, want_m);
}

/// Exhaustive tile-screen differentials for the AVX2 `add_assign` and
/// `sub_assign` 128-byte tile fast/fallback paths on both `Mersenne31` and
/// `Goldilocks`: verifies purely canonical tiles, single-lane poison at
/// every position in a 128-byte tile (both `dst` and `src`), `0x7FFF_FFFF`
/// redundant-zero edge cases, `0xFFFF_FFFE_FFFF_FFFF` / `p - 1` / `p` /
/// `p + 1` / `u64::MAX` boundaries, and every tail length in `0..=260`.
#[test]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn prime_avx2_tile_screen_fast_and_fallback_match_model() {
    const P31: u32 = crate::field::mersenne31::MODULUS;
    const P64: u64 = crate::field::goldilocks::MODULUS;
    const GLD_FAST_MAX: u64 = 0xFFFF_FFFE_FFFF_FFFF;

    let m31_model_add = |a: u32, b: u32| -> u32 {
        let p = u128::from(P31);
        ((u128::from(a) % p + u128::from(b) % p) % p) as u32
    };
    let m31_model_sub = |a: u32, b: u32| -> u32 {
        let p = u128::from(P31);
        ((u128::from(a) % p + p - u128::from(b) % p) % p) as u32
    };
    let gld_model_add = |a: u64, b: u64| -> u64 {
        let p = u128::from(P64);
        ((u128::from(a) % p + u128::from(b) % p) % p) as u64
    };
    let gld_model_sub = |a: u64, b: u64| -> u64 {
        let p = u128::from(P64);
        ((u128::from(a) % p + p - u128::from(b) % p) % p) as u64
    };
    let pack_u32 =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let pack_u64 =
        |words: &[u64]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let assert_m31 = |label: &str, got: &[u8], want: &[u32]| {
        let want_bytes = pack_u32(want);
        assert_eq!(got, want_bytes.as_slice(), "{label}");
        for (i, chunk) in got.chunks_exact(4).enumerate() {
            let v = u32::from_le_bytes(chunk.try_into().unwrap());
            assert!(v < P31, "{label}: lane {i} = {v:#x} >= p");
        }
    };
    let assert_gld = |label: &str, got: &[u8], want: &[u64]| {
        let want_bytes = pack_u64(want);
        assert_eq!(got, want_bytes.as_slice(), "{label}");
        for (i, chunk) in got.chunks_exact(8).enumerate() {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            assert!(v < P64, "{label}: lane {i} = {v:#x} >= p");
        }
    };

    tier_gate::run_entry(x86::mersenne31::add_assign_avx2, |token, add_entry| {
        let sub_entry = x86::mersenne31::sub_assign_avx2;

        // 1. Canonical fast-path + tail sweep across 0..=260 bytes.
        for len in (0..=260usize).step_by(4) {
            let elems = len / 4;
            let dst_words: Vec<u32> = (0..elems)
                .map(|i| ((i as u32).wrapping_mul(265_443_576).wrapping_add(13)) % P31)
                .collect();
            let src_words: Vec<u32> = (0..elems)
                .map(|i| (P31 - 1).wrapping_sub(((i as u32).wrapping_mul(40_503)) % P31))
                .collect();
            let src_bytes = pack_u32(&src_words);
            let want_add: Vec<u32> = dst_words
                .iter()
                .zip(&src_words)
                .map(|(&a, &b)| m31_model_add(a, b))
                .collect();
            let want_sub: Vec<u32> = dst_words
                .iter()
                .zip(&src_words)
                .map(|(&a, &b)| m31_model_sub(a, b))
                .collect();

            let mut got = pack_u32(&dst_words);
            add_entry(token, &mut got, &src_bytes);
            assert_m31(&format!("m31 canon add len {len}"), &got, &want_add);

            let mut got = pack_u32(&dst_words);
            sub_entry(token, &mut got, &src_bytes);
            assert_m31(&format!("m31 canon sub len {len}"), &got, &want_sub);
        }

        // 2. Explicit edge pairs including redundant zero 0x7FFF_FFFF.
        let m31_edges: [(u32, u32); 11] = [
            (P31, 0),
            (0, P31),
            (P31, P31),
            (P31 - 1, 1),
            (0, 1),
            (0, P31 - 1),
            (P31 - 1, P31 - 1),
            (u32::MAX, 0),
            (0, u32::MAX),
            (P31 + 1, P31),
            (0x8000_0000, 0x8000_0000),
        ];
        for (a, b) in m31_edges {
            let dst_words = vec![a; 32];
            let src_words = vec![b; 32];
            let src_bytes = pack_u32(&src_words);
            let mut got = pack_u32(&dst_words);
            add_entry(token, &mut got, &src_bytes);
            assert_m31(
                &format!("m31 edge add {a:#x} {b:#x}"),
                &got,
                &[m31_model_add(a, b); 32],
            );
            let mut got = pack_u32(&dst_words);
            sub_entry(token, &mut got, &src_bytes);
            assert_m31(
                &format!("m31 edge sub {a:#x} {b:#x}"),
                &got,
                &[m31_model_sub(a, b); 32],
            );
        }

        // 3. Single uncanonical lane at every position 0..32 of a 128B tile.
        let base_d: Vec<u32> = (0..32u32).map(|i| (i * 17 + 5) % P31).collect();
        let base_s: Vec<u32> = (0..32u32).map(|i| (P31 - 1) - (i * 13)).collect();
        for pos in 0..32usize {
            for poison in [P31, P31 + 1, 0x8000_0000, u32::MAX] {
                for in_dst in [true, false] {
                    let mut d = base_d.clone();
                    let mut s = base_s.clone();
                    if in_dst {
                        d[pos] = poison;
                    } else {
                        s[pos] = poison;
                    }
                    let want_add: Vec<u32> = d
                        .iter()
                        .zip(&s)
                        .map(|(&a, &b)| m31_model_add(a, b))
                        .collect();
                    let want_sub: Vec<u32> = d
                        .iter()
                        .zip(&s)
                        .map(|(&a, &b)| m31_model_sub(a, b))
                        .collect();
                    let sb = pack_u32(&s);
                    let mut got = pack_u32(&d);
                    add_entry(token, &mut got, &sb);
                    assert_m31(
                        &format!("m31 poison add pos {pos} {poison:#x} dst={in_dst}"),
                        &got,
                        &want_add,
                    );
                    let mut got = pack_u32(&d);
                    sub_entry(token, &mut got, &sb);
                    assert_m31(
                        &format!("m31 poison sub pos {pos} {poison:#x} dst={in_dst}"),
                        &got,
                        &want_sub,
                    );
                }
            }
        }
    });

    tier_gate::run_entry(x86::goldilocks::add_assign_avx2, |token, add_entry| {
        let sub_entry = x86::goldilocks::sub_assign_avx2;

        // 1. Canonical fast-path + tail sweep across 0..=264 bytes.
        for len in (0..=264usize).step_by(8) {
            let elems = len / 8;
            let dst_words: Vec<u64> = (0..elems)
                .map(|i| {
                    ((i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(19))
                        % 0xFFFF_FFFE_FFFF_FFFF
                })
                .collect();
            let src_words: Vec<u64> = (0..elems)
                .map(|i| {
                    0xFFFF_FFFE_FFFF_FFFE_u64.wrapping_sub(
                        ((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95)) % 0x1_0000_0001,
                    )
                })
                .collect();
            let src_bytes = pack_u64(&src_words);
            let want_add: Vec<u64> = dst_words
                .iter()
                .zip(&src_words)
                .map(|(&a, &b)| gld_model_add(a, b))
                .collect();
            let want_sub: Vec<u64> = dst_words
                .iter()
                .zip(&src_words)
                .map(|(&a, &b)| gld_model_sub(a, b))
                .collect();

            let mut got = pack_u64(&dst_words);
            add_entry(token, &mut got, &src_bytes);
            assert_gld(&format!("gld canon add len {len}"), &got, &want_add);

            let mut got = pack_u64(&dst_words);
            sub_entry(token, &mut got, &src_bytes);
            assert_gld(&format!("gld canon sub len {len}"), &got, &want_sub);
        }

        // 2. Explicit edge pairs across both fast-path ceiling and fallback.
        let gld_edges: [(u64, u64); 13] = [
            (GLD_FAST_MAX, 0),
            (GLD_FAST_MAX, 1),
            (GLD_FAST_MAX, 2),
            (GLD_FAST_MAX, GLD_FAST_MAX),
            (0, GLD_FAST_MAX),
            (P64 - 1, 1),
            (P64 - 1, P64 - 1),
            (P64, 0),
            (0, P64),
            (P64 + 1, P64),
            (u64::MAX, 0),
            (0, u64::MAX),
            (u64::MAX, u64::MAX),
        ];
        for (a, b) in gld_edges {
            let dst_words = vec![a; 16];
            let src_words = vec![b; 16];
            let src_bytes = pack_u64(&src_words);
            let mut got = pack_u64(&dst_words);
            add_entry(token, &mut got, &src_bytes);
            assert_gld(
                &format!("gld edge add {a:#x} {b:#x}"),
                &got,
                &[gld_model_add(a, b); 16],
            );
            let mut got = pack_u64(&dst_words);
            sub_entry(token, &mut got, &src_bytes);
            assert_gld(
                &format!("gld edge sub {a:#x} {b:#x}"),
                &got,
                &[gld_model_sub(a, b); 16],
            );
        }

        // 3. Single fallback-triggering lane at every position 0..16 of a 128B tile.
        let base_d: Vec<u64> = (0..16u64)
            .map(|i| (i.wrapping_mul(0x1234_5678_9abc) + 7) % 0xFFFF_FFFE_FFFF_FFFF)
            .collect();
        let base_s: Vec<u64> = (0..16u64)
            .map(|i| 0xFFFF_FFFE_FFFF_FFFF - i.wrapping_mul(0x1_0000_0003))
            .collect();
        for pos in 0..16usize {
            for poison in [P64 - 1, P64, P64 + 1, u64::MAX] {
                for in_dst in [true, false] {
                    let mut d = base_d.clone();
                    let mut s = base_s.clone();
                    if in_dst {
                        d[pos] = poison;
                    } else {
                        s[pos] = poison;
                    }
                    let want_add: Vec<u64> = d
                        .iter()
                        .zip(&s)
                        .map(|(&a, &b)| gld_model_add(a, b))
                        .collect();
                    let want_sub: Vec<u64> = d
                        .iter()
                        .zip(&s)
                        .map(|(&a, &b)| gld_model_sub(a, b))
                        .collect();
                    let sb = pack_u64(&s);
                    let mut got = pack_u64(&d);
                    add_entry(token, &mut got, &sb);
                    assert_gld(
                        &format!("gld poison add pos {pos} {poison:#x} dst={in_dst}"),
                        &got,
                        &want_add,
                    );
                    let mut got = pack_u64(&d);
                    sub_entry(token, &mut got, &sb);
                    assert_gld(
                        &format!("gld poison sub pos {pos} {poison:#x} dst={in_dst}"),
                        &got,
                        &want_sub,
                    );
                }
            }
        }
    });
}
