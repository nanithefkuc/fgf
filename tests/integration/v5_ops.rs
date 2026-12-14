//! Comprehensive verification suite for UOW-08:
//! - Uncapped batch inversion & elementwise division (`inv_into`, `inv_assign`,
//!   `div_elementwise_into`, `div_elementwise_assign`, `inv_assign_scratch`)
//!   across narrow, wide (`F::BYTES > 512`), masked binary, and `Gf1` fields
//! - `CoeffVecRef::slice` across all `RangeBounds`, lifetime preservation,
//!   edge cases, zero-alloc, and `*_with` integration
//! - `ops::bits` (`dot_product -> Elem<Gf1>`, dirty padding, E3 panics)
//! - Requirement 38 canonicalization, value comparisons, and zero allocations

use core::mem::size_of;
#[cfg(feature = "alloc")]
use core::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::binary::{Aes8, FanPaar8, FanPaar64, Gf1, Rijndael16, Rijndael32, Rijndael64};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat, ops};

// ---------------------------------------------------------------------------
// Custom fields covering every size tier, masked layout, and `F::BYTES > 512`
// ---------------------------------------------------------------------------

fgf::field! {
    /// Small prime (`u8` lane).
    pub P251 = prime(251);
    /// 127-bit Mersenne prime (`Uint<2>`, `BYTES = 16`).
    pub Fq127 = prime(0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF, probable_prime = true);
    /// 512-bit prime (`Uint<8>`, `BYTES = 64`).
    pub P512 = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    /// Medium `Components` tower over 512-bit prime (`BYTES = 128`).
    pub P512_2 = extension(P512, [1, 0]);
    /// Wide `Components` tower over 512-bit prime (`BYTES = 512`).
    pub P512_4 = extension(P512_2, [[-1, -2], 0]);
    pub P512_8 = extension(P512_4, [[0, [-1, 0]], 0]);

    /// 65-bit prime (`2^64 + 51`, `p ≡ 1 (mod 3)`, `p ≡ 3 (mod 4)`, `Uint<2>`, `BYTES = 16`).
    pub P65 = prime(0x1_0000_0000_0000_0033, probable_prime = true);
    /// Degree-3 over `P65` (`t^3 - 3 = 0`, `BYTES = 48`).
    pub P65_3 = extension(P65, [-3, 0, 0]);
    /// Degree-9 over `P65` (`t^3 - u = 0`, `BYTES = 144`, medium chunk tier).
    pub P65_9 = extension(P65_3, [[0, -1, 0], 0, 0]);
    /// Degree-27 over `P65` (`t^3 - v = 0`, `BYTES = 432`).
    pub P65_27 = extension(P65_9, [[0, [0, -1, 0], 0], 0, 0]);
    /// Degree-54 over `P65` (`t^2 + 1 = 0`, `BYTES = 864 > 512`, wide chunk tier!).
    pub P65_54 = extension(P65_27, [[[[1, 0, 0], 0, 0], 0, 0], 0]);

    /// Masked flat binary fields (padding bits in `STORAGE_BITS..BYTES*8`).
    pub Poly5 = binary(0x25);
    pub Poly12 = binary(0x1053);

    /// Packed extension over masked binary base (`STORAGE_BITS = 10`, `BYTES = 2`).
    pub ExtPoly5Pack2 = extension(Poly5, [1, 1], storage = packed);

    /// Bit-packed `Gf1` component extensions (`BYTES = narrowest_word_bytes(D)`, `size_of = D`).
    pub Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0]);
    pub Gf1Comp13 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn sample_elems<F: Field>(count: usize, seed: u64) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed | 1;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let order_bits = (0..F::ORDER.limb_len())
        .rev()
        .find_map(|i| {
            let w = F::ORDER.limb(i);
            (w != 0).then(|| i * 64 + (64 - w.leading_zeros() as usize))
        })
        .unwrap_or(1);
    let cap_bits = order_bits.saturating_sub(1).clamp(1, 63);
    let mask = if cap_bits == 63 {
        u64::MAX >> 1
    } else {
        (1u64 << cap_bits).saturating_sub(1).max(1)
    };
    let mut mix = Elem::<F>::ONE + Elem::<F>::ONE;
    for i in 0..count {
        let raw_idx = next_u64() & mask;
        let base = if Nat::from(raw_idx) < F::ORDER {
            Elem::<F>::from_index(Nat::from(raw_idx)).expect("index below ORDER")
        } else {
            Elem::<F>::ONE
        };
        let elem = match i % 7 {
            0 => Elem::<F>::ZERO,
            1 => Elem::<F>::ONE,
            2 => base,
            3 => Elem::<F>::ZERO,
            _ => {
                mix = (mix * (base + Elem::<F>::ONE)) + Elem::<F>::ONE;
                mix
            }
        };
        out.push(elem);
    }
    out
}

fn check_batch_recip_for<F: FieldBuffer>(lengths: &[usize], seed: u64) {
    for &len in lengths {
        let elems_a = sample_elems::<F>(len, seed ^ (len as u64).wrapping_mul(0x9E37));
        let mut elems_b = sample_elems::<F>(len, seed.wrapping_add(0xD1B5) ^ (len as u64));
        // Ensure a mix of zeros and nonzeros at varying positions.
        if len >= 3 {
            elems_b[0] = Elem::<F>::ZERO;
            elems_b[len / 2] = Elem::<F>::ONE;
            elems_b[len - 1] = Elem::<F>::ZERO;
        }

        let mut a_bytes = vec![0u8; len * F::BYTES];
        let mut b_bytes = vec![0u8; len * F::BYTES];
        ops::pack::<F>(&mut a_bytes, &elems_a);
        ops::pack::<F>(&mut b_bytes, &elems_b);

        let expected_inv: Vec<Elem<F>> = elems_b.iter().map(|&x| x.inv()).collect();
        let expected_div: Vec<Elem<F>> = elems_a
            .iter()
            .zip(&elems_b)
            .map(|(&x, &y)| if y.is_zero() { Elem::<F>::ZERO } else { x / y })
            .collect();
        let mut exp_inv_bytes = vec![0u8; len * F::BYTES];
        let mut exp_div_bytes = vec![0u8; len * F::BYTES];
        ops::pack::<F>(&mut exp_inv_bytes, &expected_inv);
        ops::pack::<F>(&mut exp_div_bytes, &expected_div);

        // inv_into
        let mut got_inv_into = vec![0xA5u8; len * F::BYTES];
        let allocs = crate::counting_alloc::count_allocations(|| {
            ops::inv_into::<F>(&mut got_inv_into, &b_bytes);
        });
        assert_eq!(allocs, 0, "inv_into allocated for {}", F::NAME);
        assert_eq!(
            got_inv_into,
            exp_inv_bytes,
            "inv_into mismatch for {} len={len}",
            F::NAME
        );

        // inv_assign
        let mut got_inv_assign = b_bytes.clone();
        let allocs = crate::counting_alloc::count_allocations(|| {
            ops::inv_assign::<F>(&mut got_inv_assign);
        });
        assert_eq!(allocs, 0, "inv_assign allocated for {}", F::NAME);
        assert_eq!(
            got_inv_assign,
            exp_inv_bytes,
            "inv_assign mismatch for {} len={len}",
            F::NAME
        );

        // div_elementwise_into
        let mut got_div_into = vec![0x5Au8; len * F::BYTES];
        let allocs = crate::counting_alloc::count_allocations(|| {
            ops::div_elementwise_into::<F>(&mut got_div_into, &a_bytes, &b_bytes);
        });
        assert_eq!(allocs, 0, "div_elementwise_into allocated for {}", F::NAME);
        assert_eq!(
            got_div_into,
            exp_div_bytes,
            "div_elementwise_into mismatch for {} len={len}",
            F::NAME
        );

        // div_elementwise_assign
        let mut got_div_assign = a_bytes.clone();
        let allocs = crate::counting_alloc::count_allocations(|| {
            ops::div_elementwise_assign::<F>(&mut got_div_assign, &b_bytes);
        });
        assert_eq!(
            allocs,
            0,
            "div_elementwise_assign allocated for {}",
            F::NAME
        );
        assert_eq!(
            got_div_assign,
            exp_div_bytes,
            "div_elementwise_assign mismatch for {} len={len}",
            F::NAME
        );

        // All-zero and all-one special patterns on non-empty rows.
        if len > 0 {
            let zeros = vec![0u8; len * F::BYTES];
            let mut z_out = vec![0xFFu8; len * F::BYTES];
            ops::inv_into::<F>(&mut z_out, &zeros);
            assert_eq!(z_out, zeros, "all-zero inv_into for {}", F::NAME);
            ops::div_elementwise_into::<F>(&mut z_out, &a_bytes, &zeros);
            assert_eq!(z_out, zeros, "x / 0 div_elementwise_into for {}", F::NAME);

            let ones = vec![Elem::<F>::ONE; len];
            let mut one_bytes = vec![0u8; len * F::BYTES];
            ops::pack::<F>(&mut one_bytes, &ones);
            let mut one_inv = one_bytes.clone();
            ops::inv_assign::<F>(&mut one_inv);
            assert_eq!(one_inv, one_bytes, "all-one inv_assign for {}", F::NAME);
        }
    }
}

fn check_inv_scratch_for<F: Field>(lengths: &[usize], seed: u64) {
    for &len in lengths {
        let src = sample_elems::<F>(len, seed ^ (len as u64));
        let expected: Vec<Elem<F>> = src.iter().map(|&x| x.inv()).collect();

        // Exact scratch
        let mut dst = src.clone();
        let mut scratch = vec![Elem::<F>::ONE; len];
        let allocs = crate::counting_alloc::count_allocations(|| {
            ops::inv_assign_scratch(&mut dst, &mut scratch);
        });
        assert_eq!(allocs, 0, "inv_assign_scratch allocated for {}", F::NAME);
        assert_eq!(
            dst,
            expected,
            "inv_assign_scratch mismatch for {} len={len}",
            F::NAME
        );

        // Excess scratch leaves trailing scratch slots untouched
        let mut dst_excess = src.clone();
        let mut scratch_excess = vec![Elem::<F>::ONE; len + 5];
        ops::inv_assign_scratch(&mut dst_excess, &mut scratch_excess);
        assert_eq!(dst_excess, expected);
        assert!(
            scratch_excess[len..].iter().all(|&e| e == Elem::<F>::ONE),
            "excess scratch tail must remain untouched for {}",
            F::NAME
        );
    }

    // Short scratch panics without mutating dst or scratch
    let original = sample_elems::<F>(4, seed.wrapping_add(7));
    let mut dst = original.clone();
    let mut short_scratch = vec![Elem::<F>::ONE; 3];
    let res = catch_unwind(AssertUnwindSafe(|| {
        ops::inv_assign_scratch(&mut dst, &mut short_scratch);
    }));
    let err = res.expect_err("short scratch must panic");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        msg.contains("inv_assign_scratch"),
        "panic message must name inv_assign_scratch, got: {msg}"
    );
    assert_eq!(dst, original, "panicking inv_assign_scratch mutated dst");
    assert!(
        short_scratch.iter().all(|&e| e == Elem::<F>::ONE),
        "panicking inv_assign_scratch mutated scratch"
    );
}

// ---------------------------------------------------------------------------
// 1. Uncapped batch inversion & division (`F::BYTES > 512` + chunk tiers)
// ---------------------------------------------------------------------------

#[test]
fn uncapped_batch_inv_and_div_across_all_widths_including_above_512_bytes() {
    assert_eq!(P65_54::BYTES, 864);
    const {
        assert!(P65_54::BYTES > 512);
        assert!(size_of::<Elem<P65_54>>() > 256);
        assert!(size_of::<Elem<P65_54>>() <= 1024);
        assert!(size_of::<Elem<P65_9>>() > 64);
        assert!(size_of::<Elem<P65_9>>() <= 256);
        assert!(size_of::<Elem<P512>>() <= 64);
        assert!(size_of::<Elem<P512_8>>() == 512);
    }

    // Narrow tier (`<= 64B`, chunk 64): probe lengths crossing 64-element boundary.
    let narrow_lens = [0, 1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 80];
    check_batch_recip_for::<Aes8>(&narrow_lens, 0x1001);
    check_batch_recip_for::<Rijndael16>(&narrow_lens, 0x1002);
    check_batch_recip_for::<Rijndael32>(&narrow_lens, 0x1003);
    check_batch_recip_for::<Rijndael64>(&narrow_lens, 0x1004);
    check_batch_recip_for::<FanPaar8>(&narrow_lens, 0x1005);
    check_batch_recip_for::<FanPaar64>(&narrow_lens, 0x1006);
    check_batch_recip_for::<Poly5>(&narrow_lens, 0x1007);
    check_batch_recip_for::<Poly12>(&narrow_lens, 0x1008);
    check_batch_recip_for::<ExtPoly5Pack2>(&narrow_lens, 0x1009);
    check_batch_recip_for::<Gf1Comp5>(&narrow_lens, 0x100A);
    check_batch_recip_for::<Gf1Comp13>(&narrow_lens, 0x100B);
    check_batch_recip_for::<P251>(&narrow_lens, 0x100C);
    check_batch_recip_for::<Mersenne31>(&narrow_lens, 0x100D);
    check_batch_recip_for::<Goldilocks>(&narrow_lens, 0x100E);
    check_batch_recip_for::<QuadMersenne31>(&narrow_lens, 0x100F);
    check_batch_recip_for::<Fq127>(&narrow_lens, 0x1010);
    check_batch_recip_for::<P512>(&[0, 1, 2, 7, 63, 64, 65], 0x1011);

    // Medium tier (`<= 256B`, chunk 16): probe lengths crossing 16-element boundary.
    let medium_lens = [0, 1, 2, 4, 15, 16, 17, 33];
    check_batch_recip_for::<P512_2>(&medium_lens, 0x2001);
    check_batch_recip_for::<P65_9>(&medium_lens, 0x2002);

    // Wide tier (`<= 1024B`, chunk 4): probe lengths crossing 4-element boundary,
    // including 864-byte `P65_54` (`F::BYTES > 512`) up to 13 elements (~11 KiB row).
    let wide_lens = [0, 1, 2, 3, 4, 5, 8, 9, 13];
    check_batch_recip_for::<P512_8>(&wide_lens, 0x3001);
    check_batch_recip_for::<P65_54>(&wide_lens, 0x3002);
}

#[test]
fn uncapped_batch_inv_and_div_handle_aliased_non_canonical_inputs_and_panics() {
    // 1) Prime alias: `p` (decodes to 0) and `p + k` (decodes to k).
    let mut m31_b = Vec::new();
    m31_b.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes()); // p -> 0
    m31_b.extend_from_slice(&0x8000_0001u32.to_le_bytes()); // p + 2 -> 2
    m31_b.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // 2p + 1 -> 1
    m31_b.extend_from_slice(&0x8000_0006u32.to_le_bytes()); // p + 7 -> 7

    let mut m31_a = Vec::new();
    m31_a.extend_from_slice(&0x8000_0004u32.to_le_bytes()); // 5
    m31_a.extend_from_slice(&0x8000_0002u32.to_le_bytes()); // 3
    m31_a.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes()); // 0
    m31_a.extend_from_slice(&0x8000_000Du32.to_le_bytes()); // 14

    let exp_inv = [
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::from_raw(2).inv(),
        Elem::<Mersenne31>::ONE,
        Elem::<Mersenne31>::from_raw(7).inv(),
    ];
    let exp_div = [
        Elem::<Mersenne31>::ZERO, // 5 / p == 0
        Elem::<Mersenne31>::from_raw(3) / Elem::<Mersenne31>::from_raw(2),
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::from_raw(2), // 14 / 7 == 2
    ];
    let mut exp_inv_bytes = [0u8; 16];
    let mut exp_div_bytes = [0u8; 16];
    ops::pack::<Mersenne31>(&mut exp_inv_bytes, &exp_inv);
    ops::pack::<Mersenne31>(&mut exp_div_bytes, &exp_div);

    let mut got = [0u8; 16];
    ops::inv_into::<Mersenne31>(&mut got, &m31_b);
    assert_eq!(got, exp_inv_bytes);
    let mut in_place = m31_b.clone();
    ops::inv_assign::<Mersenne31>(&mut in_place);
    assert_eq!(in_place, exp_inv_bytes);
    ops::div_elementwise_into::<Mersenne31>(&mut got, &m31_a, &m31_b);
    assert_eq!(got, exp_div_bytes);
    let mut div_in_place = m31_a.clone();
    ops::div_elementwise_assign::<Mersenne31>(&mut div_in_place, &m31_b);
    assert_eq!(div_in_place, exp_div_bytes);

    // 2) Masked binary & `Gf1Comp5` dirty padding bits (bits 5..8 set) + wide `P65_54` alias (`p`).
    let mut dirty_poly5 = [0b1110_0000u8, 0b1110_0001u8, 0b1010_0010u8];
    let mut dirty_gf1c5 = [0b1110_0000u8, 0b1110_0001u8, 0b1010_0011u8];
    ops::inv_assign::<Poly5>(&mut dirty_poly5);
    assert!(
        dirty_poly5.iter().all(|&b| b >> 5 == 0),
        "padding bits must be zero"
    );
    assert_eq!(dirty_poly5[0], 0);
    assert_eq!(dirty_poly5[1], 1);

    ops::inv_assign::<Gf1Comp5>(&mut dirty_gf1c5);
    assert!(
        dirty_gf1c5.iter().all(|&b| b >> 5 == 0),
        "padding bits must be zero"
    );
    assert_eq!(dirty_gf1c5[0], 0);
    assert_eq!(dirty_gf1c5[1], 1);

    // Wide `P65_54` (`BYTES = 864`): first coordinate of lane 0 set to `P65` modulus (`0` mod p).
    let mut wide_aliased = vec![0u8; 2 * P65_54::BYTES];
    wide_aliased[..16].copy_from_slice(&0x1_0000_0000_0000_0033u128.to_le_bytes()); // == 0 mod p
    wide_aliased[P65_54::BYTES] = 1; // lane 1 = ONE
    let mut wide_out = vec![0xFFu8; 2 * P65_54::BYTES];
    ops::inv_into::<P65_54>(&mut wide_out, &wide_aliased);
    assert!(wide_out[..P65_54::BYTES].iter().all(|&b| b == 0));
    assert_eq!(wide_out[P65_54::BYTES], 1);
    assert!(wide_out[P65_54::BYTES + 1..].iter().all(|&b| b == 0));

    // 3) E3 panics before writing any destination byte.
    let sentinel = vec![0xA5u8; 16];
    let mut dst = sentinel.clone();
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            ops::inv_into::<Mersenne31>(&mut dst, &[0u8; 12]);
        }))
        .is_err()
    );
    assert_eq!(dst, sentinel);

    let mut partial = [0xA5u8; 7];
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            ops::inv_assign::<Mersenne31>(&mut partial);
        }))
        .is_err()
    );
    assert_eq!(partial, [0xA5u8; 7]);

    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            ops::div_elementwise_into::<Mersenne31>(&mut dst, &[0u8; 16], &[0u8; 12]);
        }))
        .is_err()
    );
    assert_eq!(dst, sentinel);

    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            ops::div_elementwise_assign::<Mersenne31>(&mut dst, &[0u8; 12]);
        }))
        .is_err()
    );
    assert_eq!(dst, sentinel);
}

// ---------------------------------------------------------------------------
// 2. `inv_assign_scratch` (`F: Field`, including `Gf1` & `P65_54`)
// ---------------------------------------------------------------------------

#[test]
fn inv_assign_scratch_works_across_gf1_primes_binary_and_wide_extensions() {
    check_inv_scratch_for::<Gf1>(&[0, 1, 2, 7, 65], 0x4001);
    check_inv_scratch_for::<Aes8>(&[0, 1, 2, 7, 65], 0x4002);
    check_inv_scratch_for::<Poly5>(&[0, 1, 5, 19], 0x4003);
    check_inv_scratch_for::<Gf1Comp5>(&[0, 1, 5, 19], 0x4004);
    check_inv_scratch_for::<Mersenne31>(&[0, 1, 7, 65], 0x4005);
    check_inv_scratch_for::<Goldilocks>(&[0, 1, 7, 65], 0x4006);
    check_inv_scratch_for::<QuadMersenne31>(&[0, 1, 7, 65], 0x4007);
    check_inv_scratch_for::<P512>(&[0, 1, 4, 9], 0x4008);
    check_inv_scratch_for::<P65_54>(&[0, 1, 3, 6], 0x4009);

    // Explicitly verify empty `dst` with empty `scratch` is a clean no-op.
    let mut empty_dst: [Elem<Gf1>; 0] = [];
    let mut empty_scratch: [Elem<Gf1>; 0] = [];
    ops::inv_assign_scratch(&mut empty_dst, &mut empty_scratch);
}

// ---------------------------------------------------------------------------
// 3. `CoeffVecRef::slice` (`RangeBounds`, lifetime `'a`, zero-alloc & `*_with`)
// ---------------------------------------------------------------------------

#[cfg(feature = "alloc")]
#[test]
#[allow(clippy::reversed_empty_ranges)]
fn coeff_vec_ref_slice_ranges_lifetime_and_ops_integration() {
    let coeffs: Vec<Elem<Mersenne31>> = (0u32..16)
        .map(|i| Elem::<Mersenne31>::from_raw(i * 37 + 3))
        .collect();
    let table = ops::CoeffVec::<Mersenne31>::new(&coeffs);

    // Lifetime `'a` survives dropping intermediate `CoeffVecRef` bindings.
    let sub = {
        let root = table.as_ref();
        let mid = root.slice(2..12).expect("2..12 in bounds");
        mid.slice(1..=5).expect("1..=5 in bounds")
    };
    let sub_vals: Vec<_> = sub.values().collect();
    assert_eq!(sub_vals, coeffs[3..8]);

    // Every RangeBounds kind:
    assert_eq!(
        table
            .as_ref()
            .slice(..4)
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        coeffs[..4]
    );
    assert_eq!(
        table
            .as_ref()
            .slice(..=3)
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        coeffs[..=3]
    );
    assert_eq!(
        table
            .as_ref()
            .slice(12..)
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        coeffs[12..]
    );
    assert_eq!(
        table
            .as_ref()
            .slice(..)
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        coeffs[..]
    );
    assert_eq!(
        table
            .as_ref()
            .slice((Bound::Excluded(1), Bound::Included(4)))
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        coeffs[2..=4]
    );
    assert!(table.as_ref().slice(0..0).unwrap().is_empty());
    assert!(table.as_ref().slice(16..16).unwrap().is_empty());
    assert!(table.as_ref().slice(16..).unwrap().is_empty());
    assert!(table.as_ref().slice(1..=0).unwrap().is_empty());
    assert!(
        table
            .as_ref()
            .slice((Bound::Excluded(2), Bound::Included(2)))
            .unwrap()
            .is_empty()
    );

    // Out-of-bounds, inverted, and overflowing ranges return `None` without panicking.
    assert!(table.as_ref().slice(5..4).is_none());
    assert!(table.as_ref().slice(2..=0).is_none());
    assert!(table.as_ref().slice(0..17).is_none());
    assert!(table.as_ref().slice(..=16).is_none());
    assert!(table.as_ref().slice(17..).is_none());
    assert!(table.as_ref().slice(0..=usize::MAX).is_none());
    assert!(
        table
            .as_ref()
            .slice((Bound::Excluded(usize::MAX), Bound::Unbounded))
            .is_none()
    );
    assert!(
        table
            .as_ref()
            .slice((Bound::Excluded(2), Bound::Excluded(2)))
            .is_none()
    );

    // Integration with `butterfly_dit_assign_rows_with`, `mul_add_scatter_with`, `mul_add_gather_with`.
    let stage_twiddles = table.as_ref().slice(4..8).expect("4 twiddles");
    let row_elems = 3usize;
    let row_len = row_elems * Mersenne31::BYTES;
    let rows_count = 4usize;

    let lo_elems = sample_elems::<Mersenne31>(rows_count * row_elems, 0x5001);
    let hi_elems = sample_elems::<Mersenne31>(rows_count * row_elems, 0x5002);
    let mut lo_with = vec![0u8; rows_count * row_len];
    let mut hi_with = vec![0u8; rows_count * row_len];
    ops::pack::<Mersenne31>(&mut lo_with, &lo_elems);
    ops::pack::<Mersenne31>(&mut hi_with, &hi_elems);
    let mut lo_ref = lo_with.clone();
    let mut hi_ref = hi_with.clone();

    let allocs = crate::counting_alloc::count_allocations(|| {
        let w = table.as_ref().slice(4..8).expect("4 twiddles");
        ops::butterfly_dit_assign_rows_with::<Mersenne31>(&mut lo_with, &mut hi_with, row_len, w);
    });
    assert_eq!(
        allocs, 0,
        "slice + butterfly_dit_assign_rows_with allocated"
    );
    ops::butterfly_dit_assign_rows::<Mersenne31>(&mut lo_ref, &mut hi_ref, row_len, &coeffs[4..8]);
    assert_eq!(lo_with, lo_ref);
    assert_eq!(hi_with, hi_ref);

    let allocs = crate::counting_alloc::count_allocations(|| {
        let w = table.as_ref().slice(4..8).expect("4 twiddles");
        ops::butterfly_dif_assign_rows_with::<Mersenne31>(&mut lo_with, &mut hi_with, row_len, w);
    });
    assert_eq!(
        allocs, 0,
        "slice + butterfly_dif_assign_rows_with allocated"
    );
    ops::butterfly_dif_assign_rows::<Mersenne31>(&mut lo_ref, &mut hi_ref, row_len, &coeffs[4..8]);
    assert_eq!(lo_with, lo_ref);
    assert_eq!(hi_with, hi_ref);

    // Scatter & gather (`mul_add_gather_with` + `mul_into_gather_with`) with sliced view
    let src_row = lo_ref[..row_len].to_vec();
    let mut scat_with = vec![0u8; rows_count * row_len];
    let mut scat_ref = vec![0u8; rows_count * row_len];
    let allocs = crate::counting_alloc::count_allocations(|| {
        ops::mul_add_scatter_with::<Mersenne31>(&mut scat_with, row_len, stage_twiddles, &src_row);
    });
    assert_eq!(allocs, 0);
    ops::mul_add_scatter::<Mersenne31>(&mut scat_ref, row_len, &coeffs[4..8], &src_row);
    assert_eq!(scat_with, scat_ref);

    let g_srcs: Vec<&[u8]> = (0..rows_count)
        .map(|r| &hi_ref[r * row_len..(r + 1) * row_len])
        .collect();
    let mut gath_with = vec![0u8; row_len];
    let mut gath_ref = vec![0u8; row_len];
    let allocs = crate::counting_alloc::count_allocations(|| {
        ops::mul_add_gather_with::<Mersenne31>(&mut gath_with, stage_twiddles, &g_srcs);
    });
    assert_eq!(allocs, 0);
    ops::mul_add_gather::<Mersenne31>(&mut gath_ref, &coeffs[4..8], &g_srcs);
    assert_eq!(gath_with, gath_ref);

    let mut into_with = vec![0x77u8; row_len];
    let mut into_ref = vec![0x77u8; row_len];
    let allocs = crate::counting_alloc::count_allocations(|| {
        ops::mul_into_gather_with::<Mersenne31>(&mut into_with, stage_twiddles, &g_srcs);
    });
    assert_eq!(allocs, 0);
    ops::mul_into_gather::<Mersenne31>(&mut into_ref, &coeffs[4..8], &g_srcs);
    assert_eq!(into_with, into_ref);

    // Sub-slicing a CoeffMatrix::source column
    let matrix = ops::CoeffMatrix::<Mersenne31>::from_source_major(2, 8, &coeffs);
    let mat_slice = matrix
        .source(1)
        .expect("source 1")
        .slice(2..6)
        .expect("2..6 in source 1");
    assert_eq!(mat_slice.values().collect::<Vec<_>>(), coeffs[10..14]);
}

// ---------------------------------------------------------------------------
// 4. `ops::bits` (`dot_product -> Elem<Gf1>` & dirty-padding checks)
// ---------------------------------------------------------------------------

#[test]
fn ops_bits_dot_product_returns_elem_gf1_and_handles_dirty_padding() {
    // Type-level check: dot_product returns `Elem<Gf1>`.
    let a = [0b1111_0101u8, 0xFF];
    let b = [0b1010_0111u8, 0xFF];
    // Over 7 bits: `a & b & 0x7F = 0b0010_0101` (bits 0, 2, 5 -> 3 ones -> ONE).
    let parity: Elem<Gf1> = ops::bits::dot_product(&a, &b, 7);
    assert_eq!(parity, Elem::<Gf1>::ONE);
    assert!(parity.is_one());
    // Over 8 bits: adds bit 7 (1 & 1 = 1) -> 4 ones -> ZERO.
    let parity8: Elem<Gf1> = ops::bits::dot_product(&a, &b, 8);
    assert_eq!(parity8, Elem::<Gf1>::ZERO);
    // Empty bit count: always ZERO.
    assert_eq!(ops::bits::dot_product(&a, &b, 0), Elem::<Gf1>::ZERO);
    assert_eq!(ops::bits::dot_product(&[], &[], 0), Elem::<Gf1>::ZERO);

    let allocs = crate::counting_alloc::count_allocations(|| {
        let _ = ops::bits::dot_product(&a, &b, 7);
        let _ = ops::bits::weight(&a, 7);
        let _ = ops::bits::is_zero(&[0u8, 0xFF], 8);
    });
    assert_eq!(allocs, 0);

    // Dirty padding behavior on pack_bytes_into / unpack_bytes_into / weight / is_zero / XorRange
    let mut packed = [0xAAu8, 0x55];
    ops::bits::pack_bytes_into(&mut packed, &[1, 0, 2, 0, 3]);
    assert_eq!(packed, [0b10101, 0x55]); // padding bits in byte 0 cleared, surplus byte 1 untouched

    let mut unpacked = [9u8; 5];
    ops::bits::unpack_bytes_into(&mut unpacked, &[0b1111_0101, 0xFF]);
    assert_eq!(unpacked, [1, 0, 1, 0, 1]);
    assert_eq!(ops::bits::weight(&[0b1110_0101, 0xFF], 5), 2);
    assert!(ops::bits::is_zero(&[0b1110_0000, 0xFF], 5));

    let range = ops::bits::XorRange::new(5, 1, 4);
    let mut dst = [0b1010_0000u8, 0x77];
    ops::bits::xor_range_with(&mut dst, &range, &[0b0101_1111, 0x99]);
    assert_eq!(dst, [0b1010_1110, 0x77]);

    // E3 panic without mutating destination
    let mut dst_guard = [0x5Au8; 2];
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            ops::bits::xor_range(&mut dst_guard, 17, 0, 17, &[0xFF; 2]);
        }))
        .is_err()
    );
    assert_eq!(dst_guard, [0x5Au8; 2]);
}

// ---------------------------------------------------------------------------
// 5. Requirement 38 canonicalization, value comparison & packing checks
// ---------------------------------------------------------------------------

#[test]
fn canonicalize_and_value_comparisons_cover_wide_primes_and_masked_binary() {
    // Wide prime (`Fq127`): aliased `p + 5` vs canonical `5`, and `p` vs `0`.
    let p127 = 0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFFu128;
    let mut aliased = [0u8; 32];
    aliased[..16].copy_from_slice(&p127.to_le_bytes()); // == 0
    aliased[16..].copy_from_slice(&(p127 + 5).to_le_bytes()); // == 5

    let mut canonical = [0u8; 32];
    canonical[16..].copy_from_slice(&5u128.to_le_bytes());

    assert!(ops::is_equal::<Fq127>(&aliased, &canonical));
    assert!(!ops::is_zero::<Fq127>(&aliased));
    assert!(ops::is_zero::<Fq127>(&aliased[..16]));

    let mut out = [0xFFu8; 32];
    let allocs = crate::counting_alloc::count_allocations(|| {
        ops::canonicalize_into::<Fq127>(&mut out, &aliased);
    });
    assert_eq!(allocs, 0);
    assert_eq!(out, canonical);

    let mut in_place = aliased;
    ops::canonicalize_assign::<Fq127>(&mut in_place);
    assert_eq!(in_place, canonical);

    // Masked binary & packed extension & `Gf1Comp5` dirty padding bits
    let dirty_poly = [0b1110_0101u8, 0b1010_0000];
    let clean_poly = [0b0000_0101u8, 0b0000_0000];
    assert!(ops::is_equal::<Poly5>(&dirty_poly, &clean_poly));
    assert!(ops::is_zero::<Poly5>(&dirty_poly[1..2]));
    let mut can_poly = dirty_poly;
    ops::canonicalize_assign::<Poly5>(&mut can_poly);
    assert_eq!(can_poly, clean_poly);

    assert!(ops::is_equal::<Gf1Comp5>(&dirty_poly, &clean_poly));
    assert!(ops::is_zero::<Gf1Comp5>(&dirty_poly[1..2]));
    let mut can_gf1 = [0u8; 2];
    ops::canonicalize_into::<Gf1Comp5>(&mut can_gf1, &dirty_poly);
    assert_eq!(can_gf1, clean_poly);

    let dirty_pack = [0xFFu8, 0b1111_1100u8]; // low 10 bits = 0x0FF, high 6 bits dirty
    let clean_pack = [0xFFu8, 0b0000_0000u8]; // wait: bit 8..9 are 0, bits 10..15 dirty!
    assert!(ops::is_equal::<ExtPoly5Pack2>(&dirty_pack, &clean_pack));
    let mut can_pack = dirty_pack;
    ops::canonicalize_assign::<ExtPoly5Pack2>(&mut can_pack);
    assert_eq!(can_pack, clean_pack);

    // Byte-lane `ops::dot_product` on wide `P65_54` (`F::BYTES = 864`)
    let a = sample_elems::<P65_54>(5, 0x7001);
    let b = sample_elems::<P65_54>(5, 0x7002);
    let expected_dot = a
        .iter()
        .zip(&b)
        .fold(Elem::<P65_54>::ZERO, |acc, (&x, &y)| acc + x * y);
    let mut ab = vec![0u8; 5 * P65_54::BYTES];
    let mut bb = vec![0u8; 5 * P65_54::BYTES];
    ops::pack::<P65_54>(&mut ab, &a);
    ops::pack::<P65_54>(&mut bb, &b);
    let mut got_dot = Elem::<P65_54>::ZERO;
    let allocs = crate::counting_alloc::count_allocations(|| {
        got_dot = ops::dot_product::<P65_54>(&ab, &bb);
    });
    assert_eq!(allocs, 0);
    assert_eq!(got_dot, expected_dot);
    let mut unpacked_a = vec![Elem::<P65_54>::ZERO; 5];
    ops::unpack::<P65_54>(&mut unpacked_a, &ab);
    assert_eq!(unpacked_a, a);
    #[cfg(feature = "alloc")]
    {
        assert_eq!(ops::pack_to_vec::<P65_54>(&a), ab);
        assert_eq!(ops::unpack_to_vec::<P65_54>(&ab), a);
    }
}
