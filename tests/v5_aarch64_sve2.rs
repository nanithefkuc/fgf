//! Differential verification and routing probes for UOW-10 (optional nightly
//! `aarch64` `SVE2` and `SVE2-AES` scalable-vector kernels).
//!
//! Zero performance claims are made here; latency and throughput numbers require
//! native Orange Pi 6 (CIX P1) hardware measurements. These tests validate
//! functional correctness against scalar field semantics across arbitrary SVE
//! vector lengths (verified at VL 128, 256, and 512 bits under QEMU), alignment
//! tolerance, masked/padded binary lane isolation, non-canonical prime lane
//! canonicalization, all 12 butterfly operations, `internals` token entries,
//! and `SIMD_BACKEND` downgrade behavior.

#![allow(missing_docs)]

use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1,
    Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, Nat, backend_for, ops};

// ---------------------------------------------------------------------------
// Equivalent user-declared presentations & masked/interior-padded binary fields
// ---------------------------------------------------------------------------

fgf::field! {
    /// Custom Mersenne-31 alias: must classify and route identically to `Mersenne31`.
    pub MyM31 = prime(0x7FFF_FFFF, generator = 7);
    /// Custom Goldilocks alias: must classify and route identically to `Goldilocks`.
    pub MyGoldilocks = prime(0xFFFF_FFFF_0000_0001, generator = 7);
    /// Custom AES GF(2^8) alias: must route identically to `Aes8`.
    pub MyAes8 = binary(0x11B);
    /// Custom RS GF(2^8) alias: must route identically to `Rs8`.
    pub MyRs8 = binary(0x11D);
    /// Custom quadratic Mersenne-31 extension: must route identically to `QuadMersenne31`.
    pub MyQm31 = extension(MyM31, [1, 0]);
    /// Custom Rijndael16 tower: must route identically to `Rijndael16`.
    pub MyRij16 = extension(MyAes8, [0x20, 0x01], storage = packed);

    /// Sub-byte, masked, and full-word flat polynomial, normal, and Cantor binary fields.
    pub Poly5 = binary(0x25);
    pub Poly12 = binary(0x1053);
    pub Poly16 = binary(0x1_100B);
    pub Poly17 = binary(0x2_0009);
    pub Poly24 = binary(0x100_001B);
    pub Poly32 = binary(0x1_0000_008D);
    pub Poly48 = binary(0x1_0000_0000_002D);
    pub Poly64 = binary(0x1_0000_0000_0000_001B);
    pub Norm4 = binary(0x13, basis = normal(0x8));
    pub Cant4 = binary(0x19, basis = cantor(0x2));
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));

    /// Packed and component extensions over sub-byte `GF(32)` with interior/trailing padding.
    pub ExtPoly5Pack2 = extension(Poly5, [1, 1], storage = packed);
    pub ExtPoly5Comp2 = extension(Poly5, [1, 1]);

    /// `Gf1` component extensions with sub-word padding bits.
    pub Gf1Comp17 = extension(Gf1, [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    pub Gf1Comp24 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

    /// Generic non-fold odd primes (remain on Scalar on `aarch64`).
    pub P127 = prime(127);
    pub P65537 = prime(65537);
}

// ---------------------------------------------------------------------------
// Deterministic test vectors & scalar reference helpers
// ---------------------------------------------------------------------------

fn sample_elems<F: FieldBuffer>(count: usize) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(count);
    out.push(Elem::<F>::ZERO);
    out.push(Elem::<F>::ONE);
    if count <= 2 {
        out.truncate(count);
        return out;
    }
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
    let mut acc = Elem::<F>::ONE + Elem::<F>::ONE;
    for i in 2..count {
        let small = Nat::from(u64::try_from(i).unwrap_or(u64::MAX));
        let base = if small < F::ORDER {
            Elem::<F>::from_index(small).expect("index below ORDER decodes")
        } else {
            let idx = (u64::try_from(i)
                .unwrap_or(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0x517C_C1B7_2722_0A95)
                & mask;
            Elem::<F>::from_index(Nat::from(idx)).expect("masked index below ORDER decodes")
        };
        let elem = if i % 2 == 0 { base } else { acc + base };
        out.push(elem);
        acc = (acc * (Elem::<F>::ONE + elem)) + Elem::<F>::ONE;
    }
    out
}

fn pack_elems<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut buf = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut buf, elems);
    buf
}

fn unpack_elems<F: FieldBuffer>(bytes: &[u8]) -> Vec<Elem<F>> {
    let mut out = vec![Elem::<F>::ZERO; bytes.len() / F::BYTES];
    ops::unpack::<F>(&mut out, bytes);
    out
}

fn assert_lanes_canonical<F: FieldBuffer>(bytes: &[u8], ctx: &str) {
    assert_eq!(bytes.len() % F::BYTES, 0, "{ctx}: unaligned length");
    let elems = unpack_elems::<F>(bytes);
    let mut roundtrip = vec![0u8; bytes.len()];
    ops::pack::<F>(&mut roundtrip, &elems);
    assert_eq!(
        bytes,
        roundtrip.as_slice(),
        "{ctx}: non-canonical lane bytes in {bytes:02x?}"
    );
}

fn unaligned_window(data: &[u8], shift: usize) -> (Vec<u8>, usize) {
    let mut storage = vec![0xD7u8; shift + data.len() + 7];
    storage[shift..shift + data.len()].copy_from_slice(data);
    (storage, shift)
}

fn sweep_element_counts<F: FieldBuffer>() -> Vec<usize> {
    let byte_targets = [
        0usize, 1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512,
    ];
    let mut counts = Vec::new();
    for &b in &byte_targets {
        let floor = b / F::BYTES;
        let ceil = if b == 0 { 0 } else { b.div_ceil(F::BYTES) };
        for c in [floor, ceil] {
            if !counts.contains(&c) {
                counts.push(c);
            }
        }
    }
    let over_512 = 512usize.div_ceil(F::BYTES) + 3;
    if !counts.contains(&over_512) {
        counts.push(over_512);
    }
    counts.sort_unstable();
    counts
}

// ---------------------------------------------------------------------------
// Generic scalar-oracle verification across `ops` (lengths 0..=512+, unaligned)
// ---------------------------------------------------------------------------

fn verify_length_sweep_and_unaligned<F: FieldBuffer>() {
    let samples = sample_elems::<F>(29);
    let counts = sweep_element_counts::<F>();
    let coeffs = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        -Elem::<F>::ONE,
        samples[3 % samples.len()],
        samples[11 % samples.len()],
    ];

    for (idx, &n) in counts.iter().enumerate() {
        let a_elems: Vec<_> = (0..n)
            .map(|i| samples[(i * 7 + 1) % samples.len()])
            .collect();
        let b_elems: Vec<_> = (0..n)
            .map(|i| samples[(i * 11 + 5) % samples.len()])
            .collect();
        let c_elems: Vec<_> = (0..n)
            .map(|i| samples[(i * 13 + 3) % samples.len()])
            .collect();
        let a_bytes = pack_elems::<F>(&a_elems);
        let b_bytes = pack_elems::<F>(&b_elems);
        let c_bytes = pack_elems::<F>(&c_elems);
        let row_len = n * F::BYTES;
        let shift = (idx % 7) + 1;

        // add_assign / sub_assign / sub_into with +1..+7 byte unaligned offsets
        {
            let (mut d_buf, d_off) = unaligned_window(&a_bytes, shift);
            let (b_buf, b_off) = unaligned_window(&b_bytes, (shift % 7) + 1);
            let d = &mut d_buf[d_off..d_off + row_len];
            let bs = &b_buf[b_off..b_off + row_len];

            ops::add_assign::<F>(d, bs);
            let exp: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x + y).collect();
            assert_eq!(unpack_elems::<F>(d), exp, "add_assign n={n}");
            assert_lanes_canonical::<F>(d, "add_assign");

            ops::sub_assign::<F>(d, bs);
            assert_eq!(unpack_elems::<F>(d), a_elems, "sub_assign roundtrip n={n}");
            assert_lanes_canonical::<F>(d, "sub_assign");

            let (mut o_buf, o_off) = unaligned_window(&vec![0x5Au8; row_len], (shift % 7) + 1);
            let out = &mut o_buf[o_off..o_off + row_len];
            ops::sub_into::<F>(out, &a_bytes, bs);
            let exp_sub: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x - y).collect();
            assert_eq!(unpack_elems::<F>(out), exp_sub, "sub_into n={n}");
            assert_lanes_canonical::<F>(out, "sub_into");
        }

        // scalar add/sub
        for &sc in &[Elem::<F>::ZERO, Elem::<F>::ONE, samples[4 % samples.len()]] {
            let (mut d_buf, d_off) = unaligned_window(&a_bytes, shift);
            let d = &mut d_buf[d_off..d_off + row_len];
            ops::add_assign_scalar::<F>(d, sc);
            let exp: Vec<_> = a_elems.iter().map(|&x| x + sc).collect();
            assert_eq!(unpack_elems::<F>(d), exp, "add_scalar n={n}");
            assert_lanes_canonical::<F>(d, "add_scalar");

            ops::sub_assign_scalar::<F>(d, sc);
            assert_eq!(unpack_elems::<F>(d), a_elems, "sub_scalar roundtrip n={n}");
            assert_lanes_canonical::<F>(d, "sub_scalar");
        }

        // mul_assign / mul_into / mul_add & _with, plus ZERO-coeff dst & ONE-coeff src preservation
        for &coeff in &coeffs {
            let exp_mul: Vec<_> = a_elems.iter().map(|&x| x * coeff).collect();
            let (mut da_buf, da_off) = unaligned_window(&a_bytes, shift);
            let da = &mut da_buf[da_off..da_off + row_len];
            ops::mul_assign::<F>(da, coeff);
            assert_eq!(unpack_elems::<F>(da), exp_mul, "mul_assign n={n}");
            assert_lanes_canonical::<F>(da, "mul_assign");

            let mut d_into = vec![0xA5u8; row_len];
            ops::mul_into::<F>(&mut d_into, coeff, &a_bytes);
            assert_eq!(unpack_elems::<F>(&d_into), exp_mul, "mul_into n={n}");
            assert_lanes_canonical::<F>(&d_into, "mul_into");
            if coeff == Elem::<F>::ONE {
                assert_eq!(d_into, a_bytes, "unit mul_into must preserve canonical src");
            }

            let (mut dm_buf, dm_off) = unaligned_window(&b_bytes, (shift % 7) + 1);
            let dm = &mut dm_buf[dm_off..dm_off + row_len];
            ops::mul_add::<F>(dm, coeff, &a_bytes);
            let exp_fma: Vec<_> = b_elems
                .iter()
                .zip(&a_elems)
                .map(|(&y, &x)| y + coeff * x)
                .collect();
            assert_eq!(unpack_elems::<F>(dm), exp_fma, "mul_add n={n}");
            assert_lanes_canonical::<F>(dm, "mul_add");
            if coeff == Elem::<F>::ZERO {
                assert_eq!(dm, b_bytes.as_slice(), "zero mul_add must preserve dst");
            }

            let prep = ops::Coeff::<F>::new(coeff);
            let mut daw = a_bytes.clone();
            ops::mul_assign_with::<F>(&mut daw, &prep);
            assert_eq!(daw.as_slice(), da, "mul_assign_with n={n}");

            let mut diw = vec![0xA5u8; row_len];
            ops::mul_into_with::<F>(&mut diw, &prep, &a_bytes);
            assert_eq!(diw, d_into, "mul_into_with n={n}");

            let mut dmw = b_bytes.clone();
            ops::mul_add_with::<F>(&mut dmw, &prep, &a_bytes);
            assert_eq!(dmw.as_slice(), dm, "mul_add_with n={n}");
        }

        // elementwise mul, dot_product, predicates, canonicalize
        {
            let exp_elem: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x * y).collect();
            let (mut out_buf, out_off) = unaligned_window(&vec![0u8; row_len], shift);
            let out = &mut out_buf[out_off..out_off + row_len];
            ops::mul_elementwise_into::<F>(out, &a_bytes, &b_bytes);
            assert_eq!(unpack_elems::<F>(out), exp_elem, "mul_elem_into n={n}");
            assert_lanes_canonical::<F>(out, "mul_elem_into");

            let mut acc = a_bytes.clone();
            ops::mul_elementwise_assign::<F>(&mut acc, &b_bytes);
            assert_eq!(acc.as_slice(), out, "mul_elem_assign n={n}");

            let exp_dot = a_elems
                .iter()
                .zip(&b_elems)
                .fold(Elem::<F>::ZERO, |s, (&x, &y)| s + x * y);
            assert_eq!(ops::dot_product::<F>(&a_bytes, &b_bytes), exp_dot);

            let zeros = vec![0u8; row_len];
            assert!(ops::is_zero::<F>(&zeros));
            assert_eq!(
                ops::is_zero::<F>(&a_bytes),
                a_elems.iter().all(|&e| e == Elem::<F>::ZERO)
            );
            assert!(ops::is_equal::<F>(&a_bytes, &a_bytes));
            assert_eq!(ops::is_equal::<F>(&a_bytes, &b_bytes), a_elems == b_elems);

            let mut c_out = vec![0x3Cu8; row_len];
            ops::canonicalize_into::<F>(&mut c_out, &c_bytes);
            assert_eq!(c_out, c_bytes);
        }

        // Single-pair radix-2 DIT / DIF butterflies
        for &tw in &coeffs {
            let prep = ops::Coeff::<F>::new(tw);
            let exp_lo_dit: Vec<_> = a_elems
                .iter()
                .zip(&b_elems)
                .map(|(&a, &b)| a + tw * b)
                .collect();
            let exp_hi_dit: Vec<_> = a_elems
                .iter()
                .zip(&b_elems)
                .map(|(&a, &b)| a - tw * b)
                .collect();
            let (mut lo_buf, lo_off) = unaligned_window(&a_bytes, shift);
            let (mut hi_buf, hi_off) = unaligned_window(&b_bytes, (shift % 7) + 1);
            let lo = &mut lo_buf[lo_off..lo_off + row_len];
            let hi = &mut hi_buf[hi_off..hi_off + row_len];
            ops::butterfly_dit_assign::<F>(lo, hi, tw);
            assert_eq!(unpack_elems::<F>(lo), exp_lo_dit, "dit lo n={n}");
            assert_eq!(unpack_elems::<F>(hi), exp_hi_dit, "dit hi n={n}");
            assert_lanes_canonical::<F>(lo, "dit lo");
            assert_lanes_canonical::<F>(hi, "dit hi");

            let (mut lw, mut hw) = (a_bytes.clone(), b_bytes.clone());
            ops::butterfly_dit_assign_with::<F>(&mut lw, &mut hw, &prep);
            assert_eq!((lw.as_slice(), hw.as_slice()), (&*lo, &*hi));

            let exp_lo_dif: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&a, &b)| a + b).collect();
            let exp_hi_dif: Vec<_> = a_elems
                .iter()
                .zip(&b_elems)
                .map(|(&a, &b)| tw * (a - b))
                .collect();
            let (mut lo_d, mut hi_d) = (a_bytes.clone(), b_bytes.clone());
            ops::butterfly_dif_assign::<F>(&mut lo_d, &mut hi_d, tw);
            assert_eq!(unpack_elems::<F>(&lo_d), exp_lo_dif, "dif lo n={n}");
            assert_eq!(unpack_elems::<F>(&hi_d), exp_hi_dif, "dif hi n={n}");
            assert_lanes_canonical::<F>(&lo_d, "dif lo");
            assert_lanes_canonical::<F>(&hi_d, "dif hi");

            let (mut ldw, mut hdw) = (a_bytes.clone(), b_bytes.clone());
            ops::butterfly_dif_assign_with::<F>(&mut ldw, &mut hdw, &prep);
            assert_eq!((&ldw, &hdw), (&lo_d, &hi_d));
        }
    }
}

fn verify_scatter_gather_and_matrix_for_len<F: FieldBuffer>(
    samples: &[Elem<F>],
    target_bytes: usize,
) {
    let n = target_bytes.div_ceil(F::BYTES).max(17);
    let row_len = n * F::BYTES;
    let a_elems: Vec<_> = (0..n)
        .map(|i| samples[(i * 3 + 1) % samples.len()])
        .collect();
    let b_elems: Vec<_> = (0..n)
        .map(|i| samples[(i * 5 + 2) % samples.len()])
        .collect();
    let c_elems: Vec<_> = (0..n)
        .map(|i| samples[(i * 7 + 4) % samples.len()])
        .collect();
    let d_elems: Vec<_> = (0..n)
        .map(|i| samples[(i * 11 + 6) % samples.len()])
        .collect();
    let a = pack_elems::<F>(&a_elems);
    let b = pack_elems::<F>(&b_elems);
    let c = pack_elems::<F>(&c_elems);
    let d = pack_elems::<F>(&d_elems);

    // Scatter across 0, 1, 2, 3, 4, and 5 rows (exercising 4-row batch + remainder paths)
    let all_sc_coeffs = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        -Elem::<F>::ONE,
        samples[8 % samples.len()],
        samples[19 % samples.len()],
    ];
    for nrows in 0..=5 {
        let sc_coeffs = &all_sc_coeffs[..nrows];
        let mut sc_into = vec![0xFFu8; nrows * row_len];
        ops::mul_into_scatter::<F>(&mut sc_into, row_len, sc_coeffs, &a);
        let mut sc_add = b.repeat(nrows);
        ops::mul_add_scatter::<F>(&mut sc_add, row_len, sc_coeffs, &a);
        for (r, &coeff) in sc_coeffs.iter().enumerate() {
            let rng = r * row_len..(r + 1) * row_len;
            let exp_i: Vec<_> = a_elems.iter().map(|&x| coeff * x).collect();
            let exp_a: Vec<_> = b_elems
                .iter()
                .zip(&a_elems)
                .map(|(&y, &x)| y + coeff * x)
                .collect();
            assert_eq!(unpack_elems::<F>(&sc_into[rng.clone()]), exp_i);
            assert_eq!(unpack_elems::<F>(&sc_add[rng.clone()]), exp_a);
            if coeff == Elem::<F>::ZERO {
                assert_eq!(&sc_add[rng], b.as_slice(), "zero scatter must preserve row");
            }
        }
    }

    // Gather (0, 1, and 5 sources) & offset gather (both <= 256 and > 256 streaming paths)
    let empty_coeffs: [Elem<F>; 0] = [];
    let empty_srcs: [&[u8]; 0] = [];
    let mut g_zero_into = vec![0x77u8; row_len];
    ops::mul_into_gather::<F>(&mut g_zero_into, &empty_coeffs, &empty_srcs);
    assert!(g_zero_into.iter().all(|&x| x == 0));
    let mut g_zero_add = b.clone();
    ops::mul_add_gather::<F>(&mut g_zero_add, &empty_coeffs, &empty_srcs);
    assert_eq!(g_zero_add, b);

    let g_coeffs = [
        Elem::<F>::ONE,
        samples[7 % samples.len()],
        Elem::<F>::ZERO,
        -Elem::<F>::ONE,
        samples[15 % samples.len()],
    ];
    let g_srcs: [&[u8]; 5] = [&a, &b, &c, &d, &a];
    let g_elems = [&a_elems, &b_elems, &c_elems, &d_elems, &a_elems];
    let mut g_into = vec![0x99u8; row_len];
    ops::mul_into_gather::<F>(&mut g_into, &g_coeffs, &g_srcs);
    let exp_gi: Vec<_> = (0..n)
        .map(|i| {
            g_coeffs
                .iter()
                .zip(g_elems.iter())
                .fold(Elem::<F>::ZERO, |acc, (&w, s)| acc + w * s[i])
        })
        .collect();
    assert_eq!(unpack_elems::<F>(&g_into), exp_gi);

    let mut g_add = d.clone();
    ops::mul_add_gather::<F>(&mut g_add, &g_coeffs, &g_srcs);
    let exp_ga: Vec<_> = d_elems
        .iter()
        .zip(&exp_gi)
        .map(|(&base, &delta)| base + delta)
        .collect();
    assert_eq!(unpack_elems::<F>(&g_add), exp_ga);

    let mut region = vec![0xEEu8; row_len * 6 + 32];
    let mut offsets = Vec::new();
    for (k, src) in [&a, &b, &c, &d].iter().enumerate() {
        let off = 3 + k * (row_len + 5);
        region[off..off + row_len].copy_from_slice(src);
        offsets.push(u32::try_from(off).expect("offset fits u32"));
    }
    let mut ago = a.clone();
    ops::add_gather_offsets::<F>(&mut ago, &offsets, &region);
    let exp_ago: Vec<_> = (0..n)
        .map(|i| a_elems[i] + a_elems[i] + b_elems[i] + c_elems[i] + d_elems[i])
        .collect();
    assert_eq!(unpack_elems::<F>(&ago), exp_ago);

    let go_coeffs = &g_coeffs[..4];
    let mut migo = vec![0u8; row_len];
    ops::mul_into_gather_offsets::<F>(&mut migo, go_coeffs, &offsets, &region);
    let exp_go: Vec<_> = (0..n)
        .map(|i| {
            go_coeffs[0] * a_elems[i]
                + go_coeffs[1] * b_elems[i]
                + go_coeffs[2] * c_elems[i]
                + go_coeffs[3] * d_elems[i]
        })
        .collect();
    assert_eq!(unpack_elems::<F>(&migo), exp_go);

    let mut mago = b.clone();
    ops::mul_add_gather_offsets::<F>(&mut mago, go_coeffs, &offsets, &region);
    let exp_mago: Vec<_> = b_elems
        .iter()
        .zip(&exp_go)
        .map(|(&base, &delta)| base + delta)
        .collect();
    assert_eq!(unpack_elems::<F>(&mago), exp_mago);

    // Contiguous & scattered matrix across 1..=5 rows (batch4 + rem 1/2/3 coverage)
    let col0_full = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        -Elem::<F>::ONE,
        samples[3 % samples.len()],
        samples[9 % samples.len()],
    ];
    let col1_full = [
        samples[12 % samples.len()],
        Elem::<F>::ZERO,
        samples[2 % samples.len()],
        Elem::<F>::ONE,
        samples[14 % samples.len()],
    ];
    let col2_full = [
        samples[6 % samples.len()],
        samples[17 % samples.len()],
        Elem::<F>::ZERO,
        samples[21 % samples.len()],
        samples[4 % samples.len()],
    ];
    for nrows in [1usize, 2, 3, 5] {
        let col0 = &col0_full[..nrows];
        let col1 = &col1_full[..nrows];
        let col2 = &col2_full[..nrows];
        let terms: [(&[Elem<F>], &[u8]); 3] = [(col0, &a), (col1, &b), (col2, &c)];

        let mut mat_into = vec![0x42u8; nrows * row_len];
        ops::mul_into_matrix::<F>(&mut mat_into, row_len, nrows, &terms);
        let mut mat_add = d.repeat(nrows);
        ops::mul_add_matrix::<F>(&mut mat_add, row_len, nrows, &terms);
        for r in 0..nrows {
            let rng = r * row_len..(r + 1) * row_len;
            let exp_r: Vec<_> = (0..n)
                .map(|i| col0[r] * a_elems[i] + col1[r] * b_elems[i] + col2[r] * c_elems[i])
                .collect();
            assert_eq!(unpack_elems::<F>(&mat_into[rng.clone()]), exp_r);
            let exp_ra: Vec<_> = d_elems
                .iter()
                .zip(&exp_r)
                .map(|(&base, &delta)| base + delta)
                .collect();
            assert_eq!(unpack_elems::<F>(&mat_add[rng]), exp_ra);
        }

        let gap = F::BYTES * 2;
        let mut starts = Vec::with_capacity(nrows);
        let mut cursor = gap;
        for _ in 0..nrows {
            starts.push(cursor);
            cursor += row_len + gap;
        }
        let sentinel = 0xA7u8;
        let mut mat_at = vec![sentinel; cursor];
        ops::mul_into_matrix_at::<F>(&mut mat_at, row_len, &starts, &terms);
        for (r, &st) in starts.iter().enumerate() {
            assert!(mat_at[st - gap..st].iter().all(|&x| x == sentinel));
            assert_eq!(
                &mat_at[st..st + row_len],
                &mat_into[r * row_len..(r + 1) * row_len]
            );
        }
        assert!(
            mat_at[starts[nrows - 1] + row_len..]
                .iter()
                .all(|&x| x == sentinel)
        );

        #[cfg(feature = "alloc")]
        {
            let mut smaj = Vec::with_capacity(3 * nrows);
            for col in [col0, col1, col2] {
                smaj.extend_from_slice(col);
            }
            let cmat = ops::CoeffMatrix::<F>::from_source_major(3, nrows, &smaj);
            let srcs: [&[u8]; 3] = [&a, &b, &c];

            let mut mw = vec![0u8; nrows * row_len];
            ops::mul_into_matrix_with::<F>(&mut mw, row_len, &cmat, &srcs);
            assert_eq!(mw, mat_into);

            let mut maw = d.repeat(nrows);
            ops::mul_add_matrix_with::<F>(&mut maw, row_len, &cmat, &srcs);
            assert_eq!(maw, mat_add);

            let mut mat_at_w = vec![sentinel; cursor];
            ops::mul_into_matrix_at_with::<F>(&mut mat_at_w, row_len, &starts, &cmat, &srcs);
            assert_eq!(mat_at_w, mat_at);

            let mut mat_add_at_w = vec![sentinel; cursor];
            for &st in &starts {
                mat_add_at_w[st..st + row_len].copy_from_slice(&d);
            }
            ops::mul_add_matrix_at_with::<F>(&mut mat_add_at_w, row_len, &starts, &cmat, &srcs);
            for (r, &st) in starts.iter().enumerate() {
                assert_eq!(
                    &mat_add_at_w[st..st + row_len],
                    &mat_add[r * row_len..(r + 1) * row_len]
                );
            }
        }
    }
}

fn verify_scatter_gather_and_matrix<F: FieldBuffer>() {
    let samples = sample_elems::<F>(37);
    verify_scatter_gather_and_matrix_for_len::<F>(&samples, 135);
    verify_scatter_gather_and_matrix_for_len::<F>(&samples, 280);
}

fn verify_butterfly_rows<F: FieldBuffer>() {
    let samples = sample_elems::<F>(31);
    let tw_bank: Vec<Elem<F>> = (0..16)
        .map(|i| match i {
            0 => Elem::<F>::ZERO,
            1 => Elem::<F>::ONE,
            2 => -Elem::<F>::ONE,
            k => samples[(k * 3 + 2) % samples.len()],
        })
        .collect();
    let row_elems = [
        1usize,
        3,
        16usize.div_ceil(F::BYTES),
        33usize.div_ceil(F::BYTES),
        65usize.div_ceil(F::BYTES),
    ];
    for &nrows in &[0usize, 1, 2, 3, 7, 16] {
        for &lanes_per_row in &row_elems {
            let row_len = lanes_per_row * F::BYTES;
            let total = nrows * lanes_per_row;
            let lo_e: Vec<_> = (0..total)
                .map(|i| samples[(i * 3 + 1) % samples.len()])
                .collect();
            let hi_e: Vec<_> = (0..total)
                .map(|i| samples[(i * 5 + 2) % samples.len()])
                .collect();
            let tws = &tw_bank[..nrows];

            let (mut lo_dit, mut hi_dit) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
            ops::butterfly_dit_assign_rows::<F>(&mut lo_dit, &mut hi_dit, row_len, tws);

            let (mut lo_dif, mut hi_dif) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
            ops::butterfly_dif_assign_rows::<F>(&mut lo_dif, &mut hi_dif, row_len, tws);

            #[cfg(feature = "alloc")]
            {
                let tw_prep = ops::CoeffVec::<F>::new(tws);

                let (mut lo_dit_w, mut hi_dit_w) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
                ops::butterfly_dit_assign_rows_with::<F>(
                    &mut lo_dit_w,
                    &mut hi_dit_w,
                    row_len,
                    tw_prep.as_ref(),
                );
                assert_eq!((&lo_dit_w, &hi_dit_w), (&lo_dit, &hi_dit));

                let (mut lo_dif_w, mut hi_dif_w) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
                ops::butterfly_dif_assign_rows_with::<F>(
                    &mut lo_dif_w,
                    &mut hi_dif_w,
                    row_len,
                    tw_prep.as_ref(),
                );
                assert_eq!((&lo_dif_w, &hi_dif_w), (&lo_dif, &hi_dif));
            }

            for (r, &w) in tws.iter().enumerate() {
                let er = r * lanes_per_row..(r + 1) * lanes_per_row;
                let br = r * row_len..(r + 1) * row_len;
                let exp_lo_dit: Vec<_> = lo_e[er.clone()]
                    .iter()
                    .zip(&hi_e[er.clone()])
                    .map(|(&a, &b)| a + w * b)
                    .collect();
                let exp_hi_dit: Vec<_> = lo_e[er.clone()]
                    .iter()
                    .zip(&hi_e[er.clone()])
                    .map(|(&a, &b)| a - w * b)
                    .collect();
                assert_eq!(unpack_elems::<F>(&lo_dit[br.clone()]), exp_lo_dit);
                assert_eq!(unpack_elems::<F>(&hi_dit[br.clone()]), exp_hi_dit);
                assert_lanes_canonical::<F>(&lo_dit[br.clone()], "dit_rows lo");
                assert_lanes_canonical::<F>(&hi_dit[br.clone()], "dit_rows hi");

                let exp_lo_dif: Vec<_> = lo_e[er.clone()]
                    .iter()
                    .zip(&hi_e[er.clone()])
                    .map(|(&a, &b)| a + b)
                    .collect();
                let exp_hi_dif: Vec<_> = lo_e[er.clone()]
                    .iter()
                    .zip(&hi_e[er])
                    .map(|(&a, &b)| w * (a - b))
                    .collect();
                assert_eq!(unpack_elems::<F>(&lo_dif[br.clone()]), exp_lo_dif);
                assert_eq!(unpack_elems::<F>(&hi_dif[br.clone()]), exp_hi_dif);
                assert_lanes_canonical::<F>(&lo_dif[br.clone()], "dif_rows lo");
                assert_lanes_canonical::<F>(&hi_dif[br], "dif_rows hi");
            }
        }
    }
}

fn verify_additive_sweep<F: BinaryField + FieldBuffer>() {
    let samples = sample_elems::<F>(19);
    let tws = [Elem::<F>::ZERO, Elem::<F>::ONE, samples[4 % samples.len()]];
    for &n in &[
        0usize,
        1,
        7,
        17,
        33usize.div_ceil(F::BYTES),
        65usize.div_ceil(F::BYTES),
        129usize.div_ceil(F::BYTES),
    ] {
        let a_e: Vec<_> = (0..n)
            .map(|i| samples[(i * 3 + 1) % samples.len()])
            .collect();
        let b_e: Vec<_> = (0..n)
            .map(|i| samples[(i * 7 + 2) % samples.len()])
            .collect();
        let a_b = pack_elems::<F>(&a_e);
        let b_b = pack_elems::<F>(&b_e);
        for &tw in &tws {
            let prep = ops::Coeff::<F>::new(tw);
            let (mut lo, mut hi) = (a_b.clone(), b_b.clone());
            ops::butterfly_additive_forward_assign::<F>(&mut lo, &mut hi, tw);
            let exp_lo: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + tw * b).collect();
            let exp_hi: Vec<_> = exp_lo.iter().zip(&b_e).map(|(&u, &b)| u + b).collect();
            assert_eq!(unpack_elems::<F>(&lo), exp_lo);
            assert_eq!(unpack_elems::<F>(&hi), exp_hi);
            assert_lanes_canonical::<F>(&lo, "add_fwd lo");
            assert_lanes_canonical::<F>(&hi, "add_fwd hi");

            let (mut lo_w, mut hi_w) = (a_b.clone(), b_b.clone());
            ops::butterfly_additive_forward_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
            assert_eq!((&lo_w, &hi_w), (&lo, &hi));

            ops::butterfly_additive_inverse_assign::<F>(&mut lo, &mut hi, tw);
            assert_eq!(unpack_elems::<F>(&lo), a_e);
            assert_eq!(unpack_elems::<F>(&hi), b_e);
            assert_lanes_canonical::<F>(&lo, "add_inv lo");
            assert_lanes_canonical::<F>(&hi, "add_inv hi");

            ops::butterfly_additive_inverse_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
            assert_eq!((&lo_w, &hi_w), (&a_b, &b_b));
        }
    }
}

fn verify_full_field<F: FieldBuffer>() {
    verify_length_sweep_and_unaligned::<F>();
    verify_scatter_gather_and_matrix::<F>();
    verify_butterfly_rows::<F>();
}

#[test]
fn sve2_ops_and_butterflies_prime_and_fold_vectors() {
    verify_full_field::<Mersenne31>();
    verify_full_field::<MyM31>();
    verify_full_field::<Goldilocks>();
    verify_full_field::<MyGoldilocks>();
    verify_full_field::<QuadMersenne31>();
    verify_full_field::<MyQm31>();
    verify_full_field::<P127>();
    verify_full_field::<P65537>();
}

#[test]
fn sve2_ops_and_butterflies_binary_and_extension_vectors() {
    verify_full_field::<Aes8>();
    verify_full_field::<MyAes8>();
    verify_full_field::<Rs8>();
    verify_full_field::<MyRs8>();
    verify_full_field::<Rijndael16>();
    verify_full_field::<MyRij16>();
    verify_full_field::<Rijndael32>();
    verify_full_field::<Rijndael64>();
    verify_full_field::<FanPaar2>();
    verify_full_field::<FanPaar4>();
    verify_full_field::<FanPaar8>();
    verify_full_field::<FanPaar16>();
    verify_full_field::<FanPaar32>();
    verify_full_field::<FanPaar64>();
    verify_full_field::<Poly5>();
    verify_full_field::<Poly12>();
    verify_full_field::<Poly16>();
    verify_full_field::<Poly17>();
    verify_full_field::<Poly24>();
    verify_full_field::<Poly32>();
    verify_full_field::<Poly48>();
    verify_full_field::<Poly64>();
    verify_full_field::<Norm4>();
    verify_full_field::<Cant4>();
    verify_full_field::<Norm8>();
    verify_full_field::<Cant8>();
    verify_full_field::<ExtPoly5Pack2>();
    verify_full_field::<ExtPoly5Comp2>();
    verify_full_field::<Gf1Comp17>();
    verify_full_field::<Gf1Comp24>();

    verify_additive_sweep::<Aes8>();
    verify_additive_sweep::<MyAes8>();
    verify_additive_sweep::<Rs8>();
    verify_additive_sweep::<Rijndael16>();
    verify_additive_sweep::<MyRij16>();
    verify_additive_sweep::<Rijndael32>();
    verify_additive_sweep::<Rijndael64>();
    verify_additive_sweep::<FanPaar2>();
    verify_additive_sweep::<FanPaar4>();
    verify_additive_sweep::<FanPaar8>();
    verify_additive_sweep::<FanPaar16>();
    verify_additive_sweep::<FanPaar32>();
    verify_additive_sweep::<FanPaar64>();
    verify_additive_sweep::<Poly5>();
    verify_additive_sweep::<Poly12>();
    verify_additive_sweep::<Poly16>();
    verify_additive_sweep::<Poly17>();
    verify_additive_sweep::<Poly24>();
    verify_additive_sweep::<Poly32>();
    verify_additive_sweep::<Poly48>();
    verify_additive_sweep::<Poly64>();
    verify_additive_sweep::<Norm4>();
    verify_additive_sweep::<Cant4>();
    verify_additive_sweep::<Norm8>();
    verify_additive_sweep::<Cant8>();
}

// ---------------------------------------------------------------------------
// Non-canonical prime/QM31 aliases & single-pass butterfly checks
// ---------------------------------------------------------------------------

fn verify_prime_aliases<F, R>(
    raw_aliases: &[R],
    twiddles: &[Elem<F>],
    dec: impl Fn(R) -> Elem<F>,
    to_le: impl Fn(R) -> Vec<u8>,
) where
    F: FieldBuffer,
    R: Copy,
{
    let n = 135usize.div_ceil(F::BYTES).max(17);
    let a_raw: Vec<u8> = (0..n)
        .flat_map(|i| to_le(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let b_raw: Vec<u8> = (0..n)
        .flat_map(|i| to_le(raw_aliases[(i * 3 + 1) % raw_aliases.len()]))
        .collect();
    let a_e: Vec<_> = (0..n)
        .map(|i| dec(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let b_e: Vec<_> = (0..n)
        .map(|i| dec(raw_aliases[(i * 3 + 1) % raw_aliases.len()]))
        .collect();

    let mut can = a_raw.clone();
    ops::canonicalize_assign::<F>(&mut can);
    assert_eq!(can, pack_elems::<F>(&a_e));
    assert!(ops::is_equal::<F>(&a_raw, &can));

    // Unit-overwrite scatter & single-term unit-overwrite gather preserve raw
    // non-canonical source bytes, matching scalar/NEON `mul_row` semantics.
    {
        let unit_scatter = [Elem::<F>::ZERO, Elem::<F>::ONE];
        let mut s_rows = vec![0xA5u8; 2 * a_raw.len()];
        ops::mul_into_scatter::<F>(&mut s_rows, a_raw.len(), &unit_scatter, &a_raw);
        assert!(s_rows[..a_raw.len()].iter().all(|&b| b == 0));
        assert_eq!(&s_rows[a_raw.len()..], a_raw.as_slice());

        let unit_gather = [Elem::<F>::ONE];
        let mut g_dst = vec![0xA5u8; a_raw.len()];
        ops::mul_into_gather::<F>(&mut g_dst, &unit_gather, &[&a_raw]);
        assert_eq!(g_dst, a_raw);
    }

    let zeros_alias: Vec<u8> = (0..n)
        .flat_map(|i| to_le(raw_aliases[if i % 2 == 0 { 0 } else { 3 }]))
        .collect();
    let zero_norm = vec![0u8; n * F::BYTES];
    assert!(ops::is_zero::<F>(&zeros_alias));
    assert!(ops::is_equal::<F>(&zeros_alias, &zero_norm));

    for &tw in twiddles {
        let prep = ops::Coeff::<F>::new(tw);
        let (mut lo, mut hi) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
        let exp_lo: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + tw * b).collect();
        let exp_hi: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a - tw * b).collect();
        assert_eq!(lo, pack_elems::<F>(&exp_lo), "aliased DIT lo");
        assert_eq!(hi, pack_elems::<F>(&exp_hi), "aliased DIT hi");

        let (mut lw, mut hw) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dit_assign_with::<F>(&mut lw, &mut hw, &prep);
        assert_eq!((&lw, &hw), (&lo, &hi));

        let (mut lo_d, mut hi_d) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dif_assign::<F>(&mut lo_d, &mut hi_d, tw);
        let exp_lod: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + b).collect();
        let exp_hid: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| tw * (a - b)).collect();
        assert_eq!(lo_d, pack_elems::<F>(&exp_lod), "aliased DIF lo");
        assert_eq!(hi_d, pack_elems::<F>(&exp_hid), "aliased DIF hi");

        let (mut ldw, mut hdw) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dif_assign_with::<F>(&mut ldw, &mut hdw, &prep);
        assert_eq!((&ldw, &hdw), (&lo_d, &hi_d));
    }

    let nrows = twiddles.len();
    let row_elems = 17usize.div_ceil(F::BYTES).max(5);
    let row_len = row_elems * F::BYTES;
    let total = nrows * row_elems;
    let lo_raw: Vec<u8> = (0..total)
        .flat_map(|i| to_le(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let hi_raw: Vec<u8> = (0..total)
        .flat_map(|i| to_le(raw_aliases[(i * 5 + 2) % raw_aliases.len()]))
        .collect();
    let lo_e: Vec<_> = (0..total)
        .map(|i| dec(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let hi_e: Vec<_> = (0..total)
        .map(|i| dec(raw_aliases[(i * 5 + 2) % raw_aliases.len()]))
        .collect();

    let (mut lr, mut hr) = (lo_raw.clone(), hi_raw.clone());
    ops::butterfly_dit_assign_rows::<F>(&mut lr, &mut hr, row_len, twiddles);
    let (mut lrf, mut hrf) = (lo_raw, hi_raw);
    ops::butterfly_dif_assign_rows::<F>(&mut lrf, &mut hrf, row_len, twiddles);
    for (r, &w) in twiddles.iter().enumerate() {
        let er = r * row_elems..(r + 1) * row_elems;
        let br = r * row_len..(r + 1) * row_len;
        let elo: Vec<_> = lo_e[er.clone()]
            .iter()
            .zip(&hi_e[er.clone()])
            .map(|(&a, &b)| a + w * b)
            .collect();
        let ehi: Vec<_> = lo_e[er.clone()]
            .iter()
            .zip(&hi_e[er.clone()])
            .map(|(&a, &b)| a - w * b)
            .collect();
        assert_eq!(lr[br.clone()], pack_elems::<F>(&elo));
        assert_eq!(hr[br.clone()], pack_elems::<F>(&ehi));

        let elof: Vec<_> = lo_e[er.clone()]
            .iter()
            .zip(&hi_e[er.clone()])
            .map(|(&a, &b)| a + b)
            .collect();
        let ehif: Vec<_> = lo_e[er.clone()]
            .iter()
            .zip(&hi_e[er])
            .map(|(&a, &b)| w * (a - b))
            .collect();
        assert_eq!(lrf[br.clone()], pack_elems::<F>(&elof));
        assert_eq!(hrf[br], pack_elems::<F>(&ehif));
    }
}

#[test]
fn sve2_aliased_prime_and_qm31_lanes_and_trivial_twiddles() {
    let m31_p = 0x7FFF_FFFFu32;
    let m31_aliases = [0u32, 1, m31_p - 1, m31_p, m31_p + 1, 0x8000_0000, u32::MAX];
    let m31_tw = [
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::ONE,
        -Elem::<Mersenne31>::ONE,
        Elem::<Mersenne31>::from_residue(2).unwrap(),
        Elem::<Mersenne31>::from_residue(123_456_789).unwrap(),
    ];
    verify_prime_aliases::<Mersenne31, u32>(
        &m31_aliases,
        &m31_tw,
        |w| Elem::<Mersenne31>::from_residue(u64::from(w) % u64::from(m31_p)).unwrap(),
        |w| w.to_le_bytes().to_vec(),
    );

    let gld_p = 0xFFFF_FFFF_0000_0001u64;
    let gld_aliases = [0u64, 1, gld_p - 1, gld_p, gld_p + 1, u64::MAX - 7, u64::MAX];
    let gld_tw = [
        Elem::<Goldilocks>::ZERO,
        Elem::<Goldilocks>::ONE,
        -Elem::<Goldilocks>::ONE,
        Elem::<Goldilocks>::from_residue(1u64 << 32).unwrap(),
        Elem::<Goldilocks>::from_residue(gld_p - (1u64 << 16)).unwrap(),
        Elem::<Goldilocks>::from_residue(0x1234_5678_9ABC_DEF0 % gld_p).unwrap(),
    ];
    verify_prime_aliases::<Goldilocks, u64>(
        &gld_aliases,
        &gld_tw,
        |w| Elem::<Goldilocks>::from_residue(w % gld_p).unwrap(),
        |w| w.to_le_bytes().to_vec(),
    );

    let qm_aliases = [
        [0u32, 0],
        [1, m31_p - 1],
        [m31_p - 1, 2],
        [m31_p, m31_p],
        [m31_p + 1, 0x8000_0000],
        [u32::MAX, m31_p + 7],
    ];
    let qm_tw = [
        Elem::<QuadMersenne31>::ZERO,
        Elem::<QuadMersenne31>::ONE,
        -Elem::<QuadMersenne31>::ONE,
        Elem::<QuadMersenne31>::from_raw([0, 1]),
        Elem::<QuadMersenne31>::from_raw([0, m31_p - 1]),
        Elem::<QuadMersenne31>::from_raw([123_456, 789_012]),
    ];
    verify_prime_aliases::<QuadMersenne31, [u32; 2]>(
        &qm_aliases,
        &qm_tw,
        |[a, b]| Elem::<QuadMersenne31>::from_raw([a % m31_p, b % m31_p]),
        |[a, b]| {
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&a.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
            v
        },
    );
}

// ---------------------------------------------------------------------------
// Masked & interior-padded binary lane isolation
// ---------------------------------------------------------------------------

fn assert_dirty_padding_ops<F: FieldBuffer>(
    dirty_fn: impl Fn(&mut [u8], usize),
    mask_check: impl Fn(&[u8]),
) {
    let samples = sample_elems::<F>(19);
    let n = 67usize.div_ceil(F::BYTES).max(19);
    let a_e: Vec<_> = (0..n)
        .map(|i| samples[(i * 3 + 1) % samples.len()])
        .collect();
    let b_e: Vec<_> = (0..n)
        .map(|i| samples[(i * 5 + 2) % samples.len()])
        .collect();
    let mut a_dirty = pack_elems::<F>(&a_e);
    let mut b_dirty = pack_elems::<F>(&b_e);
    dirty_fn(&mut a_dirty, n);
    dirty_fn(&mut b_dirty, n);

    assert_eq!(unpack_elems::<F>(&a_dirty), a_e);
    let mut can = a_dirty.clone();
    ops::canonicalize_assign::<F>(&mut can);
    assert_eq!(can, pack_elems::<F>(&a_e));
    mask_check(&can);

    let mut d_add = a_dirty.clone();
    ops::add_assign::<F>(&mut d_add, &b_dirty);
    let exp_add: Vec<_> = a_e.iter().zip(&b_e).map(|(&x, &y)| x + y).collect();
    assert_eq!(unpack_elems::<F>(&d_add), exp_add);
    assert_lanes_canonical::<F>(&d_add, "dirty add_assign");

    let mut d_sub = vec![0xFFu8; n * F::BYTES];
    ops::sub_into::<F>(&mut d_sub, &a_dirty, &b_dirty);
    assert_eq!(unpack_elems::<F>(&d_sub), exp_add);
    assert_lanes_canonical::<F>(&d_sub, "dirty sub_into");

    let coeff = samples
        .iter()
        .copied()
        .find(|&e| !e.is_zero() && !e.is_one())
        .expect("nonzero non-unit coeff");
    for &c in &[Elem::<F>::ZERO, Elem::<F>::ONE, coeff] {
        let mut dm = a_dirty.clone();
        ops::mul_assign::<F>(&mut dm, c);
        let exp_m: Vec<_> = a_e.iter().map(|&x| x * c).collect();
        assert_eq!(unpack_elems::<F>(&dm), exp_m);

        let mut dma = b_dirty.clone();
        ops::mul_add::<F>(&mut dma, c, &a_dirty);
        let exp_ma: Vec<_> = b_e.iter().zip(&a_e).map(|(&y, &x)| y + c * x).collect();
        assert_eq!(unpack_elems::<F>(&dma), exp_ma);

        let mut dmi = vec![0xFFu8; n * F::BYTES];
        ops::mul_into::<F>(&mut dmi, c, &a_dirty);
        assert_eq!(unpack_elems::<F>(&dmi), exp_m);

        if !c.is_zero() && !c.is_one() {
            assert_lanes_canonical::<F>(&dm, "dirty mul_assign");
            assert_lanes_canonical::<F>(&dma, "dirty mul_add");
            assert_lanes_canonical::<F>(&dmi, "dirty mul_into");
        }
    }

    let mut mel = vec![0xFFu8; n * F::BYTES];
    ops::mul_elementwise_into::<F>(&mut mel, &a_dirty, &b_dirty);
    let exp_el: Vec<_> = a_e.iter().zip(&b_e).map(|(&x, &y)| x * y).collect();
    assert_eq!(unpack_elems::<F>(&mel), exp_el);
    assert_lanes_canonical::<F>(&mel, "dirty mul_elementwise_into");

    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, coeff] {
        let (mut lo, mut hi) = (a_dirty.clone(), b_dirty.clone());
        ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
        let exp_lo: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + tw * b).collect();
        let exp_hi: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a - tw * b).collect();
        assert_eq!(unpack_elems::<F>(&lo), exp_lo);
        assert_eq!(unpack_elems::<F>(&hi), exp_hi);
        assert_lanes_canonical::<F>(&lo, "dirty dit lo");
        assert_lanes_canonical::<F>(&hi, "dirty dit hi");

        let (mut lf, mut hf) = (a_dirty.clone(), b_dirty.clone());
        ops::butterfly_dif_assign::<F>(&mut lf, &mut hf, tw);
        let exp_lf: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + b).collect();
        let exp_hf: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| tw * (a - b)).collect();
        assert_eq!(unpack_elems::<F>(&lf), exp_lf);
        assert_eq!(unpack_elems::<F>(&hf), exp_hf);
        assert_lanes_canonical::<F>(&lf, "dirty dif lo");
        assert_lanes_canonical::<F>(&hf, "dirty dif hi");
    }
}

#[test]
fn sve2_masked_and_interior_padded_binary_safety() {
    let trailing_pad = |byte_idx: usize, keep_mask: u8| {
        move |buf: &mut [u8], _n: usize, stride: usize| {
            for chunk in buf.chunks_exact_mut(stride) {
                chunk[byte_idx] |= !keep_mask;
            }
        }
    };
    assert_dirty_padding_ops::<Poly5>(
        |buf, n| trailing_pad(0, 0x1F)(buf, n, 1),
        |buf| assert!(buf.iter().all(|&b| b & !0x1F == 0)),
    );
    assert_dirty_padding_ops::<Poly12>(
        |buf, n| trailing_pad(1, 0x0F)(buf, n, 2),
        |buf| assert!(buf.as_chunks::<2>().0.iter().all(|c| c[1] & !0x0F == 0)),
    );
    assert_dirty_padding_ops::<Poly17>(
        |buf, _n| {
            for c in buf.as_chunks_mut::<4>().0 {
                c[2] |= !0x01;
                c[3] = 0xFF;
            }
        },
        |buf| {
            assert!(
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|c| c[2] & !0x01 == 0 && c[3] == 0)
            )
        },
    );
    assert_dirty_padding_ops::<Poly24>(
        |buf, n| trailing_pad(3, 0x00)(buf, n, 4),
        |buf| assert!(buf.as_chunks::<4>().0.iter().all(|c| c[3] == 0)),
    );
    assert_dirty_padding_ops::<Poly48>(
        |buf, _n| {
            for c in buf.as_chunks_mut::<8>().0 {
                c[6] = 0xA5;
                c[7] = 0x5A;
            }
        },
        |buf| {
            assert!(
                buf.as_chunks::<8>()
                    .0
                    .iter()
                    .all(|c| c[6] == 0 && c[7] == 0)
            )
        },
    );
    assert_dirty_padding_ops::<Norm4>(
        |buf, n| trailing_pad(0, 0x0F)(buf, n, 1),
        |buf| assert!(buf.iter().all(|&b| b & !0x0F == 0)),
    );
    assert_dirty_padding_ops::<Cant4>(
        |buf, n| trailing_pad(0, 0x0F)(buf, n, 1),
        |buf| assert!(buf.iter().all(|&b| b & !0x0F == 0)),
    );
    assert_dirty_padding_ops::<ExtPoly5Pack2>(
        |buf, n| trailing_pad(1, 0x03)(buf, n, 2),
        |buf| assert!(buf.as_chunks::<2>().0.iter().all(|c| c[1] & !0x03 == 0)),
    );
    assert_dirty_padding_ops::<ExtPoly5Comp2>(
        |buf, _n| {
            for b in buf.iter_mut() {
                *b |= 0xE0;
            }
        },
        |buf| assert!(buf.iter().all(|&b| b & 0xE0 == 0)),
    );
    assert_dirty_padding_ops::<Gf1Comp17>(
        |buf, _n| {
            for c in buf.as_chunks_mut::<4>().0 {
                c[2] |= !0x01;
                c[3] = 0xFF;
            }
        },
        |buf| {
            assert!(
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|c| c[2] & !0x01 == 0 && c[3] == 0)
            )
        },
    );
    assert_dirty_padding_ops::<Gf1Comp24>(
        |buf, n| trailing_pad(3, 0x00)(buf, n, 4),
        |buf| assert!(buf.as_chunks::<4>().0.iter().all(|c| c[3] == 0)),
    );
}

// ---------------------------------------------------------------------------
// Direct `internals::kernel::aarch64::sve2::*` token-bearing verification
// ---------------------------------------------------------------------------

#[cfg(all(
    feature = "internals",
    feature = "sve2",
    target_arch = "aarch64",
    target_endian = "little"
))]
#[test]
fn aarch64_sve2_direct_token_kernels() {
    use fgf::internals::kernel::{
        ButterflyDir, Radix2Dir, Sve2AesToken, Sve2Token, SveToken, aarch64, butterfly, tables,
    };

    if let Some(sve_tok) = SveToken::summon() {
        let bytes = sve_tok.vector_bytes();
        eprintln!(
            "[v5_aarch64_sve2:direct] live_vl: VL={} bits ({} bytes)",
            bytes * 8,
            bytes
        );
    }

    let Some(tok) = Sve2Token::summon() else {
        eprintln!(
            "[v5_aarch64_sve2:direct] Sve2Token absent on host; skipping direct SVE2 execution"
        );
        return;
    };

    fn oracle_butterfly<F: FieldBuffer>(
        lo: &[u8],
        hi: &[u8],
        dir: ButterflyDir,
        tw: Elem<F>,
    ) -> (Vec<u8>, Vec<u8>) {
        let mut l = lo.to_vec();
        let mut h = hi.to_vec();
        match dir {
            ButterflyDir::Dit => ops::butterfly_dit_assign::<F>(&mut l, &mut h, tw),
            ButterflyDir::Dif => ops::butterfly_dif_assign::<F>(&mut l, &mut h, tw),
            ButterflyDir::AdditiveForward => {
                let ae = unpack_elems::<F>(&l);
                let be = unpack_elems::<F>(&h);
                let lo_e: Vec<_> = ae.iter().zip(&be).map(|(&a, &b)| a + tw * b).collect();
                let hi_e: Vec<_> = lo_e.iter().zip(&be).map(|(&u, &b)| u + b).collect();
                return (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
            }
            ButterflyDir::AdditiveInverse => {
                let ue = unpack_elems::<F>(&l);
                let ve = unpack_elems::<F>(&h);
                let hi_e: Vec<_> = ue.iter().zip(&ve).map(|(&u, &v)| u + v).collect();
                let lo_e: Vec<_> = ue.iter().zip(&hi_e).map(|(&u, &b)| u + tw * b).collect();
                return (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
            }
        }
        (l, h)
    }

    let all_dirs = [
        ButterflyDir::Dit,
        ButterflyDir::Dif,
        ButterflyDir::AdditiveForward,
        ButterflyDir::AdditiveInverse,
    ];

    // 1. Direct bytes XOR kernels across 0..=512 (covering VL 128/256/512 edges & unaligned slices)
    for &len in &[
        0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512,
    ] {
        let a: Vec<u8> = (0..len).map(|i| ((i * 37 + 1) & 0xFF) as u8).collect();
        let b: Vec<u8> = (0..len).map(|i| ((i * 53 + 9) & 0xFF) as u8).collect();
        let shift = (len % 7) + 1;

        let (mut d_buf, d_off) = unaligned_window(&a, shift);
        let (b_buf, b_off) = unaligned_window(&b, (shift % 7) + 1);
        aarch64::sve2::bytes::xor_sve2(
            tok,
            &mut d_buf[d_off..d_off + len],
            &b_buf[b_off..b_off + len],
        );
        let exp: Vec<u8> = a.iter().zip(&b).map(|(x, y)| x ^ y).collect();
        assert_eq!(
            &d_buf[d_off..d_off + len],
            exp.as_slice(),
            "xor_sve2 len={len}"
        );

        let (mut i_buf, i_off) = unaligned_window(&vec![0u8; len], shift);
        aarch64::sve2::bytes::xor_into_sve2(
            tok,
            &mut i_buf[i_off..i_off + len],
            &a,
            &b_buf[b_off..b_off + len],
        );
        assert_eq!(
            &i_buf[i_off..i_off + len],
            exp.as_slice(),
            "xor_into_sve2 len={len}"
        );

        let mut d_bcast = a.clone();
        let pat = [0x12u8, 0x34, 0x56, 0x78];
        aarch64::sve2::bytes::xor_broadcast_sve2(tok, &mut d_bcast, &pat);
        let exp_bc: Vec<u8> = a
            .iter()
            .enumerate()
            .map(|(i, &x)| x ^ pat[i % pat.len()])
            .collect();
        assert_eq!(d_bcast, exp_bc, "xor_broadcast_sve2 len={len}");

        let mut region = vec![0xA5u8; len * 4 + 29];
        let o0 = 3usize;
        let o1 = o0 + len + 7;
        let o2 = o1 + len + 11;
        region[o0..o0 + len].copy_from_slice(&a);
        region[o1..o1 + len].copy_from_slice(&b);
        region[o2..o2 + len].copy_from_slice(&d_bcast);
        let mut g_dst = b.clone();
        aarch64::sve2::bytes::xor_gather_sve2(
            tok,
            &region,
            &mut g_dst,
            &[
                u32::try_from(o0).unwrap(),
                u32::try_from(o1).unwrap(),
                u32::try_from(o2).unwrap(),
            ],
        );
        let exp_g: Vec<u8> = (0..len).map(|i| b[i] ^ a[i] ^ b[i] ^ d_bcast[i]).collect();
        assert_eq!(g_dst, exp_g, "xor_gather_sve2 len={len}");
    }

    // 2. Direct GF(2^8), GF(2^16), GF(2^32), GF(2^64) SVE2 kernels & butterfly wrappers
    for &len in &[16usize, 32, 64, 72, 136] {
        let a: Vec<u8> = (0..len).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
        let b: Vec<u8> = (0..len).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();

        for &c in &[0u8, 1, 0x53, 0xCA] {
            let prep = aarch64::sve2::gf8::Prepared::aes(c);
            let tw = Elem::<Aes8>::from_raw(c);

            let mut ma = a.clone();
            aarch64::sve2::gf8::mul_assign_sve2(tok, &mut ma, prep.table);
            let mut ref_ma = a.clone();
            ops::mul_assign::<Aes8>(&mut ref_ma, tw);
            assert_eq!(ma, ref_ma);

            let mut madd = b.clone();
            aarch64::sve2::gf8::mul_add_sve2(tok, &mut madd, prep.table, &a);
            let mut ref_madd = b.clone();
            ops::mul_add::<Aes8>(&mut ref_madd, tw, &a);
            assert_eq!(madd, ref_madd);

            let mut minto = vec![0u8; len];
            aarch64::sve2::gf8::mul_into_sve2(tok, &mut minto, prep.table, &a);
            assert_eq!(minto, ref_ma);

            for dir in all_dirs {
                let (el, eh) = oracle_butterfly::<Aes8>(&a, &b, dir, tw);
                let (mut lo, mut hi) = (a.clone(), b.clone());
                butterfly::gf8_assign_sve2(tok, &mut lo, &mut hi, dir, prep.table);
                assert_eq!((&lo, &hi), (&el, &eh), "gf8_assign_sve2 dir={dir:?}");
            }
        }

        let mut mel8 = vec![0u8; len];
        aarch64::sve2::gf8::mul_elementwise_sve2(tok, 0x1B, &mut mel8, &a, &b);
        let mut ref_mel8 = vec![0u8; len];
        ops::mul_elementwise_into::<Aes8>(&mut ref_mel8, &a, &b);
        assert_eq!(mel8, ref_mel8);

        let mut mela8 = a.clone();
        aarch64::sve2::gf8::mul_elementwise_assign_sve2(tok, 0x1B, &mut mela8, &b);
        assert_eq!(mela8, ref_mel8);

        // GF(2^16): Rijndael16 & FanPaar16
        for &w in &[0u16, 1, 0x1234, 0xABCD] {
            let r_tbl = tables::TowerTables::from_raw(w);
            let fp_tbl = tables::FpTowerTables::from_raw(w);

            let mut m16 = a.clone();
            aarch64::sve2::binary::mul_assign_gf16_sve2(tok, &mut m16, &r_tbl);
            let mut ref_m16 = a.clone();
            ops::mul_assign::<Rijndael16>(&mut ref_m16, Elem::<Rijndael16>::from_raw(w));
            assert_eq!(m16, ref_m16);

            let mut mf16 = a.clone();
            aarch64::sve2::binary::mul_assign_gf16_sve2(tok, &mut mf16, &fp_tbl);
            let mut ref_mf16 = a.clone();
            ops::mul_assign::<FanPaar16>(&mut ref_mf16, Elem::<FanPaar16>::from_raw(w));
            assert_eq!(mf16, ref_mf16);

            for dir in all_dirs {
                let (el, eh) =
                    oracle_butterfly::<Rijndael16>(&a, &b, dir, Elem::<Rijndael16>::from_raw(w));
                let (mut lo, mut hi) = (a.clone(), b.clone());
                butterfly::gf16_assign_sve2(tok, &mut lo, &mut hi, dir, &r_tbl);
                assert_eq!((&lo, &hi), (&el, &eh));

                let (el_f, eh_f) =
                    oracle_butterfly::<FanPaar16>(&a, &b, dir, Elem::<FanPaar16>::from_raw(w));
                let (mut lo_f, mut hi_f) = (a.clone(), b.clone());
                butterfly::gf16_assign_sve2(tok, &mut lo_f, &mut hi_f, dir, &fp_tbl);
                assert_eq!((&lo_f, &hi_f), (&el_f, &eh_f));
            }
        }

        // Direct GF(2^16) gather & scatter SVE2 kernels (Rijndael16 & FanPaar16)
        {
            let ws = [0u16, 1, 0x1234, 0xABCD];
            let r_tbls: Vec<_> = ws
                .iter()
                .map(|&w| tables::TowerTables::from_raw(w))
                .collect();
            let fp_tbls: Vec<_> = ws
                .iter()
                .map(|&w| tables::FpTowerTables::from_raw(w))
                .collect();
            let r_elems: Vec<_> = ws
                .iter()
                .map(|&w| Elem::<Rijndael16>::from_raw(w))
                .collect();
            let fp_elems: Vec<_> = ws.iter().map(|&w| Elem::<FanPaar16>::from_raw(w)).collect();
            let c_row: Vec<u8> = (0..len).map(|i| ((i * 41 + 3) & 0xFF) as u8).collect();
            let d_row: Vec<u8> = (0..len).map(|i| ((i * 59 + 17) & 0xFF) as u8).collect();
            let srcs: [&[u8]; 4] = [&a, &b, &c_row, &d_row];

            let mut rg_into = vec![0xA5u8; len];
            aarch64::sve2::binary::mul_into_gather_gf16_sve2(tok, &mut rg_into, &r_tbls[..], &srcs);
            let mut rg_ref = vec![0u8; len];
            ops::mul_into_gather::<Rijndael16>(&mut rg_ref, &r_elems, &srcs);
            assert_eq!(rg_into, rg_ref, "mul_into_gather_gf16_sve2 Rij16 len={len}");

            let mut rg_add = b.clone();
            aarch64::sve2::binary::mul_add_gather_gf16_sve2(tok, &mut rg_add, &r_tbls[..], &srcs);
            let mut rg_add_ref = b.clone();
            ops::mul_add_gather::<Rijndael16>(&mut rg_add_ref, &r_elems, &srcs);
            assert_eq!(
                rg_add, rg_add_ref,
                "mul_add_gather_gf16_sve2 Rij16 len={len}"
            );

            let mut rs_into = vec![0xA5u8; ws.len() * len];
            aarch64::sve2::binary::mul_scatter_gf16_sve2::<_, false>(
                tok,
                &mut rs_into,
                len,
                &r_tbls[..],
                &a,
            );
            let mut rs_ref = vec![0u8; ws.len() * len];
            ops::mul_into_scatter::<Rijndael16>(&mut rs_ref, len, &r_elems, &a);
            assert_eq!(
                rs_into, rs_ref,
                "mul_scatter_gf16_sve2(false) Rij16 len={len}"
            );

            let mut rs_add = vec![0x3Cu8; ws.len() * len];
            aarch64::sve2::binary::mul_scatter_gf16_sve2::<_, true>(
                tok,
                &mut rs_add,
                len,
                &r_tbls[..],
                &a,
            );
            let mut rs_add_ref = vec![0x3Cu8; ws.len() * len];
            ops::mul_add_scatter::<Rijndael16>(&mut rs_add_ref, len, &r_elems, &a);
            assert_eq!(
                rs_add, rs_add_ref,
                "mul_scatter_gf16_sve2(true) Rij16 len={len}"
            );

            let mut fg_into = vec![0xA5u8; len];
            aarch64::sve2::binary::mul_into_gather_gf16_sve2(
                tok,
                &mut fg_into,
                &fp_tbls[..],
                &srcs,
            );
            let mut fg_ref = vec![0u8; len];
            ops::mul_into_gather::<FanPaar16>(&mut fg_ref, &fp_elems, &srcs);
            assert_eq!(fg_into, fg_ref, "mul_into_gather_gf16_sve2 FP16 len={len}");

            let mut fg_add = b.clone();
            aarch64::sve2::binary::mul_add_gather_gf16_sve2(tok, &mut fg_add, &fp_tbls[..], &srcs);
            let mut fg_add_ref = b.clone();
            ops::mul_add_gather::<FanPaar16>(&mut fg_add_ref, &fp_elems, &srcs);
            assert_eq!(
                fg_add, fg_add_ref,
                "mul_add_gather_gf16_sve2 FP16 len={len}"
            );

            let mut fs_into = vec![0xA5u8; ws.len() * len];
            aarch64::sve2::binary::mul_scatter_gf16_sve2::<_, false>(
                tok,
                &mut fs_into,
                len,
                &fp_tbls[..],
                &a,
            );
            let mut fs_ref = vec![0u8; ws.len() * len];
            ops::mul_into_scatter::<FanPaar16>(&mut fs_ref, len, &fp_elems, &a);
            assert_eq!(
                fs_into, fs_ref,
                "mul_scatter_gf16_sve2(false) FP16 len={len}"
            );

            let mut fs_add = vec![0x3Cu8; ws.len() * len];
            aarch64::sve2::binary::mul_scatter_gf16_sve2::<_, true>(
                tok,
                &mut fs_add,
                len,
                &fp_tbls[..],
                &a,
            );
            let mut fs_add_ref = vec![0x3Cu8; ws.len() * len];
            ops::mul_add_scatter::<FanPaar16>(&mut fs_add_ref, len, &fp_elems, &a);
            assert_eq!(
                fs_add, fs_add_ref,
                "mul_scatter_gf16_sve2(true) FP16 len={len}"
            );
        }

        // GF(2^32) & GF(2^64) tower butterflies
        for &w in &[0u32, 1, 0x1234_5678] {
            for dir in all_dirs {
                let tw_r = Elem::<Rijndael32>::from_raw(w);
                let (el, eh) = oracle_butterfly::<Rijndael32>(&a, &b, dir, tw_r);
                let (mut lo, mut hi) = (a.clone(), b.clone());
                butterfly::rijndael32_assign_sve2(tok, &mut lo, &mut hi, dir, tw_r);
                assert_eq!((&lo, &hi), (&el, &eh));

                let tw_f = Elem::<FanPaar32>::from_raw(w);
                let (el, eh) = oracle_butterfly::<FanPaar32>(&a, &b, dir, tw_f);
                let (mut lo, mut hi) = (a.clone(), b.clone());
                butterfly::fan_paar32_assign_sve2(tok, &mut lo, &mut hi, dir, tw_f);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
        }
        for &w in &[0u64, 1, 0x0123_4567_89AB_CDEF] {
            for dir in all_dirs {
                let tw_r = Elem::<Rijndael64>::from_raw(w);
                let (el, eh) = oracle_butterfly::<Rijndael64>(&a, &b, dir, tw_r);
                let (mut lo, mut hi) = (a.clone(), b.clone());
                butterfly::rijndael64_assign_sve2(tok, &mut lo, &mut hi, dir, tw_r);
                assert_eq!((&lo, &hi), (&el, &eh));

                let tw_f = Elem::<FanPaar64>::from_raw(w);
                let (el, eh) = oracle_butterfly::<FanPaar64>(&a, &b, dir, tw_f);
                let (mut lo, mut hi) = (a.clone(), b.clone());
                butterfly::fan_paar64_assign_sve2(tok, &mut lo, &mut hi, dir, tw_f);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
        }
    }

    // Batched row butterflies for GF(2^8), GF(2^16), GF(2^32), GF(2^64)
    {
        let row_len = 72usize;
        let n_rows = 3usize;
        let a: Vec<u8> = (0..row_len * n_rows)
            .map(|i| ((i * 17 + 3) & 0xFF) as u8)
            .collect();
        let b: Vec<u8> = (0..row_len * n_rows)
            .map(|i| ((i * 23 + 7) & 0xFF) as u8)
            .collect();

        let gf8_tw = [0u8, 1, 0x53];
        let gf8_tw_e: Vec<_> = gf8_tw.iter().map(|&w| Elem::<Aes8>::from_raw(w)).collect();
        let (mut l8, mut h8) = (a.clone(), b.clone());
        butterfly::gf8_rows_sve2(
            tok,
            &mut l8,
            &mut h8,
            row_len,
            n_rows,
            Radix2Dir::Dit,
            |r| *aarch64::sve2::gf8::Prepared::aes(gf8_tw[r]).table,
        );
        let (mut l8_ref, mut h8_ref) = (a.clone(), b.clone());
        ops::butterfly_dit_assign_rows::<Aes8>(&mut l8_ref, &mut h8_ref, row_len, &gf8_tw_e);
        assert_eq!((&l8, &h8), (&l8_ref, &h8_ref));

        let gf16_tw = [0u16, 1, 0x1234];
        let gf16_tw_e: Vec<_> = gf16_tw
            .iter()
            .map(|&w| Elem::<Rijndael16>::from_raw(w))
            .collect();
        let (mut l16, mut h16) = (a.clone(), b.clone());
        butterfly::gf16_rows_sve2(
            tok,
            &mut l16,
            &mut h16,
            row_len,
            n_rows,
            Radix2Dir::Dif,
            |r| tables::TowerTables::from_raw(gf16_tw[r]),
        );
        let (mut l16_ref, mut h16_ref) = (a.clone(), b.clone());
        ops::butterfly_dif_assign_rows::<Rijndael16>(
            &mut l16_ref,
            &mut h16_ref,
            row_len,
            &gf16_tw_e,
        );
        assert_eq!((&l16, &h16), (&l16_ref, &h16_ref));

        let r32_tw = [0u32, 1, 0x1234_5678];
        let r32_tw_e: Vec<_> = r32_tw
            .iter()
            .map(|&w| Elem::<Rijndael32>::from_raw(w))
            .collect();
        let (mut l32, mut h32) = (a.clone(), b.clone());
        butterfly::rijndael32_rows_sve2(
            tok,
            &mut l32,
            &mut h32,
            row_len,
            n_rows,
            Radix2Dir::Dit,
            |r| r32_tw_e[r],
        );
        let (mut l32_ref, mut h32_ref) = (a.clone(), b.clone());
        ops::butterfly_dit_assign_rows::<Rijndael32>(
            &mut l32_ref,
            &mut h32_ref,
            row_len,
            &r32_tw_e,
        );
        assert_eq!((&l32, &h32), (&l32_ref, &h32_ref));

        let fp64_tw = [0u64, 1, 0x0123_4567_89AB_CDEF];
        let fp64_tw_e: Vec<_> = fp64_tw
            .iter()
            .map(|&w| Elem::<FanPaar64>::from_raw(w))
            .collect();
        let (mut l64, mut h64) = (a.clone(), b.clone());
        butterfly::fan_paar64_rows_sve2(
            tok,
            &mut l64,
            &mut h64,
            row_len,
            n_rows,
            Radix2Dir::Dif,
            |r| fp64_tw_e[r],
        );
        let (mut l64_ref, mut h64_ref) = (a, b);
        ops::butterfly_dif_assign_rows::<FanPaar64>(
            &mut l64_ref,
            &mut h64_ref,
            row_len,
            &fp64_tw_e,
        );
        assert_eq!((&l64, &h64), (&l64_ref, &h64_ref));
    }

    // 3. Direct Mersenne31, Goldilocks, QuadMersenne31 SVE2 kernels & aliases
    let m31_p = 0x7FFF_FFFFu32;
    let m31_a: Vec<u8> = [0u32, 1, m31_p, m31_p + 1, u32::MAX, 42, 777, 123_456]
        .into_iter()
        .cycle()
        .take(36)
        .flat_map(u32::to_le_bytes)
        .collect();
    let m31_b: Vec<u8> = [m31_p - 1, m31_p, 2, 0x8000_0005, 9, 888, 111, u32::MAX]
        .into_iter()
        .cycle()
        .take(36)
        .flat_map(u32::to_le_bytes)
        .collect();
    for &w in &[0u32, 1, m31_p - 1, 987_654_321] {
        let tw = Elem::<Mersenne31>::from_residue(u64::from(w)).unwrap();
        for dir in all_dirs {
            let (el, eh) = oracle_butterfly::<Mersenne31>(&m31_a, &m31_b, dir, tw);
            let (mut lo, mut hi) = (m31_a.clone(), m31_b.clone());
            butterfly::mersenne31_assign_sve2(tok, &mut lo, &mut hi, dir, w);
            assert_eq!((&lo, &hi), (&el, &eh), "m31 direct sve2 bfly dir={dir:?}");
        }
    }
    let m31_row_tw = [0u32, 1, m31_p - 1, 42];
    let (mut lr, mut hr) = (m31_a.clone(), m31_b.clone());
    butterfly::mersenne31_rows_sve2(tok, &mut lr, &mut hr, 36, 4, Radix2Dir::Dit, |r| {
        m31_row_tw[r]
    });
    let (mut lr_ref, mut hr_ref) = (m31_a.clone(), m31_b.clone());
    let m31_tw_e: Vec<_> = m31_row_tw
        .iter()
        .map(|&w| Elem::<Mersenne31>::from_residue(u64::from(w)).unwrap())
        .collect();
    ops::butterfly_dit_assign_rows::<Mersenne31>(&mut lr_ref, &mut hr_ref, 36, &m31_tw_e);
    assert_eq!((&lr, &hr), (&lr_ref, &hr_ref));

    let gld_p = 0xFFFF_FFFF_0000_0001u64;
    let gld_a: Vec<u8> = [0u64, 1, gld_p, gld_p + 1, u64::MAX, 1u64 << 32]
        .into_iter()
        .cycle()
        .take(24)
        .flat_map(u64::to_le_bytes)
        .collect();
    let gld_b: Vec<u8> = [gld_p - 1, gld_p, 2, u64::MAX - 9, 1u64 << 48, 999]
        .into_iter()
        .cycle()
        .take(24)
        .flat_map(u64::to_le_bytes)
        .collect();
    for &w in &[
        0u64,
        1,
        gld_p - 1,
        1u64 << 32,
        gld_p - (1u64 << 16),
        0x1234_5678_9ABC_DEF0 % gld_p,
    ] {
        let tw = Elem::<Goldilocks>::from_residue(w).unwrap();
        for dir in all_dirs {
            let (el, eh) = oracle_butterfly::<Goldilocks>(&gld_a, &gld_b, dir, tw);
            let (mut lo, mut hi) = (gld_a.clone(), gld_b.clone());
            butterfly::goldilocks_assign_sve2(tok, &mut lo, &mut hi, dir, w);
            assert_eq!((&lo, &hi), (&el, &eh), "goldilocks direct sve2 bfly");
        }
    }
    let gld_row_tw = [0u64, 1, gld_p - 1];
    let (mut glr, mut ghr) = (gld_a.clone(), gld_b.clone());
    butterfly::goldilocks_rows_sve2(tok, &mut glr, &mut ghr, 64, 3, Radix2Dir::Dif, |r| {
        gld_row_tw[r]
    });
    let (mut glr_ref, mut ghr_ref) = (gld_a, gld_b);
    let gld_tw_e: Vec<_> = gld_row_tw
        .iter()
        .map(|&w| Elem::<Goldilocks>::from_residue(w).unwrap())
        .collect();
    ops::butterfly_dif_assign_rows::<Goldilocks>(&mut glr_ref, &mut ghr_ref, 64, &gld_tw_e);
    assert_eq!((&glr, &ghr), (&glr_ref, &ghr_ref));

    // QuadMersenne31 direct SVE2 (0, 1, -1, +i, -i, generic)
    let qm_a = m31_a[..96].to_vec();
    let qm_b = m31_b[..96].to_vec();
    for &w in &[
        [0u32, 0],
        [1, 0],
        [m31_p - 1, 0],
        [0, 1],
        [0, m31_p - 1],
        [1234, 5678],
    ] {
        let tw = Elem::<QuadMersenne31>::from_raw(w);
        for dir in all_dirs {
            let (el, eh) = oracle_butterfly::<QuadMersenne31>(&qm_a, &qm_b, dir, tw);
            let (mut lo, mut hi) = (qm_a.clone(), qm_b.clone());
            butterfly::quad_mersenne31_assign_sve2(tok, &mut lo, &mut hi, dir, w);
            assert_eq!((&lo, &hi), (&el, &eh), "qm31 direct sve2 bfly dir={dir:?}");
        }
    }
    let qm_row_tw = [[0u32, 0], [1, 0], [0, 1], [0, m31_p - 1]];
    let (mut qlr, mut qhr) = (qm_a.clone(), qm_b.clone());
    butterfly::quad_mersenne31_rows_sve2(tok, &mut qlr, &mut qhr, 24, 4, Radix2Dir::Dit, |r| {
        qm_row_tw[r]
    });
    let qm_tw_e: Vec<_> = qm_row_tw
        .iter()
        .map(|&w| Elem::<QuadMersenne31>::from_raw(w))
        .collect();
    let (mut qlr_ref, mut qhr_ref) = (qm_a, qm_b);
    ops::butterfly_dit_assign_rows::<QuadMersenne31>(&mut qlr_ref, &mut qhr_ref, 24, &qm_tw_e);
    assert_eq!((&qlr, &qhr), (&qlr_ref, &qhr_ref));

    // 4. Direct SVE2-AES `svpmull{b,t}` / `svpmull{b,t}_pair_u64` PolyBarrett kernels
    if let Some(aes_tok) = Sve2AesToken::summon() {
        let b12 = aarch64::sve2::binary::PolyBarrett::new(12, 0x1053);
        let p12_a: Vec<u8> = [0x0123u16, 0x0FFF, 0xF123, 0x0001]
            .into_iter()
            .cycle()
            .take(36)
            .flat_map(u16::to_le_bytes)
            .collect();
        let p12_b: Vec<u8> = [0x0ABC, 0xA001, 0x0456, 0x0000]
            .into_iter()
            .cycle()
            .take(36)
            .flat_map(u16::to_le_bytes)
            .collect();
        for &w in &[0u64, 1, 0x05A3] {
            let tw = Elem::<Poly12>::from_raw(u16::try_from(w).unwrap());
            for dir in all_dirs {
                let (el, eh) = oracle_butterfly::<Poly12>(&p12_a, &p12_b, dir, tw);
                let (mut lo, mut hi) = (p12_a.clone(), p12_b.clone());
                butterfly::poly_assign_sve2_aes::<2>(aes_tok, &mut lo, &mut hi, dir, w, &b12);
                assert_eq!((&lo, &hi), (&el, &eh), "poly12 sve2-aes dir={dir:?}");
            }
        }

        let b24 = aarch64::sve2::binary::PolyBarrett::new(24, 0x100_001B);
        let p24_a: Vec<u8> = [0x0012_3456u32, 0xFFAB_CDEF, 0x0000_0001]
            .into_iter()
            .cycle()
            .take(18)
            .flat_map(u32::to_le_bytes)
            .collect();
        let p24_b: Vec<u8> = [0x00FE_DCBA, 0xA55A_0011, 0x0000_0000]
            .into_iter()
            .cycle()
            .take(18)
            .flat_map(u32::to_le_bytes)
            .collect();
        let p24_tw = [0u64, 1, 0x0099_1122];
        let (mut l24, mut h24) = (p24_a.clone(), p24_b.clone());
        butterfly::poly_rows_sve2_aes::<4>(
            aes_tok,
            &mut l24,
            &mut h24,
            24,
            3,
            Radix2Dir::Dit,
            |r| p24_tw[r],
            &b24,
        );
        let p24_tw_e: Vec<_> = p24_tw
            .iter()
            .map(|&w| Elem::<Poly24>::from_raw(u32::try_from(w).unwrap()))
            .collect();
        let (mut l24_ref, mut h24_ref) = (p24_a, p24_b);
        ops::butterfly_dit_assign_rows::<Poly24>(&mut l24_ref, &mut h24_ref, 24, &p24_tw_e);
        assert_eq!((&l24, &h24), (&l24_ref, &h24_ref));

        let b48 = aarch64::sve2::binary::PolyBarrett::new(48, 0x1_0000_0000_002D);
        let mut ma48 = vec![0u8; 80];
        for (i, c) in ma48.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let v = (0xABCD_EF01_2345u64.wrapping_mul(i as u64 + 1)) | (0xFFu64 << 56);
            c.copy_from_slice(&v.to_le_bytes());
        }
        let mut ma48_ref = ma48.clone();
        let c48 = 0x1234_5678_9ABCu64;
        aarch64::sve2::binary::mul_assign_poly_sve2_aes::<8>(aes_tok, &mut ma48, c48, &b48);
        ops::mul_assign::<Poly48>(&mut ma48_ref, Elem::<Poly48>::from_raw(c48));
        assert_eq!(ma48, ma48_ref);

        let b64 = aarch64::sve2::binary::PolyBarrett::new(64, 0x1_0000_0000_0000_001B);
        let p64_a: Vec<u8> = (0..12usize)
            .flat_map(|i| (0x1357_9BDF_0246_8ACEu64.wrapping_mul(i as u64 + 1)).to_le_bytes())
            .collect();
        let p64_b: Vec<u8> = (0..12usize)
            .flat_map(|i| {
                (0xFEDC_BA98_7654_3210u64 ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .to_le_bytes()
            })
            .collect();
        for &w in &[0u64, 1, 0x8000_0000_0000_001Bu64] {
            let tw = Elem::<Poly64>::from_raw(w);
            for dir in all_dirs {
                let (el, eh) = oracle_butterfly::<Poly64>(&p64_a, &p64_b, dir, tw);
                let (mut lo, mut hi) = (p64_a.clone(), p64_b.clone());
                butterfly::poly_assign_sve2_aes::<8>(aes_tok, &mut lo, &mut hi, dir, w, &b64);
                assert_eq!((&lo, &hi), (&el, &eh), "poly64 sve2-aes dir={dir:?}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Structural classification, backend reporting, and `SIMD_BACKEND` downgrades
// ---------------------------------------------------------------------------

#[test]
fn sve2_equal_presentation_user_fields_route_identically() {
    assert_eq!(backend_for::<MyM31>(), backend_for::<Mersenne31>());
    assert_eq!(backend_for::<MyGoldilocks>(), backend_for::<Goldilocks>());
    assert_eq!(backend_for::<MyAes8>(), backend_for::<Aes8>());
    assert_eq!(backend_for::<MyRs8>(), backend_for::<Rs8>());
    assert_eq!(backend_for::<MyQm31>(), backend_for::<QuadMersenne31>());
    assert_eq!(backend_for::<MyRij16>(), backend_for::<Rijndael16>());
}

#[cfg(all(
    feature = "std",
    feature = "sve2",
    target_arch = "aarch64",
    target_endian = "little"
))]
fn assert_sve2_serving_tiers_for_current_process(label: &str) {
    use fgf::{Backend, backend};
    let resolved = backend();
    #[cfg(feature = "internals")]
    if let Some(sve_tok) = fgf::internals::kernel::SveToken::summon() {
        let bytes = sve_tok.vector_bytes();
        eprintln!(
            "[v5_aarch64_sve2:{label}] live_vl: VL={} bits ({} bytes)",
            bytes * 8,
            bytes
        );
    }
    eprintln!(
        "[v5_aarch64_sve2:{label}] backend={resolved:?} m31={:?} gld={:?} qm31={:?} aes8={:?} poly12={:?} poly64={:?} norm8={:?} rij16={:?} fp32={:?} fp2={:?} p127={:?}",
        backend_for::<Mersenne31>(),
        backend_for::<Goldilocks>(),
        backend_for::<QuadMersenne31>(),
        backend_for::<Aes8>(),
        backend_for::<Poly12>(),
        backend_for::<Poly64>(),
        backend_for::<Norm8>(),
        backend_for::<Rijndael16>(),
        backend_for::<FanPaar32>(),
        backend_for::<FanPaar2>(),
        backend_for::<P127>(),
    );

    let simd_families = [
        backend_for::<Mersenne31>(),
        backend_for::<MyM31>(),
        backend_for::<Goldilocks>(),
        backend_for::<MyGoldilocks>(),
        backend_for::<QuadMersenne31>(),
        backend_for::<MyQm31>(),
        backend_for::<Aes8>(),
        backend_for::<MyAes8>(),
        backend_for::<Rs8>(),
        backend_for::<MyRs8>(),
        backend_for::<Poly5>(),
        backend_for::<Norm4>(),
        backend_for::<Cant4>(),
        backend_for::<Norm8>(),
        backend_for::<Cant8>(),
        backend_for::<FanPaar8>(),
        backend_for::<Rijndael16>(),
        backend_for::<MyRij16>(),
        backend_for::<FanPaar16>(),
        backend_for::<Rijndael32>(),
        backend_for::<FanPaar32>(),
        backend_for::<Rijndael64>(),
        backend_for::<FanPaar64>(),
    ];
    for b in simd_families {
        assert_eq!(b, resolved, "SIMD-served field mismatch under {label}");
    }

    // Wide flat polynomials execute exclusively on AES tiers (`Sve2Aes` / `NeonAes`);
    // plain `Sve2` and `Neon` never synthesize `Sve2Aes`/`NeonAes` and keep them on `Scalar`.
    let expected_wide_poly = match resolved {
        Backend::Sve2Aes => Backend::Sve2Aes,
        Backend::NeonAes => Backend::NeonAes,
        _ => Backend::Scalar,
    };
    assert_eq!(backend_for::<Poly12>(), expected_wide_poly);
    assert_eq!(backend_for::<Poly16>(), expected_wide_poly);
    assert_eq!(backend_for::<Poly17>(), expected_wide_poly);
    assert_eq!(backend_for::<Poly24>(), expected_wide_poly);
    assert_eq!(backend_for::<Poly32>(), expected_wide_poly);
    assert_eq!(backend_for::<Poly48>(), expected_wide_poly);
    assert_eq!(backend_for::<Poly64>(), expected_wide_poly);

    // Non-SIMD / fallback families always stay on Scalar.
    assert_eq!(backend_for::<FanPaar2>(), Backend::Scalar);
    assert_eq!(backend_for::<FanPaar4>(), Backend::Scalar);
    assert_eq!(backend_for::<ExtPoly5Pack2>(), Backend::Scalar);
    assert_eq!(backend_for::<P127>(), Backend::Scalar);
    assert_eq!(backend_for::<P65537>(), Backend::Scalar);
}

#[cfg(all(
    feature = "std",
    feature = "sve2",
    target_arch = "aarch64",
    target_endian = "little"
))]
fn check_expected_sve2_backend_for_env(requested: &str) {
    use fgf::{Backend, backend};

    #[cfg(feature = "internals")]
    let (has_sve2_aes, has_sve2, has_neon_aes) = {
        use fgf::internals::kernel::{NeonAesToken, SimdToken, Sve2AesToken, Sve2Token};
        (
            Sve2AesToken::summon().is_some(),
            Sve2Token::summon().is_some(),
            NeonAesToken::summon().is_some(),
        )
    };
    #[cfg(not(feature = "internals"))]
    let (has_sve2_aes, has_sve2, has_neon_aes) = (
        std::arch::is_aarch64_feature_detected!("sve2-aes"),
        std::arch::is_aarch64_feature_detected!("sve2"),
        std::arch::is_aarch64_feature_detected!("aes"),
    );

    match requested {
        "scalar" => assert_eq!(backend(), Backend::Scalar),
        "neon" => assert_eq!(backend(), Backend::Neon),
        "neon_aes" => {
            let expected = if has_neon_aes {
                Backend::NeonAes
            } else {
                Backend::Neon
            };
            assert_eq!(backend(), expected);
        }
        "sve2" => {
            let expected = if has_sve2 {
                Backend::Sve2
            } else {
                Backend::Neon
            };
            assert_eq!(backend(), expected);
        }
        "" | "sve2_aes" => {
            let expected = if has_sve2_aes {
                Backend::Sve2Aes
            } else if has_sve2 {
                Backend::Sve2
            } else if has_neon_aes {
                Backend::NeonAes
            } else {
                Backend::Neon
            };
            assert_eq!(backend(), expected);
        }
        other => panic!("unexpected requested tier {other}"),
    }
    let label = if requested.is_empty() {
        "default"
    } else {
        requested
    };
    assert_sve2_serving_tiers_for_current_process(label);
}

#[cfg(all(
    feature = "std",
    feature = "sve2",
    target_arch = "aarch64",
    target_endian = "little"
))]
#[test]
fn aarch64_sve2_backend_routing_and_downgrade_probes() {
    if std::env::var_os("FGF_UOW10_SUBPROCESS_CHECK").is_some() {
        return;
    }

    let requested = std::env::var("SIMD_BACKEND").unwrap_or_default();
    check_expected_sve2_backend_for_env(&requested);

    // On native AArch64 hosts (where the target dynamic linker is present),
    // also spawn subprocess probes for each downgrade tier cleanly. Under
    // user-mode `qemu-aarch64 -L ...`, outer QEMU invocations drive each tier.
    if requested.is_empty() && std::path::Path::new("/lib/ld-linux-aarch64.so.1").exists() {
        let exe = std::env::current_exe().expect("test executable path");
        for tier in ["scalar", "neon", "neon_aes", "sve2", "sve2_aes"] {
            let output = std::process::Command::new(&exe)
                .env("SIMD_BACKEND", tier)
                .env("FGF_UOW10_SUBPROCESS_CHECK", "1")
                .args([
                    "--exact",
                    "subprocess_aarch64_sve2_backend_tier_probe",
                    "--nocapture",
                ])
                .output()
                .expect("spawn child test");
            assert!(
                output.status.success(),
                "subprocess tier {tier} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[cfg(all(
    feature = "std",
    feature = "sve2",
    target_arch = "aarch64",
    target_endian = "little"
))]
#[test]
fn subprocess_aarch64_sve2_backend_tier_probe() {
    if std::env::var_os("FGF_UOW10_SUBPROCESS_CHECK").is_none() {
        return;
    }
    let requested = std::env::var("SIMD_BACKEND").unwrap_or_default();
    check_expected_sve2_backend_for_env(&requested);
}
