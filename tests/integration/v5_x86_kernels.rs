//! Differential verification for UOW-07: `x86_64` kernel migration,
//! `KernelDispatch` routing across equivalent user-defined fields,
//! masked-binary lane isolation, non-canonical prime lane canonicalization,
//! and register-resident single-pass butterflies across every supported tier.

use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Rijndael16,
    Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
use fgf::{Backend, backend};
use fgf::{Elem, FieldBuffer, FieldElem, Nat, backend_for, ops};

// ---------------------------------------------------------------------------
// Custom user-declared fields covering equivalent-presentation routing
// ---------------------------------------------------------------------------

fgf::field! {
    /// Custom Mersenne-31 alias: must classify identically to `Mersenne31`.
    pub MyM31 = prime(0x7FFF_FFFF, generator = 7);
    /// Custom Goldilocks alias: must classify identically to `Goldilocks`.
    pub MyGoldilocks = prime(0xFFFF_FFFF_0000_0001, generator = 7);
    /// Custom AES GF(2^8) polynomial alias: must route identically to `Aes8`.
    pub MyAes8 = binary(0x11B);
    /// Custom RS GF(2^8) polynomial alias: must route identically to `Rs8`.
    pub MyRs8 = binary(0x11D);
    /// Custom quadratic Mersenne-31 extension: must route identically to `QuadMersenne31`.
    pub MyQm31 = extension(MyM31, [1, 0]);
    /// Custom Rijndael16 tower: must route identically to `Rijndael16`.
    pub MyRij16 = extension(MyAes8, [0x20, 0x01], storage = packed);

    /// Residue prime widths across AVX2/AVX-512 thresholds.
    pub P127 = prime(127);
    pub P251 = prime(251);
    pub P65521 = prime(65521);
    pub P65537 = prime(65537);
    pub P32Gen = prime(0x7FFF_FFED);
    pub P64Gen = prime(0xFFFF_FFFF_FFFF_FFC5);

    /// Masked/non-AES binary fields that must never bypass into raw byte XOR.
    pub Poly5 = binary(0x25);
    pub Poly12 = binary(0x1053);
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));
    pub ExtPoly5Pack2 = extension(Poly5, [1, 1], storage = packed);
    pub ExtP251_2 = extension(P251, [1, 0]);
}

// ---------------------------------------------------------------------------
// Deterministic test element and packing helpers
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

/// Element counts covering every byte-width boundary from 0 through >= 131 bytes.
fn boundary_element_counts<F: FieldBuffer>() -> Vec<usize> {
    #[allow(unexpected_cfgs)]
    if cfg!(coverage) {
        let mut counts = vec![0usize, 1, 7, 16, 33, 65, 131];
        let min_elems_over_131 = 131usize.div_ceil(F::BYTES) + 1;
        if !counts.contains(&min_elems_over_131) {
            counts.push(min_elems_over_131);
        }
        counts.sort_unstable();
        return counts;
    }
    let byte_targets = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 131,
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
    // Include one oversized element count >= 131 bytes even when F::BYTES > 1.
    let min_elems_over_131 = 131usize.div_ceil(F::BYTES) + 1;
    if !counts.contains(&min_elems_over_131) {
        counts.push(min_elems_over_131);
    }
    counts.sort_unstable();
    counts
}

// ---------------------------------------------------------------------------
// Differential suite vs scalar oracle across all migrated bulk ops & boundaries
// ---------------------------------------------------------------------------

fn verify_length_sweep_ops<F: FieldBuffer>() {
    let samples = sample_elems::<F>(29);
    let counts = boundary_element_counts::<F>();
    let coeffs = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        -Elem::<F>::ONE,
        samples[3],
        samples[11],
    ];

    for &n in &counts {
        let a_elems: Vec<Elem<F>> = (0..n)
            .map(|i| samples[(i * 7 + 1) % samples.len()])
            .collect();
        let b_elems: Vec<Elem<F>> = (0..n)
            .map(|i| samples[(i * 11 + 5) % samples.len()])
            .collect();
        let c_elems: Vec<Elem<F>> = (0..n)
            .map(|i| samples[(i * 13 + 3) % samples.len()])
            .collect();
        let a_bytes = pack_elems::<F>(&a_elems);
        let b_bytes = pack_elems::<F>(&b_elems);
        let c_bytes = pack_elems::<F>(&c_elems);
        let row_len = n * F::BYTES;

        // add_assign / sub_assign / sub_into
        {
            let mut d = a_bytes.clone();
            ops::add_assign::<F>(&mut d, &b_bytes);
            let exp: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x + y).collect();
            assert_eq!(unpack_elems::<F>(&d), exp, "add_assign n={n}");
            assert_lanes_canonical::<F>(&d, "add_assign");

            ops::sub_assign::<F>(&mut d, &b_bytes);
            assert_eq!(unpack_elems::<F>(&d), a_elems, "sub_assign roundtrip n={n}");
            assert_lanes_canonical::<F>(&d, "sub_assign");

            let mut out = vec![0x5Au8; row_len];
            ops::sub_into::<F>(&mut out, &a_bytes, &b_bytes);
            let exp_sub: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x - y).collect();
            assert_eq!(unpack_elems::<F>(&out), exp_sub, "sub_into n={n}");
            assert_lanes_canonical::<F>(&out, "sub_into");
        }

        // add_assign_scalar / sub_assign_scalar
        for &sc in &[Elem::<F>::ZERO, Elem::<F>::ONE, samples[4]] {
            let mut d = a_bytes.clone();
            ops::add_assign_scalar::<F>(&mut d, sc);
            let exp: Vec<_> = a_elems.iter().map(|&x| x + sc).collect();
            assert_eq!(unpack_elems::<F>(&d), exp, "add_scalar n={n}");
            assert_lanes_canonical::<F>(&d, "add_scalar");

            ops::sub_assign_scalar::<F>(&mut d, sc);
            assert_eq!(unpack_elems::<F>(&d), a_elems, "sub_scalar n={n}");
            assert_lanes_canonical::<F>(&d, "sub_scalar");
        }

        // mul_assign / mul_into / mul_add & _with across zero, one, -1, random
        for &coeff in &coeffs {
            let exp_mul: Vec<_> = a_elems.iter().map(|&x| x * coeff).collect();
            let mut d_assign = a_bytes.clone();
            ops::mul_assign::<F>(&mut d_assign, coeff);
            assert_eq!(unpack_elems::<F>(&d_assign), exp_mul, "mul_assign n={n}");
            assert_lanes_canonical::<F>(&d_assign, "mul_assign");

            let mut d_into = vec![0xA5u8; row_len];
            ops::mul_into::<F>(&mut d_into, coeff, &a_bytes);
            assert_eq!(unpack_elems::<F>(&d_into), exp_mul, "mul_into n={n}");
            assert_lanes_canonical::<F>(&d_into, "mul_into");

            let mut d_add = b_bytes.clone();
            ops::mul_add::<F>(&mut d_add, coeff, &a_bytes);
            let exp_fma: Vec<_> = b_elems
                .iter()
                .zip(&a_elems)
                .map(|(&y, &x)| y + coeff * x)
                .collect();
            assert_eq!(unpack_elems::<F>(&d_add), exp_fma, "mul_add n={n}");
            assert_lanes_canonical::<F>(&d_add, "mul_add");

            let prep = ops::Coeff::<F>::new(coeff);
            let mut d_assign_w = a_bytes.clone();
            ops::mul_assign_with::<F>(&mut d_assign_w, &prep);
            assert_eq!(d_assign_w, d_assign, "mul_assign_with n={n}");

            let mut d_into_w = vec![0xA5u8; row_len];
            ops::mul_into_with::<F>(&mut d_into_w, &prep, &a_bytes);
            assert_eq!(d_into_w, d_into, "mul_into_with n={n}");

            let mut d_add_w = b_bytes.clone();
            ops::mul_add_with::<F>(&mut d_add_w, &prep, &a_bytes);
            assert_eq!(d_add_w, d_add, "mul_add_with n={n}");
        }

        // elementwise mul / dot_product / predicates / canonicalize
        {
            let exp_elem: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x * y).collect();
            let mut out = vec![0u8; row_len];
            ops::mul_elementwise_into::<F>(&mut out, &a_bytes, &b_bytes);
            assert_eq!(unpack_elems::<F>(&out), exp_elem, "mul_elem_into n={n}");
            assert_lanes_canonical::<F>(&out, "mul_elem_into");

            let mut acc = a_bytes.clone();
            ops::mul_elementwise_assign::<F>(&mut acc, &b_bytes);
            assert_eq!(acc, out, "mul_elem_assign n={n}");

            let exp_dot = a_elems
                .iter()
                .zip(&b_elems)
                .fold(Elem::<F>::ZERO, |acc, (&x, &y)| acc + x * y);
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

        // Radix-2 butterflies for every twiddle edge case on canonical inputs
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
            let (mut lo, mut hi) = (a_bytes.clone(), b_bytes.clone());
            ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
            assert_eq!(unpack_elems::<F>(&lo), exp_lo_dit, "dit lo n={n}");
            assert_eq!(unpack_elems::<F>(&hi), exp_hi_dit, "dit hi n={n}");
            assert_lanes_canonical::<F>(&lo, "dit lo");
            assert_lanes_canonical::<F>(&hi, "dit hi");

            let (mut lo_w, mut hi_w) = (a_bytes.clone(), b_bytes.clone());
            ops::butterfly_dit_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
            assert_eq!((&lo_w, &hi_w), (&lo, &hi));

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

            let (mut lo_dw, mut hi_dw) = (a_bytes.clone(), b_bytes.clone());
            ops::butterfly_dif_assign_with::<F>(&mut lo_dw, &mut hi_dw, &prep);
            assert_eq!((&lo_dw, &hi_dw), (&lo_d, &hi_d));
        }
    }
}

fn verify_scatter_gather_and_matrix_ops<F: FieldBuffer>() {
    let samples = sample_elems::<F>(37);
    let n = 65usize.div_ceil(F::BYTES).max(9);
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

    // Scatter across 5 rows including 0, 1, -1
    let sc_coeffs = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        -Elem::<F>::ONE,
        samples[8],
        samples[19],
    ];
    let mut sc_into = vec![0xFFu8; sc_coeffs.len() * row_len];
    ops::mul_into_scatter::<F>(&mut sc_into, row_len, &sc_coeffs, &a);
    let mut sc_add = b.repeat(sc_coeffs.len());
    ops::mul_add_scatter::<F>(&mut sc_add, row_len, &sc_coeffs, &a);
    for (r, &coeff) in sc_coeffs.iter().enumerate() {
        let rng = r * row_len..(r + 1) * row_len;
        let exp_i: Vec<_> = a_elems.iter().map(|&x| coeff * x).collect();
        let exp_a: Vec<_> = b_elems
            .iter()
            .zip(&a_elems)
            .map(|(&y, &x)| y + coeff * x)
            .collect();
        assert_eq!(unpack_elems::<F>(&sc_into[rng.clone()]), exp_i);
        assert_eq!(unpack_elems::<F>(&sc_add[rng]), exp_a);
    }

    // Gather & gather_offsets (5 sources, including a ZERO-coeff skipping case)
    let g_coeffs = [
        Elem::<F>::ONE,
        samples[7],
        Elem::<F>::ZERO,
        -Elem::<F>::ONE,
        samples[15],
    ];
    let g_srcs: [&[u8]; 5] = [&a, &b, &c, &d, &a];
    let g_elems_src = [&a_elems, &b_elems, &c_elems, &d_elems, &a_elems];
    let mut g_into = vec![0x99u8; row_len];
    ops::mul_into_gather::<F>(&mut g_into, &g_coeffs, &g_srcs);
    let exp_gi: Vec<_> = (0..n)
        .map(|i| {
            g_coeffs
                .iter()
                .zip(g_elems_src.iter())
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

    // Offset gather in a single region with unaligned element-stride gaps
    let mut region = vec![0xEEu8; row_len * 6 + F::BYTES * 4];
    let mut offsets = Vec::new();
    for (k, src) in [&a, &b, &c, &d].iter().enumerate() {
        let off = F::BYTES + k * (row_len + F::BYTES);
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

    // Contiguous and scattered matrix (`mul_into_matrix`, `mul_add_matrix`, `_at`, `_with`)
    let nrows = 5usize;
    let col0 = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        -Elem::<F>::ONE,
        samples[3],
        samples[9],
    ];
    let col1 = [
        samples[12],
        Elem::<F>::ZERO,
        samples[2],
        Elem::<F>::ONE,
        samples[14],
    ];
    let col2 = [
        samples[6],
        samples[17],
        Elem::<F>::ZERO,
        samples[21],
        samples[4],
    ];
    let terms: [(&[Elem<F>], &[u8]); 3] = [(&col0, &a), (&col1, &b), (&col2, &c)];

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

    // Scattered non-contiguous matrix rows with sentinel padding between every row
    let mut starts = Vec::with_capacity(nrows);
    let gap = F::BYTES * 2;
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
            smaj.extend_from_slice(&col);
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

        let mut mat_into_ref = vec![0u8; cmat.output_count() * row_len];
        ops::mul_into_matrix_with::<F>(&mut mat_into_ref, row_len, &cmat, &srcs);
        let mut mat_into_rows: Vec<Vec<u8>> = (0..cmat.output_count()).map(|_| d.clone()).collect();
        let mut mat_into_refs: Vec<&mut [u8]> =
            mat_into_rows.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_into_matrix_rows_with::<F>(&mut mat_into_refs, &cmat, &srcs);
        for (r, row) in mat_into_rows.iter().enumerate() {
            assert_eq!(
                row.as_slice(),
                &mat_into_ref[r * row_len..(r + 1) * row_len]
            );
        }

        let mut mat_add_rows: Vec<Vec<u8>> = (0..cmat.output_count()).map(|_| d.clone()).collect();
        let mut mat_add_refs: Vec<&mut [u8]> =
            mat_add_rows.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_add_matrix_rows_with::<F>(&mut mat_add_refs, &cmat, &srcs);
        for (r, row) in mat_add_rows.iter().enumerate() {
            assert_eq!(row.as_slice(), &mat_add[r * row_len..(r + 1) * row_len]);
        }

        let points = srcs.first().copied().unwrap_or(d.as_slice());
        let mut poly_coeffs = Vec::new();
        for chunk in srcs
            .iter()
            .copied()
            .chain(core::iter::once(d.as_slice()))
            .flat_map(|row| row.chunks_exact(F::BYTES))
            .take(11)
        {
            poly_coeffs.extend_from_slice(chunk);
        }
        let mut horner_got = vec![sentinel; points.len()];
        ops::horner_lanes_into::<F>(&mut horner_got, points, &poly_coeffs);
        let coeff_elems: Vec<fgf::Elem<F>> = poly_coeffs
            .chunks_exact(F::BYTES)
            .map(<F as fgf::FieldBuffer>::decode)
            .collect();
        let mut horner_want = vec![0u8; points.len()];
        for (slot, pt) in horner_want
            .chunks_exact_mut(F::BYTES)
            .zip(points.chunks_exact(F::BYTES))
        {
            let x = <F as fgf::FieldBuffer>::decode(pt);
            let acc = coeff_elems
                .iter()
                .rev()
                .fold(<fgf::Elem<F> as fgf::FieldElem>::ZERO, |acc, &c| {
                    acc * x + c
                });
            <F as fgf::FieldBuffer>::encode(slot, acc);
        }
        assert_eq!(horner_got, horner_want);
    }
}

fn verify_butterfly_rows_sweep<F: FieldBuffer>() {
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

            #[cfg(feature = "alloc")]
            {
                let cvec = ops::CoeffVec::<F>::new(tws);
                let (mut lo_dw, mut hi_dw) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
                ops::butterfly_dit_assign_rows_with::<F>(
                    &mut lo_dw,
                    &mut hi_dw,
                    row_len,
                    cvec.as_ref(),
                );
                assert_eq!((&lo_dw, &hi_dw), (&lo_dit, &hi_dit));

                let (mut lo_fw, mut hi_fw) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
                ops::butterfly_dif_assign_rows_with::<F>(
                    &mut lo_fw,
                    &mut hi_fw,
                    row_len,
                    cvec.as_ref(),
                );
                assert_eq!((&lo_fw, &hi_fw), (&lo_dif, &hi_dif));
            }
        }
    }
}

fn verify_additive_sweep<F: BinaryField + FieldBuffer>() {
    let samples = sample_elems::<F>(23);
    let counts = boundary_element_counts::<F>();
    let tws = [Elem::<F>::ZERO, Elem::<F>::ONE, samples[5], samples[17]];

    for &n in &counts {
        let a_e: Vec<_> = (0..n)
            .map(|i| samples[(i * 3 + 1) % samples.len()])
            .collect();
        let b_e: Vec<_> = (0..n)
            .map(|i| samples[(i * 5 + 2) % samples.len()])
            .collect();
        let a_b = pack_elems::<F>(&a_e);
        let b_b = pack_elems::<F>(&b_e);

        for &tw in &tws {
            let prep = ops::Coeff::<F>::new(tw);
            let exp_u: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + tw * b).collect();
            let exp_v: Vec<_> = exp_u.iter().zip(&b_e).map(|(&u, &b)| u + b).collect();

            let (mut lo, mut hi) = (a_b.clone(), b_b.clone());
            ops::butterfly_additive_forward_assign::<F>(&mut lo, &mut hi, tw);
            assert_eq!(unpack_elems::<F>(&lo), exp_u, "add_fwd lo n={n}");
            assert_eq!(unpack_elems::<F>(&hi), exp_v, "add_fwd hi n={n}");
            assert_lanes_canonical::<F>(&lo, "add_fwd lo");
            assert_lanes_canonical::<F>(&hi, "add_fwd hi");

            let (mut lo_w, mut hi_w) = (a_b.clone(), b_b.clone());
            ops::butterfly_additive_forward_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
            assert_eq!((&lo_w, &hi_w), (&lo, &hi));

            ops::butterfly_additive_inverse_assign::<F>(&mut lo, &mut hi, tw);
            assert_eq!(unpack_elems::<F>(&lo), a_e, "add_inv lo n={n}");
            assert_eq!(unpack_elems::<F>(&hi), b_e, "add_inv hi n={n}");
            assert_lanes_canonical::<F>(&lo, "add_inv lo");
            assert_lanes_canonical::<F>(&hi, "add_inv hi");

            ops::butterfly_additive_inverse_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
            assert_eq!((&lo_w, &hi_w), (&a_b, &b_b));
        }
    }
}

fn verify_full_field_ops_and_butterflies<F: FieldBuffer>() {
    verify_length_sweep_ops::<F>();
    verify_scatter_gather_and_matrix_ops::<F>();
    verify_butterfly_rows_sweep::<F>();
}

// ---------------------------------------------------------------------------
// Aliased prime lane canonicalization (including w == 0 overwriting `hi`)
// ---------------------------------------------------------------------------

fn verify_prime_aliases_single_and_rows<F, R>(
    raw_aliases: &[R],
    twiddles: &[Elem<F>],
    dec: impl Fn(R) -> Elem<F>,
    to_le: impl Fn(R) -> Vec<u8>,
) where
    F: FieldBuffer,
    R: Copy,
{
    let n = 65usize.div_ceil(F::BYTES).max(17);
    let a_raw: Vec<u8> = (0..n)
        .flat_map(|i| to_le(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let b_raw: Vec<u8> = (0..n)
        .flat_map(|i| to_le(raw_aliases[(i * 3 + 1) % raw_aliases.len()]))
        .collect();
    let a_elem: Vec<Elem<F>> = (0..n)
        .map(|i| dec(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let b_elem: Vec<Elem<F>> = (0..n)
        .map(|i| dec(raw_aliases[(i * 3 + 1) % raw_aliases.len()]))
        .collect();

    // Verify canonicalize_assign + is_zero + is_equal on aliased lanes
    {
        let mut can = a_raw.clone();
        ops::canonicalize_assign::<F>(&mut can);
        assert_eq!(can, pack_elems::<F>(&a_elem));
        assert!(ops::is_equal::<F>(&a_raw, &can));
    }

    // Verify DIT/DIF butterflies for every trivial and non-trivial twiddle (including w == 0!)
    for &tw in twiddles {
        let prep = ops::Coeff::<F>::new(tw);

        let (mut lo, mut hi) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
        let exp_lo = a_elem
            .iter()
            .zip(&b_elem)
            .map(|(&a, &b)| a + tw * b)
            .collect::<Vec<_>>();
        let exp_hi = a_elem
            .iter()
            .zip(&b_elem)
            .map(|(&a, &b)| a - tw * b)
            .collect::<Vec<_>>();
        assert_eq!(lo, pack_elems::<F>(&exp_lo), "aliased DIT lo");
        assert_eq!(
            hi,
            pack_elems::<F>(&exp_hi),
            "aliased DIT hi (must overwrite on w==0)"
        );

        let (mut lo_w, mut hi_w) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dit_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
        assert_eq!((&lo_w, &hi_w), (&lo, &hi));

        let (mut lo_d, mut hi_d) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dif_assign::<F>(&mut lo_d, &mut hi_d, tw);
        let exp_lo_d = a_elem
            .iter()
            .zip(&b_elem)
            .map(|(&a, &b)| a + b)
            .collect::<Vec<_>>();
        let exp_hi_d = a_elem
            .iter()
            .zip(&b_elem)
            .map(|(&a, &b)| tw * (a - b))
            .collect::<Vec<_>>();
        assert_eq!(lo_d, pack_elems::<F>(&exp_lo_d), "aliased DIF lo");
        assert_eq!(hi_d, pack_elems::<F>(&exp_hi_d), "aliased DIF hi");

        let (mut lo_dw, mut hi_dw) = (a_raw.clone(), b_raw.clone());
        ops::butterfly_dif_assign_with::<F>(&mut lo_dw, &mut hi_dw, &prep);
        assert_eq!((&lo_dw, &hi_dw), (&lo_d, &hi_d));
    }

    // Also test batched butterfly_rows_assign across 4 aliased rows spanning >= 64 bytes per row
    let row_elems = 65usize.div_ceil(F::BYTES).max(9);
    let row_len = row_elems * F::BYTES;
    let nrows = twiddles.len().min(5);
    let lo_raw: Vec<u8> = (0..nrows * row_elems)
        .flat_map(|i| to_le(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let hi_raw: Vec<u8> = (0..nrows * row_elems)
        .flat_map(|i| to_le(raw_aliases[(i * 5 + 2) % raw_aliases.len()]))
        .collect();
    let lo_dec: Vec<Elem<F>> = (0..nrows * row_elems)
        .map(|i| dec(raw_aliases[i % raw_aliases.len()]))
        .collect();
    let hi_dec: Vec<Elem<F>> = (0..nrows * row_elems)
        .map(|i| dec(raw_aliases[(i * 5 + 2) % raw_aliases.len()]))
        .collect();
    let row_tws = &twiddles[..nrows];

    let (mut lo_rows, mut hi_rows) = (lo_raw.clone(), hi_raw.clone());
    ops::butterfly_dit_assign_rows::<F>(&mut lo_rows, &mut hi_rows, row_len, row_tws);
    for (r, &w) in row_tws.iter().enumerate() {
        let er = r * row_elems..(r + 1) * row_elems;
        let br = r * row_len..(r + 1) * row_len;
        let exp_lo = lo_dec[er.clone()]
            .iter()
            .zip(&hi_dec[er.clone()])
            .map(|(&a, &b)| a + w * b)
            .collect::<Vec<_>>();
        let exp_hi = lo_dec[er.clone()]
            .iter()
            .zip(&hi_dec[er])
            .map(|(&a, &b)| a - w * b)
            .collect::<Vec<_>>();
        assert_eq!(lo_rows[br.clone()], pack_elems::<F>(&exp_lo));
        assert_eq!(hi_rows[br], pack_elems::<F>(&exp_hi));
    }

    let (mut lo_frows, mut hi_frows) = (lo_raw, hi_raw);
    ops::butterfly_dif_assign_rows::<F>(&mut lo_frows, &mut hi_frows, row_len, row_tws);
    for (r, &w) in row_tws.iter().enumerate() {
        let er = r * row_elems..(r + 1) * row_elems;
        let br = r * row_len..(r + 1) * row_len;
        let exp_lo = lo_dec[er.clone()]
            .iter()
            .zip(&hi_dec[er.clone()])
            .map(|(&a, &b)| a + b)
            .collect::<Vec<_>>();
        let exp_hi = lo_dec[er.clone()]
            .iter()
            .zip(&hi_dec[er])
            .map(|(&a, &b)| w * (a - b))
            .collect::<Vec<_>>();
        assert_eq!(lo_frows[br.clone()], pack_elems::<F>(&exp_lo));
        assert_eq!(hi_frows[br], pack_elems::<F>(&exp_hi));
    }
}

#[test]
fn ops_and_butterflies_prime_vectors() {
    verify_full_field_ops_and_butterflies::<Mersenne31>();
    verify_full_field_ops_and_butterflies::<MyM31>();
    verify_full_field_ops_and_butterflies::<Goldilocks>();
    verify_full_field_ops_and_butterflies::<MyGoldilocks>();
    verify_full_field_ops_and_butterflies::<QuadMersenne31>();
    verify_full_field_ops_and_butterflies::<MyQm31>();
    verify_full_field_ops_and_butterflies::<P127>();
    verify_full_field_ops_and_butterflies::<P251>();
    verify_full_field_ops_and_butterflies::<P65521>();
    verify_full_field_ops_and_butterflies::<P65537>();
    verify_full_field_ops_and_butterflies::<P32Gen>();
    verify_full_field_ops_and_butterflies::<P64Gen>();
}

#[test]
fn ops_and_butterflies_binary_and_extension_vectors() {
    verify_full_field_ops_and_butterflies::<Aes8>();
    verify_full_field_ops_and_butterflies::<MyAes8>();
    verify_full_field_ops_and_butterflies::<Rs8>();
    verify_full_field_ops_and_butterflies::<MyRs8>();
    verify_full_field_ops_and_butterflies::<Rijndael16>();
    verify_full_field_ops_and_butterflies::<MyRij16>();
    verify_full_field_ops_and_butterflies::<Rijndael32>();
    verify_full_field_ops_and_butterflies::<Rijndael64>();
    verify_full_field_ops_and_butterflies::<FanPaar2>();
    verify_full_field_ops_and_butterflies::<FanPaar4>();
    verify_full_field_ops_and_butterflies::<FanPaar8>();
    verify_full_field_ops_and_butterflies::<FanPaar16>();
    verify_full_field_ops_and_butterflies::<FanPaar32>();
    verify_full_field_ops_and_butterflies::<FanPaar64>();
    verify_full_field_ops_and_butterflies::<Poly5>();
    verify_full_field_ops_and_butterflies::<Poly12>();
    verify_full_field_ops_and_butterflies::<Norm8>();
    verify_full_field_ops_and_butterflies::<Cant8>();
    verify_full_field_ops_and_butterflies::<ExtPoly5Pack2>();
    verify_full_field_ops_and_butterflies::<ExtP251_2>();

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
    verify_additive_sweep::<Norm8>();
    verify_additive_sweep::<Cant8>();
}

#[test]
fn aliased_prime_lanes_and_trivial_twiddles() {
    let m31_p = 0x7FFF_FFFFu32;
    let m31_aliases = [0, 1, m31_p - 1, m31_p, m31_p + 1, m31_p + 19, u32::MAX];
    let m31_tw = [
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::ONE,
        -Elem::<Mersenne31>::ONE,
        Elem::<Mersenne31>::from_residue(2).unwrap(),
        Elem::<Mersenne31>::from_residue(123_456_789).unwrap(),
    ];
    verify_prime_aliases_single_and_rows::<Mersenne31, u32>(
        &m31_aliases,
        &m31_tw,
        |w| Elem::<Mersenne31>::from_residue(u64::from(w) % u64::from(m31_p)).unwrap(),
        |w| w.to_le_bytes().to_vec(),
    );

    let gld_p = 0xFFFF_FFFF_0000_0001u64;
    let gld_aliases = [0, 1, gld_p - 1, gld_p, gld_p + 1, u64::MAX - 7, u64::MAX];
    let gld_tw = [
        Elem::<Goldilocks>::ZERO,
        Elem::<Goldilocks>::ONE,
        -Elem::<Goldilocks>::ONE,
        Elem::<Goldilocks>::from_residue(1u64 << 32).unwrap(),
        Elem::<Goldilocks>::from_residue(1u64 << 48).unwrap(),
        Elem::<Goldilocks>::from_residue(0x1234_5678_9ABC_DEF0 % gld_p).unwrap(),
    ];
    verify_prime_aliases_single_and_rows::<Goldilocks, u64>(
        &gld_aliases,
        &gld_tw,
        |w| {
            Elem::<Goldilocks>::from_residue(
                u64::try_from(u128::from(w) % u128::from(gld_p)).unwrap(),
            )
            .unwrap()
        },
        |w| w.to_le_bytes().to_vec(),
    );

    let qm31_aliases = [
        (0u32, 0u32),
        (m31_p, 0),
        (0, m31_p),
        (m31_p, m31_p),
        (m31_p + 5, u32::MAX),
        (u32::MAX, m31_p + 17),
        (u32::MAX, u32::MAX),
    ];
    let qm31_tw = [
        Elem::<QuadMersenne31>::ZERO,
        Elem::<QuadMersenne31>::ONE,
        -Elem::<QuadMersenne31>::ONE,
        Elem::<QuadMersenne31>::from_components([
            Elem::<Mersenne31>::ZERO,
            Elem::<Mersenne31>::ONE,
        ]),
        Elem::<QuadMersenne31>::from_components([
            Elem::<Mersenne31>::ZERO,
            -Elem::<Mersenne31>::ONE,
        ]),
        Elem::<QuadMersenne31>::from_components([
            Elem::<Mersenne31>::from_residue(17).unwrap(),
            Elem::<Mersenne31>::from_residue(42).unwrap(),
        ]),
    ];
    verify_prime_aliases_single_and_rows::<QuadMersenne31, (u32, u32)>(
        &qm31_aliases,
        &qm31_tw,
        |(a, b)| {
            Elem::<QuadMersenne31>::from_components([
                Elem::<Mersenne31>::from_residue(u64::from(a) % u64::from(m31_p)).unwrap(),
                Elem::<Mersenne31>::from_residue(u64::from(b) % u64::from(m31_p)).unwrap(),
            ])
        },
        |(a, b)| {
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&a.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
            v
        },
    );

    let p127 = 127u8;
    let r8_tw = [
        Elem::<P127>::ZERO,
        Elem::<P127>::ONE,
        -Elem::<P127>::ONE,
        Elem::<P127>::from_residue(5).unwrap(),
        Elem::<P127>::from_residue(61).unwrap(),
    ];
    verify_prime_aliases_single_and_rows::<P127, u8>(
        &[0, 1, 126, 127, 128, 254, 255],
        &r8_tw,
        |w| Elem::<P127>::from_residue(u64::from(w % p127)).unwrap(),
        |w| vec![w],
    );

    let p32 = 0x7FFF_FFEDu32;
    let r32_tw = [
        Elem::<P32Gen>::ZERO,
        Elem::<P32Gen>::ONE,
        -Elem::<P32Gen>::ONE,
        Elem::<P32Gen>::from_residue(13).unwrap(),
        Elem::<P32Gen>::from_residue(0x1234_5678).unwrap(),
    ];
    verify_prime_aliases_single_and_rows::<P32Gen, u32>(
        &[0, 1, p32 - 1, p32, p32 + 1, u32::MAX],
        &r32_tw,
        |w| Elem::<P32Gen>::from_residue(u64::from(w) % u64::from(p32)).unwrap(),
        |w| w.to_le_bytes().to_vec(),
    );

    let p64 = 0xFFFF_FFFF_FFFF_FFC5u64;
    let r64_tw = [
        Elem::<P64Gen>::ZERO,
        Elem::<P64Gen>::ONE,
        -Elem::<P64Gen>::ONE,
        Elem::<P64Gen>::from_residue(29).unwrap(),
        Elem::<P64Gen>::from_residue(0x0123_4567_89AB_CDEF).unwrap(),
    ];
    verify_prime_aliases_single_and_rows::<P64Gen, u64>(
        &[0, 1, p64 - 1, p64, p64 + 1, u64::MAX],
        &r64_tw,
        |w| {
            Elem::<P64Gen>::from_residue(u64::try_from(u128::from(w) % u128::from(p64)).unwrap())
                .unwrap()
        },
        |w| w.to_le_bytes().to_vec(),
    );
}

// ---------------------------------------------------------------------------
// Req 35 masked binary padding bit isolation across long (>= 65B) buffers
// ---------------------------------------------------------------------------

fn assert_masked_dirty_padding<F: FieldBuffer>(high_byte_mask: u8, high_byte_offset: usize) {
    let n = 65usize.div_ceil(F::BYTES).max(65);
    let samples = sample_elems::<F>(19);
    let a_e: Vec<_> = (0..n)
        .map(|i| samples[(i * 3 + 1) % samples.len()])
        .collect();
    let b_e: Vec<_> = (0..n)
        .map(|i| samples[(i * 5 + 2) % samples.len()])
        .collect();

    let mut a_dirty = pack_elems::<F>(&a_e);
    let mut b_dirty = pack_elems::<F>(&b_e);
    let dirt = !high_byte_mask;
    for chunk in a_dirty.chunks_exact_mut(F::BYTES) {
        chunk[high_byte_offset] |= dirt;
    }
    for (idx, chunk) in b_dirty.chunks_exact_mut(F::BYTES).enumerate() {
        if idx % 2 == 0 {
            chunk[high_byte_offset] |= dirt;
        }
    }

    let mut d = a_dirty.clone();
    ops::add_assign::<F>(&mut d, &b_dirty);
    let exp_add: Vec<_> = a_e.iter().zip(&b_e).map(|(&x, &y)| x + y).collect();
    assert_eq!(unpack_elems::<F>(&d), exp_add);
    assert_lanes_canonical::<F>(&d, "masked dirty add_assign");

    let mut out = vec![0xFFu8; n * F::BYTES];
    ops::sub_into::<F>(&mut out, &a_dirty, &b_dirty);
    assert_eq!(unpack_elems::<F>(&out), exp_add);
    assert_lanes_canonical::<F>(&out, "masked dirty sub_into");

    let c = samples
        .iter()
        .copied()
        .find(|&e| !e.is_zero() && !e.is_one())
        .expect("masked field with ORDER >= 4 has a non-unit nonzero element");
    let mut md = a_dirty.clone();
    ops::mul_assign::<F>(&mut md, c);
    let exp_mul: Vec<_> = a_e.iter().map(|&x| x * c).collect();
    assert_eq!(unpack_elems::<F>(&md), exp_mul);
    assert_lanes_canonical::<F>(&md, "masked dirty mul_assign");

    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, c] {
        let (mut lo, mut hi) = (a_dirty.clone(), b_dirty.clone());
        ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
        let exp_lo: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + tw * b).collect();
        let exp_hi: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a - tw * b).collect();
        assert_eq!(unpack_elems::<F>(&lo), exp_lo);
        assert_eq!(unpack_elems::<F>(&hi), exp_hi);
        assert_lanes_canonical::<F>(&lo, "masked dirty dit lo");
        assert_lanes_canonical::<F>(&hi, "masked dirty dit hi");

        let (mut lo_f, mut hi_f) = (a_dirty.clone(), b_dirty.clone());
        ops::butterfly_dif_assign::<F>(&mut lo_f, &mut hi_f, tw);
        let exp_lo_f: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| a + b).collect();
        let exp_hi_f: Vec<_> = a_e.iter().zip(&b_e).map(|(&a, &b)| tw * (a - b)).collect();
        assert_eq!(unpack_elems::<F>(&lo_f), exp_lo_f);
        assert_eq!(unpack_elems::<F>(&hi_f), exp_hi_f);
        assert_lanes_canonical::<F>(&lo_f, "masked dirty dif lo");
        assert_lanes_canonical::<F>(&hi_f, "masked dirty dif hi");
    }
}

#[test]
fn masked_binary_never_uses_unmasked_xor_or_leaks_padding() {
    // 5-bit polynomial in 1 byte -> mask 0x1F at byte 0
    assert_masked_dirty_padding::<Poly5>(0x1F, 0);
    // 12-bit polynomial in 2 bytes -> mask 0x0F at byte 1
    assert_masked_dirty_padding::<Poly12>(0x0F, 1);
    // FanPaar2 (2 bits) & FanPaar4 (4 bits) -> masks 0x03 / 0x0F
    assert_masked_dirty_padding::<FanPaar2>(0x03, 0);
    assert_masked_dirty_padding::<FanPaar4>(0x0F, 0);
    // Packed degree-10 extension -> mask 0x03 at byte 1
    assert_masked_dirty_padding::<ExtPoly5Pack2>(0x03, 1);
}

// ---------------------------------------------------------------------------
// Structural classification & backend_for consistency + SIMD_BACKEND sweeps
// ---------------------------------------------------------------------------

#[test]
fn equal_presentation_user_fields_route_identically() {
    assert_eq!(backend_for::<MyM31>(), backend_for::<Mersenne31>());
    assert_eq!(backend_for::<MyGoldilocks>(), backend_for::<Goldilocks>());
    assert_eq!(backend_for::<MyAes8>(), backend_for::<Aes8>());
    assert_eq!(backend_for::<MyRs8>(), backend_for::<Rs8>());
    assert_eq!(backend_for::<MyQm31>(), backend_for::<QuadMersenne31>());
    assert_eq!(backend_for::<MyRij16>(), backend_for::<Rijndael16>());
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[test]
fn backend_respects_simd_backend_downgrades() {
    if std::env::var_os("FGF_UOW07_SUBPROCESS_CHECK").is_some() {
        return;
    }
    #[allow(unexpected_cfgs)]
    if cfg!(coverage) && std::env::var_os("FGF_REQUIRE_TIER").is_some() {
        return;
    }
    let exe = std::env::current_exe().expect("test executable path");
    for tier in ["scalar", "v2", "v3", "v3_gfni_crypto"] {
        let output = std::process::Command::new(&exe)
            .env("SIMD_BACKEND", tier)
            .env("FGF_UOW07_SUBPROCESS_CHECK", "1")
            .args([
                "--exact",
                &match module_path!().split_once("::") {
                    Some((_, m)) => format!("{m}::subprocess_backend_tier_probe"),
                    None => String::from("subprocess_backend_tier_probe"),
                },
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

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[test]
fn subprocess_backend_tier_probe() {
    if std::env::var_os("FGF_UOW07_SUBPROCESS_CHECK").is_none() {
        return;
    }
    let requested = std::env::var("SIMD_BACKEND").unwrap_or_default();
    if requested == "scalar" {
        assert_eq!(backend(), Backend::Scalar);
        assert_eq!(backend_for::<Mersenne31>(), Backend::Scalar);
        assert_eq!(backend_for::<Goldilocks>(), Backend::Scalar);
        assert_eq!(backend_for::<Aes8>(), Backend::Scalar);
        assert_eq!(backend_for::<Rijndael16>(), Backend::Scalar);
        assert_eq!(backend_for::<QuadMersenne31>(), Backend::Scalar);
    } else if requested == "v2" && std::is_x86_feature_detected!("sse4.2") {
        assert_eq!(backend(), Backend::V2);
        assert_eq!(backend_for::<Mersenne31>(), Backend::V2);
        assert_eq!(backend_for::<Goldilocks>(), Backend::V2);
        assert_eq!(backend_for::<Aes8>(), Backend::V2);
        assert_eq!(backend_for::<Rijndael16>(), Backend::V2);
        assert_eq!(backend_for::<QuadMersenne31>(), Backend::V2);
    }
    verify_full_field_ops_and_butterflies::<Mersenne31>();
    verify_full_field_ops_and_butterflies::<Aes8>();
    verify_full_field_ops_and_butterflies::<Rijndael16>();
}

// ---------------------------------------------------------------------------
// Direct `internals::kernel::butterfly::*` token-bearing verification
// ---------------------------------------------------------------------------

#[cfg(all(feature = "internals", feature = "simd", target_arch = "x86_64"))]
mod direct_token_tests {
    use super::*;
    use fgf::internals::kernel::butterfly::{self};
    use fgf::internals::kernel::tables::{
        FpTowerTables, ScaleTable, TowerCoeff, TowerTables, gf32_tiles_raw, gf64_tiles_raw,
    };
    use fgf::internals::kernel::{
        ButterflyDir, Radix2Dir, SimdToken, X64V2Token, X64V3GfniCryptoToken, X64V3Token, x86_64,
    };
    #[cfg(feature = "simd512")]
    use fgf::internals::kernel::{X64V4Token, X64V4xToken};

    const fn aes_mul(mut a: u8, mut b: u8) -> u8 {
        let mut acc = 0u8;
        let mut i = 0;
        while i < 8 {
            if (b & 1) != 0 {
                acc ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1B;
            }
            b >>= 1;
            i += 1;
        }
        acc
    }

    const fn make_aes_scale(coeff: u8) -> ScaleTable {
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut i = 0;
        while i < 16 {
            lo[i] = aes_mul(coeff, i as u8);
            hi[i] = aes_mul(coeff, (i as u8) << 4);
            i += 1;
        }
        ScaleTable { coeff, lo, hi }
    }

    static AES_TABLES: [ScaleTable; 4] = [
        make_aes_scale(0x00),
        make_aes_scale(0x01),
        make_aes_scale(0x57),
        make_aes_scale(0xA3),
    ];

    fn oracle_butterfly<F: FieldBuffer>(
        a_bytes: &[u8],
        b_bytes: &[u8],
        dir: ButterflyDir,
        tw: Elem<F>,
    ) -> (Vec<u8>, Vec<u8>) {
        let ae = unpack_elems::<F>(a_bytes);
        let be = unpack_elems::<F>(b_bytes);
        let mut lo_out = Vec::with_capacity(ae.len());
        let mut hi_out = Vec::with_capacity(ae.len());
        for (&a, &b) in ae.iter().zip(&be) {
            match dir {
                ButterflyDir::Dit => {
                    let wb = tw * b;
                    lo_out.push(a + wb);
                    hi_out.push(a - wb);
                }
                ButterflyDir::Dif => {
                    lo_out.push(a + b);
                    hi_out.push(tw * (a - b));
                }
                ButterflyDir::AdditiveForward => {
                    let u = a + tw * b;
                    lo_out.push(u);
                    hi_out.push(u + b);
                }
                ButterflyDir::AdditiveInverse => {
                    let orig_b = a + b;
                    lo_out.push(a + tw * orig_b);
                    hi_out.push(orig_b);
                }
            }
        }
        (pack_elems::<F>(&lo_out), pack_elems::<F>(&hi_out))
    }

    fn oracle_rows<F: FieldBuffer>(
        lo_bytes: &[u8],
        hi_bytes: &[u8],
        row_len: usize,
        dir: Radix2Dir,
        tw: &[Elem<F>],
    ) -> (Vec<u8>, Vec<u8>) {
        let mut lo_res = Vec::with_capacity(lo_bytes.len());
        let mut hi_res = Vec::with_capacity(hi_bytes.len());
        let bdir = match dir {
            Radix2Dir::Dit => ButterflyDir::Dit,
            Radix2Dir::Dif => ButterflyDir::Dif,
        };
        for (r, &w) in tw.iter().enumerate() {
            let br = r * row_len..(r + 1) * row_len;
            let (l, h) = oracle_butterfly::<F>(&lo_bytes[br.clone()], &hi_bytes[br], bdir, w);
            lo_res.extend_from_slice(&l);
            hi_res.extend_from_slice(&h);
        }
        (lo_res, hi_res)
    }

    #[test]
    fn direct_prime_tokens_match_scalar_oracle() {
        let m31_tw = [0u32, 1, 0x7FFF_FFFE, 42];
        let m31_elems: Vec<u32> = (0..33).map(|i| (i * 17 + 3) % 0x7FFF_FFFF).collect();
        let m31_a: Vec<u8> = m31_elems.iter().flat_map(|w| w.to_le_bytes()).collect();
        let m31_b: Vec<u8> = m31_elems
            .iter()
            .map(|w| w.wrapping_mul(3).wrapping_add(7) % 0x7FFF_FFFF)
            .flat_map(|w| w.to_le_bytes())
            .collect();

        if let Some(tok) = X64V2Token::summon() {
            for &tw in &m31_tw {
                let twe = Elem::<Mersenne31>::from_residue(u64::from(tw)).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    for &cnt in &[0usize, 1, 3, 4, 5, 17] {
                        let bytes = cnt * 4;
                        let (mut lo, mut hi) = (m31_a[..bytes].to_vec(), m31_b[..bytes].to_vec());
                        butterfly::mersenne31_assign_sse42(tok, &mut lo, &mut hi, dir, tw);
                        let (el, eh) = oracle_butterfly::<Mersenne31>(
                            &m31_a[..bytes],
                            &m31_b[..bytes],
                            dir,
                            twe,
                        );
                        assert_eq!((&lo, &hi), (&el, &eh));
                    }
                }
            }
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 20; // 5 elems
                let nrows = 4;
                let total = row_len * nrows;
                let (mut lo, mut hi) = (m31_a[..total].to_vec(), m31_b[..total].to_vec());
                butterfly::mersenne31_rows_sse42(tok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                    m31_tw[r]
                });
                let tw_e: Vec<_> = m31_tw
                    .iter()
                    .map(|&w| Elem::<Mersenne31>::from_residue(u64::from(w)).unwrap())
                    .collect();
                let (el, eh) = oracle_rows::<Mersenne31>(
                    &m31_a[..total],
                    &m31_b[..total],
                    row_len,
                    dir,
                    &tw_e,
                );
                assert_eq!((&lo, &hi), (&el, &eh));
            }
        }

        if let Some(tok) = X64V3Token::summon() {
            for &tw in &m31_tw {
                let twe = Elem::<Mersenne31>::from_residue(u64::from(tw)).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    for &cnt in &[0usize, 1, 7, 8, 9, 17] {
                        let bytes = cnt * 4;
                        let (mut lo, mut hi) = (m31_a[..bytes].to_vec(), m31_b[..bytes].to_vec());
                        butterfly::mersenne31_assign_avx2(tok, &mut lo, &mut hi, dir, tw);
                        let (el, eh) = oracle_butterfly::<Mersenne31>(
                            &m31_a[..bytes],
                            &m31_b[..bytes],
                            dir,
                            twe,
                        );
                        assert_eq!((&lo, &hi), (&el, &eh));
                    }
                }
            }
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 36;
                let nrows = 3;
                let lo_full = [m31_a.as_slice(), m31_a.as_slice()].concat();
                let hi_full = [m31_b.as_slice(), m31_b.as_slice()].concat();
                let total = row_len * nrows;
                let (mut lo, mut hi) = (lo_full[..total].to_vec(), hi_full[..total].to_vec());
                butterfly::mersenne31_rows_avx2(tok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                    m31_tw[r]
                });
                let tw_e: Vec<_> = m31_tw[..nrows]
                    .iter()
                    .map(|&w| Elem::<Mersenne31>::from_residue(u64::from(w)).unwrap())
                    .collect();
                let (el, eh) = oracle_rows::<Mersenne31>(
                    &lo_full[..total],
                    &hi_full[..total],
                    row_len,
                    dir,
                    &tw_e,
                );
                assert_eq!((&lo, &hi), (&el, &eh));
            }

            // Also cover residue_u8, u32, u64 direct AVX2 butterfly entries
            let r8_a: Vec<u8> = (0..67)
                .map(|i| u8::try_from((i * 5 + 3) % 127).unwrap())
                .collect();
            let r8_b: Vec<u8> = (0..67)
                .map(|i| u8::try_from((i * 9 + 1) % 127).unwrap())
                .collect();
            for &c in &[0u8, 1, 126, 42] {
                let cw = Elem::<P127>::from_residue(u64::from(c)).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (r8_a.clone(), r8_b.clone());
                    butterfly::residue_u8_assign_avx2(tok, &mut lo, &mut hi, dir, c, 127);
                    let (el, eh) = oracle_butterfly::<P127>(&r8_a, &r8_b, dir, cw);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            let r8_tw = [0u8, 1, 126, 42];
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 35;
                let nrows = 4;
                let ra: Vec<u8> = (0..row_len * nrows)
                    .map(|i| u8::try_from((i * 7 + 1) % 127).unwrap())
                    .collect();
                let rb: Vec<u8> = (0..row_len * nrows)
                    .map(|i| u8::try_from((i * 11 + 2) % 127).unwrap())
                    .collect();
                let (mut lo, mut hi) = (ra.clone(), rb.clone());
                butterfly::residue_u8_rows_avx2(
                    tok,
                    &mut lo,
                    &mut hi,
                    row_len,
                    nrows,
                    dir,
                    |r| r8_tw[r],
                    127,
                );
                let tw_e: Vec<_> = r8_tw
                    .iter()
                    .map(|&c| Elem::<P127>::from_residue(u64::from(c)).unwrap())
                    .collect();
                let (el, eh) = oracle_rows::<P127>(&ra, &rb, row_len, dir, &tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));
            }

            let p32 = 0x7FFF_FFEDu32;
            let r32_a: Vec<u8> = (0..18u32)
                .flat_map(|i| ((i * 123_457 + 5) % p32).to_le_bytes())
                .collect();
            let r32_b: Vec<u8> = (0..18u32)
                .flat_map(|i| ((i * 654_323 + 9) % p32).to_le_bytes())
                .collect();
            for &c in &[0u32, 1, p32 - 1, 42] {
                let cw = Elem::<P32Gen>::from_residue(u64::from(c)).unwrap();
                let q = u32::try_from((u64::from(c) << 32) / u64::from(p32)).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (r32_a.clone(), r32_b.clone());
                    butterfly::residue_u32_assign_avx2(tok, &mut lo, &mut hi, dir, c, q, p32);
                    let (el, eh) = oracle_butterfly::<P32Gen>(&r32_a, &r32_b, dir, cw);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            let r32_tw = [0u32, 1, p32 - 1];
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 24;
                let nrows = 3;
                let (mut lo, mut hi) = (r32_a.clone(), r32_b.clone());
                butterfly::residue_u32_rows_avx2(
                    tok,
                    &mut lo,
                    &mut hi,
                    row_len,
                    nrows,
                    dir,
                    |r| {
                        let c = r32_tw[r];
                        let q = ((u64::from(c) << 32) / u64::from(p32)) & 0xFFFF_FFFF;
                        u64::from(c) | (q << 32)
                    },
                    p32,
                );
                let tw_e: Vec<_> = r32_tw
                    .iter()
                    .map(|&c| Elem::<P32Gen>::from_residue(u64::from(c)).unwrap())
                    .collect();
                let (el, eh) = oracle_rows::<P32Gen>(&r32_a, &r32_b, row_len, dir, &tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));
            }

            let p64 = 0xFFFF_FFFF_FFFF_FFC5u64;
            let r64_a: Vec<u8> = (0..12u64)
                .flat_map(|i| ((i.wrapping_mul(0x1234_5678_9ABC)) % p64).to_le_bytes())
                .collect();
            let r64_b: Vec<u8> = (0..12u64)
                .flat_map(|i| ((i.wrapping_mul(0x0FED_CBA9_8765) + 9) % p64).to_le_bytes())
                .collect();
            for &c in &[0u64, 1, p64 - 1, 99] {
                let cw = Elem::<P64Gen>::from_residue(c).unwrap();
                let c_mont = u64::try_from((u128::from(c) << 64) % u128::from(p64)).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (r64_a.clone(), r64_b.clone());
                    butterfly::residue_u64_assign_avx2(tok, &mut lo, &mut hi, dir, c_mont, p64);
                    let (el, eh) = oracle_butterfly::<P64Gen>(&r64_a, &r64_b, dir, cw);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            let r64_tw = [0u64, 1, p64 - 1];
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 32;
                let nrows = 3;
                let (mut lo, mut hi) = (r64_a.clone(), r64_b.clone());
                butterfly::residue_u64_rows_avx2(
                    tok,
                    &mut lo,
                    &mut hi,
                    row_len,
                    nrows,
                    dir,
                    |r| u64::try_from((u128::from(r64_tw[r]) << 64) % u128::from(p64)).unwrap(),
                    p64,
                );
                let tw_e: Vec<_> = r64_tw
                    .iter()
                    .map(|&c| Elem::<P64Gen>::from_residue(c).unwrap())
                    .collect();
                let (el, eh) = oracle_rows::<P64Gen>(&r64_a, &r64_b, row_len, dir, &tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
        }

        // Goldilocks + QuadMersenne31 SSE4.2 / AVX2 direct tokens
        let gld_p = 0xFFFF_FFFF_0000_0001u64;
        let gld_a: Vec<u8> = (0..12u64)
            .flat_map(|i| ((i * 0x1111_2222_3333 + 5) % gld_p).to_le_bytes())
            .collect();
        let gld_b: Vec<u8> = (0..12u64)
            .flat_map(|i| ((i * 0x2222_3333_4444 + 7) % gld_p).to_le_bytes())
            .collect();
        let qm_a: Vec<u8> = (0..12u32)
            .flat_map(|i| {
                let mut v = ((i * 19 + 3) % 0x7FFF_FFFF).to_le_bytes().to_vec();
                v.extend_from_slice(&((i * 23 + 5) % 0x7FFF_FFFF).to_le_bytes());
                v
            })
            .collect();
        let qm_b: Vec<u8> = (0..12u32)
            .flat_map(|i| {
                let mut v = ((i * 29 + 7) % 0x7FFF_FFFF).to_le_bytes().to_vec();
                v.extend_from_slice(&((i * 31 + 11) % 0x7FFF_FFFF).to_le_bytes());
                v
            })
            .collect();

        if let Some(tok) = X64V2Token::summon() {
            for &tw in &[0u64, 1, gld_p - 1, 1u64 << 32] {
                let twe = Elem::<Goldilocks>::from_residue(tw).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (gld_a.clone(), gld_b.clone());
                    butterfly::goldilocks_assign_sse42(tok, &mut lo, &mut hi, dir, tw);
                    let (el, eh) = oracle_butterfly::<Goldilocks>(&gld_a, &gld_b, dir, twe);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            for &tw in &[[0u32, 0], [1, 0], [0x7FFF_FFFE, 0], [0, 1], [17, 42]] {
                let twe = Elem::<QuadMersenne31>::from_components([
                    Elem::<Mersenne31>::from_residue(u64::from(tw[0])).unwrap(),
                    Elem::<Mersenne31>::from_residue(u64::from(tw[1])).unwrap(),
                ]);
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (qm_a.clone(), qm_b.clone());
                    butterfly::quad_mersenne31_assign_sse42(tok, &mut lo, &mut hi, dir, tw);
                    let (el, eh) = oracle_butterfly::<QuadMersenne31>(&qm_a, &qm_b, dir, twe);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
        }
        if let Some(tok) = X64V3Token::summon() {
            let gld_tws = [0u64, 1, gld_p - 1];
            for &tw in &[0u64, 1, gld_p - 1, 1u64 << 32] {
                let twe = Elem::<Goldilocks>::from_residue(tw).unwrap();
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (gld_a.clone(), gld_b.clone());
                    butterfly::goldilocks_assign_avx2(tok, &mut lo, &mut hi, dir, tw);
                    let (el, eh) = oracle_butterfly::<Goldilocks>(&gld_a, &gld_b, dir, twe);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 32;
                let nrows = 3;
                let (mut lo, mut hi) = (gld_a.clone(), gld_b.clone());
                butterfly::goldilocks_rows_avx2(tok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                    gld_tws[r]
                });
                let tw_e: Vec<_> = gld_tws
                    .iter()
                    .map(|&tw| Elem::<Goldilocks>::from_residue(tw).unwrap())
                    .collect();
                let (el, eh) = oracle_rows::<Goldilocks>(&gld_a, &gld_b, row_len, dir, &tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
            let qm_tws = [[0u32, 0], [1, 0], [17, 42]];
            for &tw in &[[0u32, 0], [1, 0], [0x7FFF_FFFE, 0], [0, 1], [17, 42]] {
                let twe = Elem::<QuadMersenne31>::from_components([
                    Elem::<Mersenne31>::from_residue(u64::from(tw[0])).unwrap(),
                    Elem::<Mersenne31>::from_residue(u64::from(tw[1])).unwrap(),
                ]);
                for dir in [ButterflyDir::Dit, ButterflyDir::Dif] {
                    let (mut lo, mut hi) = (qm_a.clone(), qm_b.clone());
                    butterfly::quad_mersenne31_assign_avx2(tok, &mut lo, &mut hi, dir, tw);
                    let (el, eh) = oracle_butterfly::<QuadMersenne31>(&qm_a, &qm_b, dir, twe);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let row_len = 32;
                let nrows = 3;
                let (mut lo, mut hi) = (qm_a.clone(), qm_b.clone());
                butterfly::quad_mersenne31_rows_avx2(
                    tok,
                    &mut lo,
                    &mut hi,
                    row_len,
                    nrows,
                    dir,
                    |r| qm_tws[r],
                );
                let tw_e: Vec<_> = qm_tws
                    .iter()
                    .map(|&tw| {
                        Elem::<QuadMersenne31>::from_components([
                            Elem::<Mersenne31>::from_residue(u64::from(tw[0])).unwrap(),
                            Elem::<Mersenne31>::from_residue(u64::from(tw[1])).unwrap(),
                        ])
                    })
                    .collect();
                let (el, eh) = oracle_rows::<QuadMersenne31>(&qm_a, &qm_b, row_len, dir, &tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
        }

        #[cfg(feature = "simd512")]
        if let Some(tok) = X64V4Token::summon() {
            for &tw in &m31_tw {
                let twe = Elem::<Mersenne31>::from_residue(u64::from(tw)).unwrap();
                let lo_in = m31_a.repeat(2);
                let hi_in = m31_b.repeat(2);
                let (mut lo, mut hi) = (lo_in.clone(), hi_in.clone());
                butterfly::mersenne31_assign_avx512(tok, &mut lo, &mut hi, ButterflyDir::Dit, tw);
                let (el, eh) =
                    oracle_butterfly::<Mersenne31>(&lo_in, &hi_in, ButterflyDir::Dit, twe);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
        }
    }

    #[test]
    fn direct_binary_tokens_match_scalar_oracle() {
        let len = 67usize;
        let a67: Vec<u8> = (0..len).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let b67: Vec<u8> = (0..len).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();

        let all_dirs = [
            ButterflyDir::Dit,
            ButterflyDir::Dif,
            ButterflyDir::AdditiveForward,
            ButterflyDir::AdditiveInverse,
        ];

        for tbl in &AES_TABLES {
            let tw = Elem::<Aes8>::from_raw(tbl.coeff);
            for dir in all_dirs {
                let (el, eh) = oracle_butterfly::<Aes8>(&a67, &b67, dir, tw);
                if let Some(tok) = X64V2Token::summon() {
                    let (mut lo, mut hi) = (a67.clone(), b67.clone());
                    butterfly::gf8_assign_ssse3(tok, &mut lo, &mut hi, dir, tbl);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf8 ssse3 dir={dir:?}");
                }
                if let Some(tok) = X64V3Token::summon() {
                    let (mut lo, mut hi) = (a67.clone(), b67.clone());
                    butterfly::gf8_assign_avx2(tok, &mut lo, &mut hi, dir, tbl);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf8 avx2 dir={dir:?}");
                }
                if let Some(tok) = X64V3GfniCryptoToken::summon() {
                    let prep = x86_64::gf8::Prepared::from_raw(tbl, 0);
                    let (mut lo, mut hi) = (a67.clone(), b67.clone());
                    butterfly::gf8_assign_gfni::<true>(tok, &mut lo, &mut hi, dir, prep);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf8 gfni native dir={dir:?}");
                }
            }
        }

        // Rijndael16 across SSSE3 / AVX2 / GFNI (plus AVX-512 when host supports)
        let r16_a: Vec<u8> = (0..68).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        let r16_b: Vec<u8> = (0..68).map(|i| ((i * 23 + 9) & 0xFF) as u8).collect();
        for &raw_w in &[0u16, 1, 0x1234, 0xABCD] {
            let tw = Elem::<Rijndael16>::from_raw(raw_w);
            let tbl = TowerTables::from_raw(raw_w);
            let compact = TowerCoeff::new(tw);
            for dir in all_dirs {
                let (el, eh) = oracle_butterfly::<Rijndael16>(&r16_a, &r16_b, dir, tw);
                if let Some(tok) = X64V2Token::summon() {
                    let (mut lo, mut hi) = (r16_a.clone(), r16_b.clone());
                    butterfly::gf16_assign_ssse3(tok, &mut lo, &mut hi, dir, &tbl);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf16 ssse3 dir={dir:?}");
                }
                if let Some(tok) = X64V3Token::summon() {
                    let (mut lo, mut hi) = (r16_a.clone(), r16_b.clone());
                    butterfly::gf16_assign_avx2(tok, &mut lo, &mut hi, dir, &tbl);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf16 avx2 dir={dir:?}");
                }
                if let Some(tok) = X64V3GfniCryptoToken::summon() {
                    let (mut lo, mut hi) = (r16_a.clone(), r16_b.clone());
                    butterfly::gf16_assign_gfni(tok, &mut lo, &mut hi, dir, compact);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf16 gfni dir={dir:?}");
                }
                #[cfg(feature = "simd512")]
                if let Some(tok) = X64V4xToken::summon() {
                    let (mut lo, mut hi) = (r16_a.clone(), r16_b.clone());
                    butterfly::gf16_assign_avx512(tok, &mut lo, &mut hi, dir, compact);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf16 avx512 dir={dir:?}");
                }
            }
        }

        // Rijndael32 & Rijndael64 GFNI + FanPaar16 SSSE3/AVX2 + FanPaar32/64 AVX2
        let r64_a: Vec<u8> = (0..72).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let r64_b: Vec<u8> = (0..72).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        if let Some(tok) = X64V3GfniCryptoToken::summon() {
            for &raw_w in &[0u32, 1, 0x1234_5678] {
                let tw = Elem::<Rijndael32>::from_raw(raw_w);
                let tiles = gf32_tiles_raw(raw_w);
                for dir in all_dirs {
                    let (el, eh) = oracle_butterfly::<Rijndael32>(&r64_a, &r64_b, dir, tw);
                    let (mut lo, mut hi) = (r64_a.clone(), r64_b.clone());
                    butterfly::gf32_assign_gfni(tok, &mut lo, &mut hi, dir, tw, tiles);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf32 gfni dir={dir:?}");
                }
            }
            for &raw_w in &[0u64, 1, 0x0123_4567_89AB_CDEF] {
                let tw = Elem::<Rijndael64>::from_raw(raw_w);
                let tiles = gf64_tiles_raw(raw_w);
                for dir in all_dirs {
                    let (el, eh) = oracle_butterfly::<Rijndael64>(&r64_a, &r64_b, dir, tw);
                    let (mut lo, mut hi) = (r64_a.clone(), r64_b.clone());
                    butterfly::gf64_assign_gfni(tok, &mut lo, &mut hi, dir, tw, tiles);
                    assert_eq!((&lo, &hi), (&el, &eh), "gf64 gfni dir={dir:?}");
                }
            }
        }

        if let Some(tok) = X64V2Token::summon() {
            for &raw_w in &[0u16, 1, 0x5A3C] {
                let tw = Elem::<FanPaar16>::from_raw(raw_w);
                let fp_tbl = FpTowerTables::from_raw(raw_w);
                for dir in all_dirs {
                    let (el, eh) = oracle_butterfly::<FanPaar16>(&r16_a, &r16_b, dir, tw);
                    let (mut lo, mut hi) = (r16_a.clone(), r16_b.clone());
                    butterfly::fan_paar16_assign_ssse3(tok, &mut lo, &mut hi, dir, &fp_tbl);
                    assert_eq!((&lo, &hi), (&el, &eh), "fp16 ssse3 dir={dir:?}");
                }
            }
        }
        if let Some(tok) = X64V3Token::summon() {
            for &raw_w in &[0u16, 1, 0x5A3C] {
                let tw = Elem::<FanPaar16>::from_raw(raw_w);
                let fp_tbl = FpTowerTables::from_raw(raw_w);
                for dir in all_dirs {
                    let (el, eh) = oracle_butterfly::<FanPaar16>(&r16_a, &r16_b, dir, tw);
                    let (mut lo, mut hi) = (r16_a.clone(), r16_b.clone());
                    butterfly::fan_paar16_assign_avx2(tok, &mut lo, &mut hi, dir, &fp_tbl);
                    assert_eq!((&lo, &hi), (&el, &eh), "fp16 avx2 dir={dir:?}");
                }
            }
            for &raw_w in &[0u32, 1, 0xDEAD_BEEF] {
                let tw = Elem::<FanPaar32>::from_raw(raw_w);
                for dir in all_dirs {
                    let (el, eh) = oracle_butterfly::<FanPaar32>(&r64_a, &r64_b, dir, tw);
                    let (mut lo, mut hi) = (r64_a.clone(), r64_b.clone());
                    butterfly::fan_paar32_assign_avx2(tok, &mut lo, &mut hi, dir, tw);
                    assert_eq!((&lo, &hi), (&el, &eh), "fp32 avx2 dir={dir:?}");
                }
            }
            // Also verify direct _rows_ token entries across gf8/gf16/gf32/gf64/fan_paar
            let row_len = 36;
            let nrows = 2;
            let ra72 = r64_a.clone();
            let rb72 = r64_b.clone();
            for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                let fp16_tws = [FpTowerTables::from_raw(0x5A3C), FpTowerTables::from_raw(1)];
                let fp16_tw_e = [
                    Elem::<FanPaar16>::from_raw(0x5A3C),
                    Elem::<FanPaar16>::from_raw(1),
                ];
                let (mut lo, mut hi) = (ra72.clone(), rb72.clone());
                butterfly::fan_paar16_rows_avx2(tok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                    fp16_tws[r]
                });
                let (el, eh) = oracle_rows::<FanPaar16>(&ra72, &rb72, row_len, dir, &fp16_tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));

                let fp32_tw_e = [
                    Elem::<FanPaar32>::from_raw(0xDEAD_BEEF),
                    Elem::<FanPaar32>::from_raw(1),
                ];
                let (mut lo, mut hi) = (ra72.clone(), rb72.clone());
                butterfly::fan_paar32_rows_avx2(tok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                    fp32_tw_e[r]
                });
                let (el, eh) = oracle_rows::<FanPaar32>(&ra72, &rb72, row_len, dir, &fp32_tw_e);
                assert_eq!((&lo, &hi), (&el, &eh));
            }
            if let Some(gtok) = X64V3GfniCryptoToken::summon() {
                for dir in [Radix2Dir::Dit, Radix2Dir::Dif] {
                    let g8_tws = [
                        x86_64::gf8::Prepared::from_raw(&AES_TABLES[2], 0),
                        x86_64::gf8::Prepared::from_raw(&AES_TABLES[1], 0),
                    ];
                    let g8_tw_e = [
                        Elem::<Aes8>::from_raw(AES_TABLES[2].coeff),
                        Elem::<Aes8>::from_raw(AES_TABLES[1].coeff),
                    ];
                    let (mut lo, mut hi) = (ra72.clone(), rb72.clone());
                    butterfly::gf8_rows_gfni::<true>(
                        gtok,
                        &mut lo,
                        &mut hi,
                        row_len,
                        nrows,
                        dir,
                        |r| g8_tws[r],
                    );
                    let (el, eh) = oracle_rows::<Aes8>(&ra72, &rb72, row_len, dir, &g8_tw_e);
                    assert_eq!((&lo, &hi), (&el, &eh));

                    let r16_tw_e = [
                        Elem::<Rijndael16>::from_raw(0x1234),
                        Elem::<Rijndael16>::from_raw(1),
                    ];
                    let (mut lo, mut hi) = (ra72.clone(), rb72.clone());
                    butterfly::gf16_rows_gfni(gtok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                        TowerCoeff::new(r16_tw_e[r])
                    });
                    let (el, eh) = oracle_rows::<Rijndael16>(&ra72, &rb72, row_len, dir, &r16_tw_e);
                    assert_eq!((&lo, &hi), (&el, &eh));

                    let r32_tw_e = [
                        Elem::<Rijndael32>::from_raw(0x1234_5678),
                        Elem::<Rijndael32>::from_raw(1),
                    ];
                    let (mut lo, mut hi) = (ra72.clone(), rb72.clone());
                    butterfly::gf32_rows_gfni(gtok, &mut lo, &mut hi, row_len, nrows, dir, |r| {
                        r32_tw_e[r]
                    });
                    let (el, eh) = oracle_rows::<Rijndael32>(&ra72, &rb72, row_len, dir, &r32_tw_e);
                    assert_eq!((&lo, &hi), (&el, &eh));

                    let r64_tw_e = [
                        Elem::<Rijndael64>::from_raw(0x0123_4567_89AB_CDEF),
                        Elem::<Rijndael64>::from_raw(1),
                    ];
                    let (mut lo, mut hi) = (ra72[..64].to_vec(), rb72[..64].to_vec());
                    butterfly::gf64_rows_gfni(gtok, &mut lo, &mut hi, 32, nrows, dir, |r| {
                        r64_tw_e[r]
                    });
                    let (el, eh) =
                        oracle_rows::<Rijndael64>(&ra72[..64], &rb72[..64], 32, dir, &r64_tw_e);
                    assert_eq!((&lo, &hi), (&el, &eh));
                }
            }
            for &raw_w in &[0u64, 1, 0xFEDC_BA98_7654_3210] {
                let tw = Elem::<FanPaar64>::from_raw(raw_w);
                for dir in all_dirs {
                    let (el, eh) = oracle_butterfly::<FanPaar64>(&r64_a, &r64_b, dir, tw);
                    let (mut lo, mut hi) = (r64_a.clone(), r64_b.clone());
                    butterfly::fan_paar64_assign_avx2(tok, &mut lo, &mut hi, dir, tw);
                    assert_eq!((&lo, &hi), (&el, &eh), "fp64 avx2 dir={dir:?}");
                }
            }
        }
    }
}
