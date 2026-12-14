//! Integration tests for UOW-06: unified [`KernelDispatch`], arch-symmetric
//! selection and capability proofs, [`Prime`] classification and Montgomery
//! wide-prime engines, flat-binary degree `2..=64` + masked binary lane safety,
//! and all 12 fused public `ops::butterfly_*` operations.

use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Rijndael16,
    Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Backend, Elem, FieldBuffer, FieldElem, Nat, backend, backend_for, ops};

// ---------------------------------------------------------------------------
// Custom fields covering every engine class, word width, and padding mask
// ---------------------------------------------------------------------------

fgf::field! {
    /// Custom Mersenne-31 alias: must classify identically to `Mersenne31`.
    pub UserM31 = prime(0x7FFF_FFFF, generator = 7);
    /// Custom Goldilocks alias: must classify identically to `Goldilocks`.
    pub UserGoldilocks = prime(0xFFFF_FFFF_0000_0001, generator = 7);

    /// Narrow prime widths (`u8`, `u16`, `u32`, `u64` generic residue).
    pub P251 = prime(251);
    pub P65521 = prime(65521);
    pub P32Gen = prime(0xFFFF_FFFB);
    pub P64Gen = prime(0xFFFF_FFFF_FFFF_FFC5);

    /// Wide Montgomery primes (`Uint<2>`, `Uint<3>`, `Uint<4>`).
    pub Fq127 = prime(0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF, probable_prime = true);
    pub P128Full = prime(0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FF61, probable_prime = true);
    pub P192 = prime(
        0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFE_FFFF_FFFF_FFFF_FFFF,
        probable_prime = true,
    );
    pub P256Secp = prime(
        0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFE_FFFF_FC2F,
        probable_prime = true,
    );

    /// Flat binary polynomials across word widths and padded bit widths.
    pub Poly2 = binary(0x7);
    pub Poly5 = binary(0x25);
    pub Poly12 = binary(0x1053);
    pub Poly24 = binary(0x100_001B);
    pub Poly48 = binary(0x1_0000_0000_002D);

    /// Normal and Cantor binary bases (degree 2, 4, 8).
    pub Norm2 = binary(0x7, basis = normal(0x2));
    pub Cant2 = binary(0x7, basis = cantor(0x2));
    pub Norm4 = binary(0x13, basis = normal(0x8));
    pub Cant4 = binary(0x19, basis = cantor(0x2));
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));

    /// Extensions over `Gf1`, masked polynomial, packed binary, and prime towers.
    pub Gf1Comp5 = extension(fgf::binary::Gf1, [1, 0, 1, 0, 0]);
    pub Gf1Comp8 = extension(fgf::binary::Gf1, [1, 1, 0, 1, 1, 0, 0, 0]);
    pub Gf1Comp17 = extension(fgf::binary::Gf1, [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    pub Gf1Comp24 = extension(
        fgf::binary::Gf1,
        [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    pub Gf1Pack5 = extension(fgf::binary::Gf1, [1, 0, 1, 0, 0], storage = packed);
    pub ExtPoly5Comp2 = extension(Poly5, [1, 1]);
    pub ExtPoly5Pack2 = extension(Poly5, [1, 1], storage = packed);
    pub ExtAes8Pack2 = extension(Aes8, [0x20, 0x01], storage = packed);
    pub ExtNorm8Pack2 = extension(Norm8, [0x20, 0x01], storage = packed);
    pub ExtPoly12Pack2 = extension(Poly12, [0x0800, 0x01], storage = packed);
    pub ExtM31_2 = extension(Mersenne31, [1, 0]);
    pub ExtM31_4 = extension(ExtM31_2, [[-2, -1], 0]);
    pub ExtP251_2 = extension(P251, [1, 0]);
    pub ExtP128_2 = extension(P128Full, [-5, 0]);
}

// ---------------------------------------------------------------------------
// Deterministic test element and raw lane helpers
// ---------------------------------------------------------------------------

fn sample_elems<F: FieldBuffer>(count: usize) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(count);
    out.push(Elem::<F>::ZERO);
    out.push(Elem::<F>::ONE);
    if count <= 2 {
        out.truncate(count);
        return out;
    }
    // Deterministically probe indices that always fit strictly below ORDER.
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
        let small = Nat::from(i as u64);
        let from_idx = if small < F::ORDER {
            Elem::<F>::from_index(small).expect("index below ORDER must decode")
        } else {
            let idx =
                ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95) & mask;
            Elem::<F>::from_index(Nat::from(idx))
                .expect("masked index strictly below ORDER must decode")
        };
        let e = if i % 2 == 0 { from_idx } else { acc + from_idx };
        out.push(e);
        acc = (acc * (Elem::<F>::ONE + e)) + Elem::<F>::ONE;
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

fn assert_lanes_canonical<F: FieldBuffer>(bytes: &[u8], context: &str) {
    assert_eq!(bytes.len() % F::BYTES, 0, "{context}: unaligned byte slice");
    let mut roundtrip = vec![0u8; bytes.len()];
    let elems = unpack_elems::<F>(bytes);
    ops::pack::<F>(&mut roundtrip, &elems);
    assert_eq!(
        bytes,
        roundtrip.as_slice(),
        "{context}: non-canonical lane bytes in {bytes:02x?}"
    );
}

fn dirty_padding_mask_for_field(
    bytes_per_elem: usize,
    storage_bits: u32,
    _is_gf1_comp: bool,
    _comp_count: u32,
) -> Vec<u8> {
    let mut mask = vec![0xFFu8; bytes_per_elem];
    let total_bits = bytes_per_elem as u32 * 8;
    if storage_bits < total_bits {
        for (i, byte) in mask.iter_mut().enumerate() {
            let bit_start = i as u32 * 8;
            if bit_start >= storage_bits {
                *byte = 0;
            } else if bit_start + 8 > storage_bits {
                let keep = storage_bits - bit_start;
                *byte = ((1u16 << keep) - 1) as u8;
            }
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// Generic end-to-end verification across all `ops` & butterflies
// ---------------------------------------------------------------------------

fn verify_full_ops_for_field<F: FieldBuffer>() {
    let samples = sample_elems::<F>(19);
    let len = 5usize;

    let a_elems: Vec<Elem<F>> = (0..len)
        .map(|i| samples[(i * 3 + 1) % samples.len()])
        .collect();
    let b_elems: Vec<Elem<F>> = (0..len)
        .map(|i| samples[(i * 5 + 2) % samples.len()])
        .collect();
    let c_elems: Vec<Elem<F>> = (0..len)
        .map(|i| samples[(i * 7 + 4) % samples.len()])
        .collect();

    let a_bytes = pack_elems::<F>(&a_elems);
    let b_bytes = pack_elems::<F>(&b_elems);
    let c_bytes = pack_elems::<F>(&c_elems);

    // pack / unpack roundtrip
    assert_eq!(unpack_elems::<F>(&a_bytes), a_elems);
    #[cfg(feature = "alloc")]
    {
        let pv = ops::pack_to_vec::<F>(&b_elems);
        assert_eq!(pv, b_bytes);
        assert_eq!(ops::unpack_to_vec::<F>(&pv), b_elems);
    }

    // add_assign / sub_assign / sub_into / add_assign_rows / sub_assign_rows
    {
        let mut dst = a_bytes.clone();
        ops::add_assign::<F>(&mut dst, &b_bytes);
        let expected: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x + y).collect();
        assert_eq!(unpack_elems::<F>(&dst), expected, "add_assign");
        assert_lanes_canonical::<F>(&dst, "add_assign");

        ops::sub_assign::<F>(&mut dst, &b_bytes);
        assert_eq!(unpack_elems::<F>(&dst), a_elems, "sub_assign roundtrip");
        assert_lanes_canonical::<F>(&dst, "sub_assign");

        let mut out = vec![0xAAu8; a_bytes.len()];
        ops::sub_into::<F>(&mut out, &a_bytes, &b_bytes);
        let exp_sub: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x - y).collect();
        assert_eq!(unpack_elems::<F>(&out), exp_sub, "sub_into");
        assert_lanes_canonical::<F>(&out, "sub_into");
    }
    {
        let row_len = 2 * F::BYTES;
        let nrows = 3usize;
        let r_a: Vec<Elem<F>> = (0..nrows * 2)
            .map(|i| samples[(i + 3) % samples.len()])
            .collect();
        let r_b: Vec<Elem<F>> = (0..nrows * 2)
            .map(|i| samples[(i * 2 + 1) % samples.len()])
            .collect();
        let mut d = pack_elems::<F>(&r_a);
        let s = pack_elems::<F>(&r_b);
        ops::add_assign_rows::<F>(&mut d, row_len, &s);
        let exp: Vec<_> = r_a.iter().zip(&r_b).map(|(&x, &y)| x + y).collect();
        assert_eq!(unpack_elems::<F>(&d), exp, "add_assign_rows");
        ops::sub_assign_rows::<F>(&mut d, row_len, &s);
        assert_eq!(unpack_elems::<F>(&d), r_a, "sub_assign_rows");
    }

    // add_assign_scalar / sub_assign_scalar (including ZERO and non-trivial)
    for &scalar in &[Elem::<F>::ZERO, Elem::<F>::ONE, samples[4]] {
        let mut dst = a_bytes.clone();
        ops::add_assign_scalar::<F>(&mut dst, scalar);
        let exp_add: Vec<_> = a_elems.iter().map(|&x| x + scalar).collect();
        assert_eq!(unpack_elems::<F>(&dst), exp_add, "add_assign_scalar");
        assert_lanes_canonical::<F>(&dst, "add_assign_scalar");

        ops::sub_assign_scalar::<F>(&mut dst, scalar);
        assert_eq!(unpack_elems::<F>(&dst), a_elems, "sub_assign_scalar");
        assert_lanes_canonical::<F>(&dst, "sub_assign_scalar");
    }

    // mul_assign / mul_into / mul_add & `_with` across 0, 1, non-unit
    for &coeff in &[Elem::<F>::ZERO, Elem::<F>::ONE, samples[5], samples[9]] {
        let prepared = ops::Coeff::<F>::new(coeff);
        assert_eq!(ops::PreparedCoefficient::value(&prepared), coeff);

        let mut d_assign = a_bytes.clone();
        ops::mul_assign::<F>(&mut d_assign, coeff);
        let exp_mul: Vec<_> = a_elems.iter().map(|&x| x * coeff).collect();
        assert_eq!(unpack_elems::<F>(&d_assign), exp_mul, "mul_assign");

        let mut d_assign_w = a_bytes.clone();
        ops::mul_assign_with::<F>(&mut d_assign_w, &prepared);
        assert_eq!(unpack_elems::<F>(&d_assign_w), exp_mul, "mul_assign_with");

        let mut d_into = vec![0x5Au8; a_bytes.len()];
        ops::mul_into::<F>(&mut d_into, coeff, &a_bytes);
        assert_eq!(unpack_elems::<F>(&d_into), exp_mul, "mul_into");

        let mut d_into_w = vec![0x5Au8; a_bytes.len()];
        ops::mul_into_with::<F>(&mut d_into_w, &prepared, &a_bytes);
        assert_eq!(unpack_elems::<F>(&d_into_w), exp_mul, "mul_into_with");

        let mut d_add = b_bytes.clone();
        ops::mul_add::<F>(&mut d_add, coeff, &a_bytes);
        let exp_fma: Vec<_> = b_elems
            .iter()
            .zip(&a_elems)
            .map(|(&y, &x)| y + coeff * x)
            .collect();
        assert_eq!(unpack_elems::<F>(&d_add), exp_fma, "mul_add");

        let mut d_add_w = b_bytes.clone();
        ops::mul_add_with::<F>(&mut d_add_w, &prepared, &a_bytes);
        assert_eq!(unpack_elems::<F>(&d_add_w), exp_fma, "mul_add_with");
    }

    // elementwise mul & dot_product
    {
        let mut elem_into = vec![0u8; a_bytes.len()];
        ops::mul_elementwise_into::<F>(&mut elem_into, &a_bytes, &b_bytes);
        let exp_elem: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x * y).collect();
        assert_eq!(unpack_elems::<F>(&elem_into), exp_elem);
        assert_lanes_canonical::<F>(&elem_into, "mul_elementwise_into");

        let mut elem_assign = a_bytes.clone();
        ops::mul_elementwise_assign::<F>(&mut elem_assign, &b_bytes);
        assert_eq!(unpack_elems::<F>(&elem_assign), exp_elem);
        assert_lanes_canonical::<F>(&elem_assign, "mul_elementwise_assign");

        let exp_dot = a_elems
            .iter()
            .zip(&b_elems)
            .fold(Elem::<F>::ZERO, |acc, (&x, &y)| acc + x * y);
        assert_eq!(ops::dot_product::<F>(&a_bytes, &b_bytes), exp_dot);
    }

    // scatter, gather, gather_offsets, and matrix ops
    {
        let row_len = len * F::BYTES;
        let coeffs = [Elem::<F>::ZERO, Elem::<F>::ONE, samples[6], samples[11]];
        let mut rows_into = vec![0xFFu8; coeffs.len() * row_len];
        ops::mul_into_scatter::<F>(&mut rows_into, row_len, &coeffs, &a_bytes);
        for (j, &c) in coeffs.iter().enumerate() {
            let row = &rows_into[j * row_len..(j + 1) * row_len];
            let exp: Vec<_> = a_elems.iter().map(|&x| c * x).collect();
            assert_eq!(unpack_elems::<F>(row), exp, "mul_into_scatter row {j}");
            assert_lanes_canonical::<F>(row, "mul_into_scatter");
        }

        let init_row = b_bytes.clone();
        let mut rows_add = init_row.repeat(coeffs.len());
        ops::mul_add_scatter::<F>(&mut rows_add, row_len, &coeffs, &a_bytes);
        for (j, &c) in coeffs.iter().enumerate() {
            let row = &rows_add[j * row_len..(j + 1) * row_len];
            let exp: Vec<_> = b_elems
                .iter()
                .zip(&a_elems)
                .map(|(&y, &x)| y + c * x)
                .collect();
            assert_eq!(unpack_elems::<F>(row), exp, "mul_add_scatter row {j}");
        }

        #[cfg(feature = "alloc")]
        {
            let cvec = ops::CoeffVec::<F>::new(&coeffs);
            let mut rows_add_w = init_row.repeat(coeffs.len());
            ops::mul_add_scatter_with::<F>(&mut rows_add_w, row_len, cvec.as_ref(), &a_bytes);
            assert_eq!(rows_add_w, rows_add);
        }

        // gather
        let srcs: [&[u8]; 3] = [&a_bytes, &b_bytes, &c_bytes];
        let g_coeffs = [Elem::<F>::ONE, samples[7], Elem::<F>::ZERO];
        let mut g_into = vec![0u8; row_len];
        ops::mul_into_gather::<F>(&mut g_into, &g_coeffs, &srcs);
        let exp_g: Vec<_> = (0..len)
            .map(|i| g_coeffs[0] * a_elems[i] + g_coeffs[1] * b_elems[i] + g_coeffs[2] * c_elems[i])
            .collect();
        assert_eq!(unpack_elems::<F>(&g_into), exp_g, "mul_into_gather");
        assert_lanes_canonical::<F>(&g_into, "mul_into_gather");

        let mut g_add = c_bytes.clone();
        ops::mul_add_gather::<F>(&mut g_add, &g_coeffs, &srcs);
        let exp_ga: Vec<_> = c_elems
            .iter()
            .zip(&exp_g)
            .map(|(&base, &delta)| base + delta)
            .collect();
        assert_eq!(unpack_elems::<F>(&g_add), exp_ga, "mul_add_gather");

        #[cfg(feature = "alloc")]
        {
            let gc = ops::CoeffVec::<F>::new(&g_coeffs);
            let mut g_into_w = vec![0u8; row_len];
            ops::mul_into_gather_with::<F>(&mut g_into_w, gc.as_ref(), &srcs);
            assert_eq!(g_into_w, g_into);

            let mut g_add_w = c_bytes.clone();
            ops::mul_add_gather_with::<F>(&mut g_add_w, gc.as_ref(), &srcs);
            assert_eq!(g_add_w, g_add);
        }

        // gather_offsets + add_gather_offsets
        let mut region = vec![0u8; row_len * 4 + F::BYTES];
        let off0 = F::BYTES;
        let off1 = row_len + F::BYTES;
        let off2 = row_len * 2 + F::BYTES;
        region[off0..off0 + row_len].copy_from_slice(&a_bytes);
        region[off1..off1 + row_len].copy_from_slice(&b_bytes);
        region[off2..off2 + row_len].copy_from_slice(&c_bytes);
        let offsets = [off0 as u32, off1 as u32, off2 as u32];

        let mut ago = c_bytes.clone();
        ops::add_gather_offsets::<F>(&mut ago, &offsets, &region);
        let exp_ago: Vec<_> = (0..len)
            .map(|i| c_elems[i] + a_elems[i] + b_elems[i] + c_elems[i])
            .collect();
        assert_eq!(unpack_elems::<F>(&ago), exp_ago, "add_gather_offsets");

        let mut migo = vec![0u8; row_len];
        ops::mul_into_gather_offsets::<F>(&mut migo, &g_coeffs, &offsets, &region);
        assert_eq!(unpack_elems::<F>(&migo), exp_g, "mul_into_gather_offsets");

        let mut mago = c_bytes.clone();
        ops::mul_add_gather_offsets::<F>(&mut mago, &g_coeffs, &offsets, &region);
        assert_eq!(unpack_elems::<F>(&mago), exp_ga, "mul_add_gather_offsets");

        // matrix + matrix_at
        let nrows = 2usize;
        let col0 = [samples[3], Elem::<F>::ONE];
        let col1 = [Elem::<F>::ZERO, samples[8]];
        let col2 = [samples[10], samples[12]];
        let terms: [(&[Elem<F>], &[u8]); 3] =
            [(&col0, &a_bytes), (&col1, &b_bytes), (&col2, &c_bytes)];
        let mut mat_into = vec![0xCDu8; nrows * row_len];
        ops::mul_into_matrix::<F>(&mut mat_into, row_len, nrows, &terms);
        for r in 0..nrows {
            let exp_r: Vec<_> = (0..len)
                .map(|i| col0[r] * a_elems[i] + col1[r] * b_elems[i] + col2[r] * c_elems[i])
                .collect();
            assert_eq!(
                unpack_elems::<F>(&mat_into[r * row_len..(r + 1) * row_len]),
                exp_r,
                "mul_into_matrix row {r}"
            );
        }

        let mut mat_add = a_bytes.repeat(nrows);
        ops::mul_add_matrix::<F>(&mut mat_add, row_len, nrows, &terms);
        for r in 0..nrows {
            let exp_r: Vec<_> = (0..len)
                .map(|i| {
                    a_elems[i] + col0[r] * a_elems[i] + col1[r] * b_elems[i] + col2[r] * c_elems[i]
                })
                .collect();
            assert_eq!(
                unpack_elems::<F>(&mat_add[r * row_len..(r + 1) * row_len]),
                exp_r,
                "mul_add_matrix row {r}"
            );
        }

        let starts = [F::BYTES, row_len + 2 * F::BYTES];
        let total_at = starts[1] + row_len + F::BYTES;
        let sentinel = 0x42u8;
        let mut mat_at_into = vec![sentinel; total_at];
        ops::mul_into_matrix_at::<F>(&mut mat_at_into, row_len, &starts, &terms);
        assert!(mat_at_into[..starts[0]].iter().all(|&x| x == sentinel));
        assert!(
            mat_at_into[starts[0] + row_len..starts[1]]
                .iter()
                .all(|&x| x == sentinel)
        );
        assert!(
            mat_at_into[starts[1] + row_len..]
                .iter()
                .all(|&x| x == sentinel)
        );
        assert_eq!(
            &mat_at_into[starts[0]..starts[0] + row_len],
            &mat_into[..row_len]
        );
        assert_eq!(
            &mat_at_into[starts[1]..starts[1] + row_len],
            &mat_into[row_len..]
        );

        #[cfg(feature = "alloc")]
        {
            let source_major = [col0[0], col0[1], col1[0], col1[1], col2[0], col2[1]];
            let cmat = ops::CoeffMatrix::<F>::from_source_major(3, nrows, &source_major);
            let mut mw = vec![0u8; nrows * row_len];
            ops::mul_into_matrix_with::<F>(&mut mw, row_len, &cmat, &srcs);
            assert_eq!(mw, mat_into);

            let mut mat_at_into_w = vec![sentinel; total_at];
            ops::mul_into_matrix_at_with::<F>(&mut mat_at_into_w, row_len, &starts, &cmat, &srcs);
            assert_eq!(mat_at_into_w, mat_at_into);

            let mut maw = a_bytes.repeat(nrows);
            ops::mul_add_matrix_with::<F>(&mut maw, row_len, &cmat, &srcs);
            assert_eq!(maw, mat_add);

            let mut mat_at_add_w = vec![0u8; total_at];
            mat_at_add_w[starts[0]..starts[0] + row_len].copy_from_slice(&a_bytes);
            mat_at_add_w[starts[1]..starts[1] + row_len].copy_from_slice(&a_bytes);
            ops::mul_add_matrix_at_with::<F>(&mut mat_at_add_w, row_len, &starts, &cmat, &srcs);
            assert_eq!(
                &mat_at_add_w[starts[0]..starts[0] + row_len],
                &mat_add[..row_len]
            );
            assert_eq!(
                &mat_at_add_w[starts[1]..starts[1] + row_len],
                &mat_add[row_len..]
            );
        }
    }

    // is_zero / is_equal / canonicalize
    {
        let zeros = vec![0u8; 3 * F::BYTES];
        assert!(ops::is_zero::<F>(&zeros));
        assert!(!ops::is_zero::<F>(&a_bytes) || a_elems.iter().all(|e| e.is_zero()));
        assert!(ops::is_equal::<F>(&a_bytes, &a_bytes));
        assert!(!ops::is_equal::<F>(&a_bytes, &b_bytes) || a_elems == b_elems);

        let mut can_in = a_bytes.clone();
        ops::canonicalize_assign::<F>(&mut can_in);
        assert_eq!(can_in, a_bytes);

        let mut can_out = vec![0u8; a_bytes.len()];
        ops::canonicalize_into::<F>(&mut can_out, &a_bytes);
        assert_eq!(can_out, a_bytes);
    }

    // Radix-2 butterflies (DIT / DIF, single & rows, `_with`, all twiddle edge cases)
    let neg_one = -Elem::<F>::ONE;
    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, neg_one, samples[13]] {
        let prep = ops::Coeff::<F>::new(tw);

        // DIT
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
        assert_eq!(unpack_elems::<F>(&lo), exp_lo_dit, "dit_assign lo");
        assert_eq!(unpack_elems::<F>(&hi), exp_hi_dit, "dit_assign hi");
        assert_lanes_canonical::<F>(&lo, "dit_assign lo");
        assert_lanes_canonical::<F>(&hi, "dit_assign hi");

        let (mut lo_w, mut hi_w) = (a_bytes.clone(), b_bytes.clone());
        ops::butterfly_dit_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
        assert_eq!(lo_w, lo, "dit_assign_with lo");
        assert_eq!(hi_w, hi, "dit_assign_with hi");

        // DIF
        let exp_lo_dif: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&a, &b)| a + b).collect();
        let exp_hi_dif: Vec<_> = a_elems
            .iter()
            .zip(&b_elems)
            .map(|(&a, &b)| tw * (a - b))
            .collect();

        let (mut lo_d, mut hi_d) = (a_bytes.clone(), b_bytes.clone());
        ops::butterfly_dif_assign::<F>(&mut lo_d, &mut hi_d, tw);
        assert_eq!(unpack_elems::<F>(&lo_d), exp_lo_dif, "dif_assign lo");
        assert_eq!(unpack_elems::<F>(&hi_d), exp_hi_dif, "dif_assign hi");
        assert_lanes_canonical::<F>(&lo_d, "dif_assign lo");
        assert_lanes_canonical::<F>(&hi_d, "dif_assign hi");

        let (mut lo_dw, mut hi_dw) = (a_bytes.clone(), b_bytes.clone());
        ops::butterfly_dif_assign_with::<F>(&mut lo_dw, &mut hi_dw, &prep);
        assert_eq!(lo_dw, lo_d, "dif_assign_with lo");
        assert_eq!(hi_dw, hi_d, "dif_assign_with hi");
    }

    // Radix-2 `_rows` and `_rows_with` for row counts 0, 1, 2, 5 and multi-element row_len
    let all_tw = [
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
        neg_one,
        samples[4],
        samples[15],
    ];
    for &nrows in &[0usize, 1, 2, 5] {
        for &lanes_per_row in &[1usize, 3] {
            let row_len = lanes_per_row * F::BYTES;
            let total_elems = nrows * lanes_per_row;
            let lo_e: Vec<_> = (0..total_elems)
                .map(|i| samples[(i * 3 + 1) % samples.len()])
                .collect();
            let hi_e: Vec<_> = (0..total_elems)
                .map(|i| samples[(i * 5 + 2) % samples.len()])
                .collect();
            let tws = &all_tw[..nrows];

            let (mut lo_dit, mut hi_dit) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
            ops::butterfly_dit_assign_rows::<F>(&mut lo_dit, &mut hi_dit, row_len, tws);

            let (mut lo_dif, mut hi_dif) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
            ops::butterfly_dif_assign_rows::<F>(&mut lo_dif, &mut hi_dif, row_len, tws);

            for (r, &w) in tws.iter().enumerate() {
                let range = r * lanes_per_row..(r + 1) * lanes_per_row;
                let brange = r * row_len..(r + 1) * row_len;
                let exp_lo_dit: Vec<_> = lo_e[range.clone()]
                    .iter()
                    .zip(&hi_e[range.clone()])
                    .map(|(&a, &b)| a + w * b)
                    .collect();
                let exp_hi_dit: Vec<_> = lo_e[range.clone()]
                    .iter()
                    .zip(&hi_e[range.clone()])
                    .map(|(&a, &b)| a - w * b)
                    .collect();
                assert_eq!(unpack_elems::<F>(&lo_dit[brange.clone()]), exp_lo_dit);
                assert_eq!(unpack_elems::<F>(&hi_dit[brange.clone()]), exp_hi_dit);

                let exp_lo_dif: Vec<_> = lo_e[range.clone()]
                    .iter()
                    .zip(&hi_e[range.clone()])
                    .map(|(&a, &b)| a + b)
                    .collect();
                let exp_hi_dif: Vec<_> = lo_e[range.clone()]
                    .iter()
                    .zip(&hi_e[range])
                    .map(|(&a, &b)| w * (a - b))
                    .collect();
                assert_eq!(unpack_elems::<F>(&lo_dif[brange.clone()]), exp_lo_dif);
                assert_eq!(unpack_elems::<F>(&hi_dif[brange]), exp_hi_dif);
            }

            #[cfg(feature = "alloc")]
            {
                let twv = ops::CoeffVec::<F>::new(tws);
                let (mut lo_dw, mut hi_dw) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
                ops::butterfly_dit_assign_rows_with::<F>(
                    &mut lo_dw,
                    &mut hi_dw,
                    row_len,
                    twv.as_ref(),
                );
                assert_eq!(lo_dw, lo_dit);
                assert_eq!(hi_dw, hi_dit);

                let (mut lo_fw, mut hi_fw) = (pack_elems::<F>(&lo_e), pack_elems::<F>(&hi_e));
                ops::butterfly_dif_assign_rows_with::<F>(
                    &mut lo_fw,
                    &mut hi_fw,
                    row_len,
                    twv.as_ref(),
                );
                assert_eq!(lo_fw, lo_dif);
                assert_eq!(hi_fw, hi_dif);
            }
        }
    }
}

fn verify_additive_butterflies<F: BinaryField + FieldBuffer>() {
    let samples = sample_elems::<F>(17);
    let a_elems: Vec<_> = (0..5)
        .map(|i| samples[(i * 2 + 1) % samples.len()])
        .collect();
    let b_elems: Vec<_> = (0..5)
        .map(|i| samples[(i * 3 + 4) % samples.len()])
        .collect();
    let a_bytes = pack_elems::<F>(&a_elems);
    let b_bytes = pack_elems::<F>(&b_elems);

    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, samples[7], samples[12]] {
        let prep = ops::Coeff::<F>::new(tw);

        let exp_u: Vec<_> = a_elems
            .iter()
            .zip(&b_elems)
            .map(|(&a, &b)| a + tw * b)
            .collect();
        let exp_v: Vec<_> = exp_u.iter().zip(&b_elems).map(|(&u, &b)| u + b).collect();

        let (mut lo, mut hi) = (a_bytes.clone(), b_bytes.clone());
        ops::butterfly_additive_forward_assign::<F>(&mut lo, &mut hi, tw);
        assert_eq!(unpack_elems::<F>(&lo), exp_u, "additive_forward lo");
        assert_eq!(unpack_elems::<F>(&hi), exp_v, "additive_forward hi");
        assert_lanes_canonical::<F>(&lo, "additive_forward lo");
        assert_lanes_canonical::<F>(&hi, "additive_forward hi");

        let (mut lo_w, mut hi_w) = (a_bytes.clone(), b_bytes.clone());
        ops::butterfly_additive_forward_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
        assert_eq!(lo_w, lo);
        assert_eq!(hi_w, hi);

        // Inverse recovers `(a, b)` cleanly using the SAME `tw`.
        ops::butterfly_additive_inverse_assign::<F>(&mut lo, &mut hi, tw);
        assert_eq!(unpack_elems::<F>(&lo), a_elems, "additive_inverse lo");
        assert_eq!(unpack_elems::<F>(&hi), b_elems, "additive_inverse hi");
        assert_lanes_canonical::<F>(&lo, "additive_inverse lo");
        assert_lanes_canonical::<F>(&hi, "additive_inverse hi");

        ops::butterfly_additive_inverse_assign_with::<F>(&mut lo_w, &mut hi_w, &prep);
        assert_eq!(lo_w, a_bytes);
        assert_eq!(hi_w, b_bytes);
    }
}

fn verify_masked_binary_dirty_high_bits<F: FieldBuffer>(
    storage_bits: u32,
    is_gf1_comp: bool,
    comp_count: u32,
) {
    let mask = dirty_padding_mask_for_field(F::BYTES, storage_bits, is_gf1_comp, comp_count);
    assert!(
        mask.iter().any(|&m| m != 0xFF),
        "test bug: field bytes={} is not masked",
        F::BYTES
    );

    let samples = sample_elems::<F>(11);
    let a_elems = [samples[1], samples[3], samples[7], samples[9]];
    let b_elems = [samples[2], samples[4], samples[6], samples[8]];
    let a_clean = pack_elems::<F>(&a_elems);
    let b_clean = pack_elems::<F>(&b_elems);

    let make_dirty = |clean: &[u8]| -> Vec<u8> {
        let mut dirty = clean.to_vec();
        for (i, b) in dirty.iter_mut().enumerate() {
            *b |= !mask[i % F::BYTES];
        }
        dirty
    };
    let assert_clean_padding = |buf: &[u8], label: &str| {
        for (i, &byte) in buf.iter().enumerate() {
            assert_eq!(
                byte & !mask[i % F::BYTES],
                0,
                "{label}: padding leak at byte {i}: {byte:#04x} (mask {:#04x})",
                mask[i % F::BYTES]
            );
        }
    };

    let nonunit = samples
        .iter()
        .copied()
        .find(|&e| !e.is_zero() && !e.is_one())
        .expect("field with ORDER >= 4 has a non-unit nonzero element");
    let nonunit2 = samples
        .iter()
        .copied()
        .rfind(|&e| !e.is_zero() && !e.is_one())
        .unwrap_or(nonunit);
    let a_dirty = make_dirty(&a_clean);
    let b_dirty = make_dirty(&b_clean);

    // is_zero / is_equal / canonicalize
    let dirty_zero = make_dirty(&vec![0u8; a_clean.len()]);
    assert!(ops::is_zero::<F>(&dirty_zero));
    assert!(ops::is_equal::<F>(&a_dirty, &a_clean));

    let mut canon = a_dirty.clone();
    ops::canonicalize_assign::<F>(&mut canon);
    assert_eq!(canon, a_clean, "canonicalize_assign");
    assert_clean_padding(&canon, "canonicalize_assign");

    let mut canon_into = vec![0xFFu8; a_clean.len()];
    ops::canonicalize_into::<F>(&mut canon_into, &a_dirty);
    assert_eq!(canon_into, a_clean, "canonicalize_into");
    assert_clean_padding(&canon_into, "canonicalize_into");

    // add_assign / sub_assign / sub_into / add_assign_scalar(ZERO)
    let mut d = a_dirty.clone();
    ops::add_assign::<F>(&mut d, &b_dirty);
    let exp_sum: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&x, &y)| x + y).collect();
    assert_eq!(unpack_elems::<F>(&d), exp_sum);
    assert_clean_padding(&d, "add_assign");

    let mut d_sub = a_dirty.clone();
    ops::sub_assign::<F>(&mut d_sub, &b_dirty);
    assert_eq!(unpack_elems::<F>(&d_sub), exp_sum);
    assert_clean_padding(&d_sub, "sub_assign");

    let mut d_sub_into = vec![0xFFu8; a_clean.len()];
    ops::sub_into::<F>(&mut d_sub_into, &a_dirty, &b_dirty);
    assert_eq!(unpack_elems::<F>(&d_sub_into), exp_sum);
    assert_clean_padding(&d_sub_into, "sub_into");

    let mut d_scalar_zero = a_dirty.clone();
    ops::add_assign_scalar::<F>(&mut d_scalar_zero, Elem::<F>::ZERO);
    assert_eq!(
        d_scalar_zero, a_clean,
        "add_assign_scalar(ZERO) must clear padding"
    );

    let mut d_scalar_nz = a_dirty.clone();
    ops::add_assign_scalar::<F>(&mut d_scalar_nz, nonunit);
    let exp_s: Vec<_> = a_elems.iter().map(|&x| x + nonunit).collect();
    assert_eq!(unpack_elems::<F>(&d_scalar_nz), exp_s);
    assert_clean_padding(&d_scalar_nz, "add_assign_scalar(nonzero)");

    // add_gather_offsets
    let mut region = a_dirty.clone();
    region.extend_from_slice(&b_dirty);
    let mut d_gath = make_dirty(&vec![0u8; a_clean.len()]);
    ops::add_gather_offsets::<F>(&mut d_gath, &[0, a_clean.len() as u32], &region);
    assert_eq!(unpack_elems::<F>(&d_gath), exp_sum);
    assert_clean_padding(&d_gath, "add_gather_offsets");

    // mul_assign(nonunit), mul_add(ONE), mul_into(nonunit), mul_into_scatter(ONE)
    let mut m_assign = a_dirty.clone();
    ops::mul_assign::<F>(&mut m_assign, nonunit);
    let exp_mul_nu: Vec<_> = a_elems.iter().map(|&x| x * nonunit).collect();
    assert_eq!(unpack_elems::<F>(&m_assign), exp_mul_nu);
    assert_clean_padding(&m_assign, "mul_assign(nonunit)");

    let mut m_into_nu = vec![0xFFu8; a_clean.len()];
    ops::mul_into::<F>(&mut m_into_nu, nonunit, &a_dirty);
    assert_eq!(unpack_elems::<F>(&m_into_nu), exp_mul_nu);
    assert_clean_padding(&m_into_nu, "mul_into(nonunit)");

    let mut m_add_one = b_dirty.clone();
    ops::mul_add::<F>(&mut m_add_one, Elem::<F>::ONE, &a_dirty);
    assert_eq!(unpack_elems::<F>(&m_add_one), exp_sum);
    assert_clean_padding(&m_add_one, "mul_add(ONE)");

    let row_len = a_clean.len();
    let mut sc_rows = vec![0xFFu8; 2 * row_len];
    ops::mul_into_scatter::<F>(&mut sc_rows, row_len, &[Elem::<F>::ONE, nonunit2], &a_dirty);
    assert_eq!(&sc_rows[..row_len], a_clean.as_slice(), "scatter(ONE)");
    assert_clean_padding(&sc_rows, "mul_into_scatter");

    // mul_into_gather (multi-source F::gather path) & mul_into_matrix with ONE coefficient
    let mut ga_dst = vec![0xFFu8; row_len];
    ops::mul_into_gather::<F>(
        &mut ga_dst,
        &[Elem::<F>::ONE, Elem::<F>::ZERO],
        &[&a_dirty, &b_dirty],
    );
    assert_eq!(ga_dst, a_clean, "mul_into_gather(ONE, ZERO)");
    assert_clean_padding(&ga_dst, "mul_into_gather(ONE, ZERO)");

    let mut mat_dst = vec![0xFFu8; row_len];
    ops::mul_into_matrix::<F>(&mut mat_dst, row_len, 1, &[(&[Elem::<F>::ONE], &a_dirty)]);
    assert_eq!(mat_dst, a_clean, "mul_into_matrix(ONE)");
    assert_clean_padding(&mat_dst, "mul_into_matrix(ONE)");

    // butterflies with twiddles 0, 1, non-unit
    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, nonunit] {
        let (mut lo, mut hi) = (a_dirty.clone(), b_dirty.clone());
        ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
        assert_clean_padding(&lo, "dit lo");
        assert_clean_padding(&hi, "dit hi");

        let (mut lo_f, mut hi_f) = (a_dirty.clone(), b_dirty.clone());
        ops::butterfly_dif_assign::<F>(&mut lo_f, &mut hi_f, tw);
        assert_clean_padding(&lo_f, "dif lo");
        assert_clean_padding(&hi_f, "dif hi");
    }
}

fn verify_masked_binary_additive_dirty<F: BinaryField + FieldBuffer>(
    storage_bits: u32,
    is_gf1_comp: bool,
    comp_count: u32,
) {
    let mask = dirty_padding_mask_for_field(F::BYTES, storage_bits, is_gf1_comp, comp_count);
    let samples = sample_elems::<F>(9);
    let a_elems = [samples[1], samples[3], samples[5]];
    let b_elems = [samples[2], samples[4], samples[6]];
    let a_clean = pack_elems::<F>(&a_elems);
    let b_clean = pack_elems::<F>(&b_elems);
    let make_dirty = |clean: &[u8]| -> Vec<u8> {
        let mut dirty = clean.to_vec();
        for (i, b) in dirty.iter_mut().enumerate() {
            *b |= !mask[i % F::BYTES];
        }
        dirty
    };
    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, samples[7]] {
        let (mut lo, mut hi) = (make_dirty(&a_clean), make_dirty(&b_clean));
        ops::butterfly_additive_forward_assign::<F>(&mut lo, &mut hi, tw);
        for (i, &b) in lo.iter().chain(&hi).enumerate() {
            assert_eq!(b & !mask[i % F::BYTES], 0, "additive_forward dirty padding");
        }
        // Dirty inputs straight to inverse too:
        let dirty_lo = make_dirty(&lo);
        let dirty_hi = make_dirty(&hi);
        let (mut rec_lo, mut rec_hi) = (dirty_lo, dirty_hi);
        ops::butterfly_additive_inverse_assign::<F>(&mut rec_lo, &mut rec_hi, tw);
        assert_eq!(rec_lo, a_clean);
        assert_eq!(rec_hi, b_clean);
    }
}

fn verify_aliased_prime_butterflies<F: FieldBuffer>(aliased_a: &[u8], aliased_b: &[u8]) {
    assert_eq!(aliased_a.len(), aliased_b.len());
    assert_eq!(aliased_a.len() % F::BYTES, 0);
    let mut a_canon = vec![0u8; aliased_a.len()];
    let mut b_canon = vec![0u8; aliased_b.len()];
    ops::canonicalize_into::<F>(&mut a_canon, aliased_a);
    ops::canonicalize_into::<F>(&mut b_canon, aliased_b);
    let a_elems = unpack_elems::<F>(&a_canon);
    let b_elems = unpack_elems::<F>(&b_canon);

    let g = Elem::<F>::ONE + Elem::<F>::ONE + Elem::<F>::ONE;
    for &tw in &[Elem::<F>::ZERO, Elem::<F>::ONE, -Elem::<F>::ONE, g] {
        // DIT must canonicalize BOTH outputs even on tw == 0 and tw == 1!
        let (mut lo, mut hi) = (aliased_a.to_vec(), aliased_b.to_vec());
        ops::butterfly_dit_assign::<F>(&mut lo, &mut hi, tw);
        assert_lanes_canonical::<F>(&lo, "aliased dit lo");
        assert_lanes_canonical::<F>(&hi, "aliased dit hi");
        let exp_lo: Vec<_> = a_elems
            .iter()
            .zip(&b_elems)
            .map(|(&a, &b)| a + tw * b)
            .collect();
        let exp_hi: Vec<_> = a_elems
            .iter()
            .zip(&b_elems)
            .map(|(&a, &b)| a - tw * b)
            .collect();
        assert_eq!(unpack_elems::<F>(&lo), exp_lo);
        assert_eq!(unpack_elems::<F>(&hi), exp_hi);

        // DIF must canonicalize BOTH outputs even on tw == 0 and tw == 1!
        let (mut lo_f, mut hi_f) = (aliased_a.to_vec(), aliased_b.to_vec());
        ops::butterfly_dif_assign::<F>(&mut lo_f, &mut hi_f, tw);
        assert_lanes_canonical::<F>(&lo_f, "aliased dif lo");
        assert_lanes_canonical::<F>(&hi_f, "aliased dif hi");
        let exp_lo_f: Vec<_> = a_elems.iter().zip(&b_elems).map(|(&a, &b)| a + b).collect();
        let exp_hi_f: Vec<_> = a_elems
            .iter()
            .zip(&b_elems)
            .map(|(&a, &b)| tw * (a - b))
            .collect();
        assert_eq!(unpack_elems::<F>(&lo_f), exp_lo_f);
        assert_eq!(unpack_elems::<F>(&hi_f), exp_hi_f);
    }
}

// ---------------------------------------------------------------------------
// Test cases
// ---------------------------------------------------------------------------

#[test]
fn prime_classification_and_backend_consistency() {
    let proc_backend = backend();
    assert_eq!(backend_for::<UserM31>(), backend_for::<Mersenne31>());
    assert_eq!(backend_for::<UserGoldilocks>(), backend_for::<Goldilocks>());
    assert!(matches!(
        proc_backend,
        Backend::Scalar
            | Backend::V2
            | Backend::V3
            | Backend::V3GfniCrypto
            | Backend::V4x
            | Backend::Neon
            | Backend::NeonAes
            | Backend::Sve2
            | Backend::Sve2Aes
    ));

    // Behavior of UserM31/UserGoldilocks matches Mersenne31/Goldilocks byte-for-byte.
    let s_user = sample_elems::<UserM31>(5);
    let s_ship = sample_elems::<Mersenne31>(5);
    let u_bytes = pack_elems::<UserM31>(&s_user);
    let m_bytes = pack_elems::<Mersenne31>(&s_ship);
    assert_eq!(u_bytes, m_bytes);
}

#[test]
fn ops_and_butterflies_prime_families() {
    verify_full_ops_for_field::<Mersenne31>();
    verify_full_ops_for_field::<UserM31>();
    verify_full_ops_for_field::<Goldilocks>();
    verify_full_ops_for_field::<UserGoldilocks>();
    verify_full_ops_for_field::<P251>();
    verify_full_ops_for_field::<P65521>();
    verify_full_ops_for_field::<P32Gen>();
    verify_full_ops_for_field::<P64Gen>();
    verify_full_ops_for_field::<Fq127>();
    verify_full_ops_for_field::<P128Full>();
    verify_full_ops_for_field::<P192>();
    verify_full_ops_for_field::<P256Secp>();
    verify_full_ops_for_field::<QuadMersenne31>();
    verify_full_ops_for_field::<ExtM31_2>();
    verify_full_ops_for_field::<ExtM31_4>();
    verify_full_ops_for_field::<ExtP251_2>();
    verify_full_ops_for_field::<ExtP128_2>();
}

#[test]
fn ops_and_butterflies_binary_and_extension_families() {
    verify_full_ops_for_field::<Poly2>();
    verify_full_ops_for_field::<Poly5>();
    verify_full_ops_for_field::<Aes8>();
    verify_full_ops_for_field::<Rs8>();
    verify_full_ops_for_field::<Poly12>();
    verify_full_ops_for_field::<Rijndael16>();
    verify_full_ops_for_field::<Poly24>();
    verify_full_ops_for_field::<Rijndael32>();
    verify_full_ops_for_field::<Poly48>();
    verify_full_ops_for_field::<Rijndael64>();

    verify_full_ops_for_field::<Norm2>();
    verify_full_ops_for_field::<Cant2>();
    verify_full_ops_for_field::<Norm4>();
    verify_full_ops_for_field::<Cant4>();
    verify_full_ops_for_field::<Norm8>();
    verify_full_ops_for_field::<Cant8>();

    verify_full_ops_for_field::<FanPaar2>();
    verify_full_ops_for_field::<FanPaar4>();
    verify_full_ops_for_field::<FanPaar8>();
    verify_full_ops_for_field::<FanPaar16>();
    verify_full_ops_for_field::<FanPaar32>();
    verify_full_ops_for_field::<FanPaar64>();

    verify_full_ops_for_field::<Gf1Comp5>();
    verify_full_ops_for_field::<Gf1Comp8>();
    verify_full_ops_for_field::<Gf1Pack5>();
    verify_full_ops_for_field::<ExtPoly5Comp2>();
    verify_full_ops_for_field::<ExtPoly5Pack2>();
    verify_full_ops_for_field::<ExtAes8Pack2>();
    verify_full_ops_for_field::<ExtNorm8Pack2>();
    verify_full_ops_for_field::<ExtPoly12Pack2>();

    // Additive butterflies on BinaryField + FieldBuffer types
    verify_additive_butterflies::<Poly2>();
    verify_additive_butterflies::<Poly5>();
    verify_additive_butterflies::<Aes8>();
    verify_additive_butterflies::<Poly12>();
    verify_additive_butterflies::<Rijndael16>();
    verify_additive_butterflies::<Poly24>();
    verify_additive_butterflies::<Rijndael32>();
    verify_additive_butterflies::<Poly48>();
    verify_additive_butterflies::<Rijndael64>();
    verify_additive_butterflies::<Norm2>();
    verify_additive_butterflies::<Cant4>();
    verify_additive_butterflies::<Norm8>();
    verify_additive_butterflies::<Cant8>();
    verify_additive_butterflies::<FanPaar2>();
    verify_additive_butterflies::<FanPaar8>();
    verify_additive_butterflies::<FanPaar64>();
    verify_additive_butterflies::<Gf1Comp5>();
    verify_additive_butterflies::<Gf1Pack5>();
    verify_additive_butterflies::<ExtPoly5Comp2>();
    verify_additive_butterflies::<ExtPoly5Pack2>();
    verify_additive_butterflies::<ExtAes8Pack2>();
}

#[test]
fn masked_binary_lanes_zero_padding_bits() {
    verify_masked_binary_dirty_high_bits::<Poly2>(2, false, 0);
    verify_masked_binary_dirty_high_bits::<Poly5>(5, false, 0);
    verify_masked_binary_dirty_high_bits::<Poly12>(12, false, 0);
    verify_masked_binary_dirty_high_bits::<Poly24>(24, false, 0);
    verify_masked_binary_dirty_high_bits::<Poly48>(48, false, 0);
    verify_masked_binary_dirty_high_bits::<Norm2>(2, false, 0);
    verify_masked_binary_dirty_high_bits::<Cant2>(2, false, 0);
    verify_masked_binary_dirty_high_bits::<Norm4>(4, false, 0);
    verify_masked_binary_dirty_high_bits::<Cant4>(4, false, 0);
    verify_masked_binary_dirty_high_bits::<Gf1Comp5>(5, true, 5);
    verify_masked_binary_dirty_high_bits::<Gf1Comp17>(17, true, 17);
    verify_masked_binary_dirty_high_bits::<Gf1Comp24>(24, true, 24);
    verify_masked_binary_dirty_high_bits::<Gf1Pack5>(5, false, 0);
    verify_masked_binary_dirty_high_bits::<ExtPoly5Pack2>(10, false, 0);
    verify_masked_binary_dirty_high_bits::<ExtPoly12Pack2>(24, false, 0);

    // Extension<Poly5, 2> with Components storage has 2 lanes of Poly5 per elem.
    // Every byte carries 3 top padding bits!
    {
        let samples = sample_elems::<ExtPoly5Comp2>(7);
        let a = [samples[1], samples[3]];
        let b = [samples[2], samples[4]];
        let a_clean = pack_elems::<ExtPoly5Comp2>(&a);
        let b_clean = pack_elems::<ExtPoly5Comp2>(&b);
        let dirty = |clean: &[u8]| clean.iter().map(|&x| x | 0xE0).collect::<Vec<_>>();
        let mut d = dirty(&a_clean);
        ops::add_assign::<ExtPoly5Comp2>(&mut d, &dirty(&b_clean));
        assert!(d.iter().all(|&byte| (byte & 0xE0) == 0));
        let exp: Vec<_> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
        assert_eq!(unpack_elems::<ExtPoly5Comp2>(&d), exp);

        let mut sc = vec![0xFFu8; a_clean.len()];
        ops::mul_into_scatter::<ExtPoly5Comp2>(
            &mut sc,
            a_clean.len(),
            &[Elem::<ExtPoly5Comp2>::ONE],
            &dirty(&a_clean),
        );
        assert_eq!(sc, a_clean);
    }

    verify_masked_binary_additive_dirty::<Poly5>(5, false, 0);
    verify_masked_binary_additive_dirty::<Poly24>(24, false, 0);
    verify_masked_binary_additive_dirty::<Norm4>(4, false, 0);
    verify_masked_binary_additive_dirty::<Gf1Comp5>(5, true, 5);
    verify_masked_binary_additive_dirty::<Gf1Pack5>(5, false, 0);
    verify_masked_binary_additive_dirty::<ExtPoly5Pack2>(10, false, 0);
}

#[test]
fn aliased_prime_lanes_canonicalize_in_butterflies() {
    // Mersenne31 aliases: 0x7FFF_FFFF (p -> 0), u32::MAX (2^32 - 1), 0x8000_0005
    let m31_a: Vec<u8> = [0x7FFF_FFFFu32, u32::MAX, 0x8000_0005u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let m31_b: Vec<u8> = [0xFFFF_FFFEu32, 0x7FFF_FFFFu32, 0xABCD_EF01u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    verify_aliased_prime_butterflies::<Mersenne31>(&m31_a, &m31_b);
    verify_aliased_prime_butterflies::<UserM31>(&m31_a, &m31_b);

    // Goldilocks aliases: p, p+7, u64::MAX
    let g_p = 0xFFFF_FFFF_0000_0001u64;
    let gl_a: Vec<u8> = [g_p, u64::MAX]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let gl_b: Vec<u8> = [g_p + 13, u64::MAX - 1]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    verify_aliased_prime_butterflies::<Goldilocks>(&gl_a, &gl_b);
    verify_aliased_prime_butterflies::<UserGoldilocks>(&gl_a, &gl_b);

    // u8 / u16 / u32 / u64 residue aliases
    verify_aliased_prime_butterflies::<P251>(&[251, 255], &[252, 254]);
    verify_aliased_prime_butterflies::<P65521>(
        &[65521u16.to_le_bytes(), u16::MAX.to_le_bytes()].concat(),
        &[65530u16.to_le_bytes(), 65521u16.to_le_bytes()].concat(),
    );
    verify_aliased_prime_butterflies::<P32Gen>(
        &[0xFFFF_FFFBu32.to_le_bytes(), u32::MAX.to_le_bytes()].concat(),
        &[0xFFFF_FFFEu32.to_le_bytes(), 0xFFFF_FFFBu32.to_le_bytes()].concat(),
    );
    verify_aliased_prime_butterflies::<P64Gen>(
        &[
            0xFFFF_FFFF_FFFF_FFC5u64.to_le_bytes(),
            u64::MAX.to_le_bytes(),
        ]
        .concat(),
        &[
            0xFFFF_FFFF_FFFF_FFFEu64.to_le_bytes(),
            0xFFFF_FFFF_FFFF_FFC5u64.to_le_bytes(),
        ]
        .concat(),
    );

    // Wide prime aliases: Fq127 (`Uint<2>`) and P256Secp (`Uint<4>`), all-0xFF lanes
    let fq127_a = vec![0xFFu8; 32];
    let mut fq127_b = vec![0xFFu8; 32];
    fq127_b[0] = 0xFE;
    verify_aliased_prime_butterflies::<Fq127>(&fq127_a, &fq127_b);

    let mut p256_a = vec![0xFFu8; 64];
    let p256_b = vec![0xFFu8; 64];
    p256_a[0] = 0xEE;
    verify_aliased_prime_butterflies::<P256Secp>(&p256_a, &p256_b);
}

#[test]
fn wide_prime_subword_and_nonzero_carry_corner_cases() {
    // 192-bit prime and 127-bit prime (top bit zero) Montgomery edge cases
    let p192_m1 = Elem::<P192>::ZERO - Elem::<P192>::ONE;
    let two = Elem::<P192>::ONE + Elem::<P192>::ONE;
    assert_eq!(p192_m1 * p192_m1, Elem::<P192>::ONE);
    assert_eq!((p192_m1 * two) + two, Elem::<P192>::ZERO);

    let mut buf_a = pack_elems::<P192>(&[p192_m1, two, Elem::<P192>::ZERO, p192_m1 + two]);
    let buf_b = pack_elems::<P192>(&[two, p192_m1, p192_m1, p192_m1]);
    ops::mul_elementwise_assign::<P192>(&mut buf_a, &buf_b);
    let got = unpack_elems::<P192>(&buf_a);
    assert_eq!(
        got,
        vec![
            p192_m1 * two,
            two * p192_m1,
            Elem::<P192>::ZERO,
            (p192_m1 + two) * p192_m1
        ]
    );

    // Check Uint<2> `is_zero` / `is_equal` directly recognize modulus aliases (`p == 0`, `p + 1 == 1`).
    let m127_p = 0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFFu128.to_le_bytes();
    let m127_zero = [0u8; 16];
    assert!(ops::is_zero::<Fq127>(&m127_p));
    assert!(ops::is_equal::<Fq127>(&m127_p, &m127_zero));
    let mut m127_p_plus_3 = [0u8; 16];
    m127_p_plus_3
        .copy_from_slice(&((0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFFu128) + 3).to_le_bytes());
    let m127_3 = 3u128.to_le_bytes();
    assert!(ops::is_equal::<Fq127>(&m127_p_plus_3, &m127_3));
}

#[test]
fn butterfly_e3_panics_before_mutation() {
    // 1. Mismatched buffer lengths (`lo.len() != hi.len()`) -> panic before writing
    let sentinel_lo = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let sentinel_hi = [0xAAu8, 0xBB, 0xCC, 0xDD];
    {
        let mut lo = sentinel_lo;
        let mut hi = sentinel_hi;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dit_assign::<Mersenne31>(&mut lo, &mut hi, Elem::<Mersenne31>::ONE);
        }));
        let err = res.expect_err("expected length mismatch panic");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("butterfly_dit_assign"),
            "unexpected msg: {msg}"
        );
        assert_eq!(lo, sentinel_lo);
        assert_eq!(hi, sentinel_hi);
    }

    // 2. Partial lane (`% F::BYTES != 0`) -> panic before writing
    {
        let mut lo = [0x11u8; 5];
        let mut hi = [0x22u8; 5];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dif_assign::<Mersenne31>(&mut lo, &mut hi, Elem::<Mersenne31>::ONE);
        }));
        assert!(res.is_err());
        assert_eq!(lo, [0x11u8; 5]);
        assert_eq!(hi, [0x22u8; 5]);
    }

    // 3. Additive unequal lengths -> panic before writing
    {
        let mut lo = [0x11u8; 2];
        let mut hi = [0x22u8; 4];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_additive_forward_assign::<Aes8>(&mut lo, &mut hi, Elem::<Aes8>::ONE);
        }));
        let err = res.expect_err("expected mismatch panic");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("butterfly_additive_forward_assign"),
            "unexpected msg: {msg}"
        );
        assert_eq!(lo, [0x11u8; 2]);
        assert_eq!(hi, [0x22u8; 4]);
    }

    // 4. `_rows`: `row_len == 0` -> panic without writing
    {
        let mut lo = [0x33u8; 8];
        let mut hi = [0x44u8; 8];
        let tws = [Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::ZERO];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dit_assign_rows::<Mersenne31>(&mut lo, &mut hi, 0, &tws);
        }));
        let err = res.expect_err("expected zero row_len panic");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("butterfly_dit_assign_rows"),
            "unexpected msg: {msg}"
        );
        assert_eq!(lo, [0x33u8; 8]);
        assert_eq!(hi, [0x44u8; 8]);
    }

    // 5. `_rows`: partial `row_len` -> panic without writing
    {
        let mut lo = [0x55u8; 6];
        let mut hi = [0x66u8; 6];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dif_assign_rows::<Mersenne31>(
                &mut lo,
                &mut hi,
                3,
                &[Elem::<Mersenne31>::ONE; 2],
            );
        }));
        assert!(res.is_err());
        assert_eq!(lo, [0x55u8; 6]);
        assert_eq!(hi, [0x66u8; 6]);
    }

    // 6. `_rows`: `lo.len() != twiddles.len() * row_len` -> panic without writing
    {
        let mut lo = [0x77u8; 8];
        let mut hi = [0x88u8; 8];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dit_assign_rows::<Mersenne31>(
                &mut lo,
                &mut hi,
                4,
                &[Elem::<Mersenne31>::ONE; 3],
            );
        }));
        assert!(res.is_err());
        assert_eq!(lo, [0x77u8; 8]);
        assert_eq!(hi, [0x88u8; 8]);
    }

    // 7. `_rows`: `twiddles.len().checked_mul(row_len)` overflow -> panic without writing
    {
        let mut lo = [];
        let mut hi = [];
        let tws = [Elem::<Aes8>::ONE; 4];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ops::butterfly_dif_assign_rows::<Aes8>(&mut lo, &mut hi, usize::MAX, &tws);
        }));
        assert!(res.is_err());
    }

    // 8. Empty buffers with valid `row_len` are no-ops
    let mut empty_lo = [];
    let mut empty_hi = [];
    ops::butterfly_dit_assign::<Mersenne31>(&mut empty_lo, &mut empty_hi, Elem::<Mersenne31>::ONE);
    ops::butterfly_dif_assign::<Mersenne31>(&mut empty_lo, &mut empty_hi, Elem::<Mersenne31>::ONE);
    ops::butterfly_additive_forward_assign::<Aes8>(&mut empty_lo, &mut empty_hi, Elem::<Aes8>::ONE);
    ops::butterfly_additive_inverse_assign::<Aes8>(&mut empty_lo, &mut empty_hi, Elem::<Aes8>::ONE);
    ops::butterfly_dit_assign_rows::<Mersenne31>(&mut empty_lo, &mut empty_hi, 4, &[]);
    ops::butterfly_dif_assign_rows::<Mersenne31>(&mut empty_lo, &mut empty_hi, 4, &[]);
}
