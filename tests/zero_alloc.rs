#![cfg(feature = "std")]

use fgf::binary::{Aes8, FanPaar2, FanPaar8, FanPaar64, Gf1, Rijndael16, Rijndael64, Rs8};
use fgf::extension::QuadMersenne31;
use fgf::maps::{Embedding, Isomorphism};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, ops};

#[path = "../src/kernel/tests/fixtures.rs"]
mod fixtures;
use fixtures::noise_odd_seed as noise;

#[path = "common/zero_alloc.rs"]
mod common;
use common::{TEST_LOCK, count_allocations};

#[cfg(all(feature = "simd", feature = "internals", target_arch = "x86_64"))]
#[path = "zero_alloc/internals.rs"]
mod internals;

fgf::field! {
    pub ResiduePrime = prime(1_000_000_007);
    pub Prime3 = prime(3);
    pub Prime7 = prime(7);
    pub DelayedPrime = prime(536_870_909);
    pub BytePrime = prime(101);
    pub ShortPrime = prime(65_521);
    pub FullPrime = prime(4_294_967_291);
    pub WidePrime = prime(0xFFFF_FFFF_FFFF_FFC5);
    pub BatchPrime = prime(0xFFF0_0001);
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub F12 = binary(0x1009);
    pub F13 = binary(0x201B);
    pub Custom32Row = extension(Rijndael16, [[0x01, 0x20], [0x01, 0]], storage = packed);
    pub Gf49Row = extension(Prime7, [4, 0]);
    pub Packed16Row = extension(Aes8, [0x21, 0x01], storage = packed);
}

type Gf16 = Rijndael16;
type Gf64 = Rijndael64;
type FanPaar64Field = FanPaar64;
type FanPaar8Row = FanPaar8;
type ResidueTwo = Prime3;

macro_rules! zero_alloc_test {
    ($name:ident, $body:block) => {
        #[test]
        fn $name() {
            let _guard = TEST_LOCK
                .lock()
                .expect("zero-allocation test lock poisoned");
            $body
        }
    };
}

macro_rules! counted {
    ($msg:literal, $body:block) => {
        let allocations = count_allocations(|| $body);
        assert_eq!(allocations, 0, $msg);
    };
}

macro_rules! noise_refs {
    ($sources:ident, $refs:ident, $count:expr, $len:expr, $seed:expr) => {
        let $sources: Vec<Vec<u8>> = (0..$count)
            .map(|index| noise($len, $seed + index as u64))
            .collect();
        let $refs: Vec<&[u8]> = $sources.iter().map(Vec::as_slice).collect();
    };
}

zero_alloc_test!(packed_queries_and_canonicalization_do_not_allocate, {
    let mut aliases = [0xff, 0xff, 0xff, 0x7f].repeat(16);
    let zero = [0; 64];
    let mut quad_aliases = [0xff, 0xff, 0xff, 0x7f].repeat(32);
    let quad_zero = [0; 128];
    let mut goldilocks_aliases = [0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff].repeat(8);
    let goldilocks_zero = [0; 64];
    let mut m31_into = [0xA5; 64];
    let mut quad_into = [0xA5; 128];
    let mut goldilocks_into = [0xA5; 64];

    assert!(ops::is_zero::<Mersenne31>(&[]));
    assert!(ops::is_zero::<QuadMersenne31>(&[]));
    assert!(ops::is_zero::<Goldilocks>(&[]));

    counted!("canonicalization queries allocated", {
        assert!(ops::is_zero::<Mersenne31>(&aliases));
        assert!(ops::is_equal::<Mersenne31>(&aliases, &zero));
        ops::canonicalize_into::<Mersenne31>(&mut m31_into, &aliases);
        ops::canonicalize_assign::<Mersenne31>(&mut aliases);

        assert!(ops::is_zero::<QuadMersenne31>(&quad_aliases));
        assert!(ops::is_equal::<QuadMersenne31>(&quad_aliases, &quad_zero));
        ops::canonicalize_into::<QuadMersenne31>(&mut quad_into, &quad_aliases);
        ops::canonicalize_assign::<QuadMersenne31>(&mut quad_aliases);

        assert!(ops::is_zero::<Goldilocks>(&goldilocks_aliases));
        assert!(ops::is_equal::<Goldilocks>(
            &goldilocks_aliases,
            &goldilocks_zero
        ));
        ops::canonicalize_into::<Goldilocks>(&mut goldilocks_into, &goldilocks_aliases);
        ops::canonicalize_assign::<Goldilocks>(&mut goldilocks_aliases);
    });
    assert_eq!(aliases, zero);
    assert_eq!(quad_aliases, quad_zero);
    assert_eq!(goldilocks_aliases, goldilocks_zero);
    assert_eq!(m31_into, zero);
    assert_eq!(quad_into, quad_zero);
    assert_eq!(goldilocks_into, goldilocks_zero);
});

fn assert_fallback_steady_state_zero_alloc<F: FieldBuffer>(coeffs: &[Elem<F>]) {
    const ROW_LEN: usize = 1024;
    let src = noise(ROW_LEN, 0xF00);
    noise_refs!(sources, refs, coeffs.len(), ROW_LEN, 0xF10);
    let vector = ops::CoeffVec::<F>::new(coeffs);
    let flat: Vec<Elem<F>> = (0..2).flat_map(|_| coeffs.iter().copied()).collect();
    let matrix = ops::CoeffMatrix::<F>::from_source_major(2, coeffs.len(), &flat);
    let matrix_refs: Vec<&[u8]> = vec![src.as_slice(), src.as_slice()];
    let nrows = coeffs.len();
    let mut rows = noise(ROW_LEN * nrows, 0xF20);
    let mut row = noise(ROW_LEN, 0xF30);

    ops::mul_add_scatter::<F>(&mut rows, ROW_LEN, coeffs, &src);
    ops::mul_add_gather::<F>(&mut row, coeffs, &refs);
    ops::mul_add_scatter_with::<F>(&mut rows, ROW_LEN, vector.as_ref(), &src);
    ops::mul_add_gather_with::<F>(&mut row, vector.as_ref(), &refs);
    ops::mul_into_gather_with::<F>(&mut row, vector.as_ref(), &refs);
    ops::mul_add_matrix_with::<F>(&mut rows, ROW_LEN, &matrix, &matrix_refs);
    ops::mul_into_matrix_with::<F>(&mut rows, ROW_LEN, &matrix, &matrix_refs);

    counted!("fallback prepared steady state allocated", {
        ops::mul_add_scatter_with::<F>(&mut rows, ROW_LEN, vector.as_ref(), &src);
        ops::mul_add_gather_with::<F>(&mut row, vector.as_ref(), &refs);
        ops::mul_into_gather_with::<F>(&mut row, vector.as_ref(), &refs);
        ops::mul_add_matrix_with::<F>(&mut rows, ROW_LEN, &matrix, &matrix_refs);
        ops::mul_into_matrix_with::<F>(&mut rows, ROW_LEN, &matrix, &matrix_refs);
    });
}

zero_alloc_test!(basis8_prepared_steady_state_allocates_nothing, {
    let coeffs: Vec<Elem<Norm8>> = (0..4u8)
        .map(|index| Elem::<Norm8>::from_raw(index.wrapping_mul(71)))
        .collect();
    assert_fallback_steady_state_zero_alloc(&coeffs);
});

zero_alloc_test!(custom_tower32_prepared_steady_state_allocates_nothing, {
    let coeffs: Vec<Elem<Custom32Row>> = (0..4u32)
        .map(|index| Elem::<Custom32Row>::from_raw(index.wrapping_mul(0x1F3B_5A79)))
        .collect();
    assert_fallback_steady_state_zero_alloc(&coeffs);
});

zero_alloc_test!(gf64_prepared_steady_state_allocates_nothing, {
    let coeffs: Vec<Elem<Gf64>> = (0..4u64)
        .map(|index| Elem::<Gf64>::from_raw(index.wrapping_mul(0x00C0_FFEE_00C0_FFEE)))
        .collect();
    assert_fallback_steady_state_zero_alloc(&coeffs);
});

zero_alloc_test!(mul_into_gather_steady_state_allocates_nothing, {
    let len = 96;
    noise_refs!(sources, refs, 8, len, 0x700);
    let coeffs: Vec<_> = (0..8)
        .map(|index| Elem::<Aes8>::from_raw((index as u8).wrapping_mul(37).wrapping_add(2)))
        .collect();
    let vector = ops::CoeffVec::<Aes8>::new(&coeffs);
    let mut dst = noise(len, 0x800);

    ops::mul_into_gather::<Aes8>(&mut dst, &coeffs, &refs);
    ops::mul_into_gather_with::<Aes8>(&mut dst, vector.as_ref(), &refs);

    counted!("one-shot gather allocated", {
        ops::mul_into_gather::<Aes8>(&mut dst, &coeffs, &refs);
    });
    counted!("prepared gather allocated", {
        ops::mul_into_gather_with::<Aes8>(&mut dst, vector.as_ref(), &refs);
    });
});

zero_alloc_test!(mul_gather_offsets_steady_state_allocates_nothing, {
    let len = 96;
    let region = noise(len * 6, 0x880);
    let offsets: Vec<u32> = (0..41).map(|i| ((i % 6) * len) as u32).collect();
    let coeffs: Vec<_> = (0..41)
        .map(|index| Elem::<Aes8>::from_raw((index as u8).wrapping_mul(37).wrapping_add(2)))
        .collect();
    let mut dst = noise(len, 0x890);

    ops::mul_add_gather_offsets::<Aes8>(&mut dst, &coeffs, &offsets, &region);
    ops::mul_into_gather_offsets::<Aes8>(&mut dst, &coeffs, &offsets, &region);

    counted!("offset gather accumulation allocated", {
        ops::mul_add_gather_offsets::<Aes8>(&mut dst, &coeffs, &offsets, &region);
    });
    counted!("offset gather overwrite allocated", {
        ops::mul_into_gather_offsets::<Aes8>(&mut dst, &coeffs, &offsets, &region);
    });
});

zero_alloc_test!(mul_into_matrix_steady_state_allocates_nothing, {
    const ROW_LEN: usize = 4096;
    const NROWS: usize = 4;
    const NTERMS: usize = 10;

    noise_refs!(sources, refs, NTERMS, ROW_LEN, 0x900);
    let coeff_sets: Vec<Vec<Elem<Aes8>>> = (0..NTERMS)
        .map(|term| {
            (0..NROWS)
                .map(|row| Elem::<Aes8>::from_raw(((term * 37 + row * 19 + 2) & 0xff) as u8))
                .collect()
        })
        .collect();
    let terms: Vec<(&[Elem<Aes8>], &[u8])> = coeff_sets
        .iter()
        .zip(&sources)
        .map(|(coeffs, src)| (coeffs.as_slice(), src.as_slice()))
        .collect();
    let flat: Vec<Elem<Aes8>> = coeff_sets.iter().flatten().copied().collect();
    let matrix = ops::CoeffMatrix::<Aes8>::from_source_major(NTERMS, NROWS, &flat);
    let mut rows = noise(ROW_LEN * NROWS, 0xa00);
    let stride = ROW_LEN + ROW_LEN / 2;
    let row_starts: Vec<usize> = (0..NROWS).map(|row| row * stride).collect();
    let mut frame = noise(stride * NROWS, 0xa01);

    ops::mul_into_matrix::<Aes8>(&mut rows, ROW_LEN, NROWS, &terms);
    ops::mul_into_matrix_with::<Aes8>(&mut rows, ROW_LEN, &matrix, &refs);
    ops::mul_into_matrix_at::<Aes8>(&mut frame, ROW_LEN, &row_starts, &terms);
    ops::mul_into_matrix_at_with::<Aes8>(&mut frame, ROW_LEN, &row_starts, &matrix, &refs);

    counted!("one-shot overwrite matrix allocated", {
        ops::mul_into_matrix::<Aes8>(&mut rows, ROW_LEN, NROWS, &terms);
    });
    counted!("prepared overwrite matrix allocated", {
        ops::mul_into_matrix_with::<Aes8>(&mut rows, ROW_LEN, &matrix, &refs);
    });
    counted!("scattered matrix steady state allocated", {
        ops::mul_into_matrix_at::<Aes8>(&mut frame, ROW_LEN, &row_starts, &terms);
        ops::mul_add_matrix_at::<Aes8>(&mut frame, ROW_LEN, &row_starts, &terms);
        ops::mul_into_matrix_at_with::<Aes8>(&mut frame, ROW_LEN, &row_starts, &matrix, &refs);
        ops::mul_add_matrix_at_with::<Aes8>(&mut frame, ROW_LEN, &row_starts, &matrix, &refs);
    });
});

zero_alloc_test!(
    mul_into_matrix_reed_solomon_chunk_boundary_allocates_nothing,
    {
        const ROW_LEN: usize = 4096;
        const NROWS: usize = 4;
        const NTERMS: usize = 33;

        let sources: Vec<Vec<u8>> = (0..NTERMS)
            .map(|index| noise(ROW_LEN, 0xb00 + index as u64))
            .collect();
        let coeff_sets: Vec<Vec<Elem<Rs8>>> = (0..NTERMS)
            .map(|term| {
                (0..NROWS)
                    .map(|row| Elem::<Rs8>::from_raw(((term * 41 + row * 23 + 3) & 0xff) as u8))
                    .collect()
            })
            .collect();
        let terms: Vec<(&[Elem<Rs8>], &[u8])> = coeff_sets
            .iter()
            .zip(&sources)
            .map(|(coeffs, src)| (coeffs.as_slice(), src.as_slice()))
            .collect();
        let mut rows = noise(ROW_LEN * NROWS, 0xc00);

        ops::mul_into_matrix::<Rs8>(&mut rows, ROW_LEN, NROWS, &terms);
        counted!("reed-solomon chunk-boundary matrix allocated", {
            ops::mul_into_matrix::<Rs8>(&mut rows, ROW_LEN, NROWS, &terms);
        });
    }
);

zero_alloc_test!(coeff_matrix_reed_solomon_steady_state_allocates_nothing, {
    const ROW_LEN: usize = 4096;
    const NROWS: usize = 4;
    const NTERMS: usize = 33;

    noise_refs!(sources, refs, NTERMS, ROW_LEN, 0xd00);
    let flat: Vec<Elem<Rs8>> = (0..NTERMS)
        .flat_map(|term| {
            (0..NROWS)
                .map(move |row| Elem::<Rs8>::from_raw(((term * 43 + row * 7 + 5) & 0xff) as u8))
        })
        .collect();
    let matrix = ops::CoeffMatrix::<Rs8>::from_source_major(NTERMS, NROWS, &flat);
    let mut rows = noise(ROW_LEN * NROWS, 0xe00);

    ops::mul_into_matrix_with::<Rs8>(&mut rows, ROW_LEN, &matrix, &refs);
    ops::mul_add_matrix_with::<Rs8>(&mut rows, ROW_LEN, &matrix, &refs);

    counted!("reed-solomon prepared overwrite matrix allocated", {
        ops::mul_into_matrix_with::<Rs8>(&mut rows, ROW_LEN, &matrix, &refs);
    });
    counted!("reed-solomon prepared accumulate matrix allocated", {
        ops::mul_add_matrix_with::<Rs8>(&mut rows, ROW_LEN, &matrix, &refs);
    });
});

fn assert_prime_steady_state_zero_alloc<F: FieldBuffer>(coeff: Elem<F>) {
    let len = 4096;
    let src = noise(len, 0x111);
    let b = noise(len, 0x222);
    let mut dst = noise(len, 0x333);
    let mut ew = vec![0u8; len];
    noise_refs!(sources, refs, 4, len, 0x400);
    let coeffs = vec![coeff; 4];

    ops::mul_add::<F>(&mut dst, coeff, &src);
    ops::mul_assign::<F>(&mut dst, coeff);
    ops::add_assign::<F>(&mut dst, &src);
    ops::sub_assign::<F>(&mut dst, &src);
    ops::mul_add_gather::<F>(&mut dst, &coeffs, &refs);
    ops::mul_elementwise_into::<F>(&mut ew, &src, &b);
    let mut scatter_rows = noise(4 * len, 0x444);
    ops::mul_add_scatter::<F>(&mut scatter_rows, len, &coeffs, &src);
    ops::mul_into_scatter::<F>(&mut scatter_rows, len, &coeffs, &src);

    counted!("prime steady-state op allocated", {
        ops::mul_add::<F>(&mut dst, coeff, &src);
        ops::mul_assign::<F>(&mut dst, coeff);
        ops::add_assign::<F>(&mut dst, &src);
        ops::sub_assign::<F>(&mut dst, &src);
        ops::mul_add_gather::<F>(&mut dst, &coeffs, &refs);
        ops::mul_elementwise_into::<F>(&mut ew, &src, &b);
        ops::mul_into_scatter::<F>(&mut scatter_rows, len, &coeffs, &src);
    });
}

zero_alloc_test!(mersenne31_steady_state_allocates_nothing, {
    assert_prime_steady_state_zero_alloc::<Mersenne31>(Elem::<Mersenne31>::from_raw(7));
});

zero_alloc_test!(goldilocks_steady_state_allocates_nothing, {
    assert_prime_steady_state_zero_alloc::<Goldilocks>(Elem::<Goldilocks>::from_raw(7));
});

zero_alloc_test!(residue_steady_state_allocates_nothing, {
    assert_prime_steady_state_zero_alloc::<ResiduePrime>(Elem::<ResiduePrime>::from_raw(7));
    assert_prime_steady_state_zero_alloc::<ResidueTwo>(Elem::<ResidueTwo>::ONE);
});

zero_alloc_test!(sub_into_steady_state_allocates_nothing, {
    let len = 4096;
    let a = noise(len, 0x1550);
    let b = noise(len, 0x1551);
    let mut dst = noise(len, 0x1552);

    ops::sub_into::<Mersenne31>(&mut dst, &a, &b);
    counted!("prime sub_into allocated", {
        ops::sub_into::<Mersenne31>(&mut dst, &a, &b);
    });

    ops::sub_into::<Aes8>(&mut dst, &a, &b);
    counted!("binary sub_into allocated", {
        ops::sub_into::<Aes8>(&mut dst, &a, &b);
    });
});

zero_alloc_test!(residue_prepared_steady_state_allocates_nothing, {
    let coeffs: Vec<Elem<ResiduePrime>> = (0..4u32)
        .map(|index| Elem::<ResiduePrime>::from_raw(index.wrapping_mul(71) + 1))
        .collect();
    assert_fallback_steady_state_zero_alloc::<ResiduePrime>(&coeffs);

    let src = noise(64, 0x1500);
    let mut dst = noise(64, 0x1501);
    let prepared = ops::Coeff::<ResiduePrime>::new(coeffs[2]);
    ops::mul_add_with::<ResiduePrime>(&mut dst, &prepared, &src);
    counted!("residue prepared reuse allocated", {
        ops::mul_add_with::<ResiduePrime>(&mut dst, &prepared, &src);
        ops::mul_into_with::<ResiduePrime>(&mut dst, &prepared, &src);
    });
});

zero_alloc_test!(residue_prepared_widths_steady_state_allocate_nothing, {
    fn warmed<F: FieldBuffer>(coeff: Elem<F>) {
        let row_len = 64 * F::BYTES;
        let src = noise(row_len, 0x1600);
        let mut dst = noise(row_len, 0x1601);
        let prepared = ops::Coeff::<F>::new(coeff);
        ops::mul_into_with::<F>(&mut dst, &prepared, &src);
        ops::mul_add_with::<F>(&mut dst, &prepared, &src);
        counted!("warmed residue prepared ops allocated", {
            ops::mul_into_with::<F>(&mut dst, &prepared, &src);
            ops::mul_add_with::<F>(&mut dst, &prepared, &src);
        });
    }
    warmed::<BytePrime>(Elem::<BytePrime>::from_raw(37));
    warmed::<ShortPrime>(Elem::<ShortPrime>::from_raw(41_000));
    warmed::<ResiduePrime>(Elem::<ResiduePrime>::from_raw(123_456_789));
    warmed::<FullPrime>(Elem::<FullPrime>::from_raw(4_000_000_007));
    warmed::<WidePrime>(Elem::<WidePrime>::from_raw(0xFFFF_FFFF_FFFF_FFC4));
    warmed::<ResidueTwo>(Elem::<ResidueTwo>::ONE);

    let row_len = 64 * ResiduePrime::BYTES;
    let sources = [noise(row_len, 0x1610), noise(row_len, 0x1611)];
    let refs: [&[u8]; 2] = [&sources[0], &sources[1]];
    let flat = [3u32, 5, 7, 11].map(Elem::<ResiduePrime>::from_raw);
    let matrix = ops::CoeffMatrix::<ResiduePrime>::from_source_major(2, 2, &flat);
    let mut rows = noise(row_len * 2, 0x1612);
    ops::mul_into_matrix_with::<ResiduePrime>(&mut rows, row_len, &matrix, &refs);
    counted!("residue overwrite matrix allocated", {
        ops::mul_into_matrix_with::<ResiduePrime>(&mut rows, row_len, &matrix, &refs);
    });
});

zero_alloc_test!(residue_delayed_matrix_steady_state_allocates_nothing, {
    const SOURCES: usize = 16;
    let row_len = 64 * DelayedPrime::BYTES;
    noise_refs!(sources, refs, SOURCES, row_len, 0x1620);
    let flat: Vec<Elem<DelayedPrime>> = (0..4 * SOURCES as u32)
        .map(|index| Elem::<DelayedPrime>::from_raw(index.wrapping_mul(71) + 1))
        .collect();
    let matrix = ops::CoeffMatrix::<DelayedPrime>::from_source_major(SOURCES, 4, &flat);
    let mut rows = noise(row_len * 4, 0x1623);
    ops::mul_into_matrix_with::<DelayedPrime>(&mut rows, row_len, &matrix, &refs);
    ops::mul_add_matrix_with::<DelayedPrime>(&mut rows, row_len, &matrix, &refs);
    counted!("residue delayed matrix allocated", {
        ops::mul_into_matrix_with::<DelayedPrime>(&mut rows, row_len, &matrix, &refs);
        ops::mul_add_matrix_with::<DelayedPrime>(&mut rows, row_len, &matrix, &refs);
    });
});

zero_alloc_test!(residue_fallback_matrix_steady_state_allocates_nothing, {
    let row_len = 64 * ResiduePrime::BYTES;
    noise_refs!(sources, refs, 3, row_len, 0x1630);
    let flat: Vec<Elem<ResiduePrime>> = (0..3u32)
        .map(|index| Elem::<ResiduePrime>::from_raw(index.wrapping_mul(71) + 1))
        .collect();
    let matrix = ops::CoeffMatrix::<ResiduePrime>::from_source_major(3, 1, &flat);
    let mut rows = noise(row_len, 0x1633);
    ops::mul_into_matrix_with::<ResiduePrime>(&mut rows, row_len, &matrix, &refs);
    ops::mul_add_matrix_with::<ResiduePrime>(&mut rows, row_len, &matrix, &refs);
    counted!("residue fallback matrix allocated", {
        ops::mul_into_matrix_with::<ResiduePrime>(&mut rows, row_len, &matrix, &refs);
        ops::mul_add_matrix_with::<ResiduePrime>(&mut rows, row_len, &matrix, &refs);
    });
});

zero_alloc_test!(bits_steady_state_allocates_nothing, {
    let bits = 4096;
    let len = ops::bits::bytes_for(bits);
    let a = noise(len, 0x100);
    let b = noise(len, 0x200);
    let mut dst = noise(len, 0x300);
    let mut byte_view = noise(bits, 0x500);
    noise_refs!(sources, refs, 4, len, 0x400);

    ops::bits::xor_assign(&mut dst, &a);
    ops::bits::xor_range(&mut dst, bits, 100, 4000, &a);
    ops::bits::copy_range_into(&mut dst, bits, 100..1000, bits, 200, &a);
    ops::bits::and_into(&mut dst, &a, &b);
    ops::bits::and_assign(&mut dst, &a);
    ops::bits::andnot_assign(&mut dst, &a);
    ops::bits::clear_range(&mut dst, bits, 0, 64);
    ops::bits::set_range(&mut dst, bits, 0, 64);
    let _ = ops::bits::weight(&dst, bits);
    let _ = ops::bits::is_zero(&dst, bits);
    let _ = ops::bits::dot_product(&dst, &a, bits);
    ops::bits::xor_gather(&mut dst, bits, 0b0101, &refs);
    ops::bits::pack_bytes_into(&mut dst, &byte_view);
    ops::bits::unpack_bytes_into(&mut byte_view, &dst);

    counted!("bits steady-state op allocated", {
        ops::bits::xor_assign(&mut dst, &a);
        ops::bits::xor_range(&mut dst, bits, 100, 4000, &a);
        ops::bits::copy_range_into(&mut dst, bits, 100..1000, bits, 200, &a);
        ops::bits::and_into(&mut dst, &a, &b);
        ops::bits::and_assign(&mut dst, &a);
        ops::bits::andnot_assign(&mut dst, &a);
        ops::bits::clear_range(&mut dst, bits, 0, 64);
        ops::bits::set_range(&mut dst, bits, 0, 64);
        let _ = ops::bits::weight(&dst, bits);
        let _ = ops::bits::is_zero(&dst, bits);
        let _ = ops::bits::dot_product(&dst, &a, bits);
        ops::bits::xor_gather(&mut dst, bits, 0b0101, &refs);
        ops::bits::pack_bytes_into(&mut dst, &byte_view);
        ops::bits::unpack_bytes_into(&mut byte_view, &dst);
    });
});

zero_alloc_test!(add_assign_rows_steady_state_allocates_nothing, {
    let row_len = 256;
    let len = row_len * 8;
    let src = noise(len, 0xa00);
    let mut dst = noise(len, 0xa01);
    let src_p = noise(len, 0xa02);
    let mut dst_p = noise(len, 0xa03);

    ops::add_assign_rows::<Aes8>(&mut dst, row_len, &src);
    ops::add_assign_rows::<Mersenne31>(&mut dst_p, row_len, &src_p);
    ops::sub_assign_rows::<Aes8>(&mut dst, row_len, &src);
    ops::sub_assign_rows::<Mersenne31>(&mut dst_p, row_len, &src_p);

    counted!("row-interleaved binary add allocated", {
        ops::add_assign_rows::<Aes8>(&mut dst, row_len, &src);
        ops::sub_assign_rows::<Aes8>(&mut dst, row_len, &src);
    });
    counted!("prime-field row add allocated", {
        ops::add_assign_rows::<Mersenne31>(&mut dst_p, row_len, &src_p);
        ops::sub_assign_rows::<Mersenne31>(&mut dst_p, row_len, &src_p);
    });
});

zero_alloc_test!(embedding_construction_and_application_allocate_nothing, {
    let byte_tower = Embedding::<Aes8, Gf64>::canonical().unwrap();
    let fanpaar_tower = Embedding::<FanPaar8Row, Gf64>::canonical().unwrap();
    let absolute = Embedding::<Gf1, Gf64>::canonical().unwrap();
    let prime = Embedding::<Mersenne31, QuadMersenne31>::canonical().unwrap();
    let source = Elem::<Aes8>::from_raw(0x53);
    let target = Elem::<Gf64>::from_raw(u64::MAX);

    let lifted = byte_tower.embed(source);
    let _ = byte_tower.contains(lifted);
    let _ = byte_tower.restrict(lifted);
    let _ = byte_tower.frobenius(target);
    let _ = byte_tower.trace(target);
    let _ = byte_tower.norm(target);
    let _ = fanpaar_tower.trace(target);
    let _ = absolute.norm(target);
    let fanpaar_pair = Isomorphism::<FanPaar64Field, Gf64>::canonical().unwrap();
    let source_pair = Elem::<FanPaar64Field>::from_raw(u64::MAX);
    let _ = fanpaar_pair.apply(source_pair);
    let _ = fanpaar_pair.unapply(target);

    counted!("embedding construction allocated", {
        let _ = Embedding::<Aes8, Gf64>::canonical().unwrap();
        let _ = Embedding::<FanPaar8Row, Gf64>::canonical().unwrap();
        let _ = Embedding::<Gf1, Gf64>::canonical().unwrap();
        let _ = Isomorphism::<FanPaar64Field, Gf64>::canonical().unwrap();
    });

    counted!("embedding application allocated", {
        let lifted_prime = prime.embed(std::hint::black_box(Elem::<Mersenne31>::ONE));
        assert_eq!(lifted_prime.to_raw(), [1, 0]);
        let lifted = byte_tower.embed(source);
        let _ = byte_tower.contains(lifted);
        let _ = byte_tower.restrict(lifted);
        let _ = byte_tower.frobenius(target);
        let _ = byte_tower.trace(target);
        let _ = byte_tower.norm(target);
        let _ = Embedding::<Aes8, Gf64>::image_count();
        let _ = byte_tower.relative_degree();
        let _ = fanpaar_tower.trace(target);
        let _ = fanpaar_tower.norm(target);
        let _ = absolute.trace(target);
        let _ = absolute.norm(target);
        let rebuilt = Embedding::<Aes8, Gf64>::from_images(byte_tower.to_images()).unwrap();
        let _ = Embedding::<Aes8, Gf64>::source_generator(0);
        let wide = Isomorphism::<Gf64, Gf64>::canonical().unwrap();
        let _ = rebuilt.then(&wide);
        let byte_iso = Isomorphism::<Aes8, Aes8>::canonical().unwrap();
        let _ = byte_iso.then(&byte_tower);
        let iso = Isomorphism::<Gf64, Gf64>::canonical().unwrap();
        let _ = iso.apply(target);
        let _ = iso.unapply(target);
        let _ = iso.inverse();
        let _ = iso.to_images();
        let _ = Isomorphism::<Gf64, Gf64>::from_images(iso.to_images()).unwrap();
        let _ = iso.then(&iso);
        let qiso = Isomorphism::<QuadMersenne31, QuadMersenne31>::canonical().unwrap();
        let z = Elem::<QuadMersenne31>::from_raw([3, 5]);
        let _ = qiso.apply(z);
        let _ = qiso.unapply(qiso.apply(z));
        let _ = qiso.inverse();
        let _ = qiso.to_images();
    });
});

#[allow(clippy::too_many_lines)]
fn assert_extension_packed_surface_zero_alloc<F: FieldBuffer>(coeff: Elem<F>) {
    let row_len = 64;
    let src = noise(row_len, 0x611);
    let other = noise(row_len, 0x622);
    let mut dst = noise(row_len, 0x633);
    let mut gather_dst = noise(row_len, 0x644);
    let mut ew = noise(row_len, 0x655);
    let region = noise(4 * row_len, 0x666);
    noise_refs!(sources, refs, 4, row_len, 0x671);
    let coeffs = [coeff; 4];
    let ones = [Elem::<F>::ONE; 4];
    let mut scatter_rows = noise(4 * row_len, 0x681);
    let mut matrix_rows = noise(4 * row_len, 0x682);
    let mut at_rows = noise(4 * row_len, 0x683);
    let row_starts = [0, row_len, 2 * row_len, 3 * row_len];
    let offsets = [0u32, 64, 128, 192];
    let terms = [(&coeffs[..], &src[..]), (&ones[..], &other[..])];
    let prepared = ops::Coeff::<F>::new(coeff);
    let vector = ops::CoeffVec::<F>::new(&coeffs);
    let flat = [coeff; 8];
    let matrix = ops::CoeffMatrix::<F>::from_source_major(2, 4, &flat);
    let matrix_refs: [&[u8]; 2] = [&src, &other];

    ops::add_assign::<F>(&mut dst, &src);
    ops::add_assign_rows::<F>(&mut dst, row_len, &src);
    ops::add_gather_offsets::<F>(&mut dst, &offsets, &region);
    ops::sub_assign::<F>(&mut dst, &src);
    ops::sub_assign_rows::<F>(&mut dst, row_len, &src);
    ops::mul_add::<F>(&mut dst, coeff, &src);
    ops::mul_into::<F>(&mut ew, coeff, &src);
    ops::mul_assign::<F>(&mut ew, coeff);
    ops::mul_add_scatter::<F>(&mut scatter_rows, row_len, &coeffs, &src);
    ops::mul_into_scatter::<F>(&mut scatter_rows, row_len, &coeffs, &src);
    ops::mul_add_gather::<F>(&mut gather_dst, &coeffs, &refs);
    ops::mul_into_gather::<F>(&mut gather_dst, &coeffs, &refs);
    ops::mul_add_matrix::<F>(&mut matrix_rows, row_len, 4, &terms);
    ops::mul_into_matrix::<F>(&mut matrix_rows, row_len, 4, &terms);
    ops::mul_into_matrix_at::<F>(&mut at_rows, row_len, &row_starts, &terms);
    ops::mul_elementwise_into::<F>(&mut ew, &src, &other);
    ops::mul_elementwise_assign::<F>(&mut ew, &other);
    ops::add_assign_scalar::<F>(&mut dst, coeff);
    ops::sub_assign_scalar::<F>(&mut dst, coeff);
    ops::mul_add_with::<F>(&mut dst, &prepared, &src);
    ops::mul_into_with::<F>(&mut dst, &prepared, &src);
    ops::mul_assign_with::<F>(&mut dst, &prepared);
    ops::mul_add_scatter_with::<F>(&mut scatter_rows, row_len, vector.as_ref(), &src);
    ops::mul_add_gather_with::<F>(&mut gather_dst, vector.as_ref(), &refs);
    ops::mul_into_gather_with::<F>(&mut gather_dst, vector.as_ref(), &refs);
    ops::mul_add_matrix_with::<F>(&mut matrix_rows, row_len, &matrix, &matrix_refs);
    ops::mul_add_matrix_at_with::<F>(&mut at_rows, row_len, &row_starts, &matrix, &matrix_refs);
    ops::mul_into_matrix_at_with::<F>(&mut at_rows, row_len, &row_starts, &matrix, &matrix_refs);

    counted!("generic extension packed surface allocated", {
        ops::add_assign::<F>(&mut dst, &src);
        ops::add_assign_rows::<F>(&mut dst, row_len, &src);
        ops::add_gather_offsets::<F>(&mut dst, &offsets, &region);
        ops::sub_assign::<F>(&mut dst, &src);
        ops::sub_assign_rows::<F>(&mut dst, row_len, &src);
        ops::mul_add::<F>(&mut dst, coeff, &src);
        ops::mul_into::<F>(&mut ew, coeff, &src);
        ops::mul_assign::<F>(&mut ew, coeff);
        ops::mul_add_scatter::<F>(&mut scatter_rows, row_len, &coeffs, &src);
        ops::mul_into_scatter::<F>(&mut scatter_rows, row_len, &coeffs, &src);
        ops::mul_add_gather::<F>(&mut gather_dst, &coeffs, &refs);
        ops::mul_into_gather::<F>(&mut gather_dst, &coeffs, &refs);
        ops::mul_add_matrix::<F>(&mut matrix_rows, row_len, 4, &terms);
        ops::mul_into_matrix::<F>(&mut matrix_rows, row_len, 4, &terms);
        ops::mul_into_matrix_at::<F>(&mut at_rows, row_len, &row_starts, &terms);
        ops::mul_elementwise_into::<F>(&mut ew, &src, &other);
        ops::mul_elementwise_assign::<F>(&mut ew, &other);
        ops::add_assign_scalar::<F>(&mut dst, coeff);
        ops::sub_assign_scalar::<F>(&mut dst, coeff);
        ops::mul_add_with::<F>(&mut dst, &prepared, &src);
        ops::mul_into_with::<F>(&mut dst, &prepared, &src);
        ops::mul_assign_with::<F>(&mut dst, &prepared);
        ops::mul_add_scatter_with::<F>(&mut scatter_rows, row_len, vector.as_ref(), &src);
        ops::mul_add_gather_with::<F>(&mut gather_dst, vector.as_ref(), &refs);
        ops::mul_into_gather_with::<F>(&mut gather_dst, vector.as_ref(), &refs);
        ops::mul_add_matrix_with::<F>(&mut matrix_rows, row_len, &matrix, &matrix_refs);
        ops::mul_add_matrix_at_with::<F>(&mut at_rows, row_len, &row_starts, &matrix, &matrix_refs);
        ops::mul_into_matrix_at_with::<F>(
            &mut at_rows,
            row_len,
            &row_starts,
            &matrix,
            &matrix_refs,
        );
    });
}

zero_alloc_test!(generic_extension_rows_steady_state_allocate_nothing, {
    assert_extension_packed_surface_zero_alloc::<Gf49Row>(Elem::<Gf49Row>::from_raw([3, 5]));
    assert_extension_packed_surface_zero_alloc::<Packed16Row>(Elem::<Packed16Row>::from_raw(
        0x1B70,
    ));
});

zero_alloc_test!(bulk_dot_product_steady_state_allocates_nothing, {
    let a = noise(1024, 0xd20);
    let b = noise(1024, 0xd21);
    let a31 = noise(1020, 0xd22);
    let b31 = noise(1020, 0xd23);
    let _ = ops::dot_product::<Aes8>(&a, &b);
    let _ = ops::dot_product::<Mersenne31>(&a31, &b31);
    let _ = ops::dot_product::<Goldilocks>(&a, &b);

    counted!("byte-lane dot product allocated", {
        let _ = ops::dot_product::<Aes8>(&a, &b);
        let _ = ops::dot_product::<Mersenne31>(&a31, &b31);
        let _ = ops::dot_product::<Goldilocks>(&a, &b);
        let _ = ops::dot_product::<ResiduePrime>(&a31, &b31);
    });
});

zero_alloc_test!(inv_div_rows_steady_state_allocate_nothing, {
    let src = noise(512, 0xe20);
    let num = noise(512, 0xe21);
    let den = noise(512, 0xe22);
    let mut dst = noise(512, 0xe23);
    let mut dst_assign = noise(512, 0xe24);
    let mut dst_div = noise(512, 0xe25);
    let mut dst31 = noise(1020, 0xe26);
    let src31 = noise(1020, 0xe27);
    let num_g = noise(512, 0xe28);
    let den_g = noise(512, 0xe29);

    ops::inv_into::<Aes8>(&mut dst, &src);
    ops::inv_assign::<Aes8>(&mut dst_assign);
    ops::div_elementwise_into::<Aes8>(&mut dst_div, &num, &den);
    ops::div_elementwise_assign::<Aes8>(&mut dst_div, &den);
    ops::inv_into::<Mersenne31>(&mut dst31, &src31);
    ops::div_elementwise_into::<Goldilocks>(&mut dst_div, &num_g, &den_g);
    ops::inv_assign::<ResiduePrime>(&mut dst);

    counted!("batch reciprocal/division rows allocated", {
        ops::inv_into::<Aes8>(&mut dst, &src);
        ops::inv_assign::<Aes8>(&mut dst_assign);
        ops::div_elementwise_into::<Aes8>(&mut dst_div, &num, &den);
        ops::div_elementwise_assign::<Aes8>(&mut dst_div, &den);
        ops::inv_into::<Mersenne31>(&mut dst31, &src31);
        ops::div_elementwise_into::<Goldilocks>(&mut dst_div, &num_g, &den_g);
        ops::inv_assign::<ResiduePrime>(&mut dst);
    });
});

zero_alloc_test!(fan_paar8_multi_row_steady_state_allocates_nothing, {
    let coeff = Elem::<FanPaar8Row>::from_raw(0x8d);
    let row_len = 128;
    let nrows = 8;
    let src = noise(row_len, 0x7a1);
    noise_refs!(sources, refs, 4, row_len, 0x7a2);
    let coeffs = [coeff; 8];
    let ones = [Elem::<FanPaar8Row>::ONE; 8];
    let gather_coeffs = [coeff; 4];
    let mut scatter_rows = noise(nrows * row_len, 0x7a6);
    let mut matrix_rows = noise(nrows * row_len, 0x7a7);
    let mut gather_dst = noise(row_len, 0x7a8);
    let terms = [(&coeffs[..], &src[..]), (&ones[..], refs[0])];

    ops::mul_add_scatter::<FanPaar8Row>(&mut scatter_rows, row_len, &coeffs, &src);
    ops::mul_add_gather::<FanPaar8Row>(&mut gather_dst, &gather_coeffs, &refs);
    ops::mul_add_matrix::<FanPaar8Row>(&mut matrix_rows, row_len, nrows, &terms);

    counted!("Fan-Paar byte multi-row operations allocated", {
        ops::mul_add_scatter::<FanPaar8Row>(&mut scatter_rows, row_len, &coeffs, &src);
        ops::mul_add_gather::<FanPaar8Row>(&mut gather_dst, &gather_coeffs, &refs);
        ops::mul_add_matrix::<FanPaar8Row>(&mut matrix_rows, row_len, nrows, &terms);
    });
});

zero_alloc_test!(
    fan_paar8_prepared_multi_row_steady_state_allocates_nothing,
    {
        let coeff = Elem::<FanPaar8Row>::from_raw(0x8d);
        let row_len = 128;
        let nrows = 8;
        let src = noise(row_len, 0x7b1);
        noise_refs!(sources, refs, 3, row_len, 0x7b2);
        let coeffs = [coeff; 8];
        let gather_coeffs = [coeff; 3];
        let gather_vector = ops::CoeffVec::<FanPaar8Row>::new(&gather_coeffs);
        let vector = ops::CoeffVec::<FanPaar8Row>::new(&coeffs);
        let flat: Vec<Elem<FanPaar8Row>> = (0..refs.len())
            .flat_map(|_| coeffs.iter().copied())
            .collect();
        let matrix = ops::CoeffMatrix::<FanPaar8Row>::from_source_major(refs.len(), nrows, &flat);
        let mut scatter_rows = noise(nrows * row_len, 0x7b5);
        let mut matrix_rows = noise(nrows * row_len, 0x7b6);
        let mut gather_dst = noise(row_len, 0x7b7);

        ops::mul_add_scatter_with::<FanPaar8Row>(&mut scatter_rows, row_len, vector.as_ref(), &src);
        ops::mul_add_gather_with::<FanPaar8Row>(&mut gather_dst, gather_vector.as_ref(), &refs);
        ops::mul_add_matrix_with::<FanPaar8Row>(&mut matrix_rows, row_len, &matrix, &refs);

        counted!("Fan-Paar byte prepared multi-row operations allocated", {
            ops::mul_add_scatter_with::<FanPaar8Row>(
                &mut scatter_rows,
                row_len,
                vector.as_ref(),
                &src,
            );
            ops::mul_add_gather_with::<FanPaar8Row>(&mut gather_dst, gather_vector.as_ref(), &refs);
            ops::mul_add_matrix_with::<FanPaar8Row>(&mut matrix_rows, row_len, &matrix, &refs);
        });
    }
);

zero_alloc_test!(flat_polynomial_rows_steady_state_allocate_nothing, {
    let src = noise(1024, 0xf40);
    let mut dst = noise(1024, 0xf41);
    let mut dirty = noise(1024, 0xf42);
    let mut copied = noise(1024, 0xf43);
    let coeff12 = Elem::<F12>::from_index(0x9AB).expect("index below the order");
    let coeff13 = Elem::<F13>::from_index(0x1A5B).expect("index below the order");

    ops::mul_add::<F12>(&mut dst, coeff12, &src);
    ops::mul_add::<F13>(&mut dst, coeff13, &src);
    assert!(!ops::is_zero::<F12>(&dirty));
    ops::canonicalize_into::<F12>(&mut copied, &dirty);
    ops::canonicalize_assign::<F12>(&mut dirty);

    counted!("flat polynomial rows allocated", {
        ops::mul_add::<F12>(&mut dst, coeff12, &src);
        ops::mul_add::<F13>(&mut dst, coeff13, &src);
        let _ = ops::is_zero::<F12>(&dst);
        let _ = ops::is_equal::<F12>(&dst, &src);
        ops::canonicalize_into::<F13>(&mut copied, &dirty);
        ops::canonicalize_assign::<F13>(&mut dirty);
    });
});

zero_alloc_test!(inv_assign_scratch_steady_state_allocates_nothing, {
    fn check<F: Field>(tag: &str) {
        let mut values: Vec<Elem<F>> = (0..9usize)
            .map(|index| {
                if index % 3 == 2 {
                    Elem::<F>::ZERO
                } else {
                    Elem::<F>::from_index((index as u64 % 3) + 1).expect("index below the order")
                }
            })
            .collect();
        let mut scratch: Vec<Elem<F>> = vec![Elem::<F>::ZERO; values.len() + 3];
        ops::inv_assign_scratch(&mut values, &mut scratch);
        let allocations = count_allocations(|| ops::inv_assign_scratch(&mut values, &mut scratch));
        assert_eq!(allocations, 0, "{tag}: inv_assign_scratch allocated");
    }
    check::<Goldilocks>("goldilocks");
    check::<Aes8>("aes8");
    check::<FanPaar2>("fanpaar2");
});

zero_alloc_test!(butterfly_steady_state_does_not_allocate, {
    let mut low = noise(128, 0xB01);
    let mut high = noise(128, 0xB02);
    let c16 = Elem::<Gf16>::from_raw(0x1234);
    let c64 = Elem::<Gf64>::from_raw(0x00C0_FFEE_00C0_FFEE);
    let prepared16 = ops::Coeff::<Gf16>::new(c16);
    let prepared64 = ops::Coeff::<Gf64>::new(c64);

    ops::butterfly_additive_forward_assign::<Gf16>(&mut low, &mut high, c16);
    ops::butterfly_additive_inverse_assign::<Gf64>(&mut low, &mut high, c64);

    counted!("butterfly steady state allocated", {
        ops::butterfly_additive_forward_assign::<Gf16>(&mut low, &mut high, c16);
        ops::butterfly_additive_forward_assign_with::<Gf16>(&mut low, &mut high, &prepared16);
        ops::butterfly_additive_inverse_assign::<Gf16>(&mut low, &mut high, c16);
        ops::butterfly_additive_inverse_assign_with::<Gf16>(&mut low, &mut high, &prepared16);
        ops::butterfly_additive_inverse_assign::<Gf64>(&mut low, &mut high, c64);
        ops::butterfly_additive_inverse_assign_with::<Gf64>(&mut low, &mut high, &prepared64);
        ops::butterfly_additive_forward_assign_with::<Gf64>(&mut low, &mut high, &prepared64);
    });
});

zero_alloc_test!(butterfly_stage_steady_state_allocates_nothing, {
    fn run<F: FieldBuffer>(row_len: usize, half: usize, seed: u64) {
        let elems = 2 * half * (row_len / F::BYTES);
        let mut rows = noise(elems * F::BYTES, seed);
        let twiddles: Vec<Elem<F>> = (0..half)
            .map(|j| Elem::<F>::from_index(((j as u64) % 2) + 1).unwrap_or(Elem::<F>::ONE))
            .collect();
        let vector = ops::CoeffVec::<F>::new(&twiddles);
        let view = vector.as_ref();

        let (lo, hi) = rows.split_at_mut(half * row_len);
        ops::butterfly_dit_assign_rows::<F>(lo, hi, row_len, &twiddles);
        ops::butterfly_dit_assign_rows_with::<F>(lo, hi, row_len, view);
        let _ = view.slice(0..half);

        counted!("butterfly stage allocated", {
            let (lo, hi) = rows.split_at_mut(half * row_len);
            ops::butterfly_dit_assign_rows::<F>(lo, hi, row_len, &twiddles);
            ops::butterfly_dit_assign_rows_with::<F>(lo, hi, row_len, view);
            let _ = view.slice(0..half);
            let _ = view.slice(1..half);
            let _ = view.slice(0..view.len() + 1);
        });
    }

    run::<ResiduePrime>(64, 4, 0xB10);
    run::<BatchPrime>(64, 33, 0xB11);
    run::<Mersenne31>(64, 2, 0xB12);
    run::<Goldilocks>(64, 2, 0xB13);
    run::<QuadMersenne31>(64, 2, 0xB14);
    run::<Gf16>(64, 2, 0xB15);
    run::<FanPaar8Row>(32, 2, 0xB16);
    run::<ResidueTwo>(64, 2, 0xB17);
});

zero_alloc_test!(wave_b_ops_steady_state_allocate_nothing, {
    fn run_matrix_rows_and_horner<F: FieldBuffer>(row_len: usize, seed: u64) {
        const NSRCS: usize = 4;
        const NROWS: usize = 3;
        noise_refs!(srcs_owned, srcs, NSRCS, row_len, seed);
        let coeff_bytes = noise(NSRCS * NROWS * F::BYTES, seed ^ 0x42);
        let elems: Vec<Elem<F>> = coeff_bytes.chunks_exact(F::BYTES).map(F::decode).collect();
        let matrix = ops::CoeffMatrix::<F>::from_source_major(NSRCS, NROWS, &elems);
        let mut rows: Vec<Vec<u8>> = (0..NROWS)
            .map(|r| noise(row_len, seed ^ ((r + 16) as u64)))
            .collect();
        let mut dsts: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();

        let gather_coeffs = &elems[..NSRCS];
        let gather_vec = ops::CoeffVec::<F>::new(gather_coeffs);
        let mut gdst = noise(row_len, seed ^ 0x77);
        let mut cont_rows = noise(row_len * NROWS, seed ^ 0x88);
        let points = noise(row_len, seed ^ 0x99);
        let poly_coeffs = noise(6 * F::BYTES, seed ^ 0xaa);
        let mut horner_dst = noise(row_len, seed ^ 0xbb);

        ops::mul_add_matrix_rows_with::<F>(&mut dsts, &matrix, &srcs);
        ops::mul_into_matrix_rows_with::<F>(&mut dsts, &matrix, &srcs);
        ops::mul_add_gather::<F>(&mut gdst, gather_coeffs, &srcs);
        ops::mul_into_gather_with::<F>(&mut gdst, gather_vec.as_ref(), &srcs);
        ops::mul_into_matrix_with::<F>(&mut cont_rows, row_len, &matrix, &srcs);
        ops::horner_lanes_into::<F>(&mut horner_dst, &points, &poly_coeffs);

        let allocations = count_allocations(|| {
            ops::mul_add_matrix_rows_with::<F>(&mut dsts, &matrix, &srcs);
            ops::mul_into_matrix_rows_with::<F>(&mut dsts, &matrix, &srcs);
            ops::mul_add_gather::<F>(&mut gdst, gather_coeffs, &srcs);
            ops::mul_into_gather_with::<F>(&mut gdst, gather_vec.as_ref(), &srcs);
            ops::mul_into_matrix_with::<F>(&mut cont_rows, row_len, &matrix, &srcs);
            ops::horner_lanes_into::<F>(&mut horner_dst, &points, &poly_coeffs);
        });
        assert_eq!(allocations, 0, "{}: Wave B ops allocated", F::NAME);
    }

    run_matrix_rows_and_horner::<Aes8>(160, 0xC001);
    run_matrix_rows_and_horner::<Rs8>(160, 0xC002);
    run_matrix_rows_and_horner::<Gf16>(160, 0xC003);
    run_matrix_rows_and_horner::<Mersenne31>(160, 0xC004);
    run_matrix_rows_and_horner::<Goldilocks>(160, 0xC005);
});
