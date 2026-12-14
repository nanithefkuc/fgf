#![cfg(feature = "std")]

use fgf::binary::{AES, RS};
use fgf::binary::{FanPaar2, FanPaar8, FanPaar64, Normal, Polynomial, Rijndael16, Rijndael64};
use fgf::extension::{Components, Extension, ExtensionSpec, Packed, QuadMersenne31, Relation};
use fgf::maps::{Embedding, Isomorphism};
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField, ops};

#[path = "common/zero_alloc.rs"]
mod common;
use common::{TEST_LOCK, count_allocations, noise};

#[cfg(all(feature = "simd", feature = "internals", target_arch = "x86_64"))]
#[path = "zero_alloc/internals.rs"]
mod internals;

type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
type Rs8 = FiniteField<2, 8, Polynomial<RS>>;
type Normal8 = FiniteField<2, 8, Normal<0x11B, 0x20>>;
type Gf1 = FiniteField<2, 1, Polynomial<3>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
type FanPaar8Row = FiniteField<2, 8, Extension<FanPaar8, 2>>;
type FanPaar64Field = FiniteField<2, 64, Extension<FanPaar64, 2>>;
type ResiduePrime = FiniteField<1_000_000_007, 1, Residue>;
type ResidueTwo = FiniteField<2, 1, Residue>;

/// One zero-allocation test body under the shared allocation lock. The lock
/// serialises the counted tests so a neighbouring test's allocation cannot
/// race into the window.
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

/// One counted steady-state window: the body must allocate nothing.
macro_rules! counted {
    ($msg:literal, $body:block) => {
        let allocations = count_allocations(|| $body);
        assert_eq!(allocations, 0, $msg);
    };
}

/// Source buffers and their slice views, the shape the gather and matrix
/// routes consume.
macro_rules! noise_refs {
    ($sources:ident, $refs:ident, $count:expr, $len:expr, $seed:expr) => {
        let $sources: Vec<Vec<u8>> = (0..$count)
            .map(|index| noise($len, $seed + index as u64))
            .collect();
        let $refs: Vec<&[u8]> = $sources.iter().map(Vec::as_slice).collect();
    };
}

/// A custom degree-32 extension over GF(2^16): `t^2 + t + 0x2001`, distinct
/// from every pinned presentation.
#[derive(Clone, Copy)]
struct Custom32Spec;
impl ExtensionSpec<2> for Custom32Spec {
    type Base = Gf16;
    type Storage = Packed<u32>;
    const NAME: &'static str = "custom GF(2^32) extension";
    const RELATION: Relation = Relation::from_binary_words::<Gf16>(&[0x2001, 0x0001]);
}
type Custom32Row = FiniteField<2, 32, Extension<Custom32Spec, 2>>;

/// A generic odd-characteristic extension row: GF(49) as `t^2 - 3` over
/// the residue row at seven, component storage with a byte form.
#[derive(Clone, Copy)]
struct Gf49Spec;
impl ExtensionSpec<2> for Gf49Spec {
    type Base = FiniteField<7, 1>;
    type Storage = Components;
    const NAME: &'static str = "GF(49)";
    const RELATION: Relation = Relation::from_coordinates(&[4, 0]);
}
type Gf49Row = FiniteField<7, 2, Extension<Gf49Spec, 2>>;

/// A generic characteristic-two extension row: GF(2^16) as `t^2 + t +
/// 0x21` over the AES field, packed storage, distinct from every pinned
/// presentation.
#[derive(Clone, Copy)]
struct Packed16Spec;
impl ExtensionSpec<2> for Packed16Spec {
    type Base = Aes8;
    type Storage = Packed<u16>;
    const NAME: &'static str = "GF(2^16)";
    const RELATION: Relation = Relation::from_binary_words::<Aes8>(&[0x21, 0x01]);
}
type Packed16Row = FiniteField<2, 16, Extension<Packed16Spec, 2>>;

/// The whole checked steady-state surface for one row: every borrowed and
/// prepared operation the public surface serves, warmed once and then run
/// inside one counted window. Preparation happens outside the counted
/// interval; the window proves the reused application paths allocate nothing.
/// Result validation lives in the other test files; this helper proves only
/// the allocation contract.
#[allow(clippy::too_many_lines)]
fn assert_steady_state_zero_alloc<F: FieldBuffer>(coeff: Elem<F>) {
    let row_len = 1024;
    let src = noise(row_len, 0x111);
    let other = noise(row_len, 0x222);
    let mut dst = noise(row_len, 0x333);
    let mut overwrite = noise(row_len, 0x334);
    let mut ew = vec![0u8; row_len];
    noise_refs!(sources, refs, 4, row_len, 0x400);
    let coeffs = [coeff; 4];
    let ones = [Elem::<F>::ONE; 4];
    let terms = [(&coeffs[..], &src[..]), (&ones[..], &other[..])];
    let mut scatter_rows = noise(4 * row_len, 0x500);
    let mut matrix_rows = noise(4 * row_len, 0x501);
    let mut at_rows = noise(4 * row_len, 0x502);
    let row_starts = [0, row_len, 2 * row_len, 3 * row_len];
    let region = noise(41 * row_len, 0x510);
    let offsets: Vec<u32> = (0..41).map(|i| ((i % 4) * row_len) as u32).collect();
    let offset_coeffs = [coeff; 41];
    let prepared = ops::Coeff::<F>::new(coeff);
    let vector = ops::CoeffVec::<F>::new(&coeffs);
    let offset_vector = ops::CoeffVec::<F>::new(&offset_coeffs);
    let flat = [coeff; 8];
    let matrix = ops::CoeffMatrix::<F>::from_source_major(2, 4, &flat);
    let matrix_refs: [&[u8]; 2] = [&src, &other];
    let base_elems = [coeff; 5];
    let mut packed = vec![0u8; 5 * F::BYTES];
    let mut unpacked = [Elem::<F>::ZERO; 5];

    macro_rules! surface {
        () => {{
            ops::add_assign::<F>(&mut dst, &src);
            ops::add_assign_rows::<F>(&mut dst, row_len, &src);
            ops::add_gather::<F>(&mut dst, &refs);
            ops::sub_gather::<F>(&mut dst, &refs);
            ops::add_gather_offsets::<F>(&mut dst, &offsets, &region);
            ops::sub_gather_offsets::<F>(&mut dst, &offsets, &region);
            ops::sub_assign::<F>(&mut dst, &src);
            ops::sub_assign_rows::<F>(&mut dst, row_len, &src);
            ops::sub_into::<F>(&mut dst, &src, &other);
            ops::add_assign_scalar::<F>(&mut dst, coeff);
            ops::sub_assign_scalar::<F>(&mut dst, coeff);
            ops::mul_add::<F>(&mut dst, coeff, &src);
            ops::mul_into::<F>(&mut overwrite, coeff, &src);
            ops::mul_assign::<F>(&mut dst, coeff);
            ops::mul_elementwise_into::<F>(&mut ew, &src, &other);
            ops::mul_elementwise_assign::<F>(&mut ew, &other);
            ops::mul_add_scatter::<F>(&mut scatter_rows, row_len, &coeffs, &src);
            ops::mul_into_scatter::<F>(&mut scatter_rows, row_len, &coeffs, &src);
            ops::mul_add_gather::<F>(&mut dst, &coeffs, &refs);
            ops::mul_into_gather::<F>(&mut overwrite, &coeffs, &refs);
            ops::mul_add_gather_offsets::<F>(&mut dst, &offset_coeffs, &offsets, &region);
            ops::mul_into_gather_offsets::<F>(&mut overwrite, &offset_coeffs, &offsets, &region);
            ops::mul_add_matrix::<F>(&mut matrix_rows, row_len, 4, &terms);
            ops::mul_into_matrix::<F>(&mut matrix_rows, row_len, 4, &terms);
            ops::mul_add_matrix_at::<F>(&mut at_rows, row_len, &row_starts, &terms);
            ops::mul_into_matrix_at::<F>(&mut at_rows, row_len, &row_starts, &terms);
            ops::inv_into::<F>(&mut overwrite, &src);
            ops::inv_assign::<F>(&mut dst);
            ops::div_elementwise_into::<F>(&mut overwrite, &src, &other);
            ops::div_elementwise_assign::<F>(&mut overwrite, &other);
            let _ = ops::dot_product::<F>(&src, &other);
            let _ = ops::is_zero::<F>(&src);
            let _ = ops::is_equal::<F>(&src, &other);
            ops::canonicalize_into::<F>(&mut overwrite, &src);
            ops::canonicalize_assign::<F>(&mut dst);
            ops::pack::<F>(&mut packed, &base_elems);
            ops::unpack::<F>(&mut unpacked, &packed);
            ops::mul_add_with::<F>(&mut dst, &prepared, &src);
            ops::mul_into_with::<F>(&mut overwrite, &prepared, &src);
            ops::mul_assign_with::<F>(&mut overwrite, &prepared);
            ops::mul_add_scatter_with::<F>(&mut scatter_rows, row_len, vector.as_ref(), &src);
            ops::mul_add_gather_with::<F>(&mut dst, vector.as_ref(), &refs);
            ops::mul_sub_gather_with::<F>(&mut dst, vector.as_ref(), &refs);
            ops::mul_sub_gather_offsets_with::<F>(
                &mut dst,
                offset_vector.as_ref(),
                &offsets,
                &region,
            );
            ops::mul_into_gather_with::<F>(&mut overwrite, vector.as_ref(), &refs);
            ops::mul_add_matrix_with::<F>(&mut matrix_rows, row_len, &matrix, &matrix_refs);
            ops::mul_into_matrix_with::<F>(&mut matrix_rows, row_len, &matrix, &matrix_refs);
            ops::mul_add_matrix_at_with::<F>(
                &mut at_rows,
                row_len,
                &row_starts,
                &matrix,
                &matrix_refs,
            );
            ops::mul_into_matrix_at_with::<F>(
                &mut at_rows,
                row_len,
                &row_starts,
                &matrix,
                &matrix_refs,
            );
        }};
    }

    // Resolve backend selection and warm every path before counting.
    surface!();
    let allocations = count_allocations(|| {
        surface!();
    });
    assert_eq!(allocations, 0, "steady-state surface allocated");
}

/// The prepared overwrite/accumulate matrix on a residue row at one geometry:
/// preparation happens before the counted window, every application inside it
/// allocates nothing. Shared by the delayed-tile and fallback-matrix probes.
fn residue_matrix_steady_state<F: FieldBuffer<Raw = u64>>(
    n_sources: usize,
    n_outputs: usize,
    seed: u64,
) {
    let row_len = 64 * F::BYTES;
    noise_refs!(sources, refs, n_sources, row_len, seed);
    let flat: Vec<Elem<F>> = (0..(n_sources * n_outputs) as u64)
        .map(|index| Elem::<F>::from_raw(index.wrapping_mul(71) + 1))
        .collect();
    let matrix = ops::CoeffMatrix::<F>::from_source_major(n_sources, n_outputs, &flat);
    let mut rows = noise(row_len * n_outputs, seed + 3);
    ops::mul_into_matrix_with::<F>(&mut rows, row_len, &matrix, &refs);
    ops::mul_add_matrix_with::<F>(&mut rows, row_len, &matrix, &refs);
    counted!("residue matrix allocated", {
        ops::mul_into_matrix_with::<F>(&mut rows, row_len, &matrix, &refs);
        ops::mul_add_matrix_with::<F>(&mut rows, row_len, &matrix, &refs);
    });
}

// ---------------------------------------------------------------------------
// The whole checked surface, one instantiation per shipped and generic family
// ---------------------------------------------------------------------------

zero_alloc_test!(mersenne31_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<Mersenne31>(Elem::<Mersenne31>::from_raw(7));
});

zero_alloc_test!(goldilocks_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<Goldilocks>(Elem::<Goldilocks>::from_raw(7));
});

zero_alloc_test!(residue_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<ResiduePrime>(Elem::<ResiduePrime>::from_raw(7));
    assert_steady_state_zero_alloc::<ResidueTwo>(Elem::<ResidueTwo>::ONE);
});

zero_alloc_test!(aes8_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<Aes8>(Elem::<Aes8>::from_raw(0x53));
});

zero_alloc_test!(reed_solomon_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<FiniteField<2, 8, Polynomial<RS>>>(Elem::<
        FiniteField<2, 8, Polynomial<RS>>,
    >::from_raw(0x53));
});

zero_alloc_test!(basis8_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<Normal8>(Elem::<Normal8>::from_raw(0x53));
});

zero_alloc_test!(custom_tower32_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<Custom32Row>(Elem::<Custom32Row>::from_raw(0x1F3B_5A79));
});

zero_alloc_test!(gf64_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<Gf64>(Elem::<Gf64>::from_raw(0x0123_4567_89AB_CDEF));
});

zero_alloc_test!(generic_extension_rows_steady_state_allocate_nothing, {
    assert_steady_state_zero_alloc::<Gf49Row>(Elem::<Gf49Row>::from_raw([3, 5]));
    assert_steady_state_zero_alloc::<Packed16Row>(Elem::<Packed16Row>::from_raw(0x1B70));
});

zero_alloc_test!(fan_paar8_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<FanPaar8Row>(Elem::<FanPaar8Row>::from_raw(0x8d));
});

zero_alloc_test!(quad_mersenne31_steady_state_allocates_nothing, {
    assert_steady_state_zero_alloc::<QuadMersenne31>(Elem::<QuadMersenne31>::from_raw([3, 5]));
});

// ---------------------------------------------------------------------------
// Alias canonicalisation, residue matrix geometry, and the scalar-only routes
// ---------------------------------------------------------------------------

/// Alias encodings canonicalise to the prime modulus' zero, and the query and
/// canonicalisation operations stay allocation-free on the alias buffers.
#[test]
fn packed_queries_and_canonicalization_do_not_allocate() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let mut aliases = [0xff, 0xff, 0xff, 0x7f].repeat(16);
    let zero = [0; 64];
    let mut quad_aliases = [0xff, 0xff, 0xff, 0x7f].repeat(32);
    let quad_zero = [0; 128];
    let mut goldilocks_aliases = [0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff].repeat(8);
    let goldilocks_zero = [0; 64];
    let mut m31_into = [0xA5; 64];
    let mut quad_into = [0xA5; 128];
    let mut goldilocks_into = [0xA5; 64];

    // Resolve each field's dispatch and the process-wide backend selection
    // before counting; the first call initializes them.
    assert!(ops::is_zero::<Mersenne31>(&[]));
    assert!(ops::is_zero::<QuadMersenne31>(&[]));
    assert!(ops::is_zero::<Goldilocks>(&[]));

    counted!("canonicalization allocated", {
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
}

// Warmed routed delayed-reduction matrix on a four-byte row: sixteen sources
// at `K = 8` route through the delayed tile on capable hosts for both
// overwrite and accumulation, and allocate nothing in steady state.
zero_alloc_test!(residue_delayed_matrix_steady_state_allocates_nothing, {
    type DelayedPrime = FiniteField<536_870_909, 1, Residue>;
    residue_matrix_steady_state::<DelayedPrime>(16, 4, 0x1620);
});

// A fallback-geometry residue matrix stays allocation-free: one output row
// never reaches the delayed tile.
zero_alloc_test!(residue_fallback_matrix_steady_state_allocates_nothing, {
    residue_matrix_steady_state::<ResiduePrime>(3, 1, 0x1630);
});

// Warmed prepared residue ops on one row per width: preparation happens
// before the counted window, every application inside it allocates nothing.
zero_alloc_test!(residue_prepared_widths_steady_state_allocate_nothing, {
    type Byte = FiniteField<101, 1, Residue>;
    type Short = FiniteField<65_521, 1, Residue>;
    type Full = FiniteField<4_294_967_291, 1, Residue>;
    type Wide = FiniteField<0xFFFF_FFFF_FFFF_FFC5, 1, Residue>;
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
    warmed::<Byte>(Elem::<Byte>::from_raw(37));
    warmed::<Short>(Elem::<Short>::from_raw(41_000));
    warmed::<ResiduePrime>(Elem::<ResiduePrime>::from_raw(123_456_789));
    warmed::<Full>(Elem::<Full>::from_raw(4_000_000_007));
    warmed::<Wide>(Elem::<Wide>::from_raw(0xFFFF_FFFF_FFFF_FFC4));
    warmed::<ResidueTwo>(Elem::<ResidueTwo>::ONE);
    residue_matrix_steady_state::<ResiduePrime>(2, 2, 0x1610);
});

// A single prepared coefficient reused across short buffers: the counted
// window starts after construction.
zero_alloc_test!(residue_prepared_reuse_steady_state_allocates_nothing, {
    let src = noise(64, 0x1500);
    let mut dst = noise(64, 0x1501);
    let prepared = ops::Coeff::<ResiduePrime>::new(Elem::<ResiduePrime>::from_raw(3));
    ops::mul_add_with::<ResiduePrime>(&mut dst, &prepared, &src);
    counted!("residue prepared reuse allocated", {
        ops::mul_add_with::<ResiduePrime>(&mut dst, &prepared, &src);
        ops::mul_into_with::<ResiduePrime>(&mut dst, &prepared, &src);
    });
});

/// The flat polynomial rows outside degree eight run portable bodies whose
/// steady state allocates nothing, including the masked padded lanes of
/// degrees twelve and thirteen.
#[test]
fn flat_polynomial_rows_steady_state_allocate_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    type F12 = FiniteField<2, 12, Polynomial<0x1009>>;
    type F13 = FiniteField<2, 13, Polynomial<0x201B>>;
    let src = noise(1024, 0xf40);
    let mut dst = noise(1024, 0xf41);
    let mut dirty = noise(1024, 0xf42);
    let mut copied = noise(1024, 0xf43);
    let coeff12 = Elem::<F12>::from_index(0x9AB).expect("index below the order");
    let coeff13 = Elem::<F13>::from_index(0x1A5B).expect("index below the order");

    // Warm dispatch and the coefficient path before counting.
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
}

/// Montgomery batch inversion over `Elem` slices is a core scalar path: both
/// public forms over a prime field, a binary tower, and a padded packed row
/// allocate nothing in their steady state.
#[test]
fn batch_invert_scratch_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    type FanPaar2Tower = FiniteField<2, 2, Extension<FanPaar2, 2>>;

    fn check<F: Field>(tag: &str) {
        let mut values: Vec<Elem<F>> = (0..9usize)
            .map(|index| {
                if index % 3 == 2 {
                    Elem::<F>::ZERO
                } else {
                    let span = F::ORDER - 1;
                    let lane = (index as u128 * 7 % span) + 1;
                    Elem::<F>::from_index(lane).expect("index below the order")
                }
            })
            .collect();

        // Warm the calls once so first-touch and lazy state land before
        // counting; the steady-state work is pure scalar.
        let mut scratch: Vec<Elem<F>> = vec![Elem::<F>::ZERO; values.len() + 3];
        let mut dst: Vec<Elem<F>> = vec![Elem::<F>::ZERO; values.len()];
        ops::batch_invert_assign_scratch(&mut values, &mut scratch);
        ops::batch_invert_into_scratch(&mut dst, &values, &mut scratch);

        counted!("{tag}: batch inversion allocated", {
            ops::batch_invert_assign_scratch(&mut values, &mut scratch);
            ops::batch_invert_into_scratch(&mut dst, &values, &mut scratch);
        });
    }

    check::<Goldilocks>("goldilocks");
    check::<Aes8>("aes8");
    check::<FanPaar2Tower>("fanpaar2");
}

#[test]
fn butterfly_steady_state_does_not_allocate() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");

    let mut low = noise(128, 0xB01);
    let mut high = noise(128, 0xB02);
    let c16 = Elem::<Gf16>::from_raw(0x1234);
    let c64 = Elem::<Gf64>::from_raw(0x00C0_FFEE_00C0_FFEE);
    let prepared16 = ops::Coeff::<Gf16>::new(c16);
    let prepared64 = ops::Coeff::<Gf64>::new(c64);

    // Resolve each field's dispatch and warm the butterfly composition
    // before counting.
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
}

/// Both butterfly-stage forms and the coefficient window borrow run
/// allocation-free on the host's selected backend.
#[test]
fn butterfly_stage_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");

    fn run<F: FieldBuffer>(row_len: usize, half: usize, seed: u64) {
        let elems = 2 * half * (row_len / F::BYTES);
        let mut rows = noise(elems * F::BYTES, seed);
        let twiddles: Vec<Elem<F>> = (0..half)
            .map(|j| Elem::<F>::from_index((j as u128 + 2) % F::ORDER).unwrap_or(Elem::<F>::ONE))
            .collect();
        let vector = ops::CoeffVec::<F>::new(&twiddles);
        let view = vector.as_ref();

        // Resolve dispatch and warm both paths before counting.
        ops::butterfly_dit_stage::<F>(&mut rows, row_len, &twiddles);
        ops::butterfly_dit_stage_with::<F>(&mut rows, row_len, view);
        let _ = view.slice(0..half);

        counted!("butterfly stage allocated", {
            ops::butterfly_dit_stage::<F>(&mut rows, row_len, &twiddles);
            ops::butterfly_dit_stage_with::<F>(&mut rows, row_len, view);
            let _ = view.slice(0..half);
            let _ = view.slice(1..half);
            let _ = view.slice(0..view.len() + 1);
        });
    }

    run::<ResiduePrime>(64, 4, 0xB10);
    run::<FiniteField<0xFFF0_0001, 1, Residue>>(64, 33, 0xB11);
    run::<Mersenne31>(64, 2, 0xB12);
    run::<Goldilocks>(64, 2, 0xB13);
    run::<QuadMersenne31>(64, 2, 0xB14);
    run::<Gf16>(64, 2, 0xB15);
    run::<FanPaar8Row>(32, 2, 0xB16);
    run::<ResidueTwo>(64, 2, 0xB17);
}

#[test]
fn bits_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let bits = 4096;
    let len = fgf::ops::bits::bytes_for(bits);
    let a = noise(len, 0x100);
    let b = noise(len, 0x200);
    let mut dst = noise(len, 0x300);
    let mut byte_view = noise(bits, 0x500);
    noise_refs!(sources, refs, 4, len, 0x400);
    let bit_region: Vec<u8> = [&a[..], &b[..]].concat();

    macro_rules! bit_surface {
        () => {{
            fgf::ops::bits::xor_assign(&mut dst, &a);
            fgf::ops::bits::xor_range(&mut dst, bits, 100, 4000, &a);
            fgf::ops::bits::copy_range_into(&mut dst, bits, 100..1000, bits, 200, &a);
            fgf::ops::bits::and_into(&mut dst, &a, &b);
            fgf::ops::bits::and_assign(&mut dst, &a);
            fgf::ops::bits::andnot_assign(&mut dst, &a);
            fgf::ops::bits::clear_range(&mut dst, bits, 0, 64);
            fgf::ops::bits::set_range(&mut dst, bits, 0, 64);
            let _ = fgf::ops::bits::weight(&dst, bits);
            let _ = fgf::ops::bits::is_zero(&dst, bits);
            let _ = fgf::ops::bits::dot_product(&dst, &a, bits);
            fgf::ops::bits::xor_gather(&mut dst, bits, 0b0101, &refs);
            fgf::ops::bits::xor_gather_slices(&mut dst, &refs);
            fgf::ops::bits::xor_gather_offsets(&mut dst, &[0, len as u32], &bit_region);
            fgf::ops::bits::pack_bytes_into(&mut dst, &byte_view);
            fgf::ops::bits::unpack_bytes_into(&mut byte_view, &dst);
        }};
    }

    // Warm dispatch before counting.
    bit_surface!();
    counted!("bits steady-state op allocated", {
        bit_surface!();
    });
}

/// The fused Fan-Paar byte multi-row routes keep the whole checked surface
/// allocation-free: the dispatch resolves each coefficient against the
/// static scale bank on access.
#[test]
fn fan_paar8_multi_row_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");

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

    // Warm every fused route before counting.
    ops::mul_add_scatter::<FanPaar8Row>(&mut scatter_rows, row_len, &coeffs, &src);
    ops::mul_add_gather::<FanPaar8Row>(&mut gather_dst, &gather_coeffs, &refs);
    ops::mul_add_matrix::<FanPaar8Row>(&mut matrix_rows, row_len, nrows, &terms);

    counted!("Fan-Paar byte multi-row operations allocated", {
        ops::mul_add_scatter::<FanPaar8Row>(&mut scatter_rows, row_len, &coeffs, &src);
        ops::mul_add_gather::<FanPaar8Row>(&mut gather_dst, &gather_coeffs, &refs);
        ops::mul_add_matrix::<FanPaar8Row>(&mut matrix_rows, row_len, nrows, &terms);
    });
}

/// The prepared Fan-Paar byte adapters keep the whole checked surface
/// allocation-free: `CoeffVec` and `CoeffMatrix` are built outside the
/// counted window, and the `_with` operations resolve each coefficient
/// against the static scale bank on access.
#[test]
fn fan_paar8_prepared_multi_row_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");

    let coeff = Elem::<FanPaar8Row>::from_raw(0x8d);
    let row_len = 128;
    let nrows = 8;
    let src = noise(row_len, 0x7b1);
    noise_refs!(sources, refs, 3, row_len, 0x7b2);
    let coeffs = [coeff; 8];
    // Prepared forms: built once, outside the counted window. The gather
    // pairs one coefficient per source, so it gets its own vector.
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

    // Warm every prepared route before counting.
    ops::mul_add_scatter_with::<FanPaar8Row>(&mut scatter_rows, row_len, vector.as_ref(), &src);
    ops::mul_add_gather_with::<FanPaar8Row>(&mut gather_dst, gather_vector.as_ref(), &refs);
    ops::mul_add_matrix_with::<FanPaar8Row>(&mut matrix_rows, row_len, &matrix, &refs);

    counted!("Fan-Paar byte prepared multi-row operations allocated", {
        ops::mul_add_scatter_with::<FanPaar8Row>(&mut scatter_rows, row_len, vector.as_ref(), &src);
        ops::mul_add_gather_with::<FanPaar8Row>(&mut gather_dst, gather_vector.as_ref(), &refs);
        ops::mul_add_matrix_with::<FanPaar8Row>(&mut matrix_rows, row_len, &matrix, &refs);
    });
}

// Term geometry nests the unified element spelling; the slices stay slices.
#[allow(clippy::type_complexity)]
#[test]
fn mul_into_matrix_reed_solomon_chunk_boundary_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    // 33 sources straddle the 32-term resolve chunk: the second chunk and its
    // stack scratch must not allocate.
    const ROW_LEN: usize = 4096;
    const NROWS: usize = 4;
    const NTERMS: usize = 33;

    noise_refs!(sources, _refs, NTERMS, ROW_LEN, 0xb00);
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

#[test]
fn coeff_matrix_reed_solomon_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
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
}

#[test]
fn embedding_construction_and_application_allocate_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let byte_tower = Embedding::<Aes8, Gf64>::new();
    let fanpaar_tower = Embedding::<FanPaar8Row, Gf64>::new();
    let absolute = Embedding::<Gf1, Gf64>::new();
    let prime = Embedding::<Mersenne31, QuadMersenne31>::new();
    let source = Elem::<Aes8>::from_raw(0x53);
    let target = Elem::<Gf64>::from_raw(u64::MAX);

    // Warm every method before counting.
    let lifted = byte_tower.embed(source);
    let _ = byte_tower.contains(lifted);
    let _ = byte_tower.restrict(lifted);
    let _ = byte_tower.frobenius(target);
    let _ = byte_tower.trace(target);
    let _ = byte_tower.norm(target);
    let _ = fanpaar_tower.trace(target);
    let _ = absolute.norm(target);
    let fanpaar_pair = Isomorphism::<FanPaar64Field, Gf64>::new();
    let source_pair = Elem::<FanPaar64Field>::from_raw(u64::MAX);
    let _ = fanpaar_pair.apply(source_pair);
    let _ = fanpaar_pair.unapply(target);

    counted!("embedding construction allocated", {
        let _ = Embedding::<Aes8, Gf64>::new();
        let _ = Embedding::<FanPaar8Row, Gf64>::new();
        let _ = Embedding::<Gf1, Gf64>::new();
        let _ = Isomorphism::<FanPaar64Field, Gf64>::new();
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
        let _ = Embedding::<Aes8, Gf64>::generator_count();
        let _ = byte_tower.relative_degree();
        let _ = fanpaar_tower.trace(target);
        let _ = fanpaar_tower.norm(target);
        let _ = absolute.trace(target);
        let _ = absolute.norm(target);
        // The generic relation surface: image construction, composition,
        // and the isomorphism round trip.
        let rebuilt = Embedding::<Aes8, Gf64>::from_images(byte_tower.to_images()).unwrap();
        let _ = Embedding::<Aes8, Gf64>::generator(0);
        let wide = Isomorphism::<Gf64, Gf64>::new();
        let _ = rebuilt.then(&wide);
        let byte_iso = Isomorphism::<Aes8, Aes8>::new();
        let _ = byte_iso.then_embedding(&byte_tower);
        let iso = Isomorphism::<Gf64, Gf64>::new();
        let _ = iso.apply(target);
        let _ = iso.unapply(target);
        let _ = iso.inverse();
        let _ = iso.to_images();
        let _ = Isomorphism::<Gf64, Gf64>::from_images(iso.to_images()).unwrap();
        let _ = iso.then(&iso);
        // An odd-characteristic isomorphism under the allocator.
        let qiso = Isomorphism::<QuadMersenne31, QuadMersenne31>::new();
        let z = Elem::<QuadMersenne31>::from_raw([3, 5]);
        let _ = qiso.apply(z);
        let _ = qiso.unapply(qiso.apply(z));
        let _ = qiso.inverse();
        let _ = qiso.to_images();
    });
}

// ---------------------------------------------------------------------------
// Reusable streams: refill keeps capacity, scatter and subtracting routes stay put
// ---------------------------------------------------------------------------

/// One family's reusable-stream steady state: preparation, collections,
/// destinations, and every mutable-row reference are built and warmed
/// outside the counted window; inside it, same-shape and smaller refills
/// plus the borrowed-row scatter, prepared offset gathers, subtracting
/// gathers, and prepared single-row subtract must allocate nothing.
fn stream_reuse_steady_state<F: FieldBuffer>(rows: usize, lanes: usize, seed: u64) {
    let width = F::BYTES;
    let len = lanes * width;
    let half = rows / 2;

    // Coefficients decoded from noise; construction prepares them here,
    // outside the counted window.
    let coeffs: Vec<Elem<F>> = (0..rows)
        .map(|index| F::decode(&noise(width, seed + index as u64)))
        .collect();
    let mut vec = ops::CoeffVec::<F>::new(&coeffs);
    let matrix_coeffs: Vec<Elem<F>> = (0..rows * rows)
        .map(|index| F::decode(&noise(width, seed + 100 + index as u64)))
        .collect();
    let mut matrix = ops::CoeffMatrix::<F>::from_source_major(rows, rows, &matrix_coeffs);
    let coeff = ops::Coeff::<F>::new(coeffs[0]);

    // Destinations, source windows, the region, and the mutable-row pool are
    // staged once; the counted window reuses all of them.
    let mut dsts: Vec<Vec<u8>> = (0..rows)
        .map(|index| noise(len, seed + 200 + index as u64))
        .collect();
    let mut rows_pool: Vec<&mut [u8]> = dsts.iter_mut().map(Vec::as_mut_slice).collect();
    let src = noise(len, seed + 300);
    let region_windows: Vec<Vec<u8>> = (0..rows)
        .map(|index| noise(len, seed + 400 + index as u64))
        .collect();
    let region: Vec<u8> = region_windows.concat();
    let source_refs: Vec<&[u8]> = region_windows.iter().map(Vec::as_slice).collect();
    let offsets: Vec<u32> = (0..rows).map(|index| (index * len) as u32).collect();
    let mut gathered = noise(len, seed + 500);

    // Warm every route once so any first-call cost sits outside the window.
    vec.refill(&coeffs);
    matrix.refill(rows, rows, &matrix_coeffs);
    ops::mul_add_scatter_rows::<F>(&mut rows_pool, &coeffs, &src);
    ops::mul_add_scatter_rows_with::<F>(&mut rows_pool, vec.as_ref(), &src);
    ops::mul_add_gather_offsets_with::<F>(&mut gathered, vec.as_ref(), &offsets, &region);
    ops::mul_sub_gather::<F>(&mut gathered, &coeffs, &source_refs);
    ops::mul_sub_gather_with::<F>(&mut gathered, vec.as_ref(), &source_refs);
    ops::mul_sub_gather_offsets::<F>(&mut gathered, &coeffs, &offsets, &region);
    ops::mul_sub_gather_offsets_with::<F>(&mut gathered, vec.as_ref(), &offsets, &region);
    ops::mul_sub_with::<F>(&mut gathered, &coeff, &src);

    counted!("stream refill and scatter allocated", {
        for round in 0..2 {
            // Same-shape refill keeps the warm storage.
            vec.refill(&coeffs);
            matrix.refill(rows, rows, &matrix_coeffs);
            ops::mul_add_scatter_rows::<F>(&mut rows_pool, &coeffs, &src);
            ops::mul_add_scatter_rows_with::<F>(&mut rows_pool, vec.as_ref(), &src);
            if let Some(view) = matrix.source(0) {
                ops::mul_add_scatter_rows_with::<F>(&mut rows_pool, view, &src);
            }
            ops::mul_add_gather_offsets_with::<F>(&mut gathered, vec.as_ref(), &offsets, &region);
            ops::mul_sub_gather::<F>(&mut gathered, &coeffs, &source_refs);
            ops::mul_sub_gather_with::<F>(&mut gathered, vec.as_ref(), &source_refs);
            ops::mul_sub_gather_offsets::<F>(&mut gathered, &coeffs, &offsets, &region);
            ops::mul_sub_gather_offsets_with::<F>(&mut gathered, vec.as_ref(), &offsets, &region);
            ops::mul_sub_with::<F>(&mut gathered, &coeff, &src);

            if round == 0 && half >= 1 {
                // A smaller refill must not reallocate either; the full
                // shape is restored afterwards from the kept capacity.
                vec.refill(&coeffs[..half]);
                vec.refill(&coeffs);
                matrix.refill(1, half, &matrix_coeffs[..half]);
                matrix.refill(rows, rows, &matrix_coeffs);
            }
        }
    });
}

zero_alloc_test!(mersenne31_stream_refill_and_scatter_allocates_nothing, {
    stream_reuse_steady_state::<Mersenne31>(17, 3, 0x3100);
});

zero_alloc_test!(aes8_stream_refill_and_scatter_allocates_nothing, {
    stream_reuse_steady_state::<Aes8>(17, 12, 0x3200);
});

zero_alloc_test!(residue_stream_refill_and_scatter_allocates_nothing, {
    stream_reuse_steady_state::<ResiduePrime>(9, 2, 0x3300);
});

// The same pooled-scatter and subtracting routes at SIMD-sized rows: a
// 64-byte Goldilocks row and a 259-byte AES row whose tail past the
// 256-byte mark leaves a ragged remainder against 64-byte vector groups.
zero_alloc_test!(goldilocks_stream_simd_rows_allocates_nothing, {
    stream_reuse_steady_state::<Goldilocks>(17, 8, 0x3400);
});

zero_alloc_test!(aes8_stream_ragged_rows_allocates_nothing, {
    stream_reuse_steady_state::<Aes8>(17, 259, 0x3500);
});

/// The bit-packed scatter pool stays allocation-free: rows and windows are
/// staged once and reused across counted rounds.
#[test]
fn bits_scatter_streams_steady_state_allocates_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let mut pool: Vec<Vec<u8>> = (0..5)
        .map(|index| noise(9, 0x9100 + index as u64))
        .collect();
    let mut refs: Vec<&mut [u8]> = pool.iter_mut().map(Vec::as_mut_slice).collect();
    let src = noise(9, 0x9200);
    let mut scattered = noise(27, 0x9300);
    let offsets = [0usize, 9, 18];

    // Warm both routes once outside the counted window.
    ops::bits::xor_scatter_rows(&mut refs, &src);
    ops::bits::xor_scatter_at(&mut scattered, &offsets, &src);

    counted!("bit-packed scatter allocated", {
        for _ in 0..3 {
            ops::bits::xor_scatter_rows(&mut refs, &src);
            ops::bits::xor_scatter_at(&mut scattered, &offsets, &src);
        }
    });
}
