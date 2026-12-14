//! Packed acceptance for the residue rows: the full public operation
//! surface against a scalar-field oracle, on whatever backend the host
//! selected.
//!
//! Covers empty and minimal geometries, invalid geometries, rectangular and
//! offset-addressed row shapes, overwrite versus accumulation, prepared
//! reuse, zero/one/mixed/max coefficients, noncanonical raw lanes, and the
//! canonical small-prime broadcast output.

#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use fgf::binary::Aes8;
use fgf::{Elem, Field, FieldBuffer, FieldElem, ops};

use crate::fixtures::noise_distinct_seed as noise;

fgf::field! {
    pub P3 = prime(3);
    pub P7 = prime(7);
    pub PByte = prime(101);
    pub P127 = prime(127);
    pub P131 = prime(131);
    pub P251 = prime(251);
    pub P257 = prime(257);
    pub PShort = prime(65_521);
    pub P65537 = prime(65_537);
    pub P536870909 = prime(536_870_909);
    pub P858993433 = prime(858_993_433);
    pub PPrime = prime(1_000_000_007);
    pub P1073741827 = prime(1_073_741_827);
    pub P1280000003 = prime(1_280_000_003);
    pub P1431655751 = prime(1_431_655_751);
    pub P2013265921 = prime(2_013_265_921);
    pub P2147483647 = prime(2_147_483_647);
    pub PFull = prime(4_294_967_291);
    pub PWide = prime(0xFFFF_FFFF_FFFF_FFC5);

    pub Gf9 = extension(P3, [1, 0]);
    pub Poly4 = binary(0x13);
    pub Poly12 = binary(0x1009);
    pub Poly13 = binary(0x201B);
    pub Poly24 = binary(0x1_00001B);
}

#[cfg(feature = "alloc")]
fn from_raw_u64<F: FieldBuffer>(value: u64) -> Elem<F> {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&value.to_le_bytes());
    F::decode(&bytes[..F::BYTES])
}

/// Builds `[Elem<F>::from_raw(x), ...]` for tests across residue fields.
macro_rules! elems {
    ($row:ty, [$($value:expr),* $(,)?]) => {
        [$(Elem::<$row>::from_raw($value)),*]
    };
}

#[test]
fn packed_queries_and_canonicalization_accept_aliases() {
    use fgf::extension::QuadMersenne31;
    use fgf::prime::{Goldilocks, Mersenne31};

    fn check<F: FieldBuffer>(zero: &[u8], one: &[u8], below: &[u8]) {
        let mut zeros = vec![0; F::BYTES];
        let mut ones = vec![0; F::BYTES];
        F::encode(&mut ones, Elem::<F>::ONE);
        assert!(ops::is_zero::<F>(zero));
        assert!(ops::is_zero::<F>(&[]));
        assert!(!ops::is_zero::<F>(one));
        assert!(ops::is_equal::<F>(one, &ones));
        assert!(ops::is_equal::<F>(&[], &[]));
        assert!(!ops::is_equal::<F>(zero, below));

        let mut row = [zero, one, below].concat();
        let expected = [zeros.as_slice(), ones.as_slice(), below].concat();
        assert!(ops::is_equal::<F>(&row, &expected));
        let mut into = vec![0xA5; row.len()];
        ops::canonicalize_into::<F>(&mut into, &row);
        assert_eq!(into, expected);
        ops::canonicalize_assign::<F>(&mut row);
        assert_eq!(row, expected);
        ops::canonicalize_assign::<F>(&mut zeros);
        assert!(ops::is_zero::<F>(&zeros));
    }

    fn check_modulus<F: FieldBuffer>(p: u64) {
        check::<F>(
            &p.to_le_bytes()[..F::BYTES],
            &(p + 1).to_le_bytes()[..F::BYTES],
            &(p - 1).to_le_bytes()[..F::BYTES],
        );
    }

    let p = 0x7fff_ffff_u32;
    check::<Mersenne31>(
        &p.to_le_bytes(),
        &(p + 1).to_le_bytes(),
        &(p - 1).to_le_bytes(),
    );
    check::<QuadMersenne31>(
        &(u64::from(p) << 32 | u64::from(p)).to_le_bytes(),
        &(u64::from(p) << 32 | u64::from(p + 1)).to_le_bytes(),
        &u64::from(p - 1).to_le_bytes(),
    );
    let p = 0xffff_ffff_0000_0001_u64;
    check::<Goldilocks>(
        &p.to_le_bytes(),
        &(p + 1).to_le_bytes(),
        &(p - 1).to_le_bytes(),
    );
    let p = 4_294_967_291_u32;
    check::<PFull>(
        &p.to_le_bytes(),
        &(p + 1).to_le_bytes(),
        &(p - 1).to_le_bytes(),
    );
    check_modulus::<P3>(3);
    check_modulus::<P7>(7);
    check_modulus::<PPrime>(1_000_000_007);
    check_modulus::<PWide>(0xffff_ffff_ffff_ffc5);
}

#[test]
fn packed_queries_hit_alias_edges_at_many_lengths() {
    use fgf::extension::QuadMersenne31;
    use fgf::prime::{Goldilocks, Mersenne31};

    /// Canonical bytes from the scalar field codec, never the queries under
    /// test.
    fn canonical<F: FieldBuffer>(row: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(row.len());
        for lane in row.chunks_exact(F::BYTES) {
            let mut encoded = vec![0u8; F::BYTES];
            F::encode(&mut encoded, F::decode(lane));
            out.extend_from_slice(&encoded);
        }
        out
    }

    fn check<F: FieldBuffer>(aliases: &[u64]) {
        for lanes in [0, 1, 3, 8, 17, 64] {
            let mut row = Vec::with_capacity(lanes * F::BYTES);
            for index in 0..lanes {
                let bytes = aliases[index % aliases.len()].to_le_bytes();
                row.extend_from_slice(&bytes[..F::BYTES]);
            }
            let expected = canonical::<F>(&row);
            let zero = expected.iter().all(|&byte| byte == 0);
            assert_eq!(ops::is_zero::<F>(&row), zero, "lanes={lanes}");
            assert!(ops::is_equal::<F>(&row, &expected), "lanes={lanes}");
            assert!(ops::is_equal::<F>(&row, &row), "lanes={lanes}");
            let mut got = row.clone();
            ops::canonicalize_assign::<F>(&mut got);
            assert_eq!(got, expected, "lanes={lanes}");
            let mut into = vec![0xA5; row.len()];
            ops::canonicalize_into::<F>(&mut into, &row);
            assert_eq!(into, expected, "lanes={lanes}");
            assert_eq!(ops::is_zero::<F>(&expected), zero, "lanes={lanes}");
        }
    }

    check::<Mersenne31>(&[0xffff_fffe, 0x7fff_ffff, 0]);
    check::<Mersenne31>(&[u64::from(u32::MAX), 1, 0x8000_0000]);
    check::<QuadMersenne31>(&[0xffff_fffe, 0x7fff_ffff, 0]);
    check::<QuadMersenne31>(&[u64::from(u32::MAX), 0x7fff_ffff_0000_0001, 1]);
    check::<Goldilocks>(&[u64::MAX, 0xffff_ffff_0000_0001, 0]);
}

#[test]
fn packed_component_aliases_over_prime_canonicalize_both_coordinates() {
    let alias_zero = [3u8, 6u8];
    assert!(ops::is_zero::<Gf9>(&alias_zero));
    assert!(ops::is_equal::<Gf9>(&alias_zero, &[0u8, 0u8]));
    let mut into = [0xA5u8; 2];
    ops::canonicalize_into::<Gf9>(&mut into, &alias_zero);
    assert_eq!(into, [0u8, 0u8]);
    let mut zeros = alias_zero;
    ops::canonicalize_assign::<Gf9>(&mut zeros);
    assert_eq!(zeros, [0u8, 0u8]);

    let alias_one = [4u8, 3u8];
    assert!(!ops::is_zero::<Gf9>(&alias_one));
    let canonical_one = [1u8, 0u8];
    assert!(ops::is_equal::<Gf9>(&alias_one, &canonical_one));
    let mut into = [0xA5u8; 2];
    ops::canonicalize_into::<Gf9>(&mut into, &alias_one);
    assert_eq!(into, canonical_one);
    let mut one = alias_one;
    ops::canonicalize_assign::<Gf9>(&mut one);
    assert_eq!(one, canonical_one);
}

#[test]
fn packed_value_queries_preserve_unique_binary_bytes() {
    type Binary = Aes8;
    let mut bytes = [0, 0x80, 0xff, 0x01];
    assert!(ops::is_zero::<Binary>(&[0; 4]));
    assert!(!ops::is_zero::<Binary>(&bytes));
    let mut into = [0xA5; 4];
    ops::canonicalize_into::<Binary>(&mut into, &bytes);
    assert_eq!(into, [0, 0x80, 0xff, 0x01]);
    ops::canonicalize_assign::<Binary>(&mut bytes);
    assert!(ops::is_equal::<Binary>(&bytes, &[0, 0x80, 0xff, 0x01]));
    assert!(!ops::is_equal::<Binary>(&bytes, &[0, 0x80, 0xff, 0]));
}

#[test]
fn packed_canonicalization_rejects_partial_lanes_before_writing() {
    let mut row = [0xff, 0xff, 0xff, 0x7f, 0x12];
    let original = row;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ops::canonicalize_assign::<fgf::prime::Mersenne31>(&mut row);
    }));
    assert!(result.is_err());
    assert_eq!(row, original);
}

/// Byte lengths crossing every lane width of the rows under test plus
/// longer rows; every packed call requires whole lanes.
const LENS: [usize; 8] = [0, 8, 16, 24, 40, 64, 72, 256];
/// Row lengths in elements for the multi-row shapes.
const ROW_ELEMS: [usize; 5] = [1, 2, 3, 8, 64];

fn oracle_add_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) + F::decode(s));
    }
}

fn oracle_sub_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) - F::decode(s));
    }
}

fn oracle_mul_add<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) + F::decode(s) * coeff);
    }
}

fn oracle_mul_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d) * coeff);
    }
}

fn oracle_mul_elementwise<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x) * F::decode(y));
    }
}

fn oracle_mul_elementwise_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) * F::decode(s));
    }
}

fn oracle_add_scalar<F: FieldBuffer>(dst: &mut [u8], value: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d) + value);
    }
}

fn oracle_sub_scalar<F: FieldBuffer>(dst: &mut [u8], value: Elem<F>) {
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d) - value);
    }
}

/// Canonicalize every lane in place through the scalar field, giving the
/// canonical bytes the packed kernels must produce.
fn canon<F: FieldBuffer>(buf: &mut [u8]) {
    let zero = vec![0u8; buf.len()];
    oracle_add_assign::<F>(buf, &zero);
}

/// Deterministic noise, canonicalized lane by lane.
fn canon_noise<F: FieldBuffer>(len: usize, seed: u64) -> Vec<u8> {
    let mut buf = noise(len, seed);
    canon::<F>(&mut buf);
    buf
}

/// Exercise the elementwise operation surface against the oracle.
#[allow(clippy::type_complexity)]
fn check_elementwise<F: FieldBuffer>(coeffs: &[Elem<F>]) {
    let src_ops: [(&str, fn(&mut [u8], &[u8]), fn(&mut [u8], &[u8])); 3] = [
        ("add_assign", ops::add_assign::<F>, oracle_add_assign::<F>),
        ("sub_assign", ops::sub_assign::<F>, oracle_sub_assign::<F>),
        (
            "mul_elementwise_assign",
            ops::mul_elementwise_assign::<F>,
            oracle_mul_elementwise_assign::<F>,
        ),
    ];
    let coeff_ops: [(&str, fn(&mut [u8], Elem<F>), fn(&mut [u8], Elem<F>)); 3] = [
        ("mul_assign", ops::mul_assign::<F>, oracle_mul_assign::<F>),
        (
            "add_assign_scalar",
            ops::add_assign_scalar::<F>,
            oracle_add_scalar::<F>,
        ),
        (
            "sub_assign_scalar",
            ops::sub_assign_scalar::<F>,
            oracle_sub_scalar::<F>,
        ),
    ];

    for &len in &LENS {
        let src = canon_noise::<F>(len, 0xa1);
        let dst0 = canon_noise::<F>(len, 0xb2);
        let other = canon_noise::<F>(len, 0xc3);

        for &(name, packed, oracle) in &src_ops {
            let (mut got, mut want) = (dst0.clone(), dst0.clone());
            packed(&mut got, &src);
            oracle(&mut want, &src);
            assert_eq!(got, want, "{name} len {len}");
        }
        let mut round_trip = dst0.clone();
        ops::add_assign::<F>(&mut round_trip, &src);
        ops::sub_assign::<F>(&mut round_trip, &src);
        assert_eq!(round_trip, dst0, "round trip len {len}");

        let (mut got, mut want) = (vec![0u8; len], vec![0u8; len]);
        ops::mul_elementwise_into::<F>(&mut got, &src, &other);
        oracle_mul_elementwise::<F>(&mut want, &src, &other);
        assert_eq!(got, want, "mul_elementwise len {len}");

        for &coeff in coeffs {
            for &(name, packed, oracle) in &coeff_ops {
                let (mut got, mut want) = (dst0.clone(), dst0.clone());
                packed(&mut got, coeff);
                oracle(&mut want, coeff);
                assert_eq!(got, want, "{name} len {len}");
            }

            let (mut got, mut want) = (dst0.clone(), dst0.clone());
            ops::mul_add::<F>(&mut got, coeff, &src);
            oracle_mul_add::<F>(&mut want, coeff, &src);
            assert_eq!(got, want, "mul_add len {len} coeff {:?}", coeff.to_raw());

            let mut got = canon_noise::<F>(len, 0xd4);
            let mut want = src.clone();
            oracle_mul_assign::<F>(&mut want, coeff);
            ops::mul_into::<F>(&mut got, coeff, &src);
            assert_eq!(got, want, "mul_into len {len}");
        }
    }
}

/// Accumulates every gather term `c * src` into `want`.
fn accumulate_gather<F: FieldBuffer>(want: &mut [u8], coeffs: &[Elem<F>], srcs: &[&[u8]]) {
    for (&c, s) in coeffs.iter().zip(srcs) {
        oracle_mul_add::<F>(want, c, s);
    }
}

/// Accumulates every matrix term `cs[j] * src` into output row `j`.
fn accumulate_matrix<F: FieldBuffer>(
    want: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[Elem<F>], &[u8])],
) {
    for (j, row) in want.chunks_exact_mut(row_len).take(nrows).enumerate() {
        for &(cs, s) in terms {
            oracle_mul_add::<F>(row, cs[j], s);
        }
    }
}

/// Gather, scatter, matrix, offset-addressed, and row-interleaved shapes,
/// each against repeated single-row accumulation.
fn check_shapes<F: FieldBuffer>(coeffs: &[Elem<F>]) {
    for &row_elems in &ROW_ELEMS {
        let row_len = row_elems * F::BYTES;
        let nsrc = coeffs.len();
        let srcs: Vec<Vec<u8>> = (0..nsrc)
            .map(|i| canon_noise::<F>(row_len, 0x100 + i as u64))
            .collect();
        let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
        let terms: Vec<(&[Elem<F>], &[u8])> = src_refs.iter().map(|s| (coeffs, *s)).collect();

        let mut got = canon_noise::<F>(row_len, 0x55);
        let mut want = got.clone();
        ops::mul_add_gather::<F>(&mut got, coeffs, &src_refs);
        accumulate_gather::<F>(&mut want, coeffs, &src_refs);
        assert_eq!(got, want, "gather row {row_len}");

        let mut got = canon_noise::<F>(row_len, 0x55);
        let mut want = vec![0u8; row_len];
        ops::mul_into_gather::<F>(&mut got, coeffs, &src_refs);
        accumulate_gather::<F>(&mut want, coeffs, &src_refs);
        assert_eq!(got, want, "mul_into_gather row {row_len}");

        let mut got = canon_noise::<F>(row_len * nsrc, 0x66);
        let mut want = got.clone();
        ops::mul_add_scatter::<F>(&mut got, row_len, coeffs, &srcs[0]);
        for (row, &c) in want.chunks_exact_mut(row_len).zip(coeffs) {
            oracle_mul_add::<F>(row, c, &srcs[0]);
        }
        assert_eq!(got, want, "scatter row {row_len}");

        let nrows = nsrc;
        let mut got = canon_noise::<F>(row_len * nrows, 0x77);
        let mut want = got.clone();
        ops::mul_add_matrix::<F>(&mut got, row_len, nrows, &terms);
        accumulate_matrix::<F>(&mut want, row_len, nrows, &terms);
        assert_eq!(got, want, "matrix row {row_len}");

        let mut overwrote = canon_noise::<F>(row_len * nrows, 0x88);
        let mut want_overwrite = vec![0u8; row_len * nrows];
        accumulate_matrix::<F>(&mut want_overwrite, row_len, nrows, &terms);
        ops::mul_into_matrix::<F>(&mut overwrote, row_len, nrows, &terms);
        assert_eq!(overwrote, want_overwrite, "mul_into_matrix row {row_len}");

        // Offset-addressed destination rows, rectangular with gaps.
        let gap = F::BYTES;
        let stride = row_len + gap;
        let mut got = canon_noise::<F>(stride * nrows, 0x99);
        let starts: Vec<usize> = (0..nrows).map(|r| r * stride).collect();
        let rows_before: Vec<Vec<u8>> = starts
            .iter()
            .map(|&s| got[s..s + row_len].to_vec())
            .collect();
        let gaps_before: Vec<Vec<u8>> = starts
            .iter()
            .map(|&s| got[s + row_len..s + row_len + gap].to_vec())
            .collect();
        ops::mul_add_matrix_at::<F>(&mut got, row_len, &starts, &terms);
        for (row, &start) in starts.iter().enumerate() {
            let mut want = rows_before[row].clone();
            for &(cs, s) in &terms {
                oracle_mul_add::<F>(&mut want, cs[row], s);
            }
            assert_eq!(
                &got[start..start + row_len],
                &want[..],
                "matrix_at row {row} row_len {row_len} field {} order {}",
                F::NAME,
                <F as Field>::ORDER
            );
        }
        for (&start, gap) in starts.iter().zip(&gaps_before) {
            let gap_start = start + row_len;
            assert_eq!(
                &got[gap_start..gap_start + gap.len()],
                &gap[..],
                "gap after row untouched"
            );
        }

        // Row-interleaved addition stays elementwise over whole rows.
        let rows = nsrc.max(2);
        let len = row_len * rows;
        let src = canon_noise::<F>(len, 0x1a1);
        let mut got = canon_noise::<F>(len, 0x1a2);
        let mut want = got.clone();
        ops::add_assign_rows::<F>(&mut got, row_len, &src);
        oracle_add_assign::<F>(&mut want, &src);
        assert_eq!(got, want, "add_assign_rows row {row_len}");

        // Offset gather with every coefficient one.
        let live = row_len;
        let region = noise(live * 4, 0x2a1);
        let offsets: Vec<u32> = (0..4u32).map(|i| i * live as u32).collect();
        let mut got = canon_noise::<F>(live, 0x2a2);
        let mut want = got.clone();
        ops::add_gather_offsets::<F>(&mut got, &offsets, &region);
        for &start in &offsets {
            oracle_add_assign::<F>(&mut want, &region[start as usize..start as usize + live]);
        }
        assert_eq!(got, want, "add_gather_offsets row {row_len}");
    }
}

/// Prepared forms drive the same kernels with the coefficient resolved once.
#[cfg(feature = "alloc")]
fn check_prepared_reuse<F: FieldBuffer>(coeffs: &[Elem<F>]) {
    let row_len = 8 * F::BYTES;
    let nsrc = coeffs.len();
    let srcs: Vec<Vec<u8>> = (0..nsrc)
        .map(|i| canon_noise::<F>(row_len, 0x300 + i as u64))
        .collect();
    let src_refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
    assert_ne!(srcs[0], srcs[1], "matrix sources must be distinguishable");

    // Every coefficient, identity or not, is prepared once and reused over
    // distinct sources.
    for &coeff in coeffs {
        let single = ops::Coeff::<F>::new(coeff);
        for src in &src_refs {
            let mut got = canon_noise::<F>(row_len, 0x301);
            let mut want = got.clone();
            ops::mul_add_with::<F>(&mut got, &single, src);
            oracle_mul_add::<F>(&mut want, coeff, src);
            assert_eq!(got, want, "prepared mul_add reuse");

            let mut got = noise(row_len, 0x302);
            ops::mul_into_with::<F>(&mut got, &single, src);
            let mut want = src.to_vec();
            oracle_mul_assign::<F>(&mut want, coeff);
            assert_eq!(got, want, "prepared mul_into reuse");
        }
        assert_eq!(single.value(), coeff, "prepared keeps its coefficient");
    }

    let vector = ops::CoeffVec::<F>::new(coeffs);
    let mut got = canon_noise::<F>(row_len * nsrc, 0x310);
    let mut want = got.clone();
    ops::mul_add_scatter_with::<F>(&mut got, row_len, vector.as_ref(), &srcs[0]);
    for (row, &c) in want.chunks_exact_mut(row_len).zip(coeffs) {
        oracle_mul_add::<F>(row, c, &srcs[0]);
    }
    assert_eq!(got, want, "prepared scatter");

    let mut got = canon_noise::<F>(row_len, 0x320);
    let mut want = got.clone();
    ops::mul_add_gather_with::<F>(&mut got, vector.as_ref(), &src_refs);
    accumulate_gather::<F>(&mut want, coeffs, &src_refs);
    assert_eq!(got, want, "prepared gather");

    let mut got = canon_noise::<F>(row_len, 0x330);
    let mut want = vec![0u8; row_len];
    ops::mul_into_gather_with::<F>(&mut got, vector.as_ref(), &src_refs);
    accumulate_gather::<F>(&mut want, coeffs, &src_refs);
    assert_eq!(got, want, "prepared overwrite gather");

    // Two distinct sources with distinct coefficient columns, so a swapped
    // source index or column stride changes the result.
    let flat: Vec<Elem<F>> = coeffs
        .iter()
        .copied()
        .chain(coeffs.iter().rev().map(|c| *c + Elem::<F>::ONE))
        .collect();
    let matrix = ops::CoeffMatrix::<F>::from_source_major(2, nsrc, &flat);
    let matrix_refs: Vec<&[u8]> = vec![src_refs[0], src_refs[1]];
    let nrows = nsrc;

    let mut got = canon_noise::<F>(row_len * nrows, 0x340);
    let mut want = got.clone();
    ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &matrix_refs);
    for row in 0..nrows {
        for (source, &src) in matrix_refs.iter().enumerate() {
            let coeff = flat[source * nrows + row];
            oracle_mul_add::<F>(&mut want[row * row_len..(row + 1) * row_len], coeff, src);
        }
    }
    assert_eq!(got, want, "prepared matrix");

    let mut overwrote = canon_noise::<F>(row_len * nrows, 0x350);
    let mut want_overwrite = vec![0u8; row_len * nrows];
    for row in 0..nrows {
        for (source, &src) in matrix_refs.iter().enumerate() {
            let coeff = flat[source * nrows + row];
            let seg = &mut want_overwrite[row * row_len..(row + 1) * row_len];
            oracle_mul_add::<F>(seg, coeff, src);
        }
    }
    ops::mul_into_matrix_with::<F>(&mut overwrote, row_len, &matrix, &matrix_refs);
    assert_eq!(overwrote, want_overwrite, "prepared overwrite matrix");
}

/// Noncanonical lanes through the packed dispatch: arithmetic paths emit
/// canonical lanes equal to the oracle over the reduced values, and the
/// documented shortcuts preserve the alias bytes exactly.
fn check_alias_lanes<F: FieldBuffer>(modulus: u64, aliases: &[u64], coeff: Elem<F>) {
    let alias_buf: Vec<u8> = aliases.iter().flat_map(|a| a.to_le_bytes()).collect();
    let len = alias_buf.len();
    let other = canon_noise::<F>(len, 0x500);
    let assert_canonical = |buf: &[u8], what: &str| {
        for lane in buf.chunks_exact(F::BYTES) {
            let mut word = 0u64;
            for (shift, &byte) in lane.iter().enumerate() {
                word |= u64::from(byte) << (8 * shift);
            }
            assert!(word < modulus, "{what}: lane {word} not canonical");
        }
    };

    let (mut got, mut want) = (alias_buf.clone(), alias_buf.clone());
    ops::add_assign::<F>(&mut got, &other);
    oracle_add_assign::<F>(&mut want, &other);
    assert_eq!(got, want, "add_assign over aliases");
    assert_canonical(&got, "add_assign");

    let (mut got, mut want) = (alias_buf.clone(), alias_buf.clone());
    ops::mul_add::<F>(&mut got, coeff, &other);
    oracle_mul_add::<F>(&mut want, coeff, &other);
    assert_eq!(got, want, "mul_add into aliases");
    assert_canonical(&got, "mul_add");

    if !coeff.is_one() {
        let (mut got, mut want) = (alias_buf.clone(), alias_buf.clone());
        ops::mul_assign::<F>(&mut got, coeff);
        oracle_mul_assign::<F>(&mut want, coeff);
        assert_eq!(got, want, "mul_assign over aliases");
        assert_canonical(&got, "mul_assign");

        let mut got = noise(len, 0x501);
        ops::mul_into::<F>(&mut got, coeff, &alias_buf);
        let mut want = alias_buf.clone();
        oracle_mul_assign::<F>(&mut want, coeff);
        assert_eq!(got, want, "mul_into from aliases");
        assert_canonical(&got, "mul_into");
    }

    let (mut got, mut want) = (alias_buf.clone(), alias_buf.clone());
    ops::sub_assign_scalar::<F>(&mut got, coeff);
    oracle_sub_scalar::<F>(&mut want, coeff);
    assert_eq!(got, want, "sub_assign_scalar over aliases");
    assert_canonical(&got, "sub_assign_scalar");

    let (mut got, mut want) = (other.clone(), other.clone());
    ops::sub_assign::<F>(&mut got, &alias_buf);
    oracle_sub_assign::<F>(&mut want, &alias_buf);
    assert_eq!(got, want, "sub_assign from aliases");
    assert_canonical(&got, "sub_assign");

    let (mut got, mut want) = (vec![0u8; len], vec![0u8; len]);
    ops::mul_elementwise_into::<F>(&mut got, &alias_buf, &other);
    oracle_mul_elementwise::<F>(&mut want, &alias_buf, &other);
    assert_eq!(got, want, "mul_elementwise of aliases");
    assert_canonical(&got, "mul_elementwise");

    // Shortcuts preserve bytes, aliases included.
    let mut got = alias_buf.clone();
    ops::mul_add::<F>(&mut got, Elem::<F>::ZERO, &other);
    assert_eq!(got, alias_buf, "zero accumulation keeps alias bytes");
    let mut got = alias_buf.clone();
    ops::mul_assign::<F>(&mut got, Elem::<F>::ONE);
    assert_eq!(got, alias_buf, "one scaling keeps alias bytes");
    let mut got = noise(len, 0x502);
    ops::mul_into::<F>(&mut got, Elem::<F>::ONE, &alias_buf);
    assert_eq!(got, alias_buf, "one overwrite copies alias bytes");
}

#[test]
fn residue_rows_match_oracle() {
    let coeffs3 = elems!(P3, [0, 1, 3, 4, u8::MAX]);
    let coeffs7 = elems!(P7, [0, 1, 3, 6, 7, 8, u8::MAX]);
    let coeffs_byte = elems!(PByte, [0, 1, 2, 100, 101, u8::MAX]);
    let coeffs_short = elems!(PShort, [0, 1, 2, 65_520, 65_521, u16::MAX]);
    let coeffs_prime = elems!(
        PPrime,
        [0, 1, 123_456_789, 999_999_999, 1_000_000_007, u32::MAX]
    );
    let coeffs_full = elems!(PFull, [0, 1, 2, 4_294_967_290, 4_294_967_291, u32::MAX]);
    let coeffs_wide = elems!(
        PWide,
        [
            0,
            1,
            1 << 63,
            0xFFFF_FFFF_FFFF_FFC4,
            0xFFFF_FFFF_FFFF_FFC5,
            u64::MAX
        ]
    );
    check_elementwise::<P7>(&coeffs7);
    check_shapes::<P7>(&coeffs7[1..6]);
    check_elementwise::<PByte>(&coeffs_byte);
    check_shapes::<PByte>(&coeffs_byte[1..5]);
    check_elementwise::<PShort>(&coeffs_short);
    check_shapes::<PShort>(&coeffs_short[1..5]);
    check_elementwise::<PPrime>(&coeffs_prime);
    check_shapes::<PPrime>(&coeffs_prime[1..5]);
    check_elementwise::<PFull>(&coeffs_full);
    check_shapes::<PFull>(&coeffs_full[1..5]);
    check_elementwise::<PWide>(&coeffs_wide);
    check_shapes::<PWide>(&coeffs_wide[1..5]);
    check_elementwise::<P3>(&coeffs3);
    check_shapes::<P3>(&coeffs3[1..4]);
}

/// Prepared reuse needs the allocation feature for the owned collections.
#[test]
#[cfg(feature = "alloc")]
fn residue_prepared_reuse_matches_one_shot() {
    check_prepared_reuse::<P7>(&elems!(P7, [1, 3, 6, 7, 8]));
    check_prepared_reuse::<PByte>(&elems!(PByte, [1, 2, 100, 101]));
    check_prepared_reuse::<PShort>(&elems!(PShort, [1, 2, 65_520, 65_521]));
    check_prepared_reuse::<PPrime>(&elems!(
        PPrime,
        [1, 123_456_789, 999_999_999, 1_000_000_007]
    ));
    check_prepared_reuse::<PFull>(&elems!(PFull, [1, 2, 4_294_967_290, 4_294_967_291]));
    check_prepared_reuse::<PWide>(&elems!(
        PWide,
        [1, 1 << 63, 0xFFFF_FFFF_FFFF_FFC4, 0xFFFF_FFFF_FFFF_FFC5]
    ));
    check_prepared_reuse::<P3>(&elems!(P3, [1, 3, 4]));
}

#[test]
fn alias_lanes_canonicalize_through_packed_ops() {
    check_alias_lanes::<P7>(7, &[7, 8, 14, u64::from(u8::MAX)], Elem::<P7>::from_raw(3));
    check_alias_lanes::<PPrime>(
        1_000_000_007,
        &[1_000_000_007, 1_000_000_008, u64::from(u32::MAX)],
        Elem::<PPrime>::from_raw(123_456_789),
    );
    check_alias_lanes::<PWide>(
        0xFFFF_FFFF_FFFF_FFC5,
        &[0xFFFF_FFFF_FFFF_FFC5, 0xFFFF_FFFF_FFFF_FFC6, u64::MAX],
        Elem::<PWide>::from_raw(0xFFFF_FFFF_FFFF_FFC4),
    );
    check_alias_lanes::<P3>(3, &[3, 4, 6, u64::from(u8::MAX)], Elem::<P3>::ONE);
}

#[test]
fn small_prime_broadcast_output_is_canonical() {
    for &lane in &[3u8, 4, 5, 6, u8::MAX] {
        let mut buf = vec![lane; 3];
        ops::add_assign_scalar::<P3>(&mut buf, Elem::<P3>::ONE);
        for (i, &b) in buf.iter().enumerate() {
            let want = ((u16::from(lane) % 3) + 1) as u8 % 3;
            assert_eq!(b, want, "broadcast add lane {i} from {lane}");
        }
        ops::sub_assign_scalar::<P3>(&mut buf, Elem::<P3>::ONE);
        for (i, &b) in buf.iter().enumerate() {
            assert_eq!(b, lane % 3, "broadcast sub lane {i} from {lane}");
        }
    }
    let mut a = [4u8; 2];
    let mut b = [6u8; 2];
    canon::<P3>(&mut a);
    canon::<P3>(&mut b);
    ops::add_assign::<P3>(&mut a, &b);
    for &lane_b in &a {
        assert_eq!(lane_b, 1);
    }
}

#[test]
fn zero_and_one_coefficients_preserve_contracts() {
    let row_len = 16;
    let len = row_len * 3;
    let src = canon_noise::<PPrime>(len, 0x410);
    let mut got = canon_noise::<PPrime>(len, 0x420);
    let want = got.clone();
    ops::mul_add::<PPrime>(&mut got, Elem::<PPrime>::ZERO, &src);
    assert_eq!(got, want, "zero accumulation");

    let mut got = src.clone();
    ops::mul_assign::<PPrime>(&mut got, Elem::<PPrime>::ONE);
    assert_eq!(got, src, "one scaling");

    let mut got = vec![0u8; len];
    ops::mul_into::<PPrime>(&mut got, Elem::<PPrime>::ONE, &src);
    assert_eq!(got, src, "one overwrite copies");

    let mut got = src.clone();
    ops::mul_assign::<PPrime>(&mut got, Elem::<PPrime>::ZERO);
    assert!(got.iter().all(|&b| b == 0), "zero scaling");
}

#[test]
#[cfg(feature = "alloc")]
fn packing_round_trips_and_rejects_bad_geometry() {
    let elems = [
        Elem::<PPrime>::ZERO,
        Elem::<PPrime>::ONE,
        Elem::<PPrime>::from_raw(1_000_000_007), // alias of zero
        Elem::<PPrime>::from_raw(515),
    ];
    let packed = ops::pack_to_vec::<PPrime>(&elems);
    assert_eq!(packed.len(), elems.len() * <PPrime as FieldBuffer>::BYTES);
    let mut out = [Elem::<PPrime>::ZERO; 4];
    ops::unpack::<PPrime>(&mut out, &packed);
    assert_eq!(out, elems);
    assert_eq!(
        &packed[8..12],
        &0u32.to_le_bytes(),
        "alias packs canonically"
    );
}

#[test]
#[should_panic]
fn mul_add_rejects_length_mismatch() {
    let mut dst = vec![0u8; 16];
    let src = vec![0u8; 24];
    ops::mul_add::<P7>(&mut dst, Elem::<P7>::ONE, &src);
}

#[test]
#[should_panic]
fn mul_add_rejects_partial_lane() {
    // Four-byte lanes: a matching length that is not a whole lane.
    let mut dst = vec![0u8; 14];
    let src = vec![0u8; 14];
    ops::mul_add::<PPrime>(&mut dst, Elem::<PPrime>::ONE, &src);
}

#[test]
#[should_panic(expected = "mul_add_scatter:")]
fn scatter_rejects_wrong_row_count() {
    let mut rows = vec![0u8; 8 * 2];
    let src = vec![0u8; 8];
    let coeffs = [Elem::<P7>::ONE, Elem::<P7>::ONE, Elem::<P7>::ONE];
    ops::mul_add_scatter::<P7>(&mut rows, 8, &coeffs, &src);
}

#[test]
#[should_panic]
fn matrix_rejects_wrong_coefficient_count() {
    let mut rows = vec![0u8; 8 * 2];
    let srcs = [vec![0u8; 8], vec![0u8; 8]];
    let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
    let coeffs = [Elem::<P7>::ONE];
    let terms: Vec<(&[Elem<P7>], &[u8])> = refs.iter().map(|s| (&coeffs[..], *s)).collect();
    ops::mul_add_matrix::<P7>(&mut rows, 8, 2, &terms);
}

#[test]
#[should_panic(expected = "mul_into_gather:")]
fn mul_into_gather_rejects_mismatched_source_count() {
    let srcs = [[0u8; 8]];
    let refs: Vec<&[u8]> = srcs.iter().map(|s| s.as_slice()).collect();
    let coeffs = [Elem::<P7>::ONE, Elem::<P7>::ONE];
    let dst = &mut [0u8; 8];
    ops::mul_into_gather::<P7>(dst, &coeffs, &refs);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_gather_with:")]
fn prepared_zero_gather_rejects_mismatched_source_count() {
    let coeffs = ops::CoeffVec::<PPrime>::new(&[Elem::<PPrime>::ZERO]);
    let src = [0u8; 8];
    let mut dst = [0u8; 8];
    ops::mul_into_gather_with(&mut dst, coeffs.as_ref(), &[&src, &src]);
}

#[test]
#[cfg(feature = "alloc")]
#[should_panic(expected = "mul_into_gather_with:")]
fn prepared_zero_gather_rejects_mismatched_source_length() {
    let coeffs = ops::CoeffVec::<PPrime>::new(&[Elem::<PPrime>::ZERO]);
    let src = [0u8; 4];
    let mut dst = [0u8; 8];
    ops::mul_into_gather_with(&mut dst, coeffs.as_ref(), &[&src]);
}

#[test]
fn empty_buffers_are_no_ops() {
    let mut dst: Vec<u8> = vec![];
    let src: Vec<u8> = vec![];
    ops::mul_add::<P7>(&mut dst, Elem::<P7>::ONE, &src);
    ops::add_assign::<P7>(&mut dst, &src);
    ops::sub_assign::<P7>(&mut dst, &src);
    ops::mul_elementwise_into::<P7>(&mut dst, &src, &src);
    ops::mul_assign::<P7>(&mut dst, Elem::<P7>::ZERO);
    assert!(dst.is_empty());
    ops::mul_into_gather::<P7>(&mut dst, &[], &[]);
    assert!(dst.is_empty());
}

/// Four-byte row elementwise products against the independent `u128` oracle,
/// with raw noncanonical lanes in and canonical lanes out.
#[test]
fn four_byte_elementwise_matches_u128_oracle() {
    type Row = PFull;
    const P: u64 = 4_294_967_291;
    const EDGES: [u64; 8] = [0, 1, P - 1, P, P + 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    for lanes in [0usize, 1, 2, 7, 8, 9, 16, 64] {
        let mut a = noise(lanes * 4, 0x5eed + lanes as u64);
        let mut b = noise(lanes * 4, 0xb00b + lanes as u64);
        for (i, lane) in a.chunks_exact_mut(4).enumerate() {
            lane.copy_from_slice(&(EDGES[i % EDGES.len()] as u32).to_le_bytes());
        }
        for (i, lane) in b.chunks_exact_mut(4).enumerate() {
            lane.copy_from_slice(&(EDGES[(i + 3) % EDGES.len()] as u32).to_le_bytes());
        }
        let mut want = vec![0u8; lanes * 4];
        for ((w, x), y) in want
            .chunks_exact_mut(4)
            .zip(a.chunks_exact(4))
            .zip(b.chunks_exact(4))
        {
            let x = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % P;
            let y = u64::from(u32::from_le_bytes(y.try_into().unwrap())) % P;
            w.copy_from_slice(&((x as u128 * y as u128 % P as u128) as u32).to_le_bytes());
        }
        let mut got = vec![0u8; lanes * 4];
        ops::mul_elementwise_into::<Row>(&mut got, &a, &b);
        assert_eq!(got, want, "mul_elementwise lanes {lanes}");
        for lane in got.chunks_exact(4) {
            assert!(
                u64::from(u32::from_le_bytes(lane.try_into().unwrap())) < P,
                "canonical output lanes {lanes}"
            );
        }
        let mut got_assign = a.clone();
        ops::mul_elementwise_assign::<Row>(&mut got_assign, &b);
        assert_eq!(got_assign, want, "mul_elementwise_assign lanes {lanes}");
    }
}

/// `sum_t (x_t mod P) * c_t mod P`, with source-major coefficients.
#[cfg(feature = "alloc")]
fn dot_row<F: FieldBuffer>(
    p: u64,
    sources: &[Vec<u8>],
    coeffs: &[Elem<F>],
    row: usize,
    nrows: usize,
    row_len: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; row_len];
    for (l, w) in out.chunks_exact_mut(4).enumerate() {
        let mut acc: u128 = 0;
        for (t, src) in sources.iter().enumerate() {
            let x = u64::from(u32::from_le_bytes(
                src[l * 4..l * 4 + 4].try_into().unwrap(),
            )) % p;
            let mut cb = [0u8; 4];
            F::encode(&mut cb, coeffs[t * nrows + row]);
            acc += x as u128 * u128::from(u32::from_le_bytes(cb));
        }
        w.copy_from_slice(&((acc % u128::from(p)) as u32).to_le_bytes());
    }
    out
}

/// Adds the oracle row into raw destination lanes modulo `P`, per lane.
#[cfg(feature = "alloc")]
fn add_dot_mod(p: u64, dst_row: &[u8], dot: &[u8]) -> Vec<u8> {
    dst_row
        .chunks_exact(4)
        .zip(dot.chunks_exact(4))
        .map(|(d, r)| {
            let d = u64::from(u32::from_le_bytes(d.try_into().unwrap())) % p;
            let r = u64::from(u32::from_le_bytes(r.try_into().unwrap()));
            ((d + r) % p) as u32
        })
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// Delayed-reduction prepared matrices through `ops`: the routed and
/// fallback geometries against the independent block-final `u128` oracle
/// `sum_i (x_i mod P) * c_i mod P`, then overwrite or modular add of the
/// raw destination. Covers every listed prime (including the `K = 1` row,
/// which stays on the fallback path), source counts around each `K`,
/// output counts 1..=6, lane counts 0..=17 plus one long row, all-ones
/// sources, coefficients {0, 1, P-1}, and destination offsets.
#[cfg(feature = "alloc")]
#[test]
fn delayed_prepared_matrix_matches_u128_oracle() {
    fn check<F: FieldBuffer>(p: u64) {
        let k = ((1u128 << 32) / p as u128) as usize;
        let mut counts = vec![0usize, 1, 16, 17];
        if k >= 2 {
            counts.extend([k - 1, k, k + 1]);
        }
        counts.sort_unstable();
        counts.dedup();
        let mut lane_counts: Vec<usize> = (0..=17).collect();
        lane_counts.push(260);
        for &nterms in &counts {
            let lanes: Vec<usize> = if nterms > 32 {
                vec![1, 9]
            } else {
                lane_counts.clone()
            };
            for &lanes in &lanes {
                let row_len = lanes * 4;
                for nrows in 1..=6usize {
                    for &offset in &[0usize, 4] {
                        let coeffs: Vec<Elem<F>> = (0..nterms * nrows)
                            .map(|i| from_raw_u64::<F>([0, 1, p - 1][i % 3]))
                            .collect();
                        let matrix =
                            ops::CoeffMatrix::<F>::from_source_major(nterms, nrows, &coeffs);
                        for &ones in &[false, true] {
                            let sources: Vec<Vec<u8>> = (0..nterms)
                                .map(|t| {
                                    if ones {
                                        vec![0xFFu8; row_len]
                                    } else {
                                        noise(row_len, 0xe1 + p + t as u64 + lanes as u64)
                                    }
                                })
                                .collect();
                            let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                            let mut want = vec![0u8; nrows * row_len];
                            for j in 0..nrows {
                                want[j * row_len..(j + 1) * row_len].copy_from_slice(
                                    &dot_row::<F>(p, &sources, &coeffs, j, nrows, row_len),
                                );
                            }
                            let pad = offset + nrows * row_len + offset;
                            let mut backing = noise(pad, 0xe2 + p + nterms as u64);
                            let before = backing.clone();
                            {
                                let rows = &mut backing[offset..offset + nrows * row_len];
                                for b in rows.iter_mut() {
                                    *b = b.wrapping_mul(3).wrapping_add(0x5a);
                                }
                                ops::mul_into_matrix_with::<F>(rows, row_len, &matrix, &refs);
                                assert!(ops::is_equal::<F>(rows, &want), "into p {p}");
                            }
                            assert_eq!(&backing[..offset], &before[..offset]);
                            assert_eq!(
                                &backing[offset + nrows * row_len..],
                                &before[offset + nrows * row_len..]
                            );

                            let mut backing = noise(pad, 0xe3 + p + nterms as u64);
                            let before = backing.clone();
                            let region = backing[offset..offset + nrows * row_len].to_vec();
                            {
                                let rows = &mut backing[offset..offset + nrows * row_len];
                                ops::mul_add_matrix_with::<F>(rows, row_len, &matrix, &refs);
                                for j in 0..nrows {
                                    let seg = &rows[j * row_len..(j + 1) * row_len];
                                    if (0..nterms).all(|t| coeffs[t * nrows + j].is_zero()) {
                                        assert_eq!(
                                            seg,
                                            &region[j * row_len..(j + 1) * row_len],
                                            "zero row untouched"
                                        );
                                        continue;
                                    }
                                    let want_add = add_dot_mod(
                                        p,
                                        &region[j * row_len..(j + 1) * row_len],
                                        &want[j * row_len..(j + 1) * row_len],
                                    );
                                    assert_eq!(seg, &want_add[..], "add p {p}");
                                }
                            }
                            assert_eq!(&backing[..offset], &before[..offset]);
                            assert_eq!(
                                &backing[offset + nrows * row_len..],
                                &before[offset + nrows * row_len..]
                            );
                        }
                    }
                }
            }
        }
    }
    check::<P65537>(65_537);
    check::<PPrime>(1_000_000_007);
    check::<P1073741827>(1_073_741_827);
    check::<P1280000003>(1_280_000_003);
    check::<P1431655751>(1_431_655_751);
    check::<P2013265921>(2_013_265_921);
    check::<P2147483647>(2_147_483_647);
    check::<PFull>(4_294_967_291);
}

/// Routed residue results equal the portable per-pair composition byte for
/// byte on every tier: single-row `_into`/`_add`/`_assign`, their `_with`
/// prepared forms, and prepared matrix `_into`/`_add` — over raw
/// all-ones sources and destinations, zero/unit coefficients, and
/// coefficient matrices with 0/1 entries.
#[cfg(feature = "alloc")]
#[test]
fn routed_residue_matches_portable_composition_byte_for_byte() {
    fn portable_into<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        if coeff.is_zero() {
            dst.fill(0);
            return;
        }
        if coeff.is_one() {
            dst.copy_from_slice(src);
            return;
        }
        for (d, s) in dst
            .chunks_exact_mut(F::BYTES)
            .zip(src.chunks_exact(F::BYTES))
        {
            F::encode(d, F::decode(s) * coeff);
        }
    }

    fn portable_add<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        if coeff.is_zero() {
            return;
        }
        if coeff.is_one() {
            oracle_add_assign::<F>(dst, src);
            return;
        }
        for (d, s) in dst
            .chunks_exact_mut(F::BYTES)
            .zip(src.chunks_exact(F::BYTES))
        {
            F::encode(d, F::decode(d) + F::decode(s) * coeff);
        }
    }

    fn portable_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
        if coeff.is_one() {
            return;
        }
        if coeff.is_zero() {
            dst.fill(0);
            return;
        }
        for d in dst.chunks_exact_mut(F::BYTES) {
            F::encode(d, F::decode(d) * coeff);
        }
    }

    fn check<F: FieldBuffer>(coeffs: &[Elem<F>]) {
        assert!(F::BYTES == 4, "consistency test covers four-byte rows");
        for &lanes in &[1usize, 7, 8, 9, 15, 16, 17] {
            let row_len = lanes * 4;
            let raw_srcs: Vec<Vec<u8>> =
                vec![noise(row_len, 0x600 + lanes as u64), vec![0xFFu8; row_len]];
            let raw_dsts: Vec<Vec<u8>> =
                vec![noise(row_len, 0x610 + lanes as u64), vec![0xFFu8; row_len]];
            for src in &raw_srcs {
                for dst0 in &raw_dsts {
                    for &coeff in coeffs {
                        let single = ops::Coeff::<F>::new(coeff);
                        let raw = coeff.to_raw();
                        let mut got = dst0.clone();
                        ops::mul_into::<F>(&mut got, coeff, src);
                        let mut want = dst0.clone();
                        portable_into::<F>(&mut want, coeff, src);
                        assert_eq!(got, want, "mul_into lanes {lanes} coeff {raw:?}");
                        let mut got = dst0.clone();
                        ops::mul_into_with::<F>(&mut got, &single, src);
                        assert_eq!(got, want, "mul_into_with lanes {lanes} coeff {raw:?}");
                        let mut got = dst0.clone();
                        ops::mul_add::<F>(&mut got, coeff, src);
                        let mut want = dst0.clone();
                        portable_add::<F>(&mut want, coeff, src);
                        assert_eq!(got, want, "mul_add lanes {lanes} coeff {raw:?}");
                        let mut got = dst0.clone();
                        ops::mul_add_with::<F>(&mut got, &single, src);
                        assert_eq!(got, want, "mul_add_with lanes {lanes} coeff {raw:?}");
                        let mut got = dst0.clone();
                        ops::mul_assign::<F>(&mut got, coeff);
                        let mut want = dst0.clone();
                        portable_assign::<F>(&mut want, coeff);
                        assert_eq!(got, want, "mul_assign lanes {lanes} coeff {raw:?}");
                        let mut got = dst0.clone();
                        ops::mul_assign_with::<F>(&mut got, &single);
                        assert_eq!(got, want, "mul_assign_with lanes {lanes} coeff {raw:?}");
                    }
                }
            }
            let patterns: Vec<Vec<u64>> = vec![
                vec![0, 0, 0, 0],
                vec![1, 0, 0, 1],
                vec![0, 1, 1, 0],
                vec![1, 1, 1, 1],
            ];
            for pattern in &patterns {
                let flat: Vec<Elem<F>> = pattern
                    .iter()
                    .map(|&c| Elem::<F>::from_residue(c).expect("0/1 below the characteristic"))
                    .collect();
                let matrix = ops::CoeffMatrix::<F>::from_source_major(1, 4, &flat);
                let src_refs: Vec<&[u8]> = raw_srcs.iter().map(Vec::as_slice).collect();
                let rows: Vec<u8> = (0..4)
                    .flat_map(|j| raw_dsts[j % 2].iter().copied())
                    .collect();
                let mut got = rows.clone();
                ops::mul_into_matrix_with::<F>(&mut got, row_len, &matrix, &src_refs[..1]);
                let mut want = vec![0u8; 4 * row_len];
                for (j, seg) in want.chunks_exact_mut(row_len).enumerate() {
                    portable_add::<F>(seg, flat[j], &raw_srcs[0]);
                }
                assert!(
                    ops::is_equal::<F>(&got, &want),
                    "matrix into lanes {lanes} pattern {pattern:?}"
                );
                let mut got = rows.clone();
                ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &src_refs[..1]);
                let mut want = rows.clone();
                for (j, seg) in want.chunks_exact_mut(row_len).enumerate() {
                    portable_add::<F>(seg, flat[j], &raw_srcs[0]);
                }
                assert_eq!(got, want, "matrix add lanes {lanes} pattern {pattern:?}");
            }
        }
    }

    check::<P65537>(&elems!(P65537, [0, 1, 2, 65_536]));
    check::<PPrime>(&elems!(PPrime, [0, 1, 2, 1_000_000_006]));
}

/// Four-output prepared matrices on both sides of the delayed route,
/// against the `u128` oracle: the `K == 1` row (never routed, depth below
/// two), rows below the routed depth floor, and deeper rows, at source
/// counts below, at, and above the routed source minimum, for overwrite
/// and accumulation over raw destinations.
#[cfg(feature = "alloc")]
#[test]
fn delayed_route_boundaries_match_u128_oracle() {
    fn check<F: FieldBuffer>(p: u64) {
        let row_len = 64 * 4;
        for &nterms in &[7usize, 8, 9] {
            let coeffs: Vec<Elem<F>> = (0..nterms * 4)
                .map(|i| from_raw_u64::<F>([2, 3, 5][i % 3]))
                .collect();
            let matrix = ops::CoeffMatrix::<F>::from_source_major(nterms, 4, &coeffs);
            let sources: Vec<Vec<u8>> = (0..nterms)
                .map(|t| noise(row_len, 0xf1 + p + t as u64))
                .collect();
            let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
            let mut want = vec![0u8; 4 * row_len];
            for j in 0..4 {
                want[j * row_len..(j + 1) * row_len]
                    .copy_from_slice(&dot_row::<F>(p, &sources, &coeffs, j, 4, row_len));
            }
            let mut got = noise(4 * row_len, 0xf2 + p + nterms as u64);
            ops::mul_into_matrix_with::<F>(&mut got, row_len, &matrix, &refs);
            assert_eq!(got, want, "into p {p} terms {nterms}");
            let mut got = noise(4 * row_len, 0xf3 + p + nterms as u64);
            let before = got.clone();
            ops::mul_add_matrix_with::<F>(&mut got, row_len, &matrix, &refs);
            for j in 0..4 {
                let want_add = add_dot_mod(
                    p,
                    &before[j * row_len..(j + 1) * row_len],
                    &want[j * row_len..(j + 1) * row_len],
                );
                assert_eq!(
                    &got[j * row_len..(j + 1) * row_len],
                    &want_add[..],
                    "add p {p} terms {nterms}"
                );
            }
        }
    }
    check::<P1073741827>(1_073_741_827);
    check::<P1431655751>(1_431_655_751);
    check::<PPrime>(1_000_000_007);
    check::<P858993433>(858_993_433);
    check::<P536870909>(536_870_909);
    check::<P65537>(65_537);
    check::<P1280000003>(1_280_000_003);
    check::<PFull>(4_294_967_291);
}

#[cfg(feature = "alloc")]
#[test]
fn matrix_accumulate_all_zero_row_matches_portable() {
    fn check<F: FieldBuffer>(p: u64) {
        let row_len = 64 * 4;
        let nterms = 16;
        let coeffs: Vec<Elem<F>> = (0..nterms * 4)
            .map(|i| {
                if i % 4 == 2 {
                    Elem::<F>::ZERO
                } else {
                    from_raw_u64::<F>(2 + (i as u64 % 7))
                }
            })
            .collect();
        let matrix = ops::CoeffMatrix::<F>::from_source_major(nterms, 4, &coeffs);
        let sources: Vec<Vec<u8>> = (0..nterms)
            .map(|t| noise(row_len, 0xf8 + t as u64))
            .collect();
        let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let mut dst: Vec<u8> = (0..4 * row_len)
            .map(|i| (p + (i as u64 % (u64::from(u32::MAX) - p + 1))) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        let before = dst.clone();
        ops::mul_add_matrix_with::<F>(&mut dst, row_len, &matrix, &refs);
        let mut want = before.clone();
        for j in 0..4 {
            for t in 0..nterms {
                let c = coeffs[t * 4 + j];
                if c.is_zero() {
                    continue;
                }
                let mut cb = [0u8; 4];
                F::encode(&mut cb, c);
                let cv = u32::from_le_bytes(cb) as u128;
                for (d, x) in want[j * row_len..(j + 1) * row_len]
                    .chunks_exact_mut(4)
                    .zip(sources[t].chunks_exact(4))
                {
                    let a = u64::from(u32::from_le_bytes(d.try_into().unwrap())) % p;
                    let xv = u64::from(u32::from_le_bytes(x.try_into().unwrap())) % p;
                    d.copy_from_slice(
                        &(((a as u128 + xv as u128 * cv) % p as u128) as u32).to_le_bytes(),
                    );
                }
            }
        }
        assert_eq!(dst, want, "all-zero row accumulate p {p}");
        assert_eq!(
            &dst[2 * row_len..3 * row_len],
            &before[2 * row_len..3 * row_len]
        );
    }
    check::<PPrime>(1_000_000_007);
    check::<P858993433>(858_993_433);
    check::<PFull>(4_294_967_291);
}

/// Overwrite gathers ignore the prior destination and treat their
/// degenerate coefficient lists - no sources, all zero, one source, and a
/// zero, unit, or zero-alias leading term - as accumulation from zero, in
/// both the one-shot and prepared forms on every residue width class.
#[cfg(feature = "alloc")]
#[test]
fn overwrite_gather_degenerate_coefficients_match_oracle() {
    fn check<F: FieldBuffer>(general: Elem<F>, alias: Elem<F>) {
        let row_len = 64 * F::BYTES;
        let srcs: Vec<Vec<u8>> = (0..3)
            .map(|i| canon_noise::<F>(row_len, 0x700 + i))
            .collect();
        let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
        let (zero, one) = (Elem::<F>::ZERO, Elem::<F>::ONE);
        let shapes: [&[Elem<F>]; 7] = [
            &[],
            &[zero, alias],
            &[general],
            &[zero],
            &[zero, general, one],
            &[one, general, zero],
            &[alias, general],
        ];
        for (shape, coeffs) in shapes.iter().enumerate() {
            let sources = &refs[..coeffs.len()];
            let mut want = vec![0u8; row_len];
            accumulate_gather::<F>(&mut want, coeffs, sources);

            let mut got = noise(row_len, 0x7FF);
            ops::mul_into_gather::<F>(&mut got, coeffs, sources);
            assert_eq!(got, want, "{} mul_into_gather shape {shape}", F::NAME);

            let prepared = ops::CoeffVec::<F>::new(coeffs);
            let mut got = noise(row_len, 0x7FF);
            ops::mul_into_gather_with::<F>(&mut got, prepared.as_ref(), sources);
            assert_eq!(got, want, "{} mul_into_gather_with shape {shape}", F::NAME);
        }
    }
    check::<P3>(Elem::<P3>::ONE, Elem::<P3>::from_raw(3));
    check::<P7>(Elem::<P7>::from_raw(3), Elem::<P7>::from_raw(7));
    check::<PByte>(Elem::<PByte>::from_raw(57), Elem::<PByte>::from_raw(101));
    check::<PShort>(
        Elem::<PShort>::from_raw(40_000),
        Elem::<PShort>::from_raw(65_521),
    );
    check::<PPrime>(
        Elem::<PPrime>::from_raw(123_456_789),
        Elem::<PPrime>::from_raw(1_000_000_007),
    );
    check::<PFull>(
        Elem::<PFull>::from_raw(4_000_000_000),
        Elem::<PFull>::from_raw(4_294_967_291),
    );
    check::<PWide>(
        Elem::<PWide>::from_raw(u64::MAX - 1),
        Elem::<PWide>::from_raw(0xFFFF_FFFF_FFFF_FFC5),
    );
}

/// `backend_for` reports the vector tier exactly for the rows whose
/// prepared fixed-coefficient operations vectorize: byte rows at
/// `P <= 127`, every four-byte row, eight-byte rows at odd `P`. Byte
/// primes above 127, two-byte rows, and `P = 2` stay scalar on every host.
#[test]
fn backend_report_matches_the_vectorized_width_classes() {
    use fgf::Backend;
    fn check<F: FieldBuffer>(p: u64, expected: Backend) {
        assert_eq!(
            fgf::backend_for::<F>(),
            expected,
            "backend for characteristic {p}"
        );
    }
    let vector = match fgf::backend() {
        Backend::V4x => Backend::V4x,
        Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
        _ => Backend::Scalar,
    };
    check::<P3>(3, vector);
    check::<P127>(127, vector);
    check::<P131>(131, Backend::Scalar);
    check::<P251>(251, Backend::Scalar);
    check::<P257>(257, Backend::Scalar);
    check::<PShort>(65_521, Backend::Scalar);
    check::<P65537>(65_537, vector);
    check::<PPrime>(1_000_000_007, vector);
    check::<PFull>(4_294_967_291, vector);
    check::<PWide>(18_446_744_073_709_551_557, vector);
}

#[test]
fn byte_primes_above_lookup_match_oracle() {
    fn check<F: FieldBuffer>(p: u64, coeffs: &[u8]) {
        for &len in &LENS {
            let src = noise(len, 0x900 + p + len as u64);
            let dst_seed = noise(len, 0x910 + p + len as u64);
            for &c in coeffs {
                let coeff = F::decode(&[c]);
                let mut got = dst_seed.clone();
                ops::mul_add::<F>(&mut got, coeff, &src);
                let mut want = dst_seed.clone();
                if c != 0 {
                    if c == 1 {
                        oracle_add_assign::<F>(&mut want, &src);
                    } else {
                        oracle_mul_add::<F>(&mut want, coeff, &src);
                    }
                }
                assert_eq!(got, want, "p {p} c {c} len {len} add");
                let mut got = dst_seed.clone();
                ops::mul_assign::<F>(&mut got, coeff);
                let mut want = dst_seed.clone();
                if c != 1 {
                    if c == 0 {
                        want.fill(0);
                    } else {
                        oracle_mul_assign::<F>(&mut want, coeff);
                    }
                }
                assert_eq!(got, want, "p {p} c {c} len {len} assign");
                let mut got = dst_seed.clone();
                ops::mul_into::<F>(&mut got, coeff, &src);
                let mut want = dst_seed.clone();
                if c == 0 {
                    want.fill(0);
                } else if c == 1 {
                    want.copy_from_slice(&src);
                } else {
                    for (d, s) in want.chunks_exact_mut(1).zip(src.chunks_exact(1)) {
                        F::encode(d, F::decode(s) * coeff);
                    }
                }
                assert_eq!(got, want, "p {p} c {c} len {len} into");
            }
        }
    }
    check::<P131>(131, &[0, 1, 2, 65, 130]);
    check::<P251>(251, &[0, 1, 2, 125, 250]);
}

/// A padded flat binary row stores its coordinates in a wider little-endian
/// word, so every lane pattern a decode accepts is legal input: equality and
/// zero tests compare decoded values, and canonicalization rewrites the
/// padding bits to zero.
#[test]
fn padded_binary_lanes_canonicalize_through_the_packed_contract() {
    fn check<F: FieldBuffer>(pad_mask: u8, tag: &str) {
        assert!(
            F::STORAGE_BITS < (F::BYTES as u32) * 8,
            "{tag}: a padded row"
        );
        let elems = [
            Elem::<F>::ONE,
            Elem::<F>::from_index(2u64).expect("index below the order"),
            Elem::<F>::from_index(3u64).expect("index below the order"),
        ];
        let mut canonical = vec![0u8; elems.len() * F::BYTES];
        ops::pack::<F>(&mut canonical, &elems);

        let mut dirty = canonical.clone();
        for lane in dirty.chunks_exact_mut(F::BYTES) {
            lane[F::BYTES - 1] |= pad_mask;
        }
        assert!(ops::is_equal::<F>(&dirty, &canonical), "{tag}: equality");
        assert!(!ops::is_zero::<F>(&dirty), "{tag}: nonzero");
        ops::canonicalize_assign::<F>(&mut dirty);
        assert_eq!(dirty, canonical, "{tag}: canonical");

        let mut padding = vec![0u8; F::BYTES];
        padding[F::BYTES - 1] = pad_mask;
        assert!(ops::is_zero::<F>(&padding), "{tag}: padding is zero");
        ops::canonicalize_assign::<F>(&mut padding);
        assert!(ops::is_zero::<F>(&padding), "{tag}: padding canonical");
    }
    check::<Poly4>(0xF0, "GF(2^4)");
    check::<Poly12>(0xF0, "GF(2^12)");
    check::<Poly13>(0xE0, "GF(2^13)");
    check::<Poly24>(0xFF, "GF(2^24)");
}
