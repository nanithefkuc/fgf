//! Separate timed cases for stable public callables whose timed bodies no
//! other panel carries: canonical isomorphism constructors and image counts,
//! prepared-collection accessors, scratch-backed inversion, and one-shot
//! tuple-terms matrix overwrite.

use std::hint::black_box;

use fgf::maps::{Embedding, Isomorphism};
use fgf::ops::{CoeffMatrix, CoeffVec};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat, ops};

use crate::fields::{self, Gf2p8Aes, Gf2p8Rs, Gf2p16Rijndael, for_each_bulk_field};
use crate::fixture;
use crate::registry::{self, Case, CaseCtx, Scope};
use crate::scalar::seed_for;

const ROW_TARGET: usize = 4096;
const SOURCES: usize = 4;
const OUTPUTS: usize = 3;
const VIEW_LEN: usize = 8;

const API_ISO_CANONICAL: &[&str] = &["fgf::maps::Isomorphism::canonical"];
const API_IMAGE_COUNT: &[&str] = &["fgf::maps::Embedding::image_count"];
const API_COEFFVEC_IS_EMPTY: &[&str] = &["fgf::ops::CoeffVec::is_empty"];
const API_COEFFVEC_GET: &[&str] = &["fgf::ops::CoeffVec::get"];
const API_COEFFVEC_VALUES: &[&str] = &["fgf::ops::CoeffVec::values"];
const API_COEFFVECREF_VALUES: &[&str] = &["fgf::ops::CoeffVecRef::values"];
const API_COEFFMATRIX_OUTPUT_COUNT: &[&str] = &["fgf::ops::CoeffMatrix::output_count"];
const API_COEFFMATRIX_IS_EMPTY: &[&str] = &["fgf::ops::CoeffMatrix::is_empty"];
const API_COEFFMATRIX_TO_SOURCE_MAJOR: &[&str] = &["fgf::ops::CoeffMatrix::to_source_major"];
const API_MATRIX_INTO_ONE_SHOT: &[&str] = &["fgf::ops::mul_into_matrix"];
const API_INV_ASSIGN_SCRATCH: &[&str] = &["fgf::ops::inv_assign_scratch"];

const BATCH_LEN: usize = 32;

fn row_bytes<F: FieldBuffer>() -> usize {
    ROW_TARGET - ROW_TARGET % F::BYTES
}

fn scalar_backend() -> String {
    fields::scalar_backend_name()
}

fn sample<S: Field>(case: &str) -> Elem<S> {
    let mut seed = seed_for(case);
    let raw = u128::from(fixture::lcg(&mut seed));
    let index = S::ORDER.to_u128().map_or(raw, |ord| raw % ord.max(1));
    <Elem<S> as FieldElem>::from_index(Nat::from_u128(index)).expect("index below ORDER")
}

fn nontrivial_coeffs<F: Field>(label: &str, count: usize) -> Vec<Elem<F>> {
    use FieldElem as _;
    let mut seed = seed_for(label);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let candidate = fixture::elements::<F>(1, &mut seed).remove(0);
        if candidate.is_zero() {
            continue;
        }
        if F::ORDER > Nat::from_u64(2) && candidate == <Elem<F> as FieldElem>::ONE {
            continue;
        }
        out.push(candidate);
    }
    out
}

fn overwrite_oracle<F: FieldBuffer>(
    outputs: usize,
    lanes: usize,
    coeff_sets: &[Vec<Elem<F>>],
    srcs: &[&[u8]],
) -> Vec<u8> {
    let src_elems: Vec<Vec<Elem<F>>> = srcs.iter().map(|s| fixture::lanes::<F>(s)).collect();
    let mut expected = vec![0u8; outputs * lanes * F::BYTES];
    for row in 0..outputs {
        let mut lane_elems = vec![<Elem<F> as FieldElem>::ZERO; lanes];
        for (set, src) in coeff_sets.iter().zip(&src_elems) {
            let c = set[row];
            for (acc, &value) in lane_elems.iter_mut().zip(src) {
                *acc += c * value;
            }
        }
        let window = &mut expected[row * lanes * F::BYTES..(row + 1) * lanes * F::BYTES];
        fixture::write_lanes::<F>(window, &lane_elems);
    }
    expected
}

fn add_map_case(
    op: &'static str,
    scope: Scope,
    api: &'static [&'static str],
    lanes: usize,
    sources: usize,
    destinations: usize,
    run: fn(&Case, &CaseCtx),
) {
    registry::add(Case {
        case: format!("scalar/missing-map-{op}/gf2p8-aes->gf2p8-rs"),
        api,
        field: "gf2p8-aes->gf2p8-rs".to_string(),
        operation: op.to_string(),
        scope,
        bytes: 0,
        lanes,
        sources,
        destinations,
        control: false,
        phase: None,
        run,
    });
}

fn add_query_case(
    case: String,
    field: &str,
    operation: &'static str,
    api: &'static [&'static str],
    lanes: usize,
    run: fn(&Case, &CaseCtx),
) {
    registry::add(Case {
        case,
        api,
        field: field.to_string(),
        operation: operation.to_string(),
        scope: Scope::Query,
        bytes: 0,
        lanes,
        sources: 0,
        destinations: 0,
        control: false,
        phase: None,
        run,
    });
}

fn run_iso_canonical<S: Field, T: Field>(case: &Case, ctx: &CaseCtx) {
    {
        let iso = Isomorphism::<S, T>::canonical().expect("canonical map exists");
        let x = sample::<S>(&case.case);
        let y = sample::<S>(&format!("{}/probe", case.case));
        assert_eq!(
            iso.unapply(iso.apply(x)),
            x,
            "{}: reverse round trip",
            case.case
        );
        assert_eq!(
            iso.apply(x + y),
            iso.apply(x) + iso.apply(y),
            "{}: additive homomorphism",
            case.case
        );
        assert_eq!(
            iso.apply(x * y),
            iso.apply(x) * iso.apply(y),
            "{}: multiplicative homomorphism",
            case.case
        );
    }
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let iso = Isomorphism::<S, T>::canonical().expect("canonical map exists");
        fixture::observe(iso.to_images().len());
    });
}

fn run_image_count<S: Field, T: Field>(case: &Case, ctx: &CaseCtx) {
    let emb = Embedding::<S, T>::canonical().expect("canonical embedding exists");
    assert_eq!(
        Embedding::<S, T>::image_count(),
        emb.to_images().len(),
        "{}: image count matches the canonical image count",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        fixture::observe(Embedding::<S, T>::image_count());
    });
}

fn run_coeffvec_is_empty(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, VIEW_LEN);
    let prepared = CoeffVec::<Gf2p16Rijndael>::new(&cs);
    assert!(
        !prepared.is_empty(),
        "{}: prepared vector is nonempty",
        case.case
    );
    assert!(
        CoeffVec::<Gf2p16Rijndael>::new(&[]).is_empty(),
        "{}: empty construction is empty",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        fixture::observe(black_box(&prepared).is_empty());
    });
}

fn run_coeffvec_get(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, VIEW_LEN);
    let prepared = CoeffVec::<Gf2p16Rijndael>::new(&cs);
    for (index, expected) in cs.iter().enumerate() {
        assert_eq!(
            prepared.get(index).map(|c| c.value()),
            Some(*expected),
            "{}: entry {index}",
            case.case
        );
    }
    assert!(
        prepared.get(VIEW_LEN).is_none(),
        "{}: out-of-range read",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        fixture::observe(black_box(&prepared).get(black_box(VIEW_LEN / 2)));
    });
}

fn run_coeffvec_values(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, VIEW_LEN);
    let prepared = CoeffVec::<Gf2p16Rijndael>::new(&cs);
    let collected: Vec<Elem<Gf2p16Rijndael>> = prepared.values().collect();
    assert_eq!(
        collected, cs,
        "{}: values reproduce coefficients",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let _ = fixture::observe(black_box(&prepared).values());
    });
}

fn run_coeffvecref_values(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, VIEW_LEN);
    let prepared = CoeffVec::<Gf2p16Rijndael>::new(&cs);
    let view = prepared.as_ref();
    let collected: Vec<Elem<Gf2p16Rijndael>> = view.values().collect();
    assert_eq!(
        collected, cs,
        "{}: view values reproduce coefficients",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let _ = fixture::observe(black_box(view).values());
    });
}

fn run_coeffmatrix_output_count(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, SOURCES * OUTPUTS);
    let matrix = CoeffMatrix::<Gf2p16Rijndael>::from_source_major(SOURCES, OUTPUTS, &cs);
    assert_eq!(matrix.output_count(), OUTPUTS, "{}: output rows", case.case);
    assert_eq!(
        matrix.source_count(),
        SOURCES,
        "{}: source terms",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        fixture::observe(black_box(&matrix).output_count());
    });
}

fn run_coeffmatrix_is_empty(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, SOURCES * OUTPUTS);
    let matrix = CoeffMatrix::<Gf2p16Rijndael>::from_source_major(SOURCES, OUTPUTS, &cs);
    assert!(
        !matrix.is_empty(),
        "{}: prepared matrix is nonempty",
        case.case
    );
    assert!(
        CoeffMatrix::<Gf2p16Rijndael>::from_source_major(0, 0, &[]).is_empty(),
        "{}: empty construction is empty",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        fixture::observe(black_box(&matrix).is_empty());
    });
}

fn run_coeffmatrix_to_source_major(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, SOURCES * OUTPUTS);
    let matrix = CoeffMatrix::<Gf2p16Rijndael>::from_source_major(SOURCES, OUTPUTS, &cs);
    let collected: Vec<Elem<Gf2p16Rijndael>> = matrix.to_source_major();
    assert_eq!(collected, cs, "{}: source-major round trip", case.case);
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let _ = fixture::observe(black_box(&matrix).to_source_major());
    });
}

fn batch_case_values<F: Field>(case: &str) -> Vec<Elem<F>> {
    let mut seed = seed_for(case);
    let mut values = fixture::elements::<F>(BATCH_LEN, &mut seed);
    for (index, value) in values.iter_mut().enumerate() {
        if index % 5 == 4 {
            *value = <Elem<F> as FieldElem>::ZERO;
        }
    }
    values
}

fn run_inv_assign_scratch<F: Field>(case: &Case, ctx: &CaseCtx) {
    let values = batch_case_values::<F>(&case.case);
    let mut scratch = vec![<Elem<F> as FieldElem>::ZERO; BATCH_LEN];
    {
        let mut got = values.clone();
        ops::inv_assign_scratch::<F>(&mut got, &mut scratch);
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                got[index],
                <Elem<F> as FieldElem>::inv(*value),
                "{}: entry {index}",
                case.case
            );
        }
    }
    let mut got = values;
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        ops::inv_assign_scratch::<F>(black_box(&mut got), black_box(&mut scratch));
        fixture::observe(got.len());
    });
}

fn add_batch_case(
    op: &'static str,
    api: &'static [&'static str],
    operation: &'static str,
    run: fn(&Case, &CaseCtx),
) {
    registry::add(Case {
        case: format!("scalar/batch-{op}/gf2p16-rijndael"),
        api,
        field: "gf2p16-rijndael".to_string(),
        operation: operation.to_string(),
        scope: Scope::Steady,
        bytes: 0,
        lanes: BATCH_LEN,
        sources: 1,
        destinations: 1,
        control: false,
        phase: None,
        run,
    });
}

fn register_matrix_into_one_shot<F: FieldBuffer>(label: &'static str) {
    let row = row_bytes::<F>();
    let traffic = row * SOURCES * OUTPUTS;
    registry::add(Case {
        case: format!("bulk/matrix-into-one-shot/{label}"),
        api: API_MATRIX_INTO_ONE_SHOT,
        field: label.to_string(),
        operation: "matrix-into-one-shot".to_string(),
        scope: Scope::Steady,
        bytes: traffic,
        lanes: traffic / F::BYTES,
        sources: SOURCES,
        destinations: OUTPUTS,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row = row_bytes::<F>();
            let lanes = row / F::BYTES;
            let mut seed = seed_for(&case.case);
            let srcs: Vec<Vec<u8>> = (0..SOURCES)
                .map(|_| fixture::packed::<F>(lanes, fixture::lcg(&mut seed)))
                .collect();
            let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
            let coeff_sets: Vec<Vec<Elem<F>>> = (0..SOURCES)
                .map(|t| nontrivial_coeffs::<F>(&format!("{}/source{t}", case.case), OUTPUTS))
                .collect();
            let terms: Vec<(&[Elem<F>], &[u8])> = coeff_sets
                .iter()
                .zip(&refs)
                .map(|(set, src)| (set.as_slice(), *src))
                .collect();
            let mut dst = fixture::packed::<F>(lanes * OUTPUTS, fixture::lcg(&mut seed));
            {
                let expected = overwrite_oracle::<F>(OUTPUTS, lanes, &coeff_sets, &refs);
                let mut fresh = fixture::packed::<F>(lanes * OUTPUTS, fixture::lcg(&mut seed));
                assert!(
                    fresh.iter().zip(&expected).any(|(a, b)| a != b),
                    "{}: seeded destination must differ from the oracle result",
                    case.case
                );
                ops::mul_into_matrix::<F>(&mut fresh, row, OUTPUTS, &terms);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_into_matrix::<F>(black_box(&mut dst), row, OUTPUTS, black_box(&terms));
                fixture::observe(dst.len());
            });
        },
    });
}

/// Register the missing-call panel.
pub fn register() {
    add_map_case(
        "canonical",
        Scope::Setup,
        API_ISO_CANONICAL,
        1,
        1,
        1,
        run_iso_canonical::<Gf2p8Aes, Gf2p8Rs>,
    );
    add_map_case(
        "image_count",
        Scope::Query,
        API_IMAGE_COUNT,
        1,
        0,
        0,
        run_image_count::<Gf2p8Aes, Gf2p16Rijndael>,
    );

    add_query_case(
        "scalar/collection-coeffvec-is_empty/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "coefficient vector emptiness",
        API_COEFFVEC_IS_EMPTY,
        VIEW_LEN,
        run_coeffvec_is_empty,
    );
    add_query_case(
        "scalar/collection-coeffvec-get/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "coefficient vector indexed read",
        API_COEFFVEC_GET,
        VIEW_LEN,
        run_coeffvec_get,
    );
    add_query_case(
        "scalar/collection-coeffvec-values/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "coefficient vector value iterator",
        API_COEFFVEC_VALUES,
        VIEW_LEN,
        run_coeffvec_values,
    );
    add_query_case(
        "scalar/collection-coeffvecref-values/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "borrowed coefficient vector value iterator",
        API_COEFFVECREF_VALUES,
        VIEW_LEN,
        run_coeffvecref_values,
    );
    add_query_case(
        "scalar/collection-coeffmatrix-output_count/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "coefficient matrix output count",
        API_COEFFMATRIX_OUTPUT_COUNT,
        SOURCES * OUTPUTS,
        run_coeffmatrix_output_count,
    );
    add_query_case(
        "scalar/collection-coeffmatrix-is_empty/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "coefficient matrix emptiness",
        API_COEFFMATRIX_IS_EMPTY,
        SOURCES * OUTPUTS,
        run_coeffmatrix_is_empty,
    );
    add_query_case(
        "scalar/collection-coeffmatrix-to-source-major/gf2p16-rijndael".to_string(),
        "gf2p16-rijndael",
        "coefficient matrix source-major vector",
        API_COEFFMATRIX_TO_SOURCE_MAJOR,
        SOURCES * OUTPUTS,
        run_coeffmatrix_to_source_major,
    );

    add_batch_case(
        "inv-assign-scratch",
        API_INV_ASSIGN_SCRATCH,
        "batch inversion in place with scratch",
        run_inv_assign_scratch::<Gf2p16Rijndael>,
    );

    macro_rules! bulk {
        ($label:literal, $F:ty) => {
            register_matrix_into_one_shot::<$F>($label);
        };
    }
    for_each_bulk_field!(bulk);
}
