//! Separate timed cases for stable public callables whose timed bodies no
//! other panel carries: the direct isomorphism constructors and the
//! generator accessor, the prepared-collection accessors, and the one-shot
//! tuple-terms matrix overwrite over every bulk-kernel presentation.
//!
//! Map and collection work runs scalar arithmetic and reports the `scalar`
//! backend; each accessor case times one call over a container
//! built outside the timer. The one-shot matrix case runs 4 KiB rows with
//! four sources and three outputs; coefficient preparation and the
//! independent per-lane scalar oracle stay outside the timer, and every
//! timed call overwrites a nonzero-seeded destination.

use std::hint::black_box;

use fgf::maps::{Embedding, Isomorphism};
use fgf::ops::{CoeffMatrix, CoeffVec};
use fgf::{Elem, FieldBuffer, ops};
use fgf::{Field, FieldElem};

use crate::fields::{self, Gf2p8Aes, Gf2p8FanPaar, Gf2p8Rs, Gf2p16Rijndael, for_each_bulk_field};
use crate::fixture;
use crate::registry::{self, Case, CaseCtx, Scope};
use crate::scalar::seed_for;

/// Fixed row size of the one-shot matrix overwrite, rounded down to whole
/// elements.
const ROW_TARGET: usize = 4096;
/// Sources feeding one bulk matrix call.
const SOURCES: usize = 4;
/// Output rows of one bulk matrix call.
const OUTPUTS: usize = 3;
/// Prepared coefficients behind one collection accessor case.
const VIEW_LEN: usize = 8;

const API_ISO_NEW: &[&str] = &["fgf::maps::Isomorphism::new"];
const API_GENERATOR_COUNT: &[&str] = &["fgf::maps::Embedding::generator_count"];
const API_COEFFVEC_IS_EMPTY: &[&str] = &["fgf::ops::CoeffVec::is_empty"];
const API_COEFFVEC_GET: &[&str] = &["fgf::ops::CoeffVec::get"];
const API_COEFFVEC_VALUES: &[&str] = &["fgf::ops::CoeffVec::values"];
const API_COEFFVECREF_VALUES: &[&str] = &["fgf::ops::CoeffVecRef::values"];
const API_COEFFMATRIX_OUTPUT_COUNT: &[&str] = &["fgf::ops::CoeffMatrix::output_count"];
const API_COEFFMATRIX_IS_EMPTY: &[&str] = &["fgf::ops::CoeffMatrix::is_empty"];
const API_COEFFMATRIX_TO_SOURCE_MAJOR: &[&str] = &["fgf::ops::CoeffMatrix::to_source_major"];
const API_MATRIX_INTO_ONE_SHOT: &[&str] = &["fgf::ops::mul_into_matrix"];
const API_BATCH_INVERT_ASSIGN: &[&str] = &["fgf::ops::batch_invert_assign_scratch"];
const API_BATCH_INVERT_INTO: &[&str] = &["fgf::ops::batch_invert_into_scratch"];

/// Elements in flight for one batch-inversion steady case.
const BATCH_LEN: usize = 32;

fn row_bytes<F: FieldBuffer>() -> usize {
    ROW_TARGET - ROW_TARGET % F::BYTES
}

/// The scalar backend name every map and collection record reports.
fn scalar_backend() -> String {
    fields::scalar_backend_name()
}

/// A deterministic element of `S` from the case seed.
fn sample<S: Field>(case: &str) -> Elem<S> {
    let mut seed = seed_for(case);
    let index = u128::from(fixture::lcg(&mut seed)) % S::ORDER.max(1);
    <Elem<S> as FieldElem>::from_index(index).expect("index below ORDER")
}

/// Deterministic coefficients rejecting zero and, above GF(2), one.
fn nontrivial_coeffs<F: Field>(label: &str, count: usize) -> Vec<Elem<F>> {
    use FieldElem as _;
    let mut seed = seed_for(label);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let candidate = fixture::elements::<F>(1, &mut seed).remove(0);
        if candidate.is_zero() {
            continue;
        }
        if F::ORDER > 2 && candidate == <Elem<F> as FieldElem>::ONE {
            continue;
        }
        out.push(candidate);
    }
    out
}

/// Independent overwrite oracle: `out[j] = sum_t coeff_sets[t][j] * srcs[t]`,
/// computed per lane with `Elem` arithmetic and packed for byte comparison.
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

/// One registered map case on the canonical AES-to-RS pair.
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
        case: format!("maps/direct-{op}/gf2p8-aes->gf2p8-rs"),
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

/// One registered query-scope case with zero logical bytes.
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

fn run_iso_new<S, T>(case: &Case, ctx: &CaseCtx)
where
    S: Field,
    T: Field<Characteristic = S::Characteristic>,
{
    {
        let iso = Isomorphism::<S, T>::new();
        let x = sample::<S>(&case.case);
        let y = sample::<S>(&format!("{}/probe", case.case));
        assert_eq!(
            iso.unapply(iso.apply(x)),
            x,
            "{}: reverse round trip",
            case.case
        );
        assert_eq!(
            iso.apply(x.add(y)),
            iso.apply(x).add(iso.apply(y)),
            "{}: additive homomorphism",
            case.case
        );
        assert_eq!(
            iso.apply(x.mul(y)),
            iso.apply(x).mul(iso.apply(y)),
            "{}: multiplicative homomorphism",
            case.case
        );
    }
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let iso = Isomorphism::<S, T>::new();
        fixture::observe(iso.to_images().len());
    });
}

fn run_generator_count<S, T>(case: &Case, ctx: &CaseCtx)
where
    S: Field,
    T: Field<Characteristic = S::Characteristic>,
{
    let iso = Isomorphism::<S, T>::new();
    assert_eq!(
        Embedding::<S, T>::generator_count(),
        iso.to_images().len(),
        "{}: generator count matches the canonical image count",
        case.case
    );
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        fixture::observe(Embedding::<S, T>::generator_count());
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
    {
        let collected: Vec<Elem<Gf2p16Rijndael>> = prepared.values().collect();
        assert_eq!(
            collected, cs,
            "{}: values reproduce the coefficients in order",
            case.case
        );
    }
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let _ = fixture::observe(black_box(&prepared).values());
    });
}

fn run_coeffvecref_values(case: &Case, ctx: &CaseCtx) {
    let cs = nontrivial_coeffs::<Gf2p16Rijndael>(&case.case, VIEW_LEN);
    let prepared = CoeffVec::<Gf2p16Rijndael>::new(&cs);
    let view = prepared.as_ref();
    {
        let collected: Vec<Elem<Gf2p16Rijndael>> = view.values().collect();
        assert_eq!(
            collected, cs,
            "{}: view values reproduce the coefficients in order",
            case.case
        );
    }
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
    {
        let collected: Vec<Elem<Gf2p16Rijndael>> = matrix.to_source_major();
        assert_eq!(
            collected, cs,
            "{}: to_source_major reproduces the source-major order",
            case.case
        );
    }
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        let _ = fixture::observe(black_box(&matrix).to_source_major());
    });
}

/// Deterministic batch entries with every fifth entry zero, so the zero
/// shortcut and the shared inversion both run in the timed body.
fn batch_case_values_len<F: Field>(case: &str, len: usize) -> Vec<Elem<F>> {
    let mut seed = seed_for(case);
    let mut values = fixture::elements::<F>(len, &mut seed);
    for (index, value) in values.iter_mut().enumerate() {
        if index % 5 == 4 {
            *value = <Elem<F> as FieldElem>::ZERO;
        }
    }
    values
}

fn run_batch_invert_assign<F: Field>(case: &Case, ctx: &CaseCtx) {
    let values = batch_case_values_len::<F>(&case.case, case.lanes);
    let mut scratch = vec![<Elem<F> as FieldElem>::ZERO; case.lanes];
    {
        let mut got = values.clone();
        ops::batch_invert_assign_scratch::<F>(&mut got, &mut scratch);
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
        ops::batch_invert_assign_scratch::<F>(black_box(&mut got), black_box(&mut scratch));
        fixture::observe(got.len());
    });
}

fn run_batch_invert_into<F: Field>(case: &Case, ctx: &CaseCtx) {
    let src = batch_case_values_len::<F>(&case.case, case.lanes);
    let mut scratch = vec![<Elem<F> as FieldElem>::ZERO; case.lanes];
    {
        let mut got = vec![<Elem<F> as FieldElem>::ZERO; case.lanes];
        ops::batch_invert_into_scratch::<F>(&mut got, &src, &mut scratch);
        for (index, value) in src.iter().enumerate() {
            assert_eq!(
                got[index],
                <Elem<F> as FieldElem>::inv(*value),
                "{}: entry {index}",
                case.case
            );
        }
    }
    let mut dst = vec![<Elem<F> as FieldElem>::ZERO; case.lanes];
    let backend = scalar_backend();
    registry::time(case, ctx, &backend, || {
        ops::batch_invert_into_scratch::<F>(
            black_box(&mut dst),
            black_box(&src),
            black_box(&mut scratch),
        );
        fixture::observe(dst.len());
    });
}

fn add_gf8_batch_case(
    op: &'static str,
    api: &'static [&'static str],
    field: &'static str,
    len: usize,
    operation: &'static str,
    run: fn(&Case, &CaseCtx),
) {
    registry::add(Case {
        case: format!("scalar/batch-{op}/{field}/{len}"),
        api,
        field: field.to_string(),
        operation: operation.to_string(),
        scope: Scope::Steady,
        bytes: 0,
        lanes: len,
        sources: 1,
        destinations: 1,
        control: false,
        phase: None,
        run,
    });
}

/// One registered steady case over the panel's batch-inversion field.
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

fn register_matrix_into_one_shot<F>(label: &'static str)
where
    F: FieldBuffer,
{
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

/// Register the missing-call panel: one separate timed case per stable
/// callable whose timed body no other panel carries.
pub fn register() {
    add_map_case(
        "new",
        Scope::Setup,
        API_ISO_NEW,
        1,
        1,
        1,
        run_iso_new::<Gf2p8Aes, Gf2p8Rs>,
    );
    add_map_case(
        "generator_count",
        Scope::Query,
        API_GENERATOR_COUNT,
        1,
        0,
        0,
        run_generator_count::<Gf2p8Aes, Gf2p8Rs>,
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
        "invert-assign",
        API_BATCH_INVERT_ASSIGN,
        "batch inversion in place",
        run_batch_invert_assign::<Gf2p16Rijndael>,
    );
    add_batch_case(
        "invert-into",
        API_BATCH_INVERT_INTO,
        "batch inversion overwrite",
        run_batch_invert_into::<Gf2p16Rijndael>,
    );
    for len in [64usize, 256, 4096] {
        add_gf8_batch_case(
            "invert-assign",
            API_BATCH_INVERT_ASSIGN,
            "gf2p8-aes",
            len,
            "batch inversion in place",
            run_batch_invert_assign::<Gf2p8Aes>,
        );
        add_gf8_batch_case(
            "invert-into",
            API_BATCH_INVERT_INTO,
            "gf2p8-aes",
            len,
            "batch inversion overwrite",
            run_batch_invert_into::<Gf2p8Aes>,
        );
        add_gf8_batch_case(
            "invert-assign",
            API_BATCH_INVERT_ASSIGN,
            "gf2p8-rs",
            len,
            "batch inversion in place",
            run_batch_invert_assign::<Gf2p8Rs>,
        );
        add_gf8_batch_case(
            "invert-into",
            API_BATCH_INVERT_INTO,
            "gf2p8-rs",
            len,
            "batch inversion overwrite",
            run_batch_invert_into::<Gf2p8Rs>,
        );
        add_gf8_batch_case(
            "invert-assign",
            API_BATCH_INVERT_ASSIGN,
            "gf2p8-fanpaar",
            len,
            "batch inversion in place",
            run_batch_invert_assign::<Gf2p8FanPaar>,
        );
        add_gf8_batch_case(
            "invert-into",
            API_BATCH_INVERT_INTO,
            "gf2p8-fanpaar",
            len,
            "batch inversion overwrite",
            run_batch_invert_into::<Gf2p8FanPaar>,
        );
    }

    macro_rules! bulk {
        ($label:literal, $F:ty) => {
            register_matrix_into_one_shot::<$F>($label);
        };
    }
    for_each_bulk_field!(bulk);
}
