//! The radix-2 DIT butterfly stage surface: unprepared and prepared stages
//! over the binary, prime, and packed-extension presentations the stage
//! route serves, plus the prepared coefficient window borrow.
//!
//! Oracles are independent per-lane `Elem` arithmetic on small fixtures
//! outside every timed region; steady bodies operate on preallocated packed
//! buffers whose lanes stay canonical across repeated calls. Prepared-form
//! cases build their `CoeffVec` outside the timed body.

use std::hint::black_box;

use fgf::{Elem, FieldBuffer, FieldElem, ops};

use crate::fields::{self, for_each_field};
use crate::fixture;
use crate::registry::{self, Case, Scope};
use crate::scalar::seed_for;

const API_BUTTERFLY: &[&str] = &["fgf::ops::butterfly_dit_stage"];
const API_BUTTERFLY_PREPARED: &[&str] = &[
    "fgf::ops::butterfly_dit_stage_with",
    "fgf::ops::CoeffVec::new",
];
const API_SLICE: &[&str] = &["fgf::ops::CoeffVecRef::slice", "fgf::ops::CoeffVec::new"];

/// Twiddle count: eight pairs per block, one block per stage call.
const HALF: usize = 8;

/// Deterministic twiddle elements excluding the shortcut values.
fn twiddles<F: FieldBuffer>(label: &str) -> Vec<Elem<F>> {
    if F::ORDER == 2 {
        // The two-element field has no non-shortcut value; the unit
        // twiddle folds, which is the route this panel measures there.
        return vec![<Elem<F> as FieldElem>::ONE; HALF];
    }
    let mut seed = seed_for(label);
    (0..HALF)
        .map(|_| {
            loop {
                let candidate = fixture::element::<F>(&mut seed);
                if !candidate.is_zero() && !candidate.is_one() {
                    return candidate;
                }
            }
        })
        .collect()
}

/// Stage geometry: `HALF` low and `HALF` high rows of `row_bytes` each.
fn stage_bytes(row_bytes: usize) -> usize {
    2 * HALF * row_bytes
}

/// Independent butterfly expectation over decoded elements.
fn expectation<F: FieldBuffer>(rows: &[u8], twiddles: &[Elem<F>], row_bytes: usize) -> Vec<u8> {
    let mut want = rows.to_vec();
    for block in want.chunks_exact_mut(stage_bytes(row_bytes)) {
        let (lows, highs) = block.split_at_mut(stage_bytes(row_bytes) / 2);
        for ((low, high), &t) in lows
            .chunks_exact_mut(row_bytes)
            .zip(highs.chunks_exact_mut(row_bytes))
            .zip(twiddles)
        {
            for (l, h) in low
                .chunks_exact_mut(F::BYTES)
                .zip(high.chunks_exact_mut(F::BYTES))
            {
                let u = <F as FieldBuffer>::decode(l);
                let v = <F as FieldBuffer>::decode(h);
                let w = v.mul(t);
                <F as FieldBuffer>::encode(l, u.add(w));
                <F as FieldBuffer>::encode(h, u.sub(w));
            }
        }
    }
    want
}

macro_rules! butterfly_panel {
    ($label:literal, $F:ty, $row_bytes:literal) => {{
        const FIELD: &str = $label;
        const ELEM_BYTES: usize = <$F as FieldBuffer>::BYTES;
        // Presentations whose lane width cannot tile the 64-byte row run no
        // stage panel; the bulk panel covers their portable surface.
        const TILE: bool = matches!(ELEM_BYTES, 1 | 2 | 4 | 8);
        const SAMPLE_LANES: usize = 2 * HALF * (ROW_BYTES / ELEM_BYTES);
        const ROW_BYTES: usize = $row_bytes;
        let panel_lanes = stage_bytes(ROW_BYTES) / ELEM_BYTES;
        if !TILE {
            // The bulk panel covers a non-tiling presentation's surface.
        } else {
            let panel_twiddles = twiddles::<$F>(FIELD);
            let panel_vector = ops::CoeffVec::<$F>::new(&panel_twiddles);
            let panel_view = panel_vector.as_ref();
            {
                let sample = fixture::packed::<$F>(SAMPLE_LANES, seed_for(FIELD));
                let want = expectation::<$F>(&sample, &panel_twiddles, ROW_BYTES);
                let mut got = sample;
                ops::butterfly_dit_stage::<$F>(&mut got, ROW_BYTES, &panel_twiddles);
                fixture::assert_bytes_equal(concat!("butterfly-stage/", $label), &got, &want);
                let mut got_prepared = fixture::packed::<$F>(SAMPLE_LANES, seed_for(FIELD));
                ops::butterfly_dit_stage_with::<$F>(&mut got_prepared, ROW_BYTES, panel_view);
                fixture::assert_bytes_equal(
                    concat!("butterfly-stage-prepared/", $label),
                    &got_prepared,
                    &want,
                );
            }

            registry::add(Case {
                case: format!("butterfly-stage/{FIELD}"),
                api: API_BUTTERFLY,
                field: FIELD.to_string(),
                operation: "butterfly-dit-stage".to_string(),
                scope: Scope::Steady,
                bytes: stage_bytes(ROW_BYTES),
                lanes: panel_lanes,
                sources: 0,
                destinations: 1,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let lanes = case.lanes;
                    let mut rows = fixture::packed::<$F>(lanes, seed_for(&case.case));
                    let twiddles = twiddles::<$F>(FIELD);
                    {
                        let sample = fixture::packed::<$F>(SAMPLE_LANES, seed_for(&case.case));
                        let want = expectation::<$F>(&sample, &twiddles, ROW_BYTES);
                        let mut got = sample;
                        ops::butterfly_dit_stage::<$F>(&mut got, ROW_BYTES, &twiddles);
                        fixture::assert_bytes_equal(&case.case, &got, &want);
                    }
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dit_stage::<$F>(
                            black_box(&mut rows),
                            ROW_BYTES,
                            black_box(&twiddles),
                        );
                        fixture::observe(rows.len());
                    });
                },
            });

            registry::add(Case {
                case: format!("butterfly-stage-prepared/{FIELD}"),
                api: API_BUTTERFLY_PREPARED,
                field: FIELD.to_string(),
                operation: "butterfly-dit-stage-prepared".to_string(),
                scope: Scope::Steady,
                bytes: stage_bytes(ROW_BYTES),
                lanes: panel_lanes,
                sources: 0,
                destinations: 1,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let lanes = case.lanes;
                    let mut rows = fixture::packed::<$F>(lanes, seed_for(&case.case));
                    let twiddles = twiddles::<$F>(FIELD);
                    let vector = ops::CoeffVec::<$F>::new(&twiddles);
                    let view = vector.as_ref();
                    {
                        let sample = fixture::packed::<$F>(SAMPLE_LANES, seed_for(&case.case));
                        let want = expectation::<$F>(&sample, &twiddles, ROW_BYTES);
                        let mut got = sample;
                        ops::butterfly_dit_stage_with::<$F>(&mut got, ROW_BYTES, view);
                        fixture::assert_bytes_equal(&case.case, &got, &want);
                    }
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dit_stage_with::<$F>(black_box(&mut rows), ROW_BYTES, view);
                        fixture::observe(rows.len());
                    });
                },
            });
        }
    }};
}

/// The prepared coefficient window: one sub-range borrow of a larger
/// prepared table, checked against the whole view's coefficients.
fn register_slice() {
    type F = fields::Gf1e9p7;
    const COUNT: usize = 64;
    let mut seed = seed_for("coeff-window");
    let coeffs = fixture::elements::<F>(COUNT, &mut seed);
    let vector = ops::CoeffVec::<F>::new(&coeffs);
    {
        let window = vector
            .as_ref()
            .slice(8..24)
            .expect("window inside the table");
        assert_eq!(window.len(), 16);
        assert_eq!(
            window.into_coeffs().count(),
            16,
            "window covers sixteen coefficients"
        );
        assert!(
            vector.as_ref().slice(0..COUNT + 1).is_none(),
            "an out-of-bounds window is None"
        );
    }
    registry::add(Case {
        case: "coeff-window/gf1e9p7".to_string(),
        api: API_SLICE,
        field: "gf1e9p7".to_string(),
        operation: "coeff-vec-ref-slice".to_string(),
        scope: Scope::Query,
        bytes: 0,
        lanes: 0,
        sources: 0,
        destinations: 0,
        control: false,
        phase: None,
        run: |case, ctx| {
            let mut seed = seed_for(&case.case);
            let coeffs = fixture::elements::<F>(COUNT, &mut seed);
            let vector = ops::CoeffVec::<F>::new(&coeffs);
            let backend = fields::scalar_backend_name();
            registry::time(case, ctx, &backend, || {
                let view = vector.as_ref();
                let window = view.slice(8..24).map(|w| w.len());
                fixture::observe(window);
            });
        },
    });
}

/// Register the butterfly stage panel.
pub fn register() {
    macro_rules! walk {
        ($label:literal, $F:ty) => {
            // The default 64-byte row: at or above the widest vector lane
            // and a whole number of every lane width.
            butterfly_panel!($label, $F, 64);
        };
    }
    for_each_field!(walk);
    // The AVX-512 stage route's 128-byte NTT row: one four-byte prime whose
    // row width the wide stage kernel serves, beside the 64-byte default.
    butterfly_panel!("gfff00001-128", crate::fields::GfFff00001, 128);
    register_slice();
}
