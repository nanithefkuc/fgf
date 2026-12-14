//! The fused radix-2 DIT and DIF butterfly surface (paired-row and
//! row-batched, unprepared and prepared) plus the prepared coefficient
//! window borrow.

use std::hint::black_box;

use fgf::{Elem, FieldBuffer, FieldElem, Nat, ops};

use crate::fields::{self, for_each_field};
use crate::fixture;
use crate::registry::{self, Case, Scope};
use crate::scalar::seed_for;

const API_DIT_ASSIGN: &[&str] = &["fgf::ops::butterfly_dit_assign"];
const API_DIT_ASSIGN_WITH: &[&str] = &[
    "fgf::ops::butterfly_dit_assign_with",
    "fgf::ops::Coeff::new",
];
const API_DIF_ASSIGN: &[&str] = &["fgf::ops::butterfly_dif_assign"];
const API_DIF_ASSIGN_WITH: &[&str] = &[
    "fgf::ops::butterfly_dif_assign_with",
    "fgf::ops::Coeff::new",
];
const API_DIT_ROWS: &[&str] = &["fgf::ops::butterfly_dit_assign_rows"];
const API_DIT_ROWS_WITH: &[&str] = &[
    "fgf::ops::butterfly_dit_assign_rows_with",
    "fgf::ops::CoeffVec::new",
];
const API_DIF_ROWS: &[&str] = &["fgf::ops::butterfly_dif_assign_rows"];
const API_DIF_ROWS_WITH: &[&str] = &[
    "fgf::ops::butterfly_dif_assign_rows_with",
    "fgf::ops::CoeffVec::new",
];
const API_SLICE: &[&str] = &["fgf::ops::CoeffVecRef::slice", "fgf::ops::CoeffVec::new"];

/// Twiddle count for row-batched butterfly cases.
const HALF: usize = 8;

/// Deterministic twiddle elements excluding the shortcut values where possible.
fn twiddles<F: FieldBuffer>(label: &str) -> Vec<Elem<F>> {
    if F::ORDER == Nat::from_u64(2) {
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

fn pair_expectation<F: FieldBuffer>(
    lo: &[u8],
    hi: &[u8],
    t: Elem<F>,
    dit: bool,
) -> (Vec<u8>, Vec<u8>) {
    let mut want_lo = vec![0u8; lo.len()];
    let mut want_hi = vec![0u8; hi.len()];
    for ((l_in, h_in), (l_out, h_out)) in lo
        .chunks_exact(F::BYTES)
        .zip(hi.chunks_exact(F::BYTES))
        .zip(
            want_lo
                .chunks_exact_mut(F::BYTES)
                .zip(want_hi.chunks_exact_mut(F::BYTES)),
        )
    {
        let u = <F as FieldBuffer>::decode(l_in);
        let v = <F as FieldBuffer>::decode(h_in);
        if dit {
            let w = v * t;
            <F as FieldBuffer>::encode(l_out, u + w);
            <F as FieldBuffer>::encode(h_out, u - w);
        } else {
            <F as FieldBuffer>::encode(l_out, u + v);
            <F as FieldBuffer>::encode(h_out, t * (u - v));
        }
    }
    (want_lo, want_hi)
}

fn rows_expectation<F: FieldBuffer>(
    lo: &[u8],
    hi: &[u8],
    twiddles: &[Elem<F>],
    row_bytes: usize,
    dit: bool,
) -> (Vec<u8>, Vec<u8>) {
    let mut want_lo = vec![0u8; lo.len()];
    let mut want_hi = vec![0u8; hi.len()];
    for ((l_row, h_row), ((wl_row, wh_row), &t)) in lo
        .chunks_exact(row_bytes)
        .zip(hi.chunks_exact(row_bytes))
        .zip(
            want_lo
                .chunks_exact_mut(row_bytes)
                .zip(want_hi.chunks_exact_mut(row_bytes))
                .zip(twiddles),
        )
    {
        let (el, eh) = pair_expectation::<F>(l_row, h_row, t, dit);
        wl_row.copy_from_slice(&el);
        wh_row.copy_from_slice(&eh);
    }
    (want_lo, want_hi)
}

macro_rules! butterfly_panel {
    ($label:literal, $F:ty, $row_bytes:literal) => {{
        const FIELD: &str = $label;
        const ELEM_BYTES: usize = <$F as FieldBuffer>::BYTES;
        const TILE: bool = matches!(ELEM_BYTES, 1 | 2 | 4 | 8);
        const ROW_BYTES: usize = $row_bytes;
        const ROW_LANES: usize = ROW_BYTES / ELEM_BYTES;
        const PAIR_BYTES: usize = 2 * HALF * ROW_BYTES;
        const TOTAL_ROW_LANES: usize = HALF * ROW_LANES;
        if TILE {
            let pair_lanes = 2 * ROW_LANES;

            // Paired-row DIT (unprepared + prepared)
            registry::add(Case {
                case: format!("butterfly-dit-assign/{FIELD}"),
                api: API_DIT_ASSIGN,
                field: FIELD.to_string(),
                operation: "butterfly-dit-assign".to_string(),
                scope: Scope::Steady,
                bytes: 2 * ROW_BYTES,
                lanes: pair_lanes,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let t = twiddles::<$F>(FIELD)[0];
                    let mut lo = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) = pair_expectation::<$F>(&lo, &hi, t, true);
                    ops::butterfly_dit_assign::<$F>(&mut lo, &mut hi, t);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dit_assign::<$F>(black_box(&mut lo), black_box(&mut hi), t);
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            registry::add(Case {
                case: format!("butterfly-dit-assign-prepared/{FIELD}"),
                api: API_DIT_ASSIGN_WITH,
                field: FIELD.to_string(),
                operation: "butterfly-dit-assign-prepared".to_string(),
                scope: Scope::Steady,
                bytes: 2 * ROW_BYTES,
                lanes: pair_lanes,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let t = twiddles::<$F>(FIELD)[0];
                    let prep = ops::Coeff::<$F>::new(t);
                    let mut lo = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) = pair_expectation::<$F>(&lo, &hi, t, true);
                    ops::butterfly_dit_assign_with::<$F>(&mut lo, &mut hi, &prep);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dit_assign_with::<$F>(
                            black_box(&mut lo),
                            black_box(&mut hi),
                            &prep,
                        );
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            // Paired-row DIF (unprepared + prepared)
            registry::add(Case {
                case: format!("butterfly-dif-assign/{FIELD}"),
                api: API_DIF_ASSIGN,
                field: FIELD.to_string(),
                operation: "butterfly-dif-assign".to_string(),
                scope: Scope::Steady,
                bytes: 2 * ROW_BYTES,
                lanes: pair_lanes,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let t = twiddles::<$F>(FIELD)[0];
                    let mut lo = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) = pair_expectation::<$F>(&lo, &hi, t, false);
                    ops::butterfly_dif_assign::<$F>(&mut lo, &mut hi, t);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dif_assign::<$F>(black_box(&mut lo), black_box(&mut hi), t);
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            registry::add(Case {
                case: format!("butterfly-dif-assign-prepared/{FIELD}"),
                api: API_DIF_ASSIGN_WITH,
                field: FIELD.to_string(),
                operation: "butterfly-dif-assign-prepared".to_string(),
                scope: Scope::Steady,
                bytes: 2 * ROW_BYTES,
                lanes: pair_lanes,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let t = twiddles::<$F>(FIELD)[0];
                    let prep = ops::Coeff::<$F>::new(t);
                    let mut lo = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) = pair_expectation::<$F>(&lo, &hi, t, false);
                    ops::butterfly_dif_assign_with::<$F>(&mut lo, &mut hi, &prep);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dif_assign_with::<$F>(
                            black_box(&mut lo),
                            black_box(&mut hi),
                            &prep,
                        );
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            // Row-batched DIT & DIF (unprepared + prepared)
            registry::add(Case {
                case: format!("butterfly-dit-rows/{FIELD}"),
                api: API_DIT_ROWS,
                field: FIELD.to_string(),
                operation: "butterfly-dit-assign-rows".to_string(),
                scope: Scope::Steady,
                bytes: PAIR_BYTES,
                lanes: 2 * TOTAL_ROW_LANES,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let tws = twiddles::<$F>(FIELD);
                    let mut lo = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) =
                        rows_expectation::<$F>(&lo, &hi, &tws, ROW_BYTES, true);
                    ops::butterfly_dit_assign_rows::<$F>(&mut lo, &mut hi, ROW_BYTES, &tws);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dit_assign_rows::<$F>(
                            black_box(&mut lo),
                            black_box(&mut hi),
                            ROW_BYTES,
                            black_box(&tws),
                        );
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            registry::add(Case {
                case: format!("butterfly-dit-rows-prepared/{FIELD}"),
                api: API_DIT_ROWS_WITH,
                field: FIELD.to_string(),
                operation: "butterfly-dit-assign-rows-prepared".to_string(),
                scope: Scope::Steady,
                bytes: PAIR_BYTES,
                lanes: 2 * TOTAL_ROW_LANES,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let tws = twiddles::<$F>(FIELD);
                    let vector = ops::CoeffVec::<$F>::new(&tws);
                    let view = vector.as_ref();
                    let mut lo = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) =
                        rows_expectation::<$F>(&lo, &hi, &tws, ROW_BYTES, true);
                    ops::butterfly_dit_assign_rows_with::<$F>(&mut lo, &mut hi, ROW_BYTES, view);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dit_assign_rows_with::<$F>(
                            black_box(&mut lo),
                            black_box(&mut hi),
                            ROW_BYTES,
                            view,
                        );
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            registry::add(Case {
                case: format!("butterfly-dif-rows/{FIELD}"),
                api: API_DIF_ROWS,
                field: FIELD.to_string(),
                operation: "butterfly-dif-assign-rows".to_string(),
                scope: Scope::Steady,
                bytes: PAIR_BYTES,
                lanes: 2 * TOTAL_ROW_LANES,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let tws = twiddles::<$F>(FIELD);
                    let mut lo = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) =
                        rows_expectation::<$F>(&lo, &hi, &tws, ROW_BYTES, false);
                    ops::butterfly_dif_assign_rows::<$F>(&mut lo, &mut hi, ROW_BYTES, &tws);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dif_assign_rows::<$F>(
                            black_box(&mut lo),
                            black_box(&mut hi),
                            ROW_BYTES,
                            black_box(&tws),
                        );
                        fixture::observe(lo.len() + hi.len());
                    });
                },
            });

            registry::add(Case {
                case: format!("butterfly-dif-rows-prepared/{FIELD}"),
                api: API_DIF_ROWS_WITH,
                field: FIELD.to_string(),
                operation: "butterfly-dif-assign-rows-prepared".to_string(),
                scope: Scope::Steady,
                bytes: PAIR_BYTES,
                lanes: 2 * TOTAL_ROW_LANES,
                sources: 0,
                destinations: 2,
                control: false,
                phase: None,
                run: |case, ctx| {
                    let tws = twiddles::<$F>(FIELD);
                    let vector = ops::CoeffVec::<$F>::new(&tws);
                    let view = vector.as_ref();
                    let mut lo = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case));
                    let mut hi = fixture::packed::<$F>(TOTAL_ROW_LANES, seed_for(&case.case) ^ 1);
                    let (want_lo, want_hi) =
                        rows_expectation::<$F>(&lo, &hi, &tws, ROW_BYTES, false);
                    ops::butterfly_dif_assign_rows_with::<$F>(&mut lo, &mut hi, ROW_BYTES, view);
                    fixture::assert_bytes_equal(&case.case, &lo, &want_lo);
                    fixture::assert_bytes_equal(&case.case, &hi, &want_hi);
                    let backend = fields::backend_name::<$F>();
                    registry::time(case, ctx, &backend, || {
                        ops::butterfly_dif_assign_rows_with::<$F>(
                            black_box(&mut lo),
                            black_box(&mut hi),
                            ROW_BYTES,
                            view,
                        );
                        fixture::observe(lo.len() + hi.len());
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

/// Register the butterfly panel.
pub fn register() {
    macro_rules! walk {
        ($label:literal, $F:ty) => {
            butterfly_panel!($label, $F, 64);
        };
    }
    for_each_field!(walk);
    butterfly_panel!("gfff00001-128", crate::fields::GfFff00001, 128);
    register_slice();
}
