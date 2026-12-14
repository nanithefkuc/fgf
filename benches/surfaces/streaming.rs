//! Tier2 streaming surfaces: the row-slice and offset-addressed routes the
//! erasure codecs stream through once the flat-row panels land — scatter
//! fan-out to independent destination slices, the subtracting fold family
//! over slice and offset sources in one-shot and prepared forms, the
//! bit-packed scatter twins over packed GF(2) buffers, and the in-place
//! [`CoeffVec::refill`](fgf::ops::CoeffVec::refill) and
//! [`CoeffMatrix::refill`](fgf::ops::CoeffMatrix::refill) capacity-reuse
//! path.
//!
//! Geometries mirror the multi-row panel: eight rows of about four KiB,
//! eight terms into the gather shapes, strided window starts for the
//! offset routes — always at least one full SIMD row per destination.
//! Field oracles decode every lane and recompute each fold with
//! independent scalar `Elem` arithmetic; the bit cases verify with a
//! byte-level XOR. Container refills verify same, smaller, and larger
//! shapes before timing and then drive one downstream operation through
//! the refilled container so the check proves the new coefficients are
//! live; the timed bodies only ever refill at the warmed capacity, so
//! steady state neither allocates nor grows without bound.

use std::hint::black_box;

use fgf::ops::bits;
use fgf::ops::{self, CoeffMatrix, CoeffVec};
use fgf::{Elem, Field, FieldBuffer, FieldElem};

use crate::fields;
use crate::fixture;
use crate::registry::{self, Case, Scope};
use crate::scalar::seed_for;

/// Destination rows and gather terms per multi-row call.
const NROWS: usize = 8;
/// Target bytes of one row, rounded down to whole elements.
const ROW_TARGET: usize = 4096;
/// Lanes in one oracle row.
const ORACLE_ROW_LANES: usize = 4;

/// Initial `sources × outputs` shape of the matrix refill case.
const MATRIX_SOURCES: usize = 4;
/// Initial output count of the matrix refill case.
const MATRIX_OUTPUTS: usize = 4;
/// Smaller source count exercised by the shrink refill.
const MATRIX_SHRINK_SOURCES: usize = 2;
/// Smaller output count exercised by the shrink refill.
const MATRIX_SHRINK_OUTPUTS: usize = 3;
/// Larger source count exercised by the grow refill.
const MATRIX_GROW_SOURCES: usize = 5;
/// Output count held by the grow refill.
const MATRIX_GROW_OUTPUTS: usize = 4;

/// Bytes per bit-packed scatter row.
const BIT_ROW_BYTES: usize = 4096;
/// Rows fed by the bit-packed row-slice scatter.
const BIT_ROWS: usize = 8;
/// Byte length of one scatter window in the offset-addressed case.
const BIT_WINDOW_BYTES: usize = 4096;
/// Number of disjoint windows scattered into the one buffer.
const BIT_WINDOWS: usize = 8;
/// Byte distance between consecutive window starts.
const BIT_STRIDE: usize = 8192;
/// Total bytes of the offset-addressed scatter buffer.
const BIT_BUFFER_BYTES: usize = BIT_STRIDE * BIT_WINDOWS;

const API_SCATTER_ROWS: &[&str] = &["fgf::ops::mul_add_scatter_rows"];
const API_SCATTER_ROWS_WITH: &[&str] = &[
    "fgf::ops::mul_add_scatter_rows_with",
    "fgf::ops::CoeffVec::new",
    "fgf::ops::CoeffVec::as_ref",
];
const API_GATHER_OFFSETS_WITH: &[&str] = &[
    "fgf::ops::mul_add_gather_offsets_with",
    "fgf::ops::CoeffVec::new",
    "fgf::ops::CoeffVec::as_ref",
];
const API_SUB: &[&str] = &["fgf::ops::mul_sub"];
const API_SUB_WITH: &[&str] = &["fgf::ops::mul_sub_with", "fgf::ops::Coeff::new"];
const API_SUB_GATHER: &[&str] = &["fgf::ops::mul_sub_gather"];
const API_SUB_GATHER_WITH: &[&str] = &[
    "fgf::ops::mul_sub_gather_with",
    "fgf::ops::CoeffVec::new",
    "fgf::ops::CoeffVec::as_ref",
];
const API_SUB_GATHER_OFFSETS: &[&str] = &["fgf::ops::mul_sub_gather_offsets"];
const API_SUB_GATHER_OFFSETS_WITH: &[&str] = &[
    "fgf::ops::mul_sub_gather_offsets_with",
    "fgf::ops::CoeffVec::new",
    "fgf::ops::CoeffVec::as_ref",
];
const API_XOR_SCATTER_ROWS: &[&str] = &["fgf::ops::bits::xor_scatter_rows"];
const API_XOR_SCATTER_AT: &[&str] = &["fgf::ops::bits::xor_scatter_at"];
const API_COEFFVEC_REFILL: &[&str] = &[
    "fgf::ops::CoeffVec::refill",
    "fgf::ops::CoeffVec::new",
    "fgf::ops::CoeffVec::as_ref",
    "fgf::ops::CoeffVec::values",
    "fgf::ops::mul_add_scatter_with",
];
const API_COEFFMATRIX_REFILL: &[&str] = &[
    "fgf::ops::CoeffMatrix::refill",
    "fgf::ops::CoeffMatrix::from_source_major",
    "fgf::ops::CoeffMatrix::to_source_major",
    "fgf::ops::mul_add_matrix_with",
];

/// The bit-packed field label the two scatter cases report.
const BITS_FIELD_LABEL: &str = "gf2-packed-bits";

fn row_bytes<F: FieldBuffer>() -> usize {
    ROW_TARGET - ROW_TARGET % F::BYTES
}

fn oracle_row_bytes<F: FieldBuffer>() -> usize {
    ORACLE_ROW_LANES * F::BYTES
}

/// Deterministic coefficients excluding shortcut values where possible.
fn coeffs<F: Field>(label: &str, count: usize) -> Vec<Elem<F>> {
    let mut seed = seed_for(label);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let candidate = fixture::element::<F>(&mut seed);
        if !candidate.is_zero() && (<F as Field>::ORDER == 2 || !candidate.is_one()) {
            out.push(candidate);
        }
    }
    out
}

/// `count` canonical packed rows drawn from one seed chain.
fn packed_rows<F: FieldBuffer>(lanes: usize, count: usize, seed: &mut u64) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| fixture::packed::<F>(lanes, fixture::lcg(seed)))
        .collect()
}

/// Mutable slice refs into owned rows, one per row.
fn mutable_refs(rows: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    rows.iter_mut().map(Vec::as_mut_slice).collect()
}

/// Shared slice refs over owned sources, one per source.
fn shared_refs(srcs: &[Vec<u8>]) -> Vec<&[u8]> {
    srcs.iter().map(Vec::as_slice).collect()
}

/// Independent schoolbook `rows[j] += coeffs[j] * src` over row slices.
fn scatter_rows_oracle<F: FieldBuffer>(
    case: &str,
    rows: &mut [&mut [u8]],
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    let src_lanes = fixture::lanes::<F>(src);
    assert_eq!(rows.len(), coeffs.len(), "{case}: row/coefficient count");
    for (row, c) in rows.iter_mut().zip(coeffs) {
        let mut lanes = fixture::lanes::<F>(row);
        assert_eq!(lanes.len(), src_lanes.len(), "{case}: scatter lane count");
        for (lane, s) in lanes.iter_mut().zip(&src_lanes) {
            *lane += *c * *s;
        }
        fixture::write_lanes::<F>(row, &lanes);
    }
}

/// Independent sequential fold `dst -= coeffs[i] * srcs[i]`, one term at a
/// time so the oracle pins the per-source subtraction order.
fn sub_gather_oracle<F: FieldBuffer>(
    case: &str,
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    srcs: &[&[u8]],
) {
    assert_eq!(coeffs.len(), srcs.len(), "{case}: source count");
    for (c, s) in coeffs.iter().zip(srcs) {
        let mut lanes = fixture::lanes::<F>(dst);
        let src_lanes = fixture::lanes::<F>(s);
        assert_eq!(
            lanes.len(),
            src_lanes.len(),
            "{case}: sub-gather lane count"
        );
        for (lane, value) in lanes.iter_mut().zip(&src_lanes) {
            *lane -= *c * *value;
        }
        fixture::write_lanes::<F>(dst, &lanes);
    }
}

/// Independent sequential fold over offset-addressed windows of one region.
fn sub_offsets_oracle<F: FieldBuffer>(
    case: &str,
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    offsets: &[u32],
    region: &[u8],
) {
    assert_eq!(coeffs.len(), offsets.len(), "{case}: offset count");
    for (&c, &off) in coeffs.iter().zip(offsets) {
        let start = off as usize;
        let window = &region[start..start + dst.len()];
        let mut lanes = fixture::lanes::<F>(dst);
        let window_lanes = fixture::lanes::<F>(window);
        assert_eq!(lanes.len(), window_lanes.len(), "{case}: window lane count");
        for (lane, s) in lanes.iter_mut().zip(&window_lanes) {
            *lane -= c * *s;
        }
        fixture::write_lanes::<F>(dst, &lanes);
    }
}

/// Independent schoolbook `rows[j] += sum_t flat[t * outputs + j] * srcs[t]`
/// over one source-major coefficient matrix.
fn matrix_add_oracle<F: FieldBuffer>(
    case: &str,
    rows: &mut [u8],
    row_len: usize,
    outputs: usize,
    flat: &[Elem<F>],
    srcs: &[&[u8]],
) {
    assert_eq!(flat.len(), srcs.len() * outputs, "{case}: matrix size");
    for (t, src) in srcs.iter().enumerate() {
        let src_lanes = fixture::lanes::<F>(src);
        for j in 0..outputs {
            let c = flat[t * outputs + j];
            let row = &mut rows[j * row_len..(j + 1) * row_len];
            let mut lanes = fixture::lanes::<F>(row);
            assert_eq!(lanes.len(), src_lanes.len(), "{case}: matrix lane count");
            for (lane, s) in lanes.iter_mut().zip(&src_lanes) {
                *lane += c * *s;
            }
            fixture::write_lanes::<F>(row, &lanes);
        }
    }
}

/// Strided window starts over one region, in bytes.
fn window_offsets(stride: usize) -> Vec<u32> {
    (0..NROWS)
        .map(|t| u32::try_from(t * stride).unwrap_or(u32::MAX))
        .collect()
}

/// One-shot fan-out to independent destination row slices.
fn register_scatter_rows<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/scatter-rows/{label}"),
        api: API_SCATTER_ROWS,
        field: label.to_string(),
        operation: "scatter-rows".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: 1,
        destinations: NROWS,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            {
                // Oracle: the same fan-out on a small geometry.
                let src = fixture::packed::<F>(ORACLE_ROW_LANES, 0x51);
                let cs = coeffs::<F>(&case.case, NROWS);
                let mut expected_rows =
                    packed_rows::<F>(ORACLE_ROW_LANES, NROWS, &mut seed_for(&case.case));
                let mut got_rows = expected_rows.clone();
                scatter_rows_oracle(&case.case, &mut mutable_refs(&mut expected_rows), &cs, &src);
                ops::mul_add_scatter_rows::<F>(&mut mutable_refs(&mut got_rows), &cs, &src);
                for (got, want) in got_rows.iter().zip(&expected_rows) {
                    fixture::assert_bytes_equal(&case.case, got, want);
                }
            }
            let mut seed = seed_for(&case.case);
            let src = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            let mut rows = packed_rows::<F>(row_len / F::BYTES, NROWS, &mut seed);
            let cs = coeffs::<F>(&case.case, NROWS);
            let backend = fields::backend_name::<F>();
            let mut row_refs = mutable_refs(&mut rows);
            registry::time(case, ctx, &backend, || {
                ops::mul_add_scatter_rows::<F>(
                    black_box(&mut row_refs),
                    black_box(&cs),
                    black_box(&src),
                );
                fixture::observe(row_refs.len());
            });
        },
    });
}

/// Prepared fan-out to independent destination row slices.
fn register_scatter_rows_prepared<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/scatter-rows-prepared/{label}"),
        api: API_SCATTER_ROWS_WITH,
        field: label.to_string(),
        operation: "scatter-rows-prepared".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: 1,
        destinations: NROWS,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            {
                // The prepared form pins itself on the small geometry: the
                // independent oracle above covers the same arithmetic.
                let src = fixture::packed::<F>(ORACLE_ROW_LANES, 0x52);
                let cs = coeffs::<F>(&case.case, NROWS);
                let prepared = CoeffVec::<F>::new(&cs);
                let mut expected_rows =
                    packed_rows::<F>(ORACLE_ROW_LANES, NROWS, &mut seed_for(&case.case));
                let mut got_rows = expected_rows.clone();
                scatter_rows_oracle(&case.case, &mut mutable_refs(&mut expected_rows), &cs, &src);
                ops::mul_add_scatter_rows_with::<F>(
                    &mut mutable_refs(&mut got_rows),
                    prepared.as_ref(),
                    &src,
                );
                for (got, want) in got_rows.iter().zip(&expected_rows) {
                    fixture::assert_bytes_equal(&case.case, got, want);
                }
            }
            let mut seed = seed_for(&case.case);
            let src = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            let mut rows = packed_rows::<F>(row_len / F::BYTES, NROWS, &mut seed);
            let cs = coeffs::<F>(&case.case, NROWS);
            let prepared = CoeffVec::<F>::new(&cs);
            let view = prepared.as_ref();
            let backend = fields::backend_name::<F>();
            let mut row_refs = mutable_refs(&mut rows);
            registry::time(case, ctx, &backend, || {
                ops::mul_add_scatter_rows_with::<F>(
                    black_box(&mut row_refs),
                    view,
                    black_box(&src),
                );
                fixture::observe(row_refs.len());
            });
        },
    });
}

/// Weighted offset-source route through a prepared coefficient view.
fn register_gather_offsets_prepared<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/gather-offsets-prepared/{label}"),
        api: API_GATHER_OFFSETS_WITH,
        field: label.to_string(),
        operation: "gather-offsets-prepared".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: NROWS,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            let stride = row_len + F::BYTES;
            let mut seed = seed_for(&case.case);
            let region = fixture::packed::<F>(stride * NROWS / F::BYTES, fixture::lcg(&mut seed));
            let offsets = window_offsets(stride);
            let cs = coeffs::<F>(&case.case, NROWS);
            let prepared = CoeffVec::<F>::new(&cs);
            let view = prepared.as_ref();
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            {
                // Oracle: per-window field multiply-accumulate on a small
                // region, starting from the same seeded destination.
                let oracle_row = oracle_row_bytes::<F>();
                let oracle_region = fixture::packed::<F>(ORACLE_ROW_LANES * NROWS + 1, 0x53);
                let oracle_offsets: Vec<u32> = (0..NROWS)
                    .map(|t| u32::try_from(t * oracle_row).unwrap_or(u32::MAX))
                    .collect();
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x54);
                for (c, &off) in cs.iter().zip(&oracle_offsets) {
                    let off = off as usize;
                    let window = &oracle_region[off..off + oracle_row];
                    let mut lanes = fixture::lanes::<F>(&expected);
                    let window_lanes = fixture::lanes::<F>(window);
                    for (lane, s) in lanes.iter_mut().zip(&window_lanes) {
                        *lane += *c * *s;
                    }
                    fixture::write_lanes::<F>(&mut expected, &lanes);
                }
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x54);
                ops::mul_add_gather_offsets_with::<F>(
                    &mut fresh,
                    prepared.as_ref(),
                    &oracle_offsets,
                    &oracle_region,
                );
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_add_gather_offsets_with::<F>(
                    black_box(&mut dst),
                    view,
                    black_box(&offsets),
                    black_box(&region),
                );
                fixture::observe(dst.len());
            });
        },
    });
}

/// One-row subtracting fold: `dst -= coeff * src`.
fn register_sub<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/sub/{label}"),
        api: API_SUB,
        field: label.to_string(),
        operation: "sub".to_string(),
        scope: Scope::Steady,
        bytes: row_len,
        lanes: row_len / F::BYTES,
        sources: 1,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            {
                // Oracle: per-lane `dst -= coeff * src` on a small row.
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x55);
                let src = fixture::packed::<F>(ORACLE_ROW_LANES, 0x56);
                let c = coeffs::<F>(&case.case, 1).remove(0);
                {
                    let mut lanes = fixture::lanes::<F>(&expected);
                    let src_lanes = fixture::lanes::<F>(&src);
                    for (lane, s) in lanes.iter_mut().zip(&src_lanes) {
                        *lane -= c * *s;
                    }
                    fixture::write_lanes::<F>(&mut expected, &lanes);
                }
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x55);
                ops::mul_sub::<F>(&mut fresh, c, &src);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let mut seed = seed_for(&case.case);
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            let src = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            let c = coeffs::<F>(&case.case, 1).remove(0);
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_sub::<F>(black_box(&mut dst), black_box(c), black_box(&src));
                fixture::observe(dst.len());
            });
        },
    });
}

/// Prepared one-row subtracting fold.
fn register_sub_prepared<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/sub-prepared/{label}"),
        api: API_SUB_WITH,
        field: label.to_string(),
        operation: "sub-prepared".to_string(),
        scope: Scope::Steady,
        bytes: row_len,
        lanes: row_len / F::BYTES,
        sources: 1,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            {
                // The prepared form pins itself on the small geometry with
                // the same independent oracle.
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x57);
                let src = fixture::packed::<F>(ORACLE_ROW_LANES, 0x58);
                let c = coeffs::<F>(&case.case, 1).remove(0);
                let prepared = ops::Coeff::<F>::new(c);
                {
                    let mut lanes = fixture::lanes::<F>(&expected);
                    let src_lanes = fixture::lanes::<F>(&src);
                    for (lane, s) in lanes.iter_mut().zip(&src_lanes) {
                        *lane -= c * *s;
                    }
                    fixture::write_lanes::<F>(&mut expected, &lanes);
                }
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x57);
                ops::mul_sub_with::<F>(&mut fresh, &prepared, &src);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let mut seed = seed_for(&case.case);
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            let src = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            let c = coeffs::<F>(&case.case, 1).remove(0);
            let prepared = ops::Coeff::<F>::new(c);
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_sub_with::<F>(black_box(&mut dst), black_box(&prepared), black_box(&src));
                fixture::observe(dst.len());
            });
        },
    });
}

/// Subtracting fold over independent source slices.
fn register_sub_gather<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/sub-gather/{label}"),
        api: API_SUB_GATHER,
        field: label.to_string(),
        operation: "sub-gather".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: NROWS,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            let mut seed = seed_for(&case.case);
            let srcs = packed_rows::<F>(row_len / F::BYTES, NROWS, &mut seed);
            let refs = shared_refs(&srcs);
            let cs = coeffs::<F>(&case.case, NROWS);
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            {
                // Oracle: sequential per-source subtraction on a small
                // geometry, starting from the same seeded destination.
                let oracle_srcs =
                    packed_rows::<F>(ORACLE_ROW_LANES, NROWS, &mut seed_for(&case.case));
                let oracle_refs = shared_refs(&oracle_srcs);
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x59);
                sub_gather_oracle(&case.case, &mut expected, &cs, &oracle_refs);
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x59);
                ops::mul_sub_gather::<F>(&mut fresh, &cs, &oracle_refs);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_sub_gather::<F>(black_box(&mut dst), black_box(&cs), black_box(&refs));
                fixture::observe(dst.len());
            });
        },
    });
}

/// Prepared subtracting fold over independent source slices.
fn register_sub_gather_prepared<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/sub-gather-prepared/{label}"),
        api: API_SUB_GATHER_WITH,
        field: label.to_string(),
        operation: "sub-gather-prepared".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: NROWS,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            let mut seed = seed_for(&case.case);
            let srcs = packed_rows::<F>(row_len / F::BYTES, NROWS, &mut seed);
            let refs = shared_refs(&srcs);
            let cs = coeffs::<F>(&case.case, NROWS);
            let prepared = CoeffVec::<F>::new(&cs);
            let view = prepared.as_ref();
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            {
                // The prepared form pins itself on the small geometry with
                // the same independent oracle.
                let oracle_srcs =
                    packed_rows::<F>(ORACLE_ROW_LANES, NROWS, &mut seed_for(&case.case));
                let oracle_refs = shared_refs(&oracle_srcs);
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5a);
                sub_gather_oracle(&case.case, &mut expected, &cs, &oracle_refs);
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5a);
                ops::mul_sub_gather_with::<F>(&mut fresh, view, &oracle_refs);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_sub_gather_with::<F>(black_box(&mut dst), view, black_box(&refs));
                fixture::observe(dst.len());
            });
        },
    });
}

/// Subtracting fold over offset-addressed windows of one region.
fn register_sub_gather_offsets<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/sub-gather-offsets/{label}"),
        api: API_SUB_GATHER_OFFSETS,
        field: label.to_string(),
        operation: "sub-gather-offsets".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: NROWS,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            let stride = row_len + F::BYTES;
            let mut seed = seed_for(&case.case);
            let region = fixture::packed::<F>(stride * NROWS / F::BYTES, fixture::lcg(&mut seed));
            let offsets = window_offsets(stride);
            let cs = coeffs::<F>(&case.case, NROWS);
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            {
                // Oracle: sequential per-window subtraction on a small
                // region, starting from the same seeded destination.
                let oracle_row = oracle_row_bytes::<F>();
                let oracle_region = fixture::packed::<F>(ORACLE_ROW_LANES * NROWS + 1, 0x5b);
                let oracle_offsets: Vec<u32> = (0..NROWS)
                    .map(|t| u32::try_from(t * oracle_row).unwrap_or(u32::MAX))
                    .collect();
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5c);
                sub_offsets_oracle(
                    &case.case,
                    &mut expected,
                    &cs,
                    &oracle_offsets,
                    &oracle_region,
                );
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5c);
                ops::mul_sub_gather_offsets::<F>(&mut fresh, &cs, &oracle_offsets, &oracle_region);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_sub_gather_offsets::<F>(
                    black_box(&mut dst),
                    black_box(&cs),
                    black_box(&offsets),
                    black_box(&region),
                );
                fixture::observe(dst.len());
            });
        },
    });
}

/// Prepared subtracting fold over offset-addressed windows.
fn register_sub_gather_offsets_prepared<F: FieldBuffer>(label: &'static str) {
    let row_len = row_bytes::<F>();
    registry::add(Case {
        case: format!("streaming/sub-gather-offsets-prepared/{label}"),
        api: API_SUB_GATHER_OFFSETS_WITH,
        field: label.to_string(),
        operation: "sub-gather-offsets-prepared".to_string(),
        scope: Scope::Steady,
        bytes: row_len * NROWS,
        lanes: row_len * NROWS / F::BYTES,
        sources: NROWS,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let row_len = row_bytes::<F>();
            let stride = row_len + F::BYTES;
            let mut seed = seed_for(&case.case);
            let region = fixture::packed::<F>(stride * NROWS / F::BYTES, fixture::lcg(&mut seed));
            let offsets = window_offsets(stride);
            let cs = coeffs::<F>(&case.case, NROWS);
            let prepared = CoeffVec::<F>::new(&cs);
            let view = prepared.as_ref();
            let mut dst = fixture::packed::<F>(row_len / F::BYTES, fixture::lcg(&mut seed));
            {
                // The prepared form pins itself on the small geometry with
                // the same independent oracle.
                let oracle_row = oracle_row_bytes::<F>();
                let oracle_region = fixture::packed::<F>(ORACLE_ROW_LANES * NROWS + 1, 0x5d);
                let oracle_offsets: Vec<u32> = (0..NROWS)
                    .map(|t| u32::try_from(t * oracle_row).unwrap_or(u32::MAX))
                    .collect();
                let mut expected = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5e);
                sub_offsets_oracle(
                    &case.case,
                    &mut expected,
                    &cs,
                    &oracle_offsets,
                    &oracle_region,
                );
                let mut fresh = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5e);
                ops::mul_sub_gather_offsets_with::<F>(
                    &mut fresh,
                    view,
                    &oracle_offsets,
                    &oracle_region,
                );
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                ops::mul_sub_gather_offsets_with::<F>(
                    black_box(&mut dst),
                    view,
                    black_box(&offsets),
                    black_box(&region),
                );
                fixture::observe(dst.len());
            });
        },
    });
}

/// In-place coefficient-vector refill: same, smaller, and larger shapes
/// verified against the input coefficients, then a downstream scatter driven
/// through the refilled view; the timed body only refills at the warmed
/// capacity with a fixed-count slice, so steady state never allocates.
fn register_coeffvec_refill<F: FieldBuffer>(label: &'static str) {
    registry::add(Case {
        case: format!("streaming/coeffvec-refill/{label}"),
        api: API_COEFFVEC_REFILL,
        field: label.to_string(),
        operation: "coeffvec-refill".to_string(),
        scope: Scope::Setup,
        bytes: 0,
        lanes: NROWS,
        sources: NROWS,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let name = &case.case;
            let base = coeffs::<F>(&format!("{name}/base"), NROWS);
            let smaller = coeffs::<F>(&format!("{name}/smaller"), NROWS / 2);
            let grown = coeffs::<F>(&format!("{name}/grown"), NROWS * 2);
            let mut vec = CoeffVec::<F>::new(&base);
            assert_eq!(vec.len(), NROWS, "{}: initial length", case.case);
            vec.refill(&base);
            let values: Vec<Elem<F>> = vec.values().collect();
            assert_eq!(values, base, "{}: same-shape refill", case.case);
            vec.refill(&smaller);
            let values: Vec<Elem<F>> = vec.values().collect();
            assert_eq!(values, smaller, "{}: shrink refill", case.case);
            vec.refill(&grown);
            let values: Vec<Elem<F>> = vec.values().collect();
            assert_eq!(values, grown, "{}: grow refill", case.case);
            {
                // Downstream check: a scatter through the refilled view must
                // reproduce the grown coefficients' arithmetic.
                let oracle_row = oracle_row_bytes::<F>();
                let src = fixture::packed::<F>(ORACLE_ROW_LANES, 0x5f);
                let mut expected = vec![0u8; oracle_row * grown.len()];
                {
                    let mut rows: Vec<&mut [u8]> = expected.chunks_mut(oracle_row).collect();
                    scatter_rows_oracle(&case.case, &mut rows, &grown, &src);
                }
                let mut fresh = vec![0u8; oracle_row * grown.len()];
                ops::mul_add_scatter_with::<F>(&mut fresh, oracle_row, vec.as_ref(), &src);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            // Timed regime: warm capacity, fixed count, repeated refill.
            let warm_base = coeffs::<F>(&format!("{name}/warm-base"), NROWS);
            let warm_next = coeffs::<F>(&format!("{name}/warm-next"), NROWS);
            let mut warm = CoeffVec::<F>::new(&warm_base);
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                warm.refill(black_box(&warm_next));
                fixture::observe(warm.len());
            });
        },
    });
}

/// In-place coefficient-matrix refill: shape changes in both directions are
/// verified against the input coefficients, then a matrix application driven
/// through the refilled container reflects the new shape and coefficients;
/// the timed body only refills at the warmed shape, bounded and
/// allocation-free once warm.
fn register_coeffmatrix_refill<F: FieldBuffer>(label: &'static str) {
    registry::add(Case {
        case: format!("streaming/coeffmatrix-refill/{label}"),
        api: API_COEFFMATRIX_REFILL,
        field: label.to_string(),
        operation: "coeffmatrix-refill".to_string(),
        scope: Scope::Setup,
        bytes: 0,
        lanes: MATRIX_SOURCES * MATRIX_OUTPUTS,
        sources: MATRIX_SOURCES,
        destinations: MATRIX_OUTPUTS,
        control: false,
        phase: None,
        run: |case, ctx| {
            let name = &case.case;
            let flat = coeffs::<F>(&format!("{name}/base"), MATRIX_SOURCES * MATRIX_OUTPUTS);
            let shrunk = coeffs::<F>(
                &format!("{name}/shrunk"),
                MATRIX_SHRINK_SOURCES * MATRIX_SHRINK_OUTPUTS,
            );
            let grew = coeffs::<F>(
                &format!("{name}/grew"),
                MATRIX_GROW_SOURCES * MATRIX_GROW_OUTPUTS,
            );
            let mut matrix =
                CoeffMatrix::<F>::from_source_major(MATRIX_SOURCES, MATRIX_OUTPUTS, &flat);
            assert_eq!(
                matrix.source_count(),
                MATRIX_SOURCES,
                "{}: sources",
                case.case
            );
            assert_eq!(
                matrix.output_count(),
                MATRIX_OUTPUTS,
                "{}: outputs",
                case.case
            );
            matrix.refill(MATRIX_SOURCES, MATRIX_OUTPUTS, &flat);
            assert_eq!(
                matrix.to_source_major(),
                flat,
                "{}: same-shape refill",
                case.case
            );
            matrix.refill(MATRIX_SHRINK_SOURCES, MATRIX_SHRINK_OUTPUTS, &shrunk);
            assert_eq!(
                matrix.source_count(),
                MATRIX_SHRINK_SOURCES,
                "{}: shrink",
                case.case
            );
            assert_eq!(
                matrix.to_source_major(),
                shrunk,
                "{}: shrink refill",
                case.case
            );
            matrix.refill(MATRIX_GROW_SOURCES, MATRIX_GROW_OUTPUTS, &grew);
            assert_eq!(
                matrix.source_count(),
                MATRIX_GROW_SOURCES,
                "{}: grow",
                case.case
            );
            assert_eq!(
                matrix.output_count(),
                MATRIX_GROW_OUTPUTS,
                "{}: grow",
                case.case
            );
            assert_eq!(matrix.to_source_major(), grew, "{}: grow refill", case.case);
            {
                // Downstream check: the matrix application consumes the new
                // shape and coefficients, reproduced by the oracle.
                let oracle_row = oracle_row_bytes::<F>();
                let srcs = packed_rows::<F>(
                    ORACLE_ROW_LANES,
                    MATRIX_GROW_SOURCES,
                    &mut seed_for(&case.case),
                );
                let refs = shared_refs(&srcs);
                let mut expected = vec![0u8; oracle_row * MATRIX_GROW_OUTPUTS];
                matrix_add_oracle(
                    &case.case,
                    &mut expected,
                    oracle_row,
                    MATRIX_GROW_OUTPUTS,
                    &grew,
                    &refs,
                );
                let mut fresh = vec![0u8; oracle_row * MATRIX_GROW_OUTPUTS];
                ops::mul_add_matrix_with::<F>(&mut fresh, oracle_row, &matrix, &refs);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            // Timed regime: warm shape, fixed coefficient slice, refill.
            let warm_flat = coeffs::<F>(
                &format!("{name}/warm-flat"),
                MATRIX_SOURCES * MATRIX_OUTPUTS,
            );
            let warm_next = coeffs::<F>(
                &format!("{name}/warm-next"),
                MATRIX_SOURCES * MATRIX_OUTPUTS,
            );
            let mut warm =
                CoeffMatrix::<F>::from_source_major(MATRIX_SOURCES, MATRIX_OUTPUTS, &warm_flat);
            let backend = fields::backend_name::<F>();
            registry::time(case, ctx, &backend, || {
                warm.refill(MATRIX_SOURCES, MATRIX_OUTPUTS, black_box(&warm_next));
                fixture::observe(warm.len());
            });
        },
    });
}

/// Bit-packed fan-out: XOR one source into many independent rows.
fn register_xor_scatter_rows() {
    registry::add(Case {
        case: format!("streaming/xor-scatter-rows/{BITS_FIELD_LABEL}"),
        api: API_XOR_SCATTER_ROWS,
        field: BITS_FIELD_LABEL.to_string(),
        operation: "xor-scatter-rows".to_string(),
        scope: Scope::Steady,
        bytes: BIT_ROW_BYTES * BIT_ROWS,
        lanes: BIT_ROW_BYTES * BIT_ROWS * 8,
        sources: 1,
        destinations: BIT_ROWS,
        control: false,
        phase: None,
        run: |case, ctx| {
            let mut seed = seed_for(&case.case);
            let src = fixture::noise(BIT_ROW_BYTES, fixture::lcg(&mut seed));
            let mut rows: Vec<Vec<u8>> = (0..BIT_ROWS)
                .map(|_| fixture::noise(BIT_ROW_BYTES, fixture::lcg(&mut seed)))
                .collect();
            {
                // Byte-XOR oracle on clones of the same rows.
                let mut expected = rows.clone();
                for row in &mut expected {
                    for (d, s) in row.iter_mut().zip(&src) {
                        *d ^= s;
                    }
                }
                let mut fresh = rows.clone();
                bits::xor_scatter_rows(&mut mutable_refs(&mut fresh), &src);
                for (got, want) in fresh.iter().zip(&expected) {
                    fixture::assert_bytes_equal(&case.case, got, want);
                }
            }
            let backend = fgf::backend().name();
            let mut row_refs = mutable_refs(&mut rows);
            registry::time(case, ctx, backend, || {
                bits::xor_scatter_rows(black_box(&mut row_refs), black_box(&src));
                fixture::observe(row_refs.len());
            });
        },
    });
}

/// Bit-packed offset scatter: XOR one source into disjoint windows of one
/// buffer addressed by `usize` start offsets.
fn register_xor_scatter_at() {
    registry::add(Case {
        case: format!("streaming/xor-scatter-at/{BITS_FIELD_LABEL}"),
        api: API_XOR_SCATTER_AT,
        field: BITS_FIELD_LABEL.to_string(),
        operation: "xor-scatter-at".to_string(),
        scope: Scope::Steady,
        bytes: BIT_WINDOW_BYTES * BIT_WINDOWS,
        lanes: BIT_WINDOW_BYTES * BIT_WINDOWS * 8,
        sources: 1,
        destinations: BIT_WINDOWS,
        control: false,
        phase: None,
        run: |case, ctx| {
            let mut seed = seed_for(&case.case);
            let src = fixture::noise(BIT_WINDOW_BYTES, fixture::lcg(&mut seed));
            let starts: Vec<usize> = (0..BIT_WINDOWS).map(|i| i * BIT_STRIDE).collect();
            let mut buf = fixture::noise(BIT_BUFFER_BYTES, fixture::lcg(&mut seed));
            {
                // Byte-XOR oracle on a clone of the same buffer.
                let mut expected = buf.clone();
                for &start in &starts {
                    for (d, s) in expected[start..start + BIT_WINDOW_BYTES]
                        .iter_mut()
                        .zip(&src)
                    {
                        *d ^= s;
                    }
                }
                let mut fresh = buf.clone();
                bits::xor_scatter_at(&mut fresh, &starts, &src);
                fixture::assert_bytes_equal(&case.case, &fresh, &expected);
            }
            let backend = fgf::backend().name();
            registry::time(case, ctx, backend, || {
                bits::xor_scatter_at(black_box(&mut buf), black_box(&starts), black_box(&src));
                fixture::observe(buf.len());
            });
        },
    });
}

/// Register the streaming panel: the nine field-shaped callables and the two
/// container refills over the representative routing classes, then the two
/// bit-packed scatter callables.
pub fn register() {
    macro_rules! walk {
        ($label:literal, $F:ty) => {
            register_scatter_rows::<$F>($label);
            register_scatter_rows_prepared::<$F>($label);
            register_gather_offsets_prepared::<$F>($label);
            register_sub::<$F>($label);
            register_sub_prepared::<$F>($label);
            register_sub_gather::<$F>($label);
            register_sub_gather_prepared::<$F>($label);
            register_sub_gather_offsets::<$F>($label);
            register_sub_gather_offsets_prepared::<$F>($label);
            register_coeffvec_refill::<$F>($label);
            register_coeffmatrix_refill::<$F>($label);
        };
    }
    // Representative routing classes: the shipped AES and RS byte fields,
    // the named odd-characteristic prime fold, and an odd-characteristic
    // user-side extension spec.
    walk!("gf2p8-aes", crate::fields::Gf2p8Aes);
    walk!("gf2p8-rs", crate::fields::Gf2p8Rs);
    walk!("m31", crate::fields::M31);
    walk!("gf49", crate::fields::Gf49);
    register_xor_scatter_rows();
    register_xor_scatter_at();
}
