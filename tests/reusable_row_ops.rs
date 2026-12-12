//! Reusable streaming shapes checked against independent scalar oracles and
//! their vetted additive peers: borrowed-row scatter, subtracting gathers,
//! the prepared offset gather, bit-packed scatter, and coefficient refill
//! semantics.
//!
//! Every numerical case compares against a lane-wise [`FieldElem`] fold —
//! the crate's scalar reference — or against the established additive API
//! applied to elementwise-negated coefficients. Rejection cases assert the
//! destination bytes survived the panic untouched, so a route that mutated
//! before validating fails here. No case pins panic prose.

#![cfg(feature = "alloc")]

use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::binary::{AES, Normal, Polynomial, RS, Rijndael16, Rijndael64};
use fgf::extension::{Extension, ExtensionSpec, Packed, Relation};
use fgf::ops::{CoeffMatrix, CoeffRef, CoeffVec};
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};

#[path = "../src/kernel/tests/fixtures.rs"]
mod fixtures;

use fixtures::noise_odd_seed as noise;

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
type Rs8 = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type M31 = Mersenne31;
type Gl = Goldilocks;
type Res7 = FiniteField<7, 1, Residue>;

/// Characteristic-two presentations beyond the shipped agreement families:
/// a normal-basis row, the 64-bit Rijndael extension, flat polynomial rows
/// at degrees twelve and three, and GF(2) itself.
type Normal8 = FiniteField<2, 8, Normal<AES, 0x20>>;
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
type Flat12 = FiniteField<2, 12, Polynomial<0x1009>>;
type Flat3 = FiniteField<2, 3, Polynomial<0xB>>;
type Res2 = FiniteField<2, 1, Residue>;

/// A characteristic-two packed row matching the `Packed16Spec` geometry of
/// the allocation suite: GF(2^16) as `t^2 + t + 0x21` over the AES field.
#[derive(Clone, Copy)]
struct Packed16Spec;
impl ExtensionSpec<2> for Packed16Spec {
    type Base = Gf8;
    type Storage = Packed<u16>;
    const NAME: &'static str = "GF(2^16)";
    const RELATION: Relation = Relation::from_binary_words::<Gf8>(&[0x21, 0x01]);
}
type Packed16Row = FiniteField<2, 16, Extension<Packed16Spec, 2>>;

// ---------------------------------------------------------------------------
// Oracles and fixtures
// ---------------------------------------------------------------------------

/// Canonical-form starting rows: each lane round-trips fresh noise through
/// decode and encode, so every destination starts canonical and oracle byte
/// comparisons are exact.
fn canonical_starts<F: FieldBuffer>(count: usize, len: usize, seed: u64) -> Vec<Vec<u8>> {
    let width = F::BYTES;
    (0..count)
        .map(|index| {
            let raw = noise(len, seed + index as u64);
            let mut out = vec![0u8; len];
            for lane in 0..len / width {
                let range = lane * width..(lane + 1) * width;
                F::encode(&mut out[range.clone()], F::decode(&raw[range]));
            }
            out
        })
        .collect()
}

/// Exactly `count` coefficients with a zero and a unit baked into the front,
/// the rest decoded from noise.
fn coeffs_exact<F: FieldBuffer>(count: usize, seed: u64) -> Vec<Elem<F>> {
    let raw = noise(count * F::BYTES, seed);
    let mut coeffs: Vec<Elem<F>> = (0..count)
        .map(|index| {
            let range = index * F::BYTES..(index + 1) * F::BYTES;
            F::decode(&raw[range])
        })
        .collect();
    if let Some(first) = coeffs.first_mut() {
        *first = Elem::<F>::ZERO;
    }
    if let Some(second) = coeffs.get_mut(1) {
        *second = Elem::<F>::ONE;
    }
    coeffs
}

/// Independent lane-wise oracle: folds `coeffs[i] * srcs[i]` into a decoded
/// copy of `start` through scalar [`FieldElem`] arithmetic and re-encodes.
/// `subtract` selects the sign. Touches no packed kernel.
fn oracle_fold<F: FieldBuffer>(
    start: &[u8],
    coeffs: &[Elem<F>],
    srcs: &[&[u8]],
    subtract: bool,
) -> Vec<u8> {
    assert_eq!(coeffs.len(), srcs.len());
    let width = F::BYTES;
    assert!(start.len().is_multiple_of(width));
    assert!(srcs.iter().all(|src| src.len() == start.len()));
    let mut out = start.to_vec();
    for lane in 0..start.len() / width {
        let range = lane * width..(lane + 1) * width;
        let mut acc = F::decode(&start[range.clone()]);
        for (index, &coeff) in coeffs.iter().enumerate() {
            let term = coeff.mul(F::decode(&srcs[index][range.clone()]));
            acc = if subtract {
                acc.sub(term)
            } else {
                acc.add(term)
            };
        }
        F::encode(&mut out[range], acc);
    }
    out
}

/// Whole-element row lengths that exercise the SIMD-sized paths: sizes
/// around 32, 64, and 256 bytes rounded up to whole elements, plus one
/// longer length whose tail past the 256-byte mark leaves a ragged
/// remainder against 64-byte vector groups.
fn simd_row_lengths<F: FieldBuffer>() -> [usize; 4] {
    let width = F::BYTES;
    let whole = |target: usize| target.div_ceil(width) * width;
    [whole(32), whole(64), whole(256), whole(256) + 3 * width]
}

/// Exactly `count` coefficients: a zero and a unit baked into the front when
/// they fit, then distinct non-zero, non-unit values decoded from noise. The
/// rejection sampling is deterministic for a given seed, so the suite stays
/// reproducible.
fn coeffs_distinct_after_edges<F: FieldBuffer>(count: usize, seed: u64) -> Vec<Elem<F>> {
    let width = F::BYTES;
    let mut coeffs: Vec<Elem<F>> = Vec::with_capacity(count);
    if count > 0 {
        coeffs.push(Elem::<F>::ZERO);
    }
    if count > 1 {
        coeffs.push(Elem::<F>::ONE);
    }
    let mut attempt = 0u64;
    while coeffs.len() < count {
        attempt += 1;
        assert!(
            attempt <= 10_000,
            "field offers too few distinct coefficients for {count}",
        );
        let raw = noise(
            width,
            seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let value = F::decode(&raw);
        if value.is_zero() || value.is_one() {
            continue;
        }
        if !coeffs.contains(&value) {
            coeffs.push(value);
        }
    }
    coeffs
}

/// The first two nonzero presentation indices include a non-unit unless
/// the field has order two, even when its unit has a nonstandard encoding.
fn lone_non_unit<F: FieldBuffer>() -> Option<Elem<F>> {
    if F::ORDER == 2 {
        return None;
    }
    let first = Elem::<F>::from_index(1).expect("nonzero field index");
    Some(if first.is_one() {
        Elem::<F>::from_index(2).expect("field order exceeds two")
    } else {
        first
    })
}

/// The coefficient patterns the prepared subtracting gathers must survive:
/// mixed zero/unit/nontrivial edges, all units, zeros with a trailing unit,
/// a lone non-unit when the order admits one, and all zeros. Every pattern
/// repeats canonical or noise-decoded values deterministically; nothing here
/// rejects for uniqueness, so small fields simply repeat values.
fn sub_gather_patterns<F: FieldBuffer>(
    count: usize,
    seed: u64,
) -> Vec<(&'static str, Vec<Elem<F>>)> {
    let mut patterns = vec![
        ("mixed", coeffs_exact::<F>(count, seed)),
        ("units", vec![Elem::<F>::ONE; count]),
    ];
    let mut trailing_unit = vec![Elem::<F>::ZERO; count];
    trailing_unit[count - 1] = Elem::<F>::ONE;
    patterns.push(("trailing-unit", trailing_unit));
    if let Some(value) = lone_non_unit::<F>() {
        let mut lone = vec![Elem::<F>::ZERO; count];
        lone[count / 2] = value;
        patterns.push(("lone-non-unit", lone));
    }
    patterns.push(("zeros", vec![Elem::<F>::ZERO; count]));
    patterns
}

/// Reference composition using one prepared [`ops::mul_sub_with`] per source.
/// Each coefficient is prepared independently; no gather kernel or additive
/// fused API is used.
fn scalar_sub_loop<F: FieldBuffer>(start: &[u8], coeffs: &[Elem<F>], srcs: &[&[u8]]) -> Vec<u8> {
    assert_eq!(coeffs.len(), srcs.len());
    let mut acc = start.to_vec();
    for (index, &coeff) in coeffs.iter().enumerate() {
        let staged = ops::Coeff::<F>::new(coeff);
        ops::mul_sub_with::<F>(&mut acc, &staged, srcs[index]);
    }
    acc
}

// ---------------------------------------------------------------------------
// Agreement suites, one instantiation per shipped family
// ---------------------------------------------------------------------------

/// Borrowed-row scatter, its prepared twin, and the established flat slab
/// all agree with the scalar oracle at every lane count, zero and unit
/// coefficient edges included, across the small lanes and the SIMD-sized
/// row lengths.
fn scatter_agrees_with_oracle<F: FieldBuffer>(seed: u64) {
    let mut lane_counts = vec![1usize, 2, 3, 8, 17];
    lane_counts.extend(
        simd_row_lengths::<F>()
            .into_iter()
            .map(|len| len / F::BYTES),
    );
    for lanes in lane_counts {
        let len = lanes * F::BYTES;
        let src = noise(len, seed);
        let coeffs = coeffs_exact::<F>(7, seed + 1);
        let starts = canonical_starts::<F>(coeffs.len(), len, seed + 2);

        let mut rows: Vec<Vec<u8>> = starts.clone();
        {
            let mut refs: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            ops::mul_add_scatter_rows::<F>(&mut refs, &coeffs, &src);
        }
        for (index, row) in rows.iter().enumerate() {
            let expected = oracle_fold(&starts[index], &[coeffs[index]], &[&src], false);
            assert_eq!(
                row, &expected,
                "mul_add_scatter_rows at {lanes} lanes, row {index}"
            );
        }

        // The established flat slab produces the same updates.
        let mut slab = Vec::new();
        for start in &starts {
            slab.extend_from_slice(start);
        }
        ops::mul_add_scatter::<F>(&mut slab, len, &coeffs, &src);
        let mut offset = 0;
        for row in &rows {
            assert_eq!(
                &slab[offset..offset + len],
                row,
                "flat slab divergence at {lanes} lanes"
            );
            offset += len;
        }

        // The prepared view applies identically.
        let prepared = CoeffVec::<F>::new(&coeffs);
        let mut prepped: Vec<Vec<u8>> = starts.clone();
        {
            let mut refs: Vec<&mut [u8]> = prepped.iter_mut().map(Vec::as_mut_slice).collect();
            ops::mul_add_scatter_rows_with::<F>(&mut refs, prepared.as_ref(), &src);
        }
        assert_eq!(
            prepped, rows,
            "mul_add_scatter_rows_with divergence at {lanes} lanes"
        );
    }
}

/// Subtracting gathers agree with the scalar oracle, with the additive
/// gather over elementwise-negated coefficients, and with their prepared and
/// offset-addressed twins. Counts straddle the sixteen-source dispatch
/// chunk on both sides of the boundary, and every case runs across the
/// SIMD-sized row lengths as well as a narrow three-lane row.
fn sub_gathers_agree<F: FieldBuffer>(seed: u64) {
    let mut lengths = vec![3 * F::BYTES];
    lengths.extend(simd_row_lengths::<F>());
    for len in lengths {
        for count in [1usize, 2, 16, 17, 33] {
            let coeffs = coeffs_exact::<F>(count, seed);
            let srcs_bytes: Vec<Vec<u8>> = (0..count)
                .map(|index| noise(len, seed + 100 + index as u64))
                .collect();
            let srcs: Vec<&[u8]> = srcs_bytes.iter().map(Vec::as_slice).collect();
            let start = canonical_starts::<F>(1, len, seed + 7)
                .into_iter()
                .next()
                .expect("one canonical start");

            let mut got = start.clone();
            ops::mul_sub_gather::<F>(&mut got, &coeffs, &srcs);
            assert_eq!(
                got,
                oracle_fold(&start, &coeffs, &srcs, true),
                "mul_sub_gather at {count} sources",
            );

            // The additive peer over negated coefficients agrees byte for byte.
            let negated: Vec<Elem<F>> = coeffs.iter().map(|c| c.neg()).collect();
            let mut via_add = start.clone();
            ops::mul_add_gather::<F>(&mut via_add, &negated, &srcs);
            assert_eq!(
                got, via_add,
                "mul_sub_gather vs negated mul_add_gather at {count}"
            );

            // The prepared twin applies identically.
            let prepared = CoeffVec::<F>::new(&coeffs);
            let mut via_prepared = start.clone();
            ops::mul_sub_gather_with::<F>(&mut via_prepared, prepared.as_ref(), &srcs);
            assert_eq!(
                got, via_prepared,
                "mul_sub_gather_with divergence at {count}"
            );

            // The offset forms address the same sources out of one region.
            let region: Vec<u8> = srcs_bytes.concat();
            let offsets: Vec<u32> = (0..count).map(|index| (index * len) as u32).collect();
            let mut via_offsets = start.clone();
            ops::mul_sub_gather_offsets::<F>(&mut via_offsets, &coeffs, &offsets, &region);
            assert_eq!(
                got, via_offsets,
                "mul_sub_gather_offsets divergence at {count}"
            );

            let mut via_offsets_prepared = start.clone();
            ops::mul_sub_gather_offsets_with::<F>(
                &mut via_offsets_prepared,
                prepared.as_ref(),
                &offsets,
                &region,
            );
            assert_eq!(
                got, via_offsets_prepared,
                "mul_sub_gather_offsets_with divergence at {count}"
            );
        }
    }
}

/// Single-row subtracting forms: oracle agreement, prepared equivalence,
/// and the documented dispositions (zero preserves, unit subtracts), across
/// the narrow rows and the SIMD-sized row lengths.
fn sub_single_agrees<F: FieldBuffer>(seed: u64) {
    let mut lane_counts = vec![1usize, 5];
    lane_counts.extend(
        simd_row_lengths::<F>()
            .into_iter()
            .map(|len| len / F::BYTES),
    );
    for lanes in lane_counts {
        let len = lanes * F::BYTES;
        let start = canonical_starts::<F>(1, len, seed)
            .into_iter()
            .next()
            .expect("one canonical start");
        let src = noise(len, seed + 1);
        let candidates = [
            Elem::<F>::ZERO,
            Elem::<F>::ONE,
            F::decode(&noise(F::BYTES, seed + 2)),
        ];
        for coeff in candidates {
            let mut got = start.clone();
            ops::mul_sub::<F>(&mut got, coeff, &src);
            assert_eq!(
                got,
                oracle_fold(&start, &[coeff], &[&src], true),
                "mul_sub at {lanes} lanes, coeff {coeff:?}",
            );

            let prepared = ops::Coeff::<F>::new(coeff);
            let mut via_with = start.clone();
            ops::mul_sub_with::<F>(&mut via_with, &prepared, &src);
            assert_eq!(via_with, got, "mul_sub_with divergence at {lanes} lanes");

            if coeff.is_one() {
                let mut expect = start.clone();
                ops::sub_assign::<F>(&mut expect, &src);
                assert_eq!(via_with, expect, "unit coefficient must subtract");
            }
            if coeff.is_zero() {
                assert_eq!(via_with, start, "zero coefficient must preserve");
            }
        }
    }
}

#[test]
fn gf8_streaming_shapes_agree() {
    scatter_agrees_with_oracle::<Gf8>(0x21);
    sub_gathers_agree::<Gf8>(0x31);
    sub_single_agrees::<Gf8>(0x41);
}

#[test]
fn gf16_streaming_shapes_agree() {
    scatter_agrees_with_oracle::<Gf16>(0x22);
    sub_gathers_agree::<Gf16>(0x32);
    sub_single_agrees::<Gf16>(0x42);
}

#[test]
fn mersenne31_streaming_shapes_agree() {
    scatter_agrees_with_oracle::<M31>(0x23);
    sub_gathers_agree::<M31>(0x33);
    sub_single_agrees::<M31>(0x43);
}

#[test]
fn goldilocks_streaming_shapes_agree() {
    scatter_agrees_with_oracle::<Gl>(0x24);
    sub_gathers_agree::<Gl>(0x34);
    sub_single_agrees::<Gl>(0x44);
}

#[test]
fn residue7_streaming_shapes_agree() {
    scatter_agrees_with_oracle::<Res7>(0x25);
    sub_gathers_agree::<Res7>(0x35);
    sub_single_agrees::<Res7>(0x45);
}

// ---------------------------------------------------------------------------
// Odd-characteristic alias handling
// ---------------------------------------------------------------------------

/// Odd characteristic: accumulation canonicalizes aliased destination lanes
/// like any other fold, while a zero coefficient preserves them byte for
/// byte — the byte-preserving exception the subtracting forms inherit.
#[test]
fn mul_sub_prime_alias_lanes() {
    let width = <M31 as FieldBuffer>::BYTES;
    assert_eq!(width, 4, "Mersenne31 lanes are four bytes");
    // 2^31 is an alias of one modulo p = 2^31 - 1.
    let alias = 0x8000_0000u32.to_le_bytes();
    let src = {
        let mut bytes = [0u8; 4];
        bytes[0] = 1;
        bytes
    };

    // decode(alias) = 1; 1 - 2 * 1 = -1 = p - 1, canonically encoded.
    let mut dst = alias.to_vec();
    ops::mul_sub::<M31>(&mut dst, Elem::<M31>::from_raw(2), &src);
    assert_eq!(dst, [0xFE, 0xFF, 0xFF, 0x7F]);

    // A zero coefficient leaves the alias bytes untouched.
    let mut dirty = alias.to_vec();
    ops::mul_sub::<M31>(&mut dirty, Elem::<M31>::ZERO, &src);
    assert_eq!(dirty, alias);
}

// ---------------------------------------------------------------------------
// Prepared offset gather: agreement, repeated offsets, chunk boundaries,
// and directed rounds over shuffled offsets
// ---------------------------------------------------------------------------

#[test]
fn prepared_offset_gather_matches_additive_peer() {
    // Counts straddle the sixteen-source dispatch chunk on both sides.
    for count in [1usize, 16, 17, 33] {
        let len = 2 * Gf8::BYTES;
        let coeffs = coeffs_exact::<Gf8>(count, 0x61);
        let region_windows: Vec<Vec<u8>> = (0..count)
            .map(|index| noise(len, 0x70 + index as u64))
            .collect();
        let region: Vec<u8> = region_windows.concat();
        let windows: Vec<&[u8]> = region_windows.iter().map(Vec::as_slice).collect();
        let offsets: Vec<u32> = (0..count).map(|index| (index * len) as u32).collect();
        let start = canonical_starts::<Gf8>(1, len, 0x81)
            .into_iter()
            .next()
            .expect("one canonical start");

        let mut want = start.clone();
        ops::mul_add_gather_offsets::<Gf8>(&mut want, &coeffs, &offsets, &region);
        assert_eq!(want, oracle_fold(&start, &coeffs, &windows, false));

        let prepared = CoeffVec::<Gf8>::new(&coeffs);
        let mut got = start.clone();
        ops::mul_add_gather_offsets_with::<Gf8>(&mut got, prepared.as_ref(), &offsets, &region);
        assert_eq!(
            got, want,
            "prepared offset gather diverges at {count} sources"
        );
    }
}

#[test]
fn repeated_gather_offsets_fold_twice() {
    let len = 2 * Gf8::BYTES;
    let region: Vec<u8> = [noise(len, 0x71), noise(len, 0x72)].concat();
    let window = |index: usize| &region[index * len..(index + 1) * len];
    let coeffs = [
        Elem::<Gf8>::from_raw(0x53),
        Elem::<Gf8>::ONE,
        Elem::<Gf8>::ONE,
    ];
    let offsets = [0u32, 0, len as u32];
    let start = canonical_starts::<Gf8>(1, len, 0x82)
        .into_iter()
        .next()
        .expect("one canonical start");

    let mut got = start.clone();
    ops::mul_add_gather_offsets::<Gf8>(&mut got, &coeffs, &offsets, &region);
    assert_eq!(
        got,
        oracle_fold(&start, &coeffs, &[window(0), window(0), window(1)], false),
    );

    let prepared = CoeffVec::<Gf8>::new(&coeffs);
    let mut via_prepared = start.clone();
    ops::mul_add_gather_offsets_with::<Gf8>(
        &mut via_prepared,
        prepared.as_ref(),
        &offsets,
        &region,
    );
    assert_eq!(
        via_prepared, got,
        "prepared form diverges on repeated offsets"
    );
}

/// One directed round per `(count, len)` pair: additive and subtracting
/// folds over deliberately shuffled, element-aligned source offsets, each
/// checked against the independent scalar oracle in both signs, plus a
/// refill that swaps the stored coefficients mid-stream.
fn prepared_offset_gather_directed<F: FieldBuffer>(seed: u64) {
    let width = F::BYTES;
    for count in [15usize, 16, 17, 33] {
        for len in simd_row_lengths::<F>() {
            let coeffs = coeffs_distinct_after_edges::<F>(count, seed);
            // Distinct source data per coefficient position.
            let sources: Vec<Vec<u8>> = (0..count)
                .map(|index| noise(len, seed + 500 + index as u64))
                .collect();

            // Element-aligned slots separated by a one-element guard, handed
            // to coefficient positions through a stride-7 permutation so the
            // offset table is deliberately non-monotonic. Stride 7 is coprime
            // with every exercised count, so the shuffle covers all slots.
            let slot = |position: usize| position * (len + width);
            let offsets: Vec<u32> = (0..count)
                .map(|index| slot((index * 7) % count) as u32)
                .collect();
            assert!(
                offsets.windows(2).any(|pair| pair[0] > pair[1]),
                "the shuffle must produce a non-monotonic table",
            );
            let mut region = vec![0u8; slot(count - 1) + len];
            for (index, source) in sources.iter().enumerate() {
                let base = offsets[index] as usize;
                region[base..base + len].copy_from_slice(source);
            }
            let windows: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

            let start = canonical_starts::<F>(1, len, seed + 900)
                .into_iter()
                .next()
                .expect("one canonical start");

            // Additive fold: plain coefficients and the prepared twin agree
            // with the scalar oracle.
            let mut want = start.clone();
            ops::mul_add_gather_offsets::<F>(&mut want, &coeffs, &offsets, &region);
            assert_eq!(want, oracle_fold(&start, &coeffs, &windows, false));

            let mut vector = CoeffVec::<F>::new(&coeffs);
            let mut got = start.clone();
            ops::mul_add_gather_offsets_with::<F>(&mut got, vector.as_ref(), &offsets, &region);
            assert_eq!(
                got, want,
                "prepared offset gather diverges at {count} sources, {len} bytes",
            );

            // Subtracting fold: the same table under the subtracting forms,
            // checked against the oracle with the sign flipped.
            let mut sub_want = start.clone();
            ops::mul_sub_gather_offsets::<F>(&mut sub_want, &coeffs, &offsets, &region);
            assert_eq!(sub_want, oracle_fold(&start, &coeffs, &windows, true));

            let mut sub_got = start.clone();
            ops::mul_sub_gather_offsets_with::<F>(&mut sub_got, vector.as_ref(), &offsets, &region);
            assert_eq!(
                sub_got, sub_want,
                "prepared subtracting gather diverges at {count} sources, {len} bytes",
            );

            // A refill replaces the stored state entirely: the next
            // application folds the replacement coefficients, and the stale
            // ones vanish.
            let replacement = coeffs_distinct_after_edges::<F>(count, seed + 1_000);
            vector.refill(&replacement);
            let mut refilled = start.clone();
            ops::mul_add_gather_offsets_with::<F>(
                &mut refilled,
                vector.as_ref(),
                &offsets,
                &region,
            );
            assert_eq!(
                refilled,
                oracle_fold(&start, &replacement, &windows, false),
                "refilled coefficients must drive the next application",
            );
            assert_ne!(
                refilled, got,
                "stale prepared coefficients survived the refill",
            );
        }
    }
}

#[test]
fn rs8_prepared_offset_gather_directed_agrees() {
    prepared_offset_gather_directed::<Rs8>(0x6100);
}

#[test]
fn gf16_prepared_offset_gather_directed_agrees() {
    prepared_offset_gather_directed::<Gf16>(0x6200);
}

#[test]
fn mersenne31_prepared_offset_gather_directed_agrees() {
    prepared_offset_gather_directed::<M31>(0x6300);
}

#[test]
fn goldilocks_prepared_offset_gather_directed_agrees() {
    prepared_offset_gather_directed::<Gl>(0x6400);
}

// ---------------------------------------------------------------------------
// Prepared subtracting gathers: byte-exact consumer contract over dirty bytes
// ---------------------------------------------------------------------------

/// Byte-exact consumer contract for both prepared subtracting gathers: each
/// route equals one [`ops::mul_sub_with`] per source, in source order, over
/// deliberately dirty destination and source bytes rather than canonical
/// starts. The whole borrowed view and a nonzero-start slice view each face
/// their matching source list, and the offset form addresses shuffled,
/// element-aligned slots with one repeated offset, so the sixteen-source
/// chunk boundaries, aliased reads, and the characteristic-two plan
/// delegation all meet the same independent expectation.
fn prepared_sub_gathers_match_scalar_loop<F: FieldBuffer>(seed: u64) {
    let width = F::BYTES;
    let mut lengths = vec![3 * width];
    lengths.extend(simd_row_lengths::<F>());
    for len in lengths {
        for count in [1usize, 15, 16, 17, 33] {
            for (pattern, coeffs) in sub_gather_patterns::<F>(count, seed) {
                let case_seed = seed
                    .wrapping_add(len as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(count as u64);
                // Raw deterministic noise everywhere: the destination starts
                // dirty, and every source is uncanonicalized input.
                let start = noise(len, case_seed);
                let sources: Vec<Vec<u8>> = (0..count)
                    .map(|index| noise(len, case_seed.wrapping_add(100 + index as u64)))
                    .collect();
                let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
                let context = format!("{pattern}, {count} sources, {len} bytes");

                // Gather route: the whole view, then a nonzero-start window.
                let vector = CoeffVec::<F>::new(&coeffs);
                let mut got = start.clone();
                ops::mul_sub_gather_with::<F>(&mut got, vector.as_ref(), &srcs);
                assert_eq!(
                    got,
                    scalar_sub_loop(&start, &coeffs, &srcs),
                    "mul_sub_gather_with diverges: {context}",
                );
                if count >= 2 {
                    let window = vector.as_ref().slice(1..count).expect("suffix window");
                    let mut sliced = start.clone();
                    ops::mul_sub_gather_with::<F>(&mut sliced, window, &srcs[1..]);
                    assert_eq!(
                        sliced,
                        scalar_sub_loop(&start, &coeffs[1..], &srcs[1..]),
                        "sliced mul_sub_gather_with diverges: {context}",
                    );
                }

                // Offset route: stride-7 shuffled element-aligned slots with a
                // guard element between them, then the last entry repeats the
                // first so the table is non-monotonic and aliased. Region
                // windows are read back through the offset table itself,
                // keeping the oracle independent of how the region was filled.
                let slot = |position: usize| position * (len + width);
                let mut offsets: Vec<u32> = (0..count)
                    .map(|index| u32::try_from(slot((index * 7) % count)).expect("slot fits u32"))
                    .collect();
                if count >= 2 {
                    offsets[count - 1] = offsets[0];
                }
                let mut region = vec![0u8; slot(count - 1) + len];
                for (index, source) in sources.iter().enumerate() {
                    let base = slot(index);
                    region[base..base + len].copy_from_slice(source);
                }
                let refs: Vec<&[u8]> = offsets
                    .iter()
                    .map(|&offset| &region[offset as usize..offset as usize + len])
                    .collect();

                let mut got = start.clone();
                ops::mul_sub_gather_offsets_with::<F>(
                    &mut got,
                    vector.as_ref(),
                    &offsets,
                    &region,
                );
                assert_eq!(
                    got,
                    scalar_sub_loop(&start, &coeffs, &refs),
                    "mul_sub_gather_offsets_with diverges: {context}",
                );
                if count >= 2 {
                    let window = vector.as_ref().slice(1..count).expect("suffix window");
                    let mut sliced = start.clone();
                    ops::mul_sub_gather_offsets_with::<F>(
                        &mut sliced,
                        window,
                        &offsets[1..],
                        &region,
                    );
                    assert_eq!(
                        sliced,
                        scalar_sub_loop(&start, &coeffs[1..], &refs[1..]),
                        "sliced mul_sub_gather_offsets_with diverges: {context}",
                    );
                }
            }
        }
    }
}

#[test]
fn gf8_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Gf8>(0x6500);
}

#[test]
fn rs8_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Rs8>(0x6600);
}

#[test]
fn gf16_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Gf16>(0x6700);
}

#[test]
fn normal8_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Normal8>(0x6800);
}

#[test]
fn gf64_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Gf64>(0x6900);
}

#[test]
fn packed16_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Packed16Row>(0x6A00);
}

#[test]
fn flat12_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Flat12>(0x6B00);
}

#[test]
fn flat3_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Flat3>(0x6C00);
}

#[test]
fn residue2_prepared_sub_gathers_match_scalar_loop() {
    prepared_sub_gathers_match_scalar_loop::<Res2>(0x6D00);
}

// ---------------------------------------------------------------------------
// Validation precedes every write
// ---------------------------------------------------------------------------

/// Runs a borrowed-row body against a sentinel pool and asserts the panic
/// left every byte untouched.
fn rejects_rows_without_mutating(rows: &mut Vec<Vec<u8>>, body: impl FnOnce(&mut [&mut [u8]])) {
    let snapshot = rows.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut refs: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        body(&mut refs);
    }));
    assert!(outcome.is_err(), "invalid row geometry must panic");
    assert_eq!(
        *rows, snapshot,
        "a rejected scatter must not write any byte"
    );
}

/// Runs an offset-table body against a sentinel destination and asserts the
/// rejection preceded every write.
fn rejects_offset_table(body: impl FnOnce(&mut Vec<u8>)) {
    let mut dst = vec![0x11u8; 8];
    let snapshot = dst.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| body(&mut dst)));
    assert!(outcome.is_err(), "an escaping offset must panic");
    assert_eq!(
        dst, snapshot,
        "a rejected offset table must not write any byte"
    );
}

#[test]
fn scatter_rows_rejects_before_mutating() {
    let coeffs = [Elem::<Gf8>::from_raw(0x07); 3];

    // A late destination with the wrong length.
    let mut rows = vec![vec![0xA5u8; 2], vec![0x5Au8; 2], vec![0xC3u8; 3]];
    rejects_rows_without_mutating(&mut rows, |refs| {
        ops::mul_add_scatter_rows::<Gf8>(refs, &coeffs, &[1, 2]);
    });

    // Row and coefficient counts must match exactly.
    let mut rows = vec![vec![0xA5u8; 2], vec![0x5Au8; 2]];
    rejects_rows_without_mutating(&mut rows, |refs| {
        ops::mul_add_scatter_rows::<Gf8>(refs, &coeffs, &[1, 2]);
    });

    // GF(2^16): a three-byte source is not a whole number of elements.
    let mut rows = vec![vec![0xA5u8; 2]];
    let coeffs16 = [Elem::<Gf16>::ONE];
    rejects_rows_without_mutating(&mut rows, |refs| {
        ops::mul_add_scatter_rows::<Gf16>(refs, &coeffs16, &[1, 2, 3]);
    });
}

#[test]
fn sub_gather_rejects_before_mutating() {
    let coeffs = [Elem::<Gf8>::from_raw(0x07); 3];
    let mut dst = vec![0x3Cu8; 4];
    let snapshot = dst.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // The last source is one byte short.
        let srcs: [&[u8]; 3] = [&[1u8, 2, 3, 4], &[5u8, 6, 7, 8], &[9u8, 10, 11]];
        ops::mul_sub_gather::<Gf8>(&mut dst, &coeffs, &srcs);
    }));
    assert!(outcome.is_err());
    assert_eq!(
        dst, snapshot,
        "a rejected subtracting gather must not write any byte"
    );
}

#[test]
fn offset_gathers_reject_bad_tables_even_when_zeros() {
    let region = vec![0x9Eu8; 64];
    let bad = [0u32, 8, 1_024]; // The third window escapes the region.
    let zeros = [Elem::<Gf8>::ZERO; 3];
    let ones = [Elem::<Gf8>::ONE; 3];
    let prepared_zeros = CoeffVec::<Gf8>::new(&zeros);
    let prepared_ones = CoeffVec::<Gf8>::new(&ones);

    // Zero coefficients do not excuse an invalid table: validation runs
    // first on every route, additive and subtracting, staged and prepared.
    rejects_offset_table(|dst| ops::mul_add_gather_offsets::<Gf8>(dst, &zeros, &bad, &region));
    rejects_offset_table(|dst| ops::mul_add_gather_offsets::<Gf8>(dst, &ones, &bad, &region));
    rejects_offset_table(|dst| ops::mul_sub_gather_offsets::<Gf8>(dst, &zeros, &bad, &region));
    rejects_offset_table(|dst| ops::mul_sub_gather_offsets::<Gf8>(dst, &ones, &bad, &region));
    rejects_offset_table(|dst| {
        ops::mul_add_gather_offsets_with::<Gf8>(dst, prepared_zeros.as_ref(), &bad, &region)
    });
    rejects_offset_table(|dst| {
        ops::mul_add_gather_offsets_with::<Gf8>(dst, prepared_ones.as_ref(), &bad, &region)
    });
    rejects_offset_table(|dst| {
        ops::mul_sub_gather_offsets_with::<Gf8>(dst, prepared_zeros.as_ref(), &bad, &region)
    });
    rejects_offset_table(|dst| {
        ops::mul_sub_gather_offsets_with::<Gf8>(dst, prepared_ones.as_ref(), &bad, &region)
    });
}

#[test]
fn prepared_sub_gathers_reject_late_bad_geometry() {
    let coeffs = [Elem::<Gf8>::from_raw(0x07); 3];
    let prepared = CoeffVec::<Gf8>::new(&coeffs);
    let view = prepared.as_ref();

    // Fewer sources than coefficients: the count check fires before any
    // write, prepared included.
    let mut dst = vec![0x3Cu8; 4];
    let snapshot = dst.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let srcs: [&[u8]; 2] = [&[1u8, 2, 3, 4], &[5u8, 6, 7, 8]];
        ops::mul_sub_gather_with::<Gf8>(&mut dst, view, &srcs);
    }));
    assert!(outcome.is_err(), "a coefficient/source mismatch must panic");
    assert_eq!(dst, snapshot, "a rejected prepared gather must not write");

    // A partial trailing element late in the source list: the whole geometry
    // validates ahead of the fold, so the dirty destination survives.
    let prepared16 = CoeffVec::<Gf16>::new(&[Elem::<Gf16>::ONE; 3]);
    let mut dst = vec![0xA5u8; 4];
    let snapshot = dst.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let srcs: [&[u8]; 3] = [&[1u8, 2, 3, 4], &[5u8, 6, 7, 8], &[9u8, 10, 11]];
        ops::mul_sub_gather_with::<Gf16>(&mut dst, prepared16.as_ref(), &srcs);
    }));
    assert!(outcome.is_err(), "a partial trailing element must panic");
    assert_eq!(dst, snapshot, "a rejected prepared gather must not write");

    // Offset form: a coefficient/offset count mismatch panics before writes.
    let region = vec![0x9Eu8; 32];
    let mut dst = vec![0x5Au8; 4];
    let snapshot = dst.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        ops::mul_sub_gather_offsets_with::<Gf8>(&mut dst, view, &[0u32, 8], &region);
    }));
    assert!(outcome.is_err(), "a coefficient/offset mismatch must panic");
    assert_eq!(dst, snapshot, "a rejected prepared offset gather must not write");
}

// ---------------------------------------------------------------------------
// Bit-packed scatter
// ---------------------------------------------------------------------------

#[test]
fn bits_xor_scatter_rows_matches_manual_xor() {
    let src = noise(9, 0x91);
    let mut owned: Vec<Vec<u8>> = (0..5).map(|index| noise(9, 0xA0 + index as u64)).collect();
    let expected: Vec<Vec<u8>> = owned
        .iter()
        .map(|row| row.iter().zip(&src).map(|(a, b)| a ^ b).collect())
        .collect();
    let mut refs: Vec<&mut [u8]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
    ops::bits::xor_scatter_rows(&mut refs, &src);
    assert_eq!(owned, expected);
}

#[test]
fn bits_xor_scatter_at_hits_disjoint_windows() {
    let mut rows = noise(16, 0xB1);
    let src = noise(3, 0xB2);
    let offsets = [0usize, 5, 11];
    let mut expected = rows.clone();
    for &start in &offsets {
        let window = &mut expected[start..start + src.len()];
        for (slot, bit) in window.iter_mut().zip(&src) {
            *slot ^= *bit;
        }
    }
    ops::bits::xor_scatter_at(&mut rows, &offsets, &src);
    assert_eq!(rows, expected);
}

#[test]
fn bits_scatter_zero_shapes_are_no_ops() {
    let mut row = vec![0x7Au8; 4];
    let snapshot = row.clone();
    let mut none: Vec<&mut [u8]> = Vec::new(); // Empty row set.
    ops::bits::xor_scatter_rows(&mut none, &[1, 2, 3, 4]);
    let mut one = [&mut row[..0]];
    ops::bits::xor_scatter_rows(&mut one, &[]);
    assert_eq!(row, snapshot);

    let mut buffer = vec![0x5Cu8; 4];
    let buffer_snapshot = buffer.clone();
    ops::bits::xor_scatter_at(&mut buffer, &[], &[0xDE, 0xAD]); // No windows.
    // A zero-length source overlaps nothing and writes nothing.
    ops::bits::xor_scatter_at(&mut buffer, &[0, 0], &[]);
    assert_eq!(buffer, buffer_snapshot);
}

#[test]
fn bits_xor_scatter_rejects_before_mutating() {
    let sentinel: Vec<u8> = noise(8, 0xC1);
    let src = noise(3, 0xC2);

    // Partial overlap between adjacent windows.
    let mut rows = sentinel.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        ops::bits::xor_scatter_at(&mut rows, &[0, 1], &src);
    }));
    assert!(outcome.is_err());
    assert_eq!(rows, sentinel);

    // Duplicate offsets overlap for any non-empty source.
    let mut rows = sentinel.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        ops::bits::xor_scatter_at(&mut rows, &[4, 4], &src);
    }));
    assert!(outcome.is_err());
    assert_eq!(rows, sentinel);

    // An unsorted pair whose second window lands inside the first takes the
    // all-pairs path and still rejects before any write.
    let mut rows = sentinel.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        ops::bits::xor_scatter_at(&mut rows, &[4, 2], &src);
    }));
    assert!(outcome.is_err());
    assert_eq!(rows, sentinel);

    // A late window escapes the buffer.
    let mut rows = sentinel.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        ops::bits::xor_scatter_at(&mut rows, &[0, 6], &src); // 6 + 3 > 8.
    }));
    assert!(outcome.is_err());
    assert_eq!(rows, sentinel);

    // An offset near `usize::MAX` overflows the span arithmetic.
    let mut rows = sentinel.clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        ops::bits::xor_scatter_at(&mut rows, &[usize::MAX], &src);
    }));
    assert!(outcome.is_err());
    assert_eq!(rows, sentinel);

    // An unsorted edge-touching pair is disjoint and accepted.
    let mut rows = sentinel.clone();
    ops::bits::xor_scatter_at(&mut rows, &[5, 2], &src);

    // A bad row length late in the pool.
    let mut pool: Vec<Vec<u8>> = vec![noise(4, 0xD1), noise(4, 0xD2), noise(3, 0xD3)];
    let snapshot = pool.clone();
    let src4 = noise(4, 0xD4);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut refs: Vec<&mut [u8]> = pool.iter_mut().map(Vec::as_mut_slice).collect();
        ops::bits::xor_scatter_rows(&mut refs, &src4);
    }));
    assert!(outcome.is_err());
    assert_eq!(pool, snapshot);
}

// ---------------------------------------------------------------------------
// Coefficient refill semantics
// ---------------------------------------------------------------------------

#[test]
fn coeffvec_refill_replaces_state_entirely() {
    let seed_a = [Elem::<Gf8>::from_raw(0x11), Elem::<Gf8>::from_raw(0x22)];
    let seed_b = [Elem::<Gf8>::from_raw(0x33)];
    let mut vec = CoeffVec::<Gf8>::new(&seed_a);
    assert_eq!(vec.len(), 2);

    // An operation reflects the current contents.
    let src = [0x5A];
    let starts = canonical_starts::<Gf8>(2, 1, 0xE1);
    let mut rows: Vec<Vec<u8>> = starts.clone();
    {
        let mut refs: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_add_scatter_rows_with::<Gf8>(&mut refs, vec.as_ref(), &src);
    }
    assert_eq!(
        rows[0],
        oracle_fold(&starts[0], &[seed_a[0]], &[src.as_slice()], false)
    );

    // Refill shrinks; later positions disappear.
    vec.refill(&seed_b);
    assert_eq!(vec.len(), 1);
    assert!(vec.get(1).is_none());
    assert_eq!(vec.values().collect::<Vec<_>>(), seed_b.to_vec());

    // The next application uses only the new coefficient — no stale state.
    let mut rows: Vec<Vec<u8>> = vec![starts[0].clone()];
    {
        let mut refs: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_add_scatter_rows_with::<Gf8>(&mut refs, vec.as_ref(), &src);
    }
    assert_eq!(
        rows[0],
        oracle_fold(&starts[0], &[seed_b[0]], &[src.as_slice()], false)
    );
    assert_ne!(
        rows[0],
        oracle_fold(&starts[0], &[seed_a[0]], &[src.as_slice()], false),
        "stale coefficient survived the refill",
    );

    // Growing and emptying keep the view coherent.
    vec.refill(&[Elem::<Gf8>::ONE; 4]);
    assert_eq!(vec.len(), 4);
    vec.refill(&[]);
    assert!(vec.is_empty());
    assert!(vec.get(0).is_none());
}

#[test]
fn coeffmatrix_refill_validates_before_touching_storage() {
    let original = [
        Elem::<Gf8>::from_raw(0x11),
        Elem::<Gf8>::from_raw(0x22),
        Elem::<Gf8>::from_raw(0x33),
        Elem::<Gf8>::from_raw(0x44),
    ];
    let mut matrix = CoeffMatrix::<Gf8>::from_source_major(2, 2, &original);

    // A rejected refill leaves the previous matrix fully intact.
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        matrix.refill(2, 3, &[Elem::<Gf8>::ONE; 5])
    }));
    assert!(outcome.is_err(), "short coefficient list must panic");
    assert_eq!(matrix.source_count(), 2);
    assert_eq!(matrix.output_count(), 2);
    assert_eq!(matrix.get_at(0, 0).map(CoeffRef::value), Some(original[0]));
    assert_eq!(matrix.get_at(1, 1).map(CoeffRef::value), Some(original[3]));

    // Overflowing dimensions are rejected before any write.
    let outcome = catch_unwind(AssertUnwindSafe(|| matrix.refill(usize::MAX, 2, &[])));
    assert!(outcome.is_err());
    assert_eq!(matrix.source_count(), 2);

    // A successful refill swaps shape, contents, and views together.
    let replacement = [
        Elem::<Gf8>::from_raw(0x55),
        Elem::<Gf8>::from_raw(0x66),
        Elem::<Gf8>::from_raw(0x77),
    ];
    matrix.refill(1, 3, &replacement);
    assert_eq!(matrix.source_count(), 1);
    assert_eq!(matrix.output_count(), 3);
    assert_eq!(
        matrix.get_at(0, 2).map(CoeffRef::value),
        Some(replacement[2])
    );
    assert!(matrix.get_at(1, 0).is_none());

    // The refilled source drives the borrowed-row scatter directly.
    let source_view = matrix.source(0).expect("refilled source exists");
    let src = [0x9Eu8];
    let starts = canonical_starts::<Gf8>(3, 1, 0xF1);
    let mut rows: Vec<Vec<u8>> = starts.clone();
    {
        let mut refs: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        ops::mul_add_scatter_rows_with::<Gf8>(&mut refs, source_view, &src);
    }
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row,
            &oracle_fold(
                &starts[index],
                &[replacement[index]],
                &[src.as_slice()],
                false
            ),
            "refilled matrix row {index}",
        );
    }
}

// ---------------------------------------------------------------------------
// Zero-work shapes: validated, then preserved byte for byte
// ---------------------------------------------------------------------------

#[test]
fn scatter_rows_zero_shapes_are_no_ops() {
    // An empty row set is a valid zero-work shape whatever the source holds.
    let mut none: Vec<&mut [u8]> = Vec::new();
    ops::mul_add_scatter_rows::<Gf8>(&mut none, &[], &[1, 2, 3]);

    // Zero-length rows against a zero-length source, staged and prepared.
    let mut empty_buf_first: [u8; 0] = [];
    let mut empty_buf_second: [u8; 0] = [];
    let mut empty: Vec<&mut [u8]> = vec![&mut empty_buf_first, &mut empty_buf_second];
    let coeffs = [Elem::<Gf8>::from_raw(7), Elem::<Gf8>::from_raw(9)];
    ops::mul_add_scatter_rows::<Gf8>(&mut empty, &coeffs, &[]);
    ops::mul_add_scatter_rows_with::<Gf8>(&mut empty, CoeffVec::<Gf8>::new(&coeffs).as_ref(), &[]);

    // All-zero coefficients leave real rows untouched after validation.
    let mut row = vec![0xA5u8; 2];
    let snapshot = row.clone();
    let zeros = [Elem::<Gf8>::ZERO; 1];
    let mut refs: Vec<&mut [u8]> = vec![&mut row[..]];
    ops::mul_add_scatter_rows::<Gf8>(&mut refs, &zeros, &[1, 2]);
    assert_eq!(refs[0], snapshot);
    ops::mul_add_scatter_rows_with::<Gf8>(
        &mut refs,
        CoeffVec::<Gf8>::new(&zeros).as_ref(),
        &[1, 2],
    );
    assert_eq!(
        row, snapshot,
        "the all-zero prepared shortcut must preserve bytes"
    );
}

#[test]
fn subtracting_gathers_zero_shapes_preserve_bytes() {
    let start = noise(4, 0x1700);
    let s1 = noise(4, 0x1701);
    let s2 = noise(4, 0x1702);
    let srcs = [s1.as_slice(), s2.as_slice()];
    let zeros = [Elem::<Gf8>::ZERO; 2];
    let one_zero = [Elem::<Gf8>::ZERO; 1];
    let prepared_zeros = CoeffVec::<Gf8>::new(&zeros);
    let zero_view = prepared_zeros.as_ref();
    let zero_window = zero_view.slice(0..1).expect("single-coefficient window");
    let region = noise(8, 0x1703);

    // All-zero coefficients: every subtracting route leaves dst untouched.
    let mut dst = start.clone();
    ops::mul_sub_gather::<Gf8>(&mut dst, &zeros, &srcs);
    assert_eq!(dst, start);
    ops::mul_sub_gather_with::<Gf8>(&mut dst, prepared_zeros.as_ref(), &srcs);
    assert_eq!(dst, start);

    // Empty source lists are no-ops on both slice routes.
    ops::mul_sub_gather::<Gf8>(&mut dst, &[], &[]);
    ops::mul_sub_gather_with::<Gf8>(&mut dst, CoeffVec::<Gf8>::new(&[]).as_ref(), &[]);
    assert_eq!(dst, start);

    // Offset routes: empty tables, zero coefficients, and prepared windows.
    ops::mul_sub_gather_offsets::<Gf8>(&mut dst, &[], &[], &region);
    ops::mul_sub_gather_offsets::<Gf8>(&mut dst, &one_zero, &[0], &region);
    ops::mul_sub_gather_offsets_with::<Gf8>(&mut dst, zero_window, &[0], &region);
    assert_eq!(dst, start);

    // A zero-length destination validates and then skips the fold entirely.
    let mut nothing: Vec<u8> = Vec::new();
    ops::mul_sub_gather_offsets::<Gf8>(&mut nothing, &one_zero, &[0], &region);
    ops::mul_sub_gather_offsets_with::<Gf8>(&mut nothing, zero_window, &[0], &region);
    ops::mul_add_gather_offsets_with::<Gf8>(&mut nothing, zero_window, &[0], &region);
    assert!(nothing.is_empty());
}
