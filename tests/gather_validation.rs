//! Gather offset validation rejects every invalid offset before any
//! destination byte changes.
//!
//! The public operations validate the whole offset table before dispatch;
//! the direct AVX2 gather must do the same before choosing its lane or
//! per-source fallback shape. Every rejection case asserts the destination
//! bytes survived the panic untouched, so a fold that mutates before
//! validating fails here. No case pins panic prose.

use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::binary::Aes8;
use fgf::extension::QuadMersenne31;
use fgf::prime::Goldilocks;
use fgf::{Elem, FieldElem, ops};

type Gf8 = Aes8;

#[path = "../src/kernel/tests/fixtures.rs"]
mod fixtures;

use fixtures::noise_odd_seed as noise;

/// Asserts `body` panics on `dst` and that `dst` still holds `sentinel`
/// bytes afterwards, proving the rejection preceded every write.
fn rejects_without_mutating(sentinel: &[u8], body: impl FnOnce(&mut [u8])) {
    let mut got = sentinel.to_vec();
    let outcome = catch_unwind(AssertUnwindSafe(|| body(&mut got)));
    assert!(outcome.is_err(), "invalid gather offsets must panic");
    assert_eq!(
        got, sentinel,
        "a rejected gather must not write any destination byte",
    );
}

#[test]
fn invalid_later_offset_never_mutates() {
    let region = noise(256, 0x51);
    let dst = noise(32, 0x52);
    rejects_without_mutating(&dst, |got| {
        ops::add_gather_offsets::<Gf8>(got, &[0, 64, 4_096], &region);
    });
}

/// A field whose addition is not XOR folds one `add_assign` per source, but
/// the whole offset table is still validated before the fold starts.
#[test]
fn non_xor_residue_field_rejects_before_mutation() {
    let region = noise(256, 0x53);
    let dst = noise(64, 0x54);
    rejects_without_mutating(&dst, |got| {
        ops::add_gather_offsets::<Goldilocks>(got, &[0, 8, 65_536], &region);
    });
}

/// Sixteen valid windows fill the first dispatch chunk exactly; the
/// seventeenth offset is invalid, so both weighted gathers must reject the
/// whole table before any of the sixteen windows is written.
#[test]
fn invalid_offset_after_the_first_chunk_never_mutates() {
    let dst = noise(8, 0x57);
    let region = noise(16 * dst.len(), 0x58);
    let offsets: Vec<u32> = (0..16)
        .map(|t| (t * dst.len()) as u32)
        .chain(std::iter::once(region.len() as u32))
        .collect();
    let ones = vec![Elem::<Gf8>::ONE; 17];
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Gf8>(got, &ones, &offsets, &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Gf8>(got, &ones, &offsets, &region);
    });

    // Addition is not XOR here; the table still validates before the fold.
    let dst = noise(16, 0x59);
    let region = noise(16 * dst.len(), 0x5a);
    let offsets: Vec<u32> = (0..16)
        .map(|t| (t * dst.len()) as u32)
        .chain(std::iter::once(region.len() as u32))
        .collect();
    let ones = vec![Elem::<Goldilocks>::ONE; 17];
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Goldilocks>(got, &ones, &offsets, &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Goldilocks>(got, &ones, &offsets, &region);
    });
}

/// The zero-coefficient shortcut sits behind the offset validation: an
/// invalid offset panics and leaves the destination untouched even when
/// every coefficient is zero and the fold itself would do nothing.
#[test]
fn zero_coefficients_still_validate_the_offset_table() {
    let dst = noise(8, 0x5b);
    let region = noise(2 * dst.len(), 0x5c);
    let zeros = vec![Elem::<Gf8>::ZERO; 2];
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Gf8>(got, &zeros, &[0, region.len() as u32], &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Gf8>(got, &zeros, &[0, region.len() as u32], &region);
    });

    let dst = noise(16, 0x5d);
    let region = noise(2 * dst.len(), 0x5e);
    let zeros = vec![Elem::<Goldilocks>::ZERO; 2];
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Goldilocks>(got, &zeros, &[0, region.len() as u32], &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Goldilocks>(got, &zeros, &[0, region.len() as u32], &region);
    });
}

/// Thirty-two valid windows match the full multi-entry batch; the thirty-third
/// (final) entry sits off-by-one past the region tail (`region.len() - dst.len() + 1`),
/// proving the entire offset table is validated before any destination sentinel byte changes.
#[test]
fn last_offset_off_by_one_in_large_table_never_mutates() {
    // Binary XOR field (`Gf8`)
    let dst = noise(16, 0x61);
    let region = noise(32 * dst.len(), 0x62);
    let last_bad = (region.len() - dst.len() + 1) as u32;
    let offsets: Vec<u32> = (0..32)
        .map(|t| (t * dst.len()) as u32)
        .chain(std::iter::once(last_bad))
        .collect();
    let ones_gf8 = vec![Elem::<Gf8>::ONE; 33];
    rejects_without_mutating(&dst, |got| {
        ops::add_gather_offsets::<Gf8>(got, &offsets, &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Gf8>(got, &ones_gf8, &offsets, &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Gf8>(got, &ones_gf8, &offsets, &region);
    });

    // Extension field (`QuadMersenne31`)
    let dst_qm = noise(16, 0x63);
    let region_qm = noise(32 * dst_qm.len(), 0x64);
    let last_bad_qm = (region_qm.len() - dst_qm.len() + 1) as u32;
    let offsets_qm: Vec<u32> = (0..32)
        .map(|t| (t * dst_qm.len()) as u32)
        .chain(std::iter::once(last_bad_qm))
        .collect();
    let ones_qm = vec![Elem::<QuadMersenne31>::ONE; 33];
    rejects_without_mutating(&dst_qm, |got| {
        ops::add_gather_offsets::<QuadMersenne31>(got, &offsets_qm, &region_qm);
    });
    rejects_without_mutating(&dst_qm, |got| {
        ops::mul_add_gather_offsets::<QuadMersenne31>(got, &ones_qm, &offsets_qm, &region_qm);
    });
    rejects_without_mutating(&dst_qm, |got| {
        ops::mul_into_gather_offsets::<QuadMersenne31>(got, &ones_qm, &offsets_qm, &region_qm);
    });
}

/// Only on a 32-bit `usize` does `u32::MAX + dst.len()` overflow. With
/// overflow checks off (`--release`), an unchecked add wraps the range check
/// to a pass and the fold reaches the bad slice with earlier sources already
/// XORed in; the checked sum rejects the table before dispatch. Geometry:
/// a 0x3c-byte region and a 0x3c-byte destination filled with 0xa5, sources
/// at offsets 0 and `u32::MAX`.
#[test]
#[cfg(target_pointer_width = "32")]
fn overflowing_offset_rejects_before_mutation_on_32_bit() {
    if std::env::var_os("FGF_REQUIRE_WRAPPING").is_some() {
        let sum = catch_unwind(|| std::hint::black_box(usize::MAX) + std::hint::black_box(1usize));
        assert_eq!(
            sum.ok(),
            Some(0),
            "the 32-bit acceptance job must disable overflow checks",
        );
    }
    let region = noise(0x3c, 0x55);
    let dst = vec![0xa5u8; 0x3c];
    rejects_without_mutating(&dst, |got| {
        ops::add_gather_offsets::<Gf8>(got, &[0, u32::MAX], &region);
    });
    let region = noise(64, 0x56);
    let dst = vec![0xa5u8; 64];
    rejects_without_mutating(&dst, |got| {
        ops::add_gather_offsets::<Goldilocks>(got, &[0, u32::MAX], &region);
    });

    // The weighted gathers validate the same table through the same checked
    // sums, on both overwrite and accumulate forms.
    let region = noise(64, 0x5f);
    let dst = vec![0xa5u8; 8];
    let ones = vec![Elem::<Gf8>::ONE; 2];
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Gf8>(got, &ones, &[0, u32::MAX], &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Gf8>(got, &ones, &[0, u32::MAX], &region);
    });
    let dst = vec![0xa5u8; 16];
    let ones = vec![Elem::<Goldilocks>::ONE; 2];
    rejects_without_mutating(&dst, |got| {
        ops::mul_add_gather_offsets::<Goldilocks>(got, &ones, &[0, u32::MAX], &region);
    });
    rejects_without_mutating(&dst, |got| {
        ops::mul_into_gather_offsets::<Goldilocks>(got, &ones, &[0, u32::MAX], &region);
    });
}
