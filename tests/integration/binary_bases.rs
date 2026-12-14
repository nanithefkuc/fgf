//! Binary presentation surfaces outside the arithmetic sweeps: element
//! formatting, custom-extension squaring against a base-field schoolbook, and the
//! wide identity and canonical predicates.

use std::fmt::{self, Write};

use fgf::binary::{Aes8, BinaryField, Gf1, Rijndael16, Rijndael32, Rijndael64, Rs8};
use fgf::maps::Embedding;
use fgf::{Elem, FieldBuffer, FieldElem, Integer, RangeError};

fgf::field! {
    pub Poly2 = binary(0x7);
    pub Norm2 = binary(0x7, basis = normal(0x2));
    pub Cant2 = binary(0x7, basis = cantor(0x2));
    pub Poly4 = binary(0x13);
    pub Norm4 = binary(0x13, basis = normal(0x8));
    pub Cant4 = binary(0x13, basis = cantor(0x8));
    pub Norm8 = binary(0x11B, basis = normal(0x20));

    /// `t^2 + 2*t + 0x80` over the Reed–Solomon byte field.
    pub Custom16 = extension(Rs8, [0x80, 0x2], storage = packed);
    /// `t^2 + t + 0x2001` over `Rijndael16`.
    pub Custom32 = extension(Rijndael16, [[0x01, 0x20], [0x01, 0x00]], storage = packed);
    /// `t^2 + t + 0x2ada7f36` over `Rijndael32`.
    pub Custom64 = extension(
        Rijndael32,
        [[[0x36, 0x7f], [0xda, 0x2a]], [[1, 0], [0, 0]]],
        storage = packed,
    );
    /// Extension over a normal-basis byte field whose one is `0x00FF`.
    pub BasesNormal16 = extension(Norm8, [0x20, 0x01], storage = packed);
}

type Gf16 = Rijndael16;
type Gf32 = Rijndael32;
type Gf64 = Rijndael64;

/// Deterministic linear-congruential samples.
fn lcg_samples(count: usize, seed: u64) -> Vec<u64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state ^ (state >> 29)
        })
        .collect()
}

/// Degree-two and degree-four elements display as hexadecimal digits that
/// parse back to their coordinate word, under every ordered basis.
#[test]
fn small_degree_display_parses_back_to_coordinates() {
    fn check<F: BinaryField>(count: u64)
    where
        Elem<F>: fmt::Display,
    {
        for word in 0..count {
            let element = Elem::<F>::from_index(word).expect("in-range coordinates");
            let text = element.to_string();
            let digits = text.strip_prefix("0x").unwrap_or(&text);
            assert_eq!(u64::from_str_radix(digits, 16), Ok(word), "{text:?}");
        }
    }
    check::<Poly2>(4);
    check::<Norm2>(4);
    check::<Cant2>(4);
    check::<Poly4>(16);
    check::<Norm4>(16);
    check::<Cant4>(16);
}

/// A writer with no capacity, failing every nonempty write.
struct FullWriter;

impl Write for FullWriter {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if text.is_empty() {
            Ok(())
        } else {
            Err(fmt::Error)
        }
    }
}

/// Formatting surfaces of fields, errors, and prepared embeddings return
/// the writer's failure instead of swallowing it.
#[test]
fn binary_formatting_reports_writer_failure() {
    let elem = Elem::<Norm8>::default();
    assert_eq!(write!(FullWriter, "{elem:?}"), Err(fmt::Error));

    let coordinate = Elem::<Poly4>::from_index(0x10u64).expect_err("excess coordinate bits");
    assert_eq!(write!(FullWriter, "{coordinate}"), Err(fmt::Error));

    let rejected = Embedding::<Aes8, Gf16>::from_images(&[])
        .expect_err("the empty sequence has the wrong count");
    assert_eq!(write!(FullWriter, "{rejected}"), Err(fmt::Error));

    let embedding = Embedding::<Aes8, Gf16>::canonical().expect("canonical Aes8 -> Gf16");
    assert_eq!(write!(FullWriter, "{embedding:?}"), Err(fmt::Error));
}

/// The square of `a + b*t` under `t^2 = A*t + B`, computed in the base:
/// `(a^2 + B*b^2) + (A*b^2)*t`.
fn schoolbook_square<B: BinaryField>(half: u32, linear: u64, constant: u64, word: u64) -> u64 {
    let base = |coordinates: u64| Elem::<B>::from_index(coordinates).expect("base coordinates");
    let mask = (1u64 << half) - 1;
    let low = base(word & mask);
    let high = base(word >> half);
    let low_sq = low * low;
    let high_sq = high * high;
    let new_low = low_sq + base(constant) * high_sq;
    let new_high = base(linear) * high_sq;
    let lo_idx = new_low.to_index().as_nat().limb(0);
    let hi_idx = new_high.to_index().as_nat().limb(0);
    lo_idx | (hi_idx << half)
}

/// Custom extensions square through the generic extension body; the result
/// matches the base-field schoolbook of the defining relation.
#[test]
fn custom_tower_squares_match_the_base_schoolbook() {
    for raw in 0..=u16::MAX {
        let square = Elem::<Custom16>::from_raw(raw).square();
        assert_eq!(
            u64::from(square.to_raw()),
            schoolbook_square::<Rs8>(8, 2, 0x80, u64::from(raw)),
            "{raw:#06x}"
        );
    }
    for word in lcg_samples(4096, 0x5eed_0032) {
        #[allow(clippy::cast_possible_truncation)]
        let raw = word as u32;
        let square = Elem::<Custom32>::from_raw(raw).square();
        assert_eq!(
            u64::from(square.to_raw()),
            schoolbook_square::<Gf16>(16, 1, 0x2001, u64::from(raw)),
            "{raw:#010x}"
        );
    }
    for raw in lcg_samples(4096, 0x5eed_0064) {
        let square = Elem::<Custom64>::from_raw(raw).square();
        assert_eq!(
            square.to_raw(),
            schoolbook_square::<Gf32>(32, 1, 0x2ada_7f36, raw),
            "{raw:#018x}"
        );
    }
}

/// `is_one` holds exactly for the multiplicative identity — `x * g == g`
/// for a nonzero `g` — including an extension whose one is not raw one, and
/// canonical encodings agree with element equality.
#[test]
fn wide_identity_and_canonical_predicates_follow_the_field() {
    macro_rules! check {
        (custom $field:ty, $samples:expr, $probe:expr) => {
            check!(@run $field, $samples, $probe, |x: Elem<$field>| {
                let mut bytes = vec![0u8; <$field as FieldBuffer>::BYTES];
                <$field as FieldBuffer>::encode(&mut bytes, x);
                bytes
            })
        };
        (@run $field:ty, $samples:expr, $probe:expr, $encode:expr) => {{
            let encode = $encode;
            let probe = Elem::<$field>::from_raw($probe);
            let elements: Vec<Elem<$field>> = $samples
                .into_iter()
                .chain([0, 1, Elem::<$field>::ONE.to_raw()])
                .map(Elem::<$field>::from_raw)
                .collect();
            let mut ones = 0;
            for &x in &elements {
                let identity = (x * probe) == probe;
                assert_eq!(x.is_one(), identity, "{:#x}", x.to_raw());
                ones += usize::from(identity);
                for &y in &elements {
                    assert_eq!(encode(x) == encode(y), x == y);
                }
            }
            assert!(ones >= 1, "the identity is among the samples");
        }};
        ($field:ty, $samples:expr, $probe:expr) => {
            check!(@run $field, $samples, $probe, |x: Elem<$field>| {
                assert_eq!(x.canonical(), x);
                x.canonical().to_bytes().to_vec()
            })
        };
    }
    #[allow(clippy::cast_possible_truncation)]
    let narrow = |count, seed| -> Vec<u16> {
        lcg_samples(count, seed)
            .into_iter()
            .map(|word| word as u16)
            .collect()
    };
    #[allow(clippy::cast_possible_truncation)]
    let medium = |count, seed| -> Vec<u32> {
        lcg_samples(count, seed)
            .into_iter()
            .map(|word| word as u32)
            .collect()
    };
    check!(custom BasesNormal16, narrow(64, 0x1d16), 0x1234);
    check!(Gf16, narrow(64, 0x6f16), 0x1234);
    check!(Gf32, medium(64, 0x6f32), 0x1234_5678);
    check!(Gf64, lcg_samples(64, 0x6f64), 0x1234_5678_9abc_def0);
}

/// GF(2) is represented by `Gf1` with `from_residue`/`to_residue`.
#[test]
fn binary_degree_one_residue_round_trips() {
    for a in 0..2u8 {
        let bin = Elem::<Gf1>::from_residue(u64::from(a)).expect("residue below two");
        assert_eq!(bin.to_residue(), Some(a));
    }
    for out_of_range in [2u64, 3, 256, u64::MAX] {
        assert!(matches!(
            Elem::<Gf1>::from_residue(out_of_range),
            Err(RangeError { .. })
        ));
    }
}
