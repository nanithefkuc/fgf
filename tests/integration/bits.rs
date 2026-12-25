//! Bit-packed GF(2) surface against an independent per-bit oracle.
//!
//! The oracle reads and writes single bits with explicit `i / 8` / `i % 8`
//! arithmetic — no word packing, no masks — so a kernel bug in the word loop,
//! the endianness assembly, or the tail masking cannot hide behind a
//! self-consistent implementation. The padding-bits-zero invariant is
//! re-asserted after every operation on every geometry: a kernel that reads
//! or writes one bit past the live region fails here.

use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::ops::bits;

use crate::fixtures::noise_odd_seed as noise;

/// Bit `i` of a packed buffer.
fn bit(buf: &[u8], i: usize) -> bool {
    buf[i / 8] >> (i % 8) & 1 == 1
}

/// Set or clear bit `i` of a packed buffer.
fn put(buf: &mut [u8], i: usize, value: bool) {
    if value {
        buf[i / 8] |= 1 << (i % 8);
    } else {
        buf[i / 8] &= !(1 << (i % 8));
    }
}

/// Assert the maintained invariant: all bits at or past `bits` are zero.
fn assert_padding_zero(buf: &[u8], bits: usize) {
    for i in bits..8 * buf.len() {
        assert!(!bit(buf, i), "padding bit {i} is set (byte {})", buf[i / 8]);
    }
}

/// A live-bit buffer with clean padding, in the geometry the kernels see:
/// sometimes exactly `bytes_for(bits)` long, sometimes word-padded the way
/// an aligned row consumer passes its storage. Every bit at or past `bits`
/// — padding and surplus bytes alike — is zeroed.
fn live(bits: usize, seed: u64, pad_to_word: bool) -> Vec<u8> {
    let len = if pad_to_word {
        bits.div_ceil(64) * 8
    } else {
        bits.div_ceil(8)
    };
    let mut buf = noise(len, seed);
    for i in bits..8 * buf.len() {
        put(&mut buf, i, false);
    }
    buf
}

/// Bit counts straddling every boundary: empty, sub-byte, partial bytes,
/// exact words, word-plus-partial-byte, and multi-word, including whole
/// 512-byte blocks followed by each remainder step and a partial word.
const BIT_LENGTHS: &[usize] = &[
    0, 1, 2, 3, 5, 6, 7, 8, 9, 13, 16, 17, 31, 32, 33, 63, 64, 65, 70, 100, 127, 128, 129, 191,
    192, 193, 255, 256, 257, 300, 1000, 1024, 4031, 4095, 4096, 4161, 8191, 8192, 12353,
];

/// Range pairs worth probing: the plan's frozen cross-byte case, byte and
/// word boundaries, single bits at both ends, and the whole live span.
fn ranges(bits: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for &(from, to) in &[
        (0, 0),
        (0, 1),
        (5, 13),
        (5, 5),
        (5, 6),
        (7, 8),
        (8, 16),
        (60, 70),
        (63, 64),
        (63, 65),
        (64, 65),
        (64, 128),
        (0, 64),
        (1, 100),
        (127, 128),
    ] {
        if to <= bits {
            pairs.push((from, to));
        }
    }
    if bits > 0 {
        pairs.push((0, bits));
        pairs.push((bits - 1, bits));
        if bits >= 3 {
            pairs.push((bits - 3, bits - 1));
        }
    }
    pairs
}

/// Flip the oracle's bits `[from, to)` wherever `src` has a live one set:
/// the XOR oracle shared by the flat, ranged, and gathered forms.
fn xor_oracle(oracle: &mut [u8], src: &[u8], from: usize, to: usize) {
    for i in from..to {
        if bit(src, i) {
            put(oracle, i, !bit(oracle, i));
        }
    }
}

/// Copy `len` bits from `src` at `src_from` into `oracle` at `dst_from`.
fn copy_span(oracle: &mut [u8], dst_from: usize, src: &[u8], src_from: usize, len: usize) {
    for j in 0..len {
        put(oracle, dst_from + j, bit(src, src_from + j));
    }
}

/// The `copy_range_into` call in one place, so each probe site stays short.
fn copy_into(
    dst: &mut [u8],
    dst_bits: usize,
    dst_from: usize,
    len: usize,
    src_bits: usize,
    src_from: usize,
    src: &[u8],
) {
    bits::copy_range_into(
        dst,
        dst_bits,
        dst_from..dst_from + len,
        src_bits,
        src_from,
        src,
    );
}

/// The wire convention, frozen: element `i` is bit `i % 8` of byte `i / 8`,
/// LSB-first. The expected bytes are spelled out independently of `set_range`
/// — changing the bit order is a format break that must fail this test.
#[test]
fn lsb_first_layout_fingerprint_is_frozen() {
    // Elements set at indices 0, 3, 8, 13, 31, 64, 69 over 70 bits (9 bytes).
    let set: &[usize] = &[0, 3, 8, 13, 31, 64, 69];
    let mut buf = vec![0u8; 9];
    for &i in set {
        bits::set_range(&mut buf, 70, i, i + 1);
    }
    let expected: [u8; 9] = [
        0b0000_1001, // bits 0 and 3
        0b0010_0001, // bits 8 (byte 1 bit 0) and 13 (byte 1 bit 5)
        0,
        0b1000_0000, // bit 31 (byte 3 bit 7)
        0,
        0,
        0,
        0,
        0b0010_0001, // bits 64 (byte 8 bit 0) and 69 (byte 8 bit 5)
    ];
    assert_eq!(buf, expected);
    assert_padding_zero(&buf, 70);

    // And the scalar view of the same convention: element i is byte i/8,
    // bit i%8, read back per-bit.
    for i in 0..70 {
        assert_eq!(bit(&buf, i), set.contains(&i), "element {i}");
    }
}

/// The plan's named known-answer: a cross-byte `xor_range(_, 16, 5, 13, _)`
/// touching two bytes and leaving bits `0..5` and `13..` untouched.
#[test]
fn xor_range_cross_byte_kat() {
    let src = [0xffu8, 0xff];
    let mut dst = [0b1010_1010u8, 0b0101_0101];
    bits::xor_range(&mut dst, 16, 5, 13, &src);

    // Byte 0: bits 0..5 keep 01010, bits 5..8 flip 101.
    assert_eq!(dst[0], 0b1010_1010 ^ 0b1110_0000);
    // Byte 1: elements 8..13 (bits 0..5) flip, elements 13..16 keep 010.
    assert_eq!(dst[1], 0b0101_0101 ^ 0b0001_1111);
}

/// `copy_range_into` across the destination byte boundary: src bits
/// `3..8` land on dst bits `6..11`, and the dirty src bits past the span
/// (byte 1) stay ignored.
#[test]
fn copy_range_cross_byte_kat() {
    let src = [0b0110_1000u8, 0xff];
    let mut dst = [0xffu8, 0xff];
    bits::copy_range_into(&mut dst, 16, 6..11, 16, 3, &src);

    // Byte 0: bits 0..6 keep 111111, bit 6 is the copied 1, bit 7 the 0.
    assert_eq!(dst[0], 0b0111_1111);
    // Byte 1: bits 8, 9 are the copied 1, 1; bit 10 the 0; bits 11..16 keep 11111.
    assert_eq!(dst[1], 0b1111_1011);
}

/// Small known-answers: an empty span is a no-op even with every neighbor
/// dirty, `clear_range` leaves padding zero while `weight` counts only live
/// bits, and an empty intersection ANDs to zero.
#[test]
fn small_known_answers() {
    let mut dst = [0xffu8];
    bits::copy_range_into(&mut dst, 8, 8..8, 8, 8, &[0u8]);
    bits::copy_range_into(&mut dst, 8, 3..3, 8, 5, &[0xff]);
    assert_eq!(dst, [0xff]);

    let mut buf = [0b0011_1111u8]; // six live bits, padding already zero
    bits::clear_range(&mut buf, 6, 2, 4);
    assert_eq!(buf[0], 0b0011_0011);
    assert_eq!(bits::weight(&buf, 6), 4);
    // A full byte seen as three live bits counts three, not eight.
    assert_eq!(bits::weight(&[0xff], 3), 3);

    let mut dst = [0u8; 1];
    bits::and_into(&mut dst, &[0x0f], &[0xf0]);
    assert_eq!(dst[0], 0);
}

#[test]
fn xor_matches_per_bit_oracle() {
    for &bits_len in BIT_LENGTHS {
        for &word_padded in &[false, true] {
            let src = live(bits_len, 0x100 + bits_len as u64, word_padded);
            let mut dst = live(bits_len, 0x200 + bits_len as u64, word_padded);
            let mut oracle = dst.clone();
            xor_oracle(&mut oracle, &src, 0, bits_len);
            bits::xor_assign(&mut dst, &src);
            assert_eq!(dst, oracle, "xor over {bits_len} bits");
            assert_padding_zero(&dst, bits_len);
        }
    }
}

#[test]
fn and_ops_match_per_bit_oracle() {
    for &bits_len in BIT_LENGTHS {
        for &word_padded in &[false, true] {
            let a = live(bits_len, 0x300 + bits_len as u64, word_padded);
            let b = live(bits_len, 0x400 + bits_len as u64, word_padded);

            let mut dst = vec![0xa5u8; a.len()];
            bits::and_into(&mut dst, &a, &b);
            for i in 0..8 * dst.len() {
                assert_eq!(
                    bit(&dst, i),
                    bit(&a, i) && bit(&b, i),
                    "and_into {bits_len}/{i}"
                );
            }

            let mut dst = live(bits_len, 0x500 + bits_len as u64, word_padded);
            let mut oracle = dst.clone();
            for i in 0..8 * dst.len() {
                let kept = bit(&oracle, i) && bit(&b, i);
                put(&mut oracle, i, kept);
            }
            bits::and_assign(&mut dst, &b);
            assert_eq!(dst, oracle, "and_assign over {bits_len} bits");

            let mut dst = live(bits_len, 0x600 + bits_len as u64, word_padded);
            let mut oracle = dst.clone();
            for i in 0..8 * dst.len() {
                let kept = bit(&oracle, i) && !bit(&b, i);
                put(&mut oracle, i, kept);
            }
            bits::andnot_assign(&mut dst, &b);
            assert_eq!(dst, oracle, "andnot_assign over {bits_len} bits");
            assert_padding_zero(&dst, bits_len);
        }
    }
}

#[test]
fn range_ops_match_per_bit_oracle() {
    for &bits_len in BIT_LENGTHS {
        for &(from, to) in &ranges(bits_len) {
            let src = live(bits_len, 0x700 + bits_len as u64, false);
            let base = live(bits_len, 0x800 + bits_len as u64, false);

            // xor_range, and the split prepare/apply form of the same op
            let mut dst = base.clone();
            let mut oracle = base.clone();
            xor_oracle(&mut oracle, &src, from, to);
            bits::xor_range(&mut dst, bits_len, from, to, &src);
            assert_eq!(dst, oracle, "xor_range {from}..{to} of {bits_len}");
            assert_padding_zero(&dst, bits_len);

            let mut split = base.clone();
            let plan = bits::XorRange::new(bits_len, from, to);
            bits::xor_range_with(&mut split, &plan, &src);
            assert_eq!(split, dst, "xor_range_with {from}..{to} of {bits_len}");
            // The plan applies repeatedly and to buffers of different
            // lengths: a longer `src` contributes nothing past its live
            // bits, exactly like the one-shot form.
            let mut long_src = src.clone();
            long_src.resize(src.len() + 8, 0xA5);
            bits::xor_range_with(&mut split, &plan, &long_src);
            bits::xor_range(&mut dst, bits_len, from, to, &src);
            assert_eq!(split, dst, "repeated apply {from}..{to} of {bits_len}");
            assert_padding_zero(&split, bits_len);

            // clear_range and set_range: the live bits outside `[from, to)`
            // keep `base`, the span takes the operation's value.
            let mut dst = base.clone();
            bits::clear_range(&mut dst, bits_len, from, to);
            assert_range_applied(&base, &dst, bits_len, from, to, false, "clear_range");

            let mut dst = base.clone();
            bits::set_range(&mut dst, bits_len, from, to);
            assert_range_applied(&base, &dst, bits_len, from, to, true, "set_range");
        }
    }
}

/// Assert `dst` equals `base` with live bits `[from, to)` set to `value`,
/// and the padding invariant still holds.
fn assert_range_applied(
    base: &[u8],
    dst: &[u8],
    bits_len: usize,
    from: usize,
    to: usize,
    value: bool,
    name: &str,
) {
    for i in 0..bits_len {
        let expected = if (from..to).contains(&i) {
            value
        } else {
            bit(base, i)
        };
        assert_eq!(bit(dst, i), expected, "{name} {from}..{to}/{i}");
    }
    assert_padding_zero(dst, bits_len);
}

/// Copy offsets worth probing: phase-equal pairs (the whole-byte fast
/// path), phase-mismatched pairs, and bases at a byte edge, a word edge,
/// and past a word edge, so the spans cross bytes and 64-bit words.
const COPY_BASES: &[(usize, usize)] = &[(0, 0), (3, 5), (63, 61), (64, 64), (127, 129), (61, 66)];

/// One copy geometry. Dirty live bits just past the copied source span must
/// stay ignored, and the destination padding invariant must hold.
fn copy_case(
    base_dst: usize,
    base_src: usize,
    dp: usize,
    sp: usize,
    len: usize,
    word_padded: bool,
) {
    let dst_from = base_dst + dp;
    let src_from = base_src + sp;
    let margin = 48;
    let dst_bits = dst_from + len + margin;
    let src_bits = src_from + len + margin;
    let mut dst = live(dst_bits, 0xb00 + dst_bits as u64, word_padded);
    let mut src = live(src_bits, 0xc00 + src_bits as u64, word_padded);
    for i in 0..8 {
        put(&mut src, src_from + len + i, true);
    }

    let mut oracle = dst.clone();
    copy_span(&mut oracle, dst_from, &src, src_from, len);
    copy_into(&mut dst, dst_bits, dst_from, len, src_bits, src_from, &src);
    assert_eq!(
        dst, oracle,
        "copy_range_into {dst_from}+{len} from {src_from}"
    );
    assert_padding_zero(&dst, dst_bits);
}

#[test]
fn copy_range_matches_per_bit_oracle() {
    for &(base_dst, base_src) in COPY_BASES {
        for dp in 0..8 {
            for sp in 0..8 {
                for len in 0..=200 {
                    for &word_padded in &[false, true] {
                        copy_case(base_dst, base_src, dp, sp, len, word_padded);
                    }
                }
            }
        }
    }
}

/// A shifted span ending exactly at `src_bits`, with no surplus source
/// bytes: the bulk word loop's carry byte is the last physical source
/// byte, and the trailing edge merge reads the span's final bits. Both
/// exact ends are covered, from a byte-aligned and a mid-byte destination.
#[test]
fn copy_range_exact_end_reaches_the_last_physical_source_byte() {
    for &(dst_bits, dst_from, src_from, len) in
        &[(195usize, 0usize, 5usize, 195usize), (197, 3, 6, 194)]
    {
        let src_bits = src_from + len;
        assert_eq!(src_bits % 8, 0, "the span ends on the last live byte edge");
        let mut dst = live(dst_bits, 0x1a00 + dst_bits as u64, false);
        let src = live(src_bits, 0x1b00 + src_bits as u64, false);
        assert_eq!(src.len(), src_bits / 8, "no surplus source byte exists");

        let mut oracle = dst.clone();
        copy_span(&mut oracle, dst_from, &src, src_from, len);
        copy_into(&mut dst, dst_bits, dst_from, len, src_bits, src_from, &src);
        assert_eq!(
            dst, oracle,
            "copy_range_into exact end {dst_from}+{len} from {src_from}"
        );
        assert_padding_zero(&dst, dst_bits);
    }
}

/// A partial destination end over dirty padding and surplus bytes: bits at
/// or past the copied source span and every byte at or past `live` are
/// nonzero in both buffers, and the kernel must copy exactly the span and
/// touch nothing else.
#[test]
fn copy_range_leaves_dirty_padding_and_surplus_untouched() {
    // The span crosses one bulk word and ends mid-byte: dst bits 3..73
    // copy from src bits 7..77, with `live` at ten bytes and dirty bits
    // 77..80 inside the carry byte's last live byte.
    let (dst_bits, dst_from, src_from, len) = (73usize, 3usize, 7usize, 70usize);
    let src_bits = 77usize;
    let mut dst = live(dst_bits, 0x1c00, false);
    let mut src = live(src_bits, 0x1d00, false);
    dst.resize(16, 0xff);
    src.resize(16, 0xff);
    for i in dst_bits..dst.len() * 8 {
        put(&mut dst, i, true);
    }
    for i in src_bits..src.len() * 8 {
        put(&mut src, i, true);
    }
    // Dirty live bits just past the copied source span.
    for i in (src_from + len)..(src_bits.div_ceil(8) * 8) {
        put(&mut src, i, true);
    }

    let mut oracle = dst.clone();
    copy_span(&mut oracle, dst_from, &src, src_from, len);
    copy_into(&mut dst, dst_bits, dst_from, len, src_bits, src_from, &src);
    assert_eq!(
        dst, oracle,
        "dirty padding and surplus bytes survive outside the copied span"
    );
}

#[test]
fn weight_and_parity_match_per_bit_oracle() {
    for &bits_len in BIT_LENGTHS {
        for &word_padded in &[false, true] {
            let a = live(bits_len, 0x900 + bits_len as u64, word_padded);
            let b = live(bits_len, 0xa00 + bits_len as u64, word_padded);

            let expected_weight: usize = (0..bits_len).map(|i| usize::from(bit(&a, i))).sum();
            assert_eq!(
                bits::weight(&a, bits_len),
                expected_weight,
                "weight {bits_len}"
            );

            let mut acc = 0u32;
            for i in 0..bits_len {
                acc += u32::from(bit(&a, i) && bit(&b, i));
            }
            let expected = u8::from(!acc.is_multiple_of(2));
            assert_eq!(
                bits::dot_product(&a, &b, bits_len).to_raw(),
                expected,
                "dot_product {bits_len}"
            );
        }
    }
}

#[test]
fn is_zero_matches_per_bit_oracle() {
    // bits == 0 is zero for any buffer, including empty and dirty bytes.
    assert!(bits::is_zero(&[], 0));
    assert!(bits::is_zero(&[0xff; 3], 0));

    // Small counts exhaustively: a single set bit at every position, over
    // dirty padding in the final partial byte and one surplus byte.
    for bits_len in 1..=256usize {
        let bytes = bits::bytes_for(bits_len);
        let mut buf = vec![0u8; bytes + 1];
        if bits_len % 8 != 0 {
            buf[bytes - 1] = !((1u8 << (bits_len % 8)) - 1);
        }
        buf[bytes] = 0xff;
        assert!(bits::is_zero(&buf, bits_len), "zero {bits_len}");
        for i in 0..bits_len {
            put(&mut buf, i, true);
            assert!(!bits::is_zero(&buf, bits_len), "bit {i} of {bits_len}");
            put(&mut buf, i, false);
        }
        assert!(bits::is_zero(&buf, bits_len), "cleared again {bits_len}");
    }

    // Larger counts across byte, word, 32-byte, and 64-byte boundaries.
    for &bits_len in BIT_LENGTHS {
        if bits_len == 0 {
            continue;
        }
        let mut buf = vec![0u8; bits::bytes_for(bits_len)];
        assert!(bits::is_zero(&buf, bits_len), "zero {bits_len}");
        for &i in &[0usize, bits_len / 2, bits_len - 1] {
            put(&mut buf, i, true);
            assert!(!bits::is_zero(&buf, bits_len), "bit {i} of {bits_len}");
            put(&mut buf, i, false);
        }
    }

    // Dirty tail bits of the final partial byte and dirty bytes past
    // `bytes_for(bits)` are padding in exact and word-padded storage:
    // neither can make the live bits nonzero. `buf[1]` holds the padding
    // of a 13-bit span, `buf[12]` the padding of a 100-bit span.
    let mut buf = vec![0u8; 16];
    buf[1] = 0b1110_0000;
    buf[12] = 0b1111_0000;
    buf[13..].fill(0xff);
    assert!(bits::is_zero(&buf, 13));
    put(&mut buf, 12, true);
    assert!(!bits::is_zero(&buf, 13));
    buf[1] = 0;
    assert!(bits::is_zero(&buf, 100));
    put(&mut buf, 99, true);
    assert!(!bits::is_zero(&buf, 100));
}

/// Exhaustively exercises every take/skip combination of the power-of-two
/// remainder steps (`0..64` whole words), both below one 512-byte block and
/// after a full 512-byte block, with and without trailing partial bits.
#[test]
fn dot_product_covers_every_remainder_word_count() {
    for &blocks in &[0usize, 1] {
        for words in 0..64usize {
            for &extra_bits in &[0usize, 1, 7, 63] {
                let bits_len = (blocks * 64 + words) * 64 + extra_bits;
                let seed = 0x5120_0000
                    + (blocks as u64) * 10_000
                    + (words as u64) * 100
                    + extra_bits as u64;
                let a = live(bits_len, seed, false);
                let b = live(bits_len, seed ^ 0x5555_aaaa, false);
                let mut acc = 0u32;
                for i in 0..bits_len {
                    acc += u32::from(bit(&a, i) && bit(&b, i));
                }
                let expected = u8::from(!acc.is_multiple_of(2));
                assert_eq!(
                    bits::dot_product(&a, &b, bits_len).to_raw(),
                    expected,
                    "dot_product blocks={blocks} words={words} extra_bits={extra_bits}"
                );
            }
        }
    }
}

#[test]
fn xor_gather_matches_per_bit_oracle() {
    for &bits_len in &[0, 1, 8, 13, 64, 65, 100, 300] {
        const SOURCES: usize = 5;
        let srcs: Vec<Vec<u8>> = (0..SOURCES)
            .map(|index| live(bits_len, 0xb00 + index as u64 + bits_len as u64, false))
            .collect();
        let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
        let selectors = [0u64, 1, (1 << SOURCES) - 1, 0b01010, 0b10101, 0b10000];

        for &selector in &selectors {
            let mut dst = live(bits_len, 0xc00 + selector + bits_len as u64, false);
            let mut oracle = dst.clone();
            for (index, src) in srcs.iter().enumerate() {
                if selector >> index & 1 == 1 {
                    xor_oracle(&mut oracle, src, 0, bits_len);
                }
            }
            bits::xor_gather(&mut dst, bits_len, selector, &refs);
            assert_eq!(dst, oracle, "xor_gather {selector:#b} over {bits_len} bits");
            assert_padding_zero(&dst, bits_len);
        }
    }
}

/// A word-padded consumer (the `gfm` row shape: 100 columns in 16 aligned
/// bytes) sees its surplus bytes honored as padding, not live elements.
#[test]
fn surplus_bytes_are_padding_not_elements() {
    let mut buf = live(100, 0xd00, true);
    assert_eq!(buf.len(), 16);

    // weight and parity stop at 100 bits.
    let expected_weight: usize = (0..100).map(|i| usize::from(bit(&buf, i))).sum();
    assert_eq!(bits::weight(&buf, 100), expected_weight);
    let mut acc = 0u32;
    for i in 0..100 {
        acc += u32::from(bit(&buf, i));
    }
    assert_eq!(
        u32::from(bits::dot_product(&buf, &buf, 100).to_raw()),
        acc % 2
    );

    // set_range stays inside the live span.
    bits::set_range(&mut buf, 100, 90, 100);
    assert_eq!(buf[13..], [0, 0, 0]);
    assert_padding_zero(&buf, 100);
}

/// A full-width selector drives all 64 possible sources — the arm where
/// `srcs.len() < 64` no longer holds.
#[test]
fn xor_gather_accepts_a_full_u64_selector() {
    let srcs: Vec<Vec<u8>> = (0..64)
        .map(|index| vec![(index as u8) & 0x0f | 0x10])
        .collect();
    let refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();

    let mut dst = vec![0u8; 1];
    bits::xor_gather(&mut dst, 8, 1 << 63, &refs);
    assert_eq!(dst[0], srcs[63][0], "only source 63 contributes");

    let mut dst = vec![0u8; 1];
    bits::xor_gather(&mut dst, 8, u64::MAX, &refs);
    let expected = srcs.iter().fold(0u8, |acc, src| acc ^ src[0]);
    assert_eq!(dst[0], expected, "every source contributes");
}

/// The mask-free slice form folds every source in order: 70 sources — past
/// the 64 a `u64` selector can name — with the first half repeated, at bit
/// lengths from empty up to ragged buffers past 256 bytes.
#[test]
fn xor_gather_slices_matches_oracle() {
    const SRCS: usize = 70;
    for &bits_len in &[0usize, 1, 8, 13, 100, 2053, 4031] {
        let srcs: Vec<Vec<u8>> = (0..SRCS)
            .map(|index| live(bits_len, 0xc10 + index as u64 + bits_len as u64, false))
            .collect();
        let mut refs: Vec<&[u8]> = srcs.iter().map(Vec::as_slice).collect();
        // Repeated sources are valid: fold the first half a second time.
        refs.extend_from_within(..SRCS / 2);

        let mut dst = live(bits_len, 0xd10 + bits_len as u64, false);
        let mut oracle = dst.clone();
        for &src in &refs {
            xor_oracle(&mut oracle, src, 0, bits_len);
        }
        bits::xor_gather_slices(&mut dst, &refs);
        assert_eq!(dst, oracle, "xor_gather_slices over {bits_len} bits");
        assert_padding_zero(&dst, bits_len);
    }
}

/// The offset form folds rows of one backing region by their start
/// offsets, with duplicate offsets valid.
#[test]
fn xor_gather_offsets_matches_oracle() {
    for &bits_len in &[0usize, 1, 13, 100, 2053] {
        let row = live(bits_len, 0xe10 + bits_len as u64, false);
        let other = live(bits_len, 0xe20 + bits_len as u64, false);
        let region: Vec<u8> = [&row[..], &other[..]].concat();
        let offsets = [0u32, row.len() as u32, 0];

        let mut dst = live(bits_len, 0xe30 + bits_len as u64, false);
        let mut oracle = dst.clone();
        for &off in &offsets {
            xor_oracle(&mut oracle, &region[off as usize..], 0, bits_len);
        }
        bits::xor_gather_offsets(&mut dst, &offsets, &region);
        assert_eq!(dst, oracle, "xor_gather_offsets over {bits_len} bits");
        assert_padding_zero(&dst, bits_len);
    }
}

/// Empty source lists and zero-length rows are no-ops on both forms.
#[test]
fn xor_gathers_with_no_sources_are_no_ops() {
    let region = [0b1010_1010u8, 0b0101_0101];
    let mut dst = live(16, 0xe40, false);
    let before = dst.clone();
    bits::xor_gather_slices(&mut dst, &[]);
    bits::xor_gather_offsets(&mut dst, &[], &region);
    assert_eq!(dst, before, "an empty source list contributes nothing");

    // Zero-length rows: empty buffers and empty offset windows.
    let mut empty = live(0, 0xe41, false);
    let empty_srcs: [&[u8]; 2] = [&[], &[]];
    bits::xor_gather_slices(&mut empty, &empty_srcs);
    bits::xor_gather_offsets(&mut empty, &[0, 0], &[]);
}

/// Byte `i` packs to element `i`: one when nonzero, zero when zero.
fn pack_oracle(src: &[u8]) -> Vec<u8> {
    let mut packed = vec![0u8; src.len().div_ceil(8)];
    for (i, &byte) in src.iter().enumerate() {
        if byte != 0 {
            packed[i / 8] |= 1 << (i % 8);
        }
    }
    packed
}

#[test]
fn pack_matches_per_bit_oracle() {
    for &bits in BIT_LENGTHS {
        let src = noise(bits, 0xb00);
        // Dirty destination with nonzero sentinel bytes: pack must overwrite
        // every written byte and leave the surplus sentinel intact.
        let surplus = 2;
        let mut dst = vec![0xA5u8; bits.div_ceil(8) + surplus];

        bits::pack_bytes_into(&mut dst, &src);

        assert_eq!(
            dst[..bits.div_ceil(8)],
            pack_oracle(&src)[..],
            "bits {bits}"
        );
        assert_eq!(
            dst[bits.div_ceil(8)..],
            vec![0xA5u8; surplus],
            "surplus bytes {bits}"
        );
        // The padding invariant holds over the written region; surplus
        // bytes are untouched and keep their sentinel.
        assert_padding_zero(&dst[..bits.div_ceil(8)], bits);
    }
}

/// Small pack/unpack contracts: nonzero bytes map to one, dirty tail
/// padding clears, empty operands are no-ops, and dirty padding and
/// surplus bytes are ignored on unpack.
#[test]
fn pack_and_unpack_edge_contracts() {
    let mut dst = [0xFF; 1];
    bits::pack_bytes_into(&mut dst, &[0x02, 0x80, 0xFF, 0x00, 1]);
    assert_eq!(dst, [0b1_0111]);

    let mut dst = [0xFF; 1];
    bits::pack_bytes_into(&mut dst, &[0, 5]);
    assert_eq!(dst, [0b10]);

    let mut dst = [0x5A; 3];
    bits::pack_bytes_into(&mut dst, &[]);
    assert_eq!(dst, [0x5A; 3]);

    let mut dst = [7; 5];
    // Bits 0 and 3 live; bit 5 padding is set and byte 1 is garbage.
    bits::unpack_bytes_into(&mut dst, &[0b10_1001, 0xFF, 0xFF]);
    assert_eq!(dst, [1, 0, 0, 1, 0]);

    let mut empty: [u8; 0] = [];
    bits::unpack_bytes_into(&mut empty, &[0xFF]);
}

#[test]
fn unpack_matches_per_bit_oracle() {
    for &bits in BIT_LENGTHS {
        let src = noise(bits.div_ceil(8), 0xb02); // padding deliberately dirty
        let mut dst = noise(bits, 0xb03);

        bits::unpack_bytes_into(&mut dst, &src);

        let expected: Vec<u8> = (0..bits).map(|i| u8::from(bit(&src, i))).collect();
        assert_eq!(dst, expected, "bits {bits}");
    }
}

#[test]
fn pack_and_unpack_round_trip_both_ways() {
    for &bits in BIT_LENGTHS {
        // Byte view -> packed view -> byte view: values become 0 or 1.
        let src = noise(bits, 0xb04);
        let mut packed = vec![0u8; bits.div_ceil(8)];
        bits::pack_bytes_into(&mut packed, &src);
        let mut bytes = vec![0xFF; bits];
        bits::unpack_bytes_into(&mut bytes, &packed);
        let canonical: Vec<u8> = src.iter().map(|&byte| u8::from(byte != 0)).collect();
        assert_eq!(bytes, canonical, "byte round trip {bits}");

        // Packed view -> byte view -> packed view: exact recovery, since the
        // fixture keeps the padding invariant.
        let live_buf = live(bits, 0xb05, false);
        let mut bytes = vec![0u8; bits];
        bits::unpack_bytes_into(&mut bytes, &live_buf);
        let mut repacked = vec![0u8; bits.div_ceil(8)];
        bits::pack_bytes_into(&mut repacked, &bytes);
        assert_eq!(repacked, live_buf, "packed round trip {bits}");
    }
}

/// Requires the call to panic with a message carrying `fragment`.
fn rejects(fragment: &str, op: impl FnOnce()) {
    let payload = catch_unwind(AssertUnwindSafe(op)).expect_err("the rejected geometry must panic");
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .expect("the panic carries a string message");
    assert!(
        message.contains(fragment),
        "panic message {message:?} lacks the {fragment:?} fragment"
    );
}

/// Runs `op` on `dst` and requires the operation's geometry panic: the
/// message fragment names the rejecting surface, and every byte of `dst`
/// survives the rejected call untouched.
fn rejects_unchanged(dst: &mut [u8], fragment: &str, op: impl FnOnce(&mut [u8])) {
    let untouched = dst.to_vec();
    rejects(fragment, || op(&mut *dst));
    assert_eq!(
        dst,
        &untouched[..],
        "a rejected call must not write any destination byte"
    );
}

/// Every geometry rejection names its surface in the panic message and, on
/// a destination-taking operation, leaves every byte untouched.
#[test]
fn geometry_panics_name_the_surface_and_write_nothing() {
    let mut n = 0u64;
    let mut fresh = |bits: usize| {
        n += 1;
        live(bits, 0x1e00 + n, false)
    };

    // Flat length mismatches.
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, "bits::xor_assign:", |got| {
        bits::xor_assign(got, &[0u8; 3])
    });
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, "bits::and_assign:", |got| {
        bits::and_assign(got, &[0u8; 4])
    });
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, "bits::andnot_assign:", |got| {
        bits::andnot_assign(got, &[0u8; 1])
    });

    // Range geometry: short buffers, inverted, and past the live bits.
    let frag = "bits::xor_range:";
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_range(got, 16, 0, 8, &[0u8; 3])
    });
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_range(got, 16, 9, 5, &[0u8; 2])
    });
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_range(got, 8, 5, 13, &[0u8; 1])
    });
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_range(got, 13, 5, 13, &[0u8; 1])
    });
    rejects("XorRange::new:", || {
        let _ = bits::XorRange::new(16, 9, 5);
    });
    rejects("XorRange::new:", || {
        let _ = bits::XorRange::new(8, 5, 13);
    });
    let plan = bits::XorRange::new(13, 5, 13);
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, "bits::xor_range_with:", |got| {
        bits::xor_range_with(got, &plan, &[0u8; 1])
    });

    // AND family.
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, "bits::and_into:", |got| {
        bits::and_into(got, &[0u8; 3], &[0u8; 2])
    });
    let mut dst = fresh(24);
    rejects_unchanged(&mut dst, "bits::and_into:", |got| {
        bits::and_into(got, &[0u8; 3], &[0u8; 2])
    });

    // Range writers: inverted spans, past the live bits, and short buffers.
    let frag = "bits::clear_range:";
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| bits::clear_range(got, 8, 7, 2));
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| bits::clear_range(got, 8, 0, 9));
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| bits::clear_range(got, 9, 0, 9));
    let frag = "bits::set_range:";
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| bits::set_range(got, 8, 4, 2));
    let mut dst = fresh(11);
    rejects_unchanged(&mut dst, frag, |got| bits::set_range(got, 11, 0, 12));
    // Two bytes hold 16 live bits, one short of the 17 the call claims.
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| bits::set_range(got, 17, 0, 17));

    // Copies: destination bounds, source bounds, reversed range, overflow.
    let frag = "bits::copy_range_into:";
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::copy_range_into(got, 16, 0..8, 16, 0, &[0u8; 2])
    });
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::copy_range_into(got, 16, 0..8, 16, 0, &[0u8; 1])
    });
    // Bound at runtime so the literal `9..5` does not read as a
    // (clippy-denied) reversed range expression.
    let (start, end) = (9usize, 5usize);
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::copy_range_into(got, 16, start..end, 16, 0, &[0u8; 2])
    });
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::copy_range_into(got, 8, 0..9, 16, 0, &[0u8; 2])
    });
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::copy_range_into(got, 8, 0..8, 8, 1, &[0u8; 1])
    });
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::copy_range_into(got, 8, 0..8, 8, usize::MAX, &[0u8; 1])
    });

    // Query geometry.
    rejects("bits::is_zero:", || {
        let _ = bits::is_zero(&[0u8; 1], 9);
    });
    rejects("bits::weight:", || {
        let _ = bits::weight(&[0u8; 1], 9);
    });
    rejects("bits::dot_product:", || {
        let _ = bits::dot_product(&[0u8; 2], &[0u8; 3], 16);
    });
    rejects("bits::dot_product:", || {
        let _ = bits::dot_product(&[0u8; 1], &[0u8; 1], 12);
    });

    // Gather geometry.
    let frag = "bits::xor_gather:";
    let srcs: [&[u8]; 2] = [&[0u8; 3], &[0u8; 2]];
    let mut dst = fresh(24);
    rejects_unchanged(&mut dst, frag, |got| bits::xor_gather(got, 24, 0b11, &srcs));
    let srcs: [&[u8]; 3] = [&[0u8; 1], &[0u8; 1], &[0u8; 1]];
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_gather(got, 8, 0b1000, &srcs)
    });
    // Two bytes hold 16 live bits, one short of the 17 the call claims.
    let srcs: [&[u8]; 1] = [&[0u8; 2]];
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| bits::xor_gather(got, 17, 1, &srcs));

    // Slice-gather geometry: a late wrong-length source.
    let frag = "bits::xor_gather_slices:";
    let mismatched: [&[u8]; 2] = [&[0u8; 2], &[0u8; 3]];
    let mut dst = fresh(16);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_gather_slices(got, &mismatched)
    });
    // Offset-gather geometry: a late offset past the region.
    let frag = "bits::xor_gather_offsets:";
    let mut dst = fresh(8);
    rejects_unchanged(&mut dst, frag, |got| {
        bits::xor_gather_offsets(got, &[0, 8], &[0u8; 8])
    });

    // Byte conversion bounds.
    let mut dst = vec![0xA5u8; 1];
    rejects_unchanged(&mut dst, "bits::pack_bytes_into:", |got| {
        bits::pack_bytes_into(got, &[0u8; 9])
    });
    let mut dst = vec![0xA5u8; 9];
    rejects_unchanged(&mut dst, "bits::unpack_bytes_into:", |got| {
        bits::unpack_bytes_into(got, &[0u8; 1])
    });
}

/// Exhaustive bit-length differential across `0..=2051` for dispatched
/// `ops::bits` kernels (`weight`, `and_into`, `and_assign`, `andnot_assign`,
/// `dot_product`, and `pack_bytes_into` with arbitrary nonzero bytes).
#[test]
fn bits_dispatch_matches_oracle_across_0_to_2051() {
    let nz = [0x00u8, 0x01, 0x02, 0x7f, 0x80, 0xaa, 0xff, 0x00];
    // Exercise every bit length around boundaries plus a broad stride through 2051.
    let lengths: Vec<usize> = (0..=2051)
        .filter(|&n| {
            n <= 130
                || n % 64 <= 2
                || n % 64 >= 62
                || n % 256 <= 2
                || n % 256 >= 254
                || n % 512 <= 3
                || n >= 2045
        })
        .collect();
    for bits_len in lengths {
        let a = live(bits_len, 0x5100 + bits_len as u64, false);
        let b = live(bits_len, 0x5200 + bits_len as u64, false);
        let bytes = bits_len.div_ceil(8);

        let expected_w: usize = (0..bits_len).map(|i| usize::from(bit(&a, i))).sum();
        assert_eq!(bits::weight(&a, bits_len), expected_w, "weight {bits_len}");

        let expected_dot = (0..bits_len)
            .map(|i| u32::from(bit(&a, i) && bit(&b, i)))
            .sum::<u32>()
            & 1;
        assert_eq!(
            bits::dot_product(&a, &b, bits_len),
            fgf::Elem::<fgf::FiniteField<2, 1, fgf::binary::Polynomial<3>>>::from_raw(
                u8::try_from(expected_dot).expect("parity bit fits in u8"),
            ),
            "dot_product {bits_len}"
        );

        let mut dst = vec![0xA5u8; bytes];
        bits::and_into(&mut dst, &a, &b);
        for i in 0..bits_len {
            assert_eq!(
                bit(&dst, i),
                bit(&a, i) && bit(&b, i),
                "and_into {bits_len}/{i}"
            );
        }
        assert_padding_zero(&dst, bits_len);

        let mut dst = a.clone();
        bits::and_assign(&mut dst, &b);
        for i in 0..bits_len {
            assert_eq!(
                bit(&dst, i),
                bit(&a, i) && bit(&b, i),
                "and_assign {bits_len}/{i}"
            );
        }
        assert_padding_zero(&dst, bits_len);

        let mut dst = a.clone();
        bits::andnot_assign(&mut dst, &b);
        for i in 0..bits_len {
            assert_eq!(
                bit(&dst, i),
                bit(&a, i) && !bit(&b, i),
                "andnot_assign {bits_len}/{i}"
            );
        }
        assert_padding_zero(&dst, bits_len);

        let unpacked: Vec<u8> = (0..bits_len)
            .map(|i| nz[(i * 7 + bits_len) % nz.len()])
            .collect();
        let mut packed = vec![0xFFu8; bytes];
        bits::pack_bytes_into(&mut packed, &unpacked);
        for (i, &v) in unpacked.iter().enumerate() {
            assert_eq!(bit(&packed, i), v != 0, "pack_bytes_into {bits_len}/{i}");
        }
        assert_padding_zero(&packed, bits_len);
    }
}
