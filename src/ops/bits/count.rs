//! Population count and inner product over the live bits.

use super::geometry::{check_holds, check_pair};
use crate::binary::Gf1;
use crate::field::Elem;
use crate::kernel::gf1;

/// Hamming weight of the live bits `[0, bits)`.
///
/// Padding bits never count, even when the buffer holds more bytes than
/// [`bytes_for`](super::bytes_for)`(bits)`. The count is a `usize` and is exact for
/// every buffer length.
///
/// # Panics
/// Panics if `buf` is shorter than [`bytes_for`](super::bytes_for)`(bits)`.
#[must_use]
pub fn weight(buf: &[u8], bits: usize) -> usize {
    const SEGMENT_BITS: usize = (u32::MAX as usize / 8) * 8;
    check_holds("bits::weight", "buf", buf.len(), bits);
    // The shared kernel folds into `u32` accumulators, exact for any
    // segment whose set bits fit a `u32`. Split on byte-aligned segments
    // (the kernel is byte-indexed from the slice start) and sum in `usize`.
    let mut total = 0usize;
    let mut done = 0;
    while done < bits {
        let segment = (bits - done).min(SEGMENT_BITS);
        // Each segment carries at most SEGMENT_BITS ≤ u32::MAX set bits, so
        // the `u32` count widens to `usize` without loss on every target
        // this crate builds for (`u32 as usize` is total for the value).
        total += gf1::weight(&buf[done / 8..], segment) as usize;
        done += segment;
    }
    total
}

/// Whether every live bit in `[0, bits)` is zero.
///
/// Padding bits — the tail of the final partial byte and any bytes past
/// [`bytes_for`](super::bytes_for)`(bits)` — never affect the result.
///
/// # Panics
/// Panics if `buf` is shorter than [`bytes_for`](super::bytes_for)`(bits)`.
///
/// # Examples
///
/// ```
/// use fgf::ops::bits;
/// // Elements 2 and 5 are set: byte 0b0010_0100 with a dirty padding tail.
/// let mut a = [0b1010_0100];
/// assert!(!bits::is_zero(&a, 7));
/// bits::clear_range(&mut a, 7, 2, 3);
/// bits::clear_range(&mut a, 7, 5, 6);
/// assert!(bits::is_zero(&a, 7));
/// // The dirty padding tail and the surplus byte do not count.
/// let b = [0u8, 0xff];
/// assert!(bits::is_zero(&b, 8));
/// ```
#[must_use]
pub fn is_zero(buf: &[u8], bits: usize) -> bool {
    check_holds("bits::is_zero", "buf", buf.len(), bits);
    let full_bytes = bits / 8;
    let (words, rest) = buf[..full_bytes].as_chunks::<8>();
    for word in words {
        if u64::from_le_bytes(*word) != 0 {
            return false;
        }
    }
    if !rest.iter().all(|&byte| byte == 0) {
        return false;
    }
    let tail_bits = bits % 8;
    // `check_holds` guarantees a byte at `full_bytes` whenever `tail_bits > 0`.
    tail_bits == 0 || buf[full_bytes] & ((1u8 << tail_bits) - 1) == 0
}

/// The GF(2) inner product of two packed vectors: the parity of
/// `popcount(a & b)` over the live bits.
///
/// Returned as an [`Elem`] over GF(2) ([`Gf1`]); use
/// [`is_one`](crate::FieldElem::is_one) or equality with
/// [`FieldElem::ONE`](crate::FieldElem::ONE) to test it. Padding bits and
/// surplus bytes beyond `bits` contribute nothing.
///
/// # Panics
/// Panics if the slices differ in length or are shorter than
/// [`bytes_for`](super::bytes_for)`(bits)`.
///
/// # Examples
///
/// ```
/// use fgf::{Elem, FieldElem, binary::Gf1, ops::bits};
///
/// // Bits 0 and 2 are both set (even parity -> ZERO); bit 7 is dirty padding.
/// let a = [0b1000_0101u8];
/// let b = [0b1000_0111u8];
/// assert_eq!(bits::dot_product(&a, &b, 7), Elem::<Gf1>::ZERO);
///
/// // Over 3 bits where only bit 0 matches, parity is ONE.
/// assert!(bits::dot_product(&[0b0000_0001], &[0b0000_0101], 3).is_one());
/// ```
#[must_use]
pub fn dot_product(a: &[u8], b: &[u8], bits: usize) -> Elem<Gf1> {
    check_pair("bits::dot_product", "a", a.len(), "b", b.len());
    check_holds("bits::dot_product", "a", a.len(), bits);
    #[allow(clippy::cast_possible_truncation)] // parity is exactly 0 or 1
    Elem::<Gf1>::from_raw(gf1::parity(a, b, bits) as u8)
}
