//! Byte-per-bit conversion: byte vectors to and from bit-packed GF(2).
//!
//! The byte-per-element lane surface of [`crate::ops`] and the bit-packed
//! buffers here meet at these two functions. The mapping keeps every nonzero
//! byte as the one element and every zero byte as the zero element, in the
//! shared LSB-first layout: byte `i` of the byte view is element `i`, which
//! lives in bit `i % 8` of byte `i / 8` of the packed view.
//!
//! The two functions treat the bits past the live region differently.
//! `pack_bytes_into` writes whole bytes, so it clears the padding bits of
//! its final written byte; bytes of `dst` past that written region are
//! surplus it leaves untouched, whatever bits they hold. `unpack_bytes_into`
//! reads only the live bits and ignores dirty padding: bits at or past
//! `dst.len()` have no effect on its result.
//!
//! ```
//! use fgf::ops::bits;
//!
//! // Byte view to packed view: nonzero bytes become one elements.
//! let mut packed = [0xAA; 1];
//! bits::pack_bytes_into(&mut packed, &[0, 7, 0, 255]);
//! assert_eq!(packed, [0b1010]); // dirty padding bits cleared
//!
//! // Packed view to byte view: elements become exactly 0 or 1.
//! let mut bytes = [9; 4];
//! bits::unpack_bytes_into(&mut bytes, &[0b1010]);
//! assert_eq!(bytes, [0, 1, 0, 1]);
//! ```

use super::geometry::check_holds;
use crate::kernel::gf1;

/// Packs one byte per element into bit-packed GF(2) form: `dst = pack(src)`.
///
/// Element `i` of the packed view is one when `src[i]` is nonzero and zero
/// otherwise, stored LSB-first in bit `i % 8` of byte `i / 8`. The bit count
/// is `src.len()`. The padding bits of the final written byte
/// (`dst[src.len() / 8]` when `src.len()` is not a multiple of eight) are
/// cleared, so the padding invariant holds over the written region. Bytes of
/// `dst` past [`bytes_for`](super::bytes_for)`(src.len())` are untouched
/// surplus and may hold any bits. An empty `src` writes nothing.
///
/// The inverse is not [`unpack_bytes_into`]: packing loses the byte values,
/// keeping only zero versus nonzero.
///
/// # Panics
/// Panics if `dst` holds fewer than
/// [`bytes_for`](super::bytes_for)`(src.len())` bytes.
///
/// # Examples
/// ```
/// use fgf::ops::bits;
/// // Elements 0, 3, 5 set; the tail byte keeps bits 6 and 7 zero.
/// let mut dst = [0u8; 2];
/// bits::pack_bytes_into(&mut dst, &[0, 0, 0, 1, 0, 3]);
/// assert_eq!(dst, [0b10_1000, 0]);
/// ```
pub fn pack_bytes_into(dst: &mut [u8], src: &[u8]) {
    check_holds("bits::pack_bytes_into", "dst", dst.len(), src.len());
    gf1::pack(dst, src);
}

/// Unpacks bit-packed GF(2) into one byte per element: `dst = unpack(src)`.
///
/// Byte `i` of `dst` is `1` when element `i` is one and `0` otherwise, read
/// from bit `i % 8` of byte `i / 8` of `src`. The bit count is `dst.len()`.
/// Prior contents of `dst` are ignored. Bits of `src` at or past `dst.len()`
/// — padding and surplus bytes alike — have no effect on the result, so
/// dirty padding changes nothing. An empty `dst` writes nothing.
///
/// # Panics
/// Panics if `src` holds fewer than
/// [`bytes_for`](super::bytes_for)`(dst.len())` bytes.
///
/// # Examples
/// ```
/// use fgf::ops::bits;
/// // Elements 0 and 3 are one; bits 4..8 of the source are padding.
/// let mut dst = [9; 4];
/// bits::unpack_bytes_into(&mut dst, &[0b0001_1001, 0xFF]);
/// assert_eq!(dst, [1, 0, 0, 1]);
/// ```
pub fn unpack_bytes_into(dst: &mut [u8], src: &[u8]) {
    check_holds("bits::unpack_bytes_into", "src", src.len(), dst.len());
    gf1::unpack(dst, src);
}
