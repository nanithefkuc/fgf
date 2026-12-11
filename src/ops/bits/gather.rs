//! Subset-XOR combination over a dense row set.

use super::geometry::check_holds;
use crate::kernel::gf1;

/// `dst ^= srcs[i]` for every set bit `i` of `selector`: the combination
/// step of subset-XOR over a dense row set.
///
/// An empty selector is a no-op. `dst` must not alias any source.
///
/// # Panics
/// Panics if any source differs in length from `dst`, if `selector` names a
/// source at or beyond `srcs.len()`, or if `dst` is shorter than
/// [`bytes_for`](super::bytes_for)`(bits)`.
pub fn xor_gather(dst: &mut [u8], bits: usize, selector: u64, srcs: &[&[u8]]) {
    check_holds("bits::xor_gather", "dst", dst.len(), bits);
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            dst.len(),
            "bits::xor_gather: source {index} is {} bytes but dst is {} bytes",
            src.len(),
            dst.len()
        );
    }
    if srcs.len() < 64 {
        let excess = selector >> srcs.len();
        let count = srcs.len();
        assert!(
            excess == 0,
            "bits::xor_gather: selector names source {} but only {count} sources exist",
            count + excess.trailing_zeros() as usize
        );
    }
    gf1::xor_gather(dst, srcs, selector);
}

/// `dst ^= sum(region[off..off + dst.len()])` — XOR gather over
/// offset-addressed rows of one backing region.
///
/// The bit-packed counterpart of [`add_gather_offsets`](crate::ops::add_gather_offsets):
/// GF(2) addition is byte XOR at every element width, so the fold is a
/// pure XOR of the addressed rows and the sources are rows of one buffer
/// addressed by their start offsets. The result equals one
/// [`xor_assign`](super::xor_assign) per offset, in offset order. Repeated
/// offsets are valid and there is no cap on the offset count; an empty
/// offset list is a no-op. No bit count is needed: XOR of the whole buffer
/// leaves zero padding zero.
/// The `_offsets` in the name: the *sources* are the offset-addressed rows
/// of one backing region; the destination is the single row that comes
/// first.
///
/// # Panics
/// Panics if any offset plus `dst.len()` falls outside `region`. Every
/// offset is checked, with overflow-safe arithmetic, before any
/// destination byte is written. `region` and `dst` borrow disjoint memory
/// by construction, as with every two-slice operation in this crate.
///
/// ```
/// use fgf::ops::bits;
///
/// // Two rows in one backing region, folded by their start offsets.
/// let region = [0b0000_0111u8, 0b0001_1001];
/// let mut dst = [0b0010_1010u8];
/// bits::xor_gather_offsets(&mut dst, &[0, 1], &region);
/// assert_eq!(dst, [0b0011_0100]);
/// ```
pub fn xor_gather_offsets(dst: &mut [u8], offsets: &[u32], region: &[u8]) {
    let live = dst.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("bits::xor_gather_offsets: offset + length overflows");
        assert!(
            end <= region.len(),
            "bits::xor_gather_offsets: offset {index} ({start}) + {live} exceeds region of {} bytes",
            region.len(),
        );
    }
    crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
}

/// `dst ^= sum(srcs[i])` — XOR gather over slice-addressed sources.
///
/// The mask-free counterpart of [`xor_gather`]: every supplied source
/// contributes, in order, with no selector and no bit count — whole-buffer
/// XOR, like [`xor_assign`](super::xor_assign), needs none. Repeated
/// sources are valid and there is no cap on the source count, past the 64
/// a `u64` selector can name; an empty source list is a no-op. `dst` must
/// not alias any source.
///
/// # Panics
/// Panics if any source differs in length from `dst`. Every length is
/// checked before any destination byte is written.
///
/// ```
/// use fgf::ops::bits;
///
/// // Every source contributes, in order; a repeated source is valid.
/// let a = [0b0000_0111u8];
/// let b = [0b0001_1001u8];
/// let mut dst = [0b0010_1010u8];
/// bits::xor_gather_slices(&mut dst, &[&a, &b, &a]);
/// assert_eq!(dst, [0b0011_0011]);
/// ```
pub fn xor_gather_slices(dst: &mut [u8], srcs: &[&[u8]]) {
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            dst.len(),
            "bits::xor_gather_slices: source {index} is {} bytes but dst is {} bytes",
            src.len(),
            dst.len()
        );
    }
    for &src in srcs {
        gf1::xor(dst, src);
    }
}
