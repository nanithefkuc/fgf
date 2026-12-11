//! Single-source scatter over bit-packed buffers: XOR one source into many
//! destination rows or windows.

use crate::kernel::gf1;

/// `rows[j] ^= src` for every destination row: the systematic-parity shape
/// of bit-packed GF(2) accumulation.
///
/// The row-slice counterpart of [`xor_assign`](super::xor_assign) fanned out
/// over a pool of destinations: the borrow checker guarantees the rows are
/// pairwise disjoint, and no staging buffer is required. Every destination
/// must match `src` in length; the whole geometry is validated before any
/// destination byte changes.
///
/// An empty row set is a valid zero-work shape whatever `src` holds, and so
/// is a zero-length source against matching rows; the structural checks
/// still apply. XOR of zero padding stays zero, so no bit count is needed;
/// dirty padding stays dirty exactly as [`xor_assign`](super::xor_assign)
/// leaves it. `src` must not alias any destination.
///
/// # Panics
/// Panics if any destination differs in length from `src`.
///
/// ```
/// use fgf::ops::bits;
///
/// let src = [0b0000_1111u8];
/// let mut a = [0b1111_0000u8];
/// let mut b = [0u8];
/// bits::xor_scatter_rows(&mut [&mut a, &mut b], &src);
/// assert_eq!([a[0], b[0]], [0b1111_1111, 0b0000_1111]);
/// ```
pub fn xor_scatter_rows(rows: &mut [&mut [u8]], src: &[u8]) {
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row.len(),
            src.len(),
            "bits::xor_scatter_rows: destination {index} is {} bytes but src is {} bytes",
            row.len(),
            src.len(),
        );
    }
    if rows.is_empty() || src.is_empty() {
        return;
    }
    for row in rows.iter_mut() {
        gf1::xor(row, src);
    }
}

/// `rows[offsets[i]..][..src.len()] ^= src` for pairwise-disjoint, in-bounds
/// byte windows of one buffer.
///
/// The offset-addressed scatter: destinations are windows of a single packed
/// row addressed by their start offsets, so a caller updates scattered slots
/// of one buffer without staging slices. The windows must be pairwise
/// disjoint and fully inside `rows`; disjointness is checked here, before
/// dispatch, because the kernel writes each window through the shared
/// buffer. Repeated offsets overlap and are rejected for any nonzero source.
///
/// XOR of zero padding stays zero, so no bit count is needed; dirty padding
/// stays dirty. `src` must not alias `rows`.
///
/// # Panics
/// Panics if any window plus `src.len()` falls outside `rows` (checked with
/// overflow-safe arithmetic) or if any two windows overlap. Every window is
/// validated before any destination byte is written.
///
/// ```
/// use fgf::ops::bits;
///
/// let mut rows = [0xAAu8, 0x00, 0xBB];
/// bits::xor_scatter_at(&mut rows, &[0, 2], &[0b0000_0011]);
/// assert_eq!(rows, [0xA9, 0x00, 0xB8]);
/// ```
pub fn xor_scatter_at(rows: &mut [u8], offsets: &[u32], src: &[u8]) {
    let live = src.len();
    for (index, &start) in offsets.iter().enumerate() {
        let start = start as usize;
        let end = start
            .checked_add(live)
            .expect("bits::xor_scatter_at: offset + length overflows");
        assert!(
            end <= rows.len(),
            "bits::xor_scatter_at: window {index} spans {start}..{end} but rows is {} bytes",
            rows.len(),
        );
    }
    // Pairwise disjointness. O(r^2) in the window count, allocation-free,
    // and paid per call like the `_at` matrix geometry checks; overlap is a
    // caller error the kernel cannot tolerate.
    for (a, &sa) in offsets.iter().enumerate() {
        for &sb in &offsets[a + 1..] {
            let (lo, hi) = if sa <= sb { (sa, sb) } else { (sb, sa) };
            assert!(
                (hi - lo) as usize >= live,
                "bits::xor_scatter_at: windows at {sa} and {sb} overlap for {live}-byte sources",
            );
        }
    }
    if offsets.is_empty() || live == 0 {
        return;
    }
    for &start in offsets {
        gf1::xor(&mut rows[start as usize..start as usize + live], src);
    }
}
