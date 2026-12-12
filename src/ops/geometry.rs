//! Shared buffer-geometry validation for the row operations.

use crate::field::FieldBuffer;
use crate::field::Validate;

/// Asserts a named operand holds a whole number of field elements.
///
/// The row's central const validation runs first, before the byte width is
/// read, so every operation sharing this check rejects an invalid row at
/// compile time whatever geometry its buffers hold.
#[inline]
pub(super) fn check_width<F: FieldBuffer>(name: &str, operand: &str, len: usize) {
    let () = Validate::<F>::OK;
    assert!(
        len.is_multiple_of(F::BYTES),
        "{name}: {operand} of {len} bytes is not a whole number of {} elements",
        F::NAME
    );
}

/// Asserts two named operand lengths agree, then checks the element width
/// of the left operand.
#[inline]
pub(super) fn check_pair<F: FieldBuffer>(
    name: &str,
    left_name: &str,
    left: usize,
    right_name: &str,
    right: usize,
) {
    assert_eq!(
        left, right,
        "{name}: {left_name} is {left} bytes but {right_name} is {right} bytes"
    );
    check_width::<F>(name, left_name, left);
}

/// Asserts named window starts into one buffer: every `start + row_len` fits
/// in bounds with overflow-safe arithmetic, and non-empty windows are
/// pairwise disjoint.
///
/// Field-independent: the byte-lane `_at` rows and the bit-packed scatter
/// windows share this validator, while each caller keeps its own element
/// width and alignment checks around it. Every start is checked before the
/// call site performs any write.
///
/// Overlap rejection is API policy, not a memory-safety requirement: the
/// destination is borrowed mutably, so overlapping writes would be sound
/// Rust; the check upholds the documented contract that each named row or
/// window receives exactly one contribution. Zero-length windows address
/// nothing and cannot overlap, so repeated starts are allowed there as long
/// as every start lies within the buffer; an empty start list is trivially
/// valid.
///
/// Strictly increasing starts cost one adjacent-gap comparison per pair
/// (O(r)); any other order falls back to all-pairs comparison (O(r²)).
#[inline]
pub(super) fn check_windows(name: &str, buffer_len: usize, row_len: usize, starts: &[usize]) {
    for (index, &start) in starts.iter().enumerate() {
        let end = start
            .checked_add(row_len)
            .unwrap_or_else(|| panic!("{name}: offset + length overflows"));
        assert!(
            end <= buffer_len,
            "{name}: window {index} spans {start}..{end} but the buffer holds {buffer_len} bytes",
        );
    }
    if row_len == 0 || starts.len() < 2 {
        // Zero-length windows write nothing and cannot overlap.
        return;
    }
    if is_strictly_increasing(starts) {
        for window in starts.windows(2) {
            assert!(
                window[1] - window[0] >= row_len,
                "{name}: windows at {} and {} overlap for {row_len}-byte windows",
                window[0],
                window[1],
            );
        }
    } else {
        for (a, &sa) in starts.iter().enumerate() {
            for &sb in &starts[a + 1..] {
                let (lo, hi) = if sa <= sb { (sa, sb) } else { (sb, sa) };
                assert!(
                    hi - lo >= row_len,
                    "{name}: windows at {sa} and {sb} overlap for {row_len}-byte windows",
                );
            }
        }
    }
}

/// Whether every step of the sequence strictly increases.
#[inline]
fn is_strictly_increasing(slice: &[usize]) -> bool {
    slice.windows(2).all(|w| w[0] < w[1])
}

#[cfg(test)]
mod tests {
    use super::check_windows;

    #[test]
    fn sorted_disjoint_windows_pass() {
        check_windows("t", 12, 4, &[0, 4, 8]);
        // The last window ends exactly at the buffer boundary.
        check_windows("t", 12, 4, &[8]);
    }

    #[test]
    fn unsorted_disjoint_windows_pass() {
        check_windows("t", 12, 4, &[8, 0, 4]);
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn sorted_overlap_is_rejected() {
        check_windows("t", 12, 4, &[0, 3, 8]);
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn unsorted_overlap_is_rejected() {
        check_windows("t", 12, 4, &[8, 2, 4]);
    }

    #[test]
    #[should_panic(expected = "spans")]
    fn late_window_out_of_bounds_is_rejected() {
        // 9 + 4 exceeds the 12-byte buffer; earlier windows are fine.
        check_windows("t", 12, 4, &[0, 4, 9]);
    }

    #[test]
    #[should_panic(expected = "overflows")]
    fn span_overflow_is_rejected() {
        check_windows("t", 12, 1, &[usize::MAX]);
    }

    #[test]
    fn zero_length_windows_tolerate_repeated_starts() {
        check_windows("t", 12, 0, &[3, 3, 0, 12]);
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn repeated_starts_are_rejected_for_nonempty_windows() {
        check_windows("t", 12, 1, &[3, 3]);
    }
}
