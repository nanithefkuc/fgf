//! GF(2^32) tower kernels for `x86_64`.
//!
//! Shuffle masks and their AVX2 loader are shared with `gf64` and `fan_paar`.

mod gfni;

pub use gfni::{
    butterfly_assign_gfni, butterfly_rows_assign_gfni, mul_add_gfni, mul_assign_gfni, mul_into_gfni,
};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `PSHUFB` control exchanging adjacent bytes within every 2-byte lane.
pub(in crate::kernel::x86_64) const SWAP1: [u8; 32] = [
    1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13,
    12, 15, 14,
];

/// `PSHUFB` control exchanging the two GF(2^16) halves of every 4-byte element.
pub(in crate::kernel::x86_64) const SWAP2: [u8; 32] = [
    2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14,
    15, 12, 13,
];

/// `PSHUFB` control reversing every 4-byte element.
pub(in crate::kernel::x86_64) const REV4: [u8; 32] = [
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15,
    14, 13, 12,
];

/// Loads a 32-byte shuffle control vector.
#[archmage::rite(v3, import_intrinsics)]
pub(in crate::kernel::x86_64) fn load_mask(m: &[u8; 32]) -> __m256i {
    _mm256_loadu_si256(m)
}
