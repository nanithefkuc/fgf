//! Launch 5.0 policy limits enforced at macro expansion time.
//!
//! `fgf`'s runtime structures accommodate up to 1024-bit primes and orders
//! below `2^4096`; the constants below cap `fgf::field!` at the highest
//! power-of-two widths calibrated for fast `opt-level = 0` macro expansion and
//! clean MSRV 1.93 `const` evaluation without `long_running_const_eval`.

use fgf_core::descriptor::{MAX_DEGREE, MAX_NODES};
use fgf_core::group::DEFAULT_FACTOR_WORK_BUDGET;

/// Maximum prime characteristic bit width permitted by `fgf::field!` at 5.0 launch.
///
/// Empirically calibrated on MSRV 1.93 (`opt-level = 0`, `#![deny(long_running_const_eval)]`):
/// primes up to 512 bits complete macro expansion plus full `const` validation, `Elem::inv()`,
/// and `Elem::const_pow(p - 1)` within ~1.3s without `long_running_const_eval`, whereas
/// 1024-bit full-order `const_pow(p - 1)` triggers `long_running_const_eval` on MSRV 1.93.
/// Structural limits in `fgf-core` and `fgf::__private` remain 1024 bits so 5.x raises stay additive.
pub(crate) const LAUNCH_MAX_PRIME_BITS: u32 = 512;

/// Maximum total field order bit width (`ORDER < 2^LAUNCH_MAX_ORDER_BITS`) permitted by `fgf::field!`.
pub(crate) const LAUNCH_MAX_ORDER_BITS: u32 = 4096;

/// Maximum total extension degree over the prime subfield (`<= 64`).
pub(crate) const LAUNCH_MAX_DEGREE: u32 = MAX_DEGREE;

/// Maximum tower descriptor node count (`<= 8`).
pub(crate) const LAUNCH_MAX_NODES: usize = MAX_NODES;

/// Maximum wheel-division iterations when factoring `ORDER - 1` implicitly for generator checks.
pub(crate) const GENERATOR_FACTOR_WORK_BUDGET: u64 = DEFAULT_FACTOR_WORK_BUDGET;
