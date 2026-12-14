//! Fast, portable, and SIMD-accelerated finite-field arithmetic and bulk operations.
//!
//! **Security warning (Req 26):** All scalar field arithmetic, extension
//! arithmetic, map evaluation, and bulk [`ops`] kernels in `fgf` are
//! **variable-time** and **unsuitable for secret or cryptographic data** (such
//! as secret keys, nonces, or blinded witness scalars). Timing and cache side
//! channels are not mitigated.
//!
//! By library-wide convention across all fields and build configurations:
//! - `inv(0) == 0` and `x / 0 == 0` (total multiplicative inverse and division);
//! - `0^0 == 1`.

#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", feature = "sve2"),
    feature(stdarch_aarch64_sve)
)]
#![deny(unsafe_code)]
#![deny(missing_docs)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::wildcard_imports,
    clippy::inline_always,
    unknown_lints,
    clippy::chunks_exact_to_as_chunks
)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Crate-internal `field!` wrapper enabling shipped binary/GF(2) internal options.
#[allow(unused_macros)]
macro_rules! internal_field {
    ($($tt:tt)*) => {
        crate::__private::field_impl! { @internal @crate(crate) $($tt)* }
    };
}
#[allow(unused_imports)]
pub(crate) use internal_field;

#[path = "private.rs"]
#[doc(hidden)]
pub mod __private;
mod field;
mod int;
mod kernel;

pub mod binary;
pub mod extension;
pub mod maps;
pub mod ops;
pub mod prime;

#[cfg(feature = "internals")]
pub mod internals;

pub use crate::field::{
    Elem, Field, FieldBuffer, FieldElem, HasGenerator, HasTwoAdicRoot, RangeError,
};
pub use crate::int::{Integer, Nat};
pub use crate::kernel::{Backend, backend, backend_for};
pub use zlimb::Uint;

/// Declares one or more finite-field types using natural mathematical notation.
///
/// Validation (primality, polynomial irreducibility, tower structure,
/// generator order, and two-adic roots) runs natively during macro expansion;
/// invalid declarations fail cleanly with spanned compile errors before type
/// checking.
///
/// # Coordinate Systems (`normal` and `cantor` bases)
///
/// For [`binary::Normal`] (`basis = normal(E)`) and
/// [`binary::Cantor`] (`basis = cantor(SEED)`):
///
/// - **Basis seeds** (`normal(E)`, `cantor(SEED)`): `E` and `SEED` are
///   polynomial-basis coordinate words over the field's defining polynomial
///   `GF(2)[x]/(P(x))`.
/// - **`generator = ...`**: specified in polynomial-basis coordinate words
///   for `Normal`/`Cantor` fields (and polynomial leaf coordinates inside
///   extensions), converted at compile time to internal basis coordinates.
/// - **Extension `relation` coefficients** (`extension(Base, [c_0, ...])`):
///   each coefficient uses `Base`'s literal coordinate system (polynomial-basis
///   coordinate words when `Base` is `Normal` or `Cantor`).
/// - **`elem!` literals**: always take polynomial-basis coordinate words (see
///   [`elem!`]).
/// - **`Elem::from_raw` / `Elem::to_raw`** (and `FieldBuffer` lanes /
///   `to_index`): operate directly on the field's **own** basis coordinates
///   (normal coordinates for `Normal`, Cantor coordinates for `Cantor`), which
///   generally differ numerically from polynomial coordinates (e.g., in degree-8
///   normal basis, `Elem::ONE` has polynomial coordinate `0x01` (`elem!(N, 1)`)
///   while `Elem::ONE.to_raw()` is `0xff`).
///
/// # Security
///
/// **Variable-time / unsuitable for secret data:** Arithmetic, conversion,
/// map evaluation, and bulk [`ops`] kernels over every field declared by
/// `field!` execute in variable time without side-channel protections. Do not
/// use `fgf` fields for secret keys, nonces, or secret witness scalars.
///
/// # Examples
///
/// ```rust
/// fgf::field! {
///     /// A prime field and quadratic extension.
///     pub F17 = prime(17, generator = 3);
///     /// Quadratic extension `t^2 + 3 = 0` over `GF(17)`.
///     pub F17_2 = extension(F17, [3, 0]);
/// }
///
/// fn main() {
///     use fgf::{Elem, FieldElem};
///     let a = fgf::elem!(F17_2, [2, 5]);
///     assert_eq!(a * a.inv(), Elem::<F17_2>::ONE);
/// }
/// ```
#[macro_export]
macro_rules! field {
    ($($tt:tt)*) => {
        $crate::__private::field_impl! { @crate($crate) $($tt)* }
    };
}

/// Constructs a compile-time validated [`Elem<F>`] from a natural literal.
///
/// Literals are checked at compile time against the target field's modulus,
/// degree, basis, or tower structure (`-k` for prime negation, `0` as the
/// sole extension zero shorthand, and `[e_0, ..., e_{D-1}]` constant term first
/// for extensions).
///
/// For [`binary::Normal`] and
/// [`binary::Cantor`] fields (including when nested as
/// components inside an [`extension`] literal), integer
/// literals are interpreted as **polynomial-basis coordinate words** over the
/// underlying polynomial field `GF(2)[x]/(P(x))` and converted at compile time
/// to the field's internal basis coordinates (whereas `Elem::from_raw` and
/// `Elem::to_raw` read and write the field's own basis coordinates directly).
#[macro_export]
macro_rules! elem {
    ($field:ty, $($lit:tt)+) => {
        $crate::__private::elem_impl! { @crate($crate) ($field) $($lit)+ }
    };
}
