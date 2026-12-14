//! The public vector operation surface.
//!
//! Most entries are generic over [`FieldBuffer`](crate::FieldBuffer) alone;
//! the `butterfly_additive_*` pair additionally requires
//! [`BinaryField`](crate::binary::BinaryField), because its steps are
//! characteristic-two crosses. Buffers are plain `&[u8]` holding packed
//! elements in the stable
//! little-endian byte form [`FieldBuffer`](crate::FieldBuffer) defines, so
//! canonically encoded payloads need no repacking. The process backend
//! selects how each operation runs; results are identical on every backend.
//!
//! The `batch_invert_*_scratch` forms are the one exception to the
//! `FieldBuffer` bound: they are generic over [`Field`](crate::Field) and
//! operate on [`Elem`](crate::Elem) slices for callers that hold decoded
//! values.
//!
//! Once the process backend is resolved, no operation here allocates except
//! `pack_to_vec`, `unpack_to_vec`, `CoeffMatrix::to_source_major`, and the
//! constructors, `clone`, and capacity-growing `refill` of `CoeffVec` and
//! `CoeffMatrix`, all of which require `alloc`. The first backend resolution
//! in a process may allocate while it reads the `SIMD_BACKEND` override.
//!
//! `mul_add` is the fused `dst += coeff * src` (an AXPY; XOR in
//! characteristic two). `_scatter` fans one source out to many rows,
//! `_gather` folds many sources into one row, and `_matrix` does
//! many-to-many. The gather family also carries unit-coefficient forms —
//! `add_gather`, `sub_gather`, `add_gather_offsets`, and
//! `sub_gather_offsets` — which fold sources without staging a coefficient
//! per source; in characteristic two addition and subtraction are both
//! XOR.
//! These three shapes cover systematic encoding, symbol reconstruction,
//! and erasure decoding respectively. The `butterfly_additive_*` pair
//! rewrites two lanes in place around one coefficient — the radix-2
//! step of an additive transform over a characteristic-two field.
//!
//! The `_scatter_rows` shapes fan one source out to independent borrowed
//! destination rows without staging; the `mul_sub_*` family subtracts the
//! weighted fold instead of accumulating it, coinciding with the additive
//! forms in characteristic two.
//!
//! # Examples
//!
//! Each `mul_*` call resolves its coefficient into the form the host backend
//! wants. Across many short buffers with the same coefficient, [`Coeff`]
//! hoists that preparation out of the loop:
//!
//! ```
//! use fgf::{Elem, FiniteField, binary::Rijndael16, extension::Extension, ops};
//! type F = FiniteField<2, 16, Extension<Rijndael16, 2>>;
//! let coeff = ops::Coeff::<F>::new(Elem::<F>::from_raw(0x0108));
//! let src = [0u8; 64];
//! for _ in 0..3 {
//!     let mut symbol = [0u8; 64];
//!     ops::mul_add_with(&mut symbol, &coeff, &src);   // prepared once
//! }
//! ```
//!
//! # Preconditions
//!
//! Buffer lengths must be whole multiples of `F::BYTES`, paired buffers must
//! be equal in length, and `dst`/`src` must not alias. Length constraints are
//! checked and violations panic; Rust's borrowing rules enforce disjointness.
//!
//! # Totality and canonicalization
//!
//! The packed operations over the prime fields
//! ([`Mersenne31`](crate::prime::Mersenne31), [`Goldilocks`](crate::prime::Goldilocks),
//! [`QuadMersenne31`](crate::extension::QuadMersenne31), and the generic
//! residue rows `FiniteField<P, 1, Residue>`)
//! accept every lane bit pattern a decode accepts and
//! produce canonical lanes on output — accumulation, in-place, and tails
//! included — with three byte-preserving exceptions, each of which keeps
//! noncanonical lane bytes instead of canonicalizing them: a zero
//! coefficient leaves the destination untouched in accumulation; a unit
//! coefficient copies the source bytes unchanged in overwrite; and a unit
//! coefficient leaves the destination untouched in place. A zero
//! coefficient in overwrite writes canonical zero lanes, and a unit
//! coefficient in accumulation adds the source and canonicalizes like any
//! other accumulation. That is the invariant a codec maintains
//! over its buffers, and it is what these kernels preserve. Scalar element
//! arithmetic shares the same totality: the [`FieldElem`](crate::FieldElem) operations accept
//! any raw lane value and always reduce canonically.
//! The butterfly stage keeps the totality with no byte-preserving
//! exception at all: every written lane is canonical, zero and unit
//! twiddles included, because its outputs are consumed as encoded values
//! by the next stage rather than as preserved payload.
//!
//! [`is_zero`] and [`is_equal`] compare packed rows by decoded value rather
//! than by their bytes. [`canonicalize_assign`] normalizes a row in place and
//! [`canonicalize_into`] writes the canonical encoding of one row into
//! another, both without element scratch, for uses such as serialization.

mod butterfly;
mod coefficient;
mod dot;
mod gather;
mod geometry;
mod matrix;
mod packing;
mod recip;
mod scatter;
mod single;

pub mod bits;

pub use butterfly::{
    butterfly_additive_forward_assign, butterfly_additive_forward_assign_with,
    butterfly_additive_inverse_assign, butterfly_additive_inverse_assign_with, butterfly_dit_stage,
};
pub use coefficient::{Coeff, PreparedCoefficient};
pub use dot::dot_product;
pub use gather::{
    add_gather, add_gather_offsets, mul_add_gather, mul_add_gather_offsets, mul_into_gather,
    mul_into_gather_offsets, mul_sub_gather, mul_sub_gather_offsets, sub_gather,
    sub_gather_offsets,
};
pub use matrix::{mul_add_matrix, mul_add_matrix_at, mul_into_matrix, mul_into_matrix_at};
pub use packing::{canonicalize_assign, canonicalize_into, is_equal, is_zero, pack, unpack};
pub use recip::{
    batch_invert_assign_scratch, batch_invert_into_scratch, div_elementwise_assign,
    div_elementwise_into, inv_assign, inv_into,
};
pub use scatter::{mul_add_scatter, mul_add_scatter_rows, mul_into_scatter};
pub use single::{
    add_assign, add_assign_rows, add_assign_scalar, horner_lanes_into, mul_add, mul_add_with,
    mul_assign, mul_assign_with, mul_elementwise_assign, mul_elementwise_into, mul_into,
    mul_into_with, mul_sub, mul_sub_with, sub_assign, sub_assign_rows, sub_assign_scalar, sub_into,
};

#[cfg(feature = "alloc")]
pub use butterfly::butterfly_dit_stage_with;
#[cfg(feature = "alloc")]
pub use coefficient::{CoeffMatrix, CoeffRef, CoeffVec, CoeffVecRef};
#[cfg(feature = "alloc")]
pub use gather::{
    mul_add_gather_offsets_with, mul_add_gather_with, mul_into_gather_with,
    mul_sub_gather_offsets_with, mul_sub_gather_with,
};
#[cfg(feature = "alloc")]
pub use matrix::{
    mul_add_matrix_at_with, mul_add_matrix_rows_with, mul_add_matrix_with, mul_into_matrix_at_with,
    mul_into_matrix_rows_with, mul_into_matrix_with,
};
#[cfg(feature = "alloc")]
pub use packing::{pack_to_vec, unpack_to_vec};
#[cfg(feature = "alloc")]
pub use scatter::{mul_add_scatter_rows_with, mul_add_scatter_with};

#[cfg(all(test, feature = "alloc"))]
mod tests;
