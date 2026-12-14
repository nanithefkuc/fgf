//! The public vector operation surface.
//!
//! Most entries are generic over [`FieldBuffer`](crate::FieldBuffer) alone;
//! the `butterfly_additive_*` operations additionally require
//! [`BinaryField`](crate::binary::BinaryField), because their steps are
//! characteristic-two crosses. Buffers are plain `&[u8]` holding packed
//! elements in the stable
//! little-endian byte form [`FieldBuffer`](crate::FieldBuffer) defines, so
//! canonically encoded payloads need no repacking. The process backend
//! selects how each operation runs; results are identical on every backend.
//!
//! [`inv_assign_scratch`] is the exception to the `FieldBuffer` bound: it is
//! generic over [`Field`](crate::Field) and operates on [`Elem`](crate::Elem)
//! slices for callers that hold decoded values (including
//! [`Gf1`](crate::binary::Gf1)).
//!
//! Once the process backend is resolved, no operation here allocates except
//! `pack_to_vec`, `unpack_to_vec`, `CoeffMatrix::to_source_major`, and the
//! constructors and `clone` of `CoeffVec` and `CoeffMatrix`, all of which
//! require `alloc`. The first backend resolution in a
//! process may allocate while it reads the `SIMD_BACKEND` override.
//!
//! `mul_add` is the fused `dst += coeff * src` (an AXPY; XOR in
//! characteristic two). `_scatter` fans one source out to many rows,
//! `_gather` folds many sources into one row, and `_matrix` does
//! many-to-many.
//! These three shapes cover systematic encoding, symbol reconstruction,
//! and erasure decoding respectively. The `butterfly_dit_*` and
//! `butterfly_dif_*` operations perform single-pass radix-2 multiplicative
//! butterflies, while `butterfly_additive_*` performs the radix-2 step of
//! an additive transform over a characteristic-two field.
//!
//! [`FieldSlice`] wraps a packed `&[u8]` / `&mut [u8]` buffer in an
//! element-indexed view supporting zero-allocation lazy expressions ([`Expr`],
//! [`Combination`]) and compound assignment (`+=`, `-=`, `*=`, `/=`) that lower
//! directly to the single-pass kernels here.
//!
//! # Examples
//!
//! Each `mul_*` call resolves its coefficient into the form the host backend
//! wants. Across many short buffers with the same coefficient, [`Coeff`]
//! hoists that preparation out of the loop:
//!
//! ```
//! use fgf::{Elem, binary::Rijndael32, ops};
//! let coeff = ops::Coeff::<Rijndael32>::new(Elem::<Rijndael32>::from_raw(0x0108));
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
//! checked before writing any destination bytes, and violations panic; Rust's
//! borrowing rules enforce disjointness.
//!
//! # Totality and canonicalization
//!
//! All ordinary `ops` functions accept every decodable input lane — including
//! prime-field lane words `>= CHARACTERISTIC` and nonzero high padding bits in
//! sub-word binary or bit-packed [`Gf1`](crate::binary::Gf1) component lanes —
//! and guarantee **value-exact** results on all decodable inputs and **canonical**
//! output lanes whenever inputs are canonical.
//!
//! Exact output bytes produced by ordinary `ops` functions from
//! **non-canonical** input lanes are unspecified (permitting unit- or
//! zero-coefficient shortcuts such as `mul_into(ONE)` or `mul_add(ZERO)`, as
//! well as future tuning of those shortcuts, without breaking compatibility).
//! Callers with explicit canonicalization or byte-preservation requirements
//! have dedicated operations:
//!
//! - **Guaranteed canonicalization:** use [`canonicalize_assign`],
//!   [`canonicalize_into`], or the `butterfly_*` operations, which write
//!   canonical output lanes on every accepted input (including zero and unit
//!   twiddles).
//! - **Exact byte preservation:** use plain slice copying
//!   (`dst.copy_from_slice(src)`) or [`FieldSlice::copy_from`].
//! - **Value comparison:** [`is_zero`], [`is_equal`], and [`FieldSlice`]'s
//!   `PartialEq` / `Eq` compare packed rows by decoded field value rather
//!   than by raw bytes.
//! - **Scalar arithmetic:** [`FieldElem`](crate::FieldElem) operations,
//!   [`FieldElem::from_raw`](crate::FieldElem::from_raw), and
//!   [`FieldBuffer::decode`](crate::FieldBuffer::decode) accept any raw lane
//!   and always normalize into canonical [`Elem<F>`](crate::Elem).

mod butterfly;
mod coefficient;
mod dot;
mod expr;
mod gather;
mod geometry;
mod matrix;
mod packing;
mod recip;
mod scatter;
mod single;
mod slice;

pub mod bits;

pub use butterfly::{
    butterfly_additive_forward_assign, butterfly_additive_forward_assign_with,
    butterfly_additive_inverse_assign, butterfly_additive_inverse_assign_with,
    butterfly_dif_assign, butterfly_dif_assign_rows, butterfly_dif_assign_with,
    butterfly_dit_assign, butterfly_dit_assign_rows, butterfly_dit_assign_with,
};
pub use coefficient::{Coeff, PreparedCoefficient};
pub use dot::dot_product;
pub use expr::{
    Combination, CombineWith, Difference, ElementwiseDiv, ElementwiseMul, Expr, NegSlice,
    PreparedScaled, Scaled,
};
pub use gather::{
    add_gather_offsets, mul_add_gather, mul_add_gather_offsets, mul_into_gather,
    mul_into_gather_offsets,
};
pub use matrix::{mul_add_matrix, mul_add_matrix_at, mul_into_matrix, mul_into_matrix_at};
pub use packing::{canonicalize_assign, canonicalize_into, is_equal, is_zero, pack, unpack};
pub use recip::{
    div_elementwise_assign, div_elementwise_into, inv_assign, inv_assign_scratch, inv_into,
};
pub use scatter::{mul_add_scatter, mul_into_scatter};
pub use single::{
    add_assign, add_assign_rows, add_assign_scalar, horner_lanes_into, mul_add, mul_add_with,
    mul_assign, mul_assign_with, mul_elementwise_assign, mul_elementwise_into, mul_into,
    mul_into_with, sub_assign, sub_assign_rows, sub_assign_scalar, sub_into,
};
pub use slice::{ChunksExact, ChunksExactMut, FieldSlice};

#[cfg(feature = "alloc")]
pub use butterfly::{butterfly_dif_assign_rows_with, butterfly_dit_assign_rows_with};
#[cfg(feature = "alloc")]
pub use coefficient::{CoeffMatrix, CoeffRef, CoeffVec, CoeffVecRef};
#[cfg(feature = "alloc")]
pub use gather::{mul_add_gather_with, mul_into_gather_with};
#[cfg(feature = "alloc")]
pub use matrix::{
    mul_add_matrix_at_with, mul_add_matrix_rows_with, mul_add_matrix_with, mul_into_matrix_at_with,
    mul_into_matrix_rows_with, mul_into_matrix_with,
};
#[cfg(feature = "alloc")]
pub use packing::{pack_to_vec, unpack_to_vec};
#[cfg(feature = "alloc")]
pub use scatter::mul_add_scatter_with;

#[cfg(all(test, feature = "alloc"))]
mod tests;

#[cfg(test)]
pub(super) mod test_fields {
    use crate::__private::{
        BinaryPolySpec, ComponentsStorage, DisplayKind, ExtensionSpec, fingerprint_binary_poly,
        fingerprint_extension,
    };
    use crate::binary::Polynomial;
    use crate::extension::Extension;
    use crate::field::Validate;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct AesSpec;

    impl BinaryPolySpec<u8> for AesSpec {
        const NAME: &'static str = "GF(2^8)/AES";
        const DEGREE: u32 = 8;
        const POLY: u128 = 0x11B;
        const GENERATOR: Option<u8> = Some(0x03);
        const DISPLAY: DisplayKind = DisplayKind::Standard;
        const FINGERPRINT: u128 = fingerprint_binary_poly(b"GF(2^8)/AES", 8, 0x11B, 8, Some(0x03));
    }

    pub(crate) type AesField = Polynomial<AesSpec, u8>;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct AesQuadSpec;

    impl ExtensionSpec<2> for AesQuadSpec {
        type Base = AesField;
        type Storage = ComponentsStorage;
        type Int = u16;
        const GROUP_ORDER: Self::Int = u16::MAX;
        const NAME: &'static str = "GF((2^8)^2)";
        const RELATION_WORDS: &'static [u64] = &[0x20, 1];
        const TWO_ADICITY: u32 = 0;
        const DISPLAY: DisplayKind = DisplayKind::Standard;
        const FINGERPRINT: u128 = {
            let desc = <AesField as crate::__private::FieldDesc>::DESC.append_extension(
                2,
                &[0x20, 1],
                crate::__private::StorageKind::Components,
                0,
            );
            fingerprint_extension(
                b"GF((2^8)^2)",
                &desc,
                2,
                16,
                crate::__private::StorageKind::Components,
                0,
                0,
                None,
                None,
            )
        };
    }

    pub(crate) type AesQuadField = Extension<AesQuadSpec, 2>;

    const _: () = {
        let () = Validate::<AesField>::OK;
        let () = Validate::<AesQuadField>::OK;
    };
}
