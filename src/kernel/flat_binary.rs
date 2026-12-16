//! Flat binary rows at degrees two through sixty-four.
//!
//! Every flat row outside degree eight shares one portable dispatch: the
//! row's raw word is the little-endian coordinate storage, so addition is
//! the field-independent byte XOR, and scaling decodes, multiplies, and
//! encodes through the field's own scalar arithmetic. Degree eight keeps
//! its own module because the split-nibble and GFNI strategies apply to its
//! one-byte lanes; degree one carries no byte buffer.
//!
//! # Backends
//!
//! These rows report [`Backend::Scalar`] for their multiplication strategy
//! and run the portable multiply bodies on every target. Addition, offset
//! gather, and scalar broadcast are shared byte kernels, so those may still
//! use a wider SIMD backend. The masked lanes of a padded degree decode
//! through [`FieldBuffer`](crate::FieldBuffer), so a lane's high padding bits
//! never reach the field's arithmetic.

use crate::field::binary::BinaryRepr;
use crate::field::dispatch::{KernelDispatch, RawDispatch};
use crate::field::{Elem, FieldBuffer, FiniteField};
use crate::kernel::{Backend, scalar};

/// Emit the portable dispatch of one flat degree.
macro_rules! flat_dispatch {
    ($n:literal) => {
        impl<R: BinaryRepr<$n>> KernelDispatch for FiniteField<2, $n, R> {
            type Prepared = Elem<Self>;

            fallback_defaults!(
                row: mul_into_gather, mul_into_matrix, mul_add_matrix_at, mul_into_matrix_at,
                mul_add_scatter_plan, mul_add_gather_plan, mul_into_gather_plan,
                mul_add_matrix_plan, mul_into_matrix_plan, mul_add_matrix_at_plan,
                mul_into_matrix_at_plan, add_assign_scalar, sub_assign_scalar,
                is_zero, is_equal, canonicalize_assign, butterfly_dit_stage,
                butterfly_dit_stage_with, dot_product,
            );

            #[inline]
            fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
                coeff
            }

            #[inline]
            fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
                *prepared
            }

            #[inline]
            fn backend(_proof: RawDispatch) -> Backend {
                Backend::Scalar
            }

            #[inline]
            fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::xor(dst, src);
            }

            #[inline]
            fn add_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::xor(dst, src);
            }

            #[inline]
            fn mul_add(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                scalar::mul_add::<Self>(dst, *coeff, src);
            }

            #[inline]
            fn mul_into(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                if coeff.is_zero() {
                    dst.fill(0);
                    return;
                }
                if coeff.is_one() {
                    dst.copy_from_slice(src);
                    return;
                }
                for (d, s) in dst
                    .chunks_exact_mut(Self::BYTES)
                    .zip(src.chunks_exact(Self::BYTES))
                {
                    Self::encode(d, Self::decode(s).mul(*coeff));
                }
            }

            #[inline]
            fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
                scalar::mul_assign::<Self>(dst, *coeff);
            }

            #[inline]
            fn mul_add_scatter(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &[Elem<Self>],
                src: &[u8],
            ) {
                scalar::mul_add_scatter::<Self>(rows, row_len, coeffs, src);
            }

            #[inline]
            fn mul_add_gather(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &[Elem<Self>],
                srcs: &[&[u8]],
            ) {
                scalar::mul_add_gather::<Self>(dst, coeffs, srcs);
            }

            #[inline]
            fn mul_add_matrix(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                nrows: usize,
                terms: &[(&[Elem<Self>], &[u8])],
            ) {
                scalar::mul_add_matrix::<Self>(rows, row_len, nrows, terms);
            }

            #[inline]
            fn mul_elementwise(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                scalar::mul_elementwise::<Self>(dst, a, b);
            }

            #[inline]
            fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                scalar::mul_elementwise_assign::<Self>(dst, src);
            }
        }
    };
}

flat_dispatch!(2);
flat_dispatch!(3);
flat_dispatch!(4);
flat_dispatch!(5);
flat_dispatch!(6);
flat_dispatch!(7);
flat_dispatch!(9);
flat_dispatch!(10);
flat_dispatch!(11);
flat_dispatch!(12);
flat_dispatch!(13);
flat_dispatch!(14);
flat_dispatch!(15);
flat_dispatch!(16);
flat_dispatch!(17);
flat_dispatch!(18);
flat_dispatch!(19);
flat_dispatch!(20);
flat_dispatch!(21);
flat_dispatch!(22);
flat_dispatch!(23);
flat_dispatch!(24);
flat_dispatch!(25);
flat_dispatch!(26);
flat_dispatch!(27);
flat_dispatch!(28);
flat_dispatch!(29);
flat_dispatch!(30);
flat_dispatch!(31);
flat_dispatch!(32);
flat_dispatch!(33);
flat_dispatch!(34);
flat_dispatch!(35);
flat_dispatch!(36);
flat_dispatch!(37);
flat_dispatch!(38);
flat_dispatch!(39);
flat_dispatch!(40);
flat_dispatch!(41);
flat_dispatch!(42);
flat_dispatch!(43);
flat_dispatch!(44);
flat_dispatch!(45);
flat_dispatch!(46);
flat_dispatch!(47);
flat_dispatch!(48);
flat_dispatch!(49);
flat_dispatch!(50);
flat_dispatch!(51);
flat_dispatch!(52);
flat_dispatch!(53);
flat_dispatch!(54);
flat_dispatch!(55);
flat_dispatch!(56);
flat_dispatch!(57);
flat_dispatch!(58);
flat_dispatch!(59);
flat_dispatch!(60);
flat_dispatch!(61);
flat_dispatch!(62);
flat_dispatch!(63);
flat_dispatch!(64);
