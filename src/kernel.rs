//! Vector kernels, arch-symmetric capability proofs, and backend selection.
//!
//! Process backend selection delegates exclusively to [`simdispatch::Selection`]
//! over compiled tiers and caches one [`Proof`](arch::Proof) capability token.
//! Per-field dispatch implements [`KernelDispatch`] via the specialized prime
//! engine ([`prime`]), flat binary engine ([`flat_binary`]), and portable
//! field-generic engine ([`fallback`]).

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
pub(crate) mod bytes;
pub(crate) mod extension;
pub(crate) mod fallback;
pub(crate) mod flat_binary;
pub(crate) mod gf1;
pub(crate) mod matrix_provider;
pub(crate) mod prime;
pub(crate) mod routing;
pub(crate) mod scalar;
pub(crate) mod tables;
#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm32;
#[cfg(target_arch = "x86_64")]
pub mod x86_64;

#[cfg(target_arch = "aarch64")]
use aarch64 as arch;
#[cfg(target_arch = "wasm32")]
use wasm32 as arch;
#[cfg(target_arch = "x86_64")]
use x86_64 as arch;

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
)))]
mod arch {
    #[allow(dead_code)]
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Proof {
        Scalar,
    }

    impl Proof {
        #[allow(dead_code)]
        pub(crate) const fn from_backend(_selected: simdispatch::Backend) -> Self {
            Self::Scalar
        }

        #[allow(dead_code)]
        pub(crate) const fn backend(self) -> simdispatch::Backend {
            simdispatch::Backend::Scalar
        }
    }
}

#[allow(unused_imports)]
pub(crate) use bytes::xor;
pub use simdispatch::Backend;

use crate::__private::{
    BinaryCantorSpec, BinaryNormalSpec, BinaryPolySpec, ExtensionSpec, PrimeSpec,
};
use crate::binary::{Cantor, Normal, Polynomial};
use crate::extension::Extension;
use crate::field::dispatch::{
    ButterflyDir, Coeffs, KernelDispatch, Matrix, Radix2Dir, RawDispatch, RowAddr,
};
use crate::field::{Elem, FieldBuffer, Validate};
use crate::prime::Prime;

#[cfg(feature = "simd")]
use simdispatch::Selection;

/// Compiled SIMD tiers advertised to `simdispatch::Selection`.
#[cfg(feature = "simd")]
const FGF_TIERS: &[Backend] = &[
    Backend::Scalar,
    #[cfg(target_arch = "x86_64")]
    Backend::V2,
    #[cfg(target_arch = "x86_64")]
    Backend::V3,
    #[cfg(target_arch = "x86_64")]
    Backend::V3GfniCrypto,
    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    Backend::V4x,
    #[cfg(target_arch = "aarch64")]
    Backend::Neon,
    #[cfg(target_arch = "aarch64")]
    Backend::NeonAes,
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    Backend::Sve2,
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    Backend::Sve2Aes,
];

#[cfg(feature = "simd")]
#[derive(Clone, Copy, Debug)]
struct ResolvedBackend {
    backend: Backend,
    proof: arch::Proof,
}

#[cfg(feature = "simd")]
fn resolved_backend() -> ResolvedBackend {
    static SELECTED: std::sync::OnceLock<ResolvedBackend> = std::sync::OnceLock::new();
    *SELECTED.get_or_init(|| {
        let selected = Selection::new("SIMD_BACKEND").supports(FGF_TIERS).resolve();
        let proof = arch::Proof::from_backend(selected);
        ResolvedBackend {
            backend: proof.backend(),
            proof,
        }
    })
}

/// Returns the cached architecture capability-token proof for the current process.
#[allow(dead_code)]
#[inline]
pub(crate) fn proof() -> arch::Proof {
    #[cfg(feature = "simd")]
    {
        resolved_backend().proof
    }
    #[cfg(not(feature = "simd"))]
    {
        arch::Proof::Scalar
    }
}

/// Returns the backend selected for the current process.
///
/// Respects the `SIMD_BACKEND` environment variable (downgrade-only) when
/// compiled with `simd` support; otherwise returns [`Backend::Scalar`].
#[must_use]
#[inline]
pub fn backend() -> Backend {
    #[cfg(feature = "simd")]
    {
        resolved_backend().backend
    }
    #[cfg(not(feature = "simd"))]
    {
        Backend::Scalar
    }
}

/// Returns the backend serving bulk [`ops`](crate::ops) operations for field `F`.
///
/// Validates `F` at compile time before reading its strategy summary.
#[inline]
#[must_use]
pub fn backend_for<F: FieldBuffer>() -> Backend {
    let () = Validate::<F>::OK;
    F::backend(RawDispatch)
}

macro_rules! impl_prime_kernel_dispatch {
    ($word:ty; $($generics:tt)+) => {
        impl<$($generics)+> KernelDispatch for Prime<S, $word>
        where
            S: PrimeSpec<$word>,
        {
            type Prepared = <$word as prime::PrimeWord>::Prepared;

            #[inline]
            fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
                <$word as prime::PrimeWord>::prepare::<S>(coeff.internal())
            }

            #[inline]
            fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
                Elem::from_internal(<$word as prime::PrimeWord>::prepared_coeff::<S>(prepared))
            }

            #[inline]
            fn backend(_proof: RawDispatch) -> Backend {
                <$word as prime::PrimeWord>::backend::<S>()
            }

            #[inline]
            fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                <$word as prime::PrimeWord>::add_assign::<S>(dst, src);
            }

            #[inline]
            fn add_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], _row_len: usize) {
                <$word as prime::PrimeWord>::add_assign::<S>(dst, src);
            }

            #[inline]
            fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                <$word as prime::PrimeWord>::sub_assign::<S>(dst, src);
            }

            #[inline]
            fn sub_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                <$word as prime::PrimeWord>::sub_into::<S>(dst, a, b);
            }

            #[inline]
            fn sub_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], _row_len: usize) {
                <$word as prime::PrimeWord>::sub_assign::<S>(dst, src);
            }

            #[inline]
            fn add_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                <$word as prime::PrimeWord>::add_gather_offsets::<S>(region, dst, offsets);
            }

            #[inline]
            fn add_scalar<const SUB: bool>(
                _proof: RawDispatch,
                dst: &mut [u8],
                value: &Self::Prepared,
            ) {
                <$word as prime::PrimeWord>::add_scalar::<S, SUB>(dst, value);
            }

            #[inline]
            fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
                <$word as prime::PrimeWord>::mul_assign::<S>(dst, coeff);
            }

            #[inline]
            fn mul_row<const ACC: bool>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                <$word as prime::PrimeWord>::mul_row::<S, ACC>(dst, coeff, src);
            }

            #[inline]
            fn scatter<const ACC: bool, C: Coeffs<Self>>(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &C,
                src: &[u8],
            ) {
                <$word as prime::PrimeWord>::scatter::<S, ACC, C>(rows, row_len, coeffs, src);
            }

            #[inline]
            fn gather<const ACC: bool, C: Coeffs<Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &C,
                srcs: &[&[u8]],
            ) {
                <$word as prime::PrimeWord>::gather::<S, ACC, C>(dst, coeffs, srcs);
            }

            #[inline]
            fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
                _proof: RawDispatch,
                dst: &mut [u8],
                row_len: usize,
                addr: &R,
                matrix: &M,
            ) {
                <$word as prime::PrimeWord>::matrix::<S, ACC, M, R>(dst, row_len, addr, matrix);
            }

            #[inline]
            fn matrix_rows_plan<const ACC: bool>(
                _proof: RawDispatch,
                dsts: &mut [&mut [u8]],
                coeffs: &[Self::Prepared],
                srcs: &[&[u8]],
            ) {
                <$word as prime::PrimeWord>::matrix_rows_plan::<S, ACC>(dsts, coeffs, srcs);
            }

            #[inline]
            fn horner_lanes_into(
                _proof: RawDispatch,
                dst: &mut [u8],
                points: &[u8],
                coeffs: &[u8],
            ) {
                fallback::horner_lanes_into::<Self>(dst, points, coeffs);
            }

            #[inline]
            fn mul_elementwise_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                <$word as prime::PrimeWord>::mul_elementwise_into::<S>(dst, a, b);
            }

            #[inline]
            fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                <$word as prime::PrimeWord>::mul_elementwise_assign::<S>(dst, src);
            }

            #[inline]
            fn butterfly_assign(
                _proof: RawDispatch,
                low: &mut [u8],
                high: &mut [u8],
                dir: ButterflyDir,
                twiddle: &Self::Prepared,
            ) {
                <$word as prime::PrimeWord>::butterfly_assign::<S>(low, high, dir, twiddle);
            }

            #[inline]
            fn butterfly_rows_assign<C: Coeffs<Self>>(
                _proof: RawDispatch,
                low: &mut [u8],
                high: &mut [u8],
                row_len: usize,
                dir: Radix2Dir,
                twiddles: &C,
            ) {
                <$word as prime::PrimeWord>::butterfly_rows_assign::<S, C>(
                    low, high, row_len, dir, twiddles,
                );
            }

            #[inline]
            fn is_zero(_proof: RawDispatch, row: &[u8]) -> bool {
                <$word as prime::PrimeWord>::is_zero::<S>(row)
            }

            #[inline]
            fn is_equal(_proof: RawDispatch, left: &[u8], right: &[u8]) -> bool {
                <$word as prime::PrimeWord>::is_equal::<S>(left, right)
            }

            #[inline]
            fn canonicalize_assign(_proof: RawDispatch, dst: &mut [u8]) {
                <$word as prime::PrimeWord>::canonicalize_assign::<S>(dst);
            }
        }
    };
}

impl_prime_kernel_dispatch!(u8; S);
impl_prime_kernel_dispatch!(u16; S);
impl_prime_kernel_dispatch!(u32; S);
impl_prime_kernel_dispatch!(u64; S);
impl_prime_kernel_dispatch!(zlimb::Uint<L>; S, const L: usize);

macro_rules! impl_flat_binary_kernel_dispatch {
    ($($impl_block:tt)+) => {
        impl $($impl_block)+ {
            type Prepared = <Self as flat_binary::FlatBinary>::Prepared;

            #[inline]
            fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
                <Self as flat_binary::FlatBinary>::prepare(coeff)
            }

            #[inline]
            fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
                <Self as flat_binary::FlatBinary>::prepared_coeff(prepared)
            }

            #[inline]
            fn backend(_proof: RawDispatch) -> Backend {
                <Self as flat_binary::FlatBinary>::backend()
            }

            #[inline]
            fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                <Self as flat_binary::FlatBinary>::add_assign(dst, src);
            }

            #[inline]
            fn add_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], _row_len: usize) {
                <Self as flat_binary::FlatBinary>::add_assign(dst, src);
            }

            #[inline]
            fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                <Self as flat_binary::FlatBinary>::add_assign(dst, src);
            }

            #[inline]
            fn sub_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                <Self as flat_binary::FlatBinary>::sub_into(dst, a, b);
            }

            #[inline]
            fn sub_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], _row_len: usize) {
                <Self as flat_binary::FlatBinary>::add_assign(dst, src);
            }

            #[inline]
            fn add_gather_offsets(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                <Self as flat_binary::FlatBinary>::add_gather_offsets(region, dst, offsets);
            }

            #[inline]
            fn add_scalar<const SUB: bool>(
                _proof: RawDispatch,
                dst: &mut [u8],
                value: &Self::Prepared,
            ) {
                <Self as flat_binary::FlatBinary>::add_scalar(dst, value);
            }

            #[inline]
            fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
                <Self as flat_binary::FlatBinary>::mul_assign(dst, coeff);
            }

            #[inline]
            fn mul_row<const ACC: bool>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Self::Prepared,
                src: &[u8],
            ) {
                <Self as flat_binary::FlatBinary>::mul_row::<ACC>(dst, coeff, src);
            }

            #[inline]
            fn scatter<const ACC: bool, C: Coeffs<Self>>(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &C,
                src: &[u8],
            ) {
                <Self as flat_binary::FlatBinary>::scatter::<ACC, C>(rows, row_len, coeffs, src);
            }

            #[inline]
            fn gather<const ACC: bool, C: Coeffs<Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &C,
                srcs: &[&[u8]],
            ) {
                <Self as flat_binary::FlatBinary>::gather::<ACC, C>(dst, coeffs, srcs);
            }

            #[inline]
            fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
                _proof: RawDispatch,
                dst: &mut [u8],
                row_len: usize,
                addr: &R,
                matrix: &M,
            ) {
                <Self as flat_binary::FlatBinary>::matrix::<ACC, M, R>(dst, row_len, addr, matrix);
            }

            #[inline]
            fn matrix_rows_plan<const ACC: bool>(
                _proof: RawDispatch,
                dsts: &mut [&mut [u8]],
                coeffs: &[Self::Prepared],
                srcs: &[&[u8]],
            ) {
                <Self as flat_binary::FlatBinary>::matrix_rows_plan::<ACC>(dsts, coeffs, srcs);
            }

            #[inline]
            fn horner_lanes_into(
                _proof: RawDispatch,
                dst: &mut [u8],
                points: &[u8],
                coeffs: &[u8],
            ) {
                <Self as flat_binary::FlatBinary>::horner_lanes_into(dst, points, coeffs);
            }

            #[inline]
            fn mul_elementwise_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
                <Self as flat_binary::FlatBinary>::mul_elementwise_into(dst, a, b);
            }

            #[inline]
            fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                <Self as flat_binary::FlatBinary>::mul_elementwise_assign(dst, src);
            }

            #[inline]
            fn butterfly_assign(
                _proof: RawDispatch,
                low: &mut [u8],
                high: &mut [u8],
                dir: ButterflyDir,
                twiddle: &Self::Prepared,
            ) {
                <Self as flat_binary::FlatBinary>::butterfly_assign(low, high, dir, twiddle);
            }

            #[inline]
            fn butterfly_rows_assign<C: Coeffs<Self>>(
                _proof: RawDispatch,
                low: &mut [u8],
                high: &mut [u8],
                row_len: usize,
                dir: Radix2Dir,
                twiddles: &C,
            ) {
                <Self as flat_binary::FlatBinary>::butterfly_rows_assign::<C>(
                    low, high, row_len, dir, twiddles,
                );
            }

            #[inline]
            fn is_zero(_proof: RawDispatch, row: &[u8]) -> bool {
                <Self as flat_binary::FlatBinary>::is_zero(row)
            }

            #[inline]
            fn is_equal(_proof: RawDispatch, left: &[u8], right: &[u8]) -> bool {
                <Self as flat_binary::FlatBinary>::is_equal(left, right)
            }

            #[inline]
            fn canonicalize_assign(_proof: RawDispatch, dst: &mut [u8]) {
                <Self as flat_binary::FlatBinary>::canonicalize_assign(dst);
            }
        }
    };
}

impl_flat_binary_kernel_dispatch!(
    <S> KernelDispatch for Polynomial<S, u8>
    where
        S: BinaryPolySpec<u8>
);

impl_flat_binary_kernel_dispatch!(
    <S> KernelDispatch for Polynomial<S, u16>
    where
        S: BinaryPolySpec<u16>
);

impl_flat_binary_kernel_dispatch!(
    <S> KernelDispatch for Polynomial<S, u32>
    where
        S: BinaryPolySpec<u32>
);

impl_flat_binary_kernel_dispatch!(
    <S> KernelDispatch for Polynomial<S, u64>
    where
        S: BinaryPolySpec<u64>
);

impl_flat_binary_kernel_dispatch!(
    <S> KernelDispatch for Normal<S, u8>
    where
        S: BinaryNormalSpec<u8>
);

impl_flat_binary_kernel_dispatch!(
    <S> KernelDispatch for Cantor<S, u8>
    where
        S: BinaryCantorSpec<u8>
);

impl<S, const D: usize> KernelDispatch for Extension<S, D>
where
    S: ExtensionSpec<D>,
{
    type Prepared = extension::ExtPrepared<Self>;

    #[inline]
    fn prepare(_proof: RawDispatch, coeff: Elem<Self>) -> Self::Prepared {
        extension::prepare::<S, D>(coeff)
    }

    #[inline]
    fn prepared_coeff(_proof: RawDispatch, prepared: &Self::Prepared) -> Elem<Self> {
        extension::prepared_coeff::<S, D>(prepared)
    }

    #[inline]
    fn backend(_proof: RawDispatch) -> Backend {
        extension::backend::<S, D>()
    }

    #[inline]
    fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        extension::add_assign::<S, D>(dst, src);
    }

    #[inline]
    fn add_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], _row_len: usize) {
        extension::add_assign::<S, D>(dst, src);
    }

    #[inline]
    fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        extension::sub_assign::<S, D>(dst, src);
    }

    #[inline]
    fn sub_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        extension::sub_into::<S, D>(dst, a, b);
    }

    #[inline]
    fn sub_assign_rows(_proof: RawDispatch, dst: &mut [u8], src: &[u8], _row_len: usize) {
        extension::sub_assign::<S, D>(dst, src);
    }

    #[inline]
    fn add_gather_offsets(_proof: RawDispatch, region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        extension::add_gather_offsets::<S, D>(region, dst, offsets);
    }

    #[inline]
    fn add_scalar<const SUB: bool>(_proof: RawDispatch, dst: &mut [u8], value: &Self::Prepared) {
        extension::add_scalar::<S, D, SUB>(dst, value);
    }

    #[inline]
    fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
        extension::mul_assign::<S, D>(dst, coeff);
    }

    #[inline]
    fn mul_row<const ACC: bool>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeff: &Self::Prepared,
        src: &[u8],
    ) {
        extension::mul_row::<S, D, ACC>(dst, coeff, src);
    }

    #[inline]
    fn scatter<const ACC: bool, C: Coeffs<Self>>(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &C,
        src: &[u8],
    ) {
        extension::scatter::<S, D, ACC, C>(rows, row_len, coeffs, src);
    }

    #[inline]
    fn gather<const ACC: bool, C: Coeffs<Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &C,
        srcs: &[&[u8]],
    ) {
        extension::gather::<S, D, ACC, C>(dst, coeffs, srcs);
    }

    #[inline]
    fn matrix<const ACC: bool, M: Matrix<Self>, R: RowAddr>(
        _proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        addr: &R,
        matrix: &M,
    ) {
        extension::matrix::<S, D, ACC, M, R>(dst, row_len, addr, matrix);
    }

    #[inline]
    fn matrix_rows_plan<const ACC: bool>(
        _proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        extension::matrix_rows_plan::<S, D, ACC>(dsts, coeffs, srcs);
    }

    #[inline]
    fn horner_lanes_into(_proof: RawDispatch, dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
        extension::horner_lanes_into::<S, D>(dst, points, coeffs);
    }

    #[inline]
    fn mul_elementwise_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        extension::mul_elementwise_into::<S, D>(dst, a, b);
    }

    #[inline]
    fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        extension::mul_elementwise_assign::<S, D>(dst, src);
    }

    #[inline]
    fn butterfly_assign(
        _proof: RawDispatch,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: &Self::Prepared,
    ) {
        extension::butterfly_assign::<S, D>(low, high, dir, twiddle);
    }

    #[inline]
    fn butterfly_rows_assign<C: Coeffs<Self>>(
        _proof: RawDispatch,
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        dir: Radix2Dir,
        twiddles: &C,
    ) {
        extension::butterfly_rows_assign::<S, D, C>(low, high, row_len, dir, twiddles);
    }

    #[inline]
    fn is_zero(_proof: RawDispatch, row: &[u8]) -> bool {
        extension::is_zero::<S, D>(row)
    }

    #[inline]
    fn is_equal(_proof: RawDispatch, left: &[u8], right: &[u8]) -> bool {
        extension::is_equal::<S, D>(left, right)
    }

    #[inline]
    fn canonicalize_assign(_proof: RawDispatch, dst: &mut [u8]) {
        extension::canonicalize_assign::<S, D>(dst);
    }
}

#[cfg(test)]
mod tests;
