//! Zero-allocation lazy expression AST and operator overloads for
//! [`FieldSlice`].
//!
//! Every expression type here is a stack-only descriptor borrowing input byte
//! slices and small inline coefficients, and lowers directly in a single pass
//! to one [`crate::ops`] kernel via [`FieldSlice::set`] or compound assignment
//! (`+=`, `-=`, `*=`, `/=`) without heap allocation or materialized temporary
//! buffers.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::field::{Elem, FieldBuffer, FieldElem};

use super::coefficient::Coeff;
#[cfg(feature = "alloc")]
use super::coefficient::CoeffRef;
use super::gather::{mul_add_gather, mul_into_gather};
use super::recip::{div_elementwise_assign, div_elementwise_into};
use super::single::{
    add_assign, add_assign_scalar, mul_add, mul_add_with, mul_assign, mul_assign_with,
    mul_elementwise_assign, mul_elementwise_into, mul_into, mul_into_with, sub_assign,
    sub_assign_scalar, sub_into,
};
use super::slice::FieldSlice;

mod private {
    use crate::field::{Elem, FieldBuffer};

    pub trait Sealed {}

    pub trait CombineOps<'a, F: FieldBuffer, const M: usize> {
        type Out;

        fn join_append(
            self,
            rhs_coeffs: [Elem<F>; M],
            rhs_srcs: [&'a [u8]; M],
            neg_self: bool,
            neg_rhs: bool,
        ) -> Self::Out;

        fn join_prepend(
            self,
            lhs_coeffs: [Elem<F>; M],
            lhs_srcs: [&'a [u8]; M],
            neg_lhs: bool,
            neg_self: bool,
        ) -> Self::Out;
    }

    pub trait CombineRhs<'a, F: FieldBuffer, const N: usize> {
        type Out;

        fn append_to(self, lhs: super::Combination<'a, F, N>, negate_rhs: bool) -> Self::Out;
    }

    pub trait CombinePrepend<'a, F: FieldBuffer, const L: usize> {
        type Out;

        fn prepend_to(
            self,
            lhs_coeffs: [Elem<F>; L],
            lhs_srcs: [&'a [u8]; L],
            neg_self: bool,
        ) -> Self::Out;
    }
}

/// Crate-private proof preventing external generic callers from invoking
/// [`ExprEval::eval_into`] directly.
pub(super) struct ExprProof;

/// Crate-private evaluation hook behind [`Expr`].
pub(super) trait ExprEval<F: FieldBuffer>: private::Sealed {
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof);
}

/// Sealed trait implemented by zero-allocation lazy expressions consumable by
/// [`FieldSlice::set`].
///
/// Bare `&FieldSlice<F>` deliberately does not implement `Expr<F>`: use
/// [`FieldSlice::copy_from`] when an explicit byte-preserving copy is wanted.
#[diagnostic::on_unimplemented(
    note = "bare `&FieldSlice` does not implement `Expr`: use `FieldSlice::copy_from` for byte-preserving copies"
)]
#[allow(private_bounds)]
pub trait Expr<F: FieldBuffer>: private::Sealed + ExprEval<F> {}

/// Sealed arity-cap trait enforcing the maximum of 8 terms in a lazy
/// [`Combination`] expression.
#[diagnostic::on_unimplemented(
    message = "linear combinations support at most 8 terms",
    note = "use `fgf::ops::mul_add_gather` or `fgf::ops::mul_into_gather` for more than 8 terms"
)]
#[allow(private_bounds)]
pub trait CombineWith<'a, F: FieldBuffer, const M: usize>:
    private::Sealed + private::CombineOps<'a, F, M, Out = <Self as CombineWith<'a, F, M>>::Output>
{
    /// Resulting combined linear-combination expression holding `N + M` terms.
    type Output;
}

/// Lazy unary negation `-src` of a [`FieldSlice`].
///
/// Consumed by [`FieldSlice::set`] (calling [`mul_into`]`(-Elem::ONE, src)`),
/// compound assignment (`+=`, `-=`), or composition into a [`Combination`].
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)`, `+=`, or `-=`"]
#[derive(Clone, Copy)]
pub struct NegSlice<'a, F: FieldBuffer> {
    src: &'a [u8],
    field: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for NegSlice<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NegSlice")
            .field("field", &F::NAME)
            .field("len", &(self.src.len() / F::BYTES))
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> private::Sealed for NegSlice<'_, F> {}

impl<F: FieldBuffer> ExprEval<F> for NegSlice<'_, F> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        mul_into::<F>(dst.as_bytes_mut(), -Elem::<F>::ONE, self.src);
    }
}

impl<F: FieldBuffer> Expr<F> for NegSlice<'_, F> {}

/// Lazy scalar-scaled [`FieldSlice`] expression `coeff * src`.
///
/// Constructed via coefficient-first multiplication (`c * src`). Consumed by
/// [`FieldSlice::set`], `*dst += c * src`, `*dst -= c * src`, or composition into
/// a [`Combination`].
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)`, `+=`, or `-=`"]
#[derive(Clone, Copy)]
pub struct Scaled<'a, F: FieldBuffer> {
    coeff: Elem<F>,
    src: &'a [u8],
}

impl<F: FieldBuffer> fmt::Debug for Scaled<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scaled")
            .field("field", &F::NAME)
            .field("coeff", &self.coeff)
            .field("len", &(self.src.len() / F::BYTES))
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> private::Sealed for Scaled<'_, F> {}

impl<F: FieldBuffer> ExprEval<F> for Scaled<'_, F> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        mul_into::<F>(dst.as_bytes_mut(), self.coeff, self.src);
    }
}

impl<F: FieldBuffer> Expr<F> for Scaled<'_, F> {}

#[derive(Clone, Copy)]
enum PreparedKind<'b, F: FieldBuffer> {
    Coeff(&'b Coeff<F>),
    #[cfg(feature = "alloc")]
    Ref(CoeffRef<'b, F>),
}

/// Lazy prepared-coefficient scaling expression `&coeff * src` (or
/// `coeff_ref * src`).
///
/// Consumed directly by [`FieldSlice::set`] ([`mul_into_with`]) or `*dst +=
/// &coeff * src` ([`mul_add_with`]). Prepared terms do not compose into
/// [`Combination`] or `-=` because prepared tables cannot be negated or fused
/// into inline-element gather without re-preparation.
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)` or `+=`"]
#[derive(Clone, Copy)]
pub struct PreparedScaled<'a, 'b, F: FieldBuffer> {
    coeff: PreparedKind<'b, F>,
    src: &'a [u8],
}

impl<F: FieldBuffer> fmt::Debug for PreparedScaled<'_, '_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = match self.coeff {
            PreparedKind::Coeff(c) => c.value(),
            #[cfg(feature = "alloc")]
            PreparedKind::Ref(c) => c.value(),
        };
        f.debug_struct("PreparedScaled")
            .field("field", &F::NAME)
            .field("coeff", &value)
            .field("len", &(self.src.len() / F::BYTES))
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> private::Sealed for PreparedScaled<'_, '_, F> {}

impl<F: FieldBuffer> ExprEval<F> for PreparedScaled<'_, '_, F> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        match self.coeff {
            PreparedKind::Coeff(c) => mul_into_with::<F>(dst.as_bytes_mut(), c, self.src),
            #[cfg(feature = "alloc")]
            PreparedKind::Ref(c) => mul_into_with::<F>(dst.as_bytes_mut(), &c, self.src),
        }
    }
}

impl<F: FieldBuffer> Expr<F> for PreparedScaled<'_, '_, F> {}

/// Lazy difference `a - b` of two [`FieldSlice`] views.
///
/// Consumed by [`FieldSlice::set`] (lowering directly to [`sub_into`]),
/// compound assignment (`+=`, `-=`), or composition into a [`Combination`].
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)`, `+=`, or `-=`"]
#[derive(Clone, Copy)]
pub struct Difference<'a, F: FieldBuffer> {
    a: &'a [u8],
    b: &'a [u8],
    field: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for Difference<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Difference")
            .field("field", &F::NAME)
            .field("len", &(self.a.len() / F::BYTES))
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> private::Sealed for Difference<'_, F> {}

impl<F: FieldBuffer> ExprEval<F> for Difference<'_, F> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        sub_into::<F>(dst.as_bytes_mut(), self.a, self.b);
    }
}

impl<F: FieldBuffer> Expr<F> for Difference<'_, F> {}

/// Lazy elementwise product `a * b` of two [`FieldSlice`] views.
///
/// Consumed by [`FieldSlice::set`], lowering directly to
/// [`mul_elementwise_into`].
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)`"]
#[derive(Clone, Copy)]
pub struct ElementwiseMul<'a, F: FieldBuffer> {
    a: &'a [u8],
    b: &'a [u8],
    field: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for ElementwiseMul<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElementwiseMul")
            .field("field", &F::NAME)
            .field("len", &(self.a.len() / F::BYTES))
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> private::Sealed for ElementwiseMul<'_, F> {}

impl<F: FieldBuffer> ExprEval<F> for ElementwiseMul<'_, F> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        mul_elementwise_into::<F>(dst.as_bytes_mut(), self.a, self.b);
    }
}

impl<F: FieldBuffer> Expr<F> for ElementwiseMul<'_, F> {}

/// Lazy elementwise total division `a / b` (`x / 0 == 0`) of two [`FieldSlice`]
/// views.
///
/// Consumed by [`FieldSlice::set`], lowering directly to
/// [`div_elementwise_into`].
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)`"]
#[derive(Clone, Copy)]
pub struct ElementwiseDiv<'a, F: FieldBuffer> {
    a: &'a [u8],
    b: &'a [u8],
    field: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for ElementwiseDiv<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElementwiseDiv")
            .field("field", &F::NAME)
            .field("len", &(self.a.len() / F::BYTES))
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> private::Sealed for ElementwiseDiv<'_, F> {}

impl<F: FieldBuffer> ExprEval<F> for ElementwiseDiv<'_, F> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        div_elementwise_into::<F>(dst.as_bytes_mut(), self.a, self.b);
    }
}

impl<F: FieldBuffer> Expr<F> for ElementwiseDiv<'_, F> {}

/// Stack-only lazy linear combination of `N` weighted [`FieldSlice`] terms
/// (`2 <= N <= 8`).
///
/// Consumed by [`FieldSlice::set`] ([`mul_into_gather`]) or `*dst += comb` /
/// `*dst -= comb` ([`mul_add_gather`]) in a single fused pass with zero heap
/// allocation. Linear combinations with more than 8 terms are rejected at
/// compile time via [`CombineWith`], directing callers to
/// [`mul_add_gather`] / [`mul_into_gather`].
#[must_use = "expressions are lazy and do nothing unless consumed by `.set(...)`, `+=`, or `-=`"]
#[derive(Clone, Copy)]
pub struct Combination<'a, F: FieldBuffer, const N: usize> {
    coeffs: [Elem<F>; N],
    srcs: [&'a [u8]; N],
}

impl<F: FieldBuffer, const N: usize> fmt::Debug for Combination<'_, F, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Combination")
            .field("field", &F::NAME)
            .field("terms", &N)
            .field("coeffs", &self.coeffs)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer, const N: usize> private::Sealed for Combination<'_, F, N> {}

impl<F: FieldBuffer, const N: usize> ExprEval<F> for Combination<'_, F, N> {
    #[inline]
    fn eval_into(self, dst: &mut FieldSlice<F>, _proof: ExprProof) {
        mul_into_gather::<F>(dst.as_bytes_mut(), &self.coeffs, &self.srcs);
    }
}

impl<F: FieldBuffer, const N: usize> Expr<F> for Combination<'_, F, N> {}

impl<'a, F: FieldBuffer, const N: usize> Combination<'a, F, N> {
    #[inline]
    fn join_with<const M: usize, const SUM: usize>(
        self,
        rhs_coeffs: [Elem<F>; M],
        rhs_srcs: [&'a [u8]; M],
        neg_self: bool,
        neg_rhs: bool,
        self_first: bool,
    ) -> Combination<'a, F, SUM> {
        const {
            assert!(N + M == SUM);
        }
        let mut coeffs = [Elem::<F>::ZERO; SUM];
        let mut srcs: [&'a [u8]; SUM] = [&[]; SUM];
        let (self_off, rhs_off) = if self_first { (0, N) } else { (M, 0) };
        let mut i = 0;
        while i < N {
            coeffs[self_off + i] = if neg_self {
                -self.coeffs[i]
            } else {
                self.coeffs[i]
            };
            srcs[self_off + i] = self.srcs[i];
            i += 1;
        }
        let mut j = 0;
        while j < M {
            coeffs[rhs_off + j] = if neg_rhs {
                -rhs_coeffs[j]
            } else {
                rhs_coeffs[j]
            };
            srcs[rhs_off + j] = rhs_srcs[j];
            j += 1;
        }
        Combination { coeffs, srcs }
    }
}

// ---------------------------------------------------------------------------
// Unary Negation
// ---------------------------------------------------------------------------

impl<'a, F: FieldBuffer> Neg for &'a FieldSlice<F> {
    type Output = NegSlice<'a, F>;

    #[inline]
    fn neg(self) -> Self::Output {
        NegSlice {
            src: self.as_bytes(),
            field: PhantomData,
        }
    }
}

impl<'a, F: FieldBuffer> Neg for NegSlice<'a, F> {
    type Output = Scaled<'a, F>;

    #[inline]
    fn neg(self) -> Self::Output {
        Scaled {
            coeff: Elem::<F>::ONE,
            src: self.src,
        }
    }
}

impl<F: FieldBuffer> Neg for Scaled<'_, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            coeff: -self.coeff,
            src: self.src,
        }
    }
}

impl<F: FieldBuffer> Neg for Difference<'_, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            a: self.b,
            b: self.a,
            field: PhantomData,
        }
    }
}

impl<F: FieldBuffer, const N: usize> Neg for Combination<'_, F, N> {
    type Output = Self;

    #[inline]
    fn neg(mut self) -> Self::Output {
        for c in &mut self.coeffs {
            *c = -*c;
        }
        self
    }
}

// ---------------------------------------------------------------------------
// Coefficient-first scaling and elementwise * /
// ---------------------------------------------------------------------------

impl<'a, F: FieldBuffer> Mul<&'a FieldSlice<F>> for Elem<F> {
    type Output = Scaled<'a, F>;

    #[inline]
    fn mul(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        Scaled {
            coeff: self,
            src: rhs.as_bytes(),
        }
    }
}

impl<'a, F: FieldBuffer> Mul<&'a FieldSlice<F>> for &Elem<F> {
    type Output = Scaled<'a, F>;

    #[inline]
    fn mul(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        Scaled {
            coeff: *self,
            src: rhs.as_bytes(),
        }
    }
}

impl<'a, 'b, F: FieldBuffer> Mul<&'a FieldSlice<F>> for &'b Coeff<F> {
    type Output = PreparedScaled<'a, 'b, F>;

    #[inline]
    fn mul(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        PreparedScaled {
            coeff: PreparedKind::Coeff(self),
            src: rhs.as_bytes(),
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a, 'b, F: FieldBuffer> Mul<&'a FieldSlice<F>> for CoeffRef<'b, F> {
    type Output = PreparedScaled<'a, 'b, F>;

    #[inline]
    fn mul(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        PreparedScaled {
            coeff: PreparedKind::Ref(self),
            src: rhs.as_bytes(),
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a, 'b, F: FieldBuffer> Mul<&'a FieldSlice<F>> for &CoeffRef<'b, F> {
    type Output = PreparedScaled<'a, 'b, F>;

    #[inline]
    fn mul(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        PreparedScaled {
            coeff: PreparedKind::Ref(*self),
            src: rhs.as_bytes(),
        }
    }
}

impl<'a, F: FieldBuffer> Mul<&'a FieldSlice<F>> for &'a FieldSlice<F> {
    type Output = ElementwiseMul<'a, F>;

    #[inline]
    fn mul(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        ElementwiseMul {
            a: self.as_bytes(),
            b: rhs.as_bytes(),
            field: PhantomData,
        }
    }
}

impl<'a, F: FieldBuffer> Div<&'a FieldSlice<F>> for &'a FieldSlice<F> {
    type Output = ElementwiseDiv<'a, F>;

    #[inline]
    fn div(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        ElementwiseDiv {
            a: self.as_bytes(),
            b: rhs.as_bytes(),
            field: PhantomData,
        }
    }
}

// ---------------------------------------------------------------------------
// In-place compound assignments on FieldSlice<F>
// ---------------------------------------------------------------------------

impl<F: FieldBuffer> AddAssign<&Self> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: &Self) {
        add_assign::<F>(self.as_bytes_mut(), rhs.as_bytes());
    }
}

impl<F: FieldBuffer> SubAssign<&Self> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: &Self) {
        sub_assign::<F>(self.as_bytes_mut(), rhs.as_bytes());
    }
}

impl<F: FieldBuffer> AddAssign<Elem<F>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Elem<F>) {
        add_assign_scalar::<F>(self.as_bytes_mut(), rhs);
    }
}

impl<F: FieldBuffer> AddAssign<&Elem<F>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: &Elem<F>) {
        add_assign_scalar::<F>(self.as_bytes_mut(), *rhs);
    }
}

impl<F: FieldBuffer> SubAssign<Elem<F>> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Elem<F>) {
        sub_assign_scalar::<F>(self.as_bytes_mut(), rhs);
    }
}

impl<F: FieldBuffer> SubAssign<&Elem<F>> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: &Elem<F>) {
        sub_assign_scalar::<F>(self.as_bytes_mut(), *rhs);
    }
}

impl<F: FieldBuffer> MulAssign<Elem<F>> for FieldSlice<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Elem<F>) {
        mul_assign::<F>(self.as_bytes_mut(), rhs);
    }
}

impl<F: FieldBuffer> MulAssign<&Elem<F>> for FieldSlice<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: &Elem<F>) {
        mul_assign::<F>(self.as_bytes_mut(), *rhs);
    }
}

impl<F: FieldBuffer> MulAssign<&Coeff<F>> for FieldSlice<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: &Coeff<F>) {
        mul_assign_with::<F>(self.as_bytes_mut(), rhs);
    }
}

#[cfg(feature = "alloc")]
impl<F: FieldBuffer> MulAssign<CoeffRef<'_, F>> for FieldSlice<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: CoeffRef<'_, F>) {
        mul_assign_with::<F>(self.as_bytes_mut(), &rhs);
    }
}

#[cfg(feature = "alloc")]
impl<F: FieldBuffer> MulAssign<&CoeffRef<'_, F>> for FieldSlice<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: &CoeffRef<'_, F>) {
        mul_assign_with::<F>(self.as_bytes_mut(), rhs);
    }
}

impl<F: FieldBuffer> DivAssign<Elem<F>> for FieldSlice<F> {
    #[inline]
    fn div_assign(&mut self, rhs: Elem<F>) {
        mul_assign::<F>(self.as_bytes_mut(), rhs.inv());
    }
}

impl<F: FieldBuffer> DivAssign<&Elem<F>> for FieldSlice<F> {
    #[inline]
    fn div_assign(&mut self, rhs: &Elem<F>) {
        mul_assign::<F>(self.as_bytes_mut(), rhs.inv());
    }
}

impl<F: FieldBuffer> MulAssign<&Self> for FieldSlice<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: &Self) {
        mul_elementwise_assign::<F>(self.as_bytes_mut(), rhs.as_bytes());
    }
}

impl<F: FieldBuffer> DivAssign<&Self> for FieldSlice<F> {
    #[inline]
    fn div_assign(&mut self, rhs: &Self) {
        div_elementwise_assign::<F>(self.as_bytes_mut(), rhs.as_bytes());
    }
}

impl<F: FieldBuffer> AddAssign<Scaled<'_, F>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Scaled<'_, F>) {
        mul_add::<F>(self.as_bytes_mut(), rhs.coeff, rhs.src);
    }
}

impl<F: FieldBuffer> SubAssign<Scaled<'_, F>> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Scaled<'_, F>) {
        mul_add::<F>(self.as_bytes_mut(), -rhs.coeff, rhs.src);
    }
}

impl<F: FieldBuffer> AddAssign<PreparedScaled<'_, '_, F>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: PreparedScaled<'_, '_, F>) {
        match rhs.coeff {
            PreparedKind::Coeff(c) => mul_add_with::<F>(self.as_bytes_mut(), c, rhs.src),
            #[cfg(feature = "alloc")]
            PreparedKind::Ref(c) => mul_add_with::<F>(self.as_bytes_mut(), &c, rhs.src),
        }
    }
}

impl<F: FieldBuffer> AddAssign<NegSlice<'_, F>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: NegSlice<'_, F>) {
        sub_assign::<F>(self.as_bytes_mut(), rhs.src);
    }
}

impl<F: FieldBuffer> SubAssign<NegSlice<'_, F>> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: NegSlice<'_, F>) {
        add_assign::<F>(self.as_bytes_mut(), rhs.src);
    }
}

impl<F: FieldBuffer> AddAssign<Difference<'_, F>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Difference<'_, F>) {
        let coeffs = [Elem::<F>::ONE, -Elem::<F>::ONE];
        let srcs = [rhs.a, rhs.b];
        mul_add_gather::<F>(self.as_bytes_mut(), &coeffs, &srcs);
    }
}

impl<F: FieldBuffer> SubAssign<Difference<'_, F>> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Difference<'_, F>) {
        let coeffs = [-Elem::<F>::ONE, Elem::<F>::ONE];
        let srcs = [rhs.a, rhs.b];
        mul_add_gather::<F>(self.as_bytes_mut(), &coeffs, &srcs);
    }
}

impl<F: FieldBuffer, const N: usize> AddAssign<Combination<'_, F, N>> for FieldSlice<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Combination<'_, F, N>) {
        mul_add_gather::<F>(self.as_bytes_mut(), &rhs.coeffs, &rhs.srcs);
    }
}

impl<F: FieldBuffer, const N: usize> SubAssign<Combination<'_, F, N>> for FieldSlice<F> {
    #[inline]
    fn sub_assign(&mut self, mut rhs: Combination<'_, F, N>) {
        for c in &mut rhs.coeffs {
            *c = -*c;
        }
        mul_add_gather::<F>(self.as_bytes_mut(), &rhs.coeffs, &rhs.srcs);
    }
}

// ---------------------------------------------------------------------------
// Linear-combination Add / Sub composition (up to 8 terms)
// ---------------------------------------------------------------------------

macro_rules! impl_combine {
    ($(($n:literal, $m:literal, $sum:literal)),* $(,)?) => {
        $(
            impl<'a, F: FieldBuffer> private::CombineOps<'a, F, $m> for Combination<'a, F, $n> {
                type Out = Combination<'a, F, $sum>;

                #[inline]
                fn join_append(
                    self,
                    rhs_coeffs: [Elem<F>; $m],
                    rhs_srcs: [&'a [u8]; $m],
                    neg_self: bool,
                    neg_rhs: bool,
                ) -> Self::Out {
                    self.join_with(rhs_coeffs, rhs_srcs, neg_self, neg_rhs, true)
                }

                #[inline]
                fn join_prepend(
                    self,
                    lhs_coeffs: [Elem<F>; $m],
                    lhs_srcs: [&'a [u8]; $m],
                    neg_lhs: bool,
                    neg_self: bool,
                ) -> Self::Out {
                    self.join_with(lhs_coeffs, lhs_srcs, neg_self, neg_lhs, false)
                }
            }

            impl<'a, F: FieldBuffer> CombineWith<'a, F, $m> for Combination<'a, F, $n> {
                type Output = Combination<'a, F, $sum>;
            }
        )*
    };
}

impl_combine!(
    (2, 1, 3),
    (3, 1, 4),
    (4, 1, 5),
    (5, 1, 6),
    (6, 1, 7),
    (7, 1, 8),
    (2, 2, 4),
    (3, 2, 5),
    (4, 2, 6),
    (5, 2, 7),
    (6, 2, 8),
    (2, 3, 5),
    (3, 3, 6),
    (4, 3, 7),
    (5, 3, 8),
    (2, 4, 6),
    (3, 4, 7),
    (4, 4, 8),
    (2, 5, 7),
    (3, 5, 8),
    (2, 6, 8),
);

#[inline]
fn pair_combination<'a, F: FieldBuffer>(
    c0: Elem<F>,
    s0: &'a [u8],
    c1: Elem<F>,
    s1: &'a [u8],
) -> Combination<'a, F, 2> {
    Combination {
        coeffs: [c0, c1],
        srcs: [s0, s1],
    }
}

#[inline]
fn triple_combination<'a, F: FieldBuffer>(
    c0: Elem<F>,
    s0: &'a [u8],
    c1: Elem<F>,
    s1: &'a [u8],
    c2: Elem<F>,
    s2: &'a [u8],
) -> Combination<'a, F, 3> {
    Combination {
        coeffs: [c0, c1, c2],
        srcs: [s0, s1, s2],
    }
}

// Slice + Slice -> Combination<2>; Slice - Slice -> Difference.
impl<'a, F: FieldBuffer> Add<&'a FieldSlice<F>> for &'a FieldSlice<F> {
    type Output = Combination<'a, F, 2>;

    #[inline]
    fn add(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        pair_combination(
            Elem::<F>::ONE,
            self.as_bytes(),
            Elem::<F>::ONE,
            rhs.as_bytes(),
        )
    }
}

impl<'a, F: FieldBuffer> Sub<&'a FieldSlice<F>> for &'a FieldSlice<F> {
    type Output = Difference<'a, F>;

    #[inline]
    fn sub(self, rhs: &'a FieldSlice<F>) -> Self::Output {
        Difference {
            a: self.as_bytes(),
            b: rhs.as_bytes(),
            field: PhantomData,
        }
    }
}

// Helper macro for 1-term pairs (excluding Slice + Slice and Slice - Slice),
// plus 1-term <-> Difference and 1-term <-> Combination<K>.
macro_rules! impl_single_term_lhs {
    ($lhs:ty, $coeff:expr, $src:expr) => {
        impl<'a, F: FieldBuffer> Add<Difference<'a, F>> for $lhs {
            type Output = Combination<'a, F, 3>;

            #[inline]
            fn add(self, rhs: Difference<'a, F>) -> Self::Output {
                let lc: fn(&Self) -> Elem<F> = $coeff;
                let ls: fn(&Self) -> &'a [u8] = $src;
                triple_combination(
                    lc(&self),
                    ls(&self),
                    Elem::<F>::ONE,
                    rhs.a,
                    -Elem::<F>::ONE,
                    rhs.b,
                )
            }
        }

        impl<'a, F: FieldBuffer> Sub<Difference<'a, F>> for $lhs {
            type Output = Combination<'a, F, 3>;

            #[inline]
            fn sub(self, rhs: Difference<'a, F>) -> Self::Output {
                let lc: fn(&Self) -> Elem<F> = $coeff;
                let ls: fn(&Self) -> &'a [u8] = $src;
                triple_combination(
                    lc(&self),
                    ls(&self),
                    -Elem::<F>::ONE,
                    rhs.a,
                    Elem::<F>::ONE,
                    rhs.b,
                )
            }
        }

        impl<'a, F: FieldBuffer, const M: usize> Add<Combination<'a, F, M>> for $lhs
        where
            Combination<'a, F, M>: private::CombinePrepend<'a, F, 1>,
        {
            type Output = <Combination<'a, F, M> as private::CombinePrepend<'a, F, 1>>::Out;

            #[inline]
            fn add(self, rhs: Combination<'a, F, M>) -> Self::Output {
                let lc: fn(&Self) -> Elem<F> = $coeff;
                let ls: fn(&Self) -> &'a [u8] = $src;
                private::CombinePrepend::prepend_to(rhs, [lc(&self)], [ls(&self)], false)
            }
        }

        impl<'a, F: FieldBuffer, const M: usize> Sub<Combination<'a, F, M>> for $lhs
        where
            Combination<'a, F, M>: private::CombinePrepend<'a, F, 1>,
        {
            type Output = <Combination<'a, F, M> as private::CombinePrepend<'a, F, 1>>::Out;

            #[inline]
            fn sub(self, rhs: Combination<'a, F, M>) -> Self::Output {
                let lc: fn(&Self) -> Elem<F> = $coeff;
                let ls: fn(&Self) -> &'a [u8] = $src;
                private::CombinePrepend::prepend_to(rhs, [lc(&self)], [ls(&self)], true)
            }
        }
    };
}

macro_rules! impl_single_term_pair {
    ($lhs:ty, $lcoeff:expr, $lsrc:expr, $rhs:ty, $rcoeff:expr, $rsrc:expr) => {
        impl<'a, F: FieldBuffer> Add<$rhs> for $lhs {
            type Output = Combination<'a, F, 2>;

            #[inline]
            fn add(self, rhs: $rhs) -> Self::Output {
                let lc: fn(&$lhs) -> Elem<F> = $lcoeff;
                let ls: fn(&$lhs) -> &'a [u8] = $lsrc;
                let rc: fn(&$rhs) -> Elem<F> = $rcoeff;
                let rs: fn(&$rhs) -> &'a [u8] = $rsrc;
                pair_combination(lc(&self), ls(&self), rc(&rhs), rs(&rhs))
            }
        }

        impl<'a, F: FieldBuffer> Sub<$rhs> for $lhs {
            type Output = Combination<'a, F, 2>;

            #[inline]
            fn sub(self, rhs: $rhs) -> Self::Output {
                let lc: fn(&$lhs) -> Elem<F> = $lcoeff;
                let ls: fn(&$lhs) -> &'a [u8] = $lsrc;
                let rc: fn(&$rhs) -> Elem<F> = $rcoeff;
                let rs: fn(&$rhs) -> &'a [u8] = $rsrc;
                pair_combination(lc(&self), ls(&self), -rc(&rhs), rs(&rhs))
            }
        }
    };
}

macro_rules! impl_comb_rhs_single_term {
    ($rhs:ty, $rcoeff:expr, $rsrc:expr) => {
        impl<'a, F: FieldBuffer, const N: usize> private::CombineRhs<'a, F, N> for $rhs
        where
            Combination<'a, F, N>: CombineWith<'a, F, 1>,
        {
            type Out = <Combination<'a, F, N> as CombineWith<'a, F, 1>>::Output;

            #[inline]
            fn append_to(self, lhs: Combination<'a, F, N>, negate_rhs: bool) -> Self::Out {
                let rc: fn(&$rhs) -> Elem<F> = $rcoeff;
                let rs: fn(&$rhs) -> &'a [u8] = $rsrc;
                private::CombineOps::join_append(lhs, [rc(&self)], [rs(&self)], false, negate_rhs)
            }
        }
    };
}

macro_rules! impl_diff_single_term_rhs {
    ($rhs:ty, $rcoeff:expr, $rsrc:expr) => {
        impl<'a, F: FieldBuffer> Add<$rhs> for Difference<'a, F> {
            type Output = Combination<'a, F, 3>;

            #[inline]
            fn add(self, rhs: $rhs) -> Self::Output {
                let rc: fn(&$rhs) -> Elem<F> = $rcoeff;
                let rs: fn(&$rhs) -> &'a [u8] = $rsrc;
                triple_combination(
                    Elem::<F>::ONE,
                    self.a,
                    -Elem::<F>::ONE,
                    self.b,
                    rc(&rhs),
                    rs(&rhs),
                )
            }
        }

        impl<'a, F: FieldBuffer> Sub<$rhs> for Difference<'a, F> {
            type Output = Combination<'a, F, 3>;

            #[inline]
            fn sub(self, rhs: $rhs) -> Self::Output {
                let rc: fn(&$rhs) -> Elem<F> = $rcoeff;
                let rs: fn(&$rhs) -> &'a [u8] = $rsrc;
                triple_combination(
                    Elem::<F>::ONE,
                    self.a,
                    -Elem::<F>::ONE,
                    self.b,
                    -rc(&rhs),
                    rs(&rhs),
                )
            }
        }
    };
}

impl_single_term_lhs!(&'a FieldSlice<F>, |_| Elem::<F>::ONE, |s| s.as_bytes());
impl_single_term_lhs!(NegSlice<'a, F>, |_| -Elem::<F>::ONE, |s| s.src);
impl_single_term_lhs!(Scaled<'a, F>, |s| s.coeff, |s| s.src);

impl_comb_rhs_single_term!(&'a FieldSlice<F>, |_| Elem::<F>::ONE, |s| s.as_bytes());
impl_comb_rhs_single_term!(NegSlice<'a, F>, |_| -Elem::<F>::ONE, |s| s.src);
impl_comb_rhs_single_term!(Scaled<'a, F>, |s| s.coeff, |s| s.src);

impl_diff_single_term_rhs!(&'a FieldSlice<F>, |_| Elem::<F>::ONE, |s| s.as_bytes());
impl_diff_single_term_rhs!(NegSlice<'a, F>, |_| -Elem::<F>::ONE, |s| s.src);
impl_diff_single_term_rhs!(Scaled<'a, F>, |s| s.coeff, |s| s.src);

impl_single_term_pair!(
    &'a FieldSlice<F>,
    |_| Elem::<F>::ONE,
    |s| s.as_bytes(),
    NegSlice<'a, F>,
    |_| -Elem::<F>::ONE,
    |s| s.src
);
impl_single_term_pair!(
    &'a FieldSlice<F>,
    |_| Elem::<F>::ONE,
    |s| s.as_bytes(),
    Scaled<'a, F>,
    |s| s.coeff,
    |s| s.src
);
impl_single_term_pair!(
    NegSlice<'a, F>,
    |_| -Elem::<F>::ONE,
    |s| s.src,
    &'a FieldSlice<F>,
    |_| Elem::<F>::ONE,
    |s| s.as_bytes()
);
impl_single_term_pair!(
    NegSlice<'a, F>,
    |_| -Elem::<F>::ONE,
    |s| s.src,
    NegSlice<'a, F>,
    |_| -Elem::<F>::ONE,
    |s| s.src
);
impl_single_term_pair!(
    NegSlice<'a, F>,
    |_| -Elem::<F>::ONE,
    |s| s.src,
    Scaled<'a, F>,
    |s| s.coeff,
    |s| s.src
);
impl_single_term_pair!(
    Scaled<'a, F>,
    |s| s.coeff,
    |s| s.src,
    &'a FieldSlice<F>,
    |_| Elem::<F>::ONE,
    |s| s.as_bytes()
);
impl_single_term_pair!(
    Scaled<'a, F>,
    |s| s.coeff,
    |s| s.src,
    NegSlice<'a, F>,
    |_| -Elem::<F>::ONE,
    |s| s.src
);
impl_single_term_pair!(
    Scaled<'a, F>,
    |s| s.coeff,
    |s| s.src,
    Scaled<'a, F>,
    |s| s.coeff,
    |s| s.src
);

// Difference +/- Difference -> Combination<4>
impl<'a, F: FieldBuffer> Add<Difference<'a, F>> for Difference<'a, F> {
    type Output = Combination<'a, F, 4>;

    #[inline]
    fn add(self, rhs: Difference<'a, F>) -> Self::Output {
        Combination {
            coeffs: [
                Elem::<F>::ONE,
                -Elem::<F>::ONE,
                Elem::<F>::ONE,
                -Elem::<F>::ONE,
            ],
            srcs: [self.a, self.b, rhs.a, rhs.b],
        }
    }
}

impl<'a, F: FieldBuffer> Sub<Difference<'a, F>> for Difference<'a, F> {
    type Output = Combination<'a, F, 4>;

    #[inline]
    fn sub(self, rhs: Difference<'a, F>) -> Self::Output {
        Combination {
            coeffs: [
                Elem::<F>::ONE,
                -Elem::<F>::ONE,
                -Elem::<F>::ONE,
                Elem::<F>::ONE,
            ],
            srcs: [self.a, self.b, rhs.a, rhs.b],
        }
    }
}

impl<'a, F: FieldBuffer, const N: usize> private::CombineRhs<'a, F, N> for Difference<'a, F>
where
    Combination<'a, F, N>: CombineWith<'a, F, 2>,
{
    type Out = <Combination<'a, F, N> as CombineWith<'a, F, 2>>::Output;

    #[inline]
    fn append_to(self, lhs: Combination<'a, F, N>, negate_rhs: bool) -> Self::Out {
        private::CombineOps::join_append(
            lhs,
            [Elem::<F>::ONE, -Elem::<F>::ONE],
            [self.a, self.b],
            false,
            negate_rhs,
        )
    }
}

impl<'a, F: FieldBuffer, const N: usize, const M: usize> private::CombineRhs<'a, F, N>
    for Combination<'a, F, M>
where
    Combination<'a, F, N>: CombineWith<'a, F, M>,
{
    type Out = <Combination<'a, F, N> as CombineWith<'a, F, M>>::Output;

    #[inline]
    fn append_to(self, lhs: Combination<'a, F, N>, negate_rhs: bool) -> Self::Out {
        private::CombineOps::join_append(lhs, self.coeffs, self.srcs, false, negate_rhs)
    }
}

impl<'a, F: FieldBuffer, const M: usize, const L: usize> private::CombinePrepend<'a, F, L>
    for Combination<'a, F, M>
where
    Self: CombineWith<'a, F, L>,
{
    type Out = <Self as CombineWith<'a, F, L>>::Output;

    #[inline]
    fn prepend_to(
        self,
        lhs_coeffs: [Elem<F>; L],
        lhs_srcs: [&'a [u8]; L],
        neg_self: bool,
    ) -> Self::Out {
        private::CombineOps::join_prepend(self, lhs_coeffs, lhs_srcs, false, neg_self)
    }
}

// Difference +/- Combination<M>
impl<'a, F: FieldBuffer, const M: usize> Add<Combination<'a, F, M>> for Difference<'a, F>
where
    Combination<'a, F, M>: private::CombinePrepend<'a, F, 2>,
{
    type Output = <Combination<'a, F, M> as private::CombinePrepend<'a, F, 2>>::Out;

    #[inline]
    fn add(self, rhs: Combination<'a, F, M>) -> Self::Output {
        private::CombinePrepend::prepend_to(
            rhs,
            [Elem::<F>::ONE, -Elem::<F>::ONE],
            [self.a, self.b],
            false,
        )
    }
}

impl<'a, F: FieldBuffer, const M: usize> Sub<Combination<'a, F, M>> for Difference<'a, F>
where
    Combination<'a, F, M>: private::CombinePrepend<'a, F, 2>,
{
    type Output = <Combination<'a, F, M> as private::CombinePrepend<'a, F, 2>>::Out;

    #[inline]
    fn sub(self, rhs: Combination<'a, F, M>) -> Self::Output {
        private::CombinePrepend::prepend_to(
            rhs,
            [Elem::<F>::ONE, -Elem::<F>::ONE],
            [self.a, self.b],
            true,
        )
    }
}

// Combination<N> +/- Rhs
impl<'a, F: FieldBuffer, const N: usize, R> Add<R> for Combination<'a, F, N>
where
    R: private::CombineRhs<'a, F, N>,
{
    type Output = <R as private::CombineRhs<'a, F, N>>::Out;

    #[inline]
    fn add(self, rhs: R) -> Self::Output {
        rhs.append_to(self, false)
    }
}

impl<'a, F: FieldBuffer, const N: usize, R> Sub<R> for Combination<'a, F, N>
where
    R: private::CombineRhs<'a, F, N>,
{
    type Output = <R as private::CombineRhs<'a, F, N>>::Out;

    #[inline]
    fn sub(self, rhs: R) -> Self::Output {
        rhs.append_to(self, true)
    }
}
