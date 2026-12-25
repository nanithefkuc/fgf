//! Byte-lane inner product: fold two packed rows into one element.
//!
//! The two-row reduction to go with [`mul_elementwise_into`](crate::ops::mul_elementwise_into):
//! where that call varies the product per lane, this one sums it into a
//! single [`Elem`]. The name keeps the short scalar-noun spelling and stays
//! distinct from bit-packed
//! [`bits::dot_product`](crate::ops::bits::dot_product), which folds an AND
//! parity over live bits rather than a field sum over lanes.

use crate::field::dispatch::RawDispatch;
use crate::field::{Elem, FieldBuffer};

use super::geometry::{check_pair, check_width};

/// The field inner product `sum(a[i] * b[i])` of two packed rows.
///
/// Returns [`Elem::ZERO`] on empty inputs. Prime-field lanes accept any raw
/// bit pattern a decode accepts, matching the packed-operation contract;
/// outputs are always the canonical element.
///
/// # Panics
///
/// Panics if `a` and `b` differ in length or hold a partial trailing
/// element.
#[inline]
#[must_use]
pub fn dot_product<F: FieldBuffer>(a: &[u8], b: &[u8]) -> Elem<F> {
    check_pair::<F>("dot_product", "a", a.len(), "b", b.len());
    check_width::<F>("dot_product", "a", a.len());
    if a.is_empty() {
        return Elem::<F>::ZERO;
    }
    if a.len() < 16 {
        return crate::kernel::scalar::dot_product::<F>(a, b);
    }
    F::dot_product(RawDispatch, a, b)
}
