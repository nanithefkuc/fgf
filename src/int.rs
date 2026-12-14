//! Integer and natural number foundation (`Nat`, `Integer`).

pub(crate) mod nat;

pub use nat::Nat;

use core::fmt;
use core::hash::Hash;

use zlimb::Uint;

use crate::__private::{Sealed, seal};

/// Sealed trait unifying primitive unsigned word widths (`u8`, `u16`, `u32`,
/// `u64`) and fixed-width [`Uint`] integers for field sizes and group orders.
///
/// This trait is sealed and cannot be implemented outside `fgf`:
///
/// ```compile_fail
/// use fgf::{Integer, Nat};
///
/// #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default)]
/// struct CustomInt;
///
/// impl Integer for CustomInt {
///     fn as_nat(&self) -> Nat<'_> { Nat::default() }
///     fn try_from_nat(_: Nat<'_>) -> Option<Self> { Some(Self) }
///     fn checked_sub(self, _: Self) -> Option<Self> { Some(self) }
///     fn div_rem_word(self, _: u64) -> (Self, u64) { (self, 0) }
///     fn shr(self, _: u32) -> Self { self }
/// }
/// ```
///
/// ```compile_fail
/// struct CustomInt;
/// impl fgf::__private::Sealed for CustomInt {}
/// ```
///
/// Invalid limb counts (`Uint<0>`, `Uint<1>`) fail to compile directly and
/// through [`Integer`]:
///
/// ```compile_fail
/// use fgf::Uint;
/// let _: Uint<1> = Uint::ZERO;
/// ```
///
/// ```compile_fail
/// use fgf::Uint;
/// let _: Uint<0> = Uint::ZERO;
/// ```
///
/// ```compile_fail
/// use fgf::{Integer, Nat, Uint};
/// let _ = Uint::<1>::try_from_nat(Nat::from_u64(0));
/// ```
///
/// ```compile_fail
/// use fgf::{Integer, Nat, Uint};
/// let _ = Uint::<0>::try_from_nat(Nat::from_u64(0));
/// ```
///
/// Arithmetic operator syntax is intentionally omitted on [`Uint`]:
///
/// ```compile_fail
/// use fgf::Uint;
/// let a = Uint::<2>::from_u128(3);
/// let b = Uint::<2>::from_u128(4);
/// let _ = a + b;
/// ```
#[allow(private_bounds)]
pub trait Integer:
    Copy
    + Eq
    + Ord
    + Hash
    + fmt::Debug
    + Default
    + Send
    + Sync
    + 'static
    + Sealed
    + crate::__private::IntMeta
{
    /// Borrows this integer as a canonical [`Nat`].
    #[must_use]
    fn as_nat(&self) -> Nat<'_>;

    /// Converts from a [`Nat`], returning `None` if `value` does not fit in `Self`.
    #[must_use]
    fn try_from_nat(value: Nat<'_>) -> Option<Self>;

    /// Subtracts `rhs` from `self`, returning `None` on underflow.
    #[must_use]
    fn checked_sub(self, rhs: Self) -> Option<Self>;

    /// Divides `self` by a non-zero 64-bit word, returning `(quotient, remainder)`.
    ///
    /// # Panics
    /// Panics if `divisor == 0`.
    #[must_use]
    fn div_rem_word(self, divisor: u64) -> (Self, u64);

    /// Logical right shift by `bits`.
    ///
    /// Returns zero (`Default::default()`) when `bits` is at or above the bit
    /// width of `Self`.
    #[must_use]
    fn shr(self, bits: u32) -> Self;
}

macro_rules! impl_prim_integer {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl seal::Sealed for $ty {}
            impl Sealed for $ty {}

            impl Integer for $ty {
                #[inline]
                fn as_nat(&self) -> Nat<'_> {
                    Nat::from_u64(u64::from(*self))
                }

                #[inline]
                #[allow(clippy::useless_conversion)]
                fn try_from_nat(value: Nat<'_>) -> Option<Self> {
                    value.to_u64().and_then(|v| Self::try_from(v).ok())
                }

                #[inline]
                fn checked_sub(self, rhs: Self) -> Option<Self> {
                    <$ty>::checked_sub(self, rhs)
                }

                #[inline]
                fn div_rem_word(self, divisor: u64) -> (Self, u64) {
                    assert!(
                        divisor != 0,
                        "Integer::div_rem_word: divisor must be non-zero"
                    );
                    let x = u64::from(self);
                    let q = x / divisor;
                    let r = x % divisor;
                    // Since `divisor >= 1`, `q <= x <= Self::MAX`, so the narrowing cast is exact.
                    #[allow(clippy::cast_possible_truncation)]
                    (q as Self, r)
                }

                #[inline]
                fn shr(self, bits: u32) -> Self {
                    if bits >= <$ty>::BITS {
                        0
                    } else {
                        self >> bits
                    }
                }
            }
        )+
    };
}

impl_prim_integer!(u8, u16, u32, u64);

impl<const L: usize> seal::Sealed for Uint<L> {}
impl<const L: usize> Sealed for Uint<L> {}

impl<const L: usize> Integer for Uint<L> {
    #[inline]
    fn as_nat(&self) -> Nat<'_> {
        const {
            assert!(L >= 2, "Uint<L> requires L >= 2 limbs");
        }
        let _ = Self::LIMBS;
        Nat::from_limbs(self.as_limbs())
    }

    #[inline]
    fn try_from_nat(value: Nat<'_>) -> Option<Self> {
        const {
            assert!(L >= 2, "Uint<L> requires L >= 2 limbs");
        }
        let _ = Self::LIMBS;
        if value.limb_len() > L {
            return None;
        }
        let mut limbs = [0u64; L];
        value.to_le_limbs_into(&mut limbs);
        Some(Self::from_limbs(limbs))
    }

    #[inline]
    fn checked_sub(self, rhs: Self) -> Option<Self> {
        const {
            assert!(L >= 2, "Uint<L> requires L >= 2 limbs");
        }
        let _ = Self::LIMBS;
        Self::checked_sub(self, rhs)
    }

    #[inline]
    fn div_rem_word(self, divisor: u64) -> (Self, u64) {
        const {
            assert!(L >= 2, "Uint<L> requires L >= 2 limbs");
        }
        let _ = Self::LIMBS;
        Self::checked_div_rem_word(self, divisor).expect("Integer::div_rem_word: division by zero")
    }

    #[inline]
    fn shr(self, bits: u32) -> Self {
        const {
            assert!(L >= 2, "Uint<L> requires L >= 2 limbs");
        }
        let _ = Self::LIMBS;
        Self::shr(self, bits)
    }
}
