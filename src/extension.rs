//! Algebraic extension fields [`Extension`] and the [`ExtensionField`] trait.
//!
//! Every [`Extension<S, D>`] has relative degree `D >= 2` over its base field
//! (`Base`), stored either as `[Base::Raw; D]` component arrays (`constant term first`,
//! with LSB-first bit-packed [`FieldBuffer`](crate::FieldBuffer) lanes when
//! `Base` is [`binary::Gf1`](crate::binary::Gf1)) or as a narrowest masked
//! binary word (`u8`..`u64`) for characteristic-two towers up to degree 64.
//!
//! Arithmetic is variable-time and unsuitable for secret data.

pub use crate::field::extension_family::{Extension, ExtensionField};

use crate::Elem;
use crate::int::Nat;
use crate::prime::Mersenne31;

crate::field! {
    /// The quadratic extension $\mathbb{F}_{(2^{31}-1)^2} = \mathbb{F}_{2^{31}-1}\[i\]/(i^2 + 1)$ (`GF((2^31 - 1)^2)`).
    pub QuadMersenne31 = extension(
        Mersenne31,
        [1, 0],
        name = "GF((2^31 - 1)^2)",
        generator = [1, 12],
    );
}

/// Inherent `const fn` arithmetic and norm/conjugate helpers for [`Elem<QuadMersenne31>`].
impl Elem<QuadMersenne31> {
    /// The imaginary unit $i$ satisfying $i^2 = -1$ (`[0, 1]`).
    pub const I: Self = Self::const_from_components([
        Elem::<Mersenne31>::from_raw(0),
        Elem::<Mersenne31>::from_raw(1),
    ]);

    /// Constructs a canonical [`QuadMersenne31`] element from `[re, im]` limbs (`raw mod p` per limb).
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: [u32; 2]) -> Self {
        Self::const_from_components([
            Elem::<Mersenne31>::from_raw(raw[0]),
            Elem::<Mersenne31>::from_raw(raw[1]),
        ])
    }

    /// Returns the canonical `[re, im]` limbs in `const`.
    #[inline]
    #[must_use]
    pub const fn to_raw(self) -> [u32; 2] {
        [self.raw[0].to_raw(), self.raw[1].to_raw()]
    }

    /// Constructs an element from two canonical [`Mersenne31`] components `[re, im]`.
    #[inline]
    #[must_use]
    pub const fn from_components(components: [Elem<Mersenne31>; 2]) -> Self {
        Self::const_from_components(components)
    }

    /// Decomposes this element into `[re, im]` components.
    #[inline]
    #[must_use]
    pub const fn to_components(self) -> [Elem<Mersenne31>; 2] {
        self.raw
    }

    /// Decodes an 8-byte little-endian `[re, im]` encoding in `const`.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 8]) -> Self {
        let re = Elem::<Mersenne31>::from_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let im = Elem::<Mersenne31>::from_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Self::const_from_components([re, im])
    }

    /// Encodes `[re, im]` into an 8-byte little-endian array in `const`.
    #[inline]
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 8] {
        let lo = self.raw[0].to_bytes();
        let hi = self.raw[1].to_bytes();
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }

    /// Returns the Frobenius conjugate $a - bi$ in `const`.
    #[inline]
    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self::const_from_components([self.raw[0], self.raw[1].neg()])
    }

    /// Returns the field norm $a^2 + b^2 \in \mathbb{F}_{2^{31}-1}$ in `const`.
    #[inline]
    #[must_use]
    pub const fn norm(self) -> Elem<Mersenne31> {
        self.raw[0].square().add(self.raw[1].square())
    }

    /// Returns `self` (elements are always kept canonical).
    #[inline]
    #[must_use]
    pub const fn canonical(self) -> Self {
        self
    }

    /// Returns `true` when both components are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.raw[0].is_zero() && self.raw[1].is_zero()
    }

    /// Returns `true` when `self == ONE` (`re == 1`, `im == 0`).
    #[inline]
    #[must_use]
    pub const fn is_one(self) -> bool {
        self.raw[0].is_one() && self.raw[1].is_zero()
    }

    /// Adds two elements in `const`.
    #[inline]
    #[must_use]
    pub const fn add(self, rhs: Self) -> Self {
        Self::const_from_components([self.raw[0].add(rhs.raw[0]), self.raw[1].add(rhs.raw[1])])
    }

    /// Subtracts `rhs` from `self` in `const`.
    #[inline]
    #[must_use]
    pub const fn sub(self, rhs: Self) -> Self {
        Self::const_from_components([self.raw[0].sub(rhs.raw[0]), self.raw[1].sub(rhs.raw[1])])
    }

    /// Negates `self` in `const`.
    #[inline]
    #[must_use]
    pub const fn neg(self) -> Self {
        Self::const_from_components([self.raw[0].neg(), self.raw[1].neg()])
    }

    /// Multiplies `(a + bi)(c + di) = (ac - bd) + (ad + bc)i` in `const`.
    #[inline]
    #[must_use]
    pub const fn mul(self, rhs: Self) -> Self {
        let a = self.raw[0];
        let b = self.raw[1];
        let c = rhs.raw[0];
        let d = rhs.raw[1];
        let ac = a.mul(c);
        let bd = b.mul(d);
        let ad = a.mul(d);
        let bc = b.mul(c);
        Self::const_from_components([ac.sub(bd), ad.add(bc)])
    }

    /// Squares `(a + bi)^2 = (a^2 - b^2) + 2abi` in `const`.
    #[inline]
    #[must_use]
    pub const fn square(self) -> Self {
        let a = self.raw[0];
        let b = self.raw[1];
        let re = a.square().sub(b.square());
        let ab = a.mul(b);
        Self::const_from_components([re, ab.add(ab)])
    }

    /// Multiplicative inverse in `const` (`inv(0) == 0`).
    #[inline]
    #[must_use]
    pub const fn inv(self) -> Self {
        let n = self.norm();
        if n.is_zero() {
            return Self::ZERO;
        }
        let inv_n = n.inv();
        Self::const_from_components([self.raw[0].mul(inv_n), self.raw[1].neg().mul(inv_n)])
    }

    /// Division `self * rhs.inv()` in `const` (`x / 0 == 0`).
    #[inline]
    #[must_use]
    pub const fn div(self, rhs: Self) -> Self {
        self.mul(rhs.inv())
    }

    /// Binary exponentiation `self^exponent` in `const` (`0^0 == 1`).
    #[must_use]
    pub const fn const_pow(self, exponent: Nat<'_>) -> Self {
        let bits = exponent.bits();
        let mut acc = Self::ONE;
        let mut base = self;
        let mut i = 0u32;
        while i < bits {
            if exponent.bit(i) {
                acc = acc.mul(base);
            }
            if i + 1 < bits {
                base = base.square();
            }
            i += 1;
        }
        acc
    }
}
