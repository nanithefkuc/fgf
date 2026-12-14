//! Characteristic-two fields: [`Gf1`], [`Polynomial`], [`Normal`], [`Cantor`],
//! and [`BinaryField`].
//!
//! - [`Gf1`] is $\mathbb{F}_2$ (`GF(2)`), implementing [`PrimeField`](crate::prime::PrimeField)
//!   and [`BinaryField`] without [`FieldBuffer`](crate::FieldBuffer) (bit-packed
//!   buffers live in [`crate::ops::bits`]).
//! - [`Polynomial<S, W>`] covers flat polynomial bases `GF(2)[x]/(P(x))`
//!   for degrees `2..=64` with the narrowest primitive unsigned word `W` (`u8`..`u64`).
//! - [`Normal<S, W>`] and [`Cantor<S, W>`] cover ordered binary bases at degrees
//!   `2`, `4`, and `8` (`W = u8`).
//! - Extensions over a [`BinaryField`] base also implement [`BinaryField`].
//!
//! # Coordinate Conventions for [`Normal`] and [`Cantor`]
//!
//! Within [`fgf::field!`](crate::field!) and [`fgf::elem!`](crate::elem):
//!
//! - Basis seeds (`basis = normal(E)` / `basis = cantor(SEED)`), `elem!`
//!   element literals, `generator = ...`, and extension `relation` leaf
//!   coefficients all use **polynomial-basis coordinate words** over `GF(2)[x]/(P(x))`
//!   and are converted at compile time into the field's own basis.
//! - [`Elem::from_raw`](crate::FieldElem::from_raw),
//!   [`Elem::to_raw`](crate::FieldElem::to_raw), [`FieldBuffer`](crate::FieldBuffer)
//!   lanes, and presentation indices operate directly on the field's **own** raw
//!   basis coordinate words (normal or Cantor coordinates), which generally
//!   differ numerically from polynomial-basis words (for instance, in a degree-8
//!   normal basis, `elem!(N, 1)` equals `Elem::<N>::ONE` while
//!   `Elem::<N>::ONE.to_raw() == 0xff`).
//!
//! Arithmetic is variable-time and unsuitable for secret data.

pub use crate::field::binary_family::{BinaryField, Cantor, Normal, Polynomial};

use crate::Elem;
use crate::int::Nat;

crate::internal_field! {
    /// The degree-one binary prime field $\mathbb{F}_2$ (`GF(2)`), with no [`FieldBuffer`](crate::FieldBuffer).
    pub Gf1 = __gf1(name = "GF(2)", generator = 1);

    /// The AES byte field $\mathbb{F}_{2^8} = \mathbb{F}_2\[x\]/(x^8 + x^4 + x^3 + x + 1)$ (`0x11B`).
    pub Aes8 = binary(
        0x11B,
        name = "GF(2^8)/0x11B",
        generator = 0x03,
        display = bare_binary_hex,
    );

    /// The Reed–Solomon byte field $\mathbb{F}_{2^8} = \mathbb{F}_2\[x\]/(x^8 + x^4 + x^3 + x^2 + 1)$ (`0x11D`).
    pub Rs8 = binary(
        0x11D,
        name = "GF(2^8)/0x11D",
        generator = 0x02,
        display = bare_binary_hex,
    );

    /// Packed degree-16 Rijndael tower extension over [`Aes8`] defined by `t^2 + t + 0x20`.
    pub Rijndael16 = extension(
        Aes8,
        [0x20, 0x01],
        storage = packed,
        name = "GF(2^16)",
        generator = [0x08, 0x01],
        display = bare_binary_hex,
    );

    /// Packed degree-32 Rijndael tower extension over [`Rijndael16`] defined by `t^2 + t + 0x2000`.
    pub Rijndael32 = extension(
        Rijndael16,
        [[0x00, 0x20], [0x01, 0x00]],
        storage = packed,
        name = "GF(2^32)",
        generator = [[0x02, 0x00], [0x01, 0x00]],
        display = bare_binary_hex,
    );

    /// Packed degree-64 Rijndael tower extension over [`Rijndael32`] defined by `t^2 + t + 0x2000_0000`.
    pub Rijndael64 = extension(
        Rijndael32,
        [[0, [0x00, 0x20]], [[0x01, 0x00], 0]],
        storage = packed,
        name = "GF(2^64)",
        generator = [[[0x04, 0x00], 0], [[0x01, 0x00], 0]],
        display = bare_binary_hex,
    );

    /// Canonical Fan–Paar tower degree-2 field over [`Gf1`] defined by `t^2 + t + 1`.
    pub FanPaar2 = extension(
        Gf1,
        [1, 1],
        storage = packed,
        name = "Fan-Paar GF(2^2)",
        generator = [0, 1],
        display = bare_binary_hex,
    );

    /// Canonical Fan–Paar tower degree-4 field over [`FanPaar2`].
    pub FanPaar4 = extension(
        FanPaar2,
        [[1, 0], [0, 1]],
        storage = packed,
        name = "Fan-Paar GF(2^4)",
        generator = [[1, 1], [1, 0]],
        display = bare_binary_hex,
    );

    /// Canonical Fan–Paar tower degree-8 field over [`FanPaar4`].
    pub FanPaar8 = extension(
        FanPaar4,
        [[[1, 0], 0], [0, [1, 0]]],
        storage = packed,
        name = "Fan-Paar GF(2^8)",
        generator = [[[1, 0], [1, 1]], [[0, 1], 0]],
        display = bare_binary_hex,
    );

    /// Canonical Fan–Paar tower degree-16 field over [`FanPaar8`].
    pub FanPaar16 = extension(
        FanPaar8,
        [[[[1, 0], 0], 0], [0, [[1, 0], 0]]],
        storage = packed,
        name = "Fan-Paar GF(2^16)",
        generator = [[[[0, 1], [1, 1]], [[1, 0], [1, 1]]], [[[0, 1], 0], [[0, 1], [1, 1]]]],
        display = bare_binary_hex,
    );

    /// Canonical Fan–Paar tower degree-32 field over [`FanPaar16`].
    pub FanPaar32 = extension(
        FanPaar16,
        [[[[[1, 0], 0], 0], 0], [0, [[[1, 0], 0], 0]]],
        storage = packed,
        name = "Fan-Paar GF(2^32)",
        generator = [
            [[[[0, 1], [0, 1]], [[0, 1], [1, 1]]], [[0, [1, 1]], [[1, 0], 0]]],
            [[[[0, 1], 0], [[0, 1], [1, 1]]], [[[1, 1], 0], 0]],
        ],
        display = bare_binary_hex,
    );

    /// Canonical Fan–Paar tower degree-64 field over [`FanPaar32`].
    pub FanPaar64 = extension(
        FanPaar32,
        [[[[[[1, 0], 0], 0], 0], 0], [0, [[[[1, 0], 0], 0], 0]]],
        storage = packed,
        name = "Fan-Paar GF(2^64)",
        generator = [
            [
                [[[0, [0, 1]], [0, [0, 1]]], [[[1, 0], [1, 1]], [[1, 0], 0]]],
                [[[0, [1, 1]], [[1, 0], [0, 1]]], [[[1, 0], [1, 1]], [0, [1, 1]]]],
            ],
            [
                [[[[1, 0], [1, 1]], 0], [[[1, 1], [1, 0]], [0, [0, 1]]]],
                [[[[1, 1], [1, 1]], 0], [[[1, 1], [1, 0]], 0]],
            ],
        ],
        display = bare_binary_hex,
    );
}

// ---------------------------------------------------------------------------
// Preserved `const fn` arithmetic cores for the shipped binary towers
// ---------------------------------------------------------------------------

#[must_use]
const fn aes8_mul_const(mut a: u8, mut b: u8) -> u8 {
    let mut acc = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b & 1) != 0 {
            acc ^= a;
        }
        let carry = a & 0x80;
        a <<= 1;
        if carry != 0 {
            a ^= 0x1B;
        }
        b >>= 1;
        i += 1;
    }
    acc
}

#[must_use]
const fn aes8_inv_const(a: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    // a^254 via bit-chain squaring: a^(2 + 4 + 8 + 16 + 32 + 64 + 128).
    let a2 = aes8_mul_const(a, a);
    let a4 = aes8_mul_const(a2, a2);
    let a8 = aes8_mul_const(a4, a4);
    let a16 = aes8_mul_const(a8, a8);
    let a32 = aes8_mul_const(a16, a16);
    let a64 = aes8_mul_const(a32, a32);
    let a128 = aes8_mul_const(a64, a64);
    let t = aes8_mul_const(a2, a4);
    let t = aes8_mul_const(t, a8);
    let t = aes8_mul_const(t, a16);
    let t = aes8_mul_const(t, a32);
    let t = aes8_mul_const(t, a64);
    aes8_mul_const(t, a128)
}

#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
const fn rij_mul_const(a: u64, b: u64, bits: u32) -> u64 {
    if bits == 8 {
        return aes8_mul_const(a as u8, b as u8) as u64;
    }
    let h = bits / 2;
    let mask = (1u64 << h) - 1;
    let a0 = a & mask;
    let a1 = (a >> h) & mask;
    let b0 = b & mask;
    let b1 = (b >> h) & mask;
    let c0 = 0x20u64 << (h - 8);
    let p00 = rij_mul_const(a0, b0, h);
    let p11 = rij_mul_const(a1, b1, h);
    let ps = rij_mul_const(a0 ^ a1, b0 ^ b1, h);
    let lo = p00 ^ rij_mul_const(p11, c0, h);
    let hi = ps ^ p00;
    lo | (hi << h)
}

#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
const fn rij_inv_const(a: u64, bits: u32) -> u64 {
    if a == 0 {
        return 0;
    }
    if bits == 8 {
        return aes8_inv_const(a as u8) as u64;
    }
    let h = bits / 2;
    let mask = (1u64 << h) - 1;
    let a0 = a & mask;
    let a1 = (a >> h) & mask;
    let c0 = 0x20u64 << (h - 8);
    let a0_plus_a1 = a0 ^ a1;
    let a1_sq = rij_mul_const(a1, a1, h);
    let norm = rij_mul_const(a0, a0_plus_a1, h) ^ rij_mul_const(a1_sq, c0, h);
    let inv_norm = rij_inv_const(norm, h);
    let lo = rij_mul_const(a0_plus_a1, inv_norm, h);
    let hi = rij_mul_const(a1, inv_norm, h);
    lo | (hi << h)
}

#[must_use]
const fn fp_mul_const(a: u64, b: u64, bits: u32) -> u64 {
    if bits == 1 {
        return (a & 1) & (b & 1);
    }
    let h = bits / 2;
    let mask = (1u64 << h) - 1;
    let a0 = a & mask;
    let a1 = (a >> h) & mask;
    let b0 = b & mask;
    let b1 = (b >> h) & mask;
    let c1 = 1u64 << (h / 2);
    let p00 = fp_mul_const(a0, b0, h);
    let p11 = fp_mul_const(a1, b1, h);
    let ps = fp_mul_const(a0 ^ a1, b0 ^ b1, h);
    let mid = ps ^ p00 ^ p11;
    let lo = p00 ^ p11;
    let hi = mid ^ fp_mul_const(p11, c1, h);
    lo | (hi << h)
}

#[must_use]
const fn fp_inv_const(a: u64, bits: u32) -> u64 {
    if a == 0 {
        return 0;
    }
    if bits == 1 {
        return a & 1;
    }
    let h = bits / 2;
    let mask = (1u64 << h) - 1;
    let a0 = a & mask;
    let a1 = (a >> h) & mask;
    let c1 = 1u64 << (h / 2);
    let conj0 = a0 ^ fp_mul_const(c1, a1, h);
    let a1_sq = fp_mul_const(a1, a1, h);
    let norm = fp_mul_const(a0, conj0, h) ^ a1_sq;
    let inv_norm = fp_inv_const(norm, h);
    let lo = fp_mul_const(conj0, inv_norm, h);
    let hi = fp_mul_const(a1, inv_norm, h);
    lo | (hi << h)
}

#[must_use]
const fn fp_mul_alpha_const(a: u64, bits: u32) -> u64 {
    let h = bits / 2;
    let mask = (1u64 << h) - 1;
    let a0 = a & mask;
    let a1 = (a >> h) & mask;
    let c1 = 1u64 << (h / 2);
    let lo = a1;
    let hi = a0 ^ fp_mul_const(a1, c1, h);
    lo | (hi << h)
}

macro_rules! impl_shipped_binary_tower_const {
    (
        $field:ty,
        $base:ty,
        $w:ty,
        $base_w:ty,
        $ctor:ident,
        $deg:literal,
        $bytes:literal,
        $raw_mask:expr,
        $half_mask:expr,
        $mul_fn:ident,
        $inv_fn:ident
    ) => {
        /// Preserved 4.x inherent `const fn` arithmetic and conversions.
        impl Elem<$field> {
            /// Canonicalizes a raw lane word into `0..2^DEGREE`.
            #[inline]
            #[must_use]
            pub const fn from_raw(raw: $w) -> Self {
                Self::$ctor(raw & $raw_mask)
            }

            /// Returns the canonical raw lane word in `const`.
            #[inline]
            #[must_use]
            pub const fn to_raw(self) -> $w {
                self.raw
            }

            /// Decodes a little-endian byte array into a canonical element in `const`.
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; $bytes]) -> Self {
                Self::from_raw(<$w>::from_le_bytes(bytes))
            }

            /// Encodes this element into a little-endian byte array in `const`.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; $bytes] {
                self.raw.to_le_bytes()
            }

            /// Packs two canonical base-subfield components `[lo, hi]` in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_lossless)]
            pub const fn from_components(components: [Elem<$base>; 2]) -> Self {
                let lo = (components[0].raw as $w) & $half_mask;
                let hi = (components[1].raw as $w) & $half_mask;
                Self::$ctor(lo | (hi << ($deg / 2)))
            }

            /// Splits this element into `[lo, hi]` base-subfield components in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn to_components(self) -> [Elem<$base>; 2] {
                let lo = Elem::<$base>::from_raw((self.raw & $half_mask) as $base_w);
                let hi =
                    Elem::<$base>::from_raw(((self.raw >> ($deg / 2)) & $half_mask) as $base_w);
                [lo, hi]
            }

            /// Returns `self` (already canonicalized).
            #[inline]
            #[must_use]
            pub const fn canonical(self) -> Self {
                self
            }

            /// Returns `true` when `self == 0`.
            #[inline]
            #[must_use]
            pub const fn is_zero(self) -> bool {
                self.raw == 0
            }

            /// Returns `true` when `self == 1`.
            #[inline]
            #[must_use]
            pub const fn is_one(self) -> bool {
                self.raw == 1
            }

            /// Adds two elements in characteristic 2 (`self ^ rhs`) in `const`.
            #[inline]
            #[must_use]
            pub const fn add(self, rhs: Self) -> Self {
                Self::$ctor(self.raw ^ rhs.raw)
            }

            /// Subtracts `rhs` from `self` in characteristic 2 (`self ^ rhs`) in `const`.
            #[inline]
            #[must_use]
            pub const fn sub(self, rhs: Self) -> Self {
                Self::$ctor(self.raw ^ rhs.raw)
            }

            /// Negates `self` in characteristic 2 (`self`) in `const`.
            #[inline]
            #[must_use]
            pub const fn neg(self) -> Self {
                self
            }

            /// Multiplies two elements in `const`.
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
            pub const fn mul(self, rhs: Self) -> Self {
                Self::$ctor($mul_fn(self.raw as u64, rhs.raw as u64, $deg) as $w)
            }

            /// Squares `self` in `const`.
            #[inline]
            #[must_use]
            pub const fn square(self) -> Self {
                self.mul(self)
            }

            /// Computes multiplicative inverse in `const` (`inv(0) == 0`).
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
            pub const fn inv(self) -> Self {
                Self::$ctor($inv_fn(self.raw as u64, $deg) as $w)
            }

            /// Computes `self * rhs.inv()` in `const` (`x / 0 == 0`).
            #[inline]
            #[must_use]
            pub const fn div(self, rhs: Self) -> Self {
                self.mul(rhs.inv())
            }

            /// Raises `self` to `exponent` in `const` (`0^0 == 1`).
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
    };
}

impl_shipped_binary_tower_const!(
    Rijndael16,
    Aes8,
    u16,
    u8,
    const_from_packed_u16,
    16,
    2,
    u16::MAX,
    0xFF,
    rij_mul_const,
    rij_inv_const
);
impl_shipped_binary_tower_const!(
    Rijndael32,
    Rijndael16,
    u32,
    u16,
    const_from_packed_u32,
    32,
    4,
    u32::MAX,
    0xFFFF,
    rij_mul_const,
    rij_inv_const
);
impl_shipped_binary_tower_const!(
    Rijndael64,
    Rijndael32,
    u64,
    u32,
    const_from_packed_u64,
    64,
    8,
    u64::MAX,
    0xFFFF_FFFF,
    rij_mul_const,
    rij_inv_const
);

impl_shipped_binary_tower_const!(
    FanPaar2,
    Gf1,
    u8,
    u8,
    const_from_packed_u8,
    2,
    1,
    0x03,
    0x01,
    fp_mul_const,
    fp_inv_const
);
impl_shipped_binary_tower_const!(
    FanPaar4,
    FanPaar2,
    u8,
    u8,
    const_from_packed_u8,
    4,
    1,
    0x0F,
    0x03,
    fp_mul_const,
    fp_inv_const
);
impl_shipped_binary_tower_const!(
    FanPaar8,
    FanPaar4,
    u8,
    u8,
    const_from_packed_u8,
    8,
    1,
    0xFF,
    0x0F,
    fp_mul_const,
    fp_inv_const
);
impl_shipped_binary_tower_const!(
    FanPaar16,
    FanPaar8,
    u16,
    u8,
    const_from_packed_u16,
    16,
    2,
    u16::MAX,
    0xFF,
    fp_mul_const,
    fp_inv_const
);
impl_shipped_binary_tower_const!(
    FanPaar32,
    FanPaar16,
    u32,
    u16,
    const_from_packed_u32,
    32,
    4,
    u32::MAX,
    0xFFFF,
    fp_mul_const,
    fp_inv_const
);
impl_shipped_binary_tower_const!(
    FanPaar64,
    FanPaar32,
    u64,
    u32,
    const_from_packed_u64,
    64,
    8,
    u64::MAX,
    0xFFFF_FFFF,
    fp_mul_const,
    fp_inv_const
);

impl Elem<FanPaar8> {
    /// Multiplies `self` by the extension indeterminate `alpha` (`0x10`) in `const`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn mul_alpha(self) -> Self {
        Self::const_from_packed_u8(fp_mul_alpha_const(self.raw as u64, 8) as u8)
    }
}

impl Elem<FanPaar16> {
    /// Multiplies `self` by the extension indeterminate `alpha` (`0x0100`) in `const`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn mul_alpha(self) -> Self {
        Self::const_from_packed_u16(fp_mul_alpha_const(self.raw as u64, 16) as u16)
    }
}

impl Elem<FanPaar32> {
    /// Multiplies `self` by the extension indeterminate `alpha` (`0x0001_0000`) in `const`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn mul_alpha(self) -> Self {
        Self::const_from_packed_u32(fp_mul_alpha_const(self.raw as u64, 32) as u32)
    }
}
