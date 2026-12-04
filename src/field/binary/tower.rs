//! The shipped quadratic binary extension instances and their scalar bodies.
//!
//! The Rijndael and Fan-Paar towers are `ExtensionSpec<2>` instances over
//! `a + b*t` with `t^2 + c1*t + c0 = 0`, each carrying its frozen generator
//! and a specialized `const` surface. The public packing convention,
//! identities, and examples live on the [`binary`](crate::binary) facade.

use super::description::BinaryDescription;
use super::poly::{AES, Polynomial};
use crate::field::extension::{Extension, ExtensionSpec, Packed, PackedPadded, Relation};
use crate::field::{Elem, FiniteField, HasGenerator, Validate};

// ---------------------------------------------------------------------------
// Fan-Paar recurrence: the specialized arithmetic of the Wiedemann tower.
//
// Starting from GF(2), each level doubles the degree with
// `X^2 + alpha*X + 1 = 0`, where `alpha` is the previous level's
// indeterminate. Elements pack low component first; these helpers select the
// pinned Fan-Paar strategy inside each wide degree-row body.

#[inline]
const fn fp_low_mask(bits: u32) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

const fn fan_paar_alpha_rec(value: u64, bits: u32) -> u64 {
    if bits == 1 {
        return value & 1;
    }
    let half = bits / 2;
    let a0 = value & fp_low_mask(half);
    let a1 = value >> half;
    a1 | ((a0 ^ fan_paar_alpha_rec(a1, half)) << half)
}

/// Table-free recursive multiplication: the Karatsuba path for every
/// width, including the byte level. The log-table builder below uses this
/// rather than [`fp_multiply`] so table construction never reads the tables.
const fn fp_multiply_rec(lhs: u64, rhs: u64, bits: u32) -> u64 {
    if bits == 1 {
        return lhs & rhs & 1;
    }
    let half = bits / 2;
    let mask = fp_low_mask(half);
    let a0 = lhs & mask;
    let a1 = lhs >> half;
    let b0 = rhs & mask;
    let b1 = rhs >> half;
    let z0 = fp_multiply_rec(a0, b0, half);
    let z2 = fp_multiply_rec(a1, b1, half);
    let z1 = fp_multiply_rec(a0 ^ a1, b0 ^ b1, half) ^ z0 ^ z2;
    (z0 ^ z2) | ((z1 ^ fan_paar_alpha_rec(z2, half)) << half)
}

/// Multiplies by the top-level indeterminate of a Fan-Paar level.
///
/// # Panics
/// Panics unless `bits` is a power of two no greater than 64.
#[must_use]
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub const fn fp_mul_alpha(value: u64, bits: u32) -> u64 {
    match bits {
        1 | 2 | 4 => fan_paar_alpha_rec(value, bits),
        8 => fanpaar8_alpha(value as u8) as u64,
        16 => fanpaar16_alpha(value as u16) as u64,
        32 => fanpaar32_alpha(value as u32) as u64,
        64 => fanpaar64_alpha(value),
        _ => panic!("invalid Fan-Paar degree"),
    }
}

// Log sums for nonzero operands fit the repeated exponent period. The
// sentinel for zero instead sends either operand's product to the zero tail.
const FP_LOG_ZERO: u16 = 2 * 255;
const FP_EXP_LEN: usize = 2 * FP_LOG_ZERO as usize + 1;

#[allow(clippy::cast_possible_truncation)]
const fn fp_build_exp8() -> [u8; FP_EXP_LEN] {
    let mut table = [0u8; FP_EXP_LEN];
    let mut value = 1u8;
    let mut i = 0;
    while i < 255 {
        // A repeated period lets a sum of logs index the table directly.
        table[i] = value;
        table[i + 255] = value;
        // Widening a byte into the tower word is exact.
        #[allow(clippy::cast_lossless)]
        let next = fp_multiply_rec(value as u64, 0x2d, 8);
        // The byte tower closes over one byte.
        let narrowed = next as u8;
        value = narrowed;
        i += 1;
    }
    table
}

// Static storage keeps byte lookups from materializing whole arrays in
// unoptimized builds, including coverage runs.
static FP_EXP8: [u8; FP_EXP_LEN] = fp_build_exp8();

#[allow(clippy::cast_possible_truncation)]
const fn fp_build_log8() -> [u16; 256] {
    let mut table = [FP_LOG_ZERO; 256];
    let mut i = 0;
    while i < 255 {
        table[FP_EXP8[i] as usize] = i as u16;
        i += 1;
    }
    table
}

static FP_LOG8: [u16; 256] = fp_build_log8();

/// Multiplies two Fan-Paar coordinate words.
///
/// # Panics
/// Panics unless `bits` is a power of two no greater than 64.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub const fn fp_multiply(lhs: u64, rhs: u64, bits: u32) -> u64 {
    match bits {
        1 | 2 | 4 => fp_multiply_rec(lhs, rhs, bits),
        8 => fanpaar8_mul(lhs as u8, rhs as u8) as u64,
        16 => fanpaar16_mul(lhs as u16, rhs as u16) as u64,
        32 => fanpaar32_mul(lhs as u32, rhs as u32) as u64,
        64 => fanpaar64_mul(lhs, rhs),
        _ => panic!("invalid Fan-Paar degree"),
    }
}

/// Squares a Fan-Paar coordinate word.
///
/// # Panics
/// Panics unless `bits` is a power of two no greater than 64.
#[must_use]
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub const fn fp_square(value: u64, bits: u32) -> u64 {
    match bits {
        1 => value & 1,
        2 => fanpaar2_square(value as u8) as u64,
        4 => fanpaar4_square(value as u8) as u64,
        8 => fanpaar8_square(value as u8) as u64,
        16 => fanpaar16_square(value as u16) as u64,
        32 => fanpaar32_square(value as u32) as u64,
        64 => fanpaar64_square(value),
        _ => panic!("invalid Fan-Paar degree"),
    }
}

/// Inverts a Fan-Paar coordinate word, with `inv(0) = 0`.
///
/// # Panics
/// Panics unless `bits` is a power of two no greater than 64.
#[must_use]
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub const fn fp_invert(value: u64, bits: u32) -> u64 {
    match bits {
        1 => value & 1,
        2 => fanpaar2_inv(value as u8) as u64,
        4 => fanpaar4_inv(value as u8) as u64,
        8 => fanpaar8_inv(value as u8) as u64,
        16 => fanpaar16_inv(value as u16) as u64,
        32 => fanpaar32_inv(value as u32) as u64,
        64 => fanpaar64_inv(value),
        _ => panic!("invalid Fan-Paar degree"),
    }
}

// ---------------------------------------------------------------------------
// Shipped specs.

/// The Rijndael-rooted extension of the AES field: `t^2 + t + 0x20`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Rijndael16;

impl ExtensionSpec<2> for Rijndael16 {
    type Base = FiniteField<2, 8, Polynomial<AES>>;
    type Storage = Packed<u16>;
    const NAME: &'static str = "GF(2^16)";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 8, Polynomial<AES>>>(&[0x20, 0x01]);
}

/// The Rijndael-rooted extension of Rijndael GF(2^16): `v^2 + v + 0x2000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Rijndael32;

impl ExtensionSpec<2> for Rijndael32 {
    type Base = Rijndael16Field;
    type Storage = Packed<u32>;
    const NAME: &'static str = "GF(2^32)";
    const RELATION: Relation = Relation::from_binary_words::<Rijndael16Field>(&[0x2000, 0x0001]);
}

/// The Rijndael-rooted extension of Rijndael GF(2^32):
/// `w^2 + w + 0x2000_0000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Rijndael64;

impl ExtensionSpec<2> for Rijndael64 {
    type Base = Rijndael32Field;
    type Storage = Packed<u64>;
    const NAME: &'static str = "GF(2^64)";
    const RELATION: Relation =
        Relation::from_binary_words::<Rijndael32Field>(&[0x2000_0000, 0x0000_0001]);
}

/// Fan-Paar GF(2^2) over GF(2): `t^2 + t + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FanPaar2;

impl ExtensionSpec<2> for FanPaar2 {
    type Base = FiniteField<2, 1, Polynomial<3>>;
    type Storage = PackedPadded<u8>;
    const NAME: &'static str = "Fan-Paar GF(2^2)";
    const RELATION: Relation =
        Relation::from_binary_words::<FiniteField<2, 1, Polynomial<3>>>(&[1, 1]);
}

/// Fan-Paar GF(2^4) over Fan-Paar GF(2^2): `t^2 + 0x2*t + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FanPaar4;

impl ExtensionSpec<2> for FanPaar4 {
    type Base = FanPaar2Field;
    type Storage = PackedPadded<u8>;
    const NAME: &'static str = "Fan-Paar GF(2^4)";
    const RELATION: Relation = Relation::from_binary_words::<FanPaar2Field>(&[1, 0x2]);
}

/// Fan-Paar GF(2^8) over Fan-Paar GF(2^4): `t^2 + 0x4*t + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FanPaar8;

impl ExtensionSpec<2> for FanPaar8 {
    type Base = FanPaar4Field;
    type Storage = Packed<u8>;
    const NAME: &'static str = "Fan-Paar GF(2^8)";
    const RELATION: Relation = Relation::from_binary_words::<FanPaar4Field>(&[1, 0x4]);
}

/// Fan-Paar GF(2^16) over Fan-Paar GF(2^8): `t^2 + 0x10*t + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FanPaar16;

impl ExtensionSpec<2> for FanPaar16 {
    type Base = FanPaar8Field;
    type Storage = Packed<u16>;
    const NAME: &'static str = "Fan-Paar GF(2^16)";
    const RELATION: Relation = Relation::from_binary_words::<FanPaar8Field>(&[1, 0x10]);
}

/// Fan-Paar GF(2^32) over Fan-Paar GF(2^16): `t^2 + 0x0100*t + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FanPaar32;

impl ExtensionSpec<2> for FanPaar32 {
    type Base = FanPaar16Field;
    type Storage = Packed<u32>;
    const NAME: &'static str = "Fan-Paar GF(2^32)";
    const RELATION: Relation = Relation::from_binary_words::<FanPaar16Field>(&[1, 0x0100]);
}

/// Fan-Paar GF(2^64) over Fan-Paar GF(2^32): `t^2 + 0x0001_0000*t + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FanPaar64;

impl ExtensionSpec<2> for FanPaar64 {
    type Base = FanPaar32Field;
    type Storage = Packed<u64>;
    const NAME: &'static str = "Fan-Paar GF(2^64)";
    const RELATION: Relation = Relation::from_binary_words::<FanPaar32Field>(&[1, 0x0001_0000]);
}

// The shipped rows, named for the crate's own kernels, tables, and tests.
pub(crate) type Rijndael16Field = FiniteField<2, 16, Extension<Rijndael16, 2>>;
pub(crate) type Rijndael32Field = FiniteField<2, 32, Extension<Rijndael32, 2>>;
pub(crate) type Rijndael64Field = FiniteField<2, 64, Extension<Rijndael64, 2>>;
pub(crate) type FanPaar2Field = FiniteField<2, 2, Extension<FanPaar2, 2>>;
pub(crate) type FanPaar4Field = FiniteField<2, 4, Extension<FanPaar4, 2>>;
pub(crate) type FanPaar8Field = FiniteField<2, 8, Extension<FanPaar8, 2>>;
pub(crate) type FanPaar16Field = FiniteField<2, 16, Extension<FanPaar16, 2>>;
pub(crate) type FanPaar32Field = FiniteField<2, 32, Extension<FanPaar32, 2>>;
pub(crate) type FanPaar64Field = FiniteField<2, 64, Extension<FanPaar64, 2>>;

// The shipped rows' binary descriptions: the descriptor-interpreter bodies
// of the small Fan-Paar rows, the embedding reference ladder, and the
// kernel tests' structural checks.
pub(crate) const RIJNDAEL16_DESC: &BinaryDescription =
    <Rijndael16Field as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION;
pub(crate) const RIJNDAEL32_DESC: &BinaryDescription =
    <Rijndael32Field as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION;
pub(crate) const RIJNDAEL64_DESC: &BinaryDescription =
    <Rijndael64Field as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION;
// Test-only once the small Fan-Paar levels run their fixed-width tables:
// the differential suites read the interpreter bodies as their oracle.
#[cfg(test)]
pub(crate) const FANPAAR2_DESC: &BinaryDescription =
    <FanPaar2Field as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION;
#[cfg(test)]
pub(crate) const FANPAAR4_DESC: &BinaryDescription =
    <FanPaar4Field as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION;
#[cfg(test)]
pub(crate) const FANPAAR8_DESC: &BinaryDescription =
    <FanPaar8Field as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION;

// ---------------------------------------------------------------------------
// Rijndael specialized helpers over concrete bases.
//
// The generic wide-row bodies below delegate to these when the description
// matches the pinned Rijndael presentation, keeping the existing tower
// arithmetic (Karatsuba with the relation fold, single base inversion).

#[inline]
const fn aes_mul(a: u8, b: u8) -> u8 {
    Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(a)
        .mul(Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(b))
        .to_raw()
}

#[inline]
const fn aes_square(a: u8) -> u8 {
    let e = Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(a);
    e.mul(e).to_raw()
}

#[inline]
const fn aes_inv(a: u8) -> u8 {
    Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(a)
        .inv()
        .to_raw()
}

#[inline]
const fn aes_sqrt(a: u8) -> u8 {
    Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(a)
        .sqrt()
        .to_raw()
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael16_mul(a: u16, b: u16) -> u16 {
    let (x0, x1) = (a as u8, (a >> 8) as u8);
    let (y0, y1) = (b as u8, (b >> 8) as u8);
    let ac = aes_mul(x0, y0);
    let bd = aes_mul(x1, y1);
    let lo = ac ^ aes_mul(0x20, bd);
    let hi = aes_mul(x0 ^ x1, y0 ^ y1) ^ ac;
    (lo as u16) | ((hi as u16) << 8)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael16_square(a: u16) -> u16 {
    let (x0, x1) = (a as u8, (a >> 8) as u8);
    let x02 = aes_square(x0);
    let x12 = aes_square(x1);
    let lo = x02 ^ aes_mul(0x20, x12);
    (lo as u16) | ((x12 as u16) << 8)
}

// The square root inverts `(a, b) -> (a^2 + c0*b^2, b^2)`: the high
// component is a base square root, and the low one is a base square root of
// `u ^ c0*v` with `v` the high component's square.
// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael16_sqrt(a: u16) -> u16 {
    let (u, v) = (a as u8, (a >> 8) as u8);
    let hi = aes_sqrt(v);
    let lo = aes_sqrt(u ^ aes_mul(0x20, v));
    (lo as u16) | ((hi as u16) << 8)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael16_inv(a: u16) -> u16 {
    if a == 0 {
        return 0;
    }
    let (x0, x1) = (a as u8, (a >> 8) as u8);
    let x02 = aes_square(x0);
    let x12 = aes_square(x1);
    let middle = aes_mul(x0, x1);
    let norm = x02 ^ middle ^ aes_mul(0x20, x12);
    let ni = aes_inv(norm);
    let lo = aes_mul(x0 ^ x1, ni);
    let hi = aes_mul(x1, ni);
    (lo as u16) | ((hi as u16) << 8)
}

// Rijndael helpers one level up: schoolbook over the concrete subfield
// with the level's relation, so the instance bodies stay raw-word code.

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael32_mul(a: u32, b: u32) -> u32 {
    let x0 = Elem::<Rijndael16Field>::from_raw(a as u16);
    let x1 = Elem::<Rijndael16Field>::from_raw((a >> 16) as u16);
    let y0 = Elem::<Rijndael16Field>::from_raw(b as u16);
    let y1 = Elem::<Rijndael16Field>::from_raw((b >> 16) as u16);
    let ac = x0.mul(y0);
    let bd = x1.mul(y1);
    let lo = ac.add(Elem::<Rijndael16Field>::from_raw(0x2000).mul(bd));
    let hi = x0.add(x1).mul(y0.add(y1)).add(ac);
    (lo.to_raw() as u32) | ((hi.to_raw() as u32) << 16)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael32_square(a: u32) -> u32 {
    let x0 = Elem::<Rijndael16Field>::from_raw(a as u16);
    let x1 = Elem::<Rijndael16Field>::from_raw((a >> 16) as u16);
    let x02 = x0.square();
    let x12 = x1.square();
    let lo = x02.add(Elem::<Rijndael16Field>::from_raw(0x2000).mul(x12));
    (lo.to_raw() as u32) | ((x12.to_raw() as u32) << 16)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael32_sqrt(a: u32) -> u32 {
    let (u, v) = (a as u16, (a >> 16) as u16);
    let hi = rijndael16_sqrt(v);
    let lo = rijndael16_sqrt(u ^ rijndael16_mul(0x2000, v));
    (lo as u32) | ((hi as u32) << 16)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael32_inv(a: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let x0 = Elem::<Rijndael16Field>::from_raw(a as u16);
    let x1 = Elem::<Rijndael16Field>::from_raw((a >> 16) as u16);
    let delta = Elem::<Rijndael16Field>::from_raw(0x2000);
    let norm = x0.square().add(x0.mul(x1)).add(delta.mul(x1.square()));
    let ni = norm.inv();
    let lo = x0.add(x1).mul(ni);
    let hi = x1.mul(ni);
    (lo.to_raw() as u32) | ((hi.to_raw() as u32) << 16)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael64_mul(a: u64, b: u64) -> u64 {
    let x0 = Elem::<Rijndael32Field>::from_raw(a as u32);
    let x1 = Elem::<Rijndael32Field>::from_raw((a >> 32) as u32);
    let y0 = Elem::<Rijndael32Field>::from_raw(b as u32);
    let y1 = Elem::<Rijndael32Field>::from_raw((b >> 32) as u32);
    let ac = x0.mul(y0);
    let bd = x1.mul(y1);
    let lo = ac.add(Elem::<Rijndael32Field>::from_raw(0x2000_0000).mul(bd));
    let hi = x0.add(x1).mul(y0.add(y1)).add(ac);
    (lo.to_raw() as u64) | ((hi.to_raw() as u64) << 32)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael64_square(a: u64) -> u64 {
    let x0 = Elem::<Rijndael32Field>::from_raw(a as u32);
    let x1 = Elem::<Rijndael32Field>::from_raw((a >> 32) as u32);
    let x02 = x0.square();
    let x12 = x1.square();
    let lo = x02.add(Elem::<Rijndael32Field>::from_raw(0x2000_0000).mul(x12));
    (lo.to_raw() as u64) | ((x12.to_raw() as u64) << 32)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael64_sqrt(a: u64) -> u64 {
    let (u, v) = (a as u32, (a >> 32) as u32);
    let hi = rijndael32_sqrt(v);
    let lo = rijndael32_sqrt(u ^ rijndael32_mul(0x2000_0000, v));
    (lo as u64) | ((hi as u64) << 32)
}

// Splitting the raw word into halves: the truncation IS the operation.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn rijndael64_inv(a: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    let x0 = Elem::<Rijndael32Field>::from_raw(a as u32);
    let x1 = Elem::<Rijndael32Field>::from_raw((a >> 32) as u32);
    let delta = Elem::<Rijndael32Field>::from_raw(0x2000_0000);
    let norm = x0.square().add(x0.mul(x1)).add(delta.mul(x1.square()));
    let ni = norm.inv();
    let lo = x0.add(x1).mul(ni);
    let hi = x1.mul(ni);
    (lo.to_raw() as u64) | ((hi.to_raw() as u64) << 32)
}

// ---------------------------------------------------------------------------
// Fan-Paar bodies at each instance's raw width.
//
// The fixed-width quadratic steps call their direct subfield. The byte
// leaf uses tables generated from the same coordinate convention.

#[allow(clippy::cast_possible_truncation)]
static FP_ALPHA8: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = fan_paar_alpha_rec(i as u64, 8) as u8;
        i += 1;
    }
    table
};

#[allow(clippy::cast_possible_truncation)]
static FP_SQUARE8: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = fp_multiply_rec(i as u64, i as u64, 8) as u8;
        i += 1;
    }
    table
};

static FP_INVERSE8: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 1;
    while i < 256 {
        table[i] = FP_EXP8[255 - FP_LOG8[i] as usize];
        i += 1;
    }
    table
};

#[inline]
const fn fanpaar8_alpha(value: u8) -> u8 {
    FP_ALPHA8[value as usize]
}

#[inline(always)]
pub(crate) const fn fanpaar8_mul(lhs: u8, rhs: u8) -> u8 {
    let log = (FP_LOG8[lhs as usize] as usize).wrapping_add(FP_LOG8[rhs as usize] as usize);
    FP_EXP8[log]
}

#[inline]
const fn fanpaar8_square(value: u8) -> u8 {
    FP_SQUARE8[value as usize]
}

#[inline]
pub(crate) const fn fanpaar8_inv(value: u8) -> u8 {
    FP_INVERSE8[value as usize]
}

macro_rules! fan_paar_level {
    ($raw:ty, $base:ty, $alpha:ident, $mul:ident, $square:ident, $inv:ident,
     $base_alpha:ident, $base_mul:ident, $base_square:ident, $base_inv:ident) => {
        #[inline]
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        const fn $alpha(value: $raw) -> $raw {
            let hi = (value >> <$base>::BITS) as $base;
            (hi as $raw) | (((value as $base ^ $base_alpha(hi)) as $raw) << <$base>::BITS)
        }

        #[inline]
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        pub(crate) const fn $mul(a: $raw, b: $raw) -> $raw {
            let (a0, a1) = (a as $base, (a >> <$base>::BITS) as $base);
            let (b0, b1) = (b as $base, (b >> <$base>::BITS) as $base);
            let ac = $base_mul(a0, b0);
            let bd = $base_mul(a1, b1);
            let lo = ac ^ bd;
            let hi = $base_mul(a0 ^ a1, b0 ^ b1) ^ lo ^ $base_alpha(bd);
            (lo as $raw) | ((hi as $raw) << <$base>::BITS)
        }

        #[inline]
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        const fn $square(value: $raw) -> $raw {
            let a = $base_square(value as $base);
            let b = $base_square((value >> <$base>::BITS) as $base);
            ((a ^ b) as $raw) | (($base_alpha(b) as $raw) << <$base>::BITS)
        }

        #[inline]
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        pub(crate) const fn $inv(value: $raw) -> $raw {
            let (a, b) = (value as $base, (value >> <$base>::BITS) as $base);
            let conjugate = a ^ $base_alpha(b);
            let norm_inv = $base_inv($base_mul(a, conjugate) ^ $base_square(b));
            ($base_mul(norm_inv, conjugate) as $raw)
                | (($base_mul(norm_inv, b) as $raw) << <$base>::BITS)
        }
    };
}

fan_paar_level!(
    u16,
    u8,
    fanpaar16_alpha,
    fanpaar16_mul,
    fanpaar16_square,
    fanpaar16_inv,
    fanpaar8_alpha,
    fanpaar8_mul,
    fanpaar8_square,
    fanpaar8_inv
);
fan_paar_level!(
    u32,
    u16,
    fanpaar32_alpha,
    fanpaar32_mul,
    fanpaar32_square,
    fanpaar32_inv,
    fanpaar16_alpha,
    fanpaar16_mul,
    fanpaar16_square,
    fanpaar16_inv
);
fan_paar_level!(
    u64,
    u32,
    fanpaar64_alpha,
    fanpaar64_mul,
    fanpaar64_square,
    fanpaar64_inv,
    fanpaar32_alpha,
    fanpaar32_mul,
    fanpaar32_square,
    fanpaar32_inv
);

// The two smallest Fan-Paar levels are complete tables: GF(2^2) holds four
// elements and GF(2^4) sixteen, so the compile-time recursion turns into a
// direct byte lookup, and the descriptor interpreter drops out of the hot
// path. The masks keep dirty high bits out of the indexing, matching
// `canonical`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP2_MUL: [[u8; 4]; 4] = {
    let mut table = [[0u8; 4]; 4];
    let mut a = 0;
    while a < 4 {
        let mut b = 0;
        while b < 4 {
            table[a][b] = fp_multiply_rec(a as u64, b as u64, 2) as u8;
            b += 1;
        }
        a += 1;
    }
    table
};

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP2_INV: [u8; 4] = {
    let mut table = [0u8; 4];
    let mut a = 1;
    while a < 4 {
        let mut b = 1;
        while b < 4 {
            if fp_multiply_rec(a as u64, b as u64, 2) == 1 {
                table[a] = b as u8;
            }
            b += 1;
        }
        a += 1;
    }
    table
};

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP4_MUL: [[u8; 16]; 16] = {
    let mut table = [[0u8; 16]; 16];
    let mut a = 0;
    while a < 16 {
        let mut b = 0;
        while b < 16 {
            table[a][b] = fp_multiply_rec(a as u64, b as u64, 4) as u8;
            b += 1;
        }
        a += 1;
    }
    table
};

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP4_INV: [u8; 16] = {
    let mut table = [0u8; 16];
    let mut a = 1;
    while a < 16 {
        let mut b = 1;
        while b < 16 {
            if fp_multiply_rec(a as u64, b as u64, 4) == 1 {
                table[a] = b as u8;
            }
            b += 1;
        }
        a += 1;
    }
    table
};

#[inline(always)]
pub(crate) const fn fanpaar2_mul(a: u8, b: u8) -> u8 {
    FP2_MUL[(a & 0x3) as usize][(b & 0x3) as usize]
}

#[inline(always)]
pub(crate) const fn fanpaar2_square(a: u8) -> u8 {
    fanpaar2_mul(a, a)
}

#[inline(always)]
pub(crate) const fn fanpaar2_inv(a: u8) -> u8 {
    FP2_INV[(a & 0x3) as usize]
}

#[inline(always)]
pub(crate) const fn fanpaar4_mul(a: u8, b: u8) -> u8 {
    FP4_MUL[(a & 0xF) as usize][(b & 0xF) as usize]
}

#[inline(always)]
pub(crate) const fn fanpaar4_square(a: u8) -> u8 {
    fanpaar4_mul(a, a)
}

#[inline(always)]
pub(crate) const fn fanpaar4_inv(a: u8) -> u8 {
    FP4_INV[(a & 0xF) as usize]
}

// The square roots of the three smallest levels are complete tables: squaring
// is a bijection on each, so inverting it is one indexed load. The masks keep
// dirty high bits out of the indexing, matching `canonical`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP2_SQRT: [u8; 4] = {
    let mut table = [0u8; 4];
    let mut i = 0;
    while i < 4 {
        table[fp_multiply_rec(i as u64, i as u64, 2) as usize] = i as u8;
        i += 1;
    }
    table
};

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP4_SQRT: [u8; 16] = {
    let mut table = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        table[fp_multiply_rec(i as u64, i as u64, 4) as usize] = i as u8;
        i += 1;
    }
    table
};

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]
static FP8_SQRT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        table[fp_multiply_rec(i as u64, i as u64, 8) as usize] = i as u8;
        i += 1;
    }
    table
};

/// The inverse of one level's `mul_alpha`.
///
/// `mul_alpha(x0 + x1*t) = x1 + (x0 + alpha(x1))*t`, so the inverse of
/// `y0 + y1*t` is `(y1 + alpha(y0)) + y0*t`.
const fn fp_inv_alpha(value: u64, bits: u32) -> u64 {
    let half = bits / 2;
    let low = value & fp_low_mask(half);
    let high = (value >> half) & fp_low_mask(half);
    (high ^ fp_mul_alpha(low, half)) | (low << half)
}

#[inline]
pub(crate) const fn fanpaar2_sqrt(a: u8) -> u8 {
    FP2_SQRT[(a & 0x3) as usize]
}

#[inline]
pub(crate) const fn fanpaar4_sqrt(a: u8) -> u8 {
    FP4_SQRT[(a & 0xF) as usize]
}

#[inline]
pub(crate) const fn fanpaar8_sqrt(a: u8) -> u8 {
    FP8_SQRT[a as usize]
}

// Above the byte level the square is `(a^2 + b^2) + alpha(b^2)*t`, so the
// high component recovers `b^2` through the exact inverse of `mul_alpha` and
// the low component is `a^2`; each half then takes its own square root.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub(crate) const fn fanpaar16_sqrt(a: u16) -> u16 {
    let lo = (a & 0xFF) as u64;
    let hi = (a >> 8) as u64;
    let high_square = fp_inv_alpha(hi, 8);
    let high = fanpaar8_sqrt(high_square as u8);
    let low = fanpaar8_sqrt((lo ^ high_square) as u8);
    (low as u16) | ((high as u16) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub(crate) const fn fanpaar32_sqrt(a: u32) -> u32 {
    let lo = (a & 0xFFFF) as u64;
    let hi = (a >> 16) as u64;
    let high_square = fp_inv_alpha(hi, 16);
    let high = fanpaar16_sqrt(high_square as u16);
    let low = fanpaar16_sqrt((lo ^ high_square) as u16);
    (low as u32) | ((high as u32) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn fanpaar64_sqrt(a: u64) -> u64 {
    let lo = a & 0xFFFF_FFFF;
    let hi = a >> 32;
    let high_square = fp_inv_alpha(hi, 32);
    let high = fanpaar32_sqrt(high_square as u32);
    let low = fanpaar32_sqrt((lo ^ high_square) as u32);
    (low as u64) | ((high as u64) << 32)
}

// ---------------------------------------------------------------------------
// Instance const surfaces and generators.

/// Emit the inherent `const` surface of one shipped instance: construction,
/// bytes, and arithmetic over the instance's specialized bodies.
macro_rules! instance_surface {
    (
        $field:ty, $raw:ty, $bytes:literal, mask: $mask:expr,
        mul: $mul:path, square: $square:path, sqrt: $sqrt:path, inv: $inv:path
    ) => {
        impl Elem<$field> {
            /// Wraps a raw storage word, keeping the coordinate bits.
            #[inline]
            #[must_use]
            pub const fn from_raw(value: $raw) -> Self {
                let () = Validate::<$field>::OK;
                Elem { raw: value & $mask }
            }

            /// Decodes the stable little-endian representation, discarding
            /// the bits outside the coordinate span like [`Elem::from_raw`].
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; $bytes]) -> Self {
                Self::from_raw(<$raw>::from_le_bytes(bytes))
            }

            /// Encodes to the stable little-endian representation.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; $bytes] {
                self.raw.to_le_bytes()
            }

            /// Field addition. Identical to subtraction and to bitwise XOR.
            #[inline]
            #[must_use]
            pub const fn add(self, rhs: Self) -> Self {
                Elem {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field subtraction. Identical to [`Elem::add`](Self::add).
            #[inline]
            #[must_use]
            pub const fn sub(self, rhs: Self) -> Self {
                self.add(rhs)
            }

            /// Additive inverse. The identity: `x + x = 0`.
            #[inline]
            #[must_use]
            pub const fn neg(self) -> Self {
                self
            }

            /// Field multiplication.
            #[inline]
            #[must_use]
            pub const fn mul(self, rhs: Self) -> Self {
                Elem {
                    raw: $mul(self.raw, rhs.raw),
                }
            }

            /// Squares the element.
            #[inline]
            #[must_use]
            pub const fn square(self) -> Self {
                Elem {
                    raw: $square(self.raw),
                }
            }

            /// Returns the unique square root of the element.
            ///
            /// In characteristic two squaring is a field automorphism, so
            /// every element has exactly one square root and `sqrt(0) == 0`.
            #[inline]
            #[must_use]
            pub const fn sqrt(self) -> Self {
                Elem {
                    raw: $sqrt(self.raw),
                }
            }

            /// Multiplicative inverse. Maps zero to zero by crate convention.
            #[inline]
            #[must_use]
            pub const fn inv(self) -> Self {
                Elem {
                    raw: $inv(self.raw),
                }
            }

            /// Field division. Returns zero when either operand is zero.
            #[inline]
            #[must_use]
            pub const fn div(self, rhs: Self) -> Self {
                if self.raw == 0 || rhs.raw == 0 {
                    return Self::ZERO;
                }
                self.mul(rhs.inv())
            }

            /// Raises to an unsigned integer power. `pow(_, 0) == ONE`.
            #[must_use]
            pub const fn pow(self, mut exponent: u128) -> Self {
                let mut base = self;
                let mut result = Self::ONE;
                while exponent != 0 {
                    if exponent & 1 != 0 {
                        result = result.mul(base);
                    }
                    base = base.square();
                    exponent >>= 1;
                }
                result
            }

            /// The canonical representative of this element: the element
            /// itself, since storage is canonical by construction.
            #[inline]
            #[must_use]
            pub const fn canonical(self) -> Self {
                self
            }

            /// Whether this element is the additive identity.
            #[inline]
            #[must_use]
            pub const fn is_zero(self) -> bool {
                self.raw == 0
            }

            /// Whether this element is the multiplicative identity.
            #[inline]
            #[must_use]
            pub const fn is_one(self) -> bool {
                self.raw == Self::ONE.raw
            }
        }
    };
}

/// Emit the component conversions of one wide instance, matching
/// [`ExtensionField<2>`](crate::extension::ExtensionField) as `const` methods.
macro_rules! instance_components {
    ($field:ty, $base:ty, $raw:ty, $baseraw:ty, $half:literal) => {
        impl Elem<$field> {
            /// Constructs `a + b*t` from its base-field components `[a, b]`.
            #[inline]
            #[must_use]
            pub const fn from_components(components: [Elem<$base>; 2]) -> Self {
                // Widening a component word into its half is exact.
                #[allow(clippy::cast_lossless)]
                let raw = (components[0].raw as $raw) | ((components[1].raw as $raw) << $half);
                Elem { raw }
            }

            /// The components `[a, b]` of `a + b*t`.
            #[inline]
            #[must_use]
            // Splitting the raw word into halves: the truncation IS the
            // operation.
            #[allow(clippy::cast_possible_truncation)]
            pub const fn to_components(self) -> [Elem<$base>; 2] {
                [
                    Elem {
                        raw: self.raw as $baseraw,
                    },
                    Elem {
                        raw: (self.raw >> $half) as $baseraw,
                    },
                ]
            }
        }
    };
}

/// Emit one instance's generator, proven to full multiplicative order in
/// const against the prime factors of the group order.
macro_rules! instance_generator {
    ($field:ty, $raw:ty, $generator:literal, $order:expr, $factors:expr) => {
        impl super::super::private::GeneratorRaw for $field {
            const GENERATOR_RAW: $raw = {
                // Direct storage construction keeps the proof independent
                // of `Elem::GENERATOR`, which reads this constant.
                let g = Elem::<$field> { raw: $generator };
                let one = Elem::<$field>::ONE;
                let order: u128 = $order;
                let factors: &[u128] = $factors;
                assert!(
                    g.pow(order).raw == one.raw,
                    "shipped generator does not have full order"
                );
                let mut i = 0;
                while i < factors.len() {
                    assert!(
                        g.pow(order / factors[i]).raw != one.raw,
                        "shipped generator does not have full order"
                    );
                    i += 1;
                }
                $generator
            };
        }

        impl HasGenerator for $field {}
    };
}

instance_surface!(Rijndael16Field, u16, 2, mask: u16::MAX,
    mul: rijndael16_mul, square: rijndael16_square, sqrt: rijndael16_sqrt,
    inv: rijndael16_inv);
instance_surface!(Rijndael32Field, u32, 4, mask: u32::MAX,
    mul: rijndael32_mul, square: rijndael32_square, sqrt: rijndael32_sqrt,
    inv: rijndael32_inv);
instance_surface!(Rijndael64Field, u64, 8, mask: u64::MAX,
    mul: rijndael64_mul, square: rijndael64_square, sqrt: rijndael64_sqrt,
    inv: rijndael64_inv);
instance_surface!(FanPaar2Field, u8, 1, mask: 0x3,
    mul: fanpaar2_mul, square: fanpaar2_square, sqrt: fanpaar2_sqrt,
    inv: fanpaar2_inv);
instance_surface!(FanPaar4Field, u8, 1, mask: 0xF,
    mul: fanpaar4_mul, square: fanpaar4_square, sqrt: fanpaar4_sqrt,
    inv: fanpaar4_inv);
instance_surface!(FanPaar8Field, u8, 1, mask: u8::MAX,
    mul: fanpaar8_mul, square: fanpaar8_square, sqrt: fanpaar8_sqrt,
    inv: fanpaar8_inv);
instance_surface!(FanPaar16Field, u16, 2, mask: u16::MAX,
    mul: fanpaar16_mul, square: fanpaar16_square, sqrt: fanpaar16_sqrt,
    inv: fanpaar16_inv);
instance_surface!(FanPaar32Field, u32, 4, mask: u32::MAX,
    mul: fanpaar32_mul, square: fanpaar32_square, sqrt: fanpaar32_sqrt,
    inv: fanpaar32_inv);
instance_surface!(FanPaar64Field, u64, 8, mask: u64::MAX,
    mul: fanpaar64_mul, square: fanpaar64_square, sqrt: fanpaar64_sqrt,
    inv: fanpaar64_inv);

instance_components!(Rijndael16Field, FiniteField<2, 8, Polynomial<AES>>, u16, u8, 8);
instance_components!(Rijndael32Field, Rijndael16Field, u32, u16, 16);
instance_components!(Rijndael64Field, Rijndael32Field, u64, u32, 32);
instance_components!(FanPaar16Field, FanPaar8Field, u16, u8, 8);
instance_components!(FanPaar32Field, FanPaar16Field, u32, u16, 16);
instance_components!(FanPaar64Field, FanPaar32Field, u64, u32, 32);

instance_generator!(
    Rijndael16Field,
    u16,
    0x0108,
    (1u128 << 16) - 1,
    &[3, 5, 17, 257]
);
instance_generator!(
    Rijndael32Field,
    u32,
    0x0001_0002,
    (1u128 << 32) - 1,
    &[3, 5, 17, 257, 65_537]
);
instance_generator!(
    Rijndael64Field,
    u64,
    0x0000_0001_0000_0004,
    (1u128 << 64) - 1,
    &[3, 5, 17, 257, 641, 65_537, 6_700_417]
);
instance_generator!(FanPaar2Field, u8, 0x2, 3, &[3]);
instance_generator!(FanPaar4Field, u8, 0x7, 15, &[3, 5]);
instance_generator!(FanPaar8Field, u8, 0x2d, 255, &[3, 5, 17]);
instance_generator!(
    FanPaar16Field,
    u16,
    0xe2de,
    (1u128 << 16) - 1,
    &[3, 5, 17, 257]
);
instance_generator!(
    FanPaar32Field,
    u32,
    0x03e2_1cea,
    (1u128 << 32) - 1,
    &[3, 5, 17, 257, 65_537]
);
instance_generator!(
    FanPaar64Field,
    u64,
    0x070f_870d_cd9c_1d88,
    (1u128 << 64) - 1,
    &[3, 5, 17, 257, 641, 65_537, 6_700_417]
);

// Multiply by the tower indeterminate, for the nibble-table builders that
// resolve Fan-Paar factors in coefficient preparation.

impl Elem<FanPaar8Field> {
    /// Multiplies by this level's indeterminate `X`.
    #[inline]
    #[must_use]
    pub const fn mul_alpha(self) -> Self {
        Elem {
            raw: fanpaar8_alpha(self.raw),
        }
    }
}

impl Elem<FanPaar16Field> {
    /// Multiplies by this level's indeterminate `X`.
    #[inline]
    #[must_use]
    pub const fn mul_alpha(self) -> Self {
        Elem {
            raw: fanpaar16_alpha(self.raw),
        }
    }
}

impl Elem<FanPaar32Field> {
    /// Multiplies by this level's indeterminate `X`.
    #[inline]
    #[must_use]
    pub const fn mul_alpha(self) -> Self {
        Elem {
            raw: fanpaar32_alpha(self.raw),
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec;
    use std::vec::Vec;

    use super::*;
    use crate::field::private::RawArithmetic;
    use crate::field::{Field, FieldElem};

    /// Independent schoolbook product over one degree-16 instance's base,
    /// reducing `(a + b t)(c + d t)` by `t^2 = c1 t + c0` with the base's
    /// own description, never the instance formulas under test.
    #[allow(clippy::cast_possible_truncation)]
    fn schoolbook16(base: &BinaryDescription, x: u16, y: u16, c1: u64, c0: u64) -> u16 {
        let mul = |p: u8, q: u8| base.mul(u64::from(p), u64::from(q)) as u8;
        let (a0, a1) = (x as u8, (x >> 8) as u8);
        let (b0, b1) = (y as u8, (y >> 8) as u8);
        let ac = mul(a0, b0);
        let bd = mul(a1, b1);
        let ad = mul(a0, b1);
        let bc = mul(a1, b0);
        let lo = ac ^ mul(c0 as u8, bd);
        let hi = ad ^ bc ^ mul(c1 as u8, bd);
        u16::from_le_bytes([lo, hi])
    }

    #[allow(clippy::cast_possible_truncation)]
    fn tower_sample16(seeds: &[u16]) -> Vec<u16> {
        let mut values = vec![0u16, 1, 2, 0x00ff, 0x0100, 0xff00, 0xffff];
        values.extend_from_slice(seeds);
        let mut state = 0x0123_4567_89ab_cdefu64;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            values.push((state >> 32) as u16);
        }
        values
    }

    /// The const product and the `Field` product of one degree-16 instance
    /// both match the schoolbook reference.
    fn check_matches_schoolbook16<F: Field<Raw = u16>>(
        mul: fn(u16, u16) -> u16,
        base: &BinaryDescription,
        c1: u64,
        c0: u64,
        generator: u16,
    ) {
        for &x in &tower_sample16(&[generator]) {
            for &y in &tower_sample16(&[generator]) {
                let want = schoolbook16(base, x, y, c1, c0);
                assert_eq!(mul(x, y), want, "const {x:04x} * {y:04x}");
                assert_eq!(F::mul_raw(x, y), want, "Field {x:04x} * {y:04x}");
            }
        }
    }

    macro_rules! check_field_laws16 {
        ($field:ty, $generator:expr) => {{
            let one = Elem::<$field>::ONE;
            for &x in &tower_sample16(&[$generator]) {
                let a = Elem::<$field>::from_raw(x);
                assert_eq!(a.add(a), Elem::<$field>::ZERO);
                assert_eq!(a.mul(one), a);
                assert_eq!(a.square(), a.mul(a));
                if !a.is_zero() {
                    assert_eq!(a.mul(a.inv()), one);
                }
                assert_eq!(a.div(Elem::<$field>::ZERO), Elem::<$field>::ZERO);
                assert_eq!(a.pow(0), one);
            }
        }};
    }

    macro_rules! check_generator_order16 {
        ($field:ty, $factors:expr) => {{
            let g = Elem::<$field>::GENERATOR;
            assert_eq!(g.pow(65_535), Elem::<$field>::ONE);
            for &q in $factors {
                assert_ne!(g.pow(65_535 / q), Elem::<$field>::ONE);
            }
        }};
    }

    #[test]
    fn rijndael16_matches_schoolbook() {
        check_matches_schoolbook16::<Rijndael16Field>(
            rijndael16_mul,
            <FiniteField<2, 8, Polynomial<AES>> as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION,
            1,
            0x20,
            0x0108,
        );
    }

    #[test]
    fn rijndael16_field_laws() {
        check_field_laws16!(Rijndael16Field, 0x0108);
    }

    #[test]
    fn rijndael16_generator_order() {
        check_generator_order16!(Rijndael16Field, &[3u128, 5, 17, 257]);
    }

    #[test]
    fn fanpaar16_matches_schoolbook() {
        check_matches_schoolbook16::<FanPaar16Field>(fanpaar16_mul, FANPAAR8_DESC, 0x10, 1, 0xe2de);
    }

    #[test]
    fn fanpaar16_field_laws() {
        check_field_laws16!(FanPaar16Field, 0xe2de);
    }

    #[test]
    fn fanpaar16_generator_order() {
        check_generator_order16!(FanPaar16Field, &[3u128, 5, 17, 257]);
    }

    #[test]
    fn fanpaar_log_tables_reserve_the_zero_sentinel() {
        // Zero has no discrete logarithm; its slot holds the sentinel, and
        // the repeated-period tail it indexes is all zero.
        assert_eq!(FP_LOG8[0], FP_LOG_ZERO);
        assert!(
            FP_EXP8[usize::from(FP_LOG_ZERO)..]
                .iter()
                .all(|&byte| byte == 0)
        );
    }

    #[test]
    fn fanpaar_small_levels_match_recurrence() {
        // Known Wiedemann vectors, independent of the descriptor interpreter.
        assert_eq!(fp_multiply(0b10, 0b11, 2), 0b01);
        assert_eq!(fp_square(0x10, 8), 0x41);
        assert_eq!(fp_invert(0b0100, 4), 0b0110);
        assert_eq!(fp_invert(0x10, 8), 0x14);
        // Every level satisfies its defining quadratic.
        for bits in [2u32, 4, 8, 16, 32, 64] {
            let half = bits / 2;
            let generator = 1u64 << half;
            let sub = if half == 1 { 1 } else { 1u64 << (half / 2) };
            assert_eq!(fp_square(generator, bits), 1 | (sub << half));
        }
        // Small instance elements agree with the recurrence, through the
        // const surface and the `Field` body alike.
        for x in 0..4u8 {
            for y in 0..4u8 {
                let want = fp_multiply(u64::from(x), u64::from(y), 2);
                let got = Elem::<FanPaar2Field>::from_raw(x)
                    .mul(Elem::<FanPaar2Field>::from_raw(y))
                    .to_raw();
                assert_eq!(u64::from(got), want);
                assert_eq!(u64::from(FanPaar2Field::mul_raw(x, y)), want);
            }
        }
        for x in 0..16u8 {
            for y in 0..16u8 {
                let want = fp_multiply(u64::from(x), u64::from(y), 4);
                assert_eq!(u64::from(fanpaar4_mul(x, y)), want);
                assert_eq!(u64::from(FanPaar4Field::mul_raw(x, y)), want);
            }
        }
        for x in 0..=u8::MAX {
            for y in 0..=u8::MAX {
                let want = wiedemann_schoolbook(u64::from(x), u64::from(y), 8);
                assert_eq!(u64::from(fanpaar8_mul(x, y)), want);
                assert_eq!(u64::from(FanPaar8Field::mul_raw(x, y)), want);
            }
            assert_eq!(
                u64::from(FanPaar8Field::inv_raw(x)),
                FANPAAR8_DESC.inv(u64::from(x))
            );
        }
        let g2 = Elem::<FanPaar2Field>::GENERATOR;
        assert_eq!(g2.pow(3), Elem::<FanPaar2Field>::ONE);
        let g4 = Elem::<FanPaar4Field>::GENERATOR;
        assert_eq!(g4.pow(15), Elem::<FanPaar4Field>::ONE);
        let g8 = Elem::<FanPaar8Field>::GENERATOR;
        assert_eq!(g8.pow(255), Elem::<FanPaar8Field>::ONE);
    }

    #[test]
    fn fanpaar2_fixed_tables_match_the_interpreter() {
        for x in 0..4u8 {
            for y in 0..4u8 {
                let want = wiedemann_schoolbook(u64::from(x), u64::from(y), 2);
                assert_eq!(u64::from(fanpaar2_mul(x, y)), want, "{x} * {y}");
                assert_eq!(
                    u64::from(fanpaar2_mul(x, y)),
                    FANPAAR2_DESC.mul(u64::from(x), u64::from(y)),
                    "{x} * {y}"
                );
            }
            assert_eq!(
                u64::from(fanpaar2_inv(x)),
                FANPAAR2_DESC.inv(u64::from(x)),
                "inv {x}"
            );
            assert_eq!(
                u64::from(fanpaar2_square(x)),
                wiedemann_schoolbook(u64::from(x), u64::from(x), 2),
                "square {x}"
            );
        }
        // Dirty high bits are masked away before indexing, so they cannot
        // panic and act on the canonical coordinate.
        for dirty in [0x40u8, 0x83, 0xFC, 0xFF] {
            let canonical = dirty & 0x3;
            assert_eq!(
                fanpaar2_mul(dirty, dirty),
                fanpaar2_mul(canonical, canonical)
            );
            assert_eq!(fanpaar2_inv(dirty), fanpaar2_inv(canonical));
            assert_eq!(fanpaar2_square(dirty), fanpaar2_square(canonical));
        }
    }

    #[test]
    fn fanpaar4_fixed_tables_match_the_interpreter() {
        for x in 0..16u8 {
            for y in 0..16u8 {
                let want = wiedemann_schoolbook(u64::from(x), u64::from(y), 4);
                assert_eq!(u64::from(fanpaar4_mul(x, y)), want, "{x} * {y}");
                assert_eq!(
                    u64::from(fanpaar4_mul(x, y)),
                    FANPAAR4_DESC.mul(u64::from(x), u64::from(y)),
                    "{x} * {y}"
                );
            }
            assert_eq!(
                u64::from(fanpaar4_inv(x)),
                FANPAAR4_DESC.inv(u64::from(x)),
                "inv {x}"
            );
            assert_eq!(
                u64::from(fanpaar4_square(x)),
                wiedemann_schoolbook(u64::from(x), u64::from(x), 4),
                "square {x}"
            );
        }
        for dirty in [0xF0u8, 0xFF, 0x19, 0x7C] {
            let canonical = dirty & 0xF;
            assert_eq!(
                fanpaar4_mul(dirty, dirty),
                fanpaar4_mul(canonical, canonical)
            );
            assert_eq!(fanpaar4_inv(dirty), fanpaar4_inv(canonical));
            assert_eq!(fanpaar4_square(dirty), fanpaar4_square(canonical));
        }
    }

    #[test]
    fn rijndael32_matches_schoolbook() {
        // Splitting words into halves and widening products back is exact
        // over these fixed widths.
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        let mul = |x: u32, y: u32| {
            let (a0, a1) = (x as u16, (x >> 16) as u16);
            let (b0, b1) = (y as u16, (y >> 16) as u16);
            let ac = rijndael16_mul(a0, b0);
            let bd = rijndael16_mul(a1, b1);
            let ad = rijndael16_mul(a0, b1);
            let bc = rijndael16_mul(a1, b0);
            let lo = ac ^ rijndael16_mul(0x2000, bd);
            let hi = ad ^ bc ^ bd;
            (lo as u32) | ((hi as u32) << 16)
        };
        let mut state = 0x0123_4567_89ab_cdefu64;
        let mut values = vec![
            0u32,
            1,
            2,
            0x00ff,
            0x0001_0000,
            0xffff_0000,
            0xffff_ffff,
            0x0001_0002,
        ];
        for _ in 0..64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            values.push((state >> 32) as u32);
        }
        for &x in &values {
            for &y in &values {
                let want = mul(x, y);
                let got = Elem::<Rijndael32Field>::from_raw(x)
                    .mul(Elem::<Rijndael32Field>::from_raw(y))
                    .to_raw();
                assert_eq!(got, want, "const {x:08x} * {y:08x}");
                assert_eq!(
                    Rijndael32Field::mul_raw(x, y),
                    want,
                    "Field {x:08x} * {y:08x}"
                );
            }
        }
        for &x in &values {
            let a = Elem::<Rijndael32Field>::from_raw(x);
            assert_eq!(a.square(), a.mul(a));
            if !a.is_zero() {
                assert_eq!(a.mul(a.inv()), Elem::<Rijndael32Field>::ONE);
            }
        }
        let g = Elem::<Rijndael32Field>::GENERATOR;
        assert_eq!(g.pow(u128::from(u32::MAX)), Elem::<Rijndael32Field>::ONE);
        for q in [3u128, 5, 17, 257, 65_537] {
            assert_ne!(
                g.pow(u128::from(u32::MAX) / q),
                Elem::<Rijndael32Field>::ONE
            );
        }
    }

    #[test]
    fn fanpaar32_matches_schoolbook() {
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        let base_mul = |x: u32, y: u32| (fp_multiply(x as u64, y as u64, 16) & 0xffff) as u16;
        #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
        let mul = |x: u32, y: u32| {
            let (a0, a1) = (x & 0xffff, x >> 16);
            let (b0, b1) = (y & 0xffff, y >> 16);
            let ac = u32::from(base_mul(a0, b0));
            let bd = u32::from(base_mul(a1, b1));
            let ad = u32::from(base_mul(a0, b1));
            let bc = u32::from(base_mul(a1, b0));
            let alpha_bd = u32::from(base_mul(0x0100, bd));
            let lo = ac ^ bd;
            let hi = ad ^ bc ^ alpha_bd;
            (lo & 0xffff) | ((hi & 0xffff) << 16)
        };
        let mut state = 0x0245_68ac_e135_79bdu64;
        let mut values = vec![
            0u32,
            1,
            2,
            0x00ff,
            0x0001_0000,
            0xffff_0000,
            0xffff_ffff,
            0x03e2_1cea,
        ];
        for _ in 0..64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            values.push((state >> 32) as u32);
        }
        for &x in &values {
            for &y in &values {
                let want = mul(x, y);
                let got = Elem::<FanPaar32Field>::from_raw(x)
                    .mul(Elem::<FanPaar32Field>::from_raw(y))
                    .to_raw();
                assert_eq!(got, want, "const {x:08x} * {y:08x}");
                assert_eq!(
                    FanPaar32Field::mul_raw(x, y),
                    want,
                    "Field {x:08x} * {y:08x}"
                );
            }
        }
        let g = Elem::<FanPaar32Field>::GENERATOR;
        assert_eq!(g.pow(u128::from(u32::MAX)), Elem::<FanPaar32Field>::ONE);
        for q in [3u128, 5, 17, 257, 65_537] {
            assert_ne!(g.pow(u128::from(u32::MAX) / q), Elem::<FanPaar32Field>::ONE);
        }
    }

    #[test]
    fn fanpaar64_matches_reference_pair() {
        // Forward fixture from the pre-cutover tower, via the recurrence.
        assert_eq!(
            fp_multiply(0xc84d_6191_1083_1cef, 0x0000_0000_0000_a14f, 64),
            0x3565_086d_6b9e_f595
        );
        assert_eq!(
            FanPaar64Field::mul_raw(0xc84d_6191_1083_1cef, 0x0000_0000_0000_a14f),
            0x3565_086d_6b9e_f595
        );
        let g = Elem::<FanPaar64Field>::GENERATOR;
        assert_eq!(g.pow(u128::from(u64::MAX)), Elem::<FanPaar64Field>::ONE);
    }

    /// A custom quadratic extension over a normal-basis degree-8 base.
    struct CustomNormal8;

    impl ExtensionSpec<2> for CustomNormal8 {
        type Base = FiniteField<2, 8, crate::field::Normal<0x11B, 0x20>>;
        type Storage = Packed<u16>;
        const NAME: &'static str = "custom normal tower";
        const RELATION: Relation = Relation::from_binary_words::<
            FiniteField<2, 8, crate::field::Normal<0x11B, 0x20>>,
        >(&[transport_poly(0x20), 0xFF]);
    }

    const fn transport_poly(word: u64) -> u64 {
        let from = crate::field::binary::normal::inverse_columns(
            crate::field::binary::normal::to_base::<0x11B, 0x20, 8>(),
            8,
        );
        let mut image = 0u64;
        let mut i = 0;
        while i < 8 {
            if (word >> i) & 1 == 1 {
                image ^= from[i] as u64;
            }
            i += 1;
        }
        image
    }

    #[test]
    fn custom_normal_tower_zero_one_inverse() {
        type F = FiniteField<2, 16, Extension<CustomNormal8, 2>>;
        assert_eq!(Elem::<F>::ZERO.to_raw(), 0);
        // The actual one holds the base one in the low component.
        let base_one = <<CustomNormal8 as ExtensionSpec<2>>::Base as crate::field::binary::binary_private::BinaryFieldData>::DESCRIPTION.one();
        assert_eq!(base_one, 0xFF);
        assert_eq!(Elem::<F>::ONE.to_raw(), 0xFF);
        let mut state = 0x1357_9bdf_0246_8aceu64;
        for _ in 0..32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            #[allow(clippy::cast_possible_truncation)]
            let a = <Elem<F> as FieldElem>::from_raw(((state >> 32) as u16).max(1));
            assert_eq!(a * a.inv(), Elem::<F>::ONE, "{:04x}", a.to_raw());
        }
    }

    /// The transport helper the custom spec's constant is written with is a
    /// field isomorphism from the `0x11B` polynomial basis onto the normal
    /// basis: it carries one to the normal-basis one and every polynomial
    /// product to the normal-basis product of the images.
    #[test]
    fn transport_poly_is_a_field_isomorphism() {
        type Poly8 = FiniteField<2, 8, crate::field::binary::Polynomial<0x11B>>;
        type Normal8 = FiniteField<2, 8, crate::field::binary::Normal<0x11B, 0x20>>;
        #[allow(clippy::cast_possible_truncation)]
        let transport = |word: u8| transport_poly(core::hint::black_box(u64::from(word))) as u8;
        assert_eq!(transport(1), Elem::<Normal8>::ONE.to_raw());
        let mut images = [false; 256];
        for a in 0..=u8::MAX {
            let image = transport(a);
            assert!(!images[usize::from(image)], "{a:#04x} collides");
            images[usize::from(image)] = true;
            for b in [0u8, 1, 2, 0x20, 0x53, 0xca, 0xff] {
                let product = Elem::<Poly8>::from_raw(a)
                    .mul(Elem::<Poly8>::from_raw(b))
                    .to_raw();
                let image_product = Elem::<Normal8>::from_raw(image)
                    .mul(Elem::<Normal8>::from_raw(transport(b)))
                    .to_raw();
                assert_eq!(transport(product), image_product, "{a:#04x} * {b:#04x}");
            }
        }
    }

    /// `fp_inv_alpha` is the exact inverse of `fp_mul_alpha` at every level
    /// the recursive square root inverts.
    #[test]
    fn fanpaar_alpha_inverse_round_trips() {
        for bits in [2u32, 4, 8, 16, 32] {
            let mask = fp_low_mask(bits);
            let mut state = 0x0123_4567_89ab_cdefu64 | 1;
            for _ in 0..512 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let value = (state ^ (state >> 29)) & mask;
                assert_eq!(
                    fp_mul_alpha(fp_inv_alpha(value, bits), bits),
                    value,
                    "bits {bits} value {value:x}"
                );
            }
            for value in [0u64, 1, mask] {
                assert_eq!(
                    fp_mul_alpha(fp_inv_alpha(value, bits), bits),
                    value,
                    "bits {bits} boundary {value:x}"
                );
            }
        }
    }

    /// Schoolbook Wiedemann product, written directly from the relation
    /// `X^2 = alpha*X + 1` with no Karatsuba split and no tables.
    fn wiedemann_schoolbook(lhs: u64, rhs: u64, bits: u32) -> u64 {
        if bits == 1 {
            return lhs & rhs & 1;
        }
        let half = bits / 2;
        let mask = (1u64 << half) - 1;
        let (a0, a1) = (lhs & mask, lhs >> half);
        let (b0, b1) = (rhs & mask, rhs >> half);
        let high = wiedemann_schoolbook(a1, b1, half);
        // `alpha` is the half level's own indeterminate, or one over GF(2).
        let alpha_high = if half == 1 {
            high
        } else {
            wiedemann_schoolbook(high, 1u64 << (half / 2), half)
        };
        let low = wiedemann_schoolbook(a0, b0, half) ^ high;
        let cross =
            wiedemann_schoolbook(a0, b1, half) ^ wiedemann_schoolbook(a1, b0, half) ^ alpha_high;
        low | (cross << half)
    }
}
