//! Precomputed per-coefficient multiplication tables and compile-time banks.
//!
//! Two families matching hardware and portable binary multiplication:
//!
//! - [`ScaleTable`] — split-nibble lookup tables (`lo[16], hi[16]`) for any
//!   degree `2..=8` binary field (`Polynomial<S, u8>`, `Normal<S, u8>`,
//!   `Cantor<S, u8>`). Built at compile time as associated-const banks from
//!   the field's reduction polynomial (and basis matrices), automatically masking
//!   any padding bits above `DEGREE`.
//! - [`Poly16Tables`] (`cfg(feature = "std")`) — lazy 4×16 nibble lookup tables
//!   for degrees `9..=16` (`Polynomial<S, u16>`), initialized inline on first
//!   use without heap allocation.
//! - Shipped tower helpers ([`TowerCoeff`], [`TowerTables`], [`FpScaleTable`],
//!   [`FpTowerTables`], [`Tower2Coeff`], [`gf32_tiles`], [`gf64_tiles`]) for
//!   the Rijndael and Fan–Paar SIMD kernels (`UOW-07`).

use core::marker::PhantomData;

use crate::__private::{BinaryCantorSpec, BinaryNormalSpec, BinaryPolySpec};
use crate::Elem;
use crate::binary::{Aes8, FanPaar8, FanPaar16, Rijndael16, Rijndael32, Rijndael64};
use crate::field::FieldElem;
use crate::field::binary_family::{apply_basis_u8, low_mask};

/// AES polynomial `x^8 + x^4 + x^3 + x + 1` (`0x11B`).
#[allow(dead_code)]
pub(crate) const AES_POLY: u128 = 0x11B;

/// The Rijndael16 relation's constant byte, `t^2 + t + 0x20`.
#[allow(dead_code)]
pub(crate) const RIJNDAEL16_B: u8 = 0x20;

/// Split-nibble multiplication tables for one degree `<= 8` binary coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleTable {
    /// Canonical coefficient byte.
    pub coeff: u8,
    /// `lo[i] = coeff * (i & mask)` for `i in 0..16`.
    pub lo: [u8; 16],
    /// `hi[i] = coeff * ((i << 4) & mask)` for `i in 0..16`.
    pub hi: [u8; 16],
}

/// The table halves consumed by fixed-coefficient byte nibble kernels.
#[allow(dead_code)]
pub trait NibbleTable {
    /// Borrows the low- and high-nibble product tables.
    fn halves(&self) -> (&[u8; 16], &[u8; 16]);
}

impl NibbleTable for ScaleTable {
    #[inline]
    fn halves(&self) -> (&[u8; 16], &[u8; 16]) {
        (&self.lo, &self.hi)
    }
}

impl<T: NibbleTable + ?Sized> NibbleTable for &T {
    #[inline]
    fn halves(&self) -> (&[u8; 16], &[u8; 16]) {
        (**self).halves()
    }
}

/// Four-factor nibble lookup set consumed by 16-bit tower kernels (`gf16` / `fan_paar16`).
#[allow(dead_code)]
pub trait NibbleFactors {
    /// Borrows factor `index`'s low-nibble lookup table.
    fn lo(&self, index: usize) -> &[u8; 16];
    /// Borrows factor `index`'s high-nibble lookup table.
    fn hi(&self, index: usize) -> &[u8; 16];
}

impl NibbleFactors for [&'static ScaleTable; 4] {
    #[inline]
    fn lo(&self, index: usize) -> &[u8; 16] {
        &self[index].lo
    }

    #[inline]
    fn hi(&self, index: usize) -> &[u8; 16] {
        &self[index].hi
    }
}

impl NibbleFactors for [&'static FpScaleTable; 4] {
    #[inline]
    fn lo(&self, index: usize) -> &[u8; 16] {
        &self[index].lo
    }

    #[inline]
    fn hi(&self, index: usize) -> &[u8; 16] {
        &self[index].hi
    }
}

/// Multiplies `a` by `x` modulo `poly` for degree `2..=8` in `const`.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn xtime_poly_step(a: u8, degree: u32, poly: u128) -> u8 {
    let shifted = (a as u16) << 1;
    if ((shifted >> degree) & 1) != 0 {
        (shifted ^ (poly as u16)) as u8
    } else {
        shifted as u8
    }
}

/// Builds a [`ScaleTable`] directly from the 8 basis-vector products `[c * e_0, ..., c * e_7]`.
#[must_use]
const fn scale_table_from_cols(coeff: u8, cols: [u8; 8]) -> ScaleTable {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        let mut l = 0u8;
        let mut h = 0u8;
        if (i & 1) != 0 {
            l ^= cols[0];
            h ^= cols[4];
        }
        if (i & 2) != 0 {
            l ^= cols[1];
            h ^= cols[5];
        }
        if (i & 4) != 0 {
            l ^= cols[2];
            h ^= cols[6];
        }
        if (i & 8) != 0 {
            l ^= cols[3];
            h ^= cols[7];
        }
        lo[i] = l;
        hi[i] = h;
        i += 1;
    }
    ScaleTable { coeff, lo, hi }
}

/// Computes the 8 basis-vector product columns `[c * e_0, ..., c * e_7]` in `Polynomial`.
#[must_use]
const fn poly_cols(degree: u32, poly: u128, coeff: u8) -> [u8; 8] {
    #[allow(clippy::cast_possible_truncation)]
    let mask = low_mask(degree) as u8;
    let mut cols = [0u8; 8];
    let mut cur = coeff & mask;
    let mut k = 0usize;
    while k < degree as usize {
        cols[k] = cur;
        cur = xtime_poly_step(cur, degree, poly);
        k += 1;
    }
    cols
}

/// Computes the 8 basis-vector product columns `[c * e_0, ..., c * e_7]` in `Normal` / `Cantor`.
#[must_use]
const fn basis_cols(
    degree: u32,
    poly: u128,
    to_base: [u8; 8],
    from_base: [u8; 8],
    coeff: u8,
) -> [u8; 8] {
    #[allow(clippy::cast_possible_truncation)]
    let mask = low_mask(degree) as u8;
    let c_poly = apply_basis_u8(to_base, coeff & mask);
    let pcols = poly_cols(degree, poly, c_poly);
    let mut cols = [0u8; 8];
    let mut k = 0usize;
    while k < degree as usize {
        cols[k] = apply_basis_u8(from_base, apply_basis_u8(pcols, to_base[k]));
        k += 1;
    }
    cols
}

/// The `VGF2P8AFFINEQB` matrix qword of the GF(2)-linear byte map whose image of `e_k` is `columns[k]`.
#[must_use]
pub(crate) const fn linear_map(columns: [u8; 8]) -> u64 {
    let mut map = 0u64;
    let mut r = 0;
    while r < 8 {
        let mut row = 0u8;
        let mut k = 0;
        while k < 8 {
            row |= ((columns[k] >> (7 - r)) & 1) << k;
            k += 1;
        }
        map |= (row as u64) << (8 * r);
        r += 1;
    }
    map
}

/// Builds the full 256-entry nibble bank for a `Polynomial` field of degree `2..=8`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn build_poly_scale_bank(degree: u32, poly: u128) -> [ScaleTable; 256] {
    let mut bank = [ScaleTable {
        coeff: 0,
        lo: [0; 16],
        hi: [0; 16],
    }; 256];
    let count = 1usize << degree;
    let mut i = 0;
    while i < count {
        let c = i as u8;
        bank[i] = scale_table_from_cols(c, poly_cols(degree, poly, c));
        i += 1;
    }
    // Mirror masked canonical indices across the 256-entry table so any masked lookup stays safe.
    let mask = count - 1;
    while i < 256 {
        bank[i] = bank[i & mask];
        i += 1;
    }
    bank
}

/// Builds the full 256-entry affine map bank for a `Polynomial` field of degree `2..=8`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn build_poly_affine_bank(degree: u32, poly: u128) -> [u64; 256] {
    let mut bank = [0u64; 256];
    let count = 1usize << degree;
    let mut i = 0;
    while i < count {
        bank[i] = linear_map(poly_cols(degree, poly, i as u8));
        i += 1;
    }
    let mask = count - 1;
    while i < 256 {
        bank[i] = bank[i & mask];
        i += 1;
    }
    bank
}

/// Builds the full 256-entry nibble bank for a `Normal` / `Cantor` basis field of degree `2, 4, 8`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn build_basis_scale_bank(
    degree: u32,
    poly: u128,
    to_base: [u8; 8],
    from_base: [u8; 8],
) -> [ScaleTable; 256] {
    let mut bank = [ScaleTable {
        coeff: 0,
        lo: [0; 16],
        hi: [0; 16],
    }; 256];
    let count = 1usize << degree;
    let mut i = 0;
    while i < count {
        let c = i as u8;
        bank[i] = scale_table_from_cols(c, basis_cols(degree, poly, to_base, from_base, c));
        i += 1;
    }
    let mask = count - 1;
    while i < 256 {
        bank[i] = bank[i & mask];
        i += 1;
    }
    bank
}

/// Builds the full 256-entry affine map bank for a `Normal` / `Cantor` basis field.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn build_basis_affine_bank(
    degree: u32,
    poly: u128,
    to_base: [u8; 8],
    from_base: [u8; 8],
) -> [u64; 256] {
    let mut bank = [0u64; 256];
    let count = 1usize << degree;
    let mut i = 0;
    while i < count {
        bank[i] = linear_map(basis_cols(degree, poly, to_base, from_base, i as u8));
        i += 1;
    }
    let mask = count - 1;
    while i < 256 {
        bank[i] = bank[i & mask];
        i += 1;
    }
    bank
}

/// Compile-time nibble and affine banks associated with `Polynomial<S, u8>`.
pub(crate) struct Poly8Bank<S>(PhantomData<fn() -> S>);

impl<S: BinaryPolySpec<u8>> Poly8Bank<S> {
    /// Split-nibble multiplication bank promoted to `.rodata`.
    pub(crate) const SCALE: &'static [ScaleTable; 256] = &build_poly_scale_bank(S::DEGREE, S::POLY);

    /// `VGF2P8AFFINEQB` matrix qword bank promoted to `.rodata`.
    #[allow(dead_code)]
    pub(crate) const AFFINE: &'static [u64; 256] = &build_poly_affine_bank(S::DEGREE, S::POLY);
}

/// Compile-time nibble and affine banks associated with `Normal<S, u8>`.
pub(crate) struct Normal8Bank<S>(PhantomData<fn() -> S>);

impl<S: BinaryNormalSpec<u8>> Normal8Bank<S> {
    /// Split-nibble multiplication bank promoted to `.rodata`.
    pub(crate) const SCALE: &'static [ScaleTable; 256] =
        &build_basis_scale_bank(S::DEGREE, S::POLY, S::TO_BASE, S::FROM_BASE);

    /// `VGF2P8AFFINEQB` matrix qword bank promoted to `.rodata`.
    #[allow(dead_code)]
    pub(crate) const AFFINE: &'static [u64; 256] =
        &build_basis_affine_bank(S::DEGREE, S::POLY, S::TO_BASE, S::FROM_BASE);
}

/// Compile-time nibble and affine banks associated with `Cantor<S, u8>`.
pub(crate) struct Cantor8Bank<S>(PhantomData<fn() -> S>);

impl<S: BinaryCantorSpec<u8>> Cantor8Bank<S> {
    /// Split-nibble multiplication bank promoted to `.rodata`.
    pub(crate) const SCALE: &'static [ScaleTable; 256] =
        &build_basis_scale_bank(S::DEGREE, S::POLY, S::TO_BASE, S::FROM_BASE);

    /// `VGF2P8AFFINEQB` matrix qword bank promoted to `.rodata`.
    #[allow(dead_code)]
    pub(crate) const AFFINE: &'static [u64; 256] =
        &build_basis_affine_bank(S::DEGREE, S::POLY, S::TO_BASE, S::FROM_BASE);
}

/// Shared AES nibble bank (`0x11B`), promoted once to `.rodata`.
#[allow(dead_code)]
pub(crate) const AES_BANK: &[ScaleTable; 256] = &build_poly_scale_bank(8, AES_POLY);

/// Shared all-zero placeholder table.
#[allow(dead_code)]
pub(crate) static ZERO_TABLE: ScaleTable = ScaleTable {
    coeff: 0,
    lo: [0; 16],
    hi: [0; 16],
};

/// Returns the `VGF2P8AFFINEQB` matrix qword multiplying by `coeff` under `POLY`.
#[allow(dead_code)]
#[must_use]
pub(crate) const fn build_affine_map(poly: u128, coeff: u8) -> u64 {
    linear_map(poly_cols(8, poly, coeff))
}

/// Lazy 4×16 nibble lookup tables for a degree `9..=16` binary polynomial coefficient.
///
/// Built once inline on first use under `cfg(feature = "std")`, allocating zero
/// heap memory.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Poly16Tables {
    /// `nibbles[k][v] = coeff * ((v << (4 * k)) & mask) mod poly`.
    pub(crate) nibbles: [[u16; 16]; 4],
}

#[cfg(feature = "std")]
impl Poly16Tables {
    /// Builds the four 16-entry nibble lookup tables for canonical `coeff`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn build(coeff: u16, degree: u32, poly: u128) -> Self {
        let mask = low_mask(degree) as u16;
        let mut cols = [0u16; 16];
        let mut cur = coeff & mask;
        for slot in cols.iter_mut().take(degree as usize) {
            *slot = cur;
            let shifted = u32::from(cur) << 1;
            cur = if ((shifted >> degree) & 1) != 0 {
                (shifted ^ (poly as u32)) as u16
            } else {
                shifted as u16
            };
        }
        let mut nibbles = [[0u16; 16]; 4];
        for (n, table) in nibbles.iter_mut().enumerate() {
            let base = n * 4;
            for (i, entry) in table.iter_mut().enumerate() {
                let mut v = 0u16;
                if (i & 1) != 0 {
                    v ^= cols[base];
                }
                if (i & 2) != 0 {
                    v ^= cols[base + 1];
                }
                if (i & 4) != 0 {
                    v ^= cols[base + 2];
                }
                if (i & 8) != 0 {
                    v ^= cols[base + 3];
                }
                *entry = v;
            }
        }
        Self { nibbles }
    }

    /// Multiplies arbitrary raw `x` (masking bits `>= degree`) by the prepared coefficient.
    #[inline]
    #[must_use]
    pub(crate) fn mul(&self, x: u16) -> u16 {
        self.nibbles[0][(x & 0xF) as usize]
            ^ self.nibbles[1][((x >> 4) & 0xF) as usize]
            ^ self.nibbles[2][((x >> 8) & 0xF) as usize]
            ^ self.nibbles[3][(x >> 12) as usize]
    }
}

/// Field isomorphism `φ: GF(2^8)/POLY → GF(2^8)/0x11B` and its inverse as
/// `VGF2P8AFFINEQB` matrix qwords.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isomorphism {
    /// `φ`, into the AES field.
    pub forward: u64,
    /// `φ⁻¹`, back from the AES field.
    pub inverse: u64,
}

/// Computes `a * b mod poly` over `GF(2^8)` in `const`.
#[allow(dead_code)]
#[allow(clippy::cast_possible_truncation)]
const fn xtime_mul8(poly: u128, mut a: u8, b: u8) -> u8 {
    let reduction = (poly & 0xFF) as u8;
    let mut acc: u8 = 0;
    let mut i = 0;
    while i < 8 {
        if ((b >> i) & 1) == 1 {
            acc ^= a;
        }
        let overflow = a & 0x80 != 0;
        a <<= 1;
        if overflow {
            a ^= reduction;
        }
        i += 1;
    }
    acc
}

/// Returns the isomorphism between `GF(2^8)/poly` and `GF(2^8)/0x11B`.
#[allow(dead_code)]
#[inline]
#[must_use]
pub const fn isomorphism_to_aes_poly(poly: u128) -> Isomorphism {
    let to_aes = root_powers::<AES_POLY>(poly);
    let from_aes = inverse_columns(to_aes);
    Isomorphism {
        forward: linear_map(to_aes),
        inverse: linear_map(from_aes),
    }
}

/// Returns the isomorphism between `GF(2^8)/POLY` and `GF(2^8)/0x11B`.
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) const fn isomorphism_to_aes<const POLY: u128>() -> Isomorphism {
    isomorphism_to_aes_poly(POLY)
}

#[allow(dead_code)]
const fn inverse_columns(columns: [u8; 8]) -> [u8; 8] {
    let mut inverse = [0u8; 8];
    let mut basis = 0;
    while basis < 8 {
        let mut candidate = 0u16;
        loop {
            assert!(candidate < 256, "a field isomorphism is bijective");
            let value = candidate.to_le_bytes()[0];
            let mut image = 0u8;
            let mut bit = 0;
            while bit < 8 {
                if (value >> bit) & 1 != 0 {
                    image ^= columns[bit];
                }
                bit += 1;
            }
            if image == 1 << basis {
                inverse[basis] = value;
                break;
            }
            candidate += 1;
        }
        basis += 1;
    }
    inverse
}

#[allow(dead_code)]
#[allow(clippy::cast_possible_truncation)]
const fn root_powers<const FIELD: u128>(poly: u128) -> [u8; 8] {
    let mut candidate = 2u32;
    while candidate < 256 {
        let r = candidate.to_le_bytes()[0];
        let mut value = 0u8;
        let mut bit = 8;
        loop {
            value = xtime_mul8(FIELD, value, r);
            if (poly >> bit) & 1 == 1 {
                value ^= 1;
            }
            if bit == 0 {
                break;
            }
            bit -= 1;
        }
        if value == 0 {
            let mut powers = [0u8; 8];
            let mut power = 1u8;
            let mut k = 0;
            while k < 8 {
                powers[k] = power;
                power = xtime_mul8(FIELD, power, r);
                k += 1;
            }
            return powers;
        }
        candidate += 1;
    }
    panic!("an irreducible degree-8 polynomial splits in every GF(2^8)")
}

// ---------------------------------------------------------------------------
// Shipped tower coefficient tables preserved for UOW-07 x86_64 SIMD kernels
// ---------------------------------------------------------------------------

/// Broadcast factors expressing one [`Rijndael16`] multiply as two byte-wide [`Aes8`] multiplies.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerCoeff {
    /// Raw coefficient word.
    pub coeff: u16,
    /// Little-endian `[c0, c0 + c1]`, applied directly.
    pub same: u16,
    /// Little-endian `[0x20 * c1, c1]`, applied to byte-swapped source.
    pub cross: u16,
}

#[allow(dead_code)]
impl TowerCoeff {
    /// Derives the broadcast factors from a raw [`Rijndael16`] word.
    #[inline]
    #[must_use]
    pub const fn from_raw(coeff: u16) -> Self {
        Self::new(Elem::<Rijndael16>::from_raw(coeff))
    }

    /// Derives the broadcast factors for a [`Rijndael16`] coefficient.
    #[inline]
    #[must_use]
    pub const fn new(coeff: Elem<Rijndael16>) -> Self {
        let con = Elem::<Aes8>::from_raw(RIJNDAEL16_B);
        let [c0, c1] = coeff.to_components();
        let same_high = c0.add(c1);
        let same = u16::from_le_bytes([c0.to_raw(), same_high.to_raw()]);
        let cross = u16::from_le_bytes([con.mul(c1).to_raw(), c1.to_raw()]);
        Self {
            coeff: coeff.to_raw(),
            same,
            cross,
        }
    }

    /// Returns `[same.0, same.1, cross.0, cross.1]`.
    #[inline]
    #[must_use]
    pub const fn factor_bytes(self) -> [u8; 4] {
        let [s0, s1] = self.same.to_le_bytes();
        let [x0, x1] = self.cross.to_le_bytes();
        [s0, s1, x0, x1]
    }
}

/// Nibble tables for the four base-field factors of a [`Rijndael16`] coefficient.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerTables {
    /// Raw coefficient word.
    pub coeff: u16,
    /// Tables for `[c0, c0 + c1, 0x20 * c1, c1]`.
    pub factors: [ScaleTable; 4],
}

#[allow(dead_code)]
impl TowerTables {
    /// Builds the four nibble tables from a raw [`Rijndael16`] word.
    #[inline]
    #[must_use]
    pub const fn from_raw(coeff: u16) -> Self {
        Self::new(Elem::<Rijndael16>::from_raw(coeff))
    }

    /// Borrows the four static factor nibble tables without copying.
    #[inline]
    #[must_use]
    pub(crate) const fn factor_refs(coeff: u16) -> [&'static ScaleTable; 4] {
        let [f0, f1, f2, f3] = Self::from_raw(coeff).compact().factor_bytes();
        [
            &AES_BANK[f0 as usize],
            &AES_BANK[f1 as usize],
            &AES_BANK[f2 as usize],
            &AES_BANK[f3 as usize],
        ]
    }

    /// Builds the four nibble tables for a [`Rijndael16`] coefficient from `AES_BANK`.
    #[inline]
    #[must_use]
    pub const fn new(coeff: Elem<Rijndael16>) -> Self {
        let compact = TowerCoeff::new(coeff);
        let [f0, f1, f2, f3] = compact.factor_bytes();
        Self {
            coeff: compact.coeff,
            factors: [
                AES_BANK[f0 as usize],
                AES_BANK[f1 as usize],
                AES_BANK[f2 as usize],
                AES_BANK[f3 as usize],
            ],
        }
    }

    /// Recovers the compact [`TowerCoeff`].
    #[inline]
    #[must_use]
    pub(crate) const fn compact(&self) -> TowerCoeff {
        TowerCoeff {
            coeff: self.coeff,
            same: u16::from_le_bytes([self.factors[0].coeff, self.factors[1].coeff]),
            cross: u16::from_le_bytes([self.factors[2].coeff, self.factors[3].coeff]),
        }
    }
}

impl NibbleFactors for TowerTables {
    #[inline]
    fn lo(&self, index: usize) -> &[u8; 16] {
        &self.factors[index].lo
    }

    #[inline]
    fn hi(&self, index: usize) -> &[u8; 16] {
        &self.factors[index].hi
    }
}

/// Split-nibble multiplication tables for one [`FanPaar8`] coefficient.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpScaleTable {
    /// `lo[i] = coeff * i` for the low nibble.
    pub lo: [u8; 16],
    /// `hi[i] = coeff * (i << 4)` for the high nibble.
    pub hi: [u8; 16],
}

impl NibbleTable for FpScaleTable {
    #[inline]
    fn halves(&self) -> (&[u8; 16], &[u8; 16]) {
        (&self.lo, &self.hi)
    }
}

#[allow(dead_code)]
impl FpScaleTable {
    /// Builds the nibble tables for `coeff` in [`FanPaar8`].
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) const fn new(coeff: Elem<FanPaar8>) -> Self {
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut i = 0;
        while i < 16 {
            lo[i] = Elem::<FanPaar8>::from_raw(i as u8).mul(coeff).to_raw();
            hi[i] = Elem::<FanPaar8>::from_raw((i as u8) << 4)
                .mul(coeff)
                .to_raw();
            i += 1;
        }
        Self { lo, hi }
    }
}

#[allow(dead_code)]
static FAN_PAAR_SCALE_BANK: [FpScaleTable; 256] = {
    let mut bank = [FpScaleTable::new(Elem::<FanPaar8>::ZERO); 256];
    let mut i = 0;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        {
            bank[i] = FpScaleTable::new(Elem::<FanPaar8>::from_raw(i as u8));
        }
        i += 1;
    }
    bank
};

#[allow(dead_code)]
static FAN_PAAR_SCALE_TABLES: [ScaleTable; 256] = {
    let mut bank = [ScaleTable {
        coeff: 0,
        lo: [0; 16],
        hi: [0; 16],
    }; 256];
    let mut i = 0;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let coeff = i as u8;
        let t = FAN_PAAR_SCALE_BANK[i];
        bank[i] = ScaleTable {
            coeff,
            lo: t.lo,
            hi: t.hi,
        };
        i += 1;
    }
    bank
};

/// Returns the shared nibble tables for a [`FanPaar8`] coefficient.
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn fp_scale_table(coeff: Elem<FanPaar8>) -> &'static FpScaleTable {
    &FAN_PAAR_SCALE_BANK[usize::from(coeff.to_raw())]
}

/// Returns the shared [`ScaleTable`] entry for a raw [`FanPaar8`] byte.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn fp_scale_table_entry(coeff: u8) -> &'static ScaleTable {
    &FAN_PAAR_SCALE_TABLES[usize::from(coeff)]
}

/// Nibble tables for the four byte factors of a [`FanPaar16`] coefficient.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpTowerTables {
    /// Coefficient word.
    pub coeff: Elem<FanPaar16>,
    /// Tables for `[c0, c0 ^ alpha * c1, c1, c1]`.
    pub factors: [FpScaleTable; 4],
}

#[allow(dead_code)]
impl FpTowerTables {
    /// Builds the four byte nibble tables from a raw [`FanPaar16`] word.
    #[inline]
    #[must_use]
    pub fn from_raw(coeff: u16) -> Self {
        Self::new(Elem::<FanPaar16>::from_raw(coeff))
    }

    /// Borrows the four static factor nibble tables without copying.
    #[inline]
    #[must_use]
    pub(crate) fn factor_refs(coeff: u16) -> [&'static FpScaleTable; 4] {
        let [c0, c1] = Elem::<FanPaar16>::from_raw(coeff).to_components();
        let b = c0.add(c1.mul_alpha());
        [
            fp_scale_table(c0),
            fp_scale_table(b),
            fp_scale_table(c1),
            fp_scale_table(c1),
        ]
    }

    /// Builds the four byte nibble tables for `coeff` in [`FanPaar16`].
    #[inline]
    #[must_use]
    pub fn new(coeff: Elem<FanPaar16>) -> Self {
        let [c0, c1] = coeff.to_components();
        let b = c0.add(c1.mul_alpha());
        Self {
            coeff,
            factors: [
                *fp_scale_table(c0),
                *fp_scale_table(b),
                *fp_scale_table(c1),
                *fp_scale_table(c1),
            ],
        }
    }
}

impl NibbleFactors for FpTowerTables {
    #[inline]
    fn lo(&self, index: usize) -> &[u8; 16] {
        &self.factors[index].lo
    }

    #[inline]
    fn hi(&self, index: usize) -> &[u8; 16] {
        &self.factors[index].hi
    }
}

/// Period-2 alternating subfield coefficients for a two-level tower multiply.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tower2Coeff<E> {
    /// `[c0, c0 + c1]`.
    pub(crate) same: [E; 2],
    /// `[DELTA * c1, c1]`.
    pub(crate) cross: [E; 2],
}

impl<E: FieldElem> Tower2Coeff<E> {
    /// Derives the alternating subfield coefficient pair for `c0 + c1*u` over `u^2 + u + delta`.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn derive(c0: E, c1: E, delta: E) -> Self {
        Self {
            same: [c0, c0.add(c1)],
            cross: [delta.mul(c1), c1],
        }
    }
}

#[allow(dead_code)]
#[inline]
const fn pack32(lo: u16, hi: u16) -> u32 {
    (lo as u32) | ((hi as u32) << 16)
}

#[allow(dead_code)]
#[inline]
const fn pack64(lo: u32, hi: u32) -> u64 {
    (lo as u64) | ((hi as u64) << 32)
}

/// Four 4-byte GFNI broadcast tiles for a raw [`Rijndael32`] word.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn gf32_tiles_raw(coeff: u32) -> [u32; 4] {
    gf32_tiles(Elem::<Rijndael32>::from_raw(coeff))
}

/// Four 4-byte GFNI broadcast tiles for one [`Rijndael32`] coefficient.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn gf32_tiles(coeff: Elem<Rijndael32>) -> [u32; 4] {
    let [c0, c1] = coeff.to_components();
    let delta = Elem::<Rijndael16>::from_raw(0x2000);
    let t = Tower2Coeff::derive(c0, c1, delta);
    let [s0, s1] = t.same;
    let [x0, x1] = t.cross;
    [
        pack32(TowerCoeff::new(s0).same, TowerCoeff::new(s1).same),
        pack32(TowerCoeff::new(s0).cross, TowerCoeff::new(s1).cross),
        pack32(TowerCoeff::new(x0).same, TowerCoeff::new(x1).same),
        pack32(TowerCoeff::new(x0).cross, TowerCoeff::new(x1).cross),
    ]
}

/// Eight 8-byte GFNI broadcast tiles for a raw [`Rijndael64`] word.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn gf64_tiles_raw(coeff: u64) -> [u64; 8] {
    gf64_tiles(Elem::<Rijndael64>::from_raw(coeff))
}

/// Eight 8-byte GFNI broadcast tiles for one [`Rijndael64`] coefficient.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn gf64_tiles(coeff: Elem<Rijndael64>) -> [u64; 8] {
    let [c0, c1] = coeff.to_components();
    let delta = Elem::<Rijndael32>::from_raw(0x2000_0000);
    let tower = Tower2Coeff::derive(c0, c1, delta);
    let [s0, s1] = tower.same;
    let [x0, x1] = tower.cross;
    let same0 = gf32_tiles(s0);
    let same1 = gf32_tiles(s1);
    let cross0 = gf32_tiles(x0);
    let cross1 = gf32_tiles(x1);
    [
        pack64(same0[0], same1[0]),
        pack64(same0[1], same1[1]),
        pack64(same0[2], same1[2]),
        pack64(same0[3], same1[3]),
        pack64(cross0[0], cross1[0]),
        pack64(cross0[1], cross1[1]),
        pack64(cross0[2], cross1[2]),
        pack64(cross0[3], cross1[3]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::Rs8;
    use crate::field::binary_family::gf2_poly_mul_mod;

    #[allow(clippy::cast_possible_truncation)]
    fn apply(map: u64, x: u8) -> u8 {
        let mut out = 0u8;
        for b in 0..8u8 {
            let row = (map >> (8 * (7 - b))) as u8;
            let parity = (row & x).count_ones() & 1;
            out |= u8::try_from(parity).unwrap() << b;
        }
        out
    }

    #[test]
    fn banks_and_isomorphisms_match_field_multiplication() {
        const RS_POLY: u128 = 0x11D;
        const P5: u128 = 0x25;
        let rs_scale = build_poly_scale_bank(8, RS_POLY);
        let rs_affine = build_poly_affine_bank(8, RS_POLY);
        for c in 0..=u8::MAX {
            let ce = Elem::<Rs8>::from_raw(c);
            for x in 0..=u8::MAX {
                let want = Elem::<Rs8>::from_raw(x).mul(ce).to_raw();
                let t = &rs_scale[usize::from(c)];
                assert_eq!(
                    t.lo[usize::from(x & 0x0F)] ^ t.hi[usize::from(x >> 4)],
                    want
                );
                assert_eq!(apply(rs_affine[usize::from(c)], x), want);
            }
        }

        // Masked degree-5 polynomial bank masks dirty input bits automatically.
        let p5_scale = build_poly_scale_bank(5, P5);
        for c in 0..32u8 {
            for x in 0..=u8::MAX {
                let want = u8::try_from(gf2_poly_mul_mod(u64::from(x & 0x1F), u64::from(c), P5))
                    .expect("degree-5 product fits in u8");
                let t = &p5_scale[usize::from(c)];
                assert_eq!(
                    t.lo[usize::from(x & 0x0F)] ^ t.hi[usize::from(x >> 4)],
                    want
                );
            }
        }

        // AES / RS isomorphisms.
        let aes_iso = isomorphism_to_aes::<AES_POLY>();
        for x in 0..=u8::MAX {
            assert_eq!(apply(aes_iso.forward, x), x);
            assert_eq!(apply(aes_iso.inverse, x), x);
        }
        let rs_iso = isomorphism_to_aes::<RS_POLY>();
        assert_eq!(rs_iso.forward, 0xffaa_cc88_f0a0_c080);
        assert_eq!(rs_iso.inverse, rs_iso.forward);
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                let want = Elem::<Rs8>::from_raw(a)
                    .mul(Elem::<Rs8>::from_raw(b))
                    .to_raw();
                let conjugated = apply(
                    rs_iso.inverse,
                    Elem::<Aes8>::from_raw(apply(rs_iso.forward, a))
                        .mul(Elem::<Aes8>::from_raw(apply(rs_iso.forward, b)))
                        .to_raw(),
                );
                assert_eq!(conjugated, want);
            }
        }
    }

    #[test]
    fn fan_paar_and_rijndael_tower_tables_reconstruct_products() {
        for c in 0..=u8::MAX {
            let table = fp_scale_table(Elem::<FanPaar8>::from_raw(c));
            for x in 0..=u8::MAX {
                let want = Elem::<FanPaar8>::from_raw(x)
                    .mul(Elem::<FanPaar8>::from_raw(c))
                    .to_raw();
                let split = table.lo[usize::from(x & 0x0F)] ^ table.hi[usize::from(x >> 4)];
                assert_eq!(split, want);
            }
        }
        for coeff in [0u16, 1, 0x0108, 0x2000, 0xffff, 0x1234] {
            let coeff = Elem::<Rijndael16>::from_raw(coeff);
            let tc = TowerCoeff::new(coeff);
            let [f0, f1, f2, f3] = tc.factor_bytes();
            let (f0, f1, f2, f3) = (
                Elem::<Aes8>::from_raw(f0),
                Elem::<Aes8>::from_raw(f1),
                Elem::<Aes8>::from_raw(f2),
                Elem::<Aes8>::from_raw(f3),
            );
            for value in [0u16, 1, 0x00ff, 0xff00, 0xbeef] {
                let value = Elem::<Rijndael16>::from_raw(value);
                let [a, b] = value.to_bytes();
                let (a, b) = (Elem::<Aes8>::from_raw(a), Elem::<Aes8>::from_raw(b));
                let even = f0.mul(a).add(f2.mul(b));
                let odd = f1.mul(b).add(f3.mul(a));
                let got = Elem::<Rijndael16>::from_bytes([even.to_raw(), odd.to_raw()]);
                assert_eq!(got, value.mul(coeff));
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn poly16_lazy_tables_match_poly_mul() {
        // Degree 12 masked polynomial x^12 + x^3 + 1 = 0x1009.
        const P12: u128 = 0x1009;
        for c in [0u16, 1, 0x0123, 0x0FFF] {
            let t = Poly16Tables::build(c, 12, P12);
            for x in [0u16, 1, 0x0555, 0x0FFF, 0xF000, 0xFFFF] {
                let want =
                    u16::try_from(gf2_poly_mul_mod(u64::from(x & 0x0FFF), u64::from(c), P12))
                        .expect("degree-12 product fits in u16");
                assert_eq!(t.mul(x), want);
            }
        }
    }

    crate::field! {
        Norm4 = binary(0x13, basis = normal(0x8));
        Cant4 = binary(0x13, basis = cantor(0xE));
        Norm8 = binary(0x11B, basis = normal(0x20));
        Cant8 = binary(0x11B, basis = cantor(0x20));
    }

    fn extract_basis_params<F: crate::__private::FieldDesc>() -> (u32, u128, [u8; 8], [u8; 8]) {
        use crate::__private::DescNode;
        let d = &F::DESC;
        match (d.nodes[0], d.nodes[1]) {
            (
                DescNode::Polynomial { degree, poly },
                DescNode::Basis {
                    to_base, from_base, ..
                },
            ) => (u32::from(degree), poly, to_base, from_base),
            _ => unreachable!(),
        }
    }

    fn verify_basis_banks<F: crate::field::FieldBuffer<Raw = u8>>() {
        use core::hint::black_box;
        let (deg, poly, to_base, from_base) = extract_basis_params::<F>();
        let scale_bank = build_basis_scale_bank(
            black_box(deg),
            black_box(poly),
            black_box(to_base),
            black_box(from_base),
        );
        let affine_bank = build_basis_affine_bank(
            black_box(deg),
            black_box(poly),
            black_box(to_base),
            black_box(from_base),
        );
        let mask_count = 1usize << deg;
        for c in [0u8, 1, 5, 0x0F, 0x53, 0xFF] {
            let cols = basis_cols(
                black_box(deg),
                black_box(poly),
                black_box(to_base),
                black_box(from_base),
                black_box(c),
            );
            assert_eq!(linear_map(cols), affine_bank[usize::from(c)]);
            let ce = Elem::<F>::from_raw(c);
            let st = &scale_bank[usize::from(c)];
            let (lo, hi) = st.halves();
            let st_ref: &&ScaleTable = &st;
            assert_eq!(NibbleTable::halves(st_ref), (lo, hi));
            for x in [0u8, 1, 7, 0x0F, 0x5A, 0xFF] {
                let want = (Elem::<F>::from_raw(x) * ce).to_raw();
                assert_eq!(lo[usize::from(x & 0x0F)] ^ hi[usize::from(x >> 4)], want);
                assert_eq!(apply(affine_bank[usize::from(c)], x), want);
            }
            if deg < 8 {
                assert_eq!(
                    scale_bank[usize::from(c)].lo,
                    scale_bank[usize::from(c) & (mask_count - 1)].lo
                );
            }
        }
    }

    #[test]
    fn runtime_basis_poly4_affine_and_tower_table_paths() {
        use core::hint::black_box;

        verify_basis_banks::<Norm4>();
        verify_basis_banks::<Cant4>();
        verify_basis_banks::<Norm8>();
        verify_basis_banks::<Cant8>();

        // Degree-4 polynomial scale + affine banks hit the mirror loop `while i < 256`.
        let p4_scale = build_poly_scale_bank(black_box(4), black_box(0x13));
        let p4_affine = build_poly_affine_bank(black_box(4), black_box(0x13));
        for c in [0u8, 1, 9, 0x1A, 0xFF] {
            let want = u8::try_from(gf2_poly_mul_mod(u64::from(c & 0x0F), 5, 0x13)).unwrap();
            let t = &p4_scale[usize::from(c)];
            assert_eq!(t.lo[5] ^ t.hi[0], want);
            assert_eq!(apply(p4_affine[usize::from(c)], 5), want);
        }

        // `build_affine_map` and `isomorphism_to_aes_poly` at runtime
        for c in [0u8, 1, 0x53, 0xFF] {
            let map = build_affine_map(black_box(AES_POLY), black_box(c));
            assert_eq!(
                apply(map, 0x57),
                Elem::<Aes8>::from_raw(0x57)
                    .mul(Elem::<Aes8>::from_raw(c))
                    .to_raw()
            );
        }
        let iso = isomorphism_to_aes_poly(black_box(0x11D));
        assert_eq!(iso.forward, 0xffaa_cc88_f0a0_c080);

        // `FpScaleTable::new`, `halves`, `fp_scale_table_entry`, and `NibbleFactors`
        for c in [0u8, 1, 0x57, 0xFF] {
            let fp_tab = FpScaleTable::new(black_box(Elem::<FanPaar8>::from_raw(c)));
            let entry = fp_scale_table_entry(black_box(c));
            let (lo, hi) = fp_tab.halves();
            let fp_ref: &FpScaleTable = &fp_tab;
            assert_eq!(fp_ref.halves(), (lo, hi));
            assert_eq!((lo, hi), entry.halves());
        }

        // `TowerTables` and `FpTowerTables` + `NibbleFactors`
        for w in [0u16, 1, 0x0108, 0x2000, 0xBEEF] {
            let tt_raw = TowerTables::from_raw(black_box(w));
            let tt_new = TowerTables::new(black_box(Elem::<Rijndael16>::from_raw(w)));
            assert_eq!(tt_raw, tt_new);
            assert_eq!(tt_raw.compact(), TowerCoeff::from_raw(black_box(w)));
            let refs = TowerTables::factor_refs(black_box(w));
            for i in 0..4 {
                assert_eq!(NibbleFactors::lo(&tt_raw, i), NibbleFactors::lo(&refs, i));
                assert_eq!(NibbleFactors::hi(&tt_raw, i), NibbleFactors::hi(&refs, i));
            }

            let fp_raw = FpTowerTables::from_raw(black_box(w));
            let fp_new = FpTowerTables::new(black_box(Elem::<FanPaar16>::from_raw(w)));
            assert_eq!(fp_raw, fp_new);
            let fp_refs = FpTowerTables::factor_refs(black_box(w));
            for i in 0..4 {
                assert_eq!(
                    NibbleFactors::lo(&fp_raw, i),
                    NibbleFactors::lo(&fp_refs, i)
                );
                assert_eq!(
                    NibbleFactors::hi(&fp_raw, i),
                    NibbleFactors::hi(&fp_refs, i)
                );
            }
        }

        // `gf32_tiles_raw`, `gf32_tiles`, `gf64_tiles_raw`, `gf64_tiles`
        let t32_a = gf32_tiles_raw(black_box(0x1234_5678));
        let t32_b = gf32_tiles(black_box(Elem::<Rijndael32>::from_raw(0x1234_5678)));
        assert_eq!(t32_a, t32_b);

        let t64_a = gf64_tiles_raw(black_box(0x0123_4567_89ab_cdef));
        let t64_b = gf64_tiles(black_box(Elem::<Rijndael64>::from_raw(
            0x0123_4567_89ab_cdef,
        )));
        assert_eq!(t64_a, t64_b);
    }
}
