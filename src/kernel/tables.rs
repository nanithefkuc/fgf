//! Precomputed per-coefficient multiplication tables.
//!
//! Two families, matching the two ways SIMD hardware can multiply in a binary
//! field:
//!
//! - [`ScaleTable`] — split-nibble shuffle tables for one GF(2^8) coefficient.
//!   `c * x` is decomposed as `c * (x & 0xf) ^ c * (x & 0xf0)`, each half a
//!   16-entry lookup that `PSHUFB`/`TBL` performs on every lane at once.
//! - [`TowerCoeff`] — the two broadcast words that turn one GF(2^16) tower
//!   multiply into two byte-wide multiplies of the source and its
//!   adjacent-swapped self. No table at all, which is what makes the GFNI and
//!   `PMULL` paths cheap.
//!
//! Each GF(2^8) polynomial carries one nibble bank and one affine bank, built
//! at compile time from that field's scalar multiply and promoted to rodata
//! once per polynomial a program uses; all 256 coefficients cost 8 KiB plus
//! 2 KiB and stay resident in L1/L2. The field layer's
//! [`ByteReprData`](crate::field::binary::byte::ByteReprData) contract
//! exposes a representation's banks, AES nativity, AES isomorphism, and
//! reduction byte to the dispatch layer, which resolves coefficients once
//! and hands the kernels plain values; this module implements it per
//! presentation family. GF(2^16) has 65536 coefficients, so a
//! full bank would be ~9 MiB and thrash cache. A GF(2^16) coefficient is
//! instead resolved per call into its four base-field factors (two base
//! multiplies, [`TowerCoeff::new`]) and, on shuffle backends, four table
//! copies out of the shared bank ([`TowerTables::new`]) — amortized over the
//! whole buffer, or hoisted out entirely with `Coeff`/`CoeffVec`.

use crate::field::FiniteField;
use crate::field::binary::byte::{ByteReprData, ScaleTable};
use crate::field::binary::tower::{FanPaar8Field, FanPaar16Field, Rijndael16Field};
use crate::field::binary::{AES, Polynomial};
use crate::field::{Cantor, Elem, Normal};

/// Reference shift-and-XOR multiply under the degree-eight polynomial `poly`.
///
/// `const`, allocation-free, and independent of every table: the oracle the
/// banks below are built from.
const fn xtime_mul(poly: u128, mut a: u8, b: u8) -> u8 {
    let reduction = (poly & 0xFF) as u8;
    let mut acc: u8 = 0;
    let mut i = 0;
    while i < 8 {
        if (b >> i) & 1 == 1 {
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

impl ScaleTable {
    /// Build the nibble tables for `coeff`.
    #[must_use]
    // Loop counters are bounded by the array sizes (16, 256), so every cast
    // below is exact; `const fn` rules out `try_into`.
    #[allow(clippy::cast_possible_truncation)]
    pub const fn new<const POLY: u128>(coeff: Elem<FiniteField<2, 8, Polynomial<POLY>>>) -> Self {
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut i = 0;
        while i < 16 {
            lo[i] = xtime_mul(POLY, i as u8, coeff.to_raw());
            hi[i] = xtime_mul(POLY, (i as u8) << 4, coeff.to_raw());
            i += 1;
        }
        Self {
            coeff: coeff.to_raw(),
            lo,
            hi,
        }
    }
}

/// Build the `VGF2P8AFFINEQB` matrix qword that multiplies by `coeff`.
///
/// Multiplication by a fixed coefficient in any GF(2^8) is an 8×8 GF(2)
/// linear map, and `VGF2P8AFFINEQB` applies an arbitrary such map per byte
/// lane — unlike `GF2P8MULB`, which bakes in the AES polynomial. The
/// instruction computes `dst.bit[b] = parity(map.byte[7 - b] & x)` per lane,
/// so the qword for coefficient `c` stores the product map transposed and
/// row-reversed: byte `r`, bit `k` is bit `7 - r` of the column `c * x^k`.
/// Every entry derives from the field's own reference multiply — never from
/// another library's tables — and is validated against a scalar model of
/// the instruction in this module's tests.
#[must_use]
pub const fn build_affine_map<const POLY: u128>(
    coeff: Elem<FiniteField<2, 8, Polynomial<POLY>>>,
) -> u64 {
    let mut columns = [0u8; 8];
    let mut k = 0;
    while k < 8 {
        columns[k] = xtime_mul(POLY, coeff.to_raw(), 1 << k);
        k += 1;
    }
    linear_map(columns)
}

/// The `VGF2P8AFFINEQB` matrix qword of the GF(2)-linear byte map whose
/// image of `x^k` is `columns[k]`.
const fn linear_map(columns: [u8; 8]) -> u64 {
    let mut map = 0u64;
    // Row `r` of the instruction's matrix carries, across bits `k`, bit
    // `7 - r` of every column.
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

/// The per-representation table banks, one entry per coefficient.
struct Bank<const POLY: u128>;

impl<const POLY: u128> Bank<POLY> {
    /// The nibble tables of every coefficient, 8 KiB.
    ///
    /// Promoted `&'static` items rather than `const` arrays: a `const` array
    /// would be materialized onto the stack at every use site instead of
    /// being borrowed from rodata.
    const SCALE: &'static [ScaleTable; 256] = &build_bank::<POLY>();

    /// The `VGF2P8AFFINEQB` matrix of every coefficient, 2 KiB.
    const AFFINE: &'static [u64; 256] = &build_affine_bank::<POLY>();
}

/// The AES nibble bank, shared by the GF(2^16) elementwise dispatch arms.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) const AES_BANK: &[ScaleTable; 256] = Bank::<AES>::SCALE;

/// The Rijndael16 relation's constant byte, `t^2 + t + 0x20`.
pub(crate) const RIJNDAEL16_B: u8 = 0x20;

#[allow(clippy::cast_possible_truncation)]
const fn build_bank<const POLY: u128>() -> [ScaleTable; 256] {
    let mut bank =
        [ScaleTable::new::<POLY>(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::ZERO); 256];
    let mut i = 0;
    while i < 256 {
        bank[i] = ScaleTable::new::<POLY>(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(
            i as u8,
        ));
        i += 1;
    }
    bank
}

#[allow(clippy::cast_possible_truncation)]
const fn build_affine_bank<const POLY: u128>() -> [u64; 256] {
    let mut bank = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        bank[i] = build_affine_map::<POLY>(Elem::<FiniteField<2, 8, Polynomial<POLY>>>::from_raw(
            i as u8,
        ));
        i += 1;
    }
    bank
}

/// The zero coefficient's nibble tables: an all-zero bank entry.
///
/// The zero prepared form's placeholder table; zero coefficients are skipped
/// before any table is read, so its contents matter only in that multiplying
/// by it yields zero.
#[allow(dead_code)]
pub(crate) static ZERO_TABLE: ScaleTable = ScaleTable {
    coeff: 0,
    lo: [0; 16],
    hi: [0; 16],
};

/// Return the shared nibble tables for a GF(2^8) coefficient, from its
/// polynomial's bank.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn scale_table<const POLY: u128>(
    coeff: Elem<FiniteField<2, 8, Polynomial<POLY>>>,
) -> &'static ScaleTable {
    &Bank::<POLY>::SCALE[coeff.to_raw() as usize]
}

/// Return the `VGF2P8AFFINEQB` matrix qword that multiplies by `coeff`, from
/// its polynomial's bank.
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn affine_map<const POLY: u128>(coeff: Elem<FiniteField<2, 8, Polynomial<POLY>>>) -> u64 {
    Bank::<POLY>::AFFINE[coeff.to_raw() as usize]
}

const DUMMY_AFFINE: [u64; 256] = [0u64; 256];

/// Placeholder nibble banks for basis presentations: each entry carries its
/// own coefficient byte with zero maps, so preparation stays reversible and
/// the scalar fallback recovers the element without touching a table.
pub(crate) static DUMMY_SCALE: [ScaleTable; 256] = {
    let mut bank = [ScaleTable {
        coeff: 0,
        lo: [0; 16],
        hi: [0; 16],
    }; 256];
    let mut i = 0;
    while i < 256 {
        // The counter never exceeds one byte here.
        #[allow(clippy::cast_possible_truncation)]
        let byte = i as u8;
        bank[i].coeff = byte;
        i += 1;
    }
    bank
};

/// The identity map's `VGF2P8AFFINEQB` matrix, both directions: the AES
/// isomorphism placeholder of the basis presentations.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) const IDENTITY_MAP: u64 = 0x0102_0408_1020_4080;

/// The byte-representation data of the polynomial presentations: the real
/// banks, AES nativity, the computed AES isomorphism, and the reduction
/// byte. Dispatch branches on the descriptor first, so no kernel applies
/// polynomial tables to basis coordinates.
impl<const POLY: u128> ByteReprData for Polynomial<POLY> {
    const AES_NATIVE: bool = POLY == AES;
    const SCALE: &'static [ScaleTable; 256] = Bank::<POLY>::SCALE;
    const AFFINE: &'static [u64; 256] = Bank::<POLY>::AFFINE;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const AES_MAP_FORWARD: u64 = isomorphism_to_aes::<POLY>().forward;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const AES_MAP_INVERSE: u64 = isomorphism_to_aes::<POLY>().inverse;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const REDUCTION_LOW: u8 = Polynomial::<POLY>::REDUCTION_LOW;
}

/// The byte-representation data of the ordered-basis presentations:
/// placeholder banks the scalar fallback never reads, no AES nativity, the
/// identity isomorphism, and no reduction byte.
impl<const P: u128, const E: u8> ByteReprData for Normal<P, E> {
    const AES_NATIVE: bool = false;
    const SCALE: &'static [ScaleTable; 256] = &DUMMY_SCALE;
    const AFFINE: &'static [u64; 256] = &DUMMY_AFFINE;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const AES_MAP_FORWARD: u64 = IDENTITY_MAP;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const AES_MAP_INVERSE: u64 = IDENTITY_MAP;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const REDUCTION_LOW: u8 = 0;
}

/// The byte-representation data of the Cantor-basis presentations, as the
/// ordered-basis form above.
impl<const P: u128, const SEED: u8> ByteReprData for Cantor<P, SEED> {
    const AES_NATIVE: bool = false;
    const SCALE: &'static [ScaleTable; 256] = &DUMMY_SCALE;
    const AFFINE: &'static [u64; 256] = &DUMMY_AFFINE;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const AES_MAP_FORWARD: u64 = IDENTITY_MAP;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const AES_MAP_INVERSE: u64 = IDENTITY_MAP;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const REDUCTION_LOW: u8 = 0;
}

/// A field isomorphism `φ: FiniteField<2, 8, Polynomial<POLY>> → FiniteField<2, 8, Polynomial<AES>>` and its inverse,
/// as `VGF2P8AFFINEQB` matrix qwords.
///
/// Conjugating `GF2P8MULB` by it multiplies two varying vectors under any
/// polynomial: `a · b = φ⁻¹(GF2P8MULB(φa, φb))`. Under [`AES`] both maps are
/// the identity.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isomorphism {
    /// `φ`, into the AES field.
    pub forward: u64,
    /// `φ⁻¹`, back from the AES field.
    pub inverse: u64,
}

/// Return the isomorphism between `FiniteField<2, 8, Polynomial<POLY>>` and `FiniteField<2, 8, Polynomial<AES>>`.
///
/// `φ(x) = r` for the smallest `r` in GF(2^8)/`0x11B` that is a root of
/// `POLY`; the images of the powers of `x` are the powers of `r`.
/// The inverse columns are the preimages of the AES polynomial basis under
/// that selected map; a separately chosen root need not give its inverse.
#[allow(dead_code)]
#[inline]
#[must_use]
pub const fn isomorphism_to_aes<const POLY: u128>() -> Isomorphism {
    let to_aes = root_powers::<AES>(POLY);
    let from_aes = inverse_columns(to_aes);
    Isomorphism {
        forward: linear_map(to_aes),
        inverse: linear_map(from_aes),
    }
}

/// Invert a bijective byte-linear map by finding each basis vector's preimage.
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

/// The powers `r^0..r^7` of the smallest root `r` of `poly` in
/// `FiniteField<2, 8, Polynomial<FIELD>>`.
#[allow(dead_code)]
#[allow(clippy::cast_possible_truncation)]
const fn root_powers<const FIELD: u128>(poly: u128) -> [u8; 8] {
    let mut candidate = 2u32;
    while candidate < 256 {
        let r = candidate.to_le_bytes()[0];
        // Horner evaluation of `poly` at `r`.
        let mut value = 0u8;
        let mut bit = 8;
        loop {
            value = xtime_mul(FIELD, value, r);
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
                power = xtime_mul(FIELD, power, r);
                k += 1;
            }
            return powers;
        }
        candidate += 1;
    }
    panic!("an irreducible degree-8 polynomial splits in every GF(2^8)")
}

/// Broadcast factors that express one GF(2^16) tower multiply as two
/// byte-wide GF(2^8) multiplies.
///
/// Interleaved source bytes are `[a, b]` meaning `a + b*t`. Multiplying by
/// `c0 + c1*t` under the relation `t^2 + A*t + B = 0` gives
///
/// ```text
/// (c0*a + B*c1*b) + (c1*a + (c0 + A*c1)*b) * t.
/// ```
///
/// The first term of each component multiplies the source in place; the
/// second multiplies the source with adjacent bytes swapped. So a single
/// alternating-coefficient byte multiply of `src` by [`TowerCoeff::same`],
/// `XORed` with the same of `swap16(src)` by [`TowerCoeff::cross`], produces
/// both components with no planar de-interleave.
///
/// The broadcasts are raw data: no representation or spec type reaches the
/// kernels that consume them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerCoeff {
    /// The raw coefficient word.
    pub coeff: u16,
    /// Little-endian `[c0, c0 + A*c1]`, applied to the source directly.
    pub same: u16,
    /// Little-endian `[B*c1, c1]`, applied to the byte-swapped source.
    pub cross: u16,
}

impl TowerCoeff {
    /// Derive the broadcast factors for a Rijndael16 coefficient. Two base
    /// multiplies; the unit linear coefficient folds into the XOR.
    #[inline]
    #[must_use]
    pub const fn new(coeff: Elem<Rijndael16Field>) -> Self {
        let con = Elem::<FiniteField<2, 8, Polynomial<AES>>>::from_raw(RIJNDAEL16_B);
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
}

/// Nibble tables for the four base-field factors of a GF(2^16) coefficient.
///
/// Used by the shuffle backends (AVX2, SSSE3), which have no byte-wide
/// field multiply instruction and must emulate one per factor, and by every
/// scalar tail. The tables come from the base representation's
/// bank, so the payload is raw data: no representation or spec type reaches
/// the kernels that consume it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerTables {
    /// The raw coefficient word.
    pub coeff: u16,
    /// Tables for `[c0, c0 + A*c1, B*c1, c1]`. Entries 0 and 1 apply to the
    /// source's even and odd byte lanes; entries 2 and 3 apply to the
    /// adjacent-swapped source's even and odd lanes.
    pub factors: [ScaleTable; 4],
}

impl TowerTables {
    /// Build the four nibble tables for a Rijndael16 coefficient from the
    /// AES bank.
    #[inline]
    #[must_use]
    pub fn new(coeff: Elem<Rijndael16Field>) -> Self {
        let compact = TowerCoeff::new(coeff);
        let [f0, f1, f2, f3] = compact.factor_bytes();
        let bank = <Polynomial<AES> as ByteReprData>::SCALE;
        Self {
            coeff: compact.coeff,
            factors: [
                bank[f0 as usize],
                bank[f1 as usize],
                bank[f2 as usize],
                bank[f3 as usize],
            ],
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    /// The broadcast-pair form of this coefficient, recovered from the four
    /// factor tables: the materialized-table provider's compact accessor.
    #[inline]
    #[must_use]
    pub const fn compact(&self) -> TowerCoeff {
        let [s0, s1] = self.same_bytes();
        let [x0, x1] = self.cross_bytes();
        TowerCoeff {
            coeff: self.coeff,
            same: u16::from_le_bytes([s0, s1]),
            cross: u16::from_le_bytes([x0, x1]),
        }
    }

    /// Whether the coefficient is zero: both components' raw bytes are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.coeff == 0
    }

    /// Whether the coefficient is the multiplicative identity: the extension
    /// component is zero and the constant component's table is the identity
    /// map.
    #[inline]
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.factors[3].coeff == 0
            && self.factors[0].lo == IDENTITY_LO
            && self.factors[0].hi == IDENTITY_HI
    }

    /// The `same` broadcast's two factor bytes.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const fn same_bytes(&self) -> [u8; 2] {
        [self.factors[0].coeff, self.factors[1].coeff]
    }

    /// The `cross` broadcast's two factor bytes.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    const fn cross_bytes(&self) -> [u8; 2] {
        [self.factors[2].coeff, self.factors[3].coeff]
    }
}

/// The identity nibble table: `lo[i] = i`, `hi[i] = i << 4`.
const IDENTITY_LO: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const IDENTITY_HI: [u8; 16] = [
    0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240,
];

impl TowerCoeff {
    /// The four base-field coefficients' raw bytes in `[same.0, same.1,
    /// cross.0, cross.1]` order, i.e. `[c0, c0 + A*c1, B*c1, c1]`.
    #[inline]
    #[must_use]
    pub const fn factor_bytes(self) -> [u8; 4] {
        let [s0, s1] = self.same.to_le_bytes();
        let [x0, x1] = self.cross.to_le_bytes();
        [s0, s1, x0, x1]
    }
}

/// The table halves consumed by the fixed-coefficient byte kernels.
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

/// Split-nibble multiplication tables for one Fan–Paar byte coefficient.
///
/// The Fan–Paar byte field is distinct from the AES field, so `GF2P8MULB`
/// cannot multiply its bytes. Every backend, including the GFNI tier,
/// combines the low- and high-nibble products by table shuffle.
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

impl FpScaleTable {
    /// Builds the nibble tables for `coeff` in the Fan–Paar byte field.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn new(coeff: Elem<FanPaar8Field>) -> Self {
        use crate::field::binary::tower::fp_multiply;
        let mut lo = [0; 16];
        let mut hi = [0; 16];
        let mut i = 0;
        while i < 16 {
            lo[i] = fp_multiply(i as u64, coeff.to_raw() as u64, 8) as u8;
            hi[i] = fp_multiply((i as u64) << 4, coeff.to_raw() as u64, 8) as u8;
            i += 1;
        }
        Self { lo, hi }
    }
}

/// The shared split-nibble bank in Fan–Paar coordinates.
static FAN_PAAR_SCALE_BANK: [FpScaleTable; 256] = {
    let mut bank = [FpScaleTable::new(Elem::<FanPaar8Field>::ZERO); 256];
    let mut i = 0;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let coeff = i as u8;
        bank[i] = FpScaleTable::new(Elem::<FanPaar8Field>::from_raw(coeff));
        i += 1;
    }
    bank
};

/// Returns the shared nibble tables for a Fan–Paar byte coefficient.
#[inline]
#[must_use]
pub fn fp_scale_table(coeff: Elem<FanPaar8Field>) -> &'static FpScaleTable {
    &FAN_PAAR_SCALE_BANK[usize::from(coeff.to_raw())]
}

/// The Fan–Paar byte scale bank in the plain [`ScaleTable`] shape the
/// prepared coefficients and `Coeffs` providers carry: the same products as
/// [`FAN_PAAR_SCALE_BANK`], plus the raw coefficient byte. Derived from that
/// bank, so the nibble products are computed in one place only.
#[allow(clippy::cast_possible_truncation)]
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
        let tables = FAN_PAAR_SCALE_BANK[i];
        bank[i] = ScaleTable {
            coeff,
            lo: tables.lo,
            hi: tables.hi,
        };
        i += 1;
    }
    bank
};

/// Returns the shared Fan–Paar byte scale tables for a raw coefficient.
#[inline]
#[must_use]
pub(crate) fn fp_scale_table_entry(coeff: u8) -> &'static ScaleTable {
    &FAN_PAAR_SCALE_TABLES[usize::from(coeff)]
}

/// Four nibble-table factors a shuffle kernel consumes lane-by-lane.
///
/// Both GF(2^16) over GF(2^8) and Fan–Paar GF(2^16) over `fp8` reduce a
/// 16-bit fixed-coefficient scale to four byte-wide multiplies — factors 0/1
/// on the source's even/odd bytes, factors 2/3 on the adjacent-swapped
/// source's. The multiply core in `kernel::x86::gf16` reads only the nibble
/// tables, not the field they encode, so this trait lets the two fields share
/// that core. Entries 0 and 1 apply to the source's even and odd byte lanes;
/// 2 and 3 to the swapped source's.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) trait NibbleFactors {
    /// The low-nibble table of factor `i` (`0 <= i < 4`).
    fn lo(&self, i: usize) -> &[u8; 16];
    /// The high-nibble table of factor `i` (`0 <= i < 4`).
    fn hi(&self, i: usize) -> &[u8; 16];
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl NibbleFactors for TowerTables {
    #[inline]
    fn lo(&self, i: usize) -> &[u8; 16] {
        &self.factors[i].lo
    }
    #[inline]
    fn hi(&self, i: usize) -> &[u8; 16] {
        &self.factors[i].hi
    }
}

/// Nibble tables for the four byte factors of a Fan–Paar GF(2^16)
/// coefficient.
///
/// The Fan–Paar tower relation is `X² + alpha·X + 1 = 0` with `alpha` the
/// byte tower indeterminate, so for `c = c0 + c1·X` and `x = x0 + x1·X`:
///
/// ```text
/// r0 = c0·x0 ^ c1·x1
/// r1 = (c0 ^ alpha·c1)·x1 ^ c1·x0
/// ```
///
/// `alpha·(c1·x1) = (alpha·c1)·x1` because `alpha`, `c1`, `x1` all lie in the
/// byte subfield and the subfield commutes — so the `mul_alpha` fold lands in
/// coefficient preparation, not in the kernel. The four factors are therefore
/// `[c0, c0 ^ alpha·c1, c1, c1]`: 0/1 scale the source, 2/3 (both `c1`) the
/// swapped source. This is the same four-table shape as [`TowerTables`], which
/// is why the shuffle multiply core is shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpTowerTables {
    /// The Fan–Paar GF(2^16) coefficient, recovered for the portable scalar
    /// tail of a vector kernel.
    pub coeff: Elem<FanPaar16Field>,
    /// Tables for `[c0, c0 ^ alpha·c1, c1, c1]`.
    pub factors: [FpScaleTable; 4],
}

impl FpTowerTables {
    /// Build the four byte nibble tables for `coeff`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[inline]
    #[must_use]
    pub fn new(coeff: Elem<FanPaar16Field>) -> Self {
        let [c0, c1] = coeff.to_components();
        // `c1.mul_alpha()` is `alpha·c1` in the byte subfield.
        let b = c0.add(c1.mul_alpha());
        let [f0, f1, f2, f3] = [c0, b, c1, c1];
        Self {
            coeff,
            factors: [
                *fp_scale_table(f0),
                *fp_scale_table(f1),
                *fp_scale_table(f2),
                *fp_scale_table(f3),
            ],
        }
    }
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl NibbleFactors for FpTowerTables {
    #[inline]
    fn lo(&self, i: usize) -> &[u8; 16] {
        &self.factors[i].lo
    }
    #[inline]
    fn hi(&self, i: usize) -> &[u8; 16] {
        &self.factors[i].hi
    }
}

/// Period-2 alternating subfield coefficients for a two-level tower multiply.
///
/// Generalizes [`TowerCoeff`] one field level up. For a level-2 element
/// `c = c0 + c1·u` over `u² + u + DELTA`, the level-2 multiply is
///
/// ```text
/// c·x = lane_mul(x,      same)  ^  lane_mul(swap(x), cross)
/// ```
///
/// where `lane_mul` multiplies subfield elements under alternating `same`/
/// `cross` coefficients and `swap` exchanges the two subfield halves of each
/// element. `same = [c0, c0 + c1]` applies to the source's even and odd
/// subfield lanes; `cross = [DELTA·c1, c1]` to the half-swapped source. This
/// is exactly the identity the GF(2^16) kernel builds at byte granularity
/// via [`TowerCoeff`], one level up.
///
/// The form carries subfield elements, not byte broadcasts, so it is
/// representation-agnostic: GF(2^32) builds it over `gf16::Elem` and GF(2^64)
/// over `gf32::Elem`, each with its own `DELTA`.
/// Every level-2 SIMD tower kernel derives it from the subfield element;
/// targets without such a kernel never construct it.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tower2Coeff<E> {
    /// `[c0, c0 + c1]`, applied to the even and odd subfield lanes of the
    /// source.
    pub same: [E; 2],
    /// `[DELTA·c1, c1]`, applied to the even and odd lanes of the half-swapped
    /// source.
    pub cross: [E; 2],
}

impl<E: crate::field::FieldElem> Tower2Coeff<E> {
    /// Derive the alternating subfield coefficient pair for `c0 + c1·u` over
    /// `u² + u + delta`.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub fn derive(c0: E, c1: E, delta: E) -> Self {
        Self {
            same: [c0, c0.add(c1)],
            cross: [delta.mul(c1), c1],
        }
    }
}

/// Pack two GF(2^16) [`TowerCoeff`] broadcast words into one 4-byte tile.
///
/// The low word applies to the even GF(2^16) lane, the high word to the odd
/// lane, so a `_mm256_set1_epi32` of the result repeats the pair at the
/// 4-byte period the GF(2^32) lane multiply needs.
#[inline]
#[allow(dead_code)]
const fn pack32(lo: u16, hi: u16) -> u32 {
    (lo as u32) | ((hi as u32) << 16)
}

/// The four 4-byte GFNI broadcast tiles for one GF(2^32) coefficient.
///
/// `same_a`/`cross_a` scale the source's two GF(2^16) lanes; `same_b`/
/// `cross_b` scale the half-swapped source's. Each tile packs the two-byte
/// [`TowerCoeff`] broadcast of its GF(2^16) lane coefficient. Built once in
/// `prepare` and reused across the whole buffer; GF(2^64) reuses this to
/// build its own 8-byte tiles.
#[inline]
#[must_use]
#[allow(dead_code)]
pub fn gf32_tiles(coeff: Elem<crate::field::binary::tower::Rijndael32Field>) -> [u32; 4] {
    let [c0, c1] = coeff.to_components();
    // `same = [c0, c0 + c1]` multiplies the source; `cross = [DELTA*c1, c1]`
    // the half-swapped source, with `DELTA` the Rijndael32 relation's
    // constant coefficient.
    let delta = Elem::<crate::field::binary::tower::Rijndael16Field>::from_raw(0x2000);
    let t = Tower2Coeff::derive(c0, c1, delta);
    let [s0, s1] = t.same;
    let [x0, x1] = t.cross;
    let same_a = pack32(TowerCoeff::new(s0).same, TowerCoeff::new(s1).same);
    let cross_a = pack32(TowerCoeff::new(s0).cross, TowerCoeff::new(s1).cross);
    let same_b = pack32(TowerCoeff::new(x0).same, TowerCoeff::new(x1).same);
    let cross_b = pack32(TowerCoeff::new(x0).cross, TowerCoeff::new(x1).cross);
    [same_a, cross_a, same_b, cross_b]
}

/// Pack two 4-byte GF(2^32) tiles into one 8-byte tile.
///
/// The low tile applies to the even GF(2^32) lane, the high tile to the odd
/// lane, so a `_mm256_set1_epi64x` of the result repeats the pair at the
/// 8-byte period the GF(2^64) lane multiply needs.
#[inline]
#[allow(dead_code)]
const fn pack64(lo: u32, hi: u32) -> u64 {
    (lo as u64) | ((hi as u64) << 32)
}

/// The eight 8-byte GFNI broadcast tiles for one GF(2^64) coefficient.
///
/// Tiles 0–3 are the four GF(2^32) tiles of the `same` pair `[c0, c0 + c1]`
/// (applied to the source and its inner shuffles); tiles 4–7 are those of
/// the `cross` pair `[DELTA·c1, c1]` (applied to the half-swapped source).
/// Each 8-byte tile packs two 4-byte [`gf32_tiles`] entries, so
/// GF(2^64) reuses the GF(2^32) tile derivation unchanged.
#[inline]
#[must_use]
#[allow(dead_code)]
pub fn gf64_tiles(coeff: Elem<crate::field::binary::tower::Rijndael64Field>) -> [u64; 8] {
    let [c0, c1] = coeff.to_components();
    // `DELTA` is the Rijndael64 relation's constant coefficient.
    let delta = Elem::<crate::field::binary::tower::Rijndael32Field>::from_raw(0x2000_0000);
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
    use crate::field::binary::RS;

    type E8 = Elem<FiniteField<2, 8, Polynomial<AES>>>;

    fn check_bank<const P: u128>() {
        let runtime_scale = build_bank::<P>();
        let runtime_affine = build_affine_bank::<P>();
        for raw in 0..=u8::MAX {
            let coeff = Elem::<FiniteField<2, 8, Polynomial<P>>>::from_raw(raw);
            for x in 0..=u8::MAX {
                let product = Elem::<FiniteField<2, 8, Polynomial<P>>>::from_raw(x)
                    .mul(coeff)
                    .to_raw();
                for table in [
                    &Bank::<P>::SCALE[usize::from(raw)],
                    &runtime_scale[usize::from(raw)],
                ] {
                    let split = table.lo[(x & 0x0f) as usize] ^ table.hi[(x >> 4) as usize];
                    assert_eq!(split, product, "{coeff:?} nibbles at {x:#04x}");
                }
                for map in [affine_map::<P>(coeff), runtime_affine[usize::from(raw)]] {
                    assert_eq!(apply(map, x), product, "{coeff:?} affine at {x:#04x}");
                }
            }
        }
        let iso = isomorphism_to_aes::<P>();
        for a in 0..=u8::MAX {
            assert_eq!(
                apply(iso.inverse, apply(iso.forward, a)),
                a,
                "φ⁻¹φ at {a:#04x}"
            );
            for b in 0..=u8::MAX {
                let product = Elem::<FiniteField<2, 8, Polynomial<P>>>::from_raw(a)
                    .mul(Elem::<FiniteField<2, 8, Polynomial<P>>>::from_raw(b))
                    .to_raw();
                let conjugated = apply(
                    iso.inverse,
                    E8::from_raw(apply(iso.forward, a))
                        .mul(E8::from_raw(apply(iso.forward, b)))
                        .to_raw(),
                );
                assert_eq!(conjugated, product, "φ-conjugated {a:#04x} * {b:#04x}");
            }
        }
    }

    /// The semantics `VGF2P8AFFINEQB` documents, modeled in scalar code:
    /// `dst.bit[b] = parity(map.byte[7 - b] & x)`.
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
    fn banks_reproduce_every_product_under_the_instruction_model() {
        check_bank::<AES>();
        check_bank::<RS>();
        check_bank::<0x12D>();
        check_bank::<0x187>();
    }

    #[test]
    fn fan_paar_nibble_tables_match_the_tower_recurrence() {
        use crate::field::binary::tower::FANPAAR8_DESC;
        for c in 0..=u8::MAX {
            let table = fp_scale_table(Elem::<FanPaar8Field>::from_raw(c));
            for x in 0..=u8::MAX {
                let product = FANPAAR8_DESC.mul(u64::from(c), u64::from(x));
                let split = table.lo[usize::from(x & 0x0f)] ^ table.hi[usize::from(x >> 4)];
                assert_eq!(u64::from(split), product, "{c:#04x} * {x:#04x}");
            }
        }
    }

    #[test]
    fn the_aes_isomorphism_is_the_identity() {
        let iso = isomorphism_to_aes::<AES>();
        for x in 0..=u8::MAX {
            assert_eq!(apply(iso.forward, x), x);
            assert_eq!(apply(iso.inverse, x), x);
        }
    }

    #[test]
    fn the_reed_solomon_isomorphism_is_the_frozen_involution() {
        // The kernels' historical `0x11D` conjugation constant: the map
        // derived from the smallest root is this involution.
        let iso = isomorphism_to_aes::<RS>();
        assert_eq!(iso.forward, 0xffaa_cc88_f0a0_c080);
        assert_eq!(iso.inverse, iso.forward);
    }

    #[test]
    #[should_panic(expected = "splits in every GF(2^8)")]
    fn root_search_rejects_a_polynomial_without_a_root() {
        // (x^3 + x + 1)(x^5 + x^2 + 1): its roots live in GF(2^3) and
        // GF(2^5), neither of which lies inside GF(2^8).
        let rootless = core::hint::black_box(0x147u128);
        let _ = root_powers::<AES>(rootless);
    }

    #[test]
    fn tower_factors_reconstruct_the_product() {
        type TowerGf16 = Rijndael16Field;
        // Exercise the identity the SIMD kernels rely on, scalar-side.
        for coeff in [0u16, 1, 0x0108, 0x2000, 0xffff, 0x1234] {
            let coeff = Elem::<TowerGf16>::from_raw(coeff);
            let tc = TowerCoeff::new(coeff);
            let [f0, f1, f2, f3] = tc.factor_bytes();
            let (f0, f1, f2, f3) = (
                E8::from_raw(f0),
                E8::from_raw(f1),
                E8::from_raw(f2),
                E8::from_raw(f3),
            );
            for value in [0u16, 1, 0x00ff, 0xff00, 0xbeef] {
                let value = Elem::<TowerGf16>::from_raw(value);
                let [a, b] = value.to_bytes();
                let (a, b) = (E8::from_raw(a), E8::from_raw(b));
                // even lane: same.0 * a  ^  cross.0 * b   (b is a's swap partner)
                // odd  lane: same.1 * b  ^  cross.1 * a
                let even = f0.mul(a).add(f2.mul(b));
                let odd = f1.mul(b).add(f3.mul(a));
                let got = Elem::<TowerGf16>::from_bytes([even.to_raw(), odd.to_raw()]);
                assert_eq!(got, value.mul(coeff), "{value:?} * {coeff:?}");
            }
        }
    }
}
