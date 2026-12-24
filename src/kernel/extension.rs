#![allow(clippy::too_many_lines, clippy::collapsible_if)]
//! Extension-field kernel engine: structural descriptor classification and
//! `x86_64` / portable dispatch for [`Extension<S, D>`].
//!
//! Structural classification inspects only `Extension<S, D>::DESC` inside `fgf`:
//! any user-declared extension mathematically identical to `QuadMersenne31`,
//! `Rijndael16/32/64`, or `FanPaar8/16/32/64` routes identically to the shipped
//! type, while padded binary extensions never dispatch through raw unmasked
//! byte XOR (Req 35).

use crate::__private::{BasisTag, DescNode, Descriptor, ExtensionSpec, FieldDesc, StorageKind};
use crate::binary::{
    FanPaar8, FanPaar16, FanPaar32, FanPaar64, Rijndael16, Rijndael32, Rijndael64,
};
use crate::extension::{Extension, QuadMersenne31};
use crate::field::dispatch::{ButterflyDir, Coeffs, KernelDispatch, Matrix, Radix2Dir, RowAddr};
use crate::field::{Elem, Field, FieldBuffer, FieldElem};
#[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
use crate::kernel::aarch64::sve2::{
    binary as arm_sve2_bin, extension::quad_mersenne31 as arm_sve2_qm31, gf8 as arm_sve2_gf8,
};
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use crate::kernel::aarch64::{
    binary as arm_bin, extension::quad_mersenne31 as arm_qm31, gf8 as arm_gf8,
};
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use crate::kernel::tables::{AES_BANK, AES_POLY, RIJNDAEL16_B, ScaleTable};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::tables::{AES_BANK, AES_POLY, RIJNDAEL16_B, gf32_tiles_raw, gf64_tiles_raw};
use crate::kernel::tables::{FpTowerTables, TowerCoeff, TowerTables};
use crate::kernel::{Backend, bytes, fallback};

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
use crate::kernel::matrix_provider::{AddrOffsets, Matrix as KernelMatrix};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::routing::{
    FAN_PAAR_BYTE_SIMD_MIN, QUAD_VECTOR_ADD_MIN_BYTES, QUAD_VECTOR_MUL_MIN_BYTES, ResidueStrategy,
    butterfly_backend,
};
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
use crate::kernel::tables::fp_scale_table_entry;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::x86_64::{
    Proof, fan_paar as x86_fp, gf8 as x86_gf8, gf16 as x86_gf16, gf32 as x86_gf32,
    gf64 as x86_gf64, quad_mersenne31 as x86_qm31,
};

/// Engine specialization class derived purely from structural descriptor data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ExtClass {
    /// `QuadMersenne31` equivalent (`Mersenne31[i]/(i^2 + 1)`, components `[u32; 2]`).
    QuadMersenne31,
    /// `Rijndael16` equivalent (`Packed<u16>` over `0x11B` with relation `[0x20, 1]`).
    Rijndael16,
    /// `Rijndael32` equivalent.
    Rijndael32,
    /// `Rijndael64` equivalent.
    Rijndael64,
    /// `FanPaar8` equivalent.
    FanPaar8,
    /// `FanPaar16` equivalent.
    FanPaar16,
    /// `FanPaar32` equivalent.
    FanPaar32,
    /// `FanPaar64` equivalent.
    FanPaar64,
    /// Other unpadded char-2 byte-aligned extension (`BYTES * 8 == exact active bits`).
    UnpaddedBinary,
    /// All other prime extensions and padded char-2 extensions.
    Scalar,
}

const fn basis_tag_eq(a: BasisTag, b: BasisTag) -> bool {
    match (a, b) {
        (BasisTag::Normal { element: x }, BasisTag::Normal { element: y })
        | (BasisTag::Cantor { seed: x }, BasisTag::Cantor { seed: y }) => x == y,
        _ => false,
    }
}

const fn storage_kind_eq(a: StorageKind, b: StorageKind) -> bool {
    matches!(
        (a, b),
        (StorageKind::Components, StorageKind::Components)
            | (StorageKind::Packed, StorageKind::Packed)
    )
}

const fn arr8_eq(a: [u8; 8], b: [u8; 8]) -> bool {
    let mut i = 0;
    while i < 8 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn node_eq_ignoring_prime_tag(
    a: &Descriptor,
    ai: u8,
    b: &Descriptor,
    bi: u8,
    depth: u8,
) -> bool {
    if depth >= 8 {
        return false;
    }
    match (&a.nodes[ai as usize], &b.nodes[bi as usize]) {
        (DescNode::Gf1, DescNode::Gf1) => true,
        (
            DescNode::Prime {
                modulus: ma,
                modulus_limbs: la,
                word_limbs: wla,
                word_bits: wba,
                ..
            },
            DescNode::Prime {
                modulus: mb,
                modulus_limbs: lb,
                word_limbs: wlb,
                word_bits: wbb,
                ..
            },
        ) => {
            if *la != *lb || *wla != *wlb || *wba != *wbb {
                return false;
            }
            let mut i = 0usize;
            while i < *la as usize {
                if ma[i] != mb[i] {
                    return false;
                }
                i += 1;
            }
            true
        }
        (
            DescNode::Polynomial {
                degree: da,
                poly: pa,
            },
            DescNode::Polynomial {
                degree: db,
                poly: pb,
            },
        ) => *da == *db && *pa == *pb,
        (
            DescNode::Basis {
                base: ba,
                kind: ka,
                to_base: ta,
                from_base: fa,
            },
            DescNode::Basis {
                base: bb,
                kind: kb,
                to_base: tb,
                from_base: fb,
            },
        ) => {
            basis_tag_eq(*ka, *kb)
                && arr8_eq(*ta, *tb)
                && arr8_eq(*fa, *fb)
                && node_eq_ignoring_prime_tag(a, *ba, b, *bb, depth + 1)
        }
        (
            DescNode::Extension {
                base: ba,
                relative_degree: rda,
                total_degree: tda,
                characteristic_is_two: cta,
                prime_limbs: pla,
                base_degree: bda,
                base_words: bwa,
                coefficients: ca,
                storage_kind: ska,
                storage_width: swa,
            },
            DescNode::Extension {
                base: bb,
                relative_degree: rdb,
                total_degree: tdb,
                characteristic_is_two: ctb,
                prime_limbs: plb,
                base_degree: bdb,
                base_words: bwb,
                coefficients: cb,
                storage_kind: skb,
                storage_width: swb,
            },
        ) => {
            if *rda != *rdb
                || *tda != *tdb
                || *cta != *ctb
                || *pla != *plb
                || *bda != *bdb
                || *bwa != *bwb
                || !storage_kind_eq(*ska, *skb)
                || *swa != *swb
            {
                return false;
            }
            let used = if *cta {
                *rda as usize
            } else {
                (*rda as usize) * (*bwa as usize)
            };
            let mut i = 0usize;
            while i < used {
                if ca[i] != cb[i] {
                    return false;
                }
                i += 1;
            }
            node_eq_ignoring_prime_tag(a, *ba, b, *bb, depth + 1)
        }
        _ => false,
    }
}

const fn desc_structural_eq(a: &Descriptor, b: &Descriptor) -> bool {
    node_eq_ignoring_prime_tag(a, a.root, b, b.root, 0)
}

const fn desc_unpadded_binary(desc: &Descriptor, idx: u8, depth: u8) -> bool {
    if depth >= 8 {
        return false;
    }
    match &desc.nodes[idx as usize] {
        DescNode::Polynomial { degree, .. } => matches!(*degree, 8 | 16 | 32 | 64),
        DescNode::Basis { base, .. } => desc_unpadded_binary(desc, *base, depth + 1),
        DescNode::Extension {
            characteristic_is_two,
            storage_kind,
            total_degree,
            storage_width,
            base,
            relative_degree,
            ..
        } => {
            if !*characteristic_is_two {
                return false;
            }
            match storage_kind {
                StorageKind::Packed => (*total_degree as u16) == *storage_width,
                StorageKind::Components => match &desc.nodes[*base as usize] {
                    DescNode::Gf1 => matches!(*relative_degree, 8 | 16 | 32 | 64),
                    _ => desc_unpadded_binary(desc, *base, depth + 1),
                },
            }
        }
        DescNode::Gf1 | DescNode::Prime { .. } | DescNode::Unused => false,
    }
}

const fn classify_descriptor(desc: &Descriptor) -> ExtClass {
    if desc_structural_eq(desc, &QuadMersenne31::DESC) {
        ExtClass::QuadMersenne31
    } else if desc_structural_eq(desc, &Rijndael16::DESC) {
        ExtClass::Rijndael16
    } else if desc_structural_eq(desc, &Rijndael32::DESC) {
        ExtClass::Rijndael32
    } else if desc_structural_eq(desc, &Rijndael64::DESC) {
        ExtClass::Rijndael64
    } else if desc_structural_eq(desc, &FanPaar8::DESC) {
        ExtClass::FanPaar8
    } else if desc_structural_eq(desc, &FanPaar16::DESC) {
        ExtClass::FanPaar16
    } else if desc_structural_eq(desc, &FanPaar32::DESC) {
        ExtClass::FanPaar32
    } else if desc_structural_eq(desc, &FanPaar64::DESC) {
        ExtClass::FanPaar64
    } else if desc_unpadded_binary(desc, desc.root, 0) {
        ExtClass::UnpaddedBinary
    } else {
        ExtClass::Scalar
    }
}

struct ExtClassOf<S, const D: usize>(core::marker::PhantomData<S>);

impl<S: ExtensionSpec<D>, const D: usize> ExtClassOf<S, D> {
    const KIND: ExtClass = classify_descriptor(&<Extension<S, D> as FieldDesc>::DESC);
}

#[inline]
const fn is_unpadded_binary(class: ExtClass) -> bool {
    matches!(
        class,
        ExtClass::Rijndael16
            | ExtClass::Rijndael32
            | ExtClass::Rijndael64
            | ExtClass::FanPaar8
            | ExtClass::FanPaar16
            | ExtClass::FanPaar32
            | ExtClass::FanPaar64
            | ExtClass::UnpaddedBinary
    )
}

/// Prepared coefficient representation for [`Extension<S, D>`].
#[derive(Clone, Debug)]
pub(crate) enum ExtPrepared<F: Field> {
    /// Generic fallback element.
    Scalar(Elem<F>),
    /// Unreduced `(re, im)` Mersenne31 pair for `QuadMersenne31`.
    QuadMersenne31([u32; 2]),
    /// Raw GF(2^8) byte coefficient for `FanPaar8`.
    #[cfg_attr(
        not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    Gf8(u8),
    /// Compact GFNI factor pair for `Rijndael16`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    Gf16Compact(TowerCoeff),
    /// Nibble-shuffle tables for `Rijndael16`.
    #[cfg_attr(
        not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    Gf16Tables(TowerTables),
    /// Nibble-shuffle tables for `FanPaar16`.
    #[cfg_attr(
        not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    Gf16Fp(FpTowerTables),
    /// Compact GFNI broadcast tiles for `Rijndael32`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    Gf32Compact { coeff: u32, tiles: [u32; 4] },
    /// Compact GFNI broadcast tiles for `Rijndael64`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    Gf64Compact { coeff: u64, tiles: [u64; 8] },
    /// Raw 32-bit word (`FanPaar32` / `Rijndael32`).
    #[cfg_attr(
        not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    Word32(u32),
    /// Raw 64-bit word (`FanPaar64` / `Rijndael64`).
    #[cfg_attr(
        not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    Word64(u64),
}

#[inline]
fn elem_to_le_word<F: FieldBuffer>(elem: Elem<F>) -> u64 {
    let mut buf = [0u8; 8];
    F::encode(&mut buf[..F::BYTES], elem);
    u64::from_le_bytes(buf)
}

#[inline]
fn elem_from_le_word<F: FieldBuffer>(word: u64) -> Elem<F> {
    let buf = word.to_le_bytes();
    F::decode(&buf[..F::BYTES])
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn elem_to_qm31<F: FieldBuffer>(elem: Elem<F>) -> [u32; 2] {
    let w = elem_to_le_word(elem);
    [w as u32, (w >> 32) as u32]
}

#[inline]
fn qm31_to_elem<F: FieldBuffer>(pair: [u32; 2]) -> Elem<F> {
    let w = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
    elem_from_le_word(w)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
fn prep_to_gf8<F: FieldBuffer>(prep: &ExtPrepared<F>) -> x86_gf8::Prepared {
    match prep {
        ExtPrepared::Gf8(b) => x86_gf8::Prepared::fan_paar(*b),
        ExtPrepared::Scalar(e) => x86_gf8::Prepared::fan_paar((elem_to_le_word(*e) & 0xFF) as u8),
        _ => unreachable!(),
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Fp8Coeffs<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> x86_gf8::Coeffs for Fp8Coeffs<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> x86_gf8::Prepared {
        x86_gf8::Prepared::fan_paar(self.byte(index))
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn byte(&self, index: usize) -> u8 {
        if let Some(ExtPrepared::Gf8(b)) = self.coeffs.prepared(index) {
            *b
        } else {
            elem_to_le_word(self.coeffs.value(index)) as u8
        }
    }

    #[inline]
    fn affine(&self, _index: usize) -> u64 {
        0
    }

    #[inline]
    fn table(&self, index: usize) -> &'static crate::kernel::tables::ScaleTable {
        fp_scale_table_entry(self.byte(index))
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Fp8ScatterMatrix<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    src: &'a [u8],
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<x86_gf8::Prepared> for Fp8ScatterMatrix<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        1
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, _term: usize, row: usize) -> x86_gf8::Prepared {
        let b = if let Some(ExtPrepared::Gf8(b)) = self.coeffs.prepared(row) {
            *b
        } else {
            elem_to_le_word(self.coeffs.value(row)) as u8
        };
        x86_gf8::Prepared::fan_paar(b)
    }

    #[inline]
    fn source(&self, _term: usize) -> &[u8] {
        self.src
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Fp8GatherMatrix<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    srcs: &'a [&'a [u8]],
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<x86_gf8::Prepared> for Fp8GatherMatrix<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, _row: usize) -> x86_gf8::Prepared {
        let b = if let Some(ExtPrepared::Gf8(b)) = self.coeffs.prepared(term) {
            *b
        } else {
            elem_to_le_word(self.coeffs.value(term)) as u8
        };
        x86_gf8::Prepared::fan_paar(b)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Fp8Matrix<'a, F: FieldBuffer, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, M> KernelMatrix<x86_gf8::Prepared> for Fp8Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> x86_gf8::Prepared {
        let b = if let Some(ExtPrepared::Gf8(b)) = self.matrix.coeff_prepared(term, row) {
            *b
        } else {
            elem_to_le_word(self.matrix.coeff_value(term, row)) as u8
        };
        x86_gf8::Prepared::fan_paar(b)
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Rij16PreparedRowsMatrix<'a, F: FieldBuffer> {
    coeffs: &'a [ExtPrepared<F>],
    nrows: usize,
    srcs: &'a [&'a [u8]],
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F: FieldBuffer> KernelMatrix<TowerCoeff> for Rij16PreparedRowsMatrix<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> TowerCoeff {
        match &self.coeffs[term * self.nrows + row] {
            ExtPrepared::Gf16Compact(c) => *c,
            ExtPrepared::Gf16Tables(t) => t.compact(),
            ExtPrepared::Scalar(e) => TowerCoeff::from_raw(elem_to_le_word::<F>(*e) as u16),
            _ => unreachable!(),
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Rij16Coeffs<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> x86_gf16::Coeffs for Rij16Coeffs<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn compact(&self, index: usize) -> TowerCoeff {
        match self.coeffs.prepared(index) {
            Some(ExtPrepared::Gf16Compact(c)) => *c,
            Some(ExtPrepared::Gf16Tables(t)) => t.compact(),
            _ => TowerCoeff::from_raw(elem_to_le_word(self.coeffs.value(index)) as u16),
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn resolved(&self, index: usize) -> TowerTables {
        match self.coeffs.prepared(index) {
            Some(ExtPrepared::Gf16Tables(t)) => *t,
            Some(ExtPrepared::Gf16Compact(c)) => TowerTables::from_raw(c.coeff),
            _ => TowerTables::from_raw(elem_to_le_word(self.coeffs.value(index)) as u16),
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Rij16ScatterMatrix<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    src: &'a [u8],
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<TowerCoeff> for Rij16ScatterMatrix<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        1
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, _term: usize, row: usize) -> TowerCoeff {
        match self.coeffs.prepared(row) {
            Some(ExtPrepared::Gf16Compact(c)) => *c,
            Some(ExtPrepared::Gf16Tables(t)) => t.compact(),
            _ => TowerCoeff::from_raw(elem_to_le_word(self.coeffs.value(row)) as u16),
        }
    }

    #[inline]
    fn source(&self, _term: usize) -> &[u8] {
        self.src
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<TowerTables> for Rij16ScatterMatrix<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        1
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, _term: usize, row: usize) -> TowerTables {
        match self.coeffs.prepared(row) {
            Some(ExtPrepared::Gf16Tables(t)) => *t,
            Some(ExtPrepared::Gf16Compact(c)) => TowerTables::from_raw(c.coeff),
            _ => TowerTables::from_raw(elem_to_le_word(self.coeffs.value(row)) as u16),
        }
    }

    #[inline]
    fn source(&self, _term: usize) -> &[u8] {
        self.src
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Rij16GatherMatrix<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    srcs: &'a [&'a [u8]],
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<TowerCoeff> for Rij16GatherMatrix<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, _row: usize) -> TowerCoeff {
        match self.coeffs.prepared(term) {
            Some(ExtPrepared::Gf16Compact(c)) => *c,
            Some(ExtPrepared::Gf16Tables(t)) => t.compact(),
            _ => TowerCoeff::from_raw(elem_to_le_word(self.coeffs.value(term)) as u16),
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, C> KernelMatrix<TowerTables> for Rij16GatherMatrix<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.srcs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, _row: usize) -> TowerTables {
        match self.coeffs.prepared(term) {
            Some(ExtPrepared::Gf16Tables(t)) => *t,
            Some(ExtPrepared::Gf16Compact(c)) => TowerTables::from_raw(c.coeff),
            _ => TowerTables::from_raw(elem_to_le_word(self.coeffs.value(term)) as u16),
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.srcs[term]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Rij16Matrix<'a, F: FieldBuffer, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, M> KernelMatrix<TowerCoeff> for Rij16Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> TowerCoeff {
        match self.matrix.coeff_prepared(term, row) {
            Some(ExtPrepared::Gf16Compact(c)) => *c,
            Some(ExtPrepared::Gf16Tables(t)) => t.compact(),
            _ => TowerCoeff::from_raw(elem_to_le_word(self.matrix.coeff_value(term, row)) as u16),
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<F, M> KernelMatrix<TowerTables> for Rij16Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> TowerTables {
        match self.matrix.coeff_prepared(term, row) {
            Some(ExtPrepared::Gf16Tables(t)) => *t,
            Some(ExtPrepared::Gf16Compact(c)) => TowerTables::from_raw(c.coeff),
            _ => TowerTables::from_raw(elem_to_le_word(self.matrix.coeff_value(term, row)) as u16),
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn arm_prep_to_gf8<F: FieldBuffer>(prep: &ExtPrepared<F>) -> arm_gf8::Prepared {
    match prep {
        ExtPrepared::Gf8(b) => arm_gf8::Prepared::fan_paar(*b),
        ExtPrepared::Scalar(e) => arm_gf8::Prepared::fan_paar((elem_to_le_word(*e) & 0xFF) as u8),
        _ => unreachable!(),
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmFp8Coeffs<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, C> arm_gf8::Coeffs for ArmFp8Coeffs<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn resolved(&self, index: usize) -> arm_gf8::Prepared {
        if let Some(p) = self.coeffs.prepared(index) {
            arm_prep_to_gf8(p)
        } else {
            arm_gf8::Prepared::fan_paar(elem_to_le_word(self.coeffs.value(index)) as u8)
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn table(&self, index: usize) -> &'static ScaleTable {
        if let Some(p) = self.coeffs.prepared(index) {
            arm_prep_to_gf8(p).table
        } else {
            fp_scale_table_entry(elem_to_le_word(self.coeffs.value(index)) as u8)
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmFp8Matrix<'a, F: FieldBuffer, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, M> KernelMatrix<arm_gf8::Prepared> for ArmFp8Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> arm_gf8::Prepared {
        if let Some(p) = self.matrix.coeff_prepared(term, row) {
            arm_prep_to_gf8(p)
        } else {
            arm_gf8::Prepared::fan_paar(elem_to_le_word(self.matrix.coeff_value(term, row)) as u8)
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmQm31Coeffs<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, C> arm_qm31::Coeffs for ArmQm31Coeffs<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    fn coeff(&self, index: usize) -> [u32; 2] {
        if let Some(ExtPrepared::QuadMersenne31(pair)) = self.coeffs.prepared(index) {
            *pair
        } else {
            elem_to_qm31(self.coeffs.value(index))
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmQm31Matrix<'a, F: FieldBuffer, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, M> KernelMatrix<[u32; 2]> for ArmQm31Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> [u32; 2] {
        if let Some(ExtPrepared::QuadMersenne31(pair)) = self.matrix.coeff_prepared(term, row) {
            *pair
        } else {
            elem_to_qm31(self.matrix.coeff_value(term, row))
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmRij16Coeffs<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, C> arm_bin::Coeffs16<TowerTables> for ArmRij16Coeffs<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn factors(&self, index: usize) -> TowerTables {
        match self.coeffs.prepared(index) {
            Some(ExtPrepared::Gf16Tables(t)) => *t,
            _ => TowerTables::from_raw(elem_to_le_word(self.coeffs.value(index)) as u16),
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmFp16Coeffs<'a, F: FieldBuffer, C> {
    coeffs: &'a C,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, C> arm_bin::Coeffs16<FpTowerTables> for ArmFp16Coeffs<'_, F, C>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    C: Coeffs<F>,
{
    #[inline]
    fn count(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn factors(&self, index: usize) -> FpTowerTables {
        match self.coeffs.prepared(index) {
            Some(ExtPrepared::Gf16Fp(t)) => *t,
            _ => FpTowerTables::from_raw(elem_to_le_word(self.coeffs.value(index)) as u16),
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmRij16Matrix<'a, F: FieldBuffer, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, M> KernelMatrix<TowerTables> for ArmRij16Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> TowerTables {
        match self.matrix.coeff_prepared(term, row) {
            Some(ExtPrepared::Gf16Tables(t)) => *t,
            _ => TowerTables::from_raw(elem_to_le_word(self.matrix.coeff_value(term, row)) as u16),
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
struct ArmFp16Matrix<'a, F: FieldBuffer, M> {
    matrix: &'a M,
    _marker: core::marker::PhantomData<F>,
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
impl<F, M> KernelMatrix<FpTowerTables> for ArmFp16Matrix<'_, F, M>
where
    F: FieldBuffer + KernelDispatch<Prepared = ExtPrepared<F>>,
    M: Matrix<F>,
{
    #[inline]
    fn len(&self) -> usize {
        self.matrix.sources()
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn coefficient(&self, term: usize, row: usize) -> FpTowerTables {
        match self.matrix.coeff_prepared(term, row) {
            Some(ExtPrepared::Gf16Fp(t)) => *t,
            _ => {
                FpTowerTables::from_raw(elem_to_le_word(self.matrix.coeff_value(term, row)) as u16)
            }
        }
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.matrix.source_bytes(term)
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn prepare<S: ExtensionSpec<D>, const D: usize>(
    coeff: Elem<Extension<S, D>>,
) -> ExtPrepared<Extension<S, D>> {
    match ExtClassOf::<S, D>::KIND {
        ExtClass::QuadMersenne31 => ExtPrepared::QuadMersenne31(elem_to_qm31(coeff)),
        ExtClass::FanPaar8 => {
            let raw = elem_to_le_word(coeff) as u8;
            ExtPrepared::Gf8(raw)
        }
        ExtClass::Rijndael16 => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let raw = elem_to_le_word(coeff) as u16;
                match crate::kernel::proof() {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(_) => return ExtPrepared::Gf16Compact(TowerCoeff::from_raw(raw)),
                    Proof::V3GfniCrypto(_) => {
                        return ExtPrepared::Gf16Compact(TowerCoeff::from_raw(raw));
                    }
                    Proof::V3(_) | Proof::V2(_) => {
                        return ExtPrepared::Gf16Tables(TowerTables::from_raw(raw));
                    }
                    Proof::Scalar => {}
                }
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if crate::kernel::proof().neon().is_some() {
                return ExtPrepared::Gf16Tables(TowerTables::from_raw(
                    elem_to_le_word(coeff) as u16
                ));
            }
            ExtPrepared::Scalar(coeff)
        }
        ExtClass::FanPaar16 => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let raw = elem_to_le_word(coeff) as u16;
                if !matches!(crate::kernel::proof(), Proof::Scalar) {
                    return ExtPrepared::Gf16Fp(FpTowerTables::from_raw(raw));
                }
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if crate::kernel::proof().neon().is_some() {
                return ExtPrepared::Gf16Fp(FpTowerTables::from_raw(elem_to_le_word(coeff) as u16));
            }
            ExtPrepared::Scalar(coeff)
        }
        ExtClass::Rijndael32 => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if matches!(crate::kernel::proof(), Proof::V3GfniCrypto(_)) {
                let raw = elem_to_le_word(coeff) as u32;
                return ExtPrepared::Gf32Compact {
                    coeff: raw,
                    tiles: gf32_tiles_raw(raw),
                };
            }
            #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
            if matches!(crate::kernel::proof(), Proof::V4x(_)) {
                let raw = elem_to_le_word(coeff) as u32;
                return ExtPrepared::Gf32Compact {
                    coeff: raw,
                    tiles: gf32_tiles_raw(raw),
                };
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if crate::kernel::proof().neon().is_some() {
                return ExtPrepared::Word32(elem_to_le_word(coeff) as u32);
            }
            ExtPrepared::Scalar(coeff)
        }
        ExtClass::Rijndael64 => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if matches!(crate::kernel::proof(), Proof::V3GfniCrypto(_)) {
                let raw = elem_to_le_word(coeff);
                return ExtPrepared::Gf64Compact {
                    coeff: raw,
                    tiles: gf64_tiles_raw(raw),
                };
            }
            #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
            if matches!(crate::kernel::proof(), Proof::V4x(_)) {
                let raw = elem_to_le_word(coeff);
                return ExtPrepared::Gf64Compact {
                    coeff: raw,
                    tiles: gf64_tiles_raw(raw),
                };
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if crate::kernel::proof().neon().is_some() {
                return ExtPrepared::Word64(elem_to_le_word(coeff));
            }
            ExtPrepared::Scalar(coeff)
        }
        ExtClass::FanPaar32 => ExtPrepared::Word32(elem_to_le_word(coeff) as u32),
        ExtClass::FanPaar64 => ExtPrepared::Word64(elem_to_le_word(coeff)),
        ExtClass::UnpaddedBinary | ExtClass::Scalar => ExtPrepared::Scalar(coeff),
    }
}

#[inline]
pub(crate) fn prepared_coeff<S: ExtensionSpec<D>, const D: usize>(
    prepared: &ExtPrepared<Extension<S, D>>,
) -> Elem<Extension<S, D>> {
    match prepared {
        ExtPrepared::Scalar(e) => *e,
        ExtPrepared::QuadMersenne31(pair) => qm31_to_elem(*pair),
        ExtPrepared::Gf8(b) => elem_from_le_word(u64::from(*b)),
        ExtPrepared::Gf16Compact(c) => elem_from_le_word(u64::from(c.coeff)),
        ExtPrepared::Gf16Tables(t) => elem_from_le_word(u64::from(t.coeff)),
        ExtPrepared::Gf16Fp(t) => elem_from_le_word(u64::from(t.coeff.to_raw())),
        ExtPrepared::Gf32Compact { coeff, .. } | ExtPrepared::Word32(coeff) => {
            elem_from_le_word(u64::from(*coeff))
        }
        ExtPrepared::Gf64Compact { coeff, .. } | ExtPrepared::Word64(coeff) => {
            elem_from_le_word(*coeff)
        }
    }
}

#[inline]
#[allow(clippy::extra_unused_type_parameters)]
pub(crate) fn backend<S: ExtensionSpec<D>, const D: usize>() -> Backend {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                return match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(_) => Backend::V4x,
                    Proof::V3GfniCrypto(_) | Proof::V3(_) => Backend::V3,
                    Proof::V2(_) => Backend::V2,
                    Proof::Scalar => Backend::Scalar,
                };
            }
            ExtClass::Rijndael16 | ExtClass::FanPaar16 => return proof.backend(),
            ExtClass::Rijndael32 | ExtClass::Rijndael64 => {
                return match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(_) => Backend::V4x,
                    Proof::V3GfniCrypto(_) => Backend::V3GfniCrypto,
                    _ => Backend::Scalar,
                };
            }
            ExtClass::FanPaar8 => {
                return match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(_) => Backend::V3,
                    Proof::V3GfniCrypto(_) | Proof::V3(_) => Backend::V3,
                    Proof::V2(_) => Backend::V2,
                    Proof::Scalar => Backend::Scalar,
                };
            }
            ExtClass::FanPaar32 | ExtClass::FanPaar64 => {
                return match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(_) => Backend::V4x,
                    Proof::V3GfniCrypto(_) => Backend::V3GfniCrypto,
                    Proof::V3(_) => Backend::V3,
                    Proof::V2(_) | Proof::Scalar => Backend::Scalar,
                };
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        let proof = crate::kernel::proof();
        if proof.neon().is_some() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31
                | ExtClass::Rijndael16
                | ExtClass::FanPaar16
                | ExtClass::Rijndael32
                | ExtClass::Rijndael64
                | ExtClass::FanPaar8
                | ExtClass::FanPaar32
                | ExtClass::FanPaar64 => return proof.backend(),
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    Backend::Scalar
}

#[inline]
pub(crate) fn add_assign<S: ExtensionSpec<D>, const D: usize>(dst: &mut [u8], src: &[u8]) {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        bytes::xor(dst, src);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let len = dst.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                return x86_qm31::add_assign_avx512(t.v4(), dst, src);
            }
        }
        if len >= QUAD_VECTOR_ADD_MIN_BYTES {
            if let Some(t) = proof.v3() {
                return x86_qm31::add_assign_avx2(t, dst, src);
            }
        }
        if let Some(t) = proof.v2() {
            return x86_qm31::add_assign_sse42(t, dst, src);
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::add_assign_sve2(t, dst, src);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::add_assign_neon(t, dst, src);
        }
    }
    fallback::add_assign::<Extension<S, D>>(dst, src);
}

#[inline]
pub(crate) fn sub_assign<S: ExtensionSpec<D>, const D: usize>(dst: &mut [u8], src: &[u8]) {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        bytes::xor(dst, src);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let len = dst.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                return x86_qm31::sub_assign_avx512(t.v4(), dst, src);
            }
        }
        if len >= QUAD_VECTOR_ADD_MIN_BYTES {
            if let Some(t) = proof.v3() {
                return x86_qm31::sub_assign_avx2(t, dst, src);
            }
        }
        if let Some(t) = proof.v2() {
            return x86_qm31::sub_assign_sse42(t, dst, src);
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::sub_assign_sve2(t, dst, src);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::sub_assign_neon(t, dst, src);
        }
    }
    fallback::sub_assign::<Extension<S, D>>(dst, src);
}

#[inline]
pub(crate) fn sub_into<S: ExtensionSpec<D>, const D: usize>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        bytes::sub_into_xor(dst, a, b);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let len = dst.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                return x86_qm31::sub_into_avx512(t.v4(), dst, a, b);
            }
        }
        if len >= QUAD_VECTOR_ADD_MIN_BYTES {
            if let Some(t) = proof.v3() {
                return x86_qm31::sub_into_avx2(t, dst, a, b);
            }
        }
        if let Some(t) = proof.v2() {
            return x86_qm31::sub_into_sse42(t, dst, a, b);
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::sub_into_sve2(t, dst, a, b);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::sub_into_neon(t, dst, a, b);
        }
    }
    fallback::sub_into::<Extension<S, D>>(dst, a, b);
}

#[inline]
pub(crate) fn add_gather_offsets<S: ExtensionSpec<D>, const D: usize>(
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        bytes::xor_gather(region, dst, offsets);
        return;
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::add_gather_offsets_sve2(t, region, dst, offsets);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::add_gather_offsets_neon(t, region, dst, offsets);
        }
    }
    let live = dst.len();
    for &start in offsets {
        add_assign::<S, D>(dst, &region[start as usize..start as usize + live]);
    }
}

#[inline]
pub(crate) fn add_scalar<S: ExtensionSpec<D>, const D: usize, const SUB: bool>(
    dst: &mut [u8],
    value: &ExtPrepared<Extension<S, D>>,
) {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        let elem = prepared_coeff::<S, D>(value);
        let mut buf = [0u8; 8];
        let bytes_len = <Extension<S, D> as FieldBuffer>::BYTES;
        if bytes_len <= 8 {
            Extension::<S, D>::encode(&mut buf[..bytes_len], elem);
            if dst.len() > crate::kernel::routing::XOR_INLINE_MAX {
                bytes::xor_broadcast(dst, &buf[..bytes_len]);
                return;
            }
            for chunk in dst.chunks_exact_mut(bytes_len) {
                for (d, &v) in chunk.iter_mut().zip(&buf[..bytes_len]) {
                    *d ^= v;
                }
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let ExtPrepared::QuadMersenne31(pair) = *value else {
            unreachable!();
        };
        let len = dst.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                if SUB {
                    return x86_qm31::sub_assign_scalar_avx512(t.v4(), dst, pair);
                }
                return x86_qm31::add_assign_scalar_avx512(t.v4(), dst, pair);
            }
        }
        if len >= QUAD_VECTOR_ADD_MIN_BYTES {
            if let Some(t) = proof.v3() {
                if SUB {
                    return x86_qm31::sub_assign_scalar_avx2(t, dst, pair);
                }
                return x86_qm31::add_assign_scalar_avx2(t, dst, pair);
            }
        }
        if let Some(t) = proof.v2() {
            if SUB {
                return x86_qm31::sub_assign_scalar_sse42(t, dst, pair);
            }
            return x86_qm31::add_assign_scalar_sse42(t, dst, pair);
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            let ExtPrepared::QuadMersenne31(pair) = *value else {
                unreachable!();
            };
            if SUB {
                return arm_sve2_qm31::sub_assign_scalar_sve2(t, dst, pair);
            }
            return arm_sve2_qm31::add_assign_scalar_sve2(t, dst, pair);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            let ExtPrepared::QuadMersenne31(pair) = *value else {
                unreachable!();
            };
            if SUB {
                return arm_qm31::sub_assign_scalar_neon(t, dst, pair);
            }
            return arm_qm31::add_assign_scalar_neon(t, dst, pair);
        }
    }
    fallback::add_scalar::<Extension<S, D>, SUB>(dst, prepared_coeff::<S, D>(value));
}

#[inline]
#[allow(clippy::too_many_lines)]
pub(crate) fn mul_assign<S: ExtensionSpec<D>, const D: usize>(
    dst: &mut [u8],
    coeff: &ExtPrepared<Extension<S, D>>,
) {
    let raw_coeff = prepared_coeff::<S, D>(coeff);
    if raw_coeff.is_one() {
        let class = ExtClassOf::<S, D>::KIND;
        if !(is_unpadded_binary(class) || class == ExtClass::QuadMersenne31) {
            fallback::mul_assign::<Extension<S, D>>(dst, raw_coeff);
        }
        return;
    }
    if raw_coeff.is_zero() {
        dst.fill(0);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let ExtPrepared::QuadMersenne31(pair) = *coeff else {
                    unreachable!();
                };
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if dst.len() >= 64 {
                        return x86_qm31::mul_assign_avx512(t.v4(), dst, pair);
                    }
                }
                if dst.len() >= QUAD_VECTOR_MUL_MIN_BYTES {
                    if let Some(t) = proof.v3() {
                        return x86_qm31::mul_assign_avx2(t, dst, pair);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_qm31::mul_assign_sse42(t, dst, pair);
                    }
                }
            }
            ExtClass::FanPaar8 => {
                let p = prep_to_gf8(coeff);
                if dst.len() >= FAN_PAAR_BYTE_SIMD_MIN {
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => return x86_gf8::mul_assign_avx2(t.v3(), dst, p.table),
                        Proof::V3GfniCrypto(t) => {
                            return x86_gf8::mul_assign_avx2(t.v3(), dst, p.table);
                        }
                        Proof::V3(t) => return x86_gf8::mul_assign_avx2(t, dst, p.table),
                        Proof::V2(t) => return x86_gf8::mul_assign_ssse3(t, dst, p.table),
                        Proof::Scalar => {}
                    }
                }
                return x86_gf8::mul_assign_nibble(dst, p.table);
            }
            ExtClass::Rijndael16 => match coeff {
                ExtPrepared::Gf16Compact(compact) => {
                    #[cfg(feature = "simd512")]
                    if let Some(t) = proof.v4x() {
                        if dst.len() >= 64 {
                            return x86_gf16::mul_assign_avx512(t, dst, *compact);
                        }
                    }
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf16::mul_assign_gfni(t, dst, *compact);
                    }
                }
                ExtPrepared::Gf16Tables(tables) => match proof {
                    Proof::V3(t) => return x86_gf16::mul_assign_avx2(t, dst, tables),
                    Proof::V2(t) => return x86_gf16::mul_assign_ssse3(t, dst, tables),
                    _ => {}
                },
                _ => {}
            },
            ExtClass::FanPaar16 => {
                if let ExtPrepared::Gf16Fp(tables) = coeff {
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            return x86_fp::gf16::mul_assign_avx2(t.v3(), dst, tables);
                        }
                        Proof::V3GfniCrypto(t) => {
                            return x86_fp::gf16::mul_assign_avx2(t.v3(), dst, tables);
                        }
                        Proof::V3(t) => return x86_fp::gf16::mul_assign_avx2(t, dst, tables),
                        Proof::V2(t) => return x86_fp::gf16::mul_assign_ssse3(t, dst, tables),
                        Proof::Scalar => {}
                    }
                }
            }
            ExtClass::Rijndael32 => {
                if let ExtPrepared::Gf32Compact { coeff, tiles } = *coeff {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf32::mul_assign_gfni(
                            t,
                            dst,
                            Elem::<Rijndael32>::from_internal(coeff),
                            tiles,
                        );
                    }
                }
            }
            ExtClass::Rijndael64 => {
                if let ExtPrepared::Gf64Compact { coeff, tiles } = *coeff {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf64::mul_assign_gfni(
                            t,
                            dst,
                            Elem::<Rijndael64>::from_internal(coeff),
                            tiles,
                        );
                    }
                }
            }
            ExtClass::FanPaar32 => {
                if let ExtPrepared::Word32(word) = *coeff {
                    if let Some(t) = proof.v3() {
                        return x86_fp::gf32::mul_assign_avx2(
                            t,
                            dst,
                            Elem::<FanPaar32>::from_internal(word),
                        );
                    }
                }
            }
            ExtClass::FanPaar64 => {
                if let ExtPrepared::Word64(word) = *coeff {
                    if let Some(t) = proof.v3() {
                        return x86_fp::gf64::mul_assign_avx2(
                            t,
                            dst,
                            Elem::<FanPaar64>::from_internal(word),
                        );
                    }
                }
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    let ExtPrepared::QuadMersenne31(pair) = *coeff else {
                        unreachable!();
                    };
                    return arm_sve2_qm31::mul_assign_sve2(t, dst, pair);
                }
                ExtClass::FanPaar8 => {
                    let p = arm_prep_to_gf8(coeff);
                    return arm_sve2_gf8::mul_assign_sve2(t, dst, p.table);
                }
                ExtClass::Rijndael16 => {
                    if let ExtPrepared::Gf16Tables(tables) = coeff {
                        return arm_sve2_bin::mul_assign_gf16_sve2(t, dst, tables);
                    }
                }
                ExtClass::FanPaar16 => {
                    if let ExtPrepared::Gf16Fp(tables) = coeff {
                        return arm_sve2_bin::mul_assign_gf16_sve2(t, dst, tables);
                    }
                }
                ExtClass::Rijndael32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        return arm_sve2_bin::mul_assign_rijndael32_sve2(
                            t,
                            dst,
                            Elem::<Rijndael32>::from_internal(w),
                        );
                    }
                }
                ExtClass::Rijndael64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        return arm_sve2_bin::mul_assign_rijndael64_sve2(
                            t,
                            dst,
                            Elem::<Rijndael64>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        return arm_sve2_bin::mul_assign_fan_paar32_sve2(
                            t,
                            dst,
                            Elem::<FanPaar32>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        return arm_sve2_bin::mul_assign_fan_paar64_sve2(
                            t,
                            dst,
                            Elem::<FanPaar64>::from_internal(w),
                        );
                    }
                }
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    let ExtPrepared::QuadMersenne31(pair) = *coeff else {
                        unreachable!();
                    };
                    return arm_qm31::mul_assign_neon(t, dst, pair);
                }
                ExtClass::FanPaar8 => {
                    let p = arm_prep_to_gf8(coeff);
                    return arm_gf8::mul_assign_neon(t, dst, p.table);
                }
                ExtClass::Rijndael16 => {
                    if let ExtPrepared::Gf16Tables(tables) = coeff {
                        return arm_bin::mul_assign_gf16_neon(t, dst, tables);
                    }
                }
                ExtClass::FanPaar16 => {
                    if let ExtPrepared::Gf16Fp(tables) = coeff {
                        return arm_bin::mul_assign_gf16_neon(t, dst, tables);
                    }
                }
                ExtClass::Rijndael32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        return arm_bin::mul_assign_rijndael32_neon(
                            t,
                            dst,
                            Elem::<Rijndael32>::from_internal(w),
                        );
                    }
                }
                ExtClass::Rijndael64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        return arm_bin::mul_assign_rijndael64_neon(
                            t,
                            dst,
                            Elem::<Rijndael64>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        return arm_bin::mul_assign_fan_paar32_neon(
                            t,
                            dst,
                            Elem::<FanPaar32>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        return arm_bin::mul_assign_fan_paar64_neon(
                            t,
                            dst,
                            Elem::<FanPaar64>::from_internal(w),
                        );
                    }
                }
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    fallback::mul_assign::<Extension<S, D>>(dst, raw_coeff);
}

#[inline]
#[allow(clippy::too_many_lines)]
pub(crate) fn mul_row<S: ExtensionSpec<D>, const D: usize, const ACC: bool>(
    dst: &mut [u8],
    coeff: &ExtPrepared<Extension<S, D>>,
    src: &[u8],
) {
    let raw_coeff = prepared_coeff::<S, D>(coeff);
    if raw_coeff.is_zero() {
        if !ACC {
            dst.fill(0);
        }
        return;
    }
    if raw_coeff.is_one() {
        if ACC {
            add_assign::<S, D>(dst, src);
        } else {
            let class = ExtClassOf::<S, D>::KIND;
            if is_unpadded_binary(class) || class == ExtClass::QuadMersenne31 {
                dst.copy_from_slice(src);
            } else {
                fallback::mul_row::<Extension<S, D>, false>(dst, raw_coeff, src);
            }
        }
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let ExtPrepared::QuadMersenne31(pair) = *coeff else {
                    unreachable!();
                };
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if dst.len() >= 64 {
                        if ACC {
                            return x86_qm31::mul_add_avx512(t.v4(), dst, pair, src);
                        }
                        return x86_qm31::mul_into_avx512(t.v4(), dst, pair, src);
                    }
                }
                if dst.len() >= QUAD_VECTOR_MUL_MIN_BYTES {
                    if let Some(t) = proof.v3() {
                        if ACC {
                            return x86_qm31::mul_add_avx2(t, dst, pair, src);
                        }
                        return x86_qm31::mul_into_avx2(t, dst, pair, src);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v2() {
                        if ACC {
                            return x86_qm31::mul_add_sse42(t, dst, pair, src);
                        }
                        return x86_qm31::mul_into_sse42(t, dst, pair, src);
                    }
                }
            }
            ExtClass::FanPaar8 => {
                let p = prep_to_gf8(coeff);
                if dst.len() >= FAN_PAAR_BYTE_SIMD_MIN {
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            if ACC {
                                return x86_gf8::mul_add_avx2(t.v3(), dst, p.table, src);
                            }
                            return x86_gf8::mul_into_avx2(t.v3(), dst, p.table, src);
                        }
                        Proof::V3GfniCrypto(t) => {
                            if ACC {
                                return x86_gf8::mul_add_avx2(t.v3(), dst, p.table, src);
                            }
                            return x86_gf8::mul_into_avx2(t.v3(), dst, p.table, src);
                        }
                        Proof::V3(t) => {
                            if ACC {
                                return x86_gf8::mul_add_avx2(t, dst, p.table, src);
                            }
                            return x86_gf8::mul_into_avx2(t, dst, p.table, src);
                        }
                        Proof::V2(t) => {
                            if ACC {
                                return x86_gf8::mul_add_ssse3(t, dst, p.table, src);
                            }
                            return x86_gf8::mul_into_ssse3(t, dst, p.table, src);
                        }
                        Proof::Scalar => {}
                    }
                }
                if ACC {
                    return x86_gf8::mul_add_nibble(dst, p.table, src);
                }
                return x86_gf8::mul_into_nibble(dst, p.table, src);
            }
            ExtClass::Rijndael16 => match coeff {
                ExtPrepared::Gf16Compact(compact) => {
                    #[cfg(feature = "simd512")]
                    if let Some(t) = proof.v4x() {
                        if dst.len() >= 64 {
                            if ACC {
                                return x86_gf16::mul_add_avx512(t, dst, *compact, src);
                            }
                            return x86_gf16::mul_into_avx512(t, dst, *compact, src);
                        }
                    }
                    if let Some(t) = proof.v3_gfni_crypto() {
                        if ACC {
                            return x86_gf16::mul_add_gfni(t, dst, *compact, src);
                        }
                        return x86_gf16::mul_into_gfni(t, dst, *compact, src);
                    }
                }
                ExtPrepared::Gf16Tables(tables) => match proof {
                    Proof::V3(t) => {
                        if ACC {
                            return x86_gf16::mul_add_avx2(t, dst, tables, src);
                        }
                        return x86_gf16::mul_into_avx2(t, dst, tables, src);
                    }
                    Proof::V2(t) => {
                        if ACC {
                            return x86_gf16::mul_add_ssse3(t, dst, tables, src);
                        }
                        return x86_gf16::mul_into_ssse3(t, dst, tables, src);
                    }
                    _ => {}
                },
                _ => {}
            },
            ExtClass::FanPaar16 => {
                if let ExtPrepared::Gf16Fp(tables) = coeff {
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) => {
                            if ACC {
                                return x86_fp::gf16::mul_add_avx2(t.v3(), dst, tables, src);
                            }
                            return x86_fp::gf16::mul_into_avx2(t.v3(), dst, tables, src);
                        }
                        Proof::V3GfniCrypto(t) => {
                            if ACC {
                                return x86_fp::gf16::mul_add_avx2(t.v3(), dst, tables, src);
                            }
                            return x86_fp::gf16::mul_into_avx2(t.v3(), dst, tables, src);
                        }
                        Proof::V3(t) => {
                            if ACC {
                                return x86_fp::gf16::mul_add_avx2(t, dst, tables, src);
                            }
                            return x86_fp::gf16::mul_into_avx2(t, dst, tables, src);
                        }
                        Proof::V2(t) => {
                            if ACC {
                                return x86_fp::gf16::mul_add_ssse3(t, dst, tables, src);
                            }
                            return x86_fp::gf16::mul_into_ssse3(t, dst, tables, src);
                        }
                        Proof::Scalar => {}
                    }
                }
            }
            ExtClass::Rijndael32 => {
                if let ExtPrepared::Gf32Compact { coeff, tiles } = *coeff {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        let e = Elem::<Rijndael32>::from_internal(coeff);
                        if ACC {
                            return x86_gf32::mul_add_gfni(t, dst, e, tiles, src);
                        }
                        return x86_gf32::mul_into_gfni(t, dst, e, tiles, src);
                    }
                }
            }
            ExtClass::Rijndael64 => {
                if let ExtPrepared::Gf64Compact { coeff, tiles } = *coeff {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        let e = Elem::<Rijndael64>::from_internal(coeff);
                        if ACC {
                            return x86_gf64::mul_add_gfni(t, dst, e, tiles, src);
                        }
                        return x86_gf64::mul_into_gfni(t, dst, e, tiles, src);
                    }
                }
            }
            ExtClass::FanPaar32 => {
                if let ExtPrepared::Word32(word) = *coeff {
                    if let Some(t) = proof.v3() {
                        let e = Elem::<FanPaar32>::from_internal(word);
                        if ACC {
                            return x86_fp::gf32::mul_add_avx2(t, dst, e, src);
                        }
                        return x86_fp::gf32::mul_into_avx2(t, dst, e, src);
                    }
                }
            }
            ExtClass::FanPaar64 => {
                if let ExtPrepared::Word64(word) = *coeff {
                    if let Some(t) = proof.v3() {
                        let e = Elem::<FanPaar64>::from_internal(word);
                        if ACC {
                            return x86_fp::gf64::mul_add_avx2(t, dst, e, src);
                        }
                        return x86_fp::gf64::mul_into_avx2(t, dst, e, src);
                    }
                }
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    let ExtPrepared::QuadMersenne31(pair) = *coeff else {
                        unreachable!();
                    };
                    if ACC {
                        return arm_sve2_qm31::mul_add_sve2(t, dst, pair, src);
                    }
                    return arm_sve2_qm31::mul_into_sve2(t, dst, pair, src);
                }
                ExtClass::FanPaar8 => {
                    let p = arm_prep_to_gf8(coeff);
                    if ACC {
                        return arm_sve2_gf8::mul_add_sve2(t, dst, p.table, src);
                    }
                    return arm_sve2_gf8::mul_into_sve2(t, dst, p.table, src);
                }
                ExtClass::Rijndael16 => {
                    if let ExtPrepared::Gf16Tables(tables) = coeff {
                        if ACC {
                            return arm_sve2_bin::mul_add_gf16_sve2(t, dst, tables, src);
                        }
                        return arm_sve2_bin::mul_into_gf16_sve2(t, dst, tables, src);
                    }
                }
                ExtClass::FanPaar16 => {
                    if let ExtPrepared::Gf16Fp(tables) = coeff {
                        if ACC {
                            return arm_sve2_bin::mul_add_gf16_sve2(t, dst, tables, src);
                        }
                        return arm_sve2_bin::mul_into_gf16_sve2(t, dst, tables, src);
                    }
                }
                ExtClass::Rijndael32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        let e = Elem::<Rijndael32>::from_internal(w);
                        if ACC {
                            return arm_sve2_bin::mul_add_rijndael32_sve2(t, dst, e, src);
                        }
                        return arm_sve2_bin::mul_into_rijndael32_sve2(t, dst, e, src);
                    }
                }
                ExtClass::Rijndael64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        let e = Elem::<Rijndael64>::from_internal(w);
                        if ACC {
                            return arm_sve2_bin::mul_add_rijndael64_sve2(t, dst, e, src);
                        }
                        return arm_sve2_bin::mul_into_rijndael64_sve2(t, dst, e, src);
                    }
                }
                ExtClass::FanPaar32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        let e = Elem::<FanPaar32>::from_internal(w);
                        if ACC {
                            return arm_sve2_bin::mul_add_fan_paar32_sve2(t, dst, e, src);
                        }
                        return arm_sve2_bin::mul_into_fan_paar32_sve2(t, dst, e, src);
                    }
                }
                ExtClass::FanPaar64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        let e = Elem::<FanPaar64>::from_internal(w);
                        if ACC {
                            return arm_sve2_bin::mul_add_fan_paar64_sve2(t, dst, e, src);
                        }
                        return arm_sve2_bin::mul_into_fan_paar64_sve2(t, dst, e, src);
                    }
                }
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    let ExtPrepared::QuadMersenne31(pair) = *coeff else {
                        unreachable!();
                    };
                    if ACC {
                        return arm_qm31::mul_add_neon(t, dst, pair, src);
                    }
                    return arm_qm31::mul_into_neon(t, dst, pair, src);
                }
                ExtClass::FanPaar8 => {
                    let p = arm_prep_to_gf8(coeff);
                    if ACC {
                        return arm_gf8::mul_add_neon(t, dst, p.table, src);
                    }
                    return arm_gf8::mul_into_neon(t, dst, p.table, src);
                }
                ExtClass::Rijndael16 => {
                    if let ExtPrepared::Gf16Tables(tables) = coeff {
                        if ACC {
                            return arm_bin::mul_add_gf16_neon(t, dst, tables, src);
                        }
                        return arm_bin::mul_into_gf16_neon(t, dst, tables, src);
                    }
                }
                ExtClass::FanPaar16 => {
                    if let ExtPrepared::Gf16Fp(tables) = coeff {
                        if ACC {
                            return arm_bin::mul_add_gf16_neon(t, dst, tables, src);
                        }
                        return arm_bin::mul_into_gf16_neon(t, dst, tables, src);
                    }
                }
                ExtClass::Rijndael32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        let e = Elem::<Rijndael32>::from_internal(w);
                        if ACC {
                            return arm_bin::mul_add_rijndael32_neon(t, dst, e, src);
                        }
                        return arm_bin::mul_into_rijndael32_neon(t, dst, e, src);
                    }
                }
                ExtClass::Rijndael64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        let e = Elem::<Rijndael64>::from_internal(w);
                        if ACC {
                            return arm_bin::mul_add_rijndael64_neon(t, dst, e, src);
                        }
                        return arm_bin::mul_into_rijndael64_neon(t, dst, e, src);
                    }
                }
                ExtClass::FanPaar32 => {
                    if let ExtPrepared::Word32(w) = *coeff {
                        let e = Elem::<FanPaar32>::from_internal(w);
                        if ACC {
                            return arm_bin::mul_add_fan_paar32_neon(t, dst, e, src);
                        }
                        return arm_bin::mul_into_fan_paar32_neon(t, dst, e, src);
                    }
                }
                ExtClass::FanPaar64 => {
                    if let ExtPrepared::Word64(w) = *coeff {
                        let e = Elem::<FanPaar64>::from_internal(w);
                        if ACC {
                            return arm_bin::mul_add_fan_paar64_neon(t, dst, e, src);
                        }
                        return arm_bin::mul_into_fan_paar64_neon(t, dst, e, src);
                    }
                }
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    fallback::mul_row::<Extension<S, D>, ACC>(dst, raw_coeff, src);
}

#[inline]
pub(crate) fn scatter<S: ExtensionSpec<D>, const D: usize, const ACC: bool, C>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &C,
    src: &[u8],
) where
    Extension<S, D>: KernelDispatch<Prepared = ExtPrepared<Extension<S, D>>>,
    C: Coeffs<Extension<S, D>>,
{
    if coeffs.len() == 0 || row_len == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match ExtClassOf::<S, D>::KIND {
        ExtClass::FanPaar8 => {
            let proof = crate::kernel::proof();
            if ACC {
                let adapter = Fp8Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        return x86_gf8::mul_add_scatter_avx2(t.v3(), rows, row_len, &adapter, src);
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf8::mul_add_scatter_avx2(t.v3(), rows, row_len, &adapter, src);
                    }
                    Proof::V3(t) => {
                        return x86_gf8::mul_add_scatter_avx2(t, rows, row_len, &adapter, src);
                    }
                    Proof::V2(t) => {
                        return x86_gf8::mul_add_scatter_ssse3(t, rows, row_len, &adapter, src);
                    }
                    Proof::Scalar => {}
                }
            } else {
                let terms = Fp8ScatterMatrix {
                    coeffs,
                    src,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        return x86_gf8::mul_into_matrix_avx2_with(
                            t.v3(),
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf8::mul_into_matrix_avx2_with(
                            t.v3(),
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V3(t) => {
                        return x86_gf8::mul_into_matrix_avx2_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V2(t) => {
                        return x86_gf8::mul_into_matrix_ssse3_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::Scalar => {}
                }
            }
        }
        ExtClass::Rijndael16 => {
            let proof = crate::kernel::proof();
            if ACC {
                let adapter = Rij16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        let terms = Rij16ScatterMatrix {
                            coeffs,
                            src,
                            _marker: core::marker::PhantomData,
                        };
                        return x86_gf16::mul_add_matrix_avx512_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf16::mul_add_scatter_gfni(t, rows, row_len, &adapter, src);
                    }
                    Proof::V3(t) => {
                        return x86_gf16::mul_add_scatter_avx2(t, rows, row_len, &adapter, src);
                    }
                    Proof::V2(t) => {
                        return x86_gf16::mul_add_scatter_ssse3(t, rows, row_len, &adapter, src);
                    }
                    Proof::Scalar => {}
                }
            } else {
                let terms = Rij16ScatterMatrix {
                    coeffs,
                    src,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        return x86_gf16::mul_into_matrix_avx512_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf16::mul_into_matrix_gfni_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V3(t) => {
                        return x86_gf16::mul_into_matrix_avx2_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::V2(t) => {
                        return x86_gf16::mul_into_matrix_ssse3_with(
                            t,
                            rows,
                            row_len,
                            coeffs.len(),
                            &terms,
                        );
                    }
                    Proof::Scalar => {}
                }
            }
        }
        _ => {}
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = crate::kernel::proof().sve2() {
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let adapter = ArmQm31Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                return arm_sve2_qm31::mul_scatter_sve2::<ACC>(t, rows, row_len, &adapter, src);
            }
            ExtClass::FanPaar8 => {
                let adapter = ArmFp8Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_sve2_gf8::mul_add_scatter_sve2(t, rows, row_len, &adapter, src);
                }
                return arm_sve2_gf8::mul_into_scatter_sve2(t, rows, row_len, &adapter, src);
            }
            ExtClass::Rijndael16 => {
                let adapter = ArmRij16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                return arm_sve2_bin::mul_scatter_gf16_sve2::<TowerTables, ACC>(
                    t, rows, row_len, &adapter, src,
                );
            }
            ExtClass::FanPaar16 => {
                let adapter = ArmFp16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                return arm_sve2_bin::mul_scatter_gf16_sve2::<FpTowerTables, ACC>(
                    t, rows, row_len, &adapter, src,
                );
            }
            _ => {}
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = crate::kernel::proof().neon() {
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let adapter = ArmQm31Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                return arm_qm31::mul_scatter_neon::<ACC>(t, rows, row_len, &adapter, src);
            }
            ExtClass::FanPaar8 => {
                let adapter = ArmFp8Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_gf8::mul_add_scatter_neon(t, rows, row_len, &adapter, src);
                }
                return arm_gf8::mul_into_scatter_neon(t, rows, row_len, &adapter, src);
            }
            ExtClass::Rijndael16 => {
                let adapter = ArmRij16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                return arm_bin::mul_scatter_gf16_neon::<TowerTables, ACC>(
                    t, rows, row_len, &adapter, src,
                );
            }
            ExtClass::FanPaar16 => {
                let adapter = ArmFp16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                return arm_bin::mul_scatter_gf16_neon::<FpTowerTables, ACC>(
                    t, rows, row_len, &adapter, src,
                );
            }
            _ => {}
        }
    }
    fallback::scatter::<Extension<S, D>, ACC, C>(rows, row_len, coeffs, src);
}

#[inline]
pub(crate) fn gather<S: ExtensionSpec<D>, const D: usize, const ACC: bool, C>(
    dst: &mut [u8],
    coeffs: &C,
    srcs: &[&[u8]],
) where
    Extension<S, D>: KernelDispatch<Prepared = ExtPrepared<Extension<S, D>>>,
    C: Coeffs<Extension<S, D>>,
{
    if dst.is_empty() {
        return;
    }
    if coeffs.len() == 0 {
        if !ACC {
            dst.fill(0);
        }
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match ExtClassOf::<S, D>::KIND {
        ExtClass::FanPaar8 => {
            let proof = crate::kernel::proof();
            if ACC {
                let adapter = Fp8Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        return x86_gf8::mul_add_gather_avx2(t.v3(), dst, &adapter, srcs);
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf8::mul_add_gather_avx2(t.v3(), dst, &adapter, srcs);
                    }
                    Proof::V3(t) => return x86_gf8::mul_add_gather_avx2(t, dst, &adapter, srcs),
                    Proof::V2(t) => return x86_gf8::mul_add_gather_ssse3(t, dst, &adapter, srcs),
                    Proof::Scalar => {}
                }
            } else {
                let row_len = dst.len();
                let terms = Fp8GatherMatrix {
                    coeffs,
                    srcs,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        return x86_gf8::mul_into_matrix_avx2_with(t.v3(), dst, row_len, 1, &terms);
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf8::mul_into_matrix_avx2_with(t.v3(), dst, row_len, 1, &terms);
                    }
                    Proof::V3(t) => {
                        return x86_gf8::mul_into_matrix_avx2_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::V2(t) => {
                        return x86_gf8::mul_into_matrix_ssse3_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::Scalar => {}
                }
            }
        }
        ExtClass::Rijndael16 => {
            let proof = crate::kernel::proof();
            if ACC {
                let adapter = Rij16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        let row_len = dst.len();
                        let terms = Rij16GatherMatrix {
                            coeffs,
                            srcs,
                            _marker: core::marker::PhantomData,
                        };
                        return x86_gf16::mul_add_matrix_avx512_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf16::mul_add_gather_gfni(t, dst, &adapter, srcs);
                    }
                    Proof::V3(t) => {
                        let row_len = dst.len();
                        let terms = Rij16GatherMatrix {
                            coeffs,
                            srcs,
                            _marker: core::marker::PhantomData,
                        };
                        return x86_gf16::mul_add_matrix_avx2_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::V2(t) => {
                        return x86_gf16::mul_add_gather_ssse3(t, dst, &adapter, srcs);
                    }
                    Proof::Scalar => {}
                }
            } else {
                let row_len = dst.len();
                let terms = Rij16GatherMatrix {
                    coeffs,
                    srcs,
                    _marker: core::marker::PhantomData,
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) => {
                        return x86_gf16::mul_into_matrix_avx512_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::V3GfniCrypto(t) => {
                        return x86_gf16::mul_into_matrix_gfni_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::V3(t) => {
                        return x86_gf16::mul_into_matrix_avx2_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::V2(t) => {
                        return x86_gf16::mul_into_matrix_ssse3_with(t, dst, row_len, 1, &terms);
                    }
                    Proof::Scalar => {}
                }
            }
        }
        _ => {}
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = crate::kernel::proof().sve2() {
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let adapter = ArmQm31Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_sve2_qm31::mul_add_gather_sve2(t, dst, &adapter, srcs);
                }
                return arm_sve2_qm31::mul_into_gather_sve2(t, dst, &adapter, srcs);
            }
            ExtClass::FanPaar8 => {
                let adapter = ArmFp8Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_sve2_gf8::mul_add_gather_sve2(t, dst, &adapter, srcs);
                }
                return arm_sve2_gf8::mul_into_gather_sve2(t, dst, &adapter, srcs);
            }
            ExtClass::Rijndael16 => {
                let adapter = ArmRij16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_sve2_bin::mul_add_gather_gf16_sve2(t, dst, &adapter, srcs);
                }
                return arm_sve2_bin::mul_into_gather_gf16_sve2(t, dst, &adapter, srcs);
            }
            ExtClass::FanPaar16 => {
                let adapter = ArmFp16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_sve2_bin::mul_add_gather_gf16_sve2(t, dst, &adapter, srcs);
                }
                return arm_sve2_bin::mul_into_gather_gf16_sve2(t, dst, &adapter, srcs);
            }
            _ => {}
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = crate::kernel::proof().neon() {
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let adapter = ArmQm31Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_qm31::mul_add_gather_neon(t, dst, &adapter, srcs);
                }
                return arm_qm31::mul_into_gather_neon(t, dst, &adapter, srcs);
            }
            ExtClass::FanPaar8 => {
                let adapter = ArmFp8Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_gf8::mul_add_gather_neon(t, dst, &adapter, srcs);
                }
                return arm_gf8::mul_into_gather_neon(t, dst, &adapter, srcs);
            }
            ExtClass::Rijndael16 => {
                let adapter = ArmRij16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_bin::mul_add_gather_gf16_neon(t, dst, &adapter, srcs);
                }
                return arm_bin::mul_into_gather_gf16_neon(t, dst, &adapter, srcs);
            }
            ExtClass::FanPaar16 => {
                let adapter = ArmFp16Coeffs {
                    coeffs,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if ACC {
                    return arm_bin::mul_add_gather_gf16_neon(t, dst, &adapter, srcs);
                }
                return arm_bin::mul_into_gather_gf16_neon(t, dst, &adapter, srcs);
            }
            _ => {}
        }
    }
    fallback::gather::<Extension<S, D>, ACC, C>(dst, coeffs, srcs);
}

#[inline]
#[allow(clippy::too_many_lines)]
pub(crate) fn matrix<S: ExtensionSpec<D>, const D: usize, const ACC: bool, M, R>(
    dst: &mut [u8],
    row_len: usize,
    addr: &R,
    matrix: &M,
) where
    Extension<S, D>: KernelDispatch<Prepared = ExtPrepared<Extension<S, D>>>,
    M: Matrix<Extension<S, D>>,
    R: RowAddr,
{
    let nrows = addr.len();
    if nrows == 0 || row_len == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match ExtClassOf::<S, D>::KIND {
        ExtClass::FanPaar8 => {
            let terms = Fp8Matrix {
                matrix,
                _marker: core::marker::PhantomData,
            };
            let proof = crate::kernel::proof();
            match proof {
                #[cfg(feature = "simd512")]
                Proof::V4x(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf8::mul_add_matrix_avx2_with(t.v3(), dst, c_len, nrows, &terms);
                        } else {
                            x86_gf8::mul_into_matrix_avx2_with(t.v3(), dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf8::mul_add_matrix_at_avx2_with(
                                t.v3(),
                                dst,
                                row_len,
                                &offsets,
                                &terms,
                            );
                        } else {
                            x86_gf8::mul_into_matrix_at_avx2_with(
                                t.v3(),
                                dst,
                                row_len,
                                &offsets,
                                &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::V3GfniCrypto(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf8::mul_add_matrix_avx2_with(t.v3(), dst, c_len, nrows, &terms);
                        } else {
                            x86_gf8::mul_into_matrix_avx2_with(t.v3(), dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf8::mul_add_matrix_at_avx2_with(
                                t.v3(),
                                dst,
                                row_len,
                                &offsets,
                                &terms,
                            );
                        } else {
                            x86_gf8::mul_into_matrix_at_avx2_with(
                                t.v3(),
                                dst,
                                row_len,
                                &offsets,
                                &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::V3(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf8::mul_add_matrix_avx2_with(t, dst, c_len, nrows, &terms);
                        } else {
                            x86_gf8::mul_into_matrix_avx2_with(t, dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf8::mul_add_matrix_at_avx2_with(t, dst, row_len, &offsets, &terms);
                        } else {
                            x86_gf8::mul_into_matrix_at_avx2_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::V2(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf8::mul_add_matrix_ssse3_with(t, dst, c_len, nrows, &terms);
                        } else {
                            x86_gf8::mul_into_matrix_ssse3_with(t, dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf8::mul_add_matrix_at_ssse3_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        } else {
                            x86_gf8::mul_into_matrix_at_ssse3_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::Scalar => {}
            }
        }
        ExtClass::Rijndael16 => {
            let terms = Rij16Matrix {
                matrix,
                _marker: core::marker::PhantomData,
            };
            let proof = crate::kernel::proof();
            match proof {
                #[cfg(feature = "simd512")]
                Proof::V4x(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf16::mul_add_matrix_avx512_with(t, dst, c_len, nrows, &terms);
                        } else {
                            x86_gf16::mul_into_matrix_avx512_with(t, dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf16::mul_add_matrix_at_avx512_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        } else {
                            x86_gf16::mul_into_matrix_at_avx512_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::V3GfniCrypto(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf16::mul_add_matrix_gfni_with(t, dst, c_len, nrows, &terms);
                        } else {
                            x86_gf16::mul_into_matrix_gfni_with(t, dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf16::mul_add_matrix_at_gfni_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        } else {
                            x86_gf16::mul_into_matrix_at_gfni_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::V3(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf16::mul_add_matrix_avx2_with(t, dst, c_len, nrows, &terms);
                        } else {
                            x86_gf16::mul_into_matrix_avx2_with(t, dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf16::mul_add_matrix_at_avx2_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        } else {
                            x86_gf16::mul_into_matrix_at_avx2_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::V2(t) => {
                    if let Some(c_len) = addr.contiguous_row_len() {
                        if ACC {
                            x86_gf16::mul_add_matrix_ssse3_with(t, dst, c_len, nrows, &terms);
                        } else {
                            x86_gf16::mul_into_matrix_ssse3_with(t, dst, c_len, nrows, &terms);
                        }
                    } else {
                        let offsets = AddrOffsets(addr);
                        if ACC {
                            x86_gf16::mul_add_matrix_at_ssse3_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        } else {
                            x86_gf16::mul_into_matrix_at_ssse3_with(
                                t, dst, row_len, &offsets, &terms,
                            );
                        }
                    }
                    return;
                }
                Proof::Scalar => {}
            }
        }
        _ => {}
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = crate::kernel::proof().sve2() {
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let terms = ArmQm31Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    arm_sve2_qm31::mul_matrix_sve2_with::<_, ACC>(t, dst, c_len, &terms);
                } else {
                    let offsets = AddrOffsets(addr);
                    arm_sve2_qm31::mul_matrix_at_sve2_with::<_, _, ACC>(
                        t, dst, &offsets, row_len, &terms,
                    );
                }
                return;
            }
            ExtClass::FanPaar8 => {
                let terms = ArmFp8Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    if ACC {
                        arm_sve2_gf8::mul_add_matrix_sve2_with(t, dst, c_len, &terms);
                    } else {
                        arm_sve2_gf8::mul_into_matrix_sve2_with(t, dst, c_len, &terms);
                    }
                } else {
                    let offsets = AddrOffsets(addr);
                    if ACC {
                        arm_sve2_gf8::mul_add_matrix_at_sve2_with(
                            t, dst, &offsets, row_len, &terms,
                        );
                    } else {
                        arm_sve2_gf8::mul_into_matrix_at_sve2_with(
                            t, dst, &offsets, row_len, &terms,
                        );
                    }
                }
                return;
            }
            ExtClass::Rijndael16 => {
                let terms = ArmRij16Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    arm_sve2_bin::mul_matrix_gf16_sve2_with::<TowerTables, _, ACC>(
                        t, dst, c_len, &terms,
                    );
                } else {
                    let offsets = AddrOffsets(addr);
                    arm_sve2_bin::mul_matrix_at_gf16_sve2_with::<TowerTables, _, _, ACC>(
                        t, dst, &offsets, row_len, &terms,
                    );
                }
                return;
            }
            ExtClass::FanPaar16 => {
                let terms = ArmFp16Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    arm_sve2_bin::mul_matrix_gf16_sve2_with::<FpTowerTables, _, ACC>(
                        t, dst, c_len, &terms,
                    );
                } else {
                    let offsets = AddrOffsets(addr);
                    arm_sve2_bin::mul_matrix_at_gf16_sve2_with::<FpTowerTables, _, _, ACC>(
                        t, dst, &offsets, row_len, &terms,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = crate::kernel::proof().neon() {
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let terms = ArmQm31Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    arm_qm31::mul_matrix_neon_with::<_, ACC>(t, dst, c_len, &terms);
                } else {
                    let offsets = AddrOffsets(addr);
                    arm_qm31::mul_matrix_at_neon_with::<_, _, ACC>(
                        t, dst, &offsets, row_len, &terms,
                    );
                }
                return;
            }
            ExtClass::FanPaar8 => {
                let terms = ArmFp8Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    if ACC {
                        arm_gf8::mul_add_matrix_neon_with(t, dst, c_len, &terms);
                    } else {
                        arm_gf8::mul_into_matrix_neon_with(t, dst, c_len, &terms);
                    }
                } else {
                    let offsets = AddrOffsets(addr);
                    if ACC {
                        arm_gf8::mul_add_matrix_at_neon_with(t, dst, &offsets, row_len, &terms);
                    } else {
                        arm_gf8::mul_into_matrix_at_neon_with(t, dst, &offsets, row_len, &terms);
                    }
                }
                return;
            }
            ExtClass::Rijndael16 => {
                let terms = ArmRij16Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    arm_bin::mul_matrix_gf16_neon_with::<TowerTables, _, ACC>(
                        t, dst, c_len, &terms,
                    );
                } else {
                    let offsets = AddrOffsets(addr);
                    arm_bin::mul_matrix_at_gf16_neon_with::<TowerTables, _, _, ACC>(
                        t, dst, &offsets, row_len, &terms,
                    );
                }
                return;
            }
            ExtClass::FanPaar16 => {
                let terms = ArmFp16Matrix {
                    matrix,
                    _marker: core::marker::PhantomData::<Extension<S, D>>,
                };
                if let Some(c_len) = addr.contiguous_row_len() {
                    arm_bin::mul_matrix_gf16_neon_with::<FpTowerTables, _, ACC>(
                        t, dst, c_len, &terms,
                    );
                } else {
                    let offsets = AddrOffsets(addr);
                    arm_bin::mul_matrix_at_gf16_neon_with::<FpTowerTables, _, _, ACC>(
                        t, dst, &offsets, row_len, &terms,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    fallback::matrix::<Extension<S, D>, ACC, M, R>(dst, row_len, addr, matrix);
}

#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[inline]
pub(crate) fn matrix_rows_plan<S: ExtensionSpec<D>, const D: usize, const ACC: bool>(
    dsts: &mut [&mut [u8]],
    coeffs: &[ExtPrepared<Extension<S, D>>],
    srcs: &[&[u8]],
) where
    Extension<S, D>: KernelDispatch<Prepared = ExtPrepared<Extension<S, D>>>,
{
    if dsts.is_empty() || dsts[0].is_empty() {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if ExtClassOf::<S, D>::KIND == ExtClass::Rijndael16 {
        let terms = Rij16PreparedRowsMatrix {
            coeffs,
            nrows: dsts.len(),
            srcs,
        };
        let proof = crate::kernel::proof();
        match proof {
            #[cfg(feature = "simd512")]
            Proof::V4x(t) => {
                if ACC {
                    x86_gf16::mul_add_matrix_rows_avx512_with(t, dsts, &terms);
                } else {
                    x86_gf16::mul_into_matrix_rows_avx512_with(t, dsts, &terms);
                }
                return;
            }
            Proof::V3GfniCrypto(t) => {
                if ACC {
                    x86_gf16::mul_add_matrix_rows_gfni_with(t, dsts, &terms);
                } else {
                    x86_gf16::mul_into_matrix_rows_gfni_with(t, dsts, &terms);
                }
                return;
            }
            _ => {}
        }
    }
    fallback::matrix_rows_plan::<Extension<S, D>, ACC>(dsts, coeffs, srcs);
}

#[inline]
pub(crate) fn horner_lanes_into<S: ExtensionSpec<D>, const D: usize>(
    dst: &mut [u8],
    points: &[u8],
    coeffs: &[u8],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if ExtClassOf::<S, D>::KIND == ExtClass::Rijndael16 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().v3_gfni_crypto() {
            return x86_gf16::horner_lanes_gfni(t, dst, points, coeffs, RIJNDAEL16_B);
        }
    }
    fallback::horner_lanes_into::<Extension<S, D>>(dst, points, coeffs);
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn mul_elementwise_into<S: ExtensionSpec<D>, const D: usize>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if dst.len() >= 64 {
                        return x86_qm31::mul_elementwise_avx512(t.v4(), dst, a, b);
                    }
                }
                if dst.len() >= QUAD_VECTOR_MUL_MIN_BYTES {
                    if let Some(t) = proof.v3() {
                        return x86_qm31::mul_elementwise_avx2(t, dst, a, b);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_qm31::mul_elementwise_sse42(t, dst, a, b);
                    }
                }
            }
            ExtClass::Rijndael16 => {
                let delta = &AES_BANK[RIJNDAEL16_B as usize];
                let red = (AES_POLY & 0xFF) as u8;
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if dst.len() >= 64 {
                        return x86_gf16::mul_elementwise_avx512(t, dst, a, b, RIJNDAEL16_B, red);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf16::mul_elementwise_gfni(t, dst, a, b, RIJNDAEL16_B, red);
                    }
                }
                if dst.len() >= 32 {
                    if let Some(t) = proof.v3() {
                        return x86_gf16::mul_elementwise_avx2(t, dst, a, b, delta, red);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_gf16::mul_elementwise_ssse3(t, dst, a, b, delta, red);
                    }
                }
            }
            _ => {}
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    return arm_sve2_qm31::mul_elementwise_sve2(t, dst, a, b);
                }
                ExtClass::Rijndael16 => {
                    let delta = &AES_BANK[RIJNDAEL16_B as usize];
                    let red = (AES_POLY & 0xFF) as u8;
                    return arm_sve2_bin::mul_elementwise_gf16_sve2(t, dst, a, b, delta, red);
                }
                _ => {}
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    return arm_qm31::mul_elementwise_neon(t, dst, a, b);
                }
                ExtClass::Rijndael16 => {
                    let delta = &AES_BANK[RIJNDAEL16_B as usize];
                    let red = (AES_POLY & 0xFF) as u8;
                    return arm_bin::mul_elementwise_gf16_neon(t, dst, a, b, delta, red);
                }
                _ => {}
            }
        }
    }
    fallback::mul_elementwise_into::<Extension<S, D>>(dst, a, b);
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn mul_elementwise_assign<S: ExtensionSpec<D>, const D: usize>(
    dst: &mut [u8],
    src: &[u8],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if dst.len() >= 64 {
                        return x86_qm31::mul_elementwise_assign_avx512(t.v4(), dst, src);
                    }
                }
                if dst.len() >= QUAD_VECTOR_MUL_MIN_BYTES {
                    if let Some(t) = proof.v3() {
                        return x86_qm31::mul_elementwise_assign_avx2(t, dst, src);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_qm31::mul_elementwise_assign_sse42(t, dst, src);
                    }
                }
            }
            ExtClass::Rijndael16 => {
                let delta = &AES_BANK[RIJNDAEL16_B as usize];
                let red = (AES_POLY & 0xFF) as u8;
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if dst.len() >= 64 {
                        return x86_gf16::mul_elementwise_assign_avx512(
                            t,
                            dst,
                            src,
                            RIJNDAEL16_B,
                            red,
                        );
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf16::mul_elementwise_assign_gfni(
                            t,
                            dst,
                            src,
                            RIJNDAEL16_B,
                            red,
                        );
                    }
                }
                if dst.len() >= 32 {
                    if let Some(t) = proof.v3() {
                        return x86_gf16::mul_elementwise_assign_avx2(t, dst, src, delta, red);
                    }
                }
                if dst.len() >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_gf16::mul_elementwise_assign_ssse3(t, dst, src, delta, red);
                    }
                }
            }
            _ => {}
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    return arm_sve2_qm31::mul_elementwise_assign_sve2(t, dst, src);
                }
                ExtClass::Rijndael16 => {
                    let delta = &AES_BANK[RIJNDAEL16_B as usize];
                    let red = (AES_POLY & 0xFF) as u8;
                    return arm_sve2_bin::mul_elementwise_assign_gf16_sve2(t, dst, src, delta, red);
                }
                _ => {}
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    return arm_qm31::mul_elementwise_assign_neon(t, dst, src);
                }
                ExtClass::Rijndael16 => {
                    let delta = &AES_BANK[RIJNDAEL16_B as usize];
                    let red = (AES_POLY & 0xFF) as u8;
                    return arm_bin::mul_elementwise_assign_gf16_neon(t, dst, src, delta, red);
                }
                _ => {}
            }
        }
    }
    fallback::mul_elementwise_assign::<Extension<S, D>>(dst, src);
}

#[inline]
#[allow(clippy::too_many_lines)]
pub(crate) fn butterfly_assign<S: ExtensionSpec<D>, const D: usize>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: &ExtPrepared<Extension<S, D>>,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if !low.is_empty() {
        let len = low.len();
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let ExtPrepared::QuadMersenne31(pair) = *twiddle else {
                    unreachable!();
                };
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if len >= 64 {
                        return x86_qm31::butterfly_assign_avx512(t.v4(), low, high, dir, pair);
                    }
                }
                if len >= 32 {
                    if let Some(t) = proof.v3() {
                        return x86_qm31::butterfly_assign_avx2(t, low, high, dir, pair);
                    }
                }
                if len >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_qm31::butterfly_assign_sse42(t, low, high, dir, pair);
                    }
                }
            }
            ExtClass::FanPaar8 => {
                let p = prep_to_gf8(twiddle);
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) if len >= 32 => {
                        return x86_gf8::butterfly_assign_avx2(t.v3(), low, high, dir, p.table);
                    }
                    Proof::V3GfniCrypto(t) if len >= 32 => {
                        return x86_gf8::butterfly_assign_avx2(t.v3(), low, high, dir, p.table);
                    }
                    Proof::V3(t) if len >= 32 => {
                        return x86_gf8::butterfly_assign_avx2(t, low, high, dir, p.table);
                    }
                    _ if len >= 16 => {
                        if let Some(t) = proof.v2() {
                            return x86_gf8::butterfly_assign_ssse3(t, low, high, dir, p.table);
                        }
                    }
                    _ => {}
                }
            }
            ExtClass::Rijndael16 => match twiddle {
                ExtPrepared::Gf16Compact(compact) => {
                    #[cfg(feature = "simd512")]
                    if let Some(t) = proof.v4x() {
                        if len >= 64 {
                            return x86_gf16::butterfly_assign_avx512(t, low, high, dir, *compact);
                        }
                    }
                    if let Some(t) = proof.v3_gfni_crypto() {
                        if len >= 16 {
                            return x86_gf16::butterfly_assign_gfni(t, low, high, dir, *compact);
                        }
                    }
                }
                ExtPrepared::Gf16Tables(tables) => match proof {
                    Proof::V3(t) if len >= 32 => {
                        return x86_gf16::butterfly_assign_avx2(t, low, high, dir, tables);
                    }
                    _ if len >= 16 => {
                        if let Some(t) = proof.v2() {
                            return x86_gf16::butterfly_assign_ssse3(t, low, high, dir, tables);
                        }
                    }
                    _ => {}
                },
                _ => {}
            },
            ExtClass::FanPaar16 => {
                if let ExtPrepared::Gf16Fp(tables) = twiddle {
                    match proof {
                        #[cfg(feature = "simd512")]
                        Proof::V4x(t) if len >= 32 => {
                            return x86_fp::gf16::butterfly_assign_avx2(
                                t.v3(),
                                low,
                                high,
                                dir,
                                tables,
                            );
                        }
                        Proof::V3GfniCrypto(t) if len >= 32 => {
                            return x86_fp::gf16::butterfly_assign_avx2(
                                t.v3(),
                                low,
                                high,
                                dir,
                                tables,
                            );
                        }
                        Proof::V3(t) if len >= 32 => {
                            return x86_fp::gf16::butterfly_assign_avx2(t, low, high, dir, tables);
                        }
                        _ if len >= 16 => {
                            if let Some(t) = proof.v2() {
                                return x86_fp::gf16::butterfly_assign_ssse3(
                                    t, low, high, dir, tables,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            ExtClass::Rijndael32 => {
                if let ExtPrepared::Gf32Compact { coeff, tiles } = *twiddle {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        if len >= 32 {
                            return x86_gf32::butterfly_assign_gfni(
                                t,
                                low,
                                high,
                                dir,
                                Elem::<Rijndael32>::from_internal(coeff),
                                tiles,
                            );
                        }
                    }
                }
            }
            ExtClass::Rijndael64 => {
                if let ExtPrepared::Gf64Compact { coeff, tiles } = *twiddle {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        if len >= 32 {
                            return x86_gf64::butterfly_assign_gfni(
                                t,
                                low,
                                high,
                                dir,
                                Elem::<Rijndael64>::from_internal(coeff),
                                tiles,
                            );
                        }
                    }
                }
            }
            ExtClass::FanPaar32 => {
                if let ExtPrepared::Word32(word) = *twiddle {
                    if let Some(t) = proof.v3() {
                        if len >= 32 {
                            return x86_fp::gf32::butterfly_assign_avx2(
                                t,
                                low,
                                high,
                                dir,
                                Elem::<FanPaar32>::from_internal(word),
                            );
                        }
                    }
                }
            }
            ExtClass::FanPaar64 => {
                if let ExtPrepared::Word64(word) = *twiddle {
                    if let Some(t) = proof.v3() {
                        if len >= 32 {
                            return x86_fp::gf64::butterfly_assign_avx2(
                                t,
                                low,
                                high,
                                dir,
                                Elem::<FanPaar64>::from_internal(word),
                            );
                        }
                    }
                }
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if !low.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    let ExtPrepared::QuadMersenne31(pair) = *twiddle else {
                        unreachable!();
                    };
                    return arm_sve2_qm31::butterfly_assign_sve2(t, low, high, dir, pair);
                }
                ExtClass::FanPaar8 => {
                    let p = arm_prep_to_gf8(twiddle);
                    return arm_sve2_gf8::butterfly_assign_sve2(t, low, high, dir, p.table);
                }
                ExtClass::Rijndael16 => {
                    if let ExtPrepared::Gf16Tables(tables) = twiddle {
                        return arm_sve2_bin::butterfly_assign_gf16_sve2(t, low, high, dir, tables);
                    }
                }
                ExtClass::FanPaar16 => {
                    if let ExtPrepared::Gf16Fp(tables) = twiddle {
                        return arm_sve2_bin::butterfly_assign_gf16_sve2(t, low, high, dir, tables);
                    }
                }
                ExtClass::Rijndael32 => {
                    if let ExtPrepared::Word32(w) = *twiddle {
                        return arm_sve2_bin::butterfly_assign_rijndael32_sve2(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<Rijndael32>::from_internal(w),
                        );
                    }
                }
                ExtClass::Rijndael64 => {
                    if let ExtPrepared::Word64(w) = *twiddle {
                        return arm_sve2_bin::butterfly_assign_rijndael64_sve2(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<Rijndael64>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar32 => {
                    if let ExtPrepared::Word32(w) = *twiddle {
                        return arm_sve2_bin::butterfly_assign_fan_paar32_sve2(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<FanPaar32>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar64 => {
                    if let ExtPrepared::Word64(w) = *twiddle {
                        return arm_sve2_bin::butterfly_assign_fan_paar64_sve2(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<FanPaar64>::from_internal(w),
                        );
                    }
                }
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if !low.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            match ExtClassOf::<S, D>::KIND {
                ExtClass::QuadMersenne31 => {
                    let ExtPrepared::QuadMersenne31(pair) = *twiddle else {
                        unreachable!();
                    };
                    return arm_qm31::butterfly_assign_neon(t, low, high, dir, pair);
                }
                ExtClass::FanPaar8 => {
                    let p = arm_prep_to_gf8(twiddle);
                    return arm_gf8::butterfly_assign_neon(t, low, high, dir, p.table);
                }
                ExtClass::Rijndael16 => {
                    if let ExtPrepared::Gf16Tables(tables) = twiddle {
                        return arm_bin::butterfly_assign_gf16_neon(t, low, high, dir, tables);
                    }
                }
                ExtClass::FanPaar16 => {
                    if let ExtPrepared::Gf16Fp(tables) = twiddle {
                        return arm_bin::butterfly_assign_gf16_neon(t, low, high, dir, tables);
                    }
                }
                ExtClass::Rijndael32 => {
                    if let ExtPrepared::Word32(w) = *twiddle {
                        return arm_bin::butterfly_assign_rijndael32_neon(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<Rijndael32>::from_internal(w),
                        );
                    }
                }
                ExtClass::Rijndael64 => {
                    if let ExtPrepared::Word64(w) = *twiddle {
                        return arm_bin::butterfly_assign_rijndael64_neon(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<Rijndael64>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar32 => {
                    if let ExtPrepared::Word32(w) = *twiddle {
                        return arm_bin::butterfly_assign_fan_paar32_neon(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<FanPaar32>::from_internal(w),
                        );
                    }
                }
                ExtClass::FanPaar64 => {
                    if let ExtPrepared::Word64(w) = *twiddle {
                        return arm_bin::butterfly_assign_fan_paar64_neon(
                            t,
                            low,
                            high,
                            dir,
                            Elem::<FanPaar64>::from_internal(w),
                        );
                    }
                }
                ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
            }
        }
    }
    fallback::butterfly_assign::<Extension<S, D>>(low, high, dir, prepared_coeff::<S, D>(twiddle));
}

#[inline]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub(crate) fn butterfly_rows_assign<S: ExtensionSpec<D>, const D: usize, C>(
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    dir: Radix2Dir,
    twiddles: &C,
) where
    Extension<S, D>: KernelDispatch<Prepared = ExtPrepared<Extension<S, D>>>,
    C: Coeffs<Extension<S, D>>,
{
    if low.is_empty() || row_len == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n_rows = low.len() / row_len;
        let proof = crate::kernel::proof();
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let get_pair = |j: usize| -> [u32; 2] {
                    if let Some(ExtPrepared::QuadMersenne31(pair)) = twiddles.prepared(j) {
                        *pair
                    } else {
                        elem_to_qm31(twiddles.value(j))
                    }
                };
                match butterfly_backend(row_len) {
                    #[cfg(feature = "simd512")]
                    ResidueStrategy::Avx512 => {
                        if let Some(t) = proof.v4() {
                            return x86_qm31::butterfly_rows_assign_avx512(
                                t, low, high, row_len, n_rows, dir, get_pair,
                            );
                        }
                    }
                    ResidueStrategy::Avx2 => {
                        if let Some(t) = proof.v3() {
                            return x86_qm31::butterfly_rows_assign_avx2(
                                t, low, high, row_len, n_rows, dir, get_pair,
                            );
                        }
                    }
                    ResidueStrategy::Scalar => {
                        if row_len >= 16 {
                            if let Some(t) = proof.v2() {
                                return x86_qm31::butterfly_rows_assign_sse42(
                                    t, low, high, row_len, n_rows, dir, get_pair,
                                );
                            }
                        }
                    }
                }
            }
            ExtClass::FanPaar8 => {
                let get_tbl = |j: usize| -> &'static crate::kernel::tables::ScaleTable {
                    let b = if let Some(ExtPrepared::Gf8(b)) = twiddles.prepared(j) {
                        *b
                    } else {
                        elem_to_le_word(twiddles.value(j)) as u8
                    };
                    fp_scale_table_entry(b)
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) if row_len >= 32 => {
                        return x86_gf8::butterfly_rows_assign_avx2(
                            t.v3(),
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            get_tbl,
                        );
                    }
                    Proof::V3GfniCrypto(t) if row_len >= 32 => {
                        return x86_gf8::butterfly_rows_assign_avx2(
                            t.v3(),
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            get_tbl,
                        );
                    }
                    Proof::V3(t) if row_len >= 32 => {
                        return x86_gf8::butterfly_rows_assign_avx2(
                            t, low, high, row_len, n_rows, dir, get_tbl,
                        );
                    }
                    _ if row_len >= 16 => {
                        if let Some(t) = proof.v2() {
                            return x86_gf8::butterfly_rows_assign_ssse3(
                                t, low, high, row_len, n_rows, dir, get_tbl,
                            );
                        }
                    }
                    _ => {}
                }
            }
            ExtClass::Rijndael16 => {
                let get_compact = |j: usize| -> TowerCoeff {
                    match twiddles.prepared(j) {
                        Some(ExtPrepared::Gf16Compact(c)) => *c,
                        Some(ExtPrepared::Gf16Tables(t)) => t.compact(),
                        _ => TowerCoeff::from_raw(elem_to_le_word(twiddles.value(j)) as u16),
                    }
                };
                let get_tables = |j: usize| -> TowerTables {
                    match twiddles.prepared(j) {
                        Some(ExtPrepared::Gf16Tables(t)) => *t,
                        Some(ExtPrepared::Gf16Compact(c)) => TowerTables::from_raw(c.coeff),
                        _ => TowerTables::from_raw(elem_to_le_word(twiddles.value(j)) as u16),
                    }
                };
                #[cfg(feature = "simd512")]
                if let Proof::V4x(t) = proof {
                    if row_len >= 64 {
                        return x86_gf16::butterfly_rows_assign_avx512(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            get_compact,
                        );
                    }
                }
                if row_len >= 16 {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf16::butterfly_rows_assign_gfni(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            get_compact,
                        );
                    }
                }
                if row_len >= 32 {
                    if let Some(t) = proof.v3() {
                        return x86_gf16::butterfly_rows_assign_avx2(
                            t, low, high, row_len, n_rows, dir, get_tables,
                        );
                    }
                }
                if row_len >= 16 {
                    if let Some(t) = proof.v2() {
                        return x86_gf16::butterfly_rows_assign_ssse3(
                            t, low, high, row_len, n_rows, dir, get_tables,
                        );
                    }
                }
            }
            ExtClass::FanPaar16 => {
                let get_fp = |j: usize| -> FpTowerTables {
                    if let Some(ExtPrepared::Gf16Fp(tbl)) = twiddles.prepared(j) {
                        *tbl
                    } else {
                        FpTowerTables::from_raw(elem_to_le_word(twiddles.value(j)) as u16)
                    }
                };
                match proof {
                    #[cfg(feature = "simd512")]
                    Proof::V4x(t) if row_len >= 32 => {
                        return x86_fp::gf16::butterfly_rows_assign_avx2(
                            t.v3(),
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            get_fp,
                        );
                    }
                    Proof::V3GfniCrypto(t) if row_len >= 32 => {
                        return x86_fp::gf16::butterfly_rows_assign_avx2(
                            t.v3(),
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            get_fp,
                        );
                    }
                    Proof::V3(t) if row_len >= 32 => {
                        return x86_fp::gf16::butterfly_rows_assign_avx2(
                            t, low, high, row_len, n_rows, dir, get_fp,
                        );
                    }
                    _ if row_len >= 16 => {
                        if let Some(t) = proof.v2() {
                            return x86_fp::gf16::butterfly_rows_assign_ssse3(
                                t, low, high, row_len, n_rows, dir, get_fp,
                            );
                        }
                    }
                    _ => {}
                }
            }
            ExtClass::Rijndael32 => {
                if row_len >= 32 {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf32::butterfly_rows_assign_gfni(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            |j| {
                                let w = if let Some(ExtPrepared::Gf32Compact { coeff, .. }) =
                                    twiddles.prepared(j)
                                {
                                    *coeff
                                } else {
                                    elem_to_le_word(twiddles.value(j)) as u32
                                };
                                Elem::<Rijndael32>::from_internal(w)
                            },
                        );
                    }
                }
            }
            ExtClass::Rijndael64 => {
                if row_len >= 32 {
                    if let Some(t) = proof.v3_gfni_crypto() {
                        return x86_gf64::butterfly_rows_assign_gfni(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            |j| {
                                let w = if let Some(ExtPrepared::Gf64Compact { coeff, .. }) =
                                    twiddles.prepared(j)
                                {
                                    *coeff
                                } else {
                                    elem_to_le_word(twiddles.value(j))
                                };
                                Elem::<Rijndael64>::from_internal(w)
                            },
                        );
                    }
                }
            }
            ExtClass::FanPaar32 => {
                if row_len >= 32 {
                    if let Some(t) = proof.v3() {
                        return x86_fp::gf32::butterfly_rows_assign_avx2(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            |j| {
                                let w =
                                    if let Some(ExtPrepared::Word32(word)) = twiddles.prepared(j) {
                                        *word
                                    } else {
                                        elem_to_le_word(twiddles.value(j)) as u32
                                    };
                                Elem::<FanPaar32>::from_internal(w)
                            },
                        );
                    }
                }
            }
            ExtClass::FanPaar64 => {
                if row_len >= 32 {
                    if let Some(t) = proof.v3() {
                        return x86_fp::gf64::butterfly_rows_assign_avx2(
                            t,
                            low,
                            high,
                            row_len,
                            n_rows,
                            dir,
                            |j| {
                                let w =
                                    if let Some(ExtPrepared::Word64(word)) = twiddles.prepared(j) {
                                        *word
                                    } else {
                                        elem_to_le_word(twiddles.value(j))
                                    };
                                Elem::<FanPaar64>::from_internal(w)
                            },
                        );
                    }
                }
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = crate::kernel::proof().sve2() {
        let n_rows = low.len() / row_len;
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let get_pair = |j: usize| -> [u32; 2] {
                    if let Some(ExtPrepared::QuadMersenne31(pair)) = twiddles.prepared(j) {
                        *pair
                    } else {
                        elem_to_qm31(twiddles.value(j))
                    }
                };
                return arm_sve2_qm31::butterfly_rows_assign_sve2(
                    t, low, high, row_len, n_rows, dir, get_pair,
                );
            }
            ExtClass::FanPaar8 => {
                let get_tbl = |j: usize| -> &'static crate::kernel::tables::ScaleTable {
                    let b = if let Some(ExtPrepared::Gf8(b)) = twiddles.prepared(j) {
                        *b
                    } else {
                        elem_to_le_word(twiddles.value(j)) as u8
                    };
                    fp_scale_table_entry(b)
                };
                return arm_sve2_gf8::butterfly_rows_assign_sve2(
                    t, low, high, row_len, n_rows, dir, get_tbl,
                );
            }
            ExtClass::Rijndael16 => {
                return arm_sve2_bin::butterfly_rows_assign_gf16_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| match twiddles.prepared(j) {
                        Some(ExtPrepared::Gf16Tables(tbl)) => *tbl,
                        _ => TowerTables::from_raw(elem_to_le_word(twiddles.value(j)) as u16),
                    },
                );
            }
            ExtClass::FanPaar16 => {
                return arm_sve2_bin::butterfly_rows_assign_gf16_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| match twiddles.prepared(j) {
                        Some(ExtPrepared::Gf16Fp(tbl)) => *tbl,
                        _ => FpTowerTables::from_raw(elem_to_le_word(twiddles.value(j)) as u16),
                    },
                );
            }
            ExtClass::Rijndael32 => {
                return arm_sve2_bin::butterfly_rows_assign_rijndael32_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word32(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j)) as u32
                        };
                        Elem::<Rijndael32>::from_internal(w)
                    },
                );
            }
            ExtClass::Rijndael64 => {
                return arm_sve2_bin::butterfly_rows_assign_rijndael64_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word64(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j))
                        };
                        Elem::<Rijndael64>::from_internal(w)
                    },
                );
            }
            ExtClass::FanPaar32 => {
                return arm_sve2_bin::butterfly_rows_assign_fan_paar32_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word32(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j)) as u32
                        };
                        Elem::<FanPaar32>::from_internal(w)
                    },
                );
            }
            ExtClass::FanPaar64 => {
                return arm_sve2_bin::butterfly_rows_assign_fan_paar64_sve2(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word64(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j))
                        };
                        Elem::<FanPaar64>::from_internal(w)
                    },
                );
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = crate::kernel::proof().neon() {
        let n_rows = low.len() / row_len;
        match ExtClassOf::<S, D>::KIND {
            ExtClass::QuadMersenne31 => {
                let get_pair = |j: usize| -> [u32; 2] {
                    if let Some(ExtPrepared::QuadMersenne31(pair)) = twiddles.prepared(j) {
                        *pair
                    } else {
                        elem_to_qm31(twiddles.value(j))
                    }
                };
                return arm_qm31::butterfly_rows_assign_neon(
                    t, low, high, row_len, n_rows, dir, get_pair,
                );
            }
            ExtClass::FanPaar8 => {
                let get_tbl = |j: usize| -> &'static crate::kernel::tables::ScaleTable {
                    let b = if let Some(ExtPrepared::Gf8(b)) = twiddles.prepared(j) {
                        *b
                    } else {
                        elem_to_le_word(twiddles.value(j)) as u8
                    };
                    fp_scale_table_entry(b)
                };
                return arm_gf8::butterfly_rows_assign_neon(
                    t, low, high, row_len, n_rows, dir, get_tbl,
                );
            }
            ExtClass::Rijndael16 => {
                return arm_bin::butterfly_rows_assign_gf16_neon(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| match twiddles.prepared(j) {
                        Some(ExtPrepared::Gf16Tables(tbl)) => *tbl,
                        _ => TowerTables::from_raw(elem_to_le_word(twiddles.value(j)) as u16),
                    },
                );
            }
            ExtClass::FanPaar16 => {
                return arm_bin::butterfly_rows_assign_gf16_neon(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| match twiddles.prepared(j) {
                        Some(ExtPrepared::Gf16Fp(tbl)) => *tbl,
                        _ => FpTowerTables::from_raw(elem_to_le_word(twiddles.value(j)) as u16),
                    },
                );
            }
            ExtClass::Rijndael32 => {
                return arm_bin::butterfly_rows_assign_rijndael32_neon(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word32(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j)) as u32
                        };
                        Elem::<Rijndael32>::from_internal(w)
                    },
                );
            }
            ExtClass::Rijndael64 => {
                return arm_bin::butterfly_rows_assign_rijndael64_neon(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word64(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j))
                        };
                        Elem::<Rijndael64>::from_internal(w)
                    },
                );
            }
            ExtClass::FanPaar32 => {
                return arm_bin::butterfly_rows_assign_fan_paar32_neon(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word32(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j)) as u32
                        };
                        Elem::<FanPaar32>::from_internal(w)
                    },
                );
            }
            ExtClass::FanPaar64 => {
                return arm_bin::butterfly_rows_assign_fan_paar64_neon(
                    t,
                    low,
                    high,
                    row_len,
                    n_rows,
                    dir,
                    |j| {
                        let w = if let Some(ExtPrepared::Word64(word)) = twiddles.prepared(j) {
                            *word
                        } else {
                            elem_to_le_word(twiddles.value(j))
                        };
                        Elem::<FanPaar64>::from_internal(w)
                    },
                );
            }
            ExtClass::UnpaddedBinary | ExtClass::Scalar => {}
        }
    }
    fallback::butterfly_rows_assign::<Extension<S, D>, C>(low, high, row_len, dir, twiddles);
}

#[inline]
pub(crate) fn is_zero<S: ExtensionSpec<D>, const D: usize>(row: &[u8]) -> bool {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        return row.iter().all(|&b| b == 0);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let len = row.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                return x86_qm31::is_zero_avx512(t.v4(), row);
            }
        }
        if len >= 32 {
            if let Some(t) = proof.v3() {
                return x86_qm31::is_zero_avx2(t, row);
            }
        }
        if len >= 16 {
            if let Some(t) = proof.v2() {
                return x86_qm31::is_zero_sse42(t, row);
            }
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !row.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::is_zero_sve2(t, row);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !row.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::is_zero_neon(t, row);
        }
    }
    fallback::is_zero::<Extension<S, D>>(row)
}

#[inline]
pub(crate) fn is_equal<S: ExtensionSpec<D>, const D: usize>(left: &[u8], right: &[u8]) -> bool {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        return left == right;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let len = left.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                return x86_qm31::is_equal_avx512(t.v4(), left, right);
            }
        }
        if len >= 32 {
            if let Some(t) = proof.v3() {
                return x86_qm31::is_equal_avx2(t, left, right);
            }
        }
        if len >= 16 {
            if let Some(t) = proof.v2() {
                return x86_qm31::is_equal_sse42(t, left, right);
            }
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !left.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::is_equal_sve2(t, left, right);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !left.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::is_equal_neon(t, left, right);
        }
    }
    fallback::is_equal::<Extension<S, D>>(left, right)
}

#[inline]
pub(crate) fn canonicalize_assign<S: ExtensionSpec<D>, const D: usize>(dst: &mut [u8]) {
    let class = ExtClassOf::<S, D>::KIND;
    if is_unpadded_binary(class) {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if class == ExtClass::QuadMersenne31 {
        let len = dst.len();
        let proof = crate::kernel::proof();
        #[cfg(feature = "simd512")]
        if let Proof::V4x(t) = proof {
            if len >= 64 {
                return x86_qm31::canonicalize_assign_avx512(t.v4(), dst);
            }
        }
        if len >= 32 {
            if let Some(t) = proof.v3() {
                return x86_qm31::canonicalize_assign_avx2(t, dst);
            }
        }
        if len >= 16 {
            if let Some(t) = proof.v2() {
                return x86_qm31::canonicalize_assign_sse42(t, dst);
            }
        }
    }
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().sve2() {
            return arm_sve2_qm31::canonicalize_assign_sve2(t, dst);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if class == ExtClass::QuadMersenne31 && !dst.is_empty() {
        if let Some(t) = crate::kernel::proof().neon() {
            return arm_qm31::canonicalize_assign_neon(t, dst);
        }
    }
    fallback::canonicalize_assign::<Extension<S, D>>(dst);
}
