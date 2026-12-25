//! GF(2^8) kernel dispatch for every degree-eight representation.
//!
//! Every degree-eight representation `FiniteField<2, 8, R>` shares one dispatch: the
//! split-nibble scalar operations every architecture backend uses for
//! sub-lane tails, and one routing table that diverges by representation
//! only where the hardware does. The byte-representation data contract
//! ([`ByteReprData`](crate::field::binary::byte::ByteReprData)) carries what dispatch needs — AES nativity, the compile-time banks, the
//! isomorphism onto the AES field, and the reduction byte — and
//! [`Prepared`] is what survives below it: a nibble table and an affine map
//! qword, with no representation type attached. `GF2P8MULB` implements only
//! the AES field, so a native representation takes the `GF2P8MULB` bodies
//! and every other one its `VGF2P8AFFINEQB` map; each
//! `R::AES_NATIVE` comparison below is a constant that folds away in each
//! monomorphization, selecting between two non-generic kernel bodies.
//!
//! The raw-element operations resolve their coefficients against `R`'s banks
//! on access through the providers in this module, so they stay
//! allocation-free while no kernel body depends on `R`.
//!
//! # Backends
//!
//! Degree-eight towers join this dispatch through placeholder banks: they
//! report `Scalar` and route every bulk operation through the typed scalar
//! fallback. Non-x86 targets run the portable scalar bodies for every
//! representation.

use crate::field::binary::BinaryRepr;
use crate::field::binary::byte::ScaleTable;
use crate::field::dispatch::{KernelDispatch, RawDispatch};
use crate::field::{Elem, FiniteField};
use crate::kernel::Gf8Strategy;
use crate::kernel::tables::NibbleTable;
use crate::kernel::{Backend, gf8_strategy, scalar};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::field::binary::byte::ByteReprData;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::tables::Isomorphism;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::x86;

// --------------------------------------------------------------------------
// Shared preparation and portable tails.
// --------------------------------------------------------------------------

/// `dst ^= coeff * src` via split-nibble lookup.
///
/// Two table reads and two XORs per byte, versus a log/antilog pair with a
/// modular reduction. Also the tail handler for every vector kernel, which is
/// why it takes the already-built table rather than a coefficient.
#[inline]
pub fn mul_add_nibble(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let (lo, hi) = table.halves();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= lo[(s & 0x0f) as usize] ^ hi[(s >> 4) as usize];
    }
}

/// `dst *= coeff` via split-nibble lookup.
#[inline]
pub fn mul_assign_nibble(dst: &mut [u8], table: &impl NibbleTable) {
    let (lo, hi) = table.halves();
    for d in dst.iter_mut() {
        *d = lo[(*d & 0x0f) as usize] ^ hi[(*d >> 4) as usize];
    }
}

/// `dst = coeff * src` via split-nibble lookup.
///
/// Tail handler for the fused out-of-place kernels, mirroring
/// [`mul_add_nibble`].
#[inline]
pub fn mul_into_nibble(dst: &mut [u8], table: &impl NibbleTable, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let (lo, hi) = table.halves();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = lo[(s & 0x0f) as usize] ^ hi[(s >> 4) as usize];
    }
}

/// The backend-ready form of a GF(2^8) coefficient, representation-erased.
///
/// One preparation gives every backend what it can consume: the affine GFNI
/// and AVX-512 kernels read the `VGF2P8AFFINEQB` matrix qword, the native
/// AES kernels the coefficient byte, and the shuffle backends and sub-lane
/// scalar tails the nibble tables. Every entry comes from the
/// representation's compile-time banks, so no kernel recovers a field fact
/// from the coefficient byte — or from a representation type: `Prepared` is
/// the plain value the hot bodies see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub(crate) table: &'static ScaleTable,
    pub(crate) affine: u64,
}

impl Prepared {
    /// Resolve `coeff` against its representation's banks.
    ///
    /// The representation is inferred from the element; callers never name
    /// the crate-private bank facet.
    #[allow(private_bounds)]
    #[inline]
    #[must_use]
    pub fn new<R: BinaryRepr<8>>(coeff: Elem<FiniteField<2, 8, R>>) -> Self {
        let raw = coeff.to_raw() as usize;
        Self {
            table: &R::SCALE[raw],
            affine: R::AFFINE[raw],
        }
    }

    /// Resolves a Fan–Paar byte coefficient against the shared scale bank.
    ///
    /// The Fan–Paar byte field is a basis root, so its representation banks
    /// are placeholders; the Fan–Paar scale bank supplies the tables, and no
    /// affine map applies.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn fan_paar(raw: u8) -> Self {
        Self {
            table: crate::kernel::tables::fp_scale_table_entry(raw),
            affine: 0,
        }
    }

    /// The raw coefficient byte this was built from.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn byte(self) -> u8 {
        self.table.coeff
    }

    /// The zero coefficient's prepared form: an all-zero map and table. The
    /// staging arrays the blocked scatter kernels fill group-wise start here;
    /// every slot is overwritten before it is read.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            table: &crate::kernel::tables::ZERO_TABLE,
            affine: 0,
        }
    }

    /// Whether the coefficient is zero: the case the blocked scatter staging
    /// drops before grouping.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_zero(self) -> bool {
        self.table.coeff == 0
    }
}

/// The representation's isomorphism onto the AES field, as the engine
/// carrier the x86 kernels consume.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
const fn aes_isomorphism<R: ByteReprData>() -> Isomorphism {
    Isomorphism {
        forward: R::AES_MAP_FORWARD,
        inverse: R::AES_MAP_INVERSE,
    }
}

/// Random access to resolved coefficients for the blocked scatter and gather
/// entries.
///
/// A prepared call holds its coefficients as a `[Prepared]` slice; the
/// dispatch layer's raw-element operations resolve each element against its
/// representation's banks on access, which keeps those one-shot forms
/// allocation-free without making any kernel body depend on the
/// representation. Hot loops that need one facet of a coefficient read it
/// through [`Coeffs::byte`], [`Coeffs::affine`] or [`Coeffs::table`], so a
/// raw-element provider answers from the element itself instead of building
/// a full [`Prepared`].
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) trait Coeffs {
    /// Number of coefficients.
    fn count(&self) -> usize;
    /// The prepared form of coefficient `index`.
    fn resolved(&self, index: usize) -> Prepared;
    /// The raw byte of coefficient `index`: the native AES multiplier and
    /// the zero test.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn byte(&self, index: usize) -> u8 {
        self.resolved(index).byte()
    }
    /// The `VGF2P8AFFINEQB` matrix qword of coefficient `index`.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn affine(&self, index: usize) -> u64 {
        self.resolved(index).affine
    }
    /// The nibble tables of coefficient `index`, for sub-lane scalar tails.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        self.resolved(index).table
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl Coeffs for [Prepared] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl Coeffs for alloc::vec::Vec<Prepared> {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<const N: usize> Coeffs for [Prepared; N] {
    #[inline]
    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        self[index]
    }
}

/// Raw elements resolved against their representation's banks on access.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Resolved<'a, R: BinaryRepr<8>>(&'a [Elem<FiniteField<2, 8, R>>]);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<R: BinaryRepr<8>> Coeffs for Resolved<'_, R> {
    #[inline]
    fn count(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn resolved(&self, index: usize) -> Prepared {
        Prepared::new(self.0[index])
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn byte(&self, index: usize) -> u8 {
        self.0[index].to_raw()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn affine(&self, index: usize) -> u64 {
        R::AFFINE[self.0[index].to_raw() as usize]
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn table(&self, index: usize) -> &'static ScaleTable {
        &R::SCALE[self.0[index].to_raw() as usize]
    }
}

/// Raw per-term elements as a [`Matrix`](crate::kernel::Matrix) of prepared
/// coefficients, resolved on access.
///
/// The public operation has already checked that every term supplies one
/// coefficient per destination row; an out-of-range access still panics
/// through slice indexing.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
// The unified element spelling nests over the term geometry here.
// Term slices stay slices so the dispatch layer serves raw-coefficient
// operations without allocating.
#[allow(clippy::type_complexity)]
struct TermsResolved<'a, R: BinaryRepr<8>>(&'a [(&'a [Elem<FiniteField<2, 8, R>>], &'a [u8])]);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<R: BinaryRepr<8>> crate::kernel::Matrix<Prepared> for TermsResolved<'_, R> {
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> Prepared {
        Prepared::new(self.0[term].0[row])
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.0[term].1
    }
}

/// Raw flat row-major elements as a [`Matrix`](crate::kernel::Matrix) of
/// prepared coefficients, resolved on access.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct FlatResolved<'a, R: BinaryRepr<8>> {
    values: &'a [Elem<FiniteField<2, 8, R>>],
    nrows: usize,
    sources: &'a [&'a [u8]],
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl<R: BinaryRepr<8>> crate::kernel::Matrix<Prepared> for FlatResolved<'_, R> {
    #[inline]
    fn len(&self) -> usize {
        self.sources.len()
    }

    #[inline]
    fn coefficient(&self, term: usize, row: usize) -> Prepared {
        Prepared::new(self.values[term * self.nrows + row])
    }

    #[inline]
    fn source(&self, term: usize) -> &[u8] {
        self.sources[term]
    }
}

/// The kernel class serving this row's bulk operations: the cached
/// byte-field strategy, or [`Gf8Strategy::Scalar`] for a presentation whose
/// coordinates the vector kernels cannot interpret.
///
/// The representation test is a constant of `R`, so the fold happens once
/// per monomorphization and the cached strategy carries the tier.
#[inline]
fn row_strategy<R: BinaryRepr<8>>() -> Gf8Strategy {
    if const { !R::DESCRIPTION.is_polynomial_root() } {
        Gf8Strategy::Scalar
    } else {
        gf8_strategy()
    }
}

impl<R: BinaryRepr<8>> KernelDispatch for FiniteField<2, 8, R> {
    type Prepared = Prepared;

    #[inline]
    fn backend(_proof: RawDispatch) -> Backend {
        // Non-polynomial presentations — ordered bases and towers — never
        // touch the vector units: every bulk operation, including tails,
        // runs the typed scalar fallback, so polynomial arithmetic must not
        // observe their coordinates. SIMD kernels are x86-64 only, so other
        // targets run the portable scalar bodies for every presentation.
        row_strategy::<R>().report()
    }

    fallback_defaults!(
        row: add_assign_scalar, sub_assign_scalar, is_zero, is_equal, canonicalize_assign,
        butterfly_dit_stage, butterfly_dit_stage_with,
    );

    #[inline]
    fn prepare(_proof: RawDispatch, coeff: Elem<FiniteField<2, 8, R>>) -> Self::Prepared {
        Prepared::new(coeff)
    }

    #[inline]
    fn prepared_coeff(
        _proof: RawDispatch,
        prepared: &Self::Prepared,
    ) -> Elem<FiniteField<2, 8, R>> {
        <Elem<FiniteField<2, 8, R>>>::from_raw(prepared.table.coeff)
    }

    #[inline]
    fn add_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        crate::kernel::bytes::xor_validated(dst, src);
    }

    #[inline]
    fn add_gather_offsets(_proof: RawDispatch, region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
    }

    #[inline]
    fn add_gather_slices(_proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
        crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
    }

    #[inline]
    fn sub_gather_slices(_proof: RawDispatch, dst: &mut [u8], srcs: &[&[u8]]) {
        crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
    }

    #[inline]
    fn sub_gather_offsets(_proof: RawDispatch, region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
    }

    #[inline]
    fn sub_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        crate::kernel::bytes::xor_validated(dst, src);
    }

    #[inline]
    fn mul_add(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            let coeff = <Elem<FiniteField<2, 8, R>>>::from_raw(coeff.table.coeff);
            return scalar::mul_add::<FiniteField<2, 8, R>>(dst, coeff, src);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        match crate::kernel::x86_proof() {
            #[cfg(feature = "simd512")]
            crate::kernel::X86Proof::V4x(token) => {
                if dst.len() < crate::kernel::routing::GF8_MUL_ADD_AVX512_MIN {
                    if R::AES_NATIVE {
                        x86::gf8::mul_add_gfni_raw::<true>(
                            token.v3_gfni_crypto(),
                            dst,
                            u64::from(coeff.byte()),
                            src,
                        );
                    } else {
                        x86::gf8::mul_add_gfni_raw::<false>(
                            token.v3_gfni_crypto(),
                            dst,
                            coeff.affine,
                            src,
                        );
                    }
                } else {
                    x86::gf8::mul_add_avx512_raw(token, dst, coeff.affine, src);
                }
            }
            crate::kernel::X86Proof::V3GfniCrypto(token) => {
                if R::AES_NATIVE {
                    x86::gf8::mul_add_gfni_raw::<true>(token, dst, u64::from(coeff.byte()), src);
                } else {
                    x86::gf8::mul_add_gfni_raw::<false>(token, dst, coeff.affine, src);
                }
            }
            crate::kernel::X86Proof::V3(token) => {
                x86::gf8::mul_add_avx2(token, dst, coeff.table, src);
            }
            crate::kernel::X86Proof::V2(token) => {
                x86::gf8::mul_add_ssse3(token, dst, coeff.table, src);
            }
            crate::kernel::X86Proof::Scalar => mul_add_nibble(dst, coeff.table, src),
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        mul_add_nibble(dst, coeff.table, src);
    }

    #[inline]
    fn mul_add_elem(_proof: RawDispatch, dst: &mut [u8], coeff: Elem<Self>, src: &[u8]) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_add::<FiniteField<2, 8, R>>(dst, coeff, src);
        }
        let raw = coeff.to_raw();
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        match crate::kernel::x86_proof() {
            #[cfg(feature = "simd512")]
            crate::kernel::X86Proof::V4x(token) => {
                if dst.len() < crate::kernel::routing::GF8_MUL_ADD_AVX512_MIN {
                    if R::AES_NATIVE {
                        x86::gf8::mul_add_gfni_raw::<true>(
                            token.v3_gfni_crypto(),
                            dst,
                            u64::from(raw),
                            src,
                        );
                    } else {
                        x86::gf8::mul_add_gfni_raw::<false>(
                            token.v3_gfni_crypto(),
                            dst,
                            R::AFFINE[raw as usize],
                            src,
                        );
                    }
                } else {
                    x86::gf8::mul_add_avx512_raw(token, dst, R::AFFINE[raw as usize], src);
                }
            }
            crate::kernel::X86Proof::V3GfniCrypto(token) => {
                if R::AES_NATIVE {
                    x86::gf8::mul_add_gfni_raw::<true>(token, dst, u64::from(raw), src);
                } else {
                    x86::gf8::mul_add_gfni_raw::<false>(token, dst, R::AFFINE[raw as usize], src);
                }
            }
            crate::kernel::X86Proof::V3(token) => {
                x86::gf8::mul_add_avx2(token, dst, &R::SCALE[raw as usize], src);
            }
            crate::kernel::X86Proof::V2(token) => {
                x86::gf8::mul_add_ssse3(token, dst, &R::SCALE[raw as usize], src);
            }
            crate::kernel::X86Proof::Scalar => {
                mul_add_nibble(dst, &R::SCALE[raw as usize], src);
            }
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        mul_add_nibble(dst, &R::SCALE[raw as usize], src);
    }

    #[inline]
    fn mul_assign(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            let coeff = <Elem<FiniteField<2, 8, R>>>::from_raw(coeff.table.coeff);
            return scalar::mul_assign::<FiniteField<2, 8, R>>(dst, coeff);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        match crate::kernel::x86_proof() {
            #[cfg(feature = "simd512")]
            crate::kernel::X86Proof::V4x(token) => {
                x86::gf8::mul_assign_avx512(token, dst, *coeff);
            }
            crate::kernel::X86Proof::V3GfniCrypto(token) => {
                // The affine in-place form selects the nibble shuffle for
                // long buffers; the native AES multiply leads at every size.
                if R::AES_NATIVE {
                    x86::gf8::mul_assign_gfni::<true>(token, dst, *coeff);
                } else if dst.len() >= crate::kernel::routing::GF8_NIBBLE_MUL_ASSIGN_MIN {
                    x86::gf8::mul_assign_avx2(token.v3(), dst, coeff.table);
                } else {
                    x86::gf8::mul_assign_gfni::<false>(token, dst, *coeff);
                }
            }
            crate::kernel::X86Proof::V3(token) => {
                x86::gf8::mul_assign_avx2(token, dst, coeff.table);
            }
            crate::kernel::X86Proof::V2(token) => {
                x86::gf8::mul_assign_ssse3(token, dst, coeff.table);
            }
            crate::kernel::X86Proof::Scalar => mul_assign_nibble(dst, coeff.table),
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        mul_assign_nibble(dst, coeff.table);
    }

    #[inline]
    fn mul_into(_proof: RawDispatch, dst: &mut [u8], coeff: &Self::Prepared, src: &[u8]) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            let coeff = <Elem<FiniteField<2, 8, R>>>::from_raw(coeff.table.coeff);
            dst.copy_from_slice(src);
            return scalar::mul_assign::<FiniteField<2, 8, R>>(dst, coeff);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        match crate::kernel::x86_proof() {
            #[cfg(feature = "simd512")]
            crate::kernel::X86Proof::V4x(token) => {
                // Past the streaming threshold the destination will not be
                // read back soon: the AVX2 non-temporal body owns that shape.
                // Below it the 64-byte temporal form leads.
                if crate::kernel::x86::wants_nt_store(dst.len()) {
                    if R::AES_NATIVE {
                        x86::gf8::mul_into_gfni::<true>(token.v3_gfni_crypto(), dst, *coeff, src);
                    } else {
                        x86::gf8::mul_into_gfni::<false>(token.v3_gfni_crypto(), dst, *coeff, src);
                    }
                } else {
                    x86::gf8::mul_into_avx512(token, dst, *coeff, src);
                }
            }
            crate::kernel::X86Proof::V3GfniCrypto(token) => {
                if R::AES_NATIVE {
                    x86::gf8::mul_into_gfni::<true>(token, dst, *coeff, src);
                } else {
                    x86::gf8::mul_into_gfni::<false>(token, dst, *coeff, src);
                }
            }
            crate::kernel::X86Proof::V3(token) => {
                x86::gf8::mul_into_avx2(token, dst, coeff.table, src);
            }
            crate::kernel::X86Proof::V2(token) => {
                x86::gf8::mul_into_ssse3(token, dst, coeff.table, src);
            }
            crate::kernel::X86Proof::Scalar => mul_into_nibble(dst, coeff.table, src),
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        mul_into_nibble(dst, coeff.table, src);
    }

    fn mul_add_scatter(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<FiniteField<2, 8, R>>],
        src: &[u8],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_add_scatter::<FiniteField<2, 8, R>>(rows, row_len, coeffs, src);
        }
        match row_strategy::<R>() {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => x86::gf8::mul_add_scatter_avx512(
                crate::kernel::x86_v4x_token(),
                rows,
                row_len,
                &Resolved(coeffs),
                src,
            ),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                if R::AES_NATIVE {
                    x86::gf8::mul_add_scatter_gfni::<true>(
                        crate::kernel::x86_v3_gfni_token(),
                        rows,
                        row_len,
                        &Resolved(coeffs),
                        src,
                    );
                } else {
                    x86::gf8::mul_add_scatter_gfni::<false>(
                        crate::kernel::x86_v3_gfni_token(),
                        rows,
                        row_len,
                        &Resolved(coeffs),
                        src,
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 => {
                if let [coeff] = coeffs {
                    x86::gf8::mul_add_avx2(
                        crate::kernel::x86_v3_token(),
                        &mut rows[..row_len],
                        &R::SCALE[coeff.to_raw() as usize],
                        src,
                    );
                } else {
                    x86::gf8::mul_add_scatter_avx2(
                        crate::kernel::x86_v3_token(),
                        rows,
                        row_len,
                        &Resolved(coeffs),
                        src,
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Ssse3 => x86::gf8::mul_add_scatter_ssse3(
                crate::kernel::x86_v2_token(),
                rows,
                row_len,
                &Resolved(coeffs),
                src,
            ),
            Gf8Strategy::Scalar => scalar::mul_add_scatter::<Self>(rows, row_len, coeffs, src),
        }
    }

    #[cfg(feature = "alloc")]
    fn mul_add_scatter_plan(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        src: &[u8],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_add_scatter::<FiniteField<2, 8, R>>(rows, row_len, values, src);
        }
        let _ = (values, coeffs);
        // Prepared affine scatter: the grouped rows read stored maps instead
        // of re-deriving them per row.
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if !R::AES_NATIVE && row_strategy::<R>() == Gf8Strategy::Avx512 {
            return x86::gf8::mul_add_scatter_avx512(
                crate::kernel::x86_v4x_token(),
                rows,
                row_len,
                coeffs,
                src,
            );
        }
        Self::mul_add_scatter(RawDispatch, rows, row_len, values, src);
    }

    fn mul_add_gather(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Elem<FiniteField<2, 8, R>>],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_add_gather::<FiniteField<2, 8, R>>(dst, coeffs, srcs);
        }
        match row_strategy::<R>() {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => {
                x86::gf8::mul_add_gather_avx512(
                    crate::kernel::x86_v4x_token(),
                    dst,
                    &Resolved(coeffs),
                    srcs,
                );
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                if R::AES_NATIVE {
                    x86::gf8::mul_add_gather_gfni::<true>(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        &Resolved(coeffs),
                        srcs,
                    );
                } else {
                    x86::gf8::mul_add_gather_gfni::<false>(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        &Resolved(coeffs),
                        srcs,
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 => {
                x86::gf8::mul_add_gather_avx2_validated(
                    crate::kernel::x86_v3_token(),
                    dst,
                    &Resolved(coeffs),
                    srcs,
                );
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Ssse3 => {
                x86::gf8::mul_add_gather_ssse3(
                    crate::kernel::x86_v2_token(),
                    dst,
                    &Resolved(coeffs),
                    srcs,
                );
            }
            Gf8Strategy::Scalar => scalar::mul_add_gather::<Self>(dst, coeffs, srcs),
        }
    }

    #[cfg(feature = "alloc")]
    fn mul_add_gather_plan(
        _proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_add_gather::<FiniteField<2, 8, R>>(dst, values, srcs);
        }
        let _ = (values, coeffs);
        // Prepared affine gather: the blocked tile reads stored maps instead
        // of re-deriving them per tile.
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if !R::AES_NATIVE && row_strategy::<R>() == Gf8Strategy::Avx512 {
            return x86::gf8::mul_add_gather_avx512(
                crate::kernel::x86_v4x_token(),
                dst,
                coeffs,
                srcs,
            );
        }
        Self::mul_add_gather(RawDispatch, dst, values, srcs);
    }

    fn mul_into_gather(
        _proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Elem<FiniteField<2, 8, R>>],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            let mut pairs = coeffs.iter().copied().zip(srcs.iter().copied());
            let Some((first, src)) = pairs.next() else {
                dst.fill(0);
                return;
            };
            Self::mul_into(RawDispatch, dst, &Prepared::new(first), src);
            for (coeff, src) in pairs {
                Self::mul_add(RawDispatch, dst, &Prepared::new(coeff), src);
            }
            return;
        }
        // One destination pass instead of the fill-then-accumulate pair: the
        // one-row overwrite matrix holds the tile in registers from zero.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            let terms = FlatResolved {
                values: coeffs,
                nrows: 1,
                sources: srcs,
            };
            match row_strategy::<R>() {
                #[cfg(feature = "simd512")]
                Gf8Strategy::Avx512 => {
                    return x86::gf8::mul_into_matrix_avx512_with(
                        crate::kernel::x86_v4x_token(),
                        dst,
                        dst.len(),
                        1,
                        &terms,
                    );
                }
                Gf8Strategy::Gfni if !R::AES_NATIVE => {
                    return x86::gf8::mul_into_matrix_gfni_with::<false, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        dst.len(),
                        1,
                        &terms,
                    );
                }
                _ => {}
            }
        }
        if R::AES_NATIVE {
            dst.fill(0);
            Self::mul_add_gather(RawDispatch, dst, coeffs, srcs);
            return;
        }
        let mut pairs = coeffs.iter().copied().zip(srcs.iter().copied());
        let Some((first, src)) = pairs.next() else {
            dst.fill(0);
            return;
        };
        Self::mul_into(RawDispatch, dst, &Prepared::new(first), src);
        for (coeff, src) in pairs {
            Self::mul_add(RawDispatch, dst, &Prepared::new(coeff), src);
        }
    }

    #[cfg(feature = "alloc")]
    fn mul_into_gather_plan(
        _proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return Self::mul_into_gather_with(RawDispatch, dst, coeffs, srcs);
        }
        if R::AES_NATIVE {
            return Self::mul_into_gather(RawDispatch, dst, values, srcs);
        }
        // Prepared overwrite gather: one destination pass through the
        // one-row overwrite matrix instead of the trait default's
        // into-then-AXPY shape.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        match row_strategy::<R>() {
            #[cfg(feature = "simd512")]
            Gf8Strategy::Avx512 => {
                let terms = crate::kernel::FlatMatrix {
                    coefficients: coeffs,
                    nrows: 1,
                    sources: srcs,
                };
                return x86::gf8::mul_into_matrix_avx512_with(
                    crate::kernel::x86_v4x_token(),
                    dst,
                    dst.len(),
                    1,
                    &terms,
                );
            }
            Gf8Strategy::Gfni => {
                let terms = FlatResolved {
                    values,
                    nrows: 1,
                    sources: srcs,
                };
                return x86::gf8::mul_into_matrix_gfni_with::<false, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    dst,
                    dst.len(),
                    1,
                    &terms,
                );
            }
            _ => {}
        }
        Self::mul_into_gather_with(RawDispatch, dst, coeffs, srcs);
    }

    fn mul_add_matrix(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<FiniteField<2, 8, R>>], &[u8])],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_add_matrix::<FiniteField<2, 8, R>>(rows, row_len, nrows, terms);
        }
        match row_strategy::<R>() {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => {
                x86::gf8::mul_add_matrix_avx512_with(
                    crate::kernel::x86_v4x_token(),
                    rows,
                    row_len,
                    nrows,
                    &TermsResolved(terms),
                );
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                if R::AES_NATIVE {
                    x86::gf8::mul_add_matrix_gfni_with::<true, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        rows,
                        row_len,
                        nrows,
                        &TermsResolved(terms),
                    );
                } else {
                    x86::gf8::mul_add_matrix_gfni_with::<false, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        rows,
                        row_len,
                        nrows,
                        &TermsResolved(terms),
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 if R::AES_NATIVE => {
                x86::gf8::mul_add_matrix_avx2_with(
                    crate::kernel::x86_v3_token(),
                    rows,
                    row_len,
                    nrows,
                    &TermsResolved(terms),
                );
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Ssse3 if R::AES_NATIVE => {
                x86::gf8::mul_add_matrix_ssse3_with(
                    crate::kernel::x86_v2_token(),
                    rows,
                    row_len,
                    nrows,
                    &TermsResolved(terms),
                );
            }
            Gf8Strategy::Scalar => scalar::mul_add_matrix::<Self>(rows, row_len, nrows, terms),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 | Gf8Strategy::Ssse3 => {
                for &(coeffs, src) in terms {
                    for (row, &coeff) in rows.chunks_exact_mut(row_len).take(nrows).zip(coeffs) {
                        Self::mul_add(RawDispatch, row, &Prepared::new(coeff), src);
                    }
                }
            }
        }
    }

    #[cfg(feature = "alloc")]
    fn mul_add_matrix_plan(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for (term, &src) in srcs.iter().enumerate() {
                let start = term * nrows;
                for (row, &coeff) in rows
                    .chunks_exact_mut(row_len)
                    .take(nrows)
                    .zip(&values[start..start + nrows])
                {
                    scalar::mul_add::<FiniteField<2, 8, R>>(row, coeff, src);
                }
            }
            return;
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let _ = values;
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            let terms = FlatResolved {
                values,
                nrows,
                sources: srcs,
            };
            match row_strategy::<R>() {
                // The prepared tables carry their affine maps, so the blocked
                // 64-byte bodies read them directly.
                #[cfg(feature = "simd512")]
                Gf8Strategy::Avx512 => {
                    let prepared = crate::kernel::FlatMatrix {
                        coefficients: coeffs,
                        nrows,
                        sources: srcs,
                    };
                    return x86::gf8::mul_add_matrix_avx512_with(
                        crate::kernel::x86_v4x_token(),
                        rows,
                        row_len,
                        nrows,
                        &prepared,
                    );
                }
                Gf8Strategy::Gfni => {
                    if R::AES_NATIVE {
                        return x86::gf8::mul_add_matrix_gfni_with::<true, _>(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                    }
                    return x86::gf8::mul_add_matrix_gfni_with::<false, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        rows,
                        row_len,
                        nrows,
                        &terms,
                    );
                }
                Gf8Strategy::Avx2 if R::AES_NATIVE => {
                    return x86::gf8::mul_add_matrix_avx2_with(
                        crate::kernel::x86_v3_token(),
                        rows,
                        row_len,
                        nrows,
                        &terms,
                    );
                }
                Gf8Strategy::Ssse3 if R::AES_NATIVE => {
                    return x86::gf8::mul_add_matrix_ssse3_with(
                        crate::kernel::x86_v2_token(),
                        rows,
                        row_len,
                        nrows,
                        &terms,
                    );
                }
                _ => {}
            }
        }
        for (term, &src) in srcs.iter().enumerate() {
            let start = term * nrows;
            for (row, coeff) in rows
                .chunks_exact_mut(row_len)
                .take(nrows)
                .zip(&coeffs[start..start + nrows])
            {
                Self::mul_add(RawDispatch, row, coeff, src);
            }
        }
    }

    fn mul_into_matrix(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<FiniteField<2, 8, R>>], &[u8])],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for row in rows.chunks_exact_mut(row_len).take(nrows) {
                row.fill(0);
            }
            return scalar::mul_add_matrix::<FiniteField<2, 8, R>>(rows, row_len, nrows, terms);
        }
        // Overwrite seeds accumulators from zero in registers: one write pass,
        // no destination read, no separate fill.
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Avx512 {
            return x86::gf8::mul_into_matrix_avx512_with(
                crate::kernel::x86_v4x_token(),
                rows,
                row_len,
                nrows,
                &TermsResolved(terms),
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Gfni {
            if R::AES_NATIVE {
                return x86::gf8::mul_into_matrix_gfni_with::<true, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    rows,
                    row_len,
                    nrows,
                    &TermsResolved(terms),
                );
            }
            return x86::gf8::mul_into_matrix_gfni_with::<false, _>(
                crate::kernel::x86_v3_gfni_token(),
                rows,
                row_len,
                nrows,
                &TermsResolved(terms),
            );
        }
        for row in rows.chunks_exact_mut(row_len).take(nrows) {
            row.fill(0);
        }
        Self::mul_add_matrix(RawDispatch, rows, row_len, nrows, terms);
    }

    #[cfg(feature = "alloc")]
    fn mul_into_matrix_plan(
        _proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for row in rows.chunks_exact_mut(row_len).take(nrows) {
                row.fill(0);
            }
            for (term, &src) in srcs.iter().enumerate() {
                let start = term * nrows;
                for (row, &coeff) in rows
                    .chunks_exact_mut(row_len)
                    .take(nrows)
                    .zip(&values[start..start + nrows])
                {
                    scalar::mul_add::<FiniteField<2, 8, R>>(row, coeff, src);
                }
            }
            return;
        }
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Avx512 {
            let prepared = crate::kernel::FlatMatrix {
                coefficients: coeffs,
                nrows,
                sources: srcs,
            };
            return x86::gf8::mul_into_matrix_avx512_with(
                crate::kernel::x86_v4x_token(),
                rows,
                row_len,
                nrows,
                &prepared,
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Gfni {
            let terms = FlatResolved {
                values,
                nrows,
                sources: srcs,
            };
            if R::AES_NATIVE {
                return x86::gf8::mul_into_matrix_gfni_with::<true, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    rows,
                    row_len,
                    nrows,
                    &terms,
                );
            }
            return x86::gf8::mul_into_matrix_gfni_with::<false, _>(
                crate::kernel::x86_v3_gfni_token(),
                rows,
                row_len,
                nrows,
                &terms,
            );
        }
        for row in rows.chunks_exact_mut(row_len).take(nrows) {
            row.fill(0);
        }
        Self::mul_add_matrix_plan(RawDispatch, rows, row_len, nrows, values, coeffs, srcs);
    }

    #[cfg(feature = "alloc")]
    fn mul_add_matrix_rows_plan(
        _proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        let nrows = dsts.len();
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for (term, &src) in srcs.iter().enumerate() {
                let start = term * nrows;
                for (row, dst) in dsts.iter_mut().enumerate() {
                    scalar::mul_add::<FiniteField<2, 8, R>>(dst, values[start + row], src);
                }
            }
            return;
        }
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Avx512 {
            let prepared = crate::kernel::FlatMatrix {
                coefficients: coeffs,
                nrows,
                sources: srcs,
            };
            return x86::gf8::mul_add_matrix_rows_avx512_with(
                crate::kernel::x86_v4x_token(),
                dsts,
                &prepared,
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Gfni {
            let terms = FlatResolved {
                values,
                nrows,
                sources: srcs,
            };
            if R::AES_NATIVE {
                return x86::gf8::mul_add_matrix_rows_gfni_with::<true, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    dsts,
                    &terms,
                );
            }
            return x86::gf8::mul_add_matrix_rows_gfni_with::<false, _>(
                crate::kernel::x86_v3_gfni_token(),
                dsts,
                &terms,
            );
        }
        for (term, &src) in srcs.iter().enumerate() {
            let start = term * nrows;
            for (row, dst) in dsts.iter_mut().enumerate() {
                Self::mul_add(RawDispatch, dst, &coeffs[start + row], src);
            }
        }
    }

    #[cfg(feature = "alloc")]
    fn mul_into_matrix_rows_plan(
        _proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        let nrows = dsts.len();
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
            for (term, &src) in srcs.iter().enumerate() {
                let start = term * nrows;
                for (row, dst) in dsts.iter_mut().enumerate() {
                    scalar::mul_add::<FiniteField<2, 8, R>>(dst, values[start + row], src);
                }
            }
            return;
        }
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Avx512 {
            let prepared = crate::kernel::FlatMatrix {
                coefficients: coeffs,
                nrows,
                sources: srcs,
            };
            return x86::gf8::mul_into_matrix_rows_avx512_with(
                crate::kernel::x86_v4x_token(),
                dsts,
                &prepared,
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Gfni {
            let terms = FlatResolved {
                values,
                nrows,
                sources: srcs,
            };
            if R::AES_NATIVE {
                return x86::gf8::mul_into_matrix_rows_gfni_with::<true, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    dsts,
                    &terms,
                );
            }
            return x86::gf8::mul_into_matrix_rows_gfni_with::<false, _>(
                crate::kernel::x86_v3_gfni_token(),
                dsts,
                &terms,
            );
        }
        for dst in dsts.iter_mut() {
            dst.fill(0);
        }
        Self::mul_add_matrix_rows_plan(RawDispatch, dsts, values, coeffs, srcs);
    }

    fn mul_add_matrix_at(
        _proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<FiniteField<2, 8, R>>], &[u8])],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return Self::mul_add_matrix_at_rows(RawDispatch, dst, row_len, row_starts, terms);
        }
        match row_strategy::<R>() {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => x86::gf8::mul_add_matrix_at_avx512_with(
                crate::kernel::x86_v4x_token(),
                dst,
                row_len,
                row_starts,
                &TermsResolved(terms),
            ),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                if R::AES_NATIVE {
                    x86::gf8::mul_add_matrix_at_gfni_with::<true, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        row_len,
                        row_starts,
                        &TermsResolved(terms),
                    );
                } else {
                    x86::gf8::mul_add_matrix_at_gfni_with::<false, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        row_len,
                        row_starts,
                        &TermsResolved(terms),
                    );
                }
            }
            // The shuffle and non-x86 backends have no blocked scattered
            // kernel.
            _ => Self::mul_add_matrix_at_rows(RawDispatch, dst, row_len, row_starts, terms),
        }
    }

    #[cfg(feature = "alloc")]
    fn mul_add_matrix_at_plan(
        _proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return crate::kernel::fallback::mul_add_matrix_at_plan::<Self>(
                dst, row_len, row_starts, values, coeffs, srcs,
            );
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let _ = values;
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            // The prepared tables carry their affine maps, so the blocked
            // scattered bodies read them directly.
            match row_strategy::<R>() {
                #[cfg(feature = "simd512")]
                Gf8Strategy::Avx512 => {
                    let terms = crate::kernel::FlatMatrix {
                        coefficients: coeffs,
                        nrows: row_starts.len(),
                        sources: srcs,
                    };
                    return x86::gf8::mul_add_matrix_at_avx512_with(
                        crate::kernel::x86_v4x_token(),
                        dst,
                        row_len,
                        row_starts,
                        &terms,
                    );
                }
                Gf8Strategy::Gfni => {
                    let terms = FlatResolved {
                        values,
                        nrows: row_starts.len(),
                        sources: srcs,
                    };
                    if R::AES_NATIVE {
                        return x86::gf8::mul_add_matrix_at_gfni_with::<true, _>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            row_len,
                            row_starts,
                            &terms,
                        );
                    }
                    return x86::gf8::mul_add_matrix_at_gfni_with::<false, _>(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        row_len,
                        row_starts,
                        &terms,
                    );
                }
                _ => {}
            }
        }
        crate::kernel::fallback::mul_add_matrix_at_plan::<Self>(
            dst, row_len, row_starts, values, coeffs, srcs,
        );
    }

    fn mul_into_matrix_at(
        _proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<FiniteField<2, 8, R>>], &[u8])],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for &start in row_starts {
                dst[start..start + row_len].fill(0);
            }
            return Self::mul_add_matrix_at_rows(RawDispatch, dst, row_len, row_starts, terms);
        }
        // Overwrite seeds accumulators from zero in registers: one write pass,
        // no destination read, no separate fill.
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Avx512 {
            return x86::gf8::mul_into_matrix_at_avx512_with(
                crate::kernel::x86_v4x_token(),
                dst,
                row_len,
                row_starts,
                &TermsResolved(terms),
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Gfni {
            if R::AES_NATIVE {
                return x86::gf8::mul_into_matrix_at_gfni_with::<true, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    dst,
                    row_len,
                    row_starts,
                    &TermsResolved(terms),
                );
            }
            return x86::gf8::mul_into_matrix_at_gfni_with::<false, _>(
                crate::kernel::x86_v3_gfni_token(),
                dst,
                row_len,
                row_starts,
                &TermsResolved(terms),
            );
        }
        for &start in row_starts {
            dst[start..start + row_len].fill(0);
        }
        Self::mul_add_matrix_at(RawDispatch, dst, row_len, row_starts, terms);
    }

    #[cfg(feature = "alloc")]
    fn mul_into_matrix_at_plan(
        _proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        values: &[Elem<FiniteField<2, 8, R>>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            for &start in row_starts {
                dst[start..start + row_len].fill(0);
            }
            return crate::kernel::fallback::mul_add_matrix_at_plan::<Self>(
                dst, row_len, row_starts, values, coeffs, srcs,
            );
        }
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Avx512 {
            let terms = crate::kernel::FlatMatrix {
                coefficients: coeffs,
                nrows: row_starts.len(),
                sources: srcs,
            };
            return x86::gf8::mul_into_matrix_at_avx512_with(
                crate::kernel::x86_v4x_token(),
                dst,
                row_len,
                row_starts,
                &terms,
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if row_strategy::<R>() == Gf8Strategy::Gfni {
            let terms = FlatResolved {
                values,
                nrows: row_starts.len(),
                sources: srcs,
            };
            if R::AES_NATIVE {
                return x86::gf8::mul_into_matrix_at_gfni_with::<true, _>(
                    crate::kernel::x86_v3_gfni_token(),
                    dst,
                    row_len,
                    row_starts,
                    &terms,
                );
            }
            return x86::gf8::mul_into_matrix_at_gfni_with::<false, _>(
                crate::kernel::x86_v3_gfni_token(),
                dst,
                row_len,
                row_starts,
                &terms,
            );
        }
        for &start in row_starts {
            dst[start..start + row_len].fill(0);
        }
        Self::mul_add_matrix_at_plan(RawDispatch, dst, row_len, row_starts, values, coeffs, srcs);
    }

    fn mul_elementwise(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_elementwise::<FiniteField<2, 8, R>>(dst, a, b);
        }
        match row_strategy::<R>() {
            // `GF2P8MULB` multiplies two vectors directly in the AES
            // encoding; every other representation conjugates it by the
            // isomorphism onto `0x11B` (two affine maps around one native
            // multiply).
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => {
                if R::AES_NATIVE {
                    x86::gf8::mul_elementwise_avx512::<true>(
                        crate::kernel::x86_v4x_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        a,
                        b,
                    );
                } else {
                    x86::gf8::mul_elementwise_avx512::<false>(
                        crate::kernel::x86_v4x_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        a,
                        b,
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                if R::AES_NATIVE {
                    x86::gf8::mul_elementwise_gfni::<true>(
                        crate::kernel::x86_v3_gfni_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        a,
                        b,
                    );
                } else {
                    x86::gf8::mul_elementwise_gfni::<false>(
                        crate::kernel::x86_v3_gfni_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        a,
                        b,
                    );
                }
            }
            // No fixed coefficient means no nibble table, so the shuffle
            // backends use eight branchless shift/reduce rounds that thread
            // the representation's reduction byte.
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 => {
                x86::gf8::mul_elementwise_avx2(
                    crate::kernel::x86_v3_token(),
                    R::REDUCTION_LOW,
                    dst,
                    a,
                    b,
                );
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Ssse3 => {
                x86::gf8::mul_elementwise_ssse3(
                    crate::kernel::x86_v2_token(),
                    R::REDUCTION_LOW,
                    dst,
                    a,
                    b,
                );
            }
            // Two varying operands are the one shape PMULL wins: two
            // `vmull_p8`s and a reduction network against eight bit-serial
            // rounds. The capability is cached in the backend, not probed per
            // call.
            _ => scalar::mul_elementwise::<Self>(dst, a, b),
        }
    }

    fn mul_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::mul_elementwise_assign::<FiniteField<2, 8, R>>(dst, src);
        }
        match row_strategy::<R>() {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => {
                if R::AES_NATIVE {
                    x86::gf8::mul_elementwise_assign_avx512::<true>(
                        crate::kernel::x86_v4x_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        src,
                    );
                } else {
                    x86::gf8::mul_elementwise_assign_avx512::<false>(
                        crate::kernel::x86_v4x_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        src,
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                if R::AES_NATIVE {
                    x86::gf8::mul_elementwise_assign_gfni::<true>(
                        crate::kernel::x86_v3_gfni_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        src,
                    );
                } else {
                    x86::gf8::mul_elementwise_assign_gfni::<false>(
                        crate::kernel::x86_v3_gfni_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        dst,
                        src,
                    );
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 => {
                x86::gf8::mul_elementwise_assign_avx2(
                    crate::kernel::x86_v3_token(),
                    R::REDUCTION_LOW,
                    dst,
                    src,
                );
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Ssse3 => {
                x86::gf8::mul_elementwise_assign_ssse3(
                    crate::kernel::x86_v2_token(),
                    R::REDUCTION_LOW,
                    dst,
                    src,
                );
            }
            _ => scalar::mul_elementwise_assign::<Self>(dst, src),
        }
    }

    #[inline]
    fn dot_product(_proof: RawDispatch, a: &[u8], b: &[u8]) -> Elem<Self> {
        if const { !R::DESCRIPTION.is_polynomial_root() } {
            return scalar::dot_product::<Self>(a, b);
        }
        if a.len() < 16 {
            return scalar::dot_product::<Self>(a, b);
        }
        match row_strategy::<R>() {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            Gf8Strategy::Avx512 => {
                let raw = if R::AES_NATIVE {
                    x86::gf8::dot_product_avx512::<true>(
                        crate::kernel::x86_v4x_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        a,
                        b,
                    )
                } else {
                    x86::gf8::dot_product_avx512::<false>(
                        crate::kernel::x86_v4x_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        a,
                        b,
                    )
                };
                return Elem { raw };
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Gfni => {
                let raw = if R::AES_NATIVE {
                    x86::gf8::dot_product_gfni::<true>(
                        crate::kernel::x86_v3_gfni_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        a,
                        b,
                    )
                } else {
                    x86::gf8::dot_product_gfni::<false>(
                        crate::kernel::x86_v3_gfni_token(),
                        aes_isomorphism::<R>(),
                        R::REDUCTION_LOW,
                        a,
                        b,
                    )
                };
                return Elem { raw };
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Avx2 => {
                return Elem {
                    raw: x86::gf8::dot_product_avx2(
                        crate::kernel::x86_v3_token(),
                        R::REDUCTION_LOW,
                        a,
                        b,
                    ),
                };
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Gf8Strategy::Ssse3 => {
                return Elem {
                    raw: x86::gf8::dot_product_ssse3(
                        crate::kernel::x86_v2_token(),
                        R::REDUCTION_LOW,
                        a,
                        b,
                    ),
                };
            }
            _ => {}
        }
        scalar::dot_product::<Self>(a, b)
    }

    fn horner_lanes_into(_proof: RawDispatch, dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
        if const { R::DESCRIPTION.is_polynomial_root() } {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let use_gfni = match row_strategy::<R>() {
                    Gf8Strategy::Gfni => true,
                    #[cfg(feature = "simd512")]
                    Gf8Strategy::Avx512 => true,
                    _ => false,
                };
                if use_gfni {
                    if R::AES_NATIVE {
                        x86::gf8::horner_lanes_gfni::<true>(
                            crate::kernel::x86_v3_gfni_token(),
                            aes_isomorphism::<R>(),
                            dst,
                            points,
                            coeffs,
                        );
                    } else {
                        x86::gf8::horner_lanes_gfni::<false>(
                            crate::kernel::x86_v3_gfni_token(),
                            aes_isomorphism::<R>(),
                            dst,
                            points,
                            coeffs,
                        );
                    }
                    return;
                }
            }
        }
        let count = coeffs.len();
        if count == 0 {
            dst.fill(0);
            return;
        }
        let lead = Elem::<Self>::from_raw(coeffs[count - 1]);
        dst.fill(0);
        Self::add_assign_scalar(RawDispatch, dst, &Self::prepare(RawDispatch, lead));
        for &byte in coeffs[..count - 1].iter().rev() {
            let value = Elem::<Self>::from_raw(byte);
            Self::mul_elementwise_assign(RawDispatch, dst, points);
            Self::add_assign_scalar(RawDispatch, dst, &Self::prepare(RawDispatch, value));
        }
    }

    fn inv_into(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        let Some(tables) = R::LOG_EXP else {
            crate::kernel::fallback::inv_into::<Self>(dst, src);
            return;
        };
        let inv_table = tables.inv_table();
        if const { R::DESCRIPTION.is_polynomial_root() } {
            match row_strategy::<R>() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Gf8Strategy::Avx512 => {
                    if R::AES_NATIVE {
                        x86::gf8::inv_into_avx512::<true>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            src,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_into_avx512::<false>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            src,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Gf8Strategy::Gfni => {
                    if R::AES_NATIVE {
                        x86::gf8::inv_into_gfni::<true>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            src,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_into_gfni::<false>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            src,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = inv_table[s as usize];
        }
    }

    fn inv_assign(_proof: RawDispatch, dst: &mut [u8]) {
        let Some(tables) = R::LOG_EXP else {
            crate::kernel::fallback::inv_assign::<Self>(dst);
            return;
        };
        let inv_table = tables.inv_table();
        if const { R::DESCRIPTION.is_polynomial_root() } {
            match row_strategy::<R>() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Gf8Strategy::Avx512 => {
                    if R::AES_NATIVE {
                        x86::gf8::inv_assign_avx512::<true>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_assign_avx512::<false>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Gf8Strategy::Gfni => {
                    if R::AES_NATIVE {
                        x86::gf8::inv_assign_gfni::<true>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_assign_gfni::<false>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
        for d in dst.iter_mut() {
            *d = inv_table[*d as usize];
        }
    }

    fn div_elementwise_into(_proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]) {
        let Some(tables) = R::LOG_EXP else {
            crate::kernel::fallback::div_elementwise_into::<Self>(dst, a, b);
            return;
        };
        let inv_table = tables.inv_table();
        if const { R::DESCRIPTION.is_polynomial_root() } {
            match row_strategy::<R>() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Gf8Strategy::Avx512 => {
                    if R::AES_NATIVE {
                        x86::gf8::div_elementwise_into_avx512::<true>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            a,
                            b,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    } else {
                        x86::gf8::div_elementwise_into_avx512::<false>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            a,
                            b,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    }
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Gf8Strategy::Gfni => {
                    if R::AES_NATIVE {
                        x86::gf8::div_elementwise_into_gfni::<true>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            a,
                            b,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    } else {
                        x86::gf8::div_elementwise_into_gfni::<false>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            a,
                            b,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
        for ((d_chunk, a_chunk), b_chunk) in dst
            .chunks_mut(DIV_CHUNK_BYTES)
            .zip(a.chunks(DIV_CHUNK_BYTES))
            .zip(b.chunks(DIV_CHUNK_BYTES))
        {
            for (d, &b_byte) in d_chunk.iter_mut().zip(b_chunk) {
                *d = inv_table[b_byte as usize];
            }
            Self::mul_elementwise_assign(RawDispatch, d_chunk, a_chunk);
        }
    }

    fn div_elementwise_assign(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        let Some(tables) = R::LOG_EXP else {
            crate::kernel::fallback::div_elementwise_assign::<Self>(dst, src);
            return;
        };
        let inv_table = tables.inv_table();
        if const { R::DESCRIPTION.is_polynomial_root() } {
            match row_strategy::<R>() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Gf8Strategy::Avx512 => {
                    if R::AES_NATIVE {
                        x86::gf8::div_elementwise_assign_avx512::<true>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            src,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    } else {
                        x86::gf8::div_elementwise_assign_avx512::<false>(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            src,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    }
                    return;
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Gf8Strategy::Gfni => {
                    if R::AES_NATIVE {
                        x86::gf8::div_elementwise_assign_gfni::<true>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            src,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    } else {
                        x86::gf8::div_elementwise_assign_gfni::<false>(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            src,
                            aes_isomorphism::<R>(),
                            R::REDUCTION_LOW,
                            inv_table,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
        let mut tmp = [0u8; DIV_CHUNK_BYTES];
        for (d_chunk, s_chunk) in dst
            .chunks_mut(DIV_CHUNK_BYTES)
            .zip(src.chunks(DIV_CHUNK_BYTES))
        {
            let n = s_chunk.len();
            for (t, &s_byte) in tmp[..n].iter_mut().zip(s_chunk) {
                *t = inv_table[s_byte as usize];
            }
            Self::mul_elementwise_assign(RawDispatch, d_chunk, &tmp[..n]);
        }
    }
}

/// L1-resident staging chunk width for non-GFNI GF(2^8) elementwise division.
const DIV_CHUNK_BYTES: usize = 4096;

/// Minimum element count at which typed `Elem<F>` batch inversion stages
/// through 64-byte stack chunks onto the GFNI/AVX-512 kernels.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const BATCH_INV_SIMD_MIN: usize = 16;

/// Stage 64-element chunks of `values` safely through `buf` into `inv_chunk`,
/// handling any sub-[`BATCH_INV_SIMD_MIN`] remainder directly via `inv_table`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn chunk_inv_assign<R: BinaryRepr<8>>(
    values: &mut [Elem<FiniteField<2, 8, R>>],
    inv_table: &[u8; 256],
    mut inv_chunk: impl FnMut(&mut [u8]),
) {
    let mut buf = [0u8; 64];
    let (chunks, rem) = values.as_chunks_mut::<64>();
    for chunk in chunks {
        for (slot, elem) in buf.iter_mut().zip(&*chunk) {
            *slot = elem.raw;
        }
        inv_chunk(&mut buf);
        for (elem, &byte) in chunk.iter_mut().zip(&buf) {
            elem.raw = byte;
        }
    }
    if rem.len() >= BATCH_INV_SIMD_MIN {
        let len = rem.len();
        for (slot, elem) in buf[..len].iter_mut().zip(&*rem) {
            *slot = elem.raw;
        }
        inv_chunk(&mut buf[..len]);
        for (elem, &byte) in rem.iter_mut().zip(&buf[..len]) {
            elem.raw = byte;
        }
    } else {
        for elem in rem {
            elem.raw = inv_table[elem.raw as usize];
        }
    }
}

/// Stage 64-element chunks of `src` safely through stack buffers into
/// `inv_chunk`, writing into `dst`, with a direct `inv_table` remainder.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn chunk_inv_into<R: BinaryRepr<8>>(
    dst: &mut [Elem<FiniteField<2, 8, R>>],
    src: &[Elem<FiniteField<2, 8, R>>],
    inv_table: &[u8; 256],
    mut inv_chunk: impl FnMut(&mut [u8], &[u8]),
) {
    let mut in_buf = [0u8; 64];
    let mut out_buf = [0u8; 64];
    let (dchunks, drem) = dst.as_chunks_mut::<64>();
    let (schunks, srem) = src.as_chunks::<64>();
    for (dchunk, schunk) in dchunks.iter_mut().zip(schunks) {
        for (slot, elem) in in_buf.iter_mut().zip(schunk) {
            *slot = elem.raw;
        }
        inv_chunk(&mut out_buf, &in_buf);
        for (elem, &byte) in dchunk.iter_mut().zip(&out_buf) {
            elem.raw = byte;
        }
    }
    if srem.len() >= BATCH_INV_SIMD_MIN {
        let len = srem.len();
        for (slot, elem) in in_buf[..len].iter_mut().zip(srem) {
            *slot = elem.raw;
        }
        inv_chunk(&mut out_buf[..len], &in_buf[..len]);
        for (elem, &byte) in drem.iter_mut().zip(&out_buf[..len]) {
            elem.raw = byte;
        }
    } else {
        for (d, s) in drem.iter_mut().zip(srem) {
            d.raw = inv_table[s.raw as usize];
        }
    }
}

/// Batch-invert `values` in place for degree-eight binary presentations.
///
/// On polynomial presentations with GFNI/AVX-512 and at least
/// [`BATCH_INV_SIMD_MIN`] elements, copies 64-element chunks safely through a
/// `[u8; 64]` stack buffer into the dispatched reciprocal kernel (no `unsafe`,
/// no transmute). All other paths use the direct 256-byte inverse table.
pub(crate) fn batch_inv_assign<R: BinaryRepr<8>>(values: &mut [Elem<FiniteField<2, 8, R>>]) {
    let Some(tables) = R::LOG_EXP else {
        for elem in values {
            *elem = elem.inv();
        }
        return;
    };
    let inv_table = tables.inv_table();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if const { R::DESCRIPTION.is_polynomial_root() } && values.len() >= BATCH_INV_SIMD_MIN {
        match row_strategy::<R>() {
            #[cfg(feature = "simd512")]
            Gf8Strategy::Avx512 => {
                let token = crate::kernel::x86_v4x_token();
                chunk_inv_assign::<R>(values, inv_table, |buf| {
                    if R::AES_NATIVE {
                        x86::gf8::inv_assign_avx512::<true>(
                            token,
                            buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_assign_avx512::<false>(
                            token,
                            buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                });
                return;
            }
            Gf8Strategy::Gfni => {
                let token = crate::kernel::x86_v3_gfni_token();
                chunk_inv_assign::<R>(values, inv_table, |buf| {
                    if R::AES_NATIVE {
                        x86::gf8::inv_assign_gfni::<true>(
                            token,
                            buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_assign_gfni::<false>(
                            token,
                            buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                });
                return;
            }
            _ => {}
        }
    }
    for elem in values {
        elem.raw = inv_table[elem.raw as usize];
    }
}

/// Batch-invert `src` into `dst` for degree-eight binary presentations.
///
/// Mirrors [`batch_inv_assign`] using safe `[u8; 64]` stack chunks on
/// GFNI/AVX-512 polynomial rows and the direct 256-byte inverse table on all
/// other paths.
pub(crate) fn batch_inv_into<R: BinaryRepr<8>>(
    dst: &mut [Elem<FiniteField<2, 8, R>>],
    src: &[Elem<FiniteField<2, 8, R>>],
) {
    let Some(tables) = R::LOG_EXP else {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = s.inv();
        }
        return;
    };
    let inv_table = tables.inv_table();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if const { R::DESCRIPTION.is_polynomial_root() } && src.len() >= BATCH_INV_SIMD_MIN {
        match row_strategy::<R>() {
            #[cfg(feature = "simd512")]
            Gf8Strategy::Avx512 => {
                let token = crate::kernel::x86_v4x_token();
                chunk_inv_into::<R>(dst, src, inv_table, |out_buf, in_buf| {
                    if R::AES_NATIVE {
                        x86::gf8::inv_into_avx512::<true>(
                            token,
                            out_buf,
                            in_buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_into_avx512::<false>(
                            token,
                            out_buf,
                            in_buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                });
                return;
            }
            Gf8Strategy::Gfni => {
                let token = crate::kernel::x86_v3_gfni_token();
                chunk_inv_into::<R>(dst, src, inv_table, |out_buf, in_buf| {
                    if R::AES_NATIVE {
                        x86::gf8::inv_into_gfni::<true>(
                            token,
                            out_buf,
                            in_buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    } else {
                        x86::gf8::inv_into_gfni::<false>(
                            token,
                            out_buf,
                            in_buf,
                            R::AES_MAP_FORWARD,
                            R::AES_MAP_INVERSE,
                            inv_table,
                        );
                    }
                });
                return;
            }
            _ => {}
        }
    }
    for (d, s) in dst.iter_mut().zip(src) {
        d.raw = inv_table[s.raw as usize];
    }
}
