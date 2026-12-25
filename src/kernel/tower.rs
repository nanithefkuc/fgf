//! Kernel dispatch for the two-byte, four-byte, and eight-byte packed
//! extension storages.
//!
//! One storage implementation per width serves every packed extension row
//! of that width, branching on the row's descriptor: rows structurally
//! equal to the shipped Rijndael instances route to their byte-multiply
//! kernels, those equal to the shipped Fan-Paar instances to the Fan-Paar
//! shuffle and lane kernels, and every other row — custom specs and
//! extensions over basis bases — routes every bulk operation and tail to the
//! typed scalar fallback, reporting [`Backend::Scalar`]. The trait defaults
//! compose multi-row and prepared operations from the single-row multiply,
//! so the vector wins reach scatter/gather/matrix over a prepared
//! [`crate::ops::CoeffVec`] without a per-shape kernel.

/// Generates the `StorageDispatch` implementation for one wide packed
/// tower storage.
///
/// The GF(2^32) and GF(2^64) storages share the contract's whole shape:
/// identity addition, per-row preparation that hands the Rijndael instance
/// its GFNI tiles and the Fan-Paar instance its raw lane word, prepared
/// forms whose variants carry the serving kernel class, and portable
/// compositions for every multi-row shape. What stays per-width is the
/// pinned-instance predicate pair, the raw word and tile types, the x86
/// kernel entries, and the module docs.
macro_rules! wide_tower_dispatch {
    (
        $pred:ident, $fpred:ident, $storage:ty, $rijndael_field:ty,
        $fanpaar_field:ty, $xg:ident, $tiles:ident,
        $mul_add_fp:ident, $mul_assign_fp:ident, $mul_into_fp:ident $(,)?
    ) => {
        impl<B: BinaryField, const D: usize> StorageDispatch<B, D> for $storage {
            type Prepared = Prepared;

            #[inline]
            fn backend<F: StorageRow<B, D, Self>>(_proof: RawDispatch) -> Backend {
                if $pred::<F>() {
                    return match $crate::kernel::wide_tower_strategy() {
                        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                        $crate::kernel::WideTowerStrategy::Avx512 => Backend::V4x,
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        $crate::kernel::WideTowerStrategy::Gfni => Backend::V3GfniCrypto,
                        _ => Backend::Scalar,
                    };
                }
                if $fpred::<F>() {
                    return match $crate::kernel::wide_tower_strategy() {
                        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                        $crate::kernel::WideTowerStrategy::Avx512 => Backend::V4x,
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        $crate::kernel::WideTowerStrategy::Gfni => Backend::V3GfniCrypto,
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        $crate::kernel::WideTowerStrategy::Avx2 => Backend::V3,
                        _ => Backend::Scalar,
                    };
                }
                Backend::Scalar
            }

            // Ordinary inlining: forcing this body into every caller expands
            // coefficient decomposition and GFNI tile packing into one-shot
            // operations, where an outlined preparation call is cheaper.
            #[inline]
            fn prepare<F: StorageRow<B, D, Self>>(_proof: RawDispatch, coeff: Elem<F>) -> Prepared {
                let raw = coeff.to_raw();
                if $pred::<F>() {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        match $crate::kernel::wide_tower_strategy() {
                            #[cfg(feature = "simd512")]
                            $crate::kernel::WideTowerStrategy::Avx512 => {
                                return Prepared::Compact512 {
                                    coeff: raw,
                                    tiles: crate::kernel::tables::$tiles(Elem::<$rijndael_field> { raw }),
                                };
                            }
                            $crate::kernel::WideTowerStrategy::Gfni => {
                                return Prepared::Compact {
                                    coeff: raw,
                                    tiles: crate::kernel::tables::$tiles(Elem::<$rijndael_field> { raw }),
                                };
                            }
                            _ => {}
                        }
                    }
                    return Prepared::Plain(raw);
                }
                if $fpred::<F>() {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let strategy = $crate::kernel::wide_tower_strategy();
                        #[cfg(feature = "simd512")]
                        if strategy == $crate::kernel::WideTowerStrategy::Avx512 {
                            return Prepared::Fp(raw);
                        }
                        if strategy == $crate::kernel::WideTowerStrategy::Gfni
                            || strategy == $crate::kernel::WideTowerStrategy::Avx2
                        {
                            return Prepared::Fp(raw);
                        }
                    }
                    return Prepared::Plain(raw);
                }
                Prepared::Plain(raw)
            }

            #[inline]
            fn prepared_coeff<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                prepared: &Prepared,
            ) -> Elem<F> {
                Elem {
                    raw: prepared.coeff(),
                }
            }

            #[inline]
            fn add_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::bytes::xor_validated(dst, src);
            }

            #[inline]
            fn add_gather_offsets<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn add_gather_slices<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                srcs: &[&[u8]],
            ) {
                crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
            }

            #[inline]
            fn sub_gather_slices<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                srcs: &[&[u8]],
            ) {
                crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
            }

            #[inline]
            fn sub_gather_offsets<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                region: &[u8],
                dst: &mut [u8],
                offsets: &[u32],
            ) {
                crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
            }

            #[inline]
            fn sub_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
                crate::kernel::bytes::xor_validated(dst, src);
            }

            fn mul_add<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Prepared,
                src: &[u8],
            ) {
                match coeff {
                    #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
                    Prepared::Compact512 { coeff, tiles } => {
                        x86::$xg::mul_add_avx512(
                            $crate::kernel::x86_v4x_token(),
                            dst,
                            Elem::<$rijndael_field> { raw: *coeff },
                            *tiles,
                            src,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Prepared::Compact { coeff, tiles } => {
                        x86::$xg::mul_add_gfni(
                            $crate::kernel::x86_v3_gfni_token(),
                            dst,
                            Elem::<$rijndael_field> { raw: *coeff },
                            *tiles,
                            src,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Prepared::Fp(coeff) => {
                        x86::fan_paar::$xg::$mul_add_fp(
                            $crate::kernel::x86_v3_token(),
                            dst,
                            Elem::<$fanpaar_field> { raw: *coeff },
                            src,
                        );
                    }
                    other => scalar::mul_add::<F>(dst, Elem { raw: other.coeff() }, src),
                }
            }

            fn mul_assign<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Prepared,
            ) {
                match coeff {
                    #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
                    Prepared::Compact512 { coeff, tiles } => {
                        x86::$xg::mul_assign_avx512(
                            $crate::kernel::x86_v4x_token(),
                            dst,
                            Elem::<$rijndael_field> { raw: *coeff },
                            *tiles,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Prepared::Compact { coeff, tiles } => {
                        x86::$xg::mul_assign_gfni(
                            $crate::kernel::x86_v3_gfni_token(),
                            dst,
                            Elem::<$rijndael_field> { raw: *coeff },
                            *tiles,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Prepared::Fp(coeff) => {
                        x86::fan_paar::$xg::$mul_assign_fp(
                            $crate::kernel::x86_v3_token(),
                            dst,
                            Elem::<$fanpaar_field> { raw: *coeff },
                        );
                    }
                    other => scalar::mul_assign::<F>(dst, Elem { raw: other.coeff() }),
                }
            }

            fn mul_into<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeff: &Prepared,
                src: &[u8],
            ) {
                match coeff {
                    #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
                    Prepared::Compact512 { coeff, tiles } => {
                        x86::$xg::mul_into_avx512(
                            $crate::kernel::x86_v4x_token(),
                            dst,
                            Elem::<$rijndael_field> { raw: *coeff },
                            *tiles,
                            src,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Prepared::Compact { coeff, tiles } => {
                        x86::$xg::mul_into_gfni(
                            $crate::kernel::x86_v3_gfni_token(),
                            dst,
                            Elem::<$rijndael_field> { raw: *coeff },
                            *tiles,
                            src,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Prepared::Fp(coeff) => {
                        x86::fan_paar::$xg::$mul_into_fp(
                            $crate::kernel::x86_v3_token(),
                            dst,
                            Elem::<$fanpaar_field> { raw: *coeff },
                            src,
                        );
                    }
                    other => {
                        dst.copy_from_slice(src);
                        F::mul_assign(RawDispatch, dst, other);
                    }
                }
            }

            fn mul_add_scatter<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                coeffs: &[Elem<F>],
                src: &[u8],
            ) {
                // The trait default `mul_add_scatter_with` would do the same
                // per-row `mul_add`, but it takes already-prepared coefficients.
                // The base path receives raw elements, so each row prepares its
                // own; the cost is one tile derivation per row, amortized over
                // `row_len`.
                for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
                    F::mul_add(RawDispatch, row, &F::prepare(RawDispatch, coeff), src);
                }
            }

            fn mul_add_gather<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                coeffs: &[Elem<F>],
                srcs: &[&[u8]],
            ) {
                for (&coeff, &src) in coeffs.iter().zip(srcs) {
                    F::mul_add(RawDispatch, dst, &F::prepare(RawDispatch, coeff), src);
                }
            }

            fn mul_add_matrix<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                rows: &mut [u8],
                row_len: usize,
                nrows: usize,
                terms: &[(&[Elem<F>], &[u8])],
            ) {
                for &(coeffs, src) in terms {
                    for (row, &coeff) in rows.chunks_exact_mut(row_len).take(nrows).zip(coeffs) {
                        F::mul_add(RawDispatch, row, &F::prepare(RawDispatch, coeff), src);
                    }
                }
            }

            fn mul_elementwise<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                a: &[u8],
                b: &[u8],
            ) {
                if $pred::<F>() {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let strategy = $crate::kernel::wide_tower_strategy();
                        #[cfg(feature = "simd512")]
                        if strategy == $crate::kernel::WideTowerStrategy::Avx512 {
                            x86::$xg::mul_elementwise_avx512(
                                $crate::kernel::x86_v4x_token(),
                                dst,
                                a,
                                b,
                            );
                            return;
                        }
                        if strategy == $crate::kernel::WideTowerStrategy::Gfni {
                            x86::$xg::mul_elementwise_gfni(
                                $crate::kernel::x86_v3_gfni_token(),
                                dst,
                                a,
                                b,
                            );
                            return;
                        }
                    }
                }
                scalar::mul_elementwise::<F>(dst, a, b);
            }

            fn mul_elementwise_assign<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                dst: &mut [u8],
                src: &[u8],
            ) {
                if $pred::<F>() {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let strategy = $crate::kernel::wide_tower_strategy();
                        #[cfg(feature = "simd512")]
                        if strategy == $crate::kernel::WideTowerStrategy::Avx512 {
                            x86::$xg::mul_elementwise_assign_avx512(
                                $crate::kernel::x86_v4x_token(),
                                dst,
                                src,
                            );
                            return;
                        }
                        if strategy == $crate::kernel::WideTowerStrategy::Gfni {
                            x86::$xg::mul_elementwise_assign_gfni(
                                $crate::kernel::x86_v3_gfni_token(),
                                dst,
                                src,
                            );
                            return;
                        }
                    }
                }
                scalar::mul_elementwise_assign::<F>(dst, src);
            }

            fn dot_product<F: StorageRow<B, D, Self>>(
                _proof: RawDispatch,
                a: &[u8],
                b: &[u8],
            ) -> Elem<F> {
                if $pred::<F>() {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let strategy = $crate::kernel::wide_tower_strategy();
                        #[cfg(feature = "simd512")]
                        if strategy == $crate::kernel::WideTowerStrategy::Avx512 {
                            return Elem {
                                raw: x86::$xg::dot_product_avx512(
                                    $crate::kernel::x86_v4x_token(),
                                    a,
                                    b,
                                ),
                            };
                        }
                        if strategy == $crate::kernel::WideTowerStrategy::Gfni {
                            return Elem {
                                raw: x86::$xg::dot_product_gfni(
                                    $crate::kernel::x86_v3_gfni_token(),
                                    a,
                                    b,
                                ),
                            };
                        }
                    }
                }
                scalar::dot_product::<F>(a, b)
            }

            fallback_defaults!(
                storage: mul_add_scatter_plan, mul_add_gather_plan,
                mul_add_matrix_plan, add_assign_scalar,
                sub_assign_scalar, is_zero, is_equal, canonicalize_assign,
                butterfly_dit_stage, butterfly_dit_stage_with,
            );
        }
    };
}

pub mod gf16 {
    //! GF(2^16) kernel dispatch for every `Packed<u16>` extension row.
    //!
    //! The Rijndael instance exploits the tower identity on every backend:
    //! a 16-bit multiply is two byte-wide multiplies, one of the source and
    //! one of the source with adjacent bytes swapped, under the alternating
    //! coefficient pair in [`TowerCoeff`]. Hardware that can multiply AES
    //! bytes — GFNI — needs no table; hardware that cannot emulates each of
    //! the four base-field factors with a nibble shuffle from
    //! [`TowerTables`]. The Fan-Paar instance multiplies through its own
    //! four nibble tables ([`FpTowerTables`]), built from the Fan-Paar byte
    //! subfield. Coefficients erase to those raw forms at the dispatch
    //! boundary: no kernel body below sees the spec, the base
    //! representation, or an element.

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::field::binary::byte::ByteReprData;
    use crate::field::binary::byte::ScaleTable;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::field::binary::tower::FanPaar16Field;
    use crate::field::binary::tower::{Rijndael16Field, fanpaar16_mul};
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::field::binary::{AES, Polynomial};
    use crate::field::dispatch::RawDispatch;
    use crate::field::extension::Packed;
    use crate::field::extension::pinned::{self, Instance};
    use crate::field::extension::storage::{StorageDispatch, StorageRow};
    use crate::field::{BinaryField, Elem, Field};
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::kernel::tables::AES_BANK;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::kernel::tables::RIJNDAEL16_B;
    use crate::kernel::tables::{FpTowerTables, TowerCoeff, TowerTables};
    // `Backend` is referenced only from the SIMD dispatch arms, which cfg
    // away entirely on a scalar-only build or on an architecture without the
    // corresponding backend.
    #[allow(unused_imports)]
    use crate::kernel::{Backend, Tower16Strategy, scalar, tower16_strategy};

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::kernel::Matrix;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::kernel::x86;

    /// Whether the row is structurally equal to the shipped Rijndael16
    /// instance, whose arithmetic the byte-multiply kernels implement.
    ///
    /// The body evaluates at compile time, so every caller's branch on it
    /// folds in each monomorphization instead of walking the descriptor
    /// at run time.
    #[inline]
    pub(crate) const fn rijndael16<F: Field>() -> bool {
        matches!(
            const { pinned::instance(F::DESCRIPTOR) },
            Some(Instance::Rijndael16)
        )
    }

    /// Whether the row is structurally equal to the shipped Fan-Paar
    /// GF(2^16) instance, whose arithmetic the Fan-Paar kernels implement.
    #[inline]
    pub(crate) const fn fanpaar16<F: Field>() -> bool {
        matches!(
            const { pinned::instance(F::DESCRIPTOR) },
            Some(Instance::FanPaar16)
        )
    }

    /// A GF(2^16) coefficient resolved into the form this host's backend
    /// wants.
    ///
    /// The variants are not interchangeable representations of the same
    /// cost. `Compact` is two base multiplies; `Tables` is four nibble tables
    /// and ~140 bytes to copy. Choosing between them at *preparation* time is
    /// the point: a GFNI host never pays for tables it will not read, and a
    /// shuffle host builds them once instead of on every call. Every payload
    /// is raw data — no spec or representation type survives here.
    #[derive(Clone, Copy, Debug)]
    pub enum Prepared {
        /// Native byte multiply (GFNI) for the Rijndael tower: a pair of
        /// broadcast words.
        #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
        Compact(TowerCoeff),
        /// Shuffle backends (AVX2, SSSE3) for the Rijndael tower: four nibble
        /// tables.
        #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
        Tables(TowerTables),
        /// Shuffle backends (AVX2, SSSE3) for the Fan-Paar tower: its four
        /// nibble tables over the Fan-Paar byte subfield.
        #[allow(dead_code)]
        Fp(FpTowerTables),
        /// No vector unit: the raw coefficient word.
        Plain(u16),
    }

    impl Prepared {
        /// The raw coefficient word this was built from.
        #[inline]
        #[must_use]
        pub const fn coeff(&self) -> u16 {
            match self {
                Self::Compact(compact) => compact.coeff,
                Self::Tables(tables) => tables.coeff,
                Self::Fp(tables) => tables.coeff.to_raw(),
                Self::Plain(coeff) => *coeff,
            }
        }
    }

    /// Random access to resolved GF(2^16) coefficients for the blocked
    /// scatter, gather, and matrix entries.
    ///
    /// A prepared call holds its coefficients as materialized
    /// [`TowerTables`] values; the dispatch layer's raw-element operations
    /// resolve each element on access, which keeps those one-shot forms
    /// allocation-free without making any kernel body depend on the spec.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) trait Coeffs {
        /// Number of coefficients.
        fn count(&self) -> usize;
        /// The nibble-table form of coefficient `index`: the shuffle and
        /// scalar tails.
        fn resolved(&self, index: usize) -> TowerTables;
        /// The broadcast-pair form of coefficient `index`, derived without
        /// building the nibble tables: the GFNI and AVX-512 blocked routes.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        fn compact(&self, index: usize) -> TowerCoeff;
    }

    /// Resolve one raw tower word into the Rijndael nibble tables.
    ///
    /// Only reached for descriptions structurally equal to the pinned
    /// Rijndael16 presentation, whose arithmetic those tables encode.
    #[inline]
    fn rijndael_tables(raw: u16) -> TowerTables {
        TowerTables::new(Elem::<Rijndael16Field> { raw })
    }

    /// Resolve one raw tower word into the Rijndael broadcast pair.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    #[inline]
    fn rijndael_compact(raw: u16) -> TowerCoeff {
        TowerCoeff::new(Elem::<Rijndael16Field> { raw })
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl Coeffs for [TowerTables] {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }

        #[inline]
        fn resolved(&self, index: usize) -> TowerTables {
            self[index]
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[inline]
        fn compact(&self, index: usize) -> TowerCoeff {
            self[index].compact()
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl Coeffs for alloc::vec::Vec<TowerTables> {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }

        #[inline]
        fn resolved(&self, index: usize) -> TowerTables {
            self[index]
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[inline]
        fn compact(&self, index: usize) -> TowerCoeff {
            self[index].compact()
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<const N: usize> Coeffs for [TowerTables; N] {
        #[inline]
        fn count(&self) -> usize {
            N
        }

        #[inline]
        fn resolved(&self, index: usize) -> TowerTables {
            self[index]
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[inline]
        fn compact(&self, index: usize) -> TowerCoeff {
            self[index].compact()
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Coeffs for alloc::vec::Vec<Elem<F>> {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }

        #[inline]
        fn resolved(&self, index: usize) -> TowerTables {
            rijndael_tables(self[index].to_raw())
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[inline]
        fn compact(&self, index: usize) -> TowerCoeff {
            rijndael_compact(self[index].to_raw())
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>, const N: usize> Coeffs for [Elem<F>; N] {
        #[inline]
        fn count(&self) -> usize {
            N
        }

        #[inline]
        fn resolved(&self, index: usize) -> TowerTables {
            rijndael_tables(self[index].to_raw())
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[inline]
        fn compact(&self, index: usize) -> TowerCoeff {
            rijndael_compact(self[index].to_raw())
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Coeffs for [Elem<F>] {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }

        #[inline]
        fn resolved(&self, index: usize) -> TowerTables {
            rijndael_tables(self[index].to_raw())
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        #[inline]
        fn compact(&self, index: usize) -> TowerCoeff {
            rijndael_compact(self[index].to_raw())
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Matrix<TowerTables> for [(&[Elem<F>], &[u8])] {
        #[inline]
        fn len(&self) -> usize {
            <[(&[Elem<F>], &[u8])]>::len(self)
        }

        #[inline]
        fn coefficient(&self, term: usize, row: usize) -> TowerTables {
            rijndael_tables(self[term].0[row].to_raw())
        }

        #[inline]
        fn source(&self, term: usize) -> &[u8] {
            self[term].1
        }
    }

    /// Raw per-term tower elements as a [`Matrix`] of broadcast pairs: the
    /// GFNI and AVX-512 matrix routes, which read no nibble table.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Matrix<TowerCoeff> for [(&[Elem<F>], &[u8])] {
        #[inline]
        fn len(&self) -> usize {
            <[(&[Elem<F>], &[u8])]>::len(self)
        }

        #[inline]
        fn coefficient(&self, term: usize, row: usize) -> TowerCoeff {
            rijndael_compact(self[term].0[row].to_raw())
        }

        #[inline]
        fn source(&self, term: usize) -> &[u8] {
            self[term].1
        }
    }

    /// Raw flat row-major tower elements as a [`Matrix`], resolved on
    /// access into nibble tables or broadcast pairs.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(private_bounds)]
    pub struct FlatResolved<'a, F: Field<Raw = u16>> {
        values: &'a [Elem<F>],
        nrows: usize,
        sources: &'a [&'a [u8]],
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(private_bounds)]
    impl<F: Field<Raw = u16>> FlatResolved<'_, F> {
        /// Wrap flat row-major coefficients (`terms * nrows` values) with
        /// their per-term sources.
        #[inline]
        #[must_use]
        pub fn new<'a>(
            values: &'a [Elem<F>],
            nrows: usize,
            sources: &'a [&'a [u8]],
        ) -> FlatResolved<'a, F> {
            FlatResolved {
                values,
                nrows,
                sources,
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Matrix<TowerTables> for FlatResolved<'_, F> {
        #[inline]
        fn len(&self) -> usize {
            self.sources.len()
        }

        #[inline]
        fn coefficient(&self, term: usize, row: usize) -> TowerTables {
            rijndael_tables(self.values[term * self.nrows + row].to_raw())
        }

        #[inline]
        fn source(&self, term: usize) -> &[u8] {
            self.sources[term]
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Matrix<TowerCoeff> for FlatResolved<'_, F> {
        #[inline]
        fn len(&self) -> usize {
            self.sources.len()
        }

        #[inline]
        fn coefficient(&self, term: usize, row: usize) -> TowerCoeff {
            rijndael_compact(self.values[term * self.nrows + row].to_raw())
        }

        #[inline]
        fn source(&self, term: usize) -> &[u8] {
            self.sources[term]
        }
    }

    /// Raw flat row-major Fan–Paar tower elements as a [`Matrix`], resolved on
    /// access into AES-basis broadcast pairs for the GFNI and AVX-512 routes.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    struct FpFlatResolved<'a, F: Field<Raw = u16>> {
        values: &'a [Elem<F>],
        nrows: usize,
        sources: &'a [&'a [u8]],
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Matrix<TowerCoeff> for FpFlatResolved<'_, F> {
        #[inline]
        fn len(&self) -> usize {
            self.sources.len()
        }

        #[inline]
        fn coefficient(&self, term: usize, row: usize) -> TowerCoeff {
            x86::fan_paar::gf16::fp_tower_coeff(self.values[term * self.nrows + row].to_raw())
        }

        #[inline]
        fn source(&self, term: usize) -> &[u8] {
            self.sources[term]
        }
    }

    /// Raw per-term Fan–Paar elements as a [`Matrix`] of AES-basis broadcast pairs.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    struct FpSliceTerms<'a, F: Field<Raw = u16>>(&'a [(&'a [Elem<F>], &'a [u8])]);

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    impl<F: Field<Raw = u16>> Matrix<TowerCoeff> for FpSliceTerms<'_, F> {
        #[inline]
        fn len(&self) -> usize {
            self.0.len()
        }

        #[inline]
        fn coefficient(&self, term: usize, row: usize) -> TowerCoeff {
            x86::fan_paar::gf16::fp_tower_coeff(self.0[term].0[row].to_raw())
        }

        #[inline]
        fn source(&self, term: usize) -> &[u8] {
            self.0[term].1
        }
    }

    /// The four nibble tables of a resolved coefficient.
    ///
    /// Deliberately borrowed, not copied: the tail handlers below run on as
    /// little as a single two-byte element.
    #[inline]
    pub(crate) fn factor_tables(tables: &TowerTables) -> [&ScaleTable; 4] {
        [
            &tables.factors[0],
            &tables.factors[1],
            &tables.factors[2],
            &tables.factors[3],
        ]
    }

    /// `dst ^= coeff * src` over interleaved elements, one element at a time.
    ///
    /// The tail handler for the vector kernels.
    pub fn mul_add_scalar(dst: &mut [u8], tables: &TowerTables, src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        if tables.is_zero() {
            return;
        }
        if tables.is_one() {
            scalar::xor(dst, src);
            return;
        }
        let [f0, f1, f2, f3] = factor_tables(tables);
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let (a_lo, a_hi) = ((s[0] & 0x0f) as usize, (s[0] >> 4) as usize);
            let (b_lo, b_hi) = ((s[1] & 0x0f) as usize, (s[1] >> 4) as usize);
            d[0] ^= f0.lo[a_lo] ^ f0.hi[a_hi] ^ f2.lo[b_lo] ^ f2.hi[b_hi];
            d[1] ^= f1.lo[b_lo] ^ f1.hi[b_hi] ^ f3.lo[a_lo] ^ f3.hi[a_hi];
        }
    }

    /// `dst *= coeff` over interleaved elements, one element at a time.
    pub fn mul_assign_scalar(dst: &mut [u8], tables: &TowerTables) {
        if tables.is_one() {
            return;
        }
        if tables.is_zero() {
            dst.fill(0);
            return;
        }
        let [f0, f1, f2, f3] = factor_tables(tables);
        for d in dst.chunks_exact_mut(2) {
            let (a_lo, a_hi) = ((d[0] & 0x0f) as usize, (d[0] >> 4) as usize);
            let (b_lo, b_hi) = ((d[1] & 0x0f) as usize, (d[1] >> 4) as usize);
            d[0] = f0.lo[a_lo] ^ f0.hi[a_hi] ^ f2.lo[b_lo] ^ f2.hi[b_hi];
            d[1] = f1.lo[b_lo] ^ f1.hi[b_hi] ^ f3.lo[a_lo] ^ f3.hi[a_hi];
        }
    }

    /// `dst = coeff * src` over interleaved elements, one element at a time.
    ///
    /// Tail handler for the fused out-of-place vector kernels, mirroring
    /// [`mul_add_scalar`] without the destination read.
    #[allow(dead_code)]
    pub fn mul_into_scalar(dst: &mut [u8], tables: &TowerTables, src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        if tables.is_zero() {
            dst.fill(0);
            return;
        }
        if tables.is_one() {
            dst.copy_from_slice(src);
            return;
        }
        let [f0, f1, f2, f3] = factor_tables(tables);
        for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let (a_lo, a_hi) = ((s[0] & 0x0f) as usize, (s[0] >> 4) as usize);
            let (b_lo, b_hi) = ((s[1] & 0x0f) as usize, (s[1] >> 4) as usize);
            d[0] = f0.lo[a_lo] ^ f0.hi[a_hi] ^ f2.lo[b_lo] ^ f2.hi[b_hi];
            d[1] = f1.lo[b_lo] ^ f1.hi[b_hi] ^ f3.lo[a_lo] ^ f3.hi[a_hi];
        }
    }

    /// Accumulates a Fan-Paar product in full-width little-endian lanes.
    fn fan_paar_mul_add(dst: &mut [u8], coeff: u16, src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        match coeff {
            0 => return,
            1 => return crate::kernel::xor(dst, src),
            _ => {}
        }
        let (dst, _) = dst.as_chunks_mut::<2>();
        let (src, _) = src.as_chunks::<2>();
        for (d, &s) in dst.iter_mut().zip(src) {
            let product = fanpaar16_mul(coeff, u16::from_le_bytes(s));
            *d = (u16::from_le_bytes(*d) ^ product).to_le_bytes();
        }
    }

    /// The AVX2 GF(2^16) gather: one AXPY per source.
    ///
    /// AVX2 has enough width but not enough registers to retain several
    /// four-table coefficient sets, and a gather's coefficients are
    /// one-to-one with sources, so a source's nibble split feeds exactly one
    /// coefficient and blocking has nothing to share.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn gather_axpy_avx2(dst: &mut [u8], coeffs: &(impl Coeffs + ?Sized), srcs: &[&[u8]]) {
        let count = coeffs.count().min(srcs.len());
        for (index, src) in (0..count).zip(srcs) {
            x86::gf16::mul_add_avx2(
                crate::kernel::x86_v3_token(),
                dst,
                &coeffs.resolved(index),
                src,
            );
        }
    }

    /// The AVX2 GF(2^16) matrix: one AXPY per term and row.
    ///
    /// With four nibble tables per coefficient, AVX2's register file holds
    /// too few destination accumulators for a blocked tile to repay itself.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn matrix_axpy_avx2(
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &(impl Matrix<TowerTables> + ?Sized),
    ) {
        for term in 0..terms.len() {
            let src = terms.source(term);
            for (row, r) in rows.chunks_exact_mut(row_len).take(nrows).enumerate() {
                x86::gf16::mul_add_avx2(
                    crate::kernel::x86_v3_token(),
                    r,
                    &terms.coefficient(term, row),
                    src,
                );
            }
        }
    }

    impl<B: BinaryField, const D: usize> StorageDispatch<B, D> for Packed<u16> {
        type Prepared = Prepared;

        #[inline]
        fn backend<F: StorageRow<B, D, Self>>(_proof: RawDispatch) -> Backend {
            if rijndael16::<F>() || fanpaar16::<F>() {
                return tower16_strategy().report();
            }
            Backend::Scalar
        }

        #[inline]
        fn prepare<F: StorageRow<B, D, Self>>(_proof: RawDispatch, coeff: Elem<F>) -> Prepared {
            let raw = coeff.to_raw();
            if rijndael16::<F>() {
                return match tower16_strategy() {
                    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                    Tower16Strategy::Avx512 => Prepared::Compact(rijndael_compact(raw)),
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Gfni => Prepared::Compact(rijndael_compact(raw)),
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Avx2 | Tower16Strategy::Ssse3 => {
                        Prepared::Tables(rijndael_tables(raw))
                    }
                    Tower16Strategy::Scalar => Prepared::Plain(raw),
                };
            }
            if fanpaar16::<F>() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if tower16_strategy() != Tower16Strategy::Scalar {
                    return Prepared::Fp(FpTowerTables::new(Elem::<FanPaar16Field> { raw }));
                }
                return Prepared::Plain(raw);
            }
            Prepared::Plain(raw)
        }

        #[inline]
        fn prepared_coeff<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            prepared: &Prepared,
        ) -> Elem<F> {
            Elem {
                raw: prepared.coeff(),
            }
        }

        #[inline]
        fn add_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
            crate::kernel::bytes::xor_validated(dst, src);
        }

        #[inline]
        fn add_gather_offsets<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            region: &[u8],
            dst: &mut [u8],
            offsets: &[u32],
        ) {
            crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
        }

        #[inline]
        fn add_gather_slices<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            srcs: &[&[u8]],
        ) {
            crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
        }

        #[inline]
        fn sub_gather_slices<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            srcs: &[&[u8]],
        ) {
            crate::kernel::bytes::xor_gather_slices_validated(dst, srcs);
        }

        #[inline]
        fn sub_gather_offsets<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            region: &[u8],
            dst: &mut [u8],
            offsets: &[u32],
        ) {
            crate::kernel::bytes::xor_gather_validated(region, dst, offsets);
        }

        #[inline]
        fn sub_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
            crate::kernel::bytes::xor_validated(dst, src);
        }

        fn mul_add<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            coeff: &Prepared,
            src: &[u8],
        ) {
            match coeff {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Compact(compact) => {
                    #[cfg(feature = "simd512")]
                    if tower16_strategy() == Tower16Strategy::Avx512 && dst.len() >= 64 {
                        // Rows shorter than one 64-byte lane go straight to
                        // the 32-byte kernel `mul_add_avx512` would hand
                        // them to.
                        x86::gf16::mul_add_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            *compact,
                            src,
                        );
                        return;
                    }
                    x86::gf16::mul_add_gfni(crate::kernel::x86_v3_gfni_token(), dst, *compact, src);
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Tables(tables) => match tower16_strategy() {
                    Tower16Strategy::Ssse3 => {
                        x86::gf16::mul_add_ssse3(crate::kernel::x86_v2_token(), dst, tables, src);
                    }
                    _ => x86::gf16::mul_add_avx2(crate::kernel::x86_v3_token(), dst, tables, src),
                },
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Fp(tables) => match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_add_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            tables.coeff.to_raw(),
                            src,
                        );
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_add_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            tables.coeff.to_raw(),
                            src,
                        );
                    }
                    Tower16Strategy::Ssse3 => {
                        x86::fan_paar::gf16::mul_add_ssse3(
                            crate::kernel::x86_v2_token(),
                            dst,
                            tables,
                            src,
                        );
                    }
                    _ => x86::fan_paar::gf16::mul_add_avx2(
                        crate::kernel::x86_v3_token(),
                        dst,
                        tables,
                        src,
                    ),
                },
                other => {
                    let coeff = Elem::<F> { raw: other.coeff() };
                    if rijndael16::<F>() {
                        // Not `scalar::mul_add`: the nibble tables amortize
                        // one resolve over the whole buffer.
                        mul_add_scalar(dst, &rijndael_tables(other.coeff()), src);
                    } else if fanpaar16::<F>() {
                        fan_paar_mul_add(dst, other.coeff(), src);
                    } else {
                        scalar::mul_add::<F>(dst, coeff, src);
                    }
                }
            }
        }

        fn mul_assign<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            coeff: &Prepared,
        ) {
            match coeff {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Compact(compact) => {
                    #[cfg(feature = "simd512")]
                    if tower16_strategy() == Tower16Strategy::Avx512 {
                        x86::gf16::mul_assign_avx512(crate::kernel::x86_v4x_token(), dst, *compact);
                        return;
                    }
                    x86::gf16::mul_assign_gfni(crate::kernel::x86_v3_gfni_token(), dst, *compact);
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Tables(tables) => match tower16_strategy() {
                    Tower16Strategy::Ssse3 => {
                        x86::gf16::mul_assign_ssse3(crate::kernel::x86_v2_token(), dst, tables);
                    }
                    _ => x86::gf16::mul_assign_avx2(crate::kernel::x86_v3_token(), dst, tables),
                },
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Fp(tables) => match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_assign_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            tables.coeff.to_raw(),
                        );
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_assign_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            tables.coeff.to_raw(),
                        );
                    }
                    Tower16Strategy::Ssse3 => {
                        x86::fan_paar::gf16::mul_assign_ssse3(
                            crate::kernel::x86_v2_token(),
                            dst,
                            tables,
                        );
                    }
                    _ => {
                        x86::fan_paar::gf16::mul_assign_avx2(
                            crate::kernel::x86_v3_token(),
                            dst,
                            tables,
                        );
                    }
                },
                other => {
                    let coeff = Elem::<F> { raw: other.coeff() };
                    if rijndael16::<F>() {
                        mul_assign_scalar(dst, &rijndael_tables(other.coeff()));
                    } else {
                        scalar::mul_assign::<F>(dst, coeff);
                    }
                }
            }
        }

        fn mul_into<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            coeff: &Prepared,
            src: &[u8],
        ) {
            match coeff {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Compact(compact) => {
                    #[cfg(feature = "simd512")]
                    if tower16_strategy() == Tower16Strategy::Avx512 {
                        x86::gf16::mul_into_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            *compact,
                            src,
                        );
                        return;
                    }
                    x86::gf16::mul_into_gfni(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        *compact,
                        src,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Tables(tables) => match tower16_strategy() {
                    Tower16Strategy::Ssse3 => {
                        x86::gf16::mul_into_ssse3(crate::kernel::x86_v2_token(), dst, tables, src);
                    }
                    _ => x86::gf16::mul_into_avx2(crate::kernel::x86_v3_token(), dst, tables, src),
                },
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Prepared::Fp(tables) => match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_into_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            tables.coeff.to_raw(),
                            src,
                        );
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_into_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            tables.coeff.to_raw(),
                            src,
                        );
                    }
                    Tower16Strategy::Ssse3 => {
                        x86::fan_paar::gf16::mul_into_ssse3(
                            crate::kernel::x86_v2_token(),
                            dst,
                            tables,
                            src,
                        );
                    }
                    _ => x86::fan_paar::gf16::mul_into_avx2(
                        crate::kernel::x86_v3_token(),
                        dst,
                        tables,
                        src,
                    ),
                },
                // Every other prepared form is a scalar coefficient: copying and
                // scaling in place is one pass either way.
                other => {
                    dst.copy_from_slice(src);
                    F::mul_assign(RawDispatch, dst, other);
                }
            }
        }

        fn mul_add_scatter<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            coeffs: &[Elem<F>],
            src: &[u8],
        ) {
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                    Tower16Strategy::Avx512 => {
                        x86::gf16::mul_add_scatter_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            coeffs,
                            src,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Gfni => {
                        x86::gf16::mul_add_scatter_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            coeffs,
                            src,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Avx2 => x86::gf16::mul_add_scatter_avx2(
                        crate::kernel::x86_v3_token(),
                        rows,
                        row_len,
                        coeffs,
                        src,
                    ),
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Ssse3 => x86::gf16::mul_add_scatter_ssse3(
                        crate::kernel::x86_v2_token(),
                        rows,
                        row_len,
                        coeffs,
                        src,
                    ),
                    // Multi-row shapes keep the nibble tables: they derive them once
                    // per coefficient and then amortize the cheaper byte loop over
                    // every row of the group, which is the trade PMULL loses.
                    // Not `scalar::mul_add_scatter`: that would re-derive a full
                    // Karatsuba multiply per element. `mul_add_scalar` amortizes one
                    // table resolve over each row.
                    _ => {
                        for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
                            mul_add_scalar(row, &rijndael_tables(coeff.to_raw()), src);
                        }
                    }
                }
                return;
            }
            if fanpaar16::<F>() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_add_scatter_avx512(
                            crate::kernel::x86_v4x_token(),
                            rows,
                            row_len,
                            coeffs,
                            src,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_add_scatter_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            coeffs,
                            src,
                        );
                        return;
                    }
                    _ => {}
                }
                for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
                    F::mul_add(RawDispatch, row, &F::prepare(RawDispatch, coeff), src);
                }
                return;
            }
            scalar::mul_add_scatter::<F>(rows, row_len, coeffs, src);
        }

        #[cfg(feature = "alloc")]
        fn mul_add_scatter_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            values: &[Elem<F>],
            coeffs: &[Prepared],
            src: &[u8],
        ) {
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            let _ = values;
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() && tower16_strategy() != Tower16Strategy::Scalar {
                // The element slice resolves against the base bank on
                // access, which is the same work the prepared form holds.
                return F::mul_add_scatter(RawDispatch, rows, row_len, values, src);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        return F::mul_add_scatter(RawDispatch, rows, row_len, values, src);
                    }
                    Tower16Strategy::Gfni => {
                        return F::mul_add_scatter(RawDispatch, rows, row_len, values, src);
                    }
                    _ => {}
                }
            }
            F::mul_add_scatter_with(RawDispatch, rows, row_len, coeffs, src);
        }

        fn mul_add_gather<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            coeffs: &[Elem<F>],
            srcs: &[&[u8]],
        ) {
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                    // Blocked: the four-source group derives its broadcasts once and
                    // keeps them live, so it reads the destination once per group
                    // instead of once per source.
                    Tower16Strategy::Avx512 => {
                        x86::gf16::mul_add_gather_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            coeffs,
                            srcs,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    // As the AVX-512 arm: the four-source group keeps its
                    // broadcasts live.
                    Tower16Strategy::Gfni => {
                        x86::gf16::mul_add_gather_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            coeffs,
                            srcs,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Avx2 => gather_axpy_avx2(dst, coeffs, srcs),
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Ssse3 => x86::gf16::mul_add_gather_ssse3(
                        crate::kernel::x86_v2_token(),
                        dst,
                        coeffs,
                        srcs,
                    ),
                    // See `mul_add_scatter`: one table resolve per term beats the
                    // generic oracle's per-element multiply.
                    _ => {
                        for (&coeff, &src) in coeffs.iter().zip(srcs) {
                            mul_add_scalar(dst, &rijndael_tables(coeff.to_raw()), src);
                        }
                    }
                }
                return;
            }
            if fanpaar16::<F>() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_add_gather_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            coeffs,
                            srcs,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_add_gather_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            coeffs,
                            srcs,
                        );
                        return;
                    }
                    _ => {}
                }
                for (&coeff, &src) in coeffs.iter().zip(srcs) {
                    F::mul_add(RawDispatch, dst, &F::prepare(RawDispatch, coeff), src);
                }
                return;
            }
            scalar::mul_add_gather::<F>(dst, coeffs, srcs);
        }

        fn mul_into_gather<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            coeffs: &[Elem<F>],
            srcs: &[&[u8]],
        ) {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_into_gather_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            coeffs,
                            srcs,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_into_gather_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            coeffs,
                            srcs,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            crate::kernel::fallback::mul_into_gather::<F>(dst, coeffs, srcs);
        }

        #[cfg(feature = "alloc")]
        fn mul_into_gather_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            values: &[Elem<F>],
            coeffs: &[Prepared],
            srcs: &[&[u8]],
        ) {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::fan_paar::gf16::mul_into_gather_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            values,
                            srcs,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        x86::fan_paar::gf16::mul_into_gather_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            values,
                            srcs,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            crate::kernel::fallback::mul_into_gather_plan::<F>(dst, values, coeffs, srcs);
        }

        #[cfg(feature = "alloc")]
        fn mul_add_gather_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            values: &[Elem<F>],
            coeffs: &[Prepared],
            srcs: &[&[u8]],
        ) {
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            let _ = values;
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                    Tower16Strategy::Avx512 => {
                        return F::mul_add_gather(RawDispatch, dst, values, srcs);
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Gfni | Tower16Strategy::Avx2 => {
                        return F::mul_add_gather(RawDispatch, dst, values, srcs);
                    }
                    Tower16Strategy::Ssse3 => {
                        return x86::gf16::mul_add_gather_ssse3(
                            crate::kernel::x86_v2_token(),
                            dst,
                            values,
                            srcs,
                        );
                    }
                    _ => {}
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        return F::mul_add_gather(RawDispatch, dst, values, srcs);
                    }
                    Tower16Strategy::Gfni => {
                        return F::mul_add_gather(RawDispatch, dst, values, srcs);
                    }
                    _ => {}
                }
            }
            F::mul_add_gather_with(RawDispatch, dst, coeffs, srcs);
        }

        fn mul_add_matrix<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            terms: &[(&[Elem<F>], &[u8])],
        ) {
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                    Tower16Strategy::Avx512 => x86::gf16::mul_add_matrix_avx512(
                        crate::kernel::x86_v4x_token(),
                        rows,
                        row_len,
                        nrows,
                        terms,
                    ),
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Gfni => {
                        x86::gf16::mul_add_matrix_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            terms,
                        );
                    }
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Avx2 => matrix_axpy_avx2(rows, row_len, nrows, terms),
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    Tower16Strategy::Ssse3 => x86::gf16::mul_add_matrix_ssse3(
                        crate::kernel::x86_v2_token(),
                        rows,
                        row_len,
                        nrows,
                        terms,
                    ),
                    // See `mul_add_scatter`: one table resolve per (term, row) beats
                    // the generic oracle's per-element multiply.
                    _ => {
                        for &(coeffs, src) in terms {
                            let blocks = rows.chunks_exact_mut(row_len).take(nrows);
                            for (row, &coeff) in blocks.zip(coeffs) {
                                mul_add_scalar(row, &rijndael_tables(coeff.to_raw()), src);
                            }
                        }
                    }
                }
                return;
            }
            if fanpaar16::<F>() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let wrapped = FpSliceTerms(terms);
                        x86::fan_paar::gf16::mul_add_matrix_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            rows,
                            row_len,
                            nrows,
                            &wrapped,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let wrapped = FpSliceTerms(terms);
                        x86::fan_paar::gf16::mul_add_matrix_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            &wrapped,
                        );
                        return;
                    }
                    _ => {}
                }
                for &(coeffs, src) in terms {
                    for (row, &coeff) in rows.chunks_exact_mut(row_len).take(nrows).zip(coeffs) {
                        F::mul_add(RawDispatch, row, &F::prepare(RawDispatch, coeff), src);
                    }
                }
                return;
            }
            scalar::mul_add_matrix::<F>(rows, row_len, nrows, terms);
        }

        #[cfg(feature = "alloc")]
        fn mul_add_matrix_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            values: &[Elem<F>],
            coeffs: &[Prepared],
            srcs: &[&[u8]],
        ) {
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                let _ = (values, coeffs, srcs);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_add_matrix_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_add_matrix_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Ssse3 => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_add_matrix_ssse3_with(
                            crate::kernel::x86_v2_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_add_matrix_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_add_matrix_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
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
                    F::mul_add(RawDispatch, row, coeff, src);
                }
            }
        }

        #[cfg(feature = "alloc")]
        fn mul_into_matrix_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            values: &[Elem<F>],
            coeffs: &[Prepared],
            srcs: &[&[u8]],
        ) {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_into_matrix_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_into_matrix_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_into_matrix_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_into_matrix_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            rows,
                            row_len,
                            nrows,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            crate::kernel::fallback::mul_into_matrix_plan::<F>(
                rows, row_len, nrows, values, coeffs, srcs,
            );
        }

        #[cfg(feature = "alloc")]
        fn mul_add_matrix_rows_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dsts: &mut [&mut [u8]],
            values: &[Elem<F>],
            coeffs: &[Prepared],
            srcs: &[&[u8]],
        ) {
            let nrows = dsts.len();
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_add_matrix_rows_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_add_matrix_rows_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_add_matrix_rows_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_add_matrix_rows_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            let _ = values;
            for (term, &src) in srcs.iter().enumerate() {
                let start = term * nrows;
                for (row, dst) in dsts.iter_mut().enumerate() {
                    F::mul_add(RawDispatch, dst, &coeffs[start + row], src);
                }
            }
        }

        #[cfg(feature = "alloc")]
        fn mul_into_matrix_rows_plan<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dsts: &mut [&mut [u8]],
            values: &[Elem<F>],
            coeffs: &[Prepared],
            srcs: &[&[u8]],
        ) {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() {
                let nrows = dsts.len();
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_into_matrix_rows_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FlatResolved::<F>::new(values, nrows, srcs);
                        x86::gf16::mul_into_matrix_rows_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if fanpaar16::<F>() {
                let nrows = dsts.len();
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_into_matrix_rows_avx512_with(
                            crate::kernel::x86_v4x_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        let terms = FpFlatResolved {
                            values,
                            nrows,
                            sources: srcs,
                        };
                        x86::fan_paar::gf16::mul_into_matrix_rows_gfni_with(
                            crate::kernel::x86_v3_gfni_token(),
                            dsts,
                            &terms,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
            Self::mul_add_matrix_rows_plan::<F>(RawDispatch, dsts, values, coeffs, srcs);
        }

        // One dispatch body over every backend arm; the split keeps the
        // tier routing readable in one place.
        #[allow(clippy::too_many_lines)]
        fn mul_elementwise<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            a: &[u8],
            b: &[u8],
        ) {
            // The vector bodies below fold the relation's linear term into
            // the Karatsuba cross sum, which holds only for the Rijndael
            // relation (`c1 = 1`); every other row runs the portable
            // scalar path.
            if !rijndael16::<F>() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if fanpaar16::<F>() {
                    match tower16_strategy() {
                        #[cfg(feature = "simd512")]
                        Tower16Strategy::Avx512 => {
                            x86::fan_paar::gf16::mul_elementwise_avx512(
                                crate::kernel::x86_v4x_token(),
                                dst,
                                a,
                                b,
                            );
                            return;
                        }
                        Tower16Strategy::Gfni => {
                            x86::fan_paar::gf16::mul_elementwise_gfni(
                                crate::kernel::x86_v3_gfni_token(),
                                dst,
                                a,
                                b,
                            );
                            return;
                        }
                        _ => {}
                    }
                }
                return scalar::mul_elementwise::<F>(dst, a, b);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let b_raw = RIJNDAEL16_B;
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let reduction = <Polynomial<AES> as ByteReprData>::REDUCTION_LOW;
            match tower16_strategy() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Tower16Strategy::Avx512 => {
                    x86::gf16::mul_elementwise_avx512(
                        crate::kernel::x86_v4x_token(),
                        dst,
                        a,
                        b,
                        b_raw,
                        reduction,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Gfni => {
                    x86::gf16::mul_elementwise_gfni(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        a,
                        b,
                        b_raw,
                        reduction,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Avx2 => {
                    x86::gf16::mul_elementwise_avx2(
                        crate::kernel::x86_v3_token(),
                        dst,
                        a,
                        b,
                        &AES_BANK[RIJNDAEL16_B as usize],
                        reduction,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Ssse3 => {
                    x86::gf16::mul_elementwise_ssse3(
                        crate::kernel::x86_v2_token(),
                        dst,
                        a,
                        b,
                        &AES_BANK[RIJNDAEL16_B as usize],
                        reduction,
                    );
                }
                _ => scalar::mul_elementwise::<F>(dst, a, b),
            }
        }

        fn mul_elementwise_assign<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            src: &[u8],
        ) {
            // As `mul_elementwise`: the vector assign formulas hold only
            // for the Rijndael relation; the other tiers take the scalar
            // default.
            if !rijndael16::<F>() {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if fanpaar16::<F>() {
                    match tower16_strategy() {
                        #[cfg(feature = "simd512")]
                        Tower16Strategy::Avx512 => {
                            x86::fan_paar::gf16::mul_elementwise_assign_avx512(
                                crate::kernel::x86_v4x_token(),
                                dst,
                                src,
                            );
                            return;
                        }
                        Tower16Strategy::Gfni => {
                            x86::fan_paar::gf16::mul_elementwise_assign_gfni(
                                crate::kernel::x86_v3_gfni_token(),
                                dst,
                                src,
                            );
                            return;
                        }
                        _ => {}
                    }
                }
                return scalar::mul_elementwise_assign::<F>(dst, src);
            }
            // The vector assign kernels are x86-only; the other tiers take
            // the scalar default.
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let b_raw = RIJNDAEL16_B;
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let reduction = <Polynomial<AES> as ByteReprData>::REDUCTION_LOW;
            match tower16_strategy() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Tower16Strategy::Avx512 => {
                    x86::gf16::mul_elementwise_assign_avx512(
                        crate::kernel::x86_v4x_token(),
                        dst,
                        src,
                        b_raw,
                        reduction,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Gfni => {
                    x86::gf16::mul_elementwise_assign_gfni(
                        crate::kernel::x86_v3_gfni_token(),
                        dst,
                        src,
                        b_raw,
                        reduction,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Avx2 => {
                    x86::gf16::mul_elementwise_assign_avx2(
                        crate::kernel::x86_v3_token(),
                        dst,
                        src,
                        &AES_BANK[RIJNDAEL16_B as usize],
                        reduction,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Ssse3 => {
                    x86::gf16::mul_elementwise_assign_ssse3(
                        crate::kernel::x86_v2_token(),
                        dst,
                        src,
                        &AES_BANK[RIJNDAEL16_B as usize],
                        reduction,
                    );
                }
                _ => scalar::mul_elementwise_assign::<F>(dst, src),
            }
        }

        fn horner_lanes_into<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            dst: &mut [u8],
            points: &[u8],
            coeffs: &[u8],
        ) {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if rijndael16::<F>() {
                match tower16_strategy() {
                    #[cfg(feature = "simd512")]
                    Tower16Strategy::Avx512 => {
                        x86::gf16::horner_lanes_avx512(
                            crate::kernel::x86_v4x_token(),
                            dst,
                            points,
                            coeffs,
                            RIJNDAEL16_B,
                        );
                        return;
                    }
                    Tower16Strategy::Gfni => {
                        x86::gf16::horner_lanes_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            dst,
                            points,
                            coeffs,
                            RIJNDAEL16_B,
                        );
                        return;
                    }
                    _ => {}
                }
            }
            let count = coeffs.len() / F::BYTES;
            if count == 0 {
                dst.fill(0);
                return;
            }
            let lead = F::decode(&coeffs[(count - 1) * F::BYTES..]);
            dst.fill(0);
            Self::add_assign_scalar::<F>(RawDispatch, dst, &Self::prepare::<F>(RawDispatch, lead));
            for index in (0..count - 1).rev() {
                let value = F::decode(&coeffs[index * F::BYTES..(index + 1) * F::BYTES]);
                Self::mul_elementwise_assign::<F>(RawDispatch, dst, points);
                Self::add_assign_scalar::<F>(
                    RawDispatch,
                    dst,
                    &Self::prepare::<F>(RawDispatch, value),
                );
            }
        }

        fn dot_product<F: StorageRow<B, D, Self>>(
            _proof: RawDispatch,
            a: &[u8],
            b: &[u8],
        ) -> Elem<F> {
            if !rijndael16::<F>() {
                return scalar::dot_product::<F>(a, b);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let b_raw = RIJNDAEL16_B;
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let reduction = <Polynomial<AES> as ByteReprData>::REDUCTION_LOW;
            match tower16_strategy() {
                #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
                Tower16Strategy::Avx512 => {
                    return Elem {
                        raw: x86::gf16::dot_product_avx512(
                            crate::kernel::x86_v4x_token(),
                            a,
                            b,
                            b_raw,
                            reduction,
                        ),
                    };
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Gfni => {
                    return Elem {
                        raw: x86::gf16::dot_product_gfni(
                            crate::kernel::x86_v3_gfni_token(),
                            a,
                            b,
                            b_raw,
                            reduction,
                        ),
                    };
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Avx2 => {
                    return Elem {
                        raw: x86::gf16::dot_product_avx2(
                            crate::kernel::x86_v3_token(),
                            a,
                            b,
                            &AES_BANK[RIJNDAEL16_B as usize],
                            reduction,
                        ),
                    };
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Tower16Strategy::Ssse3 => {
                    return Elem {
                        raw: x86::gf16::dot_product_ssse3(
                            crate::kernel::x86_v2_token(),
                            a,
                            b,
                            &AES_BANK[RIJNDAEL16_B as usize],
                            reduction,
                        ),
                    };
                }
                _ => {}
            }
            scalar::dot_product::<F>(a, b)
        }

        fallback_entries!(
            storage: add_assign_rows, sub_assign_rows, sub_into, mul_into_scatter,
            mul_add_scatter_with, mul_add_gather_with,
            mul_into_gather_with, mul_into_matrix,
            mul_add_matrix_at, mul_add_matrix_at_rows, mul_add_matrix_at_plan,
            mul_into_matrix_at, mul_into_matrix_at_plan, add_assign_scalar,
            sub_assign_scalar, is_zero, is_equal, canonicalize_assign,
            butterfly_dit_stage, butterfly_dit_stage_with,
        );
    }
}

pub mod gf32 {
    //! GF(2^32) kernel dispatch for every `Packed<u32>` extension row.
    //!
    //! On GFNI x86 the Rijndael instance's multiply is the level-2 tower
    //! identity of the GF(2^16) dispatch: two GF(2^16) lane multiplies
    //! under a period-2 coefficient, each itself two byte-wide multiplies —
    //! four `GF2P8MULB` per 32-byte lane. The Fan-Paar instance runs its
    //! AVX2 lane scales. Everywhere else, and for every other row, the
    //! portable scalar kernel applies.

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::field::binary::tower::{FanPaar32Field, Rijndael32Field};
    use crate::field::dispatch::RawDispatch;
    use crate::field::extension::Packed;
    use crate::field::extension::pinned::{self, Instance};
    use crate::field::extension::storage::{StorageDispatch, StorageRow};
    use crate::field::{BinaryField, Elem, Field};
    use crate::kernel::{Backend, scalar};

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::kernel::x86;

    /// Whether the row is structurally equal to the shipped Rijndael32
    /// instance.
    ///
    /// The body evaluates at compile time; see [`super::gf16::rijndael16`].
    #[inline]
    pub(crate) const fn rijndael32<F: Field>() -> bool {
        matches!(
            const { pinned::instance(F::DESCRIPTOR) },
            Some(Instance::Rijndael32)
        )
    }

    /// Whether the row is structurally equal to the shipped Fan-Paar
    /// GF(2^32) instance.
    #[inline]
    pub(crate) const fn fanpaar32<F: Field>() -> bool {
        matches!(
            const { pinned::instance(F::DESCRIPTOR) },
            Some(Instance::FanPaar32)
        )
    }

    /// A GF(2^32) coefficient resolved into the form this host's backend
    /// wants.
    ///
    /// `Compact` carries the four 4-byte GFNI broadcast tiles, derived once
    /// in coefficient preparation, so a prepared [`crate::ops::Coeff`] or
    /// [`crate::ops::CoeffVec`] reuses them across the whole buffer. `Fp`
    /// carries the raw word for the Fan-Paar AVX2 lane scales. `Plain`
    /// hands the element to the portable scalar kernel.
    #[derive(Clone, Copy, Debug)]
    pub enum Prepared {
        /// GFNI: the four 4-byte broadcast tiles, plus the raw word for the
        /// scalar tail.
        #[allow(dead_code)]
        Compact {
            /// The GF(2^32) coefficient's raw word, for the portable tail.
            coeff: u32,
            /// The tiles from [`crate::kernel::tables::gf32_tiles`].
            tiles: [u32; 4],
        },
        /// AVX-512: the four 4-byte broadcast tiles, plus the raw word for
        /// the scalar tail.
        #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
        #[allow(dead_code)]
        Compact512 {
            /// The GF(2^32) coefficient's raw word, for the portable tail.
            coeff: u32,
            /// The tiles from [`crate::kernel::tables::gf32_tiles`].
            tiles: [u32; 4],
        },
        /// AVX2 Fan-Paar lane scales: the raw word.
        #[allow(dead_code)]
        Fp(u32),
        /// No vector backend: the raw word, for the portable scalar kernel.
        Plain(u32),
    }

    impl Prepared {
        /// The raw coefficient word this was built from.
        #[inline]
        #[must_use]
        pub const fn coeff(&self) -> u32 {
            match self {
                #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
                Self::Compact512 { coeff, .. } => *coeff,
                Self::Compact { coeff, .. } | Self::Fp(coeff) | Self::Plain(coeff) => *coeff,
            }
        }
    }

    wide_tower_dispatch!(
        rijndael32,
        fanpaar32,
        Packed<u32>,
        Rijndael32Field,
        FanPaar32Field,
        gf32,
        gf32_tiles,
        mul_add_avx2,
        mul_assign_avx2,
        mul_into_avx2,
    );
}

pub mod gf64 {
    //! GF(2^64) kernel dispatch for every `Packed<u64>` extension row.
    //!
    //! On GFNI x86 the Rijndael instance's multiply is the level-3 tower
    //! identity — two GF(2^32) lane multiplies under a period-2
    //! coefficient, each itself the four-`GF2P8MULB`
    //! [`crate::kernel::tower::gf32`] scale, so eight `GF2P8MULB` per 32-byte
    //! lane. The Fan-Paar instance runs its AVX2 lane scales. Everywhere
    //! else, and for every other row, the portable scalar kernel applies.

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::field::binary::tower::{FanPaar64Field, Rijndael64Field};
    use crate::field::dispatch::RawDispatch;
    use crate::field::extension::Packed;
    use crate::field::extension::pinned::{self, Instance};
    use crate::field::extension::storage::{StorageDispatch, StorageRow};
    use crate::field::{BinaryField, Elem, Field};
    use crate::kernel::{Backend, scalar};

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::kernel::x86;

    /// Whether the row is structurally equal to the shipped Rijndael64
    /// instance.
    ///
    /// The body evaluates at compile time; see [`super::gf16::rijndael16`].
    #[inline]
    pub(crate) const fn rijndael64<F: Field>() -> bool {
        matches!(
            const { pinned::instance(F::DESCRIPTOR) },
            Some(Instance::Rijndael64)
        )
    }

    /// Whether the row is structurally equal to the shipped Fan-Paar
    /// GF(2^64) instance.
    #[inline]
    pub(crate) const fn fanpaar64<F: Field>() -> bool {
        matches!(
            const { pinned::instance(F::DESCRIPTOR) },
            Some(Instance::FanPaar64)
        )
    }

    /// A GF(2^64) coefficient resolved into the form this host's backend
    /// wants.
    ///
    /// `Compact` carries the eight 8-byte GFNI broadcast tiles, `Fp` the
    /// raw word for the Fan-Paar AVX2 lane scales, and `Plain` the raw word
    /// for the portable scalar kernel.
    #[derive(Clone, Copy, Debug)]
    pub enum Prepared {
        /// GFNI: the eight 8-byte broadcast tiles, plus the raw word for
        /// the scalar tail.
        #[allow(dead_code)]
        Compact {
            /// The GF(2^64) coefficient's raw word, for the portable tail.
            coeff: u64,
            /// The tiles from [`crate::kernel::tables::gf64_tiles`].
            tiles: [u64; 8],
        },
        /// AVX-512: the eight 8-byte broadcast tiles, plus the raw word for
        /// the scalar tail.
        #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
        #[allow(dead_code)]
        Compact512 {
            /// The GF(2^64) coefficient's raw word, for the portable tail.
            coeff: u64,
            /// The tiles from [`crate::kernel::tables::gf64_tiles`].
            tiles: [u64; 8],
        },
        /// AVX2 Fan-Paar lane scales: the raw word.
        #[allow(dead_code)]
        Fp(u64),
        /// No vector backend: the raw word, for the portable scalar kernel.
        Plain(u64),
    }

    impl Prepared {
        /// The raw coefficient word this was built from.
        #[inline]
        #[must_use]
        pub const fn coeff(&self) -> u64 {
            match self {
                #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
                Self::Compact512 { coeff, .. } => *coeff,
                Self::Compact { coeff, .. } | Self::Fp(coeff) | Self::Plain(coeff) => *coeff,
            }
        }
    }

    wide_tower_dispatch!(
        rijndael64,
        fanpaar64,
        Packed<u64>,
        Rijndael64Field,
        FanPaar64Field,
        gf64,
        gf64_tiles,
        mul_add_avx2,
        mul_assign_avx2,
        mul_into_avx2,
    );
}
