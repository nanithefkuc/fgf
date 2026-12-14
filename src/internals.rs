//! Feature-gated unstable implementation details with no compatibility promise.
//!
//! Paths, types, signatures, and behavior may change or disappear in any release.

#[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
mod butterfly_avx512;

/// Direct kernel primitives, architecture ISA entries, tables, and backend proofs.
pub mod kernel {
    #[cfg(target_arch = "aarch64")]
    pub use crate::kernel::aarch64;
    pub use crate::kernel::bytes::xor;
    #[cfg(target_arch = "x86_64")]
    pub use crate::kernel::x86_64;
    pub use simdispatch::ParseBackendError;

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    pub use archmage::{NeonAesToken, NeonToken, SimdToken};
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub use archmage::{SimdToken, X64V1Token, X64V2Token, X64V3GfniCryptoToken, X64V3Token};
    #[cfg(all(feature = "simd", feature = "simd512", target_arch = "x86_64"))]
    pub use archmage::{X64V4Token, X64V4xToken};
    #[cfg(all(feature = "sve2", target_arch = "aarch64", target_endian = "little"))]
    pub use simdispatch::arch::aarch64::{Sve2AesToken, Sve2Token, SveToken};

    /// Returns the cached `aarch64` capability-token proof for this process.
    #[cfg(target_arch = "aarch64")]
    #[must_use]
    #[inline]
    pub fn proof() -> crate::kernel::aarch64::Proof {
        crate::kernel::proof()
    }

    /// Returns the cached `x86_64` capability-token proof for this process.
    #[cfg(target_arch = "x86_64")]
    #[must_use]
    #[inline]
    pub fn proof() -> crate::kernel::x86_64::Proof {
        crate::kernel::proof()
    }

    /// Precomputed table and tile builders consumed by direct kernel entries.
    pub mod tables {
        pub use crate::kernel::tables::{
            FpScaleTable, FpTowerTables, Isomorphism, NibbleFactors, NibbleTable, ScaleTable,
            TowerCoeff, TowerTables, fp_scale_table_entry, gf32_tiles_raw, gf64_tiles_raw,
            isomorphism_to_aes_poly,
        };
    }

    /// Zero-copy matrix and scattered-row offset traits for direct kernel entries.
    pub mod matrix_provider {
        pub use crate::kernel::matrix_provider::{FlatMatrix, Matrix, RowOffsets};
    }

    /// Direction selector for single-pair direct butterfly kernel entries.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum ButterflyDir {
        /// Multiplicative decimation-in-time: `(a + w*b, a - w*b)`.
        Dit,
        /// Multiplicative decimation-in-frequency: `(a + b, w*(a - b))`.
        Dif,
        /// Characteristic-two additive forward: `u = a + w*b; v = u + b`.
        AdditiveForward,
        /// Characteristic-two additive inverse: `b = u + v; a = u + w*(u + v)`.
        AdditiveInverse,
    }

    impl From<ButterflyDir> for crate::field::dispatch::ButterflyDir {
        #[inline]
        fn from(dir: ButterflyDir) -> Self {
            match dir {
                ButterflyDir::Dit => Self::Dit,
                ButterflyDir::Dif => Self::Dif,
                ButterflyDir::AdditiveForward => Self::AdditiveForward,
                ButterflyDir::AdditiveInverse => Self::AdditiveInverse,
            }
        }
    }

    /// Direction selector for row-batched radix-2 butterfly kernel entries.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Radix2Dir {
        /// Decimation-in-time stage.
        Dit,
        /// Decimation-in-frequency stage.
        Dif,
    }

    impl From<Radix2Dir> for crate::field::dispatch::Radix2Dir {
        #[inline]
        fn from(dir: Radix2Dir) -> Self {
            match dir {
                Radix2Dir::Dit => Self::Dit,
                Radix2Dir::Dif => Self::Dif,
            }
        }
    }

    /// Direct token-bearing butterfly entries for `x86_64` verification and benchmarks.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub mod butterfly {
        use super::{ButterflyDir, Radix2Dir, tables};
        use crate::binary::{FanPaar32, FanPaar64, Rijndael32, Rijndael64};
        use crate::field::Elem;
        use crate::kernel::x86_64::{
            fan_paar, gf8, gf16, gf32, gf64, goldilocks, mersenne31, quad_mersenne31, residue,
        };

        #[cfg(feature = "simd512")]
        pub use crate::internals::butterfly_avx512::{
            gf8_assign_avx512, gf8_rows_avx512, gf16_assign_avx512, gf16_rows_avx512,
            goldilocks_assign_avx512, goldilocks_rows_avx512, mersenne31_assign_avx512,
            mersenne31_rows_avx512, quad_mersenne31_assign_avx512, quad_mersenne31_rows_avx512,
            residue_u8_assign_avx512, residue_u8_rows_avx512, residue_u32_assign_avx512,
            residue_u32_rows_avx512, residue_u64_assign_avx512, residue_u64_rows_avx512,
        };

        /// Direct Mersenne31 SSE4.2 single-pair butterfly.
        #[inline]
        pub fn mersenne31_assign_sse42(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u32,
        ) {
            mersenne31::butterfly_assign_sse42(token, low, high, dir.into(), twiddle);
        }

        /// Direct Mersenne31 SSE4.2 batched radix-2 butterfly.
        #[inline]
        pub fn mersenne31_rows_sse42(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u32,
        ) {
            mersenne31::butterfly_rows_assign_sse42(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Mersenne31 AVX2 single-pair butterfly.
        #[inline]
        pub fn mersenne31_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u32,
        ) {
            mersenne31::butterfly_assign_avx2(token, low, high, dir.into(), twiddle);
        }

        /// Direct Mersenne31 AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn mersenne31_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u32,
        ) {
            mersenne31::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Goldilocks SSE4.2 single-pair butterfly.
        #[inline]
        pub fn goldilocks_assign_sse42(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u64,
        ) {
            goldilocks::butterfly_assign_sse42(token, low, high, dir.into(), twiddle);
        }

        /// Direct Goldilocks SSE4.2 batched radix-2 butterfly.
        #[inline]
        pub fn goldilocks_rows_sse42(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
        ) {
            goldilocks::butterfly_rows_assign_sse42(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Goldilocks AVX2 single-pair butterfly.
        #[inline]
        pub fn goldilocks_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u64,
        ) {
            goldilocks::butterfly_assign_avx2(token, low, high, dir.into(), twiddle);
        }

        /// Direct Goldilocks AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn goldilocks_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
        ) {
            goldilocks::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `QuadMersenne31` SSE4.2 single-pair butterfly.
        #[inline]
        pub fn quad_mersenne31_assign_sse42(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: [u32; 2],
        ) {
            quad_mersenne31::butterfly_assign_sse42(token, low, high, dir.into(), twiddle);
        }

        /// Direct `QuadMersenne31` SSE4.2 batched radix-2 butterfly.
        #[inline]
        pub fn quad_mersenne31_rows_sse42(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> [u32; 2],
        ) {
            quad_mersenne31::butterfly_rows_assign_sse42(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `QuadMersenne31` AVX2 single-pair butterfly.
        #[inline]
        pub fn quad_mersenne31_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: [u32; 2],
        ) {
            quad_mersenne31::butterfly_assign_avx2(token, low, high, dir.into(), twiddle);
        }

        /// Direct `QuadMersenne31` AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn quad_mersenne31_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> [u32; 2],
        ) {
            quad_mersenne31::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct 8-bit residue AVX2 single-pair butterfly (`p <= 127`).
        #[inline]
        pub fn residue_u8_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            c: u8,
            p: u8,
        ) {
            residue::avx2::single::u8::butterfly_assign_avx2(token, low, high, dir.into(), c, p);
        }

        /// Direct 8-bit residue AVX2 batched radix-2 butterfly (`p <= 127`).
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub fn residue_u8_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u8,
            p: u8,
        ) {
            residue::avx2::single::u8::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
                p,
            );
        }

        /// Direct 32-bit residue AVX2 single-pair butterfly (Shoup pair `(c, q)`).
        #[inline]
        pub fn residue_u32_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            c: u32,
            q: u32,
            p: u32,
        ) {
            residue::avx2::single::u32::butterfly_assign_avx2(
                token,
                low,
                high,
                dir.into(),
                c,
                q,
                p,
            );
        }

        /// Direct 32-bit residue AVX2 batched radix-2 butterfly (packed Shoup words).
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub fn residue_u32_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
            p: u32,
        ) {
            residue::avx2::single::u32::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
                p,
            );
        }

        /// Direct 64-bit odd-modulus residue AVX2 single-pair butterfly (`c_mont = c * 2^64 mod p`).
        #[inline]
        pub fn residue_u64_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            c_mont: u64,
            p: u64,
        ) {
            residue::avx2::single::u64::butterfly_assign_avx2(
                token,
                low,
                high,
                dir.into(),
                c_mont,
                p,
            );
        }

        /// Direct 64-bit odd-modulus residue AVX2 batched radix-2 butterfly.
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub fn residue_u64_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
            p: u64,
        ) {
            residue::avx2::single::u64::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
                p,
            );
        }

        /// Direct GF(2^8) SSSE3 single-pair butterfly.
        #[inline]
        pub fn gf8_assign_ssse3(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            table: &impl tables::NibbleTable,
        ) {
            gf8::butterfly_assign_ssse3(token, low, high, dir.into(), table);
        }

        /// Direct GF(2^8) SSSE3 batched radix-2 butterfly.
        #[inline]
        pub fn gf8_rows_ssse3<T: tables::NibbleTable>(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> T,
        ) {
            gf8::butterfly_rows_assign_ssse3(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct GF(2^8) AVX2 single-pair butterfly.
        #[inline]
        pub fn gf8_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            table: &impl tables::NibbleTable,
        ) {
            gf8::butterfly_assign_avx2(token, low, high, dir.into(), table);
        }

        /// Direct GF(2^8) AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn gf8_rows_avx2<T: tables::NibbleTable>(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> T,
        ) {
            gf8::butterfly_rows_assign_avx2(token, low, high, row_len, n_rows, dir.into(), twiddle);
        }

        /// Direct GF(2^8) GFNI single-pair butterfly.
        #[inline]
        pub fn gf8_assign_gfni<const NATIVE: bool>(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: gf8::Prepared,
        ) {
            gf8::butterfly_assign_gfni::<NATIVE>(token, low, high, dir.into(), coeff);
        }

        /// Direct GF(2^8) GFNI batched radix-2 butterfly.
        #[inline]
        pub fn gf8_rows_gfni<const NATIVE: bool>(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> gf8::Prepared,
        ) {
            gf8::butterfly_rows_assign_gfni::<NATIVE>(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael16` SSSE3 single-pair butterfly.
        #[inline]
        pub fn gf16_assign_ssse3(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            tables: &tables::TowerTables,
        ) {
            gf16::butterfly_assign_ssse3(token, low, high, dir.into(), tables);
        }

        /// Direct `Rijndael16` SSSE3 batched radix-2 butterfly.
        #[inline]
        pub fn gf16_rows_ssse3(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> tables::TowerTables,
        ) {
            gf16::butterfly_rows_assign_ssse3(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael16` AVX2 single-pair butterfly.
        #[inline]
        pub fn gf16_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            tables: &tables::TowerTables,
        ) {
            gf16::butterfly_assign_avx2(token, low, high, dir.into(), tables);
        }

        /// Direct `Rijndael16` AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn gf16_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> tables::TowerTables,
        ) {
            gf16::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael16` GFNI single-pair butterfly.
        #[inline]
        pub fn gf16_assign_gfni(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: tables::TowerCoeff,
        ) {
            gf16::butterfly_assign_gfni(token, low, high, dir.into(), coeff);
        }

        /// Direct `Rijndael16` GFNI batched radix-2 butterfly.
        #[inline]
        pub fn gf16_rows_gfni(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> tables::TowerCoeff,
        ) {
            gf16::butterfly_rows_assign_gfni(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael32` GFNI single-pair butterfly.
        #[inline]
        pub fn gf32_assign_gfni(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<Rijndael32>,
            tiles: [u32; 4],
        ) {
            gf32::butterfly_assign_gfni(token, low, high, dir.into(), coeff, tiles);
        }

        /// Direct `Rijndael32` GFNI batched radix-2 butterfly.
        #[inline]
        pub fn gf32_rows_gfni(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<Rijndael32>,
        ) {
            gf32::butterfly_rows_assign_gfni(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael64` GFNI single-pair butterfly.
        #[inline]
        pub fn gf64_assign_gfni(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<Rijndael64>,
            tiles: [u64; 8],
        ) {
            gf64::butterfly_assign_gfni(token, low, high, dir.into(), coeff, tiles);
        }

        /// Direct `Rijndael64` GFNI batched radix-2 butterfly.
        #[inline]
        pub fn gf64_rows_gfni(
            token: archmage::X64V3GfniCryptoToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<Rijndael64>,
        ) {
            gf64::butterfly_rows_assign_gfni(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar16` SSSE3 single-pair butterfly.
        #[inline]
        pub fn fan_paar16_assign_ssse3(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            tables: &tables::FpTowerTables,
        ) {
            fan_paar::gf16::butterfly_assign_ssse3(token, low, high, dir.into(), tables);
        }

        /// Direct `FanPaar16` SSSE3 batched radix-2 butterfly.
        #[inline]
        pub fn fan_paar16_rows_ssse3(
            token: archmage::X64V2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> tables::FpTowerTables,
        ) {
            fan_paar::gf16::butterfly_rows_assign_ssse3(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar16` AVX2 single-pair butterfly.
        #[inline]
        pub fn fan_paar16_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            tables: &tables::FpTowerTables,
        ) {
            fan_paar::gf16::butterfly_assign_avx2(token, low, high, dir.into(), tables);
        }

        /// Direct `FanPaar16` AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn fan_paar16_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> tables::FpTowerTables,
        ) {
            fan_paar::gf16::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar32` AVX2 single-pair butterfly.
        #[inline]
        pub fn fan_paar32_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<FanPaar32>,
        ) {
            fan_paar::gf32::butterfly_assign_avx2(token, low, high, dir.into(), coeff);
        }

        /// Direct `FanPaar32` AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn fan_paar32_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<FanPaar32>,
        ) {
            fan_paar::gf32::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar64` AVX2 single-pair butterfly.
        #[inline]
        pub fn fan_paar64_assign_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<FanPaar64>,
        ) {
            fan_paar::gf64::butterfly_assign_avx2(token, low, high, dir.into(), coeff);
        }

        /// Direct `FanPaar64` AVX2 batched radix-2 butterfly.
        #[inline]
        pub fn fan_paar64_rows_avx2(
            token: archmage::X64V3Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<FanPaar64>,
        ) {
            fan_paar::gf64::butterfly_rows_assign_avx2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }
    }

    /// Direct token-bearing butterfly entries for `aarch64` verification and benchmarks.
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    pub mod butterfly {
        use super::{ButterflyDir, Radix2Dir, tables};
        use crate::binary::{FanPaar32, FanPaar64, Rijndael32, Rijndael64};
        use crate::field::Elem;
        use crate::kernel::aarch64::{binary, extension::quad_mersenne31, gf8, prime};

        /// Direct Mersenne31 NEON single-pair butterfly.
        #[inline]
        pub fn mersenne31_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u32,
        ) {
            prime::mersenne31::butterfly_assign_neon(token, low, high, dir.into(), twiddle);
        }

        /// Direct Mersenne31 NEON batched radix-2 butterfly.
        #[inline]
        pub fn mersenne31_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u32,
        ) {
            prime::mersenne31::butterfly_rows_assign_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Goldilocks NEON single-pair butterfly.
        #[inline]
        pub fn goldilocks_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u64,
        ) {
            prime::goldilocks::butterfly_assign_neon(token, low, high, dir.into(), twiddle);
        }

        /// Direct Goldilocks NEON batched radix-2 butterfly.
        #[inline]
        pub fn goldilocks_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
        ) {
            prime::goldilocks::butterfly_rows_assign_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `QuadMersenne31` NEON single-pair butterfly.
        #[inline]
        pub fn quad_mersenne31_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: [u32; 2],
        ) {
            quad_mersenne31::butterfly_assign_neon(token, low, high, dir.into(), twiddle);
        }

        /// Direct `QuadMersenne31` NEON batched radix-2 butterfly.
        #[inline]
        pub fn quad_mersenne31_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> [u32; 2],
        ) {
            quad_mersenne31::butterfly_rows_assign_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct GF(2^8) NEON single-pair butterfly.
        #[inline]
        pub fn gf8_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            table: &impl tables::NibbleTable,
        ) {
            gf8::butterfly_assign_neon(token, low, high, dir.into(), table);
        }

        /// Direct GF(2^8) NEON batched radix-2 butterfly.
        #[inline]
        pub fn gf8_rows_neon<T: tables::NibbleTable>(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> T,
        ) {
            gf8::butterfly_rows_assign_neon(token, low, high, row_len, n_rows, dir.into(), twiddle);
        }

        /// Direct `Rijndael16` / `FanPaar16` NEON single-pair butterfly.
        #[inline]
        pub fn gf16_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            tables: &impl tables::NibbleFactors,
        ) {
            binary::butterfly_assign_gf16_neon(token, low, high, dir.into(), tables);
        }

        /// Direct `Rijndael16` / `FanPaar16` NEON batched radix-2 butterfly.
        #[inline]
        pub fn gf16_rows_neon<T: tables::NibbleFactors>(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> T,
        ) {
            binary::butterfly_rows_assign_gf16_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael32` NEON single-pair butterfly.
        #[inline]
        pub fn rijndael32_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<Rijndael32>,
        ) {
            binary::butterfly_assign_rijndael32_neon(token, low, high, dir.into(), coeff);
        }

        /// Direct `Rijndael32` NEON batched radix-2 butterfly.
        #[inline]
        pub fn rijndael32_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<Rijndael32>,
        ) {
            binary::butterfly_rows_assign_rijndael32_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael64` NEON single-pair butterfly.
        #[inline]
        pub fn rijndael64_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<Rijndael64>,
        ) {
            binary::butterfly_assign_rijndael64_neon(token, low, high, dir.into(), coeff);
        }

        /// Direct `Rijndael64` NEON batched radix-2 butterfly.
        #[inline]
        pub fn rijndael64_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<Rijndael64>,
        ) {
            binary::butterfly_rows_assign_rijndael64_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar32` NEON single-pair butterfly.
        #[inline]
        pub fn fan_paar32_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<FanPaar32>,
        ) {
            binary::butterfly_assign_fan_paar32_neon(token, low, high, dir.into(), coeff);
        }

        /// Direct `FanPaar32` NEON batched radix-2 butterfly.
        #[inline]
        pub fn fan_paar32_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<FanPaar32>,
        ) {
            binary::butterfly_rows_assign_fan_paar32_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar64` NEON single-pair butterfly.
        #[inline]
        pub fn fan_paar64_assign_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<FanPaar64>,
        ) {
            binary::butterfly_assign_fan_paar64_neon(token, low, high, dir.into(), coeff);
        }

        /// Direct `FanPaar64` NEON batched radix-2 butterfly.
        #[inline]
        pub fn fan_paar64_rows_neon(
            token: archmage::NeonToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<FanPaar64>,
        ) {
            binary::butterfly_rows_assign_fan_paar64_neon(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct flat-polynomial NEON-AES (`vmull_p64`) single-pair butterfly.
        #[inline]
        pub fn poly_assign_neon_aes<const BYTES: usize>(
            token: archmage::NeonAesToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u64,
            barrett: &binary::PolyBarrett,
        ) {
            binary::butterfly_assign_poly_neon_aes::<BYTES>(
                token,
                low,
                high,
                dir.into(),
                twiddle,
                barrett,
            );
        }

        /// Direct flat-polynomial NEON-AES (`vmull_p64`) batched radix-2 butterfly.
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn poly_rows_neon_aes<const BYTES: usize>(
            token: archmage::NeonAesToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
            barrett: &binary::PolyBarrett,
        ) {
            binary::butterfly_rows_assign_poly_neon_aes::<BYTES>(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
                barrett,
            );
        }

        /// Direct Mersenne31 SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn mersenne31_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u32,
        ) {
            super::aarch64::sve2::prime::mersenne31::butterfly_assign_sve2(
                token,
                low,
                high,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Mersenne31 SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn mersenne31_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u32,
        ) {
            super::aarch64::sve2::prime::mersenne31::butterfly_rows_assign_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Goldilocks SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn goldilocks_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u64,
        ) {
            super::aarch64::sve2::prime::goldilocks::butterfly_assign_sve2(
                token,
                low,
                high,
                dir.into(),
                twiddle,
            );
        }

        /// Direct Goldilocks SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn goldilocks_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
        ) {
            super::aarch64::sve2::prime::goldilocks::butterfly_rows_assign_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `QuadMersenne31` SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn quad_mersenne31_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: [u32; 2],
        ) {
            super::aarch64::sve2::extension::quad_mersenne31::butterfly_assign_sve2(
                token,
                low,
                high,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `QuadMersenne31` SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn quad_mersenne31_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> [u32; 2],
        ) {
            super::aarch64::sve2::extension::quad_mersenne31::butterfly_rows_assign_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct GF(2^8) SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn gf8_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            table: &impl tables::NibbleTable,
        ) {
            super::aarch64::sve2::gf8::butterfly_assign_sve2(token, low, high, dir.into(), table);
        }

        /// Direct GF(2^8) SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn gf8_rows_sve2<T: tables::NibbleTable>(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> T,
        ) {
            super::aarch64::sve2::gf8::butterfly_rows_assign_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael16` / `FanPaar16` SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn gf16_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            tables: &impl tables::NibbleFactors,
        ) {
            super::aarch64::sve2::binary::butterfly_assign_gf16_sve2(
                token,
                low,
                high,
                dir.into(),
                tables,
            );
        }

        /// Direct `Rijndael16` / `FanPaar16` SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn gf16_rows_sve2<T: tables::NibbleFactors>(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> T,
        ) {
            super::aarch64::sve2::binary::butterfly_rows_assign_gf16_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael32` SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn rijndael32_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<Rijndael32>,
        ) {
            super::aarch64::sve2::binary::butterfly_assign_rijndael32_sve2(
                token,
                low,
                high,
                dir.into(),
                coeff,
            );
        }

        /// Direct `Rijndael32` SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn rijndael32_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<Rijndael32>,
        ) {
            super::aarch64::sve2::binary::butterfly_rows_assign_rijndael32_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `Rijndael64` SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn rijndael64_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<Rijndael64>,
        ) {
            super::aarch64::sve2::binary::butterfly_assign_rijndael64_sve2(
                token,
                low,
                high,
                dir.into(),
                coeff,
            );
        }

        /// Direct `Rijndael64` SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn rijndael64_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<Rijndael64>,
        ) {
            super::aarch64::sve2::binary::butterfly_rows_assign_rijndael64_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar32` SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn fan_paar32_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<FanPaar32>,
        ) {
            super::aarch64::sve2::binary::butterfly_assign_fan_paar32_sve2(
                token,
                low,
                high,
                dir.into(),
                coeff,
            );
        }

        /// Direct `FanPaar32` SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn fan_paar32_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<FanPaar32>,
        ) {
            super::aarch64::sve2::binary::butterfly_rows_assign_fan_paar32_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct `FanPaar64` SVE2 single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn fan_paar64_assign_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            coeff: Elem<FanPaar64>,
        ) {
            super::aarch64::sve2::binary::butterfly_assign_fan_paar64_sve2(
                token,
                low,
                high,
                dir.into(),
                coeff,
            );
        }

        /// Direct `FanPaar64` SVE2 batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn fan_paar64_rows_sve2(
            token: super::Sve2Token,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> Elem<FanPaar64>,
        ) {
            super::aarch64::sve2::binary::butterfly_rows_assign_fan_paar64_sve2(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
            );
        }

        /// Direct flat-polynomial SVE2-AES (`svpmull{b,t}`) single-pair butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        pub fn poly_assign_sve2_aes<const BYTES: usize>(
            token: super::Sve2AesToken,
            low: &mut [u8],
            high: &mut [u8],
            dir: ButterflyDir,
            twiddle: u64,
            barrett: &binary::PolyBarrett,
        ) {
            super::aarch64::sve2::binary::butterfly_assign_poly_sve2_aes::<BYTES>(
                token,
                low,
                high,
                dir.into(),
                twiddle,
                barrett,
            );
        }

        /// Direct flat-polynomial SVE2-AES (`svpmull{b,t}`) batched radix-2 butterfly.
        #[cfg(all(feature = "sve2", target_endian = "little"))]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn poly_rows_sve2_aes<const BYTES: usize>(
            token: super::Sve2AesToken,
            low: &mut [u8],
            high: &mut [u8],
            row_len: usize,
            n_rows: usize,
            dir: Radix2Dir,
            twiddle: impl Fn(usize) -> u64,
            barrett: &binary::PolyBarrett,
        ) {
            super::aarch64::sve2::binary::butterfly_rows_assign_poly_sve2_aes::<BYTES>(
                token,
                low,
                high,
                row_len,
                n_rows,
                dir.into(),
                twiddle,
                barrett,
            );
        }
    }
}
