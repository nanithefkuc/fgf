//! Prime-field fold kernels for `aarch64` SVE2 (`Mersenne31` and `Goldilocks`).
//!
//! Every kernel accepts arbitrary raw lane words (including non-canonical
//! aliases such as `p`, `p + 1`, `0x8000...`, `0xffff...`), uses strictly
//! predicated VL-agnostic SVE2 loops (`svwhilelt_b8_u64` / `svwhilelt_b32_u64`
//! / `svwhilelt_b64_u64`) with zero cached vector length, and produces
//! strictly canonical outputs in `0..p`.

pub mod mersenne31 {
    //! Mersenne31 (`p = 2^31 - 1`, `u32` lanes) kernels for SVE2 (`Sve2Token`).

    use simdispatch::arch::aarch64::{
        Sve2Token, svadd_u32_x, svadd_u64_x, svand_u64_x, svbool_t, svcmpne_n_u32, svcmpne_u32,
        svdup_n_u32, svdup_n_u64, svlsr_n_u64_x, svmin_u32_x, svmullb_u64, svmullt_u64,
        svptest_any, svptrue_b32, svptrue_b64, svreinterpret_u32_u64, svsub_u32_x, svtrn1_u32,
        svuint32_t, svuint64_t, svwhilelt_b8_u64, svwhilelt_b32_u64,
    };

    pub use super::super::super::prime::mersenne31::{Coeffs, MODULUS, canon_u32};
    use super::super::super::{
        check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal, check_gather,
        check_scattered_offsets, radix2_dir_to_butterfly, split_disjoint_rows_mut,
    };
    use super::super::{cntb, ld_u32, st_u32};
    use crate::field::dispatch::{ButterflyDir, Radix2Dir};
    use crate::kernel::matrix_provider::{Matrix, RowOffsets};

    /// Canonicalizes arbitrary `u32` lanes into `0..MODULUS` in two `svmin_u32_x` steps.
    #[target_feature(enable = "sve,sve2")]
    #[inline]
    pub(crate) fn min_chain_sve(x: svuint32_t, p: svuint32_t) -> svuint32_t {
        let pg32 = svptrue_b32();
        let u = svmin_u32_x(pg32, x, svsub_u32_x(pg32, x, p));
        svmin_u32_x(pg32, u, svsub_u32_x(pg32, u, p))
    }

    /// `a + b (mod p)` for canonical (`< MODULUS`) `u32` lanes.
    #[target_feature(enable = "sve,sve2")]
    #[inline]
    pub(crate) fn addmod_sve(a: svuint32_t, b: svuint32_t, p: svuint32_t) -> svuint32_t {
        let pg32 = svptrue_b32();
        let sum = svadd_u32_x(pg32, a, b);
        svmin_u32_x(pg32, sum, svsub_u32_x(pg32, sum, p))
    }

    /// `a - b (mod p)` for canonical (`< MODULUS`) `u32` lanes.
    #[target_feature(enable = "sve,sve2")]
    #[inline]
    pub(crate) fn submod_sve(a: svuint32_t, b: svuint32_t, p: svuint32_t) -> svuint32_t {
        let pg32 = svptrue_b32();
        let diff = svsub_u32_x(pg32, a, b);
        svmin_u32_x(pg32, diff, svadd_u32_x(pg32, diff, p))
    }

    /// `a * b (mod p)` over canonical `u32` lanes (`0..=p`) using SVE2 `svmullb_u64`/`svmullt_u64`.
    #[target_feature(enable = "sve,sve2")]
    #[inline]
    pub(crate) fn mulmod_sve(
        lhs: svuint32_t,
        rhs: svuint32_t,
        modulus: svuint32_t,
        mod64: svuint64_t,
    ) -> svuint32_t {
        let pg32 = svptrue_b32();
        let pg64 = svptrue_b64();
        let lo_p = svmullb_u64(lhs, rhs);
        let hi_p = svmullt_u64(lhs, rhs);
        let fold_lo = svadd_u64_x(
            pg64,
            svand_u64_x(pg64, lo_p, mod64),
            svlsr_n_u64_x(pg64, lo_p, 31),
        );
        let fold_hi = svadd_u64_x(
            pg64,
            svand_u64_x(pg64, hi_p, mod64),
            svlsr_n_u64_x(pg64, hi_p, 31),
        );
        let folded = svtrn1_u32(
            svreinterpret_u32_u64(fold_lo),
            svreinterpret_u32_u64(fold_hi),
        );
        svmin_u32_x(pg32, folded, svsub_u32_x(pg32, folded, modulus))
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(MODULUS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst` and `src`.
            unsafe {
                let a = min_chain_sve(ld_u32(pg8, dst, off), p);
                let b = min_chain_sve(ld_u32(pg8, src, off), p);
                st_u32(pg8, dst, off, addmod_sve(a, b, p));
            }
            off += vl;
        }
    }

    /// `dst += src (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn add_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "mersenne31::add_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::add_assign_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `add_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { add_assign_impl(dst, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn sub_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(MODULUS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst` and `src`.
            unsafe {
                let a = min_chain_sve(ld_u32(pg8, dst, off), p);
                let b = min_chain_sve(ld_u32(pg8, src, off), p);
                st_u32(pg8, dst, off, submod_sve(a, b, p));
            }
            off += vl;
        }
    }

    /// `dst -= src (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn sub_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "mersenne31::sub_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::sub_assign_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `sub_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { sub_assign_impl(dst, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn sub_into_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
        let p = svdup_n_u32(MODULUS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within those slices.
            unsafe {
                let av = min_chain_sve(ld_u32(pg8, a, off), p);
                let bv = min_chain_sve(ld_u32(pg8, b, off), p);
                st_u32(pg8, dst, off, submod_sve(av, bv, p));
            }
            off += vl;
        }
    }

    /// `dst = a - b (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn sub_into_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal("mersenne31::sub_into_sve2", "dst", dst.len(), "a", a.len());
        check_equal("mersenne31::sub_into_sve2", "dst", dst.len(), "b", b.len());
        check_elem_multiple("mersenne31::sub_into_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `sub_into_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { sub_into_impl(dst, a, b) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_gather_offsets_impl(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        let live = dst.len();
        if live > 256 {
            for &start in offsets {
                // SAFETY: SINCE caller checked `start + live <= region.len()` for every offset,
                //         each region sub-slice has exact length `live == dst.len()`.
                // THUS:   `add_assign_impl` stays strictly in-bounds.
                unsafe { add_assign_impl(dst, &region[start as usize..start as usize + live]) };
            }
            return;
        }
        let p = svdup_n_u32(MODULUS);
        let vl = cntb();
        let mut off = 0usize;
        while off < live {
            let pg8 = svwhilelt_b8_u64(off as u64, live as u64);
            // SAFETY: SINCE `off < live == dst.len()` and `start + live <= region.len()` for all offsets,
            //         `pg8` activates only in-bounds bytes in `dst` and every `region[start..]`.
            // THUS:   `ld_u32` and `st_u32` never access out of bounds.
            unsafe {
                let mut acc = min_chain_sve(ld_u32(pg8, dst, off), p);
                for &start in offsets {
                    let s = min_chain_sve(
                        ld_u32(pg8, &region[start as usize..start as usize + live], off),
                        p,
                    );
                    acc = addmod_sve(acc, s, p);
                }
                st_u32(pg8, dst, off, acc);
            }
            off += vl;
        }
    }

    /// `dst[i] += sum(region[offset + i]) (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on out-of-range offsets, overflow, or partial 4-byte lanes.
    #[allow(unsafe_code)]
    pub fn add_gather_offsets_sve2(
        _token: Sve2Token,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        check_elem_multiple("mersenne31::add_gather_offsets_sve2", dst.len(), 4);
        let live = dst.len();
        for (idx, &start) in offsets.iter().enumerate() {
            let end = (start as usize)
                .checked_add(live)
                .expect("mersenne31::add_gather_offsets_sve2: offset overflow");
            assert!(
                end <= region.len(),
                "mersenne31::add_gather_offsets_sve2: offset {idx} ({start}) + {live} > {}",
                region.len(),
            );
        }
        if offsets.is_empty() || live == 0 {
            return;
        }
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and every offset range was validated
        //         before any write, calling `add_gather_offsets_impl` is sound.
        // THUS:   predicated SVE2 execution stays strictly within `region` and `dst`.
        unsafe { add_gather_offsets_impl(region, dst, offsets) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_assign_scalar_impl(dst: &mut [u8], c: u32) {
        let p = svdup_n_u32(MODULUS);
        let cvec = svdup_n_u32(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst`.
            unsafe {
                let a = min_chain_sve(ld_u32(pg8, dst, off), p);
                st_u32(pg8, dst, off, addmod_sve(a, cvec, p));
            }
            off += vl;
        }
    }

    /// `dst += scalar (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 4 bytes.
    #[allow(unsafe_code)]
    pub fn add_assign_scalar_sve2(_token: Sve2Token, dst: &mut [u8], value: u32) {
        check_elem_multiple("mersenne31::add_assign_scalar_sve2", dst.len(), 4);
        let c = canon_u32(value);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `add_assign_scalar_impl` is sound.
        // THUS:   every active lane in `dst` is added and reduced canonically into `0..p`.
        unsafe { add_assign_scalar_impl(dst, c) };
    }

    /// `dst -= scalar (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 4 bytes.
    #[inline]
    pub fn sub_assign_scalar_sve2(token: Sve2Token, dst: &mut [u8], value: u32) {
        let c = canon_u32(value);
        let neg = if c == 0 { 0 } else { MODULUS - c };
        add_assign_scalar_sve2(token, dst, neg);
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn canonicalize_assign_impl(dst: &mut [u8]) {
        let p = svdup_n_u32(MODULUS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst`.
            unsafe { st_u32(pg8, dst, off, min_chain_sve(ld_u32(pg8, dst, off), p)) };
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn canonicalize_into_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(MODULUS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `src` and `dst`.
            unsafe { st_u32(pg8, dst, off, min_chain_sve(ld_u32(pg8, src, off), p)) };
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_assign_impl(dst: &mut [u8], c: u32) {
        let p = svdup_n_u32(MODULUS);
        let p64 = svdup_n_u64(u64::from(MODULUS));
        let cvec = svdup_n_u32(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst`.
            unsafe {
                let d = min_chain_sve(ld_u32(pg8, dst, off), p);
                st_u32(pg8, dst, off, mulmod_sve(d, cvec, p, p64));
            }
            off += vl;
        }
    }

    /// `dst = coeff * dst (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 4 bytes.
    #[allow(unsafe_code)]
    pub fn mul_assign_sve2(_token: Sve2Token, dst: &mut [u8], coeff: u32) {
        check_elem_multiple("mersenne31::mul_assign_sve2", dst.len(), 4);
        let c = canon_u32(coeff);
        if c == 0 {
            dst.fill(0);
            return;
        }
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `canonicalize_assign_impl`
        //         or `mul_assign_impl` is sound.
        // THUS:   all output lanes in `dst` are strictly canonical in `0..p`.
        unsafe {
            if c == 1 {
                canonicalize_assign_impl(dst);
            } else {
                mul_assign_impl(dst, c);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_row_impl<const ACC: bool>(dst: &mut [u8], coeff: u32, src: &[u8]) {
        let c = canon_u32(coeff);
        if c == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if c == 1 {
            // SAFETY: SINCE caller checked `dst.len() == src.len()` and `Sve2` is active,
            //         calling `add_assign_impl` or `canonicalize_into_impl` is sound.
            // THUS:   updates stay strictly within `dst` and `src`.
            unsafe {
                if ACC {
                    add_assign_impl(dst, src);
                } else {
                    canonicalize_into_impl(dst, src);
                }
            }
            return;
        }
        let p = svdup_n_u32(MODULUS);
        let p64 = svdup_n_u64(u64::from(MODULUS));
        let cvec = svdup_n_u32(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst` and `src`.
            unsafe {
                let sv = min_chain_sve(ld_u32(pg8, src, off), p);
                let prod = mulmod_sve(sv, cvec, p, p64);
                let out = if ACC {
                    addmod_sve(min_chain_sve(ld_u32(pg8, dst, off), p), prod, p)
                } else {
                    prod
                };
                st_u32(pg8, dst, off, out);
            }
            off += vl;
        }
    }

    /// `dst += coeff * src (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn mul_add_sve2(_token: Sve2Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
        check_equal(
            "mersenne31::mul_add_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::mul_add_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_row_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_row_impl::<true>(dst, coeff, src) };
    }

    /// `dst = coeff * src (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn mul_into_sve2(_token: Sve2Token, dst: &mut [u8], coeff: u32, src: &[u8]) {
        check_equal(
            "mersenne31::mul_into_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::mul_into_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_row_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_row_impl::<false>(dst, coeff, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_elementwise_impl(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
        let modulus = svdup_n_u32(MODULUS);
        let mod64 = svdup_n_u64(u64::from(MODULUS));
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == lhs.len() == rhs.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within those slices.
            unsafe {
                let xv = min_chain_sve(ld_u32(pg8, lhs, off), modulus);
                let yv = min_chain_sve(ld_u32(pg8, rhs, off), modulus);
                st_u32(pg8, dst, off, mulmod_sve(xv, yv, modulus, mod64));
            }
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_elementwise_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(MODULUS);
        let p64 = svdup_n_u64(u64::from(MODULUS));
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst` and `src`.
            unsafe {
                let x = min_chain_sve(ld_u32(pg8, dst, off), p);
                let y = min_chain_sve(ld_u32(pg8, src, off), p);
                st_u32(pg8, dst, off, mulmod_sve(x, y, p, p64));
            }
            off += vl;
        }
    }

    /// `dst[i] = a[i] * b[i] (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn mul_elementwise_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "mersenne31::mul_elementwise_sve2",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "mersenne31::mul_elementwise_sve2",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("mersenne31::mul_elementwise_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_elementwise_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_elementwise_impl(dst, a, b) };
    }

    /// `dst[i] *= src[i] (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(unsafe_code)]
    pub fn mul_elementwise_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "mersenne31::mul_elementwise_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::mul_elementwise_assign_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering
        //         `mul_elementwise_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_elementwise_assign_impl(dst, src) };
    }

    /// `rows[i] (+)= coeffs[i] * src (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 4-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_scatter_sve2<const ACC: bool>(
        _token: Sve2Token,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &(impl Coeffs + ?Sized),
        src: &[u8],
    ) {
        check_elem_multiple("mersenne31::mul_scatter_sve2", row_len, 4);
        let nrows = coeffs.count();
        assert_eq!(
            rows.len(),
            nrows.checked_mul(row_len).expect("scatter overflow")
        );
        assert_eq!(src.len(), row_len);
        for (i, row) in rows.chunks_exact_mut(row_len).enumerate() {
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and each row has length `row_len == src.len()`,
            //         entering `mul_row_impl` is sound.
            // THUS:   predicated SVE2 execution stays within `row` and `src`.
            unsafe { mul_row_impl::<ACC>(row, coeffs.coeff(i), src) };
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn gather_impl<const ACC: bool>(
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        let count = coeffs.count();
        if count == 0 || (0..count).all(|t| canon_u32(coeffs.coeff(t)) == 0) {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if !ACC && count == 1 && canon_u32(coeffs.coeff(0)) == 1 {
            // SAFETY: SINCE `check_gather` validated `srcs[0].len() == dst.len()` and `Sve2` is active,
            //         calling `canonicalize_into_impl` is sound.
            // THUS:   `dst` receives canonicalized lanes of `srcs[0]`.
            unsafe { canonicalize_into_impl(dst, srcs[0]) };
            return;
        }
        let p = svdup_n_u32(MODULUS);
        let p64 = svdup_n_u64(u64::from(MODULUS));
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `check_gather` validated `src.len() == len == dst.len()` and `off < len`,
            //         `pg8` activates only in-bounds bytes of `dst` and every `src`.
            // THUS:   `ld_u32` and `st_u32` stay strictly within bounds.
            unsafe {
                let mut acc = if ACC {
                    min_chain_sve(ld_u32(pg8, dst, off), p)
                } else {
                    svdup_n_u32(0)
                };
                for (term, &src) in srcs.iter().enumerate() {
                    let c = canon_u32(coeffs.coeff(term));
                    if c == 0 {
                        continue;
                    }
                    let s = min_chain_sve(ld_u32(pg8, src, off), p);
                    let prod = if c == 1 {
                        s
                    } else {
                        mulmod_sve(s, svdup_n_u32(c), p, p64)
                    };
                    acc = addmod_sve(acc, prod, p);
                }
                st_u32(pg8, dst, off, acc);
            }
            off += vl;
        }
    }

    /// `dst += sum(coeffs[i] * srcs[i]) (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 4-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_add_gather_sve2(
        _token: Sve2Token,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("mersenne31::mul_add_gather_sve2", dst.len(), 4);
        check_gather("mersenne31::mul_add_gather_sve2", dst, coeffs.count(), srcs);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `gather_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { gather_impl::<true>(dst, coeffs, srcs) };
    }

    /// `dst = sum(coeffs[i] * srcs[i]) (mod p)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 4-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_into_gather_sve2(
        _token: Sve2Token,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("mersenne31::mul_into_gather_sve2", dst.len(), 4);
        check_gather(
            "mersenne31::mul_into_gather_sve2",
            dst,
            coeffs.count(),
            srcs,
        );
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `gather_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { gather_impl::<false>(dst, coeffs, srcs) };
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn scale_add_sve(
        sv: svuint32_t,
        coeff: u32,
        acc: svuint32_t,
        p: svuint32_t,
        p64: svuint64_t,
    ) -> svuint32_t {
        let prod = if coeff == 1 {
            sv
        } else {
            mulmod_sve(sv, svdup_n_u32(coeff), p, p64)
        };
        addmod_sve(acc, prod, p)
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn matrix_group_impl<M: Matrix<u32> + ?Sized, const ACC: bool>(
        rows: &mut [&mut [u8]],
        row_start: usize,
        row_len: usize,
        terms: &M,
    ) {
        let count = rows.len();
        let nterms = terms.len();
        if row_len == 0 {
            return;
        }
        if nterms == 0 {
            if !ACC {
                for r in rows.iter_mut() {
                    r.fill(0);
                }
            }
            return;
        }
        let p = svdup_n_u32(MODULUS);
        let p64 = svdup_n_u64(u64::from(MODULUS));
        let vl = cntb();
        let mut off = 0usize;
        while off < row_len {
            let pg8 = svwhilelt_b8_u64(off as u64, row_len as u64);
            let mut acc0 = svdup_n_u32(0);
            let mut acc1 = svdup_n_u32(0);
            let mut acc2 = svdup_n_u32(0);
            let mut acc3 = svdup_n_u32(0);
            let mut active = [false; 4];
            if ACC {
                // SAFETY: SINCE `off < row_len == rows[slot].len()` and `pg8` activates only
                //         `0..(row_len - off).min(vl)` bytes, every `ld_u32` is strictly in-bounds.
                // THUS:   initialized bytes of each row load safely.
                unsafe {
                    acc0 = min_chain_sve(ld_u32(pg8, rows[0], off), p);
                    if count > 1 {
                        acc1 = min_chain_sve(ld_u32(pg8, rows[1], off), p);
                    }
                    if count > 2 {
                        acc2 = min_chain_sve(ld_u32(pg8, rows[2], off), p);
                    }
                    if count > 3 {
                        acc3 = min_chain_sve(ld_u32(pg8, rows[3], off), p);
                    }
                }
            }
            for term in 0..nterms {
                let src = terms.source(term);
                // SAFETY: SINCE caller checked `src.len() == row_len` and `off < row_len`,
                //         `pg8` activates only in-bounds bytes of `src`.
                // THUS:   `ld_u32` loads strictly within `src`.
                let sv = min_chain_sve(unsafe { ld_u32(pg8, src, off) }, p);
                let c0 = canon_u32(terms.coefficient(term, row_start));
                if c0 != 0 {
                    active[0] = true;
                    acc0 = scale_add_sve(sv, c0, acc0, p, p64);
                }
                if count > 1 {
                    let c1 = canon_u32(terms.coefficient(term, row_start + 1));
                    if c1 != 0 {
                        active[1] = true;
                        acc1 = scale_add_sve(sv, c1, acc1, p, p64);
                    }
                }
                if count > 2 {
                    let c2 = canon_u32(terms.coefficient(term, row_start + 2));
                    if c2 != 0 {
                        active[2] = true;
                        acc2 = scale_add_sve(sv, c2, acc2, p, p64);
                    }
                }
                if count > 3 {
                    let c3 = canon_u32(terms.coefficient(term, row_start + 3));
                    if c3 != 0 {
                        active[3] = true;
                        acc3 = scale_add_sve(sv, c3, acc3, p, p64);
                    }
                }
            }
            // SAFETY: SINCE `off < row_len == rows[slot].len()` and `pg8` covers only in-bounds bytes,
            //         every `st_u32` writes strictly within its row.
            // THUS:   no out-of-bounds write can occur.
            unsafe {
                if !ACC || active[0] {
                    st_u32(pg8, rows[0], off, acc0);
                }
                if count > 1 && (!ACC || active[1]) {
                    st_u32(pg8, rows[1], off, acc1);
                }
                if count > 2 && (!ACC || active[2]) {
                    st_u32(pg8, rows[2], off, acc2);
                }
                if count > 3 && (!ACC || active[3]) {
                    st_u32(pg8, rows[3], off, acc3);
                }
            }
            off += vl;
        }
    }

    /// Contiguous fused matrix multiply in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 4-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_matrix_sve2_with<M: Matrix<u32> + ?Sized, const ACC: bool>(
        _token: Sve2Token,
        dst: &mut [u8],
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("mersenne31::mul_matrix_sve2_with", row_len, 4);
        assert!(row_len == 0 || dst.len().is_multiple_of(row_len));
        if row_len == 0 || dst.is_empty() {
            return;
        }
        for t in 0..terms.len() {
            assert_eq!(terms.source(t).len(), row_len);
        }
        let nrows = dst.len() / row_len;
        let (batch4, rem) = dst.split_at_mut((nrows / 4) * 4 * row_len);
        let mut row_start = 0usize;
        for chunk in batch4.chunks_exact_mut(4 * row_len) {
            let (r0, rest) = chunk.split_at_mut(row_len);
            let (r1, rest) = rest.split_at_mut(row_len);
            let (r2, r3) = rest.split_at_mut(row_len);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and all slices have length `row_len`,
            //         entering `matrix_group_impl` is sound.
            // THUS:   predicated SVE2 execution stays within each row slice.
            unsafe {
                matrix_group_impl::<M, ACC>(&mut [r0, r1, r2, r3], row_start, row_len, terms);
            }
            row_start += 4;
        }
        if !rem.is_empty() {
            let rem_n = rem.len() / row_len;
            let (r0, rest) = rem.split_at_mut(row_len);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and remainder slices have length `row_len`,
            //         entering `matrix_group_impl` is sound.
            // THUS:   predicated SVE2 execution stays within each remainder row slice.
            unsafe {
                if rem_n == 1 {
                    matrix_group_impl::<M, ACC>(&mut [r0], row_start, row_len, terms);
                } else if rem_n == 2 {
                    matrix_group_impl::<M, ACC>(&mut [r0, rest], row_start, row_len, terms);
                } else {
                    let (r1, r2) = rest.split_at_mut(row_len);
                    matrix_group_impl::<M, ACC>(&mut [r0, r1, r2], row_start, row_len, terms);
                }
            }
        }
    }

    /// Scattered fused matrix multiply in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on bounds/overlap violations or partial 4-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_matrix_at_sve2_with<
        O: RowOffsets + ?Sized,
        M: Matrix<u32> + ?Sized,
        const ACC: bool,
    >(
        _token: Sve2Token,
        buf: &mut [u8],
        offsets: &O,
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("mersenne31::mul_matrix_at_sve2_with", row_len, 4);
        check_scattered_offsets(
            "mersenne31::mul_matrix_at_sve2_with",
            buf.len(),
            row_len,
            offsets,
        );
        for t in 0..terms.len() {
            assert_eq!(terms.source(t).len(), row_len);
        }
        let nrows = offsets.len();
        if nrows == 0 || row_len == 0 {
            return;
        }
        let mut row_start = 0usize;
        while row_start < nrows {
            let count = (nrows - row_start).min(4);
            let mut starts = [0usize; 4];
            for (slot, s) in starts.iter_mut().take(count).enumerate() {
                *s = offsets.row_start(row_start + slot);
            }
            let mut slots = split_disjoint_rows_mut::<4>(buf, row_len, &starts, count);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and `slots[..count]` are disjoint
            //         slices of length `row_len`, calling `matrix_group_impl` is sound.
            // THUS:   predicated SVE2 accesses stay strictly within each disjoint slice.
            unsafe { matrix_group_impl::<M, ACC>(&mut slots[..count], row_start, row_len, terms) };
            row_start += count;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn butterfly_slice_sve2(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: u32,
    ) {
        let tw = canon_u32(twiddle);
        let modulus = svdup_n_u32(MODULUS);
        let mod64 = svdup_n_u64(u64::from(MODULUS));
        let zero = svdup_n_u32(0);
        let wvec = svdup_n_u32(tw);
        let len = low.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `low` and `high`.
            unsafe {
                let lo_v = min_chain_sve(ld_u32(pg8, low, off), modulus);
                let hi_v = min_chain_sve(ld_u32(pg8, high, off), modulus);
                let uo;
                let ho;
                match dir {
                    ButterflyDir::Dit => {
                        if tw == 0 {
                            uo = lo_v;
                            ho = lo_v;
                        } else if tw == 1 {
                            uo = addmod_sve(lo_v, hi_v, modulus);
                            ho = submod_sve(lo_v, hi_v, modulus);
                        } else if tw == MODULUS - 1 {
                            uo = submod_sve(lo_v, hi_v, modulus);
                            ho = addmod_sve(lo_v, hi_v, modulus);
                        } else {
                            let wb = mulmod_sve(hi_v, wvec, modulus, mod64);
                            uo = addmod_sve(lo_v, wb, modulus);
                            ho = submod_sve(lo_v, wb, modulus);
                        }
                    }
                    ButterflyDir::Dif => {
                        let sum = addmod_sve(lo_v, hi_v, modulus);
                        uo = sum;
                        if tw == 0 {
                            ho = zero;
                        } else if tw == 1 {
                            ho = submod_sve(lo_v, hi_v, modulus);
                        } else if tw == MODULUS - 1 {
                            ho = submod_sve(hi_v, lo_v, modulus);
                        } else {
                            ho = mulmod_sve(submod_sve(lo_v, hi_v, modulus), wvec, modulus, mod64);
                        }
                    }
                    ButterflyDir::AdditiveForward => {
                        let lo_next = if tw == 0 {
                            lo_v
                        } else if tw == 1 {
                            addmod_sve(lo_v, hi_v, modulus)
                        } else {
                            addmod_sve(lo_v, mulmod_sve(hi_v, wvec, modulus, mod64), modulus)
                        };
                        uo = lo_next;
                        ho = addmod_sve(lo_next, hi_v, modulus);
                    }
                    ButterflyDir::AdditiveInverse => {
                        let hi_next = addmod_sve(lo_v, hi_v, modulus);
                        let lo_next = if tw == 0 {
                            lo_v
                        } else if tw == 1 {
                            addmod_sve(lo_v, hi_next, modulus)
                        } else {
                            addmod_sve(lo_v, mulmod_sve(hi_next, wvec, modulus, mod64), modulus)
                        };
                        uo = lo_next;
                        ho = hi_next;
                    }
                }
                st_u32(pg8, low, off, uo);
                st_u32(pg8, high, off, ho);
            }
            off += vl;
        }
    }

    /// Fused single-pass butterfly over `(low, high)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(private_interfaces, unsafe_code)]
    pub fn butterfly_assign_sve2(
        _token: Sve2Token,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: u32,
    ) {
        check_butterfly_pair(
            "mersenne31::butterfly_assign_sve2",
            low.len(),
            high.len(),
            4,
        );
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and geometry is validated,
        //         entering `butterfly_slice_sve2` is sound.
        // THUS:   predicated SVE2 butterfly updates stay strictly within `low` and `high`.
        unsafe { butterfly_slice_sve2(low, high, dir, twiddle) };
    }

    /// Row-batched radix-2 butterfly over `(low, high)` in Mersenne31, SVE2.
    ///
    /// # Panics
    /// Panics on bad geometry.
    #[allow(private_interfaces, unsafe_code)]
    pub fn butterfly_rows_assign_sve2(
        _token: Sve2Token,
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        n_rows: usize,
        dir: Radix2Dir,
        twiddle: impl Fn(usize) -> u32,
    ) {
        check_butterfly_rows(
            "mersenne31::butterfly_rows_assign_sve2",
            low.len(),
            high.len(),
            row_len,
            n_rows,
            4,
        );
        let bdir = radix2_dir_to_butterfly(dir);
        for (j, (lo_row, hi_row)) in low
            .chunks_exact_mut(row_len)
            .zip(high.chunks_exact_mut(row_len))
            .enumerate()
        {
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and each row pair has length `row_len`,
            //         entering `butterfly_slice_sve2` is sound.
            // THUS:   updates stay strictly within `lo_row` and `hi_row`.
            unsafe { butterfly_slice_sve2(lo_row, hi_row, bdir, twiddle(j)) };
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn is_zero_impl(row: &[u8]) -> bool {
        let p = svdup_n_u32(MODULUS);
        let len = row.len();
        let n_elems = len / 4;
        let vl_bytes = cntb();
        let vl_elems = vl_bytes / 4;
        let mut elem_off = 0usize;
        while elem_off < n_elems {
            let pg8: svbool_t = svwhilelt_b8_u64((elem_off * 4) as u64, len as u64);
            let pg32 = svwhilelt_b32_u64(elem_off as u64, n_elems as u64);
            // SAFETY: SINCE `elem_off < n_elems` and `pg8` activates only `0..(len - elem_off * 4).min(vl_bytes)`
            //         bytes within `row`, `ld_u32` reads strictly initialized memory.
            // THUS:   `svcmpne_n_u32(pg32, ...)` tests strictly the active `u32` elements.
            unsafe {
                let v = min_chain_sve(ld_u32(pg8, row, elem_off * 4), p);
                if svptest_any(pg32, svcmpne_n_u32(pg32, v, 0)) {
                    return false;
                }
            }
            elem_off += vl_elems;
        }
        true
    }

    /// Whether every `u32` lane reduces to zero modulo `p`, SVE2.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn is_zero_sve2(_token: Sve2Token, row: &[u8]) -> bool {
        check_elem_multiple("mersenne31::is_zero_sve2", row.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `is_zero_impl` is sound.
        // THUS:   predicated comparison tests all active `u32` elements in `row`.
        unsafe { is_zero_impl(row) }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn is_equal_impl(left: &[u8], right: &[u8]) -> bool {
        let p = svdup_n_u32(MODULUS);
        let len = left.len();
        let n_elems = len / 4;
        let vl_bytes = cntb();
        let vl_elems = vl_bytes / 4;
        let mut elem_off = 0usize;
        while elem_off < n_elems {
            let pg8 = svwhilelt_b8_u64((elem_off * 4) as u64, len as u64);
            let pg32 = svwhilelt_b32_u64(elem_off as u64, n_elems as u64);
            // SAFETY: SINCE `elem_off < n_elems` and `left.len() == right.len() == len`,
            //         `pg8` activates strictly in-bounds bytes in both slices.
            // THUS:   `ld_u32` and `svcmpne_u32` test strictly active `u32` elements.
            unsafe {
                let a = min_chain_sve(ld_u32(pg8, left, elem_off * 4), p);
                let b = min_chain_sve(ld_u32(pg8, right, elem_off * 4), p);
                if svptest_any(pg32, svcmpne_u32(pg32, a, b)) {
                    return false;
                }
            }
            elem_off += vl_elems;
        }
        true
    }

    /// Whether corresponding raw lanes are equal modulo `p`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 4-byte lanes.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn is_equal_sve2(_token: Sve2Token, left: &[u8], right: &[u8]) -> bool {
        check_equal(
            "mersenne31::is_equal_sve2",
            "left",
            left.len(),
            "right",
            right.len(),
        );
        check_elem_multiple("mersenne31::is_equal_sve2", left.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `is_equal_impl` is sound.
        // THUS:   predicated comparison tests all active `u32` elements.
        unsafe { is_equal_impl(left, right) }
    }

    /// Canonicalizes raw `u32` lanes into `0..MODULUS` in place, SVE2.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(unsafe_code)]
    pub fn canonicalize_assign_sve2(_token: Sve2Token, dst: &mut [u8]) {
        check_elem_multiple("mersenne31::canonicalize_assign_sve2", dst.len(), 4);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `canonicalize_assign_impl` is sound.
        // THUS:   every `u32` lane in `dst` is canonicalized in place into `0..MODULUS`.
        unsafe { canonicalize_assign_impl(dst) };
    }
}

pub mod goldilocks {
    //! Goldilocks (`p = 2^64 - 2^32 + 1`, `u64` lanes) kernels for SVE2 (`Sve2Token`).

    use simdispatch::arch::aarch64::{
        Sve2Token, svadd_u64_m, svadd_u64_x, svand_n_u64_x, svcmpgt_u64, svcmplt_u64,
        svcmpne_n_u64, svcmpne_u64, svdup_n_u64, svlsl_n_u64_x, svlsr_n_u64_x, svmul_u64_x,
        svmulh_u64_x, svptest_any, svptrue_b64, svsub_u64_m, svsub_u64_x, svuint64_t,
        svwhilelt_b8_u64, svwhilelt_b64_u64,
    };

    pub use super::super::super::prime::goldilocks::{Coeffs, MODULUS, canon_u64};
    use super::super::super::{
        check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal, check_gather,
        check_scattered_offsets, radix2_dir_to_butterfly, split_disjoint_rows_mut,
    };
    use super::super::{cntb, ld_u64, st_u64};
    use crate::field::dispatch::{ButterflyDir, Radix2Dir};
    use crate::kernel::matrix_provider::{Matrix, RowOffsets};

    const PM1: u64 = MODULUS - 1;
    const EPS: u64 = 0xFFFF_FFFF;

    #[derive(Clone, Copy)]
    enum TwiddleKind {
        Zero,
        Unit,
        NegUnit,
        Shift(u32),
        NegShift(u32),
        Generic,
    }

    fn twiddle_kind(w: u64) -> TwiddleKind {
        if w == 0 {
            TwiddleKind::Zero
        } else if w == 1 {
            TwiddleKind::Unit
        } else if w == MODULUS - 1 {
            TwiddleKind::NegUnit
        } else if w.is_power_of_two() {
            TwiddleKind::Shift(w.trailing_zeros())
        } else {
            let neg = MODULUS - w;
            if neg.is_power_of_two() {
                TwiddleKind::NegShift(neg.trailing_zeros())
            } else {
                TwiddleKind::Generic
            }
        }
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn canon_sve(x: svuint64_t, pcst: svuint64_t, pm1: svuint64_t) -> svuint64_t {
        let pg64 = svptrue_b64();
        let ge = svcmpgt_u64(pg64, x, pm1);
        svsub_u64_m(ge, x, pcst)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn addmod_sve(
        a: svuint64_t,
        b: svuint64_t,
        pcst: svuint64_t,
        pm1: svuint64_t,
        eps: svuint64_t,
    ) -> svuint64_t {
        let pg64 = svptrue_b64();
        let s = svadd_u64_x(pg64, a, b);
        let carry = svcmplt_u64(pg64, s, a);
        let s = svadd_u64_m(carry, s, eps);
        canon_sve(s, pcst, pm1)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn submod_sve(a: svuint64_t, b: svuint64_t, eps: svuint64_t) -> svuint64_t {
        let pg64 = svptrue_b64();
        let d = svsub_u64_x(pg64, a, b);
        let borrow = svcmpgt_u64(pg64, b, a);
        svsub_u64_m(borrow, d, eps)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn fold_wide_sve(
        hi: svuint64_t,
        lo: svuint64_t,
        eps: svuint64_t,
        pcst: svuint64_t,
        pm1: svuint64_t,
    ) -> svuint64_t {
        let pg64 = svptrue_b64();
        let x_hi_hi = svlsr_n_u64_x(pg64, hi, 32);
        let t0 = svsub_u64_x(pg64, lo, x_hi_hi);
        let borrow = svcmpgt_u64(pg64, x_hi_hi, lo);
        let t0 = svsub_u64_m(borrow, t0, eps);
        let hi_lo = svand_n_u64_x(pg64, hi, EPS);
        let t1 = svsub_u64_x(pg64, svlsl_n_u64_x(pg64, hi_lo, 32), hi_lo);
        let res = svadd_u64_x(pg64, t0, t1);
        let carry = svcmplt_u64(pg64, res, t0);
        let res = svadd_u64_m(carry, res, eps);
        canon_sve(res, pcst, pm1)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn mulmod_sve(
        a: svuint64_t,
        b: svuint64_t,
        eps: svuint64_t,
        pcst: svuint64_t,
        pm1: svuint64_t,
    ) -> svuint64_t {
        let pg64 = svptrue_b64();
        let lo = svmul_u64_x(pg64, a, b);
        let hi = svmulh_u64_x(pg64, a, b);
        fold_wide_sve(hi, lo, eps, pcst, pm1)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn shift_fold_sve(
        v: svuint64_t,
        k: u32,
        eps: svuint64_t,
        pcst: svuint64_t,
        pm1: svuint64_t,
    ) -> svuint64_t {
        let pg64 = svptrue_b64();
        let hi = svlsr_n_u64_x(pg64, v, u64::from(64 - k));
        let lo = svlsl_n_u64_x(pg64, v, u64::from(k));
        fold_wide_sve(hi, lo, eps, pcst, pm1)
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_assign_impl(dst: &mut [u8], src: &[u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst` and `src`.
            unsafe {
                let a = canon_sve(ld_u64(pg8, dst, off), pcst, pm1);
                let b = canon_sve(ld_u64(pg8, src, off), pcst, pm1);
                st_u64(pg8, dst, off, addmod_sve(a, b, pcst, pm1, eps));
            }
            off += vl;
        }
    }

    /// `dst += src (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn add_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "goldilocks::add_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::add_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `add_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { add_assign_impl(dst, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn sub_assign_impl(dst: &mut [u8], src: &[u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst` and `src`.
            unsafe {
                let a = canon_sve(ld_u64(pg8, dst, off), pcst, pm1);
                let b = canon_sve(ld_u64(pg8, src, off), pcst, pm1);
                st_u64(pg8, dst, off, submod_sve(a, b, eps));
            }
            off += vl;
        }
    }

    /// `dst -= src (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn sub_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "goldilocks::sub_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::sub_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `sub_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { sub_assign_impl(dst, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn sub_into_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within those slices.
            unsafe {
                let av = canon_sve(ld_u64(pg8, a, off), pcst, pm1);
                let bv = canon_sve(ld_u64(pg8, b, off), pcst, pm1);
                st_u64(pg8, dst, off, submod_sve(av, bv, eps));
            }
            off += vl;
        }
    }

    /// `dst = a - b (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn sub_into_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal("goldilocks::sub_into_sve2", "dst", dst.len(), "a", a.len());
        check_equal("goldilocks::sub_into_sve2", "dst", dst.len(), "b", b.len());
        check_elem_multiple("goldilocks::sub_into_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `sub_into_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { sub_into_impl(dst, a, b) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_gather_offsets_impl(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
        let live = dst.len();
        if live > 256 {
            for &start in offsets {
                // SAFETY: SINCE caller checked `start + live <= region.len()` for every offset,
                //         each region sub-slice has exact length `live == dst.len()`.
                // THUS:   `add_assign_impl` stays strictly in-bounds.
                unsafe { add_assign_impl(dst, &region[start as usize..start as usize + live]) };
            }
            return;
        }
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let vl = cntb();
        let mut off = 0usize;
        while off < live {
            let pg8 = svwhilelt_b8_u64(off as u64, live as u64);
            // SAFETY: SINCE `off < live == dst.len()` and `start + live <= region.len()` for all offsets,
            //         `pg8` activates only in-bounds bytes in `dst` and every `region[start..]`.
            // THUS:   `ld_u64` and `st_u64` never access out of bounds.
            unsafe {
                let mut acc = canon_sve(ld_u64(pg8, dst, off), pcst, pm1);
                for &start in offsets {
                    let s = canon_sve(
                        ld_u64(pg8, &region[start as usize..start as usize + live], off),
                        pcst,
                        pm1,
                    );
                    acc = addmod_sve(acc, s, pcst, pm1, eps);
                }
                st_u64(pg8, dst, off, acc);
            }
            off += vl;
        }
    }

    /// `dst[i] += sum(region[offset + i]) (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on out-of-range offsets, overflow, or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn add_gather_offsets_sve2(
        _token: Sve2Token,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        check_elem_multiple("goldilocks::add_gather_offsets_sve2", dst.len(), 8);
        let live = dst.len();
        for (idx, &start) in offsets.iter().enumerate() {
            let end = (start as usize)
                .checked_add(live)
                .expect("goldilocks::add_gather_offsets_sve2: offset overflow");
            assert!(
                end <= region.len(),
                "goldilocks::add_gather_offsets_sve2: offset {idx} ({start}) + {live} > {}",
                region.len(),
            );
        }
        if offsets.is_empty() || live == 0 {
            return;
        }
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and all offset ranges were validated
        //         before any write, calling `add_gather_offsets_impl` is sound.
        // THUS:   predicated SVE2 execution stays within `region` and `dst`.
        unsafe { add_gather_offsets_impl(region, dst, offsets) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_assign_scalar_impl(dst: &mut [u8], c: u64) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let cvec = svdup_n_u64(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst`.
            unsafe {
                let a = canon_sve(ld_u64(pg8, dst, off), pcst, pm1);
                st_u64(pg8, dst, off, addmod_sve(a, cvec, pcst, pm1, eps));
            }
            off += vl;
        }
    }

    /// `dst += scalar (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 8 bytes.
    #[allow(unsafe_code)]
    pub fn add_assign_scalar_sve2(_token: Sve2Token, dst: &mut [u8], value: u64) {
        check_elem_multiple("goldilocks::add_assign_scalar_sve2", dst.len(), 8);
        let c = canon_u64(value);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `add_assign_scalar_impl` is sound.
        // THUS:   every `u64` lane in `dst` is added and reduced into `0..MODULUS`.
        unsafe { add_assign_scalar_impl(dst, c) };
    }

    /// `dst -= scalar (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 8 bytes.
    #[inline]
    pub fn sub_assign_scalar_sve2(token: Sve2Token, dst: &mut [u8], value: u64) {
        let c = canon_u64(value);
        let neg = if c == 0 { 0 } else { MODULUS - c };
        add_assign_scalar_sve2(token, dst, neg);
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn canonicalize_assign_impl(dst: &mut [u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst`.
            unsafe { st_u64(pg8, dst, off, canon_sve(ld_u64(pg8, dst, off), pcst, pm1)) };
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn canonicalize_into_impl(dst: &mut [u8], src: &[u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within `src` and `dst`.
            unsafe { st_u64(pg8, dst, off, canon_sve(ld_u64(pg8, src, off), pcst, pm1)) };
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_assign_impl(dst: &mut [u8], c: u64) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let cvec = svdup_n_u64(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst`.
            unsafe {
                let d = canon_sve(ld_u64(pg8, dst, off), pcst, pm1);
                st_u64(pg8, dst, off, mulmod_sve(d, cvec, eps, pcst, pm1));
            }
            off += vl;
        }
    }

    /// `dst = coeff * dst (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 8 bytes.
    #[allow(unsafe_code)]
    pub fn mul_assign_sve2(_token: Sve2Token, dst: &mut [u8], coeff: u64) {
        check_elem_multiple("goldilocks::mul_assign_sve2", dst.len(), 8);
        let c = canon_u64(coeff);
        if c == 0 {
            dst.fill(0);
            return;
        }
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `canonicalize_assign_impl`
        //         or `mul_assign_impl` is sound.
        // THUS:   all output lanes in `dst` are strictly canonical in `0..p`.
        unsafe {
            if c == 1 {
                canonicalize_assign_impl(dst);
            } else {
                mul_assign_impl(dst, c);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_row_impl<const ACC: bool>(dst: &mut [u8], coeff: u64, src: &[u8]) {
        let c = canon_u64(coeff);
        if c == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if c == 1 {
            // SAFETY: SINCE caller checked `dst.len() == src.len()` and `Sve2` is active,
            //         calling `add_assign_impl` or `canonicalize_into_impl` is sound.
            // THUS:   updates stay strictly within `dst` and `src`.
            unsafe {
                if ACC {
                    add_assign_impl(dst, src);
                } else {
                    canonicalize_into_impl(dst, src);
                }
            }
            return;
        }
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let cvec = svdup_n_u64(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst` and `src`.
            unsafe {
                let sv = canon_sve(ld_u64(pg8, src, off), pcst, pm1);
                let prod = mulmod_sve(sv, cvec, eps, pcst, pm1);
                let out = if ACC {
                    addmod_sve(
                        canon_sve(ld_u64(pg8, dst, off), pcst, pm1),
                        prod,
                        pcst,
                        pm1,
                        eps,
                    )
                } else {
                    prod
                };
                st_u64(pg8, dst, off, out);
            }
            off += vl;
        }
    }

    /// `dst += coeff * src (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_add_sve2(_token: Sve2Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
        check_equal(
            "goldilocks::mul_add_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::mul_add_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_row_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_row_impl::<true>(dst, coeff, src) };
    }

    /// `dst = coeff * src (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_into_sve2(_token: Sve2Token, dst: &mut [u8], coeff: u64, src: &[u8]) {
        check_equal(
            "goldilocks::mul_into_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::mul_into_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_row_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_row_impl::<false>(dst, coeff, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_elementwise_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == a.len() == b.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within those slices.
            unsafe {
                let x = canon_sve(ld_u64(pg8, a, off), pcst, pm1);
                let y = canon_sve(ld_u64(pg8, b, off), pcst, pm1);
                st_u64(pg8, dst, off, mulmod_sve(x, y, eps, pcst, pm1));
            }
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_elementwise_assign_impl(dst: &mut [u8], src: &[u8]) {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within `dst` and `src`.
            unsafe {
                let x = canon_sve(ld_u64(pg8, dst, off), pcst, pm1);
                let y = canon_sve(ld_u64(pg8, src, off), pcst, pm1);
                st_u64(pg8, dst, off, mulmod_sve(x, y, eps, pcst, pm1));
            }
            off += vl;
        }
    }

    /// `dst[i] = a[i] * b[i] (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_elementwise_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "goldilocks::mul_elementwise_sve2",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "goldilocks::mul_elementwise_sve2",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("goldilocks::mul_elementwise_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_elementwise_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_elementwise_impl(dst, a, b) };
    }

    /// `dst[i] *= src[i] (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_elementwise_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "goldilocks::mul_elementwise_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::mul_elementwise_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering
        //         `mul_elementwise_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_elementwise_assign_impl(dst, src) };
    }

    /// `rows[i] (+)= coeffs[i] * src (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_scatter_sve2<const ACC: bool>(
        _token: Sve2Token,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &(impl Coeffs + ?Sized),
        src: &[u8],
    ) {
        check_elem_multiple("goldilocks::mul_scatter_sve2", row_len, 8);
        let nrows = coeffs.count();
        assert_eq!(
            rows.len(),
            nrows.checked_mul(row_len).expect("scatter overflow")
        );
        assert_eq!(src.len(), row_len);
        for (i, row) in rows.chunks_exact_mut(row_len).enumerate() {
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and each row has length `row_len == src.len()`,
            //         entering `mul_row_impl` is sound.
            // THUS:   predicated SVE2 execution stays within `row` and `src`.
            unsafe { mul_row_impl::<ACC>(row, coeffs.coeff(i), src) };
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn gather_impl<const ACC: bool>(
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        let count = coeffs.count();
        if count == 0 || (0..count).all(|t| canon_u64(coeffs.coeff(t)) == 0) {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if !ACC && count == 1 && canon_u64(coeffs.coeff(0)) == 1 {
            // SAFETY: SINCE `check_gather` validated `srcs[0].len() == dst.len()` and `Sve2` is active,
            //         calling `canonicalize_into_impl` is sound.
            // THUS:   `dst` receives canonicalized lanes of `srcs[0]`.
            unsafe { canonicalize_into_impl(dst, srcs[0]) };
            return;
        }
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `check_gather` validated `src.len() == len == dst.len()` and `off < len`,
            //         `pg8` activates only in-bounds bytes of `dst` and every `src`.
            // THUS:   `ld_u64` and `st_u64` stay strictly within bounds.
            unsafe {
                let mut acc = if ACC {
                    canon_sve(ld_u64(pg8, dst, off), pcst, pm1)
                } else {
                    svdup_n_u64(0)
                };
                for (term, &src) in srcs.iter().enumerate() {
                    let c = canon_u64(coeffs.coeff(term));
                    if c == 0 {
                        continue;
                    }
                    let s = canon_sve(ld_u64(pg8, src, off), pcst, pm1);
                    let prod = if c == 1 {
                        s
                    } else {
                        mulmod_sve(s, svdup_n_u64(c), eps, pcst, pm1)
                    };
                    acc = addmod_sve(acc, prod, pcst, pm1, eps);
                }
                st_u64(pg8, dst, off, acc);
            }
            off += vl;
        }
    }

    /// `dst += sum(coeffs[i] * srcs[i]) (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_add_gather_sve2(
        _token: Sve2Token,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("goldilocks::mul_add_gather_sve2", dst.len(), 8);
        check_gather("goldilocks::mul_add_gather_sve2", dst, coeffs.count(), srcs);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `gather_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { gather_impl::<true>(dst, coeffs, srcs) };
    }

    /// `dst = sum(coeffs[i] * srcs[i]) (mod p)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_into_gather_sve2(
        _token: Sve2Token,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("goldilocks::mul_into_gather_sve2", dst.len(), 8);
        check_gather(
            "goldilocks::mul_into_gather_sve2",
            dst,
            coeffs.count(),
            srcs,
        );
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `gather_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { gather_impl::<false>(dst, coeffs, srcs) };
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn scale_add_sve(
        sv: svuint64_t,
        coeff: u64,
        acc: svuint64_t,
        eps: svuint64_t,
        pcst: svuint64_t,
        pm1: svuint64_t,
    ) -> svuint64_t {
        let prod = if coeff == 1 {
            sv
        } else {
            mulmod_sve(sv, svdup_n_u64(coeff), eps, pcst, pm1)
        };
        addmod_sve(acc, prod, pcst, pm1, eps)
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn matrix_group_impl<M: Matrix<u64> + ?Sized, const ACC: bool>(
        rows: &mut [&mut [u8]],
        row_start: usize,
        row_len: usize,
        terms: &M,
    ) {
        let count = rows.len();
        let nterms = terms.len();
        if row_len == 0 {
            return;
        }
        if nterms == 0 {
            if !ACC {
                for r in rows.iter_mut() {
                    r.fill(0);
                }
            }
            return;
        }
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let vl = cntb();
        let mut off = 0usize;
        while off < row_len {
            let pg8 = svwhilelt_b8_u64(off as u64, row_len as u64);
            let mut acc0 = svdup_n_u64(0);
            let mut acc1 = svdup_n_u64(0);
            let mut acc2 = svdup_n_u64(0);
            let mut acc3 = svdup_n_u64(0);
            let mut active = [false; 4];
            if ACC {
                // SAFETY: SINCE `off < row_len == rows[slot].len()` and `pg8` activates only
                //         `0..(row_len - off).min(vl)` bytes, every `ld_u64` is strictly in-bounds.
                // THUS:   initialized bytes of each row load safely.
                unsafe {
                    acc0 = canon_sve(ld_u64(pg8, rows[0], off), pcst, pm1);
                    if count > 1 {
                        acc1 = canon_sve(ld_u64(pg8, rows[1], off), pcst, pm1);
                    }
                    if count > 2 {
                        acc2 = canon_sve(ld_u64(pg8, rows[2], off), pcst, pm1);
                    }
                    if count > 3 {
                        acc3 = canon_sve(ld_u64(pg8, rows[3], off), pcst, pm1);
                    }
                }
            }
            for term in 0..nterms {
                let src = terms.source(term);
                // SAFETY: SINCE caller checked `src.len() == row_len` and `off < row_len`,
                //         `pg8` activates only in-bounds bytes of `src`.
                // THUS:   `ld_u64` loads strictly within `src`.
                let sv = canon_sve(unsafe { ld_u64(pg8, src, off) }, pcst, pm1);
                let c0 = canon_u64(terms.coefficient(term, row_start));
                if c0 != 0 {
                    active[0] = true;
                    acc0 = scale_add_sve(sv, c0, acc0, eps, pcst, pm1);
                }
                if count > 1 {
                    let c1 = canon_u64(terms.coefficient(term, row_start + 1));
                    if c1 != 0 {
                        active[1] = true;
                        acc1 = scale_add_sve(sv, c1, acc1, eps, pcst, pm1);
                    }
                }
                if count > 2 {
                    let c2 = canon_u64(terms.coefficient(term, row_start + 2));
                    if c2 != 0 {
                        active[2] = true;
                        acc2 = scale_add_sve(sv, c2, acc2, eps, pcst, pm1);
                    }
                }
                if count > 3 {
                    let c3 = canon_u64(terms.coefficient(term, row_start + 3));
                    if c3 != 0 {
                        active[3] = true;
                        acc3 = scale_add_sve(sv, c3, acc3, eps, pcst, pm1);
                    }
                }
            }
            // SAFETY: SINCE `off < row_len == rows[slot].len()` and `pg8` covers only in-bounds bytes,
            //         every `st_u64` writes strictly within its row.
            // THUS:   no out-of-bounds write can occur.
            unsafe {
                if !ACC || active[0] {
                    st_u64(pg8, rows[0], off, acc0);
                }
                if count > 1 && (!ACC || active[1]) {
                    st_u64(pg8, rows[1], off, acc1);
                }
                if count > 2 && (!ACC || active[2]) {
                    st_u64(pg8, rows[2], off, acc2);
                }
                if count > 3 && (!ACC || active[3]) {
                    st_u64(pg8, rows[3], off, acc3);
                }
            }
            off += vl;
        }
    }

    /// Contiguous fused matrix multiply in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_matrix_sve2_with<M: Matrix<u64> + ?Sized, const ACC: bool>(
        _token: Sve2Token,
        dst: &mut [u8],
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("goldilocks::mul_matrix_sve2_with", row_len, 8);
        assert!(row_len == 0 || dst.len().is_multiple_of(row_len));
        if row_len == 0 || dst.is_empty() {
            return;
        }
        for t in 0..terms.len() {
            assert_eq!(terms.source(t).len(), row_len);
        }
        let nrows = dst.len() / row_len;
        let (batch4, rem) = dst.split_at_mut((nrows / 4) * 4 * row_len);
        let mut row_start = 0usize;
        for chunk in batch4.chunks_exact_mut(4 * row_len) {
            let (r0, rest) = chunk.split_at_mut(row_len);
            let (r1, rest) = rest.split_at_mut(row_len);
            let (r2, r3) = rest.split_at_mut(row_len);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and all slices have length `row_len`,
            //         entering `matrix_group_impl` is sound.
            // THUS:   predicated SVE2 execution stays within each row slice.
            unsafe {
                matrix_group_impl::<M, ACC>(&mut [r0, r1, r2, r3], row_start, row_len, terms);
            }
            row_start += 4;
        }
        if !rem.is_empty() {
            let rem_n = rem.len() / row_len;
            let (r0, rest) = rem.split_at_mut(row_len);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and remainder slices have length `row_len`,
            //         entering `matrix_group_impl` is sound.
            // THUS:   predicated SVE2 execution stays within each remainder row slice.
            unsafe {
                if rem_n == 1 {
                    matrix_group_impl::<M, ACC>(&mut [r0], row_start, row_len, terms);
                } else if rem_n == 2 {
                    matrix_group_impl::<M, ACC>(&mut [r0, rest], row_start, row_len, terms);
                } else {
                    let (r1, r2) = rest.split_at_mut(row_len);
                    matrix_group_impl::<M, ACC>(&mut [r0, r1, r2], row_start, row_len, terms);
                }
            }
        }
    }

    /// Scattered fused matrix multiply in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on bounds/overlap violations or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_matrix_at_sve2_with<
        O: RowOffsets + ?Sized,
        M: Matrix<u64> + ?Sized,
        const ACC: bool,
    >(
        _token: Sve2Token,
        buf: &mut [u8],
        offsets: &O,
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("goldilocks::mul_matrix_at_sve2_with", row_len, 8);
        check_scattered_offsets(
            "goldilocks::mul_matrix_at_sve2_with",
            buf.len(),
            row_len,
            offsets,
        );
        for t in 0..terms.len() {
            assert_eq!(terms.source(t).len(), row_len);
        }
        let nrows = offsets.len();
        if nrows == 0 || row_len == 0 {
            return;
        }
        let mut row_start = 0usize;
        while row_start < nrows {
            let count = (nrows - row_start).min(4);
            let mut starts = [0usize; 4];
            for (slot, s) in starts.iter_mut().take(count).enumerate() {
                *s = offsets.row_start(row_start + slot);
            }
            let mut slots = split_disjoint_rows_mut::<4>(buf, row_len, &starts, count);
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and `slots[..count]` are disjoint
            //         slices of length `row_len`, calling `matrix_group_impl` is sound.
            // THUS:   predicated SVE2 accesses stay strictly within each disjoint slice.
            unsafe { matrix_group_impl::<M, ACC>(&mut slots[..count], row_start, row_len, terms) };
            row_start += count;
        }
    }

    #[allow(clippy::too_many_lines, unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn butterfly_slice_sve2(
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: u64,
    ) {
        let tw = canon_u64(twiddle);
        let kind = twiddle_kind(tw);
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let eps = svdup_n_u64(EPS);
        let zero = svdup_n_u64(0);
        let cvec = svdup_n_u64(tw);
        let len = low.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == low.len() == high.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u64` and `st_u64` access strictly within `low` and `high`.
            unsafe {
                let lo_v = canon_sve(ld_u64(pg8, low, off), pcst, pm1);
                let hi_v = canon_sve(ld_u64(pg8, high, off), pcst, pm1);
                let uo;
                let ho;
                match dir {
                    ButterflyDir::Dit => match kind {
                        TwiddleKind::Zero => {
                            uo = lo_v;
                            ho = lo_v;
                        }
                        TwiddleKind::Unit => {
                            uo = addmod_sve(lo_v, hi_v, pcst, pm1, eps);
                            ho = submod_sve(lo_v, hi_v, eps);
                        }
                        TwiddleKind::NegUnit => {
                            uo = submod_sve(lo_v, hi_v, eps);
                            ho = addmod_sve(lo_v, hi_v, pcst, pm1, eps);
                        }
                        TwiddleKind::Shift(k) => {
                            let wb = shift_fold_sve(hi_v, k, eps, pcst, pm1);
                            uo = addmod_sve(lo_v, wb, pcst, pm1, eps);
                            ho = submod_sve(lo_v, wb, eps);
                        }
                        TwiddleKind::NegShift(k) => {
                            let wb = shift_fold_sve(hi_v, k, eps, pcst, pm1);
                            uo = submod_sve(lo_v, wb, eps);
                            ho = addmod_sve(lo_v, wb, pcst, pm1, eps);
                        }
                        TwiddleKind::Generic => {
                            let wb = mulmod_sve(hi_v, cvec, eps, pcst, pm1);
                            uo = addmod_sve(lo_v, wb, pcst, pm1, eps);
                            ho = submod_sve(lo_v, wb, eps);
                        }
                    },
                    ButterflyDir::Dif => {
                        let sum = addmod_sve(lo_v, hi_v, pcst, pm1, eps);
                        uo = sum;
                        match kind {
                            TwiddleKind::Zero => ho = zero,
                            TwiddleKind::Unit => ho = submod_sve(lo_v, hi_v, eps),
                            TwiddleKind::NegUnit => ho = submod_sve(hi_v, lo_v, eps),
                            TwiddleKind::Shift(k) => {
                                ho = shift_fold_sve(submod_sve(lo_v, hi_v, eps), k, eps, pcst, pm1);
                            }
                            TwiddleKind::NegShift(k) => {
                                ho = shift_fold_sve(submod_sve(hi_v, lo_v, eps), k, eps, pcst, pm1);
                            }
                            TwiddleKind::Generic => {
                                ho = mulmod_sve(submod_sve(lo_v, hi_v, eps), cvec, eps, pcst, pm1);
                            }
                        }
                    }
                    ButterflyDir::AdditiveForward => {
                        let lo_next = match kind {
                            TwiddleKind::Zero => lo_v,
                            TwiddleKind::Unit => addmod_sve(lo_v, hi_v, pcst, pm1, eps),
                            _ => addmod_sve(
                                lo_v,
                                mulmod_sve(hi_v, cvec, eps, pcst, pm1),
                                pcst,
                                pm1,
                                eps,
                            ),
                        };
                        uo = lo_next;
                        ho = addmod_sve(lo_next, hi_v, pcst, pm1, eps);
                    }
                    ButterflyDir::AdditiveInverse => {
                        let hi_next = addmod_sve(lo_v, hi_v, pcst, pm1, eps);
                        let lo_next = match kind {
                            TwiddleKind::Zero => lo_v,
                            TwiddleKind::Unit => addmod_sve(lo_v, hi_next, pcst, pm1, eps),
                            _ => addmod_sve(
                                lo_v,
                                mulmod_sve(hi_next, cvec, eps, pcst, pm1),
                                pcst,
                                pm1,
                                eps,
                            ),
                        };
                        uo = lo_next;
                        ho = hi_next;
                    }
                }
                st_u64(pg8, low, off, uo);
                st_u64(pg8, high, off, ho);
            }
            off += vl;
        }
    }

    /// Fused single-pass butterfly over `(low, high)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(private_interfaces, unsafe_code)]
    pub fn butterfly_assign_sve2(
        _token: Sve2Token,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: u64,
    ) {
        check_butterfly_pair(
            "goldilocks::butterfly_assign_sve2",
            low.len(),
            high.len(),
            8,
        );
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and geometry is validated,
        //         entering `butterfly_slice_sve2` is sound.
        // THUS:   predicated SVE2 butterfly updates stay strictly within `low` and `high`.
        unsafe { butterfly_slice_sve2(low, high, dir, twiddle) };
    }

    /// Row-batched radix-2 butterfly over `(low, high)` in Goldilocks, SVE2.
    ///
    /// # Panics
    /// Panics on bad geometry.
    #[allow(private_interfaces, unsafe_code)]
    pub fn butterfly_rows_assign_sve2(
        _token: Sve2Token,
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        n_rows: usize,
        dir: Radix2Dir,
        twiddle: impl Fn(usize) -> u64,
    ) {
        check_butterfly_rows(
            "goldilocks::butterfly_rows_assign_sve2",
            low.len(),
            high.len(),
            row_len,
            n_rows,
            8,
        );
        let bdir = radix2_dir_to_butterfly(dir);
        for (j, (lo_row, hi_row)) in low
            .chunks_exact_mut(row_len)
            .zip(high.chunks_exact_mut(row_len))
            .enumerate()
        {
            // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and each row pair has length `row_len`,
            //         entering `butterfly_slice_sve2` is sound.
            // THUS:   updates stay strictly within `lo_row` and `hi_row`.
            unsafe { butterfly_slice_sve2(lo_row, hi_row, bdir, twiddle(j)) };
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn is_zero_impl(row: &[u8]) -> bool {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let len = row.len();
        let n_elems = len / 8;
        let vl_bytes = cntb();
        let vl_elems = vl_bytes / 8;
        let mut elem_off = 0usize;
        while elem_off < n_elems {
            let pg8 = svwhilelt_b8_u64((elem_off * 8) as u64, len as u64);
            let pg64 = svwhilelt_b64_u64(elem_off as u64, n_elems as u64);
            // SAFETY: SINCE `elem_off < n_elems` and `pg8` activates only `0..(len - elem_off * 8).min(vl_bytes)`
            //         bytes within `row`, `ld_u64` reads strictly initialized memory.
            // THUS:   `svcmpne_n_u64(pg64, ...)` tests strictly the active `u64` elements.
            unsafe {
                let v = canon_sve(ld_u64(pg8, row, elem_off * 8), pcst, pm1);
                if svptest_any(pg64, svcmpne_n_u64(pg64, v, 0)) {
                    return false;
                }
            }
            elem_off += vl_elems;
        }
        true
    }

    /// Whether every `u64` lane reduces to zero modulo `p`, SVE2.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn is_zero_sve2(_token: Sve2Token, row: &[u8]) -> bool {
        check_elem_multiple("goldilocks::is_zero_sve2", row.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `is_zero_impl` is sound.
        // THUS:   predicated comparison tests all active `u64` elements in `row`.
        unsafe { is_zero_impl(row) }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn is_equal_impl(left: &[u8], right: &[u8]) -> bool {
        let pcst = svdup_n_u64(MODULUS);
        let pm1 = svdup_n_u64(PM1);
        let len = left.len();
        let n_elems = len / 8;
        let vl_bytes = cntb();
        let vl_elems = vl_bytes / 8;
        let mut elem_off = 0usize;
        while elem_off < n_elems {
            let pg8 = svwhilelt_b8_u64((elem_off * 8) as u64, len as u64);
            let pg64 = svwhilelt_b64_u64(elem_off as u64, n_elems as u64);
            // SAFETY: SINCE `elem_off < n_elems` and `left.len() == right.len() == len`,
            //         `pg8` activates strictly in-bounds bytes in both slices.
            // THUS:   `ld_u64` and `svcmpne_u64` test strictly active `u64` elements.
            unsafe {
                let a = canon_sve(ld_u64(pg8, left, elem_off * 8), pcst, pm1);
                let b = canon_sve(ld_u64(pg8, right, elem_off * 8), pcst, pm1);
                if svptest_any(pg64, svcmpne_u64(pg64, a, b)) {
                    return false;
                }
            }
            elem_off += vl_elems;
        }
        true
    }

    /// Whether corresponding raw lanes are equal modulo `p`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn is_equal_sve2(_token: Sve2Token, left: &[u8], right: &[u8]) -> bool {
        check_equal(
            "goldilocks::is_equal_sve2",
            "left",
            left.len(),
            "right",
            right.len(),
        );
        check_elem_multiple("goldilocks::is_equal_sve2", left.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `is_equal_impl` is sound.
        // THUS:   predicated comparison tests all active `u64` elements.
        unsafe { is_equal_impl(left, right) }
    }

    /// Canonicalizes raw `u64` lanes into `0..MODULUS` in place, SVE2.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(unsafe_code)]
    pub fn canonicalize_assign_sve2(_token: Sve2Token, dst: &mut [u8]) {
        check_elem_multiple("goldilocks::canonicalize_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `canonicalize_assign_impl` is sound.
        // THUS:   every `u64` lane in `dst` is canonicalized in place into `0..MODULUS`.
        unsafe { canonicalize_assign_impl(dst) };
    }
}
