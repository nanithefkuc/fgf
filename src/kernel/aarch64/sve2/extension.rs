//! Odd-characteristic extension kernels for `aarch64` SVE2 (`QuadMersenne31`).
//!
//! Operates on packed `(re, im)` `Mersenne31` pairs (8 bytes per element) across
//! arbitrary SVE vector lengths via predicated `svwhilelt_*` loops with zero
//! cached vector length, and canonicalizes every limb into `0..p`.

pub mod quad_mersenne31 {
    //! `QuadMersenne31` (`Mersenne31[i] / (i^2 + 1)`) kernels for SVE2 (`Sve2Token`).

    use simdispatch::arch::aarch64::{
        Sve2Token, svadd_u32_x, svadd_u64_x, svand_u32_x, svcmpne_n_u32, svcmpne_u32, svdup_n_u32,
        svdup_n_u64, svlsr_n_u64_x, svmin_u32_x, svmullb_u64, svmullt_u64, svptest_any,
        svptrue_b32, svptrue_b64, svreinterpret_u32_u64, svreinterpret_u64_u32, svrevw_u64_x,
        svsel_u32, svsub_u32_x, svtrn1_u32, svtrn2_u32, svuint32_t, svuint64_t, svwhilelt_b8_u64,
        svwhilelt_b32_u64,
    };

    pub use super::super::super::extension::quad_mersenne31::Coeffs;
    use super::super::super::{
        check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal, check_gather,
        check_scattered_offsets, radix2_dir_to_butterfly, split_disjoint_rows_mut,
    };
    use super::super::prime::mersenne31::{
        MODULUS as M31_MOD, addmod_sve, canon_u32, min_chain_sve, submod_sve,
    };
    use super::super::{cntb, ld_u32, st_u32};
    use crate::field::dispatch::{ButterflyDir, Radix2Dir};
    use crate::kernel::matrix_provider::{Matrix, RowOffsets};

    #[derive(Clone, Copy)]
    enum TwiddleKind {
        Zero,
        Unit,
        NegUnit,
        PosI,
        NegI,
        Generic,
    }

    fn twiddle_kind(cr: u32, ci: u32) -> TwiddleKind {
        if ci == 0 {
            if cr == 0 {
                TwiddleKind::Zero
            } else if cr == 1 {
                TwiddleKind::Unit
            } else if cr == M31_MOD - 1 {
                TwiddleKind::NegUnit
            } else {
                TwiddleKind::Generic
            }
        } else if cr == 0 && ci == 1 {
            TwiddleKind::PosI
        } else if cr == 0 && ci == M31_MOD - 1 {
            TwiddleKind::NegI
        } else {
            TwiddleKind::Generic
        }
    }

    #[inline]
    fn canon_pair(pair: [u32; 2]) -> [u32; 2] {
        [canon_u32(pair[0]), canon_u32(pair[1])]
    }

    /// Precondition: `re64 <= 2 * (M31_MOD - 1)^2` and `im64 <= 2 * (M31_MOD - 1)^2`.
    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn reduce_pair_sve(re64: svuint64_t, im64: svuint64_t, p: svuint32_t) -> svuint32_t {
        let pg32 = svptrue_b32();
        let pg64 = svptrue_b64();
        let hi_raw = svtrn1_u32(
            svreinterpret_u32_u64(svlsr_n_u64_x(pg64, re64, 31)),
            svreinterpret_u32_u64(svlsr_n_u64_x(pg64, im64, 31)),
        );
        // `re64 >> 31 <= 2*M31_MOD - 8`, so one `svmin` reduces `hi` strictly below `M31_MOD`.
        let hi = svmin_u32_x(pg32, hi_raw, svsub_u32_x(pg32, hi_raw, p));
        let lo = svand_u32_x(
            pg32,
            svtrn1_u32(svreinterpret_u32_u64(re64), svreinterpret_u32_u64(im64)),
            p,
        );
        let t = svadd_u32_x(pg32, lo, hi);
        svmin_u32_x(pg32, t, svsub_u32_x(pg32, t, p))
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn cmul_const_sve(
        x: svuint32_t,
        v_cr: svuint32_t,
        v_ci_pack: svuint32_t,
        p: svuint32_t,
    ) -> svuint32_t {
        let pg64 = svptrue_b64();
        let swap = svreinterpret_u32_u64(svrevw_u64_x(pg64, svreinterpret_u64_u32(x)));
        let re64 = svadd_u64_x(pg64, svmullb_u64(x, v_cr), svmullb_u64(swap, v_ci_pack));
        let im64 = svadd_u64_x(pg64, svmullt_u64(x, v_cr), svmullt_u64(swap, v_ci_pack));
        reduce_pair_sve(re64, im64, p)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn const_re_sve(c: [u32; 2]) -> svuint32_t {
        svdup_n_u32(c[0])
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn const_im_pack_sve(c: [u32; 2]) -> svuint32_t {
        let nci = if c[1] == 0 { 0 } else { M31_MOD - c[1] };
        svreinterpret_u32_u64(svdup_n_u64(u64::from(nci) | (u64::from(c[1]) << 32)))
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn cmul_vec_sve(a: svuint32_t, b: svuint32_t, p: svuint32_t) -> svuint32_t {
        let pg32 = svptrue_b32();
        let pg64 = svptrue_b64();
        let b_re_dup = svtrn1_u32(b, b);
        let b_im_dup = svtrn2_u32(b, b);
        let neg_b_im_raw = svsub_u32_x(pg32, p, b_im_dup);
        let neg_b_im = svmin_u32_x(pg32, neg_b_im_raw, svsub_u32_x(pg32, neg_b_im_raw, p));
        let b_im_pair = svsel_u32(pg64, neg_b_im, b_im_dup);
        let a_swap = svreinterpret_u32_u64(svrevw_u64_x(pg64, svreinterpret_u64_u32(a)));
        let re64 = svadd_u64_x(
            pg64,
            svmullb_u64(a, b_re_dup),
            svmullb_u64(a_swap, b_im_pair),
        );
        let im64 = svadd_u64_x(
            pg64,
            svmullt_u64(a, b_re_dup),
            svmullt_u64(a_swap, b_im_pair),
        );
        reduce_pair_sve(re64, im64, p)
    }

    #[target_feature(enable = "sve,sve2")]
    #[inline]
    fn imag_mul_canon_sve(v: svuint32_t, negate: bool, p: svuint32_t) -> svuint32_t {
        let pg32 = svptrue_b32();
        let pg64 = svptrue_b64();
        let swapped = svreinterpret_u32_u64(svrevw_u64_x(pg64, svreinterpret_u64_u32(v)));
        let neg = svsub_u32_x(pg32, p, swapped);
        let neg_canon = svmin_u32_x(pg32, neg, svsub_u32_x(pg32, neg, p));
        if negate {
            svsel_u32(pg64, swapped, neg_canon)
        } else {
            svsel_u32(pg64, neg_canon, swapped)
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn add_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(M31_MOD);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst` and `src`.
            unsafe {
                let dv = min_chain_sve(ld_u32(pg8, dst, off), p);
                let sv = min_chain_sve(ld_u32(pg8, src, off), p);
                st_u32(pg8, dst, off, addmod_sve(dv, sv, p));
            }
            off += vl;
        }
    }

    /// `dst += src` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn add_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "quad_mersenne31::add_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::add_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `add_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { add_assign_impl(dst, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn sub_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(M31_MOD);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len() == src.len()` and `pg8` covers
            //         `0..(len - off).min(vl)`, every active byte lane is in-bounds.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst` and `src`.
            unsafe {
                let dv = min_chain_sve(ld_u32(pg8, dst, off), p);
                let sv = min_chain_sve(ld_u32(pg8, src, off), p);
                st_u32(pg8, dst, off, submod_sve(dv, sv, p));
            }
            off += vl;
        }
    }

    /// `dst -= src` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn sub_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "quad_mersenne31::sub_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::sub_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `sub_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { sub_assign_impl(dst, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn sub_into_impl(dst: &mut [u8], a: &[u8], b: &[u8]) {
        let p = svdup_n_u32(M31_MOD);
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

    /// `dst = a - b` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn sub_into_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "quad_mersenne31::sub_into_sve2",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "quad_mersenne31::sub_into_sve2",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("quad_mersenne31::sub_into_sve2", dst.len(), 8);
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
        let p = svdup_n_u32(M31_MOD);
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

    /// `dst[i] += sum(region[offset + i])` in `QuadMersenne31`, SVE2.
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
        check_elem_multiple("quad_mersenne31::add_gather_offsets_sve2", dst.len(), 8);
        let live = dst.len();
        for (idx, &start) in offsets.iter().enumerate() {
            let end = (start as usize)
                .checked_add(live)
                .expect("quad_mersenne31::add_gather_offsets_sve2: offset overflow");
            assert!(
                end <= region.len(),
                "quad_mersenne31::add_gather_offsets_sve2: offset {idx} ({start}) + {live} > {}",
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
    unsafe fn add_assign_scalar_impl(dst: &mut [u8], c: [u32; 2]) {
        let p = svdup_n_u32(M31_MOD);
        let cvec = svreinterpret_u32_u64(svdup_n_u64(u64::from(c[0]) | (u64::from(c[1]) << 32)));
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst`.
            unsafe {
                let dv = min_chain_sve(ld_u32(pg8, dst, off), p);
                st_u32(pg8, dst, off, addmod_sve(dv, cvec, p));
            }
            off += vl;
        }
    }

    /// `dst += scalar` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn add_assign_scalar_sve2(_token: Sve2Token, dst: &mut [u8], value: [u32; 2]) {
        check_elem_multiple("quad_mersenne31::add_assign_scalar_sve2", dst.len(), 8);
        let c = canon_pair(value);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `add_assign_scalar_impl` is sound.
        // THUS:   every complex lane in `dst` is added and reduced into `0..M31_MOD`.
        unsafe { add_assign_scalar_impl(dst, c) };
    }

    /// `dst -= scalar` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[inline]
    pub fn sub_assign_scalar_sve2(token: Sve2Token, dst: &mut [u8], value: [u32; 2]) {
        let c = canon_pair(value);
        let neg = [
            if c[0] == 0 { 0 } else { M31_MOD - c[0] },
            if c[1] == 0 { 0 } else { M31_MOD - c[1] },
        ];
        add_assign_scalar_sve2(token, dst, neg);
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn canonicalize_assign_impl(dst: &mut [u8]) {
        let p = svdup_n_u32(M31_MOD);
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
        let p = svdup_n_u32(M31_MOD);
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
    unsafe fn mul_assign_impl(dst: &mut [u8], c: [u32; 2]) {
        let p = svdup_n_u32(M31_MOD);
        let v_cr = const_re_sve(c);
        let v_ci_pack = const_im_pack_sve(c);
        let len = dst.len();
        let vl = cntb();
        let mut off = 0usize;
        while off < len {
            let pg8 = svwhilelt_b8_u64(off as u64, len as u64);
            // SAFETY: SINCE `off < len == dst.len()` and `pg8` covers `0..(len - off).min(vl)`,
            //         every active byte lane is in-bounds of `dst`.
            // THUS:   `ld_u32` and `st_u32` access strictly within `dst`.
            unsafe {
                let dv = min_chain_sve(ld_u32(pg8, dst, off), p);
                st_u32(pg8, dst, off, cmul_const_sve(dv, v_cr, v_ci_pack, p));
            }
            off += vl;
        }
    }

    /// `dst = coeff * dst` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_assign_sve2(_token: Sve2Token, dst: &mut [u8], coeff: [u32; 2]) {
        check_elem_multiple("quad_mersenne31::mul_assign_sve2", dst.len(), 8);
        let c = canon_pair(coeff);
        if c == [0, 0] {
            dst.fill(0);
            return;
        }
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `canonicalize_assign_impl`
        //         or `mul_assign_impl` is sound.
        // THUS:   all output components in `dst` are strictly canonical in `0..M31_MOD`.
        unsafe {
            if c == [1, 0] {
                canonicalize_assign_impl(dst);
            } else {
                mul_assign_impl(dst, c);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_row_impl<const ACC: bool>(dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
        let c = canon_pair(coeff);
        if c == [0, 0] {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if c == [1, 0] {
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
        let p = svdup_n_u32(M31_MOD);
        let v_cr = const_re_sve(c);
        let v_ci_pack = const_im_pack_sve(c);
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
                let prod = cmul_const_sve(sv, v_cr, v_ci_pack, p);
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

    /// `dst += coeff * src` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_add_sve2(_token: Sve2Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_add_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_add_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_row_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_row_impl::<true>(dst, coeff, src) };
    }

    /// `dst = coeff * src` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_into_sve2(_token: Sve2Token, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_into_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_into_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_row_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_row_impl::<false>(dst, coeff, src) };
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_elementwise_impl(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
        let modulus = svdup_n_u32(M31_MOD);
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
                st_u32(pg8, dst, off, cmul_vec_sve(xv, yv, modulus));
            }
            off += vl;
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn mul_elementwise_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = svdup_n_u32(M31_MOD);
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
                st_u32(pg8, dst, off, cmul_vec_sve(x, y, p));
            }
            off += vl;
        }
    }

    /// `dst[i] = a[i] * b[i]` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_elementwise_sve2(_token: Sve2Token, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_elementwise_sve2",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "quad_mersenne31::mul_elementwise_sve2",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_elementwise_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `mul_elementwise_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_elementwise_impl(dst, a, b) };
    }

    /// `dst[i] *= src[i]` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_elementwise_assign_sve2(_token: Sve2Token, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_elementwise_assign_sve2",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_elementwise_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering
        //         `mul_elementwise_assign_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { mul_elementwise_assign_impl(dst, src) };
    }

    /// `rows[i] (+)= coeffs[i] * src` in `QuadMersenne31`, SVE2.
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
        check_elem_multiple("quad_mersenne31::mul_scatter_sve2", row_len, 8);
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
        if count == 0 || (0..count).all(|t| canon_pair(coeffs.coeff(t)) == [0, 0]) {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if !ACC && count == 1 && canon_pair(coeffs.coeff(0)) == [1, 0] {
            // SAFETY: SINCE `check_gather` validated `srcs[0].len() == dst.len()` and `Sve2` is active,
            //         calling `canonicalize_into_impl` is sound.
            // THUS:   `dst` receives canonicalized lanes of `srcs[0]`.
            unsafe { canonicalize_into_impl(dst, srcs[0]) };
            return;
        }
        let p = svdup_n_u32(M31_MOD);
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
                    let c = canon_pair(coeffs.coeff(term));
                    if c == [0, 0] {
                        continue;
                    }
                    let s = min_chain_sve(ld_u32(pg8, src, off), p);
                    let prod = if c == [1, 0] {
                        s
                    } else {
                        let v_cr = const_re_sve(c);
                        let v_ci_pack = const_im_pack_sve(c);
                        cmul_const_sve(s, v_cr, v_ci_pack, p)
                    };
                    acc = addmod_sve(acc, prod, p);
                }
                st_u32(pg8, dst, off, acc);
            }
            off += vl;
        }
    }

    /// `dst += sum(coeffs[i] * srcs[i])` in `QuadMersenne31`, SVE2.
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
        check_elem_multiple("quad_mersenne31::mul_add_gather_sve2", dst.len(), 8);
        check_gather(
            "quad_mersenne31::mul_add_gather_sve2",
            dst,
            coeffs.count(),
            srcs,
        );
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `gather_impl` is sound.
        // THUS:   predicated SVE2 execution over validated slices is valid.
        unsafe { gather_impl::<true>(dst, coeffs, srcs) };
    }

    /// `dst = sum(coeffs[i] * srcs[i])` in `QuadMersenne31`, SVE2.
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
        check_elem_multiple("quad_mersenne31::mul_into_gather_sve2", dst.len(), 8);
        check_gather(
            "quad_mersenne31::mul_into_gather_sve2",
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
        coeff: [u32; 2],
        acc: svuint32_t,
        p: svuint32_t,
    ) -> svuint32_t {
        let prod = if coeff == [1, 0] {
            sv
        } else {
            cmul_const_sve(sv, const_re_sve(coeff), const_im_pack_sve(coeff), p)
        };
        addmod_sve(acc, prod, p)
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn matrix_group_impl<M: Matrix<[u32; 2]> + ?Sized, const ACC: bool>(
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
        let p = svdup_n_u32(M31_MOD);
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
                let c0 = canon_pair(terms.coefficient(term, row_start));
                if c0 != [0, 0] {
                    active[0] = true;
                    acc0 = scale_add_sve(sv, c0, acc0, p);
                }
                if count > 1 {
                    let c1 = canon_pair(terms.coefficient(term, row_start + 1));
                    if c1 != [0, 0] {
                        active[1] = true;
                        acc1 = scale_add_sve(sv, c1, acc1, p);
                    }
                }
                if count > 2 {
                    let c2 = canon_pair(terms.coefficient(term, row_start + 2));
                    if c2 != [0, 0] {
                        active[2] = true;
                        acc2 = scale_add_sve(sv, c2, acc2, p);
                    }
                }
                if count > 3 {
                    let c3 = canon_pair(terms.coefficient(term, row_start + 3));
                    if c3 != [0, 0] {
                        active[3] = true;
                        acc3 = scale_add_sve(sv, c3, acc3, p);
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

    /// Contiguous fused matrix multiply in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_matrix_sve2_with<M: Matrix<[u32; 2]> + ?Sized, const ACC: bool>(
        _token: Sve2Token,
        dst: &mut [u8],
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("quad_mersenne31::mul_matrix_sve2_with", row_len, 8);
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

    /// Scattered fused matrix multiply in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on bounds/overlap violations or partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn mul_matrix_at_sve2_with<
        O: RowOffsets + ?Sized,
        M: Matrix<[u32; 2]> + ?Sized,
        const ACC: bool,
    >(
        _token: Sve2Token,
        buf: &mut [u8],
        offsets: &O,
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("quad_mersenne31::mul_matrix_at_sve2_with", row_len, 8);
        check_scattered_offsets(
            "quad_mersenne31::mul_matrix_at_sve2_with",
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
        twiddle: [u32; 2],
    ) {
        let tw = canon_pair(twiddle);
        let kind = twiddle_kind(tw[0], tw[1]);
        let modulus = svdup_n_u32(M31_MOD);
        let zero = svdup_n_u32(0);
        let v_cr = const_re_sve(tw);
        let v_ci_pack = const_im_pack_sve(tw);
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
                    ButterflyDir::Dit => match kind {
                        TwiddleKind::Zero => {
                            uo = lo_v;
                            ho = lo_v;
                        }
                        TwiddleKind::Unit => {
                            uo = addmod_sve(lo_v, hi_v, modulus);
                            ho = submod_sve(lo_v, hi_v, modulus);
                        }
                        TwiddleKind::NegUnit => {
                            uo = submod_sve(lo_v, hi_v, modulus);
                            ho = addmod_sve(lo_v, hi_v, modulus);
                        }
                        TwiddleKind::PosI => {
                            let wb = imag_mul_canon_sve(hi_v, false, modulus);
                            uo = addmod_sve(lo_v, wb, modulus);
                            ho = submod_sve(lo_v, wb, modulus);
                        }
                        TwiddleKind::NegI => {
                            let wb = imag_mul_canon_sve(hi_v, true, modulus);
                            uo = addmod_sve(lo_v, wb, modulus);
                            ho = submod_sve(lo_v, wb, modulus);
                        }
                        TwiddleKind::Generic => {
                            let wb = cmul_const_sve(hi_v, v_cr, v_ci_pack, modulus);
                            uo = addmod_sve(lo_v, wb, modulus);
                            ho = submod_sve(lo_v, wb, modulus);
                        }
                    },
                    ButterflyDir::Dif => {
                        let sum = addmod_sve(lo_v, hi_v, modulus);
                        uo = sum;
                        match kind {
                            TwiddleKind::Zero => ho = zero,
                            TwiddleKind::Unit => ho = submod_sve(lo_v, hi_v, modulus),
                            TwiddleKind::NegUnit => ho = submod_sve(hi_v, lo_v, modulus),
                            TwiddleKind::PosI => {
                                ho = imag_mul_canon_sve(
                                    submod_sve(lo_v, hi_v, modulus),
                                    false,
                                    modulus,
                                );
                            }
                            TwiddleKind::NegI => {
                                ho = imag_mul_canon_sve(
                                    submod_sve(lo_v, hi_v, modulus),
                                    true,
                                    modulus,
                                );
                            }
                            TwiddleKind::Generic => {
                                ho = cmul_const_sve(
                                    submod_sve(lo_v, hi_v, modulus),
                                    v_cr,
                                    v_ci_pack,
                                    modulus,
                                );
                            }
                        }
                    }
                    ButterflyDir::AdditiveForward => {
                        let lo_next = match kind {
                            TwiddleKind::Zero => lo_v,
                            TwiddleKind::Unit => addmod_sve(lo_v, hi_v, modulus),
                            TwiddleKind::PosI => {
                                addmod_sve(lo_v, imag_mul_canon_sve(hi_v, false, modulus), modulus)
                            }
                            TwiddleKind::NegI => {
                                addmod_sve(lo_v, imag_mul_canon_sve(hi_v, true, modulus), modulus)
                            }
                            _ => addmod_sve(
                                lo_v,
                                cmul_const_sve(hi_v, v_cr, v_ci_pack, modulus),
                                modulus,
                            ),
                        };
                        uo = lo_next;
                        ho = addmod_sve(lo_next, hi_v, modulus);
                    }
                    ButterflyDir::AdditiveInverse => {
                        let hi_next = addmod_sve(lo_v, hi_v, modulus);
                        let lo_next = match kind {
                            TwiddleKind::Zero => lo_v,
                            TwiddleKind::Unit => addmod_sve(lo_v, hi_next, modulus),
                            TwiddleKind::PosI => addmod_sve(
                                lo_v,
                                imag_mul_canon_sve(hi_next, false, modulus),
                                modulus,
                            ),
                            TwiddleKind::NegI => addmod_sve(
                                lo_v,
                                imag_mul_canon_sve(hi_next, true, modulus),
                                modulus,
                            ),
                            _ => addmod_sve(
                                lo_v,
                                cmul_const_sve(hi_next, v_cr, v_ci_pack, modulus),
                                modulus,
                            ),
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

    /// Fused single-pass butterfly over `(low, high)` in `QuadMersenne31`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(private_interfaces, unsafe_code)]
    pub fn butterfly_assign_sve2(
        _token: Sve2Token,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: [u32; 2],
    ) {
        check_butterfly_pair(
            "quad_mersenne31::butterfly_assign_sve2",
            low.len(),
            high.len(),
            8,
        );
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2` and geometry is validated,
        //         entering `butterfly_slice_sve2` is sound.
        // THUS:   predicated SVE2 butterfly updates stay strictly within `low` and `high`.
        unsafe { butterfly_slice_sve2(low, high, dir, twiddle) };
    }

    /// Row-batched radix-2 butterfly over `(low, high)` in `QuadMersenne31`, SVE2.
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
        twiddle: impl Fn(usize) -> [u32; 2],
    ) {
        check_butterfly_rows(
            "quad_mersenne31::butterfly_rows_assign_sve2",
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
        let p = svdup_n_u32(M31_MOD);
        let len = row.len();
        let n_words = len / 4;
        let vl_bytes = cntb();
        let vl_words = vl_bytes / 4;
        let mut word_off = 0usize;
        while word_off < n_words {
            let pg8 = svwhilelt_b8_u64((word_off * 4) as u64, len as u64);
            let pg32 = svwhilelt_b32_u64(word_off as u64, n_words as u64);
            // SAFETY: SINCE `word_off < n_words` and `pg8` activates only in-bounds bytes of `row`,
            //         `ld_u32` reads initialized components strictly within `row`.
            // THUS:   `svcmpne_n_u32(pg32, ...)` tests strictly the active `u32` components.
            unsafe {
                let v = min_chain_sve(ld_u32(pg8, row, word_off * 4), p);
                if svptest_any(pg32, svcmpne_n_u32(pg32, v, 0)) {
                    return false;
                }
            }
            word_off += vl_words;
        }
        true
    }

    /// Whether every element reduces to `[0, 0]` modulo `p`, SVE2.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn is_zero_sve2(_token: Sve2Token, row: &[u8]) -> bool {
        check_elem_multiple("quad_mersenne31::is_zero_sve2", row.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `is_zero_impl` is sound.
        // THUS:   predicated comparison tests all active `u32` components in `row`.
        unsafe { is_zero_impl(row) }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sve,sve2")]
    unsafe fn is_equal_impl(left: &[u8], right: &[u8]) -> bool {
        let p = svdup_n_u32(M31_MOD);
        let len = left.len();
        let n_words = len / 4;
        let vl_bytes = cntb();
        let vl_words = vl_bytes / 4;
        let mut word_off = 0usize;
        while word_off < n_words {
            let pg8 = svwhilelt_b8_u64((word_off * 4) as u64, len as u64);
            let pg32 = svwhilelt_b32_u64(word_off as u64, n_words as u64);
            // SAFETY: SINCE `word_off < n_words` and `left.len() == right.len() == len`,
            //         `pg8` activates strictly in-bounds bytes in both slices.
            // THUS:   `ld_u32` and `svcmpne_u32` test strictly active `u32` components.
            unsafe {
                let a = min_chain_sve(ld_u32(pg8, left, word_off * 4), p);
                let b = min_chain_sve(ld_u32(pg8, right, word_off * 4), p);
                if svptest_any(pg32, svcmpne_u32(pg32, a, b)) {
                    return false;
                }
            }
            word_off += vl_words;
        }
        true
    }

    /// Whether corresponding elements are equal modulo `p`, SVE2.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn is_equal_sve2(_token: Sve2Token, left: &[u8], right: &[u8]) -> bool {
        check_equal(
            "quad_mersenne31::is_equal_sve2",
            "left",
            left.len(),
            "right",
            right.len(),
        );
        check_elem_multiple("quad_mersenne31::is_equal_sve2", left.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `is_equal_impl` is sound.
        // THUS:   predicated comparison tests all active `u32` components.
        unsafe { is_equal_impl(left, right) }
    }

    /// Canonicalizes raw `(re, im)` pairs into `0..M31_MOD` in place, SVE2.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(unsafe_code)]
    pub fn canonicalize_assign_sve2(_token: Sve2Token, dst: &mut [u8]) {
        check_elem_multiple("quad_mersenne31::canonicalize_assign_sve2", dst.len(), 8);
        // SAFETY: SINCE `_token: Sve2Token` proves `FEAT_SVE2`, entering `canonicalize_assign_impl` is sound.
        // THUS:   every `u32` component in `dst` is canonicalized in place into `0..M31_MOD`.
        unsafe { canonicalize_assign_impl(dst) };
    }
}
