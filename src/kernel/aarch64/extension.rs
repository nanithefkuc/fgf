//! Odd-characteristic extension kernels for `aarch64` NEON (`QuadMersenne31`).
//!
//! Operates on packed `(re, im)` `Mersenne31` pairs (8 bytes per element, 2
//! elements per 128-bit NEON vector) and canonicalizes every limb into `0..p`
//! (Req 38 & Req 45).

pub mod quad_mersenne31 {
    //! `QuadMersenne31` (`Mersenne31[i] / (i^2 + 1)`) kernels for NEON (`NeonToken`).

    use super::super::prime::mersenne31::{
        MODULUS as M31_MOD, addmod_neon, canon_u32, min_chain_neon, submod_neon,
    };
    use super::super::{
        check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal, check_gather,
        check_scattered_offsets, radix2_dir_to_butterfly, split_disjoint_rows_mut,
    };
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

    /// Random access to `(re, im)` `QuadMersenne31` coefficients.
    pub trait Coeffs {
        /// Number of coefficients.
        fn count(&self) -> usize;
        /// `(re, im)` coefficient pair at `index`.
        fn coeff(&self, index: usize) -> [u32; 2];
    }

    impl Coeffs for [[u32; 2]] {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }
        #[inline]
        fn coeff(&self, index: usize) -> [u32; 2] {
            self[index]
        }
    }

    #[cfg(feature = "alloc")]
    impl Coeffs for alloc::vec::Vec<[u32; 2]> {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }
        #[inline]
        fn coeff(&self, index: usize) -> [u32; 2] {
            self[index]
        }
    }

    impl<const N: usize> Coeffs for [[u32; 2]; N] {
        #[inline]
        fn count(&self) -> usize {
            N
        }
        #[inline]
        fn coeff(&self, index: usize) -> [u32; 2] {
            self[index]
        }
    }

    #[inline]
    fn canon_pair(pair: [u32; 2]) -> [u32; 2] {
        [canon_u32(pair[0]), canon_u32(pair[1])]
    }

    #[inline]
    fn add_m31(a: u32, b: u32) -> u32 {
        let s = a + b;
        s.min(s.wrapping_sub(M31_MOD))
    }

    #[inline]
    fn sub_m31(a: u32, b: u32) -> u32 {
        if a >= b { a - b } else { a + M31_MOD - b }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_m31(a: u32, b: u32) -> u32 {
        let p = u64::from(a) * u64::from(b);
        let f = ((p as u32) & M31_MOD) + ((p >> 31) as u32);
        f.min(f.wrapping_sub(M31_MOD))
    }

    #[inline]
    fn mul_pair_scalar(a: [u32; 2], c: [u32; 2]) -> [u32; 2] {
        let re = sub_m31(mul_m31(a[0], c[0]), mul_m31(a[1], c[1]));
        let im = add_m31(mul_m31(a[0], c[1]), mul_m31(a[1], c[0]));
        [re, im]
    }

    #[inline]
    fn load_pair(bytes: &[u8]) -> [u32; 2] {
        [
            canon_u32(u32::from_le_bytes(bytes[0..4].try_into().unwrap())),
            canon_u32(u32::from_le_bytes(bytes[4..8].try_into().unwrap())),
        ]
    }

    #[inline]
    fn store_pair(bytes: &mut [u8], p: [u32; 2]) {
        bytes[0..4].copy_from_slice(&p[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&p[1].to_le_bytes());
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn ld32(bytes: &[u8; 16]) -> core::arch::aarch64::uint32x4_t {
        vreinterpretq_u32_u8(vld1q_u8(bytes))
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn st32(bytes: &mut [u8; 16], v: core::arch::aarch64::uint32x4_t) {
        vst1q_u8(bytes, vreinterpretq_u8_u32(v));
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn reduce_pair(
        re64: core::arch::aarch64::uint64x2_t,
        im64: core::arch::aarch64::uint64x2_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let hi = vcombine_u32(
            vmovn_u64(vshrq_n_u64::<31>(re64)),
            vmovn_u64(vshrq_n_u64::<31>(im64)),
        );
        let hi = vminq_u32(hi, vsubq_u32(hi, p));
        let lo = vandq_u32(vcombine_u32(vmovn_u64(re64), vmovn_u64(im64)), p);
        let t = vaddq_u32(lo, hi);
        let canon = vminq_u32(t, vsubq_u32(t, p));
        let flipped = vextq_u32::<2>(canon, canon);
        vzip1q_u32(canon, flipped)
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn cmul_const(
        x: core::arch::aarch64::uint32x4_t,
        cr: core::arch::aarch64::uint32x2_t,
        ci: core::arch::aarch64::uint32x2_t,
        nci: core::arch::aarch64::uint32x2_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let re_x = vget_low_u32(vuzp1q_u32(x, x));
        let im_x = vget_low_u32(vuzp2q_u32(x, x));
        let re64 = vaddq_u64(vmull_u32(re_x, cr), vmull_u32(im_x, nci));
        let im64 = vaddq_u64(vmull_u32(im_x, cr), vmull_u32(re_x, ci));
        reduce_pair(re64, im64, p)
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn cmul_vec(
        a: core::arch::aarch64::uint32x4_t,
        b: core::arch::aarch64::uint32x4_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let a_re = vget_low_u32(vuzp1q_u32(a, a));
        let a_im = vget_low_u32(vuzp2q_u32(a, a));
        let b_re = vget_low_u32(vuzp1q_u32(b, b));
        let b_im = vget_low_u32(vuzp2q_u32(b, b));
        let p2 = vget_low_u32(p);
        let neg_b_im_raw = vsub_u32(p2, b_im);
        let neg_b_im = vmin_u32(neg_b_im_raw, vsub_u32(neg_b_im_raw, p2));
        let re64 = vaddq_u64(vmull_u32(a_re, b_re), vmull_u32(a_im, neg_b_im));
        let im64 = vaddq_u64(vmull_u32(a_re, b_im), vmull_u32(a_im, b_re));
        reduce_pair(re64, im64, p)
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn imag_mul_canon(
        v: core::arch::aarch64::uint32x4_t,
        negate: bool,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let swapped = vrev64q_u32(v);
        let neg = vsubq_u32(p, swapped);
        let neg_canon = vminq_u32(neg, vsubq_u32(neg, p));
        let even32 = vld1q_u32(&[u32::MAX, 0, u32::MAX, 0]);
        if negate {
            vbslq_u32(even32, swapped, neg_canon)
        } else {
            vbslq_u32(even32, neg_canon, swapped)
        }
    }

    #[inline]
    fn tail_add_assign(dst: &mut [u8], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let a = load_pair(d);
            let b = load_pair(s);
            store_pair(d, [add_m31(a[0], b[0]), add_m31(a[1], b[1])]);
        }
    }

    #[inline]
    fn tail_sub_assign(dst: &mut [u8], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let a = load_pair(d);
            let b = load_pair(s);
            store_pair(d, [sub_m31(a[0], b[0]), sub_m31(a[1], b[1])]);
        }
    }

    #[inline]
    fn tail_sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        for ((d, x), y) in dst
            .chunks_exact_mut(8)
            .zip(a.chunks_exact(8))
            .zip(b.chunks_exact(8))
        {
            let av = load_pair(x);
            let bv = load_pair(y);
            store_pair(d, [sub_m31(av[0], bv[0]), sub_m31(av[1], bv[1])]);
        }
    }

    #[inline]
    fn tail_mul_row<const ACC: bool>(dst: &mut [u8], c: [u32; 2], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let prod = mul_pair_scalar(load_pair(s), c);
            let out = if ACC {
                let cur = load_pair(d);
                [add_m31(cur[0], prod[0]), add_m31(cur[1], prod[1])]
            } else {
                prod
            };
            store_pair(d, out);
        }
    }

    #[inline]
    fn tail_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, w: [u32; 2]) {
        let w = canon_pair(w);
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = load_pair(l);
            let v = load_pair(h);
            let add_p = |x: [u32; 2], y: [u32; 2]| [add_m31(x[0], y[0]), add_m31(x[1], y[1])];
            let sub_p = |x: [u32; 2], y: [u32; 2]| [sub_m31(x[0], y[0]), sub_m31(x[1], y[1])];
            let (uo, ho) = match dir {
                ButterflyDir::Dit => {
                    if w == [0, 0] {
                        (u, u)
                    } else if w == [1, 0] {
                        (add_p(u, v), sub_p(u, v))
                    } else {
                        let wb = mul_pair_scalar(v, w);
                        (add_p(u, wb), sub_p(u, wb))
                    }
                }
                ButterflyDir::Dif => {
                    let s = add_p(u, v);
                    if w == [0, 0] {
                        (s, [0, 0])
                    } else if w == [1, 0] {
                        (s, sub_p(u, v))
                    } else {
                        (s, mul_pair_scalar(sub_p(u, v), w))
                    }
                }
                ButterflyDir::AdditiveForward => {
                    let s = if w == [0, 0] {
                        u
                    } else if w == [1, 0] {
                        add_p(u, v)
                    } else {
                        add_p(u, mul_pair_scalar(v, w))
                    };
                    (s, add_p(s, v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_p(u, v);
                    let lo = if w == [0, 0] {
                        u
                    } else if w == [1, 0] {
                        add_p(u, s)
                    } else {
                        add_p(u, mul_pair_scalar(s, w))
                    };
                    (lo, s)
                }
            };
            store_pair(l, uo);
            store_pair(h, ho);
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn add_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = vdupq_n_u32(M31_MOD);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = min_chain_neon(ld32(d), p);
            let sv = min_chain_neon(ld32(s), p);
            st32(d, addmod_neon(dv, sv, p));
        }
        tail_add_assign(d_tail, s_tail);
    }

    /// `dst += src` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "quad_mersenne31::add_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::add_assign_neon", dst.len(), 8);
        add_assign_impl(dst, src);
    }

    /// `dst -= src` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn sub_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "quad_mersenne31::sub_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::sub_assign_neon", dst.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = min_chain_neon(ld32(d), p);
            let sv = min_chain_neon(ld32(s), p);
            st32(d, submod_neon(dv, sv, p));
        }
        tail_sub_assign(d_tail, s_tail);
    }

    /// `dst = a - b` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn sub_into_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "quad_mersenne31::sub_into_neon",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "quad_mersenne31::sub_into_neon",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("quad_mersenne31::sub_into_neon", dst.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (al, a_tail) = a.as_chunks::<16>();
        let (bl, b_tail) = b.as_chunks::<16>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let xv = min_chain_neon(ld32(x), p);
            let yv = min_chain_neon(ld32(y), p);
            st32(d, submod_neon(xv, yv, p));
        }
        tail_sub_into(d_tail, a_tail, b_tail);
    }

    /// `dst += sum(region[off..off + dst.len()])` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on overflow, out-of-bounds offset, or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_gather_offsets_neon(
        _token: archmage::NeonToken,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        check_elem_multiple("quad_mersenne31::add_gather_offsets_neon", dst.len(), 8);
        let live = dst.len();
        for (idx, &start) in offsets.iter().enumerate() {
            let end = (start as usize)
                .checked_add(live)
                .expect("quad_mersenne31::add_gather_offsets_neon: offset overflow");
            assert!(
                end <= region.len(),
                "quad_mersenne31::add_gather_offsets_neon: offset {idx} ({start}) + {live} > {}",
                region.len(),
            );
        }
        if offsets.is_empty() {
            return;
        }
        if !(16..=256).contains(&live) {
            for &start in offsets {
                add_assign_impl(dst, &region[start as usize..start as usize + live]);
            }
            return;
        }
        let p = vdupq_n_u32(M31_MOD);
        let whole = live & !15;
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        for (lane_idx, lane) in dl.iter_mut().enumerate() {
            let mut acc = min_chain_neon(ld32(lane), p);
            let off = lane_idx * 16;
            for &start in offsets {
                let s = min_chain_neon(
                    ld32(
                        region[start as usize + off..start as usize + off + 16]
                            .first_chunk()
                            .unwrap(),
                    ),
                    p,
                );
                acc = addmod_neon(acc, s, p);
            }
            st32(lane, acc);
        }
        if !d_tail.is_empty() {
            for &start in offsets {
                tail_add_assign(
                    d_tail,
                    &region[start as usize + whole..start as usize + live],
                );
            }
        }
    }

    /// `dst += scalar` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_assign_scalar_neon(_token: archmage::NeonToken, dst: &mut [u8], value: [u32; 2]) {
        check_elem_multiple("quad_mersenne31::add_assign_scalar_neon", dst.len(), 8);
        let c = canon_pair(value);
        let p = vdupq_n_u32(M31_MOD);
        let cvec = vld1q_u32(&[c[0], c[1], c[0], c[1]]);
        let (dl, tail) = dst.as_chunks_mut::<16>();
        for d in dl {
            st32(d, addmod_neon(min_chain_neon(ld32(d), p), cvec, p));
        }
        for d in tail.chunks_exact_mut(8) {
            let a = load_pair(d);
            store_pair(d, [add_m31(a[0], c[0]), add_m31(a[1], c[1])]);
        }
    }

    /// `dst -= scalar` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[inline]
    pub fn sub_assign_scalar_neon(token: archmage::NeonToken, dst: &mut [u8], value: [u32; 2]) {
        let c = canon_pair(value);
        let neg = [
            if c[0] == 0 { 0 } else { M31_MOD - c[0] },
            if c[1] == 0 { 0 } else { M31_MOD - c[1] },
        ];
        add_assign_scalar_neon(token, dst, neg);
    }

    /// `dst = coeff * dst` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: [u32; 2]) {
        check_elem_multiple("quad_mersenne31::mul_assign_neon", dst.len(), 8);
        let c = canon_pair(coeff);
        if c == [0, 0] {
            dst.fill(0);
            return;
        }
        if c == [1, 0] {
            return;
        }
        let p = vdupq_n_u32(M31_MOD);
        let (dl, tail) = dst.as_chunks_mut::<16>();
        let cr = vdup_n_u32(c[0]);
        let ci = vdup_n_u32(c[1]);
        let nci = vdup_n_u32(if c[1] == 0 { 0 } else { M31_MOD - c[1] });
        for d in dl {
            st32(d, cmul_const(min_chain_neon(ld32(d), p), cr, ci, nci, p));
        }
        for d in tail.chunks_exact_mut(8) {
            store_pair(d, mul_pair_scalar(load_pair(d), c));
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn mul_row_impl<const ACC: bool>(dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
        let c = canon_pair(coeff);
        if c == [0, 0] {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if c == [1, 0] {
            if ACC {
                add_assign_impl(dst, src);
            } else {
                dst.copy_from_slice(src);
            }
            return;
        }
        let p = vdupq_n_u32(M31_MOD);
        let cr = vdup_n_u32(c[0]);
        let ci = vdup_n_u32(c[1]);
        let nci = vdup_n_u32(if c[1] == 0 { 0 } else { M31_MOD - c[1] });
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        if ACC {
            for (d, s) in dl.iter_mut().zip(sl) {
                let dv = min_chain_neon(ld32(d), p);
                let sv = min_chain_neon(ld32(s), p);
                st32(d, addmod_neon(dv, cmul_const(sv, cr, ci, nci, p), p));
            }
        } else {
            for (d, s) in dl.iter_mut().zip(sl) {
                let sv = min_chain_neon(ld32(s), p);
                st32(d, cmul_const(sv, cr, ci, nci, p));
            }
        }
        tail_mul_row::<ACC>(d_tail, c, s_tail);
    }

    /// `dst += coeff * src` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_add_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_add_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_add_neon", dst.len(), 8);
        mul_row_impl::<true>(dst, coeff, src);
    }

    /// `dst = coeff * src` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_into_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: [u32; 2], src: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_into_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_into_neon", dst.len(), 8);
        mul_row_impl::<false>(dst, coeff, src);
    }

    /// `dst[i] = a[i] * b[i]` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_elementwise_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_elementwise_neon",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "quad_mersenne31::mul_elementwise_neon",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_elementwise_neon", dst.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (al, a_tail) = a.as_chunks::<16>();
        let (bl, b_tail) = b.as_chunks::<16>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let xv = min_chain_neon(ld32(x), p);
            let yv = min_chain_neon(ld32(y), p);
            st32(d, cmul_vec(xv, yv, p));
        }
        for ((d, x), y) in d_tail
            .chunks_exact_mut(8)
            .zip(a_tail.chunks_exact(8))
            .zip(b_tail.chunks_exact(8))
        {
            store_pair(d, mul_pair_scalar(load_pair(x), load_pair(y)));
        }
    }

    /// `dst[i] *= src[i]` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_elementwise_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "quad_mersenne31::mul_elementwise_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("quad_mersenne31::mul_elementwise_assign_neon", dst.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = min_chain_neon(ld32(d), p);
            let sv = min_chain_neon(ld32(s), p);
            st32(d, cmul_vec(dv, sv, p));
        }
        for (d, s) in d_tail.chunks_exact_mut(8).zip(s_tail.chunks_exact(8)) {
            store_pair(d, mul_pair_scalar(load_pair(d), load_pair(s)));
        }
    }

    /// `rows[i] (+)= coeffs[i] * src` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_scatter_neon<const ACC: bool>(
        _token: archmage::NeonToken,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &(impl Coeffs + ?Sized),
        src: &[u8],
    ) {
        check_elem_multiple("quad_mersenne31::mul_scatter_neon", row_len, 8);
        let nrows = coeffs.count();
        assert_eq!(
            rows.len(),
            nrows.checked_mul(row_len).expect("scatter overflow")
        );
        assert_eq!(src.len(), row_len);
        for (i, row) in rows.chunks_exact_mut(row_len).enumerate() {
            mul_row_impl::<ACC>(row, coeffs.coeff(i), src);
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn gather_impl<const ACC: bool>(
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
            dst.copy_from_slice(srcs[0]);
            return;
        }
        let p = vdupq_n_u32(M31_MOD);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        for (lane_idx, lane) in dl.iter_mut().enumerate() {
            let mut acc = if ACC {
                min_chain_neon(ld32(lane), p)
            } else {
                vdupq_n_u32(0)
            };
            let off = lane_idx * 16;
            for (term, &src) in srcs.iter().enumerate() {
                let c = canon_pair(coeffs.coeff(term));
                if c == [0, 0] {
                    continue;
                }
                let s = min_chain_neon(ld32(src[off..off + 16].first_chunk().unwrap()), p);
                let prod = if c == [1, 0] {
                    s
                } else {
                    let nci = if c[1] == 0 { 0 } else { M31_MOD - c[1] };
                    cmul_const(s, vdup_n_u32(c[0]), vdup_n_u32(c[1]), vdup_n_u32(nci), p)
                };
                acc = addmod_neon(acc, prod, p);
            }
            st32(lane, acc);
        }
        if !d_tail.is_empty() {
            let off = dl.len() * 16;
            if !ACC {
                d_tail.fill(0);
            }
            for (term, &src) in srcs.iter().enumerate() {
                let c = canon_pair(coeffs.coeff(term));
                if c != [0, 0] {
                    tail_mul_row::<true>(d_tail, c, &src[off..]);
                }
            }
        }
    }

    /// `dst += sum(coeffs[i] * srcs[i])` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_add_gather_neon(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("quad_mersenne31::mul_add_gather_neon", dst.len(), 8);
        check_gather(
            "quad_mersenne31::mul_add_gather_neon",
            dst,
            coeffs.count(),
            srcs,
        );
        gather_impl::<true>(dst, coeffs, srcs);
    }

    /// `dst = sum(coeffs[i] * srcs[i])` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_into_gather_neon(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("quad_mersenne31::mul_into_gather_neon", dst.len(), 8);
        check_gather(
            "quad_mersenne31::mul_into_gather_neon",
            dst,
            coeffs.count(),
            srcs,
        );
        gather_impl::<false>(dst, coeffs, srcs);
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn matrix_group_impl<M: Matrix<[u32; 2]> + ?Sized, const ACC: bool>(
        rows: &mut [&mut [u8]],
        row_start: usize,
        row_len: usize,
        terms: &M,
    ) {
        let count = rows.len();
        let nterms = terms.len();
        let p = vdupq_n_u32(M31_MOD);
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
        let vector_len = row_len & !15;
        let mut offset = 0usize;
        while offset < vector_len {
            let mut acc = [vdupq_n_u32(0); 4];
            let mut active = [false; 4];
            if ACC {
                for (slot, row) in rows.iter().enumerate() {
                    acc[slot] =
                        min_chain_neon(ld32(row[offset..offset + 16].first_chunk().unwrap()), p);
                }
            }
            for term in 0..nterms {
                let src = terms.source(term);
                let sv = min_chain_neon(ld32(src[offset..offset + 16].first_chunk().unwrap()), p);
                for (slot, acc_slot) in acc.iter_mut().take(count).enumerate() {
                    let c = canon_pair(terms.coefficient(term, row_start + slot));
                    if c == [0, 0] {
                        continue;
                    }
                    active[slot] = true;
                    let prod = if c == [1, 0] {
                        sv
                    } else {
                        let nci = if c[1] == 0 { 0 } else { M31_MOD - c[1] };
                        cmul_const(sv, vdup_n_u32(c[0]), vdup_n_u32(c[1]), vdup_n_u32(nci), p)
                    };
                    *acc_slot = addmod_neon(*acc_slot, prod, p);
                }
            }
            for (slot, row) in rows.iter_mut().enumerate() {
                if !ACC || active[slot] {
                    st32(
                        row[offset..offset + 16].first_chunk_mut().unwrap(),
                        acc[slot],
                    );
                }
            }
            offset += 16;
        }
        if vector_len < row_len {
            for (slot, row) in rows.iter_mut().enumerate() {
                let tail = &mut row[vector_len..];
                if !ACC {
                    tail.fill(0);
                }
                for term in 0..nterms {
                    let c = canon_pair(terms.coefficient(term, row_start + slot));
                    if c != [0, 0] {
                        tail_mul_row::<true>(tail, c, &terms.source(term)[vector_len..]);
                    }
                }
            }
        }
    }

    /// Contiguous fused matrix multiply in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_matrix_neon_with<M: Matrix<[u32; 2]> + ?Sized, const ACC: bool>(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("quad_mersenne31::mul_matrix_neon", row_len, 8);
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
            matrix_group_impl::<M, ACC>(&mut [r0, r1, r2, r3], row_start, row_len, terms);
            row_start += 4;
        }
        if !rem.is_empty() {
            let rem_n = rem.len() / row_len;
            let (r0, rest) = rem.split_at_mut(row_len);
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

    /// Scattered fused matrix multiply in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on bounds/overlap violations or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_matrix_at_neon_with<
        O: RowOffsets + ?Sized,
        M: Matrix<[u32; 2]> + ?Sized,
        const ACC: bool,
    >(
        _token: archmage::NeonToken,
        buf: &mut [u8],
        offsets: &O,
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("quad_mersenne31::mul_matrix_at_neon", row_len, 8);
        check_scattered_offsets(
            "quad_mersenne31::mul_matrix_at_neon",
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
            matrix_group_impl::<M, ACC>(&mut slots[..count], row_start, row_len, terms);
            row_start += count;
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn butterfly_slice_neon(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: [u32; 2]) {
        let w = canon_pair(twiddle);
        let kind = twiddle_kind(w[0], w[1]);
        let p = vdupq_n_u32(M31_MOD);
        let zero = vdupq_n_u32(0);
        let cr = vdup_n_u32(w[0]);
        let ci = vdup_n_u32(w[1]);
        let nci = vdup_n_u32(if w[1] == 0 { 0 } else { M31_MOD - w[1] });
        let (ll, lt) = low.as_chunks_mut::<16>();
        let (hl, ht) = high.as_chunks_mut::<16>();
        for (dl, dh) in ll.iter_mut().zip(hl) {
            let u = min_chain_neon(ld32(dl), p);
            let v = min_chain_neon(ld32(dh), p);
            let (uo, ho) = match dir {
                ButterflyDir::Dit => match kind {
                    TwiddleKind::Zero => (u, u),
                    TwiddleKind::Unit => (addmod_neon(u, v, p), submod_neon(u, v, p)),
                    TwiddleKind::NegUnit => (submod_neon(u, v, p), addmod_neon(u, v, p)),
                    TwiddleKind::PosI => {
                        let wb = imag_mul_canon(v, false, p);
                        (addmod_neon(u, wb, p), submod_neon(u, wb, p))
                    }
                    TwiddleKind::NegI => {
                        let wb = imag_mul_canon(v, true, p);
                        (addmod_neon(u, wb, p), submod_neon(u, wb, p))
                    }
                    TwiddleKind::Generic => {
                        let wb = cmul_const(v, cr, ci, nci, p);
                        (addmod_neon(u, wb, p), submod_neon(u, wb, p))
                    }
                },
                ButterflyDir::Dif => {
                    let s = addmod_neon(u, v, p);
                    match kind {
                        TwiddleKind::Zero => (s, zero),
                        TwiddleKind::Unit => (s, submod_neon(u, v, p)),
                        TwiddleKind::NegUnit => (s, submod_neon(v, u, p)),
                        TwiddleKind::PosI => (s, imag_mul_canon(submod_neon(u, v, p), false, p)),
                        TwiddleKind::NegI => (s, imag_mul_canon(submod_neon(u, v, p), true, p)),
                        TwiddleKind::Generic => {
                            (s, cmul_const(submod_neon(u, v, p), cr, ci, nci, p))
                        }
                    }
                }
                ButterflyDir::AdditiveForward => {
                    let s = match kind {
                        TwiddleKind::Zero => u,
                        TwiddleKind::Unit => addmod_neon(u, v, p),
                        TwiddleKind::PosI => addmod_neon(u, imag_mul_canon(v, false, p), p),
                        TwiddleKind::NegI => addmod_neon(u, imag_mul_canon(v, true, p), p),
                        _ => addmod_neon(u, cmul_const(v, cr, ci, nci, p), p),
                    };
                    (s, addmod_neon(s, v, p))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = addmod_neon(u, v, p);
                    let lo = match kind {
                        TwiddleKind::Zero => u,
                        TwiddleKind::Unit => addmod_neon(u, s, p),
                        TwiddleKind::PosI => addmod_neon(u, imag_mul_canon(s, false, p), p),
                        TwiddleKind::NegI => addmod_neon(u, imag_mul_canon(s, true, p), p),
                        _ => addmod_neon(u, cmul_const(s, cr, ci, nci, p), p),
                    };
                    (lo, s)
                }
            };
            st32(dl, uo);
            st32(dh, ho);
        }
        tail_butterfly(lt, ht, dir, w);
    }

    /// Fused single-pass butterfly over `(low, high)` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn butterfly_assign_neon(
        _token: archmage::NeonToken,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: [u32; 2],
    ) {
        check_butterfly_pair(
            "quad_mersenne31::butterfly_assign_neon",
            low.len(),
            high.len(),
            8,
        );
        butterfly_slice_neon(low, high, dir, twiddle);
    }

    /// Row-batched radix-2 butterfly over `(low, high)` in `QuadMersenne31`, NEON.
    ///
    /// # Panics
    /// Panics on bad geometry.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn butterfly_rows_assign_neon(
        _token: archmage::NeonToken,
        low: &mut [u8],
        high: &mut [u8],
        row_len: usize,
        n_rows: usize,
        dir: Radix2Dir,
        twiddle: impl Fn(usize) -> [u32; 2],
    ) {
        check_butterfly_rows(
            "quad_mersenne31::butterfly_rows_assign_neon",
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
            butterfly_slice_neon(lo_row, hi_row, bdir, twiddle(j));
        }
    }

    /// Whether every raw pair in `row` is zero modulo `p`, NEON.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn is_zero_neon(_token: archmage::NeonToken, row: &[u8]) -> bool {
        check_elem_multiple("quad_mersenne31::is_zero_neon", row.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (lanes, tail) = row.as_chunks::<16>();
        for lane in lanes {
            let v = min_chain_neon(ld32(lane), p);
            if vmaxvq_u32(v) != 0 {
                return false;
            }
        }
        tail.chunks_exact(8).all(|pair| load_pair(pair) == [0, 0])
    }

    /// Whether corresponding pairs in `left` and `right` are equal modulo `p`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn is_equal_neon(_token: archmage::NeonToken, left: &[u8], right: &[u8]) -> bool {
        check_equal(
            "quad_mersenne31::is_equal_neon",
            "left",
            left.len(),
            "right",
            right.len(),
        );
        check_elem_multiple("quad_mersenne31::is_equal_neon", left.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (ll, l_tail) = left.as_chunks::<16>();
        let (rl, r_tail) = right.as_chunks::<16>();
        for (l, r) in ll.iter().zip(rl) {
            let a = min_chain_neon(ld32(l), p);
            let b = min_chain_neon(ld32(r), p);
            if vmaxvq_u32(veorq_u32(a, b)) != 0 {
                return false;
            }
        }
        l_tail
            .chunks_exact(8)
            .zip(r_tail.chunks_exact(8))
            .all(|(l, r)| load_pair(l) == load_pair(r))
    }

    /// Canonicalizes raw `(re, im)` pairs in place, NEON.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn canonicalize_assign_neon(_token: archmage::NeonToken, dst: &mut [u8]) {
        check_elem_multiple("quad_mersenne31::canonicalize_assign_neon", dst.len(), 8);
        let p = vdupq_n_u32(M31_MOD);
        let (lanes, tail) = dst.as_chunks_mut::<16>();
        for lane in lanes {
            st32(lane, min_chain_neon(ld32(lane), p));
        }
        for pair in tail.chunks_exact_mut(8) {
            store_pair(pair, load_pair(pair));
        }
    }
}
