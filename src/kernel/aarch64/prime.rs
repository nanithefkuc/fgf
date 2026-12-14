//! Prime-field fold kernels for `aarch64` NEON (`Mersenne31` and `Goldilocks`).
//!
//! Every kernel accepts arbitrary raw lane words (including non-canonical
//! aliases such as `p`, `p + 1`, `0x8000...`, `0xffff...`) and produces
//! strictly canonical outputs in `0..p` (Req 38 & Req 45).

pub mod mersenne31 {
    //! Mersenne31 (`p = 2^31 - 1`, `u32` lanes) kernels for NEON (`NeonToken`).

    use super::super::{
        check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal, check_gather,
        check_scattered_offsets, radix2_dir_to_butterfly, split_disjoint_rows_mut,
    };
    use crate::field::dispatch::{ButterflyDir, Radix2Dir};
    use crate::kernel::matrix_provider::{Matrix, RowOffsets};

    /// The Mersenne31 prime modulus `2^31 - 1`.
    pub const MODULUS: u32 = 0x7FFF_FFFF;

    /// Canonicalizes an arbitrary raw `u32` into `0..MODULUS`.
    #[inline]
    #[must_use]
    pub const fn canon_u32(x: u32) -> u32 {
        let u = if x < x.wrapping_sub(MODULUS) {
            x
        } else {
            x.wrapping_sub(MODULUS)
        };
        if u < u.wrapping_sub(MODULUS) {
            u
        } else {
            u.wrapping_sub(MODULUS)
        }
    }

    #[inline]
    fn add_u32(a: u32, b: u32) -> u32 {
        let s = a + b;
        s.min(s.wrapping_sub(MODULUS))
    }

    #[inline]
    fn sub_u32(a: u32, b: u32) -> u32 {
        if a >= b { a - b } else { a + MODULUS - b }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_u32(a: u32, b: u32) -> u32 {
        let p = u64::from(a) * u64::from(b);
        let fold = ((p as u32) & MODULUS) + ((p >> 31) as u32);
        fold.min(fold.wrapping_sub(MODULUS))
    }

    /// Random access to `u32` Mersenne31 coefficients for scatter/gather kernels.
    pub trait Coeffs {
        /// Number of coefficients.
        fn count(&self) -> usize;
        /// Coefficient word at `index`.
        fn coeff(&self, index: usize) -> u32;
    }

    impl Coeffs for [u32] {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }
        #[inline]
        fn coeff(&self, index: usize) -> u32 {
            self[index]
        }
    }

    #[cfg(feature = "alloc")]
    impl Coeffs for alloc::vec::Vec<u32> {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }
        #[inline]
        fn coeff(&self, index: usize) -> u32 {
            self[index]
        }
    }

    impl<const N: usize> Coeffs for [u32; N] {
        #[inline]
        fn count(&self) -> usize {
            N
        }
        #[inline]
        fn coeff(&self, index: usize) -> u32 {
            self[index]
        }
    }

    /// Canonicalizes four raw `u32` lanes into `0..MODULUS` in two `vminq_u32` steps.
    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    pub(crate) fn min_chain_neon(
        x: core::arch::aarch64::uint32x4_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let u = vminq_u32(x, vsubq_u32(x, p));
        vminq_u32(u, vsubq_u32(u, p))
    }

    /// `a + b (mod p)` for canonical (`< MODULUS`) `u32` lanes.
    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    pub(crate) fn addmod_neon(
        a: core::arch::aarch64::uint32x4_t,
        b: core::arch::aarch64::uint32x4_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let sum = vaddq_u32(a, b);
        vminq_u32(sum, vsubq_u32(sum, p))
    }

    /// `a - b (mod p)` for canonical (`< MODULUS`) `u32` lanes.
    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    pub(crate) fn submod_neon(
        a: core::arch::aarch64::uint32x4_t,
        b: core::arch::aarch64::uint32x4_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let diff = vsubq_u32(a, b);
        vminq_u32(diff, vaddq_u32(diff, p))
    }

    /// `a * b (mod p)` over four canonical `u32` lanes (`0..=p`).
    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    pub(crate) fn mulmod_neon(
        a: core::arch::aarch64::uint32x4_t,
        b: core::arch::aarch64::uint32x4_t,
        p: core::arch::aarch64::uint32x4_t,
    ) -> core::arch::aarch64::uint32x4_t {
        let p64 = vdupq_n_u64(u64::from(MODULUS));
        let lo_p = vmull_u32(vget_low_u32(a), vget_low_u32(b));
        let hi_p = vmull_high_u32(a, b);
        let fold_lo = vaddq_u64(vandq_u64(lo_p, p64), vshrq_n_u64::<31>(lo_p));
        let fold_hi = vaddq_u64(vandq_u64(hi_p, p64), vshrq_n_u64::<31>(hi_p));
        let u = vcombine_u32(vmovn_u64(fold_lo), vmovn_u64(fold_hi));
        vminq_u32(u, vsubq_u32(u, p))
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

    #[inline]
    fn tail_add_assign(dst: &mut [u8], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let a = canon_u32(u32::from_le_bytes(d.try_into().unwrap()));
            let b = canon_u32(u32::from_le_bytes(s.try_into().unwrap()));
            d.copy_from_slice(&add_u32(a, b).to_le_bytes());
        }
    }

    #[inline]
    fn tail_sub_assign(dst: &mut [u8], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let a = canon_u32(u32::from_le_bytes(d.try_into().unwrap()));
            let b = canon_u32(u32::from_le_bytes(s.try_into().unwrap()));
            d.copy_from_slice(&sub_u32(a, b).to_le_bytes());
        }
    }

    #[inline]
    fn tail_sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        for ((d, x), y) in dst
            .chunks_exact_mut(4)
            .zip(a.chunks_exact(4))
            .zip(b.chunks_exact(4))
        {
            let av = canon_u32(u32::from_le_bytes(x.try_into().unwrap()));
            let bv = canon_u32(u32::from_le_bytes(y.try_into().unwrap()));
            d.copy_from_slice(&sub_u32(av, bv).to_le_bytes());
        }
    }

    #[inline]
    fn tail_mul_row<const ACC: bool>(dst: &mut [u8], c: u32, src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let sv = canon_u32(u32::from_le_bytes(s.try_into().unwrap()));
            let p = mul_u32(sv, c);
            let out = if ACC {
                add_u32(canon_u32(u32::from_le_bytes(d.try_into().unwrap())), p)
            } else {
                p
            };
            d.copy_from_slice(&out.to_le_bytes());
        }
    }

    #[inline]
    fn tail_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, w: u32) {
        let w = canon_u32(w);
        for (l, h) in low.chunks_exact_mut(4).zip(high.chunks_exact_mut(4)) {
            let u = canon_u32(u32::from_le_bytes(l.try_into().unwrap()));
            let v = canon_u32(u32::from_le_bytes(h.try_into().unwrap()));
            let (uo, ho) = match dir {
                ButterflyDir::Dit => {
                    if w == 0 {
                        (u, u)
                    } else if w == 1 {
                        (add_u32(u, v), sub_u32(u, v))
                    } else if w == MODULUS - 1 {
                        (sub_u32(u, v), add_u32(u, v))
                    } else {
                        let wb = mul_u32(v, w);
                        (add_u32(u, wb), sub_u32(u, wb))
                    }
                }
                ButterflyDir::Dif => {
                    let s = add_u32(u, v);
                    if w == 0 {
                        (s, 0)
                    } else if w == 1 {
                        (s, sub_u32(u, v))
                    } else if w == MODULUS - 1 {
                        (s, sub_u32(v, u))
                    } else {
                        (s, mul_u32(sub_u32(u, v), w))
                    }
                }
                ButterflyDir::AdditiveForward => {
                    let s = if w == 0 {
                        u
                    } else if w == 1 {
                        add_u32(u, v)
                    } else {
                        add_u32(u, mul_u32(v, w))
                    };
                    (s, add_u32(s, v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u32(u, v);
                    let lo = if w == 0 {
                        u
                    } else if w == 1 {
                        add_u32(u, s)
                    } else {
                        add_u32(u, mul_u32(s, w))
                    };
                    (lo, s)
                }
            };
            l.copy_from_slice(&uo.to_le_bytes());
            h.copy_from_slice(&ho.to_le_bytes());
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn add_assign_impl(dst: &mut [u8], src: &[u8]) {
        let p = vdupq_n_u32(MODULUS);
        let (dt, dr) = dst.as_chunks_mut::<64>();
        let (st, sr) = src.as_chunks::<64>();
        for (d_tile, s_tile) in dt.iter_mut().zip(st) {
            let (dl, _) = d_tile.as_chunks_mut::<16>();
            let (sl, _) = s_tile.as_chunks::<16>();
            for (d, s) in dl.iter_mut().zip(sl) {
                let dv = min_chain_neon(ld32(d), p);
                let sv = min_chain_neon(ld32(s), p);
                st32(d, addmod_neon(dv, sv, p));
            }
        }
        let (dl, d_tail) = dr.as_chunks_mut::<16>();
        let (sl, s_tail) = sr.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = min_chain_neon(ld32(d), p);
            let sv = min_chain_neon(ld32(s), p);
            st32(d, addmod_neon(dv, sv, p));
        }
        tail_add_assign(d_tail, s_tail);
    }

    /// `dst += src (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "mersenne31::add_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::add_assign_neon", dst.len(), 4);
        add_assign_impl(dst, src);
    }

    /// `dst -= src (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn sub_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "mersenne31::sub_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::sub_assign_neon", dst.len(), 4);
        let p = vdupq_n_u32(MODULUS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = min_chain_neon(ld32(d), p);
            let sv = min_chain_neon(ld32(s), p);
            st32(d, submod_neon(dv, sv, p));
        }
        tail_sub_assign(d_tail, s_tail);
    }

    /// `dst = a - b (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn sub_into_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal("mersenne31::sub_into_neon", "dst", dst.len(), "a", a.len());
        check_equal("mersenne31::sub_into_neon", "dst", dst.len(), "b", b.len());
        check_elem_multiple("mersenne31::sub_into_neon", dst.len(), 4);
        let p = vdupq_n_u32(MODULUS);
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

    /// `dst += sum(region[off..off + dst.len()]) (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if any `offset + dst.len()` overflows or exceeds `region.len()`, or if
    /// `dst.len()` is not a multiple of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_gather_offsets_neon(
        _token: archmage::NeonToken,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        check_elem_multiple("mersenne31::add_gather_offsets_neon", dst.len(), 4);
        let live = dst.len();
        for (idx, &start) in offsets.iter().enumerate() {
            let end = (start as usize)
                .checked_add(live)
                .expect("mersenne31::add_gather_offsets_neon: offset overflow");
            assert!(
                end <= region.len(),
                "mersenne31::add_gather_offsets_neon: offset {idx} ({start}) + {live} > {}",
                region.len(),
            );
        }
        if offsets.is_empty() {
            return;
        }
        let p = vdupq_n_u32(MODULUS);
        if !(16..=256).contains(&live) {
            for &start in offsets {
                add_assign_impl(dst, &region[start as usize..start as usize + live]);
            }
            return;
        }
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

    /// `dst += scalar (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_assign_scalar_neon(_token: archmage::NeonToken, dst: &mut [u8], value: u32) {
        check_elem_multiple("mersenne31::add_assign_scalar_neon", dst.len(), 4);
        let p = vdupq_n_u32(MODULUS);
        let c = canon_u32(value);
        let cvec = vdupq_n_u32(c);
        let (dl, tail) = dst.as_chunks_mut::<16>();
        for d in dl {
            st32(d, addmod_neon(min_chain_neon(ld32(d), p), cvec, p));
        }
        for d in tail.chunks_exact_mut(4) {
            let a = canon_u32(u32::from_le_bytes(d.try_into().unwrap()));
            d.copy_from_slice(&add_u32(a, c).to_le_bytes());
        }
    }

    /// `dst -= scalar (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 4 bytes.
    #[inline]
    pub fn sub_assign_scalar_neon(token: archmage::NeonToken, dst: &mut [u8], value: u32) {
        let c = canon_u32(value);
        let neg = if c == 0 { 0 } else { MODULUS - c };
        add_assign_scalar_neon(token, dst, neg);
    }

    /// `dst = coeff * dst (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if `dst.len()` is not a multiple of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: u32) {
        check_elem_multiple("mersenne31::mul_assign_neon", dst.len(), 4);
        let c = canon_u32(coeff);
        if c == 0 {
            dst.fill(0);
            return;
        }
        if c == 1 {
            return;
        }
        let p = vdupq_n_u32(MODULUS);
        let (dl, tail) = dst.as_chunks_mut::<16>();
        let cvec = vdupq_n_u32(c);
        for d in dl {
            st32(d, mulmod_neon(min_chain_neon(ld32(d), p), cvec, p));
        }
        for d in tail.chunks_exact_mut(4) {
            let x = canon_u32(u32::from_le_bytes(d.try_into().unwrap()));
            d.copy_from_slice(&mul_u32(x, c).to_le_bytes());
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn mul_row_impl<const ACC: bool>(dst: &mut [u8], coeff: u32, src: &[u8]) {
        let c = canon_u32(coeff);
        if c == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if c == 1 {
            if ACC {
                add_assign_impl(dst, src);
            } else {
                dst.copy_from_slice(src);
            }
            return;
        }
        let p = vdupq_n_u32(MODULUS);
        let cvec = vdupq_n_u32(c);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        if ACC {
            for (d, s) in dl.iter_mut().zip(sl) {
                let dv = min_chain_neon(ld32(d), p);
                let sv = min_chain_neon(ld32(s), p);
                let prod = mulmod_neon(sv, cvec, p);
                st32(d, addmod_neon(dv, prod, p));
            }
        } else {
            for (d, s) in dl.iter_mut().zip(sl) {
                let sv = min_chain_neon(ld32(s), p);
                st32(d, mulmod_neon(sv, cvec, p));
            }
        }
        tail_mul_row::<ACC>(d_tail, c, s_tail);
    }

    /// `dst += coeff * src (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_add_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: u32, src: &[u8]) {
        check_equal(
            "mersenne31::mul_add_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::mul_add_neon", dst.len(), 4);
        mul_row_impl::<true>(dst, coeff, src);
    }

    /// `dst = coeff * src (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_into_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: u32, src: &[u8]) {
        check_equal(
            "mersenne31::mul_into_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::mul_into_neon", dst.len(), 4);
        mul_row_impl::<false>(dst, coeff, src);
    }

    /// `dst[i] = a[i] * b[i] (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_elementwise_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "mersenne31::mul_elementwise_neon",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "mersenne31::mul_elementwise_neon",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("mersenne31::mul_elementwise_neon", dst.len(), 4);
        let p = vdupq_n_u32(MODULUS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (al, a_tail) = a.as_chunks::<16>();
        let (bl, b_tail) = b.as_chunks::<16>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let xv = min_chain_neon(ld32(x), p);
            let yv = min_chain_neon(ld32(y), p);
            st32(d, mulmod_neon(xv, yv, p));
        }
        for ((d, x), y) in d_tail
            .chunks_exact_mut(4)
            .zip(a_tail.chunks_exact(4))
            .zip(b_tail.chunks_exact(4))
        {
            let xv = canon_u32(u32::from_le_bytes(x.try_into().unwrap()));
            let yv = canon_u32(u32::from_le_bytes(y.try_into().unwrap()));
            d.copy_from_slice(&mul_u32(xv, yv).to_le_bytes());
        }
    }

    /// `dst[i] *= src[i] (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_elementwise_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "mersenne31::mul_elementwise_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("mersenne31::mul_elementwise_assign_neon", dst.len(), 4);
        let p = vdupq_n_u32(MODULUS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = min_chain_neon(ld32(d), p);
            let sv = min_chain_neon(ld32(s), p);
            st32(d, mulmod_neon(dv, sv, p));
        }
        for (d, s) in d_tail.chunks_exact_mut(4).zip(s_tail.chunks_exact(4)) {
            let dv = canon_u32(u32::from_le_bytes(d.try_into().unwrap()));
            let sv = canon_u32(u32::from_le_bytes(s.try_into().unwrap()));
            d.copy_from_slice(&mul_u32(dv, sv).to_le_bytes());
        }
    }

    /// `rows[i] (+)= coeffs[i] * src (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 4-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_scatter_neon<const ACC: bool>(
        _token: archmage::NeonToken,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &(impl Coeffs + ?Sized),
        src: &[u8],
    ) {
        check_elem_multiple("mersenne31::mul_scatter_neon", row_len, 4);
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
        if count == 0 || (0..count).all(|t| canon_u32(coeffs.coeff(t)) == 0) {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if !ACC && count == 1 && canon_u32(coeffs.coeff(0)) == 1 {
            dst.copy_from_slice(srcs[0]);
            return;
        }
        let p = vdupq_n_u32(MODULUS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        for (lane_idx, lane) in dl.iter_mut().enumerate() {
            let mut acc = if ACC {
                min_chain_neon(ld32(lane), p)
            } else {
                vdupq_n_u32(0)
            };
            let off = lane_idx * 16;
            for (term, &src) in srcs.iter().enumerate() {
                let c = canon_u32(coeffs.coeff(term));
                if c == 0 {
                    continue;
                }
                let s = min_chain_neon(ld32(src[off..off + 16].first_chunk().unwrap()), p);
                let prod = if c == 1 {
                    s
                } else {
                    mulmod_neon(s, vdupq_n_u32(c), p)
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
                let c = canon_u32(coeffs.coeff(term));
                if c != 0 {
                    tail_mul_row::<true>(d_tail, c, &src[off..]);
                }
            }
        }
    }

    /// `dst += sum(coeffs[i] * srcs[i]) (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 4-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_add_gather_neon(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("mersenne31::mul_add_gather_neon", dst.len(), 4);
        check_gather("mersenne31::mul_add_gather_neon", dst, coeffs.count(), srcs);
        gather_impl::<true>(dst, coeffs, srcs);
    }

    /// `dst = sum(coeffs[i] * srcs[i]) (mod p)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 4-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_into_gather_neon(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        coeffs: &(impl Coeffs + ?Sized),
        srcs: &[&[u8]],
    ) {
        check_elem_multiple("mersenne31::mul_into_gather_neon", dst.len(), 4);
        check_gather(
            "mersenne31::mul_into_gather_neon",
            dst,
            coeffs.count(),
            srcs,
        );
        gather_impl::<false>(dst, coeffs, srcs);
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn matrix_group_impl<M: Matrix<u32> + ?Sized, const ACC: bool>(
        rows: &mut [&mut [u8]],
        row_start: usize,
        row_len: usize,
        terms: &M,
    ) {
        let count = rows.len();
        let nterms = terms.len();
        let p = vdupq_n_u32(MODULUS);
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
                    let c = canon_u32(terms.coefficient(term, row_start + slot));
                    if c == 0 {
                        continue;
                    }
                    active[slot] = true;
                    let prod = if c == 1 {
                        sv
                    } else {
                        mulmod_neon(sv, vdupq_n_u32(c), p)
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
                    let c = canon_u32(terms.coefficient(term, row_start + slot));
                    if c != 0 {
                        tail_mul_row::<true>(tail, c, &terms.source(term)[vector_len..]);
                    }
                }
            }
        }
    }

    /// Contiguous fused matrix multiply in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 4-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_matrix_neon_with<M: Matrix<u32> + ?Sized, const ACC: bool>(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("mersenne31::mul_matrix_neon", row_len, 4);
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

    /// Scattered fused matrix multiply in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics on bounds/overlap violations or partial 4-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_matrix_at_neon_with<
        O: RowOffsets + ?Sized,
        M: Matrix<u32> + ?Sized,
        const ACC: bool,
    >(
        _token: archmage::NeonToken,
        buf: &mut [u8],
        offsets: &O,
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("mersenne31::mul_matrix_at_neon", row_len, 4);
        check_scattered_offsets(
            "mersenne31::mul_matrix_at_neon",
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
    fn butterfly_slice_neon(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: u32) {
        let w = canon_u32(twiddle);
        let p = vdupq_n_u32(MODULUS);
        let zero = vdupq_n_u32(0);
        let wvec = vdupq_n_u32(w);
        let (ll, lt) = low.as_chunks_mut::<16>();
        let (hl, ht) = high.as_chunks_mut::<16>();
        for (dl, dh) in ll.iter_mut().zip(hl) {
            let u = min_chain_neon(ld32(dl), p);
            let v = min_chain_neon(ld32(dh), p);
            let (uo, ho) = match dir {
                ButterflyDir::Dit => {
                    if w == 0 {
                        (u, u)
                    } else if w == 1 {
                        (addmod_neon(u, v, p), submod_neon(u, v, p))
                    } else if w == MODULUS - 1 {
                        (submod_neon(u, v, p), addmod_neon(u, v, p))
                    } else {
                        let wb = mulmod_neon(v, wvec, p);
                        (addmod_neon(u, wb, p), submod_neon(u, wb, p))
                    }
                }
                ButterflyDir::Dif => {
                    let s = addmod_neon(u, v, p);
                    if w == 0 {
                        (s, zero)
                    } else if w == 1 {
                        (s, submod_neon(u, v, p))
                    } else if w == MODULUS - 1 {
                        (s, submod_neon(v, u, p))
                    } else {
                        (s, mulmod_neon(submod_neon(u, v, p), wvec, p))
                    }
                }
                ButterflyDir::AdditiveForward => {
                    let s = if w == 0 {
                        u
                    } else if w == 1 {
                        addmod_neon(u, v, p)
                    } else {
                        addmod_neon(u, mulmod_neon(v, wvec, p), p)
                    };
                    (s, addmod_neon(s, v, p))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = addmod_neon(u, v, p);
                    let lo = if w == 0 {
                        u
                    } else if w == 1 {
                        addmod_neon(u, s, p)
                    } else {
                        addmod_neon(u, mulmod_neon(s, wvec, p), p)
                    };
                    (lo, s)
                }
            };
            st32(dl, uo);
            st32(dh, ho);
        }
        tail_butterfly(lt, ht, dir, w);
    }

    /// Fused single-pass butterfly over `(low, high)` in Mersenne31, NEON.
    ///
    /// # Panics
    /// Panics if lengths mismatch or are not multiples of 4 bytes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn butterfly_assign_neon(
        _token: archmage::NeonToken,
        low: &mut [u8],
        high: &mut [u8],
        dir: ButterflyDir,
        twiddle: u32,
    ) {
        check_butterfly_pair(
            "mersenne31::butterfly_assign_neon",
            low.len(),
            high.len(),
            4,
        );
        butterfly_slice_neon(low, high, dir, twiddle);
    }

    /// Row-batched radix-2 butterfly over `(low, high)` in Mersenne31, NEON.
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
        twiddle: impl Fn(usize) -> u32,
    ) {
        check_butterfly_rows(
            "mersenne31::butterfly_rows_assign_neon",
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
            butterfly_slice_neon(lo_row, hi_row, bdir, twiddle(j));
        }
    }

    /// Whether every raw `u32` lane is zero modulo `p`, NEON.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn is_zero_neon(_token: archmage::NeonToken, row: &[u8]) -> bool {
        check_elem_multiple("mersenne31::is_zero_neon", row.len(), 4);
        let p = vdupq_n_u32(MODULUS);
        let (lanes, tail) = row.as_chunks::<16>();
        for lane in lanes {
            let v = min_chain_neon(ld32(lane), p);
            if vmaxvq_u32(v) != 0 {
                return false;
            }
        }
        tail.chunks_exact(4)
            .all(|w| canon_u32(u32::from_le_bytes(w.try_into().unwrap())) == 0)
    }

    /// Whether corresponding raw lanes are equal modulo `p`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 4-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn is_equal_neon(_token: archmage::NeonToken, left: &[u8], right: &[u8]) -> bool {
        check_equal(
            "mersenne31::is_equal_neon",
            "left",
            left.len(),
            "right",
            right.len(),
        );
        check_elem_multiple("mersenne31::is_equal_neon", left.len(), 4);
        let p = vdupq_n_u32(MODULUS);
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
            .chunks_exact(4)
            .zip(r_tail.chunks_exact(4))
            .all(|(l, r)| {
                canon_u32(u32::from_le_bytes(l.try_into().unwrap()))
                    == canon_u32(u32::from_le_bytes(r.try_into().unwrap()))
            })
    }

    /// Canonicalizes raw `u32` lanes into `0..MODULUS` in place, NEON.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn canonicalize_assign_neon(_token: archmage::NeonToken, dst: &mut [u8]) {
        check_elem_multiple("mersenne31::canonicalize_assign_neon", dst.len(), 4);
        let p = vdupq_n_u32(MODULUS);
        let (lanes, tail) = dst.as_chunks_mut::<16>();
        for lane in lanes {
            st32(lane, min_chain_neon(ld32(lane), p));
        }
        for d in tail.chunks_exact_mut(4) {
            let v = canon_u32(u32::from_le_bytes(d.try_into().unwrap()));
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
}

pub mod goldilocks {
    //! Goldilocks (`p = 2^64 - 2^32 + 1`, `u64` lanes) kernels for NEON (`NeonToken`).

    use super::super::{
        check_butterfly_pair, check_butterfly_rows, check_elem_multiple, check_equal, check_gather,
        check_scattered_offsets, radix2_dir_to_butterfly, split_disjoint_rows_mut,
    };
    use crate::field::dispatch::{ButterflyDir, Radix2Dir};
    use crate::kernel::matrix_provider::{Matrix, RowOffsets};

    /// The Goldilocks prime modulus `2^64 - 2^32 + 1`.
    pub const MODULUS: u64 = 0xFFFF_FFFF_0000_0001;
    const PM1: u64 = MODULUS - 1;
    const EPS: u64 = 0xFFFF_FFFF;

    /// Canonicalizes an arbitrary raw `u64` into `0..MODULUS`.
    #[inline]
    #[must_use]
    pub const fn canon_u64(x: u64) -> u64 {
        if x >= MODULUS { x - MODULUS } else { x }
    }

    #[inline]
    fn add_u64(a: u64, b: u64) -> u64 {
        let (s, c) = a.overflowing_add(b);
        let s = if c { s.wrapping_add(EPS) } else { s };
        canon_u64(s)
    }

    #[inline]
    fn sub_u64(a: u64, b: u64) -> u64 {
        let (d, borrow) = a.overflowing_sub(b);
        if borrow { d.wrapping_sub(EPS) } else { d }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_u64(a: u64, b: u64) -> u64 {
        let p = u128::from(a) * u128::from(b);
        let lo = p as u64;
        let hi = (p >> 64) as u64;
        let hi_hi = hi >> 32;
        let hi_lo = hi & EPS;
        let (t0, b0) = lo.overflowing_sub(hi_hi);
        let t0 = if b0 { t0.wrapping_sub(EPS) } else { t0 };
        let t1 = hi_lo * EPS;
        let (res, c1) = t0.overflowing_add(t1);
        let res = if c1 { res.wrapping_add(EPS) } else { res };
        canon_u64(res)
    }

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

    /// Random access to `u64` Goldilocks coefficients for scatter/gather kernels.
    pub trait Coeffs {
        /// Number of coefficients.
        fn count(&self) -> usize;
        /// Coefficient word at `index`.
        fn coeff(&self, index: usize) -> u64;
    }

    impl Coeffs for [u64] {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }
        #[inline]
        fn coeff(&self, index: usize) -> u64 {
            self[index]
        }
    }

    #[cfg(feature = "alloc")]
    impl Coeffs for alloc::vec::Vec<u64> {
        #[inline]
        fn count(&self) -> usize {
            self.len()
        }
        #[inline]
        fn coeff(&self, index: usize) -> u64 {
            self[index]
        }
    }

    impl<const N: usize> Coeffs for [u64; N] {
        #[inline]
        fn count(&self) -> usize {
            N
        }
        #[inline]
        fn coeff(&self, index: usize) -> u64 {
            self[index]
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn ld64(bytes: &[u8; 16]) -> core::arch::aarch64::uint64x2_t {
        vreinterpretq_u64_u8(vld1q_u8(bytes))
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn st64(bytes: &mut [u8; 16], v: core::arch::aarch64::uint64x2_t) {
        vst1q_u8(bytes, vreinterpretq_u8_u64(v));
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn canon_vec(
        x: core::arch::aarch64::uint64x2_t,
        pcst: core::arch::aarch64::uint64x2_t,
        pm1: core::arch::aarch64::uint64x2_t,
    ) -> core::arch::aarch64::uint64x2_t {
        let ge = vcgtq_u64(x, pm1);
        vsubq_u64(x, vandq_u64(ge, pcst))
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn addmod_vec(
        a: core::arch::aarch64::uint64x2_t,
        b: core::arch::aarch64::uint64x2_t,
        pcst: core::arch::aarch64::uint64x2_t,
        pm1: core::arch::aarch64::uint64x2_t,
        eps: core::arch::aarch64::uint64x2_t,
    ) -> core::arch::aarch64::uint64x2_t {
        let s = vaddq_u64(a, b);
        let carry = vcgtq_u64(a, s);
        let s = vaddq_u64(s, vandq_u64(carry, eps));
        canon_vec(s, pcst, pm1)
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn submod_vec(
        a: core::arch::aarch64::uint64x2_t,
        b: core::arch::aarch64::uint64x2_t,
        eps: core::arch::aarch64::uint64x2_t,
    ) -> core::arch::aarch64::uint64x2_t {
        let d = vsubq_u64(a, b);
        let borrow = vcgtq_u64(b, a);
        vsubq_u64(d, vandq_u64(borrow, eps))
    }

    #[allow(clippy::cast_possible_truncation)]
    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn fold_wide(
        hi: core::arch::aarch64::uint64x2_t,
        lo: core::arch::aarch64::uint64x2_t,
        eps: core::arch::aarch64::uint64x2_t,
        pcst: core::arch::aarch64::uint64x2_t,
        pm1: core::arch::aarch64::uint64x2_t,
    ) -> core::arch::aarch64::uint64x2_t {
        let x_hi_hi = vshrq_n_u64::<32>(hi);
        let t0 = vsubq_u64(lo, x_hi_hi);
        let borrow = vcgtq_u64(x_hi_hi, lo);
        let t0 = vsubq_u64(t0, vandq_u64(borrow, eps));
        let t1 = vmull_u32(vmovn_u64(hi), vdup_n_u32(EPS as u32));
        let res = vaddq_u64(t0, t1);
        let carry = vcgtq_u64(t0, res);
        let res = vaddq_u64(res, vandq_u64(carry, eps));
        canon_vec(res, pcst, pm1)
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn mulmod_vec(
        a: core::arch::aarch64::uint64x2_t,
        b: core::arch::aarch64::uint64x2_t,
        m32: core::arch::aarch64::uint64x2_t,
        eps: core::arch::aarch64::uint64x2_t,
        pcst: core::arch::aarch64::uint64x2_t,
        pm1: core::arch::aarch64::uint64x2_t,
    ) -> core::arch::aarch64::uint64x2_t {
        let a_lo = vmovn_u64(a);
        let a_hi = vshrn_n_u64::<32>(a);
        let b_lo = vmovn_u64(b);
        let b_hi = vshrn_n_u64::<32>(b);

        let ll = vmull_u32(a_lo, b_lo);
        let lh = vmull_u32(a_lo, b_hi);
        let hl = vmull_u32(a_hi, b_lo);
        let hh = vmull_u32(a_hi, b_hi);

        let mid = vaddq_u64(
            vshrq_n_u64::<32>(ll),
            vaddq_u64(vandq_u64(lh, m32), vandq_u64(hl, m32)),
        );
        let c1 = vandq_u64(mid, m32);
        let carry1 = vshrq_n_u64::<32>(mid);
        let hi = vaddq_u64(
            vaddq_u64(vshrq_n_u64::<32>(lh), vshrq_n_u64::<32>(hl)),
            vaddq_u64(hh, carry1),
        );
        let lo = vorrq_u64(vandq_u64(ll, m32), vshlq_n_u64::<32>(c1));
        fold_wide(hi, lo, eps, pcst, pm1)
    }

    #[archmage::rite(neon, import_intrinsics)]
    #[inline]
    fn shift_fold_vec(
        v: core::arch::aarch64::uint64x2_t,
        k: u32,
        eps: core::arch::aarch64::uint64x2_t,
        pcst: core::arch::aarch64::uint64x2_t,
        pm1: core::arch::aarch64::uint64x2_t,
    ) -> core::arch::aarch64::uint64x2_t {
        let k_s = vdupq_n_s64(i64::from(k));
        let nk_s = vdupq_n_s64(-i64::from(64 - k));
        let hi = vshlq_u64(v, nk_s);
        let lo = vshlq_u64(v, k_s);
        fold_wide(hi, lo, eps, pcst, pm1)
    }

    #[inline]
    fn tail_add_assign(dst: &mut [u8], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let a = canon_u64(u64::from_le_bytes(d.try_into().unwrap()));
            let b = canon_u64(u64::from_le_bytes(s.try_into().unwrap()));
            d.copy_from_slice(&add_u64(a, b).to_le_bytes());
        }
    }

    #[inline]
    fn tail_sub_assign(dst: &mut [u8], src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let a = canon_u64(u64::from_le_bytes(d.try_into().unwrap()));
            let b = canon_u64(u64::from_le_bytes(s.try_into().unwrap()));
            d.copy_from_slice(&sub_u64(a, b).to_le_bytes());
        }
    }

    #[inline]
    fn tail_sub_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
        for ((d, x), y) in dst
            .chunks_exact_mut(8)
            .zip(a.chunks_exact(8))
            .zip(b.chunks_exact(8))
        {
            let av = canon_u64(u64::from_le_bytes(x.try_into().unwrap()));
            let bv = canon_u64(u64::from_le_bytes(y.try_into().unwrap()));
            d.copy_from_slice(&sub_u64(av, bv).to_le_bytes());
        }
    }

    #[inline]
    fn tail_mul_row<const ACC: bool>(dst: &mut [u8], c: u64, src: &[u8]) {
        for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
            let sv = canon_u64(u64::from_le_bytes(s.try_into().unwrap()));
            let p = mul_u64(sv, c);
            let out = if ACC {
                add_u64(canon_u64(u64::from_le_bytes(d.try_into().unwrap())), p)
            } else {
                p
            };
            d.copy_from_slice(&out.to_le_bytes());
        }
    }

    #[inline]
    fn tail_butterfly(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, w: u64) {
        let w = canon_u64(w);
        for (l, h) in low.chunks_exact_mut(8).zip(high.chunks_exact_mut(8)) {
            let u = canon_u64(u64::from_le_bytes(l.try_into().unwrap()));
            let v = canon_u64(u64::from_le_bytes(h.try_into().unwrap()));
            let (uo, ho) = match dir {
                ButterflyDir::Dit => {
                    if w == 0 {
                        (u, u)
                    } else if w == 1 {
                        (add_u64(u, v), sub_u64(u, v))
                    } else if w == MODULUS - 1 {
                        (sub_u64(u, v), add_u64(u, v))
                    } else {
                        let wb = mul_u64(v, w);
                        (add_u64(u, wb), sub_u64(u, wb))
                    }
                }
                ButterflyDir::Dif => {
                    let s = add_u64(u, v);
                    if w == 0 {
                        (s, 0)
                    } else if w == 1 {
                        (s, sub_u64(u, v))
                    } else if w == MODULUS - 1 {
                        (s, sub_u64(v, u))
                    } else {
                        (s, mul_u64(sub_u64(u, v), w))
                    }
                }
                ButterflyDir::AdditiveForward => {
                    let s = if w == 0 {
                        u
                    } else if w == 1 {
                        add_u64(u, v)
                    } else {
                        add_u64(u, mul_u64(v, w))
                    };
                    (s, add_u64(s, v))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = add_u64(u, v);
                    let lo = if w == 0 {
                        u
                    } else if w == 1 {
                        add_u64(u, s)
                    } else {
                        add_u64(u, mul_u64(s, w))
                    };
                    (lo, s)
                }
            };
            l.copy_from_slice(&uo.to_le_bytes());
            h.copy_from_slice(&ho.to_le_bytes());
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn add_assign_impl(dst: &mut [u8], src: &[u8]) {
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = canon_vec(ld64(d), pcst, pm1);
            let sv = canon_vec(ld64(s), pcst, pm1);
            st64(d, addmod_vec(dv, sv, pcst, pm1, eps));
        }
        tail_add_assign(d_tail, s_tail);
    }

    /// `dst += src (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "goldilocks::add_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::add_assign_neon", dst.len(), 8);
        add_assign_impl(dst, src);
    }

    /// `dst -= src (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn sub_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "goldilocks::sub_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::sub_assign_neon", dst.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = canon_vec(ld64(d), pcst, pm1);
            let sv = canon_vec(ld64(s), pcst, pm1);
            st64(d, submod_vec(dv, sv, eps));
        }
        tail_sub_assign(d_tail, s_tail);
    }

    /// `dst = a - b (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn sub_into_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal("goldilocks::sub_into_neon", "dst", dst.len(), "a", a.len());
        check_equal("goldilocks::sub_into_neon", "dst", dst.len(), "b", b.len());
        check_elem_multiple("goldilocks::sub_into_neon", dst.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (al, a_tail) = a.as_chunks::<16>();
        let (bl, b_tail) = b.as_chunks::<16>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let xv = canon_vec(ld64(x), pcst, pm1);
            let yv = canon_vec(ld64(y), pcst, pm1);
            st64(d, submod_vec(xv, yv, eps));
        }
        tail_sub_into(d_tail, a_tail, b_tail);
    }

    /// `dst += sum(region[off..off + dst.len()]) (mod p)` in Goldilocks, NEON.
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
        check_elem_multiple("goldilocks::add_gather_offsets_neon", dst.len(), 8);
        let live = dst.len();
        for (idx, &start) in offsets.iter().enumerate() {
            let end = (start as usize)
                .checked_add(live)
                .expect("goldilocks::add_gather_offsets_neon: offset overflow");
            assert!(
                end <= region.len(),
                "goldilocks::add_gather_offsets_neon: offset {idx} ({start}) + {live} > {}",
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
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let whole = live & !15;
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        for (lane_idx, lane) in dl.iter_mut().enumerate() {
            let mut acc = canon_vec(ld64(lane), pcst, pm1);
            let off = lane_idx * 16;
            for &start in offsets {
                let s = canon_vec(
                    ld64(
                        region[start as usize + off..start as usize + off + 16]
                            .first_chunk()
                            .unwrap(),
                    ),
                    pcst,
                    pm1,
                );
                acc = addmod_vec(acc, s, pcst, pm1, eps);
            }
            st64(lane, acc);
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

    /// `dst += scalar (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn add_assign_scalar_neon(_token: archmage::NeonToken, dst: &mut [u8], value: u64) {
        check_elem_multiple("goldilocks::add_assign_scalar_neon", dst.len(), 8);
        let c = canon_u64(value);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let cvec = vdupq_n_u64(c);
        let (dl, tail) = dst.as_chunks_mut::<16>();
        for d in dl {
            st64(
                d,
                addmod_vec(canon_vec(ld64(d), pcst, pm1), cvec, pcst, pm1, eps),
            );
        }
        for d in tail.chunks_exact_mut(8) {
            let a = canon_u64(u64::from_le_bytes(d.try_into().unwrap()));
            d.copy_from_slice(&add_u64(a, c).to_le_bytes());
        }
    }

    /// `dst -= scalar (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[inline]
    pub fn sub_assign_scalar_neon(token: archmage::NeonToken, dst: &mut [u8], value: u64) {
        let c = canon_u64(value);
        let neg = if c == 0 { 0 } else { MODULUS - c };
        add_assign_scalar_neon(token, dst, neg);
    }

    /// `dst = coeff * dst (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: u64) {
        check_elem_multiple("goldilocks::mul_assign_neon", dst.len(), 8);
        let c = canon_u64(coeff);
        if c == 0 {
            dst.fill(0);
            return;
        }
        if c == 1 {
            return;
        }
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let (dl, tail) = dst.as_chunks_mut::<16>();
        let m32 = vdupq_n_u64(EPS);
        let eps = m32;
        let cvec = vdupq_n_u64(c);
        for d in dl {
            st64(
                d,
                mulmod_vec(canon_vec(ld64(d), pcst, pm1), cvec, m32, eps, pcst, pm1),
            );
        }
        for d in tail.chunks_exact_mut(8) {
            let x = canon_u64(u64::from_le_bytes(d.try_into().unwrap()));
            d.copy_from_slice(&mul_u64(x, c).to_le_bytes());
        }
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn mul_row_impl<const ACC: bool>(dst: &mut [u8], coeff: u64, src: &[u8]) {
        let c = canon_u64(coeff);
        if c == 0 {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if c == 1 {
            if ACC {
                add_assign_impl(dst, src);
            } else {
                dst.copy_from_slice(src);
            }
            return;
        }
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let m32 = eps;
        let cvec = vdupq_n_u64(c);
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        if ACC {
            for (d, s) in dl.iter_mut().zip(sl) {
                let dv = canon_vec(ld64(d), pcst, pm1);
                let sv = canon_vec(ld64(s), pcst, pm1);
                let prod = mulmod_vec(sv, cvec, m32, eps, pcst, pm1);
                st64(d, addmod_vec(dv, prod, pcst, pm1, eps));
            }
        } else {
            for (d, s) in dl.iter_mut().zip(sl) {
                let sv = canon_vec(ld64(s), pcst, pm1);
                st64(d, mulmod_vec(sv, cvec, m32, eps, pcst, pm1));
            }
        }
        tail_mul_row::<ACC>(d_tail, c, s_tail);
    }

    /// `dst += coeff * src (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_add_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: u64, src: &[u8]) {
        check_equal(
            "goldilocks::mul_add_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::mul_add_neon", dst.len(), 8);
        mul_row_impl::<true>(dst, coeff, src);
    }

    /// `dst = coeff * src (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_into_neon(_token: archmage::NeonToken, dst: &mut [u8], coeff: u64, src: &[u8]) {
        check_equal(
            "goldilocks::mul_into_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::mul_into_neon", dst.len(), 8);
        mul_row_impl::<false>(dst, coeff, src);
    }

    /// `dst[i] = a[i] * b[i] (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_elementwise_neon(_token: archmage::NeonToken, dst: &mut [u8], a: &[u8], b: &[u8]) {
        check_equal(
            "goldilocks::mul_elementwise_neon",
            "dst",
            dst.len(),
            "a",
            a.len(),
        );
        check_equal(
            "goldilocks::mul_elementwise_neon",
            "dst",
            dst.len(),
            "b",
            b.len(),
        );
        check_elem_multiple("goldilocks::mul_elementwise_neon", dst.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let m32 = eps;
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (al, a_tail) = a.as_chunks::<16>();
        let (bl, b_tail) = b.as_chunks::<16>();
        for ((d, x), y) in dl.iter_mut().zip(al).zip(bl) {
            let xv = canon_vec(ld64(x), pcst, pm1);
            let yv = canon_vec(ld64(y), pcst, pm1);
            st64(d, mulmod_vec(xv, yv, m32, eps, pcst, pm1));
        }
        for ((d, x), y) in d_tail
            .chunks_exact_mut(8)
            .zip(a_tail.chunks_exact(8))
            .zip(b_tail.chunks_exact(8))
        {
            let xv = canon_u64(u64::from_le_bytes(x.try_into().unwrap()));
            let yv = canon_u64(u64::from_le_bytes(y.try_into().unwrap()));
            d.copy_from_slice(&mul_u64(xv, yv).to_le_bytes());
        }
    }

    /// `dst[i] *= src[i] (mod p)` in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_elementwise_assign_neon(_token: archmage::NeonToken, dst: &mut [u8], src: &[u8]) {
        check_equal(
            "goldilocks::mul_elementwise_assign_neon",
            "dst",
            dst.len(),
            "src",
            src.len(),
        );
        check_elem_multiple("goldilocks::mul_elementwise_assign_neon", dst.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let m32 = eps;
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        let (sl, s_tail) = src.as_chunks::<16>();
        for (d, s) in dl.iter_mut().zip(sl) {
            let dv = canon_vec(ld64(d), pcst, pm1);
            let sv = canon_vec(ld64(s), pcst, pm1);
            st64(d, mulmod_vec(dv, sv, m32, eps, pcst, pm1));
        }
        for (d, s) in d_tail.chunks_exact_mut(8).zip(s_tail.chunks_exact(8)) {
            let dv = canon_u64(u64::from_le_bytes(d.try_into().unwrap()));
            let sv = canon_u64(u64::from_le_bytes(s.try_into().unwrap()));
            d.copy_from_slice(&mul_u64(dv, sv).to_le_bytes());
        }
    }

    /// `rows[i] (+)= coeffs[i] * src (mod p)` in Goldilocks, NEON.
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
        check_elem_multiple("goldilocks::mul_scatter_neon", row_len, 8);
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
        if count == 0 || (0..count).all(|t| canon_u64(coeffs.coeff(t)) == 0) {
            if !ACC {
                dst.fill(0);
            }
            return;
        }
        if !ACC && count == 1 && canon_u64(coeffs.coeff(0)) == 1 {
            dst.copy_from_slice(srcs[0]);
            return;
        }
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let m32 = eps;
        let (dl, d_tail) = dst.as_chunks_mut::<16>();
        for (lane_idx, lane) in dl.iter_mut().enumerate() {
            let mut acc = if ACC {
                canon_vec(ld64(lane), pcst, pm1)
            } else {
                vdupq_n_u64(0)
            };
            let off = lane_idx * 16;
            for (term, &src) in srcs.iter().enumerate() {
                let c = canon_u64(coeffs.coeff(term));
                if c == 0 {
                    continue;
                }
                let s = canon_vec(ld64(src[off..off + 16].first_chunk().unwrap()), pcst, pm1);
                let prod = if c == 1 {
                    s
                } else {
                    mulmod_vec(s, vdupq_n_u64(c), m32, eps, pcst, pm1)
                };
                acc = addmod_vec(acc, prod, pcst, pm1, eps);
            }
            st64(lane, acc);
        }
        if !d_tail.is_empty() {
            let off = dl.len() * 16;
            if !ACC {
                d_tail.fill(0);
            }
            for (term, &src) in srcs.iter().enumerate() {
                let c = canon_u64(coeffs.coeff(term));
                if c != 0 {
                    tail_mul_row::<true>(d_tail, c, &src[off..]);
                }
            }
        }
    }

    /// `dst += sum(coeffs[i] * srcs[i]) (mod p)` in Goldilocks, NEON.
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
        check_elem_multiple("goldilocks::mul_add_gather_neon", dst.len(), 8);
        check_gather("goldilocks::mul_add_gather_neon", dst, coeffs.count(), srcs);
        gather_impl::<true>(dst, coeffs, srcs);
    }

    /// `dst = sum(coeffs[i] * srcs[i]) (mod p)` in Goldilocks, NEON.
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
        check_elem_multiple("goldilocks::mul_into_gather_neon", dst.len(), 8);
        check_gather(
            "goldilocks::mul_into_gather_neon",
            dst,
            coeffs.count(),
            srcs,
        );
        gather_impl::<false>(dst, coeffs, srcs);
    }

    #[archmage::rite(neon, import_intrinsics)]
    fn matrix_group_impl<M: Matrix<u64> + ?Sized, const ACC: bool>(
        rows: &mut [&mut [u8]],
        row_start: usize,
        row_len: usize,
        terms: &M,
    ) {
        let count = rows.len();
        let nterms = terms.len();
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let m32 = eps;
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
            let mut acc = [vdupq_n_u64(0); 4];
            let mut active = [false; 4];
            if ACC {
                for (slot, row) in rows.iter().enumerate() {
                    acc[slot] = canon_vec(
                        ld64(row[offset..offset + 16].first_chunk().unwrap()),
                        pcst,
                        pm1,
                    );
                }
            }
            for term in 0..nterms {
                let src = terms.source(term);
                let sv = canon_vec(
                    ld64(src[offset..offset + 16].first_chunk().unwrap()),
                    pcst,
                    pm1,
                );
                for (slot, acc_slot) in acc.iter_mut().take(count).enumerate() {
                    let c = canon_u64(terms.coefficient(term, row_start + slot));
                    if c == 0 {
                        continue;
                    }
                    active[slot] = true;
                    let prod = if c == 1 {
                        sv
                    } else {
                        mulmod_vec(sv, vdupq_n_u64(c), m32, eps, pcst, pm1)
                    };
                    *acc_slot = addmod_vec(*acc_slot, prod, pcst, pm1, eps);
                }
            }
            for (slot, row) in rows.iter_mut().enumerate() {
                if !ACC || active[slot] {
                    st64(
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
                    let c = canon_u64(terms.coefficient(term, row_start + slot));
                    if c != 0 {
                        tail_mul_row::<true>(tail, c, &terms.source(term)[vector_len..]);
                    }
                }
            }
        }
    }

    /// Contiguous fused matrix multiply in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on geometry mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_matrix_neon_with<M: Matrix<u64> + ?Sized, const ACC: bool>(
        _token: archmage::NeonToken,
        dst: &mut [u8],
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("goldilocks::mul_matrix_neon", row_len, 8);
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

    /// Scattered fused matrix multiply in Goldilocks, NEON.
    ///
    /// # Panics
    /// Panics on bounds/overlap violations or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn mul_matrix_at_neon_with<
        O: RowOffsets + ?Sized,
        M: Matrix<u64> + ?Sized,
        const ACC: bool,
    >(
        _token: archmage::NeonToken,
        buf: &mut [u8],
        offsets: &O,
        row_len: usize,
        terms: &M,
    ) {
        check_elem_multiple("goldilocks::mul_matrix_at_neon", row_len, 8);
        check_scattered_offsets(
            "goldilocks::mul_matrix_at_neon",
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
    fn butterfly_slice_neon(low: &mut [u8], high: &mut [u8], dir: ButterflyDir, twiddle: u64) {
        let w = canon_u64(twiddle);
        let kind = twiddle_kind(w);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let eps = vdupq_n_u64(EPS);
        let m32 = eps;
        let zero = vdupq_n_u64(0);
        let cvec = vdupq_n_u64(w);
        let (ll, lt) = low.as_chunks_mut::<16>();
        let (hl, ht) = high.as_chunks_mut::<16>();
        for (dl, dh) in ll.iter_mut().zip(hl) {
            let u = canon_vec(ld64(dl), pcst, pm1);
            let v = canon_vec(ld64(dh), pcst, pm1);
            let (uo, ho) = match dir {
                ButterflyDir::Dit => match kind {
                    TwiddleKind::Zero => (u, u),
                    TwiddleKind::Unit => (addmod_vec(u, v, pcst, pm1, eps), submod_vec(u, v, eps)),
                    TwiddleKind::NegUnit => {
                        (submod_vec(u, v, eps), addmod_vec(u, v, pcst, pm1, eps))
                    }
                    TwiddleKind::Shift(k) => {
                        let wb = shift_fold_vec(v, k, eps, pcst, pm1);
                        (addmod_vec(u, wb, pcst, pm1, eps), submod_vec(u, wb, eps))
                    }
                    TwiddleKind::NegShift(k) => {
                        let wb = shift_fold_vec(v, k, eps, pcst, pm1);
                        (submod_vec(u, wb, eps), addmod_vec(u, wb, pcst, pm1, eps))
                    }
                    TwiddleKind::Generic => {
                        let wb = mulmod_vec(v, cvec, m32, eps, pcst, pm1);
                        (addmod_vec(u, wb, pcst, pm1, eps), submod_vec(u, wb, eps))
                    }
                },
                ButterflyDir::Dif => {
                    let s = addmod_vec(u, v, pcst, pm1, eps);
                    match kind {
                        TwiddleKind::Zero => (s, zero),
                        TwiddleKind::Unit => (s, submod_vec(u, v, eps)),
                        TwiddleKind::NegUnit => (s, submod_vec(v, u, eps)),
                        TwiddleKind::Shift(k) => {
                            (s, shift_fold_vec(submod_vec(u, v, eps), k, eps, pcst, pm1))
                        }
                        TwiddleKind::NegShift(k) => {
                            (s, shift_fold_vec(submod_vec(v, u, eps), k, eps, pcst, pm1))
                        }
                        TwiddleKind::Generic => (
                            s,
                            mulmod_vec(submod_vec(u, v, eps), cvec, m32, eps, pcst, pm1),
                        ),
                    }
                }
                ButterflyDir::AdditiveForward => {
                    let s = match kind {
                        TwiddleKind::Zero => u,
                        TwiddleKind::Unit => addmod_vec(u, v, pcst, pm1, eps),
                        _ => {
                            addmod_vec(u, mulmod_vec(v, cvec, m32, eps, pcst, pm1), pcst, pm1, eps)
                        }
                    };
                    (s, addmod_vec(s, v, pcst, pm1, eps))
                }
                ButterflyDir::AdditiveInverse => {
                    let s = addmod_vec(u, v, pcst, pm1, eps);
                    let lo = match kind {
                        TwiddleKind::Zero => u,
                        TwiddleKind::Unit => addmod_vec(u, s, pcst, pm1, eps),
                        _ => {
                            addmod_vec(u, mulmod_vec(s, cvec, m32, eps, pcst, pm1), pcst, pm1, eps)
                        }
                    };
                    (lo, s)
                }
            };
            st64(dl, uo);
            st64(dh, ho);
        }
        tail_butterfly(lt, ht, dir, w);
    }

    /// Fused single-pass butterfly over `(low, high)` in Goldilocks, NEON.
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
        twiddle: u64,
    ) {
        check_butterfly_pair(
            "goldilocks::butterfly_assign_neon",
            low.len(),
            high.len(),
            8,
        );
        butterfly_slice_neon(low, high, dir, twiddle);
    }

    /// Row-batched radix-2 butterfly over `(low, high)` in Goldilocks, NEON.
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
        twiddle: impl Fn(usize) -> u64,
    ) {
        check_butterfly_rows(
            "goldilocks::butterfly_rows_assign_neon",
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

    /// Whether every raw `u64` lane is zero modulo `p`, NEON.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn is_zero_neon(_token: archmage::NeonToken, row: &[u8]) -> bool {
        check_elem_multiple("goldilocks::is_zero_neon", row.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let (lanes, tail) = row.as_chunks::<16>();
        for lane in lanes {
            let v = canon_vec(ld64(lane), pcst, pm1);
            if vmaxvq_u32(vreinterpretq_u32_u64(v)) != 0 {
                return false;
            }
        }
        tail.chunks_exact(8)
            .all(|w| canon_u64(u64::from_le_bytes(w.try_into().unwrap())) == 0)
    }

    /// Whether corresponding raw lanes are equal modulo `p`, NEON.
    ///
    /// # Panics
    /// Panics on length mismatch or partial 8-byte lanes.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn is_equal_neon(_token: archmage::NeonToken, left: &[u8], right: &[u8]) -> bool {
        check_equal(
            "goldilocks::is_equal_neon",
            "left",
            left.len(),
            "right",
            right.len(),
        );
        check_elem_multiple("goldilocks::is_equal_neon", left.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let (ll, l_tail) = left.as_chunks::<16>();
        let (rl, r_tail) = right.as_chunks::<16>();
        for (l, r) in ll.iter().zip(rl) {
            let a = canon_vec(ld64(l), pcst, pm1);
            let b = canon_vec(ld64(r), pcst, pm1);
            if vmaxvq_u32(vreinterpretq_u32_u64(veorq_u64(a, b))) != 0 {
                return false;
            }
        }
        l_tail
            .chunks_exact(8)
            .zip(r_tail.chunks_exact(8))
            .all(|(l, r)| {
                canon_u64(u64::from_le_bytes(l.try_into().unwrap()))
                    == canon_u64(u64::from_le_bytes(r.try_into().unwrap()))
            })
    }

    /// Canonicalizes raw `u64` lanes into `0..MODULUS` in place, NEON.
    ///
    /// # Panics
    /// Panics on a partial trailing lane.
    #[allow(clippy::used_underscore_binding)]
    #[archmage::arcane(import_intrinsics)]
    pub fn canonicalize_assign_neon(_token: archmage::NeonToken, dst: &mut [u8]) {
        check_elem_multiple("goldilocks::canonicalize_assign_neon", dst.len(), 8);
        let pcst = vdupq_n_u64(MODULUS);
        let pm1 = vdupq_n_u64(PM1);
        let (lanes, tail) = dst.as_chunks_mut::<16>();
        for lane in lanes {
            st64(lane, canon_vec(ld64(lane), pcst, pm1));
        }
        for d in tail.chunks_exact_mut(8) {
            let v = canon_u64(u64::from_le_bytes(d.try_into().unwrap()));
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
}
