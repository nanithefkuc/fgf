//! Portable field-generic kernel implementations for the collapsed
//! [`KernelDispatch`] contract.

use crate::__private::{DescNode, Descriptor, MAX_NODES, StorageKind};
use crate::field::dispatch::{
    ButterflyDir, Coeffs, KernelDispatch, Matrix, Radix2Dir, RawDispatch, RowAddr,
};
use crate::field::{Elem, FieldBuffer, FieldElem};

use super::bytes;

/// Returns `true` iff every bit of a `FieldBuffer::BYTES` element lane is live
/// (no padding bits anywhere in the lane or nested component lanes), so raw
/// byte XOR is canonically identical to field addition.
#[must_use]
pub(crate) const fn is_full_byte_xor(desc: &Descriptor) -> bool {
    is_full_byte_xor_at(desc, desc.root)
}

const fn is_full_byte_xor_at(desc: &Descriptor, index: u8) -> bool {
    if (index as usize) >= MAX_NODES {
        return false;
    }
    match desc.nodes[index as usize] {
        DescNode::Unused | DescNode::Gf1 | DescNode::Prime { .. } => false,
        DescNode::Polynomial { degree, .. } => matches!(degree, 8 | 16 | 32 | 64),
        DescNode::Basis { base, .. } => is_full_byte_xor_at(desc, base),
        DescNode::Extension {
            base,
            relative_degree,
            total_degree,
            characteristic_is_two,
            storage_kind,
            ..
        } => {
            if !characteristic_is_two {
                return false;
            }
            match storage_kind {
                StorageKind::Packed => matches!(total_degree, 8 | 16 | 32 | 64),
                StorageKind::Components => match desc.nodes[base as usize] {
                    DescNode::Gf1 => matches!(relative_degree, 8 | 16 | 32 | 64),
                    _ => is_full_byte_xor_at(desc, base),
                },
            }
        }
    }
}

/// `dst += src`.
#[inline]
pub(crate) fn add_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    if const { is_full_byte_xor(&F::DESC) } {
        bytes::xor(dst, src);
        return;
    }
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) + F::decode(s));
    }
}

/// `dst -= src`.
#[inline]
pub(crate) fn sub_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    if const { F::IS_BINARY } {
        add_assign::<F>(dst, src);
        return;
    }
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) - F::decode(s));
    }
}

/// `dst = a - b`.
#[inline]
pub(crate) fn sub_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    if const { is_full_byte_xor(&F::DESC) } {
        bytes::sub_into_xor(dst, a, b);
        return;
    }
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x) - F::decode(y));
    }
}

/// `dst += sum(region[off..off + dst.len()])`.
#[allow(dead_code)]
#[inline]
pub(crate) fn add_gather_offsets<F: FieldBuffer>(region: &[u8], dst: &mut [u8], offsets: &[u32]) {
    if const { is_full_byte_xor(&F::DESC) } {
        bytes::xor_gather(region, dst, offsets);
        return;
    }
    let live = dst.len();
    for &start in offsets {
        add_assign::<F>(dst, &region[start as usize..start as usize + live]);
    }
}

/// `dst += value` (`SUB == false`) or `dst -= value` (`SUB == true`).
#[inline]
pub(crate) fn add_scalar<F: FieldBuffer, const SUB: bool>(dst: &mut [u8], value: Elem<F>) {
    let delta = if SUB { -value } else { value };
    if const { is_full_byte_xor(&F::DESC) } && delta.is_zero() {
        return;
    }
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d) + delta);
    }
}

/// `dst *= coeff`.
#[inline]
pub(crate) fn mul_assign<F: FieldBuffer>(dst: &mut [u8], coeff: Elem<F>) {
    if coeff.is_one() {
        if const { F::IS_BINARY && !is_full_byte_xor(&F::DESC) } {
            canonicalize_assign::<F>(dst);
        }
        return;
    }
    if coeff.is_zero() {
        dst.fill(0);
        return;
    }
    for d in dst.chunks_exact_mut(F::BYTES) {
        F::encode(d, F::decode(d) * coeff);
    }
}

/// `dst += coeff * src` (`ACC == true`) or `dst = coeff * src` (`ACC == false`).
#[inline]
pub(crate) fn mul_row<F: FieldBuffer, const ACC: bool>(dst: &mut [u8], coeff: Elem<F>, src: &[u8]) {
    if coeff.is_zero() {
        if !ACC {
            dst.fill(0);
        }
        return;
    }
    if coeff.is_one() {
        if ACC {
            add_assign::<F>(dst, src);
        } else if const { is_full_byte_xor(&F::DESC) || !F::IS_BINARY } {
            dst.copy_from_slice(src);
        } else {
            for (d, s) in dst
                .chunks_exact_mut(F::BYTES)
                .zip(src.chunks_exact(F::BYTES))
            {
                F::encode(d, F::decode(s));
            }
        }
        return;
    }
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        let prod = F::decode(s) * coeff;
        let out = if ACC { F::decode(d) + prod } else { prod };
        F::encode(d, out);
    }
}

/// `rows[j] += coeffs[j] * src` (`ACC == true`) or `rows[j] = coeffs[j] * src` (`ACC == false`).
#[inline]
pub(crate) fn scatter<F: FieldBuffer + KernelDispatch, const ACC: bool, C: Coeffs<F>>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &C,
    src: &[u8],
) {
    for (j, row) in rows
        .chunks_exact_mut(row_len)
        .take(coeffs.len())
        .enumerate()
    {
        mul_row::<F, ACC>(row, coeffs.value(j), src);
    }
}

/// `dst += sum(coeffs[i] * srcs[i])` (`ACC == true`) or `dst = ...` (`ACC == false`).
#[inline]
pub(crate) fn gather<F: FieldBuffer + KernelDispatch, const ACC: bool, C: Coeffs<F>>(
    dst: &mut [u8],
    coeffs: &C,
    srcs: &[&[u8]],
) {
    if ACC {
        for (i, &src) in srcs.iter().enumerate() {
            mul_row::<F, true>(dst, coeffs.value(i), src);
        }
    } else {
        if coeffs.len() == 0 {
            dst.fill(0);
            return;
        }
        mul_row::<F, false>(dst, coeffs.value(0), srcs[0]);
        for (i, &src) in srcs.iter().enumerate().skip(1) {
            mul_row::<F, true>(dst, coeffs.value(i), src);
        }
    }
}

/// Matrix application across contiguous or scattered destination rows.
#[inline]
pub(crate) fn matrix<F: FieldBuffer + KernelDispatch, const ACC: bool, M: Matrix<F>, R: RowAddr>(
    dst: &mut [u8],
    row_len: usize,
    addr: &R,
    matrix: &M,
) {
    let nrows = addr.len();
    let nsrcs = matrix.sources();
    if nrows == 0 || row_len == 0 {
        return;
    }
    if nsrcs == 0 {
        if !ACC {
            for j in 0..nrows {
                let start = addr.row_start(j);
                dst[start..start + row_len].fill(0);
            }
        }
        return;
    }
    if !ACC {
        let src0 = matrix.source_bytes(0);
        for j in 0..nrows {
            let start = addr.row_start(j);
            mul_row::<F, false>(
                &mut dst[start..start + row_len],
                matrix.coeff_value(0, j),
                src0,
            );
        }
    }
    let start_s = usize::from(!ACC);
    for s in start_s..nsrcs {
        let src = matrix.source_bytes(s);
        for j in 0..nrows {
            let start = addr.row_start(j);
            mul_row::<F, true>(
                &mut dst[start..start + row_len],
                matrix.coeff_value(s, j),
                src,
            );
        }
    }
}

/// `dst[i] = a[i] * b[i]`.
#[inline]
pub(crate) fn mul_elementwise_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, x), y) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(a.chunks_exact(F::BYTES))
        .zip(b.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(x) * F::decode(y));
    }
}

/// `dst[i] *= src[i]`.
#[inline]
pub(crate) fn mul_elementwise_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(src.chunks_exact(F::BYTES))
    {
        F::encode(d, F::decode(d) * F::decode(s));
    }
}

/// Single-pass elementwise butterfly step over paired rows `(low, high)`.
#[inline]
pub(crate) fn butterfly_assign<F: FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    dir: ButterflyDir,
    twiddle: Elem<F>,
) {
    if twiddle.is_zero() {
        for (l, h) in low
            .chunks_exact_mut(F::BYTES)
            .zip(high.chunks_exact_mut(F::BYTES))
        {
            let u = F::decode(l);
            let v = F::decode(h);
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit => (u, u),
                ButterflyDir::Dif => (u + v, Elem::<F>::ZERO),
                ButterflyDir::AdditiveForward | ButterflyDir::AdditiveInverse => (u, v + u),
            };
            F::encode(l, u_out);
            F::encode(h, v_out);
        }
        return;
    }
    if twiddle.is_one() {
        for (l, h) in low
            .chunks_exact_mut(F::BYTES)
            .zip(high.chunks_exact_mut(F::BYTES))
        {
            let u = F::decode(l);
            let v = F::decode(h);
            let (u_out, v_out) = match dir {
                ButterflyDir::Dit | ButterflyDir::Dif => (u + v, u - v),
                ButterflyDir::AdditiveForward => {
                    let lo = u + v;
                    (lo, v + lo)
                }
                ButterflyDir::AdditiveInverse => {
                    let hi = v + u;
                    (u + hi, hi)
                }
            };
            F::encode(l, u_out);
            F::encode(h, v_out);
        }
        return;
    }
    for (l, h) in low
        .chunks_exact_mut(F::BYTES)
        .zip(high.chunks_exact_mut(F::BYTES))
    {
        let u = F::decode(l);
        let v = F::decode(h);
        let (u_out, v_out) = match dir {
            ButterflyDir::Dit => {
                let tv = twiddle * v;
                (u + tv, u - tv)
            }
            ButterflyDir::Dif => (u + v, twiddle * (u - v)),
            ButterflyDir::AdditiveForward => {
                let lo = u + twiddle * v;
                (lo, v + lo)
            }
            ButterflyDir::AdditiveInverse => {
                let hi = v + u;
                (u + twiddle * hi, hi)
            }
        };
        F::encode(l, u_out);
        F::encode(h, v_out);
    }
}

/// Single-pass row-batched radix-2 butterfly across paired `(low, high)` row buffers.
#[inline]
pub(crate) fn butterfly_rows_assign<F: FieldBuffer + KernelDispatch, C: Coeffs<F>>(
    low: &mut [u8],
    high: &mut [u8],
    row_len: usize,
    dir: Radix2Dir,
    twiddles: &C,
) {
    let bdir = match dir {
        Radix2Dir::Dit => ButterflyDir::Dit,
        Radix2Dir::Dif => ButterflyDir::Dif,
    };
    for (j, (lo_row, hi_row)) in low
        .chunks_exact_mut(row_len)
        .zip(high.chunks_exact_mut(row_len))
        .enumerate()
    {
        butterfly_assign::<F>(lo_row, hi_row, bdir, twiddles.value(j));
    }
}

/// Returns whether every lane decodes to `ZERO`.
#[inline]
pub(crate) fn is_zero<F: FieldBuffer>(row: &[u8]) -> bool {
    row.chunks_exact(F::BYTES)
        .all(|lane| F::decode(lane).is_zero())
}

/// Returns whether corresponding lanes decode to equal values.
#[inline]
pub(crate) fn is_equal<F: FieldBuffer>(left: &[u8], right: &[u8]) -> bool {
    left.chunks_exact(F::BYTES)
        .zip(right.chunks_exact(F::BYTES))
        .all(|(a, b)| F::decode(a) == F::decode(b))
}

/// Rewrites every lane in place to its canonical encoding.
#[inline]
pub(crate) fn canonicalize_assign<F: FieldBuffer>(dst: &mut [u8]) {
    for lane in dst.chunks_exact_mut(F::BYTES) {
        let value = F::decode(lane);
        F::encode(lane, value);
    }
}

/// Fused matrix accumulation (`ACC == true`) or overwrite (`ACC == false`) into
/// independent destination row slices via row-level `KernelDispatch::mul_row`.
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[inline]
pub(crate) fn matrix_rows_plan<F: KernelDispatch, const ACC: bool>(
    dsts: &mut [&mut [u8]],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    let nrows = dsts.len();
    if nrows == 0 {
        return;
    }
    if srcs.is_empty() {
        if !ACC {
            for dst in dsts.iter_mut() {
                dst.fill(0);
            }
        }
        return;
    }
    if !ACC {
        let row0 = &coeffs[..nrows];
        for (j, dst) in dsts.iter_mut().enumerate() {
            F::mul_row::<false>(RawDispatch, dst, &row0[j], srcs[0]);
        }
    }
    for (s, &src) in srcs.iter().enumerate().skip(usize::from(!ACC)) {
        let row = &coeffs[s * nrows..(s + 1) * nrows];
        for (j, dst) in dsts.iter_mut().enumerate() {
            F::mul_row::<true>(RawDispatch, dst, &row[j], src);
        }
    }
}

/// Portable lane-parallel Horner evaluation: `dst[i] = sum_j coeffs[j] * points[i]^j`.
#[inline]
pub(crate) fn horner_lanes_into<F: FieldBuffer>(dst: &mut [u8], points: &[u8], coeffs: &[u8]) {
    if dst.is_empty() {
        return;
    }
    if coeffs.is_empty() {
        dst.fill(0);
        return;
    }
    for (d_lane, p_lane) in dst
        .chunks_exact_mut(F::BYTES)
        .zip(points.chunks_exact(F::BYTES))
    {
        let x = F::decode(p_lane);
        let mut acc = Elem::<F>::ZERO;
        for c_lane in coeffs.chunks_exact(F::BYTES).rev() {
            acc = (acc * x) + F::decode(c_lane);
        }
        F::encode(d_lane, acc);
    }
}

#[cfg(test)]
mod tests {
    use core::hint::black_box;

    use super::*;
    use crate::__private::FieldDesc;
    use crate::binary::{Aes8, FanPaar2, Gf1, Rijndael16};
    use crate::extension::QuadMersenne31;
    use crate::field::dispatch::{ContiguousRows, ScatteredRows, UnpreparedTerms};
    use crate::prime::Mersenne31;

    crate::field! {
        Poly5 = binary(0x25);
        Norm4 = binary(0x13, basis = normal(0x8));
        Norm8 = binary(0x11B, basis = normal(0x20));
        Gf1Pack5 = extension(Gf1, [1, 0, 1, 0, 0], storage = packed);
        Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0], storage = components);
        Gf1Comp8 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0], storage = components);
        Poly5Comp = extension(Poly5, [1, 1], storage = components);
        AesComp16 = extension(Aes8, [0x20, 0x01], storage = components);
    }

    #[test]
    fn is_full_byte_xor_covers_all_descriptor_shapes() {
        let unused_desc = Descriptor {
            nodes: [DescNode::Unused; MAX_NODES],
            len: 1,
            root: 0,
        };
        assert!(!is_full_byte_xor(black_box(&unused_desc)));
        assert!(!is_full_byte_xor_at(black_box(&Aes8::DESC), black_box(8)));
        assert!(!is_full_byte_xor_at(black_box(&Aes8::DESC), black_box(255)));

        assert!(!is_full_byte_xor(black_box(&Gf1::DESC)));
        assert!(!is_full_byte_xor(black_box(&Mersenne31::DESC)));
        assert!(!is_full_byte_xor(black_box(&Poly5::DESC)));
        assert!(is_full_byte_xor(black_box(&Aes8::DESC)));
        assert!(!is_full_byte_xor(black_box(&Norm4::DESC)));
        assert!(is_full_byte_xor(black_box(&Norm8::DESC)));
        assert!(!is_full_byte_xor(black_box(&QuadMersenne31::DESC)));
        assert!(is_full_byte_xor(black_box(&Rijndael16::DESC)));
        assert!(!is_full_byte_xor(black_box(&Gf1Pack5::DESC)));
        assert!(is_full_byte_xor(black_box(&Gf1Comp8::DESC)));
        assert!(!is_full_byte_xor(black_box(&Gf1Comp5::DESC)));
        assert!(is_full_byte_xor(black_box(&AesComp16::DESC)));
        assert!(!is_full_byte_xor(black_box(&Poly5Comp::DESC)));
    }

    #[test]
    fn fallback_gather_scatter_and_scalar_ops() {
        let region_aes = [1u8, 2, 3, 4, 5, 6];
        let mut dst_aes = [0x10u8, 0x20];
        add_gather_offsets::<Aes8>(&region_aes, &mut dst_aes, &[0, 4]);
        assert_eq!(dst_aes, [0x10 ^ 1 ^ 5, 0x20 ^ 2 ^ 6]);

        let m_one = Elem::<Mersenne31>::from_raw(3);
        let m_two = Elem::<Mersenne31>::from_raw(5);
        let mut region_m = [0u8; 8];
        Mersenne31::encode(&mut region_m[0..4], m_one);
        Mersenne31::encode(&mut region_m[4..8], m_two);
        let mut dst_m = [0u8; 4];
        Mersenne31::encode(&mut dst_m, Elem::<Mersenne31>::from_raw(7));
        add_gather_offsets::<Mersenne31>(&region_m, &mut dst_m, &[0, 4]);
        assert_eq!(Mersenne31::decode(&dst_m), Elem::<Mersenne31>::from_raw(15));

        let region_fp2 = [0xFFu8, 0x02];
        let mut dst_fp2 = [0x01u8];
        add_gather_offsets::<FanPaar2>(&region_fp2, &mut dst_fp2, &[0, 1]);
        assert_eq!(dst_fp2, [0x01 ^ 0x03 ^ 0x02]);

        let mut sub_out = [0u8; 2];
        sub_into::<Aes8>(&mut sub_out, &[0x11, 0x22], &[0x01, 0x02]);
        assert_eq!(sub_out, [0x10, 0x20]);
        sub_assign::<Aes8>(&mut sub_out, &[0x10, 0x20]);
        assert!(is_zero::<Aes8>(&sub_out));

        let mut m_sub = [0u8; 4];
        sub_into::<Mersenne31>(&mut m_sub, &region_m[4..8], &region_m[0..4]);
        assert_eq!(Mersenne31::decode(&m_sub), Elem::<Mersenne31>::from_raw(2));
        sub_assign::<Mersenne31>(&mut m_sub, &region_m[0..4]);
        assert_eq!(
            Mersenne31::decode(&m_sub),
            Elem::<Mersenne31>::from_raw(0x7FFF_FFFE)
        );

        let mut aes_scalar = [1u8, 2, 3];
        add_scalar::<Aes8, false>(&mut aes_scalar, black_box(Elem::<Aes8>::ZERO));
        assert_eq!(aes_scalar, [1, 2, 3]);
        add_scalar::<Aes8, true>(&mut aes_scalar, black_box(Elem::<Aes8>::from_raw(4)));
        assert_eq!(aes_scalar, [5, 6, 7]);
        add_scalar::<Mersenne31, true>(&mut m_sub, black_box(Elem::<Mersenne31>::from_raw(1)));
        assert_eq!(
            Mersenne31::decode(&m_sub),
            Elem::<Mersenne31>::from_raw(0x7FFF_FFFD)
        );

        let mut padded = [0xFFu8, 0xFE];
        mul_assign::<FanPaar2>(&mut padded, black_box(Elem::<FanPaar2>::ONE));
        assert_eq!(padded, [0x03, 0x02]);
        mul_assign::<FanPaar2>(&mut padded, black_box(Elem::<FanPaar2>::from_raw(2)));
        assert_eq!(
            padded,
            [
                (Elem::<FanPaar2>::from_raw(3) * Elem::<FanPaar2>::from_raw(2)).to_raw(),
                (Elem::<FanPaar2>::from_raw(2) * Elem::<FanPaar2>::from_raw(2)).to_raw()
            ]
        );
        mul_assign::<FanPaar2>(&mut padded, black_box(Elem::<FanPaar2>::ZERO));
        assert_eq!(padded, [0, 0]);
        let mut aes_mul = [0x11u8, 0x22];
        mul_assign::<Aes8>(&mut aes_mul, black_box(Elem::<Aes8>::ONE));
        assert_eq!(aes_mul, [0x11, 0x22]);

        let mut row_buf = [0x55u8, 0x66];
        mul_row::<FanPaar2, false>(
            &mut row_buf,
            black_box(Elem::<FanPaar2>::ZERO),
            &[0xFF, 0xFF],
        );
        assert_eq!(row_buf, [0, 0]);
        mul_row::<FanPaar2, true>(
            &mut row_buf,
            black_box(Elem::<FanPaar2>::ZERO),
            &[0xFF, 0xFF],
        );
        assert_eq!(row_buf, [0, 0]);
        mul_row::<FanPaar2, false>(
            &mut row_buf,
            black_box(Elem::<FanPaar2>::ONE),
            &[0xFF, 0xFE],
        );
        assert_eq!(row_buf, [0x03, 0x02]);
        mul_row::<FanPaar2, true>(
            &mut row_buf,
            black_box(Elem::<FanPaar2>::ONE),
            &[0x01, 0x02],
        );
        assert_eq!(row_buf, [0x02, 0x00]);
        let mut mr_aes = [0u8; 2];
        mul_row::<Aes8, false>(&mut mr_aes, black_box(Elem::<Aes8>::ONE), &[0x12, 0x34]);
        assert_eq!(mr_aes, [0x12, 0x34]);
    }

    #[test]
    fn fallback_matrix_plan_and_gather_scatter_edge_paths() {
        let empty_coeffs: &[Elem<Aes8>] = &[];
        let mut g_dst = [0xAAu8, 0xBB];
        gather::<Aes8, false, _>(&mut g_dst, &empty_coeffs, &[]);
        assert_eq!(g_dst, [0, 0]);
        g_dst = [0xAA, 0xBB];
        gather::<Aes8, true, _>(&mut g_dst, &empty_coeffs, &[]);
        assert_eq!(g_dst, [0xAA, 0xBB]);
        let two_coeffs: &[Elem<Aes8>] = &[Elem::<Aes8>::from_raw(2), Elem::<Aes8>::from_raw(3)];
        let s0: &[u8] = &[0x04, 0x05];
        let s1: &[u8] = &[0x06, 0x07];
        gather::<Aes8, false, _>(&mut g_dst, &two_coeffs, &[s0, s1]);
        gather::<Aes8, true, _>(&mut g_dst, &two_coeffs, &[s0, s1]);
        assert_eq!(g_dst, [0, 0]);
        let mut sc_rows = [0u8; 4];
        scatter::<Aes8, false, _>(&mut sc_rows, 2, &two_coeffs, s0);
        scatter::<Aes8, true, _>(&mut sc_rows, 2, &two_coeffs, s1);
        assert_eq!(
            &sc_rows[0..2],
            &[
                (Elem::<Aes8>::from_raw(2)
                    * (Elem::<Aes8>::from_raw(4) + Elem::<Aes8>::from_raw(6)))
                .to_raw(),
                (Elem::<Aes8>::from_raw(2)
                    * (Elem::<Aes8>::from_raw(5) + Elem::<Aes8>::from_raw(7)))
                .to_raw(),
            ]
        );

        let empty_terms: [(&[Elem<Aes8>], &[u8]); 0] = [];
        let empty_mat = UnpreparedTerms::<Aes8> {
            terms: &empty_terms,
        };
        let mut mat_buf = [0x99u8; 4];
        matrix::<Aes8, false, _, _>(
            &mut mat_buf,
            2,
            &ContiguousRows {
                count: 0,
                row_len: 2,
            },
            &empty_mat,
        );
        matrix::<Aes8, true, _, _>(
            &mut mat_buf,
            0,
            &ContiguousRows {
                count: 2,
                row_len: 0,
            },
            &empty_mat,
        );
        matrix::<Aes8, true, _, _>(
            &mut mat_buf,
            2,
            &ContiguousRows {
                count: 2,
                row_len: 2,
            },
            &empty_mat,
        );
        assert_eq!(mat_buf, [0x99; 4]);
        matrix::<Aes8, false, _, _>(
            &mut mat_buf,
            2,
            &ContiguousRows {
                count: 2,
                row_len: 2,
            },
            &empty_mat,
        );
        assert_eq!(mat_buf, [0; 4]);

        let row0_c: &[Elem<Aes8>] = &[Elem::<Aes8>::ONE, Elem::<Aes8>::from_raw(2)];
        let row1_c: &[Elem<Aes8>] = &[Elem::<Aes8>::from_raw(3), Elem::<Aes8>::from_raw(4)];
        let terms_arr = [(row0_c, s0), (row1_c, s1)];
        let full_mat = UnpreparedTerms::<Aes8> { terms: &terms_arr };
        let scattered = ScatteredRows { starts: &[0, 2] };
        matrix::<Aes8, false, _, _>(&mut mat_buf, 2, &scattered, &full_mat);
        let mut m_acc = mat_buf;
        matrix::<Aes8, true, _, _>(&mut m_acc, 2, &scattered, &full_mat);
        assert!(is_zero::<Aes8>(&m_acc));
    }

    #[test]
    fn fallback_matrix_rows_plan_edge_paths() {
        let s0: &[u8] = &[0x04, 0x05];
        let p0 = Aes8::prepare(RawDispatch, Elem::<Aes8>::ONE);
        let p1 = Aes8::prepare(RawDispatch, Elem::<Aes8>::from_raw(2));
        let mut empty_dsts: [&mut [u8]; 0] = [];
        matrix_rows_plan::<Aes8, false>(&mut empty_dsts, &[], &[]);
        matrix_rows_plan::<Aes8, true>(&mut empty_dsts, &[], &[]);
        let mut d0 = [0xAAu8, 0xBB];
        let mut d1 = [0xCCu8, 0xDD];
        {
            let mut dsts: [&mut [u8]; 2] = [&mut d0, &mut d1];
            matrix_rows_plan::<Aes8, true>(&mut dsts, &[], &[]);
        }
        assert_eq!(d0, [0xAA, 0xBB]);
        {
            let mut dsts: [&mut [u8]; 2] = [&mut d0, &mut d1];
            matrix_rows_plan::<Aes8, false>(&mut dsts, &[], &[]);
        }
        assert_eq!(d0, [0, 0]);
        assert_eq!(d1, [0, 0]);
        {
            let mut dsts: [&mut [u8]; 2] = [&mut d0, &mut d1];
            matrix_rows_plan::<Aes8, false>(&mut dsts, &[p0, p1], &[s0]);
            matrix_rows_plan::<Aes8, true>(&mut dsts, &[p0, p1], &[s0]);
        }
        assert!(is_equal::<Aes8>(&d0, &[0, 0]));
    }

    #[test]
    fn fallback_horner_elementwise_and_butterflies() {
        let two_coeffs: &[Elem<Aes8>] = &[Elem::<Aes8>::from_raw(2), Elem::<Aes8>::from_raw(3)];
        let s0: &[u8] = &[0x04, 0x05];
        let s1: &[u8] = &[0x06, 0x07];

        let mut h_dst = [0x77u8; 2];
        horner_lanes_into::<Aes8>(&mut [], &[], &[]);
        horner_lanes_into::<Aes8>(&mut h_dst, s0, &[]);
        assert_eq!(h_dst, [0, 0]);
        horner_lanes_into::<Aes8>(&mut h_dst, s0, &[0x2A]);
        assert_eq!(h_dst, [0x2A, 0x2A]);
        horner_lanes_into::<Aes8>(&mut h_dst, s0, &[0x01, 0x02]);
        assert_eq!(
            h_dst,
            [
                (Elem::<Aes8>::from_raw(1) + Elem::<Aes8>::from_raw(2) * Elem::<Aes8>::from_raw(4))
                    .to_raw(),
                (Elem::<Aes8>::from_raw(1) + Elem::<Aes8>::from_raw(2) * Elem::<Aes8>::from_raw(5))
                    .to_raw(),
            ]
        );

        let mut e_dst = [0u8; 2];
        mul_elementwise_into::<Aes8>(&mut e_dst, s0, s1);
        let mut e_assign = [s0[0], s0[1]];
        mul_elementwise_assign::<Aes8>(&mut e_assign, s1);
        assert!(is_equal::<Aes8>(&e_dst, &e_assign));

        for tw in [
            Elem::<Aes8>::ZERO,
            Elem::<Aes8>::ONE,
            Elem::<Aes8>::from_raw(0x53),
        ] {
            for dir in [
                ButterflyDir::Dit,
                ButterflyDir::Dif,
                ButterflyDir::AdditiveForward,
                ButterflyDir::AdditiveInverse,
            ] {
                let mut lo = [0x11u8, 0x22];
                let mut hi = [0x33u8, 0x44];
                butterfly_assign::<Aes8>(&mut lo, &mut hi, dir, black_box(tw));
            }
        }
        let mut b_lo = [1u8, 2, 3, 4];
        let mut b_hi = [5u8, 6, 7, 8];
        butterfly_rows_assign::<Aes8, _>(&mut b_lo, &mut b_hi, 2, Radix2Dir::Dit, &two_coeffs);
        butterfly_rows_assign::<Aes8, _>(&mut b_lo, &mut b_hi, 2, Radix2Dir::Dif, &two_coeffs);
    }
}
