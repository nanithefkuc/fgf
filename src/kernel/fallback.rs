//! The default bodies of the dispatch contract's entries.
//!
//! The field layer's [`KernelDispatch`] and
//! [`StorageDispatch`](crate::field::extension::storage::StorageDispatch)
//! contracts are declarations only; this module owns every body an
//! implementation may forward to, so a row or storage that omits an entry
//! runs exactly the composition the contract declares as its default.
//! Each free function reaches other entries through the row `F` — never
//! through another fallback — so specialized overrides keep composing.
//! The macros at the bottom emit the forwarding methods an implementation
//! lists by operation name.

use crate::field::dispatch::{KernelDispatch, RawDispatch};
use crate::field::{Elem, Field, FieldBuffer, FieldElem, PrimeIdentity};

use super::{bytes, prime};

/// Folds byte-offset sources one at a time through `add_assign`.
pub(crate) fn add_gather_offsets<F: KernelDispatch>(
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    let live = dst.len();
    for &start in offsets {
        F::add_assign(
            RawDispatch,
            dst,
            &region[start as usize..start as usize + live],
        );
    }
}

/// Folds slice-addressed sources one at a time through `add_assign`.
#[inline]
pub(crate) fn add_gather_slices<F: KernelDispatch>(dst: &mut [u8], srcs: &[&[u8]]) {
    for &src in srcs {
        F::add_assign(RawDispatch, dst, src);
    }
}

/// Folds slice-addressed sources one at a time through `sub_assign`.
#[inline]
pub(crate) fn sub_gather_slices<F: KernelDispatch>(dst: &mut [u8], srcs: &[&[u8]]) {
    for &src in srcs {
        F::sub_assign(RawDispatch, dst, src);
    }
}

/// Folds byte-offset sources one at a time through `sub_assign`.
#[inline]
pub(crate) fn sub_gather_offsets<F: KernelDispatch>(
    region: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
) {
    let live = dst.len();
    for &start in offsets {
        F::sub_assign(
            RawDispatch,
            dst,
            &region[start as usize..start as usize + live],
        );
    }
}

/// Pairwise row addition over the whole buffers.
pub(crate) fn add_assign_rows<F: KernelDispatch>(dst: &mut [u8], src: &[u8], _row_len: usize) {
    F::add_assign(RawDispatch, dst, src);
}

/// Pairwise row subtraction over the whole buffers.
pub(crate) fn sub_assign_rows<F: KernelDispatch>(dst: &mut [u8], src: &[u8], _row_len: usize) {
    F::sub_assign(RawDispatch, dst, src);
}

/// Out-of-place subtraction: copy the first operand, then subtract in place.
pub(crate) fn sub_into<F: KernelDispatch>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    dst.copy_from_slice(a);
    F::sub_assign(RawDispatch, dst, b);
}

/// One source overwrites many rows through the fused single-row kernel.
///
/// Zero and unit coefficients take the same shortcuts as
/// [`crate::ops::mul_into`]: a zero row is filled with zero bytes and a unit
/// row receives the source bytes verbatim, noncanonical lanes included.
pub(crate) fn mul_into_scatter<F: KernelDispatch>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[Elem<F>],
    src: &[u8],
) {
    for (row, &coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
        if coeff.is_zero() {
            row.fill(0);
        } else if coeff.is_one() {
            row.copy_from_slice(src);
        } else {
            F::mul_into(RawDispatch, row, &F::prepare(RawDispatch, coeff), src);
        }
    }
}

/// Many sources overwrite one row: fused first term, then accumulation.
pub(crate) fn mul_into_gather<F: KernelDispatch>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    srcs: &[&[u8]],
) {
    let mut pairs = coeffs.iter().copied().zip(srcs.iter().copied());
    let Some((first, src)) = pairs.next() else {
        dst.fill(0);
        return;
    };
    F::mul_into(RawDispatch, dst, &F::prepare(RawDispatch, first), src);
    for (coeff, src) in pairs {
        F::mul_add(RawDispatch, dst, &F::prepare(RawDispatch, coeff), src);
    }
}

/// Prepared single-coefficient AXPY per row.
#[cfg(feature = "alloc")]
pub(crate) fn mul_add_scatter_with<F: KernelDispatch>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &[F::Prepared],
    src: &[u8],
) {
    for (row, coeff) in rows.chunks_exact_mut(row_len).zip(coeffs) {
        F::mul_add(RawDispatch, row, coeff, src);
    }
}

/// Prepared-plan scatter: the row's prepared scatter entry.
#[cfg(feature = "alloc")]
pub(crate) fn mul_add_scatter_plan<F: KernelDispatch>(
    rows: &mut [u8],
    row_len: usize,
    _values: &[Elem<F>],
    coeffs: &[F::Prepared],
    src: &[u8],
) {
    F::mul_add_scatter_with(RawDispatch, rows, row_len, coeffs, src);
}

/// Prepared single-coefficient AXPY per source.
#[cfg(feature = "alloc")]
pub(crate) fn mul_add_gather_with<F: KernelDispatch>(
    dst: &mut [u8],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    for (coeff, &src) in coeffs.iter().zip(srcs) {
        F::mul_add(RawDispatch, dst, coeff, src);
    }
}

/// Prepared-plan gather: the row's prepared gather entry.
#[cfg(feature = "alloc")]
pub(crate) fn mul_add_gather_plan<F: KernelDispatch>(
    dst: &mut [u8],
    _values: &[Elem<F>],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    F::mul_add_gather_with(RawDispatch, dst, coeffs, srcs);
}

/// Prepared overwrite of one row: fused first term, then accumulation.
#[cfg(any(feature = "alloc", test))]
pub(crate) fn mul_into_gather_with<F: KernelDispatch>(
    dst: &mut [u8],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    let mut pairs = coeffs.iter().zip(srcs.iter().copied());
    let Some((first, src)) = pairs.next() else {
        dst.fill(0);
        return;
    };
    F::mul_into(RawDispatch, dst, first, src);
    for (coeff, src) in pairs {
        F::mul_add(RawDispatch, dst, coeff, src);
    }
}

/// Prepared-plan dot product: the row's prepared overwrite entry.
#[cfg(feature = "alloc")]
pub(crate) fn mul_into_gather_plan<F: KernelDispatch>(
    dst: &mut [u8],
    _values: &[Elem<F>],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    F::mul_into_gather_with(RawDispatch, dst, coeffs, srcs);
}

/// Allocation-free repeated prepared AXPY over flat row-major
/// coefficients.
#[cfg(feature = "alloc")]
pub(crate) fn mul_add_matrix_plan<F: KernelDispatch>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    values: &[Elem<F>],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    let _ = values;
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

/// Zero the output rows, then accumulate the raw-element terms.
pub(crate) fn mul_into_matrix<F: KernelDispatch>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[Elem<F>], &[u8])],
) {
    for row in rows.chunks_exact_mut(row_len).take(nrows) {
        row.fill(0);
    }
    F::mul_add_matrix(RawDispatch, rows, row_len, nrows, terms);
}

/// Zero the output rows, then run the prepared plan.
#[cfg(feature = "alloc")]
pub(crate) fn mul_into_matrix_plan<F: KernelDispatch>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    values: &[Elem<F>],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    for row in rows.chunks_exact_mut(row_len).take(nrows) {
        row.fill(0);
    }
    F::mul_add_matrix_plan(RawDispatch, rows, row_len, nrows, values, coeffs, srcs);
}

/// Scattered accumulation through the per-row fallback.
pub(crate) fn mul_add_matrix_at<F: KernelDispatch>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    terms: &[(&[Elem<F>], &[u8])],
) {
    F::mul_add_matrix_at_rows(RawDispatch, dst, row_len, row_starts, terms);
}

/// One dispatched `mul_add` per scattered row and term.
pub(crate) fn mul_add_matrix_at_rows<F: KernelDispatch>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    terms: &[(&[Elem<F>], &[u8])],
) {
    for &(coeffs, src) in terms {
        for (&start, &coeff) in row_starts.iter().zip(coeffs) {
            F::mul_add(
                RawDispatch,
                &mut dst[start..start + row_len],
                &F::prepare(RawDispatch, coeff),
                src,
            );
        }
    }
}

/// Allocation-free repeated prepared AXPY over the named scattered rows.
#[cfg(feature = "alloc")]
pub(crate) fn mul_add_matrix_at_plan<F: KernelDispatch>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    values: &[Elem<F>],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    let _ = values;
    let nrows = row_starts.len();
    for (term, &src) in srcs.iter().enumerate() {
        let start = term * nrows;
        for (&at, coeff) in row_starts.iter().zip(&coeffs[start..start + nrows]) {
            F::mul_add(RawDispatch, &mut dst[at..at + row_len], coeff, src);
        }
    }
}

/// Zero the named rows, then accumulate.
pub(crate) fn mul_into_matrix_at<F: KernelDispatch>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    terms: &[(&[Elem<F>], &[u8])],
) {
    for &start in row_starts {
        dst[start..start + row_len].fill(0);
    }
    F::mul_add_matrix_at(RawDispatch, dst, row_len, row_starts, terms);
}

/// Zero the named rows, then run the prepared plan.
#[cfg(feature = "alloc")]
pub(crate) fn mul_into_matrix_at_plan<F: KernelDispatch>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    values: &[Elem<F>],
    coeffs: &[F::Prepared],
    srcs: &[&[u8]],
) {
    for &start in row_starts {
        dst[start..start + row_len].fill(0);
    }
    F::mul_add_matrix_at_plan(RawDispatch, dst, row_len, row_starts, values, coeffs, srcs);
}

/// Broadcast addition: XOR of the encoded value in characteristic two,
/// the modular path otherwise.
pub(crate) fn add_assign_scalar<F: FieldBuffer>(dst: &mut [u8], value: &F::Prepared) {
    let elem = F::prepared_coeff(RawDispatch, value);
    if <<F as Field>::Characteristic as PrimeIdentity>::CHARACTERISTIC == 2 {
        let mut encoded = [0u8; 8];
        F::encode(&mut encoded[..F::BYTES], elem);
        bytes::xor_broadcast(dst, &encoded[..F::BYTES]);
    } else {
        prime::add_assign_scalar::<F>(dst, elem);
    }
}

/// Broadcast subtraction, as [`add_assign_scalar`].
pub(crate) fn sub_assign_scalar<F: FieldBuffer>(dst: &mut [u8], value: &F::Prepared) {
    let elem = F::prepared_coeff(RawDispatch, value);
    if <<F as Field>::Characteristic as PrimeIdentity>::CHARACTERISTIC == 2 {
        let mut encoded = [0u8; 8];
        F::encode(&mut encoded[..F::BYTES], elem);
        bytes::xor_broadcast(dst, &encoded[..F::BYTES]);
    } else {
        prime::sub_assign_scalar::<F>(dst, elem);
    }
}

/// One radix-2 DIT butterfly stage over paired row groups, decoded lane by
/// lane.
///
/// Every raw lane bit pattern is legal and every written lane is canonical,
/// zero and unit twiddles included: the stage computes `w = t * high` for
/// the decoded lanes and encodes `low + w` and `low - w`, so a stage over
/// raw inputs needs no canonicalization pre-pass.
pub(crate) fn butterfly_dit_stage<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    twiddles: &[Elem<F>],
) {
    let half = twiddles.len();
    let half_bytes = half * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        for ((low, high), &tw) in lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .zip(twiddles)
        {
            for (l, h) in low
                .chunks_exact_mut(F::BYTES)
                .zip(high.chunks_exact_mut(F::BYTES))
            {
                let u = F::decode(l);
                let v = F::decode(h);
                let w = v.mul(tw);
                F::encode(l, u.add(w));
                F::encode(h, u.sub(w));
            }
        }
    }
}

/// [`butterfly_dit_stage`] over already-prepared coefficients.
#[cfg(feature = "alloc")]
pub(crate) fn butterfly_dit_stage_with<F: KernelDispatch + FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    twiddles: &[F::Prepared],
) {
    let half = twiddles.len();
    let half_bytes = half * row_len;
    for block in rows.chunks_exact_mut(2 * half_bytes) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        for ((low, high), prepared) in lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .zip(twiddles)
        {
            let tw = F::prepared_coeff(RawDispatch, prepared);
            for (l, h) in low
                .chunks_exact_mut(F::BYTES)
                .zip(high.chunks_exact_mut(F::BYTES))
            {
                let u = F::decode(l);
                let v = F::decode(h);
                let w = v.mul(tw);
                F::encode(l, u.add(w));
                F::encode(h, u.sub(w));
            }
        }
    }
}

/// Whether every lane decodes to zero.
pub(crate) fn is_zero<F: FieldBuffer>(row: &[u8]) -> bool {
    if F::Characteristic::CHARACTERISTIC == 2 && F::STORAGE_BITS == F::DEGREE {
        return row.iter().all(|&byte| byte == 0);
    }
    row.chunks_exact(F::BYTES)
        .all(|lane| F::decode(lane).is_zero())
}

/// Whether corresponding lanes decode to equal values.
pub(crate) fn is_equal<F: FieldBuffer>(left: &[u8], right: &[u8]) -> bool {
    if F::Characteristic::CHARACTERISTIC == 2 && F::STORAGE_BITS == F::DEGREE {
        return left == right;
    }
    left.chunks_exact(F::BYTES)
        .zip(right.chunks_exact(F::BYTES))
        .all(|(a, b)| a == b || F::decode(a) == F::decode(b))
}

/// Canonicalize every lane in place.
pub(crate) fn canonicalize_assign<F: FieldBuffer>(dst: &mut [u8]) {
    if F::Characteristic::CHARACTERISTIC == 2 && F::STORAGE_BITS == F::DEGREE {
        return;
    }
    for lane in dst.chunks_exact_mut(F::BYTES) {
        let value = F::decode(lane);
        F::encode(lane, value);
    }
}

/// Montgomery chunk: stack scratch sized to cover a 512-bit AVX-512 lane
/// of the widest 8-byte lanes without touching the heap.
const RECIP_CHUNK_ELEMS: usize = 64;

/// Stack scratch per staged chunk: `RECIP_CHUNK_ELEMS` lanes of 8-byte storage.
/// Wider component elements stage fewer lanes per chunk; the 64-coordinate
/// degree cap keeps every element within this many bytes.
const RECIP_SCRATCH_BYTES: usize = RECIP_CHUNK_ELEMS * 8;

/// Lanes per chunk that fit both the prefix array and the byte scratch.
fn recip_chunk_elems<F: FieldBuffer>() -> usize {
    assert!(
        F::BYTES <= RECIP_SCRATCH_BYTES,
        "element width exceeds the batch scratch"
    );
    (RECIP_SCRATCH_BYTES / F::BYTES).min(RECIP_CHUNK_ELEMS)
}

/// Default `dst[i] = 1 / src[i]` using chunked Montgomery batch inversion.
pub(crate) fn inv_into<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    let bytes = F::BYTES;
    let mut offset = 0;
    while offset < dst.len() {
        let len = (dst.len() - offset).min(RECIP_CHUNK_ELEMS * bytes);
        batch_invert_into::<F>(&mut dst[offset..offset + len], &src[offset..offset + len]);
        offset += len;
    }
}

/// Default `dst[i] = 1 / dst[i]` using chunked Montgomery batch inversion.
pub(crate) fn inv_assign<F: FieldBuffer>(dst: &mut [u8]) {
    let bytes = F::BYTES;
    let mut scratch = [0u8; RECIP_SCRATCH_BYTES];
    let mut offset = 0;
    while offset < dst.len() {
        let len = (dst.len() - offset).min(recip_chunk_elems::<F>() * bytes);
        scratch[..len].copy_from_slice(&dst[offset..offset + len]);
        batch_invert_into::<F>(&mut dst[offset..offset + len], &scratch[..len]);
        offset += len;
    }
}

/// Default `dst[i] = a[i] / b[i]` using chunked Montgomery batch inversion.
pub(crate) fn div_elementwise_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    let bytes = F::BYTES;
    let elems = dst.len() / bytes;
    let mut recip = [0u8; RECIP_SCRATCH_BYTES];
    let mut offset = 0;
    while offset < elems {
        let count = (elems - offset).min(recip_chunk_elems::<F>());
        let (rbuf, _) = recip.split_at_mut(count * bytes);
        batch_invert_into::<F>(rbuf, &b[offset * bytes..(offset + count) * bytes]);
        for index in 0..count {
            let lane = offset + index;
            let value = F::decode(&a[lane * bytes..(lane + 1) * bytes]);
            let inverse = F::decode(&rbuf[index * bytes..(index + 1) * bytes]);
            F::encode(
                &mut dst[lane * bytes..(lane + 1) * bytes],
                value.mul(inverse),
            );
        }
        offset += count;
    }
}

/// Default `dst[i] /= src[i]` using chunked Montgomery batch inversion.
pub(crate) fn div_elementwise_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    let bytes = F::BYTES;
    let mut num = [0u8; RECIP_SCRATCH_BYTES];
    let mut den = [0u8; RECIP_SCRATCH_BYTES];
    let mut offset = 0;
    while offset < dst.len() {
        let len = (dst.len() - offset).min(recip_chunk_elems::<F>() * bytes);
        num[..len].copy_from_slice(&dst[offset..offset + len]);
        den[..len].copy_from_slice(&src[offset..offset + len]);
        div_elementwise_into::<F>(&mut dst[offset..offset + len], &num[..len], &den[..len]);
        offset += len;
    }
}

/// Montgomery batch inversion of one `dst.len() <= RECIP_CHUNK_ELEMS * BYTES`
/// chunk: prefix products as `Elem`s on the stack, one scalar inversion,
/// then a backward pass writing reciprocals. Zero lanes hold the running
/// product unchanged and read back zero.
fn batch_invert_into<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    let bytes = F::BYTES;
    let elems = src.len() / bytes;
    // `Elem<F>` is `Copy`; the prefix array costs one element per lane
    // on the stack, no heap, no decode overhead beyond the lane reads.
    let mut prefix = [Elem::<F>::ZERO; RECIP_CHUNK_ELEMS];
    let mut acc = Elem::<F>::ONE;
    for (slot, lane) in prefix.iter_mut().take(elems).zip(src.chunks_exact(bytes)) {
        let value = F::decode(lane);
        if !value.is_zero() {
            acc = acc.mul(value);
        }
        *slot = acc;
    }
    // One inversion of the nonzero product. An all-zero chunk inverts the
    // identity, and every lane below still maps to zero.
    let mut suffix = acc.inv();
    for i in (0..elems).rev() {
        let value = F::decode(&src[i * bytes..(i + 1) * bytes]);
        if value.is_zero() {
            F::encode(&mut dst[i * bytes..(i + 1) * bytes], Elem::<F>::ZERO);
        } else {
            let before = if i == 0 {
                Elem::<F>::ONE
            } else {
                prefix[i - 1]
            };
            F::encode(&mut dst[i * bytes..(i + 1) * bytes], before.mul(suffix));
            suffix = suffix.mul(value);
        }
    }
}

/// Emit one forwarding entry of the dispatch contracts, selected by
/// operation name.
///
/// The `row` form implements a [`KernelDispatch`] entry for `Self`; the
/// `storage` form implements a
/// [`StorageDispatch`](crate::field::extension::storage::StorageDispatch)
/// entry over the row parameter `F`. Each emitted body forwards to the
/// free function in this module holding the contract's default
/// composition, so an implementation listing a name here gets exactly the
/// contract's default behavior.
macro_rules! fallback_entry {
    (row backend) => {
        #[inline]
        fn backend(_proof: $crate::field::dispatch::RawDispatch) -> Backend {
            Backend::Scalar
        }
    };
    (row add_gather_offsets) => {
        #[inline]
        fn add_gather_offsets(
            _proof: $crate::field::dispatch::RawDispatch,
            region: &[u8],
            dst: &mut [u8],
            offsets: &[u32],
        ) {
            $crate::kernel::fallback::add_gather_offsets::<Self>(region, dst, offsets)
        }
    };
    (row add_assign_rows) => {
        #[inline]
        fn add_assign_rows(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            src: &[u8],
            row_len: usize,
        ) {
            $crate::kernel::fallback::add_assign_rows::<Self>(dst, src, row_len)
        }
    };
    (row sub_assign_rows) => {
        #[inline]
        fn sub_assign_rows(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            src: &[u8],
            row_len: usize,
        ) {
            $crate::kernel::fallback::sub_assign_rows::<Self>(dst, src, row_len)
        }
    };
    (row sub_into) => {
        #[inline]
        fn sub_into(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            a: &[u8],
            b: &[u8],
        ) {
            $crate::kernel::fallback::sub_into::<Self>(dst, a, b)
        }
    };
    (row mul_into_scatter) => {
        #[inline]
        fn mul_into_scatter(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            coeffs: &[Elem<Self>],
            src: &[u8],
        ) {
            $crate::kernel::fallback::mul_into_scatter::<Self>(rows, row_len, coeffs, src)
        }
    };
    (row mul_into_gather) => {
        #[inline]
        fn mul_into_gather(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            coeffs: &[Elem<Self>],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_gather::<Self>(dst, coeffs, srcs)
        }
    };
    (row mul_add_scatter_with) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_scatter_with(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            coeffs: &[Self::Prepared],
            src: &[u8],
        ) {
            $crate::kernel::fallback::mul_add_scatter_with::<Self>(rows, row_len, coeffs, src)
        }
    };
    (row mul_add_scatter_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_scatter_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            src: &[u8],
        ) {
            $crate::kernel::fallback::mul_add_scatter_plan::<Self>(
                rows, row_len, values, coeffs, src,
            )
        }
    };
    (row mul_add_gather_with) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_gather_with(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_gather_with::<Self>(dst, coeffs, srcs)
        }
    };
    (row mul_add_gather_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_gather_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_gather_plan::<Self>(dst, values, coeffs, srcs)
        }
    };
    (row mul_into_gather_with) => {
        #[cfg(any(feature = "alloc", test))]
        #[inline]
        fn mul_into_gather_with(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_gather_with::<Self>(dst, coeffs, srcs)
        }
    };
    (row mul_into_gather_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_into_gather_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_gather_plan::<Self>(dst, values, coeffs, srcs)
        }
    };
    (row mul_add_matrix_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_matrix_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_matrix_plan::<Self>(
                rows, row_len, nrows, values, coeffs, srcs,
            )
        }
    };
    (row mul_into_matrix) => {
        #[inline]
        fn mul_into_matrix(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            terms: &[(&[Elem<Self>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_into_matrix::<Self>(rows, row_len, nrows, terms)
        }
    };
    (row mul_into_matrix_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_into_matrix_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_matrix_plan::<Self>(
                rows, row_len, nrows, values, coeffs, srcs,
            )
        }
    };
    (row mul_add_matrix_at) => {
        #[inline]
        fn mul_add_matrix_at(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            terms: &[(&[Elem<Self>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_add_matrix_at::<Self>(dst, row_len, row_starts, terms)
        }
    };
    (row mul_add_matrix_at_rows) => {
        #[inline]
        fn mul_add_matrix_at_rows(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            terms: &[(&[Elem<Self>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_add_matrix_at_rows::<Self>(
                dst, row_len, row_starts, terms,
            )
        }
    };
    (row mul_add_matrix_at_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_matrix_at_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_matrix_at_plan::<Self>(
                dst, row_len, row_starts, values, coeffs, srcs,
            )
        }
    };
    (row mul_into_matrix_at) => {
        #[inline]
        fn mul_into_matrix_at(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            terms: &[(&[Elem<Self>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_into_matrix_at::<Self>(dst, row_len, row_starts, terms)
        }
    };
    (row mul_into_matrix_at_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_into_matrix_at_plan(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            values: &[Elem<Self>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_matrix_at_plan::<Self>(
                dst, row_len, row_starts, values, coeffs, srcs,
            )
        }
    };
    (row add_assign_scalar) => {
        #[inline]
        fn add_assign_scalar(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            value: &Self::Prepared,
        ) {
            $crate::kernel::fallback::add_assign_scalar::<Self>(dst, value)
        }
    };
    (row sub_assign_scalar) => {
        #[inline]
        fn sub_assign_scalar(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            value: &Self::Prepared,
        ) {
            $crate::kernel::fallback::sub_assign_scalar::<Self>(dst, value)
        }
    };
    (row butterfly_dit_stage) => {
        #[inline]
        fn butterfly_dit_stage(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            twiddles: &[Elem<Self>],
        ) where
            Self: $crate::field::FieldBuffer,
        {
            $crate::kernel::fallback::butterfly_dit_stage::<Self>(rows, row_len, twiddles)
        }
    };
    (row butterfly_dit_stage_with) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn butterfly_dit_stage_with(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            twiddles: &[Self::Prepared],
        ) where
            Self: $crate::field::FieldBuffer,
        {
            $crate::kernel::fallback::butterfly_dit_stage_with::<Self>(rows, row_len, twiddles)
        }
    };
    (row is_zero) => {
        #[inline]
        fn is_zero(_proof: $crate::field::dispatch::RawDispatch, row: &[u8]) -> bool
        where
            Self: $crate::field::FieldBuffer,
        {
            $crate::kernel::fallback::is_zero::<Self>(row)
        }
    };
    (row is_equal) => {
        #[inline]
        fn is_equal(_proof: $crate::field::dispatch::RawDispatch, left: &[u8], right: &[u8]) -> bool
        where
            Self: $crate::field::FieldBuffer,
        {
            $crate::kernel::fallback::is_equal::<Self>(left, right)
        }
    };
    (row canonicalize_assign) => {
        #[inline]
        fn canonicalize_assign(_proof: $crate::field::dispatch::RawDispatch, dst: &mut [u8])
        where
            Self: $crate::field::FieldBuffer,
        {
            $crate::kernel::fallback::canonicalize_assign::<Self>(dst)
        }
    };
    (row dot_product) => {
        #[inline]
        fn dot_product(
            _proof: $crate::field::dispatch::RawDispatch,
            a: &[u8],
            b: &[u8],
        ) -> $crate::field::Elem<Self>
        where
            Self: $crate::field::FieldBuffer,
        {
            $crate::kernel::scalar::dot_product::<Self>(a, b)
        }
    };

    (storage backend) => {
        #[inline]
        fn backend<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
        ) -> Backend {
            Backend::Scalar
        }
    };
    (storage add_assign_rows) => {
        #[inline]
        fn add_assign_rows<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            src: &[u8],
            row_len: usize,
        ) {
            $crate::kernel::fallback::add_assign_rows::<F>(dst, src, row_len)
        }
    };
    (storage sub_assign_rows) => {
        #[inline]
        fn sub_assign_rows<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            src: &[u8],
            row_len: usize,
        ) {
            $crate::kernel::fallback::sub_assign_rows::<F>(dst, src, row_len)
        }
    };
    (storage sub_into) => {
        #[inline]
        fn sub_into<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            a: &[u8],
            b: &[u8],
        ) {
            $crate::kernel::fallback::sub_into::<F>(dst, a, b)
        }
    };
    (storage mul_into_scatter) => {
        #[inline]
        fn mul_into_scatter<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            coeffs: &[Elem<F>],
            src: &[u8],
        ) {
            $crate::kernel::fallback::mul_into_scatter::<F>(rows, row_len, coeffs, src)
        }
    };
    (storage mul_into_gather) => {
        #[inline]
        fn mul_into_gather<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            coeffs: &[Elem<F>],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_gather::<F>(dst, coeffs, srcs)
        }
    };
    (storage mul_add_scatter_with) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_scatter_with<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            coeffs: &[Self::Prepared],
            src: &[u8],
        ) {
            $crate::kernel::fallback::mul_add_scatter_with::<F>(rows, row_len, coeffs, src)
        }
    };
    (storage mul_add_gather_with) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_gather_with<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_gather_with::<F>(dst, coeffs, srcs)
        }
    };
    (storage mul_into_gather_with) => {
        #[cfg(any(feature = "alloc", test))]
        #[inline]
        fn mul_into_gather_with<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_gather_with::<F>(dst, coeffs, srcs)
        }
    };
    (storage mul_into_gather_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_into_gather_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_gather_plan::<F>(dst, values, coeffs, srcs)
        }
    };
    (storage mul_into_matrix) => {
        #[inline]
        fn mul_into_matrix<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            terms: &[(&[Elem<F>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_into_matrix::<F>(rows, row_len, nrows, terms)
        }
    };
    (storage mul_into_matrix_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_into_matrix_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_matrix_plan::<F>(
                rows, row_len, nrows, values, coeffs, srcs,
            )
        }
    };
    (storage mul_add_matrix_at) => {
        #[inline]
        fn mul_add_matrix_at<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            terms: &[(&[Elem<F>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_add_matrix_at::<F>(dst, row_len, row_starts, terms)
        }
    };
    (storage mul_add_matrix_at_rows) => {
        #[inline]
        fn mul_add_matrix_at_rows<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            terms: &[(&[Elem<F>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_add_matrix_at_rows::<F>(dst, row_len, row_starts, terms)
        }
    };
    (storage mul_add_matrix_at_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_matrix_at_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_matrix_at_plan::<F>(
                dst, row_len, row_starts, values, coeffs, srcs,
            )
        }
    };
    (storage mul_into_matrix_at) => {
        #[inline]
        fn mul_into_matrix_at<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            terms: &[(&[Elem<F>], &[u8])],
        ) {
            $crate::kernel::fallback::mul_into_matrix_at::<F>(dst, row_len, row_starts, terms)
        }
    };
    (storage mul_into_matrix_at_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_into_matrix_at_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            row_len: usize,
            row_starts: &[usize],
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_into_matrix_at_plan::<F>(
                dst, row_len, row_starts, values, coeffs, srcs,
            )
        }
    };
    (storage add_gather_offsets) => {
        #[inline]
        fn add_gather_offsets<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            region: &[u8],
            dst: &mut [u8],
            offsets: &[u32],
        ) {
            $crate::kernel::fallback::add_gather_offsets::<F>(region, dst, offsets)
        }
    };
    (storage mul_add_scatter_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_scatter_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            src: &[u8],
        ) {
            $crate::kernel::fallback::mul_add_scatter_plan::<F>(rows, row_len, values, coeffs, src)
        }
    };
    (storage mul_add_gather_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_gather_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_gather_plan::<F>(dst, values, coeffs, srcs)
        }
    };
    (storage mul_add_matrix_plan) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn mul_add_matrix_plan<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            nrows: usize,
            values: &[Elem<F>],
            coeffs: &[Self::Prepared],
            srcs: &[&[u8]],
        ) {
            $crate::kernel::fallback::mul_add_matrix_plan::<F>(
                rows, row_len, nrows, values, coeffs, srcs,
            )
        }
    };
    (storage mul_elementwise_assign) => {
        #[inline]
        fn mul_elementwise_assign<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            src: &[u8],
        ) {
            $crate::kernel::scalar::mul_elementwise_assign::<F>(dst, src)
        }
    };
    (storage add_assign_scalar) => {
        #[inline]
        fn add_assign_scalar<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            value: &Self::Prepared,
        ) {
            $crate::kernel::fallback::add_assign_scalar::<F>(dst, value)
        }
    };
    (storage sub_assign_scalar) => {
        #[inline]
        fn sub_assign_scalar<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
            value: &Self::Prepared,
        ) {
            $crate::kernel::fallback::sub_assign_scalar::<F>(dst, value)
        }
    };
    (storage butterfly_dit_stage) => {
        #[inline]
        fn butterfly_dit_stage<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            twiddles: &[Elem<F>],
        ) {
            $crate::kernel::fallback::butterfly_dit_stage::<F>(rows, row_len, twiddles)
        }
    };
    (storage butterfly_dit_stage_with) => {
        #[cfg(feature = "alloc")]
        #[inline]
        fn butterfly_dit_stage_with<
            F: $crate::field::extension::storage::StorageRow<B, D, Self>,
        >(
            _proof: $crate::field::dispatch::RawDispatch,
            rows: &mut [u8],
            row_len: usize,
            twiddles: &[Self::Prepared],
        ) {
            $crate::kernel::fallback::butterfly_dit_stage_with::<F>(rows, row_len, twiddles)
        }
    };
    (storage is_zero) => {
        #[inline]
        fn is_zero<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            row: &[u8],
        ) -> bool {
            $crate::kernel::fallback::is_zero::<F>(row)
        }
    };
    (storage is_equal) => {
        #[inline]
        fn is_equal<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            left: &[u8],
            right: &[u8],
        ) -> bool {
            $crate::kernel::fallback::is_equal::<F>(left, right)
        }
    };
    (storage canonicalize_assign) => {
        #[inline]
        fn canonicalize_assign<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            dst: &mut [u8],
        ) {
            $crate::kernel::fallback::canonicalize_assign::<F>(dst)
        }
    };
    (storage dot_product) => {
        #[inline]
        fn dot_product<F: $crate::field::extension::storage::StorageRow<B, D, Self>>(
            _proof: $crate::field::dispatch::RawDispatch,
            a: &[u8],
            b: &[u8],
        ) -> $crate::field::Elem<F> {
            $crate::kernel::scalar::dot_product::<F>(a, b)
        }
    };
}

/// Emit a set of forwarding entries of the dispatch contracts, selected by
/// operation name.
///
/// `row:` lists [`KernelDispatch`] entries an implementation leaves to the
/// contract's fallback; `storage:` lists
/// [`StorageDispatch`](crate::field::extension::storage::StorageDispatch)
/// entries likewise. Each listed name forwards to the corresponding engine
/// default body.
macro_rules! fallback_entries {
    (row: $($name:ident),* $(,)?) => {
        $( fallback_entry!(row $name); )*
    };
    (storage: $($name:ident),* $(,)?) => {
        $( fallback_entry!(storage $name); )*
    };
}

/// Emit the default entry set every implementation shares, plus the named
/// per-family additions.
///
/// `row:` emits the [`KernelDispatch`] entries whose engine default every
/// row family runs unchanged; `storage:` emits the
/// [`StorageDispatch`](crate::field::extension::storage::StorageDispatch)
/// entries every storage leaves to the engine default. A family lists only
/// the entries it adds to the shared set in its own `fallback_entries!`
/// invocation.
macro_rules! fallback_defaults {
    (row: $($extra:ident),* $(,)?) => {
        fallback_entries!(
            row: add_assign_rows, sub_assign_rows, sub_into, mul_into_scatter,
            mul_add_scatter_with, mul_add_gather_with, mul_into_gather_with,
            mul_add_matrix_at_rows $(, $extra)*
        );
    };
    (storage: $($extra:ident),* $(,)?) => {
        fallback_entries!(
            storage: add_assign_rows, sub_assign_rows, sub_into, mul_into_scatter,
            mul_into_gather, mul_add_scatter_with, mul_add_gather_with,
            mul_into_gather_with, mul_into_gather_plan, mul_into_matrix,
            mul_into_matrix_plan, mul_add_matrix_at, mul_add_matrix_at_rows,
            mul_add_matrix_at_plan, mul_into_matrix_at, mul_into_matrix_at_plan
            $(, $extra)*
        );
    };
}
