//! Batch reciprocal and division rows: Montgomery inversion over lanes.
//!
//! The scalar [`FieldElem::inv`] maps zero to
//! zero and total division maps a zero divisor to zero; these row forms keep
//! that totality lane by lane. Zeros map to zero and never poison the shared
//! batch product: the running prefix skips zero lanes, the single inverted
//! product only touches nonzero lanes, and zero lanes are written as zero on
//! the way out.
//!
//! All row operations execute with zero heap allocation and bounded stack
//! across every admitted element width, including wide component extensions
//! with `F::BYTES > 512`.

use core::mem::size_of;

use crate::field::{Elem, Field, FieldBuffer, FieldElem, Validate};

use super::geometry::{check_pair, check_width};

/// Maximum element chunk size for narrow fields (`size_of::<Elem<F>>() <= 64`).
const CHUNK_NARROW: usize = 64;
/// Maximum element chunk size for medium fields (`size_of::<Elem<F>>() <= 256`).
const CHUNK_MEDIUM: usize = 16;
/// Maximum element chunk size for wide fields (`size_of::<Elem<F>>() <= 1024`).
const CHUNK_WIDE: usize = 2;

/// `dst[i] = 1 / src[i]`, with `1 / 0 == 0`.
///
/// Decodes every lane of `src` and writes canonical encodings to `dst`.
/// Allocates nothing and runs for any admitted [`FieldBuffer::BYTES`].
///
/// # Panics
///
/// Panics on a length mismatch or a partial trailing element, before writing
/// any bytes.
pub fn inv_into<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("inv_into", "dst", dst.len(), "src", src.len());
    dispatch_inv::<F>(dst, Some(src));
}

/// `dst[i] = 1 / dst[i]`, with `1 / 0 == 0`.
///
/// Decodes every lane of `dst` and writes canonical encodings back in place.
/// Allocates nothing and runs for any admitted [`FieldBuffer::BYTES`].
///
/// # Panics
///
/// Panics if `dst` holds a partial trailing element, before writing any bytes.
pub fn inv_assign<F: FieldBuffer>(dst: &mut [u8]) {
    check_width::<F>("inv_assign", "dst", dst.len());
    dispatch_inv::<F>(dst, None);
}

/// `dst[i] = a[i] / b[i]`, with `x / 0 == 0`.
///
/// Decodes every lane of `a` and `b` and writes canonical encodings to `dst`.
/// Allocates nothing and runs for any admitted [`FieldBuffer::BYTES`].
///
/// # Panics
///
/// Panics on a length mismatch or a partial trailing element, before writing
/// any bytes.
pub fn div_elementwise_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    check_pair::<F>("div_elementwise_into", "dst", dst.len(), "a", a.len());
    check_pair::<F>("div_elementwise_into", "dst", dst.len(), "b", b.len());
    dispatch_div::<F>(dst, Some(a), b);
}

/// `dst[i] /= src[i]`, with `x / 0 == 0`.
///
/// Decodes every lane of `dst` and `src` and writes canonical encodings back
/// into `dst`. Allocates nothing and runs for any admitted
/// [`FieldBuffer::BYTES`].
///
/// # Panics
///
/// Panics on a length mismatch or a partial trailing element, before writing
/// any bytes.
pub fn div_elementwise_assign<F: FieldBuffer>(dst: &mut [u8], src: &[u8]) {
    check_pair::<F>("div_elementwise_assign", "dst", dst.len(), "src", src.len());
    dispatch_div::<F>(dst, None, src);
}

/// Dispatches batch inversion using a compile-time stack budget (`<= ~8 KiB`).
fn dispatch_inv<F: FieldBuffer>(dst: &mut [u8], src: Option<&[u8]>) {
    if dst.len() <= F::BYTES {
        inv_scalar::<F>(dst, src);
    } else if const { size_of::<Elem<F>>() <= 64 } {
        inv_chunked::<F, CHUNK_NARROW>(dst, src);
    } else if const { size_of::<Elem<F>>() <= 256 } {
        inv_chunked::<F, CHUNK_MEDIUM>(dst, src);
    } else if const { size_of::<Elem<F>>() <= 1024 } {
        inv_chunked::<F, CHUNK_WIDE>(dst, src);
    } else {
        inv_scalar::<F>(dst, src);
    }
}

/// Dispatches elementwise division using a compile-time stack budget (`<= ~8 KiB`).
fn dispatch_div<F: FieldBuffer>(dst: &mut [u8], num: Option<&[u8]>, den: &[u8]) {
    if dst.len() <= F::BYTES {
        div_scalar::<F>(dst, num, den);
    } else if const { size_of::<Elem<F>>() <= 64 } {
        div_chunked::<F, CHUNK_NARROW>(dst, num, den);
    } else if const { size_of::<Elem<F>>() <= 256 } {
        div_chunked::<F, CHUNK_MEDIUM>(dst, num, den);
    } else if const { size_of::<Elem<F>>() <= 1024 } {
        div_chunked::<F, CHUNK_WIDE>(dst, num, den);
    } else {
        div_scalar::<F>(dst, num, den);
    }
}

/// Forward Montgomery prefix pass over one chunk, storing `acc` in `acc_out` without inverting.
///
/// `prefix[i]` holds the product of all nonzero lanes before `i`. Keeping
/// [`FieldElem::inv`] out of this helper lets its frame unwind before wide inversion runs.
#[inline(never)]
fn chunk_prefix_step<F: FieldBuffer>(den: &[u8], prefix: &mut [Elem<F>], acc_out: &mut Elem<F>) {
    let mut acc = Elem::<F>::ONE;
    for (pre_slot, lane) in prefix.iter_mut().zip(den.chunks_exact(F::BYTES)) {
        let value = F::decode(lane);
        *pre_slot = acc;
        if !value.is_zero() {
            acc *= value;
        }
    }
    *acc_out = acc;
}

/// Reverse Montgomery suffix pass for [`inv_chunked`].
#[inline(never)]
fn chunk_inv_back<F: FieldBuffer>(
    dst_chunk: &mut [u8],
    src_chunk: Option<&[u8]>,
    prefix: &[Elem<F>],
    inv_acc: &mut Elem<F>,
) {
    let bytes = F::BYTES;
    for i in (0..prefix.len()).rev() {
        let start = i * bytes;
        let end = start + bytes;
        // Reverse order keeps in-place (`src == None`) lanes `0..=i` untouched until read.
        let value = match src_chunk {
            Some(s) => F::decode(&s[start..end]),
            None => F::decode(&dst_chunk[start..end]),
        };
        let out = if value.is_zero() {
            Elem::<F>::ZERO
        } else {
            let recip = prefix[i] * *inv_acc;
            *inv_acc *= value;
            recip
        };
        F::encode(&mut dst_chunk[start..end], out);
    }
}

/// Reverse Montgomery suffix pass for [`div_chunked`].
#[inline(never)]
fn chunk_div_back<F: FieldBuffer>(
    dst_chunk: &mut [u8],
    num_chunk: Option<&[u8]>,
    den_chunk: &[u8],
    prefix: &[Elem<F>],
    inv_acc: &mut Elem<F>,
) {
    let bytes = F::BYTES;
    for i in (0..prefix.len()).rev() {
        let start = i * bytes;
        let end = start + bytes;
        let value = F::decode(&den_chunk[start..end]);
        let out = if value.is_zero() {
            Elem::<F>::ZERO
        } else {
            let inv_den = prefix[i] * *inv_acc;
            *inv_acc *= value;
            let num_lane = match num_chunk {
                Some(a) => &a[start..end],
                None => &dst_chunk[start..end],
            };
            F::decode(num_lane) * inv_den
        };
        F::encode(&mut dst_chunk[start..end], out);
    }
}

/// Chunked Montgomery inversion for both `inv_into` (`Some(src)`) and
/// `inv_assign` (`None`).
#[inline(never)]
fn inv_chunked<F: FieldBuffer, const N: usize>(dst: &mut [u8], src: Option<&[u8]>) {
    let bytes = F::BYTES;
    let chunk_cap_bytes = N * bytes;
    let mut prefix = [Elem::<F>::ZERO; N];
    let mut acc = Elem::<F>::ONE;
    let mut offset = 0;
    while offset < dst.len() {
        let chunk_bytes = (dst.len() - offset).min(chunk_cap_bytes);
        let count = chunk_bytes / bytes;
        {
            let den = match src {
                Some(s) => &s[offset..offset + chunk_bytes],
                None => &dst[offset..offset + chunk_bytes],
            };
            chunk_prefix_step::<F>(den, &mut prefix[..count], &mut acc);
        }
        if !acc.is_one() {
            acc = acc.inv();
        }
        let dst_chunk = &mut dst[offset..offset + chunk_bytes];
        let src_chunk = src.map(|s| &s[offset..offset + chunk_bytes]);
        chunk_inv_back::<F>(dst_chunk, src_chunk, &prefix[..count], &mut acc);
        offset += chunk_bytes;
    }
}

/// Chunked Montgomery division for both `div_elementwise_into` (`Some(a)`) and
/// `div_elementwise_assign` (`None`).
#[inline(never)]
fn div_chunked<F: FieldBuffer, const N: usize>(dst: &mut [u8], num: Option<&[u8]>, den: &[u8]) {
    let bytes = F::BYTES;
    let chunk_cap_bytes = N * bytes;
    let mut prefix = [Elem::<F>::ZERO; N];
    let mut acc = Elem::<F>::ONE;
    let mut offset = 0;
    while offset < dst.len() {
        let chunk_bytes = (dst.len() - offset).min(chunk_cap_bytes);
        let count = chunk_bytes / bytes;
        let den_chunk = &den[offset..offset + chunk_bytes];
        chunk_prefix_step::<F>(den_chunk, &mut prefix[..count], &mut acc);
        if !acc.is_one() {
            acc = acc.inv();
        }
        let dst_chunk = &mut dst[offset..offset + chunk_bytes];
        let num_chunk = num.map(|a| &a[offset..offset + chunk_bytes]);
        chunk_div_back::<F>(dst_chunk, num_chunk, den_chunk, &prefix[..count], &mut acc);
        offset += chunk_bytes;
    }
}

/// Direct per-lane inversion fallback (used for 0/1-element rows and elements
/// wider than 1024 bytes).
#[inline(never)]
fn inv_scalar<F: FieldBuffer>(dst: &mut [u8], src: Option<&[u8]>) {
    let bytes = F::BYTES;
    for (i, dst_lane) in dst.chunks_exact_mut(bytes).enumerate() {
        let value = match src {
            Some(s) => F::decode(&s[i * bytes..(i + 1) * bytes]),
            None => F::decode(dst_lane),
        };
        F::encode(dst_lane, value.inv());
    }
}

/// Direct per-lane division fallback (used for 0/1-element rows and elements
/// wider than 1024 bytes).
#[inline(never)]
fn div_scalar<F: FieldBuffer>(dst: &mut [u8], num: Option<&[u8]>, den: &[u8]) {
    let bytes = F::BYTES;
    for ((i, dst_lane), den_lane) in dst
        .chunks_exact_mut(bytes)
        .enumerate()
        .zip(den.chunks_exact(bytes))
    {
        let den_val = F::decode(den_lane);
        let out = if den_val.is_zero() {
            Elem::<F>::ZERO
        } else {
            let num_val = match num {
                Some(a) => F::decode(&a[i * bytes..(i + 1) * bytes]),
                None => F::decode(dst_lane),
            };
            num_val * den_val.inv()
        };
        F::encode(dst_lane, out);
    }
}

/// `dst[i] = 1 / dst[i]` for every entry, with `1 / 0 == 0`.
///
/// Montgomery's trick: one scalar inversion plus three multiplications per
/// nonzero entry cover the whole batch. Zero entries are written as
/// [`Elem::ZERO`] and never poison the shared batch product, so the result
/// matches a per-entry [`FieldElem::inv`] on every input.
///
/// `scratch` is the caller-provided workspace the algorithm needs for its
/// running prefix products. It must hold at least `dst.len()` elements; a
/// longer workspace is accepted and only the first `dst.len()` slots are
/// written. An empty `dst` is a no-op. Nothing allocates, and the call is
/// generic over [`Field`] alone, so it works on every field including
/// [`Gf1`](crate::binary::Gf1).
///
/// # Panics
///
/// Panics before modifying `dst` or `scratch` when `scratch.len() < dst.len()`,
/// naming [`inv_assign_scratch`] and both slice lengths.
///
/// # Examples
///
/// ```
/// use fgf::{Elem, FieldElem, binary::Gf1, ops, prime::Goldilocks};
///
/// let mut values = [
///     Elem::<Goldilocks>::from_residue(2u64).expect("below the characteristic"),
///     Elem::<Goldilocks>::ZERO,
///     Elem::<Goldilocks>::from_residue(7u64).expect("below the characteristic"),
/// ];
/// let mut scratch = [Elem::<Goldilocks>::ZERO; 3];
/// ops::inv_assign_scratch(&mut values, &mut scratch);
/// let two = Elem::<Goldilocks>::from_residue(2u64).expect("below the characteristic");
/// assert_eq!(values[0] * two, Elem::<Goldilocks>::ONE);
/// assert!(values[1].is_zero());
///
/// // Also works over GF(2) (`Gf1`), which does not implement `FieldBuffer`.
/// let mut bits = [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
/// let mut bit_scratch = [Elem::<Gf1>::ZERO; 2];
/// ops::inv_assign_scratch(&mut bits, &mut bit_scratch);
/// assert_eq!(bits, [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE]);
/// ```
pub fn inv_assign_scratch<F: Field>(dst: &mut [Elem<F>], scratch: &mut [Elem<F>]) {
    let () = Validate::<F>::OK;
    let count = dst.len();
    assert!(
        scratch.len() >= count,
        "inv_assign_scratch: scratch of {} elements is smaller than dst of {} elements",
        scratch.len(),
        count
    );
    if count == 0 {
        return;
    }
    let scratch = &mut scratch[..count];

    // Forward pass: `scratch[i]` holds the product of every nonzero entry
    // before `i`; zero entries leave the running product unchanged.
    let mut acc = Elem::<F>::ONE;
    for (slot, value) in scratch.iter_mut().zip(&*dst) {
        *slot = acc;
        if !value.is_zero() {
            acc *= *value;
        }
    }

    // One inversion of the nonzero batch product; backward pass reads `dst[i]`
    // before overwriting it.
    let mut inv_acc = if acc.is_one() { acc } else { acc.inv() };
    for index in (0..count).rev() {
        let value = dst[index];
        if value.is_zero() {
            dst[index] = Elem::<F>::ZERO;
        } else {
            dst[index] = scratch[index] * inv_acc;
            inv_acc *= value;
        }
    }
}
