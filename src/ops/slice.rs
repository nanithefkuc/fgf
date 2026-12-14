//! Element-typed non-owning slice view [`FieldSlice`] over byte-lane buffers.
//!
//! A [`FieldSlice<F>`] reborrows a `&[u8]` or `&mut [u8]` buffer whose length is
//! a whole multiple of `F::BYTES`, presenting element counts, indices, ranges,
//! and chunk sizes in field elements while lowering value comparisons and lazy
//! expressions directly to [`crate::ops`] kernels with zero allocation.

use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::ops::{Index, IndexMut, Range};

use crate::field::{Elem, FieldBuffer};

use super::expr::{Expr, ExprEval, ExprProof};
use super::geometry::check_width;
use super::packing::is_equal;

/// A dynamically sized, non-owning element view over a packed `F` byte-lane
/// buffer.
///
/// Every length, index, range, and chunk size on `FieldSlice<F>` is measured
/// in **elements** (`bytes.len() / F::BYTES`), never raw bytes.
///
/// # Equality and Byte Preservation
///
/// - [`PartialEq`] / [`Eq`] compare decoded field values via
///   [`is_equal`], returning `false` on unequal lengths
///   without panicking. Two views holding distinct non-canonical encodings of
///   the same field elements compare equal.
/// - [`FieldSlice::copy_from`] copies raw bytes verbatim (`copy_from_slice`),
///   preserving non-canonical lane encodings without normalization.
/// - `FieldSlice<F>` deliberately omits `Deref<Target = [u8]>`, `DerefMut`, and
///   `Hash`, and bare `&FieldSlice<F>` does not implement [`Expr`].
#[repr(transparent)]
pub struct FieldSlice<F: FieldBuffer> {
    field: PhantomData<fn() -> F>,
    bytes: [u8],
}

impl<F: FieldBuffer> FieldSlice<F> {
    /// Views `bytes` as a shared slice of `F` elements.
    ///
    /// No bytes are copied or canonicalized; every lane encoding accepted by
    /// [`FieldBuffer::decode`] is valid inside the view.
    ///
    /// # Panics
    ///
    /// Panics if `bytes.len()` is not a whole multiple of `F::BYTES`.
    #[inline]
    #[must_use]
    #[allow(unsafe_code)]
    pub fn from_bytes(bytes: &[u8]) -> &Self {
        check_width::<F>("FieldSlice::from_bytes", "bytes", bytes.len());
        // SAFETY: unsafe residue class T (layout-transparent slice reborrow).
        // SINCE: `FieldSlice<F>` is `#[repr(transparent)]` over `[u8]` with a single
        //   zero-sized `PhantomData<fn() -> F>` marker (`size == 0`, `align == 1`; note
        //   `PhantomData<fn() -> F>` is covariant, not invariant, and adds no drop glue),
        //   so `[u8]` and `FieldSlice<F>` have identical size, alignment (`1`), and
        //   fat-pointer byte-length slice metadata.
        // SINCE: `bytes` is a valid shared reference over initialized `[u8]` for its
        //   lifetime `'a`, and `check_width::<F>` validated `bytes.len() % F::BYTES == 0`
        //   and triggered `Validate::<F>::OK` (where `F::BYTES` derives strictly from
        //   library-owned layout types).
        // THUS: casting `core::ptr::from_ref::<[u8]>(bytes) as *const Self` and
        //   reborrowing `&*ptr` yields a valid `&'a FieldSlice<F>` bound to `'a`.
        unsafe { &*(core::ptr::from_ref::<[u8]>(bytes) as *const Self) }
    }

    /// Views `bytes` as a mutable slice of `F` elements.
    ///
    /// No bytes are copied or canonicalized; every lane encoding accepted by
    /// [`FieldBuffer::decode`] is valid inside the view.
    ///
    /// # Panics
    ///
    /// Panics if `bytes.len()` is not a whole multiple of `F::BYTES`.
    #[inline]
    #[must_use]
    #[allow(unsafe_code)]
    pub fn from_bytes_mut(bytes: &mut [u8]) -> &mut Self {
        check_width::<F>("FieldSlice::from_bytes_mut", "bytes", bytes.len());
        // SAFETY: unsafe residue class T (layout-transparent slice reborrow).
        // SINCE: `FieldSlice<F>` is `#[repr(transparent)]` over `[u8]` with a single
        //   zero-sized `PhantomData<fn() -> F>` marker (`size == 0`, `align == 1`; note
        //   `PhantomData<fn() -> F>` is covariant, not invariant, and adds no drop glue),
        //   so `[u8]` and `FieldSlice<F>` have identical size, alignment (`1`), and
        //   fat-pointer byte-length slice metadata.
        // SINCE: `bytes` is a non-overlapping exclusive mutable reference over initialized
        //   `[u8]` for its lifetime `'a`, and `check_width::<F>` validated
        //   `bytes.len() % F::BYTES == 0` and triggered `Validate::<F>::OK` (where
        //   `F::BYTES` derives strictly from library-owned layout types).
        // THUS: casting `core::ptr::from_mut::<[u8]>(bytes) as *mut Self` and
        //   mutably reborrowing `&mut *ptr` yields a valid exclusive `&'a mut FieldSlice<F>`
        //   bound to `'a`.
        unsafe { &mut *(core::ptr::from_mut::<[u8]>(bytes) as *mut Self) }
    }

    /// Returns the underlying packed little-endian bytes.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the underlying packed little-endian bytes mutably.
    #[inline]
    #[must_use]
    pub const fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// Returns the number of field elements in the slice.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.bytes.len() / F::BYTES
    }

    /// Returns `true` if the slice contains no elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Decodes and canonicalizes the field element at element `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn decode_at(&self, index: usize) -> Elem<F> {
        let len = self.len();
        assert!(
            index < len,
            "FieldSlice::decode_at: element index {index} out of bounds for slice of {len} {} elements",
            F::NAME,
        );
        let start = index * F::BYTES;
        F::decode(&self.bytes[start..start + F::BYTES])
    }

    /// Encodes `value` canonically into the lane at element `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`, before writing any bytes.
    #[inline]
    pub fn encode_at(&mut self, index: usize, value: Elem<F>) {
        let len = self.len();
        assert!(
            index < len,
            "FieldSlice::encode_at: element index {index} out of bounds for slice of {len} {} elements",
            F::NAME,
        );
        let start = index * F::BYTES;
        F::encode(&mut self.bytes[start..start + F::BYTES], value);
    }

    /// Divides one slice into two at element index `mid`.
    ///
    /// The first contains `[0..mid]` and the second contains `[mid..self.len()]`.
    ///
    /// # Panics
    ///
    /// Panics if `mid > self.len()`.
    #[inline]
    #[must_use]
    pub fn split_at(&self, mid: usize) -> (&Self, &Self) {
        let len = self.len();
        assert!(
            mid <= len,
            "FieldSlice::split_at: midpoint {mid} out of bounds for slice of {len} {} elements",
            F::NAME,
        );
        let (left, right) = self.bytes.split_at(mid * F::BYTES);
        (Self::from_bytes(left), Self::from_bytes(right))
    }

    /// Divides one mutable slice into two disjoint mutable slices at element
    /// index `mid`.
    ///
    /// The first contains `[0..mid]` and the second contains `[mid..self.len()]`.
    ///
    /// # Panics
    ///
    /// Panics if `mid > self.len()`.
    #[inline]
    #[must_use]
    pub fn split_at_mut(&mut self, mid: usize) -> (&mut Self, &mut Self) {
        let len = self.len();
        assert!(
            mid <= len,
            "FieldSlice::split_at_mut: midpoint {mid} out of bounds for slice of {len} {} elements",
            F::NAME,
        );
        let (left, right) = self.bytes.split_at_mut(mid * F::BYTES);
        (Self::from_bytes_mut(left), Self::from_bytes_mut(right))
    }

    /// Returns an iterator over non-overlapping `chunk_elems`-element chunks
    /// starting at the beginning of the slice.
    ///
    /// If `self.len()` is not a multiple of `chunk_elems`, the trailing elements
    /// are available via [`ChunksExact::remainder`].
    ///
    /// # Panics
    ///
    /// Panics if `chunk_elems == 0`.
    #[inline]
    pub fn chunks_exact(&self, chunk_elems: usize) -> ChunksExact<'_, F> {
        assert_ne!(
            chunk_elems, 0,
            "FieldSlice::chunks_exact: chunk_elems must be non-zero"
        );
        let chunk_bytes = chunk_elems
            .checked_mul(F::BYTES)
            .unwrap_or(self.bytes.len() + 1);
        ChunksExact {
            inner: self.bytes.chunks_exact(chunk_bytes),
            field: PhantomData,
        }
    }

    /// Returns a mutable iterator over non-overlapping `chunk_elems`-element
    /// chunks starting at the beginning of the slice.
    ///
    /// If `self.len()` is not a multiple of `chunk_elems`, the trailing elements
    /// are available via [`ChunksExactMut::into_remainder`].
    ///
    /// # Panics
    ///
    /// Panics if `chunk_elems == 0`.
    #[inline]
    pub fn chunks_exact_mut(&mut self, chunk_elems: usize) -> ChunksExactMut<'_, F> {
        assert_ne!(
            chunk_elems, 0,
            "FieldSlice::chunks_exact_mut: chunk_elems must be non-zero"
        );
        let chunk_bytes = chunk_elems
            .checked_mul(F::BYTES)
            .unwrap_or(self.bytes.len() + 1);
        ChunksExactMut {
            inner: self.bytes.chunks_exact_mut(chunk_bytes),
            field: PhantomData,
        }
    }

    /// Copies the exact packed bytes from `src` into `self`.
    ///
    /// Preserves raw lane bytes verbatim, including any non-canonical encodings.
    ///
    /// # Panics
    ///
    /// Panics if `self.len() != src.len()`, before writing any bytes.
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        assert_eq!(
            self.len(),
            src.len(),
            "FieldSlice::copy_from: dst has {} {} elements but src has {}",
            self.len(),
            F::NAME,
            src.len(),
        );
        self.bytes.copy_from_slice(&src.bytes);
    }

    /// Overwrites `self` by evaluating a lazy expression in a single pass.
    ///
    /// Allocates nothing and checks all operand geometries before writing any
    /// destination byte.
    ///
    /// # Panics
    ///
    /// Panics if any expression operand differs from `self.len()`, before
    /// writing any bytes.
    #[inline]
    pub fn set(&mut self, expr: impl Expr<F>) {
        ExprEval::eval_into(expr, self, ExprProof);
    }
}

impl<F: FieldBuffer> Index<Range<usize>> for FieldSlice<F> {
    type Output = Self;

    #[inline]
    fn index(&self, range: Range<usize>) -> &Self::Output {
        let len = self.len();
        assert!(
            range.start <= range.end && range.end <= len,
            "FieldSlice::index: element range {}..{} out of bounds for slice of {len} {} elements",
            range.start,
            range.end,
            F::NAME,
        );
        let start = range.start * F::BYTES;
        let end = range.end * F::BYTES;
        Self::from_bytes(&self.bytes[start..end])
    }
}

impl<F: FieldBuffer> IndexMut<Range<usize>> for FieldSlice<F> {
    #[inline]
    fn index_mut(&mut self, range: Range<usize>) -> &mut Self::Output {
        let len = self.len();
        assert!(
            range.start <= range.end && range.end <= len,
            "FieldSlice::index_mut: element range {}..{} out of bounds for slice of {len} {} elements",
            range.start,
            range.end,
            F::NAME,
        );
        let start = range.start * F::BYTES;
        let end = range.end * F::BYTES;
        Self::from_bytes_mut(&mut self.bytes[start..end])
    }
}

impl<F: FieldBuffer> PartialEq for FieldSlice<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.bytes.len() != other.bytes.len() {
            return false;
        }
        is_equal::<F>(&self.bytes, &other.bytes)
    }
}

impl<F: FieldBuffer> Eq for FieldSlice<F> {}

impl<F: FieldBuffer> fmt::Debug for FieldSlice<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FieldSlice")
            .field("field", &F::NAME)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// An iterator over non-overlapping [`FieldSlice`] chunks of exact element
/// length, created by [`FieldSlice::chunks_exact`].
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct ChunksExact<'a, F: FieldBuffer> {
    inner: core::slice::ChunksExact<'a, u8>,
    field: PhantomData<fn() -> F>,
}

impl<'a, F: FieldBuffer> ChunksExact<'a, F> {
    /// Returns the remainder of the original slice that has fewer than
    /// `chunk_elems` elements.
    #[inline]
    #[must_use]
    pub fn remainder(&self) -> &'a FieldSlice<F> {
        FieldSlice::from_bytes(self.inner.remainder())
    }
}

impl<F: FieldBuffer> Clone for ChunksExact<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            field: PhantomData,
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for ChunksExact<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunksExact")
            .field("field", &F::NAME)
            .field("remaining_chunks", &self.inner.len())
            .finish_non_exhaustive()
    }
}

impl<'a, F: FieldBuffer> Iterator for ChunksExact<'a, F> {
    type Item = &'a FieldSlice<F>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(FieldSlice::from_bytes)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }

    #[inline]
    fn count(self) -> usize {
        self.inner.count()
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.inner.nth(n).map(FieldSlice::from_bytes)
    }

    #[inline]
    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
}

impl<F: FieldBuffer> DoubleEndedIterator for ChunksExact<'_, F> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(FieldSlice::from_bytes)
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        self.inner.nth_back(n).map(FieldSlice::from_bytes)
    }
}

impl<F: FieldBuffer> ExactSizeIterator for ChunksExact<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<F: FieldBuffer> FusedIterator for ChunksExact<'_, F> {}

/// A mutable iterator over non-overlapping [`FieldSlice`] chunks of exact
/// element length, created by [`FieldSlice::chunks_exact_mut`].
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct ChunksExactMut<'a, F: FieldBuffer> {
    inner: core::slice::ChunksExactMut<'a, u8>,
    field: PhantomData<fn() -> F>,
}

impl<'a, F: FieldBuffer> ChunksExactMut<'a, F> {
    /// Consumes the iterator and returns the trailing remainder of the slice
    /// that has fewer than `chunk_elems` elements.
    #[inline]
    #[must_use]
    pub fn into_remainder(self) -> &'a mut FieldSlice<F> {
        FieldSlice::from_bytes_mut(self.inner.into_remainder())
    }
}

impl<F: FieldBuffer> fmt::Debug for ChunksExactMut<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunksExactMut")
            .field("field", &F::NAME)
            .field("remaining_chunks", &self.inner.len())
            .finish_non_exhaustive()
    }
}

impl<'a, F: FieldBuffer> Iterator for ChunksExactMut<'a, F> {
    type Item = &'a mut FieldSlice<F>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(FieldSlice::from_bytes_mut)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }

    #[inline]
    fn count(self) -> usize {
        self.inner.count()
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.inner.nth(n).map(FieldSlice::from_bytes_mut)
    }

    #[inline]
    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
}

impl<F: FieldBuffer> DoubleEndedIterator for ChunksExactMut<'_, F> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(FieldSlice::from_bytes_mut)
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        self.inner.nth_back(n).map(FieldSlice::from_bytes_mut)
    }
}

impl<F: FieldBuffer> ExactSizeIterator for ChunksExactMut<'_, F> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<F: FieldBuffer> FusedIterator for ChunksExactMut<'_, F> {}
