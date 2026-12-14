//! Matrix operations: apply many sources to many rows at once.
//!
//! The erasure-decode shape: `nrows` destination rows, one source per term,
//! one coefficient per `(source, row)` pair — contiguous rows for staging,
//! offset-addressed rows for writes straight into a codeword buffer.

use crate::field::dispatch::{ContiguousRows, RawDispatch, ScatteredRows, UnpreparedTerms};
use crate::field::{Elem, FieldBuffer, FieldElem};

use super::geometry::check_width;

#[cfg(feature = "alloc")]
use super::CoeffMatrix;
#[cfg(feature = "alloc")]
use crate::field::dispatch::Matrix;

#[cfg(feature = "alloc")]
struct PreparedMatrix<'a, F: FieldBuffer>(&'a CoeffMatrix<F>, &'a [&'a [u8]]);

#[cfg(feature = "alloc")]
impl<F: FieldBuffer> Matrix<F> for PreparedMatrix<'_, F> {
    #[inline]
    fn sources(&self) -> usize {
        self.0.source_count()
    }

    #[inline]
    fn outputs(&self) -> usize {
        self.0.output_count()
    }

    #[inline]
    fn source_bytes(&self, source: usize) -> &[u8] {
        self.1[source]
    }

    #[inline]
    fn coeff_value(&self, source: usize, output: usize) -> Elem<F> {
        let outputs = self.0.output_count();
        self.0.values[source * outputs + output]
    }

    #[inline]
    fn coeff_prepared(
        &self,
        source: usize,
        output: usize,
    ) -> Option<&<F as crate::field::dispatch::KernelDispatch>::Prepared> {
        let outputs = self.0.output_count();
        Some(&self.0.prepared[source * outputs + output])
    }
}

/// Applies many sources to many rows: for each `(coeffs, src)` term,
/// `rows[j] += coeffs[j] * src` for every `j` in `0..nrows`.
///
/// Equal to a [`mul_add_scatter`](crate::ops::mul_add_scatter) per term, as
/// one call: the erasure-reconstruction shape.
///
/// A zero-length row with zero-length sources is a valid zero-work shape and
/// a no-op; the structural checks above still apply. When every coefficient
/// is zero the call returns after validation and leaves `rows` untouched,
/// noncanonical bytes included.
///
/// # Panics
/// Panics unless `rows` holds at least `nrows` rows of `row_len` bytes, every
/// term supplies `nrows` coefficients, and every source is `row_len` bytes;
/// or if `row_len` is not a whole number of elements.
pub fn mul_add_matrix<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[Elem<F>], &[u8])],
) {
    check_width::<F>("mul_add_matrix", "row_len", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("mul_add_matrix: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_add_matrix: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    for &(coeffs, src) in terms {
        assert_eq!(
            coeffs.len(),
            nrows,
            "mul_add_matrix: term supplies {} coefficients for {nrows} rows",
            coeffs.len()
        );
        assert_eq!(
            src.len(),
            row_len,
            "mul_add_matrix: source is {} bytes, expected {row_len}",
            src.len()
        );
    }
    if nrows == 0 || row_len == 0 || terms.is_empty() || all_zero(terms) {
        return;
    }
    F::matrix::<true, _, _>(
        RawDispatch,
        &mut rows[..used],
        row_len,
        &ContiguousRows {
            count: nrows,
            row_len,
        },
        &UnpreparedTerms { terms },
    );
}

/// Applies many sources to many rows using a prepared source-major coefficient
/// matrix.
///
/// The matrix must have dimensions `(srcs.len(), n)` in `(sources, outputs)`:
/// matrix row `s` holds the coefficients pairing source `s` with every output
/// row. The output-row count is
/// [`coeffs.output_count()`](CoeffMatrix::output_count) — it is not a
/// parameter.
///
/// When every coefficient is zero the destination bytes are unchanged,
/// noncanonical lanes included.
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.output_count()` rows of
/// `row_len` bytes, `coeffs.source_count() == srcs.len()`, and every source
/// is `row_len` bytes; or if `row_len` is not a whole number of elements.
#[cfg(feature = "alloc")]
pub fn mul_add_matrix_with<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) {
    check_width::<F>("mul_add_matrix_with", "row_len", row_len);
    let nrows = coeffs.output_count();
    let used = nrows
        .checked_mul(row_len)
        .expect("mul_add_matrix_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_add_matrix_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    assert_eq!(
        coeffs.source_count(),
        srcs.len(),
        "mul_add_matrix_with: matrix holds coefficients for {} sources but there are {}",
        coeffs.source_count(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            row_len,
            "mul_add_matrix_with: source {index} is {} bytes, expected {row_len}",
            src.len(),
        );
    }
    if nrows == 0 || row_len == 0 || srcs.is_empty() {
        return;
    }
    F::matrix::<true, _, _>(
        RawDispatch,
        &mut rows[..used],
        row_len,
        &ContiguousRows {
            count: nrows,
            row_len,
        },
        &PreparedMatrix(coeffs, srcs),
    );
}

/// Overwrites many rows with field dot products: for each output row `j`,
/// `rows[j] = sum_t coeffs[t][j] * src[t]`.
///
/// The overwrite counterpart of [`mul_add_matrix`] and the erasure-encode
/// shape: the previous destination is ignored, so callers need not zero it.
///
/// # Panics
/// Panics unless `rows` holds at least `nrows` rows of `row_len` bytes, every
/// term supplies `nrows` coefficients, and every source is `row_len` bytes;
/// or if `row_len` is not a whole number of elements.
pub fn mul_into_matrix<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    nrows: usize,
    terms: &[(&[Elem<F>], &[u8])],
) {
    check_width::<F>("mul_into_matrix", "row_len", row_len);
    let used = nrows
        .checked_mul(row_len)
        .expect("mul_into_matrix: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_into_matrix: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    for &(coeffs, src) in terms {
        assert_eq!(
            coeffs.len(),
            nrows,
            "mul_into_matrix: term supplies {} coefficients for {nrows} rows",
            coeffs.len()
        );
        assert_eq!(
            src.len(),
            row_len,
            "mul_into_matrix: source is {} bytes, expected {row_len}",
            src.len()
        );
    }
    if nrows == 0 || row_len == 0 {
        return;
    }
    if terms.is_empty() {
        rows[..used].fill(0);
        return;
    }
    F::matrix::<false, _, _>(
        RawDispatch,
        &mut rows[..used],
        row_len,
        &ContiguousRows {
            count: nrows,
            row_len,
        },
        &UnpreparedTerms { terms },
    );
}

/// Overwrites many rows with field dot products using a prepared source-major
/// coefficient matrix: `rows[j] = sum_t coeffs[t][j] * src[t]`.
///
/// The overwrite counterpart of [`mul_add_matrix_with`]. The matrix must have
/// `srcs.len()` sources; the output-row count is
/// [`coeffs.output_count()`](CoeffMatrix::output_count).
///
/// # Panics
/// Panics unless `rows` holds at least `coeffs.output_count()` rows of
/// `row_len` bytes, `coeffs.source_count() == srcs.len()`, and every source
/// is `row_len` bytes; or if `row_len` is not a whole number of elements.
#[cfg(feature = "alloc")]
pub fn mul_into_matrix_with<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) {
    check_width::<F>("mul_into_matrix_with", "row_len", row_len);
    let nrows = coeffs.output_count();
    let used = nrows
        .checked_mul(row_len)
        .expect("mul_into_matrix_with: row geometry overflows");
    assert!(
        rows.len() >= used,
        "mul_into_matrix_with: rows is {} bytes but {nrows} rows of {row_len} bytes need {used}",
        rows.len(),
    );
    assert_eq!(
        coeffs.source_count(),
        srcs.len(),
        "mul_into_matrix_with: matrix holds coefficients for {} sources but there are {}",
        coeffs.source_count(),
        srcs.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            row_len,
            "mul_into_matrix_with: source {index} is {} bytes, expected {row_len}",
            src.len(),
        );
    }
    if nrows == 0 || row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        rows[..used].fill(0);
        return;
    }
    F::matrix::<false, _, _>(
        RawDispatch,
        &mut rows[..used],
        row_len,
        &ContiguousRows {
            count: nrows,
            row_len,
        },
        &PreparedMatrix(coeffs, srcs),
    );
}

#[cfg(feature = "alloc")]
fn check_matrix_rows_with<F: FieldBuffer>(
    name: &str,
    dsts: &[&mut [u8]],
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) -> (usize, usize) {
    let nrows = coeffs.output_count();
    assert_eq!(
        dsts.len(),
        nrows,
        "{name}: matrix has {nrows} outputs but there are {} destinations",
        dsts.len(),
    );
    assert_eq!(
        coeffs.source_count(),
        srcs.len(),
        "{name}: matrix holds coefficients for {} sources but there are {}",
        coeffs.source_count(),
        srcs.len(),
    );
    let row_len = if let Some(first) = dsts.first() {
        first.len()
    } else if let Some(first) = srcs.first() {
        first.len()
    } else {
        0
    };
    check_width::<F>(name, "row_len", row_len);
    for (index, dst) in dsts.iter().enumerate() {
        assert_eq!(
            dst.len(),
            row_len,
            "{name}: destination {index} is {} bytes, expected {row_len}",
            dst.len(),
        );
    }
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            row_len,
            "{name}: source {index} is {} bytes, expected {row_len}",
            src.len(),
        );
    }
    (nrows, row_len)
}

/// Applies many sources to independent mutable destination row slices using a
/// prepared source-major coefficient matrix:
/// `dsts[j] += sum_t coeffs[t][j] * srcs[t]`.
///
/// Unlike [`mul_add_matrix_with`] (contiguous slab) and
/// [`mul_add_matrix_at_with`] (offsets into one buffer), the borrow checker
/// guarantees pairwise disjointness of `dsts`, so no runtime overlap check or
/// staging buffer copy is required.
///
/// ```
/// use fgf::{Elem, binary::Aes8, ops};
///
/// let matrix = ops::CoeffMatrix::<Aes8>::from_source_major(
///     2,
///     2,
///     &[
///         Elem::<Aes8>::from_raw(0x01),
///         Elem::<Aes8>::from_raw(0x02),
///         Elem::<Aes8>::from_raw(0x03),
///         Elem::<Aes8>::from_raw(0x01),
///     ],
/// );
/// let src0 = [0x10u8, 0x20];
/// let src1 = [0x01u8, 0x02];
/// let mut r0 = [0x01u8, 0x02];
/// let mut r1 = [0x00u8, 0x00];
/// let mut dsts: [&mut [u8]; 2] = [&mut r0, &mut r1];
/// ops::mul_add_matrix_rows_with::<Aes8>(&mut dsts, &matrix, &[&src0, &src1]);
/// assert_eq!(r0, [0x12, 0x24]);
/// assert_eq!(r1, [0x21, 0x42]);
/// ```
///
/// # Panics
/// Panics unless `dsts.len() == coeffs.output_count()`,
/// `coeffs.source_count() == srcs.len()`, and every destination and source slice
/// shares the same whole-element byte length.
#[cfg(feature = "alloc")]
pub fn mul_add_matrix_rows_with<F: FieldBuffer>(
    dsts: &mut [&mut [u8]],
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) {
    let (nrows, row_len) = check_matrix_rows_with("mul_add_matrix_rows_with", dsts, coeffs, srcs);
    if nrows == 0 || row_len == 0 || srcs.is_empty() {
        return;
    }
    F::matrix_rows_plan::<true>(RawDispatch, dsts, coeffs.prepared.as_ref(), srcs);
}

/// Overwrites independent mutable destination row slices with field dot
/// products using a prepared source-major coefficient matrix:
/// `dsts[j] = sum_t coeffs[t][j] * srcs[t]`.
///
/// The overwrite counterpart of [`mul_add_matrix_rows_with`].
///
/// ```
/// use fgf::{Elem, binary::Aes8, ops};
///
/// let matrix = ops::CoeffMatrix::<Aes8>::from_source_major(
///     2,
///     2,
///     &[
///         Elem::<Aes8>::from_raw(0x01),
///         Elem::<Aes8>::from_raw(0x02),
///         Elem::<Aes8>::from_raw(0x03),
///         Elem::<Aes8>::from_raw(0x01),
///     ],
/// );
/// let src0 = [0x10u8, 0x20];
/// let src1 = [0x01u8, 0x02];
/// let mut r0 = [0xffu8; 2];
/// let mut r1 = [0xffu8; 2];
/// let mut dsts: [&mut [u8]; 2] = [&mut r0, &mut r1];
/// ops::mul_into_matrix_rows_with::<Aes8>(&mut dsts, &matrix, &[&src0, &src1]);
/// assert_eq!(r0, [0x13, 0x26]);
/// assert_eq!(r1, [0x21, 0x42]);
/// ```
///
/// # Panics
/// Panics unless `dsts.len() == coeffs.output_count()`,
/// `coeffs.source_count() == srcs.len()`, and every destination and source
/// slice shares the same whole-element byte length.
#[cfg(feature = "alloc")]
pub fn mul_into_matrix_rows_with<F: FieldBuffer>(
    dsts: &mut [&mut [u8]],
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) {
    let (nrows, row_len) = check_matrix_rows_with("mul_into_matrix_rows_with", dsts, coeffs, srcs);
    if nrows == 0 || row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        for dst in dsts.iter_mut() {
            dst.fill(0);
        }
        return;
    }
    F::matrix_rows_plan::<false>(RawDispatch, dsts, coeffs.prepared.as_ref(), srcs);
}

/// Applies many sources to many disjoint rows scattered through `dst`: for each
/// `(coeffs, src)` term, `dst[row_starts[j]..][..row_len] += coeffs[j] * src`
/// for every `j` in `0..row_starts.len()`.
///
/// The reconstruction shape when recovered rows land at scattered positions in
/// a larger buffer — their natural slots in a codeword. Unlike
/// [`mul_add_matrix`], no contiguous staging buffer and copy-out is required:
/// each recovered row is written in place.
///
/// `row_starts` must address pairwise-disjoint, in-bounds rows of `row_len`
/// bytes, each starting on an element boundary. Disjointness is the safety
/// contract the kernel relies on and is checked here, before dispatch.
///
/// A zero-length row is a valid zero-work shape and a no-op; the structural
/// checks above (including disjointness of the named rows) still apply.
/// When every coefficient is zero the call returns after validation and
/// leaves `dst` untouched, noncanonical bytes included.
/// The `_at` in the name: the destination rows are addressed by explicit
/// offsets into `dst`, not held contiguously from its start.
///
/// # Panics
/// Panics unless every `row_starts[j] + row_len <= dst.len()`, every row start
/// is a whole number of elements, the rows are pairwise disjoint, every term
/// supplies `row_starts.len()` coefficients, and every source is `row_len`
/// bytes; or on a partial trailing element.
pub fn mul_add_matrix_at<F: FieldBuffer>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    terms: &[(&[Elem<F>], &[u8])],
) {
    check_at::<F>("mul_add_matrix_at", dst.len(), row_len, row_starts);
    let nrows = row_starts.len();
    for &(coeffs, src) in terms {
        assert_eq!(
            coeffs.len(),
            nrows,
            "mul_add_matrix_at: term supplies {} coefficients for {nrows} rows",
            coeffs.len(),
        );
        assert_eq!(
            src.len(),
            row_len,
            "mul_add_matrix_at: source is {} bytes, expected {row_len}",
            src.len()
        );
    }
    if nrows == 0 || row_len == 0 || terms.is_empty() || all_zero(terms) {
        return;
    }
    F::matrix::<true, _, _>(
        RawDispatch,
        dst,
        row_len,
        &ScatteredRows { starts: row_starts },
        &UnpreparedTerms { terms },
    );
}

/// Applies many sources to many disjoint rows scattered through `dst` using a
/// prepared source-major coefficient matrix: for each source `s`,
/// `dst[row_starts[j]..][..row_len] += coeffs[s * outputs + j] * srcs[s]`.
///
/// The prepared counterpart of [`mul_add_matrix_at`]; the matrix must have
/// `srcs.len()` sources and `row_starts.len()` outputs. Geometry checks match
/// [`mul_add_matrix_at`], including the pairwise-disjointness contract the
/// kernel relies on.
///
/// A zero-length row is a valid zero-work shape and a no-op; the structural
/// checks above (including disjointness of the named rows) still apply.
///
/// When every coefficient is zero the destination bytes are unchanged,
/// noncanonical lanes included.
///
/// # Panics
/// Panics unless every `row_starts[j] + row_len <= dst.len()`, every row start
/// is a whole number of elements, the rows are pairwise disjoint,
/// `coeffs.source_count() == srcs.len()`,
/// `coeffs.output_count() == row_starts.len()`, and every source is `row_len`
/// bytes; or on a partial trailing element.
#[cfg(feature = "alloc")]
pub fn mul_add_matrix_at_with<F: FieldBuffer>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) {
    check_at::<F>("mul_add_matrix_at_with", dst.len(), row_len, row_starts);
    assert_eq!(
        coeffs.source_count(),
        srcs.len(),
        "mul_add_matrix_at_with: matrix holds coefficients for {} sources but there are {}",
        coeffs.source_count(),
        srcs.len(),
    );
    assert_eq!(
        coeffs.output_count(),
        row_starts.len(),
        "mul_add_matrix_at_with: matrix holds coefficients for {} rows but there are {}",
        coeffs.output_count(),
        row_starts.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            row_len,
            "mul_add_matrix_at_with: source {index} is {} bytes, expected {row_len}",
            src.len(),
        );
    }
    if row_starts.is_empty() || row_len == 0 || srcs.is_empty() {
        return;
    }
    F::matrix::<true, _, _>(
        RawDispatch,
        dst,
        row_len,
        &ScatteredRows { starts: row_starts },
        &PreparedMatrix(coeffs, srcs),
    );
}

/// Overwrites many disjoint rows scattered through `dst` with field dot
/// products: for each output row `j`,
/// `dst[row_starts[j]..][..row_len] = sum_t coeffs[t][j] * src[t]`.
///
/// The overwrite counterpart of [`mul_add_matrix_at`]: the previous contents
/// of the named rows are ignored, so callers need not zero them. Bytes
/// outside the named rows are not outputs of the call. With no terms the
/// named rows are zeroed, matching [`mul_into_matrix`]. Geometry checks match
/// [`mul_add_matrix_at`], including the pairwise-disjointness contract the
/// kernel relies on.
///
/// A zero-length row is a valid zero-work shape and a no-op; the structural
/// checks above (including disjointness of the named rows) still apply.
///
/// # Panics
/// Panics unless every `row_starts[j] + row_len <= dst.len()`, every row start
/// is a whole number of elements, the rows are pairwise disjoint, every term
/// supplies `row_starts.len()` coefficients, and every source is `row_len`
/// bytes; or on a partial trailing element.
pub fn mul_into_matrix_at<F: FieldBuffer>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    terms: &[(&[Elem<F>], &[u8])],
) {
    check_at::<F>("mul_into_matrix_at", dst.len(), row_len, row_starts);
    let nrows = row_starts.len();
    for &(coeffs, src) in terms {
        assert_eq!(
            coeffs.len(),
            nrows,
            "mul_into_matrix_at: term supplies {} coefficients for {nrows} rows",
            coeffs.len(),
        );
        assert_eq!(
            src.len(),
            row_len,
            "mul_into_matrix_at: source is {} bytes, expected {row_len}",
            src.len()
        );
    }
    if nrows == 0 || row_len == 0 {
        return;
    }
    if terms.is_empty() {
        for &start in row_starts {
            dst[start..start + row_len].fill(0);
        }
        return;
    }
    F::matrix::<false, _, _>(
        RawDispatch,
        dst,
        row_len,
        &ScatteredRows { starts: row_starts },
        &UnpreparedTerms { terms },
    );
}

/// Overwrites many disjoint rows scattered through `dst` with field dot
/// products using a prepared source-major coefficient matrix:
/// `dst[row_starts[j]..][..row_len] = sum_t coeffs[t][j] * srcs[t]`.
///
/// The prepared counterpart of [`mul_into_matrix_at`] and the overwrite
/// counterpart of [`mul_add_matrix_at_with`]. The matrix must have
/// `srcs.len()` sources and `row_starts.len()` outputs. With no sources the
/// named rows are zeroed. Geometry checks match [`mul_add_matrix_at`],
/// including the pairwise-disjointness contract the kernel relies on.
///
/// # Panics
/// Panics unless every `row_starts[j] + row_len <= dst.len()`, every row start
/// is a whole number of elements, the rows are pairwise disjoint,
/// `coeffs.source_count() == srcs.len()`,
/// `coeffs.output_count() == row_starts.len()`, and every source is `row_len`
/// bytes; or on a partial trailing element.
#[cfg(feature = "alloc")]
pub fn mul_into_matrix_at_with<F: FieldBuffer>(
    dst: &mut [u8],
    row_len: usize,
    row_starts: &[usize],
    coeffs: &CoeffMatrix<F>,
    srcs: &[&[u8]],
) {
    check_at::<F>("mul_into_matrix_at_with", dst.len(), row_len, row_starts);
    assert_eq!(
        coeffs.source_count(),
        srcs.len(),
        "mul_into_matrix_at_with: matrix holds coefficients for {} sources but there are {}",
        coeffs.source_count(),
        srcs.len(),
    );
    assert_eq!(
        coeffs.output_count(),
        row_starts.len(),
        "mul_into_matrix_at_with: matrix holds coefficients for {} rows but there are {}",
        coeffs.output_count(),
        row_starts.len(),
    );
    for (index, &src) in srcs.iter().enumerate() {
        assert_eq!(
            src.len(),
            row_len,
            "mul_into_matrix_at_with: source {index} is {} bytes, expected {row_len}",
            src.len(),
        );
    }
    if row_starts.is_empty() || row_len == 0 {
        return;
    }
    if srcs.is_empty() {
        for &start in row_starts {
            dst[start..start + row_len].fill(0);
        }
        return;
    }
    F::matrix::<false, _, _>(
        RawDispatch,
        dst,
        row_len,
        &ScatteredRows { starts: row_starts },
        &PreparedMatrix(coeffs, srcs),
    );
}

/// Scattered-row geometry shared by the `_at` entries: every row in bounds,
/// element-aligned, and pairwise disjoint.
fn check_at<F: FieldBuffer>(name: &str, dst_len: usize, row_len: usize, row_starts: &[usize]) {
    check_width::<F>(name, "row_len", row_len);
    for (j, &start) in row_starts.iter().enumerate() {
        let end = start
            .checked_add(row_len)
            .unwrap_or_else(|| panic!("{name}: row offset + length overflows"));
        assert!(
            end <= dst_len,
            "{name}: row {j} spans {start}..{end} but dst is {dst_len} bytes",
        );
        assert!(
            start.is_multiple_of(F::BYTES),
            "{name}: row {j} offset {start} is not a whole number of {} elements",
            F::NAME,
        );
    }
    // Pairwise disjointness. `O(r^2)` in the erasure count `r`, but this is a
    // per-solve setup cost paid once per pattern, not per byte, and it
    // allocates nothing. Overlap is a caller error: the kernel writes each row
    // through a raw pointer and cannot tolerate aliasing.
    for (a, &sa) in row_starts.iter().enumerate() {
        for &sb in &row_starts[a + 1..] {
            let (lo, hi) = if sa <= sb { (sa, sb) } else { (sb, sa) };
            assert!(
                hi - lo >= row_len,
                "{name}: rows at {sa} and {sb} overlap for {row_len}-byte rows",
            );
        }
    }
}

/// Whether every term's coefficients are zero, making accumulation a no-op.
fn all_zero<F: FieldBuffer>(terms: &[(&[Elem<F>], &[u8])]) -> bool {
    terms
        .iter()
        .all(|(coeffs, _)| coeffs.iter().all(|coeff| coeff.is_zero()))
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::field::Elem as E8;
    use crate::ops::test_fields::AesField;

    /// Term coefficient counts are still validated at zero row length.
    #[test]
    #[should_panic(expected = "term supplies")]
    fn zero_row_length_still_checks_term_counts() {
        let coeffs = [E8::<AesField>::from_raw(0x07); 2];
        let mut rows = [0u8; 8];
        mul_add_matrix::<AesField>(&mut rows, 0, 3, &[(&coeffs, &[])]);
    }
}
