//! Bounded-stack prime-subfield linear algebra for `Embedding` and `Isomorphism`.
//!
//! - Characteristic 2 (`BinarySpan`): 1 KiB GF(2) incremental echelon basis (`[u64; 64]`).
//! - Odd characteristic (`solve_odd_system`): bucketed Gauss-Jordan elimination over
//!   `Elem<S::Prime>`, keeping stack frames proportional to field dimension (`1 KiB`
//!   for small/wide-prime fields, up to `66 KiB` only at degree ~64).

use crate::field::{Elem, FieldElem};
use crate::prime::PrimeField;

/// Incremental GF(2) echelon basis for vectors in `GF(2)^n` (`n <= 64`).
pub(super) struct BinarySpan {
    pivots: [u64; 64],
    masks: [u64; 64],
}

impl BinarySpan {
    /// Builds an echelon basis tracking linear combinations of `basis[0..k]`.
    pub(super) fn from_basis(basis: &[u64]) -> Self {
        let mut pivots = [0u64; 64];
        let mut masks = [0u64; 64];
        for (k, &vec_orig) in basis.iter().enumerate() {
            let mut vec = vec_orig;
            let mut mask = 1u64 << k;
            while vec != 0 {
                let b = vec.trailing_zeros() as usize;
                if pivots[b] == 0 {
                    pivots[b] = vec;
                    masks[b] = mask;
                    break;
                }
                vec ^= pivots[b];
                mask ^= masks[b];
            }
        }
        Self { pivots, masks }
    }

    /// Expresses `target` as a bitmask of `basis` elements if `target` lies in the span.
    pub(super) fn decompose(&self, mut target: u64) -> Option<u64> {
        let mut sol = 0u64;
        while target != 0 {
            let b = target.trailing_zeros() as usize;
            let pivot = self.pivots[b];
            if pivot == 0 {
                return None;
            }
            target ^= pivot;
            sol ^= self.masks[b];
        }
        Some(sol)
    }
}

/// Runs Gauss-Jordan elimination on an `nrows x (m_cols + rhs_count)` augmented
/// matrix over prime field `P`, returning `false` if any RHS column lies outside
/// the column span of `M`.
fn gauss_jordan_core<P: PrimeField>(
    nrows: usize,
    m_cols: usize,
    rhs_count: usize,
    mat: &mut [Elem<P>],
) -> bool {
    let stride = m_cols + rhs_count;
    for col in 0..m_cols {
        let mut pivot = None;
        for r in col..nrows {
            if !mat[r * stride + col].is_zero() {
                pivot = Some(r);
                break;
            }
        }
        let r = pivot.expect("basis columns must be linearly independent");
        if r != col {
            for c in col..stride {
                mat.swap(r * stride + c, col * stride + c);
            }
        }
        let inv = mat[col * stride + col].inv();
        mat[col * stride + col] = Elem::<P>::ONE;
        for c in (col + 1)..stride {
            let scaled = mat[col * stride + c] * inv;
            mat[col * stride + c] = scaled;
        }
        for row in 0..nrows {
            if row == col {
                continue;
            }
            let factor = mat[row * stride + col];
            if !factor.is_zero() {
                mat[row * stride + col] = Elem::<P>::ZERO;
                for c in (col + 1)..stride {
                    let delta = factor * mat[col * stride + c];
                    mat[row * stride + c] -= delta;
                }
            }
        }
    }
    for row in m_cols..nrows {
        for k in 0..rhs_count {
            if !mat[row * stride + m_cols + k].is_zero() {
                return false;
            }
        }
    }
    true
}

#[inline(never)]
fn run_bucket<P: PrimeField, const CAP: usize, FFill, FRead>(
    nrows: usize,
    m_cols: usize,
    rhs_count: usize,
    fill: FFill,
    read: FRead,
) -> bool
where
    FFill: FnOnce(usize, &mut [Elem<P>]),
    FRead: FnOnce(usize, &[Elem<P>]),
{
    let stride = m_cols + rhs_count;
    let needed = nrows * stride;
    debug_assert!(needed <= CAP);
    let mut mat = [Elem::<P>::ZERO; CAP];
    fill(stride, &mut mat[..needed]);
    if !gauss_jordan_core::<P>(nrows, m_cols, rhs_count, &mut mat[..needed]) {
        return false;
    }
    read(stride, &mat[..needed]);
    true
}

/// Solves `M * u = Y` over prime field `P` using bucketed stack storage.
///
/// `fill(stride, mat)` populates the row-major `nrows x stride` matrix
/// (`stride = m_cols + rhs_count`). When all RHS columns lie in the column span
/// of `M`, `read(stride, mat)` reads solutions `mat[col * stride + m_cols + k]`.
pub(super) fn solve_odd_system<P: PrimeField, FFill, FRead>(
    nrows: usize,
    m_cols: usize,
    rhs_count: usize,
    fill: FFill,
    read: FRead,
) -> bool
where
    FFill: FnOnce(usize, &mut [Elem<P>]),
    FRead: FnOnce(usize, &[Elem<P>]),
{
    let needed = nrows * (m_cols + rhs_count);
    if needed <= 128 {
        run_bucket::<P, 128, _, _>(nrows, m_cols, rhs_count, fill, read)
    } else if needed <= 512 {
        run_bucket::<P, 512, _, _>(nrows, m_cols, rhs_count, fill, read)
    } else if needed <= 1536 {
        run_bucket::<P, 1536, _, _>(nrows, m_cols, rhs_count, fill, read)
    } else if needed <= 4608 {
        run_bucket::<P, 4608, _, _>(nrows, m_cols, rhs_count, fill, read)
    } else {
        unreachable!("field degree/level bounds cap odd linear system at 4480 elements")
    }
}
