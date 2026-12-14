//! Cross-shape checks at the common parent of the operation modules.

use super::test_fields::{AesField, AesQuadField};
use super::*;
use crate::field::{Elem as E8, FieldElem};

/// `row_len == 0` with otherwise valid geometry is a no-op everywhere —
/// including the scalar backend, whose zero-length row chunking is an
/// empty loop rather than a panic.
#[test]
#[allow(clippy::type_complexity)]
fn zero_row_length_is_a_no_op() {
    let coeffs = [E8::<AesField>::from_raw(0x07); 3];
    let mut rows = [0xA5u8; 8];
    mul_add_scatter::<AesField>(&mut rows, 0, &coeffs, &[]);
    assert_eq!(rows, [0xA5; 8]);

    let coeffs_vec = CoeffVec::<AesField>::new(&coeffs);
    mul_add_scatter_with::<AesField>(&mut rows, 0, coeffs_vec.as_ref(), &[]);
    assert_eq!(rows, [0xA5; 8]);

    let terms: &[(&[E8<AesField>], &[u8])] = &[(&coeffs, &[])];
    mul_add_matrix::<AesField>(&mut rows, 0, 3, terms);
    assert_eq!(rows, [0xA5; 8]);
    mul_into_matrix::<AesField>(&mut rows, 0, 3, terms);
    assert_eq!(rows, [0xA5; 8]);
    mul_add_matrix_at::<AesField>(&mut rows, 0, &[1, 4], &[(&coeffs[..2], &[])]);
    assert_eq!(rows, [0xA5; 8]);

    let matrix = CoeffMatrix::<AesField>::from_source_major(1, 3, &coeffs);
    mul_add_matrix_with::<AesField>(&mut rows, 0, &matrix, &[&[]]);
    assert_eq!(rows, [0xA5; 8]);
    mul_into_matrix_with::<AesField>(&mut rows, 0, &matrix, &[&[]]);
    assert_eq!(rows, [0xA5; 8]);

    // GF(2^16): extension lanes check multi-byte zero-length geometry.
    let wide = [E8::<AesQuadField>::from_raw([1, 3]); 2];
    let mut rows16 = [0x5Au8; 4];
    mul_add_scatter::<AesQuadField>(&mut rows16, 0, &wide, &[]);
    assert_eq!(rows16, [0x5A; 4]);
}
