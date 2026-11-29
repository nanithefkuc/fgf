// expect: polynomial is reducible
// expect-code: E0080
//! The `BinaryField::sqrt` contract validates the wide flat presentation
//! before it reads the operand, so `x^12 + 1 = (x^3 + 1)^4 =
//! (x + 1)^4 (x^2 + x + 1)^4` is rejected: it is divisible by `x + 1`.
use fgf::binary::{BinaryField, Polynomial};
use fgf::{Elem, FiniteField};

pub type Row = FiniteField<2, 12, Polynomial<0x1001>>;

pub fn sqrt_trait(value: Elem<Row>) -> Elem<Row> {
    <Row as BinaryField>::sqrt(value)
}
