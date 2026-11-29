// expect: polynomial is reducible
// expect-code: E0080
//! The inherent `sqrt` validates the representation before it reads the
//! operand, so `x^8 + 1 = (x + 1)^8` is rejected at the method call.
use fgf::binary::Polynomial;
use fgf::{Elem, FiniteField};

pub type Row = FiniteField<2, 8, Polynomial<0x101>>;

pub fn sqrt_inherent(value: Elem<Row>) -> Elem<Row> {
    value.sqrt()
}
