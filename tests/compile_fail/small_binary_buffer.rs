// expect-rejection
use fgf::{FieldBuffer, FiniteField};
use fgf::binary::Polynomial;

// GF(2) is the scalar binary row: it has no byte-buffer layout, while every
// flat row of degree two and above does.
fn requires_buffer<F: FieldBuffer>() {}

pub fn call() {
    requires_buffer::<FiniteField<2, 1, Polynomial<3>>>();
}
