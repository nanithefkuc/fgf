// expect: extension relation is reducible
// expect-code: E0080
//! The custom spec's relation `t^2 + t = t(t + 1)` factors over GF(2), so
//! `BinaryField::sqrt` rejects the row before it reads the operand.
use fgf::binary::{BinaryField, Polynomial};
use fgf::extension::{Extension, ExtensionSpec, PackedPadded, Relation};
use fgf::{Elem, FiniteField};

type Base = FiniteField<2, 1, Polynomial<3>>;

struct Spec;

impl ExtensionSpec<2> for Spec {
    type Base = Base;
    type Storage = PackedPadded<u8>;
    const NAME: &'static str = "reducible quadratic relation";
    const RELATION: Relation = Relation::from_binary_words::<Base>(&[0, 1]);
}

pub type Row = FiniteField<2, 2, Extension<Spec, 2>>;

pub fn sqrt_trait(value: Elem<Row>) -> Elem<Row> {
    <Row as BinaryField>::sqrt(value)
}
