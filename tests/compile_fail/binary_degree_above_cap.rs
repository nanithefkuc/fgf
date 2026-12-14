// expect: Polynomial degree must be in 2..=64
// expect-code: E0080
use fgf::__private::{BinaryPolySpec, DisplayKind};
use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem};

struct OverCapSpec;
impl BinaryPolySpec<u64> for OverCapSpec {
    const NAME: &'static str = "Deg128";
    const DEGREE: u32 = 128;
    const POLY: u128 = 3;
    const GENERATOR: Option<u64> = None;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

pub fn call() -> Elem<Polynomial<OverCapSpec, u64>> {
    Elem::<Polynomial<OverCapSpec, u64>>::ZERO
}
