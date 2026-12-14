// expect: Polynomial degree must be in 2..=64
// expect-code: E0080
use fgf::__private::{BinaryPolySpec, DisplayKind};
use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem};

struct ZeroDegSpec;
impl BinaryPolySpec<u8> for ZeroDegSpec {
    const NAME: &'static str = "ZeroDeg";
    const DEGREE: u32 = 0;
    const POLY: u128 = 1;
    const GENERATOR: Option<u8> = None;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Polynomial<ZeroDegSpec, u8>> = Elem::<Polynomial<ZeroDegSpec, u8>>::ONE;
