// expect: Polynomial raw word does not match narrowest degree width
// expect-code: E0080
use fgf::__private::{BinaryPolySpec, DisplayKind};
use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem};

struct BadWordWidthPolySpec;
impl BinaryPolySpec<u8> for BadWordWidthPolySpec {
    const NAME: &'static str = "BadWordWidthPoly";
    const DEGREE: u32 = 12;
    const POLY: u128 = 0x1053;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

pub const BAD: Elem<Polynomial<BadWordWidthPolySpec, u8>> =
    Elem::<Polynomial<BadWordWidthPolySpec, u8>>::ONE;
