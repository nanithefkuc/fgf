// expect: fingerprint
// expect-code: E0080
use fgf::__private::{BinaryPolySpec, DisplayKind};
use fgf::binary::Polynomial;
use fgf::{Elem, FieldBuffer};

struct ForgedBadSpec;
impl BinaryPolySpec<u8> for ForgedBadSpec {
    const NAME: &'static str = "ForgedBad";
    const DEGREE: u32 = 8;
    const POLY: u128 = 0x101;
    const GENERATOR: Option<u8> = None;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}
type ForgedBad = Polynomial<ForgedBadSpec, u8>;

pub fn trigger(bytes: &[u8]) -> Elem<ForgedBad> {
    <ForgedBad as FieldBuffer>::decode(bytes)
}
