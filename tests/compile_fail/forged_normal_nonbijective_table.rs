// expect: TO_BASE / FROM_BASE tables are invalid or non-invertible
// expect-code: E0080
use fgf::__private::{BinaryNormalSpec, DisplayKind};
use fgf::binary::Normal;
use fgf::{Elem, FieldElem};

struct NonBijectiveNormalSpec;
impl BinaryNormalSpec<u8> for NonBijectiveNormalSpec {
    const NAME: &'static str = "NonBijectiveNormal";
    const DEGREE: u32 = 4;
    const POLY: u128 = 0x13;
    const ELEMENT: u8 = 0x08;
    const TO_BASE: [u8; 8] = [1, 1, 4, 8, 0, 0, 0, 0];
    const FROM_BASE: [u8; 8] = [1, 1, 4, 8, 0, 0, 0, 0];
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

pub const BAD: Elem<Normal<NonBijectiveNormalSpec, u8>> =
    Elem::<Normal<NonBijectiveNormalSpec, u8>>::ONE;
