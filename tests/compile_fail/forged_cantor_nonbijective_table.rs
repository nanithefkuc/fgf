// expect: TO_BASE / FROM_BASE tables are invalid or non-invertible
// expect-code: E0080
use fgf::__private::{BinaryCantorSpec, DisplayKind};
use fgf::binary::Cantor;
use fgf::{Elem, FieldElem};

struct NonBijectiveCantorSpec;
impl BinaryCantorSpec<u8> for NonBijectiveCantorSpec {
    const NAME: &'static str = "NonBijectiveCantor";
    const DEGREE: u32 = 4;
    const POLY: u128 = 0x13;
    const SEED: u8 = 0x08;
    const TO_BASE: [u8; 8] = [0; 8];
    const FROM_BASE: [u8; 8] = [0; 8];
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

pub const BAD: Elem<Cantor<NonBijectiveCantorSpec, u8>> =
    Elem::<Cantor<NonBijectiveCantorSpec, u8>>::ONE;
