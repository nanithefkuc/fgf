// expect: Polynomial degree must be in 2..=64
// expect-code: E0080
use fgf::__private::{BinaryPolySpec, ComponentsStorage, DisplayKind, ExtensionSpec};
use fgf::binary::Polynomial;
use fgf::extension::Extension;
use fgf::{Elem, FieldElem};

struct BadBaseSpec;
impl BinaryPolySpec<u8> for BadBaseSpec {
    const NAME: &'static str = "BadBase";
    const DEGREE: u32 = 0;
    const POLY: u128 = 3;
    const GENERATOR: Option<u8> = None;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}
type BadBase = Polynomial<BadBaseSpec, u8>;

struct ExtSpec;
impl ExtensionSpec<2> for ExtSpec {
    type Base = BadBase;
    type Storage = ComponentsStorage;
    type Int = u16;
    const GROUP_ORDER: u16 = 0;
    const NAME: &'static str = "OverBadBase";
    const RELATION_WORDS: &'static [u64] = &[1, 1];
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Extension<ExtSpec, 2>> = Elem::<Extension<ExtSpec, 2>>::ONE;
