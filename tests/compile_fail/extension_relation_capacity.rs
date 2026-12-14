// expect: error[E0080]
use fgf::__private::{ComponentsStorage, DisplayKind, ExtensionSpec};
use fgf::binary::Aes8;
use fgf::extension::Extension;
use fgf::{Elem, FieldElem};

struct BadRelSpec;
impl ExtensionSpec<2> for BadRelSpec {
    type Base = Aes8;
    type Storage = ComponentsStorage;
    type Int = u16;
    const GROUP_ORDER: u16 = 65535;
    const NAME: &'static str = "BadRel";
    const RELATION_WORDS: &'static [u64] = &[];
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Extension<BadRelSpec, 2>> = Elem::<Extension<BadRelSpec, 2>>::ONE;
