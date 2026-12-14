// expect: error[E0080]
use fgf::__private::{DisplayKind, ExtensionSpec, PackedStorage};
use fgf::binary::FanPaar4;
use fgf::extension::Extension;
use fgf::{Elem, FieldElem};

struct BadPackedSpec;
impl ExtensionSpec<2> for BadPackedSpec {
    type Base = FanPaar4;
    type Storage = PackedStorage<u16>;
    type Int = u8;
    const GROUP_ORDER: u8 = 255;
    const NAME: &'static str = "BadPackedWidth";
    const RELATION_WORDS: &'static [u64] = &[1, 1];
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Extension<BadPackedSpec, 2>> = Elem::<Extension<BadPackedSpec, 2>>::ONE;
