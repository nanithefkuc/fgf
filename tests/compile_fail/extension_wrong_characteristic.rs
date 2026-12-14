// expect: error[E0080]
use fgf::__private::{ComponentsStorage, DisplayKind, ExtensionSpec};
use fgf::extension::Extension;
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldElem};

struct MismatchBaseSpec;
impl ExtensionSpec<2> for MismatchBaseSpec {
    type Base = Mersenne31;
    type Storage = ComponentsStorage;
    type Int = u64;
    const GROUP_ORDER: u64 = (1u64 << 62) - (1u64 << 32);
    const NAME: &'static str = "MismatchChar";
    const RELATION_WORDS: &'static [u64] = &[1, 1];
    const TWO_ADICITY: u32 = 1;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Extension<MismatchBaseSpec, 2>> = Elem::<Extension<MismatchBaseSpec, 2>>::ONE;
