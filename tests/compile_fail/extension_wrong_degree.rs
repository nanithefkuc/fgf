// expect: ExtensionSpec<3>
// expect-code: E0277
use fgf::__private::{ComponentsStorage, DisplayKind, ExtensionSpec};
use fgf::extension::Extension;
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldElem, Uint};

struct BadDegSpec;
impl ExtensionSpec<2> for BadDegSpec {
    type Base = Mersenne31;
    type Storage = ComponentsStorage;
    type Int = Uint<2>;
    const GROUP_ORDER: Uint<2> = Uint::ZERO;
    const NAME: &'static str = "MismatchDeg";
    const RELATION_WORDS: &'static [u64] = &[1, 0];
    const TWO_ADICITY: u32 = 1;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Extension<BadDegSpec, 3>> = Elem::<Extension<BadDegSpec, 3>>::ONE;
