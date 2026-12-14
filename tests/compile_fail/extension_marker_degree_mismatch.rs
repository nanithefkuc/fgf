// expect: error[E0277]
use fgf::extension::{ExtensionField, QuadMersenne31};

fn need_cubic<F: ExtensionField<3>>() {}

pub fn call() {
    need_cubic::<QuadMersenne31>();
}
