// expect-rejection
use fgf::HasTwoAdicRoot;

pub fn need<F: HasTwoAdicRoot>() {}
pub fn call() {
    need::<fgf::binary::Aes8>();
}
