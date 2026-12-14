// expect: Embedding requires distinct source and target degrees
// expect-code: E0080
use fgf::binary::{Aes8, Rs8};
use fgf::maps::Embedding;

pub fn probe() -> Option<Embedding<Aes8, Rs8>> {
    Embedding::<Aes8, Rs8>::canonical()
}
