// expect: Embedding requires the source degree to divide the target degree
// expect-code: E0080
use fgf::binary::{Aes8, Rijndael16};
use fgf::maps::Embedding;

pub fn probe() -> Option<Embedding<Rijndael16, Aes8>> {
    Embedding::<Rijndael16, Aes8>::canonical()
}
