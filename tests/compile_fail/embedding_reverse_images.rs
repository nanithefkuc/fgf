// expect: Embedding requires the source degree to divide the target degree
// expect-code: E0080
use fgf::binary::{Aes8, Rijndael16};
use fgf::maps::{Embedding, ImageError};
use fgf::{Elem, FieldElem};

pub fn probe() -> Result<Embedding<Rijndael16, Aes8>, ImageError> {
    Embedding::<Rijndael16, Aes8>::from_images(&[Elem::<Aes8>::ONE, Elem::<Aes8>::ONE])
}
