// expect: Embedding requires distinct source and target degrees
// expect-code: E0080
use fgf::binary::{Aes8, Rs8};
use fgf::maps::{Embedding, ImageError};
use fgf::{Elem, FieldElem};

pub fn probe() -> Result<Embedding<Aes8, Rs8>, ImageError> {
    Embedding::<Aes8, Rs8>::from_images(&[Elem::<Rs8>::ONE])
}
