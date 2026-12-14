// expect: Isomorphism requires equal source and target degrees
// expect-code: E0080
use fgf::binary::{Aes8, Rijndael16};
use fgf::maps::{ImageError, Isomorphism};
use fgf::{Elem, FieldElem};

pub fn probe() -> Result<Isomorphism<Aes8, Rijndael16>, ImageError> {
    Isomorphism::<Aes8, Rijndael16>::from_images(&[Elem::<Rijndael16>::ONE])
}
