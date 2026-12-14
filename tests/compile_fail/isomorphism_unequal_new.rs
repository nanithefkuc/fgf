// expect: Isomorphism requires equal source and target degrees
// expect-code: E0080
use fgf::binary::{Aes8, Rijndael16};
use fgf::maps::Isomorphism;

pub fn probe() -> Option<Isomorphism<Aes8, Rijndael16>> {
    Isomorphism::<Aes8, Rijndael16>::canonical()
}
