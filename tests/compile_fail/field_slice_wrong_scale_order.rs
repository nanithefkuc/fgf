// expect-rejection
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
use fgf::{Elem, FieldElem};

pub fn probe(dst: &mut FieldSlice<Aes8>, src: &FieldSlice<Aes8>) {
    dst.set(src * Elem::<Aes8>::ONE);
}
