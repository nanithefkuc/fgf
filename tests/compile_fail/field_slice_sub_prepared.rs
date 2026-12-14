// expect-rejection
use fgf::binary::Aes8;
use fgf::ops::{Coeff, FieldSlice};
use fgf::{Elem, FieldElem};

pub fn probe(dst: &mut FieldSlice<Aes8>, src: &FieldSlice<Aes8>) {
    let prep = Coeff::<Aes8>::new(Elem::<Aes8>::ONE);
    *dst -= &prep * src;
}
