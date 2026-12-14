// expect: fgf::ops::mul_add_gather
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
use fgf::{Elem, FieldElem};

pub fn probe(dst: &mut FieldSlice<Aes8>, s: &FieldSlice<Aes8>) {
    let c = Elem::<Aes8>::ONE;
    dst.set(
        c * s + c * s + c * s + c * s + c * s + c * s + c * s + c * s + c * s,
    );
}
