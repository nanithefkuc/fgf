// expect: FieldSlice::copy_from
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;

pub fn probe(dst: &mut FieldSlice<Aes8>, src: &FieldSlice<Aes8>) {
    dst.set(src);
}
