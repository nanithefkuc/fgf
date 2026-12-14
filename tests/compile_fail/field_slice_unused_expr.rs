// expect: unused
#![deny(unused_must_use)]
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;

pub fn probe(a: &FieldSlice<Aes8>, b: &FieldSlice<Aes8>) {
    a + b;
}
