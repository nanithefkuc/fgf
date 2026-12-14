// expect-rejection
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;

pub fn probe(s: &FieldSlice<Aes8>) -> &[u8] {
    &*s
}
