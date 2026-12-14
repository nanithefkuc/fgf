// expect: fgf::ops::bits
use fgf::binary::Gf1;
use fgf::ops::FieldSlice;

pub fn probe(bytes: &[u8]) -> usize {
    FieldSlice::<Gf1>::from_bytes(bytes).len()
}
