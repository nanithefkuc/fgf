// expect-rejection
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;

fn need_hash<T: core::hash::Hash + ?Sized>(_: &T) {}

pub fn probe(s: &FieldSlice<Aes8>) {
    need_hash(s);
}
