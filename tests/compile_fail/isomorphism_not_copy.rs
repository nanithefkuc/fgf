// expect: Copy
// expect-code: E0277
use fgf::binary::{Aes8, Rs8};
use fgf::maps::Isomorphism;

fn need_copy<T: Copy>(x: T) -> T { x }

pub fn probe(iso: Isomorphism<Aes8, Rs8>) -> Isomorphism<Aes8, Rs8> {
    need_copy(iso)
}
