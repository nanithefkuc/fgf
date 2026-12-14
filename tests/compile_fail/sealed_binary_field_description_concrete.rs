// expect: error[E0576]
use fgf::binary::{Aes8, BinaryField};

pub fn probe() {
    let _ = <Aes8 as BinaryField>::ZERO_STORAGE;
}
