// expect: no method named `sqrt`
use fgf::Elem;
use fgf::binary::{Aes8, FanPaar16, Rijndael16};

pub fn check(a: Elem<Aes8>, b: Elem<Rijndael16>, c: Elem<FanPaar16>) {
    let _ = a.sqrt();
    let _ = b.sqrt();
    let _ = c.sqrt();
}
