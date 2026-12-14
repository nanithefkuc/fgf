// expect: error[E0425]
use fgf::binary::Aes8;

pub fn removed() {
    let _ = fgf::ops::batch_invert_assign_scratch::<Aes8>;
    let _ = fgf::ops::batch_invert_into_scratch::<Aes8>;
}
