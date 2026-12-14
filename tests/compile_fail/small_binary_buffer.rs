// expect: fgf::ops::bits
use fgf::FieldBuffer;
use fgf::binary::Gf1;

fn requires_buffer<F: FieldBuffer>() {}

pub fn call() {
    requires_buffer::<Gf1>();
}
