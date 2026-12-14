// expect-rejection
fgf::field! {
    pub P3 = prime(3);
}
fn requires_binary<F: fgf::binary::BinaryField>() {}

pub fn call() {
    requires_binary::<P3>();
}
