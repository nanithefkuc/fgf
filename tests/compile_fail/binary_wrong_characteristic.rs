// expect-rejection
use fgf::binary::BinaryField;
use fgf::prime::Mersenne31;

fn requires_binary<F: BinaryField>() {}

pub fn call() {
    requires_binary::<Mersenne31>();
}
