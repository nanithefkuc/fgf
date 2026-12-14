// expect-rejection
use fgf::binary::Aes8;
use fgf::prime::PrimeField;

fn requires_prime_field<F: PrimeField>() {}

pub fn call() {
    requires_prime_field::<Aes8>();
}
