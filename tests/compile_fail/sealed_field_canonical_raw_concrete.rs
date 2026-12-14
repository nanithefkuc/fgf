// expect: error[E0576]
use fgf::Field;
use fgf::prime::Mersenne31;

pub fn probe(x: u32) -> u32 {
    <Mersenne31 as Field>::from_raw_storage(x)
}
