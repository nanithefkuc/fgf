// expect: error[E0576]
use fgf::Field;
use fgf::prime::Mersenne31;

pub fn probe(left: u32, right: u32) -> u32 {
    <Mersenne31 as Field>::mul_storage(left, right)
}
