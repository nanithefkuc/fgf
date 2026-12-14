// expect: error[E0576]
use fgf::Field;
use fgf::prime::Mersenne31;

pub fn probe() -> u32 {
    <Mersenne31 as Field>::ZERO_STORAGE
}
