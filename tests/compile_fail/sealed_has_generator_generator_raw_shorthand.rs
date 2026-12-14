// expect: error[E0599]
use fgf::prime::Mersenne31;

pub const GEN: fgf::Elem<Mersenne31> = Mersenne31::GENERATOR_ELEM;
