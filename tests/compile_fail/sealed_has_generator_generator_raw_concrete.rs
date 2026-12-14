// expect: error[E0576]
use fgf::HasGenerator;
use fgf::prime::Mersenne31;

pub const GEN: fgf::Elem<Mersenne31> = <Mersenne31 as HasGenerator>::GENERATOR_ELEM;
