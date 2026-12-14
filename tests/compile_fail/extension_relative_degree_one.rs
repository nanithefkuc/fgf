// expect: extension relative degree must be >= 2
use fgf::prime::Mersenne31;

fgf::field! {
    pub Rel1 = extension(Mersenne31, [1]);
}
