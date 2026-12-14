// expect: `storage = packed` is only supported for characteristic-2 extensions
use fgf::prime::Mersenne31;

fgf::field! {
    pub OddPacked = extension(Mersenne31, [1, 0], storage = packed);
}
