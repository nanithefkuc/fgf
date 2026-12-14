// expect: Uint<L> requires L >= 2 limbs
// expect-code: E0080
use fgf::Uint;

pub const BAD: Uint<1> = Uint::<1>::ZERO;
