// expect-rejection
use fgf::Uint;

pub fn probe(a: Uint<2>, b: Uint<2>) -> Uint<2> {
    a + b
}
