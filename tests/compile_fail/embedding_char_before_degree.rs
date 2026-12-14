// expect: Embedding requires equal source and target characteristics
// expect-code: E0080
use fgf::binary::Aes8;
use fgf::maps::Embedding;
use fgf::prime::Mersenne31;

pub fn probe() -> Option<Embedding<Aes8, Mersenne31>> {
    Embedding::<Aes8, Mersenne31>::canonical()
}
