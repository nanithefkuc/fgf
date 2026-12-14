// expect: Embedding requires the source degree to divide the target degree
// expect-code: E0080
use fgf::maps::Embedding;

fgf::field! {
    pub Deg4 = binary(0x13);
    pub Deg6 = binary(0x43);
}

pub fn probe() -> Option<Embedding<Deg4, Deg6>> {
    Embedding::<Deg4, Deg6>::canonical()
}
