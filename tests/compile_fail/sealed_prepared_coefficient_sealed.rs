// expect-rejection
use fgf::binary::Aes8;
use fgf::ops::PreparedCoefficient;
struct Custom;
impl PreparedCoefficient<Aes8> for Custom {}
