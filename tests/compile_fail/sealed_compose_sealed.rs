// expect-rejection
use fgf::maps::Compose;
struct Custom;
impl Compose<Custom> for Custom {}
