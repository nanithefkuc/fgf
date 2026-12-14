// expect-rejection
use fgf::binary::Aes8;
use fgf::ops::Expr;
struct Custom;
impl Expr<Aes8> for Custom {}
