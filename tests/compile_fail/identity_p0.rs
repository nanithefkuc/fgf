// expect: error[E0080]
use fgf::__private::PrimeSpec;
use fgf::prime::Prime;
use fgf::{Elem, FieldElem};

struct ZeroPrimeSpec;
impl PrimeSpec<u64> for ZeroPrimeSpec {
    const NAME: &'static str = "ZeroChar";
    const MODULUS: u64 = 0;
    const MONT_N0: u64 = 0;
    const MONT_R: u64 = 0;
    const MONT_R2: u64 = 0;
    const TWO_ADICITY: u32 = 0;
    const GENERATOR: Option<u64> = None;
    const TWO_ADIC_ROOT: Option<u64> = None;
    const FINGERPRINT: u128 = 0;
}

const BAD: Elem<Prime<ZeroPrimeSpec, u64>> = Elem::<Prime<ZeroPrimeSpec, u64>>::ONE;
