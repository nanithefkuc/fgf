//! Report resolved process and field backends, optionally requiring a process tier.
//!
//! Run with `just example backend_report --all-features -- v4x` on a V4x
//! acceptance host, or omit the expected tier to report without asserting it.

#![forbid(unsafe_code)]

use fgf::binary::{Aes8, Rijndael16, Rijndael32, Rijndael64, Rs8};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Backend, FieldBuffer, backend, backend_for, field};

field! {
    Res101 = prime(101);
    Res65521 = prime(65_521);
    Res1e9p7 = prime(1_000_000_007);
    ResWide = prime(18_446_744_073_709_551_557);
}

fn report_field<F: FieldBuffer>(label: &str) {
    println!("backend {label}={}", backend_for::<F>().name());
}

fn main() {
    let actual = backend();
    println!(
        "requested={}",
        std::env::var("SIMD_BACKEND").unwrap_or_else(|_| "unset".to_owned())
    );
    println!("actual={}", actual.name());
    if let Some(expected) = std::env::args().nth(1) {
        let expected: Backend = expected.parse().expect("expected tier is a backend name");
        assert_eq!(
            actual, expected,
            "the acceptance host must execute the requested tier"
        );
    }
    report_field::<Aes8>("gf8b");
    report_field::<Rs8>("gf8d");
    report_field::<Rijndael16>("gf16b");
    report_field::<Rijndael32>("gf32b");
    report_field::<Rijndael64>("gf64b");
    report_field::<Mersenne31>("m31");
    report_field::<Goldilocks>("gld");
    report_field::<QuadMersenne31>("qm31");
    report_field::<Res101>("res101");
    report_field::<Res65521>("res65521");
    report_field::<Res1e9p7>("res1e9p7");
    report_field::<ResWide>("reswide");
}
