// expect: is private
// expect-code: E0624
use fgf::Field;

fn probe<F: Field>(x: F::Raw) -> F::Storage {
    F::from_raw_storage(x)
}
