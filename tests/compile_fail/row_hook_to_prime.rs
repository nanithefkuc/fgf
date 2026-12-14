// expect: is private
// expect-code: E0624
use fgf::Field;

fn probe<F: Field>(x: F::Storage) -> F::Raw {
    F::to_raw_storage(x)
}
