// expect: is private
// expect-code: E0624
use fgf::Field;

fn probe<F: Field>(x: F::Storage) -> F::Storage {
    F::frobenius_storage(x, 1)
}
