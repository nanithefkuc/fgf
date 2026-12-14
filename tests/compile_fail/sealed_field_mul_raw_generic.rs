// expect: is private
// expect-code: E0624
use fgf::Field;

fn probe<F: Field>(left: F::Storage, right: F::Storage) -> F::Storage {
    F::mul_storage(left, right)
}
