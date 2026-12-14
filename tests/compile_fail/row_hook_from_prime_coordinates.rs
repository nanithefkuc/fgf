// expect: is private
// expect-code: E0624
use fgf::Field;

fn probe<F: Field>(x: F::Storage, n: &fgf::Nat<'_>) -> F::Storage {
    F::pow_storage(x, n)
}
