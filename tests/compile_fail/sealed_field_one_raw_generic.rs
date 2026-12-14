// expect: is private
// expect-code: E0624
use fgf::Field;

fn probe<F: Field>() -> F::Storage {
    F::ONE_STORAGE
}
