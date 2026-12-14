// expect: is private
// expect-code: E0624
use fgf::HasTwoAdicRoot;

fn probe<F: HasTwoAdicRoot>() -> fgf::Elem<F> {
    F::TWO_ADIC_ROOT_ELEM
}
