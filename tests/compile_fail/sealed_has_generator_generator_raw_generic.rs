// expect: is private
// expect-code: E0624
use fgf::HasGenerator;

fn probe<F: HasGenerator>() -> fgf::Elem<F> {
    F::GENERATOR_ELEM
}
