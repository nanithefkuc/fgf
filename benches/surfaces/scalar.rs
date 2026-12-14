//! Scalar arithmetic surfaces: the sealed [`FieldElem`] trait methods, the
//! operator spellings, root-of-unity helpers, and the trivial element queries.

use std::hint::black_box;

use fgf::{Elem, Field, FieldElem, HasGenerator, HasTwoAdicRoot, Nat};

use crate::fields::{for_each_field, for_each_field_small};
use crate::fixture;
use crate::registry::{self, Case, CaseCtx, Scope};

/// Deterministic per-case seed from the stable case string.
pub fn seed_for(case: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in case.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

/// A nonzero operand: substitution keeps division and inversion total in the
/// verification identities without branching in the timed body.
fn nonzero<F: Field>(value: Elem<F>) -> Elem<F> {
    if value.is_zero() {
        <Elem<F> as FieldElem>::ONE
    } else {
        value
    }
}

macro_rules! scalar_op_cases {
    ($label:literal, $F:ty) => {
        $crate::scalar::register_op::<$F>($label);
    };
}

fn case_id(label: &str, op: &str) -> String {
    format!("scalar/{op}/{label}")
}

const API_SQUARE: &[&str] = &["fgf::FieldElem::square"];
const API_INV: &[&str] = &["fgf::FieldElem::inv"];
const API_POW: &[&str] = &["fgf::FieldElem::pow"];
const API_FROBENIUS: &[&str] = &["fgf::FieldElem::frobenius"];
const API_TRACE: &[&str] = &["fgf::FieldElem::trace"];
const API_NORM: &[&str] = &["fgf::FieldElem::norm"];
const API_FROM_NAT_MOD_CHAR: &[&str] = &["fgf::FieldElem::from_nat_mod_char"];
const API_OPERATORS: &[&str] = &[
    "core::ops::Add for fgf::Elem",
    "core::ops::Sub for fgf::Elem",
    "core::ops::Mul for fgf::Elem",
    "core::ops::Div for fgf::Elem",
    "core::ops::Neg for fgf::Elem",
    "core::ops::AddAssign for fgf::Elem",
    "core::ops::SubAssign for fgf::Elem",
    "core::ops::MulAssign for fgf::Elem",
    "core::ops::DivAssign for fgf::Elem",
    "core::iter::Sum for fgf::Elem",
    "core::iter::Product for fgf::Elem",
];
const API_QUERIES: &[&str] = &[
    "fgf::FieldElem::from_raw",
    "fgf::FieldElem::to_raw",
    "fgf::FieldElem::is_zero",
    "fgf::FieldElem::is_one",
    "fgf::Elem::to_raw",
];
const API_ROOT_OF_UNITY: &[&str] = &["fgf::Elem::root_of_unity"];
const API_TWO_ADIC_ROOT: &[&str] = &["fgf::Elem::two_adic_root"];

fn base_case(op: &'static str, api: &'static [&'static str], label: &str) -> Case {
    Case {
        case: case_id(label, op),
        api,
        field: label.to_string(),
        operation: op.to_string(),
        scope: Scope::Steady,
        bytes: 0,
        lanes: 1,
        sources: if op == "operators" { 8 } else { 2 },
        destinations: 1,
        control: false,
        phase: None,
        run: |_, _| unreachable!("registered cases carry their own run fn"),
    }
}

/// One field's generic scalar cases, spelled once per operation so each api
/// list names the exact callable under measurement.
pub fn register_op<F: Field>(label: &'static str) {
    macro_rules! timed_case {
        ($op:literal, $api:expr, $sources:expr, $run:expr) => {
            registry::add(Case {
                run: $run,
                sources: $sources,
                ..base_case($op, $api, label)
            });
        };
    }

    timed_case!("square", API_SQUARE, 1, |case: &Case, ctx: &CaseCtx| {
        let mut seed = seed_for(&case.case);
        let a = fixture::elements::<F>(4, &mut seed).remove(0);
        assert_eq!(a.square(), a * a, "{}: square oracle", case.case);
        registry::time(case, ctx, "scalar", || {
            let squared = <Elem<F> as FieldElem>::square(black_box(a));
            fixture::observe(squared.to_raw());
        });
    });

    timed_case!("inv", API_INV, 1, |case: &Case, ctx: &CaseCtx| {
        let mut seed = seed_for(&case.case);
        let a = nonzero::<F>(fixture::elements::<F>(4, &mut seed).remove(0));
        assert_eq!(
            a.inv() * a,
            <Elem<F> as FieldElem>::ONE,
            "{}: inversion oracle",
            case.case
        );
        assert_eq!(
            <Elem<F> as FieldElem>::ZERO.inv(),
            <Elem<F> as FieldElem>::ZERO,
            "{}: total inversion convention",
            case.case
        );
        registry::time(case, ctx, "scalar", || {
            let inverted = <Elem<F> as FieldElem>::inv(black_box(a));
            fixture::observe(inverted.to_raw());
        });
    });

    timed_case!("pow", API_POW, 1, |case: &Case, ctx: &CaseCtx| {
        let mut seed = seed_for(&case.case);
        let a = fixture::elements::<F>(4, &mut seed).remove(0);
        let squared = a.square();
        let expected = squared.square() * squared * a;
        assert_eq!(a.pow(7u64), expected, "{}: pow oracle", case.case);
        assert_eq!(
            a.pow(0u64),
            <Elem<F> as FieldElem>::ONE,
            "{}: pow zero exponent",
            case.case
        );
        registry::time(case, ctx, "scalar", || {
            let power = <Elem<F> as FieldElem>::pow(black_box(a), black_box(7u64));
            fixture::observe(power.to_raw());
        });
    });

    timed_case!(
        "frobenius",
        API_FROBENIUS,
        1,
        |case: &Case, ctx: &CaseCtx| {
            let mut seed = seed_for(&case.case);
            let a = fixture::elements::<F>(4, &mut seed).remove(0);
            assert_eq!(
                a.frobenius(F::DEGREE),
                a,
                "{}: Frobenius cycle at DEGREE",
                case.case
            );
            registry::time(case, ctx, "scalar", || {
                let out = <Elem<F> as FieldElem>::frobenius(black_box(a), 1);
                fixture::observe(out.to_raw());
            });
        }
    );

    timed_case!("trace", API_TRACE, 1, |case: &Case, ctx: &CaseCtx| {
        let mut seed = seed_for(&case.case);
        let a = fixture::elements::<F>(4, &mut seed).remove(0);
        let mut conj_sum = <Elem<F> as FieldElem>::ZERO;
        for step in 0..F::DEGREE {
            conj_sum += a.frobenius(step);
        }
        assert_eq!(
            conj_sum.to_residue(),
            a.trace().to_residue(),
            "{}: trace equals conjugate sum",
            case.case
        );
        registry::time(case, ctx, "scalar", || {
            let out = <Elem<F> as FieldElem>::trace(black_box(a));
            fixture::observe(out.to_raw());
        });
    });

    timed_case!("norm", API_NORM, 1, |case: &Case, ctx: &CaseCtx| {
        let mut seed = seed_for(&case.case);
        let a = fixture::elements::<F>(4, &mut seed).remove(0);
        let mut conj_prod = <Elem<F> as FieldElem>::ONE;
        for step in 0..F::DEGREE {
            conj_prod *= a.frobenius(step);
        }
        assert_eq!(
            conj_prod.to_residue(),
            a.norm().to_residue(),
            "{}: norm equals conjugate product",
            case.case
        );
        registry::time(case, ctx, "scalar", || {
            let out = <Elem<F> as FieldElem>::norm(black_box(a));
            fixture::observe(out.to_raw());
        });
    });

    timed_case!(
        "from_nat_mod_char",
        API_FROM_NAT_MOD_CHAR,
        1,
        |case: &Case, ctx: &CaseCtx| {
            let zero_mod = <Elem<F> as FieldElem>::from_nat_mod_char(F::CHARACTERISTIC);
            assert!(zero_mod.is_zero(), "{}: p reduces to 0", case.case);
            assert_eq!(
                <Elem<F> as FieldElem>::from_nat_mod_char(Nat::from_u64(1)),
                <Elem<F> as FieldElem>::ONE,
                "{}: 1 maps to ONE",
                case.case
            );
            registry::time(case, ctx, "scalar", || {
                let out = <Elem<F> as FieldElem>::from_nat_mod_char(black_box(Nat::from_u64(5)));
                fixture::observe(out.to_raw());
            });
        }
    );

    timed_case!(
        "operators",
        API_OPERATORS,
        8,
        |case: &Case, ctx: &CaseCtx| {
            let mut seed = seed_for(&case.case);
            let elems = fixture::elements::<F>(8, &mut seed);
            let a = elems[0];
            let b = nonzero::<F>(elems[1]);
            {
                let mut acc = a + b;
                acc -= b;
                acc *= b;
                acc /= b;
                acc = -acc;
                acc += b;
                assert_eq!(acc, b - a, "{}: operator chain oracle", case.case);
                let sum: Elem<F> = elems.iter().copied().sum();
                let mut manual = <Elem<F> as FieldElem>::ZERO;
                for value in &elems {
                    manual += *value;
                }
                assert_eq!(sum, manual, "{}: sum oracle", case.case);
                let mut manual_product = <Elem<F> as FieldElem>::ONE;
                for value in &elems {
                    manual_product *= *value;
                }
                let product: Elem<F> = elems.iter().copied().product();
                assert_eq!(product, manual_product, "{}: product oracle", case.case);
            }
            registry::time(case, ctx, "scalar", || {
                let b = black_box(b);
                let mut acc = black_box(a) + b;
                acc -= b;
                acc *= b;
                acc /= b;
                acc = -acc;
                acc += b;
                let sum: Elem<F> = black_box(&elems).iter().copied().sum();
                let product: Elem<F> = black_box(&elems).iter().copied().product();
                fixture::observe(acc.to_raw());
                fixture::observe(sum.to_raw());
                fixture::observe(product.to_raw());
            });
        }
    );

    timed_case!("queries", API_QUERIES, 1, |case: &Case, ctx: &CaseCtx| {
        let mut seed = seed_for(&case.case);
        let a = fixture::elements::<F>(4, &mut seed).remove(0);
        assert_eq!(
            <Elem<F> as FieldElem>::from_raw(a.to_raw()),
            a,
            "{}: raw round trip",
            case.case
        );
        assert!(
            <Elem<F> as FieldElem>::ONE.is_one() && !<Elem<F> as FieldElem>::ONE.is_zero(),
            "{}: identity queries",
            case.case
        );
        registry::time(case, ctx, "scalar", || {
            let rebuilt =
                <Elem<F> as FieldElem>::from_raw(black_box(<Elem<F> as FieldElem>::to_raw(a)));
            fixture::observe((
                rebuilt.is_zero(),
                rebuilt.is_one(),
                <Elem<F> as FieldElem>::to_raw(rebuilt),
            ));
        });
    });
}

fn register_root_queries<F: HasGenerator + HasTwoAdicRoot>(label: &'static str) {
    registry::add(Case {
        case: case_id(label, "root_of_unity"),
        api: API_ROOT_OF_UNITY,
        field: label.to_string(),
        operation: "root_of_unity".to_string(),
        scope: Scope::Query,
        bytes: 0,
        lanes: 1,
        sources: 0,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let root = Elem::<F>::root_of_unity(2).expect("even order divides p - 1");
            assert_eq!(root.square(), Elem::<F>::ONE, "{}: 2nd root", case.case);
            registry::time(case, ctx, "scalar", || {
                fixture::observe(Elem::<F>::root_of_unity(black_box(4)));
            });
        },
    });
    registry::add(Case {
        case: case_id(label, "two_adic_root"),
        api: API_TWO_ADIC_ROOT,
        field: label.to_string(),
        operation: "two_adic_root".to_string(),
        scope: Scope::Query,
        bytes: 0,
        lanes: 1,
        sources: 0,
        destinations: 1,
        control: false,
        phase: None,
        run: |case, ctx| {
            let log_n = F::TWO_ADICITY.min(3);
            let root = Elem::<F>::two_adic_root(log_n).expect("root within TWO_ADICITY");
            assert_eq!(
                root.pow(Nat::from_u64(1u64 << log_n)),
                Elem::<F>::ONE,
                "{}: 2^k-th root order",
                case.case
            );
            registry::time(case, ctx, "scalar", || {
                fixture::observe(Elem::<F>::two_adic_root(black_box(log_n)));
            });
        },
    });
}

/// Register the generic scalar panel over every registered field.
pub fn register() {
    macro_rules! walk {
        ($label:literal, $F:ty) => {
            scalar_op_cases!($label, $F);
        };
    }
    for_each_field!(walk);
    macro_rules! walk_small {
        ($label:literal, $F:ty) => {
            scalar_op_cases!($label, $F);
        };
    }
    for_each_field_small!(walk_small);
    register_root_queries::<crate::fields::Gf65537>("gf65537");
    register_root_queries::<crate::fields::M31>("m31");
    register_root_queries::<crate::fields::Gld>("goldilocks");
}
