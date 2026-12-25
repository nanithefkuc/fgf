//! Compile-time arithmetic and SIMD shuffle lookup tables for small binary
//! fields: GF(4), GF(8), and GF(16).
//!
//! Every valid [`BinaryRepr<N>`](super::BinaryRepr) at `N ∈ {2, 3, 4}` —
//! `Polynomial`, `Normal`, `Cantor`, or any other descriptor-backed basis —
//! builds one [`SmallBinaryTables<ORDER>`] purely from `R::DESCRIPTION` at
//! compile time. The tables stay valid for every representation because the
//! identity word is read from the descriptor and a primitive generator is
//! found by bounded enumeration of `1..ORDER`.

use core::marker::PhantomData;

use super::BinaryRepr;
use super::description::BinaryDescription;

/// Precomputed scalar and 16-byte `PSHUFB` tables for a binary field of order
/// `ORDER ∈ {4, 8, 16}`.
///
/// All elements stored in output positions are canonical words in `0..ORDER`.
/// Discrete-log tables place `0x80` at index `0` (and in unused padding slots
/// above `ORDER - 1`) so unsigned saturating addition `adds_epu8` always keeps
/// bit 7 set when either operand is zero, causing `pshufb` on `exp_16` to
/// return zero without branching.
#[derive(Clone, Copy)]
pub(crate) struct SmallBinaryTables<const ORDER: usize> {
    /// Coordinate mask `(1 << N) - 1`: `0x03`, `0x07`, or `0x0F`.
    pub(crate) mask: u8,
    /// Multiplicative identity word in the presentation's coordinates.
    pub(crate) one: u8,
    /// Full scalar multiplication table: `mul[a][b] = a * b`.
    pub(crate) mul: [[u8; ORDER]; ORDER],
    /// Scalar squaring table: `square[a] = a * a`.
    pub(crate) square: [u8; ORDER],
    /// Scalar multiplicative inverse table: `inv[a] = a^-1`, with `inv[0] = 0`.
    pub(crate) inv: [u8; ORDER],
    /// Scalar square-root table: `sqrt[a * a] = a`, with `sqrt[0] = 0`.
    pub(crate) sqrt: [u8; ORDER],
    /// Padded `PSHUFB` scaling rows: `mul_16[c][x] = c * x` for `x < ORDER`.
    pub(crate) mul_16: [[u8; 16]; ORDER],
    /// Padded `PSHUFB` inverse table: `inv_16[x] = x^-1` for `x < ORDER`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) inv_16: [u8; 16],
    /// Discrete log base a primitive generator, with `0x80` sentinel at `0`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) log_16: [u8; 16],
    /// Powers of the primitive generator for `PSHUFB`:
    /// - For GF(4) (period 3): doubled over `0..6`.
    /// - For GF(8) (period 7): doubled over `0..14`, so `la + lb ∈ 0..=12`
    ///   indexes directly with no reduction.
    /// - For GF(16) (period 15): `g^0..=g^14` in `0..15`, `0` at `15`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) exp_16: [u8; 16],
    /// Inverse discrete log: `log_inv_16[x] = (period - log[x]) % period`,
    /// with `0x80` sentinel at `0`.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) log_inv_16: [u8; 16],
    /// For GF(4), flat 16-byte multiply table indexed by
    /// `(a & 3) | ((b & 3) << 2)`. Zeroed for larger orders.
    pub(crate) mul_flat_16: [u8; 16],
    /// For GF(4), flat 16-byte total division table indexed by
    /// `(a & 3) | ((b & 3) << 2)` (`x / 0 == 0`). Zeroed for larger orders.
    pub(crate) div_flat_16: [u8; 16],
}

impl<const ORDER: usize> SmallBinaryTables<ORDER> {
    /// Locate the smallest primitive generator of `F*` and return its powers
    /// `pow_g[0..period]`.
    #[allow(clippy::cast_possible_truncation)]
    const fn generator_powers(description: &BinaryDescription, one: u8) -> [u8; 16] {
        let period = ORDER - 1;
        let mut pow_g = [0u8; 16];
        let mut cand = 1usize;
        while cand < ORDER {
            let mut val = one;
            let mut is_gen = true;
            let mut step = 0usize;
            while step < period {
                pow_g[step] = val;
                if step > 0 && val == one {
                    is_gen = false;
                    break;
                }
                val = description.mul(val as u64, cand as u64) as u8;
                step += 1;
            }
            if is_gen && val == one {
                return pow_g;
            }
            cand += 1;
        }
        panic!("small binary field has no primitive generator");
    }

    /// Builds every table from `description` at compile time.
    ///
    /// # Panics
    /// Panics if `ORDER` is not 4, 8, or 16, if `description.degree()` does
    /// not match `ORDER`, or if no primitive generator exists in `1..ORDER`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) const fn build(description: &BinaryDescription) -> Self {
        assert!(
            ORDER == 4 || ORDER == 8 || ORDER == 16,
            "SmallBinaryTables supports only orders 4, 8, and 16"
        );
        let expected_order = 1usize << description.degree();
        assert!(
            expected_order == ORDER,
            "SmallBinaryTables order does not match descriptor degree"
        );
        let period = ORDER - 1;
        let mask = period as u8;
        let one = description.one() as u8;
        let pow_g = Self::generator_powers(description, one);

        let mut log_16 = [0x80u8; 16];
        let mut log_inv_16 = [0x80u8; 16];
        let mut exp_idx = 0usize;
        while exp_idx < period {
            let elem = pow_g[exp_idx] as usize;
            log_16[elem] = exp_idx as u8;
            log_inv_16[elem] = ((period - exp_idx) % period) as u8;
            exp_idx += 1;
        }

        let mut exp_16 = [0u8; 16];
        let exp_len = if ORDER == 16 { 15 } else { 2 * period };
        let mut idx = 0usize;
        while idx < exp_len {
            exp_16[idx] = pow_g[idx % period];
            idx += 1;
        }

        let mut mul = [[0u8; ORDER]; ORDER];
        let mut mul_16 = [[0u8; 16]; ORDER];
        let mut lhs = 1usize;
        while lhs < ORDER {
            let la = log_16[lhs] as usize;
            let mut rhs = 1usize;
            while rhs < ORDER {
                let lb = log_16[rhs] as usize;
                let prod = pow_g[(la + lb) % period];
                mul[lhs][rhs] = prod;
                mul_16[lhs][rhs] = prod;
                rhs += 1;
            }
            lhs += 1;
        }

        let mut square = [0u8; ORDER];
        let mut sqrt = [0u8; ORDER];
        let mut inv = [0u8; ORDER];
        let mut inv_16 = [0u8; 16];
        let mut elem = 0usize;
        while elem < ORDER {
            let sq = mul[elem][elem];
            square[elem] = sq;
            sqrt[sq as usize] = elem as u8;
            if elem != 0 {
                let lx = log_16[elem] as usize;
                let inverse = pow_g[(period - lx) % period];
                inv[elem] = inverse;
                inv_16[elem] = inverse;
            }
            elem += 1;
        }

        let mut mul_flat_16 = [0u8; 16];
        let mut div_flat_16 = [0u8; 16];
        if ORDER == 4 {
            let mut num = 0usize;
            while num < 4 {
                let mut den = 0usize;
                while den < 4 {
                    let flat_idx = num | (den << 2);
                    mul_flat_16[flat_idx] = mul[num][den];
                    div_flat_16[flat_idx] = mul[num][inv[den] as usize];
                    den += 1;
                }
                num += 1;
            }
        }

        Self {
            mask,
            one,
            mul,
            square,
            inv,
            sqrt,
            mul_16,
            inv_16,
            log_16,
            exp_16,
            log_inv_16,
            mul_flat_16,
            div_flat_16,
        }
    }
}

/// Promoted static table storage for any [`BinaryRepr<2>`] (GF(4)).
pub(crate) struct SmallTables2<R>(PhantomData<R>);

impl<R: BinaryRepr<2>> SmallTables2<R> {
    /// Static GF(4) lookup tables for representation `R`.
    pub(crate) const TABLES: &'static SmallBinaryTables<4> =
        &SmallBinaryTables::<4>::build(R::DESCRIPTION);
}

/// Promoted static table storage for any [`BinaryRepr<3>`] (GF(8)).
pub(crate) struct SmallTables3<R>(PhantomData<R>);

impl<R: BinaryRepr<3>> SmallTables3<R> {
    /// Static GF(8) lookup tables for representation `R`.
    pub(crate) const TABLES: &'static SmallBinaryTables<8> =
        &SmallBinaryTables::<8>::build(R::DESCRIPTION);
}

/// Promoted static table storage for any [`BinaryRepr<4>`] (GF(16)).
pub(crate) struct SmallTables4<R>(PhantomData<R>);

impl<R: BinaryRepr<4>> SmallTables4<R> {
    /// Static GF(16) lookup tables for representation `R`.
    pub(crate) const TABLES: &'static SmallBinaryTables<16> =
        &SmallBinaryTables::<16>::build(R::DESCRIPTION);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::binary::{Cantor, Normal, Polynomial};

    fn check_tables<const ORDER: usize>(
        name: &str,
        desc: &BinaryDescription,
        tables: &SmallBinaryTables<ORDER>,
    ) {
        let period = ORDER - 1;
        let one = u8::try_from(desc.one()).unwrap();
        assert_eq!(tables.mask, u8::try_from(period).unwrap(), "{name}: mask");
        assert_eq!(tables.one, one, "{name}: one");
        assert_eq!(tables.log_16[0], 0x80, "{name}: log[0]");
        assert_eq!(tables.log_inv_16[0], 0x80, "{name}: log_inv[0]");
        assert_eq!(tables.inv[0], 0, "{name}: inv[0]");
        assert_eq!(tables.inv_16[0], 0, "{name}: inv_16[0]");
        assert_eq!(tables.sqrt[0], 0, "{name}: sqrt[0]");
        for i in ORDER..16 {
            assert_eq!(tables.log_16[i], 0x80, "{name}: log padding {i}");
            assert_eq!(tables.log_inv_16[i], 0x80, "{name}: log_inv padding {i}");
            assert_eq!(tables.inv_16[i], 0, "{name}: inv_16 padding {i}");
        }

        // Verify exp_16 / log_16 / log_inv_16 round-trips and GF(16) reduction semantics.
        for a in 0..ORDER {
            let a_u8 = u8::try_from(a).unwrap();
            let want_inv = u8::try_from(desc.inv(a as u64)).unwrap();
            assert_eq!(tables.inv[a], want_inv, "{name}: inv[{a}]");
            assert_eq!(tables.inv_16[a], want_inv, "{name}: inv_16[{a}]");
            let want_sq = u8::try_from(desc.mul(a as u64, a as u64)).unwrap();
            assert_eq!(tables.square[a], want_sq, "{name}: square[{a}]");
            assert_eq!(
                tables.sqrt[want_sq as usize], a_u8,
                "{name}: sqrt[{want_sq}]"
            );
            for (j, &pad) in tables.mul_16[a].iter().enumerate().skip(ORDER) {
                assert_eq!(pad, 0, "{name}: mul_16 padding {a},{j}");
            }
            for b in 0..ORDER {
                let want_mul = u8::try_from(desc.mul(a as u64, b as u64)).unwrap();
                assert_eq!(tables.mul[a][b], want_mul, "{name}: mul[{a}][{b}]");
                assert_eq!(tables.mul_16[a][b], want_mul, "{name}: mul_16[{a}][{b}]");

                // Simulate adds_epu8 + optional GF(16) >14 reduction + pshufb(exp_16, s).
                let pshufb_exp = |idx: u8| -> u8 {
                    if idx & 0x80 != 0 {
                        0
                    } else {
                        tables.exp_16[(idx & 0x0F) as usize]
                    }
                };
                let mut sum_mul = tables.log_16[a].saturating_add(tables.log_16[b]);
                let mut sum_div = tables.log_16[a].saturating_add(tables.log_inv_16[b]);
                if ORDER == 16 {
                    if sum_mul.cast_signed() > 14 {
                        sum_mul = sum_mul.wrapping_sub(15);
                    }
                    if sum_div.cast_signed() > 14 {
                        sum_div = sum_div.wrapping_sub(15);
                    }
                }
                assert_eq!(
                    pshufb_exp(sum_mul),
                    want_mul,
                    "{name}: log/exp mul ({a}, {b})"
                );
                let want_div = if a == 0 || b == 0 {
                    0
                } else {
                    u8::try_from(desc.mul(a as u64, desc.inv(b as u64))).unwrap()
                };
                assert_eq!(
                    pshufb_exp(sum_div),
                    want_div,
                    "{name}: log/exp div ({a}, {b})"
                );
                if ORDER == 4 {
                    let flat = a | (b << 2);
                    assert_eq!(
                        tables.mul_flat_16[flat], want_mul,
                        "{name}: mul_flat {a},{b}"
                    );
                    assert_eq!(
                        tables.div_flat_16[flat], want_div,
                        "{name}: div_flat {a},{b}"
                    );
                }
            }
        }
    }

    #[test]
    fn small_binary_tables_match_descriptors_across_representations() {
        use crate::field::binary::binary_private::BinaryReprData;
        check_tables(
            "gf4 poly",
            <Polynomial<0x7> as BinaryReprData<2>>::DESCRIPTION,
            SmallTables2::<Polynomial<0x7>>::TABLES,
        );
        check_tables(
            "gf4 normal",
            <Normal<0x7, 2> as BinaryReprData<2>>::DESCRIPTION,
            SmallTables2::<Normal<0x7, 2>>::TABLES,
        );
        check_tables(
            "gf4 cantor",
            <Cantor<0x7, 2> as BinaryReprData<2>>::DESCRIPTION,
            SmallTables2::<Cantor<0x7, 2>>::TABLES,
        );
        check_tables(
            "gf8 poly 0xB",
            <Polynomial<0xB> as BinaryReprData<3>>::DESCRIPTION,
            SmallTables3::<Polynomial<0xB>>::TABLES,
        );
        check_tables(
            "gf8 poly 0xD",
            <Polynomial<0xD> as BinaryReprData<3>>::DESCRIPTION,
            SmallTables3::<Polynomial<0xD>>::TABLES,
        );
        check_tables(
            "gf16 poly 0x13",
            <Polynomial<0x13> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Polynomial<0x13>>::TABLES,
        );
        check_tables(
            "gf16 poly 0x19",
            <Polynomial<0x19> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Polynomial<0x19>>::TABLES,
        );
        check_tables(
            "gf16 normal",
            <Normal<0x13, 8> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Normal<0x13, 8>>::TABLES,
        );
        check_tables(
            "gf16 cantor",
            <Cantor<0x13, 8> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Cantor<0x13, 8>>::TABLES,
        );
    }

    fn check_runtime_build<const ORDER: usize>(
        name: &str,
        desc: &BinaryDescription,
        const_tables: &SmallBinaryTables<ORDER>,
    ) {
        let rt = SmallBinaryTables::<ORDER>::build(core::hint::black_box(desc));
        assert_eq!(rt.mask, const_tables.mask, "{name}: mask");
        assert_eq!(rt.one, const_tables.one, "{name}: one");
        assert_eq!(rt.mul, const_tables.mul, "{name}: mul");
        assert_eq!(rt.square, const_tables.square, "{name}: square");
        assert_eq!(rt.inv, const_tables.inv, "{name}: inv");
        assert_eq!(rt.sqrt, const_tables.sqrt, "{name}: sqrt");
        assert_eq!(rt.mul_16, const_tables.mul_16, "{name}: mul_16");
        assert_eq!(rt.inv_16, const_tables.inv_16, "{name}: inv_16");
        assert_eq!(rt.log_16, const_tables.log_16, "{name}: log_16");
        assert_eq!(rt.exp_16, const_tables.exp_16, "{name}: exp_16");
        assert_eq!(rt.log_inv_16, const_tables.log_inv_16, "{name}: log_inv_16");
        assert_eq!(
            rt.mul_flat_16, const_tables.mul_flat_16,
            "{name}: mul_flat_16"
        );
        assert_eq!(
            rt.div_flat_16, const_tables.div_flat_16,
            "{name}: div_flat_16"
        );
    }

    #[test]
    fn small_binary_tables_runtime_build_matches_const_tables() {
        use crate::field::binary::binary_private::BinaryReprData;
        check_runtime_build(
            "gf4 poly",
            <Polynomial<0x7> as BinaryReprData<2>>::DESCRIPTION,
            SmallTables2::<Polynomial<0x7>>::TABLES,
        );
        check_runtime_build(
            "gf4 normal",
            <Normal<0x7, 2> as BinaryReprData<2>>::DESCRIPTION,
            SmallTables2::<Normal<0x7, 2>>::TABLES,
        );
        check_runtime_build(
            "gf4 cantor",
            <Cantor<0x7, 2> as BinaryReprData<2>>::DESCRIPTION,
            SmallTables2::<Cantor<0x7, 2>>::TABLES,
        );
        check_runtime_build(
            "gf8 poly 0xB",
            <Polynomial<0xB> as BinaryReprData<3>>::DESCRIPTION,
            SmallTables3::<Polynomial<0xB>>::TABLES,
        );
        check_runtime_build(
            "gf16 poly 0x13",
            <Polynomial<0x13> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Polynomial<0x13>>::TABLES,
        );
        check_runtime_build(
            "gf16 normal",
            <Normal<0x13, 8> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Normal<0x13, 8>>::TABLES,
        );
        check_runtime_build(
            "gf16 cantor",
            <Cantor<0x13, 8> as BinaryReprData<4>>::DESCRIPTION,
            SmallTables4::<Cantor<0x13, 8>>::TABLES,
        );
    }
}
