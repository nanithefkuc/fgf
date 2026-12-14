use crate::common::{TEST_LOCK, count_allocations};
use crate::noise;
use fgf::binary::{Aes8, BinaryField, Rijndael16};
use fgf::internals::kernel::tables::{ScaleTable, TowerCoeff, TowerTables};
use fgf::internals::kernel::x86_64::{self, Proof, gf8};
use fgf::internals::kernel::{X64V3GfniCryptoToken, proof};
use fgf::{Elem, FieldElem, ops};

fn v3_gfni_token() -> Option<X64V3GfniCryptoToken> {
    match proof() {
        #[cfg(feature = "simd512")]
        Proof::V4x(t) => Some(t.v3_gfni_crypto()),
        Proof::V3GfniCrypto(t) => Some(t),
        Proof::V3(_) | Proof::V2(_) | Proof::Scalar => None,
    }
}

fn prepare_gf8_for<F: BinaryField<Raw = u8>>(coeff: Elem<F>) -> gf8::Prepared {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    for i in 0..16u8 {
        lo[usize::from(i)] = (coeff * Elem::<F>::from_raw(i)).to_raw();
        hi[usize::from(i)] = (coeff * Elem::<F>::from_raw(i << 4)).to_raw();
    }
    let table: &'static ScaleTable = Box::leak(Box::new(ScaleTable {
        coeff: coeff.to_raw(),
        lo,
        hi,
    }));
    let mut cols = [0u8; 8];
    for (k, col) in cols.iter_mut().enumerate() {
        *col = (coeff * Elem::<F>::from_raw(1u8 << k)).to_raw();
    }
    let mut map = 0u64;
    for r in 0..8 {
        let mut row = 0u8;
        for (k, &col) in cols.iter().enumerate() {
            row |= ((col >> (7 - r)) & 1) << k;
        }
        map |= u64::from(row) << (8 * r);
    }
    gf8::Prepared::from_raw(table, map)
}

/// The token-proven `internals` wrappers replaced eager `format!`
/// validation with `format_args`; successful direct calls must stay
/// allocation-free, including many-source gather and overwrite-matrix
/// shapes. Tables, tokens, terms, and buffers are prepared before the
/// counting window; observable output is asserted outside it.
#[test]
fn proven_internals_gather_and_overwrite_allocate_nothing() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let Some(token) = v3_gfni_token() else {
        eprintln!("skipping: no AVX2+GFNI on this host");
        return;
    };

    const LEN: usize = 4096;
    const SOURCES: usize = 17;
    const NROWS: usize = 6;
    const TERMS: usize = 5;

    let sources: Vec<Vec<u8>> = (0..SOURCES)
        .map(|index| noise(LEN, 0x900 + index as u64))
        .collect();
    let srcs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let coeffs: Vec<Elem<Aes8>> = (0..SOURCES)
        .map(|index| Elem::<Aes8>::from_raw((index as u8).wrapping_mul(37).wrapping_add(2)))
        .collect();

    let prepared: Vec<gf8::Prepared> = coeffs.iter().map(|&c| prepare_gf8_for(c)).collect();
    let columns: Vec<Vec<Elem<Aes8>>> = (0..TERMS)
        .map(|term| {
            (0..NROWS)
                .map(|row| Elem::<Aes8>::from_raw(((term * 31 + row * 29) % 256) as u8))
                .collect()
        })
        .collect();
    let prepared_columns: Vec<Vec<gf8::Prepared>> = columns
        .iter()
        .map(|column| column.iter().map(|&c| prepare_gf8_for(c)).collect())
        .collect();
    let terms: Vec<(&[gf8::Prepared], &[u8])> = prepared_columns
        .iter()
        .zip(&srcs)
        .map(|(column, src)| (column.as_slice(), *src))
        .collect();
    let mut gather_dst = noise(LEN, 0xa40);
    let mut matrix_rows = noise(NROWS * LEN, 0xa50);

    // Warm dispatch and validation paths before counting, then reset so the
    // counted call folds into the original seed exactly once.
    x86_64::gf8::mul_add_gather_gfni::<true>(token, &mut gather_dst, &prepared, &srcs);
    x86_64::gf8::mul_into_matrix_gfni_with::<true, _>(
        token,
        &mut matrix_rows,
        LEN,
        NROWS,
        &terms[..],
    );
    gather_dst = noise(LEN, 0xa40);

    let gather_count = count_allocations(|| {
        x86_64::gf8::mul_add_gather_gfni::<true>(token, &mut gather_dst, &prepared, &srcs);
    });
    assert_eq!(gather_count, 0, "proven gather allocated");

    let matrix_count = count_allocations(|| {
        x86_64::gf8::mul_into_matrix_gfni_with::<true, _>(
            token,
            &mut matrix_rows,
            LEN,
            NROWS,
            &terms[..],
        );
    });
    assert_eq!(matrix_count, 0, "proven overwrite matrix allocated");

    let mut gather_want = noise(LEN, 0xa40);
    for (&coeff, &src) in coeffs.iter().zip(&srcs) {
        ops::mul_add::<Aes8>(&mut gather_want, coeff, src);
    }
    assert_eq!(gather_dst, gather_want, "proven gather output");

    let mut matrix_want = noise(NROWS * LEN, 0xa50);
    for row in 0..NROWS {
        let row_coeffs: Vec<Elem<Aes8>> = (0..TERMS)
            .map(|term| Elem::<Aes8>::from_raw(((term * 31 + row * 29) % 256) as u8))
            .collect();
        let target = &mut matrix_want[row * LEN..(row + 1) * LEN];
        target.fill(0);
        ops::mul_into_gather::<Aes8>(target, &row_coeffs, &srcs[..TERMS]);
    }
    assert_eq!(matrix_rows, matrix_want, "proven overwrite matrix output");

    // Packed-extension kernels: the GFNI broadcast coefficient and the
    // shuffle tables are built outside the window; the calls themselves must
    // not allocate.
    let tower_src = noise(512, 0xa60);
    let mut tower_dst = noise(512, 0xa61);
    let coeff = Elem::<Rijndael16>::from_raw(0xbeef);
    let tower_coeff = TowerCoeff::new(coeff);
    let tower_tables = TowerTables::new(coeff);
    x86_64::gf16::mul_add_gfni(token, &mut tower_dst, tower_coeff, &tower_src);
    let tower_count = count_allocations(|| {
        x86_64::gf16::mul_add_gfni(token, &mut tower_dst, tower_coeff, &tower_src);
    });
    assert_eq!(tower_count, 0, "proven gf16 mul_add allocated");
    let v3 = token.v3();
    x86_64::gf16::mul_add_avx2(v3, &mut tower_dst, &tower_tables, &tower_src);
    let tower_table_count = count_allocations(|| {
        x86_64::gf16::mul_add_avx2(v3, &mut tower_dst, &tower_tables, &tower_src);
    });
    assert_eq!(tower_table_count, 0, "proven gf16 table mul_add allocated");
}
