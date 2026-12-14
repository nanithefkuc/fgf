//! Scalar arithmetic and stable encodings across every supported field.
//!
//! Run with `just example field_arithmetic`, or add `--no-default-features`
//! to exercise the portable library without its allocation feature.

#![forbid(unsafe_code)]

use fgf::binary::{
    Aes8, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1, Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, HasGenerator, Nat, elem};

// Concrete arithmetic can also prepare constants at compile time.
const SCALE: Elem<Rijndael16> = elem!(Rijndael16, [0x08, 0x01]);
const PRODUCT: Elem<Rijndael16> = elem!(Rijndael16, [0x34, 0x12]).mul(SCALE);
const POWERED: Elem<Rijndael16> = SCALE.const_pow(Nat::from_u64(65_535));

fn main() {
    assert_eq!(PRODUCT.div(SCALE), Elem::<Rijndael16>::from_raw(0x1234));
    assert_eq!(POWERED, Elem::<Rijndael16>::ONE);

    // Identical raw bytes are not a conversion between different field bases.
    let aes = Elem::<Aes8>::from_raw(0x80) * Elem::<Aes8>::from_raw(2);
    let rs = Elem::<Rs8>::from_raw(0x80) * Elem::<Rs8>::from_raw(2);
    assert_eq!(aes.to_raw(), 0x1b);
    assert_eq!(rs.to_raw(), 0x1d);
    println!("0x80 * 2: AES basis = {aes}, Reed-Solomon basis = {rs}");

    // Gf1 has no byte-per-element encoding: its vector surface packs bits
    // rather than bytes.
    assert_eq!(Elem::<Gf1>::ONE + Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO);
    assert_eq!(Elem::<Gf1>::ONE * Elem::<Gf1>::ONE, Elem::<Gf1>::ONE);
    println!(
        "{}: 1 + 1 = 0, 1 * 1 = 1; vectors use fgf::ops::bits",
        Gf1::NAME
    );

    describe::<Aes8>();
    describe::<Rs8>();
    describe::<Rijndael16>();
    describe::<Rijndael32>();
    describe::<Rijndael64>();
    describe::<FanPaar8>();
    describe::<FanPaar16>();
    describe::<FanPaar32>();
    describe::<FanPaar64>();
    describe::<Mersenne31>();
    describe::<Goldilocks>();
    describe::<QuadMersenne31>();
}

fn describe<F: FieldBuffer + HasGenerator>() {
    let a = Elem::<F>::GENERATOR;
    let b = a.square();
    let product = a * b;
    assert_eq!(product / b, a);
    assert_eq!((a + b) - b, a);

    // Division is total in fgf, not evidence that zero has an inverse.
    // An algorithm requiring inversion must reject zero itself.
    assert!(!b.is_zero());
    assert_eq!(Elem::<F>::ZERO.inv(), Elem::<F>::ZERO);
    assert_eq!(a / Elem::<F>::ZERO, Elem::<F>::ZERO);

    // FieldBuffer::encode/decode work with slices; concrete elements also
    // have fixed-size to_bytes/from_bytes methods.
    let mut storage = [0u8; 8];
    let bytes = &mut storage[..F::BYTES];
    F::encode(bytes, product);
    assert_eq!(F::decode(bytes), product);
    println!(
        "{}: characteristic={}, order={}, width={} bytes, product={product:?}, encoding={bytes:02x?}",
        F::NAME,
        F::CHARACTERISTIC,
        F::ORDER,
        F::BYTES,
    );
}
