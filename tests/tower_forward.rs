//! Forward layout fixtures for every shipped tower degree.
//!
//! Records the raw words of `ONE`, the generator, base inclusions, the
//! indeterminate, and fixed products of every shipped quadratic binary
//! extension row, in the unified low-component-first packing.

use fgf::binary::{
    AES, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Polynomial, Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::Extension;
use fgf::{Elem, FiniteField};

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
type FanPaar8Field = FiniteField<2, 8, Extension<FanPaar8, 2>>;
type FanPaar16Field = FiniteField<2, 16, Extension<FanPaar16, 2>>;
type FanPaar32Field = FiniteField<2, 32, Extension<FanPaar32, 2>>;
type FanPaar64Field = FiniteField<2, 64, Extension<FanPaar64, 2>>;
type Aes8 = FiniteField<2, 8, Polynomial<AES>>;

/// Pins one shipped tower's raw layout: `one`/`gen` raw words, `ind` the
/// indeterminate, the low-component `incl` inclusions lifted through `$base`,
/// and the fixed `prod` products.
#[rustfmt::skip]
macro_rules! tower {
    ($name:ident, $field:ty, $base:ty, $one:expr, $gen:expr, $ind:expr, $incl:expr, $prod:expr) => {
        #[test]
        fn $name() {
            assert_eq!(Elem::<$field>::ONE.to_raw(), $one);
            assert_eq!(Elem::<$field>::GENERATOR.to_raw(), $gen);
            for (b, expect) in $incl {
                let lifted = Elem::<$field>::from_components([Elem::<$base>::from_raw(b), Elem::<$base>::ZERO]);
                assert_eq!(lifted.to_raw(), expect);
            }
            assert_eq!(Elem::<$field>::from_components([Elem::<$base>::ZERO, Elem::<$base>::ONE]).to_raw(), $ind);
            for (x, y, expect) in $prod {
                assert_eq!(Elem::<$field>::from_raw(x).mul(Elem::<$field>::from_raw(y)).to_raw(), expect, "{x:?} * {y:?}");
            }
        }
    };
}

#[rustfmt::skip]
tower!(gf16_forward_layout, Gf16, Aes8, 0x0001, 0x0108, 0x0100,
    [(0x00u8, 0x0000u16), (0x01, 0x0001), (0x53, 0x0053), (0xFF, 0x00FF)],
    [(0x0000u16, 0x0000u16, 0x0000u16), (0x0001, 0x0001, 0x0001), (0x3400, 0x1200, 0x05a0), (0x0012, 0x0034, 0x0005), (0x1234, 0x5678, 0xf029), (0xFFFF, 0x0108, 0xb96b)]);

#[rustfmt::skip]
tower!(gf32_forward_layout, Gf32, Gf16, 0x00000001, 0x00010002, 0x00010000,
    [(0x0000u16, 0x00000000u32), (0x0001, 0x00000001), (0x1234, 0x00001234), (0xFFFF, 0x0000FFFF)],
    [(0x00000000u32, 0x00000000u32, 0x00000000u32), (0x00000001, 0x00000001, 0x00000001), (0x34000000, 0x12000000, 0x05a067c7), (0x00000012, 0x00000034, 0x00000005), (0x12345678, 0x9abcdef0, 0xa0943a44), (0xFFFFFFFF, 0x00010002, 0xe5e5e5e0)]);

#[rustfmt::skip]
tower!(gf64_forward_layout, Gf64, Gf32, 0x0000000000000001, 0x0000000100000004, 0x0000000100000000,
    [(0x00000000u32, 0x0000000000000000u64), (0x00000001, 0x0000000000000001), (0xdeadbeef, 0x00000000deadbeef), (0xFFFFFFFF, 0x00000000ffffffff)],
    [(0x0000000000000000u64, 0x0000000000000000u64, 0x0000000000000000u64), (0x0000000000000001, 0x0000000000000001, 0x0000000000000001), (0x3400000000000000, 0x1200000000000000, 0x05a067c7a0a9c76e), (0x0000000000000012, 0x0000000000000034, 0x0000000000000005), (0x123456789abcdef0, 0x0fedcba987654321, 0x5cf6fa64e25bfd80), (0xFFFFFFFFFFFFFFFF, 0x0000000100000004, 0xd1d1d1d1d1d171d1)]);

#[test]
fn fan_paar8_forward_layout() {
    assert_eq!(Elem::<FanPaar8Field>::ONE.to_raw(), 0x01);
    assert_eq!(Elem::<FanPaar8Field>::GENERATOR.to_raw(), 0x2d);
    // Indeterminate of the byte tower.
    assert_eq!(Elem::<FanPaar8Field>::from_raw(0x10).to_raw(), 0x10);
    for (x, y, expect) in [
        (0x00u8, 0x00u8, 0x00u8),
        (0x01, 0x01, 0x01),
        (0x1b, 0xa8, 0x09),
        (0x09, 0x2d, 0xec),
        (0xFF, 0x2d, 0x1c),
    ] {
        assert_eq!(
            Elem::<FanPaar8Field>::from_raw(x)
                .mul(Elem::<FanPaar8Field>::from_raw(y))
                .to_raw(),
            expect,
            "{x:02x} * {y:02x}"
        );
    }
}

#[rustfmt::skip]
tower!(fan_paar16_forward_layout, FanPaar16Field, FanPaar8Field, 0x0001, 0xe2de, 0x0100,
    [(0x00u8, 0x0000u16), (0x01, 0x0001), (0x1b, 0x001b), (0xFF, 0x00FF)],
    [(0x0000u16, 0x0000u16, 0x0000u16), (0x0001, 0x0001, 0x0001), (0x3400, 0x1200, 0x199b), (0x0012, 0x0034, 0x009b), (0x48a8, 0xf8a4, 0x3656), (0xFFFF, 0xe2de, 0xa6ac)]);

#[rustfmt::skip]
tower!(fan_paar32_forward_layout, FanPaar32Field, FanPaar16Field, 0x00000001, 0x03e21cea, 0x00010000,
    [(0x0000u16, 0x00000000u32), (0x0001, 0x00000001), (0x48a8, 0x000048a8), (0xFFFF, 0x0000FFFF)],
    [(0x00000000u32, 0x00000000u32, 0x00000000u32), (0x00000001, 0x00000001, 0x00000001), (0x34000000, 0x12000000, 0x4a19199b), (0x00000012, 0x00000034, 0x0000009b), (0x12345678, 0x9abcdef0, 0x9f77a270), (0xFFFFFFFF, 0x03e21cea, 0x9698865e)]);

#[rustfmt::skip]
tower!(fan_paar64_forward_layout, FanPaar64Field, FanPaar32Field, 0x0000000000000001, 0x070f870dcd9c1d88, 0x0000000100000000,
    [(0x00000000u32, 0x0000000000000000u64), (0x00000001, 0x0000000000000001), (0x12345678, 0x0000000012345678), (0xFFFFFFFF, 0x00000000ffffffff)],
    [(0x0000000000000000u64, 0x0000000000000000u64, 0x0000000000000000u64), (0x0000000000000001, 0x0000000000000001, 0x0000000000000001), (0xc84d619110831cef, 0x000000000000a14f, 0x3565086d6b9ef595), (0xFFFFFFFFFFFFFFFF, 0x070f870dcd9c1d88, 0x80076b4104dc0875)]);
