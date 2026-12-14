//! Compile-time marker guarantees of the prepared-coefficient wrappers.
//!
//! [`ops::Coeff`] and the prepared collections store the field contract's
//! backend-ready coefficient form behind an opaque accessor. That form is
//! always plain data — raw words, broadcast tiles, or byte tables — so the
//! wrappers keep the marker traits they held before the dispatch cutover.

use core::marker::PhantomData;
use core::panic::{RefUnwindSafe, UnwindSafe};

use fgf::__private::{ComponentsStorage, DisplayKind, ExtensionSpec, PackedStorage};
use fgf::Elem;
use fgf::binary::{
    Aes8, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::{Extension, QuadMersenne31};
#[cfg(feature = "alloc")]
use fgf::ops;
use fgf::ops::Coeff;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf_core::descriptor::{Descriptor as CoreDesc, PrimePresentation, Storage as CoreStorage};
use fgf_core::fingerprint::fingerprint_extension;

fgf::field! {
    pub Normal8 = binary(0x11B, basis = normal(0x20));
    pub Cantor8 = binary(0x11B, basis = cantor(0x20));

    pub Prime3 = prime(3);
    pub Prime7 = prime(7);
    pub Prime251 = prime(251);
    pub Prime65521 = prime(65_521);
    pub Prime1e9p7 = prime(1_000_000_007);
    pub Prime4294967291 = prime(4_294_967_291);
    pub PrimeWide = prime(18_446_744_073_709_551_557);

    /// A custom component-storage spec over GF(7): `t^2 - 3`.
    pub CustomComponentsRow = extension(Prime7, [4, 0]);
    /// A custom packed spec over the AES byte field: `t^2 + t + 0x20`.
    pub CustomPackedRow = extension(Aes8, [0x20, 0x01], storage = packed);
}

type Gf16 = Rijndael16;
type Gf32 = Rijndael32;
type Gf64 = Rijndael64;

type FanPaar8Row = FanPaar8;
type FanPaar16Row = FanPaar16;
type FanPaar32Row = FanPaar32;
type FanPaar64Row = FanPaar64;

/// A component-storage spec whose spec type is `!Send` and `!Sync`.
///
/// The marker never reaches the row or its prepared word: `Extension` holds
/// the spec behind `PhantomData<fn() -> S>`, and the prepared component
/// array holds raw base words.
struct MarkerComponents(PhantomData<*const ()>);

const P7_DESC: CoreDesc = match CoreDesc::prime(&[7], 8, 1, PrimePresentation::Residue) {
    Ok(d) => d,
    Err(_) => panic!(),
};
const COMP_EXT_DESC: CoreDesc =
    match P7_DESC.append_extension_flat(2, &[4, 0], CoreStorage::Components) {
        Ok(d) => d,
        Err(_) => panic!(),
    };

impl ExtensionSpec<2> for MarkerComponents {
    type Base = Prime7;
    type Storage = ComponentsStorage;
    type Int = u8;
    const GROUP_ORDER: u8 = 48;
    const NAME: &'static str = "marker custom component GF(49)";
    const RELATION_WORDS: &'static [u64] = &[4, 0];
    const TWO_ADICITY: u32 = 4;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"marker custom component GF(49)",
        &COMP_EXT_DESC,
        2,
        2,
        CoreStorage::Components,
        4,
        None,
        None,
    );
}

type MarkerComponentsRow = Extension<MarkerComponents, 2>;

/// A packed-storage spec whose spec type is `!Send` and `!Sync`.
struct MarkerPacked(PhantomData<*const ()>);

const AES_DESC: CoreDesc = match CoreDesc::polynomial(8, 0x11B) {
    Ok(d) => d,
    Err(_) => panic!(),
};
const PACKED_EXT_DESC: CoreDesc = match AES_DESC.append_binary_extension_words(
    2,
    &[0x20, 0x01],
    CoreStorage::Packed { width: 16 },
) {
    Ok(d) => d,
    Err(_) => panic!(),
};

impl ExtensionSpec<2> for MarkerPacked {
    type Base = Aes8;
    type Storage = PackedStorage<u16>;
    type Int = u16;
    const GROUP_ORDER: u16 = 65535;
    const NAME: &'static str = "marker custom packed GF(2^16)";
    const RELATION_WORDS: &'static [u64] = &[0x20, 0x01];
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_extension(
        b"marker custom packed GF(2^16)",
        &PACKED_EXT_DESC,
        2,
        16,
        CoreStorage::Packed { width: 16 },
        0,
        None,
        None,
    );
}

type MarkerPackedRow = Extension<MarkerPacked, 2>;

/// One consumer per wrapper kind and field class.
const _: fn() = || {
    fn assert_markers<T: Send + Sync + Unpin + UnwindSafe + RefUnwindSafe>() {}

    macro_rules! assert_fields {
        ($($field:ty),+ $(,)?) => {$(
            assert_markers::<Coeff<$field>>();
        )+};
    }

    assert_fields!(
        Aes8,
        Rs8,
        Normal8,
        Cantor8,
        Gf16,
        Gf32,
        Gf64,
        FanPaar8Row,
        FanPaar16Row,
        FanPaar32Row,
        FanPaar64Row,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        Prime3,
        Prime251,
        Prime65521,
        Prime1e9p7,
        Prime4294967291,
        PrimeWide,
        CustomComponentsRow,
        CustomPackedRow,
        MarkerComponentsRow,
        MarkerPackedRow,
    );
};

#[cfg(feature = "alloc")]
const _: fn() = || {
    fn assert_markers<T: Send + Sync + Unpin + UnwindSafe + RefUnwindSafe>() {}

    macro_rules! assert_collections {
        ($($field:ty),+ $(,)?) => {$(
            assert_markers::<ops::CoeffVec<$field>>();
            assert_markers::<ops::CoeffMatrix<$field>>();
            assert_markers::<ops::CoeffRef<'static, $field>>();
            assert_markers::<ops::CoeffVecRef<'static, $field>>();
        )+};
    }

    assert_collections!(
        Aes8,
        Gf16,
        Gf64,
        Mersenne31,
        Goldilocks,
        QuadMersenne31,
        Prime251,
        Prime1e9p7,
        PrimeWide,
        CustomComponentsRow,
        CustomPackedRow,
        MarkerComponentsRow,
        MarkerPackedRow,
    );
};

#[test]
fn shipped_prepared_wrappers_keep_their_markers() {
    let coeff = Coeff::<Aes8>::new(Elem::<Aes8>::from_raw(0));
    assert_eq!(coeff.value().to_raw(), 0);
    let mcomp = Coeff::<MarkerComponentsRow>::new(Elem::<MarkerComponentsRow>::ONE);
    assert_eq!(mcomp.value(), Elem::<MarkerComponentsRow>::ONE);
    let mpack = Coeff::<MarkerPackedRow>::new(Elem::<MarkerPackedRow>::ONE);
    assert_eq!(mpack.value(), Elem::<MarkerPackedRow>::ONE);
}
