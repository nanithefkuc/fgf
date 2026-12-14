//! Arbitrary-degree extension family `extension::Extension<S, D>` and [`ExtensionField`] trait.
//!
//! Supports:
//! - [`ComponentsStorage`]: `Field::Raw = [B::Raw; D]`,
//!   constant term first, with LSB-first bit-packed `FieldBuffer` encoding in the
//!   narrowest `1/2/4/8`-byte word (`u8`/`u16`/`u32`/`u64` byte width; or
//!   `D.div_ceil(8)` above 64) when `Base = binary::Gf1`;
//! - [`PackedStorage`]: narrowest masked little-endian binary word
//!   (`u8`, `u16`, `u32`, `u64`) for binary extensions of total degree `2..=64`.
//!
//! All arithmetic is variable-time and unsuitable for secret data.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

use crate::__private::{
    ComponentsStorage, DescNode, Descriptor, DisplayKind, ElemLiteral, ExtensionSpec,
    ExtensionStorage, FieldDesc, GeneratorSpec, IntMetaProbe, MAX_DEGREE, MAX_ORDER_LIMBS,
    MAX_PRIME_LIMBS, PackedStorage, Sealed, StorageKind, TwoAdicRootSpec, compute_power_limbs,
    fingerprint_extension, limb_bit_len, limb_cmp, limb_mul_checked, limb_sub_one,
    limb_trailing_zeros, narrowest_int_bit_capacity, nat_cmp_limbs, norm_len, seal,
};
use crate::binary::{FanPaar8, Gf1};
use crate::field::binary_family::{BinaryField, apply_basis_u8, gf2_poly_inv_mod, low_mask};
use crate::field::{
    Elem, Field, FieldBuffer, FieldElem, FieldOps, HasGenerator, HasGeneratorRaw, HasTwoAdicRoot,
    HasTwoAdicRootRaw, RangeError, Validate, fmt_binary_word,
};
use crate::int::Nat;
use crate::kernel::tables::{AES_BANK, AES_POLY, RIJNDAEL16_B, fp_scale_table_entry};
use zlimb::limb::{adc, sbb};

/// A nominal algebraic field extension of relative degree `D >= 2` over a base
/// field, parameterized by specification `S`.
///
/// Arithmetic is variable-time and unsuitable for secret data.
pub struct Extension<S, const D: usize>(PhantomData<fn() -> S>);

impl<S, const D: usize> Clone for Extension<S, D> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, const D: usize> Copy for Extension<S, D> {}
impl<S, const D: usize> Default for Extension<S, D> {
    #[inline]
    fn default() -> Self {
        Self(PhantomData)
    }
}
impl<S, const D: usize> PartialEq for Extension<S, D> {
    #[inline]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl<S, const D: usize> Eq for Extension<S, D> {}
impl<S, const D: usize> PartialOrd for Extension<S, D> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<S, const D: usize> Ord for Extension<S, D> {
    #[inline]
    fn cmp(&self, _: &Self) -> Ordering {
        Ordering::Equal
    }
}
impl<S, const D: usize> Hash for Extension<S, D> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::any::type_name::<Self>().hash(state);
    }
}
impl<S, const D: usize> fmt::Debug for Extension<S, D> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(core::any::type_name::<Self>())
    }
}

impl<S, const D: usize> seal::Sealed for Extension<S, D> {}
impl<S, const D: usize> Sealed for Extension<S, D> {}

impl<S, const D: usize> BinaryField for Extension<S, D>
where
    S: ExtensionSpec<D>,
    S::Base: BinaryField,
{
}

/// Sealed trait exposing the base field and component decomposition of an
/// [`Extension<S, D>`].
#[allow(private_bounds)]
pub trait ExtensionField<const D: usize>: Field + Sealed {
    /// Underlying base field extended by degree `D`.
    type Base: Field<Prime = Self::Prime>;

    /// Constructs an extension element from `D` base components, constant term first.
    #[must_use]
    fn from_components(components: [Elem<Self::Base>; D]) -> Elem<Self>;

    /// Decomposes an extension element into `D` base components, constant term first.
    #[must_use]
    fn to_components(value: Elem<Self>) -> [Elem<Self::Base>; D];
}

/// Narrowest primitive unsigned word width in bytes (`1/2/4/8`) covering `bits`,
/// falling back to `bits.div_ceil(8)` above 64.
#[inline]
#[must_use]
const fn narrowest_word_bytes(bits: usize) -> usize {
    if bits <= 8 {
        1
    } else if bits <= 16 {
        2
    } else if bits <= 32 {
        4
    } else if bits <= 64 {
        8
    } else {
        bits.div_ceil(8)
    }
}

impl<B: Field, const D: usize> ExtensionStorage<B, D> for ComponentsStorage {
    type Raw = [B::Raw; D];
    type Storage = [Elem<B>; D];

    const KIND: StorageKind = StorageKind::Components;
    const PACKED_BITS: u16 = 0;

    const BUFFER_BYTES: usize = match B::BUFFER_BYTES_OPT {
        None => narrowest_word_bytes(D),
        Some(b) => D * b,
    };

    #[allow(clippy::cast_possible_truncation)]
    const BUFFER_STORAGE_BITS: u32 = match B::BUFFER_STORAGE_BITS_OPT {
        None => D as u32,
        Some(bits) => (D as u32) * bits,
    };

    const ZERO_STORAGE: Self::Storage = [Elem::from_internal(B::ZERO_STORAGE); D];

    const ONE_STORAGE: Self::Storage = {
        let mut arr = [Elem::from_internal(B::ZERO_STORAGE); D];
        if D > 0 {
            arr[0] = Elem::from_internal(B::ONE_STORAGE);
        }
        arr
    };

    #[inline]
    fn from_raw(raw: Self::Raw) -> Self::Storage {
        raw.map(<Elem<B> as FieldElem>::from_raw)
    }

    #[inline]
    fn to_raw(storage: Self::Storage) -> Self::Raw {
        storage.map(<Elem<B> as FieldElem>::to_raw)
    }

    #[inline]
    fn decode_bytes(bytes: &[u8]) -> Self::Storage {
        if let Some(base_bytes) = const { B::BUFFER_BYTES_OPT } {
            let mut out = [Elem::from_internal(B::ZERO_STORAGE); D];
            for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(base_bytes)) {
                *slot = B::decode_elem_bytes(chunk);
            }
            out
        } else {
            // `Base = binary::Gf1`: LSB-first bit-packed narrowest-word lanes (`BYTES = narrowest_word_bytes(D)`).
            let mut out = [Elem::from_internal(B::ZERO_STORAGE); D];
            for (i, slot) in out.iter_mut().enumerate() {
                let bit = (bytes[i / 8] >> (i % 8)) & 1;
                *slot = B::elem_from_u64_words(&[u64::from(bit)]);
            }
            out
        }
    }

    #[inline]
    fn encode_bytes(bytes: &mut [u8], storage: Self::Storage) {
        if let Some(base_bytes) = const { B::BUFFER_BYTES_OPT } {
            for (chunk, elem) in bytes.chunks_exact_mut(base_bytes).zip(storage) {
                B::encode_elem_bytes(chunk, elem);
            }
        } else {
            // `Base = binary::Gf1`: encode LSB-first, zeroing unused high bits and padding bytes.
            bytes.fill(0);
            let mut word = [0u64; 1];
            for (i, elem) in storage.into_iter().enumerate() {
                B::elem_to_u64_words(elem, &mut word);
                if (word[0] & 1) != 0 {
                    bytes[i / 8] |= 1u8 << (i % 8);
                }
            }
        }
    }

    #[inline]
    fn cmp_index_order(a: &Self::Storage, b: &Self::Storage) -> Ordering {
        let mut i = D;
        while i > 0 {
            i -= 1;
            match a[i].cmp(&b[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    #[inline]
    fn to_components(storage: Self::Storage) -> [Elem<B>; D] {
        storage
    }

    #[inline]
    fn from_components(components: [Elem<B>; D]) -> Self::Storage {
        components
    }

    #[inline]
    fn eq_stor(a: &Self::Storage, b: &Self::Storage) -> bool {
        a == b
    }

    #[inline]
    fn hash_stor<H: Hasher>(s: &Self::Storage, state: &mut H) {
        s.hash(state);
    }

    fn fmt_debug_stor(name: &str, s: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{name}(")?;
        Self::fmt_display_stor(s, 0, DisplayKind::Standard, f)?;
        f.write_str(")")
    }

    fn fmt_display_stor(
        s: &Self::Storage,
        _total_degree: u32,
        _display_kind: DisplayKind,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str("[")?;
        for (i, comp) in s.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt::Display::fmt(comp, f)?;
        }
        f.write_str("]")
    }
}

macro_rules! impl_packed_ext_storage {
    ($w:ty, $bits:literal, $bytes:literal) => {
        impl<B: BinaryField, const D: usize> ExtensionStorage<B, D> for PackedStorage<$w> {
            type Raw = $w;
            type Storage = $w;

            const KIND: StorageKind = StorageKind::Packed;
            const PACKED_BITS: u16 = $bits;
            const BUFFER_BYTES: usize = $bytes;
            #[allow(clippy::cast_possible_truncation)]
            const BUFFER_STORAGE_BITS: u32 = B::DEGREE * (D as u32);
            const ZERO_STORAGE: Self::Storage = 0;

            #[allow(clippy::cast_possible_truncation)]
            const ONE_STORAGE: Self::Storage = descriptor_word_one(&B::DESC) as $w;

            #[inline]
            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            fn from_raw(raw: Self::Raw) -> Self::Storage {
                let total_deg = B::DEGREE * (D as u32);
                ((raw as u64) & low_mask(total_deg)) as $w
            }

            #[inline]
            fn to_raw(storage: Self::Storage) -> Self::Raw {
                storage
            }

            #[inline]
            fn decode_bytes(bytes: &[u8]) -> Self::Storage {
                <Self as ExtensionStorage<B, D>>::from_raw(<$w>::from_le_bytes(
                    bytes.try_into().unwrap(),
                ))
            }

            #[inline]
            fn encode_bytes(bytes: &mut [u8], storage: Self::Storage) {
                bytes.copy_from_slice(&storage.to_le_bytes());
            }

            #[inline]
            fn cmp_index_order(a: &Self::Storage, b: &Self::Storage) -> Ordering {
                a.cmp(b)
            }

            #[inline]
            #[allow(clippy::cast_lossless)]
            fn to_components(storage: Self::Storage) -> [Elem<B>; D] {
                let bd = B::DEGREE;
                let mask = low_mask(bd);
                let w = storage as u64;
                let mut out = [Elem::from_internal(B::ZERO_STORAGE); D];
                for (i, slot) in out.iter_mut().enumerate() {
                    #[allow(clippy::cast_possible_truncation)]
                    let word = (w >> ((i as u32) * bd)) & mask;
                    *slot = B::elem_from_u64_words(&[word]);
                }
                out
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn from_components(components: [Elem<B>; D]) -> Self::Storage {
                let bd = B::DEGREE;
                let mask = low_mask(bd);
                let mut acc = 0u64;
                let mut tmp = [0u64; 1];
                for (i, elem) in components.into_iter().enumerate() {
                    B::elem_to_u64_words(elem, &mut tmp);
                    acc |= (tmp[0] & mask) << ((i as u32) * bd);
                }
                acc as $w
            }

            #[inline]
            fn eq_stor(a: &Self::Storage, b: &Self::Storage) -> bool {
                *a == *b
            }

            #[inline]
            fn hash_stor<H: Hasher>(s: &Self::Storage, state: &mut H) {
                s.hash(state);
            }

            fn fmt_debug_stor(
                name: &str,
                s: &Self::Storage,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                write!(f, "{name}({s:#x})")
            }

            #[allow(clippy::cast_lossless)]
            fn fmt_display_stor(
                s: &Self::Storage,
                total_degree: u32,
                display_kind: DisplayKind,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                fmt_binary_word(*s as u64, total_degree, $bytes, display_kind, f)
            }
        }
    };
}

impl_packed_ext_storage!(u8, 8, 1);
impl_packed_ext_storage!(u16, 16, 2);
impl_packed_ext_storage!(u32, 32, 4);
impl_packed_ext_storage!(u64, 64, 8);

const fn descriptor_word_one(desc: &Descriptor) -> u64 {
    descriptor_word_one_at(desc, desc.root)
}

const fn descriptor_word_one_at(desc: &Descriptor, index: u8) -> u64 {
    match desc.nodes[index as usize] {
        DescNode::Basis { from_base, .. } => apply_basis_u8(from_base, 1) as u64,
        DescNode::Extension {
            base,
            characteristic_is_two: true,
            ..
        } => descriptor_word_one_at(desc, base),
        _ => 1,
    }
}

// ---------------------------------------------------------------------------
// Structural fast-path classification & table-backed binary tower arithmetic
// ---------------------------------------------------------------------------

/// Structural fast-path classification for packed binary tower extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtScalarFast {
    None,
    FanPaar8,
    FanPaar16,
    FanPaar32,
    FanPaar64,
    Rijndael16,
    Rijndael32,
    Rijndael64,
}

const fn is_fan_paar_node(desc: &Descriptor, index: u8, expected_deg: u8) -> bool {
    match (expected_deg, desc.nodes[index as usize]) {
        (1, DescNode::Gf1) => true,
        (
            2 | 4 | 8 | 16 | 32 | 64,
            DescNode::Extension {
                base,
                relative_degree: 2,
                total_degree,
                characteristic_is_two: true,
                base_degree,
                coefficients,
                ..
            },
        ) => {
            let half = expected_deg / 2;
            total_degree == expected_deg
                && base_degree == half
                && coefficients[0] == 1
                && coefficients[1] == (1u64 << (base_degree / 2))
                && is_fan_paar_node(desc, base, half)
        }
        _ => false,
    }
}

const fn is_rijndael_node(desc: &Descriptor, index: u8, expected_deg: u8) -> bool {
    match (expected_deg, desc.nodes[index as usize]) {
        (8, DescNode::Polynomial { degree: 8, poly }) => poly == AES_POLY,
        (
            16 | 32 | 64,
            DescNode::Extension {
                base,
                relative_degree: 2,
                total_degree,
                characteristic_is_two: true,
                base_degree,
                coefficients,
                ..
            },
        ) => {
            let half = expected_deg / 2;
            total_degree == expected_deg
                && base_degree == half
                && coefficients[0] == (0x20u64 << (base_degree - 8))
                && coefficients[1] == 1
                && is_rijndael_node(desc, base, half)
        }
        _ => false,
    }
}

const fn classify_scalar_fast(desc: &Descriptor) -> ExtScalarFast {
    let DescNode::Extension {
        total_degree,
        storage_kind: StorageKind::Packed,
        ..
    } = desc.nodes[desc.root as usize]
    else {
        return ExtScalarFast::None;
    };
    match total_degree {
        8 if is_fan_paar_node(desc, desc.root, 8) => ExtScalarFast::FanPaar8,
        16 if is_fan_paar_node(desc, desc.root, 16) => ExtScalarFast::FanPaar16,
        32 if is_fan_paar_node(desc, desc.root, 32) => ExtScalarFast::FanPaar32,
        64 if is_fan_paar_node(desc, desc.root, 64) => ExtScalarFast::FanPaar64,
        16 if is_rijndael_node(desc, desc.root, 16) => ExtScalarFast::Rijndael16,
        32 if is_rijndael_node(desc, desc.root, 32) => ExtScalarFast::Rijndael32,
        64 if is_rijndael_node(desc, desc.root, 64) => ExtScalarFast::Rijndael64,
        _ => ExtScalarFast::None,
    }
}

static AES8_INV_TABLE: [u8; 256] = {
    let mut out = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        {
            out[i] = gf2_poly_inv_mod(i as u64, AES_POLY) as u8;
        }
        i += 1;
    }
    out
};

static FP8_INV_TABLE: [u8; 256] = {
    let mut out = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        {
            out[i] = Elem::<FanPaar8>::from_raw(i as u8).inv().to_raw();
        }
        i += 1;
    }
    out
};

#[inline]
fn packed_storage_to_u64<S: ExtensionSpec<D>, const D: usize>(
    storage: <S::Storage as ExtensionStorage<S::Base, D>>::Storage,
) -> u64 {
    let mut buf = [0u8; 8];
    let n = <S::Storage as ExtensionStorage<S::Base, D>>::BUFFER_BYTES;
    <S::Storage as ExtensionStorage<S::Base, D>>::encode_bytes(&mut buf[..n], storage);
    u64::from_le_bytes(buf)
}

#[inline]
fn packed_storage_from_u64<S: ExtensionSpec<D>, const D: usize>(
    word: u64,
) -> <S::Storage as ExtensionStorage<S::Base, D>>::Storage {
    let buf = word.to_le_bytes();
    let n = <S::Storage as ExtensionStorage<S::Base, D>>::BUFFER_BYTES;
    <S::Storage as ExtensionStorage<S::Base, D>>::decode_bytes(&buf[..n])
}

#[inline]
fn aes8_mul_fast(a: u8, b: u8) -> u8 {
    let t = &AES_BANK[usize::from(a)];
    t.lo[usize::from(b & 0x0F)] ^ t.hi[usize::from(b >> 4)]
}

#[inline]
fn aes8_inv_fast(a: u8) -> u8 {
    AES8_INV_TABLE[usize::from(a)]
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij16_mul_c0_fast(x: u16) -> u16 {
    let x0 = x as u8;
    let x1 = (x >> 8) as u8;
    let p11 = aes8_mul_fast(RIJNDAEL16_B, x1);
    let lo = aes8_mul_fast(RIJNDAEL16_B, p11);
    let hi = aes8_mul_fast(RIJNDAEL16_B, x0 ^ x1);
    u16::from(lo) | (u16::from(hi) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij16_mul_fast(a: u16, b: u16) -> u16 {
    let a0 = a as u8;
    let a1 = (a >> 8) as u8;
    let b0 = b as u8;
    let b1 = (b >> 8) as u8;
    let p00 = aes8_mul_fast(a0, b0);
    let p11 = aes8_mul_fast(a1, b1);
    let ps = aes8_mul_fast(a0 ^ a1, b0 ^ b1);
    let lo = p00 ^ aes8_mul_fast(RIJNDAEL16_B, p11);
    let hi = ps ^ p00;
    u16::from(lo) | (u16::from(hi) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij16_inv_fast(a: u16) -> u16 {
    if a == 0 {
        return 0;
    }
    let a0 = a as u8;
    let a1 = (a >> 8) as u8;
    let a0_plus_a1 = a0 ^ a1;
    let a1_sq = aes8_mul_fast(a1, a1);
    let norm = aes8_mul_fast(a0, a0_plus_a1) ^ aes8_mul_fast(RIJNDAEL16_B, a1_sq);
    let inv_norm = aes8_inv_fast(norm);
    let lo = aes8_mul_fast(a0_plus_a1, inv_norm);
    let hi = aes8_mul_fast(a1, inv_norm);
    u16::from(lo) | (u16::from(hi) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij32_mul_c0_fast(x: u32) -> u32 {
    let x0 = x as u16;
    let x1 = (x >> 16) as u16;
    let p11 = rij16_mul_c0_fast(x1);
    let lo = rij16_mul_c0_fast(p11);
    let hi = rij16_mul_c0_fast(x0 ^ x1);
    u32::from(lo) | (u32::from(hi) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij32_mul_fast(a: u32, b: u32) -> u32 {
    let a0 = a as u16;
    let a1 = (a >> 16) as u16;
    let b0 = b as u16;
    let b1 = (b >> 16) as u16;
    let p00 = rij16_mul_fast(a0, b0);
    let p11 = rij16_mul_fast(a1, b1);
    let ps = rij16_mul_fast(a0 ^ a1, b0 ^ b1);
    let lo = p00 ^ rij16_mul_c0_fast(p11);
    let hi = ps ^ p00;
    u32::from(lo) | (u32::from(hi) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij32_inv_fast(a: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let a0 = a as u16;
    let a1 = (a >> 16) as u16;
    let a0_plus_a1 = a0 ^ a1;
    let a1_sq = rij16_mul_fast(a1, a1);
    let norm = rij16_mul_fast(a0, a0_plus_a1) ^ rij16_mul_c0_fast(a1_sq);
    let inv_norm = rij16_inv_fast(norm);
    let lo = rij16_mul_fast(a0_plus_a1, inv_norm);
    let hi = rij16_mul_fast(a1, inv_norm);
    u32::from(lo) | (u32::from(hi) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij64_mul_fast(a: u64, b: u64) -> u64 {
    let a0 = a as u32;
    let a1 = (a >> 32) as u32;
    let b0 = b as u32;
    let b1 = (b >> 32) as u32;
    let p00 = rij32_mul_fast(a0, b0);
    let p11 = rij32_mul_fast(a1, b1);
    let ps = rij32_mul_fast(a0 ^ a1, b0 ^ b1);
    let lo = p00 ^ rij32_mul_c0_fast(p11);
    let hi = ps ^ p00;
    u64::from(lo) | (u64::from(hi) << 32)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rij64_inv_fast(a: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    let a0 = a as u32;
    let a1 = (a >> 32) as u32;
    let a0_plus_a1 = a0 ^ a1;
    let a1_sq = rij32_mul_fast(a1, a1);
    let norm = rij32_mul_fast(a0, a0_plus_a1) ^ rij32_mul_c0_fast(a1_sq);
    let inv_norm = rij32_inv_fast(norm);
    let lo = rij32_mul_fast(a0_plus_a1, inv_norm);
    let hi = rij32_mul_fast(a1, inv_norm);
    u64::from(lo) | (u64::from(hi) << 32)
}

#[inline]
fn fp8_mul_fast(a: u8, b: u8) -> u8 {
    let t = fp_scale_table_entry(a);
    t.lo[usize::from(b & 0x0F)] ^ t.hi[usize::from(b >> 4)]
}

#[inline]
fn fp8_inv_fast(a: u8) -> u8 {
    FP8_INV_TABLE[usize::from(a)]
}

#[inline]
fn fp8_mul_alpha_fast(a: u8) -> u8 {
    fp8_mul_fast(0x10, a)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp16_mul_alpha_fast(a: u16) -> u16 {
    let a0 = a as u8;
    let a1 = (a >> 8) as u8;
    let lo = a1;
    let hi = a0 ^ fp8_mul_alpha_fast(a1);
    u16::from(lo) | (u16::from(hi) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp32_mul_alpha_fast(a: u32) -> u32 {
    let a0 = a as u16;
    let a1 = (a >> 16) as u16;
    let lo = a1;
    let hi = a0 ^ fp16_mul_alpha_fast(a1);
    u32::from(lo) | (u32::from(hi) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp16_mul_fast(a: u16, b: u16) -> u16 {
    let a0 = a as u8;
    let a1 = (a >> 8) as u8;
    let b0 = b as u8;
    let b1 = (b >> 8) as u8;
    let p00 = fp8_mul_fast(a0, b0);
    let p11 = fp8_mul_fast(a1, b1);
    let ps = fp8_mul_fast(a0 ^ a1, b0 ^ b1);
    let mid = ps ^ p00 ^ p11;
    let lo = p00 ^ p11;
    let hi = mid ^ fp8_mul_alpha_fast(p11);
    u16::from(lo) | (u16::from(hi) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp16_inv_fast(a: u16) -> u16 {
    if a == 0 {
        return 0;
    }
    let a0 = a as u8;
    let a1 = (a >> 8) as u8;
    let conj0 = a0 ^ fp8_mul_alpha_fast(a1);
    let a1_sq = fp8_mul_fast(a1, a1);
    let norm = fp8_mul_fast(a0, conj0) ^ a1_sq;
    let inv_norm = fp8_inv_fast(norm);
    let lo = fp8_mul_fast(conj0, inv_norm);
    let hi = fp8_mul_fast(a1, inv_norm);
    u16::from(lo) | (u16::from(hi) << 8)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp32_mul_fast(a: u32, b: u32) -> u32 {
    let a0 = a as u16;
    let a1 = (a >> 16) as u16;
    let b0 = b as u16;
    let b1 = (b >> 16) as u16;
    let p00 = fp16_mul_fast(a0, b0);
    let p11 = fp16_mul_fast(a1, b1);
    let ps = fp16_mul_fast(a0 ^ a1, b0 ^ b1);
    let mid = ps ^ p00 ^ p11;
    let lo = p00 ^ p11;
    let hi = mid ^ fp16_mul_alpha_fast(p11);
    u32::from(lo) | (u32::from(hi) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp32_inv_fast(a: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let a0 = a as u16;
    let a1 = (a >> 16) as u16;
    let conj0 = a0 ^ fp16_mul_alpha_fast(a1);
    let a1_sq = fp16_mul_fast(a1, a1);
    let norm = fp16_mul_fast(a0, conj0) ^ a1_sq;
    let inv_norm = fp16_inv_fast(norm);
    let lo = fp16_mul_fast(conj0, inv_norm);
    let hi = fp16_mul_fast(a1, inv_norm);
    u32::from(lo) | (u32::from(hi) << 16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp64_mul_fast(a: u64, b: u64) -> u64 {
    let a0 = a as u32;
    let a1 = (a >> 32) as u32;
    let b0 = b as u32;
    let b1 = (b >> 32) as u32;
    let p00 = fp32_mul_fast(a0, b0);
    let p11 = fp32_mul_fast(a1, b1);
    let ps = fp32_mul_fast(a0 ^ a1, b0 ^ b1);
    let mid = ps ^ p00 ^ p11;
    let lo = p00 ^ p11;
    let hi = mid ^ fp32_mul_alpha_fast(p11);
    u64::from(lo) | (u64::from(hi) << 32)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fp64_inv_fast(a: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    let a0 = a as u32;
    let a1 = (a >> 32) as u32;
    let conj0 = a0 ^ fp32_mul_alpha_fast(a1);
    let a1_sq = fp32_mul_fast(a1, a1);
    let norm = fp32_mul_fast(a0, conj0) ^ a1_sq;
    let inv_norm = fp32_inv_fast(norm);
    let lo = fp32_mul_fast(conj0, inv_norm);
    let hi = fp32_mul_fast(a1, inv_norm);
    u64::from(lo) | (u64::from(hi) << 32)
}

// ---------------------------------------------------------------------------
// Compile-time descriptor, order & fingerprint constants
// ---------------------------------------------------------------------------

struct ExtConst<S, const D: usize>(PhantomData<fn() -> S>);

impl<S: ExtensionSpec<D>, const D: usize> ExtConst<S, D> {
    const FULL_DESC: Descriptor = {
        assert!(
            D >= 2 && D <= 64,
            "Extension relative degree D must be in 2..=64"
        );
        #[allow(clippy::cast_possible_truncation)]
        {
            <S::Base as FieldDesc>::DESC.append_extension(
                D as u8,
                S::RELATION_WORDS,
                <S::Storage as ExtensionStorage<S::Base, D>>::KIND,
                <S::Storage as ExtensionStorage<S::Base, D>>::PACKED_BITS,
            )
        }
    };

    const ORDER_ARR: [u64; MAX_ORDER_LIMBS] = {
        let mut out = [0u64; MAX_ORDER_LIMBS];
        let (char_limbs, pl) = Self::FULL_DESC.characteristic();
        let ok = compute_power_limbs(
            char_limbs.split_at(pl).0,
            Self::FULL_DESC.degree(),
            &mut out,
        );
        assert!(ok, "field order exceeds 4096-bit limit");
        out
    };

    const ORDER_LEN: usize = norm_len(&Self::ORDER_ARR);

    const GROUP_ORDER_ARR: [u64; MAX_ORDER_LIMBS] = {
        let mut out = [0u64; MAX_ORDER_LIMBS];
        limb_sub_one(Self::ORDER_ARR.split_at(Self::ORDER_LEN).0, &mut out);
        out
    };

    const GROUP_ORDER_LEN: usize = norm_len(&Self::GROUP_ORDER_ARR);

    const BASE_ORDER_ARR: [u64; MAX_ORDER_LIMBS] = {
        let mut out = [0u64; MAX_ORDER_LIMBS];
        let (char_limbs, pl) = <S::Base as FieldDesc>::DESC.characteristic();
        let ok = compute_power_limbs(
            char_limbs.split_at(pl).0,
            <S::Base as FieldDesc>::DESC.degree(),
            &mut out,
        );
        assert!(ok, "base field order exceeds 4096-bit limit");
        out
    };

    const BASE_ORDER_LEN: usize = norm_len(&Self::BASE_ORDER_ARR);

    const SCALAR_FAST: ExtScalarFast = classify_scalar_fast(&Self::FULL_DESC);
}

#[inline]
const fn slice_prefix(arr: &[u64; MAX_ORDER_LIMBS], len: usize) -> &[u64] {
    arr.split_at(len).0
}

const fn check_opt_word_slice(words: Option<&[u64]>, desc: &Descriptor, check_neg_one: bool) {
    if let Some(w) = words {
        let expected = desc.element_words();
        assert!(
            w.len() == expected,
            "extension element word length mismatch"
        );
        if desc.is_binary() {
            let deg = desc.degree();
            assert!(
                deg == 64 || (w[0] >> deg) == 0,
                "binary extension element constant exceeds field degree"
            );
            assert!(w[0] != 0, "generator or two-adic root cannot be zero");
        } else {
            let (ch, pl) = desc.characteristic();
            let ch_slice = ch.split_at(pl).0;
            let deg = desc.degree() as usize;
            let mut any_nz = false;
            let mut c = 0usize;
            while c < deg {
                let coord = w.split_at(c * pl).1.split_at(pl).0;
                assert!(
                    matches!(limb_cmp(coord, ch_slice), Ordering::Less),
                    "extension element coordinate >= characteristic"
                );
                if norm_len(coord) > 0 {
                    any_nz = true;
                }
                c += 1;
            }
            assert!(any_nz, "generator or two-adic root cannot be zero");
            if check_neg_one {
                // `TWO_ADICITY == 1` => root must equal `-ONE` = `[(p - 1), 0, ...]`.
                let mut pm1 = [0u64; MAX_PRIME_LIMBS];
                limb_sub_one(ch_slice, pm1.split_at_mut(pl).0);
                assert!(
                    matches!(
                        limb_cmp(w.split_at(pl).0, pm1.split_at(pl).0),
                        Ordering::Equal
                    ),
                    "TWO_ADIC_ROOT at TWO_ADICITY == 1 must be -ONE"
                );
                let mut rest = pl;
                while rest < expected {
                    assert!(
                        w[rest] == 0,
                        "TWO_ADIC_ROOT at TWO_ADICITY == 1 must lie in prime subfield"
                    );
                    rest += 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Polynomial arithmetic over Base (`[Elem<B>; D]`)
// ---------------------------------------------------------------------------

#[inline]
fn relation_elems<S: ExtensionSpec<D>, const D: usize>() -> [Elem<S::Base>; D] {
    let mut coeffs = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
    let bw = <S::Base as FieldDesc>::DESC.element_words();
    for (j, slot) in coeffs.iter_mut().enumerate() {
        *slot = S::Base::elem_from_u64_words(&S::RELATION_WORDS[j * bw..(j + 1) * bw]);
    }
    coeffs
}

fn add_components<B: Field, const D: usize>(a: [Elem<B>; D], b: [Elem<B>; D]) -> [Elem<B>; D] {
    let mut out = a;
    for i in 0..D {
        out[i] += b[i];
    }
    out
}

fn sub_components<B: Field, const D: usize>(a: [Elem<B>; D], b: [Elem<B>; D]) -> [Elem<B>; D] {
    let mut out = a;
    for i in 0..D {
        out[i] -= b[i];
    }
    out
}

fn neg_components<B: Field, const D: usize>(a: [Elem<B>; D]) -> [Elem<B>; D] {
    let mut out = a;
    for slot in &mut out {
        *slot = -*slot;
    }
    out
}

/// Multiplies two elements modulo monic `t^D + sum_{k=0}^{D-1} rel[k] t^k`.
fn mul_components<B: Field, const D: usize>(
    a: [Elem<B>; D],
    b: [Elem<B>; D],
    rel: [Elem<B>; D],
) -> [Elem<B>; D] {
    if D == 2 {
        let a0 = a[0];
        let a1 = a[1];
        let b0 = b[0];
        let b1 = b[1];
        let v0 = a0 * b0;
        let v1 = a1 * b1;
        let mid = (a0 + a1) * (b0 + b1) - v0 - v1;
        let mut out = [Elem::<B>::ZERO; D];
        out[0] = v0 - rel[0] * v1;
        out[1] = if rel[1].is_zero() {
            mid
        } else {
            mid - rel[1] * v1
        };
        return out;
    }

    // Horner-shift multiplication keeping O(D) stack footprint across all widths.
    let mut acc = [Elem::<B>::ZERO; D];
    for i in (0..D).rev() {
        let top = acc[D - 1];
        for k in (1..D).rev() {
            acc[k] = acc[k - 1];
        }
        acc[0] = Elem::<B>::ZERO;
        if !top.is_zero() {
            for k in 0..D {
                if !rel[k].is_zero() {
                    acc[k] -= top * rel[k];
                }
            }
        }
        let ai = a[i];
        if !ai.is_zero() {
            for k in 0..D {
                if !b[k].is_zero() {
                    acc[k] += ai * b[k];
                }
            }
        }
    }
    acc
}

fn poly_deg<B: Field, const D: usize>(p: &[Elem<B>; D]) -> Option<usize> {
    (0..D).rev().find(|&i| !p[i].is_zero())
}

/// Computes `a / b` remainder and quotient inside `[Elem<B>; D]` where `deg(b) <= deg(a) < D`.
fn poly_div_rem<B: Field, const D: usize>(
    mut a: [Elem<B>; D],
    b: &[Elem<B>; D],
    d_b: usize,
) -> ([Elem<B>; D], [Elem<B>; D]) {
    let mut q = [Elem::<B>::ZERO; D];
    let inv_lead = b[d_b].inv();
    while let Some(d_a) = poly_deg(&a) {
        if d_a < d_b {
            break;
        }
        let coeff = a[d_a] * inv_lead;
        let shift = d_a - d_b;
        q[shift] += coeff;
        a[d_a] = Elem::<B>::ZERO;
        for j in 0..d_b {
            a[j + shift] -= coeff * b[j];
        }
    }
    (q, a)
}

/// Multiplies `q` and `t1` modulo no overflow beyond `D - 1` (`deg(q) + deg(t1) < D`).
fn poly_mul_sub_bounded<B: Field, const D: usize>(
    t0: &[Elem<B>; D],
    q: &[Elem<B>; D],
    t1: &[Elem<B>; D],
) -> [Elem<B>; D] {
    let mut out = *t0;
    let Some(dq) = poly_deg(q) else {
        return out;
    };
    let Some(dt) = poly_deg(t1) else {
        return out;
    };
    for i in 0..=dq {
        let qi = q[i];
        if qi.is_zero() {
            continue;
        }
        for j in 0..=dt {
            if i + j < D && !t1[j].is_zero() {
                out[i + j] -= qi * t1[j];
            }
        }
    }
    out
}

/// Total multiplicative inverse of `[Elem<B>; D]` modulo `t^D + sum rel[k] t^k` (`inv(0) == 0`).
fn inv_components<B: Field, const D: usize>(a: [Elem<B>; D], rel: [Elem<B>; D]) -> [Elem<B>; D] {
    let Some(d_a) = poly_deg(&a) else {
        return [Elem::<B>::ZERO; D];
    };
    if d_a == 0 {
        let mut out = [Elem::<B>::ZERO; D];
        out[0] = a[0].inv();
        return out;
    }

    if D == 2 {
        // Conjugate-norm formula for quadratic extensions: `a = a0 + a1*t`, `t^2 + c1*t + c0 = 0`.
        let (a0, a1) = (a[0], a[1]);
        let (c0, c1) = (rel[0], rel[1]);
        let norm = a0 * a0 - c1 * a0 * a1 + c0 * a1 * a1;
        let norm_inv = norm.inv();
        let mut out = [Elem::<B>::ZERO; D];
        out[0] = (a0 - c1 * a1) * norm_inv;
        out[1] = (-a1) * norm_inv;
        return out;
    }

    // General D >= 3 extended Euclidean algorithm keeping all arrays bounded by D elements.
    // Step 0 divides monic `M(t) = t^D + rel(t)` by `a(t)` to yield `deg(rem) < D`.
    let inv_lead = a[d_a].inv();
    let mut rem = rel;
    let mut q0 = [Elem::<B>::ZERO; D];
    let shift0 = D - d_a;
    q0[shift0] = inv_lead;
    for j in 0..d_a {
        rem[j + shift0] -= inv_lead * a[j];
    }
    while let Some(d_r) = poly_deg(&rem) {
        if d_r < d_a {
            break;
        }
        let coeff = rem[d_r] * inv_lead;
        let shift = d_r - d_a;
        q0[shift] += coeff;
        rem[d_r] = Elem::<B>::ZERO;
        for j in 0..d_a {
            rem[j + shift] -= coeff * a[j];
        }
    }

    let mut r0 = a;
    let mut r1 = rem;
    let mut t0 = [Elem::<B>::ZERO; D];
    let mut t1 = neg_components(q0);
    // Note `M = q0 * a + rem`, so initial t_next for `(t0=0, t1=1)` was `0 - q0 * 1 = -q0`,
    // and now `(r0, r1) = (a, rem)`, `(t0, t1) = (1, -q0)`.
    t0[0] = Elem::<B>::ONE;

    while let Some(d_r1) = poly_deg(&r1) {
        if d_r1 == 0 {
            let scale = r1[0].inv();
            let mut out = [Elem::<B>::ZERO; D];
            for i in 0..D {
                out[i] = t1[i] * scale;
            }
            return out;
        }
        let (q, rem_next) = poly_div_rem(r0, &r1, d_r1);
        let t_next = poly_mul_sub_bounded(&t0, &q, &t1);
        r0 = r1;
        r1 = rem_next;
        t0 = t1;
        t1 = t_next;
    }
    [Elem::<B>::ZERO; D]
}

fn div_rem_limbs_max64(num: &[u64], den: &[u64], q_out: &mut [u64], r_out: &mut [u64]) {
    q_out.fill(0);
    r_out.fill(0);
    let nl = norm_len(num);
    let dl = norm_len(den);
    assert!(dl > 0, "division by zero");
    if nl == 0 {
        return;
    }
    if limb_cmp(&num[..nl], &den[..dl]) == Ordering::Less {
        r_out[..nl].copy_from_slice(&num[..nl]);
        return;
    }
    let total_bits = limb_bit_len(&num[..nl]);
    let mut bit = total_bits;
    while bit > 0 {
        bit -= 1;
        let mut carry = (num[(bit / 64) as usize] >> (bit % 64)) & 1;
        for slot in r_out.iter_mut().take(dl + 1) {
            let next_carry = *slot >> 63;
            *slot = (*slot << 1) | carry;
            carry = next_carry;
        }
        if limb_cmp(&r_out[..=dl], &den[..dl]) != Ordering::Less {
            let mut bw = false;
            for j in 0..dl {
                let (d, next_bw) = sbb(r_out[j], den[j], bw);
                r_out[j] = d;
                bw = next_bw;
            }
            if bw {
                r_out[dl] -= 1;
            }
            q_out[(bit / 64) as usize] |= 1u64 << (bit % 64);
        }
    }
}

fn add_limbs_max64(acc: &mut [u64], rhs: &[u64], len: usize) {
    let mut c = false;
    for i in 0..len {
        let rv = if i < rhs.len() { rhs[i] } else { 0 };
        let (sum, nc) = adc(acc[i], rv, c);
        acc[i] = sum;
        c = nc;
    }
}

// ---------------------------------------------------------------------------
// `Field`, `FieldBuffer`, `FieldOps`, `FieldDesc`, `HasGenerator`, `HasTwoAdicRoot`
// ---------------------------------------------------------------------------

impl<S: ExtensionSpec<D>, const D: usize> ExtensionField<D> for Extension<S, D> {
    type Base = S::Base;

    #[inline]
    fn from_components(components: [Elem<Self::Base>; D]) -> Elem<Self> {
        let () = Validate::<Self>::OK;
        Elem {
            raw: <S::Storage as ExtensionStorage<S::Base, D>>::from_components(components),
        }
    }

    #[inline]
    fn to_components(value: Elem<Self>) -> [Elem<Self::Base>; D] {
        let () = Validate::<Self>::OK;
        <S::Storage as ExtensionStorage<S::Base, D>>::to_components(value.raw)
    }
}

impl<S: ExtensionSpec<D>, const D: usize> Field for Extension<S, D> {
    type Raw = <S::Storage as ExtensionStorage<S::Base, D>>::Raw;
    type Int = S::Int;
    type Prime = <S::Base as Field>::Prime;

    const NAME: &'static str = S::NAME;
    const CHARACTERISTIC: Nat<'static> = <S::Base as Field>::CHARACTERISTIC;
    #[allow(clippy::cast_possible_truncation)]
    const DEGREE: u32 = <S::Base as Field>::DEGREE * (D as u32);
    const ORDER: Nat<'static> = Nat::from_limbs(slice_prefix(
        &ExtConst::<S, D>::ORDER_ARR,
        ExtConst::<S, D>::ORDER_LEN,
    ));
    const GROUP_ORDER: Self::Int = {
        let () = <Self as FieldOps>::VALID;
        S::GROUP_ORDER
    };
    const TWO_ADICITY: u32 = S::TWO_ADICITY;
}

impl<S: ExtensionSpec<D>, const D: usize> FieldDesc for Extension<S, D> {
    const DESC: Descriptor = ExtConst::<S, D>::FULL_DESC;
    const IS_BINARY: bool = S::Base::IS_BINARY;
    const BUFFER_BYTES_OPT: Option<usize> =
        Some(<S::Storage as ExtensionStorage<S::Base, D>>::BUFFER_BYTES);
    const BUFFER_STORAGE_BITS_OPT: Option<u32> =
        Some(<S::Storage as ExtensionStorage<S::Base, D>>::BUFFER_STORAGE_BITS);

    #[inline]
    fn decode_elem_bytes(bytes: &[u8]) -> Elem<Self> {
        <Self as FieldBuffer>::decode(bytes)
    }

    #[inline]
    fn encode_elem_bytes(bytes: &mut [u8], elem: Elem<Self>) {
        <Self as FieldBuffer>::encode(bytes, elem);
    }

    fn elem_from_u64_words(words: &[u64]) -> Elem<Self> {
        if const {
            matches!(
                <S::Storage as ExtensionStorage<S::Base, D>>::KIND,
                StorageKind::Packed
            )
        } {
            return Elem {
                raw: packed_storage_from_u64::<S, D>(words[0]),
            };
        }
        if S::Base::IS_BINARY {
            let bd = S::Base::DEGREE;
            let mask = low_mask(bd);
            let mut comps = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
            for (i, slot) in comps.iter_mut().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                let w = (words[0] >> ((i as u32) * bd)) & mask;
                *slot = S::Base::elem_from_u64_words(&[w]);
            }
            <Self as ExtensionField<D>>::from_components(comps)
        } else {
            let bw = <S::Base as FieldDesc>::DESC.element_words();
            let mut comps = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
            for (i, slot) in comps.iter_mut().enumerate() {
                *slot = S::Base::elem_from_u64_words(&words[i * bw..(i + 1) * bw]);
            }
            <Self as ExtensionField<D>>::from_components(comps)
        }
    }

    fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64]) {
        if const {
            matches!(
                <S::Storage as ExtensionStorage<S::Base, D>>::KIND,
                StorageKind::Packed
            )
        } {
            out[0] = packed_storage_to_u64::<S, D>(elem.raw);
            return;
        }
        let comps = <Self as ExtensionField<D>>::to_components(elem);
        if S::Base::IS_BINARY {
            let bd = S::Base::DEGREE;
            let mask = low_mask(bd);
            let mut acc = 0u64;
            let mut tmp = [0u64; 1];
            for (i, comp) in comps.into_iter().enumerate() {
                S::Base::elem_to_u64_words(comp, &mut tmp);
                #[allow(clippy::cast_possible_truncation)]
                {
                    acc |= (tmp[0] & mask) << ((i as u32) * bd);
                }
            }
            out[0] = acc;
        } else {
            let bw = <S::Base as FieldDesc>::DESC.element_words();
            for (i, comp) in comps.into_iter().enumerate() {
                S::Base::elem_to_u64_words(comp, &mut out[i * bw..(i + 1) * bw]);
            }
        }
    }
}

impl<S: ExtensionSpec<D>, const D: usize> FieldOps for Extension<S, D> {
    type Storage = <S::Storage as ExtensionStorage<S::Base, D>>::Storage;

    #[allow(clippy::cast_possible_truncation)]
    const VALID: () = {
        let () = <S::Base as FieldOps>::VALID;
        assert!(D >= 2, "Extension relative degree D must be >= 2");
        assert!(
            <S::Base as Field>::DEGREE * (D as u32) <= MAX_DEGREE,
            "Extension total degree exceeds 64"
        );
        let desc = ExtConst::<S, D>::FULL_DESC;
        let go_slice = slice_prefix(
            &ExtConst::<S, D>::GROUP_ORDER_ARR,
            ExtConst::<S, D>::GROUP_ORDER_LEN,
        );
        let go_bits = limb_bit_len(go_slice);
        let expected_cap = narrowest_int_bit_capacity(go_bits);
        assert!(
            <Self as IntMetaProbe>::INT_BIT_CAPACITY == expected_cap,
            "Extension Field::Int is not the narrowest Integer holding GROUP_ORDER"
        );
        assert!(
            <Self as IntMetaProbe>::INT_IS_PRIM == (go_bits <= 64),
            "Extension Field::Int primitive/Uint choice disagrees with GROUP_ORDER"
        );
        assert!(
            S::TWO_ADICITY == limb_trailing_zeros(go_slice),
            "Extension TWO_ADICITY does not match trailing_zeros(ORDER - 1)"
        );
        check_opt_word_slice(S::GENERATOR_WORDS, &desc, false);
        if S::TWO_ADIC_ROOT_WORDS.is_some() {
            assert!(
                S::TWO_ADICITY >= 1,
                "Extension TWO_ADIC_ROOT requires TWO_ADICITY >= 1"
            );
        }
        check_opt_word_slice(S::TWO_ADIC_ROOT_WORDS, &desc, S::TWO_ADICITY == 1);

        let fp = fingerprint_extension(
            S::NAME.as_bytes(),
            &desc,
            D as u8,
            desc.degree() as u8,
            <S::Storage as ExtensionStorage<S::Base, D>>::KIND,
            <S::Storage as ExtensionStorage<S::Base, D>>::PACKED_BITS,
            S::TWO_ADICITY,
            S::GENERATOR_WORDS,
            S::TWO_ADIC_ROOT_WORDS,
        );
        assert!(
            fp == S::FINGERPRINT,
            "Extension specification fingerprint mismatch"
        );
    };

    const ZERO_STORAGE: Self::Storage = {
        let () = Self::VALID;
        <S::Storage as ExtensionStorage<S::Base, D>>::ZERO_STORAGE
    };

    const ONE_STORAGE: Self::Storage = {
        let () = Self::VALID;
        <S::Storage as ExtensionStorage<S::Base, D>>::ONE_STORAGE
    };

    #[inline]
    fn from_raw_storage(raw: <Self as Field>::Raw) -> Self::Storage {
        <S::Storage as ExtensionStorage<S::Base, D>>::from_raw(raw)
    }

    #[inline]
    fn to_raw_storage(storage: Self::Storage) -> <Self as Field>::Raw {
        <S::Storage as ExtensionStorage<S::Base, D>>::to_raw(storage)
    }

    #[inline]
    fn eq_storage(left: &Self::Storage, right: &Self::Storage) -> bool {
        <S::Storage as ExtensionStorage<S::Base, D>>::eq_stor(left, right)
    }

    #[inline]
    fn cmp_storage(left: &Self::Storage, right: &Self::Storage) -> Ordering {
        <S::Storage as ExtensionStorage<S::Base, D>>::cmp_index_order(left, right)
    }

    #[inline]
    fn hash_storage<H: Hasher>(storage: &Self::Storage, state: &mut H) {
        <S::Storage as ExtensionStorage<S::Base, D>>::hash_stor(storage, state);
    }

    fn fmt_debug_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        <S::Storage as ExtensionStorage<S::Base, D>>::fmt_debug_stor(S::NAME, storage, f)
    }

    fn fmt_display_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        <S::Storage as ExtensionStorage<S::Base, D>>::fmt_display_stor(
            storage,
            Self::DEGREE,
            S::DISPLAY,
            f,
        )
    }

    #[inline]
    fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        if const {
            matches!(
                <S::Storage as ExtensionStorage<S::Base, D>>::KIND,
                StorageKind::Packed
            )
        } {
            return packed_storage_from_u64::<S, D>(
                packed_storage_to_u64::<S, D>(left) ^ packed_storage_to_u64::<S, D>(right),
            );
        }
        let a = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(left);
        let b = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(right);
        <S::Storage as ExtensionStorage<S::Base, D>>::from_components(add_components(a, b))
    }

    #[inline]
    fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        if const {
            matches!(
                <S::Storage as ExtensionStorage<S::Base, D>>::KIND,
                StorageKind::Packed
            )
        } {
            return packed_storage_from_u64::<S, D>(
                packed_storage_to_u64::<S, D>(left) ^ packed_storage_to_u64::<S, D>(right),
            );
        }
        let a = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(left);
        let b = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(right);
        <S::Storage as ExtensionStorage<S::Base, D>>::from_components(sub_components(a, b))
    }

    #[inline]
    fn neg_storage(value: Self::Storage) -> Self::Storage {
        if S::Base::IS_BINARY {
            return value;
        }
        let a = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(value);
        <S::Storage as ExtensionStorage<S::Base, D>>::from_components(neg_components(a))
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn mul_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage {
        match const { ExtConst::<S, D>::SCALAR_FAST } {
            ExtScalarFast::None => {
                let a = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(left);
                let b = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(right);
                let rel = relation_elems::<S, D>();
                <S::Storage as ExtensionStorage<S::Base, D>>::from_components(mul_components(
                    a, b, rel,
                ))
            }
            ExtScalarFast::FanPaar8 => packed_storage_from_u64::<S, D>(u64::from(fp8_mul_fast(
                packed_storage_to_u64::<S, D>(left) as u8,
                packed_storage_to_u64::<S, D>(right) as u8,
            ))),
            ExtScalarFast::FanPaar16 => packed_storage_from_u64::<S, D>(u64::from(fp16_mul_fast(
                packed_storage_to_u64::<S, D>(left) as u16,
                packed_storage_to_u64::<S, D>(right) as u16,
            ))),
            ExtScalarFast::FanPaar32 => packed_storage_from_u64::<S, D>(u64::from(fp32_mul_fast(
                packed_storage_to_u64::<S, D>(left) as u32,
                packed_storage_to_u64::<S, D>(right) as u32,
            ))),
            ExtScalarFast::FanPaar64 => packed_storage_from_u64::<S, D>(fp64_mul_fast(
                packed_storage_to_u64::<S, D>(left),
                packed_storage_to_u64::<S, D>(right),
            )),
            ExtScalarFast::Rijndael16 => {
                packed_storage_from_u64::<S, D>(u64::from(rij16_mul_fast(
                    packed_storage_to_u64::<S, D>(left) as u16,
                    packed_storage_to_u64::<S, D>(right) as u16,
                )))
            }
            ExtScalarFast::Rijndael32 => {
                packed_storage_from_u64::<S, D>(u64::from(rij32_mul_fast(
                    packed_storage_to_u64::<S, D>(left) as u32,
                    packed_storage_to_u64::<S, D>(right) as u32,
                )))
            }
            ExtScalarFast::Rijndael64 => packed_storage_from_u64::<S, D>(rij64_mul_fast(
                packed_storage_to_u64::<S, D>(left),
                packed_storage_to_u64::<S, D>(right),
            )),
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn inv_storage(value: Self::Storage) -> Self::Storage {
        match const { ExtConst::<S, D>::SCALAR_FAST } {
            ExtScalarFast::None => {
                let a = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(value);
                let rel = relation_elems::<S, D>();
                <S::Storage as ExtensionStorage<S::Base, D>>::from_components(inv_components(
                    a, rel,
                ))
            }
            ExtScalarFast::FanPaar8 => packed_storage_from_u64::<S, D>(u64::from(fp8_inv_fast(
                packed_storage_to_u64::<S, D>(value) as u8,
            ))),
            ExtScalarFast::FanPaar16 => packed_storage_from_u64::<S, D>(u64::from(fp16_inv_fast(
                packed_storage_to_u64::<S, D>(value) as u16,
            ))),
            ExtScalarFast::FanPaar32 => packed_storage_from_u64::<S, D>(u64::from(fp32_inv_fast(
                packed_storage_to_u64::<S, D>(value) as u32,
            ))),
            ExtScalarFast::FanPaar64 => {
                packed_storage_from_u64::<S, D>(fp64_inv_fast(packed_storage_to_u64::<S, D>(value)))
            }
            ExtScalarFast::Rijndael16 => packed_storage_from_u64::<S, D>(u64::from(
                rij16_inv_fast(packed_storage_to_u64::<S, D>(value) as u16),
            )),
            ExtScalarFast::Rijndael32 => packed_storage_from_u64::<S, D>(u64::from(
                rij32_inv_fast(packed_storage_to_u64::<S, D>(value) as u32),
            )),
            ExtScalarFast::Rijndael64 => packed_storage_from_u64::<S, D>(rij64_inv_fast(
                packed_storage_to_u64::<S, D>(value),
            )),
        }
    }

    fn pow_storage(value: Self::Storage, exponent: &Nat<'_>) -> Self::Storage {
        let bits = exponent.bits();
        let mut res = Self::ONE_STORAGE;
        let mut cur = value;
        for i in 0..bits {
            if exponent.bit(i) {
                res = Self::mul_storage(res, cur);
            }
            if i + 1 < bits {
                cur = Self::mul_storage(cur, cur);
            }
        }
        res
    }

    #[inline]
    fn from_residue_nat(value: &Nat<'_>) -> Result<Self::Storage, RangeError> {
        let b = S::Base::from_residue_nat(value)?;
        let mut comps = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
        comps[0] = Elem::from_internal(b);
        Ok(<S::Storage as ExtensionStorage<S::Base, D>>::from_components(comps))
    }

    #[inline]
    fn to_residue_u64_or_limbs(storage: Self::Storage, out: &mut [u64]) -> Option<usize> {
        let comps = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(storage);
        for c in comps.iter().skip(1) {
            if !c.is_zero() {
                return None;
            }
        }
        S::Base::to_residue_u64_or_limbs(comps[0].internal(), out)
    }

    #[inline]
    fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage {
        let b = S::Base::from_nat_mod_char_nat(value);
        let mut comps = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
        comps[0] = Elem::from_internal(b);
        <S::Storage as ExtensionStorage<S::Base, D>>::from_components(comps)
    }

    fn from_index_nat(index: &Nat<'_>) -> Result<Self::Storage, RangeError> {
        let order = slice_prefix(&ExtConst::<S, D>::ORDER_ARR, ExtConst::<S, D>::ORDER_LEN);
        if nat_cmp_limbs(index, order) != Ordering::Less {
            return Err(RangeError);
        }
        if S::Base::IS_BINARY {
            let word = index.limb(0);
            return Ok(Self::elem_from_u64_words(&[word]).raw);
        }
        let base_order = slice_prefix(
            &ExtConst::<S, D>::BASE_ORDER_ARR,
            ExtConst::<S, D>::BASE_ORDER_LEN,
        );
        let mut cur = [0u64; MAX_ORDER_LIMBS];
        let nl = index.limb_len();
        for (i, dst) in cur.iter_mut().enumerate().take(nl) {
            *dst = index.limb(i);
        }
        let mut q = [0u64; MAX_ORDER_LIMBS];
        let mut r = [0u64; MAX_ORDER_LIMBS];
        let mut comps = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
        for slot in &mut comps {
            let cl = norm_len(&cur);
            div_rem_limbs_max64(&cur[..cl], base_order, &mut q, &mut r);
            let rl = norm_len(&r);
            let r_nat = Nat::from_limbs(&r[..rl]);
            *slot = Elem::from_internal(S::Base::from_index_nat(&r_nat)?);
            cur = q;
        }
        Ok(<S::Storage as ExtensionStorage<S::Base, D>>::from_components(comps))
    }

    fn to_index_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        if S::Base::IS_BINARY {
            let mut tmp = [0u64; 1];
            Self::elem_to_u64_words(Elem::from_internal(storage), &mut tmp);
            if tmp[0] == 0 {
                return 0;
            }
            out[0] = tmp[0];
            return 1;
        }
        let comps = <S::Storage as ExtensionStorage<S::Base, D>>::to_components(storage);
        let base_order = slice_prefix(
            &ExtConst::<S, D>::BASE_ORDER_ARR,
            ExtConst::<S, D>::BASE_ORDER_LEN,
        );
        let mut acc = [0u64; MAX_ORDER_LIMBS];
        let mut next = [0u64; MAX_ORDER_LIMBS];
        let mut comp_idx = [0u64; MAX_ORDER_LIMBS];
        for comp in comps.into_iter().rev() {
            let al = norm_len(&acc);
            if al > 0 {
                let ok = limb_mul_checked(&acc[..al], base_order, &mut next);
                debug_assert!(ok);
                acc = next;
            }
            comp_idx.fill(0);
            let cl = S::Base::to_index_limbs(comp.internal(), &mut comp_idx);
            if cl > 0 {
                let sum_len = (norm_len(&acc).max(cl) + 1).min(MAX_ORDER_LIMBS);
                add_limbs_max64(&mut acc, &comp_idx[..cl], sum_len);
            }
        }
        let final_len = norm_len(&acc);
        out[..final_len].copy_from_slice(&acc[..final_len]);
        final_len
    }

    fn frobenius_storage(storage: Self::Storage, power: u32) -> Self::Storage {
        let k = power % Self::DEGREE;
        if k == 0 {
            return storage;
        }
        let mut cur = storage;
        if S::Base::IS_BINARY {
            for _ in 0..k {
                cur = Self::mul_storage(cur, cur);
            }
            return cur;
        }
        let ch = Self::CHARACTERISTIC;
        for _ in 0..k {
            cur = Self::pow_storage(cur, &ch);
        }
        cur
    }

    fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        let mut sum = storage;
        let mut cur = storage;
        for _ in 1..Self::DEGREE {
            cur = Self::frobenius_storage(cur, 1);
            sum = Self::add_storage(sum, cur);
        }
        Self::to_residue_u64_or_limbs(sum, out).expect("absolute trace lies in prime subfield")
    }

    fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize {
        if S::Base::IS_BINARY {
            return if Self::eq_storage(&storage, &Self::ZERO_STORAGE) {
                0
            } else {
                out[0] = 1;
                1
            };
        }
        let mut prod = storage;
        let mut cur = storage;
        for _ in 1..Self::DEGREE {
            cur = Self::frobenius_storage(cur, 1);
            prod = Self::mul_storage(prod, cur);
        }
        Self::to_residue_u64_or_limbs(prod, out).expect("absolute norm lies in prime subfield")
    }
}

impl<S: ExtensionSpec<D>, const D: usize> FieldBuffer for Extension<S, D> {
    const BYTES: usize = <S::Storage as ExtensionStorage<S::Base, D>>::BUFFER_BYTES;
    const STORAGE_BITS: u32 = <S::Storage as ExtensionStorage<S::Base, D>>::BUFFER_STORAGE_BITS;

    #[inline]
    fn decode(bytes: &[u8]) -> Elem<Self> {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            Self::BYTES,
            "FieldBuffer::decode: expected {} bytes for {}, got {}",
            Self::BYTES,
            S::NAME,
            bytes.len()
        );
        Elem {
            raw: <S::Storage as ExtensionStorage<S::Base, D>>::decode_bytes(bytes),
        }
    }

    #[inline]
    fn encode(bytes: &mut [u8], value: Elem<Self>) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            Self::BYTES,
            "FieldBuffer::encode: expected {} bytes for {}, got {}",
            Self::BYTES,
            S::NAME,
            bytes.len()
        );
        <S::Storage as ExtensionStorage<S::Base, D>>::encode_bytes(bytes, value.raw);
    }
}

impl<S: ExtensionSpec<D> + GeneratorSpec<Self>, const D: usize> HasGeneratorRaw
    for Extension<S, D>
{
    const GENERATOR_ELEM: Elem<Self> = {
        let () = Validate::<Self>::OK;
        assert!(
            S::GENERATOR_WORDS.is_some(),
            "HasGenerator requires GENERATOR_WORDS on ExtensionSpec"
        );
        <S as GeneratorSpec<Self>>::GENERATOR
    };
}

impl<S: ExtensionSpec<D> + GeneratorSpec<Self>, const D: usize> HasGenerator for Extension<S, D> {}

impl<S: ExtensionSpec<D> + TwoAdicRootSpec<Self>, const D: usize> HasTwoAdicRootRaw
    for Extension<S, D>
{
    const TWO_ADIC_ROOT_ELEM: Elem<Self> = {
        let () = Validate::<Self>::OK;
        assert!(
            S::TWO_ADIC_ROOT_WORDS.is_some(),
            "HasTwoAdicRoot requires TWO_ADIC_ROOT_WORDS on ExtensionSpec"
        );
        <S as TwoAdicRootSpec<Self>>::TWO_ADIC_ROOT
    };
}

impl<S: ExtensionSpec<D> + TwoAdicRootSpec<Self>, const D: usize> HasTwoAdicRoot
    for Extension<S, D>
{
}

impl<S: ExtensionSpec<D>, const D: usize> ElemLiteral for Extension<S, D> {
    const ZERO_LIT: Elem<Self> = Elem {
        raw: <Self as FieldOps>::ZERO_STORAGE,
    };
    const ONE_LIT: Elem<Self> = Elem {
        raw: <Self as FieldOps>::ONE_STORAGE,
    };
    const IS_BINARY_LIT: bool = S::Base::IS_BINARY;

    fn from_signed_limbs(limbs: &[u64], negative: bool) -> Elem<Self> {
        let nat = Nat::from_limbs(limbs);
        let b = Elem::<S::Base>::from_residue(nat).expect("scalar extension literal out of range");
        let signed_b = if negative { -b } else { b };
        let mut comps = [Elem::from_internal(<S::Base as FieldOps>::ZERO_STORAGE); D];
        comps[0] = signed_b;
        <Self as ExtensionField<D>>::from_components(comps)
    }
}

/// Inherent `ZERO` and `ONE` constants for generic extensions.
impl<S: ExtensionSpec<D>, const D: usize> Elem<Extension<S, D>> {
    /// Additive identity element (`ZERO`).
    pub const ZERO: Self = <Self as FieldElem>::ZERO;

    /// Multiplicative identity element (`ONE`).
    pub const ONE: Self = <Self as FieldElem>::ONE;
}

/// Internal compile-time constructors used by `fgf::elem!` (UOW-04) and generator specs.
impl<S: ExtensionSpec<D, Storage = ComponentsStorage>, const D: usize> Elem<Extension<S, D>> {
    /// Constructs a component-storage extension element in `const` from base elements.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn const_from_components(components: [Elem<S::Base>; D]) -> Self {
        let () = Validate::<Extension<S, D>>::OK;
        Self { raw: components }
    }
}

macro_rules! impl_packed_ext_const {
    ($fn_name:ident, $w:ty) => {
        impl<S, const D: usize> Elem<Extension<S, D>>
        where
            S: ExtensionSpec<D, Storage = PackedStorage<$w>>,
            S::Base: BinaryField,
        {
            /// Constructs a packed binary extension element in `const` from canonical word `raw`.
            #[doc(hidden)]
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn $fn_name(raw: $w) -> Self {
                let () = Validate::<Extension<S, D>>::OK;
                let total_deg = <S::Base as Field>::DEGREE * (D as u32);
                Self {
                    raw: ((raw as u64) & low_mask(total_deg)) as $w,
                }
            }
        }
    };
}

impl_packed_ext_const!(const_from_packed_u8, u8);
impl_packed_ext_const!(const_from_packed_u16, u16);
impl_packed_ext_const!(const_from_packed_u32, u32);
impl_packed_ext_const!(const_from_packed_u64, u64);

// Compile-time unused check to ensure `Gf1` stays reachable for `Base = binary::Gf1` specialization.
const _: fn() = || {
    let _ = <Gf1 as FieldDesc>::BUFFER_BYTES_OPT;
    let _ = <Gf1 as FieldDesc>::BUFFER_STORAGE_BITS_OPT;
};

#[cfg(test)]
mod tests {
    use core::fmt::Write as _;
    use core::hint::black_box;

    use super::*;
    use crate::binary::{
        Aes8, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1, Rijndael16,
        Rijndael32, Rijndael64, Rs8,
    };
    use crate::extension::QuadMersenne31;
    use crate::prime::Mersenne31;

    crate::field! {
        Norm8 = binary(0x11B, basis = normal(0x20));
        OverNorm = extension(Norm8, [0x20, 0x01], storage = packed);
        Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0], storage = components);
        Gf1Comp17 = extension(
            Gf1,
            [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            storage = components,
        );
        AesComp16 = extension(Aes8, [0x20, 0x01], storage = components);
        M31Gen2 = extension(Mersenne31, [2, 2]);
        M31Cube = extension(Mersenne31, [0x7FFF_FFFA, 0, 0]);
        UserAes8 = binary(0x11B);
        UserRij16 = extension(UserAes8, [0x20, 0x01], storage = packed);
        UserFp2 = extension(Gf1, [1, 1], storage = packed);
        UserFp4 = extension(UserFp2, [[1, 0], [0, 1]], storage = packed);
        UserFp8 = extension(UserFp4, [[[1, 0], 0], [0, [1, 0]]], storage = packed);
        UserRs16 = extension(Rs8, [0x80, 0x02], storage = packed);
        UserCustom32 = extension(Rijndael16, [[0x01, 0x20], [0x01, 0x00]], storage = packed);
    }

    struct SimpleHasher(u64);

    impl Hasher for SimpleHasher {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(1_099_511_628_211) ^ u64::from(b);
            }
        }
    }

    struct StackBuf {
        buf: [u8; 256],
        len: usize,
    }

    impl StackBuf {
        fn new() -> Self {
            Self {
                buf: [0u8; 256],
                len: 0,
            }
        }
        fn as_str(&self) -> &str {
            core::str::from_utf8(&self.buf[..self.len]).unwrap()
        }
    }

    impl fmt::Write for StackBuf {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            let bytes = s.as_bytes();
            let take = bytes.len().min(self.buf.len() - self.len);
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            Ok(())
        }
    }

    fn exercise_marker<T: Clone + Default + Eq + Ord + Hash + fmt::Debug>() {
        let a = T::default();
        let b = a.clone();
        assert_eq!(black_box(&a), black_box(&b));
        assert_eq!(black_box(&a).cmp(black_box(&b)), Ordering::Equal);
        assert_eq!(
            black_box(&a).partial_cmp(black_box(&b)),
            Some(Ordering::Equal)
        );
        let mut h1 = SimpleHasher(3);
        let mut h2 = SimpleHasher(3);
        a.hash(&mut h1);
        b.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());
        let mut dbg = StackBuf::new();
        write!(dbg, "{a:?}").unwrap();
        assert_ne!(dbg.as_str(), "");
    }

    #[test]
    fn narrowest_word_bytes_and_descriptor_word_one_cover_all_branches() {
        assert_eq!(narrowest_word_bytes(black_box(1)), 1);
        assert_eq!(narrowest_word_bytes(black_box(8)), 1);
        assert_eq!(narrowest_word_bytes(black_box(9)), 2);
        assert_eq!(narrowest_word_bytes(black_box(16)), 2);
        assert_eq!(narrowest_word_bytes(black_box(17)), 4);
        assert_eq!(narrowest_word_bytes(black_box(32)), 4);
        assert_eq!(narrowest_word_bytes(black_box(33)), 8);
        assert_eq!(narrowest_word_bytes(black_box(64)), 8);
        assert_eq!(narrowest_word_bytes(black_box(65)), 9);

        assert_eq!(descriptor_word_one(black_box(&Gf1::DESC)), 1);
        assert_eq!(descriptor_word_one(black_box(&Aes8::DESC)), 1);
        assert_eq!(descriptor_word_one(black_box(&Norm8::DESC)), 0xFF);
        assert_eq!(descriptor_word_one(black_box(&OverNorm::DESC)), 0xFF);
        assert_eq!(descriptor_word_one(black_box(&Rijndael16::DESC)), 1);
        assert_eq!(descriptor_word_one(black_box(&Mersenne31::DESC)), 1);
        assert_eq!(descriptor_word_one(black_box(&QuadMersenne31::DESC)), 1);
    }

    #[test]
    fn check_opt_word_slice_covers_valid_branches() {
        check_opt_word_slice(black_box(None), black_box(&Rijndael16::DESC), false);
        check_opt_word_slice(
            black_box(Some(&[0x0108])),
            black_box(&Rijndael16::DESC),
            false,
        );
        check_opt_word_slice(
            black_box(Some(&[0x8000_0000_0000_0001])),
            black_box(&Rijndael64::DESC),
            false,
        );
        check_opt_word_slice(
            black_box(Some(&[1, 12])),
            black_box(&QuadMersenne31::DESC),
            false,
        );
        check_opt_word_slice(
            black_box(Some(&[0x7FFF_FFFE, 0])),
            black_box(&QuadMersenne31::DESC),
            true,
        );
    }

    #[test]
    #[should_panic(expected = "extension element word length mismatch")]
    fn check_opt_word_slice_rejects_wrong_len() {
        check_opt_word_slice(
            black_box(Some(&[1, 2])),
            black_box(&Rijndael16::DESC),
            false,
        );
    }

    #[test]
    #[should_panic(expected = "binary extension element constant exceeds field degree")]
    fn check_opt_word_slice_rejects_binary_overflow() {
        check_opt_word_slice(black_box(Some(&[0x20])), black_box(&Gf1Comp5::DESC), false);
    }

    #[test]
    #[should_panic(expected = "extension element coordinate >= characteristic")]
    fn check_opt_word_slice_rejects_odd_coord_ge_char() {
        check_opt_word_slice(
            black_box(Some(&[0x7FFF_FFFF, 0])),
            black_box(&QuadMersenne31::DESC),
            false,
        );
    }

    #[test]
    #[should_panic(expected = "TWO_ADIC_ROOT at TWO_ADICITY == 1 must lie in prime subfield")]
    fn check_opt_word_slice_rejects_non_prime_two_adic_root() {
        check_opt_word_slice(
            black_box(Some(&[0x7FFF_FFFE, 1])),
            black_box(&QuadMersenne31::DESC),
            true,
        );
    }

    #[test]
    fn extension_markers_literals_and_storage_operations_run_at_runtime() {
        exercise_marker::<QuadMersenne31>();
        exercise_marker::<Rijndael16>();
        exercise_marker::<Rijndael32>();
        exercise_marker::<Rijndael64>();
        exercise_marker::<FanPaar2>();
        exercise_marker::<Gf1Comp5>();
        exercise_marker::<M31Cube>();

        // `ElemLiteral::from_signed_limbs` across packed, Gf1-components, and odd extensions
        assert_eq!(
            <Rijndael16 as ElemLiteral>::from_signed_limbs(black_box(&[0]), false),
            Elem::<Rijndael16>::ZERO
        );
        assert_eq!(
            <Rijndael16 as ElemLiteral>::from_signed_limbs(black_box(&[1]), false),
            Elem::<Rijndael16>::ONE
        );
        assert_eq!(
            <Gf1Comp5 as ElemLiteral>::from_signed_limbs(black_box(&[1]), false),
            Elem::<Gf1Comp5>::ONE
        );
        assert_eq!(
            <QuadMersenne31 as ElemLiteral>::from_signed_limbs(black_box(&[5]), false),
            Elem::<QuadMersenne31>::from_raw([5, 0])
        );
        assert_eq!(
            <QuadMersenne31 as ElemLiteral>::from_signed_limbs(black_box(&[5]), true),
            -Elem::<QuadMersenne31>::from_raw([5, 0])
        );

        // `const_from_components` and `const_from_packed_*` at runtime
        let c5 = Elem::<Gf1Comp5>::const_from_components(black_box([
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
        ]));
        let mut buf1 = [0u8; 1];
        Gf1Comp5::encode(&mut buf1, c5);
        assert_eq!(buf1, [0b10101]);
        assert_eq!(Gf1Comp5::decode(&buf1), c5);
        assert_eq!(c5 * c5.inv(), Elem::<Gf1Comp5>::ONE);

        let c17 = Elem::<Gf1Comp17>::const_from_components(black_box([Elem::<Gf1>::ONE; 17]));
        let mut buf4 = [0u8; 4];
        Gf1Comp17::encode(&mut buf4, c17);
        assert_eq!(Gf1Comp17::decode(&buf4), c17);

        let ac = Elem::<AesComp16>::const_from_components(black_box([
            Elem::<Aes8>::from_raw(0x12),
            Elem::<Aes8>::from_raw(0x34),
        ]));
        let mut buf2 = [0u8; 2];
        AesComp16::encode(&mut buf2, ac);
        assert_eq!(AesComp16::decode(&buf2), ac);
        assert_eq!(ac.cmp(&Elem::<AesComp16>::ONE), Ordering::Greater);
        assert_eq!(ac.to_residue(), None);

        let fp8 = Elem::<FanPaar8>::const_from_packed_u8(black_box(0x5A));
        let r16 = Elem::<Rijndael16>::const_from_packed_u16(black_box(0x1234));
        let r32 = Elem::<Rijndael32>::const_from_packed_u32(black_box(0x1234_5678));
        let r64 = Elem::<Rijndael64>::const_from_packed_u64(black_box(0x0123_4567_89ab_cdef));
        assert_eq!(fp8.to_raw(), 0x5A);
        assert_eq!(r16.to_raw(), 0x1234);
        assert_eq!(r32.to_raw(), 0x1234_5678);
        assert_eq!(r64.to_raw(), 0x0123_4567_89ab_cdef);

        // `M31Gen2` (`D = 2` with `rel[1] != 0`) and `M31Cube` (`D = 3` general EEA `inv`, `from_index`/`to_index`)
        let g2 = <M31Gen2 as ExtensionField<2>>::from_components([
            Elem::<Mersenne31>::from_raw(4),
            Elem::<Mersenne31>::from_raw(7),
        ]);
        assert_eq!(g2 * g2.inv(), Elem::<M31Gen2>::ONE);
        assert_eq!(-g2 + g2, Elem::<M31Gen2>::ZERO);
        assert_eq!(g2.frobenius(0), g2);
        assert_eq!(g2.frobenius(1), g2.pow(Mersenne31::ORDER));

        let c3 = Elem::<M31Cube>::const_from_components(black_box([
            Elem::<Mersenne31>::from_raw(2),
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(5),
        ]));
        let c3_const = Elem::<M31Cube>::const_from_components(black_box([
            Elem::<Mersenne31>::from_raw(9),
            Elem::<Mersenne31>::ZERO,
            Elem::<Mersenne31>::ZERO,
        ]));
        assert_eq!(c3 * c3.inv(), Elem::<M31Cube>::ONE);
        assert_eq!(c3_const * c3_const.inv(), Elem::<M31Cube>::ONE);
        assert_eq!(Elem::<M31Cube>::ZERO.inv(), Elem::<M31Cube>::ZERO);
        assert_eq!(c3_const.to_residue(), Some(9));
        assert_eq!(c3.to_residue(), None);
        let idx = c3.to_index();
        assert_eq!(Elem::<M31Cube>::from_index(&idx), Ok(c3));
        assert_eq!(Elem::<M31Cube>::from_index(M31Cube::ORDER), Err(RangeError));
        let _ = c3.trace();
        let _ = c3.norm();

        let mut text = StackBuf::new();
        write!(text, "{c3:?} {c3} {c5:?} {c5} {r16:?} {r16}").unwrap();
        assert_ne!(text.as_str(), "");
    }

    #[test]
    fn extension_trait_ops_and_storage_edge_paths() {
        let c5_z = Elem::<Gf1Comp5>::ZERO;
        let c5_a = Elem::<Gf1Comp5>::from_raw([1, 0, 1, 0, 1]);
        assert_eq!(c5_a.to_raw(), [1, 0, 1, 0, 1]);
        assert_eq!(-c5_a, c5_a);
        assert_eq!(c5_a.cmp(&c5_z), Ordering::Greater);
        assert_eq!(c5_a.cmp(&c5_a), Ordering::Equal);
        let mut h = SimpleHasher(13);
        c5_a.hash(&mut h);
        assert_ne!(h.finish(), 13);
        assert_eq!(
            Elem::<Gf1Comp5>::from_nat_mod_char(3u64),
            Elem::<Gf1Comp5>::ONE
        );
        let idx5 = c5_a.to_index();
        assert_eq!(Elem::<Gf1Comp5>::from_index(u64::from(idx5)), Ok(c5_a));
        assert_eq!(c5_z.to_index(), 0);
        assert_eq!(c5_z.norm(), Elem::<Gf1>::ZERO);
        assert_eq!(c5_a.norm(), Elem::<Gf1>::ONE);
        assert_eq!(c5_a.frobenius(0), c5_a);
        let _ = c5_a.frobenius(2);
        let _ = c5_a.trace();

        let r16_a = Elem::<Rijndael16>::from_raw(0x1234);
        let r16_z = Elem::<Rijndael16>::ZERO;
        assert_eq!(r16_a.cmp(&r16_z), Ordering::Greater);
        assert_eq!(r16_a.cmp(&r16_a), Ordering::Equal);
        r16_a.hash(&mut h);
        assert_eq!(r16_z.to_index(), 0);
        assert_eq!(
            Elem::<Rijndael16>::from_index(u64::from(r16_a.to_index())),
            Ok(r16_a)
        );
        assert_eq!(Rijndael16::decode_elem_bytes(&[0x34, 0x12]), r16_a);
        let mut out_b = [0u8; 2];
        Rijndael16::encode_elem_bytes(&mut out_b, r16_a);
        assert_eq!(out_b, [0x34, 0x12]);

        let c3 = Elem::<M31Cube>::const_from_components([
            Elem::<Mersenne31>::from_raw(2),
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(5),
        ]);
        assert_eq!(c3.to_raw(), [2, 3, 5]);
        assert_eq!(
            Elem::<M31Cube>::from_nat_mod_char(7u64),
            Elem::<M31Cube>::const_from_components([
                Elem::<Mersenne31>::from_raw(7),
                Elem::<Mersenne31>::ZERO,
                Elem::<Mersenne31>::ZERO,
            ])
        );
        let c3_z = Elem::<M31Cube>::ZERO;
        assert_eq!(c3_z.to_index(), crate::Uint::ZERO);
        assert_eq!(c3.cmp(&c3), Ordering::Equal);
    }

    fn verify_generic_field_ops<F: FieldBuffer>(samples: &[Elem<F>]) {
        assert_eq!(
            <Elem<F> as FieldElem>::inv(Elem::<F>::ZERO),
            Elem::<F>::ZERO
        );
        for &a in samples {
            for &b in samples {
                assert_eq!(a + b, a - b);
                let prod = a * b;
                if b.is_zero() {
                    assert_eq!(prod, Elem::<F>::ZERO);
                } else {
                    let b_inv = <Elem<F> as FieldElem>::inv(b);
                    assert_eq!(b * b_inv, Elem::<F>::ONE);
                    assert_eq!((a * b) * b_inv, a);
                    assert_eq!(prod / b, a);
                }
            }
        }
    }

    macro_rules! verify_shipped_tower {
        ($field:ty, $vals:expr) => {{
            let elems = $vals.map(Elem::<$field>::from_raw);
            verify_generic_field_ops(&elems);
            for &a in &elems {
                assert_eq!(<Elem<$field> as FieldElem>::inv(a), a.inv());
                for &b in &elems {
                    assert_eq!(a + b, a.add(b));
                    assert_eq!(a - b, a.sub(b));
                    assert_eq!(a * b, a.mul(b));
                }
            }
        }};
        ($field:ty, $user:ty, $vals:expr) => {{
            verify_shipped_tower!($field, $vals);
            for &raw_a in &$vals {
                let a = Elem::<$field>::from_raw(raw_a);
                let ua = Elem::<$user>::from_raw(raw_a);
                assert_eq!(
                    <Elem<$user> as FieldElem>::inv(ua).to_raw(),
                    a.inv().to_raw()
                );
                for &raw_b in &$vals {
                    let b = Elem::<$field>::from_raw(raw_b);
                    let ub = Elem::<$user>::from_raw(raw_b);
                    assert_eq!((ua * ub).to_raw(), a.mul(b).to_raw());
                }
            }
        }};
    }

    #[test]
    fn scalar_fast_classification_covers_all_variants() {
        const {
            assert!(matches!(
                classify_scalar_fast(&Gf1::DESC),
                ExtScalarFast::None
            ));
            assert!(matches!(
                classify_scalar_fast(&FanPaar8::DESC),
                ExtScalarFast::FanPaar8
            ));
            assert!(matches!(
                classify_scalar_fast(&FanPaar16::DESC),
                ExtScalarFast::FanPaar16
            ));
            assert!(matches!(
                classify_scalar_fast(&FanPaar32::DESC),
                ExtScalarFast::FanPaar32
            ));
            assert!(matches!(
                classify_scalar_fast(&FanPaar64::DESC),
                ExtScalarFast::FanPaar64
            ));
            assert!(matches!(
                classify_scalar_fast(&Rijndael16::DESC),
                ExtScalarFast::Rijndael16
            ));
            assert!(matches!(
                classify_scalar_fast(&Rijndael32::DESC),
                ExtScalarFast::Rijndael32
            ));
            assert!(matches!(
                classify_scalar_fast(&Rijndael64::DESC),
                ExtScalarFast::Rijndael64
            ));
            assert!(matches!(
                classify_scalar_fast(&UserFp8::DESC),
                ExtScalarFast::FanPaar8
            ));
            assert!(matches!(
                classify_scalar_fast(&UserRij16::DESC),
                ExtScalarFast::Rijndael16
            ));
            assert!(matches!(
                classify_scalar_fast(&OverNorm::DESC),
                ExtScalarFast::None
            ));
            assert!(matches!(
                classify_scalar_fast(&AesComp16::DESC),
                ExtScalarFast::None
            ));
            assert!(matches!(
                classify_scalar_fast(&FanPaar2::DESC),
                ExtScalarFast::None
            ));
            assert!(matches!(
                classify_scalar_fast(&FanPaar4::DESC),
                ExtScalarFast::None
            ));
            assert!(matches!(
                classify_scalar_fast(&UserRs16::DESC),
                ExtScalarFast::None
            ));
            assert!(matches!(
                classify_scalar_fast(&UserCustom32::DESC),
                ExtScalarFast::None
            ));
        }

        let cases = [
            (&Gf1::DESC, ExtScalarFast::None),
            (&Aes8::DESC, ExtScalarFast::None),
            (&Mersenne31::DESC, ExtScalarFast::None),
            (&AesComp16::DESC, ExtScalarFast::None),
            (&QuadMersenne31::DESC, ExtScalarFast::None),
            (&FanPaar2::DESC, ExtScalarFast::None),
            (&FanPaar4::DESC, ExtScalarFast::None),
            (&OverNorm::DESC, ExtScalarFast::None),
            (&UserRs16::DESC, ExtScalarFast::None),
            (&UserCustom32::DESC, ExtScalarFast::None),
            (&FanPaar8::DESC, ExtScalarFast::FanPaar8),
            (&UserFp8::DESC, ExtScalarFast::FanPaar8),
            (&FanPaar16::DESC, ExtScalarFast::FanPaar16),
            (&FanPaar32::DESC, ExtScalarFast::FanPaar32),
            (&FanPaar64::DESC, ExtScalarFast::FanPaar64),
            (&Rijndael16::DESC, ExtScalarFast::Rijndael16),
            (&UserRij16::DESC, ExtScalarFast::Rijndael16),
            (&Rijndael32::DESC, ExtScalarFast::Rijndael32),
            (&Rijndael64::DESC, ExtScalarFast::Rijndael64),
        ];
        for (desc, expected) in cases {
            assert_eq!(classify_scalar_fast(black_box(desc)), expected);
        }
    }

    #[test]
    fn scalar_fast_arithmetic_matches_const_and_generic_oracles() {
        for x in 0..=u8::MAX {
            assert_eq!(
                aes8_inv_fast(black_box(x)),
                Elem::<Aes8>::from_raw(x).inv().to_raw()
            );
            assert_eq!(
                fp8_inv_fast(black_box(x)),
                Elem::<FanPaar8>::from_raw(x).inv().to_raw()
            );
            assert_eq!(
                fp8_mul_alpha_fast(black_box(x)),
                Elem::<FanPaar8>::from_raw(x).mul_alpha().to_raw()
            );
            let y = x.wrapping_mul(179) ^ 0x5A;
            assert_eq!(
                aes8_mul_fast(black_box(x), black_box(y)),
                Elem::<Aes8>::from_raw(x)
                    .mul(Elem::<Aes8>::from_raw(y))
                    .to_raw()
            );
            assert_eq!(
                fp8_mul_fast(black_box(x), black_box(y)),
                Elem::<FanPaar8>::from_raw(x)
                    .mul(Elem::<FanPaar8>::from_raw(y))
                    .to_raw()
            );
        }

        let vals8 = [0u8, 1, 0x02, 0x10, 0x53, 0xA7, 0xFF];
        let vals16 = [0u16, 1, 0x0020, 0x0108, 0x2000, 0x5A3C, 0xBEEF, 0xFFFF];
        let vals32 = [
            0u32,
            1,
            0x0001_0000,
            0x2000_0000,
            0x1234_5678,
            0xDEAD_BEEF,
            u32::MAX,
        ];
        let vals64 = [
            0u64,
            1,
            0x0001_0000_0000_0000,
            0x2000_0000_0000_0000,
            0x0123_4567_89AB_CDEF,
            0xDEAD_BEEF_CAFE_BABE,
            u64::MAX,
        ];

        verify_shipped_tower!(FanPaar8, UserFp8, vals8);
        verify_shipped_tower!(FanPaar16, vals16);
        verify_shipped_tower!(Rijndael16, UserRij16, vals16);
        verify_shipped_tower!(FanPaar32, vals32);
        verify_shipped_tower!(Rijndael32, vals32);
        verify_shipped_tower!(FanPaar64, vals64);
        verify_shipped_tower!(Rijndael64, vals64);

        // Packed fallback paths (`ExtScalarFast::None`).
        verify_generic_field_ops(&[0u8, 1, 2, 3].map(Elem::<FanPaar2>::from_raw));
        verify_generic_field_ops(&[0u8, 1, 5, 0x0F].map(Elem::<FanPaar4>::from_raw));
        verify_generic_field_ops(&[0u16, 1, 0x0102, 0xBEEF].map(Elem::<OverNorm>::from_raw));
        verify_generic_field_ops(&[0u16, 1, 0x0102, 0xBEEF].map(Elem::<UserRs16>::from_raw));
        verify_generic_field_ops(
            &[0u32, 1, 0x0001_0002, 0x1234_5678].map(Elem::<UserCustom32>::from_raw),
        );
    }
}
