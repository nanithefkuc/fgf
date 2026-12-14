//! Miri soundness verification for unsafe residue class **T** (`FieldSlice`)
//! and the hostile hand-written forged-spec no-UB firewall (SPEC-019 Req 14, 37, 53).
//!
//! No `unsafe` code is permitted in this test suite: forged specs operate
//! purely through safe `#[doc(hidden)]` trait implementations (`__private`) to
//! verify that invalid algebraic parameters can at worst panic or yield wrong
//! mathematical values, and never cause memory corruption or undefined behavior.

#![deny(unsafe_code)]
#![allow(missing_docs)]

use core::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::__private::{
    BinaryCantorSpec, BinaryNormalSpec, BinaryPolySpec, ComponentsStorage, DisplayKind,
    ExtensionSpec, GeneratorSpec, PackedStorage, PrimeSpec, TwoAdicRootSpec,
    fingerprint_binary_cantor, fingerprint_binary_normal, fingerprint_binary_poly,
};
use fgf::binary::{Aes8, Cantor, Gf1, Normal, Polynomial};
use fgf::extension::{Extension, ExtensionField, QuadMersenne31};
use fgf::maps::{Embedding, ImageError, Isomorphism};
use fgf::ops::{Coeff, FieldSlice};
use fgf::prime::{Goldilocks, Mersenne31, Prime};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat, Uint, ops};
use fgf_core::descriptor::{Descriptor as CoreDesc, PrimePresentation, Storage as CoreStorage};
use fgf_core::fingerprint::{fingerprint_extension, fingerprint_prime};
use fgf_core::limb::{mont_n0, mont_r, mont_r2};

// ---------------------------------------------------------------------------
// Valid `field!` definitions covering every FieldSlice lane layout class
// ---------------------------------------------------------------------------

fgf::field! {
    /// Masked binary polynomial field (`STORAGE_BITS = 5`, `BYTES = 1`).
    pub Deg5 = binary(0x25);
    /// Masked binary polynomial field (`STORAGE_BITS = 12`, `BYTES = 2`).
    pub Deg12 = binary(0x1053);
    /// Bit-packed `Gf1` component extension (`STORAGE_BITS = 5`, `BYTES = 1`).
    pub Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0]);
    /// 255-bit prime (`2^255 - 19`, `Raw = Uint<4>`, `BYTES = 32`).
    pub P255 = prime(
        0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffed,
        probable_prime = true,
    );
}

// ---------------------------------------------------------------------------
// Deterministic test helpers
// ---------------------------------------------------------------------------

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

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut h = SimpleHasher(0xcbf2_9ce4_8422_2325);
    value.hash(&mut h);
    h.finish()
}

fn sample_elems<F: Field>(count: usize, seed: u64) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed | 1;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut mix = Elem::<F>::ONE + Elem::<F>::ONE;
    for i in 0..count {
        let r = next_u64() % 23;
        let base = if Nat::from(r) < F::ORDER {
            Elem::<F>::from_index(Nat::from(r)).unwrap_or(Elem::<F>::ONE)
        } else {
            Elem::<F>::ONE
        };
        let e = match i % 5 {
            0 => Elem::<F>::ZERO,
            1 => Elem::<F>::ONE,
            2 => base,
            _ => {
                mix = mix * (base + Elem::<F>::ONE) + Elem::<F>::ONE;
                mix
            }
        };
        out.push(e);
    }
    out
}

fn pack_vec<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut bytes = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut bytes, elems);
    bytes
}

// ---------------------------------------------------------------------------
// 1. Unsafe residue class T (`FieldSlice`) comprehensive Miri suite
// ---------------------------------------------------------------------------

fn verify_class_t_for_field<F: FieldBuffer>(non_canonical_lane: &[u8], canonical_equiv: Elem<F>) {
    assert_eq!(non_canonical_lane.len(), F::BYTES);
    let len = if cfg!(miri) { 5 } else { 9 };
    let elems_a = sample_elems::<F>(len, 0x1111_0001 ^ (F::BYTES as u64));
    let elems_b = sample_elems::<F>(len, 0x2222_0002 ^ (F::BYTES as u64));
    let elems_c = sample_elems::<F>(len, 0x3333_0003 ^ (F::BYTES as u64));

    let bytes_a = pack_vec::<F>(&elems_a);
    let bytes_b = pack_vec::<F>(&elems_b);
    let bytes_c = pack_vec::<F>(&elems_c);

    // Unaligned backing offsets +1, +3, +7 with canary bytes surrounding the view.
    for &offset in &[1usize, 3, 7] {
        let total = len * F::BYTES;
        let pad_after = 11usize;
        let mut backing_dst = vec![0xA5u8; offset + total + pad_after];
        let mut backing_tmp = vec![0x5Au8; offset + total + pad_after];
        backing_dst[offset..offset + total].copy_from_slice(&bytes_a);
        backing_tmp[offset..offset + total].copy_from_slice(&bytes_b);

        // Empty slice at unaligned offset: `from_bytes` / `from_bytes_mut`, splits, chunks, `set`.
        {
            let empty_imm = FieldSlice::<F>::from_bytes(&backing_tmp[offset..offset]);
            assert_eq!(empty_imm.len(), 0);
            assert!(empty_imm.is_empty());
            assert_eq!(empty_imm.as_bytes().len(), 0);
            let (l0, r0) = empty_imm.split_at(0);
            assert!(l0.is_empty() && r0.is_empty());
            assert_eq!(empty_imm.chunks_exact(1).count(), 0);
            assert!(empty_imm.chunks_exact(1).remainder().is_empty());
            assert_eq!(&empty_imm[0..0], empty_imm);

            let empty_mut = FieldSlice::<F>::from_bytes_mut(&mut backing_dst[offset..offset]);
            assert!(empty_mut.is_empty());
            let (ml, mr) = empty_mut.split_at_mut(0);
            assert!(ml.is_empty() && mr.is_empty());
            assert_eq!(empty_mut.chunks_exact_mut(2).into_remainder().len(), 0);
            empty_mut.copy_from(empty_imm);
            empty_mut.set(-empty_imm);
            empty_mut.set(empty_imm + empty_imm);
            *empty_mut += Elem::<F>::ONE;
            let _ = &mut empty_mut[0..0];
        }
        // Restoring `bytes_a` after empty view check isn't needed since nothing mutated `offset..offset`.

        // Full unaligned slice: decode_at, encode_at, split_at_mut, chunks_exact_mut, IndexMut.
        {
            let slice_b = FieldSlice::<F>::from_bytes(&backing_tmp[offset..offset + total]);
            let slice_c = FieldSlice::<F>::from_bytes(&bytes_c);
            let slice_dst =
                FieldSlice::<F>::from_bytes_mut(&mut backing_dst[offset..offset + total]);

            for (i, &expected) in elems_a.iter().enumerate() {
                assert_eq!(slice_dst.decode_at(i), expected);
            }
            assert_eq!(slice_dst.len(), len);
            assert!(!slice_dst.is_empty());

            // `split_at` and `split_at_mut` across 0, mid, len.
            for mid in [0usize, 1, len / 2, len] {
                let (imm_l, imm_r) = slice_b.split_at(mid);
                assert_eq!(imm_l.len(), mid);
                assert_eq!(imm_r.len(), len - mid);

                let (mut_l, mut_r) = slice_dst.split_at_mut(mid);
                if !mut_l.is_empty() {
                    let prev = mut_l.decode_at(0);
                    mut_l.encode_at(0, elems_c[0]);
                    assert_eq!(mut_l.decode_at(0), elems_c[0]);
                    mut_l.encode_at(0, prev);
                }
                if !mut_r.is_empty() {
                    let prev = mut_r.decode_at(0);
                    mut_r.encode_at(0, elems_b[mid]);
                    assert_eq!(mut_r.decode_at(0), elems_b[mid]);
                    mut_r.encode_at(0, prev);
                }
            }

            // `chunks_exact` and `chunks_exact_mut` + `remainder` / `into_remainder`.
            {
                let mut chunks_mut = slice_dst.chunks_exact_mut(2);
                let mut idx = 0usize;
                for chunk in &mut chunks_mut {
                    assert_eq!(chunk.len(), 2);
                    *chunk += elems_a[idx];
                    idx += 2;
                }
                let rem = chunks_mut.into_remainder();
                assert_eq!(rem.len(), len % 2);
                if !rem.is_empty() {
                    *rem -= elems_a[len - 1];
                }
                // Re-encode original `elems_a` via `IndexMut` and `encode_at`.
                let sub = &mut slice_dst[0..len];
                for (i, &val) in elems_a.iter().enumerate() {
                    sub.encode_at(i, val);
                }
            }

            // `chunks_exact` immutable verification.
            let imm_chunks = slice_b.chunks_exact(2);
            assert_eq!(imm_chunks.remainder().len(), len % 2);
            assert_eq!(imm_chunks.count(), len / 2);

            // `PartialEq` / `Eq` on aliased non-canonical lanes vs canonical encodings.
            let mut alias_buf = vec![0xFFu8; offset + F::BYTES + 3];
            let mut canon_buf = vec![0x00u8; offset + F::BYTES + 3];
            alias_buf[offset..offset + F::BYTES].copy_from_slice(non_canonical_lane);
            F::encode(&mut canon_buf[offset..offset + F::BYTES], canonical_equiv);

            let alias_slice = FieldSlice::<F>::from_bytes(&alias_buf[offset..offset + F::BYTES]);
            let canon_slice = FieldSlice::<F>::from_bytes(&canon_buf[offset..offset + F::BYTES]);
            assert_eq!(alias_slice, canon_slice);
            assert_eq!(alias_slice.decode_at(0), canonical_equiv);
            assert_ne!(alias_slice, slice_b); // length 1 != len (5 or 9)

            // `copy_from` preserves non-canonical bytes verbatim.
            let mut copy_dst_buf = vec![0x3Cu8; offset + F::BYTES + 3];
            {
                let copy_dst =
                    FieldSlice::<F>::from_bytes_mut(&mut copy_dst_buf[offset..offset + F::BYTES]);
                copy_dst.copy_from(alias_slice);
            }
            assert_eq!(&copy_dst_buf[offset..offset + F::BYTES], non_canonical_lane);

            // `FieldSlice::set(expr)` + compound operators + `ops::*` parity on unaligned slice.
            let c0 = elems_c[1] + Elem::<F>::ONE;
            let c1 = elems_c[2];
            let prep = Coeff::<F>::new(c0);

            slice_dst.set(slice_b + c0 * slice_c);
            let mut expected = vec![0u8; total];
            ops::mul_into_gather::<F>(
                &mut expected,
                &[Elem::<F>::ONE, c0],
                &[slice_b.as_bytes(), slice_c.as_bytes()],
            );
            assert_eq!(slice_dst.as_bytes(), expected.as_slice());

            *slice_dst += &prep * slice_b;
            ops::mul_add_with::<F>(&mut expected, &prep, slice_b.as_bytes());
            assert_eq!(slice_dst.as_bytes(), expected.as_slice());

            slice_dst.set(-slice_b);
            ops::mul_into::<F>(&mut expected, -Elem::<F>::ONE, slice_b.as_bytes());
            assert_eq!(slice_dst.as_bytes(), expected.as_slice());

            slice_dst.set(slice_b - slice_c);
            ops::sub_into::<F>(&mut expected, slice_b.as_bytes(), slice_c.as_bytes());
            assert_eq!(slice_dst.as_bytes(), expected.as_slice());

            slice_dst.set(slice_b * slice_c);
            ops::mul_elementwise_into::<F>(&mut expected, slice_b.as_bytes(), slice_c.as_bytes());
            assert_eq!(slice_dst.as_bytes(), expected.as_slice());

            slice_dst.set(slice_b / slice_c);
            ops::div_elementwise_into::<F>(&mut expected, slice_b.as_bytes(), slice_c.as_bytes());
            assert_eq!(slice_dst.as_bytes(), expected.as_slice());

            // 8-term Combination and -= Combination.
            let comb8 = slice_b + c0 * slice_c - c1 * slice_b + slice_c - slice_b
                + c0 * slice_b
                + c1 * slice_c
                + slice_b;
            slice_dst.set(comb8);
            *slice_dst -= c0 * slice_b - slice_c;
            *slice_dst /= c0 + Elem::<F>::ONE;
            *slice_dst *= c0;
            *slice_dst += Elem::<F>::ONE;
            *slice_dst -= Elem::<F>::ONE;

            // IndexMut sub-range mutation.
            let sub_mut = &mut slice_dst[1..len - 1];
            *sub_mut += &slice_b[1..len - 1];
            sub_mut.set(&slice_c[1..len - 1] - &slice_b[1..len - 1]);
        }

        // Verify canary guard bytes before and after the unaligned window remained intact.
        assert!(backing_dst[..offset].iter().all(|&b| b == 0xA5));
        assert!(backing_dst[offset + total..].iter().all(|&b| b == 0xA5));
        assert!(backing_tmp[..offset].iter().all(|&b| b == 0x5A));
        assert!(backing_tmp[offset + total..].iter().all(|&b| b == 0x5A));
    }

    // E3 panic-before-mutation checks on FieldSlice under Miri.
    if F::BYTES > 1 {
        let bad = vec![0xAAu8; F::BYTES + 1];
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = FieldSlice::<F>::from_bytes(&bad);
            }))
            .is_err()
        );
        let mut bad_mut = bad.clone();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = FieldSlice::<F>::from_bytes_mut(&mut bad_mut);
            }))
            .is_err()
        );
        assert_eq!(bad_mut, bad);
    }

    let mut dst = vec![0x77u8; 2 * F::BYTES];
    let other = vec![0x11u8; 3 * F::BYTES];
    let sentinel = dst.clone();
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let d = FieldSlice::<F>::from_bytes_mut(&mut dst);
            let o = FieldSlice::<F>::from_bytes(&other);
            d.copy_from(o);
        }))
        .is_err()
    );
    assert_eq!(dst, sentinel);

    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let d = FieldSlice::<F>::from_bytes_mut(&mut dst);
            let o = FieldSlice::<F>::from_bytes(&other);
            d.set(-o);
        }))
        .is_err()
    );
    assert_eq!(dst, sentinel);

    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let d = FieldSlice::<F>::from_bytes_mut(&mut dst);
            d.encode_at(2, Elem::<F>::ONE);
        }))
        .is_err()
    );
    assert_eq!(dst, sentinel);
}

#[test]
fn class_t_field_slice_miri_soundness() {
    // Primes: Mersenne31 (`p = 0x7FFF_FFFF`), Goldilocks (`p`), P255 (`2^255 - 19`).
    let m31_alias = 0x7FFF_FFFFu32.to_le_bytes(); // p ≡ 0 (mod p)
    verify_class_t_for_field::<Mersenne31>(&m31_alias, Elem::<Mersenne31>::ZERO);

    let gld_alias = 0xFFFF_FFFF_0000_0001u64.to_le_bytes(); // p ≡ 0 (mod p)
    verify_class_t_for_field::<Goldilocks>(&gld_alias, Elem::<Goldilocks>::ZERO);

    let p255_mod: [u64; 4] = [
        0xFFFF_FFFF_FFFF_FFED,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
    ];
    let mut p255_alias = [0u8; 32];
    Uint::from_limbs(p255_mod).to_le_bytes_into(&mut p255_alias);
    verify_class_t_for_field::<P255>(&p255_alias, Elem::<P255>::ZERO);

    // Binary: Aes8 (1B unmasked), Deg5 (1B masked), Deg12 (2B masked).
    verify_class_t_for_field::<Aes8>(&[0x53], Elem::<Aes8>::from_raw(0x53));
    verify_class_t_for_field::<Deg5>(&[0b1110_0101], Elem::<Deg5>::from_raw(0b0_0101));
    verify_class_t_for_field::<Deg12>(&[0x34, 0xF2], Elem::<Deg12>::from_raw(0x0234));

    // Extensions: QuadMersenne31 (8B), Gf1Comp5 (1B masked ComponentsStorage over Gf1).
    let mut qm_alias = [0u8; 8];
    qm_alias[..4].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    qm_alias[4..8].copy_from_slice(&0x8000_0000u32.to_le_bytes()); // 2^31 ≡ 1 mod (2^31 - 1)
    verify_class_t_for_field::<QuadMersenne31>(&qm_alias, Elem::<QuadMersenne31>::I);

    verify_class_t_for_field::<Gf1Comp5>(&[0b1110_0001], Elem::<Gf1Comp5>::ONE);
}

// ---------------------------------------------------------------------------
// 2. Hostile hand-written forged-spec no-UB firewall (Req 14, 53)
// ---------------------------------------------------------------------------

const fn mont_r_u64(p: u64) -> u64 {
    ((1u128 << 64) % (p as u128)) as u64
}
const fn mont_r2_u64(p: u64) -> u64 {
    let r = mont_r_u64(p) as u128;
    ((r * r) % (p as u128)) as u64
}
const fn mont_r_arr<const L: usize>(m: [u64; L]) -> [u64; L] {
    let mut out = [0u64; L];
    mont_r(&mut out, &m);
    out
}
const fn mont_r2_arr<const L: usize>(m: [u64; L]) -> [u64; L] {
    let mut out = [0u64; L];
    mont_r2(&mut out, &m);
    out
}

/// Hostile forged PrimeSpec<u8>: COMPOSITE modulus 15, bogus GENERATOR = 1 (order 1).
struct ForgedPrime15Spec;
impl PrimeSpec<u8> for ForgedPrime15Spec {
    const NAME: &'static str = "ForgedComposite15";
    const MODULUS: u8 = 15;
    const MONT_N0: u64 = mont_n0(15);
    const MONT_R: u8 = mont_r_u64(15) as u8;
    const MONT_R2: u8 = mont_r2_u64(15) as u8;
    const TWO_ADICITY: u32 = 1;
    const GENERATOR: Option<u8> = Some(1);
    const TWO_ADIC_ROOT: Option<u8> = Some(14);
    const FINGERPRINT: u128 = fingerprint_prime(
        b"ForgedComposite15",
        &[15],
        8,
        1,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &[Self::MONT_R as u64],
        &[Self::MONT_R2 as u64],
        1,
        Some(&[1]),
        Some(&[14]),
    );
}
type ForgedPrime15 = Prime<ForgedPrime15Spec, u8>;
impl GeneratorSpec<ForgedPrime15> for ForgedPrime15Spec {
    const GENERATOR: Elem<ForgedPrime15> = Elem::<ForgedPrime15>::from_raw(1);
}
impl TwoAdicRootSpec<ForgedPrime15> for ForgedPrime15Spec {
    const TWO_ADIC_ROOT: Elem<ForgedPrime15> = Elem::<ForgedPrime15>::from_raw(14);
}

/// Hostile forged PrimeSpec<Uint<2>>: COMPOSITE 65-bit modulus `2^64 + 17 = 3 * 6148914691236517211`,
/// bogus GENERATOR = 1, bogus TWO_ADIC_ROOT = 1 (even though `TWO_ADICITY = 4`).
const COMP_WIDE_LIMBS: [u64; 2] = [17, 1];
struct ForgedPrimeWideCompSpec;
impl PrimeSpec<Uint<2>> for ForgedPrimeWideCompSpec {
    const NAME: &'static str = "ForgedCompositeWide";
    const MODULUS: Uint<2> = Uint::from_limbs(COMP_WIDE_LIMBS);
    const MONT_N0: u64 = mont_n0(17);
    const MONT_R: Uint<2> = Uint::from_limbs(mont_r_arr(COMP_WIDE_LIMBS));
    const MONT_R2: Uint<2> = Uint::from_limbs(mont_r2_arr(COMP_WIDE_LIMBS));
    const TWO_ADICITY: u32 = 4;
    const GENERATOR: Option<Uint<2>> = Some(Uint::from_u128(1));
    const TWO_ADIC_ROOT: Option<Uint<2>> = Some(Uint::from_u128(1));
    const FINGERPRINT: u128 = fingerprint_prime(
        b"ForgedCompositeWide",
        &COMP_WIDE_LIMBS,
        128,
        2,
        PrimePresentation::Residue,
        Self::MONT_N0,
        &Self::MONT_R.to_limbs(),
        &Self::MONT_R2.to_limbs(),
        4,
        Some(&[1, 0]),
        Some(&[1, 0]),
    );
}
type ForgedPrimeWideComp = Prime<ForgedPrimeWideCompSpec, Uint<2>>;
impl GeneratorSpec<ForgedPrimeWideComp> for ForgedPrimeWideCompSpec {
    const GENERATOR: Elem<ForgedPrimeWideComp> = Elem::<ForgedPrimeWideComp>::ONE;
}
impl TwoAdicRootSpec<ForgedPrimeWideComp> for ForgedPrimeWideCompSpec {
    const TWO_ADIC_ROOT: Elem<ForgedPrimeWideComp> = Elem::<ForgedPrimeWideComp>::ONE;
}

/// Hostile forged BinaryPolySpec<u8>: REDUCIBLE `0x15 = (x^2 + x + 1)^2` (deg 4, exercises elementwise ops).
struct ForgedPoly4Spec;
impl BinaryPolySpec<u8> for ForgedPoly4Spec {
    const NAME: &'static str = "ForgedReduciblePoly4";
    const DEGREE: u32 = 4;
    const POLY: u128 = 0x15;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_poly(b"ForgedReduciblePoly4", 4, 0x15, 8, Some(1));
}
type ForgedPoly4 = Polynomial<ForgedPoly4Spec, u8>;

/// Hostile forged BinaryPolySpec<u8>: REDUCIBLE `0x107 = (x + 1)(x^7 + x^6 + ... + 1)`, bogus GENERATOR = 1.
struct ForgedPoly8Spec;
impl BinaryPolySpec<u8> for ForgedPoly8Spec {
    const NAME: &'static str = "ForgedReduciblePoly8";
    const DEGREE: u32 = 8;
    const POLY: u128 = 0x107;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 =
        fingerprint_binary_poly(b"ForgedReduciblePoly8", 8, 0x107, 8, Some(1));
}
type ForgedPoly8 = Polynomial<ForgedPoly8Spec, u8>;
impl GeneratorSpec<ForgedPoly8> for ForgedPoly8Spec {
    const GENERATOR: Elem<ForgedPoly8> = Elem::<ForgedPoly8>::from_raw(1);
}

/// Hostile forged BinaryPolySpec<u16>: REDUCIBLE degree-12 `0x1005 = (x^6 + x + 1)^2` (zero-divisors + padding).
struct ForgedPoly12Spec;
impl BinaryPolySpec<u16> for ForgedPoly12Spec {
    const NAME: &'static str = "ForgedReduciblePoly12";
    const DEGREE: u32 = 12;
    const POLY: u128 = 0x1005;
    const GENERATOR: Option<u16> = Some(2);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 =
        fingerprint_binary_poly(b"ForgedReduciblePoly12", 12, 0x1005, 16, Some(2));
}
type ForgedPoly12 = Polynomial<ForgedPoly12Spec, u16>;
impl GeneratorSpec<ForgedPoly12> for ForgedPoly12Spec {
    const GENERATOR: Elem<ForgedPoly12> = Elem::<ForgedPoly12>::from_raw(2);
}

/// Hostile forged BinaryNormalSpec<u8>: non-normal ELEMENT = 0, bogus invertible swap matrix, reducible poly `0x105`.
const BOGUS_SWAP_TO: [u8; 8] = [2, 1, 4, 8, 16, 32, 64, 128];
struct ForgedNormal8Spec;
impl BinaryNormalSpec<u8> for ForgedNormal8Spec {
    const NAME: &'static str = "ForgedBogusNormal8";
    const DEGREE: u32 = 8;
    const POLY: u128 = 0x105;
    const ELEMENT: u8 = 0;
    const TO_BASE: [u8; 8] = BOGUS_SWAP_TO;
    const FROM_BASE: [u8; 8] = BOGUS_SWAP_TO;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_normal(
        b"ForgedBogusNormal8",
        8,
        0x105,
        0,
        &BOGUS_SWAP_TO,
        &BOGUS_SWAP_TO,
        Some(1),
    );
}
type ForgedNormal8 = Normal<ForgedNormal8Spec, u8>;

/// Hostile forged BinaryCantorSpec<u8>: degree 4 reducible `0x15`, SEED = 0, bogus reversal matrix.
const BOGUS_REV4: [u8; 8] = [8, 4, 2, 1, 0, 0, 0, 0];
struct ForgedCantor4Spec;
impl BinaryCantorSpec<u8> for ForgedCantor4Spec {
    const NAME: &'static str = "ForgedBogusCantor4";
    const DEGREE: u32 = 4;
    const POLY: u128 = 0x15;
    const SEED: u8 = 0;
    const TO_BASE: [u8; 8] = BOGUS_REV4;
    const FROM_BASE: [u8; 8] = BOGUS_REV4;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_cantor(
        b"ForgedBogusCantor4",
        4,
        0x15,
        0,
        &BOGUS_REV4,
        &BOGUS_REV4,
        Some(1),
    );
}
type ForgedCantor4 = Cantor<ForgedCantor4Spec, u8>;

/// Hostile forged BinaryPolySpec<u8>: degree 3 reducible `0x9 = x^3 + 1`, `BYTES = 1`, `STORAGE_BITS = 3`.
struct ForgedPoly3Spec;
impl BinaryPolySpec<u8> for ForgedPoly3Spec {
    const NAME: &'static str = "ForgedReduciblePoly3";
    const DEGREE: u32 = 3;
    const POLY: u128 = 0x9;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_poly(b"ForgedReduciblePoly3", 3, 0x9, 8, Some(1));
}
type ForgedPoly3 = Polynomial<ForgedPoly3Spec, u8>;

/// Hostile forged BinaryPolySpec<u32>: degree 24 reducible `0x100_0001`, `BYTES = 4`, `STORAGE_BITS = 24`.
struct ForgedPoly24Spec;
impl BinaryPolySpec<u32> for ForgedPoly24Spec {
    const NAME: &'static str = "ForgedReduciblePoly24";
    const DEGREE: u32 = 24;
    const POLY: u128 = 0x100_0001;
    const GENERATOR: Option<u32> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 =
        fingerprint_binary_poly(b"ForgedReduciblePoly24", 24, 0x100_0001, 32, Some(1));
}
type ForgedPoly24 = Polynomial<ForgedPoly24Spec, u32>;

/// Hostile forged BinaryPolySpec<u64>: degree 48 reducible `0x1_0000_0000_0001`, `BYTES = 8`, `STORAGE_BITS = 48`.
struct ForgedPoly48Spec;
impl BinaryPolySpec<u64> for ForgedPoly48Spec {
    const NAME: &'static str = "ForgedReduciblePoly48";
    const DEGREE: u32 = 48;
    const POLY: u128 = 0x1_0000_0000_0001;
    const GENERATOR: Option<u64> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_poly(
        b"ForgedReduciblePoly48",
        48,
        0x1_0000_0000_0001,
        64,
        Some(1),
    );
}
type ForgedPoly48 = Polynomial<ForgedPoly48Spec, u64>;

/// Hostile forged BinaryNormalSpec<u8>: degree 4 reducible `0x15`, `ELEMENT = 0`,
/// asymmetric wrong basis tables (`TO_BASE != FROM_BASE`, `from_base(1) == 2 != 0xF`).
const BOGUS_ASYM4_TO: [u8; 8] = [2, 1, 12, 4, 0, 0, 0, 0];
const BOGUS_ASYM4_FROM: [u8; 8] = [2, 1, 8, 12, 0, 0, 0, 0];
struct ForgedNormal4AsymSpec;
impl BinaryNormalSpec<u8> for ForgedNormal4AsymSpec {
    const NAME: &'static str = "ForgedBogusNormal4Asym";
    const DEGREE: u32 = 4;
    const POLY: u128 = 0x15;
    const ELEMENT: u8 = 0;
    const TO_BASE: [u8; 8] = BOGUS_ASYM4_TO;
    const FROM_BASE: [u8; 8] = BOGUS_ASYM4_FROM;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_normal(
        b"ForgedBogusNormal4Asym",
        4,
        0x15,
        0,
        &BOGUS_ASYM4_TO,
        &BOGUS_ASYM4_FROM,
        Some(1),
    );
}
type ForgedNormal4Asym = Normal<ForgedNormal4AsymSpec, u8>;

/// Hostile forged BinaryCantorSpec<u8>: degree 8 reducible `0x105`, `SEED = 0`,
/// asymmetric wrong basis tables (`TO_BASE != FROM_BASE`).
const BOGUS_ASYM8_TO: [u8; 8] = [2, 1, 12, 4, 0x30, 0x10, 0xC0, 0x40];
const BOGUS_ASYM8_FROM: [u8; 8] = [2, 1, 8, 12, 0x20, 0x30, 0x80, 0xC0];
struct ForgedCantor8AsymSpec;
impl BinaryCantorSpec<u8> for ForgedCantor8AsymSpec {
    const NAME: &'static str = "ForgedBogusCantor8Asym";
    const DEGREE: u32 = 8;
    const POLY: u128 = 0x105;
    const SEED: u8 = 0;
    const TO_BASE: [u8; 8] = BOGUS_ASYM8_TO;
    const FROM_BASE: [u8; 8] = BOGUS_ASYM8_FROM;
    const GENERATOR: Option<u8> = Some(1);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = fingerprint_binary_cantor(
        b"ForgedBogusCantor8Asym",
        8,
        0x105,
        0,
        &BOGUS_ASYM8_TO,
        &BOGUS_ASYM8_FROM,
        Some(1),
    );
}
type ForgedCantor8Asym = Cantor<ForgedCantor8AsymSpec, u8>;

const fn core_m31_desc() -> CoreDesc {
    match CoreDesc::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold) {
        Ok(d) => d,
        Err(_) => panic!("valid m31 desc"),
    }
}
const fn core_aes8_desc() -> CoreDesc {
    match CoreDesc::polynomial(8, 0x11B) {
        Ok(d) => d,
        Err(_) => panic!("valid aes8 desc"),
    }
}

/// Hostile forged ExtensionSpec<2> over Mersenne31: nilpotent `t^2 = 0`, bogus `GROUP_ORDER = 0`,
/// mismatched `GeneratorSpec::GENERATOR = ZERO` vs `GENERATOR_WORDS = Some(&[0, 1])`.
struct ForgedExtNilpotentSpec;
impl ExtensionSpec<2> for ForgedExtNilpotentSpec {
    type Base = Mersenne31;
    type Storage = ComponentsStorage;
    type Int = u64;
    const GROUP_ORDER: Self::Int = 0; // Bogus (real ORDER - 1 = (2^31 - 1)^2 - 1)
    const NAME: &'static str = "ForgedNilpotentM31_2";
    const RELATION_WORDS: &'static [u64] = &[0, 0];
    const TWO_ADICITY: u32 = 32;
    const GENERATOR_WORDS: Option<&'static [u64]> = Some(&[0, 1]);
    const TWO_ADIC_ROOT_WORDS: Option<&'static [u64]> = Some(&[1, 0]);
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = {
        let desc = match core_m31_desc().append_extension_flat(2, &[0, 0], CoreStorage::Components)
        {
            Ok(d) => d,
            Err(_) => panic!("valid forged desc"),
        };
        fingerprint_extension(
            b"ForgedNilpotentM31_2",
            &desc,
            2,
            2,
            CoreStorage::Components,
            32,
            Some(&[0, 1]),
            Some(&[1, 0]),
        )
    };
}
type ForgedExtNilpotent = Extension<ForgedExtNilpotentSpec, 2>;
impl GeneratorSpec<ForgedExtNilpotent> for ForgedExtNilpotentSpec {
    const GENERATOR: Elem<ForgedExtNilpotent> = Elem::<ForgedExtNilpotent>::ZERO;
}
impl TwoAdicRootSpec<ForgedExtNilpotent> for ForgedExtNilpotentSpec {
    const TWO_ADIC_ROOT: Elem<ForgedExtNilpotent> = Elem::<ForgedExtNilpotent>::ONE;
}

/// Hostile forged ExtensionSpec<3> over Mersenne31: `t^3 = 0` (D >= 3 general Euclid zero-divisor), bogus GROUP_ORDER = 7.
struct ForgedExtCubicSpec;
impl ExtensionSpec<3> for ForgedExtCubicSpec {
    type Base = Mersenne31;
    type Storage = ComponentsStorage;
    type Int = Uint<2>;
    const GROUP_ORDER: Self::Int = Uint::from_u128(7); // Bogus
    const NAME: &'static str = "ForgedCubicM31_3";
    const RELATION_WORDS: &'static [u64] = &[0, 0, 0];
    const TWO_ADICITY: u32 = 1;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = {
        let desc =
            match core_m31_desc().append_extension_flat(3, &[0, 0, 0], CoreStorage::Components) {
                Ok(d) => d,
                Err(_) => panic!("valid forged desc"),
            };
        fingerprint_extension(
            b"ForgedCubicM31_3",
            &desc,
            3,
            3,
            CoreStorage::Components,
            1,
            None,
            None,
        )
    };
}
type ForgedExtCubic = Extension<ForgedExtCubicSpec, 3>;

/// Hostile forged ExtensionSpec<2> over Aes8 (`PackedStorage<u16>`): reducible `t^2 + t + 1 = 0` over GF(2^8), bogus GROUP_ORDER = 0.
struct ForgedExtPackedReducibleSpec;
impl ExtensionSpec<2> for ForgedExtPackedReducibleSpec {
    type Base = Aes8;
    type Storage = PackedStorage<u16>;
    type Int = u16;
    const GROUP_ORDER: Self::Int = 0; // Bogus
    const NAME: &'static str = "ForgedPackedReducible16";
    const RELATION_WORDS: &'static [u64] = &[1, 1];
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = {
        let desc = match core_aes8_desc().append_binary_extension_words(
            2,
            &[1, 1],
            CoreStorage::Packed { width: 16 },
        ) {
            Ok(d) => d,
            Err(_) => panic!("valid forged desc"),
        };
        fingerprint_extension(
            b"ForgedPackedReducible16",
            &desc,
            2,
            16,
            CoreStorage::Packed { width: 16 },
            0,
            None,
            None,
        )
    };
}
type ForgedExtPackedReducible = Extension<ForgedExtPackedReducibleSpec, 2>;

/// Hostile forged ExtensionSpec<5> over `Gf1` (`ComponentsStorage`): `t^5 = 0`, bogus GROUP_ORDER = 0.
struct ForgedExtGf1CompSpec;
impl ExtensionSpec<5> for ForgedExtGf1CompSpec {
    type Base = Gf1;
    type Storage = ComponentsStorage;
    type Int = u8;
    const GROUP_ORDER: Self::Int = 0; // Bogus
    const NAME: &'static str = "ForgedGf1Comp5";
    const RELATION_WORDS: &'static [u64] = &[0, 0, 0, 0, 0];
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = {
        let gf1_desc = CoreDesc::gf1();
        let desc =
            match gf1_desc.append_extension_flat(5, &[0, 0, 0, 0, 0], CoreStorage::Components) {
                Ok(d) => d,
                Err(_) => panic!("valid forged desc"),
            };
        fingerprint_extension(
            b"ForgedGf1Comp5",
            &desc,
            5,
            5,
            CoreStorage::Components,
            0,
            None,
            None,
        )
    };
}
type ForgedExtGf1Comp = Extension<ForgedExtGf1CompSpec, 5>;

/// Hostile forged ExtensionSpec<17> over `Gf1` (`ComponentsStorage`): `t^17 = 0`, `BYTES = 4`, `STORAGE_BITS = 17`.
const FORGED_REL_17: [u64; 17] = [0; 17];
struct ForgedExtGf1Comp17Spec;
impl ExtensionSpec<17> for ForgedExtGf1Comp17Spec {
    type Base = Gf1;
    type Storage = ComponentsStorage;
    type Int = u32;
    const GROUP_ORDER: Self::Int = 0; // Bogus
    const NAME: &'static str = "ForgedGf1Comp17";
    const RELATION_WORDS: &'static [u64] = &FORGED_REL_17;
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = {
        let gf1_desc = CoreDesc::gf1();
        let desc = match gf1_desc.append_extension_flat(17, &FORGED_REL_17, CoreStorage::Components)
        {
            Ok(d) => d,
            Err(_) => panic!("valid forged desc"),
        };
        fingerprint_extension(
            b"ForgedGf1Comp17",
            &desc,
            17,
            17,
            CoreStorage::Components,
            0,
            None,
            None,
        )
    };
}
type ForgedExtGf1Comp17 = Extension<ForgedExtGf1Comp17Spec, 17>;

/// Hostile forged ExtensionSpec<24> over `Gf1` (`ComponentsStorage`): `t^24 = 0`, `BYTES = 4`, `STORAGE_BITS = 24`.
const FORGED_REL_24: [u64; 24] = [0; 24];
struct ForgedExtGf1Comp24Spec;
impl ExtensionSpec<24> for ForgedExtGf1Comp24Spec {
    type Base = Gf1;
    type Storage = ComponentsStorage;
    type Int = u32;
    const GROUP_ORDER: Self::Int = 0; // Bogus
    const NAME: &'static str = "ForgedGf1Comp24";
    const RELATION_WORDS: &'static [u64] = &FORGED_REL_24;
    const TWO_ADICITY: u32 = 0;
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    const FINGERPRINT: u128 = {
        let gf1_desc = CoreDesc::gf1();
        let desc = match gf1_desc.append_extension_flat(24, &FORGED_REL_24, CoreStorage::Components)
        {
            Ok(d) => d,
            Err(_) => panic!("valid forged desc"),
        };
        fingerprint_extension(
            b"ForgedGf1Comp24",
            &desc,
            24,
            24,
            CoreStorage::Components,
            0,
            None,
            None,
        )
    };
}
type ForgedExtGf1Comp24 = Extension<ForgedExtGf1Comp24Spec, 24>;

// ---------------------------------------------------------------------------
// Firewall exercisers: scalar, FieldBuffer, ops, FieldSlice, maps
// ---------------------------------------------------------------------------

fn exercise_forged_elementwise_mul<F: FieldBuffer>(buf_a: &[u8], buf_b: &[u8]) {
    let mut dst = vec![0u8; buf_a.len()];
    ops::mul_elementwise_into::<F>(&mut dst, buf_a, buf_b);
    ops::mul_elementwise_assign::<F>(&mut dst, buf_b);
}

fn exercise_forged_field_no_ub<F: FieldBuffer>(
    probe_elems: &[Elem<F>],
    test_inv_on_all: bool,
    dirty_bytes: &[u8],
) -> (Vec<u8>, Vec<u8>) {
    // 1. Scalar arithmetic, conversions, formatting, hashing, ordering.
    for &x in probe_elems {
        for &y in probe_elems {
            let _ = x + y;
            let _ = x - y;
            let _ = x * y;
            let _ = -x;
            let _ = x.square();
            if test_inv_on_all || (!x.is_zero() && !y.is_zero()) {
                let _ = x.inv();
                let _ = x / y;
            }
            let _ = x == y;
            let _ = x.cmp(&y);
        }
        let _ = x.pow(0u64);
        let _ = x.pow(7u64);
        let _ = x.frobenius(1);
        let _ = catch_unwind(AssertUnwindSafe(|| x.trace()));
        let _ = catch_unwind(AssertUnwindSafe(|| x.norm()));
        let _ = x.to_residue();
        let _ = x.to_index();
        let _ = hash_of(&x);
        let _ = format!("{x} {x:?}");
        let raw = x.to_raw();
        let _ = Elem::<F>::from_raw(raw);
        let _ = Elem::<F>::from_nat_mod_char(Nat::from(99u64));
    }
    let _ = Elem::<F>::from_residue(Nat::from(0u64));
    let _ = Elem::<F>::from_residue(Nat::from(u64::MAX));
    let _ = Elem::<F>::from_index(Nat::from(0u64));
    let _ = Elem::<F>::from_index(F::ORDER);

    // 2. FieldBuffer::decode / encode including dirty / out-of-range raw lanes.
    assert_eq!(dirty_bytes.len(), F::BYTES);
    let dirty_decoded = F::decode(dirty_bytes);
    let mut enc = vec![0xAAu8; F::BYTES];
    F::encode(&mut enc, dirty_decoded);
    let _ = F::decode(&enc);

    // 3. Bulk `ops::*` and `FieldSlice`.
    let n = probe_elems.len().max(2);
    let mut buf_a = vec![0u8; n * F::BYTES];
    let mut buf_b = vec![0u8; n * F::BYTES];
    for i in 0..n {
        let ea = probe_elems[i % probe_elems.len()];
        let eb = probe_elems[(i + 1) % probe_elems.len()];
        F::encode(&mut buf_a[i * F::BYTES..(i + 1) * F::BYTES], ea);
        F::encode(&mut buf_b[i * F::BYTES..(i + 1) * F::BYTES], eb);
    }
    let c = probe_elems[1 % probe_elems.len()];
    let prep = Coeff::<F>::new(c);
    assert_eq!(prep.value(), c);
    let mut dst = buf_a.clone();
    ops::add_assign::<F>(&mut dst, &buf_b);
    ops::sub_assign::<F>(&mut dst, &buf_b);
    ops::sub_into::<F>(&mut dst, &buf_a, &buf_b);
    ops::add_assign_scalar::<F>(&mut dst, c);
    ops::sub_assign_scalar::<F>(&mut dst, c);
    ops::mul_into::<F>(&mut dst, c, &buf_b);
    ops::mul_add::<F>(&mut dst, c, &buf_b);
    ops::mul_assign::<F>(&mut dst, c);
    ops::mul_into_with::<F>(&mut dst, &prep, &buf_b);
    ops::mul_add_with::<F>(&mut dst, &prep, &buf_b);
    ops::mul_assign_with::<F>(&mut dst, &prep);
    if test_inv_on_all {
        ops::inv_into::<F>(&mut dst, &buf_b);
        ops::inv_assign::<F>(&mut dst);
        ops::div_elementwise_into::<F>(&mut dst, &buf_a, &buf_b);
        ops::div_elementwise_assign::<F>(&mut dst, &buf_b);
    }
    ops::canonicalize_into::<F>(&mut dst, &buf_a);
    ops::canonicalize_assign::<F>(&mut dst);
    let _ = ops::is_zero::<F>(&dst);
    let _ = ops::is_equal::<F>(&dst, &buf_a);

    let mut scatter_rows = vec![0u8; 2 * n * F::BYTES];
    ops::mul_into_scatter::<F>(
        &mut scatter_rows,
        n * F::BYTES,
        &[c, Elem::<F>::ONE],
        &buf_a,
    );
    ops::mul_add_scatter::<F>(
        &mut scatter_rows,
        n * F::BYTES,
        &[c, Elem::<F>::ZERO],
        &buf_b,
    );
    ops::mul_into_gather::<F>(&mut dst, &[c, Elem::<F>::ONE], &[&buf_a, &buf_b]);
    ops::mul_add_gather::<F>(&mut dst, &[c, Elem::<F>::ONE], &[&buf_a, &buf_b]);
    let terms: &[(&[Elem<F>], &[u8])] = &[(&[c, Elem::<F>::ONE], &buf_a)];
    ops::mul_into_matrix::<F>(&mut scatter_rows, n * F::BYTES, 2, terms);
    ops::mul_add_matrix::<F>(&mut scatter_rows, n * F::BYTES, 2, terms);

    let mut low = buf_a.clone();
    let mut high = buf_b.clone();
    ops::butterfly_dit_assign::<F>(&mut low, &mut high, c);
    ops::butterfly_dif_assign::<F>(&mut low, &mut high, c);

    // Unaligned FieldSlice over forged field.
    let mut unaligned = vec![0xCCu8; 3 + n * F::BYTES + 5];
    unaligned[3..3 + n * F::BYTES].copy_from_slice(&buf_a);
    {
        let s_dst = FieldSlice::<F>::from_bytes_mut(&mut unaligned[3..3 + n * F::BYTES]);
        let s_src = FieldSlice::<F>::from_bytes(&buf_b);
        s_dst.set(s_src + c * s_src);
        *s_dst += &prep * s_src;
        *s_dst -= s_src;
    }
    assert!(unaligned[..3].iter().all(|&b| b == 0xCC));
    assert!(unaligned[3 + n * F::BYTES..].iter().all(|&b| b == 0xCC));

    #[cfg(feature = "alloc")]
    {
        let cv = ops::CoeffVec::<F>::new(&[c, Elem::<F>::ONE]);
        ops::mul_add_scatter_with::<F>(&mut scatter_rows, n * F::BYTES, cv.as_ref(), &buf_a);
        let cm = ops::CoeffMatrix::<F>::from_source_major(1, 2, &[c, Elem::<F>::ONE]);
        ops::mul_into_matrix_with::<F>(&mut scatter_rows, n * F::BYTES, &cm, &[&buf_a]);
    }
    (buf_a, buf_b)
}

#[test]
fn hostile_forged_prime_specs_have_no_ub() {
    // 1) Composite u8 prime (p = 15) with bogus generator = 1.
    // Note: coprime elements invert safely without triggering gcd > 1 in `inv_u64`.
    let units_mod_15: Vec<_> = [0u8, 1, 2, 4, 7, 8, 11, 13, 14]
        .into_iter()
        .map(Elem::<ForgedPrime15>::from_raw)
        .collect();
    assert_eq!(Elem::<ForgedPrime15>::GENERATOR, Elem::<ForgedPrime15>::ONE);
    assert_eq!(
        Elem::<ForgedPrime15>::root_of_unity(2),
        Some(Elem::<ForgedPrime15>::ONE)
    );
    assert_eq!(
        Elem::<ForgedPrime15>::TWO_ADIC_ROOT,
        Elem::<ForgedPrime15>::from_raw(14)
    );
    // Notice we pass `test_inv_on_all = false` on non-units (0 is fine, 3/5/6/9/10/12 would hit
    // gcd > 1 inside `inv_u64` if mixed; `units_mod_15` keeps zero + coprime units).
    let coprime_only: Vec<_> = [1u8, 2, 4, 7, 8, 11, 13, 14]
        .into_iter()
        .map(Elem::<ForgedPrime15>::from_raw)
        .collect();
    let (a, b) = exercise_forged_field_no_ub::<ForgedPrime15>(&coprime_only, false, &[255]);
    exercise_forged_elementwise_mul::<ForgedPrime15>(&a, &b);
    let _ = units_mod_15[0].inv();

    // 2) Composite Uint<2> prime (`p = 2^64 + 17`, divisible by 3!) with bogus GENERATOR = 1 and TWO_ADIC_ROOT = 1.
    // `mont_inv_limbs` explicitly handles `gcd > 1` (`Ordering::Equal => [0; L]`), so ALL elements including `3` can be inverted!
    let wide_samples = [
        Elem::<ForgedPrimeWideComp>::ZERO,
        Elem::<ForgedPrimeWideComp>::ONE,
        Elem::<ForgedPrimeWideComp>::from_raw(Uint::from_u128(3)), // zero-divisor mod 2^64+17
        Elem::<ForgedPrimeWideComp>::from_raw(Uint::from_u128(6)), // zero-divisor
        Elem::<ForgedPrimeWideComp>::from_raw(Uint::from_u128(2)), // unit
        Elem::<ForgedPrimeWideComp>::from_raw(Uint::from_u128(u128::MAX)),
    ];
    assert_eq!(
        Elem::<ForgedPrimeWideComp>::from_raw(Uint::from_u128(3)).inv(),
        Elem::<ForgedPrimeWideComp>::ZERO
    );
    assert_eq!(
        Elem::<ForgedPrimeWideComp>::two_adic_root(3),
        Some(Elem::<ForgedPrimeWideComp>::ONE)
    );
    let (a, b) =
        exercise_forged_field_no_ub::<ForgedPrimeWideComp>(&wide_samples, true, &[0xFF; 16]);
    exercise_forged_elementwise_mul::<ForgedPrimeWideComp>(&a, &b);

    // Maps on degree-1 forged composite prime.
    let iso = Isomorphism::<ForgedPrime15, ForgedPrime15>::canonical().unwrap();
    for &x in &coprime_only {
        assert_eq!(iso.apply(x), x);
        assert_eq!(iso.unapply(x), x);
    }
}

#[test]
fn hostile_forged_binary_specs_have_no_ub() {
    let p4_samples = [
        Elem::<ForgedPoly4>::ZERO,
        Elem::<ForgedPoly4>::ONE,
        Elem::<ForgedPoly4>::from_raw(0x07), // x^2 + x + 1 (nilpotent)
        Elem::<ForgedPoly4>::from_raw(0xFF), // dirty padding bits
    ];
    assert_eq!(
        Elem::<ForgedPoly4>::from_raw(0x07).square(),
        Elem::<ForgedPoly4>::ZERO
    );
    let (a4, b4) = exercise_forged_field_no_ub::<ForgedPoly4>(&p4_samples, true, &[0xFF]);
    exercise_forged_elementwise_mul::<ForgedPoly4>(&a4, &b4);

    // 1) Reducible BinaryPolySpec<u8> (0x107: divisible by x + 1).
    let p8_samples = [
        Elem::<ForgedPoly8>::ZERO,
        Elem::<ForgedPoly8>::ONE,
        Elem::<ForgedPoly8>::from_raw(0x03), // x + 1 (zero-divisor)
        Elem::<ForgedPoly8>::from_raw(0x02), // unit
        Elem::<ForgedPoly8>::from_raw(0xFF), // non-unit
    ];
    assert_eq!(Elem::<ForgedPoly8>::GENERATOR, Elem::<ForgedPoly8>::ONE);
    assert_eq!(
        Elem::<ForgedPoly8>::from_raw(0x03).inv(),
        Elem::<ForgedPoly8>::ZERO
    );
    // Degree-8 polynomial mul_elementwise instantiates AES_ISO const isomorphism which requires irreducibility.
    let _ = exercise_forged_field_no_ub::<ForgedPoly8>(&p8_samples, true, &[0xFF]);

    // 2) Reducible BinaryPolySpec<u16> (deg 12, 0x1005 = (x^6+x+1)^2).
    let p12_samples = [
        Elem::<ForgedPoly12>::ZERO,
        Elem::<ForgedPoly12>::ONE,
        Elem::<ForgedPoly12>::from_raw(0x0043), // x^6+x+1 (nilpotent)
        Elem::<ForgedPoly12>::from_raw(0x0002),
        Elem::<ForgedPoly12>::from_raw(0xFFFF), // dirty high padding bits!
    ];
    assert_eq!(
        Elem::<ForgedPoly12>::from_raw(0x0043).square(),
        Elem::<ForgedPoly12>::ZERO
    );
    assert_eq!(
        Elem::<ForgedPoly12>::from_raw(0x0043).inv(),
        Elem::<ForgedPoly12>::ZERO
    );
    let (a12, b12) = exercise_forged_field_no_ub::<ForgedPoly12>(&p12_samples, true, &[0xFF, 0xFF]);
    exercise_forged_elementwise_mul::<ForgedPoly12>(&a12, &b12);

    // 3) Bogus BinaryNormalSpec<u8> & BinaryCantorSpec<u8>.
    let n8_samples = [
        Elem::<ForgedNormal8>::ZERO,
        Elem::<ForgedNormal8>::ONE,
        Elem::<ForgedNormal8>::from_raw(0x11), // (x^4+x+1) zero-divisor under 0x105
        Elem::<ForgedNormal8>::from_raw(0x55),
    ];
    let _ = exercise_forged_field_no_ub::<ForgedNormal8>(&n8_samples, true, &[0xA5]);

    let c4_samples = [
        Elem::<ForgedCantor4>::ZERO,
        Elem::<ForgedCantor4>::ONE,
        Elem::<ForgedCantor4>::from_raw(0x07),
        Elem::<ForgedCantor4>::from_raw(0xFF), // dirty padding bits
    ];
    let (ac4, bc4) = exercise_forged_field_no_ub::<ForgedCantor4>(&c4_samples, true, &[0xFF]);
    exercise_forged_elementwise_mul::<ForgedCantor4>(&ac4, &bc4);

    // Additive butterflies on forged binary fields.
    let mut lo = [0x11u8, 0x22, 0x33, 0x44];
    let mut hi = [0x55u8, 0x66, 0x77, 0x88];
    ops::butterfly_additive_forward_assign::<ForgedPoly8>(
        &mut lo,
        &mut hi,
        Elem::<ForgedPoly8>::from_raw(0x03),
    );
    ops::butterfly_additive_inverse_assign::<ForgedPoly8>(
        &mut lo,
        &mut hi,
        Elem::<ForgedPoly8>::from_raw(0x03),
    );
    assert_eq!(lo, [0x11, 0x22, 0x33, 0x44]);

    // ForgedCantor4 (deg 4) -> Aes8 (deg 8): invalid relation rejected cleanly with ImageError.
    assert!(matches!(
        Embedding::<ForgedCantor4, Aes8>::from_images(&[Elem::<Aes8>::ZERO]),
        Err(ImageError::InvalidRelation { level: 0 })
    ));
    // In GF(2^8)/0x11B, `0xBC` is a root of `x^2 + x + 1`? Check `(x^2+x+1)` roots in GF(2^8), or
    // embed `ForgedPoly8` into `Rijndael16` via `x -> 1` (since `1^8 + 1^2 + 1 + 1 == 0`)!
    let emb_nil =
        Embedding::<ForgedPoly8, fgf::binary::Rijndael16>::from_images(&[Elem::ONE]).unwrap();
    let x = Elem::<ForgedPoly8>::from_raw(0x03); // x + 1 -> 1 + 1 = 0!
    assert_eq!(emb_nil.embed(x), Elem::ZERO);
    let _ = emb_nil.restrict(Elem::ZERO);
    let _ = emb_nil.basis_element(1);
    let mut coords = [Elem::<ForgedPoly8>::ZERO; 2];
    emb_nil.to_coordinates_into(&mut coords, Elem::ONE);
    let _ = emb_nil.from_coordinates(&coords);

    // Physical layout checks: `Elem` size and `FieldBuffer::BYTES` derive from library-owned
    // word types, independent of forged `DEGREE`/`STORAGE_BITS` or reducible/wrong tables.
    assert_eq!(core::mem::size_of::<Elem<ForgedPoly3>>(), 1);
    assert_eq!(ForgedPoly3::BYTES, 1);
    assert_eq!(ForgedPoly3::STORAGE_BITS, 3);
    let p3_samples = [
        Elem::<ForgedPoly3>::ZERO,
        Elem::<ForgedPoly3>::ONE,
        Elem::<ForgedPoly3>::from_raw(0x03), // x + 1 (zero-divisor mod x^3 + 1)
        Elem::<ForgedPoly3>::from_raw(0xFF), // dirty padding bits
    ];
    let (ap3, bp3) = exercise_forged_field_no_ub::<ForgedPoly3>(&p3_samples, true, &[0xFF]);
    exercise_forged_elementwise_mul::<ForgedPoly3>(&ap3, &bp3);

    assert_eq!(core::mem::size_of::<Elem<ForgedPoly24>>(), 4);
    assert_eq!(ForgedPoly24::BYTES, 4);
    assert_eq!(ForgedPoly24::STORAGE_BITS, 24);
    let p24_samples = [
        Elem::<ForgedPoly24>::ZERO,
        Elem::<ForgedPoly24>::ONE,
        Elem::<ForgedPoly24>::from_raw(0x0000_0003),
        Elem::<ForgedPoly24>::from_raw(0x0080_0001),
        Elem::<ForgedPoly24>::from_raw(0xFFFF_FFFF),
    ];
    let (ap24, bp24) =
        exercise_forged_field_no_ub::<ForgedPoly24>(&p24_samples, true, &[0xAA, 0xBB, 0xCC, 0xFF]);
    exercise_forged_elementwise_mul::<ForgedPoly24>(&ap24, &bp24);

    assert_eq!(core::mem::size_of::<Elem<ForgedPoly48>>(), 8);
    assert_eq!(ForgedPoly48::BYTES, 8);
    assert_eq!(ForgedPoly48::STORAGE_BITS, 48);
    let p48_samples = [
        Elem::<ForgedPoly48>::ZERO,
        Elem::<ForgedPoly48>::ONE,
        Elem::<ForgedPoly48>::from_raw(0x0000_0000_0000_0003),
        Elem::<ForgedPoly48>::from_raw(0xFFFF_FFFF_FFFF_FFFF),
    ];
    let (ap48, bp48) = exercise_forged_field_no_ub::<ForgedPoly48>(
        &p48_samples,
        true,
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0xFF, 0xFF],
    );
    exercise_forged_elementwise_mul::<ForgedPoly48>(&ap48, &bp48);

    assert_eq!(core::mem::size_of::<Elem<ForgedNormal4Asym>>(), 1);
    let n4_samples = [
        Elem::<ForgedNormal4Asym>::ZERO,
        Elem::<ForgedNormal4Asym>::ONE,
        Elem::<ForgedNormal4Asym>::from_raw(0x07),
        Elem::<ForgedNormal4Asym>::from_raw(0xFF),
    ];
    let (an4, bn4) = exercise_forged_field_no_ub::<ForgedNormal4Asym>(&n4_samples, true, &[0xFF]);
    exercise_forged_elementwise_mul::<ForgedNormal4Asym>(&an4, &bn4);

    assert_eq!(core::mem::size_of::<Elem<ForgedCantor8Asym>>(), 1);
    let c8_samples = [
        Elem::<ForgedCantor8Asym>::ZERO,
        Elem::<ForgedCantor8Asym>::ONE,
        Elem::<ForgedCantor8Asym>::from_raw(0x37),
        Elem::<ForgedCantor8Asym>::from_raw(0xA5),
    ];
    let _ = exercise_forged_field_no_ub::<ForgedCantor8Asym>(&c8_samples, true, &[0x5A]);

    // Self-isomorphism on reducible forged poly fails cleanly if image isn't full rank (panics, no UB!).
    let iso_bad = catch_unwind(AssertUnwindSafe(|| {
        Isomorphism::<ForgedPoly8, ForgedPoly8>::from_images(&[Elem::<ForgedPoly8>::ONE])
    }));
    assert!(iso_bad.is_err());
}

#[test]
fn hostile_forged_extension_specs_have_no_ub() {
    // 1) Nilpotent `t^2 = 0` over Mersenne31, bogus GROUP_ORDER = 0, mismatched GeneratorSpec.
    let t =
        ForgedExtNilpotent::from_components([Elem::<Mersenne31>::ZERO, Elem::<Mersenne31>::ONE]);
    assert!((t * t).is_zero());
    assert_eq!(t.inv(), Elem::<ForgedExtNilpotent>::ZERO);
    assert_eq!(
        Elem::<ForgedExtNilpotent>::GENERATOR,
        Elem::<ForgedExtNilpotent>::ZERO
    );
    assert_eq!(
        Elem::<ForgedExtNilpotent>::root_of_unity(2),
        Some(Elem::<ForgedExtNilpotent>::ONE)
    );
    assert_eq!(
        Elem::<ForgedExtNilpotent>::two_adic_root(5),
        Some(Elem::<ForgedExtNilpotent>::ONE)
    );
    let nil_samples = [
        Elem::<ForgedExtNilpotent>::ZERO,
        Elem::<ForgedExtNilpotent>::ONE,
        t,
        ForgedExtNilpotent::from_components([
            Elem::<Mersenne31>::from_raw(5),
            Elem::<Mersenne31>::from_raw(9),
        ]),
    ];
    let (ae1, be1) =
        exercise_forged_field_no_ub::<ForgedExtNilpotent>(&nil_samples, true, &[0xFF; 8]);
    exercise_forged_elementwise_mul::<ForgedExtNilpotent>(&ae1, &be1);

    // Canonical inclusion Mersenne31 -> ForgedExtNilpotent works structurally!
    let emb = Embedding::<Mersenne31, ForgedExtNilpotent>::canonical().unwrap();
    assert_eq!(
        emb.embed(Elem::<Mersenne31>::from_raw(7)),
        Elem::<ForgedExtNilpotent>::from_raw([7, 0])
    );
    assert_eq!(emb.restrict(t), None);
    let _ = emb.trace(t);
    let _ = emb.norm(t);
    let mut coords = [Elem::<Mersenne31>::ZERO; 2];
    emb.to_coordinates_into(&mut coords, t);
    assert_eq!(emb.from_coordinates(&coords), t);

    // Composing forged isomorphism & forged embedding has no UB.
    let iso = Isomorphism::<ForgedExtNilpotent, ForgedExtNilpotent>::identity();
    let composed = emb.then(&iso);
    assert_eq!(
        composed.embed(Elem::<Mersenne31>::from_raw(42)),
        Elem::<ForgedExtNilpotent>::from_raw([42, 0])
    );

    // 2) Cubic `t^3 = 0` over Mersenne31 (general D >= 3 extended Euclid path on zero-divisor).
    let tc = ForgedExtCubic::from_components([
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::ONE,
        Elem::<Mersenne31>::from_raw(2),
    ]);
    assert_eq!(tc.inv(), Elem::<ForgedExtCubic>::ZERO);
    let cubic_samples = [
        Elem::<ForgedExtCubic>::ZERO,
        Elem::<ForgedExtCubic>::ONE,
        tc,
        ForgedExtCubic::from_components([
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(5),
            Elem::<Mersenne31>::from_raw(7),
        ]),
    ];
    let (ae2, be2) =
        exercise_forged_field_no_ub::<ForgedExtCubic>(&cubic_samples, true, &[0xFF; 12]);
    exercise_forged_elementwise_mul::<ForgedExtCubic>(&ae2, &be2);

    // 3) Packed reducible extension `t^2 + t + 1 = 0` over `Aes8` (`GF(4) <= GF(2^8)`).
    let w = Elem::<Aes8>::from_raw(0xBC); // root of x^2 + x + 1 in AES GF(2^8)
    assert!((w.square() + w + Elem::<Aes8>::ONE).is_zero());
    let zero_div = ForgedExtPackedReducible::from_components([w, Elem::<Aes8>::ONE]);
    let zero_div_conj =
        ForgedExtPackedReducible::from_components([w + Elem::<Aes8>::ONE, Elem::<Aes8>::ONE]);
    assert!((zero_div * zero_div_conj).is_zero());
    assert_eq!(zero_div.inv(), Elem::<ForgedExtPackedReducible>::ZERO);
    let packed_samples = [
        Elem::<ForgedExtPackedReducible>::ZERO,
        Elem::<ForgedExtPackedReducible>::ONE,
        zero_div,
        zero_div_conj,
    ];
    let (ae3, be3) = exercise_forged_field_no_ub::<ForgedExtPackedReducible>(
        &packed_samples,
        true,
        &[0xFF, 0xFF],
    );
    exercise_forged_elementwise_mul::<ForgedExtPackedReducible>(&ae3, &be3);

    // 4) Forged `Gf1` ComponentsStorage extension (`t^5 = 0`, BYTES = 1, STORAGE_BITS = 5).
    let g_t = ForgedExtGf1Comp::from_components([
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ZERO,
    ]);
    assert_eq!(g_t.inv(), Elem::<ForgedExtGf1Comp>::ZERO);
    let gf1_samples = [
        Elem::<ForgedExtGf1Comp>::ZERO,
        Elem::<ForgedExtGf1Comp>::ONE,
        g_t,
        g_t + Elem::<ForgedExtGf1Comp>::ONE,
    ];
    let (ae4, be4) = exercise_forged_field_no_ub::<ForgedExtGf1Comp>(&gf1_samples, true, &[0xFF]);
    exercise_forged_elementwise_mul::<ForgedExtGf1Comp>(&ae4, &be4);

    // 5) Forged `Gf1` ComponentsStorage at degrees 17 and 24 (`BYTES = 4`, `STORAGE_BITS = 17/24`).
    assert_eq!(ForgedExtGf1Comp17::BYTES, 4);
    assert_eq!(ForgedExtGf1Comp17::STORAGE_BITS, 17);
    let g17_t = ForgedExtGf1Comp17::decode(&[0x02, 0x00, 0x00, 0x00]);
    assert_eq!(g17_t.inv(), Elem::<ForgedExtGf1Comp17>::ZERO);
    let gf17_samples = [
        Elem::<ForgedExtGf1Comp17>::ZERO,
        Elem::<ForgedExtGf1Comp17>::ONE,
        g17_t,
        ForgedExtGf1Comp17::decode(&[0x01, 0x02, 0x01, 0xFF]),
    ];
    let (ae17, be17) = exercise_forged_field_no_ub::<ForgedExtGf1Comp17>(
        &gf17_samples,
        true,
        &[0x01, 0x02, 0xFF, 0xFF],
    );
    exercise_forged_elementwise_mul::<ForgedExtGf1Comp17>(&ae17, &be17);

    assert_eq!(ForgedExtGf1Comp24::BYTES, 4);
    assert_eq!(ForgedExtGf1Comp24::STORAGE_BITS, 24);
    let g24_t = ForgedExtGf1Comp24::decode(&[0x02, 0x00, 0x00, 0x00]);
    assert_eq!(g24_t.inv(), Elem::<ForgedExtGf1Comp24>::ZERO);
    let gf24_samples = [
        Elem::<ForgedExtGf1Comp24>::ZERO,
        Elem::<ForgedExtGf1Comp24>::ONE,
        g24_t,
        ForgedExtGf1Comp24::decode(&[0x11, 0x22, 0x33, 0xFF]),
    ];
    let (ae24, be24) = exercise_forged_field_no_ub::<ForgedExtGf1Comp24>(
        &gf24_samples,
        true,
        &[0x11, 0x22, 0x33, 0xFF],
    );
    exercise_forged_elementwise_mul::<ForgedExtGf1Comp24>(&ae24, &be24);
}
