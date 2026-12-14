//! Wave 7 Part A (`UOW-11`) — Full Algebraic Map-Law Acceptance Suite &
//! Frozen 4.x Wire / Map / NTT Fixtures Across All 15 Shipped Fields
//! (`SPEC-019` Reqs 8, 32, 53).
//!
//! Covers:
//! 1. Ring homomorphism (`+`, `*`, `-`, `inv`, `ZERO`, `ONE`) and injectivity.
//! 2. Subfield containment (`contains`) & exact left-inverse restriction (`restrict`).
//! 3. Relative Frobenius (`frobenius(x) == x` iff `contains(x)`, `frobenius^r(x) == x`).
//! 4. Relative trace & norm transitivity (`Tr_{U/S} == Tr_{T/S} o Tr_{U/T}`,
//!    `N_{U/S} == N_{T/S} o N_{U/T}`) across binary and odd-prime towers.
//! 5. Normative relative coordinate basis (`basis_element(0) == ONE`, multi-level
//!    product order with `gcd(m, n_i) > 1`, structural `to_components`/`from_components`
//!    parity, `iota(S)`-linearity, E3 panic before mutation, `from_images(to_images())`
//!    invariance).
//! 6. Canonical triangle commutativity across all 4 `Compose::then` arms,
//!    `Isomorphism::<F, F>::canonical() == Some(identity())`, and `iso.inverse()`.
//! 7. Non-canonical automorphism twists in `GF(p^2)`, `GF(9) -> GF(81)`, and `FanPaar4`
//!    proving `.then` composes by image transport and never shortcuts to canonical.
//! 8. Independently declared equal-modulus prime fields (`MyP256_A`, `MyP256_B`, and
//!    extensions over them without `S::Prime == T::Prime` as Rust types).
//! 9. Frozen 4.x wire/map/NTT fixtures across all 15 shipped fields (`BYTES`,
//!    `STORAGE_BITS`, `NAME`, `GENERATOR`, `TWO_ADICITY`, `TWO_ADIC_ROOT`, canonical
//!    ladder images, and small NTT / additive-NTT butterfly round-trips).

use core::any::TypeId;

use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1,
    Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::{ExtensionField, QuadMersenne31};
use fgf::maps::{Embedding, ImageError, Isomorphism};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, HasGenerator, HasTwoAdicRoot, Nat, Uint, ops};

// ---------------------------------------------------------------------------
// Field declarations: equal-modulus primes, towers, twists, reference ladder
// ---------------------------------------------------------------------------

fgf::field! {
    // Reference binary fields for 4.x ladder checks
    pub Ref2 = binary(0x7);
    pub Ref4 = binary(0x13);

    // Independently declared equal-modulus 256-bit secp256k1 prime fields (`S::Prime != T::Prime`).
    // 5 = 1^2 + 2^2 is NQR mod secp256k1 (since p == 3 mod 5), so t^2 - (1 + 2i) is irreducible.
    pub MyP256A = prime(
        0xFFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFE_FFFFFC2F,
        probable_prime = true,
    );
    pub MyP256B = prime(
        0xFFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFE_FFFFFC2F,
        probable_prime = true,
    );
    pub ExtP256A2 = extension(MyP256A, [1, 0]);
    pub ExtP256B2 = extension(MyP256B, [1, 0]);
    pub ExtP256B4 = extension(ExtP256B2, [[-1, -2], 0]);

    // Equal-modulus 17 and 512-bit prime pairs & towers
    pub P17A = prime(17, generator = 3);
    pub P17B = prime(17, generator = 3);
    pub Ext17A = extension(P17A, [3, 0]);
    pub Ext17B = extension(P17B, [3, 0]);
    pub Tower17B = extension(Ext17B, [[-1, -3], 0]);

    pub MyM31 = prime(0x7FFF_FFFF, generator = 7);
    pub MyGoldilocks = prime(0xFFFF_FFFF_0000_0001, generator = 7);

    pub P512A = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    pub P512B = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    pub P512a2 = extension(P512A, [1, 0]);
    pub P512b2 = extension(P512B, [1, 0]);
    pub P512b4 = extension(P512b2, [[-1, -2], 0]);
    pub P512b8 = extension(P512b4, [[0, [-1, 0]], 0]);

    // Small & multi-level odd towers for exhaustive laws, twists, and gcd(m, n_i) > 1
    pub R3 = prime(3, generator = 2);
    pub G9 = extension(R3, [2, 2]);
    pub G9Alt = extension(R3, [1, 0]);
    pub G81Quartic = extension(R3, [2, 0, 2, 0]);
    pub G81Ext = extension(G9Alt, [[2, 2], 0]);

    pub F3d6 = extension(G9Alt, [[2, 0], [2, 0], 0]);
    pub F3d12 = extension(F3d6, [[[-1, -1], 0, 0], 0]);
    pub F3d24 = extension(F3d12, [[0, [[-1, 0], 0, 0]], 0]);

    pub R5 = prime(5, generator = 2);
    pub G25 = extension(R5, [2, 4]);

    // Binary 2 -> 6 -> 12 -> 24 tower + basis wrappers
    pub B6 = extension(FanPaar2, [[1, 0], 0, [0, 1]], storage = packed);
    pub B12 = extension(B6, [[0, [1, 0], 0], [[1, 0], 0, 0]], storage = packed);
    pub B24 = extension(B12, [[0, [0, [1, 0], 0]], [[[1, 0], 0, 0], 0]], storage = packed);
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));
    pub Norm16 = extension(Norm8, [0x20, 0x01], storage = packed);

    // Non-aligned target tower 1 -> 6 -> 24 (`4 ∤ 6` and `6 ∤ 4`):
    // `T6 = GF(2)[x]/(x^6 + x + 1)`, `T24 = T6[t]/(t^4 + t^3 + x*t + 1)`.
    pub T6 = extension(Gf1, [1, 1, 0, 0, 0, 0], storage = packed);
    pub T24 = extension(
        T6,
        [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            0,
            [1, 0, 0, 0, 0, 0],
        ],
        storage = packed,
    );
}

// ---------------------------------------------------------------------------
// Deterministic element enumeration & sampling helpers
// ---------------------------------------------------------------------------

fn all_elems<F: Field>(order: u64) -> Vec<Elem<F>> {
    (0..order)
        .map(|i| Elem::<F>::from_index(i).expect("index below ORDER"))
        .collect()
}

fn sample_elems<F: Field>(count: usize, seed: u64) -> Vec<Elem<F>> {
    let mut out = vec![Elem::<F>::ZERO, Elem::<F>::ONE, -Elem::<F>::ONE];
    let mut state = seed | 1;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let cap_bits = F::ORDER.bits().saturating_sub(1).clamp(1, 63);
    let mask = if cap_bits == 63 {
        u64::MAX >> 1
    } else {
        (1u64 << cap_bits).saturating_sub(1).max(1)
    };
    let mut mix = Elem::<F>::ONE + Elem::<F>::ONE;
    while out.len() < count {
        let idx = next_u64() & mask;
        let base = if Nat::from(idx) < F::ORDER {
            Elem::<F>::from_index(Nat::from(idx)).unwrap()
        } else {
            Elem::<F>::ONE
        };
        mix = (mix * (base + Elem::<F>::ONE)) + Elem::<F>::ONE;
        out.push(base);
        if out.len() < count {
            out.push(mix);
        }
    }
    out.truncate(count);
    out
}

fn affine_apply(map: u64, x: u8) -> u8 {
    let mut out = 0u8;
    for b in 0..8u8 {
        let row = (map >> (8 * u64::from(7 - b))) as u8;
        let parity = (row & x).count_ones() & 1;
        out |= u8::try_from(parity).unwrap() << b;
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Generic Algebraic Law Verifiers
// ---------------------------------------------------------------------------

fn verify_embedding_laws<S: Field, T: Field>(
    emb: &Embedding<S, T>,
    s_samples: &[Elem<S>],
    t_samples: &[Elem<T>],
    label: &str,
) {
    assert_eq!(S::CHARACTERISTIC, T::CHARACTERISTIC);
    let r = emb.relative_degree();
    assert_eq!(r, T::DEGREE / S::DEGREE);
    assert_eq!(emb.embed(Elem::<S>::ZERO), Elem::<T>::ZERO, "{label}: ZERO");
    assert_eq!(emb.embed(Elem::<S>::ONE), Elem::<T>::ONE, "{label}: ONE");
    assert_eq!(emb.basis_element(0), Elem::<T>::ONE, "{label}: basis(0)");

    // Ring homomorphism, injectivity, containment, and restriction
    for (i, &a) in s_samples.iter().enumerate() {
        let ea = emb.embed(a);
        assert!(emb.contains(ea), "{label}: contains(embed(a))");
        assert_eq!(emb.restrict(ea), Some(a), "{label}: restrict(embed(a))");
        assert_eq!(emb.frobenius(ea), ea, "{label}: frobenius fixes image");
        assert_eq!(emb.embed(-a), -ea, "{label}: neg homomorphism");
        assert_eq!(emb.embed(a.inv()), ea.inv(), "{label}: inv homomorphism");

        for &b in s_samples.iter().take(6) {
            let eb = emb.embed(b);
            assert_eq!(emb.embed(a + b), ea + eb, "{label}: add homomorphism");
            assert_eq!(emb.embed(a * b), ea * eb, "{label}: mul homomorphism");
            if a != b {
                assert_ne!(ea, eb, "{label}: injectivity");
            }
        }
        let _ = i;
    }

    // Relative Frobenius, containment <-> fixed-point, trace, norm, coordinates
    let mut coords = vec![Elem::<S>::ZERO; r as usize];
    for (i, &y) in t_samples.iter().enumerate() {
        let frob_y = emb.frobenius(y);
        assert_eq!(
            emb.contains(y),
            frob_y == y,
            "{label}: contains(y) iff frobenius(y) == y"
        );
        match emb.restrict(y) {
            Some(s) => {
                assert!(emb.contains(y), "{label}: restrict => contains");
                assert_eq!(emb.embed(s), y, "{label}: embed(restrict(y)) == y");
            }
            None => assert!(!emb.contains(y), "{label}: !restrict => !contains"),
        }

        // frobenius^r(y) == y, and trace / norm equal conjugate sum / product
        let mut cur = y;
        let mut conj_sum = y;
        let mut conj_prod = y;
        for _ in 1..r {
            cur = emb.frobenius(cur);
            conj_sum += cur;
            conj_prod *= cur;
        }
        assert_eq!(emb.frobenius(cur), y, "{label}: frobenius^r(y) == y");
        assert_eq!(emb.embed(emb.trace(y)), conj_sum, "{label}: trace");
        assert_eq!(emb.embed(emb.norm(y)), conj_prod, "{label}: norm");

        // Norm multiplicativity and trace S-linearity
        let z = t_samples[(i * 3 + 1) % t_samples.len()];
        let s = s_samples[i % s_samples.len()];
        assert_eq!(
            emb.norm(y * z),
            emb.norm(y) * emb.norm(z),
            "{label}: norm multiplicative"
        );
        assert_eq!(
            emb.trace(emb.embed(s) * y + z),
            s * emb.trace(y) + emb.trace(z),
            "{label}: trace S-linear"
        );
        assert_eq!(
            emb.norm(emb.embed(s)),
            s.pow(u64::from(r)),
            "{label}: N(iota(s)) == s^r"
        );

        // Coordinate round-trip & manual basis sum
        emb.to_coordinates_into(&mut coords, y);
        assert_eq!(
            emb.from_coordinates(&coords),
            y,
            "{label}: coords roundtrip"
        );
        let mut manual = Elem::<T>::ZERO;
        for (j, &cj) in coords.iter().enumerate() {
            manual += emb.embed(cj) * emb.basis_element(j);
        }
        assert_eq!(manual, y, "{label}: manual basis sum");
    }

    // Invariance after rebuilding via Embedding::from_images(emb.to_images())
    let rebuilt = Embedding::<S, T>::from_images(emb.to_images()).expect("to_images valid");
    for j in 0..(r as usize) {
        assert_eq!(rebuilt.basis_element(j), emb.basis_element(j));
    }
    for &y in t_samples.iter().take(6) {
        let mut c1 = vec![Elem::<S>::ZERO; r as usize];
        let mut c2 = vec![Elem::<S>::ZERO; r as usize];
        emb.to_coordinates_into(&mut c1, y);
        rebuilt.to_coordinates_into(&mut c2, y);
        assert_eq!(c1, c2);
        assert_eq!(rebuilt.from_coordinates(&c1), y);
    }
}

fn verify_isomorphism_laws<S: Field, T: Field>(
    iso: &Isomorphism<S, T>,
    s_samples: &[Elem<S>],
    t_samples: &[Elem<T>],
    label: &str,
) {
    assert_eq!(S::CHARACTERISTIC, T::CHARACTERISTIC);
    assert_eq!(iso.apply(Elem::<S>::ZERO), Elem::<T>::ZERO, "{label}: ZERO");
    assert_eq!(iso.apply(Elem::<S>::ONE), Elem::<T>::ONE, "{label}: ONE");
    let inv = iso.inverse();
    for (i, &a) in s_samples.iter().enumerate() {
        let y = iso.apply(a);
        assert_eq!(iso.unapply(y), a, "{label}: unapply(apply)");
        assert_eq!(inv.apply(y), a, "{label}: inverse.apply(apply)");
        assert_eq!(iso.apply(-a), -y, "{label}: neg");
        assert_eq!(iso.apply(a.inv()), y.inv(), "{label}: inv");
        let b = s_samples[(i * 5 + 1) % s_samples.len()];
        assert_eq!(iso.apply(a + b), y + iso.apply(b), "{label}: add");
        assert_eq!(iso.apply(a * b), y * iso.apply(b), "{label}: mul");
    }
    for &y in t_samples {
        let x = iso.unapply(y);
        assert_eq!(iso.apply(x), y, "{label}: apply(unapply)");
        assert_eq!(inv.apply(y), x, "{label}: inverse.apply == unapply");
    }
    let rebuilt = Isomorphism::<S, T>::from_images(iso.to_images()).expect("to_images valid");
    for &a in s_samples.iter().take(6) {
        assert_eq!(rebuilt.apply(a), iso.apply(a));
    }
}

fn verify_trace_norm_transitivity<S, T, U>(
    e_st: &Embedding<S, T>,
    e_tu: &Embedding<T, U>,
    e_su: &Embedding<S, U>,
    u_samples: &[Elem<U>],
    label: &str,
) where
    S: Field,
    T: Field,
    U: Field,
{
    assert_eq!(S::CHARACTERISTIC, T::CHARACTERISTIC);
    assert_eq!(S::CHARACTERISTIC, U::CHARACTERISTIC);
    assert_eq!(
        e_st.then(e_tu).to_images(),
        e_su.to_images(),
        "{label}: composed images match e_su"
    );
    for &x in u_samples {
        assert_eq!(
            e_st.trace(e_tu.trace(x)),
            e_su.trace(x),
            "{label}: trace transitivity"
        );
        assert_eq!(
            e_st.norm(e_tu.norm(x)),
            e_su.norm(x),
            "{label}: norm transitivity"
        );
    }
}

#[test]
fn map_laws_exhaustive_and_wide_towers() {
    // Exhaustive small binary & odd towers
    let e_1_2 = Embedding::<Gf1, FanPaar2>::canonical().unwrap();
    verify_embedding_laws(
        &e_1_2,
        &all_elems::<Gf1>(2),
        &all_elems::<FanPaar2>(4),
        "Gf1->Fp2",
    );

    let e_2_4 = Embedding::<FanPaar2, FanPaar4>::canonical().unwrap();
    verify_embedding_laws(
        &e_2_4,
        &all_elems::<FanPaar2>(4),
        &all_elems::<FanPaar4>(16),
        "Fp2->Fp4",
    );

    let e_4_8 = Embedding::<FanPaar4, FanPaar8>::canonical().unwrap();
    verify_embedding_laws(
        &e_4_8,
        &all_elems::<FanPaar4>(16),
        &all_elems::<FanPaar8>(256),
        "Fp4->Fp8",
    );

    let e_2_8 = Embedding::<FanPaar2, FanPaar8>::canonical().unwrap();
    verify_trace_norm_transitivity(
        &e_2_4,
        &e_4_8,
        &e_2_8,
        &all_elems::<FanPaar8>(256),
        "Fp2->Fp4->Fp8",
    );

    let e_3_9 = Embedding::<R3, G9Alt>::canonical().unwrap();
    verify_embedding_laws(
        &e_3_9,
        &all_elems::<R3>(3),
        &all_elems::<G9Alt>(9),
        "R3->G9Alt",
    );

    let e_9_81 = Embedding::<G9Alt, G81Ext>::canonical().unwrap();
    verify_embedding_laws(
        &e_9_81,
        &all_elems::<G9Alt>(9),
        &all_elems::<G81Ext>(81),
        "G9Alt->G81Ext",
    );

    let e_3_81 = Embedding::<R3, G81Ext>::canonical().unwrap();
    verify_trace_norm_transitivity(
        &e_3_9,
        &e_9_81,
        &e_3_81,
        &all_elems::<G81Ext>(81),
        "R3->G9Alt->G81Ext",
    );

    let e_5_25 = Embedding::<R5, G25>::canonical().unwrap();
    verify_embedding_laws(
        &e_5_25,
        &all_elems::<R5>(5),
        &all_elems::<G25>(25),
        "R5->G25",
    );

    // Odd 2 -> 6 -> 12 -> 24 and binary 2 -> 6 -> 12 -> 24 transitivity
    let e_9_f6 = Embedding::<G9Alt, F3d6>::canonical().unwrap();
    let e_f6_f24 = Embedding::<F3d6, F3d24>::canonical().unwrap();
    let e_9_f24 = Embedding::<G9Alt, F3d24>::canonical().unwrap();
    verify_embedding_laws(
        &e_9_f24,
        &all_elems::<G9Alt>(9),
        &sample_elems::<F3d24>(10, 0x11),
        "G9Alt->F3d24",
    );
    verify_trace_norm_transitivity(
        &e_9_f6,
        &e_f6_f24,
        &e_9_f24,
        &sample_elems::<F3d24>(10, 0x12),
        "G9Alt->F3d6->F3d24",
    );

    let e_fp2_b6 = Embedding::<FanPaar2, B6>::canonical().unwrap();
    let e_b6_b24 = Embedding::<B6, B24>::canonical().unwrap();
    let e_fp2_b24 = Embedding::<FanPaar2, B24>::canonical().unwrap();
    verify_embedding_laws(
        &e_fp2_b24,
        &all_elems::<FanPaar2>(4),
        &sample_elems::<B24>(10, 0x13),
        "Fp2->B24",
    );
    verify_trace_norm_transitivity(
        &e_fp2_b6,
        &e_b6_b24,
        &e_fp2_b24,
        &sample_elems::<B24>(10, 0x14),
        "Fp2->B6->B24",
    );

    // Shipped & wide towers
    let e_aes_r16 = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
    let e_r16_r64 = Embedding::<Rijndael16, Rijndael64>::canonical().unwrap();
    let e_aes_r64 = Embedding::<Aes8, Rijndael64>::canonical().unwrap();
    verify_embedding_laws(
        &e_aes_r64,
        &sample_elems::<Aes8>(10, 0x15),
        &sample_elems::<Rijndael64>(10, 0x16),
        "Aes8->Rij64",
    );
    verify_trace_norm_transitivity(
        &e_aes_r16,
        &e_r16_r64,
        &e_aes_r64,
        &sample_elems::<Rijndael64>(8, 0x17),
        "Aes8->Rij16->Rij64",
    );

    let e_m31_qm31 = Embedding::<Mersenne31, QuadMersenne31>::canonical().unwrap();
    verify_embedding_laws(
        &e_m31_qm31,
        &sample_elems::<Mersenne31>(10, 0x18),
        &sample_elems::<QuadMersenne31>(10, 0x19),
        "M31->QM31",
    );

    let e_n8_n16 = Embedding::<Norm8, Norm16>::canonical().unwrap();
    verify_embedding_laws(
        &e_n8_n16,
        &sample_elems::<Norm8>(10, 0x1A),
        &sample_elems::<Norm16>(10, 0x1B),
        "Norm8->Norm16",
    );

    let iso_aes_rs = Isomorphism::<Aes8, Rs8>::canonical().unwrap();
    verify_isomorphism_laws(
        &iso_aes_rs,
        &sample_elems::<Aes8>(16, 0x1C),
        &sample_elems::<Rs8>(16, 0x1D),
        "Aes8<->Rs8",
    );
    let iso_fp32_r32 = Isomorphism::<FanPaar32, Rijndael32>::canonical().unwrap();
    verify_isomorphism_laws(
        &iso_fp32_r32,
        &sample_elems::<FanPaar32>(10, 0x1E),
        &sample_elems::<Rijndael32>(10, 0x1F),
        "Fp32<->Rij32",
    );
}

#[test]
fn canonical_triangles_equal_modulus_primes_and_twists() {
    // 1. Canonical triangle commutativity across all 4 Compose::then arms
    let e_r2_r4 = Embedding::<Ref2, Ref4>::canonical().unwrap();
    let e_r4_fp16 = Embedding::<Ref4, FanPaar16>::canonical().unwrap();
    let e_r2_fp16 = Embedding::<Ref2, FanPaar16>::canonical().unwrap();
    assert_eq!(e_r2_r4.then(&e_r4_fp16).to_images(), e_r2_fp16.to_images());

    let i_fp16_r16 = Isomorphism::<FanPaar16, Rijndael16>::canonical().unwrap();
    let e_r4_r16 = Embedding::<Ref4, Rijndael16>::canonical().unwrap();
    assert_eq!(
        e_r4_fp16.then(&i_fp16_r16).to_images(),
        e_r4_r16.to_images()
    );

    let i_cant_aes = Isomorphism::<Cant8, Aes8>::canonical().unwrap();
    let e_aes_r32 = Embedding::<Aes8, Rijndael32>::canonical().unwrap();
    let e_cant_r32 = Embedding::<Cant8, Rijndael32>::canonical().unwrap();
    assert_eq!(
        i_cant_aes.then(&e_aes_r32).to_images(),
        e_cant_r32.to_images()
    );

    let i_aes_fp8 = Isomorphism::<Aes8, FanPaar8>::canonical().unwrap();
    let i_cant_fp8 = Isomorphism::<Cant8, FanPaar8>::canonical().unwrap();
    assert_eq!(
        i_cant_aes.then(&i_aes_fp8).to_images(),
        i_cant_fp8.to_images()
    );

    // Self-isomorphism == identity & inverse == canonical::<T, S>()
    assert_eq!(
        Isomorphism::<QuadMersenne31, QuadMersenne31>::canonical()
            .unwrap()
            .to_images(),
        Isomorphism::<QuadMersenne31, QuadMersenne31>::identity().to_images()
    );
    assert_eq!(
        Isomorphism::<Rijndael64, Rijndael64>::canonical()
            .unwrap()
            .to_images(),
        Isomorphism::<Rijndael64, Rijndael64>::identity().to_images()
    );
    assert_eq!(
        i_fp16_r16.inverse().to_images(),
        Isomorphism::<Rijndael16, FanPaar16>::canonical()
            .unwrap()
            .to_images()
    );

    // 2. Independently declared equal-modulus prime fields (`S::Prime != T::Prime` as Rust types)
    assert_ne!(TypeId::of::<MyP256A>(), TypeId::of::<MyP256B>());
    assert_ne!(TypeId::of::<P512A>(), TypeId::of::<P512B>());
    assert_ne!(TypeId::of::<MyM31>(), TypeId::of::<Mersenne31>());
    assert_ne!(TypeId::of::<MyGoldilocks>(), TypeId::of::<Goldilocks>());

    let iso_256 = Isomorphism::<MyP256A, MyP256B>::canonical().unwrap();
    let iso_256_2 = Isomorphism::<ExtP256A2, ExtP256B2>::canonical().unwrap();
    let emb_256_a_b4 = Embedding::<MyP256A, ExtP256B4>::canonical().unwrap();
    let emb_256_a2_b4 = Embedding::<ExtP256A2, ExtP256B4>::canonical().unwrap();
    let emb_256_b2_b4 = Embedding::<ExtP256B2, ExtP256B4>::canonical().unwrap();
    assert_eq!(
        iso_256_2.then(&emb_256_b2_b4).to_images(),
        emb_256_a2_b4.to_images()
    );
    verify_isomorphism_laws(
        &iso_256,
        &sample_elems::<MyP256A>(8, 0x20),
        &sample_elems::<MyP256B>(8, 0x21),
        "MyP256A<->MyP256B",
    );
    verify_embedding_laws(
        &emb_256_a_b4,
        &sample_elems::<MyP256A>(6, 0x22),
        &sample_elems::<ExtP256B4>(6, 0x23),
        "MyP256A->ExtP256B4",
    );
    verify_embedding_laws(
        &emb_256_a2_b4,
        &sample_elems::<ExtP256A2>(6, 0x24),
        &sample_elems::<ExtP256B4>(6, 0x25),
        "ExtP256A2->ExtP256B4",
    );

    let iso_m31 = Isomorphism::<MyM31, Mersenne31>::canonical().unwrap();
    let emb_m31_qm = Embedding::<MyM31, QuadMersenne31>::canonical().unwrap();
    assert_eq!(
        iso_m31
            .then(&Embedding::<Mersenne31, QuadMersenne31>::canonical().unwrap())
            .to_images(),
        emb_m31_qm.to_images()
    );
    let iso_gld = Isomorphism::<MyGoldilocks, Goldilocks>::canonical().unwrap();
    assert_eq!(
        iso_gld.apply(Elem::<MyGoldilocks>::from_raw(123_456)),
        Elem::<Goldilocks>::from_raw(123_456)
    );

    let p512_emb = Embedding::<P512a2, P512b8>::canonical().unwrap();
    let p512_iso = Isomorphism::<P512a2, P512b2>::canonical().unwrap();
    verify_isomorphism_laws(
        &p512_iso,
        &sample_elems::<P512a2>(6, 0x26),
        &sample_elems::<P512b2>(6, 0x27),
        "P512a2<->P512b2",
    );
    verify_embedding_laws(
        &p512_emb,
        &sample_elems::<P512a2>(6, 0x28),
        &sample_elems::<P512b8>(6, 0x29),
        "P512a2->P512b8",
    );

    // 3. Non-canonical automorphism twists: compose by image transport, NEVER shortcut to canonical!
    // (a) GF(p^2) twist: i -> -i on Ext17A & ExtP256B2
    let conj_17 =
        Isomorphism::<Ext17A, Ext17A>::from_images(&[-Elem::<Ext17A>::from_raw([0, 1])]).unwrap();
    let canon_17_tower = Embedding::<Ext17A, Tower17B>::canonical().unwrap();
    let twisted_17 = conj_17.then(&canon_17_tower);
    assert_ne!(twisted_17.to_images(), canon_17_tower.to_images());
    for x in sample_elems::<Ext17A>(12, 0x30) {
        assert_eq!(twisted_17.embed(x), canon_17_tower.embed(conj_17.apply(x)));
    }

    let conj_256 = Isomorphism::<ExtP256A2, ExtP256A2>::from_images(&[
        -Elem::<ExtP256A2>::from_raw([Uint::ZERO, Uint::ONE]),
    ])
    .unwrap();
    let twisted_256 = conj_256.then(&emb_256_a2_b4);
    assert_ne!(twisted_256.to_images(), emb_256_a2_b4.to_images());
    for x in sample_elems::<ExtP256A2>(6, 0x31) {
        assert_eq!(twisted_256.embed(x), emb_256_a2_b4.embed(conj_256.apply(x)));
    }

    // (b) GF(9) -> GF(81): Frobenius twist `i -> -i` composed into G81Ext
    let i_9 = Elem::<G9Alt>::from_raw([0, 1]);
    let conj_9 = Isomorphism::<G9Alt, G9Alt>::from_images(&[-i_9]).unwrap();
    let canon_9_81 = Embedding::<G9Alt, G81Ext>::canonical().unwrap();
    let twisted_9_81 = conj_9.then(&canon_9_81);
    assert_ne!(twisted_9_81.to_images(), canon_9_81.to_images());
    assert_eq!(
        twisted_9_81.to_images(),
        vec![canon_9_81.embed(conj_9.apply(i_9))]
    );
    for x in all_elems::<G9Alt>(9) {
        assert_eq!(twisted_9_81.embed(x), canon_9_81.embed(conj_9.apply(x)));
    }
    // Target basis_element(j) stays fixed, while restrict and to_coordinates_into
    // transform source coordinates by `σ⁻¹` (e.g. structural `i` gets coordinate `-i`).
    for j in 0..2 {
        assert_eq!(twisted_9_81.basis_element(j), canon_9_81.basis_element(j));
    }
    let inc_i = canon_9_81.embed(i_9);
    assert_eq!(twisted_9_81.restrict(inc_i), Some(-i_9));
    let mut c_inc = [Elem::<G9Alt>::ZERO; 2];
    twisted_9_81.to_coordinates_into(&mut c_inc, inc_i);
    assert_eq!(c_inc, [-i_9, Elem::<G9Alt>::ZERO]);
    for y in all_elems::<G81Ext>(81) {
        assert_eq!(
            twisted_9_81.restrict(y),
            canon_9_81.restrict(y).map(|s| conj_9.unapply(s))
        );
        let mut c_canon = [Elem::<G9Alt>::ZERO; 2];
        let mut c_twist = [Elem::<G9Alt>::ZERO; 2];
        canon_9_81.to_coordinates_into(&mut c_canon, y);
        twisted_9_81.to_coordinates_into(&mut c_twist, y);
        assert_eq!(c_twist[0], conj_9.unapply(c_canon[0]));
        assert_eq!(c_twist[1], conj_9.unapply(c_canon[1]));
        assert_eq!(twisted_9_81.from_coordinates(&c_twist), y);
    }

    // (c) FanPaar4: all 4 Frobenius automorphisms x -> x^(2^k) composed with FanPaar2 -> FanPaar4 -> FanPaar8
    let fp2_fp4 = Embedding::<FanPaar2, FanPaar4>::canonical().unwrap();
    let fp4_fp8 = Embedding::<FanPaar4, FanPaar8>::canonical().unwrap();
    let canon_fp2_fp8 = Embedding::<FanPaar2, FanPaar8>::canonical().unwrap();
    let fp4_g0 = Isomorphism::<FanPaar4, FanPaar4>::source_generator(0);
    let fp4_g1 = Isomorphism::<FanPaar4, FanPaar4>::source_generator(1);
    for k in 0..4u32 {
        let auto = Isomorphism::<FanPaar4, FanPaar4>::from_images(&[
            fp4_g0.frobenius(k),
            fp4_g1.frobenius(k),
        ])
        .unwrap();
        let left_comp = fp2_fp4.then(&auto);
        let right_comp = auto.then(&fp4_fp8);
        if k % 2 == 1 {
            // Frobenius on FanPaar4 acts non-trivially on FanPaar2 (t -> t + 1)
            assert_ne!(left_comp.to_images(), fp2_fp4.to_images());
        }
        if k != 0 {
            assert_ne!(right_comp.to_images(), fp4_fp8.to_images());
        }
        for x in all_elems::<FanPaar2>(4) {
            assert_eq!(left_comp.embed(x), auto.apply(fp2_fp4.embed(x)));
            assert_eq!(
                left_comp.then(&fp4_fp8).embed(x),
                fp4_fp8.embed(auto.apply(fp2_fp4.embed(x)))
            );
            if k == 0 {
                assert_eq!(
                    left_comp.then(&fp4_fp8).to_images(),
                    canon_fp2_fp8.to_images()
                );
            }
        }
        for x in all_elems::<FanPaar4>(16) {
            assert_eq!(right_comp.embed(x), fp4_fp8.embed(auto.apply(x)));
        }
    }

    // WrongCount and InvalidRelation error contracts
    assert!(matches!(
        Embedding::<G9Alt, G81Ext>::from_images(&[]),
        Err(ImageError::WrongCount { .. })
    ));
    assert!(matches!(
        Embedding::<G9Alt, G81Ext>::from_images(&[Elem::<G81Ext>::ZERO]),
        Err(ImageError::InvalidRelation { .. })
    ));
}

#[test]
fn normative_coordinates_gcd_gt_1_structural_and_e3_panic() {
    // Multi-level product order when gcd(m, n_i) > 1:
    // Ref4 (m = 4) -> FanPaar16 (2 -> 4 -> 8 -> 16): r = [1, 1, 2, 2]
    let e_r4_fp16 = Embedding::<Ref4, FanPaar16>::canonical().unwrap();
    let a2 = Isomorphism::<FanPaar16, FanPaar16>::source_generator(2);
    let a3 = Isomorphism::<FanPaar16, FanPaar16>::source_generator(3);
    assert_eq!(e_r4_fp16.basis_element(0), Elem::<FanPaar16>::ONE);
    assert_eq!(e_r4_fp16.basis_element(1), a2);
    assert_eq!(e_r4_fp16.basis_element(2), a3);
    assert_eq!(e_r4_fp16.basis_element(3), a2 * a3);

    // iota(S)-linearity on F3d24 over F3d6 (m = 6, tower 2 -> 6 -> 12 -> 24): r = [1, 1, 2, 2]
    let e_f6_f24 = Embedding::<F3d6, F3d24>::canonical().unwrap();
    assert_eq!(e_f6_f24.relative_degree(), 4);
    let f24_a2 = Isomorphism::<F3d24, F3d24>::source_generator(2);
    let f24_a3 = Isomorphism::<F3d24, F3d24>::source_generator(3);
    assert_eq!(e_f6_f24.basis_element(0), Elem::<F3d24>::ONE);
    assert_eq!(e_f6_f24.basis_element(1), f24_a2);
    assert_eq!(e_f6_f24.basis_element(2), f24_a3);
    assert_eq!(e_f6_f24.basis_element(3), f24_a2 * f24_a3);

    let y1 = sample_elems::<F3d24>(4, 0x41)[2];
    let y2 = sample_elems::<F3d24>(4, 0x42)[3];
    let s1 = sample_elems::<F3d6>(4, 0x43)[2];
    let s2 = sample_elems::<F3d6>(4, 0x44)[3];
    let (mut c1, mut c2, mut cl) = (
        [Elem::<F3d6>::ZERO; 4],
        [Elem::<F3d6>::ZERO; 4],
        [Elem::<F3d6>::ZERO; 4],
    );
    e_f6_f24.to_coordinates_into(&mut c1, y1);
    e_f6_f24.to_coordinates_into(&mut c2, y2);
    let lin = e_f6_f24.embed(s1) * y1 + e_f6_f24.embed(s2) * y2;
    e_f6_f24.to_coordinates_into(&mut cl, lin);
    for idx in 0..4 {
        assert_eq!(cl[idx], s1 * c1[idx] + s2 * c2[idx]);
    }
    assert_eq!(e_f6_f24.from_coordinates(&cl), lin);

    // Structural direct ExtensionField parity
    fn check_structural<S: Field, T: ExtensionField<D, Base = S>, const D: usize>(y: Elem<T>) {
        let emb = Embedding::<S, T>::canonical().unwrap();
        let mut coords = [Elem::<S>::ZERO; D];
        emb.to_coordinates_into(&mut coords, y);
        assert_eq!(coords, T::to_components(y));
        assert_eq!(T::from_components(coords), y);
        assert_eq!(emb.from_coordinates(&coords), y);
    }
    check_structural::<Mersenne31, QuadMersenne31, 2>(Elem::<QuadMersenne31>::from_raw([19, 42]));
    check_structural::<Aes8, Rijndael16, 2>(Elem::<Rijndael16>::from_raw(0xBEEF));
    check_structural::<Rijndael32, Rijndael64, 2>(Elem::<Rijndael64>::from_raw(
        0x0123_4567_89AB_CDEF,
    ));
    check_structural::<FanPaar32, FanPaar64, 2>(Elem::<FanPaar64>::from_raw(0xFEDC_BA98_7654_3210));
    check_structural::<MyP256B, ExtP256B2, 2>(fgf::elem!(ExtP256B2, [17, -9]));

    // E3 panic before mutation on mismatched slice length
    let sentinel = Elem::<Ref4>::from_raw(0x0B);
    let mut too_short = [sentinel; 3];
    let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        e_r4_fp16.to_coordinates_into(&mut too_short, Elem::<FanPaar16>::from_raw(0x1234));
    }));
    assert!(r1.is_err());
    assert_eq!(too_short, [sentinel; 3]);

    let mut too_long = [sentinel; 5];
    let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        e_r4_fp16.to_coordinates_into(&mut too_long, Elem::<FanPaar16>::from_raw(0x1234));
    }));
    assert!(r2.is_err());
    assert_eq!(too_long, [sentinel; 5]);

    assert!(std::panic::catch_unwind(|| e_r4_fp16.basis_element(4)).is_err());
    assert!(std::panic::catch_unwind(|| e_r4_fp16.from_coordinates(&[sentinel; 3])).is_err());

    // Non-aligned tower embedding: degree 4 (`Ref4`: y^4 + y + 1 = 0) into `1 -> 6 -> 24` (`T24`),
    // where `4 ∤ 6` and `6 ∤ 4`, radices `r_1 = lcm(4, 6)/4 = 3`, `r_2 = lcm(4, 24)/12 = 2`.
    let emb_4_24 =
        Embedding::<Ref4, T24>::from_images(&[Elem::<T24>::from_raw(0x77_87D2)]).unwrap();
    assert_eq!(emb_4_24.relative_degree(), 6);
    verify_embedding_laws(
        &emb_4_24,
        &all_elems::<Ref4>(16),
        &sample_elems::<T24>(8, 0x55),
        "Ref4->1->6->24",
    );
    let alpha = Isomorphism::<T24, T24>::source_generator(0);
    let beta = Isomorphism::<T24, T24>::source_generator(1);
    let expected_basis = [
        Elem::<T24>::ONE,
        alpha,
        alpha.square(),
        beta,
        alpha * beta,
        alpha.square() * beta,
    ];
    for (j, &exp_b) in expected_basis.iter().enumerate() {
        assert_eq!(
            emb_4_24.basis_element(j),
            exp_b,
            "non-aligned basis_element({j}) mismatch"
        );
    }
    let t_samples = sample_elems::<T24>(4, 0x61);
    let s_samples = all_elems::<Ref4>(16);
    let (ty1, ty2) = (t_samples[2], t_samples[3]);
    let (ts1, ts2) = (s_samples[5], s_samples[11]);
    let (mut tc1, mut tc2, mut tclin) = (
        [Elem::<Ref4>::ZERO; 6],
        [Elem::<Ref4>::ZERO; 6],
        [Elem::<Ref4>::ZERO; 6],
    );
    emb_4_24.to_coordinates_into(&mut tc1, ty1);
    emb_4_24.to_coordinates_into(&mut tc2, ty2);
    let tlin = emb_4_24.embed(ts1) * ty1 + emb_4_24.embed(ts2) * ty2;
    emb_4_24.to_coordinates_into(&mut tclin, tlin);
    for idx in 0..6 {
        assert_eq!(tclin[idx], ts1 * tc1[idx] + ts2 * tc2[idx]);
    }
    assert_eq!(emb_4_24.from_coordinates(&tclin), tlin);

    // Basis independence under `from_images(emb.to_images())`
    let emb_4_24_rebuilt = Embedding::<Ref4, T24>::from_images(emb_4_24.to_images()).unwrap();
    for j in 0..6 {
        assert_eq!(emb_4_24_rebuilt.basis_element(j), emb_4_24.basis_element(j));
    }
    let mut rebuilt_coords = [Elem::<Ref4>::ZERO; 6];
    emb_4_24_rebuilt.to_coordinates_into(&mut rebuilt_coords, tlin);
    assert_eq!(rebuilt_coords, tclin);
}

// ---------------------------------------------------------------------------
// 2. Frozen 4.x Wire / Map / NTT Fixtures Across All 15 Shipped Fields
// ---------------------------------------------------------------------------

#[test]
fn frozen_4x_wire_and_generator_fixtures_all_15_shipped_fields() {
    fn check_buffer_wire<F: FieldBuffer>(
        expected_bytes: usize,
        expected_bits: u32,
        sample: Elem<F>,
    ) {
        assert_eq!(F::BYTES, expected_bytes, "BYTES for {}", F::NAME);
        assert_eq!(
            F::STORAGE_BITS,
            expected_bits,
            "STORAGE_BITS for {}",
            F::NAME
        );
        let mut buf = vec![0u8; F::BYTES];
        F::encode(&mut buf, sample);
        assert_eq!(F::decode(&buf), sample, "wire roundtrip for {}", F::NAME);
    }

    // 1. Gf1 (no FieldBuffer)
    assert_eq!(Gf1::NAME, "GF(2)");
    assert_eq!(Gf1::DEGREE, 1);
    assert_eq!(Gf1::ORDER, Nat::from(2u64));
    assert_eq!(Gf1::TWO_ADICITY, 0);
    assert_eq!(Elem::<Gf1>::GENERATOR, Elem::<Gf1>::ONE);

    // 2..15 FieldBuffer shipped fields: NAME, DEGREE, ORDER, BYTES, STORAGE_BITS, GENERATOR, order proof
    assert_eq!(Mersenne31::NAME, "GF(2^31 - 1)");
    assert_eq!(Mersenne31::DEGREE, 1);
    assert_eq!(Mersenne31::ORDER, Nat::from(0x7FFF_FFFFu64));
    assert_eq!(Elem::<Mersenne31>::GENERATOR.to_raw(), 7);
    assert_eq!(Mersenne31::TWO_ADICITY, 1);
    assert_eq!(Elem::<Mersenne31>::TWO_ADIC_ROOT.to_raw(), 0x7FFF_FFFE);
    check_buffer_wire::<Mersenne31>(4, 32, Elem::<Mersenne31>::from_raw(0x1234_5678));

    assert_eq!(Goldilocks::NAME, "GF(2^64 - 2^32 + 1)");
    assert_eq!(Goldilocks::DEGREE, 1);
    assert_eq!(Goldilocks::ORDER, Nat::from(0xFFFF_FFFF_0000_0001u64));
    assert_eq!(Elem::<Goldilocks>::GENERATOR.to_raw(), 7);
    assert_eq!(Goldilocks::TWO_ADICITY, 32);
    let gl_w = Elem::<Goldilocks>::TWO_ADIC_ROOT;
    assert_eq!(gl_w.pow(1u64 << 31), -Elem::<Goldilocks>::ONE);
    assert_eq!(gl_w.pow(1u64 << 32), Elem::<Goldilocks>::ONE);
    assert_eq!(
        gl_w,
        Elem::<Goldilocks>::GENERATOR.pow(0xFFFF_FFFF_0000_0000u64 >> 32)
    );
    check_buffer_wire::<Goldilocks>(8, 64, Elem::<Goldilocks>::from_raw(0xDEAD_BEEF_CAFE_BABE));

    assert_eq!(QuadMersenne31::NAME, "GF((2^31 - 1)^2)");
    assert_eq!(QuadMersenne31::DEGREE, 2);
    let qm_order = Uint::<2>::from_u128(0x7FFF_FFFFu128 * 0x7FFF_FFFFu128);
    assert_eq!(QuadMersenne31::ORDER, Nat::from(&qm_order));
    assert_eq!(Elem::<QuadMersenne31>::GENERATOR.to_raw(), [1, 12]);
    assert_eq!(QuadMersenne31::TWO_ADICITY, 32);
    let qm_w = Elem::<QuadMersenne31>::TWO_ADIC_ROOT;
    assert_eq!(qm_w.pow(1u64 << 31), -Elem::<QuadMersenne31>::ONE);
    assert_eq!(qm_w.pow(1u64 << 32), Elem::<QuadMersenne31>::ONE);
    check_buffer_wire::<QuadMersenne31>(8, 64, Elem::<QuadMersenne31>::from_raw([7, 12]));

    assert_eq!(Aes8::NAME, "GF(2^8)/0x11B");
    assert_eq!(Elem::<Aes8>::GENERATOR.to_raw(), 0x03);
    check_buffer_wire::<Aes8>(1, 8, Elem::<Aes8>::from_raw(0x53));

    assert_eq!(Rs8::NAME, "GF(2^8)/0x11D");
    assert_eq!(Elem::<Rs8>::GENERATOR.to_raw(), 0x02);
    check_buffer_wire::<Rs8>(1, 8, Elem::<Rs8>::from_raw(0xCA));

    assert_eq!(Rijndael16::NAME, "GF(2^16)");
    assert_eq!(Elem::<Rijndael16>::GENERATOR.to_raw(), 0x0108);
    check_buffer_wire::<Rijndael16>(2, 16, Elem::<Rijndael16>::from_raw(0xABCD));

    assert_eq!(Rijndael32::NAME, "GF(2^32)");
    assert_eq!(Elem::<Rijndael32>::GENERATOR.to_raw(), 0x0001_0002);
    check_buffer_wire::<Rijndael32>(4, 32, Elem::<Rijndael32>::from_raw(0x1234_5678));

    assert_eq!(Rijndael64::NAME, "GF(2^64)");
    assert_eq!(
        Elem::<Rijndael64>::GENERATOR.to_raw(),
        0x0000_0001_0000_0004
    );
    check_buffer_wire::<Rijndael64>(8, 64, Elem::<Rijndael64>::from_raw(0x0123_4567_89AB_CDEF));

    assert_eq!(FanPaar2::NAME, "Fan-Paar GF(2^2)");
    assert_eq!(Elem::<FanPaar2>::GENERATOR.to_raw(), 0x02);
    check_buffer_wire::<FanPaar2>(1, 2, Elem::<FanPaar2>::from_raw(0x03));

    assert_eq!(FanPaar4::NAME, "Fan-Paar GF(2^4)");
    assert_eq!(Elem::<FanPaar4>::GENERATOR.to_raw(), 0x07);
    check_buffer_wire::<FanPaar4>(1, 4, Elem::<FanPaar4>::from_raw(0x0D));

    assert_eq!(FanPaar8::NAME, "Fan-Paar GF(2^8)");
    assert_eq!(Elem::<FanPaar8>::GENERATOR.to_raw(), 0x2d);
    check_buffer_wire::<FanPaar8>(1, 8, Elem::<FanPaar8>::from_raw(0xA8));

    assert_eq!(FanPaar16::NAME, "Fan-Paar GF(2^16)");
    assert_eq!(Elem::<FanPaar16>::GENERATOR.to_raw(), 0xe2de);
    check_buffer_wire::<FanPaar16>(2, 16, Elem::<FanPaar16>::from_raw(0xF8A4));

    assert_eq!(FanPaar32::NAME, "Fan-Paar GF(2^32)");
    assert_eq!(Elem::<FanPaar32>::GENERATOR.to_raw(), 0x03e2_1cea);
    check_buffer_wire::<FanPaar32>(4, 32, Elem::<FanPaar32>::from_raw(0xDEAD_BEEF));

    assert_eq!(FanPaar64::NAME, "Fan-Paar GF(2^64)");
    assert_eq!(Elem::<FanPaar64>::GENERATOR.to_raw(), 0x070f_870d_cd9c_1d88);
    check_buffer_wire::<FanPaar64>(8, 64, Elem::<FanPaar64>::from_raw(0xC84D_6191_1083_1CEF));

    // Verify full multiplicative order of every shipped GENERATOR
    fn check_gen_order<F: HasGenerator>(order_m1: u128, prime_factors: &[u128]) {
        let g = Elem::<F>::GENERATOR;
        let om1 = Uint::<2>::from_u128(order_m1);
        assert_eq!(g.pow(&om1), Elem::<F>::ONE, "order for {}", F::NAME);
        for &q in prime_factors {
            let sub_exp = Uint::<2>::from_u128(order_m1 / q);
            assert_ne!(
                g.pow(&sub_exp),
                Elem::<F>::ONE,
                "proper divisor factor {q} for {}",
                F::NAME
            );
        }
    }
    check_gen_order::<Mersenne31>(0x7FFF_FFFE, &[2, 3, 7, 11, 31, 151, 331]);
    check_gen_order::<Goldilocks>(0xFFFF_FFFF_0000_0000, &[2, 3, 5, 17, 257, 65_537]);
    check_gen_order::<QuadMersenne31>(0x3FFF_FFFF_0000_0000, &[2, 3, 7, 11, 31, 151, 331]);
    check_gen_order::<FanPaar2>(3, &[3]);
    check_gen_order::<FanPaar4>(15, &[3, 5]);
    check_gen_order::<Aes8>(255, &[3, 5, 17]);
    check_gen_order::<Rs8>(255, &[3, 5, 17]);
    check_gen_order::<FanPaar8>(255, &[3, 5, 17]);
    check_gen_order::<Rijndael16>(65_535, &[3, 5, 17, 257]);
    check_gen_order::<FanPaar16>(65_535, &[3, 5, 17, 257]);
    check_gen_order::<Rijndael32>(u128::from(u32::MAX), &[3, 5, 17, 257, 65_537]);
    check_gen_order::<FanPaar32>(u128::from(u32::MAX), &[3, 5, 17, 257, 65_537]);
    check_gen_order::<Rijndael64>(
        u128::from(u64::MAX),
        &[3, 5, 17, 257, 641, 65_537, 6_700_417],
    );
    check_gen_order::<FanPaar64>(
        u128::from(u64::MAX),
        &[3, 5, 17, 257, 641, 65_537, 6_700_417],
    );
}

#[test]
fn frozen_4x_canonical_ladder_and_tower_fixtures() {
    // 1. Fan-Paar canonical tower chain: Gf1 -> FanPaar2 -> 4 -> 8 -> 16 -> 32 -> 64
    let fp1_2 = Embedding::<Gf1, FanPaar2>::canonical().unwrap();
    let fp2_4 = Embedding::<FanPaar2, FanPaar4>::canonical().unwrap();
    let fp4_8 = Embedding::<FanPaar4, FanPaar8>::canonical().unwrap();
    let fp8_16 = Embedding::<FanPaar8, FanPaar16>::canonical().unwrap();
    let fp16_32 = Embedding::<FanPaar16, FanPaar32>::canonical().unwrap();
    let fp32_64 = Embedding::<FanPaar32, FanPaar64>::canonical().unwrap();
    assert_eq!(fp1_2.embed(Elem::<Gf1>::ONE).to_raw(), 1);
    assert_eq!(fp2_4.embed(Elem::<FanPaar2>::from_raw(3)).to_raw(), 3);
    assert_eq!(fp4_8.embed(Elem::<FanPaar4>::from_raw(0xD)).to_raw(), 0xD);
    assert_eq!(
        fp8_16.embed(Elem::<FanPaar8>::from_raw(0xAB)).to_raw(),
        0xAB
    );
    assert_eq!(
        fp16_32.embed(Elem::<FanPaar16>::from_raw(0xBEEF)).to_raw(),
        0xBEEF
    );
    assert_eq!(
        fp32_64
            .embed(Elem::<FanPaar32>::from_raw(0x1234_5678))
            .to_raw(),
        0x1234_5678
    );

    // 2. Rijndael tower chain: Aes8 -> Rijndael16 -> 32 -> 64 + frozen Ref2/Ref4 -> Aes8 ladder
    let r2_4 = Embedding::<Ref2, Ref4>::canonical().unwrap();
    let r4_8 = Embedding::<Ref4, Aes8>::canonical().unwrap();
    let r2_8 = Embedding::<Ref2, Aes8>::canonical().unwrap();
    assert_eq!(r2_4.embed(Elem::<Ref2>::from_raw(2)).to_raw(), 0x6);
    assert_eq!(r4_8.embed(Elem::<Ref4>::from_raw(2)).to_raw(), 0x5C);
    assert_eq!(r2_8.embed(Elem::<Ref2>::from_raw(2)).to_raw(), 0xBC);

    let r8_16 = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
    let r16_32 = Embedding::<Rijndael16, Rijndael32>::canonical().unwrap();
    let r32_64 = Embedding::<Rijndael32, Rijndael64>::canonical().unwrap();
    assert_eq!(r8_16.embed(Elem::<Aes8>::from_raw(0x57)).to_raw(), 0x0057);
    assert_eq!(
        r16_32.embed(Elem::<Rijndael16>::from_raw(0x1234)).to_raw(),
        0x0000_1234
    );
    assert_eq!(
        r32_64
            .embed(Elem::<Rijndael32>::from_raw(0xDEAD_BEEF))
            .to_raw(),
        0xDEAD_BEEF
    );

    // 3. Frozen RS <-> AES involution 0xffaa_cc88_f0a0_c080
    const FROZEN_RS: u64 = 0xffaa_cc88_f0a0_c080;
    let rs_to_aes = Isomorphism::<Rs8, Aes8>::canonical().unwrap();
    let aes_to_rs = Isomorphism::<Aes8, Rs8>::canonical().unwrap();
    for b in 0..=u8::MAX {
        let exp = affine_apply(FROZEN_RS, b);
        assert_eq!(rs_to_aes.apply(Elem::<Rs8>::from_raw(b)).to_raw(), exp);
        assert_eq!(aes_to_rs.apply(Elem::<Aes8>::from_raw(b)).to_raw(), exp);
    }

    // 4. FanPaar <-> Rijndael canonical isomorphisms up to degree 64
    let fp64_r64 = Isomorphism::<FanPaar64, Rijndael64>::canonical().unwrap();
    let x64 = Elem::<FanPaar64>::from_raw(0x070f_870d_cd9c_1d88);
    assert_eq!(fp64_r64.unapply(fp64_r64.apply(x64)), x64);
}

// ---------------------------------------------------------------------------
// Fixed Small NTT / Additive-NTT Butterfly Round-Trips
// ---------------------------------------------------------------------------

fn bit_reverse_perm<F: FieldBuffer>(buf: &mut [u8]) {
    let n = buf.len() / F::BYTES;
    let log_n = n.trailing_zeros();
    for i in 0..n {
        let j = (i.reverse_bits()) >> (usize::BITS - log_n);
        if i < j {
            let off_i = i * F::BYTES;
            let off_j = j * F::BYTES;
            for k in 0..F::BYTES {
                buf.swap(off_i + k, off_j + k);
            }
        }
    }
}

fn eval_poly_horner<F: Field>(coeffs: &[Elem<F>], x: Elem<F>) -> Elem<F> {
    let mut acc = Elem::<F>::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn ntt_dit_forward_and_dif_inverse<F: HasTwoAdicRoot + FieldBuffer>(coeffs: &[Elem<F>]) {
    let n = coeffs.len();
    assert!(n.is_power_of_two() && n >= 2);
    let log_n = n.trailing_zeros();
    let w_n = Elem::<F>::two_adic_root(log_n).expect("two-adic root exists for N");
    let w_n_inv = w_n.inv();

    let mut bytes = vec![0u8; n * F::BYTES];
    ops::pack::<F>(&mut bytes, coeffs);

    // 1. Bit-reversed input + radix-2 DIT stages -> natural-order evaluations [P(w^0), ..., P(w^{n-1})]
    bit_reverse_perm::<F>(&mut bytes);
    let mut step = 1usize;
    while step < n {
        let step_bytes = step * F::BYTES;
        let tw_step = w_n.pow((n / (2 * step)) as u64);
        for chunk in bytes.chunks_exact_mut(2 * step_bytes) {
            let (lo, hi) = chunk.split_at_mut(step_bytes);
            let mut tw = Elem::<F>::ONE;
            for j in 0..step {
                let off = j * F::BYTES;
                ops::butterfly_dit_assign::<F>(
                    &mut lo[off..off + F::BYTES],
                    &mut hi[off..off + F::BYTES],
                    tw,
                );
                tw *= tw_step;
            }
        }
        step *= 2;
    }

    // Verify NTT output matches independent Horner polynomial evaluation at every w^k!
    let mut evals = vec![Elem::<F>::ZERO; n];
    ops::unpack::<F>(&mut evals, &bytes);
    for (k, &got) in evals.iter().enumerate() {
        let pt = w_n.pow(k as u64);
        assert_eq!(got, eval_poly_horner(coeffs, pt), "NTT eval at w^{k}");
    }

    // 2. Inverse radix-2 DIF stages with w_n^-1 + bit-reverse + scale by 1/N
    let mut half = n / 2;
    while half >= 1 {
        let half_bytes = half * F::BYTES;
        let tw_step = w_n_inv.pow((n / (2 * half)) as u64);
        for chunk in bytes.chunks_exact_mut(2 * half_bytes) {
            let (lo, hi) = chunk.split_at_mut(half_bytes);
            let mut tw = Elem::<F>::ONE;
            for j in 0..half {
                let off = j * F::BYTES;
                ops::butterfly_dif_assign::<F>(
                    &mut lo[off..off + F::BYTES],
                    &mut hi[off..off + F::BYTES],
                    tw,
                );
                tw *= tw_step;
            }
        }
        half /= 2;
    }
    bit_reverse_perm::<F>(&mut bytes);
    let n_elem = Elem::<F>::from_nat_mod_char(Nat::from(n as u64));
    ops::mul_assign::<F>(&mut bytes, n_elem.inv());

    let mut recovered = vec![Elem::<F>::ZERO; n];
    ops::unpack::<F>(&mut recovered, &bytes);
    assert_eq!(recovered, coeffs, "NTT roundtrip for {}", F::NAME);
}

#[test]
fn frozen_ntt_and_additive_butterfly_roundtrips() {
    // 1. Mersenne31: size-2 NTT using TWO_ADIC_ROOT = -1
    let m31_coeffs = [
        Elem::<Mersenne31>::from_raw(123_456),
        Elem::<Mersenne31>::from_raw(0x7FFF_FFFE),
    ];
    ntt_dit_forward_and_dif_inverse(&m31_coeffs);

    // 2. Goldilocks: size-8 and size-16 NTT
    let gl_coeffs: Vec<_> = (0..16u64)
        .map(|i| Elem::<Goldilocks>::from_raw(i * 1_000_003 + 7))
        .collect();
    ntt_dit_forward_and_dif_inverse(&gl_coeffs[..8]);
    ntt_dit_forward_and_dif_inverse(&gl_coeffs);

    // 3. QuadMersenne31: size-8 and size-16 NTT
    let qm_coeffs: Vec<_> = (0..16u32)
        .map(|i| Elem::<QuadMersenne31>::from_raw([i * 17 + 3, i * 29 + 5]))
        .collect();
    ntt_dit_forward_and_dif_inverse(&qm_coeffs[..8]);
    ntt_dit_forward_and_dif_inverse(&qm_coeffs);

    // 4. Aes8 & Rijndael16: multi-stage radix-2 additive NTT forward/inverse round-trip
    //    plus multiplicative radix-5/3 DFT round-trip using root_of_unity
    fn check_binary_additive_ntt<F: BinaryField + FieldBuffer>(coeffs: &[Elem<F>]) {
        let n = coeffs.len();
        assert!(n.is_power_of_two() && n >= 2);
        let log_n = n.trailing_zeros();
        let orig: Vec<u8> = {
            let mut b = vec![0u8; n * F::BYTES];
            ops::pack::<F>(&mut b, coeffs);
            b
        };
        let mut work = orig.clone();
        let g = Elem::<F>::from_index(2u64).unwrap();

        // Forward stages: s = log_n - 1 down to 0
        for s in (0..log_n).rev() {
            let half = 1usize << s;
            let half_bytes = half * F::BYTES;
            for (blk, chunk) in work.chunks_exact_mut(2 * half_bytes).enumerate() {
                let tw = g.pow((blk as u64) + 1) + Elem::<F>::from_index(u64::from(s)).unwrap();
                let (lo, hi) = chunk.split_at_mut(half_bytes);
                ops::butterfly_additive_forward_assign::<F>(lo, hi, tw);
            }
        }
        assert_ne!(work, orig, "additive NTT transformed buffer");

        // Inverse stages: s = 0 up to log_n - 1 (exact reverse order, identical twiddles)
        for s in 0..log_n {
            let half = 1usize << s;
            let half_bytes = half * F::BYTES;
            for (blk, chunk) in work.chunks_exact_mut(2 * half_bytes).enumerate() {
                let tw = g.pow((blk as u64) + 1) + Elem::<F>::from_index(u64::from(s)).unwrap();
                let (lo, hi) = chunk.split_at_mut(half_bytes);
                ops::butterfly_additive_inverse_assign::<F>(lo, hi, tw);
            }
        }
        assert_eq!(work, orig, "additive NTT roundtrip for {}", F::NAME);
    }

    let aes_c: Vec<_> = (0..16u8)
        .map(|i| Elem::<Aes8>::from_raw(i.wrapping_mul(37).wrapping_add(1)))
        .collect();
    check_binary_additive_ntt(&aes_c);

    let r16_c: Vec<_> = (0..16u16)
        .map(|i| Elem::<Rijndael16>::from_raw(i.wrapping_mul(0x1337).wrapping_add(5)))
        .collect();
    check_binary_additive_ntt(&r16_c);

    // Multiplicative root_of_unity(15) DFT round-trip in Aes8 and Rijndael16 (since 15 | 255 | 65535)
    fn check_odd_length_dft<F: HasGenerator>(coeffs: &[Elem<F>]) {
        let n = coeffs.len();
        let w = Elem::<F>::root_of_unity(n as u64).unwrap();
        let w_inv = w.inv();
        let evals: Vec<_> = (0..n)
            .map(|k| eval_poly_horner(coeffs, w.pow(k as u64)))
            .collect();
        let n_inv = Elem::<F>::from_nat_mod_char(Nat::from(n as u64)).inv();
        let recovered: Vec<_> = (0..n)
            .map(|k| eval_poly_horner(&evals, w_inv.pow(k as u64)) * n_inv)
            .collect();
        assert_eq!(recovered, coeffs, "DFT roundtrip for {}", F::NAME);
    }
    check_odd_length_dft(&aes_c[..15]);
    check_odd_length_dft(&r16_c[..15]);
}
