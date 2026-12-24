//! Comprehensive acceptance and contract verification for UOW-05 (`fgf::maps`
//! and normative relative coordinates):
//! - Frozen 4.x reference-ladder and odd-characteristic fixtures via `canonical()` / `from_images()`
//! - Cross-nominal equal-modulus primes and towers (`S::Prime != T::Prime`)
//! - Unified `Compose::then(&rhs)` across all 4 combinations, canonical coherence, and non-canonical twists
//! - Normative relative coordinate basis (`basis_element`, `to_coordinates_into`, `from_coordinates`)
//!   with `gcd(m, n_i) > 1`, structural component agreement, E3 panic-before-mutation, and reconstruction invariance
//! - Zero-allocation verification across all map operations
//! - E1/E3/!Copy/sealed-Compose/removed-4.x-API compile-fail checks via out-of-process `rustc`

use core::fmt::Write as _;
use fgf::binary::{
    Aes8, BinaryField, FanPaar2, FanPaar4, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf1,
    Rijndael16, Rijndael32, Rijndael64, Rs8,
};
use fgf::extension::{ExtensionField, QuadMersenne31};
use fgf::maps::{Compose, Embedding, ImageError, Isomorphism};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldElem};

// ---------------------------------------------------------------------------
// Field declarations covering shipped, cross-nominal, wide, and multi-level towers
// ---------------------------------------------------------------------------

fgf::field! {
    // Reference binary fields
    pub Ref2 = binary(0x7);
    pub Ref4 = binary(0x13);
    pub Ref8 = binary(0x11B);

    // Custom towers matching/isomorphic to shipped Rijndael rows
    pub SameAsRij16 = extension(Ref8, [0x20, 0x01], storage = packed);
    pub Custom32 = extension(Rijndael16, [[0x01, 0x20], [0x01, 0x00]], storage = packed);

    // Independently declared equal-modulus primes & extensions (`S::Prime != T::Prime`).
    pub PrimeA17 = prime(17, generator = 3);
    pub PrimeB17 = prime(17, generator = 3);
    pub ExtA17 = extension(PrimeA17, [3, 0]);
    pub ExtB17 = extension(PrimeB17, [3, 0]);
    pub TowerB17 = extension(ExtB17, [[-1, -3], 0]);

    // User copy of Mersenne31, Goldilocks, and QuadMersenne31.
    pub UserM31 = prime(0x7FFF_FFFF, generator = 7);
    pub UserQM31 = extension(UserM31, [1, 0]);
    pub QuarticQM31 = extension(QuadMersenne31, [[-1, -2], 0]);
    pub UserGL = prime(0xFFFF_FFFF_0000_0001, generator = 7);
    pub ExtUserGL = extension(UserGL, [-7, 0]);
    pub ExtShippedGL = extension(Goldilocks, [-7, 0]);

    // Independently declared equal-modulus wide 512-bit primes and towers.
    pub P512A = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    pub P512B = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    pub P512a2 = extension(P512A, [1, 0]);
    pub P512a4 = extension(P512a2, [[-1, -2], 0]);
    pub P512b2 = extension(P512B, [1, 0]);
    pub P512b4 = extension(P512b2, [[-1, -2], 0]);
    pub P512b8 = extension(P512b4, [[0, [-1, 0]], 0]);

    // Degree-64 odd-characteristic flat extension.
    pub P64Mod1 = prime(0xffff_ffff_ffff_ffad);
    pub OddDeg64 = extension(
        P64Mod1,
        [
            -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );

    // Small odd towers for brute-force enumeration and non-canonical twists.
    pub R3 = prime(3);
    pub G9 = extension(R3, [2, 2]);
    pub G9Alt = extension(R3, [1, 0]);
    pub G81Quartic = extension(R3, [2, 0, 2, 0]);
    pub G81Ext = extension(G9Alt, [[2, 2], 0]);

    // Odd-characteristic 2 -> 6 -> 12 -> 24 tower over GF(3) (gcd(4, 6) = 2 > 1).
    pub F3d6 = extension(G9Alt, [[2, 0], [2, 0], 0]);
    pub F3d12 = extension(F3d6, [[[-1, -1], 0, 0], 0]);
    pub F3d24 = extension(F3d12, [[0, [[-1, 0], 0, 0]], 0]);

    // Binary 2 -> 6 -> 12 -> 24 tower (gcd(4, 6) = 2 > 1).
    pub B6 = extension(FanPaar2, [[1, 0], 0, [0, 1]], storage = packed);
    pub B12 = extension(B6, [[0, [1, 0], 0], [[1, 0], 0, 0]], storage = packed);
    pub B24 = extension(B12, [[0, [0, [1, 0], 0]], [[[1, 0], 0, 0], 0]], storage = packed);

    // Storage-distinct identical algebraic extensions over Gf1, and Normal/Cantor bases.
    pub Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0]);
    pub Gf1Pack5 = extension(Gf1, [1, 0, 1, 0, 0], storage = packed);
    pub Norm8 = binary(0x11B, basis = normal(0x20));
    pub Cant8 = binary(0x11B, basis = cantor(0x20));
    pub Norm16 = extension(Norm8, [0x20, 0x01], storage = packed);

    // Uncovered binary cubic/sextic and wide flat fields.
    pub Gf8Cubic = extension(Gf1, [1, 1, 0], storage = packed);
    pub Gf64Sextic = extension(Gf1, [1, 1, 0, 0, 0, 0], storage = packed);
    pub Flat12 = binary(0x1053);
    pub Flat24 = binary(0x100_001B);
}

// ---------------------------------------------------------------------------
// Oracles and sampling helpers
// ---------------------------------------------------------------------------

fn oracle_mul(field: u128, n: u32, x: u64, y: u64) -> u64 {
    let mut acc: u128 = 0;
    for k in 0..n {
        if (y >> k) & 1 == 1 {
            acc ^= u128::from(x) << k;
        }
    }
    let mut k = 2 * n;
    while k > n {
        k -= 1;
        if (acc >> k) & 1 == 1 {
            acc ^= field << (k - n);
        }
    }
    acc as u64
}

fn oracle_powers(field: u128, m: u32, r: u64, x: u64) -> u64 {
    let mut acc = 0;
    let mut power = 1;
    for i in 0..m {
        if (x >> i) & 1 == 1 {
            acc ^= power;
        }
        power = oracle_mul(field, m, power, r);
    }
    acc
}

fn samples(degree: u32, extra: u64) -> Vec<u64> {
    let full = if degree >= 64 {
        u64::MAX
    } else {
        (1u64 << degree) - 1
    };
    let mut values = vec![
        0,
        1,
        2 & full,
        7 & full,
        full,
        full ^ 1,
        1u64 << (degree - 1),
    ];
    let mut state = 0x0123_4567_89ab_cdefu64 ^ extra;
    for _ in 0..16 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        values.push(state & full);
    }
    values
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

fn elements<F: Field>(order: u64) -> Vec<Elem<F>> {
    (0..order)
        .map(|i| Elem::<F>::from_index(i).expect("index below order"))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Frozen 4.x reference ladder, shipped fixtures, and canonical coherence
// ---------------------------------------------------------------------------

#[test]
fn frozen_ladder_fixtures_and_shipped_isomorphisms() {
    let one_two = Embedding::<Gf1, Ref2>::canonical().unwrap();
    for w in 0..2u64 {
        assert_eq!(
            u64::from(
                one_two
                    .embed(Elem::<Gf1>::from_index(w).unwrap())
                    .to_index()
            ),
            w
        );
    }

    let two_four = Embedding::<Ref2, Ref4>::canonical().unwrap();
    assert_eq!(
        two_four
            .embed(Elem::<Ref2>::from_index(2).unwrap())
            .to_index(),
        0x6
    );
    for w in 0..4u64 {
        let x = Elem::<Ref2>::from_index(w).unwrap();
        assert_eq!(
            u64::from(two_four.embed(x).to_index()),
            oracle_powers(0x13, 4, 0x6, w)
        );
    }

    let four_eight = Embedding::<Ref4, Aes8>::canonical().unwrap();
    assert_eq!(
        four_eight
            .embed(Elem::<Ref4>::from_index(2).unwrap())
            .to_index(),
        0x5C
    );
    for w in 0..16u64 {
        let x = Elem::<Ref4>::from_index(w).unwrap();
        assert_eq!(
            u64::from(four_eight.embed(x).to_index()),
            oracle_powers(0x11B, 8, 0x5C, w)
        );
    }

    let two_eight = Embedding::<Ref2, Aes8>::canonical().unwrap();
    assert_eq!(
        two_eight
            .embed(Elem::<Ref2>::from_index(2).unwrap())
            .to_index(),
        0xBC
    );

    // Frozen RS <-> AES involution
    const FROZEN_RS: u64 = 0xffaa_cc88_f0a0_c080;
    let rs_to_aes = Isomorphism::<Rs8, Aes8>::canonical().unwrap();
    let aes_to_rs = Isomorphism::<Aes8, Rs8>::canonical().unwrap();
    assert_eq!(rs_to_aes.inverse().to_images(), aes_to_rs.to_images());
    for byte in 0..=u8::MAX {
        let expected = affine_apply(FROZEN_RS, byte);
        assert_eq!(
            rs_to_aes.apply(Elem::<Rs8>::from_raw(byte)).to_raw(),
            expected
        );
        assert_eq!(
            aes_to_rs.apply(Elem::<Aes8>::from_raw(byte)).to_raw(),
            expected
        );
    }

    // Tower mutual isomorphisms up to degree 64 and custom structural copies
    fn check_iso<S: BinaryField, T: BinaryField>(deg: u32) {
        let f = Isomorphism::<S, T>::canonical().unwrap();
        let b = Isomorphism::<T, S>::canonical().unwrap();
        assert_eq!(f.inverse().to_images(), b.to_images());
        assert_eq!(b.inverse().to_images(), f.to_images());
        for &w in &samples(deg, 0x51) {
            let x = Elem::<S>::from_index(w).unwrap();
            let y = f.apply(x);
            assert_eq!(b.apply(y), x);
            assert_eq!(f.unapply(y), x);
        }
    }
    check_iso::<Aes8, Norm8>(8);
    check_iso::<Aes8, Cant8>(8);
    check_iso::<FanPaar8, Aes8>(8);
    check_iso::<FanPaar16, Rijndael16>(16);
    check_iso::<FanPaar32, Rijndael32>(32);
    check_iso::<FanPaar64, Rijndael64>(64);
    check_iso::<Custom32, Rijndael32>(32);
    check_iso::<SameAsRij16, Rijndael16>(16);
    check_iso::<Gf1Comp5, Gf1Pack5>(5);

    // Basis & extension-over-basis structural lift
    let n8_n16 = Embedding::<Norm8, Norm16>::canonical().unwrap();
    let a8_n16 = Embedding::<Aes8, Norm16>::canonical().unwrap();
    let a8_n8 = Isomorphism::<Aes8, Norm8>::canonical().unwrap();
    assert_eq!(a8_n8.then(&n8_n16).to_images(), a8_n16.to_images());
    for byte in 0..=u8::MAX {
        let x = Elem::<Aes8>::from_raw(byte);
        assert_eq!(n8_n16.embed(a8_n8.apply(x)), a8_n16.embed(x));
    }

    // Prime subfield embeds into wide flat binary fields
    let gf1_12 = Embedding::<Gf1, Flat12>::canonical().unwrap();
    let gf1_24 = Embedding::<Gf1, Flat24>::canonical().unwrap();
    assert_eq!(gf1_12.embed(Elem::<Gf1>::ONE), Elem::<Flat12>::ONE);
    assert_eq!(gf1_24.embed(Elem::<Gf1>::ONE), Elem::<Flat24>::ONE);
    assert_eq!(gf1_12.restrict(Elem::<Flat12>::from_raw(2)), None);
    assert_eq!(gf1_24.restrict(Elem::<Flat24>::from_raw(2)), None);

    // Uncovered pairs return None from canonical()
    assert!(Embedding::<Gf8Cubic, Gf64Sextic>::canonical().is_none());
    assert!(Embedding::<Flat12, Flat24>::canonical().is_none());
    assert!(Embedding::<G9, G81Quartic>::canonical().is_none());
    assert!(Isomorphism::<G9, G9Alt>::canonical().is_none());
}

#[test]
fn canonical_triangles_and_identity_coherence() {
    // Mixed binary triangles via all 4 Compose arms
    let e_2_4 = Embedding::<Ref2, Ref4>::canonical().unwrap();
    let e_4_fp16 = Embedding::<Ref4, FanPaar16>::canonical().unwrap();
    let e_2_fp16 = Embedding::<Ref2, FanPaar16>::canonical().unwrap();
    assert_eq!(e_2_4.then(&e_4_fp16).to_images(), e_2_fp16.to_images());

    let i_fp16_r16 = Isomorphism::<FanPaar16, Rijndael16>::canonical().unwrap();
    let e_4_r16 = Embedding::<Ref4, Rijndael16>::canonical().unwrap();
    assert_eq!(e_4_fp16.then(&i_fp16_r16).to_images(), e_4_r16.to_images());

    let i_fp8_aes = Isomorphism::<FanPaar8, Aes8>::canonical().unwrap();
    let e_aes_r64 = Embedding::<Aes8, Rijndael64>::canonical().unwrap();
    let e_fp8_r64 = Embedding::<FanPaar8, Rijndael64>::canonical().unwrap();
    assert_eq!(
        i_fp8_aes.then(&e_aes_r64).to_images(),
        e_fp8_r64.to_images()
    );

    let i_cant_aes = Isomorphism::<Cant8, Aes8>::canonical().unwrap();
    let i_aes_fp8 = Isomorphism::<Aes8, FanPaar8>::canonical().unwrap();
    let i_cant_fp8 = Isomorphism::<Cant8, FanPaar8>::canonical().unwrap();
    assert_eq!(
        i_cant_aes.then(&i_aes_fp8).to_images(),
        i_cant_fp8.to_images()
    );

    // Canonical self-isomorphism equals Isomorphism::identity()
    assert_eq!(
        Isomorphism::<Rijndael64, Rijndael64>::canonical()
            .unwrap()
            .to_images(),
        Isomorphism::<Rijndael64, Rijndael64>::identity().to_images()
    );
    assert_eq!(
        Isomorphism::<G81Ext, G81Ext>::canonical()
            .unwrap()
            .to_images(),
        Isomorphism::<G81Ext, G81Ext>::identity().to_images()
    );
    assert_eq!(
        Isomorphism::<Mersenne31, Mersenne31>::canonical()
            .unwrap()
            .to_images(),
        Isomorphism::<Mersenne31, Mersenne31>::identity().to_images()
    );

    // Compose via generic trait bound
    fn generic_then<M: Compose<Rhs>, Rhs>(lhs: &M, rhs: &Rhs) -> M::Output {
        lhs.then(rhs)
    }
    let gen_comp = generic_then(&e_2_4, &e_4_fp16);
    assert_eq!(gen_comp.to_images(), e_2_fp16.to_images());
}

// ---------------------------------------------------------------------------
// 2. Cross-nominal equal-modulus primes, towers, and wide 512-bit fields
// ---------------------------------------------------------------------------

#[test]
fn cross_nominal_equal_modulus_primes_and_wide_towers() {
    // Degree-1 equal-modulus primes (user vs user, user vs shipped Mersenne31)
    let iso_17 = Isomorphism::<PrimeA17, PrimeB17>::canonical().unwrap();
    assert_eq!(Isomorphism::<PrimeA17, PrimeB17>::image_count(), 0);
    assert!(iso_17.to_images().is_empty());
    for r in 0..17u64 {
        let a = Elem::<PrimeA17>::from_residue(r).unwrap();
        let b = iso_17.apply(a);
        assert_eq!(b.to_raw(), r as u8);
        assert_eq!(iso_17.unapply(b), a);
    }

    let iso_m31 = Isomorphism::<UserM31, Mersenne31>::canonical().unwrap();
    let iso_qm31 = Isomorphism::<UserQM31, QuadMersenne31>::canonical().unwrap();
    let e_m31_qm31 = Embedding::<UserM31, QuadMersenne31>::canonical().unwrap();
    let e_user_quartic = Embedding::<UserQM31, QuarticQM31>::canonical().unwrap();
    let e_qm_quartic = Embedding::<QuadMersenne31, QuarticQM31>::canonical().unwrap();

    // Triangle across distinct nominal prime types: UserQM31 -> QuadMersenne31 -> QuarticQM31
    assert_eq!(
        iso_qm31.then(&e_qm_quartic).to_images(),
        e_user_quartic.to_images()
    );
    let m_val = Elem::<UserM31>::from_raw(123_456_789);
    assert_eq!(
        e_m31_qm31.embed(m_val),
        Elem::<QuadMersenne31>::from_raw([123_456_789, 0])
    );
    assert_eq!(e_m31_qm31.restrict(e_m31_qm31.embed(m_val)), Some(m_val));
    assert_eq!(
        iso_m31.apply(m_val),
        Elem::<Mersenne31>::from_raw(123_456_789)
    );

    // User Goldilocks vs shipped Goldilocks (distinct nominal primes, GoldilocksFold)
    let iso_gl = Isomorphism::<UserGL, Goldilocks>::canonical().unwrap();
    let iso_ext_gl = Isomorphism::<ExtUserGL, ExtShippedGL>::canonical().unwrap();
    let gl_emb = Embedding::<UserGL, ExtShippedGL>::canonical().unwrap();
    let gl_u = fgf::elem!(UserGL, -42);
    assert_eq!(iso_gl.unapply(iso_gl.apply(gl_u)), gl_u);
    assert_eq!(gl_emb.restrict(gl_emb.embed(gl_u)), Some(gl_u));
    let gl_ext_u = fgf::elem!(ExtUserGL, [17, -9]);
    assert_eq!(iso_ext_gl.unapply(iso_ext_gl.apply(gl_ext_u)), gl_ext_u);

    // 17-prime extensions across distinct nominal primes
    let iso_ext17 = Isomorphism::<ExtA17, ExtB17>::canonical().unwrap();
    let emb_ext17_tower = Embedding::<ExtA17, TowerB17>::canonical().unwrap();
    let emb_prime_tower = Embedding::<PrimeA17, TowerB17>::canonical().unwrap();
    let emb_a17_ext17 = Embedding::<PrimeA17, ExtA17>::canonical().unwrap();
    assert_eq!(
        emb_a17_ext17.then(&emb_ext17_tower).to_images(),
        emb_prime_tower.to_images()
    );
    let v = fgf::elem!(ExtA17, [5, 11]);
    assert_eq!(iso_ext17.unapply(iso_ext17.apply(v)), v);
    assert_eq!(emb_ext17_tower.restrict(emb_ext17_tower.embed(v)), Some(v));

    // Closed-form quadratic Frobenius / trace / norm across distinct nominal prime base
    let w = fgf::elem!(TowerB17, [[2, 7], [3, 9]]);
    let conj = emb_ext17_tower.frobenius(w);
    assert_eq!(conj, w.pow(ExtA17::ORDER));
    assert_eq!(emb_ext17_tower.embed(emb_ext17_tower.trace(w)), w + conj);
    assert_eq!(emb_ext17_tower.embed(emb_ext17_tower.norm(w)), w * conj);

    // Wide 512-bit equal-modulus primes and 4096-bit order tower across distinct prime types
    let p512_iso = Isomorphism::<P512A, P512B>::canonical().unwrap();
    let p512_2_iso = Isomorphism::<P512a2, P512b2>::canonical().unwrap();
    let p512_emb_2_8 = Embedding::<P512a2, P512b8>::canonical().unwrap();
    let p512_emb_1_8 = Embedding::<P512A, P512b8>::canonical().unwrap();
    assert_eq!(P512b8::ORDER.bits(), 4096);

    let wide_p = fgf::elem!(P512A, -0x1234_5678_9abc_def0);
    assert_eq!(p512_iso.unapply(p512_iso.apply(wide_p)), wide_p);
    assert_eq!(
        p512_emb_1_8.restrict(p512_emb_1_8.embed(wide_p)),
        Some(wide_p)
    );

    let wide_2 = fgf::elem!(P512a2, [0xdead_beef, -0xcafe_babe]);
    assert_eq!(p512_2_iso.unapply(p512_2_iso.apply(wide_2)), wide_2);
    let lifted = p512_emb_2_8.embed(wide_2);
    assert!(p512_emb_2_8.contains(lifted));
    assert_eq!(p512_emb_2_8.restrict(lifted), Some(wide_2));
    assert_eq!(p512_emb_2_8.frobenius(lifted), lifted);

    // Non-structural 512-bit Frobenius twist: `t -> -t` in P512a2 -> P512b8
    let canon_t = p512_emb_2_8.to_images()[0];
    let twisted = Embedding::<P512a2, P512b8>::from_images(&[-canon_t]).unwrap();
    let non_elem = fgf::elem!(P512b8, [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]);
    let mut coords = [Elem::<P512a2>::ZERO; 4];
    twisted.to_coordinates_into(&mut coords, non_elem);
    assert_eq!(twisted.from_coordinates(&coords), non_elem);
    assert_eq!(twisted.restrict(twisted.embed(wide_2)), Some(wide_2));
    assert_eq!(twisted.restrict(non_elem), None);

    // Degree-64 odd-characteristic flat extension
    let emb_64 = Embedding::<P64Mod1, OddDeg64>::canonical().unwrap();
    assert_eq!(emb_64.relative_degree(), 64);
    let el64 = fgf::elem!(P64Mod1, -77);
    assert_eq!(emb_64.restrict(emb_64.embed(el64)), Some(el64));
    let mut d64 = [Elem::<P64Mod1>::ZERO; 64];
    let target64 = Elem::<OddDeg64>::from_index(123_456_789u64).unwrap();
    emb_64.to_coordinates_into(&mut d64, target64);
    assert_eq!(emb_64.from_coordinates(&d64), target64);
}

// ---------------------------------------------------------------------------
// 3. Non-canonical twists & extensional associativity
// ---------------------------------------------------------------------------

#[test]
fn non_canonical_twists_compose_by_transport_and_associate() {
    // Non-identity Frobenius twist `a -> -a` on G9Alt composed into G81Ext.
    let conj_a =
        Isomorphism::<G9Alt, G9Alt>::from_images(&[-Elem::<G9Alt>::from_raw([0, 1])]).unwrap();
    let canon_emb = Embedding::<G9Alt, G81Ext>::canonical().unwrap();
    let left_twisted = conj_a.then(&canon_emb);
    assert_ne!(left_twisted.to_images(), canon_emb.to_images());
    for x in elements::<G9Alt>(9) {
        assert_eq!(left_twisted.embed(x), canon_emb.embed(conj_a.apply(x)));
    }

    // Two distinct embeddings G9Alt -> G81Ext (two roots of a^2 + 1 = 0).
    let roots: Vec<Embedding<G9Alt, G81Ext>> = elements::<G81Ext>(81)
        .into_iter()
        .filter_map(|cand| Embedding::<G9Alt, G81Ext>::from_images(&[cand]).ok())
        .collect();
    assert_eq!(roots.len(), 2);
    let non_canon = if roots[0].to_images() != canon_emb.to_images() {
        roots[0].clone()
    } else {
        roots[1].clone()
    };

    // Non-canonical isomorphism on G81Ext (conjugating top `t -> -t`)
    let neg_t_iso = Isomorphism::<G81Ext, G81Ext>::from_images(&[
        Isomorphism::<G81Ext, G81Ext>::source_generator(0),
        -Isomorphism::<G81Ext, G81Ext>::source_generator(1),
    ])
    .unwrap();

    // Non-canonical embedding composed with isomorphism must NOT shortcut to canonical
    let composed_right = non_canon.then(&neg_t_iso);
    assert_ne!(composed_right.to_images(), canon_emb.to_images());
    for x in elements::<G9Alt>(9) {
        assert_eq!(composed_right.embed(x), neg_t_iso.apply(non_canon.embed(x)));
    }

    // Associativity across mixed non-canonical chain: `conj_a -> non_canon -> neg_t_iso -> iso_id`
    let swap_top = Isomorphism::<G81Ext, G81Ext>::from_images(&[
        -Isomorphism::<G81Ext, G81Ext>::source_generator(0),
        {
            // Under a -> -a, -(1 + a) becomes -(1 - a), find root of t^2 - (1 - a) in G81Ext
            let a_img = -Isomorphism::<G81Ext, G81Ext>::source_generator(0);
            let rhs = Elem::<G81Ext>::ONE + a_img;
            elements::<G81Ext>(81)
                .into_iter()
                .find(|t| *t * *t == rhs)
                .unwrap()
        },
    ])
    .unwrap();
    let lhs_assoc = (conj_a.then(&non_canon)).then(&neg_t_iso);
    let rhs_assoc = conj_a.then(&non_canon.then(&neg_t_iso));
    assert_eq!(lhs_assoc.to_images(), rhs_assoc.to_images());
    for x in elements::<G9Alt>(9) {
        assert_eq!(lhs_assoc.embed(x), rhs_assoc.embed(x));
    }

    let iso_lhs = (conj_a.then(&conj_a)).then(&conj_a);
    let iso_rhs = conj_a.then(&conj_a.then(&conj_a));
    assert_eq!(iso_lhs.to_images(), iso_rhs.to_images());

    let emb_then_swap = (non_canon.then(&neg_t_iso)).then(&swap_top);
    let emb_then_swap_r = non_canon.then(&neg_t_iso.then(&swap_top));
    assert_eq!(emb_then_swap.to_images(), emb_then_swap_r.to_images());
}

// ---------------------------------------------------------------------------
// 4. Normative relative coordinate basis, linearity, reconstruction, E3 panics
// ---------------------------------------------------------------------------

#[test]
fn normative_relative_coordinates_structural_and_multi_level_gcd_gt_1() {
    // 1. Structural direct extensions match ExtensionField::{to_components, from_components}
    fn check_direct_ext<S: Field, T: ExtensionField<D, Base = S>, const D: usize>(
        samples: &[Elem<T>],
    ) {
        let emb = Embedding::<S, T>::canonical().unwrap();
        assert_eq!(emb.relative_degree(), D as u32);
        assert_eq!(emb.basis_element(0), Elem::<T>::ONE);
        for &y in samples {
            let mut coords = [Elem::<S>::ZERO; D];
            emb.to_coordinates_into(&mut coords, y);
            assert_eq!(coords, T::to_components(y));
            assert_eq!(emb.from_coordinates(&coords), y);
            assert_eq!(T::from_components(coords), y);
        }
        // Reconstructed via from_images produces identical basis & coordinates
        let rebuilt = Embedding::<S, T>::from_images(emb.to_images()).unwrap();
        for j in 0..D {
            assert_eq!(rebuilt.basis_element(j), emb.basis_element(j));
        }
        for &y in samples {
            let mut c1 = [Elem::<S>::ZERO; D];
            let mut c2 = [Elem::<S>::ZERO; D];
            emb.to_coordinates_into(&mut c1, y);
            rebuilt.to_coordinates_into(&mut c2, y);
            assert_eq!(c1, c2);
            assert_eq!(rebuilt.from_coordinates(&c1), emb.from_coordinates(&c1));
        }
    }

    check_direct_ext::<Mersenne31, QuadMersenne31, 2>(&[
        Elem::<QuadMersenne31>::ZERO,
        Elem::<QuadMersenne31>::ONE,
        Elem::<QuadMersenne31>::from_raw([123, 456_789]),
    ]);
    check_direct_ext::<G9Alt, G81Ext, 2>(&elements::<G81Ext>(81));
    check_direct_ext::<Rijndael16, Rijndael32, 2>(&[
        Elem::<Rijndael32>::ZERO,
        Elem::<Rijndael32>::ONE,
        Elem::<Rijndael32>::from_raw(0x1234_ABCD),
    ]);
    check_direct_ext::<FanPaar16, FanPaar32, 2>(&[
        Elem::<FanPaar32>::from_raw(0xDEAD_BEEF),
        Elem::<FanPaar32>::from_raw(0x0001_0002),
    ]);
    check_direct_ext::<P512a2, P512a4, 2>(&[
        fgf::elem!(P512a4, [[-1, -2], [3, -4]]),
        fgf::elem!(P512a4, [0, [1, 0]]),
    ]);
    check_direct_ext::<P512b2, P512b4, 2>(&[
        fgf::elem!(P512b4, [[-1, -2], [3, -4]]),
        fgf::elem!(P512b4, [0, [1, 0]]),
    ]);

    // 2. Multi-level binary tower where gcd(m, n_i) > 1: Ref4 (m=4) into FanPaar16 (2->4->8->16)
    // r_1 = 1, r_2 = 1, r_3 = 2 (alpha_3), r_4 = 2 (alpha_4) => [1, alpha_3, alpha_4, alpha_3*alpha_4]
    let e_4_fp16 = Embedding::<Ref4, FanPaar16>::canonical().unwrap();
    assert_eq!(e_4_fp16.relative_degree(), 4);
    let a3 = Isomorphism::<FanPaar16, FanPaar16>::image_count(); // 4 levels
    assert_eq!(a3, 4);
    let fp16_alpha3 = Isomorphism::<FanPaar16, FanPaar16>::source_generator(2);
    let fp16_alpha4 = Isomorphism::<FanPaar16, FanPaar16>::source_generator(3);
    assert_eq!(e_4_fp16.basis_element(0), Elem::<FanPaar16>::ONE);
    assert_eq!(e_4_fp16.basis_element(1), fp16_alpha3);
    assert_eq!(e_4_fp16.basis_element(2), fp16_alpha4);
    assert_eq!(e_4_fp16.basis_element(3), fp16_alpha3 * fp16_alpha4);

    for &w in &samples(16, 0x99) {
        let y = Elem::<FanPaar16>::from_raw(w as u16);
        let mut coords = [Elem::<Ref4>::ZERO; 4];
        e_4_fp16.to_coordinates_into(&mut coords, y);
        let manual = e_4_fp16.embed(coords[0]) * e_4_fp16.basis_element(0)
            + e_4_fp16.embed(coords[1]) * e_4_fp16.basis_element(1)
            + e_4_fp16.embed(coords[2]) * e_4_fp16.basis_element(2)
            + e_4_fp16.embed(coords[3]) * e_4_fp16.basis_element(3);
        assert_eq!(manual, y);
        assert_eq!(e_4_fp16.from_coordinates(&coords), y);
    }

    // 3. Multi-level binary 2 -> 6 -> 12 -> 24 with non-canonical Ref4 -> B24 (r = [1, 3, 1, 2])
    let root_b12 = elements::<B12>(4096)
        .into_iter()
        .find(|&cand| {
            let c2 = cand * cand;
            let c4 = c2 * c2;
            c4 + cand + Elem::<B12>::ONE == Elem::<B12>::ZERO
        })
        .expect("GF(2^12) contains root of x^4 + x + 1");
    let e_4_12 = Embedding::<Ref4, B12>::from_images(&[root_b12]).unwrap();
    let e_12_24 = Embedding::<B12, B24>::canonical().unwrap();
    let e_4_24 = e_4_12.then(&e_12_24);
    assert_eq!(e_4_24.relative_degree(), 6);
    let b24_alpha2 = Isomorphism::<B24, B24>::source_generator(1); // deg 6
    let b24_alpha4 = Isomorphism::<B24, B24>::source_generator(3); // deg 24
    assert_eq!(e_4_24.basis_element(0), Elem::<B24>::ONE);
    assert_eq!(e_4_24.basis_element(1), b24_alpha2);
    assert_eq!(e_4_24.basis_element(2), b24_alpha2 * b24_alpha2);
    assert_eq!(e_4_24.basis_element(3), b24_alpha4);
    assert_eq!(e_4_24.basis_element(4), b24_alpha2 * b24_alpha4);
    assert_eq!(
        e_4_24.basis_element(5),
        b24_alpha2 * b24_alpha2 * b24_alpha4
    );

    let rebuilt_4_24 = Embedding::<Ref4, B24>::from_images(e_4_24.to_images()).unwrap();
    for j in 0..6 {
        assert_eq!(rebuilt_4_24.basis_element(j), e_4_24.basis_element(j));
    }
    for &w in &samples(24, 0xAB) {
        let y = Elem::<B24>::from_index(w).unwrap();
        let mut c = [Elem::<Ref4>::ZERO; 6];
        e_4_24.to_coordinates_into(&mut c, y);
        assert_eq!(e_4_24.from_coordinates(&c), y);
        let mut c2 = [Elem::<Ref4>::ZERO; 6];
        rebuilt_4_24.to_coordinates_into(&mut c2, y);
        assert_eq!(c, c2);
        assert_eq!(rebuilt_4_24.from_coordinates(&c2), y);
    }

    // 4. Multi-level odd-characteristic 2 -> 6 -> 12 -> 24 with G81Quartic (m=4) -> F3d24 (r = [1, 3, 1, 2])
    // Scan only the degree-4 subfield F9[t] inside F3d12:
    let a = fgf::elem!(F3d12, [[[0, 1], 0, 0], 0]);
    let t = Isomorphism::<F3d12, F3d12>::source_generator(2);
    let mut found_f3_4 = None;
    'outer: for c0 in 0..3u64 {
        for c1 in 0..3u64 {
            for c2 in 0..3u64 {
                for c3 in 0..3u64 {
                    let s = |v| Elem::<F3d12>::from_residue(v).unwrap();
                    let cand = s(c0) + s(c1) * a + (s(c2) + s(c3) * a) * t;
                    let c2_p = cand * cand;
                    let c4_p = c2_p * c2_p;
                    // G81Quartic relation: x^4 + 2x^2 + 2 = 0
                    if c4_p + s(2) * c2_p + s(2) == Elem::<F3d12>::ZERO {
                        found_f3_4 = Some(cand);
                        break 'outer;
                    }
                }
            }
        }
    }
    let root_f3_12 = found_f3_4.expect("F3d12 contains root of G81Quartic");
    let e_f4_12 = Embedding::<G81Quartic, F3d12>::from_images(&[root_f3_12]).unwrap();
    let e_12_24 = Embedding::<F3d12, F3d24>::canonical().unwrap();
    let e_f4_24 = e_f4_12.then(&e_12_24);
    assert_eq!(e_f4_24.relative_degree(), 6);
    let f24_alpha2 = Isomorphism::<F3d24, F3d24>::source_generator(1); // deg 6
    let f24_alpha4 = Isomorphism::<F3d24, F3d24>::source_generator(3); // deg 24
    assert_eq!(e_f4_24.basis_element(0), Elem::<F3d24>::ONE);
    assert_eq!(e_f4_24.basis_element(1), f24_alpha2);
    assert_eq!(e_f4_24.basis_element(2), f24_alpha2 * f24_alpha2);
    assert_eq!(e_f4_24.basis_element(3), f24_alpha4);
    assert_eq!(e_f4_24.basis_element(4), f24_alpha2 * f24_alpha4);
    assert_eq!(
        e_f4_24.basis_element(5),
        f24_alpha2 * f24_alpha2 * f24_alpha4
    );

    let y1 = Elem::<F3d24>::from_index(12_345_678u64).unwrap();
    let y2 = Elem::<F3d24>::from_index(98_765_432u64).unwrap();
    let s1 = Elem::<G81Quartic>::from_index(17u64).unwrap();
    let s2 = Elem::<G81Quartic>::from_index(53u64).unwrap();
    let mut c1 = [Elem::<G81Quartic>::ZERO; 6];
    let mut c2 = [Elem::<G81Quartic>::ZERO; 6];
    let mut c_lin = [Elem::<G81Quartic>::ZERO; 6];
    e_f4_24.to_coordinates_into(&mut c1, y1);
    e_f4_24.to_coordinates_into(&mut c2, y2);
    let lin_y = e_f4_24.embed(s1) * y1 + e_f4_24.embed(s2) * y2;
    e_f4_24.to_coordinates_into(&mut c_lin, lin_y);
    for idx in 0..6 {
        assert_eq!(c_lin[idx], s1 * c1[idx] + s2 * c2[idx], "iota(S)-linearity");
    }
    assert_eq!(e_f4_24.from_coordinates(&c_lin), lin_y);
    let rebuilt_odd = Embedding::<G81Quartic, F3d24>::from_images(e_f4_24.to_images()).unwrap();
    let mut c_reb = [Elem::<G81Quartic>::ZERO; 6];
    rebuilt_odd.to_coordinates_into(&mut c_reb, lin_y);
    assert_eq!(c_reb, c_lin);

    // Exhaustive binary and odd trace/norm/frobenius/contains/restrict checks
    // including tiny GF(4) (`Gf1 -> FanPaar2`), quadratic (`Aes8 -> Rijndael16`, `FanPaar4 -> FanPaar8`),
    // and non-structural (`Ref4 -> FanPaar16`, `G9 -> G81Ext` via `from_images`).
    let tiny = Embedding::<Gf1, FanPaar2>::canonical().unwrap();
    for x in elements::<Gf1>(2) {
        let y = tiny.embed(x);
        assert_eq!(tiny.restrict(y), Some(x));
        assert!(tiny.contains(y));
    }
    for y in elements::<FanPaar2>(4) {
        let conj = y * y;
        assert_eq!(tiny.frobenius(y), conj);
        assert_eq!(tiny.embed(tiny.trace(y)), y + conj);
        assert_eq!(tiny.embed(tiny.norm(y)), y * conj);
    }

    let aes_r16 = Embedding::<Aes8, Rijndael16>::canonical().unwrap();
    for &w in &samples(16, 0xCC) {
        let y = Elem::<Rijndael16>::from_raw(w as u16);
        let conj = y.pow(256);
        assert_eq!(aes_r16.frobenius(y), conj);
        assert_eq!(aes_r16.embed(aes_r16.trace(y)), y + conj);
        assert_eq!(aes_r16.embed(aes_r16.norm(y)), y * conj);
        assert_eq!(aes_r16.contains(y), conj == y);
    }

    let fp4_fp8 = Embedding::<FanPaar4, FanPaar8>::canonical().unwrap();
    for y in elements::<FanPaar8>(256) {
        let conj = y.pow(16);
        assert_eq!(fp4_fp8.frobenius(y), conj);
        assert_eq!(fp4_fp8.embed(fp4_fp8.trace(y)), y + conj);
        assert_eq!(fp4_fp8.embed(fp4_fp8.norm(y)), y * conj);
        assert_eq!(fp4_fp8.contains(y), conj == y);
    }

    // Degree-4 into exact degree-12 towers (`r = [1, 3, 1]`)
    assert_eq!(e_4_12.relative_degree(), 3);
    assert_eq!(e_4_12.basis_element(0), Elem::<B12>::ONE);
    let b12_a2 = Isomorphism::<B12, B12>::source_generator(1);
    assert_eq!(e_4_12.basis_element(1), b12_a2);
    assert_eq!(e_4_12.basis_element(2), b12_a2 * b12_a2);
    let mut b12_c = [Elem::<Ref4>::ZERO; 3];
    let b12_y = Elem::<B12>::from_index(0xA53).unwrap();
    e_4_12.to_coordinates_into(&mut b12_c, b12_y);
    assert_eq!(e_4_12.from_coordinates(&b12_c), b12_y);

    assert_eq!(e_f4_12.relative_degree(), 3);
    assert_eq!(e_f4_12.basis_element(0), Elem::<F3d12>::ONE);
    let f12_a2 = Isomorphism::<F3d12, F3d12>::source_generator(1);
    assert_eq!(e_f4_12.basis_element(1), f12_a2);
    assert_eq!(e_f4_12.basis_element(2), f12_a2 * f12_a2);
    let mut f12_c = [Elem::<G81Quartic>::ZERO; 3];
    let f12_y = Elem::<F3d12>::from_index(123_456).unwrap();
    e_f4_12.to_coordinates_into(&mut f12_c, f12_y);
    assert_eq!(e_f4_12.from_coordinates(&f12_c), f12_y);

    // Non-structural trace/norm/frobenius on G81Quartic -> F3d12
    let conj_f4 = e_f4_12.frobenius(f12_y);
    let conj_f4_2 = e_f4_12.frobenius(conj_f4);
    assert_eq!(conj_f4, f12_y.pow(81));
    assert_eq!(
        e_f4_12.embed(e_f4_12.trace(f12_y)),
        f12_y + conj_f4 + conj_f4_2
    );
    assert_eq!(
        e_f4_12.embed(e_f4_12.norm(f12_y)),
        f12_y * conj_f4 * conj_f4_2
    );

    // Exhaustive brute-force valid tuple check on G9Alt -> G81Ext and G81Quartic <-> G81Ext
    let valid_iso: Vec<Isomorphism<G81Quartic, G81Ext>> = elements::<G81Ext>(81)
        .into_iter()
        .filter_map(|img| Isomorphism::<G81Quartic, G81Ext>::from_images(&[img]).ok())
        .collect();
    assert_eq!(valid_iso.len(), 4);
    for iso in &valid_iso {
        for x in elements::<G81Quartic>(81) {
            assert_eq!(iso.unapply(iso.apply(x)), x);
            assert_eq!(iso.inverse().apply(iso.apply(x)), x);
        }
    }

    // 5. Basis node coordinates over Gf1 (Gf1 -> Norm8 & Gf1 -> Norm16)
    let e_gf1_n8 = Embedding::<Gf1, Norm8>::canonical().unwrap();
    let mut n_coords = [Elem::<Gf1>::ZERO; 8];
    let n_elem = fgf::elem!(Norm8, 0xA5);
    e_gf1_n8.to_coordinates_into(&mut n_coords, n_elem);
    assert_eq!(e_gf1_n8.from_coordinates(&n_coords), n_elem);
    for (bit, &c) in n_coords.iter().enumerate() {
        assert_eq!(
            c,
            if ((0xA5u8 >> bit) & 1) == 1 {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Error contracts, E3 panic-before-mutation, zero-alloc, and traits
// ---------------------------------------------------------------------------

#[test]
fn error_variants_panics_and_zero_allocation_guarantees() {
    // WrongCount checked before examining images
    assert_eq!(
        Embedding::<G81Ext, F3d24>::from_images(&[]).unwrap_err(),
        ImageError::WrongCount {
            expected: 2,
            actual: 0
        }
    );
    assert_eq!(
        Isomorphism::<G81Ext, G81Ext>::from_images(&[Elem::<G81Ext>::ZERO]).unwrap_err(),
        ImageError::WrongCount {
            expected: 2,
            actual: 1
        }
    );

    // InvalidRelation reports exact failing level (0 vs 1)
    assert_eq!(
        Isomorphism::<G81Ext, G81Ext>::from_images(&[Elem::<G81Ext>::ZERO, Elem::<G81Ext>::ZERO])
            .unwrap_err(),
        ImageError::InvalidRelation { level: 0 }
    );
    let g0 = Isomorphism::<G81Ext, G81Ext>::source_generator(0);
    assert_eq!(
        Isomorphism::<G81Ext, G81Ext>::from_images(&[g0, Elem::<G81Ext>::ZERO]).unwrap_err(),
        ImageError::InvalidRelation { level: 1 }
    );

    // Display formatting of ImageError
    let mut msg = String::new();
    let _ = write!(msg, "{}", ImageError::InvalidRelation { level: 1 });
    assert!(msg.contains("level 1"));

    // E3 panic-before-mutation on to_coordinates_into
    let emb = Embedding::<Ref4, FanPaar16>::canonical().unwrap();
    let sentinel = Elem::<Ref4>::from_raw(0x0A);
    let mut short = [sentinel; 3];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        emb.to_coordinates_into(&mut short, Elem::<FanPaar16>::from_raw(0x1234));
    }));
    assert!(res.is_err());
    assert_eq!(short, [sentinel; 3], "dst must remain untouched on panic");

    let mut long = [sentinel; 5];
    let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        emb.to_coordinates_into(&mut long, Elem::<FanPaar16>::from_raw(0x1234));
    }));
    assert!(res2.is_err());
    assert_eq!(long, [sentinel; 5], "dst must remain untouched on panic");

    // E3 panic on basis_element and from_coordinates and source_generator out of bounds
    assert!(std::panic::catch_unwind(|| emb.basis_element(4)).is_err());
    assert!(std::panic::catch_unwind(|| emb.from_coordinates(&[sentinel; 3])).is_err());
    assert!(
        std::panic::catch_unwind(|| Embedding::<Ref4, FanPaar16>::source_generator(1)).is_err()
    );
    assert!(
        std::panic::catch_unwind(|| Isomorphism::<G81Ext, G81Ext>::source_generator(2)).is_err()
    );

    // Send + Sync + Clone + Debug static check
    fn assert_map_traits<T: Clone + core::fmt::Debug + Send + Sync>() {}
    assert_map_traits::<Embedding<Ref4, FanPaar16>>();
    assert_map_traits::<Isomorphism<G81Ext, G81Ext>>();
    assert_map_traits::<Embedding<P512a2, P512b8>>();

    // Zero heap allocation across all map operations
    crate::counting_alloc::assert_zero_alloc("canonical + ops + coords", || {
        let e = Embedding::<P512a2, P512b8>::canonical().unwrap();
        let cloned = e.clone();
        let x = fgf::elem!(P512a2, [3, -5]);
        let y = cloned.embed(x);
        assert!(cloned.contains(y));
        assert_eq!(cloned.restrict(y), Some(x));
        let _ = cloned.frobenius(y);
        let _ = cloned.trace(y);
        let _ = cloned.norm(y);
        let _ = cloned.basis_element(3);
        let mut dst = [Elem::<P512a2>::ZERO; 4];
        cloned.to_coordinates_into(&mut dst, y);
        assert_eq!(cloned.from_coordinates(&dst), y);

        let iso = Isomorphism::<P512a2, P512b2>::canonical().unwrap();
        let b = iso.apply(x);
        assert_eq!(iso.unapply(b), x);
        let _ = iso.inverse();
        let _ = iso.then(&Embedding::<P512b2, P512b8>::canonical().unwrap());
    });

    crate::counting_alloc::assert_zero_alloc("binary ladder + non-direct linalg coords", || {
        let e = Embedding::<Ref4, FanPaar16>::canonical().unwrap();
        let mut dst = [Elem::<Ref4>::ZERO; 4];
        let y = Elem::<FanPaar16>::from_raw(0xBEEF);
        e.to_coordinates_into(&mut dst, y);
        assert_eq!(e.from_coordinates(&dst), y);
        let _ = e.restrict(y);
    });
}

// ---------------------------------------------------------------------------
// 6. Out-of-process rustc UI matrix (E1 characteristic-before-degree, !Copy,
//    removed 4.x APIs, sealed Compose, cross-nominal prime acceptance)
// ---------------------------------------------------------------------------

#[cfg(not(miri))]
mod rustc_ui_checks {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::OnceLock;

    struct RustcEnv {
        rustc: String,
        profile_dir: PathBuf,
        dep_dirs: Vec<PathBuf>,
        rlib: PathBuf,
    }

    fn derive_profile_dir(exe_dir: &Path) -> PathBuf {
        if exe_dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
            return exe_dir.parent().unwrap_or(exe_dir).to_path_buf();
        }
        if exe_dir.file_name().and_then(|n| n.to_str()) == Some("out") {
            let build_dir = exe_dir
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent);
            if matches!(
                build_dir
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str()),
                Some("build")
            ) {
                return build_dir
                    .and_then(Path::parent)
                    .unwrap_or(exe_dir)
                    .to_path_buf();
            }
        }
        exe_dir.to_path_buf()
    }

    fn build_rustc_cmd(
        rustc: &str,
        rlib: &Path,
        dep_dirs: &[PathBuf],
        out_path: &Path,
        src_path: &Path,
    ) -> Command {
        let mut cmd = Command::new(rustc);
        cmd.args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--extern",
            &format!("fgf={}", rlib.display()),
        ]);
        for dir in dep_dirs {
            cmd.arg("-L").arg(format!("dependency={}", dir.display()));
        }
        cmd.arg("-o").arg(out_path).arg(src_path);
        cmd
    }

    fn rustc_env() -> &'static RustcEnv {
        static ENV: OnceLock<RustcEnv> = OnceLock::new();
        ENV.get_or_init(|| {
            let exe = std::env::current_exe().expect("current_exe");
            let exe_dir = exe.parent().expect("exe parent dir");
            let profile_dir = derive_profile_dir(exe_dir);

            let rustc = if let Some(r) = std::env::var("RUSTC").ok().filter(|s| !s.is_empty()) {
                r
            } else if let Ok(tc) = std::env::var("RUSTUP_TOOLCHAIN") {
                let out = Command::new("rustup")
                    .args(["which", "--toolchain", &tc, "rustc"])
                    .output()
                    .expect("rustup which rustc");
                if out.status.success() {
                    String::from_utf8_lossy(&out.stdout).trim().to_string()
                } else {
                    String::from("rustc")
                }
            } else {
                String::from("rustc")
            };

            let mut dep_dirs = Vec::new();
            let mut candidates = Vec::new();

            let deps_dir = profile_dir.join("deps");
            if let Ok(deps_entries) = std::fs::read_dir(&deps_dir) {
                dep_dirs.push(deps_dir);
                for entry in deps_entries.flatten() {
                    let p = entry.path();
                    if matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("rlib" | "rmeta")
                    ) && p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libfgf-"))
                    {
                        candidates.push(p);
                    }
                }
            }

            if let Ok(pkg_entries) = std::fs::read_dir(profile_dir.join("build")) {
                for pkg in pkg_entries.flatten() {
                    let is_fgf_pkg = pkg.file_name().to_str() == Some("fgf");
                    let Ok(hash_entries) = std::fs::read_dir(pkg.path()) else {
                        continue;
                    };
                    for hash in hash_entries.flatten() {
                        let out = hash.path().join("out");
                        let Ok(out_entries) = std::fs::read_dir(&out) else {
                            continue;
                        };
                        let mut has_artifact = false;
                        for entry in out_entries.flatten() {
                            let p = entry.path();
                            let ext = p.extension().and_then(|e| e.to_str());
                            if matches!(ext, Some("rlib" | "rmeta" | "so" | "dylib" | "dll")) {
                                has_artifact = true;
                            }
                            if is_fgf_pkg
                                && matches!(ext, Some("rlib" | "rmeta"))
                                && p.file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.starts_with("libfgf-"))
                            {
                                candidates.push(p);
                            }
                        }
                        if has_artifact {
                            dep_dirs.push(out);
                        }
                    }
                }
            }

            candidates.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
            candidates.reverse();

            for unhashed in [
                profile_dir.join("libfgf.rmeta"),
                profile_dir.join("libfgf.rlib"),
            ] {
                if unhashed.is_file() {
                    candidates.push(unhashed);
                }
            }

            let scratch = profile_dir.join(format!("v5_maps_ui_{}", std::process::id()));
            std::fs::create_dir_all(&scratch).expect("create scratch");
            let probe_src = scratch.join("_probe.rs");
            let probe_out = scratch.join("lib_probe.rlib");
            std::fs::write(&probe_src, "use fgf::Field;\n").expect("write probe");

            let candidate_count = candidates.len();
            let mut last_err = String::new();
            let matched = candidates
                .into_iter()
                .find(|rlib| {
                    match build_rustc_cmd(&rustc, rlib, &dep_dirs, &probe_out, &probe_src).output()
                    {
                        Ok(o) if o.status.success() => true,
                        Ok(o) => {
                            last_err = String::from_utf8_lossy(&o.stderr).into_owned();
                            false
                        }
                        Err(err) => {
                            last_err = err.to_string();
                            false
                        }
                    }
                })
                .unwrap_or_else(|| {
                    panic!(
                        "matching compiled libfgf-*.rlib for active rustc toolchain `{rustc}` \
                         (profile_dir={}, candidates={candidate_count}, dep_dirs={}):\n{last_err}",
                        profile_dir.display(),
                        dep_dirs.len()
                    )
                });

            let _ = std::fs::remove_file(&probe_src);
            let _ = std::fs::remove_file(&probe_out);

            RustcEnv {
                rustc,
                profile_dir,
                dep_dirs,
                rlib: matched,
            }
        })
    }

    fn compile_snippet(name: &str, code: &str, expect_ok: bool, expect_substr: &str) {
        let env = rustc_env();
        let scratch = env
            .profile_dir
            .join(format!("v5_maps_ui_{}", std::process::id()));
        std::fs::create_dir_all(&scratch).expect("create scratch");
        let src_path = scratch.join(format!("{name}.rs"));
        let out_path = scratch.join(format!("lib{name}.rlib"));
        std::fs::write(&src_path, code).expect("write snippet");

        let out = build_rustc_cmd(&env.rustc, &env.rlib, &env.dep_dirs, &out_path, &src_path)
            .output()
            .expect("spawn rustc");

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&out_path);

        let stderr = String::from_utf8_lossy(&out.stderr);
        if expect_ok {
            assert!(
                out.status.success(),
                "expected `{name}` to compile cleanly, got stderr:\n{stderr}"
            );
        } else {
            assert!(
                !out.status.success(),
                "expected `{name}` to FAIL compilation, but it succeeded!"
            );
            assert!(
                stderr.contains(expect_substr),
                "case `{name}` failed, but expected stderr to contain `{expect_substr}`, got:\n{stderr}"
            );
        }
    }

    #[test]
    fn maps_compile_pass_and_compile_fail_matrix() {
        // Positive: Field-only generic bounds + cross-nominal equal-modulus primes compile cleanly
        compile_snippet(
            "generic_field_only_bounds",
            r#"
use fgf::{Field, Elem};
use fgf::maps::{Embedding, Isomorphism, Compose};

pub fn generic_maps<S: Field, T: Field, U: Field>(x: Elem<S>) -> Option<Elem<U>> {
    let e = Embedding::<S, T>::canonical()?;
    let i = Isomorphism::<T, U>::canonical()?;
    let c = e.then(&i);
    Some(c.embed(x))
}
"#,
            true,
            "",
        );

        let fail_cases: &[(&str, &str, &str)] = &[
            (
                "char_mismatch_before_equal_degree_embedding",
                r#"
fgf::field! { pub F17 = prime(17); pub F19 = prime(19); }
pub fn f() { let _ = fgf::maps::Embedding::<F17, F19>::canonical(); }
"#,
                "Embedding requires equal source and target characteristics",
            ),
            (
                "char_mismatch_before_nondividing_degree_embedding",
                r#"
fgf::field! { pub F17 = prime(17); pub F17_2 = extension(F17, [3, 0]); pub F19 = prime(19); pub F19_3 = extension(F19, [-2, 0, 0]); }
pub fn f() { let _ = fgf::maps::Embedding::<F17_2, F19_3>::canonical(); }
"#,
                "Embedding requires equal source and target characteristics",
            ),
            (
                "char_mismatch_before_unequal_degree_isomorphism",
                r#"
fgf::field! { pub F17 = prime(17); pub F19 = prime(19); pub F19_2 = extension(F19, [-2, 0]); }
pub fn f() { let _ = fgf::maps::Isomorphism::<F17, F19_2>::canonical(); }
"#,
                "Isomorphism requires equal source and target characteristics",
            ),
            (
                "embedding_equal_degree_rejected",
                r#"
use fgf::binary::{FanPaar16, Rijndael16};
pub fn f() { let _ = fgf::maps::Embedding::<FanPaar16, Rijndael16>::canonical(); }
"#,
                "Embedding requires distinct source and target degrees",
            ),
            (
                "embedding_image_count_equal_degree_rejected",
                r#"
use fgf::binary::{FanPaar16, Rijndael16};
pub fn f() -> usize { fgf::maps::Embedding::<FanPaar16, Rijndael16>::image_count() }
"#,
                "Embedding requires distinct source and target degrees",
            ),
            (
                "embedding_nondividing_rejected",
                r#"
fgf::field! { pub C3 = extension(fgf::binary::Gf1, [1, 1, 0], storage = packed); }
pub fn f() { let _ = fgf::maps::Embedding::<C3, fgf::binary::Aes8>::canonical(); }
"#,
                "Embedding requires the source degree to divide the target degree",
            ),
            (
                "isomorphism_unequal_degree_rejected",
                r#"
use fgf::binary::{Aes8, Rijndael16};
pub fn f() { let _ = fgf::maps::Isomorphism::<Aes8, Rijndael16>::canonical(); }
"#,
                "Isomorphism requires equal source and target degrees",
            ),
            (
                "embedding_not_copy",
                r#"
use fgf::maps::Embedding;
use fgf::binary::{Aes8, Rijndael16};
fn req_copy<T: Copy>(_: T) {}
pub fn f() { req_copy(Embedding::<Aes8, Rijndael16>::canonical().unwrap()); }
"#,
                "Copy",
            ),
            (
                "isomorphism_not_copy",
                r#"
use fgf::maps::Isomorphism;
use fgf::binary::{Aes8, Rs8};
fn req_copy<T: Copy>(_: T) {}
pub fn f() { req_copy(Isomorphism::<Aes8, Rs8>::canonical().unwrap()); }
"#,
                "Copy",
            ),
            (
                "postcompose_removed",
                r#"
use fgf::maps::Postcompose;
"#,
                "Postcompose",
            ),
            (
                "embedding_new_removed",
                r#"
use fgf::maps::Embedding;
use fgf::binary::{Aes8, Rijndael16};
pub fn f() { let _ = Embedding::<Aes8, Rijndael16>::new(); }
"#,
                "Embedding::<Aes8, Rijndael16>",
            ),
            (
                "isomorphism_new_removed",
                r#"
use fgf::maps::Isomorphism;
use fgf::binary::{Aes8, Rs8};
pub fn f() { let _ = Isomorphism::<Aes8, Rs8>::new(); }
"#,
                "Isomorphism::<Aes8, Rs8>",
            ),
            (
                "isomorphism_then_embedding_removed",
                r#"
use fgf::maps::{Embedding, Isomorphism};
use fgf::binary::{Aes8, Rs8, Rijndael16};
pub fn f() {
    let i = Isomorphism::<Aes8, Rs8>::canonical().unwrap();
    let e = Embedding::<Rs8, Rijndael16>::canonical().unwrap();
    let _ = i.then_embedding(&e);
}
"#,
                "then_embedding",
            ),
            (
                "compose_is_sealed",
                r#"
use fgf::maps::Compose;
struct Foreign;
impl Compose<Foreign> for Foreign {
    type Output = Foreign;
    fn then(&self, _: &Foreign) -> Foreign { Foreign }
}
"#,
                "Sealed",
            ),
            (
                "image_error_non_exhaustive_or_private_seal",
                r#"
use fgf::maps::ImageError;
pub fn f(e: ImageError) -> usize {
    match e {
        ImageError::WrongCount { expected, .. } => expected,
        ImageError::InvalidRelation { level } => level,
    }
}
"#,
                "non-exhaustive",
            ),
        ];

        for &(name, code, substr) in fail_cases {
            compile_snippet(name, code, false, substr);
        }
    }
}
