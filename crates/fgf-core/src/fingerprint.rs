//! Deterministic domain-separated 128-bit fingerprint computation.
//!
//! **Purpose & Non-Goals:**
//! Fingerprints in `fgf-core` / `fgf` serve strictly as an **accidental-mismatch and
//! validator/macro version-skew check** between macro-emitted derived literals and
//! `fgf`'s compile-time validation guards. They are **NOT** a cryptographic security
//! boundary, authentication mechanism, or stable wire identifier.
//!
//! The standalone `pub const fn` mixer primitives (`hash_init`, `hash_mix_*`,
//! `hash_finish`) can be mirrored verbatim into `fgf` (`const`-eval only) without
//! adding any runtime dependency on `fgf-core` (Req 3).

use crate::descriptor::{BasisKind, Descriptor, Node, PrimePresentation, Storage};

/// Schema and validator version baked into every fingerprint.
pub const FINGERPRINT_VERSION: u64 = 0x4647_4635_0001_0001;

/// Domain-separation tag for prime-field fingerprints.
pub const TAG_PRIME: u64 = 0x5052_494D_455F_3031;
/// Domain-separation tag for `binary::Gf1` fingerprints.
pub const TAG_GF1: u64 = 0x4746_315F_4249_4E31;
/// Domain-separation tag for flat binary polynomial fingerprints.
pub const TAG_POLY: u64 = 0x504F_4C59_5F42_494E;
/// Domain-separation tag for normal-basis binary fingerprints.
pub const TAG_NORMAL: u64 = 0x4E4F_524D_414C_4232;
/// Domain-separation tag for Cantor-basis binary fingerprints.
pub const TAG_CANTOR: u64 = 0x4341_4E54_4F52_4232;
/// Domain-separation tag for extension-field fingerprints.
pub const TAG_EXTENSION: u64 = 0x4558_5445_4E53_494F;
/// Domain-separation tag for standalone descriptor fingerprints.
pub const TAG_DESCRIPTOR: u64 = 0x4445_5343_5249_5054;
/// Sub-tag for optional generator literal presence.
pub const TAG_GENERATOR: u64 = 0x4745_4E45_5241_544F;
/// Sub-tag for optional two-adic root literal presence.
pub const TAG_TWO_ADIC_ROOT: u64 = 0x5457_4F41_4449_4352;

// ---------------------------------------------------------------------------
// Standalone `pub const fn` mixer over words and slices
// ---------------------------------------------------------------------------

/// ARX cross-lane permutation round for the 256-bit fingerprint state.
#[inline]
const fn permute_round(mut s: [u64; 4]) -> [u64; 4] {
    s[0] = s[0].wrapping_add(s[1]);
    s[1] = s[1].rotate_left(13) ^ s[0];
    s[0] = s[0].rotate_left(32);

    s[2] = s[2].wrapping_add(s[3]);
    s[3] = s[3].rotate_left(16) ^ s[2];

    s[0] = s[0].wrapping_add(s[3]);
    s[3] = s[3].rotate_left(21) ^ s[0];

    s[2] = s[2].wrapping_add(s[1]);
    s[1] = s[1].rotate_left(17) ^ s[2];
    s[2] = s[2].rotate_left(32);
    s
}

/// Runs 4 full ARX permutation rounds on the 256-bit state.
#[inline]
const fn permute(mut s: [u64; 4]) -> [u64; 4] {
    s = permute_round(s);
    s = permute_round(s);
    s = permute_round(s);
    permute_round(s)
}

/// Initializes a 256-bit fingerprint mixer state with [`FINGERPRINT_VERSION`] and `domain_tag`.
#[must_use]
pub const fn hash_init(domain_tag: u64) -> [u64; 4] {
    let s = [
        FINGERPRINT_VERSION ^ 0x243F_6A88_85A3_08D3,
        domain_tag ^ 0x1319_8A2E_0370_7344,
        0xA409_3822_299F_31D0,
        0x082E_FA98_EC4E_6C89,
    ];
    permute(s)
}

/// Mixes a single `u64` word into `state`.
#[inline]
#[must_use]
pub const fn hash_mix_u64(mut state: [u64; 4], word: u64) -> [u64; 4] {
    state[0] ^= word;
    state[3] = state[3].wrapping_add(word ^ 0x9E37_79B9_7F4A_7C15);
    permute_round(state)
}

/// Mixes a single `u128` word (low then high `u64`) into `state`.
#[inline]
#[must_use]
pub const fn hash_mix_u128(state: [u64; 4], word: u128) -> [u64; 4] {
    let s = hash_mix_u64(state, word as u64);
    hash_mix_u64(s, (word >> 64) as u64)
}

/// Mixes a length-prefixed slice of `u64` words into `state`.
#[must_use]
pub const fn hash_mix_u64_slice(state: [u64; 4], words: &[u64]) -> [u64; 4] {
    let mut s = hash_mix_u64(state, words.len() as u64);
    let mut i = 0usize;
    while i < words.len() {
        s = hash_mix_u64(s, words[i]);
        i += 1;
    }
    s
}

/// Mixes a length-prefixed byte slice into `state` (8 bytes per little-endian word).
#[must_use]
pub const fn hash_mix_bytes(state: [u64; 4], bytes: &[u8]) -> [u64; 4] {
    let mut s = hash_mix_u64(state, bytes.len() as u64);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        s = hash_mix_u64(s, word);
        i += 8;
    }
    if i < bytes.len() {
        let mut word = 0u64;
        let mut k = 0usize;
        while i + k < bytes.len() {
            word |= (bytes[i + k] as u64) << (k * 8);
            k += 1;
        }
        s = hash_mix_u64(s, word);
    }
    s
}

/// Finalizes `state` into a 128-bit fingerprint.
#[must_use]
pub const fn hash_finish(mut state: [u64; 4]) -> u128 {
    state[1] ^= 0xFF;
    state[2] = state[2].wrapping_add(0xBF58_476D_1CE4_E5B9);
    state = permute(state);
    let lo = state[0] ^ state[2];
    let hi = state[1] ^ state[3];
    (lo as u128) | ((hi as u128) << 64)
}

/// Ergonomic `const` builder wrapping the standalone fingerprint mixer functions.
#[derive(Clone, Copy, Debug)]
pub struct FingerprintHasher {
    state: [u64; 4],
}

impl FingerprintHasher {
    /// Starts a new fingerprint calculation under `domain_tag`.
    #[inline]
    #[must_use]
    pub const fn new(domain_tag: u64) -> Self {
        Self {
            state: hash_init(domain_tag),
        }
    }

    /// Feeds one `u64` word.
    #[inline]
    #[must_use]
    pub const fn write_u64(mut self, word: u64) -> Self {
        self.state = hash_mix_u64(self.state, word);
        self
    }

    /// Feeds one `u128` word.
    #[inline]
    #[must_use]
    pub const fn write_u128(mut self, word: u128) -> Self {
        self.state = hash_mix_u128(self.state, word);
        self
    }

    /// Feeds a length-prefixed `&[u64]`.
    #[inline]
    #[must_use]
    pub const fn write_u64_slice(mut self, words: &[u64]) -> Self {
        self.state = hash_mix_u64_slice(self.state, words);
        self
    }

    /// Feeds a length-prefixed `&[u8]`.
    #[inline]
    #[must_use]
    pub const fn write_bytes(mut self, bytes: &[u8]) -> Self {
        self.state = hash_mix_bytes(self.state, bytes);
        self
    }

    /// Feeds an optional `u64` slice tagged with `sub_tag`.
    #[must_use]
    pub const fn write_opt_u64_slice(self, sub_tag: u64, opt: Option<&[u64]>) -> Self {
        let h = self.write_u64(sub_tag);
        match opt {
            None => h.write_u64(0),
            Some(slice) => h.write_u64(1).write_u64_slice(slice),
        }
    }

    /// Finalizes and returns the 128-bit fingerprint.
    #[inline]
    #[must_use]
    pub const fn finish(self) -> u128 {
        hash_finish(self.state)
    }
}

// ---------------------------------------------------------------------------
// High-level descriptor and per-family fingerprint constructors (`const fn`)
// ---------------------------------------------------------------------------

const fn presentation_tag(p: PrimePresentation) -> u64 {
    match p {
        PrimePresentation::Residue => 1,
        PrimePresentation::MersenneFold => 2,
        PrimePresentation::GoldilocksFold => 3,
    }
}

const fn storage_tags(s: Storage) -> (u64, u64) {
    match s {
        Storage::Components => (1, 0),
        Storage::Packed { width } => (2, width as u64),
    }
}

/// Mixes all active nodes and metadata of `desc` into `h`.
#[must_use]
pub const fn mix_descriptor(mut h: FingerprintHasher, desc: &Descriptor) -> FingerprintHasher {
    h = h
        .write_u64(TAG_DESCRIPTOR)
        .write_u64(desc.node_count() as u64)
        .write_u64(desc.root_index() as u64);
    let mut i = 0u8;
    while i < desc.node_count() {
        h = match desc.node(i) {
            Node::Unused => h.write_u64(0),
            Node::Gf1 => h.write_u64(1),
            Node::Prime {
                modulus,
                modulus_limbs,
                word_limbs,
                word_bits,
                presentation,
            } => h
                .write_u64(2)
                .write_u64(*word_limbs as u64)
                .write_u64(*word_bits as u64)
                .write_u64(presentation_tag(*presentation))
                .write_u64_slice(crate::limb::prefix(modulus, *modulus_limbs as usize)),
            Node::Polynomial { degree, poly } => {
                h.write_u64(3).write_u64(*degree as u64).write_u128(*poly)
            }
            Node::Basis {
                base,
                kind,
                to_base,
                from_base,
            } => {
                h = h.write_u64(4).write_u64(*base as u64);
                h = match *kind {
                    BasisKind::Normal { element } => h.write_u64(1).write_u64(element as u64),
                    BasisKind::Cantor { seed } => h.write_u64(2).write_u64(seed as u64),
                };
                h.write_bytes(to_base).write_bytes(from_base)
            }
            Node::Extension {
                base,
                relative_degree,
                total_degree,
                characteristic_is_two,
                prime_limbs,
                base_degree,
                base_words,
                coefficients,
                storage,
            } => {
                let (sk, sw) = storage_tags(*storage);
                let used = if *characteristic_is_two {
                    *relative_degree as usize
                } else {
                    (*total_degree as usize) * (*prime_limbs as usize)
                };
                h.write_u64(5)
                    .write_u64(*base as u64)
                    .write_u64(*relative_degree as u64)
                    .write_u64(*total_degree as u64)
                    .write_u64(if *characteristic_is_two { 1 } else { 0 })
                    .write_u64(*prime_limbs as u64)
                    .write_u64(*base_degree as u64)
                    .write_u64(*base_words as u64)
                    .write_u64(sk)
                    .write_u64(sw)
                    .write_u64_slice(crate::limb::prefix(coefficients, used))
            }
        };
        i += 1;
    }
    h
}

/// Computes the 128-bit fingerprint of `desc` alone.
#[must_use]
pub const fn fingerprint_descriptor(desc: &Descriptor) -> u128 {
    mix_descriptor(FingerprintHasher::new(TAG_DESCRIPTOR), desc).finish()
}

/// Computes the 128-bit fingerprint for a prime field and all its derived literals.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub const fn fingerprint_prime(
    name: &[u8],
    modulus: &[u64],
    word_bits: u16,
    word_limbs: u8,
    presentation: PrimePresentation,
    n0: u64,
    mont_r: &[u64],
    r2_mod_p: &[u64],
    two_adicity: u32,
    generator: Option<&[u64]>,
    two_adic_root: Option<&[u64]>,
) -> u128 {
    FingerprintHasher::new(TAG_PRIME)
        .write_bytes(name)
        .write_u64_slice(modulus)
        .write_u64(word_bits as u64)
        .write_u64(word_limbs as u64)
        .write_u64(presentation_tag(presentation))
        .write_u64(n0)
        .write_u64_slice(mont_r)
        .write_u64_slice(r2_mod_p)
        .write_u64(two_adicity as u64)
        .write_opt_u64_slice(TAG_GENERATOR, generator)
        .write_opt_u64_slice(TAG_TWO_ADIC_ROOT, two_adic_root)
        .finish()
}

/// Computes the 128-bit fingerprint for `binary::Gf1`.
#[must_use]
pub const fn fingerprint_gf1(name: &[u8]) -> u128 {
    FingerprintHasher::new(TAG_GF1).write_bytes(name).finish()
}

/// Computes the 128-bit fingerprint for a flat binary polynomial field.
#[must_use]
pub const fn fingerprint_binary_poly(
    name: &[u8],
    degree: u32,
    poly: u128,
    word_bits: u16,
    generator: Option<u64>,
) -> u128 {
    let mut h = FingerprintHasher::new(TAG_POLY)
        .write_bytes(name)
        .write_u64(degree as u64)
        .write_u128(poly)
        .write_u64(word_bits as u64);
    h = match generator {
        None => h.write_u64(TAG_GENERATOR).write_u64(0),
        Some(g) => h.write_u64(TAG_GENERATOR).write_u64(1).write_u64(g),
    };
    h.finish()
}

/// Computes the 128-bit fingerprint for a normal-basis binary field.
#[must_use]
pub const fn fingerprint_binary_normal(
    name: &[u8],
    degree: u32,
    poly: u128,
    element: u8,
    to_base: &[u8; 8],
    from_base: &[u8; 8],
    generator: Option<u64>,
) -> u128 {
    let mut h = FingerprintHasher::new(TAG_NORMAL)
        .write_bytes(name)
        .write_u64(degree as u64)
        .write_u128(poly)
        .write_u64(element as u64)
        .write_bytes(to_base)
        .write_bytes(from_base);
    h = match generator {
        None => h.write_u64(TAG_GENERATOR).write_u64(0),
        Some(g) => h.write_u64(TAG_GENERATOR).write_u64(1).write_u64(g),
    };
    h.finish()
}

/// Computes the 128-bit fingerprint for a Cantor-basis binary field.
#[must_use]
pub const fn fingerprint_binary_cantor(
    name: &[u8],
    degree: u32,
    poly: u128,
    seed: u8,
    to_base: &[u8; 8],
    from_base: &[u8; 8],
    generator: Option<u64>,
) -> u128 {
    let mut h = FingerprintHasher::new(TAG_CANTOR)
        .write_bytes(name)
        .write_u64(degree as u64)
        .write_u128(poly)
        .write_u64(seed as u64)
        .write_bytes(to_base)
        .write_bytes(from_base);
    h = match generator {
        None => h.write_u64(TAG_GENERATOR).write_u64(0),
        Some(g) => h.write_u64(TAG_GENERATOR).write_u64(1).write_u64(g),
    };
    h.finish()
}

/// Computes the 128-bit fingerprint for an extension field and all its derived literals.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub const fn fingerprint_extension(
    name: &[u8],
    desc: &Descriptor,
    relative_degree: u8,
    total_degree: u8,
    storage: Storage,
    two_adicity: u32,
    generator: Option<&[u64]>,
    two_adic_root: Option<&[u64]>,
) -> u128 {
    let (sk, sw) = storage_tags(storage);
    let h = FingerprintHasher::new(TAG_EXTENSION)
        .write_bytes(name)
        .write_u64(relative_degree as u64)
        .write_u64(total_degree as u64)
        .write_u64(sk)
        .write_u64(sw)
        .write_u64(two_adicity as u64)
        .write_opt_u64_slice(TAG_GENERATOR, generator)
        .write_opt_u64_slice(TAG_TWO_ADIC_ROOT, two_adic_root);
    mix_descriptor(h, desc).finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprints_are_deterministic_and_sensitive_to_every_parameter() {
        let m31 =
            Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold).unwrap();
        let m31_res = Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::Residue).unwrap();
        assert_eq!(fingerprint_descriptor(&m31), fingerprint_descriptor(&m31));
        assert_ne!(
            fingerprint_descriptor(&m31),
            fingerprint_descriptor(&m31_res)
        );

        let fp1 = fingerprint_prime(
            b"GF(2^31 - 1)",
            &[0x7FFF_FFFF],
            32,
            1,
            PrimePresentation::MersenneFold,
            1,
            &[2],
            &[4],
            1,
            Some(&[7]),
            Some(&[0x7FFF_FFFE]),
        );
        let fp2 = fingerprint_prime(
            b"GF(2^31 - 1)",
            &[0x7FFF_FFFF],
            32,
            1,
            PrimePresentation::MersenneFold,
            1,
            &[2],
            &[4],
            1,
            Some(&[7]),
            None,
        );
        let fp3 = fingerprint_prime(
            b"GF(2^31 - 1)",
            &[0x7FFF_FFFF],
            32,
            1,
            PrimePresentation::MersenneFold,
            2, // changed mont_n0
            &[2],
            &[4],
            1,
            Some(&[7]),
            Some(&[0x7FFF_FFFE]),
        );
        assert_ne!(fp1, fp2);
        assert_ne!(fp1, fp3);

        // Standalone const fn mixer matches FingerprintHasher.
        let h_const: u128 = const {
            let mut s = hash_init(TAG_POLY);
            s = hash_mix_bytes(s, b"AES");
            s = hash_mix_u64(s, 8);
            s = hash_mix_u128(s, 0x11B);
            s = hash_mix_u64(s, 8);
            s = hash_mix_u64(s, TAG_GENERATOR);
            s = hash_mix_u64(s, 1);
            s = hash_mix_u64(s, 3);
            hash_finish(s)
        };
        assert_eq!(
            h_const,
            fingerprint_binary_poly(b"AES", 8, 0x11B, 8, Some(3))
        );
    }

    #[test]
    fn length_prefix_prevents_boundary_collisions() {
        let a = FingerprintHasher::new(TAG_DESCRIPTOR)
            .write_u64_slice(&[1, 2])
            .write_u64_slice(&[3])
            .finish();
        let b = FingerprintHasher::new(TAG_DESCRIPTOR)
            .write_u64_slice(&[1])
            .write_u64_slice(&[2, 3])
            .finish();
        assert_ne!(a, b);
    }
}
