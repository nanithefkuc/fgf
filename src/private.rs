//! Crate-private spec contracts, sealing traits, descriptor mirrors, and
//! compile-time validation helpers for `fgf`.
//!
//! Nothing in this module is part of the stable public API contract.

use core::cmp::Ordering;
use core::marker::PhantomData;

use crate::field::FieldOps;
use crate::field::binary_family::BinaryField;
use crate::int::Nat;
use crate::{Elem, Field, Integer};
use zlimb::Uint;

/// Maximum prime modulus limb count supported by `fgf` (1024 bits).
pub(crate) const MAX_PRIME_LIMBS: usize = 16;

/// Maximum extension node count per descriptor tree (leaf included).
pub(crate) const MAX_NODES: usize = 8;

/// Maximum total degree over the prime subfield.
pub(crate) const MAX_DEGREE: u32 = 64;

/// Maximum field order limb count strictly below `2^4096`.
pub(crate) const MAX_ORDER_LIMBS: usize = 64;

/// Maximum `u64` words in a flattened extension relation table.
pub(crate) const MAX_EXT_COEFF_WORDS: usize = 128;

/// Internal sealing submodule so downstream crates cannot satisfy [`Sealed`].
pub(crate) mod seal {
    pub trait Sealed {}
}

/// Seals traits that only `fgf` itself may implement.
#[allow(private_bounds)]
pub trait Sealed: seal::Sealed {}

// ---------------------------------------------------------------------------
// Mirrored `fgf-core` ARX fingerprint constants and mixer (`const fn`)
// ---------------------------------------------------------------------------

/// Fingerprint domain-separation format version, mirrored from `fgf-core`.
pub const FINGERPRINT_VERSION: u64 = 0x4647_4635_0001_0001;

/// Domain tag for prime field fingerprints.
pub const TAG_PRIME: u64 = 0x5052_494D_455F_3031;
/// Domain tag for `binary::Gf1`.
pub const TAG_GF1: u64 = 0x4746_315F_4249_4E31;
/// Domain tag for flat binary polynomial fields.
pub const TAG_POLY: u64 = 0x504F_4C59_5F42_494E;
/// Domain tag for normal-basis binary fields.
pub const TAG_NORMAL: u64 = 0x4E4F_524D_414C_4232;
/// Domain tag for Cantor-basis binary fields.
pub const TAG_CANTOR: u64 = 0x4341_4E54_4F52_4232;
/// Domain tag for extension fields.
pub const TAG_EXTENSION: u64 = 0x4558_5445_4E53_494F;
/// Domain tag for canonical descriptors.
pub const TAG_DESCRIPTOR: u64 = 0x4445_5343_5249_5054;
/// Sub-tag for optional generator literals.
pub const TAG_GENERATOR: u64 = 0x4745_4E45_5241_544F;
/// Sub-tag for optional primitive two-adic root literals.
pub const TAG_TWO_ADIC_ROOT: u64 = 0x5457_4F41_4449_4352;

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
#[allow(clippy::cast_possible_truncation)]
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
#[allow(clippy::cast_lossless)]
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
#[allow(clippy::cast_lossless)]
pub const fn hash_finish(mut state: [u64; 4]) -> u128 {
    state[1] ^= 0xFF;
    state[2] = state[2].wrapping_add(0xBF58_476D_1CE4_E5B9);
    state = permute(state);
    let lo = state[0] ^ state[2];
    let hi = state[1] ^ state[3];
    (lo as u128) | ((hi as u128) << 64)
}

#[inline]
#[must_use]
const fn mix_opt_u64_slice(mut s: [u64; 4], sub_tag: u64, opt: Option<&[u64]>) -> [u64; 4] {
    s = hash_mix_u64(s, sub_tag);
    match opt {
        None => hash_mix_u64(s, 0),
        Some(slice) => hash_mix_u64_slice(hash_mix_u64(s, 1), slice),
    }
}

// ---------------------------------------------------------------------------
// Internal descriptor mirror for fingerprint verification (`const fn`)
// ---------------------------------------------------------------------------

/// Internal prime-leaf presentation classification derived inside `fgf`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PrimePresentationTag {
    /// Generic unsigned residue or multi-limb Montgomery form.
    Residue,
    /// Mersenne31 fold (`p = 2^31 - 1`, `W = u32`).
    MersenneFold,
    /// Goldilocks fold (`p = 2^64 - 2^32 + 1`, `W = u64`).
    GoldilocksFold,
}

impl PrimePresentationTag {
    #[inline]
    const fn as_u64(self) -> u64 {
        match self {
            Self::Residue => 1,
            Self::MersenneFold => 2,
            Self::GoldilocksFold => 3,
        }
    }
}

/// Ordered basis kind tag for characteristic-two basis wrappers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BasisTag {
    /// Normal basis generated by `element`.
    Normal {
        /// Seed polynomial-basis element.
        element: u8,
    },
    /// Cantor basis generated by `seed`.
    Cantor {
        /// Top Artin–Schreier chain seed.
        seed: u8,
    },
}

/// Element storage mode tag for extensions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StorageKind {
    /// Separate base elements per component, constant term first.
    Components,
    /// Packed binary coordinate word in a primitive unsigned lane.
    Packed,
}

/// Formatting style tag for `Display`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DisplayKind {
    /// Standard 5.0 declared formatting (`0x...` padded to word hex width for binary words,
    /// `[c0, c1, ...]` for component extensions, decimal for primes, `0`/`1` for `Gf1`).
    Standard,
    /// 4.x shipped binary lowercase hex without `0x`, padded to `DEGREE.div_ceil(4)` digits.
    BareBinaryHex,
}

/// Descriptor node mirror used purely inside compile-time validation.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum DescNode {
    /// Unused slot.
    Unused,
    /// Degree-1 binary leaf.
    Gf1,
    /// Odd prime leaf.
    Prime {
        modulus: [u64; MAX_PRIME_LIMBS],
        modulus_limbs: u8,
        word_limbs: u8,
        word_bits: u16,
        presentation: PrimePresentationTag,
    },
    /// Flat polynomial-basis binary leaf (`2..=64`).
    Polynomial { degree: u8, poly: u128 },
    /// Normal or Cantor binary basis wrapper over an earlier `Polynomial` node.
    Basis {
        base: u8,
        kind: BasisTag,
        to_base: [u8; 8],
        from_base: [u8; 8],
    },
    /// Monic extension node over an earlier node.
    Extension {
        base: u8,
        relative_degree: u8,
        total_degree: u8,
        characteristic_is_two: bool,
        prime_limbs: u8,
        base_degree: u8,
        base_words: u16,
        coefficients: [u64; MAX_EXT_COEFF_WORDS],
        storage_kind: StorageKind,
        storage_width: u16,
    },
}

/// Topological descriptor mirror for compile-time fingerprint validation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Descriptor {
    pub(crate) nodes: [DescNode; MAX_NODES],
    pub(crate) len: u8,
    pub(crate) root: u8,
}

impl Descriptor {
    /// Creates a descriptor with a single `Gf1` node.
    #[must_use]
    pub(crate) const fn gf1() -> Self {
        let mut nodes = [DescNode::Unused; MAX_NODES];
        nodes[0] = DescNode::Gf1;
        Self {
            nodes,
            len: 1,
            root: 0,
        }
    }

    /// Creates a descriptor with a single odd `Prime` node.
    #[must_use]
    pub(crate) const fn prime(
        modulus: &[u64],
        word_bits: u16,
        word_limbs: u8,
        presentation: PrimePresentationTag,
    ) -> Self {
        let nm = norm_len(modulus);
        let mut m = [0u64; MAX_PRIME_LIMBS];
        let mut i = 0;
        while i < nm && i < MAX_PRIME_LIMBS {
            m[i] = modulus[i];
            i += 1;
        }
        let mut nodes = [DescNode::Unused; MAX_NODES];
        #[allow(clippy::cast_possible_truncation)]
        {
            nodes[0] = DescNode::Prime {
                modulus: m,
                modulus_limbs: nm as u8,
                word_limbs,
                word_bits,
                presentation,
            };
        }
        Self {
            nodes,
            len: 1,
            root: 0,
        }
    }

    /// Creates a descriptor with a single `Polynomial` node.
    #[must_use]
    pub(crate) const fn polynomial(degree: u8, poly: u128) -> Self {
        let mut nodes = [DescNode::Unused; MAX_NODES];
        nodes[0] = DescNode::Polynomial { degree, poly };
        Self {
            nodes,
            len: 1,
            root: 0,
        }
    }

    /// Creates a descriptor for `Normal` or `Cantor` over its underlying `Polynomial`.
    #[must_use]
    pub(crate) const fn basis(
        degree: u8,
        poly: u128,
        kind: BasisTag,
        to_base: [u8; 8],
        from_base: [u8; 8],
    ) -> Self {
        let mut nodes = [DescNode::Unused; MAX_NODES];
        nodes[0] = DescNode::Polynomial { degree, poly };
        nodes[1] = DescNode::Basis {
            base: 0,
            kind,
            to_base,
            from_base,
        };
        Self {
            nodes,
            len: 2,
            root: 1,
        }
    }

    /// Returns whether the root has characteristic 2.
    #[must_use]
    pub(crate) const fn is_binary(&self) -> bool {
        match self.nodes[self.root as usize] {
            DescNode::Gf1 | DescNode::Polynomial { .. } | DescNode::Basis { .. } => true,
            DescNode::Prime { .. } | DescNode::Unused => false,
            DescNode::Extension {
                characteristic_is_two,
                ..
            } => characteristic_is_two,
        }
    }

    /// Returns the absolute degree at `self.root`.
    #[must_use]
    pub(crate) const fn degree(&self) -> u32 {
        self.degree_at(self.root)
    }

    /// Returns the absolute degree at `index`.
    #[must_use]
    #[allow(clippy::cast_lossless)]
    pub(crate) const fn degree_at(&self, index: u8) -> u32 {
        match self.nodes[index as usize] {
            DescNode::Gf1 | DescNode::Prime { .. } => 1,
            DescNode::Polynomial { degree, .. } => degree as u32,
            DescNode::Basis { base, .. } => self.degree_at(base),
            DescNode::Extension { total_degree, .. } => total_degree as u32,
            DescNode::Unused => 0,
        }
    }

    /// Returns normalized prime characteristic limbs (`[2]` when binary).
    #[must_use]
    pub(crate) const fn characteristic(&self) -> ([u64; MAX_PRIME_LIMBS], usize) {
        let mut cur = self.root;
        loop {
            match self.nodes[cur as usize] {
                DescNode::Gf1 | DescNode::Polynomial { .. } => {
                    let mut out = [0u64; MAX_PRIME_LIMBS];
                    out[0] = 2;
                    return (out, 1);
                }
                DescNode::Prime {
                    modulus,
                    modulus_limbs,
                    ..
                } => return (modulus, modulus_limbs as usize),
                DescNode::Basis { base, .. } | DescNode::Extension { base, .. } => cur = base,
                DescNode::Unused => return ([0u64; MAX_PRIME_LIMBS], 0),
            }
        }
    }

    /// Returns interpreter words per element (`1` when binary, `degree * prime_limbs` otherwise).
    #[must_use]
    pub(crate) const fn element_words(&self) -> usize {
        if self.is_binary() {
            1
        } else {
            let (_, pl) = self.characteristic();
            (self.degree() as usize) * pl
        }
    }

    /// Appends an extension node over `self.root`, validating structural & range rules.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
    pub(crate) const fn append_extension(
        &self,
        relative_degree: u8,
        coeffs: &[u64],
        storage_kind: StorageKind,
        storage_width: u16,
    ) -> Self {
        assert!(
            (self.len as usize) < MAX_NODES,
            "extension tower exceeds maximum descriptor depth of 8 nodes"
        );
        assert!(
            relative_degree >= 2,
            "extension relative degree must be >= 2"
        );
        let base_deg = self.degree();
        let total_deg = base_deg * (relative_degree as u32);
        assert!(
            total_deg >= 1 && total_deg <= MAX_DEGREE,
            "extension total degree must be in 1..=64"
        );
        let is_two = self.is_binary();
        let (char_limbs, prime_limbs) = self.characteristic();

        match storage_kind {
            StorageKind::Components => {}
            StorageKind::Packed => {
                assert!(is_two, "packed storage is only valid for binary extensions");
                assert!(
                    storage_width == narrowest_packed_width(total_deg),
                    "packed storage width does not match narrowest word for total degree"
                );
            }
        }

        // Verify order p^N < 2^4096.
        let mut order = [0u64; MAX_ORDER_LIMBS];
        assert!(
            compute_power_limbs(char_limbs.split_at(prime_limbs).0, total_deg, &mut order),
            "field order exceeds 4096-bit capacity"
        );

        let mut coeff_buf = [0u64; MAX_EXT_COEFF_WORDS];
        let base_words = if is_two {
            1
        } else {
            (base_deg as usize) * prime_limbs
        };
        let expected_words = if is_two {
            relative_degree as usize
        } else {
            (relative_degree as usize) * base_words
        };
        assert!(
            coeffs.len() == expected_words,
            "extension relation word count does not match degree and base width"
        );
        assert!(
            expected_words <= MAX_EXT_COEFF_WORDS,
            "extension relation exceeds descriptor coefficient capacity"
        );

        if is_two {
            let mut j = 0;
            while j < expected_words {
                assert!(
                    base_deg == 64 || (coeffs[j] >> base_deg) == 0,
                    "binary extension relation coefficient exceeds base degree"
                );
                coeff_buf[j] = coeffs[j];
                j += 1;
            }
        } else {
            let mut idx = 0;
            while idx < (relative_degree as usize) * (base_deg as usize) {
                let limb_slice = coeffs.split_at(idx * prime_limbs).1;
                let coord = limb_slice.split_at(prime_limbs).0;
                assert!(
                    matches!(
                        limb_cmp(coord, char_limbs.split_at(prime_limbs).0),
                        Ordering::Less
                    ),
                    "extension relation coordinate is not strictly less than prime characteristic"
                );
                idx += 1;
            }
            let mut j = 0;
            while j < expected_words {
                coeff_buf[j] = coeffs[j];
                j += 1;
            }
        }

        let mut next = *self;
        next.nodes[self.len as usize] = DescNode::Extension {
            base: self.root,
            relative_degree,
            total_degree: total_deg as u8,
            characteristic_is_two: is_two,
            prime_limbs: prime_limbs as u8,
            base_degree: base_deg as u8,
            base_words: base_words as u16,
            coefficients: coeff_buf,
            storage_kind,
            storage_width,
        };
        next.root = self.len;
        next.len += 1;
        next
    }
}

#[must_use]
const fn mix_descriptor(mut s: [u64; 4], desc: &Descriptor) -> [u64; 4] {
    s = hash_mix_u64(s, TAG_DESCRIPTOR);
    s = hash_mix_u64(s, desc.len as u64);
    s = hash_mix_u64(s, desc.root as u64);
    let mut i = 0u8;
    while i < desc.len {
        s = match &desc.nodes[i as usize] {
            DescNode::Unused => hash_mix_u64(s, 0),
            DescNode::Gf1 => hash_mix_u64(s, 1),
            DescNode::Prime {
                modulus,
                modulus_limbs,
                word_limbs,
                word_bits,
                presentation,
            } => {
                let m = modulus.split_at(*modulus_limbs as usize).0;
                s = hash_mix_u64(s, 2);
                s = hash_mix_u64(s, *word_limbs as u64);
                s = hash_mix_u64(s, *word_bits as u64);
                s = hash_mix_u64(s, presentation.as_u64());
                hash_mix_u64_slice(s, m)
            }
            DescNode::Polynomial { degree, poly } => {
                s = hash_mix_u64(s, 3);
                s = hash_mix_u64(s, *degree as u64);
                hash_mix_u128(s, *poly)
            }
            DescNode::Basis {
                base,
                kind,
                to_base,
                from_base,
            } => {
                s = hash_mix_u64(s, 4);
                s = hash_mix_u64(s, *base as u64);
                s = match *kind {
                    BasisTag::Normal { element } => {
                        hash_mix_u64(hash_mix_u64(s, 1), element as u64)
                    }
                    BasisTag::Cantor { seed } => hash_mix_u64(hash_mix_u64(s, 2), seed as u64),
                };
                s = hash_mix_bytes(s, to_base);
                hash_mix_bytes(s, from_base)
            }
            DescNode::Extension {
                base,
                relative_degree,
                total_degree,
                characteristic_is_two,
                prime_limbs,
                base_degree,
                base_words,
                coefficients,
                storage_kind,
                storage_width,
            } => {
                let (sk, sw) = match storage_kind {
                    StorageKind::Components => (1u64, 0u64),
                    StorageKind::Packed => (2u64, *storage_width as u64),
                };
                let used = if *characteristic_is_two {
                    *relative_degree as usize
                } else {
                    (*total_degree as usize) * (*prime_limbs as usize)
                };
                s = hash_mix_u64(s, 5);
                s = hash_mix_u64(s, *base as u64);
                s = hash_mix_u64(s, *relative_degree as u64);
                s = hash_mix_u64(s, *total_degree as u64);
                s = hash_mix_u64(s, if *characteristic_is_two { 1 } else { 0 });
                s = hash_mix_u64(s, *prime_limbs as u64);
                s = hash_mix_u64(s, *base_degree as u64);
                s = hash_mix_u64(s, *base_words as u64);
                s = hash_mix_u64(s, sk);
                s = hash_mix_u64(s, sw);
                hash_mix_u64_slice(s, coefficients.split_at(used).0)
            }
        };
        i += 1;
    }
    s
}

/// Computes the 128-bit fingerprint for `binary::Gf1` matching `fgf-core`.
#[must_use]
pub const fn fingerprint_gf1(name: &[u8]) -> u128 {
    let mut s = hash_init(TAG_GF1);
    s = hash_mix_bytes(s, name);
    hash_finish(s)
}

/// Computes the 128-bit fingerprint for a prime field matching `fgf-core`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) const fn fingerprint_prime(
    name: &[u8],
    modulus: &[u64],
    word_bits: u16,
    word_limbs: u8,
    presentation: PrimePresentationTag,
    n0: u64,
    mont_r: &[u64],
    r2_mod_p: &[u64],
    two_adicity: u32,
    generator: Option<&[u64]>,
    two_adic_root: Option<&[u64]>,
) -> u128 {
    let mut s = hash_init(TAG_PRIME);
    s = hash_mix_bytes(s, name);
    s = hash_mix_u64_slice(s, modulus);
    s = hash_mix_u64(s, word_bits as u64);
    s = hash_mix_u64(s, word_limbs as u64);
    s = hash_mix_u64(s, presentation.as_u64());
    s = hash_mix_u64(s, n0);
    s = hash_mix_u64_slice(s, mont_r);
    s = hash_mix_u64_slice(s, r2_mod_p);
    s = hash_mix_u64(s, two_adicity as u64);
    s = mix_opt_u64_slice(s, TAG_GENERATOR, generator);
    s = mix_opt_u64_slice(s, TAG_TWO_ADIC_ROOT, two_adic_root);
    hash_finish(s)
}

/// Computes the 128-bit fingerprint for a flat binary polynomial field matching `fgf-core`.
#[must_use]
pub const fn fingerprint_binary_poly(
    name: &[u8],
    degree: u32,
    poly: u128,
    word_bits: u16,
    generator: Option<u64>,
) -> u128 {
    let mut s = hash_init(TAG_POLY);
    s = hash_mix_bytes(s, name);
    s = hash_mix_u64(s, degree as u64);
    s = hash_mix_u128(s, poly);
    s = hash_mix_u64(s, word_bits as u64);
    s = hash_mix_u64(s, TAG_GENERATOR);
    s = match generator {
        None => hash_mix_u64(s, 0),
        Some(g) => hash_mix_u64(hash_mix_u64(s, 1), g),
    };
    hash_finish(s)
}

/// Computes the 128-bit fingerprint for a normal-basis binary field matching `fgf-core`.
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
    let mut s = hash_init(TAG_NORMAL);
    s = hash_mix_bytes(s, name);
    s = hash_mix_u64(s, degree as u64);
    s = hash_mix_u128(s, poly);
    s = hash_mix_u64(s, element as u64);
    s = hash_mix_bytes(s, to_base);
    s = hash_mix_bytes(s, from_base);
    s = hash_mix_u64(s, TAG_GENERATOR);
    s = match generator {
        None => hash_mix_u64(s, 0),
        Some(g) => hash_mix_u64(hash_mix_u64(s, 1), g),
    };
    hash_finish(s)
}

/// Computes the 128-bit fingerprint for a Cantor-basis binary field matching `fgf-core`.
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
    let mut s = hash_init(TAG_CANTOR);
    s = hash_mix_bytes(s, name);
    s = hash_mix_u64(s, degree as u64);
    s = hash_mix_u128(s, poly);
    s = hash_mix_u64(s, seed as u64);
    s = hash_mix_bytes(s, to_base);
    s = hash_mix_bytes(s, from_base);
    s = hash_mix_u64(s, TAG_GENERATOR);
    s = match generator {
        None => hash_mix_u64(s, 0),
        Some(g) => hash_mix_u64(hash_mix_u64(s, 1), g),
    };
    hash_finish(s)
}

/// Computes the 128-bit fingerprint for an extension field matching `fgf-core`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) const fn fingerprint_extension(
    name: &[u8],
    desc: &Descriptor,
    relative_degree: u8,
    total_degree: u8,
    storage_kind: StorageKind,
    storage_width: u16,
    two_adicity: u32,
    generator: Option<&[u64]>,
    two_adic_root: Option<&[u64]>,
) -> u128 {
    let (sk, sw) = match storage_kind {
        StorageKind::Components => (1u64, 0u64),
        StorageKind::Packed => (2u64, storage_width as u64),
    };
    let mut s = hash_init(TAG_EXTENSION);
    s = hash_mix_bytes(s, name);
    s = hash_mix_u64(s, relative_degree as u64);
    s = hash_mix_u64(s, total_degree as u64);
    s = hash_mix_u64(s, sk);
    s = hash_mix_u64(s, sw);
    s = hash_mix_u64(s, two_adicity as u64);
    s = mix_opt_u64_slice(s, TAG_GENERATOR, generator);
    s = mix_opt_u64_slice(s, TAG_TWO_ADIC_ROOT, two_adic_root);
    s = mix_descriptor(s, desc);
    hash_finish(s)
}

// ---------------------------------------------------------------------------
// Shared const limb/width helpers (for compile-time validation & families)
// ---------------------------------------------------------------------------

/// Narrowest packed unsigned word bit width covering `degree` (`8, 16, 32, 64`).
#[inline]
#[must_use]
pub(crate) const fn narrowest_packed_width(degree: u32) -> u16 {
    if degree <= 8 {
        8
    } else if degree <= 16 {
        16
    } else if degree <= 32 {
        32
    } else {
        64
    }
}

/// Significant limb count of a little-endian `u64` slice (`0` if all limbs are zero).
#[inline]
#[must_use]
pub(crate) const fn norm_len(limbs: &[u64]) -> usize {
    let mut len = limbs.len();
    while len > 0 && limbs[len - 1] == 0 {
        len -= 1;
    }
    len
}

/// Numeric comparison of two little-endian `u64` limb slices.
#[must_use]
pub(crate) const fn limb_cmp(a: &[u64], b: &[u64]) -> Ordering {
    let la = norm_len(a);
    let lb = norm_len(b);
    if la < lb {
        return Ordering::Less;
    }
    if la > lb {
        return Ordering::Greater;
    }
    let mut i = la;
    while i > 0 {
        i -= 1;
        if a[i] < b[i] {
            return Ordering::Less;
        }
        if a[i] > b[i] {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

/// Bit length of a little-endian `u64` limb slice.
#[inline]
#[must_use]
pub(crate) const fn limb_bit_len(limbs: &[u64]) -> u32 {
    let len = norm_len(limbs);
    if len == 0 {
        return 0;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        ((len as u32) - 1) * 64 + (64 - limbs[len - 1].leading_zeros())
    }
}

/// Trailing zero bit count of a non-zero little-endian `u64` limb slice.
#[inline]
#[must_use]
pub(crate) const fn limb_trailing_zeros(limbs: &[u64]) -> u32 {
    let mut i = 0;
    while i < limbs.len() {
        if limbs[i] != 0 {
            #[allow(clippy::cast_possible_truncation)]
            return (i as u32) * 64 + limbs[i].trailing_zeros();
        }
        i += 1;
    }
    0
}

/// Computes `out = a - 1` (requires `a >= 1`).
pub(crate) const fn limb_sub_one(a: &[u64], out: &mut [u64]) {
    let mut i = 0;
    let mut borrow = 1u64;
    while i < out.len() {
        let av = if i < a.len() { a[i] } else { 0 };
        let (diff, next_borrow) = av.overflowing_sub(borrow);
        out[i] = diff;
        borrow = if next_borrow { 1 } else { 0 };
        i += 1;
    }
    assert!(borrow == 0, "limb_sub_one underflow");
}

/// Computes `base^exp` into fixed `out` buffer (`exp >= 1`), returning `false` on overflow.
#[must_use]
pub(crate) const fn compute_power_limbs(base: &[u64], mut exp: u32, out: &mut [u64]) -> bool {
    let mut acc = [0u64; MAX_ORDER_LIMBS];
    let mut sq = [0u64; MAX_ORDER_LIMBS];
    let mut next = [0u64; MAX_ORDER_LIMBS];
    acc[0] = 1;
    let bn = norm_len(base);
    if bn > out.len() || bn > MAX_ORDER_LIMBS {
        return false;
    }
    let mut i = 0;
    while i < bn {
        sq[i] = base[i];
        i += 1;
    }
    while exp > 0 {
        if (exp & 1) != 0 {
            if !limb_mul_checked(&acc, &sq, next.split_at_mut(out.len()).0) {
                return false;
            }
            let mut k = 0;
            while k < out.len() {
                acc[k] = next[k];
                next[k] = 0;
                k += 1;
            }
        }
        exp >>= 1;
        if exp > 0 {
            if !limb_mul_checked(&sq, &sq, next.split_at_mut(out.len()).0) {
                return false;
            }
            let mut k = 0;
            while k < out.len() {
                sq[k] = next[k];
                next[k] = 0;
                k += 1;
            }
        }
    }
    let mut k = 0;
    while k < out.len() {
        out[k] = acc[k];
        k += 1;
    }
    true
}

/// Computes `a * b` into `out`, returning `false` if the product does not fit in `out`.
#[must_use]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
pub(crate) const fn limb_mul_checked(a: &[u64], b: &[u64], out: &mut [u64]) -> bool {
    let la = norm_len(a);
    let lb = norm_len(b);
    let mut k = 0;
    while k < out.len() {
        out[k] = 0;
        k += 1;
    }
    if la == 0 || lb == 0 {
        return true;
    }
    let mut i = 0;
    while i < la {
        let mut carry = 0u64;
        let ai = a[i] as u128;
        let mut j = 0;
        while j < lb {
            let idx = i + j;
            if idx >= out.len() {
                if ai != 0 || carry != 0 {
                    return false;
                }
            } else {
                let prod = (out[idx] as u128) + ai * (b[j] as u128) + (carry as u128);
                out[idx] = prod as u64;
                carry = (prod >> 64) as u64;
            }
            j += 1;
        }
        let mut tail = i + lb;
        while carry != 0 {
            if tail >= out.len() {
                return false;
            }
            let sum = (out[tail] as u128) + (carry as u128);
            out[tail] = sum as u64;
            carry = (sum >> 64) as u64;
            tail += 1;
        }
        i += 1;
    }
    true
}

/// Compares `Nat` with a normalized little-endian slice in `const`.
#[must_use]
pub(crate) const fn nat_cmp_limbs(a: &Nat<'_>, b: &[u64]) -> Ordering {
    let la = a.limb_len();
    let lb = norm_len(b);
    if la < lb {
        return Ordering::Less;
    }
    if la > lb {
        return Ordering::Greater;
    }
    let mut i = la;
    while i > 0 {
        i -= 1;
        let av = a.limb(i);
        let bv = b[i];
        if av < bv {
            return Ordering::Less;
        }
        if av > bv {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

/// Narrowest `Integer` bit capacity needed to hold a value of `bits` bit length.
#[inline]
#[must_use]
pub(crate) const fn narrowest_int_bit_capacity(bits: u32) -> u32 {
    if bits <= 8 {
        8
    } else if bits <= 16 {
        16
    } else if bits <= 32 {
        32
    } else if bits <= 64 {
        64
    } else {
        bits.div_ceil(64) * 64
    }
}

// ---------------------------------------------------------------------------
// Sealed word and integer capability markers (No-UB invariant Req 14)
// ---------------------------------------------------------------------------

/// Internal metadata for sealed `Integer` backing types (`u8`..`u64`, `Uint<L>`).
pub(crate) trait IntMeta {
    const BIT_CAPACITY: u32;
    const IS_PRIM: bool;
}

macro_rules! impl_prim_int_meta {
    ($($t:ty => $bits:literal),+ $(,)?) => {
        $(
            impl IntMeta for $t {
                const BIT_CAPACITY: u32 = $bits;
                const IS_PRIM: bool = true;
            }
        )+
    };
}

impl_prim_int_meta!(u8 => 8, u16 => 16, u32 => 32, u64 => 64);

impl<const L: usize> IntMeta for Uint<L> {
    const BIT_CAPACITY: u32 = {
        assert!(
            L >= 2 && L <= MAX_ORDER_LIMBS,
            "Uint<L> limb count out of range"
        );
        #[allow(clippy::cast_possible_truncation)]
        {
            (L as u32) * 64
        }
    };
    const IS_PRIM: bool = false;
}

/// Sealed raw word marker for [`prime::Prime`](crate::prime::Prime).
#[allow(private_bounds)]
pub trait PrimeWord:
    Copy + Eq + Ord + core::hash::Hash + core::fmt::Debug + Default + Send + Sync + 'static + Sealed
{
}

/// Sealed raw word marker for [`binary::Polynomial`](crate::binary::Polynomial).
#[allow(private_bounds)]
pub trait BinaryWord:
    Copy + Eq + Ord + core::hash::Hash + core::fmt::Debug + Default + Send + Sync + 'static + Sealed
{
}

/// Sealed raw word marker for [`binary::Normal`](crate::binary::Normal) and
/// [`binary::Cantor`](crate::binary::Cantor).
#[allow(private_bounds)]
pub trait BinaryBasisWord:
    Copy + Eq + Ord + core::hash::Hash + core::fmt::Debug + Default + Send + Sync + 'static + Sealed
{
}

macro_rules! impl_word_markers {
    (prime: $($p:ty),+; binary: $($b:ty),+; basis: $($s:ty),+) => {
        $(impl PrimeWord for $p {})+
        $(impl BinaryWord for $b {})+
        $(impl BinaryBasisWord for $s {})+
    };
}

impl_word_markers!(
    prime: u8, u16, u32, u64;
    binary: u8, u16, u32, u64;
    basis: u8
);

impl<const L: usize> PrimeWord for Uint<L> {}

// ---------------------------------------------------------------------------
// Extension storage markers owned by `fgf` (No-UB invariant Req 14)
// ---------------------------------------------------------------------------

/// Sealed extension storage mode marker for [`Extension<S, D>`](crate::extension::Extension).
///
/// Storage layout, buffer geometry, and element alignment come strictly from
/// `fgf`-owned implementations of this trait, never from user spec constants.
#[allow(private_bounds)]
pub trait ExtensionStorage<Base: Field, const D: usize>: seal::Sealed + 'static {
    /// Stable canonical `Field::Raw` representation.
    type Raw: Copy + Eq + Ord + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static;
    /// Internal `Elem` storage representation.
    type Storage: Copy + Send + Sync + 'static;
    /// Expected storage kind validated against base & degree.
    #[doc(hidden)]
    const KIND: StorageKind;
    /// Expected packed width in bits (`0` for `ComponentsStorage`).
    #[doc(hidden)]
    const PACKED_BITS: u16;
    /// Byte length for `FieldBuffer::BYTES` (derived strictly from `fgf`-owned types).
    #[doc(hidden)]
    const BUFFER_BYTES: usize;
    /// Active value bit count per lane for `FieldBuffer::STORAGE_BITS`.
    #[doc(hidden)]
    const BUFFER_STORAGE_BITS: u32;
    /// Zero internal storage element.
    #[doc(hidden)]
    const ZERO_STORAGE: Self::Storage;
    /// Multiplicative identity internal storage element.
    #[doc(hidden)]
    const ONE_STORAGE: Self::Storage;

    /// Converts canonical `Raw` into internal `Storage`, canonicalizing inputs.
    #[doc(hidden)]
    fn from_raw(raw: Self::Raw) -> Self::Storage;
    /// Converts internal `Storage` back into canonical `Raw`.
    #[doc(hidden)]
    fn to_raw(storage: Self::Storage) -> Self::Raw;
    /// Decodes a little-endian byte lane of length `BUFFER_BYTES` into `Storage`.
    #[doc(hidden)]
    fn decode_bytes(bytes: &[u8]) -> Self::Storage;
    /// Encodes `Storage` as a canonical little-endian byte lane of length `BUFFER_BYTES`.
    #[doc(hidden)]
    fn encode_bytes(bytes: &mut [u8], storage: Self::Storage);
    /// Compares two elements in `to_index()` order (most-significant coordinate first).
    #[doc(hidden)]
    fn cmp_index_order(a: &Self::Storage, b: &Self::Storage) -> Ordering;
    /// Compares two internal storages for canonical field equality.
    #[doc(hidden)]
    fn eq_stor(a: &Self::Storage, b: &Self::Storage) -> bool;
    /// Hashes internal storage matching canonical field identity.
    #[doc(hidden)]
    fn hash_stor<H: core::hash::Hasher>(s: &Self::Storage, state: &mut H);
    /// Formats Debug output.
    #[doc(hidden)]
    fn fmt_debug_stor(
        name: &str,
        s: &Self::Storage,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result;
    /// Formats canonical Display output.
    #[doc(hidden)]
    fn fmt_display_stor(
        s: &Self::Storage,
        total_degree: u32,
        display_kind: DisplayKind,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result;
    /// Reads element as `D` base elements, constant term first.
    #[doc(hidden)]
    fn to_components(storage: Self::Storage) -> [Elem<Base>; D];
    /// Assembles element from `D` base elements, constant term first.
    #[doc(hidden)]
    fn from_components(components: [Elem<Base>; D]) -> Self::Storage;
}

/// Extension storage holding `[Base::Raw; D]`, constant term first.
///
/// Directly over `binary::Gf1`, buffer encoding packs the `D` coordinates LSB-first
/// into the narrowest unsigned word width (`1/2/4/8` bytes for `u8`/`u16`/`u32`/`u64`,
/// or `D.div_ceil(8)` above 64) with unused high bits zeroed.
///
/// Physical layout (`FieldBuffer::BYTES`, `Elem` size/alignment, slice bounds, and all
/// `unsafe` preconditions) derives strictly from library-owned types (`Base`, `D`, and
/// `narrowest_word_bytes(D)`), never from user spec constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct ComponentsStorage;

impl seal::Sealed for ComponentsStorage {}

/// Extension storage packing binary tower coordinates into primitive unsigned word `W`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PackedStorage<W>(PhantomData<fn() -> W>);

impl<W> seal::Sealed for PackedStorage<W> {}

// ---------------------------------------------------------------------------
// Private expansion specification traits (implemented only by `field!` / tests)
// ---------------------------------------------------------------------------

/// Specification for an odd prime field `Prime<S, W>`.
pub trait PrimeSpec<W: PrimeWord>: Sized + 'static {
    /// Human-readable field display name (`Field::NAME`).
    const NAME: &'static str;
    /// Odd prime modulus `p >= 3` matching the narrowest integer width `W`.
    const MODULUS: W;
    /// Montgomery factor `-p^{-1} mod 2^64`.
    const MONT_N0: u64;
    /// Montgomery unity `2^(64 * word_limbs) mod p`.
    const MONT_R: W;
    /// Montgomery square `2^(128 * word_limbs) mod p`.
    const MONT_R2: W;
    /// Exact 2-adicity `trailing_zeros(p - 1)`.
    const TWO_ADICITY: u32;
    /// Optional primitive multiplicative generator raw word.
    const GENERATOR: Option<W> = None;
    /// Optional primitive `2^TWO_ADICITY`-th root of unity raw word.
    const TWO_ADIC_ROOT: Option<W> = None;
    /// Validator-signed 128-bit fingerprint.
    const FINGERPRINT: u128;
}

/// Specification for a flat polynomial-basis binary field `Polynomial<S, W>`.
pub trait BinaryPolySpec<W: BinaryWord>: Sized + 'static {
    /// Human-readable field display name (`Field::NAME`).
    const NAME: &'static str;
    /// Extension degree over GF(2) (`2..=64`).
    const DEGREE: u32;
    /// Full irreducible defining polynomial including bit `DEGREE`.
    const POLY: u128;
    /// Optional primitive multiplicative generator word.
    const GENERATOR: Option<W> = None;
    /// Element `Display` formatting convention.
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    /// Validator-signed 128-bit fingerprint.
    const FINGERPRINT: u128;
}

/// Specification for a normal-basis binary field `Normal<S, W>`.
pub trait BinaryNormalSpec<W: BinaryBasisWord>: Sized + 'static {
    /// Human-readable field display name (`Field::NAME`).
    const NAME: &'static str;
    /// Extension degree over GF(2) (`2, 4, or 8`).
    const DEGREE: u32;
    /// Full irreducible polynomial of the underlying polynomial basis.
    const POLY: u128;
    /// Normal-basis seed element in polynomial basis.
    const ELEMENT: u8;
    /// Column table transforming normal coordinates into polynomial coordinates.
    const TO_BASE: [u8; 8];
    /// Column table transforming polynomial coordinates into normal coordinates.
    const FROM_BASE: [u8; 8];
    /// Optional primitive multiplicative generator word (in normal coordinates).
    const GENERATOR: Option<W> = None;
    /// Element `Display` formatting convention.
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    /// Validator-signed 128-bit fingerprint.
    const FINGERPRINT: u128;
}

/// Specification for a Cantor-basis binary field `Cantor<S, W>`.
pub trait BinaryCantorSpec<W: BinaryBasisWord>: Sized + 'static {
    /// Human-readable field display name (`Field::NAME`).
    const NAME: &'static str;
    /// Extension degree over GF(2) (`2, 4, or 8`).
    const DEGREE: u32;
    /// Full irreducible polynomial of the underlying polynomial basis.
    const POLY: u128;
    /// Top Cantor chain seed element in polynomial basis.
    const SEED: u8;
    /// Column table transforming Cantor coordinates into polynomial coordinates.
    const TO_BASE: [u8; 8];
    /// Column table transforming polynomial coordinates into Cantor coordinates.
    const FROM_BASE: [u8; 8];
    /// Optional primitive multiplicative generator word (in Cantor coordinates).
    const GENERATOR: Option<W> = None;
    /// Element `Display` formatting convention.
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    /// Validator-signed 128-bit fingerprint.
    const FINGERPRINT: u128;
}

/// Specification for an extension field `Extension<S, D>` (`D >= 2`).
pub trait ExtensionSpec<const D: usize>: Sized + 'static {
    /// Base field extended by this specification.
    type Base: Field;
    /// Sealed storage strategy ([`ComponentsStorage`] or [`PackedStorage`]).
    type Storage: ExtensionStorage<Self::Base, D>;
    /// Narrowest integer type holding `ORDER - 1`.
    type Int: Integer;
    /// Exact group order `ORDER - 1` (validated to match `ORDER - 1`).
    const GROUP_ORDER: Self::Int;
    /// Human-readable field display name (`Field::NAME`).
    const NAME: &'static str;
    /// Defining monic relation `t^D + c_{D-1} t^{D-1} + ... + c_0`, constant term first,
    /// represented as flattened `u64` words (1 packed word per coeff in binary, `Base::DEGREE * prime_limbs` limbs per coeff in odd char).
    const RELATION_WORDS: &'static [u64];
    /// Exact 2-adicity `trailing_zeros(ORDER - 1)`.
    const TWO_ADICITY: u32;
    /// Optional flattened canonical words of the stated multiplicative generator.
    const GENERATOR_WORDS: Option<&'static [u64]> = None;
    /// Optional flattened canonical words of the stated primitive `2^TWO_ADICITY`-th root.
    const TWO_ADIC_ROOT_WORDS: Option<&'static [u64]> = None;
    /// Element `Display` formatting convention.
    const DISPLAY: DisplayKind = DisplayKind::Standard;
    /// Validator-signed 128-bit fingerprint.
    const FINGERPRINT: u128;
}

/// Carries the compile-time multiplicative generator constant when `HasGenerator` applies.
pub trait GeneratorSpec<F: Field>: Sized + 'static {
    /// Multiplicative generator element of `F`.
    const GENERATOR: Elem<F>;
}

/// Carries the compile-time primitive `2^TWO_ADICITY`-th root when `HasTwoAdicRoot` applies.
pub trait TwoAdicRootSpec<F: Field>: Sized + 'static {
    /// Primitive `2^TWO_ADICITY`-th root of unity of `F`.
    const TWO_ADIC_ROOT: Elem<F>;
}

// ---------------------------------------------------------------------------
// Internal field-family hooks (hidden from downstream consumers)
// ---------------------------------------------------------------------------

/// Internal crate descriptor & metadata accessor on every `Field`.
///
/// Physical layout (`FieldBuffer::BYTES`, `Elem` size/alignment, slice bounds, and all
/// `unsafe` preconditions) derives strictly from library-owned family, word, and storage
/// marker types (`$w`/`$bytes`/`D`); `Field::DEGREE` and `BUFFER_STORAGE_BITS_OPT`
/// (`FieldBuffer::STORAGE_BITS`) carry validated mathematical metadata never relied upon
/// for memory safety.
pub(crate) trait FieldDesc: FieldOps + IntMetaProbe {
    const DESC: Descriptor;
    const IS_BINARY: bool;
    /// Byte length for `FieldBuffer::BYTES`, or `None` for `binary::Gf1`.
    const BUFFER_BYTES_OPT: Option<usize>;
    /// Active value bit count per lane for `FieldBuffer::STORAGE_BITS`, or `None` for `binary::Gf1`.
    const BUFFER_STORAGE_BITS_OPT: Option<u32>;
    /// Decodes one element from a `BUFFER_BYTES_OPT.unwrap()` byte lane.
    fn decode_elem_bytes(bytes: &[u8]) -> Elem<Self>
    where
        Self: Field;
    /// Encodes one element into a `BUFFER_BYTES_OPT.unwrap()` byte lane.
    fn encode_elem_bytes(bytes: &mut [u8], elem: Elem<Self>)
    where
        Self: Field;
    /// Constructs an element from unpacked coordinate `u64` words.
    fn elem_from_u64_words(words: &[u64]) -> Elem<Self>
    where
        Self: Field;
    /// Encodes an element into unpacked coordinate `u64` words.
    fn elem_to_u64_words(elem: Elem<Self>, out: &mut [u64])
    where
        Self: Field;
}

/// Zero-overhead runtime probe connecting `Int` metadata cleanly without polluting public traits.
pub(crate) trait IntMetaProbe: Sized {
    const INT_BIT_CAPACITY: u32;
    const INT_IS_PRIM: bool;
}

impl<F: Field> IntMetaProbe for F {
    const INT_BIT_CAPACITY: u32 = <F::Int as IntMeta>::BIT_CAPACITY;
    const INT_IS_PRIM: bool = <F::Int as IntMeta>::IS_PRIM;
}

// Unused helper marker to avoid unused-import lints when `BinaryField` is referenced via bounds.
#[allow(dead_code)]
const fn _assert_binary_bound<B: BinaryField>() {}

// ---------------------------------------------------------------------------
// Proc-macro backends & compile-time literal construction hooks (UOW-04)
// ---------------------------------------------------------------------------

pub use fgf_macros::{elem_impl, field_impl};

/// Compile-time type identity assertion used by `fgf::field!` when resolving shipped bases.
#[doc(hidden)]
pub trait SameField<Other> {
    /// Compile-time witness that `Self` and `Other` are identical Rust types.
    const EQ: ();
}

impl<T> SameField<T> for T {
    const EQ: () = ();
}

/// Marker type for leaf field literals (`Prime`, `Gf1`, `Polynomial`, `Normal`, `Cantor`).
#[doc(hidden)]
pub struct LeafMarker;

/// Static AST node passed into `const fn` packed extension literal validation.
#[doc(hidden)]
#[allow(clippy::exhaustive_enums)]
pub enum LitNode<'a> {
    /// Bare `0` scalar shorthand (canonical zero at any extension level).
    Zero,
    /// Non-zero or explicitly signed scalar integer literal.
    Scalar {
        /// Little-endian unsigned `u64` limbs.
        limbs: &'a [u64],
        /// Whether a unary `-` sign preceded the literal.
        negative: bool,
    },
    /// Bracketed component list `[e_0, ..., e_{D-1}]`.
    Ext(&'a [LitNode<'a>]),
}

/// Associates a `Field` with its compile-time literal builder marker and validity witness.
#[doc(hidden)]
pub trait FieldLit: Field {
    /// Disjoint marker choosing leaf vs extension storage literal builders.
    type Marker;
    /// Forces `Validate::<Self>::OK` even for bare zero literals.
    const CHECK_VALID: ();
}

/// Maps an `Extension<S, D>` field to its immediate base field `S::Base` for `elem!` type checking.
#[doc(hidden)]
pub trait ExtLitBase: Field {
    /// Base field extended by `Self`.
    type LitBase: Field;
}

impl<S: PrimeSpec<Uint<L>>, const L: usize> FieldLit
    for crate::field::prime_family::Prime<S, Uint<L>>
{
    type Marker = LeafMarker;
    const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
}

impl FieldLit for crate::field::binary_family::Gf1 {
    type Marker = LeafMarker;
    const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
}

impl<S: BinaryNormalSpec<u8>> FieldLit for crate::field::binary_family::Normal<S, u8> {
    type Marker = LeafMarker;
    const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
}

impl<S: BinaryCantorSpec<u8>> FieldLit for crate::field::binary_family::Cantor<S, u8> {
    type Marker = LeafMarker;
    const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
}

impl<S: ExtensionSpec<D>, const D: usize> FieldLit
    for crate::field::extension_family::Extension<S, D>
{
    type Marker = S::Storage;
    const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
}

impl<S: ExtensionSpec<D>, const D: usize> ExtLitBase
    for crate::field::extension_family::Extension<S, D>
{
    type LitBase = S::Base;
}

/// Compile-time element literal builder indexed by `(Field, StorageMarker)` for `fgf::elem!`.
#[doc(hidden)]
pub struct ElemLitBuilder<F, M>(PhantomData<(F, M)>);

macro_rules! impl_prime_prim_lit_builder {
    ($w:ty) => {
        impl<S: PrimeSpec<$w>> FieldLit for crate::field::prime_family::Prime<S, $w> {
            type Marker = LeafMarker;
            const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
        }

        impl<S: PrimeSpec<$w>>
            ElemLitBuilder<crate::field::prime_family::Prime<S, $w>, LeafMarker>
        {
            /// Validates and converts an unsigned/signed prime scalar literal in `const`.
            #[must_use]
            #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
            pub const fn scalar(
                limbs: &[u64],
                negative: bool,
            ) -> Elem<crate::field::prime_family::Prime<S, $w>> {
                let () = crate::field::Validate::<crate::field::prime_family::Prime<S, $w>>::OK;
                assert!(limbs.len() <= 1, "prime element literal >= MODULUS");
                let mag = if limbs.is_empty() { 0 } else { limbs[0] };
                assert!(
                    mag < (S::MODULUS as u64),
                    "prime element literal >= MODULUS"
                );
                if negative {
                    assert!(mag != 0, "negated prime literal requires 1 <= k < MODULUS");
                    let Ok(res) =
                        Elem::<crate::field::prime_family::Prime<S, $w>>::const_from_residue(
                            Nat::from_u64(mag),
                        )
                    else {
                        panic!("prime element literal >= MODULUS");
                    };
                    res.neg()
                } else {
                    Elem::<crate::field::prime_family::Prime<S, $w>>::from_raw(mag as $w)
                }
            }
        }
    };
}

impl_prime_prim_lit_builder!(u8);
impl_prime_prim_lit_builder!(u16);
impl_prime_prim_lit_builder!(u32);
impl_prime_prim_lit_builder!(u64);

impl<S: PrimeSpec<Uint<L>>, const L: usize>
    ElemLitBuilder<crate::field::prime_family::Prime<S, Uint<L>>, LeafMarker>
{
    /// Validates and converts a wide Montgomery prime scalar literal in `const`.
    #[must_use]
    pub const fn scalar(
        limbs: &[u64],
        negative: bool,
    ) -> Elem<crate::field::prime_family::Prime<S, Uint<L>>> {
        let () = crate::field::Validate::<crate::field::prime_family::Prime<S, Uint<L>>>::OK;
        if negative {
            assert!(
                !limbs.is_empty(),
                "negated prime literal requires 1 <= k < MODULUS"
            );
        }
        let nat = Nat::from_limbs(limbs);
        let Ok(pos) =
            Elem::<crate::field::prime_family::Prime<S, Uint<L>>>::const_from_residue(nat)
        else {
            panic!("prime element literal >= MODULUS");
        };
        if negative { pos.neg() } else { pos }
    }
}

impl ElemLitBuilder<crate::field::binary_family::Gf1, LeafMarker> {
    /// Validates and constructs a `GF(2)` element literal in `const`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn scalar(limbs: &[u64], negative: bool) -> Elem<crate::field::binary_family::Gf1> {
        assert!(
            !negative,
            "characteristic-2 field does not accept negative literal"
        );
        assert!(limbs.len() <= 1, "GF(2) element literal must be 0 or 1");
        let v = if limbs.is_empty() { 0 } else { limbs[0] };
        assert!(v <= 1, "GF(2) element literal must be 0 or 1");
        Elem::<crate::field::binary_family::Gf1>::from_raw(v as u8)
    }
}

macro_rules! impl_poly_lit_builder {
    ($w:ty) => {
        impl<S: BinaryPolySpec<$w>> FieldLit for crate::field::binary_family::Polynomial<S, $w> {
            type Marker = LeafMarker;
            const CHECK_VALID: () = crate::field::Validate::<Self>::OK;
        }

        impl<S: BinaryPolySpec<$w>>
            ElemLitBuilder<crate::field::binary_family::Polynomial<S, $w>, LeafMarker>
        {
            /// Validates and constructs a polynomial-basis binary element literal in `const`.
            #[must_use]
            pub const fn scalar(
                limbs: &[u64],
                negative: bool,
            ) -> Elem<crate::field::binary_family::Polynomial<S, $w>> {
                let () =
                    crate::field::Validate::<crate::field::binary_family::Polynomial<S, $w>>::OK;
                assert!(
                    !negative,
                    "characteristic-2 field does not accept negative literal"
                );
                let nat = Nat::from_limbs(limbs);
                match Elem::<crate::field::binary_family::Polynomial<S, $w>>::const_from_index(nat)
                {
                    Ok(v) => v,
                    Err(_) => panic!("binary element literal >= 2^DEGREE"),
                }
            }
        }
    };
}

impl_poly_lit_builder!(u8);
impl_poly_lit_builder!(u16);
impl_poly_lit_builder!(u32);
impl_poly_lit_builder!(u64);

impl<S: BinaryNormalSpec<u8>>
    ElemLitBuilder<crate::field::binary_family::Normal<S, u8>, LeafMarker>
{
    /// Validates a polynomial-basis word and converts to normal-basis storage in `const`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn scalar(
        limbs: &[u64],
        negative: bool,
    ) -> Elem<crate::field::binary_family::Normal<S, u8>> {
        let () = crate::field::Validate::<crate::field::binary_family::Normal<S, u8>>::OK;
        assert!(
            !negative,
            "characteristic-2 field does not accept negative literal"
        );
        assert!(limbs.len() <= 1, "normal-basis element literal >= 2^DEGREE");
        let w = if limbs.is_empty() { 0 } else { limbs[0] };
        let mask = low_mask_bits(S::DEGREE);
        assert!(
            (w & !mask) == 0,
            "polynomial-basis literal exceeds 2^DEGREE"
        );
        let mapped = crate::field::binary_family::apply_basis_u8(S::FROM_BASE, w as u8);
        Elem::<crate::field::binary_family::Normal<S, u8>>::from_raw(mapped)
    }
}

impl<S: BinaryCantorSpec<u8>>
    ElemLitBuilder<crate::field::binary_family::Cantor<S, u8>, LeafMarker>
{
    /// Validates a polynomial-basis word and converts to Cantor-basis storage in `const`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn scalar(
        limbs: &[u64],
        negative: bool,
    ) -> Elem<crate::field::binary_family::Cantor<S, u8>> {
        let () = crate::field::Validate::<crate::field::binary_family::Cantor<S, u8>>::OK;
        assert!(
            !negative,
            "characteristic-2 field does not accept negative literal"
        );
        assert!(limbs.len() <= 1, "Cantor-basis element literal >= 2^DEGREE");
        let w = if limbs.is_empty() { 0 } else { limbs[0] };
        let mask = low_mask_bits(S::DEGREE);
        assert!(
            (w & !mask) == 0,
            "polynomial-basis literal exceeds 2^DEGREE"
        );
        let mapped = crate::field::binary_family::apply_basis_u8(S::FROM_BASE, w as u8);
        Elem::<crate::field::binary_family::Cantor<S, u8>>::from_raw(mapped)
    }
}

impl<S: ExtensionSpec<D, Storage = ComponentsStorage>, const D: usize>
    ElemLitBuilder<crate::field::extension_family::Extension<S, D>, ComponentsStorage>
{
    /// Rejects bare nonzero scalars on extensions at compile time.
    #[must_use]
    pub const fn scalar(
        _limbs: &[u64],
        _negative: bool,
    ) -> Elem<crate::field::extension_family::Extension<S, D>> {
        panic!(
            "bare nonzero scalar literal is rejected over extension fields; use component list [...]"
        )
    }

    /// Constructs a component-storage extension element in `const`.
    #[must_use]
    pub const fn ext(
        _tree: &LitNode<'_>,
        elems: [Elem<S::Base>; D],
    ) -> Elem<crate::field::extension_family::Extension<S, D>> {
        let () = crate::field::Validate::<crate::field::extension_family::Extension<S, D>>::OK;
        Elem::<crate::field::extension_family::Extension<S, D>>::const_from_components(elems)
    }
}

#[inline]
#[must_use]
const fn low_mask_bits(deg: u32) -> u64 {
    if deg >= 64 {
        u64::MAX
    } else {
        (1u64 << deg) - 1
    }
}

#[must_use]
#[allow(clippy::cast_possible_truncation)]
const fn pack_lit_node(desc: &Descriptor, node_idx: u8, node: &LitNode<'_>) -> u64 {
    match node {
        LitNode::Zero => 0,
        LitNode::Scalar { limbs, negative } => match desc.nodes[node_idx as usize] {
            DescNode::Gf1 => {
                assert!(
                    !*negative,
                    "characteristic-2 field does not accept negative literal"
                );
                assert!(limbs.len() <= 1, "GF(2) element literal must be 0 or 1");
                let v = if limbs.is_empty() { 0 } else { limbs[0] };
                assert!(v <= 1, "GF(2) element literal must be 0 or 1");
                v
            }
            DescNode::Polynomial { degree, .. } => {
                assert!(
                    !*negative,
                    "characteristic-2 field does not accept negative literal"
                );
                assert!(limbs.len() <= 1, "binary element literal >= 2^DEGREE");
                let v = if limbs.is_empty() { 0 } else { limbs[0] };
                assert!(
                    (v & !low_mask_bits(degree as u32)) == 0,
                    "binary element literal >= 2^DEGREE"
                );
                v
            }
            DescNode::Basis {
                base, from_base, ..
            } => {
                assert!(
                    !*negative,
                    "characteristic-2 field does not accept negative literal"
                );
                let deg = match desc.nodes[base as usize] {
                    DescNode::Polynomial { degree, .. } => degree as u32,
                    _ => panic!("invalid basis descriptor node"),
                };
                assert!(limbs.len() <= 1, "binary basis literal >= 2^DEGREE");
                let v = if limbs.is_empty() { 0 } else { limbs[0] };
                assert!(
                    (v & !low_mask_bits(deg)) == 0,
                    "polynomial-basis literal exceeds 2^DEGREE"
                );
                crate::field::binary_family::apply_basis_u8(from_base, v as u8) as u64
            }
            DescNode::Extension { .. } => {
                panic!(
                    "bare nonzero scalar literal is rejected over extension fields; use component list [...]"
                )
            }
            DescNode::Prime { .. } | DescNode::Unused => {
                panic!("non-binary node inside packed binary literal")
            }
        },
        LitNode::Ext(items) => match desc.nodes[node_idx as usize] {
            DescNode::Extension {
                base,
                relative_degree,
                characteristic_is_two,
                base_degree,
                ..
            } => {
                assert!(
                    characteristic_is_two,
                    "packed literal requires characteristic 2"
                );
                assert!(
                    items.len() == relative_degree as usize,
                    "wrong number of components in extension literal"
                );
                let mut packed = 0u64;
                let mut i = 0usize;
                while i < items.len() {
                    let part = pack_lit_node(desc, base, &items[i]);
                    packed |= part << ((i as u32) * (base_degree as u32));
                    i += 1;
                }
                packed
            }
            _ => panic!("extension component list `[...]` used on non-extension leaf field"),
        },
    }
}

macro_rules! impl_packed_ext_lit_builder {
    ($w:ty, $ctor:ident) => {
        impl<S: ExtensionSpec<D, Storage = PackedStorage<$w>>, const D: usize>
            ElemLitBuilder<crate::field::extension_family::Extension<S, D>, PackedStorage<$w>>
        where
            S::Base: BinaryField,
        {
            /// Rejects bare nonzero scalars on extensions at compile time.
            #[must_use]
            pub const fn scalar(
                _limbs: &[u64],
                _negative: bool,
            ) -> Elem<crate::field::extension_family::Extension<S, D>> {
                panic!("bare nonzero scalar literal is rejected over extension fields; use component list [...]")
            }

            /// Validates and packs a binary extension element literal in `const`.
            #[must_use]
            #[allow(clippy::cast_possible_truncation)]
            pub const fn ext(
                tree: &LitNode<'_>,
                _elems: [Elem<S::Base>; D],
            ) -> Elem<crate::field::extension_family::Extension<S, D>> {
                let () = crate::field::Validate::<crate::field::extension_family::Extension<S, D>>::OK;
                let desc = &<crate::field::extension_family::Extension<S, D> as FieldDesc>::DESC;
                let raw = pack_lit_node(desc, desc.root, tree);
                Elem::<crate::field::extension_family::Extension<S, D>>::$ctor(raw as $w)
            }
        }
    };
}

impl_packed_ext_lit_builder!(u8, const_from_packed_u8);
impl_packed_ext_lit_builder!(u16, const_from_packed_u16);
impl_packed_ext_lit_builder!(u32, const_from_packed_u32);
impl_packed_ext_lit_builder!(u64, const_from_packed_u64);

/// Compile-time and runtime literal construction support for `elem!`.
pub trait ElemLiteral: Field {
    /// Additive identity element.
    const ZERO_LIT: Elem<Self>;
    /// Multiplicative identity element.
    const ONE_LIT: Elem<Self>;
    /// Whether this field has characteristic 2.
    const IS_BINARY_LIT: bool;
    /// Constructs an element from prime/packed little-endian `u64` limbs and optional sign.
    fn from_signed_limbs(limbs: &[u64], negative: bool) -> Elem<Self>;
}

#[cfg(test)]
mod tests {
    use core::hint::black_box;

    use super::*;
    use crate::binary::{Aes8, FanPaar8, Gf1, Rijndael16, Rijndael32, Rijndael64};
    use crate::extension::QuadMersenne31;
    use crate::field::FieldElem;
    use crate::prime::{Goldilocks, Mersenne31};

    crate::field! {
        P8 = prime(11, generator = 2);
        P16 = prime(257, generator = 3);
        P128 = prime(
            0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FF61,
            probable_prime = true,
        );
        Poly5 = binary(0x25);
        Poly12 = binary(0x1053);
        Poly24 = binary(0x100_001B);
        Poly64 = binary(0x1_0000_0000_0000_001b);
        Norm8 = binary(0x11B, basis = normal(0x20));
        Cant8 = binary(0x11B, basis = cantor(0x20));
        OverNorm = extension(Norm8, [0x20, 0x01], storage = packed);
        Gf1Pack5 = extension(Gf1, [1, 0, 1, 0, 0], storage = packed);
        Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0], storage = components);
        AesComp16 = extension(Aes8, [0x20, 0x01], storage = components);
    }

    #[test]
    fn hash_mixer_and_leaf_fingerprints_execute_at_runtime() {
        let s0 = hash_init(black_box(TAG_PRIME));
        let s1 = hash_mix_u64(black_box(s0), black_box(0x1234_5678));
        let s2 = hash_mix_u128(
            black_box(s1),
            black_box(0x0102_0304_0506_0708_1112_1314_1516_1718),
        );
        let s3 = hash_mix_u64_slice(black_box(s2), black_box(&[]));
        let s4 = hash_mix_u64_slice(black_box(s3), black_box(&[10, 20, 30]));
        let b0 = hash_mix_bytes(black_box(s4), black_box(b""));
        let b3 = hash_mix_bytes(black_box(b0), black_box(b"abc"));
        let b8 = hash_mix_bytes(black_box(b3), black_box(b"12345678"));
        let b13 = hash_mix_bytes(black_box(b8), black_box(b"1234567890123"));
        let fp = hash_finish(black_box(b13));
        assert_ne!(fp, 0);

        let opt0 = mix_opt_u64_slice(s0, TAG_GENERATOR, black_box(None));
        let opt1 = mix_opt_u64_slice(s0, TAG_GENERATOR, black_box(Some(&[7, 9])));
        assert_ne!(hash_finish(opt0), hash_finish(opt1));
        assert_ne!(fingerprint_gf1(black_box(b"GF(2)")), 0);

        let fp_p_none = fingerprint_prime(
            black_box(b"P11"),
            black_box(&[11]),
            8,
            1,
            PrimePresentationTag::Residue,
            0x45D1_745D_1745_D175,
            black_box(&[4]),
            black_box(&[5]),
            1,
            black_box(None),
            black_box(None),
        );
        let fp_p_some = fingerprint_prime(
            black_box(b"M31"),
            black_box(&[0x7FFF_FFFF]),
            32,
            1,
            PrimePresentationTag::MersenneFold,
            0x8000_0001,
            black_box(&[2]),
            black_box(&[4]),
            1,
            black_box(Some(&[7])),
            black_box(Some(&[0x7FFF_FFFE])),
        );
        let fp_g = fingerprint_prime(
            black_box(b"GL"),
            black_box(&[0xFFFF_FFFF_0000_0001]),
            64,
            1,
            PrimePresentationTag::GoldilocksFold,
            1,
            black_box(&[1]),
            black_box(&[1]),
            32,
            black_box(Some(&[7])),
            black_box(None),
        );
        assert_ne!(fp_p_none, fp_p_some);
        assert_ne!(fp_p_some, fp_g);
    }

    #[test]
    fn binary_and_extension_fingerprints_execute_at_runtime() {
        let poly_none = fingerprint_binary_poly(black_box(b"A"), 8, 0x11B, 8, black_box(None));
        let poly_some = fingerprint_binary_poly(black_box(b"A"), 8, 0x11B, 8, black_box(Some(3)));
        assert_ne!(poly_none, poly_some);

        let DescNode::Basis {
            to_base: norm_to,
            from_base: norm_from,
            ..
        } = Norm8::DESC.nodes[Norm8::DESC.root as usize]
        else {
            unreachable!();
        };
        let DescNode::Basis {
            to_base: cant_to,
            from_base: cant_from,
            ..
        } = Cant8::DESC.nodes[Cant8::DESC.root as usize]
        else {
            unreachable!();
        };
        let norm_none = fingerprint_binary_normal(
            black_box(b"N"),
            8,
            0x11B,
            0x20,
            &norm_to,
            &norm_from,
            black_box(None),
        );
        let norm_some = fingerprint_binary_normal(
            black_box(b"N"),
            8,
            0x11B,
            0x20,
            &norm_to,
            &norm_from,
            black_box(Some(3)),
        );
        assert_ne!(norm_none, norm_some);

        let cant_none = fingerprint_binary_cantor(
            black_box(b"C"),
            8,
            0x11B,
            0x20,
            &cant_to,
            &cant_from,
            black_box(None),
        );
        let cant_some = fingerprint_binary_cantor(
            black_box(b"C"),
            8,
            0x11B,
            0x20,
            &cant_to,
            &cant_from,
            black_box(Some(3)),
        );
        assert_ne!(cant_none, cant_some);

        let fp_ext_pack = fingerprint_extension(
            black_box(b"R16"),
            black_box(&Rijndael16::DESC),
            2,
            16,
            StorageKind::Packed,
            16,
            0,
            black_box(Some(&[0x0108])),
            black_box(None),
        );
        let fp_ext_comp = fingerprint_extension(
            black_box(b"QM31"),
            black_box(&QuadMersenne31::DESC),
            2,
            2,
            StorageKind::Components,
            0,
            32,
            black_box(Some(&[1, 12])),
            black_box(Some(&[2, 3])),
        );
        assert_ne!(fp_ext_pack, fp_ext_comp);
    }

    #[test]
    fn descriptor_leaf_constructors_and_queries() {
        let d_gf1 = Descriptor::gf1();
        assert!(d_gf1.is_binary());
        assert_eq!(d_gf1.degree(), 1);
        assert_eq!(d_gf1.element_words(), 1);
        assert_eq!(d_gf1.characteristic().0[0], 2);

        let desc_p8 = Descriptor::prime(black_box(&[11]), 8, 1, PrimePresentationTag::Residue);
        let desc_m31 = Descriptor::prime(
            black_box(&[0x7FFF_FFFF]),
            32,
            1,
            PrimePresentationTag::MersenneFold,
        );
        let desc_gl = Descriptor::prime(
            black_box(&[0xFFFF_FFFF_0000_0001]),
            64,
            1,
            PrimePresentationTag::GoldilocksFold,
        );
        let wide2_desc = Descriptor::prime(
            black_box(&[0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF]),
            128,
            2,
            PrimePresentationTag::Residue,
        );
        let wide4_desc = Descriptor::prime(
            black_box(&[
                0xFFFF_FFFF_FFFF_FFED,
                0xFFFF_FFFF_FFFF_FFFF,
                0xFFFF_FFFF_FFFF_FFFF,
                0x7FFF_FFFF_FFFF_FFFF,
            ]),
            256,
            4,
            PrimePresentationTag::Residue,
        );
        assert!(!desc_p8.is_binary());
        assert_eq!(wide2_desc.element_words(), 2);
        assert_eq!(wide4_desc.characteristic().1, 4);

        let quad_poly = Descriptor::polynomial(black_box(4), black_box(0x13));
        let oct_poly = Descriptor::polynomial(black_box(8), black_box(0x11B));
        let hex_poly = Descriptor::polynomial(black_box(16), black_box(0x1_002B));
        let word_poly = Descriptor::polynomial(black_box(32), black_box(0x1_0000_008D));
        let wide_poly = Descriptor::polynomial(black_box(64), black_box(0x1_0000_0000_0000_001B));
        assert_eq!(wide_poly.degree(), 64);

        for d in [
            &d_gf1,
            &desc_p8,
            &desc_m31,
            &desc_gl,
            &wide2_desc,
            &wide4_desc,
            &quad_poly,
            &oct_poly,
            &hex_poly,
            &word_poly,
            &wide_poly,
        ] {
            let mixed = mix_descriptor(hash_init(TAG_EXTENSION), black_box(d));
            assert_ne!(hash_finish(mixed), 0);
        }
    }

    #[test]
    fn descriptor_basis_unused_and_append_extension_mix() {
        let d_gf1 = Descriptor::gf1();
        let d_m31 = Descriptor::prime(
            black_box(&[0x7FFF_FFFF]),
            32,
            1,
            PrimePresentationTag::MersenneFold,
        );
        let wide2 = Descriptor::prime(
            black_box(&[0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF]),
            128,
            2,
            PrimePresentationTag::Residue,
        );
        let d_poly8 = Descriptor::polynomial(black_box(8), black_box(0x11B));

        let DescNode::Basis {
            to_base: norm_to,
            from_base: norm_from,
            ..
        } = Norm8::DESC.nodes[Norm8::DESC.root as usize]
        else {
            unreachable!();
        };
        let DescNode::Basis {
            to_base: cant_to,
            from_base: cant_from,
            ..
        } = Cant8::DESC.nodes[Cant8::DESC.root as usize]
        else {
            unreachable!();
        };
        let d_norm = Descriptor::basis(
            8,
            0x11B,
            BasisTag::Normal { element: 0x20 },
            norm_to,
            norm_from,
        );
        let d_cant = Descriptor::basis(
            8,
            0x11B,
            BasisTag::Cantor { seed: 0x20 },
            cant_to,
            cant_from,
        );
        assert!(d_norm.is_binary());
        assert_eq!(d_cant.degree(), 8);

        let mut d_unused = Descriptor {
            nodes: [DescNode::Unused; MAX_NODES],
            len: 2,
            root: 0,
        };
        assert!(!d_unused.is_binary());
        assert_eq!(d_unused.degree_at(0), 0);
        assert_eq!(d_unused.characteristic().1, 0);
        d_unused.nodes[0] = DescNode::Gf1;

        let e_gf1_comp = d_gf1.append_extension(5, &[1, 0, 1, 0, 0], StorageKind::Components, 0);
        let e_gf1_pack = d_gf1.append_extension(5, &[1, 0, 1, 0, 0], StorageKind::Packed, 8);
        let e_poly_comp = d_poly8.append_extension(2, &[0x20, 0x01], StorageKind::Components, 0);
        let e_poly_pack = d_poly8.append_extension(2, &[0x20, 0x01], StorageKind::Packed, 16);
        let e_nested = e_poly_pack.append_extension(2, &[0x2000, 1], StorageKind::Packed, 32);
        let e_odd = d_m31.append_extension(2, &[1, 0], StorageKind::Components, 0);
        let e_w2 = wide2.append_extension(2, &[1, 0, 0, 0], StorageKind::Components, 0);
        assert!(e_gf1_comp.is_binary());
        assert_eq!(e_nested.degree(), 32);
        assert_eq!(e_odd.element_words(), 2);
        assert_eq!(e_w2.element_words(), 4);

        for d in [
            &d_unused,
            &d_norm,
            &d_cant,
            &e_gf1_comp,
            &e_gf1_pack,
            &e_poly_comp,
            &e_nested,
            &e_odd,
        ] {
            let mixed = mix_descriptor(hash_init(TAG_EXTENSION), black_box(d));
            assert_ne!(hash_finish(mixed), 0);
        }
    }

    #[test]
    #[should_panic(expected = "maximum descriptor depth")]
    fn append_extension_panics_when_depth_exceeded() {
        let mut d = Descriptor::gf1();
        d.len = 8;
        let _ = d.append_extension(2, &[1, 1], StorageKind::Packed, 8);
    }

    #[test]
    #[should_panic(expected = "relative degree must be >= 2")]
    fn append_extension_panics_on_relative_degree_one() {
        let _ = Descriptor::gf1().append_extension(black_box(1), &[1], StorageKind::Packed, 8);
    }

    #[test]
    #[should_panic(expected = "total degree must be in 1..=64")]
    fn append_extension_panics_above_degree_64() {
        let d = Descriptor::polynomial(64, 0x1_0000_0000_0000_001B);
        let _ = d.append_extension(2, &[1, 1], StorageKind::Packed, 64);
    }

    #[test]
    #[should_panic(expected = "packed storage is only valid for binary extensions")]
    fn append_extension_panics_on_packed_odd() {
        let d = Descriptor::prime(&[11], 8, 1, PrimePresentationTag::Residue);
        let _ = d.append_extension(2, &[1, 0], StorageKind::Packed, 8);
    }

    #[test]
    #[should_panic(expected = "packed storage width does not match")]
    fn append_extension_panics_on_wrong_packed_width() {
        let _ = Descriptor::gf1().append_extension(2, &[1, 1], StorageKind::Packed, 16);
    }

    #[test]
    #[should_panic(expected = "exceeds 4096-bit capacity")]
    fn append_extension_panics_on_order_overflow() {
        let d = Descriptor::prime(&[1, 0, 0, 0, 0x10], 320, 5, PrimePresentationTag::Residue);
        let coeffs = [0u64; 80];
        let _ = d.append_extension(16, &coeffs, StorageKind::Components, 0);
    }

    #[test]
    fn limb_helpers_cover_all_branches() {
        assert_eq!(narrowest_packed_width(black_box(2)), 8);
        assert_eq!(narrowest_packed_width(black_box(8)), 8);
        assert_eq!(narrowest_packed_width(black_box(9)), 16);
        assert_eq!(narrowest_packed_width(black_box(16)), 16);
        assert_eq!(narrowest_packed_width(black_box(17)), 32);
        assert_eq!(narrowest_packed_width(black_box(32)), 32);
        assert_eq!(narrowest_packed_width(black_box(33)), 64);
        assert_eq!(narrowest_packed_width(black_box(64)), 64);

        assert_eq!(norm_len(black_box(&[])), 0);
        assert_eq!(norm_len(black_box(&[0, 0])), 0);
        assert_eq!(norm_len(black_box(&[1, 0, 0])), 1);
        assert_eq!(norm_len(black_box(&[1, 2])), 2);

        assert_eq!(
            limb_cmp(black_box(&[1]), black_box(&[1, 1])),
            Ordering::Less
        );
        assert_eq!(
            limb_cmp(black_box(&[1, 1]), black_box(&[1])),
            Ordering::Greater
        );
        assert_eq!(
            limb_cmp(black_box(&[1, 2]), black_box(&[1, 3])),
            Ordering::Less
        );
        assert_eq!(
            limb_cmp(black_box(&[1, 3]), black_box(&[1, 2])),
            Ordering::Greater
        );
        assert_eq!(
            limb_cmp(black_box(&[1, 2]), black_box(&[1, 2, 0])),
            Ordering::Equal
        );

        assert_eq!(limb_bit_len(black_box(&[0])), 0);
        assert_eq!(limb_bit_len(black_box(&[0x10])), 5);
        assert_eq!(limb_bit_len(black_box(&[0, 1])), 65);

        assert_eq!(limb_trailing_zeros(black_box(&[0, 0])), 0);
        assert_eq!(limb_trailing_zeros(black_box(&[8, 0])), 3);
        assert_eq!(limb_trailing_zeros(black_box(&[0, 8])), 67);

        let mut sub_out = [0u64; 2];
        limb_sub_one(black_box(&[0, 1]), &mut sub_out);
        assert_eq!(sub_out, [u64::MAX, 0]);
    }

    #[test]
    fn power_mul_nat_and_width_const_helpers_cover_all_branches() {
        let mut pow_out = [0u64; 8];
        assert!(compute_power_limbs(
            black_box(&[3]),
            black_box(1),
            &mut pow_out
        ));
        assert_eq!(pow_out[0], 3);
        assert!(compute_power_limbs(
            black_box(&[3]),
            black_box(2),
            &mut pow_out
        ));
        assert_eq!(pow_out[0], 9);
        assert!(compute_power_limbs(
            black_box(&[0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF]),
            black_box(3),
            &mut pow_out,
        ));
        let mut tiny_out = [0u64; 1];
        assert!(!compute_power_limbs(
            black_box(&[1, 1]),
            black_box(2),
            &mut tiny_out
        ));
        assert!(!compute_power_limbs(
            black_box(&[1u64 << 30]),
            black_box(3),
            &mut tiny_out,
        ));
        assert!(!compute_power_limbs(
            black_box(&[1u64 << 40]),
            black_box(3),
            &mut tiny_out,
        ));
        assert!(!compute_power_limbs(
            black_box(&[1u64 << 40]),
            black_box(2),
            &mut tiny_out,
        ));

        let mut mul_out = [0u64; 2];
        assert!(limb_mul_checked(
            black_box(&[]),
            black_box(&[5]),
            &mut mul_out
        ));
        assert!(limb_mul_checked(
            black_box(&[5]),
            black_box(&[]),
            &mut mul_out
        ));
        assert!(limb_mul_checked(
            black_box(&[1, 1]),
            black_box(&[2]),
            &mut mul_out
        ));
        assert_eq!(mul_out, [2, 2]);
        assert!(!limb_mul_checked(
            black_box(&[0, 1]),
            black_box(&[0, 1]),
            &mut mul_out
        ));
        assert!(!limb_mul_checked(
            black_box(&[u64::MAX]),
            black_box(&[u64::MAX]),
            &mut tiny_out
        ));

        let nat1 = Nat::from_u64(5);
        let nat2 = Nat::from_limbs(&[5, 2]);
        assert_eq!(
            nat_cmp_limbs(black_box(&nat1), black_box(&[5, 1])),
            Ordering::Less
        );
        assert_eq!(
            nat_cmp_limbs(black_box(&nat2), black_box(&[5])),
            Ordering::Greater
        );
        assert_eq!(
            nat_cmp_limbs(black_box(&nat2), black_box(&[5, 3])),
            Ordering::Less
        );
        assert_eq!(
            nat_cmp_limbs(black_box(&nat2), black_box(&[5, 1])),
            Ordering::Greater
        );
        assert_eq!(
            nat_cmp_limbs(black_box(&nat2), black_box(&[5, 2, 0])),
            Ordering::Equal
        );
    }

    #[test]
    fn width_const_helpers_cover_all_branches() {
        assert_eq!(narrowest_int_bit_capacity(black_box(0)), 8);
        assert_eq!(narrowest_int_bit_capacity(black_box(8)), 8);
        assert_eq!(narrowest_int_bit_capacity(black_box(9)), 16);
        assert_eq!(narrowest_int_bit_capacity(black_box(16)), 16);
        assert_eq!(narrowest_int_bit_capacity(black_box(17)), 32);
        assert_eq!(narrowest_int_bit_capacity(black_box(32)), 32);
        assert_eq!(narrowest_int_bit_capacity(black_box(33)), 64);
        assert_eq!(narrowest_int_bit_capacity(black_box(64)), 64);
        assert_eq!(narrowest_int_bit_capacity(black_box(65)), 128);
        assert_eq!(narrowest_int_bit_capacity(black_box(129)), 192);

        assert_eq!(<u8 as IntMeta>::BIT_CAPACITY, 8);
        assert!(black_box(<u8 as IntMeta>::IS_PRIM));
        assert_eq!(<Uint<2> as IntMeta>::BIT_CAPACITY, 128);
        assert!(!black_box(<Uint<2> as IntMeta>::IS_PRIM));
        assert_eq!(low_mask_bits(black_box(5)), 0x1F);
        assert_eq!(low_mask_bits(black_box(64)), u64::MAX);
    }

    #[test]
    #[should_panic(expected = "limb_sub_one underflow")]
    fn limb_sub_one_panics_on_zero() {
        let mut out = [0u64; 1];
        limb_sub_one(black_box(&[0]), &mut out);
    }

    #[test]
    fn leaf_elem_lit_builder_executes_at_runtime() {
        assert_eq!(
            ElemLitBuilder::<P8, LeafMarker>::scalar(black_box(&[]), black_box(false)),
            Elem::<P8>::ZERO
        );
        assert_eq!(
            ElemLitBuilder::<P8, LeafMarker>::scalar(black_box(&[3]), black_box(true)),
            Elem::<P8>::from_raw(8)
        );
        assert_eq!(
            ElemLitBuilder::<P16, LeafMarker>::scalar(black_box(&[5]), black_box(true)),
            Elem::<P16>::from_raw(252)
        );
        assert_eq!(
            ElemLitBuilder::<Mersenne31, LeafMarker>::scalar(black_box(&[5]), black_box(false)),
            Elem::<Mersenne31>::from_raw(5)
        );
        assert_eq!(
            ElemLitBuilder::<Goldilocks, LeafMarker>::scalar(black_box(&[5]), black_box(true)),
            -Elem::<Goldilocks>::from_raw(5)
        );
        assert_eq!(
            ElemLitBuilder::<P128, LeafMarker>::scalar(black_box(&[]), black_box(false)),
            Elem::<P128>::ZERO
        );
        assert_eq!(
            ElemLitBuilder::<P128, LeafMarker>::scalar(black_box(&[7, 1]), black_box(false)),
            Elem::<P128>::from_raw(Uint::from_limbs([7, 1]))
        );
        assert_eq!(
            ElemLitBuilder::<P128, LeafMarker>::scalar(black_box(&[7, 1]), black_box(true)),
            -Elem::<P128>::from_raw(Uint::from_limbs([7, 1]))
        );

        assert_eq!(
            ElemLitBuilder::<Gf1, LeafMarker>::scalar(black_box(&[]), black_box(false)),
            Elem::<Gf1>::ZERO
        );
        assert_eq!(
            ElemLitBuilder::<Gf1, LeafMarker>::scalar(black_box(&[1]), black_box(false)),
            Elem::<Gf1>::ONE
        );
        assert_eq!(
            ElemLitBuilder::<Poly5, LeafMarker>::scalar(black_box(&[0x15]), black_box(false)),
            Elem::<Poly5>::from_raw(0x15)
        );
        assert_eq!(
            ElemLitBuilder::<Poly12, LeafMarker>::scalar(black_box(&[0x123]), black_box(false)),
            Elem::<Poly12>::from_raw(0x123)
        );
        assert_eq!(
            ElemLitBuilder::<Poly24, LeafMarker>::scalar(black_box(&[0x12_3456]), black_box(false)),
            Elem::<Poly24>::from_raw(0x12_3456)
        );
        assert_eq!(
            ElemLitBuilder::<Poly64, LeafMarker>::scalar(
                black_box(&[0x1234_5678_9abc_def0]),
                black_box(false)
            ),
            Elem::<Poly64>::from_raw(0x1234_5678_9abc_def0)
        );
        assert_eq!(
            ElemLitBuilder::<Norm8, LeafMarker>::scalar(black_box(&[]), black_box(false)),
            Elem::<Norm8>::ZERO
        );
        assert_eq!(
            ElemLitBuilder::<Norm8, LeafMarker>::scalar(black_box(&[1]), black_box(false)),
            Elem::<Norm8>::ONE
        );
        assert_eq!(
            ElemLitBuilder::<Cant8, LeafMarker>::scalar(black_box(&[]), black_box(false)),
            Elem::<Cant8>::ZERO
        );
        assert_eq!(
            ElemLitBuilder::<Cant8, LeafMarker>::scalar(black_box(&[1]), black_box(false)),
            Elem::<Cant8>::ONE
        );
    }

    #[test]
    fn components_ext_lit_builder_executes_at_runtime() {
        let qm_ext = ElemLitBuilder::<QuadMersenne31, ComponentsStorage>::ext(
            black_box(&LitNode::Zero),
            [
                Elem::<Mersenne31>::from_raw(1),
                Elem::<Mersenne31>::from_raw(2),
            ],
        );
        assert_eq!(qm_ext, Elem::<QuadMersenne31>::from_raw([1, 2]));

        let c5_ext = ElemLitBuilder::<Gf1Comp5, ComponentsStorage>::ext(
            black_box(&LitNode::Zero),
            [Elem::<Gf1>::ONE; 5],
        );
        assert_eq!(c5_ext, Elem::<Gf1Comp5>::from_raw([1; 5]));

        let ac_ext = ElemLitBuilder::<AesComp16, ComponentsStorage>::ext(
            black_box(&LitNode::Zero),
            [Elem::<Aes8>::from_raw(3), Elem::<Aes8>::from_raw(4)],
        );
        assert_eq!(ac_ext, Elem::<AesComp16>::from_raw([3, 4]));
    }

    #[test]
    fn packed_ext_lit_builder_and_pack_lit_node_execute_at_runtime() {
        let fp8_tree = LitNode::Ext(&[
            LitNode::Ext(&[
                LitNode::Ext(&[
                    LitNode::Zero,
                    LitNode::Scalar {
                        limbs: &[1],
                        negative: false,
                    },
                ]),
                LitNode::Zero,
            ]),
            LitNode::Zero,
        ]);
        let fp8_ext = ElemLitBuilder::<FanPaar8, PackedStorage<u8>>::ext(
            black_box(&fp8_tree),
            [<Elem<crate::binary::FanPaar4> as FieldElem>::ZERO; 2],
        );
        assert_eq!(fp8_ext.to_raw(), 0x02);

        let r16_tree = LitNode::Ext(&[
            LitNode::Scalar {
                limbs: &[0x20],
                negative: false,
            },
            LitNode::Scalar {
                limbs: &[0x01],
                negative: false,
            },
        ]);
        let r16_ext = ElemLitBuilder::<Rijndael16, PackedStorage<u16>>::ext(
            black_box(&r16_tree),
            [<Elem<Aes8> as FieldElem>::ZERO; 2],
        );
        assert_eq!(r16_ext.to_raw(), 0x0120);

        let r32_tree = LitNode::Ext(&[
            LitNode::Ext(&[
                LitNode::Scalar {
                    limbs: &[0x01],
                    negative: false,
                },
                LitNode::Zero,
            ]),
            LitNode::Ext(&[
                LitNode::Zero,
                LitNode::Scalar {
                    limbs: &[0x02],
                    negative: false,
                },
            ]),
        ]);
        let r32_ext = ElemLitBuilder::<Rijndael32, PackedStorage<u32>>::ext(
            black_box(&r32_tree),
            [Elem::ZERO; 2],
        );
        assert_eq!(r32_ext.to_raw(), 0x0200_0001);

        let r64_tree = LitNode::Ext(&[r32_tree, LitNode::Zero]);
        let r64_ext = ElemLitBuilder::<Rijndael64, PackedStorage<u64>>::ext(
            black_box(&r64_tree),
            [Elem::ZERO; 2],
        );
        assert_eq!(r64_ext.to_raw(), 0x0000_0000_0200_0001);

        let on_tree = LitNode::Ext(&[
            LitNode::Scalar {
                limbs: &[1],
                negative: false,
            },
            LitNode::Scalar {
                limbs: &[],
                negative: false,
            },
        ]);
        let on_ext = ElemLitBuilder::<OverNorm, PackedStorage<u16>>::ext(
            black_box(&on_tree),
            [<Elem<Norm8> as FieldElem>::ZERO; 2],
        );
        assert_eq!(on_ext.to_raw(), 0x00FF);

        let gp5_tree = LitNode::Ext(&[
            LitNode::Scalar {
                limbs: &[1],
                negative: false,
            },
            LitNode::Scalar {
                limbs: &[],
                negative: false,
            },
            LitNode::Zero,
            LitNode::Zero,
            LitNode::Scalar {
                limbs: &[1],
                negative: false,
            },
        ]);
        let gp5_ext = ElemLitBuilder::<Gf1Pack5, PackedStorage<u8>>::ext(
            black_box(&gp5_tree),
            [<Elem<Gf1> as FieldElem>::ZERO; 5],
        );
        assert_eq!(gp5_ext.to_raw(), 0b10001);
    }

    #[test]
    #[should_panic(expected = "bare nonzero scalar literal is rejected")]
    fn components_ext_scalar_panics() {
        let _ = ElemLitBuilder::<QuadMersenne31, ComponentsStorage>::scalar(&[1], false);
    }

    #[test]
    #[should_panic(expected = "bare nonzero scalar literal is rejected")]
    fn packed_ext_scalar_panics() {
        let _ = ElemLitBuilder::<Rijndael16, PackedStorage<u16>>::scalar(&[1], false);
    }

    #[test]
    #[should_panic(expected = "not strictly less than prime characteristic")]
    fn append_extension_panics_on_odd_coeff_ge_char() {
        let d = Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentationTag::MersenneFold);
        let _ = d.append_extension(2, &[0x7FFF_FFFF, 0], StorageKind::Components, 0);
    }

    #[test]
    #[should_panic(expected = "prime element literal >= MODULUS")]
    fn leaf_builder_panics_on_out_of_range_prim_prime() {
        let _ = ElemLitBuilder::<P8, LeafMarker>::scalar(black_box(&[11]), false);
    }

    #[test]
    #[should_panic(expected = "prime element literal >= MODULUS")]
    fn leaf_builder_panics_on_out_of_range_wide_prime() {
        let _ = ElemLitBuilder::<P128, LeafMarker>::scalar(
            black_box(&[0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF]),
            false,
        );
    }

    #[test]
    #[should_panic(expected = "binary element literal >= 2^DEGREE")]
    fn leaf_builder_panics_on_out_of_range_poly() {
        let _ = ElemLitBuilder::<Poly5, LeafMarker>::scalar(black_box(&[0x20]), false);
    }

    #[test]
    #[should_panic(expected = "packed literal requires characteristic 2")]
    fn pack_lit_node_rejects_odd_extension() {
        let tree = LitNode::Ext(&[LitNode::Zero, LitNode::Zero]);
        let _ = pack_lit_node(
            black_box(&QuadMersenne31::DESC),
            QuadMersenne31::DESC.root,
            black_box(&tree),
        );
    }

    #[test]
    #[should_panic(expected = "wrong number of components")]
    fn pack_lit_node_rejects_wrong_component_count() {
        let tree = LitNode::Ext(&[LitNode::Zero]);
        let _ = pack_lit_node(
            black_box(&Rijndael16::DESC),
            Rijndael16::DESC.root,
            black_box(&tree),
        );
    }

    #[test]
    #[should_panic(expected = "bare nonzero scalar literal is rejected")]
    fn pack_lit_node_rejects_scalar_for_extension_node() {
        let tree = LitNode::Scalar {
            limbs: &[1],
            negative: false,
        };
        let _ = pack_lit_node(
            black_box(&Rijndael16::DESC),
            Rijndael16::DESC.root,
            black_box(&tree),
        );
    }

    #[test]
    #[should_panic(expected = "extension component list")]
    fn pack_lit_node_rejects_ext_on_leaf_node() {
        let tree = LitNode::Ext(&[LitNode::Zero]);
        let _ = pack_lit_node(black_box(&Aes8::DESC), Aes8::DESC.root, black_box(&tree));
    }

    #[test]
    #[should_panic(expected = "non-binary node inside packed binary literal")]
    fn pack_lit_node_rejects_prime_node() {
        let tree = LitNode::Scalar {
            limbs: &[1],
            negative: false,
        };
        let _ = pack_lit_node(
            black_box(&Mersenne31::DESC),
            Mersenne31::DESC.root,
            black_box(&tree),
        );
    }
}
