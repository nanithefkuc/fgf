//! Arbitrary-width non-negative integer representation ([`Nat`]).

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};

use zlimb::Uint;

#[derive(Clone, Copy)]
enum Repr<'a> {
    U64(u64),
    U128(u128),
    Limbs(&'a [u64]),
    LeBytes(&'a [u8]),
}

/// Arbitrary-width unsigned natural number without heap allocation.
///
/// `Nat<'a>` wraps an inline `u64`, an inline `u128`, a borrowed little-endian
/// `u64` limb slice, or a borrowed little-endian byte slice. Equality (`Eq`),
/// ordering (`Ord`), hashing (`Hash`), and decimal formatting (`Display`) are
/// strictly numeric and identical across all four representations.
///
/// `From<u64>` is the sole primitive integer `From` implementation, so
/// unsuffixed integer literals passed to generic `impl Into<Nat<'_>>` APIs
/// infer unambiguously as `u64`.
#[derive(Copy, Clone)]
pub struct Nat<'a>(Repr<'a>);

impl Nat<'_> {
    /// Constructs a natural number from a `u64`.
    #[must_use]
    #[inline]
    pub const fn from_u64(value: u64) -> Nat<'static> {
        Nat(Repr::U64(value))
    }

    /// Constructs a natural number from a `u128` without allocation.
    #[must_use]
    #[inline]
    pub const fn from_u128(value: u128) -> Nat<'static> {
        Nat(Repr::U128(value))
    }
}

impl<'a> Nat<'a> {
    /// Constructs a natural number from a little-endian slice of `u64` limbs,
    /// stripping trailing zero limbs.
    #[must_use]
    #[inline]
    pub const fn from_limbs(mut limbs: &'a [u64]) -> Self {
        while let Some((&last, rest)) = limbs.split_last() {
            if last == 0 {
                limbs = rest;
            } else {
                break;
            }
        }
        if limbs.is_empty() {
            Self(Repr::U64(0))
        } else {
            Self(Repr::Limbs(limbs))
        }
    }

    /// Constructs a natural number from an arbitrary-length little-endian byte
    /// slice, stripping trailing zero bytes.
    ///
    /// This constructor is intended as a zero-allocation building block for
    /// caller-driven rejection sampling without depending on `rand`. Passing
    /// uniform random bytes here does **not** perform modular reduction or
    /// unbiased sampling on its own; callers must pair it with range checks and
    /// rejection loops as needed.
    #[must_use]
    #[inline]
    pub const fn from_le_bytes(mut bytes: &'a [u8]) -> Self {
        while let Some((&last, rest)) = bytes.split_last() {
            if last == 0 {
                bytes = rest;
            } else {
                break;
            }
        }
        if bytes.is_empty() {
            Self(Repr::U64(0))
        } else {
            Self(Repr::LeBytes(bytes))
        }
    }

    /// Returns `true` if `self == 0`.
    #[must_use]
    #[inline]
    pub const fn is_zero(&self) -> bool {
        match self.0 {
            Repr::U64(v) => v == 0,
            Repr::U128(v) => v == 0,
            Repr::Limbs(limbs) => limbs.is_empty(),
            Repr::LeBytes(bytes) => bytes.is_empty(),
        }
    }

    /// Returns the number of canonical non-zero little-endian `u64` limbs
    /// needed to represent `self` (`0` when `self == 0`).
    #[must_use]
    #[inline]
    pub const fn limb_len(&self) -> usize {
        match self.0 {
            Repr::U64(v) => {
                if v == 0 {
                    0
                } else {
                    1
                }
            }
            Repr::U128(v) => {
                if v == 0 {
                    0
                } else if (v >> 64) == 0 {
                    1
                } else {
                    2
                }
            }
            Repr::Limbs(limbs) => limbs.len(),
            Repr::LeBytes(bytes) => bytes.len().div_ceil(8),
        }
    }

    /// Returns the `index`-th little-endian 64-bit limb, or `0` if
    /// `index >= self.limb_len()`.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
    pub const fn limb(&self, index: usize) -> u64 {
        match self.0 {
            Repr::U64(v) => {
                if index == 0 {
                    v
                } else {
                    0
                }
            }
            Repr::U128(v) => match index {
                0 => v as u64,
                1 => (v >> 64) as u64,
                _ => 0,
            },
            Repr::Limbs(limbs) => {
                if index < limbs.len() {
                    limbs[index]
                } else {
                    0
                }
            }
            Repr::LeBytes(bytes) => {
                let Some(start) = index.checked_mul(8) else {
                    return 0;
                };
                if start >= bytes.len() {
                    return 0;
                }
                let rem = bytes.len() - start;
                let take = if rem < 8 { rem } else { 8 };
                let mut out = 0u64;
                let mut j = 0;
                while j < take {
                    out |= (bytes[start + j] as u64) << (j * 8);
                    j += 1;
                }
                out
            }
        }
    }

    /// Returns the minimum number of bits required to represent `self` (`0` when `self == 0`).
    ///
    /// # Panics
    /// Panics if the bit length exceeds `u32::MAX`.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn bits(&self) -> u32 {
        let len = self.limb_len();
        if len == 0 {
            return 0;
        }
        let top = self.limb(len - 1);
        let top_bits = u64::BITS - top.leading_zeros();
        let high_words = len - 1;
        assert!(
            high_words <= (u32::MAX as usize),
            "Nat::bits: bit length exceeds u32::MAX"
        );
        let Some(base) = (high_words as u32).checked_mul(64) else {
            panic!("Nat::bits: bit length exceeds u32::MAX");
        };
        let Some(total) = base.checked_add(top_bits) else {
            panic!("Nat::bits: bit length exceeds u32::MAX");
        };
        total
    }

    /// Returns `true` if bit `index` (0-indexed from LSB) is set.
    #[must_use]
    #[inline]
    pub const fn bit(&self, index: u32) -> bool {
        let word = (index / 64) as usize;
        let offset = index % 64;
        ((self.limb(word) >> offset) & 1) != 0
    }

    /// Converts `self` to a `u64` if `self <= u64::MAX`.
    #[must_use]
    #[inline]
    pub const fn to_u64(&self) -> Option<u64> {
        if self.limb_len() <= 1 {
            Some(self.limb(0))
        } else {
            None
        }
    }

    /// Converts `self` to a `u128` if `self <= u128::MAX`.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_lossless)]
    pub const fn to_u128(&self) -> Option<u128> {
        if self.limb_len() <= 2 {
            Some((self.limb(0) as u128) | ((self.limb(1) as u128) << 64))
        } else {
            None
        }
    }

    /// Writes `self` as little-endian 64-bit limbs into `dst`, zero-padding any
    /// remaining high limbs.
    ///
    /// # Panics
    /// Panics if `dst.len() < self.limb_len()`.
    pub fn to_le_limbs_into(&self, dst: &mut [u64]) {
        let len = self.limb_len();
        assert!(
            dst.len() >= len,
            "Nat::to_le_limbs_into: destination length {} is smaller than required limb count {len}",
            dst.len()
        );
        match self.0 {
            Repr::Limbs(limbs) => {
                dst[..len].copy_from_slice(limbs);
            }
            _ => {
                for (i, slot) in dst[..len].iter_mut().enumerate() {
                    *slot = self.limb(i);
                }
            }
        }
        dst[len..].fill(0);
    }
}

impl PartialEq for Nat<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let len = self.limb_len();
        if len != other.limb_len() {
            return false;
        }
        let mut i = 0;
        while i < len {
            if self.limb(i) != other.limb(i) {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Eq for Nat<'_> {}

impl PartialOrd for Nat<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Nat<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let la = self.limb_len();
        let lb = other.limb_len();
        match la.cmp(&lb) {
            Ordering::Equal => {
                let mut i = la;
                while i > 0 {
                    i -= 1;
                    match self.limb(i).cmp(&other.limb(i)) {
                        Ordering::Equal => {}
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }
}

impl Hash for Nat<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let len = self.limb_len();
        len.hash(state);
        let mut i = 0;
        while i < len {
            self.limb(i).hash(state);
            i += 1;
        }
    }
}

impl Default for Nat<'_> {
    #[inline]
    fn default() -> Self {
        Self::from_u64(0)
    }
}

impl From<u64> for Nat<'_> {
    #[inline]
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl<'a, const L: usize> From<&'a Uint<L>> for Nat<'a> {
    #[inline]
    fn from(value: &'a Uint<L>) -> Self {
        const {
            assert!(L >= 2, "Uint<L> requires L >= 2 limbs");
        }
        let _ = Uint::<L>::LIMBS;
        Self::from_limbs(value.as_limbs())
    }
}

/// Largest power of ten fitting in a `u64`: `10^19`.
const DEC_CHUNK_BASE: u64 = 10_000_000_000_000_000_000;

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn div_rem_word_in_place(work: &mut [u64], divisor: u64) -> u64 {
    let d = u128::from(divisor);
    let mut rem = 0u128;
    for slot in work.iter_mut().rev() {
        let cur = (rem << 64) | u128::from(*slot);
        *slot = (cur / d) as u64;
        rem = cur % d;
    }
    rem as u64
}

fn write_decimal_chunks(chunks: &[u64], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let (&msw, rest) = chunks
        .split_last()
        .expect("decimal chunk buffer must be non-empty");
    write!(f, "{msw}")?;
    for &chunk in rest.iter().rev() {
        write!(f, "{chunk:019}")?;
    }
    Ok(())
}

fn fmt_decimal_stack<const CHUNKS: usize>(
    work: &mut [u64],
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let mut active = work.len();
    let mut chunks = [0u64; CHUNKS];
    let mut count = 0usize;
    while active > 0 {
        chunks[count] = div_rem_word_in_place(&mut work[..active], DEC_CHUNK_BASE);
        count += 1;
        while active > 0 && work[active - 1] == 0 {
            active -= 1;
        }
    }
    write_decimal_chunks(&chunks[..count], f)
}

#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
fn fmt_decimal_alloc(work: &mut [u64], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut active = work.len();
    let mut chunks = alloc::vec::Vec::new();
    while active > 0 {
        chunks.push(div_rem_word_in_place(&mut work[..active], DEC_CHUNK_BASE));
        while active > 0 && work[active - 1] == 0 {
            active -= 1;
        }
    }
    write_decimal_chunks(&chunks, f)
}

impl fmt::Display for Nat<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.limb_len();
        if len == 0 {
            return f.write_str("0");
        }
        if len == 1 {
            return write!(f, "{}", self.limb(0));
        }
        if len == 2 {
            let val = u128::from(self.limb(0)) | (u128::from(self.limb(1)) << 64);
            return write!(f, "{val}");
        }
        if len <= 64 {
            // 64 limbs = 4096 bits <= 1234 decimal digits <= 65 base-10^19 chunks.
            let mut work = [0u64; 64];
            self.to_le_limbs_into(&mut work[..len]);
            return fmt_decimal_stack::<68>(&mut work[..len], f);
        }
        #[cfg(feature = "alloc")]
        {
            let mut work = alloc::vec![0u64; len];
            self.to_le_limbs_into(&mut work);
            fmt_decimal_alloc(&mut work, f)
        }
        #[cfg(not(feature = "alloc"))]
        {
            assert!(
                len <= 256,
                "Nat::fmt: values above 256 limbs (16384 bits) require the `alloc` feature"
            );
            // 256 limbs = 16384 bits <= 4933 decimal digits <= 260 base-10^19 chunks.
            let mut work = [0u64; 256];
            self.to_le_limbs_into(&mut work[..len]);
            fmt_decimal_stack::<264>(&mut work[..len], f)
        }
    }
}

impl fmt::Debug for Nat<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Nat({self})")
    }
}
