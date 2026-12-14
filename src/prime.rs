//! Odd-prime fields [`Prime`] and the degree-one [`PrimeField`] trait.
//!
//! Odd primes `p >= 3` up to 1024 bits live under [`Prime<S, W>`], where `W`
//! is the narrowest unsigned integer holding `p` (`u8`, `u16`, `u32`, `u64`,
//! or `Uint<L>` with `2 <= L <= 16`). Characteristic `2` uses
//! [`binary::Gf1`](crate::binary::Gf1), which also implements [`PrimeField`].
//!
//! Arithmetic is variable-time and unsuitable for secret data. By library-wide
//! convention, `inv(0) == 0`, `x / 0 == 0`, and `0^0 == 1`.

pub use crate::field::prime_family::{Prime, PrimeField};

crate::field! {
    /// The Mersenne prime field $\mathbb{F}_{2^{31}-1}$ (`GF(2^31 - 1)`), with specialized fold arithmetic.
    pub Mersenne31 = prime(0x7FFF_FFFF, name = "GF(2^31 - 1)", generator = 7);

    /// The Goldilocks prime field $\mathbb{F}_{2^{64}-2^{32}+1}$ (`GF(2^64 - 2^32 + 1)`), with specialized fold arithmetic.
    pub Goldilocks = prime(0xFFFF_FFFF_0000_0001, name = "GF(2^64 - 2^32 + 1)", generator = 7);
}
