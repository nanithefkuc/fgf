//! Generic extension rows and their independent references in one binary.
//!
//! The split is by role: `rows` holds each field type's own laws,
//! encodings, and packed surface; `reference` holds arithmetic against an
//! independent in-test schoolbook and brute-force reference.

mod reference;
mod rows;

fgf::field! {
    /// Residue base at seven.
    pub Base7 = prime(7);
    /// GF(49) as `t^2 - 3` over `Base7`.
    pub Gf49 = extension(Base7, [4, 0]);
    /// GF(49) full relation `t^2 + t + 3` over `Base7`.
    pub Gf49Full = extension(Base7, [3, 1]);
    /// GF(343) as `t^3 - 2` over `Base7`: the odd cubic Euclid inversion path.
    pub Gf343 = extension(Base7, [5, 0, 0]);
}

/// A deterministic sample generator for larger fields.
struct Sample {
    state: u64,
}

impl Sample {
    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
}
