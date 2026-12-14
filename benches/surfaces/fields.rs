//! The registered field presentations and their routing identities.
//!
//! Every panel iterates the same lists: [`for_each_field`] covers the bulk-capable
//! representative presentations for scalar, conversion, and bulk panels;
//! [`for_each_field_small`] covers small presentation-only binary rows. Labels
//! are the exact `field` strings of every record and are frozen across rounds
//! and hosts.

pub use fgf::binary::{
    Aes8 as Gf2p8Aes, FanPaar2 as Gf2p2FanPaar, FanPaar4 as Gf2p4FanPaar, FanPaar8 as Gf2p8FanPaar,
    FanPaar16 as Gf2p16FanPaar, FanPaar32 as Gf2p32FanPaar, FanPaar64 as Gf2p64FanPaar,
    Gf1 as Gf2p1Poly, Rijndael16 as Gf2p16Rijndael, Rijndael32 as Gf2p32Rijndael,
    Rijndael64 as Gf2p64Rijndael, Rs8 as Gf2p8Rs,
};
pub use fgf::extension::QuadMersenne31 as Qm31;
pub use fgf::prime::{Goldilocks as Gld, Mersenne31 as M31};
use fgf::{backend_for, field};

field! {
    // --- small and wide flat polynomial binary rows ------------------------
    pub Gf2p2Poly = binary(7);
    pub Gf2p4Poly = binary(19);
    /// Odd-degree flat binary polynomial `t^5 + t^2 + 1`.
    pub Gf2p5Poly = binary(0x25, name = "GF(2^5)");
    /// Wide degree-64 polynomial row beyond the shipped degree-8 presentations.
    pub Gf2p64Poly = binary(0x1_0000_0000_0000_001B);

    // --- normal and Cantor bases -------------------------------------------
    pub Gf2p2Normal = binary(7, basis = normal(2));
    pub Gf2p4Normal = binary(0x13, basis = normal(8));
    pub Gf2p8Normal = binary(0x11B, basis = normal(0x20));
    pub Gf2p2Cantor = binary(7, basis = cantor(2));
    pub Gf2p4Cantor = binary(0x13, basis = cantor(8));
    pub Gf2p8Cantor = binary(0x11B, basis = cantor(0x20));

    // --- custom binary packed extensions -----------------------------------
    /// Custom packed tower over the RS polynomial: `t^2 + t + 0x21`.
    pub Gf2p16CustomRs = extension(fgf::binary::Rs8, [0x21, 0x01], storage = packed, name = "GF(2^16)/RS custom");
    /// Custom packed tower over the AES polynomial: `t^2 + t + 0x2C`.
    pub Gf2p16CustomRijndael = extension(fgf::binary::Aes8, [0x2C, 0x01], storage = packed, name = "GF(2^16)/AES custom");
    /// Custom packed tower over the shipped normal basis: `t^2 + t + 0x20`.
    pub Gf2p16CustomNormal = extension(Gf2p8Normal, [0x20, 0x01], storage = packed, name = "GF(2^16)/normal custom");
    /// Custom packed tower over the shipped Cantor basis: `t^2 + t + 0x20`.
    pub Gf2p16CustomCantor = extension(Gf2p8Cantor, [0x20, 0x01], storage = packed, name = "GF(2^16)/cantor custom");

    // --- residue primes ----------------------------------------------------
    pub Gf3 = prime(3);
    pub Gf5 = prime(5);
    pub Gf7 = prime(7);
    pub Gf101 = prime(101);
    pub Gf127 = prime(127);
    pub Gf131 = prime(131);
    pub Gf65521 = prime(65_521);
    pub Gf65537 = prime(65_537, generator = 3, two_adic_root = 3);
    pub Gf1e9p7 = prime(1_000_000_007);
    pub GfU32Max = prime(4_294_967_291);
    /// Four-byte prime at the 128-byte butterfly row width.
    pub GfFff00001 = prime(0xFFF0_0001);
    /// Largest `u64` prime.
    pub GfMaxPrime = prime(18_446_744_073_709_551_557);
    pub M31Residue = prime(0x7FFF_FFFF);
    pub GoldilocksResidue = prime(0xFFFF_FFFF_0000_0001);
    /// Wide Montgomery prime backed by `Uint<2>`.
    pub Gf127Bit = prime(0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF, probable_prime = true);

    // --- odd-characteristic and wide prime extensions ----------------------
    /// `t^2 + t + 3` over GF(7).
    pub Gf49 = extension(Gf7, [3, 1], name = "GF(7^2)");
    /// `t^3 + 2t + 1` over GF(5).
    pub Gf125 = extension(Gf5, [1, 2, 0], name = "GF(5^3)");
    /// `t^2 + 1` over GF(3).
    pub Gf9 = extension(Gf3, [1, 0], name = "GF(3^2)");
    /// `t^2 + (1 + u)` over GF(9).
    pub Gf81 = extension(Gf9, [[1, 1], [0, 0]], name = "GF(3^4)");
    /// `t^2 + 7` over Goldilocks.
    pub GoldilocksSquared = extension(fgf::prime::Goldilocks, [7, 0], name = "GF(goldilocks^2)");
    /// `t^2 + 2` over the largest `u64` prime.
    pub MaxPrimeSquared = extension(GfMaxPrime, [2, 0], name = "GF(maxprime^2)");
}

/// The backend name this field's bulk operations resolve to in the running
/// process: each field's own routing, not the process backend.
pub fn backend_name<F: fgf::FieldBuffer>() -> String {
    backend_for::<F>().name().to_string()
}

/// Scalar execution route for arithmetic and presentation-only operations.
pub fn scalar_backend_name() -> String {
    "scalar".to_string()
}

/// Iterate every representative bulk-capable presentation.
#[allow(unused_macros)]
macro_rules! for_each_field {
    ($callback:ident) => {
        $callback!("gf2p8-aes", crate::fields::Gf2p8Aes);
        $callback!("gf2p8-rs", crate::fields::Gf2p8Rs);
        $callback!("gf2p8-normal", crate::fields::Gf2p8Normal);
        $callback!("gf2p8-cantor", crate::fields::Gf2p8Cantor);
        $callback!("gf2p8-fanpaar", crate::fields::Gf2p8FanPaar);
        $callback!("gf2p16-fanpaar", crate::fields::Gf2p16FanPaar);
        $callback!("gf2p32-fanpaar", crate::fields::Gf2p32FanPaar);
        $callback!("gf2p64-fanpaar", crate::fields::Gf2p64FanPaar);
        $callback!("gf2p16-rijndael", crate::fields::Gf2p16Rijndael);
        $callback!("gf2p32-rijndael", crate::fields::Gf2p32Rijndael);
        $callback!("gf2p64-rijndael", crate::fields::Gf2p64Rijndael);
        $callback!("gf2p16-custom-rs", crate::fields::Gf2p16CustomRs);
        $callback!(
            "gf2p16-custom-rijndael",
            crate::fields::Gf2p16CustomRijndael
        );
        $callback!("gf2p16-custom-normal", crate::fields::Gf2p16CustomNormal);
        $callback!("gf2p16-custom-cantor", crate::fields::Gf2p16CustomCantor);
        $callback!("gf101", crate::fields::Gf101);
        $callback!("gf127", crate::fields::Gf127);
        $callback!("gf131", crate::fields::Gf131);
        $callback!("gf65521", crate::fields::Gf65521);
        $callback!("gf65537", crate::fields::Gf65537);
        $callback!("gf1e9p7", crate::fields::Gf1e9p7);
        $callback!("gfu32max", crate::fields::GfU32Max);
        $callback!("gfmaxp", crate::fields::GfMaxPrime);
        $callback!("gf127bit", crate::fields::Gf127Bit);
        $callback!("m31", crate::fields::M31);
        $callback!("m31-residue", crate::fields::M31Residue);
        $callback!("goldilocks", crate::fields::Gld);
        $callback!("goldilocks-residue", crate::fields::GoldilocksResidue);
        $callback!("qm31", crate::fields::Qm31);
        $callback!("gf49", crate::fields::Gf49);
        $callback!("gf125", crate::fields::Gf125);
        $callback!("gf9", crate::fields::Gf9);
        $callback!("gf81", crate::fields::Gf81);
        $callback!("goldilocks-squared", crate::fields::GoldilocksSquared);
        $callback!("maxprime-squared", crate::fields::MaxPrimeSquared);
    };
}
pub(crate) use for_each_field;

/// Iterate presentation-only binary rows at degrees 1..=5 that carry no
/// bulk-kernel route (or report scalar in capability lines).
#[allow(unused_macros)]
macro_rules! for_each_field_small {
    ($callback:ident) => {
        $callback!("gf2p1-poly", crate::fields::Gf2p1Poly);
        $callback!("gf2p2-poly", crate::fields::Gf2p2Poly);
        $callback!("gf2p4-poly", crate::fields::Gf2p4Poly);
        $callback!("gf2p5-poly", crate::fields::Gf2p5Poly);
        $callback!("gf2p2-normal", crate::fields::Gf2p2Normal);
        $callback!("gf2p4-normal", crate::fields::Gf2p4Normal);
        $callback!("gf2p2-cantor", crate::fields::Gf2p2Cantor);
        $callback!("gf2p4-cantor", crate::fields::Gf2p4Cantor);
        $callback!("gf2p2-fanpaar", crate::fields::Gf2p2FanPaar);
        $callback!("gf2p4-fanpaar", crate::fields::Gf2p4FanPaar);
    };
}
pub(crate) use for_each_field_small;

/// Iterate the bulk-kernel subset: every presentation whose packed-lane
/// geometry carries bulk panels, in the same registration order.
#[allow(unused_macros)]
macro_rules! for_each_bulk_field {
    ($callback:ident) => {
        $crate::fields::for_each_field!($callback);
    };
}
pub(crate) use for_each_bulk_field;

/// Iterate the binary bulk-kernel subset: every [`for_each_field`] row the
/// characteristic-two butterfly bound admits, in registration order.
#[allow(unused_macros)]
macro_rules! for_each_binary_bulk_field {
    ($callback:ident) => {
        $callback!("gf2p8-aes", crate::fields::Gf2p8Aes);
        $callback!("gf2p8-rs", crate::fields::Gf2p8Rs);
        $callback!("gf2p8-normal", crate::fields::Gf2p8Normal);
        $callback!("gf2p8-cantor", crate::fields::Gf2p8Cantor);
        $callback!("gf2p8-fanpaar", crate::fields::Gf2p8FanPaar);
        $callback!("gf2p16-fanpaar", crate::fields::Gf2p16FanPaar);
        $callback!("gf2p32-fanpaar", crate::fields::Gf2p32FanPaar);
        $callback!("gf2p64-fanpaar", crate::fields::Gf2p64FanPaar);
        $callback!("gf2p16-rijndael", crate::fields::Gf2p16Rijndael);
        $callback!("gf2p32-rijndael", crate::fields::Gf2p32Rijndael);
        $callback!("gf2p64-rijndael", crate::fields::Gf2p64Rijndael);
        $callback!("gf2p16-custom-rs", crate::fields::Gf2p16CustomRs);
        $callback!(
            "gf2p16-custom-rijndael",
            crate::fields::Gf2p16CustomRijndael
        );
        $callback!("gf2p16-custom-normal", crate::fields::Gf2p16CustomNormal);
        $callback!("gf2p16-custom-cantor", crate::fields::Gf2p16CustomCantor);
    };
}
pub(crate) use for_each_binary_bulk_field;

/// Capability lines: one `FIELD_BACKEND` record per registered field, in
/// registration order, so every run states where each field's routing sits.
pub fn print_field_backends() {
    macro_rules! line {
        ($label:literal, $F:ty) => {
            println!("FIELD_BACKEND\t{}\t{}", $label, backend_name::<$F>());
        };
    }
    for_each_field!(line);
    println!(
        "FIELD_BACKEND\tgfff00001-128\t{}",
        backend_name::<GfFff00001>()
    );
    macro_rules! scalar_line {
        ($label:literal, $F:ty) => {
            println!("FIELD_BACKEND\t{}\tscalar", $label);
        };
    }
    for_each_field_small!(scalar_line);
    println!(
        "FIELD_BACKEND\tgf2p64-poly\t{}",
        backend_name::<Gf2p64Poly>()
    );
    println!("FIELD_BACKEND\tprocess\t{}", fgf::backend().name());
}
