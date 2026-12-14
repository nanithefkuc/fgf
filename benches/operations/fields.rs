//! Field presentations covered by the operations benchmark.
//!
//! Labels are frozen across rounds, hosts, and arms. Two labels with the same
//! cardinality remain distinct when their polynomial, basis, tower relation, or
//! storage differ.

pub use fgf::binary::{
    Aes8 as Gf8Aes, FanPaar16 as Gf16FanPaar, FanPaar32, FanPaar64, Rijndael16 as Gf16Rijndael,
    Rijndael32 as Gf32Rijndael, Rijndael64 as Gf64Rijndael, Rs8 as Gf8Rs,
};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{FieldBuffer, backend_for, field};

field! {
    pub ResidueU8 = prime(101);
    /// One-byte residue prime above the `P <= 127` vector cutoff.
    pub ResidueU8High = prime(251);
    pub ResidueU32 = prime(1_000_000_007);
    /// Largest `u64` prime.
    pub ResidueU64 = prime(18_446_744_073_709_551_557);
    /// Wide 127-bit Montgomery prime (`Uint<2>`).
    pub ResidueU128 = prime(0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF, probable_prime = true);
    pub Gf7 = prime(7);
    /// Packed quadratic tower over the Reed-Solomon byte field: `t^2 + 2t + 0x80`.
    pub PackedRs16 = extension(fgf::binary::Rs8, [0x80, 0x02], storage = packed, name = "GF(2^16)/RS packed");
    /// Packed quadratic tower over the AES byte field: `t^2 + t + 0x2C`.
    pub CustomRijndael16 = extension(fgf::binary::Aes8, [0x2C, 0x01], storage = packed, name = "GF(2^16)/AES custom");
    /// GF(49) as `t^2 - 3` over GF(7), one coordinate per component.
    pub ComponentsGf49 = extension(Gf7, [4, 0], name = "GF(7^2)/components");
}

// --- labels -----------------------------------------------------------------

pub const GF8_AES: &str = "gf8-aes";
pub const GF8_RS: &str = "gf8-rs";
pub const GF16_RIJNDAEL: &str = "gf16-rijndael";
pub const GF32_RIJNDAEL: &str = "gf32-rijndael";
pub const GF64_RIJNDAEL: &str = "gf64-rijndael";
pub const FANPAAR16: &str = "fanpaar16";
pub const FANPAAR32: &str = "fanpaar32";
pub const FANPAAR64: &str = "fanpaar64";
pub const RESIDUE_101: &str = "residue-101";
pub const RESIDUE_251: &str = "residue-251";
pub const RESIDUE_1E9P7: &str = "residue-1000000007";
pub const RESIDUE_MAX: &str = "residue-18446744073709551557";
pub const RESIDUE_127BIT: &str = "residue-127bit";
pub const M31: &str = "m31";
pub const GOLDILOCKS: &str = "goldilocks";
pub const QM31: &str = "qm31";
pub const PACKED_RS16: &str = "packed-rs16";
pub const COMPONENTS_GF49: &str = "components-gf49";
pub const CUSTOM_RIJNDAEL16: &str = "custom-rijndael16";
pub const GF2_BITS: &str = "gf2-bits";

// --- families ---------------------------------------------------------------

pub const FAMILY_GF: &str = "gf";
pub const FAMILY_PRIME: &str = "prime";
pub const FAMILY_M31: &str = "m31";
pub const FAMILY_GDL: &str = "gdl";
pub const FAMILY_EXT: &str = "ext";
pub const FAMILY_GF2: &str = "gf2";

/// Backend and compiler-owned element-byte geometry per registered field label.
pub fn print_backends() {
    fn row<F: FieldBuffer>(label: &str) {
        println!("FIELD_BACKEND\t{label}\t{}", backend_for::<F>().name());
        println!("FIELD_ELEMENT_BYTES\t{label}\t{}", F::BYTES);
    }
    row::<Gf8Aes>(GF8_AES);
    row::<Gf8Rs>(GF8_RS);
    row::<Gf16Rijndael>(GF16_RIJNDAEL);
    row::<Gf32Rijndael>(GF32_RIJNDAEL);
    row::<Gf64Rijndael>(GF64_RIJNDAEL);
    row::<Gf16FanPaar>(FANPAAR16);
    row::<FanPaar32>(FANPAAR32);
    row::<FanPaar64>(FANPAAR64);
    row::<ResidueU8>(RESIDUE_101);
    row::<ResidueU8High>(RESIDUE_251);
    row::<ResidueU32>(RESIDUE_1E9P7);
    row::<ResidueU64>(RESIDUE_MAX);
    row::<ResidueU128>(RESIDUE_127BIT);
    row::<Mersenne31>(M31);
    row::<Goldilocks>(GOLDILOCKS);
    row::<QuadMersenne31>(QM31);
    row::<PackedRs16>(PACKED_RS16);
    row::<ComponentsGf49>(COMPONENTS_GF49);
    row::<CustomRijndael16>(CUSTOM_RIJNDAEL16);
    println!("FIELD_BACKEND\t{GF2_BITS}\tscalar");
}
