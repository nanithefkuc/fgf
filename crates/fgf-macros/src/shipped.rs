//! Metadata and descriptors for `fgf`'s 15 shipped fields.

use fgf_core::descriptor::{Descriptor, PrimePresentation, Storage};

/// Descriptor metadata for one of the 15 shipped fields.
#[derive(Clone, Debug)]
pub(crate) struct ShippedField {
    /// Unqualified public type identifier (`"Mersenne31"`, `"Aes8"`, etc.).
    pub(crate) ident: &'static str,
    /// Public module holding this field (`"prime"`, `"binary"`, or `"extension"`).
    pub(crate) module: &'static str,
    /// Validated `fgf-core` descriptor matching `FieldDesc::DESC`.
    pub(crate) desc: Descriptor,
}

/// Resolves a user base path (`Mersenne31`, `prime::Mersenne31`, `fgf::prime::Mersenne31`, etc.)
/// to a shipped field if it matches one of the 15 shipped fields cleanly.
#[must_use]
pub(crate) fn resolve_shipped_path(path: &syn::Path) -> Option<ShippedField> {
    if path.leading_colon.is_some() {
        return None;
    }
    for seg in &path.segments {
        if !seg.arguments.is_empty() {
            return None;
        }
    }
    let segs: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
    match segs.as_slice() {
        [name] => lookup_shipped_by_name(name),
        [module, name] => {
            let entry = lookup_shipped_by_name(name)?;
            (entry.module == module).then_some(entry)
        }
        [root, module, name] if root == "crate" || root == "fgf" => {
            let entry = lookup_shipped_by_name(name)?;
            (entry.module == module).then_some(entry)
        }
        _ => None,
    }
}

fn lookup_shipped_by_name(name: &str) -> Option<ShippedField> {
    let m31 = Descriptor::prime(&[0x7FFF_FFFF], 32, 1, PrimePresentation::MersenneFold)
        .expect("Mersenne31 descriptor");
    let goldilocks = Descriptor::prime(
        &[0xFFFF_FFFF_0000_0001],
        64,
        1,
        PrimePresentation::GoldilocksFold,
    )
    .expect("Goldilocks descriptor");
    let gf1 = Descriptor::gf1();
    let aes8 = Descriptor::polynomial(8, 0x11B).expect("Aes8 descriptor");
    let rs8 = Descriptor::polynomial(8, 0x11D).expect("Rs8 descriptor");

    let rij16 = aes8
        .append_binary_extension_words(2, &[0x20, 0x01], Storage::Packed { width: 16 })
        .expect("Rijndael16 descriptor");
    let rij32 = rij16
        .append_binary_extension_words(2, &[0x2000, 0x0001], Storage::Packed { width: 32 })
        .expect("Rijndael32 descriptor");
    let rij64 = rij32
        .append_binary_extension_words(
            2,
            &[0x2000_0000, 0x0000_0001],
            Storage::Packed { width: 64 },
        )
        .expect("Rijndael64 descriptor");

    let fp2 = gf1
        .append_binary_extension_words(2, &[1, 1], Storage::Packed { width: 8 })
        .expect("FanPaar2 descriptor");
    let fp4 = fp2
        .append_binary_extension_words(2, &[1, 0x2], Storage::Packed { width: 8 })
        .expect("FanPaar4 descriptor");
    let fp8 = fp4
        .append_binary_extension_words(2, &[1, 0x4], Storage::Packed { width: 8 })
        .expect("FanPaar8 descriptor");
    let fp16 = fp8
        .append_binary_extension_words(2, &[1, 0x10], Storage::Packed { width: 16 })
        .expect("FanPaar16 descriptor");
    let fp32 = fp16
        .append_binary_extension_words(2, &[1, 0x100], Storage::Packed { width: 32 })
        .expect("FanPaar32 descriptor");
    let fp64 = fp32
        .append_binary_extension_words(2, &[1, 0x1_0000], Storage::Packed { width: 64 })
        .expect("FanPaar64 descriptor");

    let qm31 = m31
        .append_extension_flat(2, &[1, 0], Storage::Components)
        .expect("QuadMersenne31 descriptor");

    let (ident, module, desc) = match name {
        "Mersenne31" => ("Mersenne31", "prime", m31),
        "Goldilocks" => ("Goldilocks", "prime", goldilocks),
        "Gf1" => ("Gf1", "binary", gf1),
        "Aes8" => ("Aes8", "binary", aes8),
        "Rs8" => ("Rs8", "binary", rs8),
        "Rijndael16" => ("Rijndael16", "binary", rij16),
        "Rijndael32" => ("Rijndael32", "binary", rij32),
        "Rijndael64" => ("Rijndael64", "binary", rij64),
        "FanPaar2" => ("FanPaar2", "binary", fp2),
        "FanPaar4" => ("FanPaar4", "binary", fp4),
        "FanPaar8" => ("FanPaar8", "binary", fp8),
        "FanPaar16" => ("FanPaar16", "binary", fp16),
        "FanPaar32" => ("FanPaar32", "binary", fp32),
        "FanPaar64" => ("FanPaar64", "binary", fp64),
        "QuadMersenne31" => ("QuadMersenne31", "extension", qm31),
        _ => return None,
    };

    Some(ShippedField {
        ident,
        module,
        desc,
    })
}
