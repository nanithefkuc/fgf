//! Basis presentations and the isomorphisms between them.
//!
//! Run with `just example basis_maps`, optionally with
//! `--no-default-features`. Normal and Cantor bases re-coordinate the same
//! polynomial fields: the multiplicative one is a field value, so a normal
//! basis stores it in the all-ones word rather than the coordinate word
//! `1`, and residues read the same under every basis while coordinate
//! indices do not. [`Isomorphism`] maps between equal-degree
//! presentations with a total inverse, from the canonical ladder or from
//! caller-supplied generator images. Characteristic two uses the frozen
//! reference ladder as its canonical-image rule; odd characteristic has
//! no canonical map between unrelated presentations, so canonical
//! construction returns `None` and supplied images are validated against
//! the transported relations, with restriction through a proper subfield
//! rejecting elements outside its image.

#![forbid(unsafe_code)]

use fgf::binary::Aes8;
use fgf::extension::ExtensionField;
use fgf::maps::{Compose, Embedding, ImageError, Isomorphism};
use fgf::{Elem, Field, FieldElem, elem, field};

field! {
    NormalAes = binary(0x11B, basis = normal(0x20));
    CantorAes = binary(0x11B, basis = cantor(0x20));
    Gf7 = prime(7);
    /// GF(49) as `t^2 - 3` over GF(7).
    Gf49 = extension(Gf7, [4, 0], name = "GF(49)");
    /// GF(49) as `t^2 + 1` over GF(7): an unrelated presentation of the same
    /// field, since `-1` is a non-residue modulo seven.
    Gf49Alt = extension(Gf7, [1, 0], name = "GF(49), t^2 + 1");
}

fn main() {
    bases();
    binary_maps();
    odd_maps();
}

/// What a basis changes: the coordinate word of one.
fn bases() {
    // A normal basis holds the conjugate `E^(2^i)` in bit `i`, and the
    // conjugates of the basis element sum to the field one: the all-ones
    // word, not word `1`. `elem!(NormalAes, 1)` converts the polynomial
    // coordinate `1` into the normal basis's all-ones word.
    let one = Elem::<NormalAes>::ONE;
    assert_eq!(one, elem!(NormalAes, 1));
    assert_eq!(one.to_raw(), 0xFF);
    assert_eq!(one.to_residue(), Some(1));
    assert_eq!(one.to_index(), 0xFF);
    assert_eq!(Elem::<NormalAes>::from_residue(1).unwrap(), one);
    assert_ne!(Elem::<NormalAes>::from_index(1).unwrap(), one);
    assert_eq!(Elem::<NormalAes>::from_index(1).unwrap().to_raw(), 1);

    // A Cantor chain runs down to the polynomial one, so this basis keeps
    // one in word `1`. Which word holds one is a basis fact; the residue
    // reading is not.
    let cantor_one = Elem::<CantorAes>::ONE;
    assert_eq!(cantor_one, elem!(CantorAes, 1));
    assert_eq!(cantor_one.to_raw(), 1);
    assert_eq!(cantor_one.to_residue(), Some(1));
    assert_eq!(Elem::<CantorAes>::from_residue(1).unwrap(), cantor_one);

    println!(
        "normal one has word {:#x}, cantor one has word {:#x}, both read residue 1",
        one.to_raw(),
        cantor_one.to_raw()
    );
}

/// The canonical isomorphism, its inverse, composition, and supplied
/// images in characteristic two.
fn binary_maps() {
    // The frozen ladder covers the ordered bases: `canonical()` prepares the
    // map.
    let iso = Isomorphism::<NormalAes, Aes8>::canonical()
        .expect("NormalAes -> Aes8 has a canonical ladder map");
    let (g, h) = (elem!(NormalAes, 0x20), Elem::<NormalAes>::from_raw(0x96));

    // `apply` is a field homomorphism and `unapply` its total inverse.
    assert_eq!(iso.apply(g * h), iso.apply(g) * iso.apply(h));
    assert_eq!(iso.unapply(iso.apply(h)), h);
    assert_eq!(iso.apply(Elem::<NormalAes>::ONE), Elem::<Aes8>::ONE);

    // `inverse` swaps the directions; `Compose::then` composes by image transport.
    let back = iso.inverse();
    assert_eq!(back.apply(iso.apply(g)), g);
    let to_cantor = Isomorphism::<Aes8, CantorAes>::canonical()
        .expect("Aes8 -> CantorAes has a canonical ladder map");
    let composed = Compose::then(&iso, &to_cantor);
    assert_eq!(composed.apply(g), to_cantor.apply(iso.apply(g)));
    assert_eq!(composed.inverse().apply(composed.apply(h)), h);

    // Stored images rebuild a map: `from_images` accepts `to_images`'s
    // order and reproduces the canonical map.
    let rebuilt = Isomorphism::<NormalAes, Aes8>::from_images(iso.to_images()).unwrap();
    assert_eq!(rebuilt.apply(g), iso.apply(g));

    // A conjugate of the reference root satisfies the same polynomial, so
    // it fixes a second isomorphism between the same fields.
    let conjugate =
        Isomorphism::<NormalAes, Aes8>::from_images(&[Elem::<Aes8>::from_raw(4)]).unwrap();
    assert_eq!(
        conjugate.apply(g * h),
        conjugate.apply(g) * conjugate.apply(h)
    );
    assert_eq!(conjugate.unapply(conjugate.apply(g)), g);

    println!(
        "normal -> AES -> cantor composed; images rebuild the map; the conjugate root gives a second map"
    );
}

/// Odd characteristic: no canonical map, validated images, rejected
/// restriction.
fn odd_maps() {
    // Unrelated odd-characteristic presentations have no canonical map:
    // `canonical()` returns `None` instead of guessing, so a map comes
    // from caller-supplied images. An equal-degree `Embedding` does not
    // compile at all; only an `Isomorphism` maps between fields of the
    // same degree.
    assert!(Isomorphism::<Gf49Alt, Gf49>::canonical().is_none());

    // In `t^2 = 3`, the element `3t` squares to `2 * 3 = 6 = -1`, so it is
    // a root of the alternative relation `u^2 + 1 = 0` and fixes an
    // isomorphism.
    let root = elem!(Gf49, [0, 3]);
    let mapped = Isomorphism::<Gf49Alt, Gf49>::from_images(&[root]).unwrap();
    let (p, q) = (elem!(Gf49Alt, [2, 5]), elem!(Gf49Alt, [6, 1]));
    assert_eq!(mapped.apply(p * q), mapped.apply(p) * mapped.apply(q));
    assert_eq!(mapped.unapply(mapped.apply(p)), p);

    // Images that fail the transported relation, or the wrong count, are
    // rejected as values: the indeterminate squares to 3, not to -1.
    let t = <Gf49 as ExtensionField<2>>::from_components([Elem::<Gf7>::ZERO, Elem::<Gf7>::ONE]);
    assert!(matches!(
        Isomorphism::<Gf49Alt, Gf49>::from_images(&[t]),
        Err(ImageError::InvalidRelation { .. })
    ));
    assert!(matches!(
        Isomorphism::<Gf49Alt, Gf49>::from_images(&[]),
        Err(ImageError::WrongCount { .. })
    ));

    // Restriction through the prime subfield is total on its image alone:
    // the indeterminate lies outside GF(7).
    let subfield = Embedding::<Gf7, Gf49>::canonical()
        .expect("prime-subfield inclusion always has a canonical map");
    assert_eq!(subfield.restrict(t), None);
    assert_eq!(
        subfield.restrict(subfield.embed(Elem::<Gf7>::from_raw(5))),
        Some(Elem::<Gf7>::from_raw(5))
    );

    println!(
        "{} <- {}: caller image {} validates, the indeterminate and the empty list reject",
        Gf49::NAME,
        Gf49Alt::NAME,
        root
    );
}
