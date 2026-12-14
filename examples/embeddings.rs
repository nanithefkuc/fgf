//! Canonical inclusions between binary-field presentations.
//!
//! Run with `just example embeddings`, optionally with
//! `--no-default-features`. `Embedding<S, T>` prepares one canonical
//! proper inclusion through the frozen reference ladder, and
//! `Isomorphism<S, T>` names the equal-degree map; construction and
//! application allocate nothing, and repeated application reuses the
//! stored images without rebuilding them. Stored images rebuild a map
//! through `from_images`, and `Compose::then` composes maps by image
//! transport.

#![forbid(unsafe_code)]

use fgf::binary::{Aes8, FanPaar16, Gf1, Rijndael16, Rijndael64, Rs8};
use fgf::maps::{Compose, Embedding, Isomorphism};
use fgf::{Elem, FieldElem, field};

field! {
    Nibble = binary(0x13);
}

fn main() {
    // Below the AES field the ladder inclusions are smallest-raw-root maps,
    // not literal byte relabelling: the indeterminate of x^4 + x + 1 lands
    // on 0x5C inside the AES field.
    let small = Embedding::<Nibble, Aes8>::canonical().expect("ladder covers Nibble -> Aes8");
    let x = Elem::<Nibble>::from_raw(2);
    let image = small.embed(x);
    assert_eq!(image, Elem::<Aes8>::from_raw(0x5C));
    assert!(small.contains(image));
    assert_eq!(small.restrict(image), Some(x));
    assert_eq!(small.restrict(Elem::<Aes8>::from_raw(2)), None);
    println!("GF(16) x embeds into AES as {image}; the literal byte 2 is outside the image.");

    // Equal degree is a change of presentation. The AES-to-Reed-Solomon map
    // is a ring isomorphism: it preserves one and products, and the
    // inverse inverts it.
    let involution = Isomorphism::<Aes8, Rs8>::canonical().expect("ladder covers Aes8 -> Rs8");
    let (a, b) = (Elem::<Aes8>::from_raw(0x53), Elem::<Aes8>::from_raw(0xca));
    assert_eq!(involution.apply(Elem::<Aes8>::ONE), Elem::<Rs8>::ONE);
    assert_eq!(
        involution.apply(a * b),
        involution.apply(a) * involution.apply(b)
    );
    assert_eq!(involution.unapply(involution.apply(a)), a);
    println!(
        "AES {a} * {b} = {} maps to {} in the Reed-Solomon basis.",
        a * b,
        involution.apply(a * b)
    );

    // Above the AES field, inclusions keep the base in the low component.
    // The relative Frobenius, trace, and norm come with the embedding.
    let tower = Embedding::<Aes8, Rijndael16>::canonical()
        .expect("structural inclusion covers Aes8 -> Rijndael16");
    let (lo, hi) = (Elem::<Aes8>::from_raw(0x53), Elem::<Aes8>::from_raw(0xca));
    let z = Elem::<Rijndael16>::from_components([lo, hi]);
    assert_eq!(
        tower.embed(lo),
        Elem::<Rijndael16>::from_components([lo, Elem::<Aes8>::ZERO])
    );
    assert_eq!(
        tower.frobenius(z),
        Elem::<Rijndael16>::from_components([lo + hi, hi])
    );
    assert_eq!(tower.trace(z), hi);
    assert_eq!(
        tower.norm(z),
        lo.square() + lo * hi + Elem::<Aes8>::from_raw(0x20) * hi.square()
    );
    let indeterminate = Elem::<Rijndael16>::from_raw(0x0100);
    assert!(!tower.contains(indeterminate));
    assert_eq!(tower.restrict(indeterminate), None);
    println!(
        "Rijndael16 z={z} has relative trace {hi} and norm {}.",
        tower.norm(z)
    );

    // Cross-basis at equal degree: the Fan-Paar tower through the same
    // ladder. Equal descriptions map identically; different descriptions
    // still compare as fields, not as raw bytes.
    let cross = Isomorphism::<FanPaar16, Rijndael16>::canonical()
        .expect("ladder covers FanPaar16 -> Rijndael16");
    let (p, q) = (
        Elem::<FanPaar16>::from_raw(0x35C2),
        Elem::<FanPaar16>::from_raw(0x1234),
    );
    assert_eq!(cross.unapply(cross.apply(p * q)), p * q);
    assert_ne!(cross.apply(p).to_raw(), p.to_raw());
    println!(
        "Fan-Paar {p} maps to {} in the Rijndael basis.",
        cross.apply(p)
    );

    // Through to degree 64: commuting triangles make the composite the
    // embedding of the composite pair, and the relative Frobenius has the
    // extension order.
    let wide = Embedding::<Rijndael16, Rijndael64>::canonical()
        .expect("structural inclusion covers Rijndael16 -> Rijndael64");
    let lifted = wide.embed(z);
    assert!(wide.contains(lifted));
    assert_eq!(wide.restrict(lifted), Some(z));
    assert_eq!(
        wide.embed(tower.embed(lo)),
        Embedding::<Aes8, Rijndael64>::canonical()
            .unwrap()
            .embed(lo)
    );
    let mut frobenius = lifted;
    for _ in 0..4 {
        frobenius = wide.frobenius(frobenius);
    }
    assert_eq!(frobenius, lifted);
    println!("Rijndael16 z={z} lifts into GF(2^64) as {lifted}; four Frobenius steps return it.");

    // Stored images rebuild the map: from_images accepts to_images's
    // order, and the rebuilt embedding agrees with the original one.
    let rebuilt = Embedding::<Aes8, Rijndael16>::from_images(tower.to_images()).unwrap();
    assert_eq!(rebuilt.embed(lo), tower.embed(lo));

    // Composition chains by image transport: Compose::then(&tower, &wide)
    // is the AES-into-GF(2^64) inclusion, and it commutes with the steps.
    let ladder = Compose::then(&tower, &wide);
    assert_eq!(ladder.embed(lo), wide.embed(tower.embed(lo)));
    assert_eq!(
        ladder.embed(lo),
        Embedding::<Aes8, Rijndael64>::canonical()
            .unwrap()
            .embed(lo)
    );
    println!("tower.then(&wide) composes into one AES-into-GF(2^64) inclusion.");

    // Embedding<Gf1, T> carries the absolute trace and norm.
    let absolute = Embedding::<Gf1, Rijndael16>::canonical().unwrap();
    let mut conjugate_sum = Elem::<Rijndael16>::ZERO;
    let mut power = z;
    for _ in 0..16 {
        conjugate_sum += power;
        power = power.square();
    }
    assert_eq!(absolute.restrict(conjugate_sum), Some(absolute.trace(z)));
    println!(
        "Absolute trace of z is {}.",
        u8::from(absolute.trace(z).is_one())
    );

    // Image sequences that fail validation reject as values: the empty
    // sequence has the wrong count for a one-level source.
    assert!(Embedding::<Aes8, Rijndael16>::from_images(&[]).is_err());
    println!("a wrong-count image sequence rejects with ImageError instead of panicking.");
}
