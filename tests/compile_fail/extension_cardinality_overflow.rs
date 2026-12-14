// expect: OrderExceeds4096Bits
fgf::field! {
    pub P255 = prime(
        0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffed,
        probable_prime = true,
    );
    pub Overflow = extension(P255, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
}
