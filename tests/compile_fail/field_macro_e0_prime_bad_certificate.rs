// expect: probable_prime = true
fgf::field! {
    pub RejectedProbable = prime(0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, probable_prime = false);
}
