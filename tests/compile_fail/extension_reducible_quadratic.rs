// expect: defining extension polynomial is reducible or invalid
fgf::field! {
    pub P7 = prime(7);
    pub RedQuad = extension(P7, [5, 0]);
}
