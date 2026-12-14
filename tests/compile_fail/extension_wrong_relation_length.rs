// expect-rejection
fgf::field! {
    pub P3 = prime(3);
    pub Gf9 = extension(P3, [1, 0]);
    pub BadLen = extension(Gf9, [[1, 0, 1], [0, 1]]);
}
