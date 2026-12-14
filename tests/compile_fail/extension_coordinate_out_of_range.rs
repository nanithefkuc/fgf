// expect-rejection
fgf::field! {
    pub P7 = prime(7);
    pub Bad = extension(P7, [7, 0]);
}
