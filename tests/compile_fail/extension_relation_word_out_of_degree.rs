// expect-rejection
fgf::field! {
    pub B4 = binary(0x13);
    pub Bad = extension(B4, [0x10, 1]);
}
