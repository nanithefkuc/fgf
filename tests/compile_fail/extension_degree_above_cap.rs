// expect: exceeds maximum supported degree 64
fgf::field! {
    pub Deg16 = binary(0x1_002b);
    pub Deg80 = extension(Deg16, [1, 0, 0, 0, 0]);
}
