// expect: invalid Cantor basis seed
fgf::field! {
    pub BadCantor = binary(0x11B, basis = cantor(0));
}
