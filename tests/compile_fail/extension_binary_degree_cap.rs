// expect: exceeds maximum supported degree 64
use fgf::binary::Rijndael16;

fgf::field! {
    pub Deg80 = extension(Rijndael16, [1, 0, 0, 0, 0], storage = packed);
}
