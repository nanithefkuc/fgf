//! Binary presentation rows and their descriptor tables.
//!
//! The sealed `BinaryRepr`/`BinaryField` capability traits, the flat-basis
//! leaves, and the descriptor and degree-eight log/exp tables they carry.
//! The public surface ships through the crate's `binary` facade; each
//! submodule holds one presentation family's arithmetic and validation
//! bodies.

pub(crate) mod byte;
pub mod cantor;
pub mod description;
pub mod normal;
pub mod poly;
pub(crate) mod small;
pub mod tower;

pub use cantor::Cantor;
pub use normal::Normal;
pub use poly::{AES, Polynomial, RS};

use crate::field::extension::arithmetic::polynomial_leaf_inv;
use description::{BinaryDescription, NodeData, poly_mul_serial};

use crate::field::private::RawArithmetic;

use core::fmt;

use super::finite_field::{FiniteField, FiniteFieldRepr, checked_order};
use super::{Elem, Field, FieldBuffer, PrimeCharacteristic, RangeError, Validate};

pub(crate) mod binary_private {
    use super::description::{BinaryDescription, ByteLogExp};

    pub trait Sealed {}

    /// Per-presentation data the byte-operation dispatch reads.
    pub(crate) trait BinaryReprData<const N: u32>: super::byte::ByteReprData {
        /// The opaque descriptor of this binary presentation.
        const DESCRIPTION: &'static BinaryDescription;
        /// Discrete-logarithm tables, present only for degree-eight strategies.
        const LOG_EXP: Option<&'static ByteLogExp>;
    }

    /// The descriptor of a binary field row's presentation.
    pub(crate) trait BinaryFieldData {
        /// The opaque descriptor of this field's presentation.
        const DESCRIPTION: &'static BinaryDescription;
    }
}

/// A sealed binary representation of GF(2^N).
///
/// The presentation label is the family's [`FiniteFieldRepr::NAME`]; the
/// defining-data proof and the binary descriptor stay crate-private.
#[allow(private_bounds)]
pub trait BinaryRepr<const N: u32>:
    FiniteFieldRepr<2, N> + binary_private::BinaryReprData<N>
{
}

/// A binary field: characteristic two with a canonical coordinate word.
///
/// The descriptor names the presentation; element indices are the coordinate
/// words. Conversions between elements and their presentation indices live
/// on [`FieldElem`](super::FieldElem).
#[allow(private_bounds)]
pub trait BinaryField:
    Field<Characteristic = PrimeCharacteristic<2>>
    + binary_private::Sealed
    + binary_private::BinaryFieldData
{
    /// Returns the unique square root of `value` in this binary field.
    ///
    /// In characteristic two the Frobenius map `x -> x^2` is a field
    /// automorphism, so every element has a unique square root satisfying
    /// `sqrt(x)^2 == x` and `sqrt(0) == 0` (equivalently `x^(2^(N-1))`).
    #[must_use]
    fn sqrt(value: Elem<Self>) -> Elem<Self>;
}

/// Implemented by `FiniteField<2, N, R>` at its exact supported degree.
pub trait BinaryDegree<const N: u32>: BinaryField {}

/// The raw word of the binary degree-one element with ordinary residue
/// `value`: zero for even values, the row identity for odd ones. Shared by
/// the inherent `const` residue constructor and the row hook.
///
/// The macro below emits the shared surface of one binary degree row.
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn residue_row_raw<R: BinaryRepr<1>>(value: u64) -> u8 {
    let () = Validate::<FiniteField<2, 1, R>>::OK;
    if value.is_multiple_of(2) {
        0
    } else {
        // The descriptor identity holds one bit here.
        R::DESCRIPTION.one() as u8
    }
}

/// The ordinary residue of a binary degree-one canonical raw word: zero
/// for the zero word, one for the identity word, `None` otherwise.
/// Shared by the inherent `const` residue readout and the row hook.
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn residue_row_value<R: BinaryRepr<1>>(raw: u8) -> Option<u64> {
    let () = Validate::<FiniteField<2, 1, R>>::OK;
    // The descriptor identity holds one bit here.
    let one = R::DESCRIPTION.one() as u8;
    if raw == 0 {
        Some(0)
    } else if raw == one {
        Some(1)
    } else {
        None
    }
}

/// Emit the prime-subfield row hooks of one binary degree row.
///
/// The degree-one arm shares the inherent `const` residue bodies, so const
/// and runtime contexts build and read exactly the same element. Wider
/// rows keep their identity-word bodies; no inherent residue conversion
/// exists there.
macro_rules! prime_hooks {
    (1) => {
        fn from_prime(value: u64) -> <Self as Field>::Raw {
            let () = Validate::<Self>::OK;
            $crate::field::binary::residue_row_raw::<R>(value % 2)
        }

        fn to_prime(raw: <Self as Field>::Raw) -> Option<u64> {
            let () = Validate::<Self>::OK;
            $crate::field::binary::residue_row_value::<R>(Self::canonical_raw(raw))
        }
    };
    ($n:literal) => {
        fn from_prime(value: u64) -> <Self as Field>::Raw {
            let () = Validate::<Self>::OK;
            // An odd value reduces to the identity, an even one to
            // zero.
            if value % 2 == 0 {
                Self::ZERO_RAW
            } else {
                Self::ONE_RAW
            }
        }

        fn to_prime(raw: <Self as Field>::Raw) -> Option<u64> {
            let () = Validate::<Self>::OK;
            let raw = Self::canonical_raw(raw);
            // The prime subfield holds zero and the identity, and an
            // ordered-basis row's identity word need not be one.
            if raw == Self::ZERO_RAW {
                Some(0)
            } else if raw == Self::ONE_RAW {
                Some(1)
            } else {
                None
            }
        }
    };
}

/// Override typed batch inversion for small binary presentations
/// (`GF(4)`, `GF(8)`, `GF(16)`) and degree-eight binary presentations while
/// leaving all other degrees on the default Montgomery implementation.
macro_rules! batch_invert_hooks {
    (gf8) => {
        fn batch_invert_assign_raw(values: &mut [Elem<Self>], _scratch: &mut [Elem<Self>]) {
            let () = Validate::<Self>::OK;
            crate::kernel::gf8::batch_inv_assign::<R>(values);
        }

        fn batch_invert_into_raw(
            dst: &mut [Elem<Self>],
            src: &[Elem<Self>],
            _scratch: &mut [Elem<Self>],
        ) {
            let () = Validate::<Self>::OK;
            crate::kernel::gf8::batch_inv_into::<R>(dst, src);
        }
    };
    (small2) => {
        fn batch_invert_assign_raw(values: &mut [Elem<Self>], _scratch: &mut [Elem<Self>]) {
            let () = Validate::<Self>::OK;
            let tables = small::SmallTables2::<R>::TABLES;
            for value in values {
                let raw = tables.inv[(value.to_raw() & tables.mask) as usize];
                *value = Elem::<Self>::from_raw(raw);
            }
        }

        fn batch_invert_into_raw(
            dst: &mut [Elem<Self>],
            src: &[Elem<Self>],
            _scratch: &mut [Elem<Self>],
        ) {
            let () = Validate::<Self>::OK;
            let tables = small::SmallTables2::<R>::TABLES;
            for (slot, &value) in dst.iter_mut().zip(src) {
                let raw = tables.inv[(value.to_raw() & tables.mask) as usize];
                *slot = Elem::<Self>::from_raw(raw);
            }
        }
    };
    (small3) => {
        fn batch_invert_assign_raw(values: &mut [Elem<Self>], _scratch: &mut [Elem<Self>]) {
            let () = Validate::<Self>::OK;
            let tables = small::SmallTables3::<R>::TABLES;
            for value in values {
                let raw = tables.inv[(value.to_raw() & tables.mask) as usize];
                *value = Elem::<Self>::from_raw(raw);
            }
        }

        fn batch_invert_into_raw(
            dst: &mut [Elem<Self>],
            src: &[Elem<Self>],
            _scratch: &mut [Elem<Self>],
        ) {
            let () = Validate::<Self>::OK;
            let tables = small::SmallTables3::<R>::TABLES;
            for (slot, &value) in dst.iter_mut().zip(src) {
                let raw = tables.inv[(value.to_raw() & tables.mask) as usize];
                *slot = Elem::<Self>::from_raw(raw);
            }
        }
    };
    (small4) => {
        fn batch_invert_assign_raw(values: &mut [Elem<Self>], _scratch: &mut [Elem<Self>]) {
            let () = Validate::<Self>::OK;
            let tables = small::SmallTables4::<R>::TABLES;
            for value in values {
                let raw = tables.inv[(value.to_raw() & tables.mask) as usize];
                *value = Elem::<Self>::from_raw(raw);
            }
        }

        fn batch_invert_into_raw(
            dst: &mut [Elem<Self>],
            src: &[Elem<Self>],
            _scratch: &mut [Elem<Self>],
        ) {
            let () = Validate::<Self>::OK;
            let tables = small::SmallTables4::<R>::TABLES;
            for (slot, &value) in dst.iter_mut().zip(src) {
                let raw = tables.inv[(value.to_raw() & tables.mask) as usize];
                *slot = Elem::<Self>::from_raw(raw);
            }
        }
    };
    (default) => {};
}

/// Emit the shared surface of one binary degree row.
///
/// `Field`, `BinaryField`, and `BinaryDegree` over every representation,
/// with the concrete raw word and coordinate mask of the row.
macro_rules! degree_row {
    ($n:literal, $raw:ty, $mask:expr) => {
        degree_row!($n, $raw, $mask, default);
    };
    ($n:literal, $raw:ty, $mask:expr, $batch_inv:ident) => {
        impl<R: BinaryRepr<$n>> $crate::field::binary::binary_private::Sealed
            for FiniteField<2, $n, R>
        {
        }
        impl<R: BinaryRepr<$n>> Field for FiniteField<2, $n, R> {
            type Raw = $raw;
            type Characteristic = PrimeCharacteristic<2>;
            const NAME: &'static str = <R as FiniteFieldRepr<2, $n>>::NAME;
            const DEGREE: u32 = $n;
            const ORDER: u128 = checked_order::<2, $n>();
        }

        impl<R: BinaryRepr<$n>> $crate::field::private::RawArithmetic<$raw>
            for FiniteField<2, $n, R>
        {
            // The identity words evaluate the row's validity first and then
            // read row-local data, never the reverse.
            const ZERO_RAW: $raw = {
                let () = <Self as $crate::field::private::RawArithmetic<$raw>>::VALID;
                0
            };
            // The descriptor's identity holds at most `N` bits here.
            #[allow(clippy::cast_possible_truncation)]
            const ONE_RAW: $raw = {
                let () = <Self as $crate::field::private::RawArithmetic<$raw>>::VALID;
                R::DESCRIPTION.one() as $raw
            };
            // Metadata first, then the representation's defining data.
            const VALID: () = {
                checked_order::<2, $n>();
                let () = <R as $crate::field::private::FiniteFieldReprValidation<2, $n>>::VALID;
            };

            #[inline]
            fn canonical_raw(raw: $raw) -> $raw {
                let () = Validate::<Self>::OK;
                raw & $mask
            }

            #[inline]
            fn add_raw(left: $raw, right: $raw) -> $raw {
                let () = Validate::<Self>::OK;
                left ^ right
            }

            #[inline]
            fn sub_raw(left: $raw, right: $raw) -> $raw {
                let () = Validate::<Self>::OK;
                left ^ right
            }

            #[inline]
            fn neg_raw(value: $raw) -> $raw {
                let () = Validate::<Self>::OK;
                value
            }

            #[inline]
            fn mul_raw(left: $raw, right: $raw) -> $raw {
                Elem::<Self>::from_raw(left)
                    .mul(Elem::<Self>::from_raw(right))
                    .to_raw()
            }

            #[inline]
            fn inv_raw(value: $raw) -> $raw {
                Elem::<Self>::from_raw(value).inv().to_raw()
            }

            batch_invert_hooks!($batch_inv);
        }

        impl<R: BinaryRepr<$n>> $crate::field::private::RowAccess for FiniteField<2, $n, R> {
            const DESCRIPTOR: &'static $crate::field::extension::Descriptor =
                R::DESCRIPTION.as_descriptor();
            const BINARY_DESCRIPTION: Option<
                &'static $crate::field::binary::description::BinaryDescription,
            > = Some(R::DESCRIPTION);
            // The row hooks leave the trait's `where Self: Field` clause
            // implicit: every row implements `Field`, and omitting the
            // clause keeps `<Self as Field>::Raw` normalizable in the
            // bodies.
            fn prime_coordinates_into(dst: &mut [u64], raw: <Self as Field>::Raw) {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    dst.len(),
                    $n,
                    "prime coordinate count differs from the field degree"
                );
                // Widening the canonical word to the coordinate word is
                // exact.
                #[allow(clippy::cast_lossless)]
                let word = Self::canonical_raw(raw) as u64;
                let mut i: u32 = 0;
                while i < $n {
                    dst[i as usize] = (word >> i) & 1;
                    i += 1;
                }
            }

            fn from_prime_coordinates(src: &[u64]) -> <Self as Field>::Raw {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    src.len(),
                    $n,
                    "prime coordinate count differs from the field degree"
                );
                let mut word = 0u64;
                let mut i: u32 = 0;
                while i < $n {
                    let coordinate = src[i as usize];
                    assert!(
                        coordinate < 2,
                        "prime coordinate is not below the characteristic"
                    );
                    word |= coordinate << i;
                    i += 1;
                }
                // The occupied bits stop at the degree, which the raw word
                // holds exactly.
                #[allow(clippy::cast_possible_truncation)]
                let raw = word as $raw;
                raw
            }

            prime_hooks!($n);

            fn coordinate_word(raw: <Self as Field>::Raw) -> u64 {
                let () = Validate::<Self>::OK;
                // Widening the canonical word to the coordinate word is
                // exact.
                #[allow(clippy::cast_lossless)]
                let word = Self::canonical_raw(raw) as u64;
                word
            }

            fn from_coordinate_word(word: u64) -> <Self as Field>::Raw {
                let () = Validate::<Self>::OK;
                // Every `u64` word names a coordinate at the binary cap.
                assert!(
                    $n == 64 || word >> $n == 0,
                    "coordinate word holds bits at or above the field degree"
                );
                // The occupied bits stop at the degree, which the raw word
                // holds exactly.
                #[allow(clippy::cast_possible_truncation)]
                let raw = word as $raw;
                Self::canonical_raw(raw)
            }
        }
        impl<R: BinaryRepr<$n>> $crate::field::binary::binary_private::BinaryFieldData
            for FiniteField<2, $n, R>
        {
            const DESCRIPTION: &'static BinaryDescription = R::DESCRIPTION;
        }
        impl<R: BinaryRepr<$n>> BinaryField for FiniteField<2, $n, R> {
            #[inline]
            fn sqrt(value: Elem<Self>) -> Elem<Self> {
                let () = Validate::<Self>::OK;
                value.sqrt()
            }
        }
        impl<R: BinaryRepr<$n>> BinaryDegree<$n> for FiniteField<2, $n, R> {}
    };
}

/// Emit the inherent `const` scalar arithmetic of one small degree row.
///
/// Degree eight multiplies through the representation's log/exp tables;
/// degrees two and four multiply through their promoted
/// [`SmallBinaryTables`](small::SmallBinaryTables); degree one interprets the
/// descriptor directly.
macro_rules! small_row {
    ($n:literal, $mask:expr $(, small: $tables:ident)?) => {
        impl<R: BinaryRepr<$n>> Elem<FiniteField<2, $n, R>> {
            /// Wraps a raw storage word, keeping the low `N` coordinate bits.
            ///
            /// Referencing this constructor evaluates the representation's
            /// validity check, so invalid defining data fails to compile at
            /// the use site.
            #[allow(clippy::let_unit_value)]
            #[allow(clippy::ignored_unit_patterns)]
            #[inline]
            #[must_use]
            pub const fn from_raw(value: u8) -> Self {
                let () = Validate::<FiniteField<2, $n, R>>::OK;
                let () = R::VALID;
                Elem { raw: value & $mask }
            }

            /// Decodes the stable single-byte representation, discarding the
            /// bits at and above the degree like [`Elem::from_raw`].
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; 1]) -> Self {
                Self::from_raw(bytes[0])
            }

            /// Encodes to the stable single-byte representation.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; 1] {
                [self.raw]
            }

            /// Field addition. Identical to subtraction and to bitwise XOR.
            #[inline]
            #[must_use]
            pub const fn add(self, rhs: Self) -> Self {
                Elem {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field subtraction. Identical to [`Elem::add`](Self::add).
            #[inline]
            #[must_use]
            pub const fn sub(self, rhs: Self) -> Self {
                self.add(rhs)
            }

            /// Additive inverse. The identity: `x + x = 0`.
            #[inline]
            #[must_use]
            pub const fn neg(self) -> Self {
                self
            }

            small_row_arith!($n $(, small: $tables)?);

            /// Raises to an unsigned integer power.
            #[must_use]
            pub const fn pow(self, mut exponent: u128) -> Self {
                let mut base = self;
                let mut result = Self::ONE;
                while exponent != 0 {
                    if exponent & 1 != 0 {
                        result = result.mul(base);
                    }
                    base = base.square();
                    exponent >>= 1;
                }
                result
            }

            /// The canonical representative of this element.
            ///
            /// Stored bytes are canonical by construction, so this is the
            /// identity. It exists because every field in the crate answers
            /// the question.
            #[inline]
            #[must_use]
            pub const fn canonical(self) -> Self {
                self
            }

            /// Whether this element is the additive identity.
            #[inline]
            #[must_use]
            pub const fn is_zero(self) -> bool {
                self.raw == 0
            }

            /// Whether this element is the multiplicative identity.
            #[inline]
            #[must_use]
            pub const fn is_one(self) -> bool {
                self.raw == Self::ONE.raw
            }
        }
    };
}

/// Emit `mul`, `square`, `sqrt`, `inv`, and `div` for a small binary row:
/// table-backed for degrees two, three, and four; descriptor/log-exp-backed
/// for degrees one and eight.
macro_rules! small_row_arith {
    ($n:literal, small: $tables:ident) => {
        /// Field multiplication.
        #[inline]
        #[must_use]
        pub const fn mul(self, rhs: Self) -> Self {
            Elem {
                raw: small::$tables::<R>::TABLES.mul[self.raw as usize][rhs.raw as usize],
            }
        }

        /// Squares the element.
        #[inline]
        #[must_use]
        pub const fn square(self) -> Self {
            Elem {
                raw: small::$tables::<R>::TABLES.square[self.raw as usize],
            }
        }

        /// Returns the unique square root of the element.
        ///
        /// In characteristic two squaring is a field automorphism, so every
        /// element has exactly one square root and `sqrt(0) == 0`.
        #[inline]
        #[must_use]
        pub const fn sqrt(self) -> Self {
            let () = Validate::<FiniteField<2, $n, R>>::OK;
            Elem {
                raw: small::$tables::<R>::TABLES.sqrt[self.raw as usize],
            }
        }

        /// Multiplicative inverse. Maps zero to zero by crate convention.
        #[inline]
        #[must_use]
        pub const fn inv(self) -> Self {
            Elem {
                raw: small::$tables::<R>::TABLES.inv[self.raw as usize],
            }
        }

        /// Field division. Returns zero when either operand is zero.
        ///
        /// `x / 0 == 0` is a definition, not an oversight: keeping division
        /// total leaves hot loops branch-free and keeps this callable from
        /// `const` context.
        #[inline]
        #[must_use]
        pub const fn div(self, rhs: Self) -> Self {
            let tables = small::$tables::<R>::TABLES;
            if $n == 2 {
                Elem {
                    raw: tables.div_flat_16[(self.raw | (rhs.raw << 2)) as usize],
                }
            } else {
                Elem {
                    raw: tables.mul[self.raw as usize][tables.inv[rhs.raw as usize] as usize],
                }
            }
        }
    };
    ($n:literal) => {
        /// Field multiplication.
        #[inline]
        #[must_use]
        pub const fn mul(self, rhs: Self) -> Self {
            match R::LOG_EXP {
                Some(tables) => Elem {
                    raw: tables.mul(self.raw, rhs.raw),
                },
                None => {
                    // Descriptor coordinates hold at most eight bits.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
                    let product = R::DESCRIPTION.mul(self.raw as u64, rhs.raw as u64) as u8;
                    Elem { raw: product }
                }
            }
        }

        /// Squares the element.
        #[inline]
        #[must_use]
        pub const fn square(self) -> Self {
            self.mul(self)
        }

        /// Returns the unique square root of the element.
        ///
        /// In characteristic two squaring is a field automorphism, so
        /// every element has exactly one square root and `sqrt(0) == 0`.
        /// Degree eight reads the representation's log/exp tables when
        /// it carries them; every other small row inverts the Frobenius
        /// map by repeated squaring.
        #[inline]
        #[must_use]
        pub const fn sqrt(self) -> Self {
            let () = Validate::<FiniteField<2, $n, R>>::OK;
            match R::LOG_EXP {
                Some(tables) => Elem {
                    raw: tables.sqrt(self.raw),
                },
                None => {
                    let mut root = self;
                    let mut step = 1u32;
                    while step < $n {
                        root = root.square();
                        step += 1;
                    }
                    root
                }
            }
        }

        /// Multiplicative inverse. Maps zero to zero by crate convention.
        #[inline]
        #[must_use]
        pub const fn inv(self) -> Self {
            match R::LOG_EXP {
                Some(tables) => Elem {
                    raw: tables.inv(self.raw),
                },
                None => {
                    // Descriptor coordinates hold at most eight bits.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
                    let inverse = R::DESCRIPTION.inv(self.raw as u64) as u8;
                    Elem { raw: inverse }
                }
            }
        }

        /// Field division. Returns zero when either operand is zero.
        ///
        /// `x / 0 == 0` is a definition, not an oversight: keeping
        /// division total leaves hot loops branch-free and keeps this
        /// callable from `const` context.
        #[inline]
        #[must_use]
        pub const fn div(self, rhs: Self) -> Self {
            if self.raw == 0 || rhs.raw == 0 {
                return Self::ZERO;
            }
            self.mul(rhs.inv())
        }
    };
}

/// Emit the inherent `const` scalar arithmetic of one flat row outside the
/// small-degree set.
///
/// The raw word is the row's little-endian coordinate storage, so a
/// polynomial root multiplies and inverts through the bit-serial reduction
/// directly and an ordered-basis root through its descriptor.
macro_rules! flat_elem {
    ($n:literal, $raw:ty, $bits:literal $(, small: $tables:ident)?) => {
        impl<R: BinaryRepr<$n>> Elem<FiniteField<2, $n, R>> {
            /// The low `N` coordinate bits of the raw word.
            const FLAT_MASK: $raw = <$raw>::MAX >> ($bits - $n);

            /// Wraps a raw storage word, keeping the low `N` coordinate bits.
            ///
            /// Referencing this constructor evaluates the representation's
            /// validity check, so invalid defining data fails to compile at
            /// the use site.
            #[allow(clippy::let_unit_value)]
            #[allow(clippy::ignored_unit_patterns)]
            #[inline]
            #[must_use]
            pub const fn from_raw(value: $raw) -> Self {
                let () = Validate::<FiniteField<2, $n, R>>::OK;
                let () = R::VALID;
                Elem {
                    raw: value & Self::FLAT_MASK,
                }
            }

            /// Decodes the stable little-endian representation, discarding
            /// the bits at and above the degree like [`Elem::from_raw`].
            #[inline]
            #[must_use]
            pub const fn from_bytes(bytes: [u8; $bits / 8]) -> Self {
                Self::from_raw(<$raw>::from_le_bytes(bytes))
            }

            /// Encodes to the stable little-endian representation.
            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; $bits / 8] {
                self.raw.to_le_bytes()
            }

            /// Field addition. Identical to subtraction and to bitwise XOR.
            #[inline]
            #[must_use]
            pub const fn add(self, rhs: Self) -> Self {
                Elem {
                    raw: self.raw ^ rhs.raw,
                }
            }

            /// Field subtraction. Identical to [`Elem::add`](Self::add).
            #[inline]
            #[must_use]
            pub const fn sub(self, rhs: Self) -> Self {
                self.add(rhs)
            }

            /// Additive inverse. The identity: `x + x = 0`.
            #[inline]
            #[must_use]
            pub const fn neg(self) -> Self {
                self
            }

            flat_elem_arith!($n, $raw $(, small: $tables)?);

            /// Raises to an unsigned integer power.
            #[must_use]
            pub const fn pow(self, mut exponent: u128) -> Self {
                let mut base = self;
                let mut result = Self::ONE;
                while exponent != 0 {
                    if exponent & 1 != 0 {
                        result = result.mul(base);
                    }
                    base = base.square();
                    exponent >>= 1;
                }
                result
            }

            /// The canonical representative of this element.
            ///
            /// Stored bytes are canonical by construction, so this is the
            /// identity. It exists because every field in the crate answers
            /// the question.
            #[inline]
            #[must_use]
            pub const fn canonical(self) -> Self {
                self
            }

            /// Whether this element is the additive identity.
            #[inline]
            #[must_use]
            pub const fn is_zero(self) -> bool {
                self.raw == 0
            }

            /// Whether this element is the multiplicative identity.
            #[inline]
            #[must_use]
            pub const fn is_one(self) -> bool {
                self.raw == Self::ONE.raw
            }
        }
    };
}

/// Emit `mul`, `square`, `sqrt`, `inv`, and `div` for a flat binary row:
/// table-backed for degree three, descriptor/serial-backed otherwise.
macro_rules! flat_elem_arith {
    ($n:literal, $raw:ty, small: $tables:ident) => {
        small_row_arith!($n, small: $tables);
    };
    ($n:literal, $raw:ty) => {
        /// Field multiplication.
        #[inline]
        #[must_use]
        pub const fn mul(self, rhs: Self) -> Self {
            match R::DESCRIPTION.root_data() {
                NodeData::Polynomial { full, .. } => {
                    // The reduced product holds fewer than `N` bits.
                    #[allow(clippy::cast_possible_truncation)]
                    let product =
                        poly_mul_serial(full, $n, self.raw as u64, rhs.raw as u64) as $raw;
                    Elem { raw: product }
                }
                _ => {
                    // Descriptor coordinates hold at most `N` bits.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
                    let product = R::DESCRIPTION.mul(self.raw as u64, rhs.raw as u64) as $raw;
                    Elem { raw: product }
                }
            }
        }

        /// Squares the element.
        #[inline]
        #[must_use]
        pub const fn square(self) -> Self {
            self.mul(self)
        }

        /// Returns the unique square root of the element.
        ///
        /// In characteristic two squaring is a field automorphism, so
        /// every element has exactly one square root and `sqrt(0) == 0`.
        /// The Frobenius inverse squares `N - 1` times.
        #[inline]
        #[must_use]
        pub const fn sqrt(self) -> Self {
            let () = Validate::<FiniteField<2, $n, R>>::OK;
            let mut root = self;
            let mut step = 1u32;
            while step < $n {
                root = root.square();
                step += 1;
            }
            root
        }

        /// Multiplicative inverse. Maps zero to zero by crate convention.
        #[inline]
        #[must_use]
        pub const fn inv(self) -> Self {
            match R::DESCRIPTION.root_data() {
                NodeData::Polynomial { full, .. } => {
                    // The Bezout coefficient holds fewer than `N` bits.
                    #[allow(clippy::cast_possible_truncation)]
                    let inverse = polynomial_leaf_inv(full, self.raw as u64) as $raw;
                    Elem { raw: inverse }
                }
                _ => {
                    // Descriptor coordinates hold at most `N` bits.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
                    let inverse = R::DESCRIPTION.inv(self.raw as u64) as $raw;
                    Elem { raw: inverse }
                }
            }
        }

        /// Field division. Returns zero when either operand is zero.
        ///
        /// `x / 0 == 0` is a definition, not an oversight: keeping
        /// division total leaves hot loops branch-free and keeps this
        /// callable from `const` context.
        #[inline]
        #[must_use]
        pub const fn div(self, rhs: Self) -> Self {
            if self.raw == 0 || rhs.raw == 0 {
                return Self::ZERO;
            }
            self.mul(rhs.inv())
        }
    };
}

/// Emit the compact masked byte lanes of one flat row.
///
/// The lane is the little-endian raw word. Decoding masks the bits at and
/// above the degree, so every byte pattern is accepted; encoding emits the
/// canonical zero-padded word.
macro_rules! flat_buffer {
    ($n:literal, $raw:ty, $bits:literal) => {
        impl<R: BinaryRepr<$n>> FieldBuffer for FiniteField<2, $n, R> {
            const BYTES: usize = $bits / 8;
            const STORAGE_BITS: u32 = $bits;

            #[inline]
            fn decode(bytes: &[u8]) -> Elem<Self> {
                let () = Validate::<Self>::OK;
                let bytes: [u8; $bits / 8] = bytes
                    .try_into()
                    .expect("FieldBuffer::decode: bytes has the wrong byte width for this element");
                Elem::<Self>::from_raw(<$raw>::from_le_bytes(bytes))
            }

            #[inline]
            fn encode(bytes: &mut [u8], value: Elem<Self>) {
                let () = Validate::<Self>::OK;
                assert_eq!(
                    bytes.len(),
                    $bits / 8,
                    "FieldBuffer::encode: bytes has the wrong byte width for this element"
                );
                bytes.copy_from_slice(&value.to_bytes());
            }
        }
    };
}

/// Emit the zero-padded hexadecimal display of one flat row outside the
/// small-degree set.
macro_rules! flat_display {
    ($n:literal) => {
        impl<R: BinaryRepr<$n>> fmt::Display for Elem<FiniteField<2, $n, R>> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                let digits: usize = ($n as usize).div_ceil(4);
                write!(formatter, "{:0width$x}", self.raw, width = digits)
            }
        }
    };
}

/// Emit the whole flat surface of one storage width: the shared row hooks,
/// the inherent `const` arithmetic, the byte lanes, and the display form.
macro_rules! flat_rows {
    ($raw:ty, $bits:literal, [$($n:literal),* $(,)?]) => {
        $(
            degree_row!($n, $raw, <$raw>::MAX >> ($bits - $n));
            flat_elem!($n, $raw, $bits);
            flat_buffer!($n, $raw, $bits);
            flat_display!($n);
        )*
    };
}

degree_row!(1, u8, 0x1);
degree_row!(2, u8, 0x3, small2);
degree_row!(4, u8, 0xF, small4);
degree_row!(8, u8, 0xFF, gf8);

small_row!(1, 0x1);
small_row!(2, 0x3, small: SmallTables2);
small_row!(4, 0xF, small: SmallTables4);
small_row!(8, 0xFF);

degree_row!(3, u8, 0x7, small3);
flat_elem!(3, u8, 8, small: SmallTables3);
flat_buffer!(3, u8, 8);
flat_display!(3);

flat_rows!(u8, 8, [5, 6, 7]);
flat_rows!(u16, 16, [9, 10, 11, 12, 13, 14, 15, 16]);
flat_rows!(
    u32,
    32,
    [
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
    ]
);
flat_rows!(
    u64,
    64,
    [
        33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
        56, 57, 58, 59, 60, 61, 62, 63, 64
    ]
);

// Degrees two and four already carry their inherent surface; only their
// masked byte lanes are new.
flat_buffer!(2, u8, 8);
flat_buffer!(4, u8, 8);

impl<R: BinaryRepr<1>> Elem<FiniteField<2, 1, R>> {
    /// The element with ordinary residue `value` modulo two: zero or one.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `value` is two or more.
    #[inline]
    pub const fn from_residue(value: u64) -> Result<Self, RangeError> {
        let () = Validate::<FiniteField<2, 1, R>>::OK;
        let () = R::VALID;
        match super::check_residue(value, 2) {
            Ok(checked) => Ok(Elem {
                raw: residue_row_raw::<R>(checked),
            }),
            Err(error) => Err(error),
        }
    }

    /// The ordinary residue naming this element. Always `Some` at degree
    /// one.
    #[inline]
    #[must_use]
    pub const fn to_residue(self) -> Option<u64> {
        residue_row_value::<R>(self.raw)
    }
}

impl<R: BinaryRepr<8>> FieldBuffer for FiniteField<2, 8, R> {
    const BYTES: usize = 1;
    const STORAGE_BITS: u32 = 8;

    #[inline]
    fn decode(bytes: &[u8]) -> Elem<Self> {
        let () = Validate::<Self>::OK;
        let bytes: [u8; 1] = bytes
            .try_into()
            .expect("FieldBuffer::decode: bytes has the wrong byte width for a GF(2^8) element");
        Elem::<Self>::from_raw(bytes[0])
    }

    #[inline]
    fn encode(bytes: &mut [u8], value: Elem<Self>) {
        let () = Validate::<Self>::OK;
        assert_eq!(
            bytes.len(),
            1,
            "FieldBuffer::encode: bytes has the wrong byte width for a GF(2^8) element"
        );
        bytes.copy_from_slice(&value.to_bytes());
    }
}

impl<R: BinaryRepr<8>> fmt::Display for Elem<FiniteField<2, 8, R>> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:02x}", self.raw)
    }
}

impl<R: BinaryRepr<1>> fmt::Display for Elem<FiniteField<2, 1, R>> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.raw)
    }
}

impl<R: BinaryRepr<2>> fmt::Display for Elem<FiniteField<2, 2, R>> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:01x}", self.raw)
    }
}

impl<R: BinaryRepr<4>> fmt::Display for Elem<FiniteField<2, 4, R>> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:01x}", self.raw)
    }
}
