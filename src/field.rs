//! Field implementation: core type model, traits, families, and central validation.
//!
//! The public type model lives at the crate root and presentations ship
//! through the [`prime`](crate::prime), [`binary`](crate::binary),
//! [`extension`](crate::extension), and [`maps`](crate::maps) facades.
//!
//! Every arithmetic and conversion implementation is **variable-time** and
//! unsuitable for secret cryptographic data.

pub(crate) mod binary_family;
pub(crate) mod dispatch;
pub(crate) mod embedding;
pub(crate) mod extension_family;
pub(crate) mod prime_family;

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::iter::{Product, Sum};
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::__private::{DisplayKind, FieldDesc, Sealed};
use crate::int::{Integer, Nat};
use dispatch::KernelDispatch;

// ---------------------------------------------------------------------------
// Crate-internal arithmetic & validation hooks (sealed behind private traits)
// ---------------------------------------------------------------------------

/// Crate-private seal preventing external crates from invoking internal-only
/// `field!` constructor forms (`__gf1`, `display = bare_binary_hex`).
#[doc(hidden)]
pub const __INTERNAL_MACRO_SEAL: () = ();

mod element_private {
    pub trait Sealed {}
}

/// Crate-internal storage and scalar operations backing [`Field`] and [`Elem`].
///
/// Implementations live exclusively in `fgf`'s family modules (`prime_family`,
/// `binary_family`, `extension_family`).
pub(crate) trait FieldOps:
    Copy + Eq + Ord + Hash + fmt::Debug + Default + Send + Sync + 'static
{
    /// Internal scalar storage representation (`F::Raw`, Montgomery limbs, etc.).
    type Storage: Copy + Send + Sync + 'static;

    /// First-use compile-time validation barrier for this field definition.
    const VALID: ();

    /// Additive identity in internal storage form.
    const ZERO_STORAGE: Self::Storage;

    /// Multiplicative identity in internal storage form.
    const ONE_STORAGE: Self::Storage;

    /// Canonicalizes and encodes a public raw element into internal storage.
    fn from_raw_storage(raw: <Self as Field>::Raw) -> Self::Storage
    where
        Self: Field;

    /// Decodes internal storage back into canonical public raw representation.
    fn to_raw_storage(storage: Self::Storage) -> <Self as Field>::Raw
    where
        Self: Field;

    /// Canonical equality comparison (identical across equivalent representations).
    fn eq_storage(left: &Self::Storage, right: &Self::Storage) -> bool;

    /// Numeric ordering matching `to_index()` (most-significant coordinate first).
    fn cmp_storage(left: &Self::Storage, right: &Self::Storage) -> Ordering;

    /// Canonical hash matching `Eq` and canonical raw value.
    fn hash_storage<H: Hasher>(storage: &Self::Storage, state: &mut H);

    /// Debug formatting helper.
    fn fmt_debug_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result;

    /// Zero-allocation canonical Display formatting helper.
    fn fmt_display_storage(storage: &Self::Storage, f: &mut fmt::Formatter<'_>) -> fmt::Result;

    /// Field addition in internal storage form.
    fn add_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage;

    /// Field subtraction in internal storage form.
    fn sub_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage;

    /// Field additive inverse in internal storage form.
    fn neg_storage(value: Self::Storage) -> Self::Storage;

    /// Field multiplication in internal storage form.
    fn mul_storage(left: Self::Storage, right: Self::Storage) -> Self::Storage;

    /// Field squaring in internal storage form.
    fn square_storage(value: Self::Storage) -> Self::Storage {
        Self::mul_storage(value, value)
    }

    /// Total multiplicative inverse in internal storage form (`inv(0) == 0`).
    fn inv_storage(value: Self::Storage) -> Self::Storage;

    /// Exponentiation by arbitrary unsigned exponent (`0^0 == 1`).
    fn pow_storage(value: Self::Storage, exponent: &Nat<'_>) -> Self::Storage;

    /// Prime-subfield embedding with strict range validation `< CHARACTERISTIC`.
    fn from_residue_nat(value: &Nat<'_>) -> Result<Self::Storage, RangeError>;

    /// Total readout of prime-subfield element as canonical residue, or `None`.
    fn to_residue_u64_or_limbs(storage: Self::Storage, out: &mut [u64]) -> Option<usize>;

    /// Total prime-subfield lift modulo the field characteristic.
    fn from_nat_mod_char_nat(value: &Nat<'_>) -> Self::Storage;

    /// Index-to-element conversion (`0..ORDER`).
    fn from_index_nat(index: &Nat<'_>) -> Result<Self::Storage, RangeError>;

    /// Element-to-index conversion as flattened little-endian `u64` limbs.
    fn to_index_limbs(storage: Self::Storage, out: &mut [u64]) -> usize;

    /// Frobenius endomorphism `x -> x^(p^power)`.
    fn frobenius_storage(storage: Self::Storage, power: u32) -> Self::Storage;

    /// Absolute trace `Tr_{F / F_p}(x)` returned as canonical residue limbs.
    fn trace_limbs(storage: Self::Storage, out: &mut [u64]) -> usize;

    /// Absolute norm `N_{F / F_p}(x)` returned as canonical residue limbs.
    fn norm_limbs(storage: Self::Storage, out: &mut [u64]) -> usize;
}

/// Crate-private carrier for `HasGenerator::GENERATOR`.
pub(crate) trait HasGeneratorRaw: Field {
    /// Validated multiplicative generator constant.
    const GENERATOR_ELEM: Elem<Self>;
}

/// Crate-private carrier for `HasTwoAdicRoot::TWO_ADIC_ROOT`.
pub(crate) trait HasTwoAdicRootRaw: Field {
    /// Validated primitive `2^TWO_ADICITY`-th root of unity.
    const TWO_ADIC_ROOT_ELEM: Elem<Self>;
}

// ---------------------------------------------------------------------------
// Public traits and error type
// ---------------------------------------------------------------------------

/// An integer outside the range accepted by [`FieldElem::from_residue`] or
/// [`FieldElem::from_index`].
///
/// Returned when a value exceeds `< CHARACTERISTIC` (for residues) or `>= ORDER`
/// (for presentation indices). Constructed only inside `fgf`; external pattern
/// matches use `RangeError { .. }`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeError;

impl fmt::Display for RangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("value is outside the field's valid range")
    }
}

impl core::error::Error for RangeError {}

/// A nominal finite field defined over `fgf`'s sealed families.
///
/// Implementations exist exclusively on `fgf`'s nominal family wrappers:
/// [`prime::Prime`](crate::prime::Prime), [`binary::Gf1`](crate::binary::Gf1),
/// [`binary::Polynomial`](crate::binary::Polynomial),
/// [`binary::Normal`](crate::binary::Normal), [`binary::Cantor`](crate::binary::Cantor),
/// and [`extension::Extension`](crate::extension::Extension).
///
/// Arithmetic on [`Elem<F>`] is **variable-time** and unsuitable for secret data.
/// By crate-wide convention, `inv(0) == 0`, `x / 0 == 0`, and `0^0 == 1`.
#[allow(private_bounds)]
pub trait Field:
    Copy
    + Eq
    + Ord
    + Hash
    + fmt::Debug
    + Default
    + Send
    + Sync
    + 'static
    + Sealed
    + FieldOps
    + FieldDesc
{
    /// Canonical raw storage type representing one scalar element (`F::Raw`).
    ///
    /// For wide primes (`Uint<L>`), internal [`Elem<F>`] storage may use an
    /// optimized encoding such as Montgomery form; [`FieldElem::to_raw`] and
    /// [`FieldElem::from_raw`] convert to and from canonical [`Self::Raw`].
    type Raw: Copy + Eq + Ord + Hash + fmt::Debug + Send + Sync + 'static;

    /// Narrowest sealed [`Integer`] capable of holding [`Self::GROUP_ORDER`] and
    /// every valid element index in `0..ORDER`.
    type Int: Integer;

    /// The degree-one prime subfield of `Self`.
    ///
    /// Equal to `Self` for [`prime::PrimeField`](crate::prime::PrimeField) types
    /// and [`binary::Gf1`](crate::binary::Gf1).
    type Prime: crate::prime::PrimeField;

    /// Human-readable field display name.
    const NAME: &'static str;

    /// Prime characteristic of the field as a canonical [`Nat`].
    const CHARACTERISTIC: Nat<'static>;

    /// Total algebraic degree over [`Self::Prime`] (`1..=64`).
    const DEGREE: u32;

    /// Number of elements in the field (`CHARACTERISTIC^DEGREE`).
    const ORDER: Nat<'static>;

    /// Order of the multiplicative group (`ORDER - 1`).
    const GROUP_ORDER: Self::Int;

    /// Largest exponent `s` such that `2^s` divides [`Self::GROUP_ORDER`].
    ///
    /// Always `0` in characteristic two.
    const TWO_ADICITY: u32;
}

/// Central compile-time validation trigger for every field operation.
pub(crate) struct Validate<F>(PhantomData<fn() -> F>);

impl<F: Field> Validate<F> {
    pub(crate) const OK: () = {
        assert!(
            F::DEGREE >= 1 && F::DEGREE <= 64,
            "field degree must be in 1..=64"
        );
        assert!(
            !F::CHARACTERISTIC.is_zero(),
            "field characteristic cannot be zero"
        );
        let () = <F as FieldOps>::VALID;
    };
}

/// Fixed-width little-endian byte representation for bulk [`ops`](crate::ops) buffers.
///
/// Implemented for every field presentation except [`binary::Gf1`](crate::binary::Gf1),
/// whose elements are sub-byte bit-packed through [`crate::ops::bits`].
#[diagnostic::on_unimplemented(note = "GF(2) buffers are bit-packed: use fgf::ops::bits")]
#[allow(private_bounds)]
pub trait FieldBuffer: Field + KernelDispatch {
    /// Width of one element lane in bytes.
    const BYTES: usize;

    /// Active bits carried in each element lane (`<= BYTES * 8`).
    ///
    /// For flat or packed binary fields and bit-packed
    /// [`binary::Gf1`](crate::binary::Gf1) component extensions, unused high
    /// padding bits occupy `STORAGE_BITS..(BYTES * 8)`. For
    /// component-storage [`Extension`](crate::extension::Extension) fields
    /// (`storage = components`) over a `FieldBuffer` base, `STORAGE_BITS == D * Base::STORAGE_BITS`, where each component
    /// occupies `Base::STORAGE_BITS` active bits within its `Base::BYTES`-byte
    /// sub-lane (so interior padding bits can appear inside each component
    /// sub-lane even when `STORAGE_BITS` spans multiple sub-lanes).
    ///
    /// Both [`Self::encode`] and canonical bulk operations zero all padding bits,
    /// while [`Self::decode`] masks them off.
    const STORAGE_BITS: u32;

    /// Decodes and canonicalizes one element from a `Self::BYTES`-byte little-endian slice.
    ///
    /// # Panics
    /// Panics if `bytes.len() != Self::BYTES`.
    #[must_use]
    fn decode(bytes: &[u8]) -> Elem<Self>;

    /// Encodes one element into a canonical `Self::BYTES`-byte little-endian slice.
    ///
    /// Any padding bits (trailing high bits or interior component padding) are
    /// written as zero.
    ///
    /// # Panics
    /// Panics if `bytes.len() != Self::BYTES`.
    fn encode(bytes: &mut [u8], value: Elem<Self>);
}

/// Fields with a declared and verified multiplicative generator.
///
/// Sealed: implemented only when a generator is specified (and checked for full
/// multiplicative order `ORDER - 1`) or inherently known (`binary::Gf1`).
#[allow(private_bounds)]
pub trait HasGenerator: Field + HasGeneratorRaw {}

impl<F: HasGenerator> Elem<F> {
    /// The verified generator of the multiplicative group of `F`.
    pub const GENERATOR: Self = {
        let () = Validate::<F>::OK;
        <F as HasGeneratorRaw>::GENERATOR_ELEM
    };

    /// Computes a primitive `n`-th root of unity if `n >= 1` divides `F::GROUP_ORDER`.
    ///
    /// Returns `None` when `n == 0` or `n` does not divide `ORDER - 1`, `Some(Elem::ONE)`
    /// when `n == 1`, and `Elem::GENERATOR.pow((ORDER - 1) / n)` otherwise.
    #[must_use]
    pub fn root_of_unity(n: u64) -> Option<Self> {
        let () = Validate::<F>::OK;
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some(Self::ONE);
        }
        let (quotient, remainder) = F::GROUP_ORDER.div_rem_word(n);
        if remainder != 0 {
            return None;
        }
        Some(Self::GENERATOR.pow(quotient.as_nat()))
    }
}

/// Fields with a verified primitive `2^TWO_ADICITY`-th root of unity (`TWO_ADICITY >= 1`).
///
/// Sealed: never implemented when `F::TWO_ADICITY == 0` (including all binary fields).
#[allow(private_bounds)]
pub trait HasTwoAdicRoot: Field + HasTwoAdicRootRaw {}

impl<F: HasTwoAdicRoot> Elem<F> {
    /// A primitive `2^TWO_ADICITY`-th root of unity of `F`.
    pub const TWO_ADIC_ROOT: Self = {
        let () = Validate::<F>::OK;
        <F as HasTwoAdicRootRaw>::TWO_ADIC_ROOT_ELEM
    };

    /// Computes a primitive `2^log_n`-th root of unity for `0 <= log_n <= F::TWO_ADICITY`.
    ///
    /// Returns `None` if `log_n > F::TWO_ADICITY`, `Some(Elem::ONE)` if `log_n == 0`,
    /// and `TWO_ADIC_ROOT` squared `F::TWO_ADICITY - log_n` times otherwise.
    #[must_use]
    pub fn two_adic_root(log_n: u32) -> Option<Self> {
        let () = Validate::<F>::OK;
        if log_n > F::TWO_ADICITY {
            return None;
        }
        if log_n == 0 {
            return Some(Self::ONE);
        }
        let mut root = Self::TWO_ADIC_ROOT;
        let mut step = 0;
        let limit = F::TWO_ADICITY - log_n;
        while step < limit {
            root = root.square();
            step += 1;
        }
        Some(root)
    }
}

/// Generic scalar arithmetic and conversions over [`Elem<F>`].
///
/// Sealed: implemented solely for [`Elem<F>`]. Generic callers write standard
/// Rust operators (`+`, `-`, `*`, `/`, unary `-`) alongside this trait's named
/// operations.
///
/// By library-wide convention:
/// - `inv(0) == 0` and `x / 0 == 0` (total multiplicative inverse/division),
/// - `0^0 == 1`,
/// - `Eq`, `Ord`, and `Hash` compare canonical mathematical presentation coordinates
///   (matching [`FieldElem::to_index`], most-significant coordinate first),
///   independent of internal Montgomery or padded representations.
#[allow(private_bounds)]
pub trait FieldElem:
    element_private::Sealed
    + Copy
    + Eq
    + Ord
    + Hash
    + fmt::Debug
    + Default
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Sum
    + Product
{
    /// The field type this element belongs to.
    type Field: Field;

    /// Additive identity (`0`).
    const ZERO: Self;

    /// Multiplicative identity (`1`).
    const ONE: Self;

    /// Converts a public [`Field::Raw`] value into a canonical element.
    ///
    /// Out-of-range residues or excess binary padding bits are canonicalized on
    /// entry.
    #[must_use]
    fn from_raw(raw: <Self::Field as Field>::Raw) -> Self;

    /// Converts this element to its canonical [`Field::Raw`] representation.
    #[must_use]
    fn to_raw(self) -> <Self::Field as Field>::Raw;

    /// Computes `self * self`.
    #[must_use]
    fn square(self) -> Self;

    /// Computes the total multiplicative inverse of `self`.
    ///
    /// By library-wide convention, `inv(0) == 0`, `x / 0 == 0`, and `0^0 == 1`.
    /// Arithmetic is variable-time and unsuitable for secret data.
    #[must_use]
    fn inv(self) -> Self;

    /// Computes `self^exponent`, defining `0^0 == 1`.
    #[must_use]
    fn pow<'a>(self, exponent: impl Into<Nat<'a>>) -> Self;

    /// Returns `true` iff `self == ZERO`.
    #[must_use]
    fn is_zero(self) -> bool;

    /// Returns `true` iff `self == ONE`.
    #[must_use]
    fn is_one(self) -> bool;

    /// Lifts a prime-subfield residue (`value < CHARACTERISTIC`) into the field.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `value >= CHARACTERISTIC`.
    fn from_residue<'a>(value: impl Into<Nat<'a>>) -> Result<Self, RangeError>;

    /// Extracts the prime-subfield residue if `self` lies in the prime subfield.
    ///
    /// Returns `None` when `self` has non-zero extension coordinates.
    #[must_use]
    fn to_residue(self) -> Option<<<Self::Field as Field>::Prime as Field>::Int>;

    /// Reduces an arbitrary natural number modulo `CHARACTERISTIC` and embeds
    /// `(value mod p) * ONE` into `Self::Field`.
    #[must_use]
    fn from_nat_mod_char<'a>(value: impl Into<Nat<'a>>) -> Self;

    /// Decodes a canonical presentation index in `0..ORDER`.
    ///
    /// # Errors
    /// Returns [`RangeError`] when `index >= ORDER`.
    fn from_index<'a>(index: impl Into<Nat<'a>>) -> Result<Self, RangeError>;

    /// Encodes this element into its canonical numeric presentation index `0..ORDER`
    /// (`sum_i coord_i * p^i`, most-significant coordinate most significant).
    #[must_use]
    fn to_index(self) -> <Self::Field as Field>::Int;

    /// Computes the Frobenius endomorphism `self^(p^power)`.
    ///
    /// Equivalent to repeated squaring in characteristic two and identity at degree one.
    #[must_use]
    fn frobenius(self, power: u32) -> Self;

    /// Computes the absolute trace `Tr_{F / F_p}(self) = sum_{i=0}^{DEGREE-1} self^(p^i)`.
    #[must_use]
    fn trace(self) -> Elem<<Self::Field as Field>::Prime>;

    /// Computes the absolute norm `N_{F / F_p}(self) = prod_{i=0}^{DEGREE-1} self^(p^i)`.
    #[must_use]
    fn norm(self) -> Elem<<Self::Field as Field>::Prime>;
}

// ---------------------------------------------------------------------------
// `Elem<F>` element wrapper and standard trait implementations
// ---------------------------------------------------------------------------

/// One element of the finite field `F`.
///
/// The internal storage representation (`raw`) is private and canonicalized by
/// construction; implementations may keep Montgomery or packed forms internally
/// while exposing [`Field::Raw`] through [`FieldElem::from_raw`] / [`FieldElem::to_raw`].
///
/// Arithmetic is **variable-time** and unsuitable for secret data.
#[repr(transparent)]
pub struct Elem<F: Field> {
    pub(crate) raw: <F as FieldOps>::Storage,
}

impl<F: Field> Elem<F> {
    /// Constructs an element directly from already-canonicalized internal storage.
    #[inline]
    pub(crate) const fn from_internal(raw: <F as FieldOps>::Storage) -> Self {
        Self { raw }
    }

    /// Reads internal storage.
    #[inline]
    pub(crate) const fn internal(self) -> <F as FieldOps>::Storage {
        self.raw
    }
}

impl<F: Field> element_private::Sealed for Elem<F> {}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: Field> Clone for Elem<F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Field> Copy for Elem<F> {}

impl<F: Field> Default for Elem<F> {
    #[inline]
    fn default() -> Self {
        <Self as FieldElem>::ZERO
    }
}

impl<F: Field> PartialEq for Elem<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let () = Validate::<F>::OK;
        F::eq_storage(&self.raw, &other.raw)
    }
}

impl<F: Field> Eq for Elem<F> {}

impl<F: Field> PartialOrd for Elem<F> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<F: Field> Ord for Elem<F> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let () = Validate::<F>::OK;
        F::cmp_storage(&self.raw, &other.raw)
    }
}

impl<F: Field> Hash for Elem<F> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let () = Validate::<F>::OK;
        F::hash_storage(&self.raw, state);
    }
}

impl<F: Field> fmt::Debug for Elem<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let () = Validate::<F>::OK;
        F::fmt_debug_storage(&self.raw, formatter)
    }
}

impl<F: Field> fmt::Display for Elem<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let () = Validate::<F>::OK;
        F::fmt_display_storage(&self.raw, formatter)
    }
}

impl<F: Field> FieldElem for Elem<F> {
    type Field = F;

    const ZERO: Self = {
        let () = Validate::<F>::OK;
        Self {
            raw: F::ZERO_STORAGE,
        }
    };

    const ONE: Self = {
        let () = Validate::<F>::OK;
        Self {
            raw: F::ONE_STORAGE,
        }
    };

    #[inline]
    fn from_raw(raw: <Self::Field as Field>::Raw) -> Self {
        let () = Validate::<F>::OK;
        Self {
            raw: F::from_raw_storage(raw),
        }
    }

    #[inline]
    fn to_raw(self) -> <Self::Field as Field>::Raw {
        let () = Validate::<F>::OK;
        F::to_raw_storage(self.raw)
    }

    #[inline]
    fn square(self) -> Self {
        let () = Validate::<F>::OK;
        Self {
            raw: F::square_storage(self.raw),
        }
    }

    /// Computes the total multiplicative inverse of `self`.
    ///
    /// By library-wide convention, `inv(0) == 0`, `x / 0 == 0`, and `0^0 == 1`.
    /// Arithmetic is variable-time and unsuitable for secret data.
    #[inline]
    fn inv(self) -> Self {
        let () = Validate::<F>::OK;
        Self {
            raw: F::inv_storage(self.raw),
        }
    }

    #[inline]
    fn pow<'a>(self, exponent: impl Into<Nat<'a>>) -> Self {
        let () = Validate::<F>::OK;
        let nat = exponent.into();
        Self {
            raw: F::pow_storage(self.raw, &nat),
        }
    }

    #[inline]
    fn is_zero(self) -> bool {
        let () = Validate::<F>::OK;
        F::eq_storage(&self.raw, &F::ZERO_STORAGE)
    }

    #[inline]
    fn is_one(self) -> bool {
        let () = Validate::<F>::OK;
        F::eq_storage(&self.raw, &F::ONE_STORAGE)
    }

    #[inline]
    fn from_residue<'a>(value: impl Into<Nat<'a>>) -> Result<Self, RangeError> {
        let () = Validate::<F>::OK;
        let nat = value.into();
        F::from_residue_nat(&nat).map(|raw| Self { raw })
    }

    #[inline]
    fn to_residue(self) -> Option<<F::Prime as Field>::Int> {
        let () = Validate::<F>::OK;
        let mut buf = [0u64; crate::__private::MAX_PRIME_LIMBS];
        let len = F::to_residue_u64_or_limbs(self.raw, &mut buf)?;
        let nat = Nat::from_limbs(&buf[..len]);
        <F::Prime as Field>::Int::try_from_nat(nat)
    }

    #[inline]
    fn from_nat_mod_char<'a>(value: impl Into<Nat<'a>>) -> Self {
        let () = Validate::<F>::OK;
        let nat = value.into();
        Self {
            raw: F::from_nat_mod_char_nat(&nat),
        }
    }

    #[inline]
    fn from_index<'a>(index: impl Into<Nat<'a>>) -> Result<Self, RangeError> {
        let () = Validate::<F>::OK;
        let nat = index.into();
        F::from_index_nat(&nat).map(|raw| Self { raw })
    }

    #[inline]
    fn to_index(self) -> F::Int {
        let () = Validate::<F>::OK;
        let mut buf = [0u64; crate::__private::MAX_ORDER_LIMBS];
        let len = F::to_index_limbs(self.raw, &mut buf);
        let nat = Nat::from_limbs(&buf[..len]);
        F::Int::try_from_nat(nat).expect("canonical field index fits Field::Int")
    }

    #[inline]
    fn frobenius(self, power: u32) -> Self {
        let () = Validate::<F>::OK;
        Self {
            raw: F::frobenius_storage(self.raw, power),
        }
    }

    #[inline]
    fn trace(self) -> Elem<F::Prime> {
        let () = Validate::<F>::OK;
        let mut buf = [0u64; crate::__private::MAX_PRIME_LIMBS];
        let len = F::trace_limbs(self.raw, &mut buf);
        let nat = Nat::from_limbs(&buf[..len]);
        Elem::<F::Prime>::from_nat_mod_char(nat)
    }

    #[inline]
    fn norm(self) -> Elem<F::Prime> {
        let () = Validate::<F>::OK;
        let mut buf = [0u64; crate::__private::MAX_PRIME_LIMBS];
        let len = F::norm_limbs(self.raw, &mut buf);
        let nat = Nat::from_limbs(&buf[..len]);
        Elem::<F::Prime>::from_nat_mod_char(nat)
    }
}

// ---------------------------------------------------------------------------
// Arithmetic operators (owned and by-reference) + Sum / Product
// ---------------------------------------------------------------------------

macro_rules! impl_binary_op {
    ($trait:ident, $method:ident, $storage_fn:ident, $assign_trait:ident, $assign_method:ident, $doc:literal) => {
        impl<F: Field> $trait<Elem<F>> for Elem<F> {
            type Output = Elem<F>;
            #[doc = $doc]
            #[inline]
            fn $method(self, rhs: Elem<F>) -> Elem<F> {
                let () = Validate::<F>::OK;
                Elem {
                    raw: F::$storage_fn(self.raw, rhs.raw),
                }
            }
        }

        impl<F: Field> $trait<&Elem<F>> for Elem<F> {
            type Output = Elem<F>;
            #[inline]
            fn $method(self, rhs: &Elem<F>) -> Elem<F> {
                <Elem<F> as $trait<Elem<F>>>::$method(self, *rhs)
            }
        }

        impl<F: Field> $trait<Elem<F>> for &Elem<F> {
            type Output = Elem<F>;
            #[inline]
            fn $method(self, rhs: Elem<F>) -> Elem<F> {
                <Elem<F> as $trait<Elem<F>>>::$method(*self, rhs)
            }
        }

        impl<F: Field> $trait<&Elem<F>> for &Elem<F> {
            type Output = Elem<F>;
            #[inline]
            fn $method(self, rhs: &Elem<F>) -> Elem<F> {
                <Elem<F> as $trait<Elem<F>>>::$method(*self, *rhs)
            }
        }

        impl<F: Field> $assign_trait<Elem<F>> for Elem<F> {
            #[inline]
            fn $assign_method(&mut self, rhs: Elem<F>) {
                *self = <Elem<F> as $trait<Elem<F>>>::$method(*self, rhs);
            }
        }

        impl<F: Field> $assign_trait<&Elem<F>> for Elem<F> {
            #[inline]
            fn $assign_method(&mut self, rhs: &Elem<F>) {
                *self = <Elem<F> as $trait<Elem<F>>>::$method(*self, *rhs);
            }
        }
    };
}

impl_binary_op!(
    Add,
    add,
    add_storage,
    AddAssign,
    add_assign,
    "Field addition."
);
impl_binary_op!(
    Sub,
    sub,
    sub_storage,
    SubAssign,
    sub_assign,
    "Field subtraction."
);
impl_binary_op!(
    Mul,
    mul,
    mul_storage,
    MulAssign,
    mul_assign,
    "Field multiplication."
);

#[inline]
fn div_storage_checked<F: Field>(
    lhs: <F as FieldOps>::Storage,
    rhs: <F as FieldOps>::Storage,
) -> <F as FieldOps>::Storage {
    if F::eq_storage(&rhs, &F::ZERO_STORAGE) {
        F::ZERO_STORAGE
    } else {
        F::mul_storage(lhs, F::inv_storage(rhs))
    }
}

/// Total field division: `x / 0 == 0` (matching `inv(0) == 0`, with `0^0 == 1`).
impl<F: Field> Div<Elem<F>> for Elem<F> {
    type Output = Elem<F>;
    /// Divides `self` by `rhs`.
    ///
    /// By library-wide convention, `inv(0) == 0`, `x / 0 == 0`, and `0^0 == 1`.
    /// Arithmetic is variable-time and unsuitable for secret data.
    #[inline]
    fn div(self, rhs: Elem<F>) -> Elem<F> {
        let () = Validate::<F>::OK;
        Elem {
            raw: div_storage_checked::<F>(self.raw, rhs.raw),
        }
    }
}

impl<F: Field> Div<&Elem<F>> for Elem<F> {
    type Output = Elem<F>;
    /// Divides `self` by `rhs` (`x / 0 == 0`, matching `inv(0) == 0` and `0^0 == 1`).
    #[inline]
    fn div(self, rhs: &Elem<F>) -> Elem<F> {
        self / *rhs
    }
}

impl<F: Field> Div<Elem<F>> for &Elem<F> {
    type Output = Elem<F>;
    /// Divides `self` by `rhs` (`x / 0 == 0`, matching `inv(0) == 0` and `0^0 == 1`).
    #[inline]
    fn div(self, rhs: Elem<F>) -> Elem<F> {
        *self / rhs
    }
}

impl<F: Field> Div<&Elem<F>> for &Elem<F> {
    type Output = Elem<F>;
    /// Divides `self` by `rhs` (`x / 0 == 0`, matching `inv(0) == 0` and `0^0 == 1`).
    #[inline]
    fn div(self, rhs: &Elem<F>) -> Elem<F> {
        *self / *rhs
    }
}

impl<F: Field> DivAssign<Elem<F>> for Elem<F> {
    #[inline]
    fn div_assign(&mut self, rhs: Elem<F>) {
        *self = *self / rhs;
    }
}

impl<F: Field> DivAssign<&Elem<F>> for Elem<F> {
    #[inline]
    fn div_assign(&mut self, rhs: &Elem<F>) {
        *self = *self / *rhs;
    }
}

impl<F: Field> Neg for Elem<F> {
    type Output = Elem<F>;
    #[inline]
    fn neg(self) -> Elem<F> {
        let () = Validate::<F>::OK;
        Elem {
            raw: F::neg_storage(self.raw),
        }
    }
}

impl<F: Field> Neg for &Elem<F> {
    type Output = Elem<F>;
    #[inline]
    fn neg(self) -> Elem<F> {
        -*self
    }
}

impl<F: Field> Sum for Elem<F> {
    #[inline]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |left, right| left + right)
    }
}

impl<'a, F: Field> Sum<&'a Elem<F>> for Elem<F> {
    #[inline]
    fn sum<I: Iterator<Item = &'a Elem<F>>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |left, &right| left + right)
    }
}

impl<F: Field> Product for Elem<F> {
    #[inline]
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, |left, right| left * right)
    }
}

impl<'a, F: Field> Product<&'a Elem<F>> for Elem<F> {
    #[inline]
    fn product<I: Iterator<Item = &'a Elem<F>>>(iter: I) -> Self {
        iter.fold(Self::ONE, |left, &right| left * right)
    }
}

/// Shared binary-hex formatting helper preserving both standard 5.0 `0x...`
/// word-width padding and 4.x bare hex padding.
pub(crate) fn fmt_binary_word(
    word: u64,
    degree: u32,
    word_bytes: usize,
    display_kind: DisplayKind,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match display_kind {
        DisplayKind::Standard => {
            let hex_digits = word_bytes * 2;
            write!(formatter, "0x{word:0hex_digits$X}")
        }
        DisplayKind::BareBinaryHex => {
            let hex_digits = (degree as usize).div_ceil(4);
            write!(formatter, "{word:0hex_digits$x}")
        }
    }
}
