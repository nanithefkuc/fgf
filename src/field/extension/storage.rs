//! The sealed storage family of extension rows.
//!
//! A storage decides the row's raw word and its byte, display, and component
//! forms: [`Components`] keeps one base element per component, while
//! [`Packed<W>`](Packed) and [`PackedPadded<W>`](PackedPadded) keep the
//! row's coordinate word in one integer, component `i` occupying the bits
//! `[i*B, (i+1)*B)` of the base degree `B`. The public [`ExtensionStorage`]
//! trait names the family and its raw word; the conversions the generic row
//! body runs on live on the crate-private [`StorageRepr`] subtrait and its
//! [`StorageBuffer`] and [`StorageDisplay`] extensions, in the row-hook
//! pattern: never as public methods.

use core::any::Any;
use core::fmt::Formatter;
use core::hash::Hash;
use core::marker::PhantomData;

use super::arithmetic;
use super::descriptor::Storage;
use super::pinned::Instance;
use super::private::Sealed;
use crate::field::binary::BinaryField;
use crate::field::dispatch::{KernelDispatch, RawDispatch};
use crate::field::private::RowAccess;
use crate::field::{Elem, Field, FieldBuffer, FieldElem};
use simdispatch::Backend;

/// The storage word types a packed extension row may select.
pub trait PackedWord: Sealed {}

impl Sealed for u8 {}
impl Sealed for u16 {}
impl Sealed for u32 {}
impl Sealed for u64 {}

impl PackedWord for u8 {}
impl PackedWord for u16 {}
impl PackedWord for u32 {}
impl PackedWord for u64 {}

/// One base element per component, in the base's canonical raw form.
pub struct Components;

/// The row's coordinate word fills the storage word exactly.
pub struct Packed<W: PackedWord>(PhantomData<W>);

/// The row's coordinate word sits below the storage word width; every
/// storage bit at or above the field degree stays zero.
pub struct PackedPadded<W: PackedWord>(PhantomData<W>);
// Manual marker impls: derives would bound the traits on `W`, which the
// storage contract does not supply. The markers implement `Clone`, `Copy`,
// `Default`, and `Debug` only.

#[allow(clippy::expl_impl_clone_on_copy)]
impl Clone for Components {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for Components {}

impl Default for Components {
    fn default() -> Self {
        Self
    }
}

impl core::fmt::Debug for Components {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> core::fmt::Result {
        formatter.write_str("Components")
    }
}

macro_rules! storage_marker {
    ($storage:ident) => {
        impl<W: PackedWord> Clone for $storage<W> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<W: PackedWord> Copy for $storage<W> {}

        impl<W: PackedWord> Default for $storage<W> {
            fn default() -> Self {
                Self(PhantomData)
            }
        }

        impl<W: PackedWord> core::fmt::Debug for $storage<W> {
            fn fmt(&self, formatter: &mut Formatter<'_>) -> core::fmt::Result {
                formatter.write_str(core::stringify!($storage))
            }
        }
    };
}

storage_marker!(Packed);
storage_marker!(PackedPadded);

/// The element storage a relation node selects, sealed to the family above.
///
/// `Raw` is the row's raw word: the base-component array for
/// [`Components`], the coordinate word for [`Packed<W>`](Packed) and
/// [`PackedPadded<W>`](PackedPadded), which require a binary base.
pub trait ExtensionStorage<B: Field, const D: usize>: Sealed + 'static {
    /// The raw word of one element.
    type Raw: Copy + Eq + Ord + Hash + core::fmt::Debug + Send + Sync + 'static;
}

impl Sealed for Components {}

impl<B: Field, const D: usize> ExtensionStorage<B, D> for Components {
    type Raw = [B::Raw; D];
}

/// The component and raw-word conversions of one storage, behind the
/// `Field` seal.
///
/// `join` canonicalizes every component through the base and clears
/// padding, so a joined raw word is always canonical. `split` reads the
/// components of any raw word the base accepts.
pub(crate) trait StorageRepr<B: Field, const D: usize>: ExtensionStorage<B, D> {
    /// The descriptor's storage tag.
    const TAG: Storage;
    /// The additive identity's raw word: zero components.
    const ZERO: Self::Raw;
    /// The multiplicative identity's raw word: the base identity in
    /// component zero.
    const ONE: Self::Raw;
    /// The canonical form of a raw word.
    fn canonical(raw: Self::Raw) -> Self::Raw;
    /// The base components of a raw word, in component order.
    fn split(raw: Self::Raw) -> [B::Raw; D];
    /// The raw word of base components, canonicalized on the way in.
    fn join(components: [B::Raw; D]) -> Self::Raw;
    /// The shipped-instance word of a raw value: the coordinate word of a
    /// packed storage, and `re | im << 32` for the component limbs of the
    /// shipped prime extension.
    ///
    /// Read only for rows whose descriptor equals a shipped instance's,
    /// where the storage is the instance's own.
    ///
    /// # Panics
    ///
    /// Panics when a component storage's raw word is not a pair of `u32`
    /// limbs.
    fn to_pinned_word(raw: Self::Raw) -> u64;
    /// The raw value of a shipped-instance word; the inverse of
    /// [`Self::to_pinned_word`].
    ///
    /// # Panics
    ///
    /// Panics when a component storage's raw word is not a pair of `u32`
    /// limbs.
    fn from_pinned_word(word: u64) -> Self::Raw;

    /// Adds canonical raw elements of the structurally matched instance.
    #[inline]
    fn add_pinned(instance: Instance, left: Self::Raw, right: Self::Raw) -> Self::Raw {
        Self::from_pinned_word(
            instance.add(Self::to_pinned_word(left), Self::to_pinned_word(right)),
        )
    }

    /// Multiplies canonical raw elements of the structurally matched instance.
    #[inline]
    fn mul_pinned(instance: Instance, left: Self::Raw, right: Self::Raw) -> Self::Raw {
        Self::from_pinned_word(
            instance.mul(Self::to_pinned_word(left), Self::to_pinned_word(right)),
        )
    }
}

/// The dispatch contract of one extension storage, generic over the row.
///
/// Each entry is the row's [`KernelDispatch`](crate::field::dispatch::KernelDispatch)
/// entry of the same name, routed through the storage that decides the
/// row's raw word and byte form; the queries carry the same names. The
/// contract is declarations only — the engine implements it per storage
/// and owns every body, default composition included, so a method reaching
/// another entry calls it through the row `F` and overrides compose
/// exactly as they do on a row's own implementation. The row parameter is
/// bounded by [`StorageRow`], which ties the row's raw word and prepared
/// coefficient to this storage; the helper never appears as a supertrait
/// here.
pub(crate) trait StorageDispatch<B: Field, const D: usize>: StorageRepr<B, D> {
    /// The backend-ready form of one coefficient.
    type Prepared: Clone + Send + Sync + core::fmt::Debug;

    /// The row's backend query.
    fn backend<F: StorageRow<B, D, Self>>(proof: RawDispatch) -> Backend;

    /// `KernelDispatch::prepare`.
    fn prepare<F: StorageRow<B, D, Self>>(proof: RawDispatch, coeff: Elem<F>) -> Self::Prepared;

    /// `KernelDispatch::prepared_coeff`.
    fn prepared_coeff<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        prepared: &Self::Prepared,
    ) -> Elem<F>;

    /// `KernelDispatch::add_assign`.
    fn add_assign<F: StorageRow<B, D, Self>>(proof: RawDispatch, dst: &mut [u8], src: &[u8]);

    /// `KernelDispatch::add_gather_offsets`.
    fn add_gather_offsets<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    );

    /// `KernelDispatch::add_gather_slices`.
    #[inline]
    fn add_gather_slices<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        srcs: &[&[u8]],
    ) {
        crate::kernel::fallback::add_gather_slices::<F>(dst, srcs);
    }

    /// `KernelDispatch::sub_gather_slices`.
    #[inline]
    fn sub_gather_slices<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        srcs: &[&[u8]],
    ) {
        crate::kernel::fallback::sub_gather_slices::<F>(dst, srcs);
    }

    /// `KernelDispatch::sub_gather_offsets`.
    #[inline]
    fn sub_gather_offsets<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        region: &[u8],
        dst: &mut [u8],
        offsets: &[u32],
    ) {
        crate::kernel::fallback::sub_gather_offsets::<F>(region, dst, offsets);
    }

    /// `KernelDispatch::sub_assign`.
    fn sub_assign<F: StorageRow<B, D, Self>>(proof: RawDispatch, dst: &mut [u8], src: &[u8]);

    /// `KernelDispatch::sub_into`.
    fn sub_into<F: StorageRow<B, D, Self>>(proof: RawDispatch, dst: &mut [u8], a: &[u8], b: &[u8]);

    /// `KernelDispatch::add_assign_rows`.
    fn add_assign_rows<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        src: &[u8],
        row_len: usize,
    );

    /// `KernelDispatch::sub_assign_rows`.
    fn sub_assign_rows<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        src: &[u8],
        row_len: usize,
    );

    /// `KernelDispatch::mul_add`.
    fn mul_add<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeff: &Self::Prepared,
        src: &[u8],
    );

    /// `KernelDispatch::mul_into`.
    fn mul_into<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeff: &Self::Prepared,
        src: &[u8],
    );

    /// `KernelDispatch::mul_assign`.
    fn mul_assign<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeff: &Self::Prepared,
    );

    /// `KernelDispatch::mul_add_scatter`.
    fn mul_add_scatter<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<F>],
        src: &[u8],
    );

    /// `KernelDispatch::mul_into_scatter`.
    fn mul_into_scatter<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Elem<F>],
        src: &[u8],
    );

    /// `KernelDispatch::mul_add_gather`.
    fn mul_add_gather<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Elem<F>],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_into_gather`.
    fn mul_into_gather<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Elem<F>],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_add_matrix`.
    fn mul_add_matrix<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<F>], &[u8])],
    );

    /// `KernelDispatch::mul_add_scatter_with`.
    #[cfg(feature = "alloc")]
    fn mul_add_scatter_with<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        coeffs: &[Self::Prepared],
        src: &[u8],
    );

    /// `KernelDispatch::mul_add_scatter_plan`.
    #[cfg(feature = "alloc")]
    fn mul_add_scatter_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        src: &[u8],
    );

    /// `KernelDispatch::mul_add_gather_with`.
    #[cfg(feature = "alloc")]
    fn mul_add_gather_with<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_add_gather_plan`.
    #[cfg(feature = "alloc")]
    fn mul_add_gather_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_into_gather_with`.
    #[cfg(any(feature = "alloc", test))]
    fn mul_into_gather_with<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_into_gather_plan`.
    #[cfg(feature = "alloc")]
    fn mul_into_gather_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_add_matrix_plan`.
    #[cfg(feature = "alloc")]
    fn mul_add_matrix_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_into_matrix`.
    fn mul_into_matrix<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        terms: &[(&[Elem<F>], &[u8])],
    );

    /// `KernelDispatch::mul_into_matrix_plan`.
    #[cfg(feature = "alloc")]
    fn mul_into_matrix_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        nrows: usize,
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_add_matrix_rows_plan`.
    #[cfg(feature = "alloc")]
    fn mul_add_matrix_rows_plan<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        _values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        let nrows = dsts.len();
        for (term, &src) in srcs.iter().enumerate() {
            let start = term * nrows;
            for (row, dst) in dsts.iter_mut().enumerate() {
                Self::mul_add::<F>(RawDispatch, dst, &coeffs[start + row], src);
            }
        }
    }

    /// `KernelDispatch::mul_into_matrix_rows_plan`.
    #[cfg(feature = "alloc")]
    fn mul_into_matrix_rows_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dsts: &mut [&mut [u8]],
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    ) {
        for dst in dsts.iter_mut() {
            dst.fill(0);
        }
        Self::mul_add_matrix_rows_plan::<F>(proof, dsts, values, coeffs, srcs);
    }

    /// `KernelDispatch::mul_add_matrix_at`.
    fn mul_add_matrix_at<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<F>], &[u8])],
    );

    /// `KernelDispatch::mul_add_matrix_at_rows`.
    fn mul_add_matrix_at_rows<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<F>], &[u8])],
    );

    /// `KernelDispatch::mul_add_matrix_at_plan`.
    #[cfg(feature = "alloc")]
    fn mul_add_matrix_at_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_into_matrix_at`.
    fn mul_into_matrix_at<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        terms: &[(&[Elem<F>], &[u8])],
    );

    /// `KernelDispatch::mul_into_matrix_at_plan`.
    #[cfg(feature = "alloc")]
    fn mul_into_matrix_at_plan<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        row_len: usize,
        row_starts: &[usize],
        values: &[Elem<F>],
        coeffs: &[Self::Prepared],
        srcs: &[&[u8]],
    );

    /// `KernelDispatch::mul_elementwise`.
    fn mul_elementwise<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        a: &[u8],
        b: &[u8],
    );

    /// `KernelDispatch::mul_elementwise_assign`.
    fn mul_elementwise_assign<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        src: &[u8],
    );

    /// `KernelDispatch::inv_into`.
    fn inv_into<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8], src: &[u8]) {
        crate::kernel::fallback::inv_into::<F>(dst, src);
    }

    /// `KernelDispatch::inv_assign`.
    fn inv_assign<F: StorageRow<B, D, Self>>(_proof: RawDispatch, dst: &mut [u8]) {
        crate::kernel::fallback::inv_assign::<F>(dst);
    }

    /// `KernelDispatch::div_elementwise_into`.
    fn div_elementwise_into<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        a: &[u8],
        b: &[u8],
    ) {
        crate::kernel::fallback::div_elementwise_into::<F>(dst, a, b);
    }

    /// `KernelDispatch::div_elementwise_assign`.
    fn div_elementwise_assign<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        src: &[u8],
    ) {
        crate::kernel::fallback::div_elementwise_assign::<F>(dst, src);
    }

    /// `KernelDispatch::dot_product`.
    fn dot_product<F: StorageRow<B, D, Self>>(proof: RawDispatch, a: &[u8], b: &[u8]) -> Elem<F>;

    /// `KernelDispatch::horner_lanes_into`.
    fn horner_lanes_into<F: StorageRow<B, D, Self>>(
        _proof: RawDispatch,
        dst: &mut [u8],
        points: &[u8],
        coeffs: &[u8],
    ) {
        let count = coeffs.len() / F::BYTES;
        if count == 0 {
            dst.fill(0);
            return;
        }
        let lead = F::decode(&coeffs[(count - 1) * F::BYTES..]);
        dst.fill(0);
        Self::add_assign_scalar::<F>(RawDispatch, dst, &Self::prepare::<F>(RawDispatch, lead));
        for index in (0..count - 1).rev() {
            let value = F::decode(&coeffs[index * F::BYTES..(index + 1) * F::BYTES]);
            Self::mul_elementwise_assign::<F>(RawDispatch, dst, points);
            Self::add_assign_scalar::<F>(RawDispatch, dst, &Self::prepare::<F>(RawDispatch, value));
        }
    }

    /// `KernelDispatch::add_assign_scalar`.
    fn add_assign_scalar<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        value: &Self::Prepared,
    );

    /// `KernelDispatch::sub_assign_scalar`.
    fn sub_assign_scalar<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        dst: &mut [u8],
        value: &Self::Prepared,
    );

    /// `KernelDispatch::butterfly_dit_stage`.
    fn butterfly_dit_stage<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Elem<F>],
    );

    /// `KernelDispatch::butterfly_dit_stage_with`.
    #[cfg(feature = "alloc")]
    fn butterfly_dit_stage_with<F: StorageRow<B, D, Self>>(
        proof: RawDispatch,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Self::Prepared],
    );

    /// `KernelDispatch::is_zero`.
    fn is_zero<F: StorageRow<B, D, Self>>(proof: RawDispatch, row: &[u8]) -> bool;

    /// `KernelDispatch::is_equal`.
    fn is_equal<F: StorageRow<B, D, Self>>(proof: RawDispatch, left: &[u8], right: &[u8]) -> bool;

    /// `KernelDispatch::canonicalize_assign`.
    fn canonicalize_assign<F: StorageRow<B, D, Self>>(proof: RawDispatch, dst: &mut [u8]);
}

/// A field row whose kernels a storage `St` runs: its raw word is the
/// storage's and its prepared coefficient the storage's.
///
/// The helper appears only in [`StorageDispatch`] method bounds. Its
/// blanket impl repeats the same equalities, so any row satisfying them is
/// a storage row for `St`; `St` itself needs no byte form.
pub(crate) trait StorageRow<B: Field, const D: usize, St: StorageDispatch<B, D> + ?Sized>:
    FieldBuffer
    + Field<Raw = <St as ExtensionStorage<B, D>>::Raw>
    + KernelDispatch<Prepared = <St as StorageDispatch<B, D>>::Prepared>
{
}

impl<B: Field, const D: usize, St: StorageDispatch<B, D> + ?Sized, F> StorageRow<B, D, St> for F where
    F: FieldBuffer
        + Field<Raw = <St as ExtensionStorage<B, D>>::Raw>
        + KernelDispatch<Prepared = <St as StorageDispatch<B, D>>::Prepared>
{
}

/// The fixed-width byte form of one storage, for the rows that carry one.
///
/// Implemented for [`Packed<W>`](Packed) — the little-endian word — and for
/// [`Components`] over a base with a byte form — the concatenated base
/// encodings. [`PackedPadded<W>`](PackedPadded) implements none: its
/// coordinate word is narrower than its storage word.
pub(crate) trait StorageBuffer<B: Field, const D: usize>:
    StorageRepr<B, D> + StorageDispatch<B, D>
{
    /// Width of one element's stable byte representation.
    const BYTES: usize;
    /// Storage bit width of one element: `8 * BYTES`.
    const STORAGE_BITS: u32;
    /// The raw word named by stable little-endian bytes.
    ///
    /// # Panics
    ///
    /// Panics when `bytes` holds the wrong width.
    fn decode(bytes: &[u8]) -> Self::Raw;
    /// Writes the stable little-endian bytes of `raw`.
    ///
    /// # Panics
    ///
    /// Panics when `bytes` holds the wrong width.
    fn encode(bytes: &mut [u8], raw: &Self::Raw);
}

/// The display form of one storage.
pub(crate) trait StorageDisplay<B: Field, const D: usize>: StorageRepr<B, D> {
    /// Writes one element's display form; `digits` is the hexadecimal digit
    /// count of a packed coordinate word.
    fn fmt(formatter: &mut Formatter<'_>, raw: &Self::Raw, digits: usize) -> core::fmt::Result;
}

impl<B: Field, const D: usize> StorageRepr<B, D> for Components {
    const TAG: Storage = Storage::Components;
    const ZERO: Self::Raw = [B::ZERO_RAW; D];
    const ONE: Self::Raw = {
        let mut components = [B::ZERO_RAW; D];
        components[0] = B::ONE_RAW;
        components
    };

    fn canonical(raw: Self::Raw) -> Self::Raw {
        raw.map(B::canonical_raw)
    }

    fn split(raw: Self::Raw) -> [B::Raw; D] {
        raw
    }

    fn join(components: [B::Raw; D]) -> Self::Raw {
        components.map(B::canonical_raw)
    }

    // The shipped component instance stores two `u32` limbs; the checked
    // downcast is the type proof that this row's raw word is that pair.
    fn to_pinned_word(raw: Self::Raw) -> u64 {
        let limbs = (&raw as &dyn Any)
            .downcast_ref::<[u32; 2]>()
            .expect("pinned component storage holds two u32 limbs");
        u64::from(limbs[0]) | (u64::from(limbs[1]) << 32)
    }

    // Splitting the word into its two limbs: the truncation is the
    // operation.
    #[allow(clippy::cast_possible_truncation)]
    fn from_pinned_word(word: u64) -> Self::Raw {
        let limbs: [u32; 2] = [word as u32, (word >> 32) as u32];
        *(&limbs as &dyn Any)
            .downcast_ref::<Self::Raw>()
            .expect("pinned component storage holds two u32 limbs")
    }
}

impl<B: FieldBuffer, const D: usize> StorageBuffer<B, D> for Components {
    const BYTES: usize = D * <B as FieldBuffer>::BYTES;
    // The base byte width times the component count stays far below the
    // `u32` range.
    #[allow(clippy::cast_possible_truncation)]
    const STORAGE_BITS: u32 = (8 * D * <B as FieldBuffer>::BYTES) as u32;

    fn decode(bytes: &[u8]) -> Self::Raw {
        let width = <B as FieldBuffer>::BYTES;
        core::array::from_fn(|i| {
            let component = &bytes[i * width..(i + 1) * width];
            <B as FieldBuffer>::decode(component).to_raw()
        })
    }

    fn encode(bytes: &mut [u8], raw: &Self::Raw) {
        let width = <B as FieldBuffer>::BYTES;
        for (i, component) in raw.iter().enumerate() {
            let element = Elem::<B> { raw: *component };
            <B as FieldBuffer>::encode(&mut bytes[i * width..(i + 1) * width], element);
        }
    }
}

impl<B: Field, const D: usize> StorageDisplay<B, D> for Components
where
    Elem<B>: core::fmt::Display,
{
    fn fmt(formatter: &mut Formatter<'_>, raw: &Self::Raw, _digits: usize) -> core::fmt::Result {
        formatter.write_str("[")?;
        for (i, component) in raw.iter().enumerate() {
            if i > 0 {
                formatter.write_str(", ")?;
            }
            let element = Elem::<B> { raw: *component };
            core::fmt::Display::fmt(&element, formatter)?;
        }
        formatter.write_str("]")
    }
}

/// Emit one packed storage over one word type.
///
/// `Packed` fills its word exactly; `PackedPadded` keeps the coordinate word
/// below the word width, with every bit at or above the field degree
/// cleared. `join` rebuilds the word from canonical components only, so the
/// padding bits of a padded word are zero after every join. Canonicalization
/// clears those bits directly: every base coordinate word names a value.
macro_rules! packed_storage {
    ($storage:ident, $word:ty, $bits:literal) => {
        impl Sealed for $storage<$word> {}

        impl<B: BinaryField, const D: usize> ExtensionStorage<B, D> for $storage<$word> {
            type Raw = $word;
        }

        impl<B: BinaryField, const D: usize> StorageRepr<B, D> for $storage<$word> {
            const TAG: Storage = Storage::$storage { width: $bits };
            const ZERO: Self::Raw = 0;
            // The base identity word holds at most the base's degree bits,
            // below the coordinate word of the row.
            #[allow(clippy::cast_possible_truncation)]
            const ONE: Self::Raw = {
                let base = <B as RowAccess>::DESCRIPTOR;
                arithmetic::word_one(base, base.root_index()) as $word
            };

            #[inline]
            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            fn canonical(raw: Self::Raw) -> Self::Raw {
                raw & const { extract_bits(<$word>::MAX as u64, 0, B::DEGREE as usize * D) as $word }
            }

            #[allow(clippy::cast_lossless)]
            fn split(raw: Self::Raw) -> [B::Raw; D] {
                let word = raw as u64;
                let degree = B::DEGREE as usize;
                core::array::from_fn(|i| {
                    let component = extract_bits(word, i * degree, degree);
                    // The extracted word holds at most the base's degree
                    // bits, so the index conversion cannot see excess bits.
                    Elem::<B>::from_index(component as u128)
                        .expect("packed component word holds excess bits")
                        .to_raw()
                })
            }

            #[allow(clippy::cast_possible_truncation)]
            fn join(components: [B::Raw; D]) -> Self::Raw {
                let degree = B::DEGREE as usize;
                let mut word = 0u64;
                for (i, component) in components.iter().enumerate() {
                    let element = Elem::<B> {
                        raw: B::canonical_raw(*component),
                    };
                    // A packed row places component `i` at the bits
                    // `[i*degree, (i+1)*degree)`; the base index is a
                    // coordinate word, so it fits `u64`, and the shift stays
                    // at or below the word width.
                    let component =
                        u64::try_from(element.to_index()).expect("base index fits the word");
                    word |= component << (i * degree);
                }
                word as $word
            }

            #[allow(clippy::cast_lossless)]
            fn to_pinned_word(raw: Self::Raw) -> u64 {
                raw as u64
            }

            // A pinned word is the row's own coordinate word, which fits
            // the storage word.
            #[allow(clippy::cast_possible_truncation)]
            fn from_pinned_word(word: u64) -> Self::Raw {
                word as $word
            }

            #[inline(always)]
            fn add_pinned(_instance: Instance, left: Self::Raw, right: Self::Raw) -> Self::Raw {
                left ^ right
            }

            #[inline(always)]
            #[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
            fn mul_pinned(instance: Instance, left: Self::Raw, right: Self::Raw) -> Self::Raw {
                instance.mul(left as u64, right as u64) as $word
            }
        }

        impl<B: BinaryField, const D: usize> StorageDisplay<B, D> for $storage<$word> {
            fn fmt(
                formatter: &mut Formatter<'_>,
                raw: &Self::Raw,
                digits: usize,
            ) -> core::fmt::Result {
                write!(formatter, "{:0width$x}", *raw, width = digits)
            }
        }
    };
}

packed_storage!(Packed, u8, 8);
packed_storage!(Packed, u16, 16);
packed_storage!(Packed, u32, 32);
packed_storage!(Packed, u64, 64);
packed_storage!(PackedPadded, u8, 8);
packed_storage!(PackedPadded, u16, 16);
packed_storage!(PackedPadded, u32, 32);
packed_storage!(PackedPadded, u64, 64);

/// Emit the little-endian byte form of one packed word.
macro_rules! packed_buffer {
    ($word:ty, $bytes:literal, $bits:literal) => {
        impl<B: BinaryField, const D: usize> StorageBuffer<B, D> for Packed<$word> {
            const BYTES: usize = $bytes;
            const STORAGE_BITS: u32 = $bits;

            fn decode(bytes: &[u8]) -> Self::Raw {
                let bytes: [u8; $bytes] = bytes
                    .try_into()
                    .expect("packed element has the wrong byte width");
                <$word>::from_le_bytes(bytes)
            }

            fn encode(bytes: &mut [u8], raw: &Self::Raw) {
                bytes.copy_from_slice(&raw.to_le_bytes());
            }
        }
    };
}

packed_buffer!(u8, 1, 8);
packed_buffer!(u16, 2, 16);
packed_buffer!(u32, 4, 32);
packed_buffer!(u64, 8, 64);

/// The `bits` bits of `word` at offset `offset`.
///
/// `offset + bits` stays at or below 64, so the shifts never wrap.
pub(crate) const fn extract_bits(word: u64, offset: usize, bits: usize) -> u64 {
    if bits >= 64 {
        word
    } else {
        (word >> offset) & ((1 << bits) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::binary::poly::{AES, Polynomial};
    use crate::field::binary::tower::{FanPaar4, FanPaar8, Rijndael16, Rijndael32};
    use crate::field::finite_field::FiniteField;

    type Aes8 = FiniteField<2, 8, Polynomial<AES>>;
    type Gf4 = FiniteField<2, 2, Polynomial<7>>;
    type FanPaar4Row = FiniteField<2, 4, crate::field::extension::Extension<FanPaar4, 2>>;
    type FanPaar8Row = FiniteField<2, 8, crate::field::extension::Extension<FanPaar8, 2>>;
    type Rijndael16Row = FiniteField<2, 16, crate::field::extension::Extension<Rijndael16, 2>>;
    type Rijndael32Row = FiniteField<2, 32, crate::field::extension::Extension<Rijndael32, 2>>;

    /// One packed storage joins its components, splits back, canonicalizes
    /// padding, and carries the base identity in component zero.
    macro_rules! packed_case {
        ($storage:ident, $word:ty, $base:ty, $low:expr, $high:expr, $word_value:expr) => {{
            let components = [
                Elem::<$base>::from_raw($low).raw,
                Elem::<$base>::from_raw($high).raw,
            ];
            let joined = <$storage<$word> as StorageRepr<$base, 2>>::join(components);
            assert_eq!(joined, $word_value);
            assert_eq!(
                <$storage<$word> as StorageRepr<$base, 2>>::split(joined),
                components
            );
            assert_eq!(<$storage<$word> as StorageRepr<$base, 2>>::ONE, 1);
            assert_eq!(<$storage<$word> as StorageRepr<$base, 2>>::ZERO, 0);
            // The canonical form of the exact word is itself; a padded
            // word clears the bits above the field degree.
            assert_eq!(
                <$storage<$word> as StorageRepr<$base, 2>>::canonical(joined),
                joined
            );
        }};
    }

    #[test]
    fn packed_storages_round_trip() {
        // Exact-width words: `Packed<u8>` over GF(2^4), `Packed<u16>` over
        // GF(2^8), `Packed<u32>` over GF(2^16), `Packed<u64>` over GF(2^32).
        packed_case!(Packed, u8, FanPaar4Row, 0b1001, 0b0101, 0b0101_1001);
        packed_case!(Packed, u16, Aes8, 0x53, 0xC1, 0xC153);
        packed_case!(Packed, u32, Rijndael16Row, 0x00FF, 0x1234, 0x1234_00FF);
        packed_case!(
            Packed,
            u64,
            Rijndael32Row,
            0x00FF_FFFF,
            0x1234_5678,
            0x1234_5678_00FF_FFFF
        );
        // Padded words below their width.
        packed_case!(PackedPadded, u8, Gf4, 0b10, 0b01, 0b0110);
        packed_case!(PackedPadded, u16, FanPaar4Row, 0b1001, 0b0101, 0b0101_1001);
        packed_case!(PackedPadded, u32, FanPaar8Row, 0x53, 0xC1, 0xC153);
        packed_case!(PackedPadded, u64, FanPaar8Row, 0x53, 0xC1, 0xC153);
    }

    #[test]
    fn padded_canonical_clears_high_bits() {
        // The degree-four row over GF(4) holds four bits; the byte above
        // them is padding.
        let components = [
            Elem::<Gf4>::from_raw(0b10).raw,
            Elem::<Gf4>::from_raw(0b01).raw,
        ];
        let joined = <PackedPadded<u8> as StorageRepr<Gf4, 2>>::join(components);
        assert_eq!(joined, 0b0110);
        assert_eq!(
            <PackedPadded<u8> as StorageRepr<Gf4, 2>>::canonical(0xF6),
            joined
        );
    }

    /// The byte form of a packed word is its little-endian encoding, at
    /// every word width.
    #[test]
    fn packed_bytes_round_trip_every_word() {
        macro_rules! buffer_case {
            ($word:ty, $value:expr) => {{
                let mut bytes = [0u8; core::mem::size_of::<$word>()];
                <Packed<$word> as StorageBuffer<Aes8, 2>>::encode(&mut bytes, &$value);
                assert_eq!(bytes, $value.to_le_bytes());
                assert_eq!(
                    <Packed<$word> as StorageBuffer<Aes8, 2>>::decode(&bytes),
                    $value
                );
            }};
        }
        // Every word width carries the GF(2^16) pair `(0x53, 0xC1)` over
        // the AES base in its low bits.
        buffer_case!(u8, 0x53u8);
        buffer_case!(u16, 0xC153u16);
        buffer_case!(u32, 0x0000_C153u32);
        buffer_case!(u64, 0x0000_0000_0000_C153u64);
    }

    #[test]
    fn components_storage_round_trip() {
        let components = [
            Elem::<Aes8>::from_raw(0x53).raw,
            Elem::<Aes8>::from_raw(0xC1).raw,
        ];
        assert_eq!(
            <Components as StorageRepr<Aes8, 2>>::split(
                <Components as StorageRepr<Aes8, 2>>::join(components)
            ),
            components
        );
        assert_eq!(<Components as StorageRepr<Aes8, 2>>::ZERO, [0, 0]);
        assert_eq!(<Components as StorageRepr<Aes8, 2>>::ONE, [1, 0]);
        // The identity in component zero comes from the base identity,
        // which a tower row may spell differently from one.
        assert_eq!(
            <Components as StorageRepr<FanPaar4Row, 2>>::ONE,
            [Elem::<FanPaar4Row>::ONE.raw, 0]
        );
    }

    #[test]
    fn components_bytes_concatenate_base_encodings() {
        assert_eq!(<Components as StorageBuffer<Aes8, 2>>::BYTES, 2);
        assert_eq!(<Components as StorageBuffer<Aes8, 2>>::STORAGE_BITS, 16);
        let components = [
            Elem::<Aes8>::from_raw(0x53).raw,
            Elem::<Aes8>::from_raw(0xC1).raw,
        ];
        let mut bytes = [0u8; 2];
        <Components as StorageBuffer<Aes8, 2>>::encode(&mut bytes, &components);
        assert_eq!(bytes, [0x53, 0xC1]);
        assert_eq!(
            <Components as StorageBuffer<Aes8, 2>>::decode(&bytes),
            components
        );
    }
}
