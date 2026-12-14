# UOW-02: Integer & Natural Number Foundation (`Uint<L>`, `Nat<'a>`, `Integer`)

**Spec coverage:** Requirements 18, 21, 23, 24, 25
**Depends on:** `UOW-00`
**Blocks:** `UOW-03`

## Goal

Implement the public arbitrary-width unsigned integer types (`Uint<L>`, `Nat<'a>`) and sealed `Integer` trait at the `fgf` crate root, enforcing exact numeric ordering, single-primitive inference ergonomics (`From<u64>`), and zero-allocation portability.

## Deliverables

1. **`Uint<const L: usize>` at crate root (`fgf::Uint`, Req 18, 21, 23, 25):**
   - Representation:
     - `L = 2` backed by `u128` (or equivalent two-limb layout guaranteed to compile to native `u128` arithmetic on MSRV without `generic_const_exprs` — e.g., private backing enum/storage or `[u64; L]` with specialized `Uint<2>` methods/repr; verify exact Req 23 wording: "`Uint<2>` MUST be backed by `u128` and `Uint<L>` (`L >= 3`) by `[u64; L]`; `Uint<1>` MUST NOT exist, and `u128` is never a field word." Design a clean sealed backing-storage trait `sealed::UintStorage<const L: usize>` implemented only for `L = 2` (`type Repr = u128`) and `L = 3..=MAX_L` (`type Repr = [u64; L]`), so `Uint<1>` and `Uint<0>` cannot even be constructed or named with valid storage!).
   - Trait impls: `Copy + Clone + Eq + PartialEq + Ord + PartialOrd + Hash + Debug + Display + Default + Send + Sync + 'static`.
   - **Numeric `Ord` (Req 18):** Must compare most-significant limb first, never lexicographically over the least-significant-limb-first limb array.
   - **No arithmetic operators (Req 21):** Do NOT implement `Add`, `Sub`, `Mul`, `Div`, `Rem`, etc. on `Uint<L>`.
   - **Named operations only (Req 25):** `ZERO`, `ONE`, `MAX`, `from_limbs`, `to_limbs`, `from_le_bytes`, `to_le_bytes`, `as_nat`, `try_from_nat`, `checked_add`, `checked_sub`, `wrapping_add`, `wrapping_sub`, `wrapping_mul`, `div_rem_word`, `shr`, `shl`, `bit`, `bits`, etc. (plus `Uint<2>::from_u128` / `to_u128` as inherent `const fn`).
   - Allocation-free canonical decimal `Display` (needed for prime `Display` in Req 26 as well).
2. **`Nat<'a>` at crate root (`fgf::Nat`, Req 24, 25):**
   - Private enum representation supporting:
     - Inline single-word `u64`
     - Inline two-limb `u128` (so `Nat::from_u128` and `Uint<2>::as_nat` are portable and allocation-free)
     - Borrowed limb slice `&'a [u64]` (little-endian)
     - Borrowed byte slice `&'a [u8]` (little-endian)
   - **Canonical normalization:** Constructors strip trailing zero limbs/bytes so `PartialEq`, `Eq`, `PartialOrd`, `Ord`, and `Hash` are strictly numeric across all four representations (e.g. `Nat::from(5u64) == Nat::from_u128(5) == Nat::from_limbs(&[5, 0, 0]) == Nat::from_le_bytes(&[5, 0, 0, 0])`, with identical hashes).
   - **Single primitive `From` impl (Req 24):** `impl From<u64> for Nat<'_>` MUST be the sole primitive integer `From` implementation (so `From<u64>` resolves for any caller-chosen lifetime `'a`, unlike `Nat<'static>`, matching `src/int/nat.rs:331`), ensuring unsuffixed literals in `x.pow(3)`, `from_index(7)`, `from_residue(1)` infer as `u64` with zero ambiguity.
   - Additional constructors: `const fn from_u64(u64) -> Nat<'static>`, `const fn from_u128(u128) -> Nat<'static>`, `const fn from_limbs(&'a [u64]) -> Self`, `const fn from_le_bytes(&'a [u8]) -> Self`, and `impl<'a, const L: usize> From<&'a Uint<L>> for Nat<'a>`.
   - Document `Nat::from_le_bytes` explicitly as a building block for caller-driven rejection sampling without `rand` (not unbiased sampling by itself).
   - Helper methods for internal/public inspection (`is_zero`, `bits`, `limb_len`, `limb`, `to_u64`, `to_u128`, `Display`).
3. **`Integer` sealed trait at crate root (`fgf::Integer`, Req 25, Interface §Integer types):**
   - Supertraits: `Copy + Eq + Ord + Hash + Debug + Default + Send + Sync + 'static` + sealed supertrait.
   - Minimal method set:
     - `fn as_nat(&self) -> Nat<'_>;`
     - `fn try_from_nat(value: Nat<'_>) -> Option<Self>;`
     - `fn checked_sub(self, rhs: Self) -> Option<Self>;`
     - `fn div_rem_word(self, divisor: u64) -> (Self, u64);`
     - `fn shr(self, bits: u32) -> Self;`
   - Implemented for `u8`, `u16`, `u32`, `u64`, and `Uint<L>` (`L >= 2` within supported limb counts).

## Acceptance Criteria

- `Uint<1>` and `Uint<0>` fail to compile (negative compile-fail tests).
- `Uint<2>` has `size_of::<Uint<2>>() == size_of::<u128>()` and `Uint<2>::as_nat` returns the inline `u128` `Nat` variant with zero allocation.
- Property tests verify `Eq`, `Ord`, `Hash` agreement across all 4 `Nat<'a>` representations (including trailing zeros, zero value, `u64::MAX`, `u128::MAX`, multi-limb values) and MSB-first `Ord` on `Uint<L>` (specifically testing `[u64::MAX, 0] < [0, 1]`).
- Ergonomics test confirms unsuffixed literals (`Nat::from(7)`, generic `fn f<'a>(_: impl Into<Nat<'a>>)` called with `f(3)`) compile without type annotations.
- Negative tests confirm `+`, `-`, `*` do not compile on `Uint<L>` and `Integer` cannot be implemented downstream.

## Risks & Notes

- **Stabilizing `Uint<2>` backed by `u128` on MSRV 1.93:** Using `pub struct Uint<const L: usize>(<UintRepr<L> as sealed::UintBacking>::Repr)` where `UintBacking` is sealed and implemented for `L = 2` (`type Repr = u128`) and `L = 3..=64` (`type Repr = [u64; L]`) works cleanly on stable Rust 1.93 without `generic_const_exprs`. Double-check `const fn` support on `Uint<L>` methods (inherent `const fn` on concrete `Uint<2>` and `Uint<L>` where `L >= 3` or via `const` helpers) so `Field::GROUP_ORDER` and `Elem` const constructors stay ergonomic!
- Note `Nat<'static>` must be usable in `const` items (`Field::CHARACTERISTIC`, `Field::ORDER`) — ensure `Nat::from_u64`, `Nat::from_u128`, `Nat::from_limbs` are `pub const fn` and normalize trailing zeros in `const fn`!
