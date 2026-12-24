//! Comprehensive verification suite for UOW-09 (`FieldSlice<F>` & zero-allocation lazy expressions):
//! - Element-indexed `FieldSlice<F>` view construction, indexing, splitting, chunking,
//!   byte-preserving `copy_from`, value-based `PartialEq`/`Eq`, `Send + Sync`, and `Debug`
//! - Full parity with `fgf::ops::*` and zero heap allocations across every row of the
//!   SPEC-019 §Buffer view and operator table (primes, binary, extensions, masked binary,
//!   `Gf1` component extensions, and wide `Uint<4>` primes)
//! - Canonical and non-canonical aliased lane handling (zero/unit shortcuts, padding bits)
//! - E3 panic-before-mutation guarantees across view methods, `set`, and compound assignments
//! - Unaligned backing buffers, disjoint `split_at_mut`, `chunks_exact_mut`, and empty slices
//!   exercised cleanly under Miri
//! - Out-of-process `rustc` UI compile-fail & diagnostic checks (including 9-term `Combination`,
//!   `FieldSlice<Gf1>`, `Deref`/`Hash`, `dst.set(src)`, `dst -= &coeff * src`, `&coeff * a + b`,
//!   `src * c`, `#[must_use]`, and trait sealing)

#![allow(missing_docs)]

use core::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::binary::{Aes8, Gf1, Rijndael16};
use fgf::extension::QuadMersenne31;
use fgf::ops::{Combination, FieldSlice};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Nat, Uint, ops};

// ---------------------------------------------------------------------------
// Counting allocator for steady-state zero-allocation verification
// ---------------------------------------------------------------------------

mod alloc_counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct CountingAllocator;

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOCATIONS.with(|c| c.set(c.get() + 1));
                }
            });
            // SAFETY: forwarding allocation contract directly to `System`.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOCATIONS.with(|c| c.set(c.get() + 1));
                }
            });
            // SAFETY: forwarding zeroed allocation contract directly to `System`.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: forwarding deallocation contract directly to `System`.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOCATIONS.with(|c| c.set(c.get() + 1));
                }
            });
            // SAFETY: forwarding reallocation contract directly to `System`.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    pub fn count_allocations(body: impl FnOnce()) -> usize {
        // Resolve the process backend before counting so first-use env lookup
        // cannot skew steady-state zero-allocation assertions.
        let _ = fgf::backend();
        ALLOCATIONS.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        body();
        TRACKING.with(|t| t.set(false));
        ALLOCATIONS.with(|c| c.get())
    }
}

// ---------------------------------------------------------------------------
// Test fields covering every layout & size family
// ---------------------------------------------------------------------------

fgf::field! {
    /// Masked binary polynomial field (`STORAGE_BITS = 5`, `BYTES = 1`).
    pub Deg5 = binary(0x25);
    /// Masked binary polynomial field (`STORAGE_BITS = 12`, `BYTES = 2`).
    pub Deg12 = binary(0x1053);
    /// Bit-packed `Gf1` component extension (`STORAGE_BITS = 5`, `BYTES = 1`).
    pub Gf1Comp5 = extension(Gf1, [1, 0, 1, 0, 0]);
    /// Bit-packed `Gf1` component extension (`STORAGE_BITS = 13`, `BYTES = 2`).
    pub Gf1Comp13 = extension(Gf1, [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// 255-bit prime (`2^255 - 19`, `Raw = Uint<4>`, `BYTES = 32`).
    pub P255 = prime(
        0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ffed,
        probable_prime = true,
    );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn sample_elems<F: Field>(count: usize, seed: u64) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed | 1;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let order_bits = (0..F::ORDER.limb_len())
        .rev()
        .find_map(|i| {
            let w = F::ORDER.limb(i);
            (w != 0).then(|| i * 64 + (64 - w.leading_zeros() as usize))
        })
        .unwrap_or(1);
    let cap_bits = order_bits.saturating_sub(1).clamp(1, 63);
    let mask = if cap_bits == 63 {
        u64::MAX >> 1
    } else {
        (1u64 << cap_bits).saturating_sub(1).max(1)
    };
    let mut mix = Elem::<F>::ONE + Elem::<F>::ONE;
    for i in 0..count {
        let raw_idx = next_u64() & mask;
        let base = if Nat::from(raw_idx) < F::ORDER {
            Elem::<F>::from_index(Nat::from(raw_idx)).expect("index below ORDER")
        } else {
            Elem::<F>::ONE
        };
        let elem = match i % 7 {
            0 => Elem::<F>::ZERO,
            1 => Elem::<F>::ONE,
            2 => base,
            3 => Elem::<F>::ZERO,
            _ => {
                mix = (mix * (base + Elem::<F>::ONE)) + Elem::<F>::ONE;
                mix
            }
        };
        out.push(elem);
    }
    out
}

fn pack_vec<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut bytes = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut bytes, elems);
    bytes
}

fn unpack_vec<F: FieldBuffer>(bytes: &[u8]) -> Vec<Elem<F>> {
    let mut elems = vec![Elem::<F>::ZERO; bytes.len() / F::BYTES];
    ops::unpack::<F>(&mut elems, bytes);
    elems
}

fn panic_message(err: Box<dyn core::any::Any + Send>) -> String {
    err.downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default()
}

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

// ---------------------------------------------------------------------------
// 1. Operator-table parity & zero-allocation verification across all fields
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn verify_operator_table_for<F: FieldBuffer>(lengths: &[usize], seed: u64) {
    let coeffs_pool = sample_elems::<F>(10, seed ^ 0xA5A5);
    let c0 = coeffs_pool[2];
    let c1 = coeffs_pool[4];
    let c2 = coeffs_pool[5];
    let c3 = coeffs_pool[6];
    let c4 = coeffs_pool[7];
    let c5 = coeffs_pool[8];
    let c6 = coeffs_pool[9];
    let c7 = coeffs_pool[2] + Elem::<F>::ONE;
    let c8 = coeffs_pool[4] + Elem::<F>::ONE;
    let prep = ops::Coeff::<F>::new(c0);
    let prep_zero = ops::Coeff::<F>::new(Elem::<F>::ZERO);
    let prep_one = ops::Coeff::<F>::new(Elem::<F>::ONE);

    #[cfg(feature = "alloc")]
    let coeff_vec = ops::CoeffVec::<F>::new(&[c0, Elem::<F>::ZERO, Elem::<F>::ONE, c1]);

    for &len in lengths {
        let srcs_elems: Vec<Vec<Elem<F>>> = (0..8)
            .map(|i| {
                sample_elems::<F>(
                    len,
                    seed.wrapping_add(0x100 * (i as u64 + 1)) ^ (len as u64),
                )
            })
            .collect();
        let srcs_bytes: Vec<Vec<u8>> = srcs_elems.iter().map(|e| pack_vec::<F>(e)).collect();
        let dst_init = pack_vec::<F>(&sample_elems::<F>(len, seed ^ 0xDEAD ^ (len as u64)));

        let s: Vec<&FieldSlice<F>> = srcs_bytes
            .iter()
            .map(|b| FieldSlice::<F>::from_bytes(b))
            .collect();
        let a = s[0];
        let b = s[1];

        let mut dst_slice_buf = dst_init.clone();
        let mut dst_ops_buf = dst_init.clone();

        // Helper checking both byte-for-byte parity with ops::* and 0 allocations.
        let check_inplace = |dst_s: &mut Vec<u8>,
                             dst_o: &mut Vec<u8>,
                             label: &str,
                             op_s: &mut dyn FnMut(&mut FieldSlice<F>),
                             op_o: &mut dyn FnMut(&mut [u8])| {
            *dst_s = dst_init.clone();
            *dst_o = dst_init.clone();
            op_o(dst_o);
            let allocs = alloc_counter::count_allocations(|| {
                let slice = FieldSlice::<F>::from_bytes_mut(dst_s);
                op_s(slice);
            });
            assert_eq!(allocs, 0, "{label} allocated for {} len={len}", F::NAME);
            assert_eq!(
                dst_s,
                dst_o,
                "{label} mismatch vs ops for {} len={len}",
                F::NAME
            );
        };

        let check_set = |dst_s: &mut Vec<u8>,
                         dst_o: &mut Vec<u8>,
                         label: &str,
                         op_s: &mut dyn FnMut(&mut FieldSlice<F>),
                         op_o: &mut dyn FnMut(&mut [u8])| {
            dst_s.fill(0xA5);
            dst_o.fill(0xA5);
            op_o(dst_o);
            let allocs = alloc_counter::count_allocations(|| {
                let slice = FieldSlice::<F>::from_bytes_mut(dst_s);
                op_s(slice);
            });
            assert_eq!(allocs, 0, "{label} allocated for {} len={len}", F::NAME);
            assert_eq!(
                dst_s,
                dst_o,
                "{label} mismatch vs ops for {} len={len}",
                F::NAME
            );
        };

        // --- In-place operators ---
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += src",
            &mut |dst| *dst += a,
            &mut |dst| ops::add_assign::<F>(dst, a.as_bytes()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= src",
            &mut |dst| *dst -= a,
            &mut |dst| ops::sub_assign::<F>(dst, a.as_bytes()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += c",
            &mut |dst| *dst += c0,
            &mut |dst| ops::add_assign_scalar::<F>(dst, c0),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += &c",
            &mut |dst| *dst += &c0,
            &mut |dst| ops::add_assign_scalar::<F>(dst, c0),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= c",
            &mut |dst| *dst -= c0,
            &mut |dst| ops::sub_assign_scalar::<F>(dst, c0),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= &c",
            &mut |dst| *dst -= &c0,
            &mut |dst| ops::sub_assign_scalar::<F>(dst, c0),
        );

        for (tag, scalar) in [
            ("c0", c0),
            ("ZERO", Elem::<F>::ZERO),
            ("ONE", Elem::<F>::ONE),
        ] {
            check_inplace(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("*dst *= {tag}"),
                &mut |dst| *dst *= scalar,
                &mut |dst| ops::mul_assign::<F>(dst, scalar),
            );
            check_inplace(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("*dst /= {tag}"),
                &mut |dst| *dst /= scalar,
                &mut |dst| ops::mul_assign::<F>(dst, scalar.inv()),
            );
            check_inplace(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("*dst += {tag} * src"),
                &mut |dst| *dst += scalar * a,
                &mut |dst| ops::mul_add::<F>(dst, scalar, a.as_bytes()),
            );
            check_inplace(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("*dst -= {tag} * src"),
                &mut |dst| *dst -= scalar * a,
                &mut |dst| ops::mul_add::<F>(dst, -scalar, a.as_bytes()),
            );
            check_set(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("dst.set({tag} * src)"),
                &mut |dst| dst.set(scalar * a),
                &mut |dst| ops::mul_into::<F>(dst, scalar, a.as_bytes()),
            );
        }

        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst *= &c0",
            &mut |dst| *dst *= &c0,
            &mut |dst| ops::mul_assign::<F>(dst, c0),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst /= &c0",
            &mut |dst| *dst /= &c0,
            &mut |dst| ops::mul_assign::<F>(dst, c0.inv()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += &c0 * a",
            #[allow(clippy::op_ref)]
            &mut |dst| *dst += &c0 * a,
            &mut |dst| ops::mul_add::<F>(dst, c0, a.as_bytes()),
        );

        for (tag, p) in [
            ("prep", &prep),
            ("prep_zero", &prep_zero),
            ("prep_one", &prep_one),
        ] {
            check_inplace(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("*dst *= {tag}"),
                &mut |dst| *dst *= p,
                &mut |dst| ops::mul_assign_with::<F>(dst, p),
            );
            check_inplace(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("*dst += {tag} * src"),
                &mut |dst| *dst += p * a,
                &mut |dst| ops::mul_add_with::<F>(dst, p, a.as_bytes()),
            );
            check_set(
                &mut dst_slice_buf,
                &mut dst_ops_buf,
                &format!("dst.set({tag} * src)"),
                &mut |dst| dst.set(p * a),
                &mut |dst| ops::mul_into_with::<F>(dst, p, a.as_bytes()),
            );
        }

        #[cfg(feature = "alloc")]
        {
            for idx in 0..4 {
                let cr = coeff_vec.get(idx).expect("coeff in range");
                check_inplace(
                    &mut dst_slice_buf,
                    &mut dst_ops_buf,
                    "*dst *= CoeffRef",
                    &mut |dst| *dst *= cr,
                    &mut |dst| ops::mul_assign_with::<F>(dst, &cr),
                );
                check_inplace(
                    &mut dst_slice_buf,
                    &mut dst_ops_buf,
                    "*dst *= &CoeffRef",
                    &mut |dst| *dst *= &cr,
                    &mut |dst| ops::mul_assign_with::<F>(dst, &cr),
                );
                check_inplace(
                    &mut dst_slice_buf,
                    &mut dst_ops_buf,
                    "*dst += CoeffRef * src",
                    &mut |dst| *dst += cr * a,
                    &mut |dst| ops::mul_add_with::<F>(dst, &cr, a.as_bytes()),
                );
                check_inplace(
                    &mut dst_slice_buf,
                    &mut dst_ops_buf,
                    "*dst += &CoeffRef * src",
                    #[allow(clippy::op_ref)]
                    &mut |dst| *dst += &cr * a,
                    &mut |dst| ops::mul_add_with::<F>(dst, &cr, a.as_bytes()),
                );
                check_set(
                    &mut dst_slice_buf,
                    &mut dst_ops_buf,
                    "dst.set(CoeffRef * src)",
                    &mut |dst| dst.set(cr * a),
                    &mut |dst| ops::mul_into_with::<F>(dst, &cr, a.as_bytes()),
                );
            }
        }

        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst *= src",
            &mut |dst| *dst *= b,
            &mut |dst| ops::mul_elementwise_assign::<F>(dst, b.as_bytes()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst /= src",
            &mut |dst| *dst /= b,
            &mut |dst| ops::div_elementwise_assign::<F>(dst, b.as_bytes()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += -a",
            &mut |dst| *dst += -a,
            &mut |dst| ops::sub_assign::<F>(dst, a.as_bytes()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= -a",
            &mut |dst| *dst -= -a,
            &mut |dst| ops::add_assign::<F>(dst, a.as_bytes()),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += a - b",
            &mut |dst| *dst += a - b,
            &mut |dst| {
                ops::mul_add_gather::<F>(
                    dst,
                    &[Elem::<F>::ONE, -Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes()],
                );
            },
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= a - b",
            &mut |dst| *dst -= a - b,
            &mut |dst| {
                ops::mul_add_gather::<F>(
                    dst,
                    &[-Elem::<F>::ONE, Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes()],
                );
            },
        );

        // --- Out-of-place via dst.set(...) ---
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(-a)",
            &mut |dst| dst.set(-a),
            &mut |dst| ops::mul_into::<F>(dst, -Elem::<F>::ONE, a.as_bytes()),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(-(-a))",
            &mut |dst| dst.set(-(-a)),
            &mut |dst| ops::mul_into::<F>(dst, Elem::<F>::ONE, a.as_bytes()),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(-(c0 * a))",
            &mut |dst| dst.set(-(c0 * a)),
            &mut |dst| ops::mul_into::<F>(dst, -c0, a.as_bytes()),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(a - b)",
            &mut |dst| dst.set(a - b),
            &mut |dst| ops::sub_into::<F>(dst, a.as_bytes(), b.as_bytes()),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(-(a - b))",
            &mut |dst| dst.set(-(a - b)),
            &mut |dst| ops::sub_into::<F>(dst, b.as_bytes(), a.as_bytes()),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(a + b)",
            &mut |dst| dst.set(a + b),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[Elem::<F>::ONE, Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes()],
                );
            },
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(a * b)",
            &mut |dst| dst.set(a * b),
            &mut |dst| ops::mul_elementwise_into::<F>(dst, a.as_bytes(), b.as_bytes()),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(a / b)",
            &mut |dst| dst.set(a / b),
            &mut |dst| ops::div_elementwise_into::<F>(dst, a.as_bytes(), b.as_bytes()),
        );

        // --- Combinations (2..=8 terms, mixed +/-, parentheses, *= / += / -=) ---
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(a + c0 * b)",
            &mut |dst| dst.set(a + c0 * b),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[Elem::<F>::ONE, c0],
                    &[a.as_bytes(), b.as_bytes()],
                );
            },
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(c1 * a - c2 * b + s[2])",
            &mut |dst| dst.set(c1 * a - c2 * b + s[2]),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[c1, -c2, Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes(), s[2].as_bytes()],
                );
            },
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += c1 * a - c2 * b + s[2]",
            &mut |dst| *dst += c1 * a - c2 * b + s[2],
            &mut |dst| {
                ops::mul_add_gather::<F>(
                    dst,
                    &[c1, -c2, Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes(), s[2].as_bytes()],
                );
            },
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= c1 * a - c2 * b + s[2]",
            &mut |dst| *dst -= c1 * a - c2 * b + s[2],
            &mut |dst| {
                ops::mul_add_gather::<F>(
                    dst,
                    &[-c1, c2, -Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes(), s[2].as_bytes()],
                );
            },
        );

        // Parenthesized & Difference / NegSlice / Combination-Combination compositions up to 8 terms
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set((a - b) + (s[2] - s[3]))",
            &mut |dst| dst.set((a - b) + (s[2] - s[3])),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[
                        Elem::<F>::ONE,
                        -Elem::<F>::ONE,
                        Elem::<F>::ONE,
                        -Elem::<F>::ONE,
                    ],
                    &[a.as_bytes(), b.as_bytes(), s[2].as_bytes(), s[3].as_bytes()],
                );
            },
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(a - (b + c1 * s[2]))",
            &mut |dst| dst.set(a - (b + c1 * s[2])),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[Elem::<F>::ONE, -Elem::<F>::ONE, -c1],
                    &[a.as_bytes(), b.as_bytes(), s[2].as_bytes()],
                );
            },
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(-a + -(b - s[2]) + -(c1 * s[3]))",
            &mut |dst| dst.set(-a + (s[2] - b) + -(c1 * s[3])),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[-Elem::<F>::ONE, Elem::<F>::ONE, -Elem::<F>::ONE, -c1],
                    &[a.as_bytes(), s[2].as_bytes(), b.as_bytes(), s[3].as_bytes()],
                );
            },
        );

        // Full 8-term combinations (both left-to-right and balanced tree 4 + 4 and 2 + 6)
        let eight_srcs = [
            s[0].as_bytes(),
            s[1].as_bytes(),
            s[2].as_bytes(),
            s[3].as_bytes(),
            s[4].as_bytes(),
            s[5].as_bytes(),
            s[6].as_bytes(),
            s[7].as_bytes(),
        ];
        let eight_coeffs = [c1, -c2, c3, -c4, c5, -c6, c7, c8];
        let comb8: Combination<'_, F, 8> =
            c1 * s[0] - c2 * s[1] + c3 * s[2] - c4 * s[3] + c5 * s[4] - c6 * s[5]
                + c7 * s[6]
                + c8 * s[7];
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(8-term comb)",
            &mut |dst| dst.set(comb8),
            &mut |dst| ops::mul_into_gather::<F>(dst, &eight_coeffs, &eight_srcs),
        );
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst += 8-term comb",
            &mut |dst| *dst += comb8,
            &mut |dst| ops::mul_add_gather::<F>(dst, &eight_coeffs, &eight_srcs),
        );
        let neg_eight_coeffs = [-c1, c2, -c3, c4, -c5, c6, -c7, -c8];
        check_inplace(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "*dst -= 8-term comb",
            &mut |dst| *dst -= comb8,
            &mut |dst| ops::mul_add_gather::<F>(dst, &neg_eight_coeffs, &eight_srcs),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(4-term + 4-term)",
            &mut |dst| {
                dst.set(
                    (c1 * s[0] - c2 * s[1] + c3 * s[2] - c4 * s[3])
                        + (c5 * s[4] - c6 * s[5] + c7 * s[6] + c8 * s[7]),
                );
            },
            &mut |dst| ops::mul_into_gather::<F>(dst, &eight_coeffs, &eight_srcs),
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(6-term + (s6 - s7))",
            &mut |dst| {
                dst.set(
                    (c1 * s[0] - c2 * s[1] + c3 * s[2] - c4 * s[3] + c5 * s[4] - c6 * s[5])
                        + (s[6] - s[7]),
                );
            },
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[c1, -c2, c3, -c4, c5, -c6, Elem::<F>::ONE, -Elem::<F>::ONE],
                    &eight_srcs,
                );
            },
        );
        check_set(
            &mut dst_slice_buf,
            &mut dst_ops_buf,
            "dst.set(-(a + b))",
            &mut |dst| dst.set(-(a + b)),
            &mut |dst| {
                ops::mul_into_gather::<F>(
                    dst,
                    &[-Elem::<F>::ONE, -Elem::<F>::ONE],
                    &[a.as_bytes(), b.as_bytes()],
                );
            },
        );
    }
}

#[test]
fn operator_table_matches_ops_and_allocates_zero_across_all_families() {
    assert_eq!(P255::BYTES, 32);
    const {
        assert!(size_of::<Elem<P255>>() == 32);
        assert!(size_of::<<P255 as Field>::Raw>() == 32);
    }
    let _: Uint<4> = Elem::<P255>::ZERO.to_raw();

    #[cfg(miri)]
    {
        verify_operator_table_for::<Mersenne31>(&[0, 2], 0x1001);
        verify_operator_table_for::<Goldilocks>(&[0, 2], 0x1002);
        verify_operator_table_for::<Aes8>(&[0, 2], 0x1003);
        verify_operator_table_for::<Rijndael16>(&[0, 2], 0x1004);
        verify_operator_table_for::<QuadMersenne31>(&[0, 2], 0x1005);
        verify_operator_table_for::<Deg5>(&[0, 2], 0x1006);
        verify_operator_table_for::<Gf1Comp5>(&[0, 2], 0x1008);
        verify_operator_table_for::<P255>(&[0, 1], 0x100A);
    }
    #[cfg(not(miri))]
    {
        let lengths: &[usize] = &[0, 1, 2, 3, 5, 16, 17, 33, 65];
        verify_operator_table_for::<Mersenne31>(lengths, 0x1001);
        verify_operator_table_for::<Goldilocks>(lengths, 0x1002);
        verify_operator_table_for::<Aes8>(lengths, 0x1003);
        verify_operator_table_for::<Rijndael16>(lengths, 0x1004);
        verify_operator_table_for::<QuadMersenne31>(lengths, 0x1005);
        verify_operator_table_for::<Deg5>(lengths, 0x1006);
        verify_operator_table_for::<Deg12>(lengths, 0x1007);
        verify_operator_table_for::<Gf1Comp5>(lengths, 0x1008);
        verify_operator_table_for::<Gf1Comp13>(lengths, 0x1009);
        verify_operator_table_for::<P255>(&[0, 1, 2, 5, 17], 0x100A);
    }
}

// ---------------------------------------------------------------------------
// 2. View methods, indexing, chunks, byte-preserving copy, value PartialEq/Eq
// ---------------------------------------------------------------------------

fn check_view_methods_for<F: FieldBuffer>(seed: u64) {
    assert_send_sync::<FieldSlice<F>>();
    let elems = sample_elems::<F>(7, seed);
    let backing = pack_vec::<F>(&elems);
    let mut clone_backing = backing.clone();

    let view = FieldSlice::<F>::from_bytes(&backing);
    assert_eq!(view.len(), 7);
    assert!(!view.is_empty());
    assert_eq!(view.as_bytes(), backing.as_slice());
    for (i, &expected) in elems.iter().enumerate() {
        assert_eq!(view.decode_at(i), expected);
    }

    // Debug output omits internal raw byte dumps while formatting cleanly.
    let dbg = format!("{view:?}");
    assert!(dbg.contains("FieldSlice"), "unexpected Debug: {dbg}");

    // Element-indexed Index<Range<usize>> and split_at
    let sub = &view[2..5];
    assert_eq!(sub.len(), 3);
    for (i, &expected) in elems[2..5].iter().enumerate() {
        assert_eq!(sub.decode_at(i), expected);
    }
    assert!(view[4..4].is_empty());
    assert!(view[7..7].is_empty());

    let (l, r) = view.split_at(3);
    assert_eq!(l.len(), 3);
    assert_eq!(r.len(), 4);
    assert_eq!(l, &view[0..3]);
    assert_eq!(r, &view[3..7]);
    let (e_l, e_r) = view.split_at(0);
    assert!(e_l.is_empty());
    assert_eq!(e_r, view);
    let (f_l, f_r) = view.split_at(7);
    assert_eq!(f_l, view);
    assert!(f_r.is_empty());

    // chunks_exact: forward, DoubleEndedIterator, ExactSizeIterator, remainder, >len, usize::MAX
    let mut chunks = view.chunks_exact(2);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks.remainder(), &view[6..7]);
    assert_eq!(chunks.next(), Some(&view[0..2]));
    assert_eq!(chunks.next_back(), Some(&view[4..6]));
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks.next(), Some(&view[2..4]));
    assert_eq!(chunks.next(), None);
    assert_eq!(chunks.next_back(), None);

    let big_chunks = view.chunks_exact(10);
    assert_eq!(big_chunks.len(), 0);
    assert_eq!(big_chunks.remainder(), view);

    let max_chunks = view.chunks_exact(usize::MAX);
    assert_eq!(max_chunks.len(), 0);
    assert_eq!(max_chunks.remainder(), view);

    // Mutable view: encode_at, IndexMut, split_at_mut, chunks_exact_mut
    let mut_view = FieldSlice::<F>::from_bytes_mut(&mut clone_backing);
    assert_eq!(mut_view.as_bytes_mut().len(), 7 * F::BYTES);
    let replacement = elems[0] + Elem::<F>::ONE;
    mut_view.encode_at(0, replacement);
    assert_eq!(mut_view.decode_at(0), replacement);
    mut_view[1..3].copy_from(&view[5..7]);
    assert_eq!(&mut_view[1..3], &view[5..7]);

    let (ml, mr) = mut_view.split_at_mut(4);
    *ml += Elem::<F>::ONE;
    *mr -= Elem::<F>::ONE;
    for i in 0..4 {
        let base = if i == 0 {
            replacement
        } else if i == 1 {
            elems[5]
        } else if i == 2 {
            elems[6]
        } else {
            elems[3]
        };
        assert_eq!(mut_view.decode_at(i), base + Elem::<F>::ONE);
    }
    for (i, &orig) in elems.iter().enumerate().take(7).skip(4) {
        assert_eq!(mut_view.decode_at(i), orig - Elem::<F>::ONE);
    }

    let mut mchunks = mut_view.chunks_exact_mut(3);
    assert_eq!(mchunks.len(), 2);
    for chunk in &mut mchunks {
        *chunk *= elems[2];
    }
    let rem = mchunks.into_remainder();
    assert_eq!(rem.len(), 1);
    *rem += Elem::<F>::ONE;

    // Empty slice behaviors
    let mut empty_a_bytes = [];
    let empty_b_bytes = [];
    let empty_a = FieldSlice::<F>::from_bytes_mut(&mut empty_a_bytes);
    let empty_b = FieldSlice::<F>::from_bytes(&empty_b_bytes);
    assert_eq!(empty_a.len(), 0);
    assert!(empty_a.is_empty());
    assert_eq!(empty_a, empty_b);
    assert_ne!(empty_b, view);
    empty_a.copy_from(empty_b);
    empty_a.set(empty_b + empty_b);
    *empty_a += empty_b;
    *empty_a -= empty_b;
    *empty_a *= Elem::<F>::ZERO;
    *empty_a /= Elem::<F>::ZERO;
    assert_eq!(empty_a.chunks_exact(3).len(), 0);
    assert!(empty_a.chunks_exact(3).remainder().is_empty());

    // Original backing still matches `elems` when untouched
    assert_eq!(unpack_vec::<F>(&backing), elems);
}

#[test]
fn view_methods_and_empty_slices_work_across_families() {
    check_view_methods_for::<Mersenne31>(0x2001);
    check_view_methods_for::<Goldilocks>(0x2002);
    check_view_methods_for::<Aes8>(0x2003);
    check_view_methods_for::<Rijndael16>(0x2004);
    check_view_methods_for::<QuadMersenne31>(0x2005);
    check_view_methods_for::<Deg5>(0x2006);
    check_view_methods_for::<Deg12>(0x2007);
    check_view_methods_for::<Gf1Comp5>(0x2008);
    check_view_methods_for::<Gf1Comp13>(0x2009);
    check_view_methods_for::<P255>(0x200A);
}

#[test]
fn value_equality_and_byte_preserving_copy_on_non_canonical_lanes() {
    // 1. Mersenne31: `p` (0x7FFF_FFFF) == 0, `p + 5` (0x8000_0004) == 5
    let mut m31_alias = Vec::new();
    m31_alias.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    m31_alias.extend_from_slice(&0x8000_0004u32.to_le_bytes());
    let mut m31_canon = Vec::new();
    m31_canon.extend_from_slice(&0u32.to_le_bytes());
    m31_canon.extend_from_slice(&5u32.to_le_bytes());
    let mut m31_other = Vec::new();
    m31_other.extend_from_slice(&0u32.to_le_bytes());
    m31_other.extend_from_slice(&6u32.to_le_bytes());

    let s_alias = FieldSlice::<Mersenne31>::from_bytes(&m31_alias);
    let s_canon = FieldSlice::<Mersenne31>::from_bytes(&m31_canon);
    let s_other = FieldSlice::<Mersenne31>::from_bytes(&m31_other);
    assert_ne!(m31_alias, m31_canon);
    assert_eq!(s_alias, s_canon);
    assert_ne!(s_alias, s_other);
    // Different lengths never panic and compare unequal.
    assert_ne!(s_alias, &s_canon[0..1]);

    // copy_from preserves non-canonical bytes verbatim!
    let mut copied = vec![0u8; 8];
    let dst = FieldSlice::<Mersenne31>::from_bytes_mut(&mut copied);
    dst.copy_from(s_alias);
    assert_eq!(copied, m31_alias);

    // 2. Goldilocks: `p = 0xFFFF_FFFF_0000_0001` -> `p == 0`, `p + 3 == 3`
    let g_p = 0xFFFF_FFFF_0000_0001u64;
    let mut g_alias = Vec::new();
    g_alias.extend_from_slice(&g_p.to_le_bytes());
    g_alias.extend_from_slice(&(g_p + 3).to_le_bytes());
    let mut g_canon = Vec::new();
    g_canon.extend_from_slice(&0u64.to_le_bytes());
    g_canon.extend_from_slice(&3u64.to_le_bytes());
    assert_eq!(
        FieldSlice::<Goldilocks>::from_bytes(&g_alias),
        FieldSlice::<Goldilocks>::from_bytes(&g_canon)
    );

    // 3. QuadMersenne31: [p, p + 9] == [0, 9]
    let mut q_alias = Vec::new();
    q_alias.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    q_alias.extend_from_slice(&0x8000_0008u32.to_le_bytes());
    let mut q_canon = Vec::new();
    q_canon.extend_from_slice(&0u32.to_le_bytes());
    q_canon.extend_from_slice(&9u32.to_le_bytes());
    assert_eq!(
        FieldSlice::<QuadMersenne31>::from_bytes(&q_alias),
        FieldSlice::<QuadMersenne31>::from_bytes(&q_canon)
    );

    // 4. Masked binary (`Deg5`) and `Gf1Comp5`: dirty bits 5..8 ignored by PartialEq,
    // preserved by copy_from.
    let dirty_d5 = [0b1110_0101u8, 0b1010_0011u8];
    let clean_d5 = [0b0000_0101u8, 0b0000_0011u8];
    let s_dirty = FieldSlice::<Deg5>::from_bytes(&dirty_d5);
    let s_clean = FieldSlice::<Deg5>::from_bytes(&clean_d5);
    assert_eq!(s_dirty, s_clean);
    let mut d5_out = [0u8; 2];
    FieldSlice::<Deg5>::from_bytes_mut(&mut d5_out).copy_from(s_dirty);
    assert_eq!(d5_out, dirty_d5);

    assert_eq!(
        FieldSlice::<Gf1Comp5>::from_bytes(&dirty_d5),
        FieldSlice::<Gf1Comp5>::from_bytes(&clean_d5)
    );

    // 5. Wide prime `P255` (`Uint<4>`): `p` vs `0` and `p + 7` vs `7`
    let p255_zero_alias = <P255 as Field>::CHARACTERISTIC;
    let mut p255_alias = vec![0u8; 64];
    for i in 0..4 {
        p255_alias[i * 8..(i + 1) * 8].copy_from_slice(&p255_zero_alias.limb(i).to_le_bytes());
    }
    let mut p255_7 = p255_alias[..32].to_vec();
    p255_7[0] += 7; // 0xed + 7 = 0xf4, no carry
    p255_alias[32..].copy_from_slice(&p255_7);
    let mut p255_canon = vec![0u8; 64];
    p255_canon[32] = 7;
    assert_eq!(
        FieldSlice::<P255>::from_bytes(&p255_alias),
        FieldSlice::<P255>::from_bytes(&p255_canon)
    );

    // 6. Aliased lanes passed through `dst.set(...)` and `*dst += ...` match `ops::*`
    let mut dst_s = vec![0x5Au8; 8];
    let mut dst_o = vec![0x5Au8; 8];
    FieldSlice::<Mersenne31>::from_bytes_mut(&mut dst_s).set(s_alias + s_canon);
    ops::mul_into_gather::<Mersenne31>(
        &mut dst_o,
        &[Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::ONE],
        &[&m31_alias, &m31_canon],
    );
    assert_eq!(dst_s, dst_o);
    assert_eq!(
        FieldSlice::<Mersenne31>::from_bytes(&dst_s),
        FieldSlice::<Mersenne31>::from_bytes(&[0, 0, 0, 0, 10, 0, 0, 0])
    );

    // Unit/zero shortcuts on aliased inputs match `ops::mul_into`
    FieldSlice::<Mersenne31>::from_bytes_mut(&mut dst_s).set(Elem::<Mersenne31>::ONE * s_alias);
    ops::mul_into::<Mersenne31>(&mut dst_o, Elem::<Mersenne31>::ONE, &m31_alias);
    assert_eq!(dst_s, dst_o);

    FieldSlice::<Mersenne31>::from_bytes_mut(&mut dst_s).set(Elem::<Mersenne31>::ZERO * s_alias);
    ops::mul_into::<Mersenne31>(&mut dst_o, Elem::<Mersenne31>::ZERO, &m31_alias);
    assert_eq!(dst_s, dst_o);
}

// ---------------------------------------------------------------------------
// 3. E3 panics before mutation, unaligned buffers, and Miri stress cases
// ---------------------------------------------------------------------------

#[test]
fn e3_panics_before_mutation_and_descriptive_names() {
    // Partial byte widths
    let err = catch_unwind(|| {
        let _ = FieldSlice::<Mersenne31>::from_bytes(&[0u8; 7]);
    })
    .expect_err("partial byte buffer must panic");
    assert!(panic_message(err).contains("FieldSlice::from_bytes"));

    let mut partial = [0xA5u8; 5];
    let err = catch_unwind(AssertUnwindSafe(|| {
        let _ = FieldSlice::<Mersenne31>::from_bytes_mut(&mut partial);
    }))
    .expect_err("partial mut byte buffer must panic");
    assert!(panic_message(err).contains("FieldSlice::from_bytes_mut"));
    assert_eq!(partial, [0xA5u8; 5]);

    // Index / encode / split / chunks_exact panics
    let sentinel = [0x3Cu8; 8];
    let mut buf = sentinel;
    let s = FieldSlice::<Mersenne31>::from_bytes_mut(&mut buf);
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = s.decode_at(2);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            s.encode_at(2, Elem::<Mersenne31>::ONE);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = s.split_at(3);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = s.split_at_mut(3);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = s.chunks_exact(0);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = s.chunks_exact_mut(0);
        }))
        .is_err()
    );
    #[allow(clippy::reversed_empty_ranges)]
    {
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = &s[2..1];
            }))
            .is_err()
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = &mut s[2..1];
            }))
            .is_err()
        );
    }
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = &s[0..3];
        }))
        .is_err()
    );
    assert_eq!(buf, sentinel);

    // Mismatched lengths on copy_from, set, and compound assignments must NOT mutate dst
    let short_bytes = [1u8; 4];
    let ok_bytes = [2u8; 8];
    let short = FieldSlice::<Mersenne31>::from_bytes(&short_bytes);
    let ok = FieldSlice::<Mersenne31>::from_bytes(&ok_bytes);
    let zero = Elem::<Mersenne31>::ZERO;
    let prep_zero = ops::Coeff::<Mersenne31>::new(zero);

    let mut dst_buf = sentinel;
    let check_no_mutate = |buf: &mut [u8; 8], f: &mut dyn FnMut(&mut FieldSlice<Mersenne31>)| {
        *buf = sentinel;
        let res = catch_unwind(AssertUnwindSafe(|| {
            let dst = FieldSlice::<Mersenne31>::from_bytes_mut(buf);
            f(dst);
        }));
        assert!(res.is_err(), "expected panic on mismatched lengths");
        assert_eq!(*buf, sentinel, "panicking operation mutated destination");
    };

    check_no_mutate(&mut dst_buf, &mut |dst| dst.copy_from(short));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(ok - short));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(short - ok));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(ok + short));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(zero * short));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(&prep_zero * short));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(ok * short));
    check_no_mutate(&mut dst_buf, &mut |dst| dst.set(ok / short));
    check_no_mutate(&mut dst_buf, &mut |dst| *dst += short);
    check_no_mutate(&mut dst_buf, &mut |dst| *dst -= short);
    check_no_mutate(&mut dst_buf, &mut |dst| *dst *= short);
    check_no_mutate(&mut dst_buf, &mut |dst| *dst /= short);
    check_no_mutate(&mut dst_buf, &mut |dst| *dst += zero * short);
    check_no_mutate(&mut dst_buf, &mut |dst| *dst -= zero * short);
    check_no_mutate(&mut dst_buf, &mut |dst| *dst += &prep_zero * short);
    check_no_mutate(&mut dst_buf, &mut |dst| {
        *dst += zero * ok + zero * short;
    });
}

#[test]
fn unaligned_backing_and_disjoint_reborrows_miri_friendly() {
    // +1 byte unaligned offset inside larger aligned backing arrays (for 4-byte & 8-byte fields).
    let mut backing_dst = [0xEEu8; 1 + 5 * QuadMersenne31::BYTES + 3];
    let mut backing_a = [0xDDu8; 1 + 5 * QuadMersenne31::BYTES + 2];
    let mut backing_b = [0xCCu8; 1 + 5 * QuadMersenne31::BYTES + 1];

    let elems_a = sample_elems::<QuadMersenne31>(5, 0x3001);
    let elems_b = sample_elems::<QuadMersenne31>(5, 0x3002);
    ops::pack::<QuadMersenne31>(&mut backing_a[1..1 + 5 * 8], &elems_a);
    ops::pack::<QuadMersenne31>(&mut backing_b[1..1 + 5 * 8], &elems_b);

    let a = FieldSlice::<QuadMersenne31>::from_bytes(&backing_a[1..1 + 5 * 8]);
    let b = FieldSlice::<QuadMersenne31>::from_bytes(&backing_b[1..1 + 5 * 8]);
    let dst = FieldSlice::<QuadMersenne31>::from_bytes_mut(&mut backing_dst[1..1 + 5 * 8]);

    let c = Elem::<QuadMersenne31>::from_raw([7, 11]);
    dst.set(a + c * b);

    // Disjoint split_at_mut + IndexMut + encode_at + chunks_exact_mut
    let (left, right) = dst.split_at_mut(2);
    left[0..2].encode_at(1, elems_a[1]);
    *left += &a[0..2];
    *right -= c * &b[2..5];

    let mut chunks = right.chunks_exact_mut(2);
    if let Some(first_chunk) = chunks.next() {
        *first_chunk *= Elem::<QuadMersenne31>::I;
    }
    let rem = chunks.into_remainder();
    assert_eq!(rem.len(), 1);
    rem.encode_at(0, Elem::<QuadMersenne31>::ONE);

    // Additional unaligned +1-byte offset checks for copy_from, PartialEq, ElementwiseMul/Div,
    // Difference, and Combination under Miri.
    let mut unaligned_b2 = [0x77u8; 1 + 5 * QuadMersenne31::BYTES + 1];
    {
        let dst2 = FieldSlice::<QuadMersenne31>::from_bytes_mut(&mut unaligned_b2[1..1 + 5 * 8]);
        dst2.copy_from(a);
        assert_eq!(dst2, a);
        dst2.set(a * b);
        dst2.set(a / b);
        dst2.set(a - b);
        dst2.set(a + c * b - a);
    }
    assert_eq!(unaligned_b2[0], 0x77);
    assert_eq!(unaligned_b2[unaligned_b2.len() - 1], 0x77);

    // Check decoded values at known modified indices while `dst` is live.
    assert_eq!(dst.decode_at(4), Elem::<QuadMersenne31>::ONE);
    assert_eq!(dst.decode_at(0), (elems_a[0] + c * elems_b[0]) + elems_a[0]);
    assert_eq!(dst.decode_at(1), elems_a[1] + elems_a[1]);

    // Guard bytes around the +1 offset slice remain completely untouched.
    assert_eq!(backing_dst[0], 0xEE);
    assert_eq!(&backing_dst[1 + 5 * 8..], &[0xEE; 3]);
}

#[test]
fn mixed_lifetimes_compile_and_execute_cleanly() {
    let buf_a = pack_vec::<Mersenne31>(&sample_elems::<Mersenne31>(4, 0x4001));
    let long_a = FieldSlice::<Mersenne31>::from_bytes(&buf_a);
    let c1 = Elem::<Mersenne31>::from_raw(3);
    let c2 = Elem::<Mersenne31>::from_raw(5);
    let mut out_bytes = vec![0u8; 4 * Mersenne31::BYTES];
    let dst = FieldSlice::<Mersenne31>::from_bytes_mut(&mut out_bytes);

    {
        let buf_b = pack_vec::<Mersenne31>(&sample_elems::<Mersenne31>(4, 0x4002));
        let short_b = FieldSlice::<Mersenne31>::from_bytes(&buf_b);
        dst.set(long_a + short_b);
        dst.set(long_a - short_b);
        dst.set(long_a + c1 * short_b);
        dst.set(c1 * long_a + short_b);
        dst.set(long_a * short_b);
        dst.set(long_a / short_b);
        dst.set(c1 * long_a - c2 * short_b + long_a);
    }
    assert_eq!(dst.len(), 4);
}

// ---------------------------------------------------------------------------
// 4. Out-of-process rustc UI checks (compile-fail & diagnostics)
// ---------------------------------------------------------------------------

#[cfg(not(miri))]
mod rustc_ui_checks {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::OnceLock;

    struct RustcEnv {
        rustc: String,
        profile_dir: PathBuf,
        dep_dirs: Vec<PathBuf>,
        rlib: PathBuf,
    }

    fn derive_profile_dir(exe_dir: &Path) -> PathBuf {
        if exe_dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
            return exe_dir.parent().unwrap_or(exe_dir).to_path_buf();
        }
        if exe_dir.file_name().and_then(|n| n.to_str()) == Some("out") {
            let build_dir = exe_dir
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent);
            if matches!(
                build_dir
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str()),
                Some("build")
            ) {
                return build_dir
                    .and_then(Path::parent)
                    .unwrap_or(exe_dir)
                    .to_path_buf();
            }
        }
        exe_dir.to_path_buf()
    }

    fn build_rustc_cmd(
        rustc: &str,
        rlib: &Path,
        dep_dirs: &[PathBuf],
        out_path: &Path,
        src_path: &Path,
    ) -> Command {
        let mut cmd = Command::new(rustc);
        cmd.args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--extern",
            &format!("fgf={}", rlib.display()),
        ]);
        for dir in dep_dirs {
            cmd.arg("-L").arg(format!("dependency={}", dir.display()));
        }
        cmd.arg("-o").arg(out_path).arg(src_path);
        cmd
    }

    fn rustc_env() -> &'static RustcEnv {
        static ENV: OnceLock<RustcEnv> = OnceLock::new();
        ENV.get_or_init(|| {
            let exe = std::env::current_exe().expect("current_exe");
            let exe_dir = exe.parent().expect("exe parent dir");
            let profile_dir = derive_profile_dir(exe_dir);

            let rustc = if let Some(r) = std::env::var("RUSTC").ok().filter(|s| !s.is_empty()) {
                r
            } else if let Ok(tc) = std::env::var("RUSTUP_TOOLCHAIN") {
                let out = Command::new("rustup")
                    .args(["which", "--toolchain", &tc, "rustc"])
                    .output()
                    .expect("rustup which rustc");
                if out.status.success() {
                    String::from_utf8_lossy(&out.stdout).trim().to_string()
                } else {
                    String::from("rustc")
                }
            } else {
                String::from("rustc")
            };

            let mut dep_dirs = Vec::new();
            let mut candidates = Vec::new();

            let deps_dir = profile_dir.join("deps");
            if let Ok(deps_entries) = std::fs::read_dir(&deps_dir) {
                dep_dirs.push(deps_dir);
                for entry in deps_entries.flatten() {
                    let p = entry.path();
                    if matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("rlib" | "rmeta")
                    ) && p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libfgf-"))
                    {
                        candidates.push(p);
                    }
                }
            }

            if let Ok(pkg_entries) = std::fs::read_dir(profile_dir.join("build")) {
                for pkg in pkg_entries.flatten() {
                    let is_fgf_pkg = pkg.file_name().to_str() == Some("fgf");
                    let Ok(hash_entries) = std::fs::read_dir(pkg.path()) else {
                        continue;
                    };
                    for hash in hash_entries.flatten() {
                        let out = hash.path().join("out");
                        let Ok(out_entries) = std::fs::read_dir(&out) else {
                            continue;
                        };
                        let mut has_artifact = false;
                        for entry in out_entries.flatten() {
                            let p = entry.path();
                            let ext = p.extension().and_then(|e| e.to_str());
                            if matches!(ext, Some("rlib" | "rmeta" | "so" | "dylib" | "dll")) {
                                has_artifact = true;
                            }
                            if is_fgf_pkg
                                && matches!(ext, Some("rlib" | "rmeta"))
                                && p.file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.starts_with("libfgf-"))
                            {
                                candidates.push(p);
                            }
                        }
                        if has_artifact {
                            dep_dirs.push(out);
                        }
                    }
                }
            }

            candidates.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
            candidates.reverse();

            for unhashed in [
                profile_dir.join("libfgf.rmeta"),
                profile_dir.join("libfgf.rlib"),
            ] {
                if unhashed.is_file() {
                    candidates.push(unhashed);
                }
            }

            let scratch = profile_dir.join(format!("v5_field_slice_ui_{}", std::process::id()));
            std::fs::create_dir_all(&scratch).expect("create scratch");
            let probe_src = scratch.join("_probe.rs");
            let probe_out = scratch.join("lib_probe.rlib");
            std::fs::write(&probe_src, "use fgf::ops::FieldSlice;\n").expect("write probe");

            let candidate_count = candidates.len();
            let mut last_err = String::new();
            let matched = candidates
                .into_iter()
                .find(|rlib| {
                    match build_rustc_cmd(&rustc, rlib, &dep_dirs, &probe_out, &probe_src).output()
                    {
                        Ok(o) if o.status.success() => true,
                        Ok(o) => {
                            last_err = String::from_utf8_lossy(&o.stderr).into_owned();
                            false
                        }
                        Err(err) => {
                            last_err = err.to_string();
                            false
                        }
                    }
                })
                .unwrap_or_else(|| {
                    panic!(
                        "matching compiled libfgf-*.rlib for active rustc toolchain `{rustc}` \
                         (profile_dir={}, candidates={candidate_count}, dep_dirs={}):\n{last_err}",
                        profile_dir.display(),
                        dep_dirs.len()
                    )
                });

            let _ = std::fs::remove_file(&probe_src);
            let _ = std::fs::remove_file(&probe_out);

            RustcEnv {
                rustc,
                profile_dir,
                dep_dirs,
                rlib: matched,
            }
        })
    }

    fn compile_snippet(name: &str, code: &str, expect_ok: bool, expect_substrs: &[&str]) {
        let env = rustc_env();
        let scratch = env
            .profile_dir
            .join(format!("v5_field_slice_ui_{}", std::process::id()));
        std::fs::create_dir_all(&scratch).expect("create scratch");
        let src_path = scratch.join(format!("{name}.rs"));
        let out_path = scratch.join(format!("lib{name}.rlib"));
        std::fs::write(&src_path, code).expect("write snippet");

        let out = build_rustc_cmd(&env.rustc, &env.rlib, &env.dep_dirs, &out_path, &src_path)
            .output()
            .expect("spawn rustc");

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&out_path);

        let stderr = String::from_utf8_lossy(&out.stderr);
        if expect_ok {
            assert!(
                out.status.success(),
                "expected `{name}` to compile cleanly, got stderr:\n{stderr}"
            );
        } else {
            assert!(
                !out.status.success(),
                "expected `{name}` to FAIL compilation, but it succeeded!"
            );
            for substr in expect_substrs {
                assert!(
                    stderr.contains(substr),
                    "case `{name}` failed, but expected stderr to contain `{substr}`, got:\n{stderr}"
                );
            }
        }
    }

    #[test]
    fn field_slice_and_expr_ui_compile_fail_matrix() {
        // Generic `F: FieldBuffer` bound suffices without naming private traits.
        compile_snippet(
            "generic_field_buffer_only",
            r#"
use fgf::{Elem, FieldBuffer, FieldElem};
use fgf::ops::{Coeff, FieldSlice};

pub fn apply<F: FieldBuffer>(dst: &mut FieldSlice<F>, a: &FieldSlice<F>, b: &FieldSlice<F>, c: Elem<F>, p: &Coeff<F>) {
    dst.set(a + c * b);
    *dst += p * a;
    *dst -= c * b;
    *dst += Elem::<F>::ONE;
    *dst /= c;
}
"#,
            true,
            &[],
        );

        let fail_cases: &[(&str, &str, &[&str])] = &[
            (
                "gf1_rejected_with_bits_note",
                r#"
use fgf::binary::Gf1;
use fgf::ops::FieldSlice;
pub fn f(b: &[u8]) -> &FieldSlice<Gf1> {
    FieldSlice::<Gf1>::from_bytes(b)
}
"#,
                &["fgf::ops::bits"],
            ),
            (
                "no_deref_to_u8_slice",
                r#"
use core::ops::Deref;
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f<T: Deref<Target = [u8]> + ?Sized>(_: &T) {}
pub fn g(s: &FieldSlice<Aes8>) { f(s); }
"#,
                &["Deref"],
            ),
            (
                "no_deref_mut_to_u8_slice",
                r#"
use core::ops::DerefMut;
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f<T: DerefMut<Target = [u8]> + ?Sized>(_: &mut T) {}
pub fn g(s: &mut FieldSlice<Aes8>) { f(s); }
"#,
                &["Deref"],
            ),
            (
                "no_hash_impl",
                r#"
use core::hash::Hash;
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f<T: Hash + ?Sized>(_: &T) {}
pub fn g(s: &FieldSlice<Aes8>) { f(s); }
"#,
                &["Hash"],
            ),
            (
                "bare_slice_does_not_impl_expr",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(dst: &mut FieldSlice<Aes8>, src: &FieldSlice<Aes8>) {
    dst.set(src);
}
"#,
                &["Expr", "FieldSlice::copy_from"],
            ),
            (
                "sub_assign_prepared_scaled_rejected",
                r#"
use fgf::binary::Aes8;
use fgf::ops::{Coeff, FieldSlice};
pub fn f(dst: &mut FieldSlice<Aes8>, coeff: &Coeff<Aes8>, src: &FieldSlice<Aes8>) {
    *dst -= coeff * src;
}
"#,
                &["-="],
            ),
            (
                "combination_over_prepared_scaled_rejected_lhs",
                r#"
use fgf::binary::Aes8;
use fgf::ops::{Coeff, FieldSlice};
pub fn f(dst: &mut FieldSlice<Aes8>, coeff: &Coeff<Aes8>, a: &FieldSlice<Aes8>, b: &FieldSlice<Aes8>) {
    dst.set((coeff * a) + b);
}
"#,
                &["+"],
            ),
            (
                "combination_over_prepared_scaled_rejected_rhs",
                r#"
use fgf::binary::Aes8;
use fgf::ops::{Coeff, FieldSlice};
pub fn f(dst: &mut FieldSlice<Aes8>, coeff: &Coeff<Aes8>, a: &FieldSlice<Aes8>, b: &FieldSlice<Aes8>) {
    dst.set(a + (coeff * b));
}
"#,
                &["+"],
            ),
            (
                "nine_term_combination_emits_gather_diagnostic",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(dst: &mut FieldSlice<Aes8>, a: &FieldSlice<Aes8>) {
    dst.set(a + a + a + a + a + a + a + a + a);
}
"#,
                &[
                    "linear combinations support at most 8 terms",
                    "ops::mul_add_gather",
                    "ops::mul_into_gather",
                ],
            ),
            (
                "nine_term_tree_combination_emits_gather_diagnostic",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(dst: &mut FieldSlice<Aes8>, a: &FieldSlice<Aes8>) {
    let five = a + a + a + a + a;
    let four = a + a + a + a;
    dst.set(five + four);
}
"#,
                &[
                    "linear combinations support at most 8 terms",
                    "ops::mul_add_gather",
                    "ops::mul_into_gather",
                ],
            ),
            (
                "nine_term_prepend_combination_rejected",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(dst: &mut FieldSlice<Aes8>, a: &FieldSlice<Aes8>) {
    let eight = a + a + a + a + a + a + a + a;
    dst.set(a + eight);
}
"#,
                &["Combine"],
            ),
            (
                "nine_term_sub_combination_emits_gather_diagnostic",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(dst: &mut FieldSlice<Aes8>, a: &FieldSlice<Aes8>) {
    let eight = a + a + a + a + a + a + a + a;
    dst.set(eight - a);
}
"#,
                &[
                    "linear combinations support at most 8 terms",
                    "ops::mul_add_gather",
                    "ops::mul_into_gather",
                ],
            ),
            (
                "nine_term_bare_let_emits_gather_diagnostic",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(a: &FieldSlice<Aes8>) {
    let _ = a + a + a + a + a + a + a + a + a;
}
"#,
                &[
                    "linear combinations support at most 8 terms",
                    "ops::mul_add_gather",
                ],
            ),
            (
                "unrelated_type_added_to_combination_rejected",
                r#"
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(a: &FieldSlice<Aes8>) {
    let _ = (a + a) + 42i32;
}
"#,
                &["E0277"],
            ),
            (
                "combine_with_direct_e0277_emits_gather_diagnostic",
                r#"
use fgf::FieldBuffer;
use fgf::binary::Aes8;
use fgf::ops::{CombineWith, FieldSlice};
fn require_combine<'a, F: FieldBuffer, C: CombineWith<'a, F, 1>>(_: C) {}
pub fn f(a: &FieldSlice<Aes8>) {
    let eight = a + a + a + a + a + a + a + a;
    require_combine(eight);
}
"#,
                &[
                    "linear combinations support at most 8 terms",
                    "ops::mul_add_gather",
                    "ops::mul_into_gather",
                ],
            ),
            (
                "wrong_operand_order_slice_times_elem",
                r#"
use fgf::Elem;
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(src: &FieldSlice<Aes8>, c: Elem<Aes8>) {
    let _ = src * c;
}
"#,
                &["*"],
            ),
            (
                "wrong_operand_order_slice_times_coeff",
                r#"
use fgf::binary::Aes8;
use fgf::ops::{Coeff, FieldSlice};
pub fn f(src: &FieldSlice<Aes8>, c: &Coeff<Aes8>) {
    let _ = src * c;
}
"#,
                &["*"],
            ),
            (
                "unused_must_use_combination",
                r#"
#![deny(unused_must_use)]
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(a: &FieldSlice<Aes8>, b: &FieldSlice<Aes8>) {
    a + b;
}
"#,
                &["must be used"],
            ),
            (
                "unused_must_use_scaled_and_diff",
                r#"
#![deny(unused_must_use)]
use fgf::Elem;
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(a: &FieldSlice<Aes8>, b: &FieldSlice<Aes8>, c: Elem<Aes8>) {
    c * a;
    a - b;
}
"#,
                &["must be used"],
            ),
            (
                "expr_trait_is_sealed",
                r#"
use fgf::FieldBuffer;
use fgf::ops::Expr;
struct Foreign;
impl<F: FieldBuffer> Expr<F> for Foreign {}
"#,
                &["Sealed"],
            ),
            (
                "expr_eval_method_is_private_to_external_generic",
                r#"
use fgf::FieldBuffer;
use fgf::ops::{Expr, FieldSlice};
pub fn f<F: FieldBuffer, E: Expr<F>>(e: E, dst: &mut FieldSlice<F>) {
    e.eval_into(dst, ());
}
"#,
                &["eval_into"],
            ),
            (
                "combine_with_trait_is_sealed",
                r#"
use fgf::FieldBuffer;
use fgf::ops::CombineWith;
struct Foreign;
impl<'a, F: FieldBuffer> CombineWith<'a, F, 1> for Foreign {
    type Output = Foreign;
}
"#,
                &["Sealed"],
            ),
            (
                "no_butterfly_methods_on_field_slice",
                r#"
use fgf::Elem;
use fgf::binary::Aes8;
use fgf::ops::FieldSlice;
pub fn f(s: &mut FieldSlice<Aes8>, o: &mut FieldSlice<Aes8>, w: Elem<Aes8>) {
    s.butterfly_dit_assign(o, w);
}
"#,
                &["butterfly_dit_assign"],
            ),
        ];

        for &(name, code, substrs) in fail_cases {
            compile_snippet(name, code, false, substrs);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Debug, Clone, iterator methods, CoeffVec/Matrix paths, & all Add/Sub ops
// ---------------------------------------------------------------------------

fn verify_debug_clone_and_coeff_paths<F: FieldBuffer>(seed: u64) {
    let elems = sample_elems::<F>(6, seed);
    let buf_a = pack_vec::<F>(&elems);
    let buf_b = pack_vec::<F>(&sample_elems::<F>(6, seed ^ 0x55AA));
    let mut buf_mut = buf_a.clone();
    let view_a = FieldSlice::<F>::from_bytes(&buf_a);
    let view_b = FieldSlice::<F>::from_bytes(&buf_b);
    let mut_view = FieldSlice::<F>::from_bytes_mut(&mut buf_mut);

    let chunks = view_a.chunks_exact(2);
    let chunks_clone = chunks.clone();
    assert!(format!("{chunks:?}").contains("ChunksExact"));
    assert!(format!("{chunks_clone:?}").contains("ChunksExact"));
    let mchunks = mut_view.chunks_exact_mut(2);
    assert!(format!("{mchunks:?}").contains("ChunksExactMut"));

    let c = elems[2];
    let neg = -view_a;
    let scaled = c * view_a;
    let diff = view_a - view_b;
    let emul = view_a * view_b;
    let ediv = view_a / view_b;
    let comb = view_a + view_b;
    assert!(format!("{neg:?}").contains("NegSlice"));
    assert!(format!("{scaled:?}").contains("Scaled"));
    assert!(format!("{diff:?}").contains("Difference"));
    assert!(format!("{emul:?}").contains("ElementwiseMul"));
    assert!(format!("{ediv:?}").contains("ElementwiseDiv"));
    assert!(format!("{comb:?}").contains("Combination"));

    let prep = ops::Coeff::<F>::new(c);
    let prep_clone = prep.clone();
    assert_eq!(prep.value(), prep_clone.value());
    assert_eq!(
        <ops::Coeff<F> as ops::PreparedCoefficient<F>>::value(&prep),
        c
    );
    assert!(format!("{prep:?}").contains("Coeff"));
    let pscaled = &prep * view_a;
    assert!(format!("{pscaled:?}").contains("PreparedScaled"));

    #[cfg(feature = "alloc")]
    {
        let cvec = ops::CoeffVec::<F>::new(&elems[..4]);
        let cvec_clone = cvec.clone();
        assert_eq!(cvec.len(), 4);
        assert!(!cvec.is_empty());
        assert_eq!(cvec.values().collect::<Vec<_>>(), elems[..4]);
        assert_eq!(
            cvec.coeffs().map(ops::CoeffRef::value).collect::<Vec<_>>(),
            elems[..4]
        );
        assert_eq!(cvec_clone.values().collect::<Vec<_>>(), elems[..4]);
        assert!(format!("{cvec:?}").contains("CoeffVec"));

        let cvref = cvec.as_ref();
        assert!(format!("{cvref:?}").contains("CoeffVecRef"));
        assert_eq!(cvref.len(), 4);
        assert!(!cvref.is_empty());
        assert_eq!(cvref.values().collect::<Vec<_>>(), elems[..4]);
        assert_eq!(
            cvref
                .into_coeffs()
                .map(ops::CoeffRef::value)
                .collect::<Vec<_>>(),
            elems[..4]
        );

        let cref = cvec.get(1).expect("in-bounds CoeffRef");
        assert!(format!("{cref:?}").contains("CoeffRef"));
        assert_eq!(
            <ops::CoeffRef<'_, F> as ops::PreparedCoefficient<F>>::value(&cref),
            elems[1]
        );
        let pscaled_ref = cref * view_a;
        assert!(format!("{pscaled_ref:?}").contains("PreparedScaled"));

        let empty_cv = ops::CoeffVec::<F>::new(&[]);
        assert!(empty_cv.is_empty());
        assert!(empty_cv.as_ref().is_empty());
        assert!(empty_cv.get(0).is_none());

        // Exercise CoeffVecRef through prepared scatter/gather/butterfly ops.
        let mut scatter_rows = vec![0u8; 4 * buf_a.len()];
        ops::mul_into_scatter::<F>(&mut scatter_rows, buf_a.len(), &elems[..4], &buf_a);
        ops::mul_add_scatter_with::<F>(&mut scatter_rows, buf_a.len(), cvref, &buf_b);
        let mut gather_dst = vec![0u8; buf_a.len()];
        let row_refs: [&[u8]; 4] = [&buf_a, &buf_b, &buf_a, &buf_b];
        ops::mul_into_gather_with::<F>(&mut gather_dst, cvref, &row_refs);
        ops::mul_add_gather_with::<F>(&mut gather_dst, cvref, &row_refs);

        let mut lo = vec![0u8; 4 * buf_a.len()];
        let mut hi = vec![0u8; 4 * buf_a.len()];
        ops::butterfly_dit_assign_rows_with::<F>(&mut lo, &mut hi, buf_a.len(), cvref);
        ops::butterfly_dif_assign_rows_with::<F>(&mut lo, &mut hi, buf_a.len(), cvref);

        // CoeffMatrix Clone, Debug, methods, and matrix ops.
        let mat = ops::CoeffMatrix::<F>::from_source_major(2, 2, &elems[..4]);
        let mat_clone = mat.clone();
        assert_eq!(mat.source_count(), 2);
        assert_eq!(mat.output_count(), 2);
        assert_eq!(mat.len(), 4);
        assert!(!mat.is_empty());
        assert_eq!(mat.to_source_major(), elems[..4]);
        assert_eq!(mat_clone.to_source_major(), elems[..4]);
        assert!(format!("{mat:?}").contains("CoeffMatrix"));
        assert!(mat.get_at(1, 1).is_some());
        assert!(mat.source(1).is_some());

        let empty_mat = ops::CoeffMatrix::<F>::from_source_major(0, 0, &[]);
        assert!(empty_mat.is_empty());
        assert_eq!(empty_mat.len(), 0);

        let row_len = buf_a.len();
        let mut slab = vec![0u8; 2 * row_len];
        ops::mul_into_matrix::<F>(
            &mut slab,
            row_len,
            2,
            &[(&elems[0..2], &buf_a), (&elems[2..4], &buf_b)],
        );
        ops::mul_add_matrix::<F>(
            &mut slab,
            row_len,
            2,
            &[(&elems[0..2], &buf_a), (&elems[2..4], &buf_b)],
        );
        let mut slab_with = vec![0u8; 2 * row_len];
        ops::mul_into_matrix_with::<F>(&mut slab_with, row_len, &mat, &[&buf_a, &buf_b]);
        ops::mul_add_matrix_with::<F>(&mut slab_with, row_len, &mat, &[&buf_a, &buf_b]);
        assert_eq!(slab, slab_with);

        let mut r0 = vec![0u8; row_len];
        let mut r1 = vec![0u8; row_len];
        {
            let mut dsts: [&mut [u8]; 2] = [&mut r0, &mut r1];
            ops::mul_into_matrix_rows_with::<F>(&mut dsts, &mat, &[&buf_a, &buf_b]);
            ops::mul_add_matrix_rows_with::<F>(&mut dsts, &mat, &[&buf_a, &buf_b]);
        }
        assert_eq!([r0.as_slice(), r1.as_slice()].concat(), slab);
    }
}

#[test]
fn debug_clone_and_coeff_paths_across_fields() {
    verify_debug_clone_and_coeff_paths::<Mersenne31>(0x5101);
    verify_debug_clone_and_coeff_paths::<Aes8>(0x5102);
    verify_debug_clone_and_coeff_paths::<Rijndael16>(0x5103);
    verify_debug_clone_and_coeff_paths::<QuadMersenne31>(0x5104);
    verify_debug_clone_and_coeff_paths::<Deg5>(0x5105);
}

fn verify_chunks_exact_iterator_methods<F: FieldBuffer>(seed: u64) {
    let elems = sample_elems::<F>(9, seed);
    let buf = pack_vec::<F>(&elems);
    let view = FieldSlice::<F>::from_bytes(&buf);

    let mut it = view.chunks_exact(2);
    assert_eq!(it.size_hint(), (4, Some(4)));
    assert_eq!(it.len(), 4);
    assert_eq!(it.next(), Some(&view[0..2]));
    assert_eq!(it.next_back(), Some(&view[6..8]));
    assert_eq!(it.size_hint(), (2, Some(2)));
    assert_eq!(it.next(), Some(&view[2..4]));
    assert_eq!(it.next(), Some(&view[4..6]));
    assert_eq!(it.next(), None);
    assert_eq!(it.remainder(), &view[8..9]);

    assert_eq!(view.chunks_exact(2).count(), 4);
    assert_eq!(view.chunks_exact(2).last(), Some(&view[6..8]));
    assert_eq!(view.chunks_exact(2).nth(2), Some(&view[4..6]));
    let mut it_back = view.chunks_exact(2);
    assert_eq!(it_back.nth_back(1), Some(&view[4..6]));
    assert_eq!(it_back.nth_back(5), None);

    let mut mut_buf = buf.clone();
    {
        let mut_view = FieldSlice::<F>::from_bytes_mut(&mut mut_buf);
        let mut mit = mut_view.chunks_exact_mut(2);
        assert_eq!(mit.size_hint(), (4, Some(4)));
        assert_eq!(mit.len(), 4);
        let first = mit.next().expect("first chunk");
        *first += Elem::<F>::ONE;
        let back = mit.next_back().expect("fourth chunk");
        *back += Elem::<F>::ONE;
        assert_eq!(mit.size_hint(), (2, Some(2)));
        let second = mit.next().expect("second chunk");
        *second += Elem::<F>::ONE;
        let third = mit.next().expect("third chunk");
        *third += Elem::<F>::ONE;
        assert!(mit.next().is_none());
        let rem = mit.into_remainder();
        *rem += Elem::<F>::ONE;
    }
    let updated = unpack_vec::<F>(&mut_buf);
    for (got, orig) in updated.iter().zip(&elems) {
        assert_eq!(*got, *orig + Elem::<F>::ONE);
    }

    let mut mb = buf.clone();
    assert_eq!(
        FieldSlice::<F>::from_bytes_mut(&mut mb)
            .chunks_exact_mut(2)
            .count(),
        4
    );
    assert!(
        FieldSlice::<F>::from_bytes_mut(&mut mb)
            .chunks_exact_mut(2)
            .nth(2)
            .is_some()
    );
    let last_slice = FieldSlice::<F>::from_bytes_mut(&mut mb)
        .chunks_exact_mut(2)
        .last()
        .expect("last mut chunk");
    *last_slice *= Elem::<F>::ZERO;
    assert_eq!(
        FieldSlice::<F>::from_bytes(&mb[6 * F::BYTES..8 * F::BYTES]),
        FieldSlice::<F>::from_bytes(&vec![0u8; 2 * F::BYTES])
    );

    let mut mb2 = buf;
    let mv2 = FieldSlice::<F>::from_bytes_mut(&mut mb2);
    let mut mit_back = mv2.chunks_exact_mut(2);
    assert!(mit_back.nth_back(1).is_some());
    assert!(mit_back.nth_back(5).is_none());
}

#[test]
fn chunks_exact_and_mut_cover_all_iterator_methods() {
    verify_chunks_exact_iterator_methods::<Mersenne31>(0x5201);
    verify_chunks_exact_iterator_methods::<Aes8>(0x5202);
}

#[allow(clippy::too_many_lines)]
fn verify_all_expr_add_sub_combinations<F: FieldBuffer>(seed: u64) {
    let len = 4usize;
    let pool = sample_elems::<F>(10, seed);
    let c0 = pool[2];
    let c1 = pool[4];
    let c2 = pool[5];
    let c3 = pool[6];
    let c4 = pool[7];
    let c5 = pool[8];
    let c6 = pool[9];
    let c7 = pool[2] + Elem::<F>::ONE;
    let one = Elem::<F>::ONE;

    let srcs_bytes: Vec<Vec<u8>> = (0..8)
        .map(|i| pack_vec::<F>(&sample_elems::<F>(len, seed + 0x100 * (i as u64 + 1))))
        .collect();
    let s: Vec<&FieldSlice<F>> = srcs_bytes
        .iter()
        .map(|b| FieldSlice::<F>::from_bytes(b))
        .collect();

    let mut dst_s = vec![0u8; len * F::BYTES];
    let mut dst_o = vec![0u8; len * F::BYTES];
    let check_expr = |dst_s: &mut [u8],
                      dst_o: &mut [u8],
                      label: &str,
                      coeffs: &[Elem<F>],
                      terms: &[&FieldSlice<F>],
                      build: &mut dyn FnMut(&mut FieldSlice<F>)| {
        let raw_terms: Vec<&[u8]> = terms.iter().map(|t| t.as_bytes()).collect();
        ops::mul_into_gather::<F>(dst_o, coeffs, &raw_terms);
        dst_s.fill(0x5A);
        let allocs = alloc_counter::count_allocations(|| {
            build(FieldSlice::<F>::from_bytes_mut(dst_s));
        });
        assert_eq!(allocs, 0, "{label}: allocated");
        assert_eq!(dst_s, dst_o, "{label}: mismatch");
    };

    // --- All 1-term pairs: Slice, NegSlice, Scaled ---
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S + S",
        &[one, one],
        &[s[0], s[1]],
        &mut |d| d.set(s[0] + s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S - S",
        &[one, -one],
        &[s[0], s[1]],
        &mut |d| d.set(s[0] - s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S + Neg",
        &[one, -one],
        &[s[0], s[1]],
        &mut |d| d.set(s[0] + (-s[1])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S - Neg",
        &[one, one],
        &[s[0], s[1]],
        &mut |d| d.set(s[0] - (-s[1])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S + Sc",
        &[one, c0],
        &[s[0], s[1]],
        &mut |d| d.set(s[0] + c0 * s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S - Sc",
        &[one, -c0],
        &[s[0], s[1]],
        &mut |d| d.set(s[0] - c0 * s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg + S",
        &[-one, one],
        &[s[0], s[1]],
        &mut |d| d.set((-s[0]) + s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg - S",
        &[-one, -one],
        &[s[0], s[1]],
        &mut |d| d.set((-s[0]) - s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg + Neg",
        &[-one, -one],
        &[s[0], s[1]],
        &mut |d| d.set((-s[0]) + (-s[1])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg - Neg",
        &[-one, one],
        &[s[0], s[1]],
        &mut |d| d.set((-s[0]) - (-s[1])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg + Sc",
        &[-one, c0],
        &[s[0], s[1]],
        &mut |d| d.set((-s[0]) + c0 * s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg - Sc",
        &[-one, -c0],
        &[s[0], s[1]],
        &mut |d| d.set((-s[0]) - c0 * s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc + S",
        &[c0, one],
        &[s[0], s[1]],
        &mut |d| d.set(c0 * s[0] + s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc - S",
        &[c0, -one],
        &[s[0], s[1]],
        &mut |d| d.set(c0 * s[0] - s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc + Neg",
        &[c0, -one],
        &[s[0], s[1]],
        &mut |d| d.set(c0 * s[0] + (-s[1])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc - Neg",
        &[c0, one],
        &[s[0], s[1]],
        &mut |d| d.set(c0 * s[0] - (-s[1])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc + Sc",
        &[c0, c1],
        &[s[0], s[1]],
        &mut |d| d.set(c0 * s[0] + c1 * s[1]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc - Sc",
        &[c0, -c1],
        &[s[0], s[1]],
        &mut |d| d.set(c0 * s[0] - c1 * s[1]),
    );

    // --- 1-term +/- Difference ---
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S + Diff",
        &[one, one, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(s[0] + (s[1] - s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S - Diff",
        &[one, -one, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(s[0] - (s[1] - s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg + Diff",
        &[-one, one, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((-s[0]) + (s[1] - s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg - Diff",
        &[-one, -one, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((-s[0]) - (s[1] - s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc + Diff",
        &[c0, one, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(c0 * s[0] + (s[1] - s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc - Diff",
        &[c0, -one, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(c0 * s[0] - (s[1] - s[2])),
    );

    // --- Difference +/- 1-term ---
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + S",
        &[one, -one, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((s[0] - s[1]) + s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - S",
        &[one, -one, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((s[0] - s[1]) - s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + Neg",
        &[one, -one, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((s[0] - s[1]) + (-s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - Neg",
        &[one, -one, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((s[0] - s[1]) - (-s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + Sc",
        &[one, -one, c0],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((s[0] - s[1]) + c0 * s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - Sc",
        &[one, -one, -c0],
        &[s[0], s[1], s[2]],
        &mut |d| d.set((s[0] - s[1]) - c0 * s[2]),
    );

    // --- Difference +/- Difference and Difference +/- Combination ---
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + Diff",
        &[one, -one, one, -one],
        &[s[0], s[1], s[2], s[3]],
        &mut |d| d.set((s[0] - s[1]) + (s[2] - s[3])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - Diff",
        &[one, -one, -one, one],
        &[s[0], s[1], s[2], s[3]],
        &mut |d| d.set((s[0] - s[1]) - (s[2] - s[3])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + Comb2",
        &[one, -one, c0, c1],
        &[s[0], s[1], s[2], s[3]],
        &mut |d| d.set((s[0] - s[1]) + (c0 * s[2] + c1 * s[3])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - Comb2",
        &[one, -one, -c0, -c1],
        &[s[0], s[1], s[2], s[3]],
        &mut |d| d.set((s[0] - s[1]) - (c0 * s[2] + c1 * s[3])),
    );

    // --- 1-term +/- Combination<M> (join_prepend for M = 2..=7) and Combination<N> +/- Rhs (join_append for all (N, M)) ---
    let k2 = c0 * s[0] + c1 * s[1];
    let k3 = k2 + c2 * s[2];
    let k4 = k3 + c3 * s[3];
    let k5 = k4 + c4 * s[4];
    let k6 = k5 + c5 * s[5];
    let k7 = k6 + c6 * s[6];

    // Combination<N> +/- {S, Neg, Sc, Diff}
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + S",
        &[c0, c1, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(k2 + s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 - S",
        &[c0, c1, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(k2 - s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Neg",
        &[c0, c1, -one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(k2 + (-s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 - Neg",
        &[c0, c1, one],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(k2 - (-s[2])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Sc",
        &[c0, c1, c2],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(k2 + c2 * s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 - Sc",
        &[c0, c1, -c2],
        &[s[0], s[1], s[2]],
        &mut |d| d.set(k2 - c2 * s[2]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Diff",
        &[c0, c1, one, -one],
        &[s[0], s[1], s[2], s[3]],
        &mut |d| d.set(k2 + (s[2] - s[3])),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 - Diff",
        &[c0, c1, -one, one],
        &[s[0], s[1], s[2], s[3]],
        &mut |d| d.set(k2 - (s[2] - s[3])),
    );

    // Prepend 1-term onto M=2..=7:
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S + Comb2",
        &[one, c0, c1],
        &[s[7], s[0], s[1]],
        &mut |d| d.set(s[7] + k2),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Neg + Comb3",
        &[-one, c0, c1, c2],
        &[s[7], s[0], s[1], s[2]],
        &mut |d| d.set((-s[7]) + k3),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc - Comb4",
        &[c7, -c0, -c1, -c2, -c3],
        &[s[7], s[0], s[1], s[2], s[3]],
        &mut |d| d.set(c7 * s[7] - k4),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S - Comb5",
        &[one, -c0, -c1, -c2, -c3, -c4],
        &[s[7], s[0], s[1], s[2], s[3], s[4]],
        &mut |d| d.set(s[7] - k5),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Sc + Comb6",
        &[c7, c0, c1, c2, c3, c4, c5],
        &[s[7], s[0], s[1], s[2], s[3], s[4], s[5]],
        &mut |d| d.set(c7 * s[7] + k6),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "S + Comb7",
        &[one, c0, c1, c2, c3, c4, c5, c6],
        &[s[7], s[0], s[1], s[2], s[3], s[4], s[5], s[6]],
        &mut |d| d.set(s[7] + k7),
    );

    // Prepend Diff onto M=3..=6:
    let diff = s[6] - s[7];
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + Comb3",
        &[one, -one, c0, c1, c2],
        &[s[6], s[7], s[0], s[1], s[2]],
        &mut |d| d.set(diff + k3),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - Comb4",
        &[one, -one, -c0, -c1, -c2, -c3],
        &[s[6], s[7], s[0], s[1], s[2], s[3]],
        &mut |d| d.set(diff - k4),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff + Comb5",
        &[one, -one, c0, c1, c2, c3, c4],
        &[s[6], s[7], s[0], s[1], s[2], s[3], s[4]],
        &mut |d| d.set(diff + k5),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Diff - Comb6",
        &[one, -one, -c0, -c1, -c2, -c3, -c4, -c5],
        &[s[6], s[7], s[0], s[1], s[2], s[3], s[4], s[5]],
        &mut |d| d.set(diff - k6),
    );

    // Append all remaining (N, M) sizes in impl_combine!:
    let rhs2 = c6 * s[6] + c7 * s[7];
    let rhs3 = c5 * s[5] + c6 * s[6] + c7 * s[7];
    let rhs4 = c4 * s[4] + c5 * s[5] + c6 * s[6] + c7 * s[7];
    let rhs5 = c3 * s[3] + c4 * s[4] + c5 * s[5] + c6 * s[6] + c7 * s[7];
    let rhs6 = c2 * s[2] + c3 * s[3] + c4 * s[4] + c5 * s[5] + c6 * s[6] + c7 * s[7];

    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb7 + S",
        &[c0, c1, c2, c3, c4, c5, c6, one],
        &[s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k7 + s[7]),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Comb2",
        &[c0, c1, c6, c7],
        &[s[0], s[1], s[6], s[7]],
        &mut |d| d.set(k2 + rhs2),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb3 - Comb2",
        &[c0, c1, c2, -c6, -c7],
        &[s[0], s[1], s[2], s[6], s[7]],
        &mut |d| d.set(k3 - rhs2),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb4 + Comb2",
        &[c0, c1, c2, c3, c6, c7],
        &[s[0], s[1], s[2], s[3], s[6], s[7]],
        &mut |d| d.set(k4 + rhs2),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb5 - Comb2",
        &[c0, c1, c2, c3, c4, -c6, -c7],
        &[s[0], s[1], s[2], s[3], s[4], s[6], s[7]],
        &mut |d| d.set(k5 - rhs2),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb6 + Comb2",
        &[c0, c1, c2, c3, c4, c5, c6, c7],
        &[s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k6 + rhs2),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Comb3",
        &[c0, c1, c5, c6, c7],
        &[s[0], s[1], s[5], s[6], s[7]],
        &mut |d| d.set(k2 + rhs3),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb3 + Comb3",
        &[c0, c1, c2, c5, c6, c7],
        &[s[0], s[1], s[2], s[5], s[6], s[7]],
        &mut |d| d.set(k3 + rhs3),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb4 - Comb3",
        &[c0, c1, c2, c3, -c5, -c6, -c7],
        &[s[0], s[1], s[2], s[3], s[5], s[6], s[7]],
        &mut |d| d.set(k4 - rhs3),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb5 + Comb3",
        &[c0, c1, c2, c3, c4, c5, c6, c7],
        &[s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k5 + rhs3),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Comb4",
        &[c0, c1, c4, c5, c6, c7],
        &[s[0], s[1], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k2 + rhs4),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb3 - Comb4",
        &[c0, c1, c2, -c4, -c5, -c6, -c7],
        &[s[0], s[1], s[2], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k3 - rhs4),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb4 + Comb4",
        &[c0, c1, c2, c3, c4, c5, c6, c7],
        &[s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k4 + rhs4),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Comb5",
        &[c0, c1, c3, c4, c5, c6, c7],
        &[s[0], s[1], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k2 + rhs5),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb3 - Comb5",
        &[c0, c1, c2, -c3, -c4, -c5, -c6, -c7],
        &[s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k3 - rhs5),
    );
    check_expr(
        &mut dst_s,
        &mut dst_o,
        "Comb2 + Comb6",
        &[c0, c1, c2, c3, c4, c5, c6, c7],
        &[s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]],
        &mut |d| d.set(k2 + rhs6),
    );
}

#[test]
fn every_expr_add_and_sub_operator_overload_works() {
    verify_all_expr_add_sub_combinations::<Mersenne31>(0x5301);
    verify_all_expr_add_sub_combinations::<Aes8>(0x5302);
}

// Keep `Combination` explicitly checked as exported from `fgf::ops`.
const fn _assert_comb_export<'a, F: FieldBuffer>() -> Option<Combination<'a, F, 2>> {
    None
}
