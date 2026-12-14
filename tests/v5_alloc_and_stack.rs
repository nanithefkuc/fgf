// Copyright (C) 2026
//
// Wave 7 (UOW-11a): Allocator instrumentation (cold unconditional + warmed
// steady-state zero-allocation proofs) and strict bounded-stack execution
// checks across maximum launch widths.

#![cfg(feature = "std")]
#![deny(unsafe_code)]
#![deny(long_running_const_eval)]
#![allow(missing_docs)]

use core::fmt::{self, Write as _};
use core::mem::size_of;
use std::process::Command;
use std::sync::Mutex;

use fgf::binary::{Aes8, FanPaar8, FanPaar64, Gf1, Rijndael16, Rijndael64, Rs8};
use fgf::extension::QuadMersenne31;
use fgf::maps::{Embedding, Isomorphism};
use fgf::ops::{Coeff, CoeffMatrix, CoeffVec, FieldSlice, bits};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, Integer, Nat, Uint, ops};

// ---------------------------------------------------------------------------
// Counting global allocator (ONLY unsafe block allowed in this test binary)
// ---------------------------------------------------------------------------

mod counting_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    pub(super) struct CountingAllocator;

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
        static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    }

    #[inline]
    fn record_alloc(size: usize) {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(size)));
            }
        });
    }

    #[allow(unsafe_code)]
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record_alloc(layout.size());
            // SAFETY: Forwards the allocation request unchanged to `System`.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record_alloc(layout.size());
            // SAFETY: Forwards the zeroed allocation request unchanged to `System`.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: Pointer and layout originate from `System` in `alloc`/`alloc_zeroed`/`realloc`.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record_alloc(new_size);
            // SAFETY: Forwards the reallocation request unchanged to `System`.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    pub(super) fn warm_tls() {
        TRACKING.with(|t| t.set(false));
        ALLOC_CALLS.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
    }

    pub(super) fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
        warm_tls();
        TRACKING.with(|t| t.set(true));
        let out = f();
        TRACKING.with(|t| t.set(false));
        let calls = ALLOC_CALLS.with(|c| c.get());
        let bytes = ALLOC_BYTES.with(|b| b.get());
        (out, calls, bytes)
    }
}

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn assert_zero_alloc<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let (out, calls, bytes) = counting_alloc::measure_allocs(f);
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "{label}: expected 0 allocations and 0 bytes, got {calls} calls / {bytes} bytes"
    );
    out
}

// ---------------------------------------------------------------------------
// Stack-backed Display writer
// ---------------------------------------------------------------------------

struct StackWriter<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackWriter<N> {
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).expect("Display writes valid UTF-8")
    }
}

impl<const N: usize> fmt::Write for StackWriter<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let b = s.as_bytes();
        let next = self.len.checked_add(b.len()).ok_or(fmt::Error)?;
        if next > N {
            return Err(fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(b);
        self.len = next;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Field declarations covering degree 9..=16 tables, 64-deg odd/binary,
// 512-bit prime, 4096-bit P512^8, and F::BYTES = 864 > 512.
// ---------------------------------------------------------------------------

fgf::field! {
    pub Deg12 = binary(0x1053);
    pub Deg15 = binary(0x8003);
    pub Deg32 = binary(0x1_0040_0007);

    // Degree-64 odd-characteristic tower over GF(3).
    pub Gf3 = prime(3, generator = 2);
    pub Gf3_2 = extension(Gf3, [1, 0]);
    pub Gf3_4 = extension(Gf3_2, [[-1, -1], 0]);
    pub Gf3_8 = extension(Gf3_4, [[0, [-1, 0]], 0]);
    pub Gf3_16 = extension(Gf3_8, [[0, [0, [-1, 0]]], 0]);
    pub Gf3_32 = extension(Gf3_16, [[0, [0, [0, [-1, 0]]]], 0]);
    pub Gf3_64 = extension(Gf3_32, [[0, [0, [0, [0, [-1, 0]]]]], 0]);

    // 128-bit and 512-bit primes + 4096-bit tower.
    pub P128M159 = prime(0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FF61, probable_prime = true);
    pub P512 = prime(
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffdc7,
        probable_prime = true,
    );
    pub ExtP512_2 = extension(P512, [1, 0]);
    pub ExtP512_4 = extension(ExtP512_2, [[-1, -2], 0]);
    pub ExtP512_8 = extension(ExtP512_4, [[0, [-1, 0]], 0]);

    // 65-bit prime (16 bytes/limb) -> degree 54 tower has F::BYTES = 54 * 16 = 864 > 512.
    pub P65 = prime(0x10000000000000033, probable_prime = true);
    pub P65_2 = extension(P65, [1, 0]);
    pub P65_6 = extension(P65_2, [[-3, 0], 0, 0]);
    pub P65_18 = extension(P65_6, [[0, [-1, 0], 0], 0, 0]);
    pub P65_54 = extension(P65_18, [[0, [0, [-1, 0], 0], 0], 0, 0]);
}

#[inline(never)]
fn make_p512(seed: u64) -> Elem<P512> {
    Elem::<P512>::from_raw(Uint::from_limbs([
        seed.wrapping_add(1),
        seed.wrapping_mul(3).wrapping_add(2),
        seed.wrapping_mul(5).wrapping_add(3),
        seed.wrapping_mul(7).wrapping_add(4),
        seed.wrapping_mul(11).wrapping_add(5),
        seed.wrapping_mul(13).wrapping_add(6),
        seed.wrapping_mul(17).wrapping_add(7),
        seed.wrapping_mul(19).wrapping_add(8),
    ]))
}

#[inline(never)]
fn make_p512_8(seed: u64) -> Elem<ExtP512_8> {
    let e0 = Elem::<ExtP512_2>::const_from_components([make_p512(seed), make_p512(seed + 1)]);
    let e1 = Elem::<ExtP512_2>::const_from_components([make_p512(seed + 2), make_p512(seed + 3)]);
    let q0 = Elem::<ExtP512_4>::const_from_components([e0, e1]);
    let e2 = Elem::<ExtP512_2>::const_from_components([make_p512(seed + 4), make_p512(seed + 5)]);
    let e3 = Elem::<ExtP512_2>::const_from_components([make_p512(seed + 6), make_p512(seed + 7)]);
    let q1 = Elem::<ExtP512_4>::const_from_components([e2, e3]);
    Elem::<ExtP512_8>::const_from_components([q0, q1])
}

#[inline(never)]
fn make_p65_54(seed: u64) -> Elem<P65_54> {
    let base = |off: u64| Elem::<P65>::from_raw(Uint::from_limbs([seed.wrapping_add(off), 1]));
    let mk2 = |off: u64| Elem::<P65_2>::const_from_components([base(off), base(off + 1)]);
    let mk6 =
        |off: u64| Elem::<P65_6>::const_from_components([mk2(off), mk2(off + 2), mk2(off + 4)]);
    let mk18 =
        |off: u64| Elem::<P65_18>::const_from_components([mk6(off), mk6(off + 6), mk6(off + 12)]);
    Elem::<P65_54>::const_from_components([mk18(1), mk18(19), mk18(37)])
}

#[inline(never)]
fn make_gf3_64(seed: u8) -> Elem<Gf3_64> {
    let b = |k: u8| Elem::<Gf3>::from_raw((seed.wrapping_add(k)) % 3);
    let m2 = |k: u8| Elem::<Gf3_2>::const_from_components([b(k), b(k + 1)]);
    let m4 = |k: u8| Elem::<Gf3_4>::const_from_components([m2(k), m2(k + 2)]);
    let m8 = |k: u8| Elem::<Gf3_8>::const_from_components([m4(k), m4(k + 4)]);
    let m16 = |k: u8| Elem::<Gf3_16>::const_from_components([m8(k), m8(k + 8)]);
    let m32 = |k: u8| Elem::<Gf3_32>::const_from_components([m16(k), m16(k + 16)]);
    Elem::<Gf3_64>::const_from_components([m32(0), m32(1)])
}

fn scalar_exercise<F: Field>(a: Elem<F>, b: Elem<F>) {
    let sum = a + b;
    let diff = a - b;
    let prod = a * b;
    let quot = a / b;
    let inv = b.inv();
    let neg = -a;
    let pw = a.pow(Nat::from(17u64));
    let fr = a.frobenius(1);
    let tr = a.trace();
    let nm = a.norm();
    let idx = sum.to_index();
    let _ = Elem::<F>::from_index(idx.as_nat()).unwrap();
    if let Some(res) = a.to_residue() {
        let _ = Elem::<F>::from_residue(res.as_nat()).unwrap();
    }
    let _ = (sum, diff, prod, quot, inv, neg, pw, fr, tr, nm);
}

#[inline(never)]
fn run_unconditional_cold_suite() {
    const {
        assert!(P65_54::BYTES == 864);
        assert!(P65_54::BYTES > 512);
        assert!(ExtP512_8::BYTES == 512);
        assert!(Gf3_64::DEGREE == 64);
    }

    // Prepare stack buffers BEFORE measured windows.
    let mut p512_a = make_p512(10);
    let p512_b = make_p512(20);
    let t_a = make_p512_8(30);
    let t_b = make_p512_8(40);
    let g3_a = make_gf3_64(1);
    let g3_b = make_gf3_64(2);
    let w65_a = make_p65_54(5);
    let w65_b = make_p65_54(15);

    // 1. Cold scalar ops BEFORE any `fgf::backend()` call.
    assert_zero_alloc("cold scalar ops", || {
        scalar_exercise::<Gf1>(Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO);
        scalar_exercise::<Aes8>(Elem::<Aes8>::from_raw(0x57), Elem::<Aes8>::from_raw(0x83));
        scalar_exercise::<Deg12>(
            Elem::<Deg12>::from_raw(0x345),
            Elem::<Deg12>::from_raw(0x678),
        );
        scalar_exercise::<Deg32>(
            Elem::<Deg32>::from_raw(0x1234_5678),
            Elem::<Deg32>::from_raw(0x9ABC_DEF1),
        );
        scalar_exercise::<FanPaar64>(
            Elem::<FanPaar64>::from_raw(0x0123_4567_89AB_CDEF),
            Elem::<FanPaar64>::from_raw(0xFEDC_BA98_7654_3211),
        );
        scalar_exercise::<Mersenne31>(
            Elem::<Mersenne31>::from_raw(123_456),
            Elem::<Mersenne31>::from_raw(789_012),
        );
        scalar_exercise::<Goldilocks>(
            Elem::<Goldilocks>::from_raw(0x1234_5678_9ABC_DEF0),
            Elem::<Goldilocks>::from_raw(0x0FED_CBA9_8765_4321),
        );
        scalar_exercise::<QuadMersenne31>(
            Elem::<QuadMersenne31>::from_raw([17, 42]),
            Elem::<QuadMersenne31>::from_raw([99, 101]),
        );
        scalar_exercise::<P128M159>(
            Elem::<P128M159>::from_raw(Uint::from_u128(0x1234_5678)),
            Elem::<P128M159>::from_raw(Uint::from_u128(0x9ABC_DEF0)),
        );
        scalar_exercise::<P512>(p512_a, p512_b);
        scalar_exercise::<ExtP512_8>(t_a, t_b);
        scalar_exercise::<Gf3_64>(g3_a, g3_b);
        scalar_exercise::<P65_54>(w65_a, w65_b);
        p512_a += p512_b;
    });

    // 2. Cold wide-prime & wide-extension Display formatting into StackWriter.
    let mut w_prime = StackWriter::<512>::new();
    let mut w_tower = StackWriter::<4096>::new();
    let mut w_864 = StackWriter::<4096>::new();
    assert_zero_alloc("cold 512-bit prime and wide Display", || {
        write!(w_prime, "{p512_a}").unwrap();
        write!(w_tower, "{t_a}").unwrap();
        write!(w_864, "{w65_a}").unwrap();
    });
    assert!(!w_prime.as_str().is_empty());
    assert!(!w_tower.as_str().is_empty());
    assert!(!w_864.as_str().is_empty());

    // 3. Cold Map construction, composition, inverse, coordinates, and evaluation.
    let mut coords_bin = [Elem::<Gf1>::ZERO; 64];
    let mut coords_p512 = [Elem::<P512>::ZERO; 8];
    let mut coords_gf3 = [Elem::<Gf3>::ZERO; 64];
    let mut coords_p65 = [Elem::<P65>::ZERO; 54];
    assert_zero_alloc("cold maps canonical/from_images/eval/coords", || {
        let emb_bin = Embedding::<Gf1, FanPaar64>::canonical().unwrap();
        let x_fp = Elem::<FanPaar64>::from_raw(0x0123_4567_89AB_CDEF);
        let y_one = emb_bin.embed(Elem::<Gf1>::ONE);
        assert_eq!(y_one, Elem::<FanPaar64>::ONE);
        assert!(emb_bin.contains(y_one));
        assert_eq!(emb_bin.restrict(y_one), Some(Elem::<Gf1>::ONE));
        emb_bin.to_coordinates_into(&mut coords_bin, x_fp);
        assert_eq!(emb_bin.from_coordinates(&coords_bin), x_fp);
        let _ = emb_bin.frobenius(x_fp);
        let _ = emb_bin.trace(x_fp);
        let _ = emb_bin.norm(x_fp);

        let emb_bin_rebuilt =
            Embedding::<Gf1, FanPaar64>::from_images(emb_bin.to_images()).unwrap();
        assert_eq!(emb_bin_rebuilt.embed(Elem::<Gf1>::ONE), y_one);

        let iso_8 = Isomorphism::<Aes8, Rs8>::canonical().unwrap();
        let iso_inv = iso_8.inverse();
        let imgs_8 = [iso_8.to_images()[0].frobenius(1)];
        let iso_tw = Isomorphism::<Aes8, Rs8>::from_images(&imgs_8).unwrap();
        let composed = iso_tw.then(&iso_inv);
        assert_eq!(
            composed.apply(Elem::<Aes8>::from_raw(0x57)),
            Elem::<Aes8>::from_raw(0x57).frobenius(1)
        );

        let emb_512 = Embedding::<P512, ExtP512_8>::canonical().unwrap();
        let y_512 = emb_512.embed(p512_a);
        assert_eq!(emb_512.restrict(y_512), Some(p512_a));
        emb_512.to_coordinates_into(&mut coords_p512, t_a);
        assert_eq!(emb_512.from_coordinates(&coords_p512), t_a);
        let _ = emb_512.frobenius(t_a);
        let _ = emb_512.trace(t_a);
        let _ = emb_512.norm(t_a);

        let emb_gf3 = Embedding::<Gf3, Gf3_64>::canonical().unwrap();
        emb_gf3.to_coordinates_into(&mut coords_gf3, g3_a);
        assert_eq!(emb_gf3.from_coordinates(&coords_gf3), g3_a);
        let _ = emb_gf3.trace(g3_a);
        let _ = emb_gf3.norm(g3_a);

        let emb_p65 = Embedding::<P65, P65_54>::canonical().unwrap();
        emb_p65.to_coordinates_into(&mut coords_p65, w65_a);
        assert_eq!(emb_p65.from_coordinates(&coords_p65), w65_a);
    });

    // 4. Cold FieldSlice view creation & slicing.
    let mut buf_a = [0u8; 4 * 512];
    let mut buf_b = [0u8; 4 * 512];
    assert_zero_alloc("cold FieldSlice views and slicing", || {
        let sa = FieldSlice::<ExtP512_8>::from_bytes(&buf_a);
        let sb = FieldSlice::<ExtP512_8>::from_bytes_mut(&mut buf_b);
        assert_eq!(sa.len(), 4);
        assert_eq!(sb.len(), 4);
        let sub_a = &sa[1..3];
        let sub_b = &mut sb[1..3];
        assert_eq!(sub_a.len(), 2);
        assert_eq!(sub_b.len(), 2);
        let _ = (sub_a.as_bytes(), sub_b.as_bytes());
    });
    let _ = &mut buf_a;

    // 5. Cold non-alloc ops: inv_assign_scratch, wide inv/div (BYTES=864 > 512),
    //    and non-XOR / short-inline ops::bits.
    let mut scratch_elems = [t_a, t_b, t_a + t_b, t_a * t_b];
    let mut scratch_buf = [Elem::<ExtP512_8>::ZERO; 4];
    let mut row_864_a = [0u8; 6 * 864];
    let mut row_864_b = [0u8; 6 * 864];
    let mut row_864_dst = [0u8; 6 * 864];
    for i in 0..6 {
        let ea = make_p65_54(i as u64 + 1);
        let eb = make_p65_54(i as u64 + 10);
        <P65_54 as FieldBuffer>::encode(&mut row_864_a[i * 864..(i + 1) * 864], ea);
        <P65_54 as FieldBuffer>::encode(&mut row_864_b[i * 864..(i + 1) * 864], eb);
    }
    let bits_a = [0xA5u8; 24]; // <= XOR_INLINE_MAX (31), skips resolved_backend
    let bits_b = [0x3Cu8; 24];
    let mut bits_dst = [0u8; 24];
    let mut unpacked_bytes = [0u8; 64];
    let mut repacked_bytes = [0u8; 8];
    let xor_range_prep = bits::XorRange::new(192, 5, 130);

    assert_zero_alloc("cold non-backend recip & short bits ops", || {
        ops::inv_assign_scratch::<ExtP512_8>(&mut scratch_elems, &mut scratch_buf);

        ops::inv_into::<P65_54>(&mut row_864_dst, &row_864_a);
        ops::inv_assign::<P65_54>(&mut row_864_dst);
        ops::div_elementwise_into::<P65_54>(&mut row_864_dst, &row_864_a, &row_864_b);
        ops::div_elementwise_assign::<P65_54>(&mut row_864_dst, &row_864_b);

        assert_eq!(bits::bytes_for(192), 24);
        let _ = bits::is_zero(&bits_a, 192);
        let _ = bits::dot_product(&bits_a, &bits_b, 192);
        bits::and_into(&mut bits_dst, &bits_a, &bits_b);
        bits::and_assign(&mut bits_dst, &bits_a);
        bits::andnot_assign(&mut bits_dst, &bits_b);
        bits::xor_assign(&mut bits_dst, &bits_a);
        bits::xor_range(&mut bits_dst, 192, 3, 120, &bits_a);
        bits::xor_range_with(&mut bits_dst, &xor_range_prep, &bits_b);
        bits::clear_range(&mut bits_dst, 192, 7, 70);
        bits::set_range(&mut bits_dst, 192, 7, 70);
        bits::copy_range_into(&mut bits_dst, 192, 10..80, 192, 5, &bits_a);
        bits::unpack_bytes_into(&mut unpacked_bytes, &bits_a[..8]);
        bits::pack_bytes_into(&mut repacked_bytes, &unpacked_bytes);
        bits::xor_gather(&mut bits_dst, 192, 0b11, &[&bits_a, &bits_b]);
    });
}

#[inline(never)]
fn run_cold_poly16_after_backend_probe() {
    // Initialize `fgf::backend()` once cleanly so `Selection::resolve` env-var check
    // does not obscure lazy `Poly16Tables` inline `OnceLock` allocation behavior.
    let _ = fgf::backend();

    let coeff12 = Elem::<Deg12>::from_raw(0xABC);
    let coeff15 = Elem::<Deg15>::from_raw(0x3456);
    let src12 = [0x3Au8; 64 * 2];
    let mut dst12 = [0u8; 64 * 2];
    let src15 = [0x5Cu8; 64 * 2];
    let mut dst15 = [0u8; 64 * 2];

    // Cold `Coeff::new` + VERY FIRST `mul_into_with` initializes inline `OnceLock<Poly16Tables>`.
    // Also exercise `bits::weight` here: under `simd512`, `bits::weight` inspects
    // `proof().v4x()` so once `fgf::backend()` is resolved it must allocate nothing.
    assert_zero_alloc(
        "cold Poly16Prepared (Deg12 & Deg15) first table init + weight",
        || {
            let _ = bits::weight(&src12, 192);
            let p12 = Coeff::<Deg12>::new(coeff12);
            let p15 = Coeff::<Deg15>::new(coeff15);
            ops::mul_into_with::<Deg12>(&mut dst12, &p12, &src12);
            ops::mul_into_with::<Deg15>(&mut dst15, &p15, &src15);
        },
    );
}

#[test]
fn cold_unconditional_zero_alloc_subprocess() {
    if let Ok(mode) = std::env::var("FGF_UOW11_COLD_ALLOC_MODE") {
        match mode.as_str() {
            "cold_all" => run_unconditional_cold_suite(),
            "poly16" => run_cold_poly16_after_backend_probe(),
            other => panic!("unexpected FGF_UOW11_COLD_ALLOC_MODE={other}"),
        }
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    for mode in ["cold_all", "poly16"] {
        let out = Command::new(&exe)
            .args([
                "--exact",
                "cold_unconditional_zero_alloc_subprocess",
                "--nocapture",
            ])
            .env("FGF_UOW11_COLD_ALLOC_MODE", mode)
            .output()
            .expect("spawn cold alloc probe");
        assert!(
            out.status.success(),
            "cold probe mode `{mode}` failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn warmed_steady_state_zero_alloc_ops_slices_butterflies_bits() {
    if std::env::var("FGF_UOW11_COLD_ALLOC_MODE").is_ok() {
        return;
    }
    let _guard = TEST_LOCK.lock().expect("alloc lock");

    // Pre-warm dispatch, tables, and prepared buffers outside measured window.
    let _ = fgf::backend();
    macro_rules! check_field_ops_zero_alloc {
        ($F:ty, $elems:expr) => {{
            let elems: Vec<Elem<$F>> = $elems;
            let n = elems.len();
            let stride = <$F as FieldBuffer>::BYTES;
            let mut a = vec![0u8; n * stride];
            let mut b = vec![0u8; n * stride];
            let mut c = vec![0u8; n * stride];
            let mut dst = vec![0u8; n * stride];
            ops::pack::<$F>(&mut a, &elems);
            ops::pack::<$F>(&mut b, &elems);
            ops::pack::<$F>(&mut c, &elems);
            let s0 = elems[1 % n];
            let s1 = elems[2 % n];
            let prep = Coeff::<$F>::new(s0);
            let vec_coeffs = vec![s0, s1, s0 + s1];
            let prep_vec = CoeffVec::<$F>::new(&vec_coeffs);
            let mat_coeffs = vec![s0, s1, s0 + s1, s1];
            let prep_mat = CoeffMatrix::<$F>::from_source_major(2, 2, &mat_coeffs);
            let mut lo = a.clone();
            let mut hi = b.clone();
            let mut lo_rows = vec![0u8; 2 * n * stride];
            let mut hi_rows = vec![0u8; 2 * n * stride];
            lo_rows[..n * stride].copy_from_slice(&a);
            lo_rows[n * stride..].copy_from_slice(&b);
            hi_rows[..n * stride].copy_from_slice(&b);
            hi_rows[n * stride..].copy_from_slice(&a);
            let offsets = [0u32, (n / 3) as u32, ((2 * n) / 3) as u32];
            let mut gather_region = vec![0u8; 2 * n * stride];
            gather_region[..n * stride].copy_from_slice(&a);
            gather_region[n * stride..].copy_from_slice(&b);
            let mut scat_rows = vec![0u8; 2 * n * stride];
            let mut mat_rows = vec![0u8; 2 * n * stride];
            let c0 = [s0, s1];
            let c1 = [s1, s0 + s1];

            // Warm dispatch & tables for this field.
            ops::add_assign::<$F>(&mut dst, &a);
            ops::mul_into_with::<$F>(&mut dst, &prep, &a);
            ops::butterfly_dit_assign_with::<$F>(&mut lo, &mut hi, &prep);
            ops::butterfly_dif_assign_with::<$F>(&mut lo, &mut hi, &prep);
            ops::inv_into::<$F>(&mut dst, &a);

            assert_zero_alloc(concat!("warmed ops for ", stringify!($F)), || {
                ops::add_assign::<$F>(&mut dst, &a);
                ops::sub_assign::<$F>(&mut dst, &b);
                ops::sub_into::<$F>(&mut dst, &a, &b);
                ops::add_assign_scalar::<$F>(&mut dst, s0);
                ops::sub_assign_scalar::<$F>(&mut dst, s1);
                ops::mul_into::<$F>(&mut dst, s0, &a);
                ops::mul_into_with::<$F>(&mut dst, &prep, &a);
                ops::mul_assign::<$F>(&mut dst, s1);
                ops::mul_assign_with::<$F>(&mut dst, &prep);
                ops::mul_add::<$F>(&mut dst, s0, &b);
                ops::mul_add_with::<$F>(&mut dst, &prep, &b);
                ops::mul_elementwise_into::<$F>(&mut dst, &a, &b);
                ops::mul_elementwise_assign::<$F>(&mut dst, &a);
                ops::inv_into::<$F>(&mut dst, &a);
                ops::inv_assign::<$F>(&mut dst);
                ops::div_elementwise_into::<$F>(&mut dst, &a, &b);
                ops::div_elementwise_assign::<$F>(&mut dst, &b);
                ops::canonicalize_into::<$F>(&mut dst, &a);
                ops::canonicalize_assign::<$F>(&mut dst);
                let _ = ops::is_zero::<$F>(&dst);
                let _ = ops::is_equal::<$F>(&a, &b);
                let _ = ops::dot_product::<$F>(&a, &b);

                ops::add_gather_offsets::<$F>(&mut dst, &offsets, &gather_region);
                ops::mul_into_gather::<$F>(&mut dst, &vec_coeffs, &[&a, &b, &c]);
                ops::mul_add_gather::<$F>(&mut dst, &vec_coeffs, &[&a, &b, &c]);
                ops::mul_into_gather_with::<$F>(&mut dst, prep_vec.as_ref(), &[&a, &b, &c]);
                ops::mul_add_gather_with::<$F>(&mut dst, prep_vec.as_ref(), &[&a, &b, &c]);
                ops::mul_into_scatter::<$F>(&mut scat_rows, n * stride, &vec_coeffs[..2], &a);
                ops::mul_add_scatter::<$F>(&mut scat_rows, n * stride, &vec_coeffs[..2], &b);
                ops::mul_add_scatter_with::<$F>(
                    &mut scat_rows,
                    n * stride,
                    prep_vec.as_ref().slice(..2).unwrap(),
                    &a,
                );
                ops::mul_into_matrix::<$F>(
                    &mut mat_rows,
                    n * stride,
                    2,
                    &[(&c0[..], &a), (&c1[..], &b)],
                );
                ops::mul_add_matrix::<$F>(
                    &mut mat_rows,
                    n * stride,
                    2,
                    &[(&c0[..], &a), (&c1[..], &b)],
                );
                ops::mul_into_matrix_with::<$F>(&mut mat_rows, n * stride, &prep_mat, &[&a, &b]);
                ops::mul_add_matrix_with::<$F>(&mut mat_rows, n * stride, &prep_mat, &[&a, &b]);

                // FieldSlice operators & Combination.
                {
                    let sa = FieldSlice::<$F>::from_bytes(&a);
                    let sb = FieldSlice::<$F>::from_bytes(&b);
                    let sc = FieldSlice::<$F>::from_bytes(&c);
                    let sdst = FieldSlice::<$F>::from_bytes_mut(&mut dst);
                    sdst.set((s0 * sa + s1 * sb) + sc);
                    sdst.set(&prep * sa);
                    *sdst += &prep * sb;
                    *sdst -= sb;
                    *sdst *= s1;
                    *sdst /= sa;
                }

                // Radix-2 butterflies (scalar + rows + prepared).
                ops::butterfly_dit_assign::<$F>(&mut lo, &mut hi, s0);
                ops::butterfly_dit_assign_with::<$F>(&mut lo, &mut hi, &prep);
                ops::butterfly_dif_assign::<$F>(&mut lo, &mut hi, s1);
                ops::butterfly_dif_assign_with::<$F>(&mut lo, &mut hi, &prep);
                ops::butterfly_dit_assign_rows::<$F>(&mut lo_rows, &mut hi_rows, n * stride, &c0);
                ops::butterfly_dit_assign_rows_with::<$F>(
                    &mut lo_rows,
                    &mut hi_rows,
                    n * stride,
                    prep_vec.as_ref().slice(..2).unwrap(),
                );
                ops::butterfly_dif_assign_rows::<$F>(&mut lo_rows, &mut hi_rows, n * stride, &c1);
                ops::butterfly_dif_assign_rows_with::<$F>(
                    &mut lo_rows,
                    &mut hi_rows,
                    n * stride,
                    prep_vec.as_ref().slice(..2).unwrap(),
                );
            });
        }};
    }

    check_field_ops_zero_alloc!(
        Mersenne31,
        (0..65u32)
            .map(|i| Elem::<Mersenne31>::from_raw((i * 12345 + 7) % 0x7FFF_FFFF))
            .collect()
    );
    check_field_ops_zero_alloc!(
        Goldilocks,
        (0..65u64)
            .map(|i| Elem::<Goldilocks>::from_raw(i * 0x1020_3040 + 3))
            .collect()
    );
    check_field_ops_zero_alloc!(
        QuadMersenne31,
        (0..65u32)
            .map(|i| Elem::<QuadMersenne31>::from_raw([
                (i * 17 + 1) % 0x7FFF_FFFF,
                (i * 29 + 3) % 0x7FFF_FFFF
            ]))
            .collect()
    );
    check_field_ops_zero_alloc!(Aes8, (0..65u8).map(Elem::<Aes8>::from_raw).collect());
    check_field_ops_zero_alloc!(
        Deg12,
        (0..65u16)
            .map(|i| Elem::<Deg12>::from_raw((i * 37 + 1) & 0x0FFF))
            .collect()
    );
    check_field_ops_zero_alloc!(
        Rijndael16,
        (0..65u16)
            .map(|i| Elem::<Rijndael16>::from_raw(i.wrapping_mul(257).wrapping_add(5)))
            .collect()
    );
    check_field_ops_zero_alloc!(
        FanPaar64,
        (0..65u64)
            .map(|i| Elem::<FanPaar64>::from_raw(
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1)
            ))
            .collect()
    );
    check_field_ops_zero_alloc!(P65_54, (0..6u64).map(|i| make_p65_54(i + 1)).collect());

    // Binary additive butterflies (4 functions) across degree 8, 12, 16, 64.
    let mut b8_a = vec![0x3Au8; 65];
    let mut b8_b = vec![0x5Cu8; 65];
    let p8 = Coeff::<Aes8>::new(Elem::<Aes8>::from_raw(0x1B));
    ops::butterfly_additive_forward_assign_with::<Aes8>(&mut b8_a, &mut b8_b, &p8);

    let mut b12_a = vec![0x24u8; 65 * 2];
    let mut b12_b = vec![0x71u8; 65 * 2];
    let p12 = Coeff::<Deg12>::new(Elem::<Deg12>::from_raw(0x456));
    ops::butterfly_additive_forward_assign_with::<Deg12>(&mut b12_a, &mut b12_b, &p12);

    let mut b64_a = vec![0x11u8; 65 * 8];
    let mut b64_b = vec![0x22u8; 65 * 8];
    let p64 = Coeff::<Rijndael64>::new(Elem::<Rijndael64>::from_raw(0x1234_5678_9ABC_DEF1));
    ops::butterfly_additive_forward_assign_with::<Rijndael64>(&mut b64_a, &mut b64_b, &p64);

    // Large ops::bits buffer (> 31 bytes -> routed SIMD XOR path).
    let bits_cnt = 4096;
    let blen = bits::bytes_for(bits_cnt);
    let mut big_a = vec![0xA5u8; blen];
    let big_b = vec![0x3Cu8; blen];
    let xr = bits::XorRange::new(bits_cnt, 19, 3900);
    bits::xor_assign(&mut big_a, &big_b);

    assert_zero_alloc("warmed additive butterflies and large ops::bits", || {
        ops::butterfly_additive_forward_assign::<Aes8>(&mut b8_a, &mut b8_b, p8.value());
        ops::butterfly_additive_forward_assign_with::<Aes8>(&mut b8_a, &mut b8_b, &p8);
        ops::butterfly_additive_inverse_assign::<Aes8>(&mut b8_a, &mut b8_b, p8.value());
        ops::butterfly_additive_inverse_assign_with::<Aes8>(&mut b8_a, &mut b8_b, &p8);

        ops::butterfly_additive_forward_assign::<Deg12>(&mut b12_a, &mut b12_b, p12.value());
        ops::butterfly_additive_forward_assign_with::<Deg12>(&mut b12_a, &mut b12_b, &p12);
        ops::butterfly_additive_inverse_assign::<Deg12>(&mut b12_a, &mut b12_b, p12.value());
        ops::butterfly_additive_inverse_assign_with::<Deg12>(&mut b12_a, &mut b12_b, &p12);

        ops::butterfly_additive_forward_assign::<Rijndael64>(&mut b64_a, &mut b64_b, p64.value());
        ops::butterfly_additive_forward_assign_with::<Rijndael64>(&mut b64_a, &mut b64_b, &p64);
        ops::butterfly_additive_inverse_assign::<Rijndael64>(&mut b64_a, &mut b64_b, p64.value());
        ops::butterfly_additive_inverse_assign_with::<Rijndael64>(&mut b64_a, &mut b64_b, &p64);

        bits::xor_assign(&mut big_a, &big_b);
        bits::xor_range(&mut big_a, bits_cnt, 13, 3500, &big_b);
        bits::xor_range_with(&mut big_a, &xr, &big_b);
        bits::xor_gather(&mut big_a, bits_cnt, 1, &[&big_b]);
        let _ = bits::weight(&big_a, bits_cnt);
        let _ = bits::dot_product(&big_a, &big_b, bits_cnt);
    });
}

// ---------------------------------------------------------------------------
// Strict OS-enforced stack-size execution checks + type footprint recording
// ---------------------------------------------------------------------------

#[inline(never)]
fn run_p512_stack_payload() {
    // 1. 512-bit prime + 4096-bit P512^8 tower scalar/map/recip/Display.
    let p_a = make_p512(100);
    let p_b = make_p512(200);
    let t_a = make_p512_8(300);
    let t_b = make_p512_8(400);

    scalar_exercise::<P512>(p_a, p_b);
    scalar_exercise::<ExtP512_8>(t_a, t_b);

    let mut w = StackWriter::<4096>::new();
    assert_zero_alloc("stack-bounded 512-bit Display", || {
        write!(w, "{t_a}").unwrap();
    });

    let emb_512 = Embedding::<P512, ExtP512_8>::canonical().unwrap();
    let imgs_512 = emb_512.to_images();
    let emb_512_rebuilt = Embedding::<P512, ExtP512_8>::from_images(imgs_512).unwrap();
    let mut coords_512 = [Elem::<P512>::ZERO; 8];
    emb_512_rebuilt.to_coordinates_into(&mut coords_512, t_a);
    assert_eq!(emb_512_rebuilt.from_coordinates(&coords_512), t_a);
}

#[inline(never)]
fn run_deg64_stack_payload() {
    // 2. Degree-64 binary & Degree-64 odd extension maps + inversion.
    let f64_a = Elem::<FanPaar64>::from_raw(0xDEAD_BEEF_CAFE_BABE);
    let f64_b = Elem::<FanPaar64>::from_raw(0x0123_4567_89AB_CDEF);
    scalar_exercise::<FanPaar64>(f64_a, f64_b);
    let emb_fp64 = Embedding::<FanPaar8, FanPaar64>::canonical().unwrap();
    let mut coords_fp8 = [Elem::<FanPaar8>::ZERO; 8];
    emb_fp64.to_coordinates_into(&mut coords_fp8, f64_a);
    assert_eq!(emb_fp64.from_coordinates(&coords_fp8), f64_a);

    let iso_canon = Isomorphism::<FanPaar64, FanPaar64>::canonical().unwrap();
    let mut imgs_fp64 = [Elem::<FanPaar64>::ZERO; 6];
    for (dst, &src) in imgs_fp64.iter_mut().zip(iso_canon.to_images()) {
        *dst = src.frobenius(1);
    }
    let iso_fp64 = Isomorphism::<FanPaar64, FanPaar64>::from_images(&imgs_fp64).unwrap();
    let _ = iso_fp64.inverse();

    let g3_a = make_gf3_64(1);
    let g3_b = make_gf3_64(2);
    scalar_exercise::<Gf3_64>(g3_a, g3_b);
    let emb_g3_64 = Embedding::<Gf3, Gf3_64>::canonical().unwrap();
    let mut coords_g3 = [Elem::<Gf3>::ZERO; 64];
    emb_g3_64.to_coordinates_into(&mut coords_g3, g3_a);
    assert_eq!(emb_g3_64.from_coordinates(&coords_g3), g3_a);
}

#[inline(never)]
fn run_p65_54_stack_payload() {
    // 3. Wide element row ops (`F::BYTES = 864 > 512`) `inv_assign` & `div_elementwise_assign`.
    let mut wide_a = [0u8; 5 * 864];
    let mut wide_b = [0u8; 5 * 864];
    let mut wide_save = [0u8; 5 * 864];
    for i in 0..5 {
        let ea = make_p65_54(i as u64 + 1);
        let eb = make_p65_54(i as u64 + 20);
        <P65_54 as FieldBuffer>::encode(&mut wide_a[i * 864..(i + 1) * 864], ea);
        <P65_54 as FieldBuffer>::encode(&mut wide_save[i * 864..(i + 1) * 864], ea);
        <P65_54 as FieldBuffer>::encode(&mut wide_b[i * 864..(i + 1) * 864], eb);
    }
    assert_zero_alloc(
        "stack-bounded F::BYTES=864 inv_assign & div_elementwise_assign",
        || {
            ops::inv_assign::<P65_54>(&mut wide_a);
            ops::div_elementwise_assign::<P65_54>(&mut wide_a, &wide_b);
        },
    );
    // Check lane 0 matches scalar `ea.inv() / eb`.
    let l0_got = <P65_54 as FieldBuffer>::decode(&wide_a[..864]);
    let l0_exp = make_p65_54(1).inv() / make_p65_54(20);
    assert_eq!(l0_got, l0_exp);

    let emb_65_54 = Embedding::<P65, P65_54>::canonical().unwrap();
    let mut coords_65 = [Elem::<P65>::ZERO; 54];
    let w65 = <P65_54 as FieldBuffer>::decode(&wide_save[..864]);
    emb_65_54.to_coordinates_into(&mut coords_65, w65);
    assert_eq!(emb_65_54.from_coordinates(&coords_65), w65);
}

#[inline(never)]
fn run_max_width_stack_payload() {
    counting_alloc::warm_tls();
    run_p512_stack_payload();
    run_deg64_stack_payload();
    run_p65_54_stack_payload();
}

#[test]
fn bounded_stack_execution_and_type_sizes_max_widths() {
    if std::env::var("FGF_UOW11_COLD_ALLOC_MODE").is_ok() {
        return;
    }

    // Strict OS-enforced stack budgets apply under normal `[profile.test]`
    // (`opt-level = 1`) and `--release`; `cargo-llvm-cov` injects `--cfg coverage`
    // together with `CARGO_PROFILE_TEST_OPT_LEVEL=0` and `-C instrument-coverage`,
    // which disables LLVM stack-slot coalescing on unoptimized MIR temporaries.
    #[allow(unexpected_cfgs)]
    const IS_COVERAGE: bool = cfg!(coverage);
    #[allow(unexpected_cfgs)]
    const MAX_WIDTH_STACK_BUDGET: usize = if cfg!(coverage) {
        512 * 1024
    } else {
        128 * 1024
    };
    #[allow(unexpected_cfgs)]
    const TIGHT_STACK_BUDGET: usize = if cfg!(coverage) {
        256 * 1024
    } else {
        64 * 1024
    };

    // Record static single-object `size_of` footprints (distinct from call-chain
    // peak stack high-water marks, which are not instrumented here).
    let profile_label = if IS_COVERAGE {
        "coverage/opt0"
    } else if cfg!(debug_assertions) {
        "debug/test"
    } else {
        "release"
    };
    eprintln!(
        "static object size_of footprints [arch={}, profile={}]: Elem<P512>={}B, Elem<ExtP512_8>={}B, Elem<P65_54>={}B, Elem<FanPaar64>={}B, Elem<Gf3_64>={}B",
        std::env::consts::ARCH,
        profile_label,
        size_of::<Elem<P512>>(),
        size_of::<Elem<ExtP512_8>>(),
        size_of::<Elem<P65_54>>(),
        size_of::<Elem<FanPaar64>>(),
        size_of::<Elem<Gf3_64>>(),
    );
    eprintln!(
        "static map object size_of footprints [arch={}, profile={}]: Emb<P512,P512_8>={}B, Emb<P65,P65_54>={}B, Emb<Gf3,Gf3_64>={}B, Emb<Fp8,Fp64>={}B, Iso<Fp64,Fp64>={}B",
        std::env::consts::ARCH,
        profile_label,
        size_of::<Embedding<P512, ExtP512_8>>(),
        size_of::<Embedding<P65, P65_54>>(),
        size_of::<Embedding<Gf3, Gf3_64>>(),
        size_of::<Embedding<FanPaar8, FanPaar64>>(),
        size_of::<Isomorphism<FanPaar64, FanPaar64>>(),
    );

    assert_eq!(size_of::<Elem<P512>>(), 64);
    assert_eq!(size_of::<Elem<ExtP512_8>>(), 512);
    assert_eq!(size_of::<Elem<P65_54>>(), 864);
    assert_eq!(size_of::<Embedding<P512, ExtP512_8>>(), 4104);
    assert_eq!(size_of::<Embedding<P65, P65_54>>(), 6920);
    assert!(size_of::<Embedding<Gf3, Gf3_64>>() <= 1024);

    // Budget check (upper bound, not measured peak): execute max-width scalar,
    // canonical Embedding/Isomorphism, and wide-row (P65_54, BYTES=864) ops
    // inside a bounded-stack thread (`std::thread::Builder::stack_size`).
    eprintln!(
        "thread-stack budget check: {} KiB bound [arch={}, profile={}, workload=scalar/map/wide-row P512+P65_54+Gf3_64+FanPaar64]",
        MAX_WIDTH_STACK_BUDGET / 1024,
        std::env::consts::ARCH,
        profile_label,
    );
    let handle_128k = std::thread::Builder::new()
        .name("max_widths_128k".to_string())
        .stack_size(MAX_WIDTH_STACK_BUDGET)
        .spawn(run_max_width_stack_payload)
        .expect("spawn bounded-stack max-width thread");
    handle_128k
        .join()
        .expect("bounded-stack max-width payload must succeed without stack overflow");

    #[inline(never)]
    fn init_p65_54_pair(wide: &mut [u8], wide_den: &mut [u8]) {
        for i in 0..5 {
            <P65_54 as FieldBuffer>::encode(
                &mut wide[i * 864..(i + 1) * 864],
                make_p65_54(i as u64 + 1),
            );
            <P65_54 as FieldBuffer>::encode(
                &mut wide_den[i * 864..(i + 1) * 864],
                make_p65_54(i as u64 + 10),
            );
        }
    }

    // Tighter budget check (upper bound, not measured peak): tight thread-stack
    // budget for scalar arithmetic on P512 + FanPaar64 and 5-lane inv/div on P65_54.
    eprintln!(
        "thread-stack budget check: {} KiB bound [arch={}, profile={}, workload=scalar P512+FanPaar64, 5-lane inv_assign/div_elementwise_assign P65_54]",
        TIGHT_STACK_BUDGET / 1024,
        std::env::consts::ARCH,
        profile_label,
    );
    let handle_64k = std::thread::Builder::new()
        .name("tight_64k".to_string())
        .stack_size(TIGHT_STACK_BUDGET)
        .spawn(|| {
            counting_alloc::warm_tls();
            let a = make_p512(1);
            let b = make_p512(2);
            scalar_exercise::<P512>(a, b);
            let fp_a = Elem::<FanPaar64>::from_raw(0x1234_5678_9ABC_DEF1);
            let fp_b = Elem::<FanPaar64>::from_raw(0x0FED_CBA9_8765_4323);
            scalar_exercise::<FanPaar64>(fp_a, fp_b);
            let mut wide = [0u8; 5 * 864];
            let mut wide_den = [0u8; 5 * 864];
            init_p65_54_pair(&mut wide, &mut wide_den);
            ops::inv_assign::<P65_54>(&mut wide);
            ops::div_elementwise_assign::<P65_54>(&mut wide, &wide_den);
        })
        .expect("spawn tight bounded-stack thread");
    handle_64k
        .join()
        .expect("tight bounded-stack payload must succeed without stack overflow");
}
