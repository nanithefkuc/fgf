//! Verification suite for UOW-02b: `zlimb::Uint<L>`, `Nat<'a>`, and `Integer`.

use core::cmp::Ordering;
use core::fmt::{self, Write as _};
use core::hash::{Hash, Hasher};
use core::mem::{align_of, size_of};

use fgf::{Integer, Nat, Uint};

struct StackWriter {
    buf: [u8; 4096],
    len: usize,
}

impl StackWriter {
    const fn new() -> Self {
        Self {
            buf: [0; 4096],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).expect("formatter emitted valid UTF-8")
    }
}

impl fmt::Write for StackWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let next = self.len.checked_add(bytes.len()).ok_or(fmt::Error)?;
        if next > self.buf.len() {
            return Err(fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        Ok(())
    }
}

struct Fnv1aHasher(u64);

impl Fnv1aHasher {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for Fnv1aHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut h = Fnv1aHasher::new();
    value.hash(&mut h);
    h.finish()
}

fn parse_decimal_into_uint<const L: usize>(digits: &str) -> Uint<L> {
    let mut acc = Uint::<L>::ZERO;
    let ten = Uint::<L>::from_u64(10);
    for b in digits.bytes() {
        assert!(b.is_ascii_digit());
        let d = u64::from(b - b'0');
        acc = acc
            .wrapping_mul(ten)
            .checked_add(Uint::<L>::from_u64(d))
            .expect("decimal value fits in Uint<L>");
    }
    acc
}

fn assert_uint_traits<
    T: Copy + Eq + Ord + Hash + fmt::Debug + fmt::Display + Default + Send + Sync + 'static,
>() {
}

fn assert_nat_traits<'a>()
where
    Nat<'a>: Copy + Eq + Ord + Hash + fmt::Debug + fmt::Display + Default + Send + Sync,
{
}

#[test]
fn layout_and_trait_bounds() {
    assert_eq!(size_of::<Uint<2>>(), 16);
    assert_eq!(size_of::<Uint<2>>(), size_of::<[u64; 2]>());
    assert_eq!(align_of::<Uint<2>>(), align_of::<[u64; 2]>());
    assert_eq!(size_of::<Uint<3>>(), 24);
    assert_eq!(align_of::<Uint<3>>(), align_of::<[u64; 3]>());
    assert_eq!(size_of::<Uint<4>>(), 32);
    assert_eq!(size_of::<Uint<16>>(), 128);
    assert_eq!(size_of::<Uint<64>>(), 512);

    assert_eq!(Uint::<2>::LIMBS, 2);
    assert_eq!(Uint::<2>::BYTES, 16);
    assert_eq!(Uint::<2>::BITS, 128);
    assert_eq!(Uint::<16>::LIMBS, 16);
    assert_eq!(Uint::<16>::BYTES, 128);
    assert_eq!(Uint::<16>::BITS, 1024);
    assert_eq!(Uint::<64>::LIMBS, 64);
    assert_eq!(Uint::<64>::BYTES, 512);
    assert_eq!(Uint::<64>::BITS, 4096);

    assert_uint_traits::<Uint<2>>();
    assert_uint_traits::<Uint<3>>();
    assert_uint_traits::<Uint<4>>();
    assert_uint_traits::<Uint<16>>();
    assert_uint_traits::<Uint<64>>();
    assert_nat_traits();
}

#[test]
fn uint_const_u128_and_constants() {
    const A: Uint<2> = Uint::<2>::from_u128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
    const A_RAW: Option<u128> = A.try_to_u128();
    const A_U64: Option<u64> = A.try_to_u64();
    const ZERO_2: Uint<2> = Uint::<2>::ZERO;
    const ONE_2: Uint<2> = Uint::<2>::ONE;
    const MAX_2: Uint<2> = Uint::<2>::MAX;
    const ZERO_16: Uint<16> = Uint::<16>::ZERO;
    const ONE_16: Uint<16> = Uint::<16>::ONE;
    const SUM_4: Option<Uint<4>> = Uint::<4>::from_u128(7).checked_add(Uint::<4>::from_u64(35));
    const SQRT_4: Uint<4> = Uint::<4>::from_u64(1000).isqrt();
    const GCD_4: Uint<4> = Uint::<4>::from_u64(48).gcd(Uint::<4>::from_u64(18));

    assert_eq!(A_RAW, Some(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210));
    assert_eq!(A_U64, None);
    assert_eq!(ZERO_2.try_to_u128(), Some(0));
    assert_eq!(ONE_2.try_to_u128(), Some(1));
    assert_eq!(ONE_2.try_to_u64(), Some(1));
    assert_eq!(MAX_2.try_to_u128(), Some(u128::MAX));
    assert!(ZERO_16.is_zero());
    assert!(ONE_16.is_one());
    assert_eq!(ONE_16.to_limbs()[0], 1);
    assert_eq!(Uint::<4>::default(), Uint::<4>::ZERO);
    assert_eq!(SUM_4, Some(Uint::<4>::from_u64(42)));
    assert_eq!(SQRT_4, Uint::<4>::from_u64(31));
    assert_eq!(GCD_4, Uint::<4>::from_u64(6));
}

#[test]
fn uint_numeric_ord_is_msb_first() {
    // L = 2
    let lo2 = Uint::<2>::from_limbs([u64::MAX, 0]);
    let hi2 = Uint::<2>::from_limbs([0, 1]);
    assert!(lo2 < hi2);
    assert_eq!(lo2.cmp(&hi2), Ordering::Less);
    assert_eq!(hi2.cmp(&lo2), Ordering::Greater);
    assert_eq!(lo2.partial_cmp(&hi2), Some(Ordering::Less));

    // L = 3
    let lo3 = Uint::<3>::from_limbs([u64::MAX, 0, 0]);
    let hi3 = Uint::<3>::from_limbs([0, 1, 0]);
    assert!(lo3 < hi3);
    let top3 = Uint::<3>::from_limbs([0, 0, 1]);
    assert!(Uint::<3>::from_limbs([u64::MAX, u64::MAX, 0]) < top3);

    // L = 4
    let lo4 = Uint::<4>::from_limbs([u64::MAX, u64::MAX, 0, 0]);
    let hi4 = Uint::<4>::from_limbs([0, 0, 1, 0]);
    assert!(lo4 < hi4);
    assert!(
        Uint::<4>::from_limbs([u64::MAX, u64::MAX, u64::MAX, 0])
            < Uint::<4>::from_limbs([0, 0, 0, 1])
    );

    // L = 16
    let mut a16 = [u64::MAX; 16];
    a16[15] = 0;
    let mut b16 = [0u64; 16];
    b16[15] = 1;
    assert!(Uint::<16>::from_limbs(a16) < Uint::<16>::from_limbs(b16));

    // L = 64
    let mut a64 = [u64::MAX; 64];
    a64[63] = 0;
    let mut b64 = [0u64; 64];
    b64[63] = 1;
    assert!(Uint::<64>::from_limbs(a64) < Uint::<64>::from_limbs(b64));
}

#[test]
fn uint_arithmetic_and_bit_ops() {
    // L = 2 vs native u128
    let x = 0xffff_ffff_ffff_ffff_0000_0000_0000_0001u128;
    let y = 0x0000_0000_0000_0002_ffff_ffff_ffff_ffffu128;
    let ux = Uint::<2>::from_u128(x);
    let uy = Uint::<2>::from_u128(y);
    assert_eq!(
        ux.checked_add(uy).and_then(Uint::try_to_u128),
        x.checked_add(y)
    );
    assert_eq!(
        ux.checked_sub(uy).and_then(Uint::try_to_u128),
        x.checked_sub(y)
    );
    assert_eq!(uy.checked_sub(ux), None);
    assert_eq!(Uint::<2>::MAX.checked_add(Uint::<2>::ONE), None);
    assert_eq!(Uint::<2>::MAX.wrapping_add(Uint::<2>::ONE), Uint::<2>::ZERO);
    assert_eq!(Uint::<2>::ZERO.wrapping_sub(Uint::<2>::ONE), Uint::<2>::MAX);
    assert_eq!(ux.wrapping_mul(uy).try_to_u128(), Some(x.wrapping_mul(y)));
    assert_eq!(ux.checked_mul(uy), None);
    assert_eq!(
        Uint::<2>::from_u64(1_000_000_000)
            .checked_mul(Uint::<2>::from_u64(1_000_000_000))
            .and_then(Uint::try_to_u128),
        Some(1_000_000_000_000_000_000)
    );
    assert_eq!(
        ux.checked_div_rem_word(1_000_000_007),
        Some((
            Uint::<2>::from_u128(x / 1_000_000_007),
            (x % 1_000_000_007) as u64
        ))
    );
    assert_eq!(ux.checked_div_rem_word(0), None);
    assert_eq!(
        ux.checked_div_rem(uy),
        Some((Uint::<2>::from_u128(x / y), Uint::<2>::from_u128(x % y)))
    );
    assert_eq!(ux.checked_div_rem(Uint::<2>::ZERO), None);
    assert_eq!(ux.checked_div(Uint::<2>::ZERO), None);
    assert_eq!(ux.checked_rem(Uint::<2>::ZERO), None);
    assert_eq!(
        Uint::<2>::from_u128(42).checked_div_exact(Uint::<2>::from_u128(6)),
        Some(Uint::<2>::from_u128(7))
    );
    assert_eq!(
        Uint::<2>::from_u128(43).checked_div_exact(Uint::<2>::from_u128(6)),
        None
    );

    assert_eq!(ux.shr(0), ux);
    assert_eq!(ux.shr(64).try_to_u128(), Some(x >> 64));
    assert_eq!(ux.shr(128), Uint::<2>::ZERO);
    assert_eq!(ux.shr(u32::MAX), Uint::<2>::ZERO);
    assert_eq!(ux.checked_shr(127), Some(Uint::<2>::ONE));
    assert_eq!(ux.checked_shr(128), None);
    assert_eq!(ux.shl(64).try_to_u128(), Some(x << 64));
    assert_eq!(ux.shl(128), Uint::<2>::ZERO);
    assert_eq!(ux.shl(u32::MAX), Uint::<2>::ZERO);
    assert_eq!(
        ux.checked_shl(127),
        Some(Uint::<2>::from_u128(1u128 << 127))
    );
    assert_eq!(ux.checked_shl(128), None);
    assert_eq!(Uint::<2>::ZERO.bit_len(), 0);
    assert_eq!(Uint::<2>::ONE.bit_len(), 1);
    assert_eq!(Uint::<2>::MAX.bit_len(), 128);
    assert!(Uint::<2>::ONE.bit(0));
    assert!(!Uint::<2>::ONE.bit(1));
    assert!(!Uint::<2>::MAX.bit(128));

    // L = 4 carry propagation and multiplication identities
    let a = Uint::<4>::from_limbs([u64::MAX, u64::MAX, 0, 0]);
    let b = a.checked_add(Uint::<4>::ONE).expect("no overflow");
    assert_eq!(b.to_limbs(), [0, 0, 1, 0]);
    assert_eq!(b.checked_sub(Uint::<4>::ONE), Some(a));
    assert_eq!(Uint::<4>::MAX.checked_add(Uint::<4>::ONE), None);
    assert_eq!(Uint::<4>::ZERO.checked_sub(Uint::<4>::ONE), None);
    assert_eq!(Uint::<4>::MAX.wrapping_add(Uint::<4>::ONE), Uint::<4>::ZERO);
    assert_eq!(Uint::<4>::ZERO.wrapping_sub(Uint::<4>::ONE), Uint::<4>::MAX);
    // (-1) * (-1) == 1 mod 2^256, widening_mul == (1, MAX - 1)
    assert_eq!(Uint::<4>::MAX.wrapping_mul(Uint::<4>::MAX), Uint::<4>::ONE);
    assert_eq!(
        Uint::<4>::MAX.widening_mul(Uint::<4>::MAX),
        (
            Uint::<4>::ONE,
            Uint::<4>::from_limbs([u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX])
        )
    );
    assert_eq!(
        Uint::<2>::MAX.widening_mul_to::<4>(Uint::<2>::MAX),
        Uint::<4>::from_limbs([1, 0, u64::MAX - 1, u64::MAX])
    );

    // (2^64 + 3) * (2^128 + 5) = 2^192 + 3*2^128 + 5*2^64 + 15
    let f1 = Uint::<4>::from_limbs([3, 1, 0, 0]);
    let f2 = Uint::<4>::from_limbs([5, 0, 1, 0]);
    assert_eq!(f1.wrapping_mul(f2).to_limbs(), [15, 5, 3, 1]);
    assert_eq!(
        f1.checked_mul(f2),
        Some(Uint::<4>::from_limbs([15, 5, 3, 1]))
    );

    // Shift across limb boundaries (non-multiple of 64)
    let v = Uint::<4>::from_limbs([
        0x1111_2222_3333_4444,
        0x5555_6666_7777_8888,
        0x9999_aaaa_bbbb_cccc,
        0xdddd_eeee_ffff_0001,
    ]);
    let shifted_l = v.shl(68);
    assert_eq!(
        shifted_l.to_limbs(),
        [
            0,
            0x1111_2222_3333_4444 << 4,
            (0x5555_6666_7777_8888 << 4) | (0x1111_2222_3333_4444 >> 60),
            (0x9999_aaaa_bbbb_cccc << 4) | (0x5555_6666_7777_8888 >> 60),
        ]
    );
    let shifted_r = v.shr(68);
    assert_eq!(
        shifted_r.to_limbs(),
        [
            (0x5555_6666_7777_8888 >> 4) | (0x9999_aaaa_bbbb_cccc << 60),
            (0x9999_aaaa_bbbb_cccc >> 4) | (0xdddd_eeee_ffff_0001 << 60),
            0xdddd_eeee_ffff_0001 >> 4,
            0,
        ]
    );
    assert_eq!(v.shr(256), Uint::<4>::ZERO);
    assert_eq!(v.shl(256), Uint::<4>::ZERO);
    assert_eq!(v.shr(u32::MAX), Uint::<4>::ZERO);
    assert_eq!(v.shl(u32::MAX), Uint::<4>::ZERO);
    assert_eq!(Uint::<4>::from_limbs([0, 0, 1 << 7, 0]).bit_len(), 128 + 8);
    assert!(Uint::<4>::from_limbs([0, 0, 1 << 7, 0]).bit(135));
    assert!(!Uint::<4>::from_limbs([0, 0, 1 << 7, 0]).bit(134));
    assert!(!Uint::<4>::MAX.bit(256));

    // checked_div_rem_word check: (q * d + r == original)
    let divisor = 1_000_000_007u64;
    let (q, r) = v.checked_div_rem_word(divisor).unwrap();
    assert!(r < divisor);
    let d_uint = Uint::<4>::from_u64(divisor);
    let r_uint = Uint::<4>::from_u64(r);
    assert_eq!(q.wrapping_mul(d_uint).checked_add(r_uint), Some(v));

    // isqrt and gcd across multi-limb values
    let big = Uint::<4>::from_limbs([0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321, 7, 0]);
    let root = big.isqrt();
    let root_sq = root.widening_square();
    assert!(root_sq.1.is_zero() && root_sq.0 <= big);
    let next_root = root.checked_add(Uint::<4>::ONE).unwrap();
    let (nr_lo, nr_hi) = next_root.widening_square();
    assert!(!nr_hi.is_zero() || nr_lo > big);

    let g1 = Uint::<4>::from_limbs([0x1111_2222_3333_4444, 0x5555_6666_7777_8889, 13, 0]);
    let g2 = Uint::<4>::from_limbs([0x9999_aaaa_bbbb_cccc, 0xdddd_eeee_ffff_0001, 21, 0]);
    let factor = Uint::<4>::from_limbs([3, 5, 0, 0]);
    let p1 = g1.checked_mul(factor).unwrap();
    let p2 = g2.checked_mul(factor).unwrap();
    let g = p1.gcd(p2);
    assert_eq!(p1.checked_rem(g), Some(Uint::<4>::ZERO));
    assert_eq!(p2.checked_rem(g), Some(Uint::<4>::ZERO));
    assert!(g >= factor);
    assert_eq!(Uint::<4>::ZERO.gcd(Uint::<4>::ZERO), Uint::<4>::ZERO);
    assert_eq!(p1.gcd(Uint::<4>::ZERO), p1);

    // L = 64 edge checks
    assert_eq!(
        Uint::<64>::MAX.wrapping_mul(Uint::<64>::MAX),
        Uint::<64>::ONE
    );
    assert_eq!(Uint::<64>::MAX.checked_add(Uint::<64>::ONE), None);
    assert_eq!(Uint::<64>::ZERO.checked_sub(Uint::<64>::ONE), None);
    let (q64, r64) = Uint::<64>::MAX.checked_div_rem_word(1_000_000_000).unwrap();
    assert_eq!(
        q64.wrapping_mul(Uint::<64>::from_u64(1_000_000_000))
            .checked_add(Uint::<64>::from_u64(r64)),
        Some(Uint::<64>::MAX)
    );

    // Bytes round-trip and from_le_slice for L = 2, 4, 16
    let mut b2 = [0u8; 16];
    ux.to_le_bytes_into(&mut b2);
    assert_eq!(Uint::<2>::from_le_bytes(&b2), ux);
    assert_eq!(Uint::<2>::from_le_slice(&b2), Some(ux));
    assert_eq!(Uint::<2>::from_le_slice(&[]), Some(Uint::<2>::ZERO));
    assert_eq!(
        Uint::<2>::from_le_slice(&[0x34, 0x12]),
        Some(Uint::<2>::from_u64(0x1234))
    );
    let mut b2_ext = [0u8; 20];
    b2_ext[..16].copy_from_slice(&b2);
    assert_eq!(Uint::<2>::from_le_slice(&b2_ext), Some(ux));
    b2_ext[19] = 1;
    assert_eq!(Uint::<2>::from_le_slice(&b2_ext), None);

    let mut b4 = [0u8; 32];
    v.to_le_bytes_into(&mut b4);
    assert_eq!(Uint::<4>::from_le_bytes(&b4), v);
    assert_eq!(Uint::<4>::from_le_slice(&b4), Some(v));

    let mut l16 = [0u64; 16];
    for (i, slot) in l16.iter_mut().enumerate() {
        *slot = (i as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(1);
    }
    let u16_val = Uint::<16>::from_limbs(l16);
    let mut b16 = [0u8; 128];
    u16_val.to_le_bytes_into(&mut b16);
    assert_eq!(Uint::<16>::from_le_bytes(&b16), u16_val);
    assert_eq!(Uint::<16>::from_le_slice(&b16), Some(u16_val));
}

#[test]
#[should_panic(expected = "division by zero")]
fn uint2_integer_div_rem_word_zero_panics() {
    let _ = Integer::div_rem_word(Uint::<2>::ONE, 0);
}

#[test]
#[should_panic(expected = "division by zero")]
fn uint4_integer_div_rem_word_zero_panics() {
    let _ = Integer::div_rem_word(Uint::<4>::ONE, 0);
}

#[test]
#[should_panic(expected = "Self::BYTES")]
fn uint_from_le_bytes_wrong_len_panics() {
    let _ = Uint::<4>::from_le_bytes(&[1, 2, 3]);
}

#[test]
#[should_panic(expected = "Self::BYTES")]
fn uint_to_le_bytes_into_wrong_len_panics() {
    let mut dst = [0u8; 31];
    Uint::<4>::ONE.to_le_bytes_into(&mut dst);
}

#[test]
#[should_panic(expected = "smaller than required limb count")]
fn nat_to_le_limbs_into_short_dst_panics() {
    let nat = Nat::from_limbs(&[1, 2, 3]);
    let mut dst = [0u64; 2];
    nat.to_le_limbs_into(&mut dst);
}

#[test]
fn nat_equivalence_across_all_four_representations() {
    // Const constructors work in const items
    const C_U64: Nat<'static> = Nat::from_u64(5);
    const C_U128: Nat<'static> = Nat::from_u128(5);
    const C_LIMBS: Nat<'static> = Nat::from_limbs(&[5, 0, 0]);
    const C_BYTES: Nat<'static> = Nat::from_le_bytes(&[5, 0, 0, 0, 0, 0, 0, 0, 0]);
    const _: () = assert!(C_U64.bits() == 3);
    const _: () = assert!(C_BYTES.limb_len() == 1);
    assert_eq!(C_U64, C_U128);
    assert_eq!(C_U128, C_LIMBS);
    assert_eq!(C_LIMBS, C_BYTES);

    // Unaligned backing buffer for LeBytes (offset by 3 bytes)
    let mut unaligned_buf = [0xAAu8; 160];

    let check_all = |u64_val: Option<u64>,
                     u128_val: Option<u128>,
                     limbs: &[u64],
                     le_bytes: &[u8],
                     expected_limbs: &[u64],
                     unaligned_buf: &mut [u8]| {
        let n_limbs = Nat::from_limbs(limbs);
        let start = 3;
        let end = start + le_bytes.len();
        unaligned_buf[start..end].copy_from_slice(le_bytes);
        unaligned_buf[end..end + 11].fill(0);
        let n_bytes = Nat::from_le_bytes(&unaligned_buf[start..end + 11]);

        let mut reps = [n_limbs, n_bytes, n_limbs, n_bytes];
        let mut count = 2usize;
        if let Some(v) = u64_val {
            reps[count] = Nat::from_u64(v);
            count += 1;
        }
        if let Some(v) = u128_val {
            reps[count] = Nat::from_u128(v);
            count += 1;
        }
        let active = &reps[..count];
        let expected_hash = hash_of(&active[0]);
        let mut s0 = StackWriter::new();
        write!(s0, "{}", active[0]).unwrap();
        let mut d0 = StackWriter::new();
        write!(d0, "{:?}", active[0]).unwrap();

        for rep in active {
            assert_eq!(rep, &active[0]);
            assert_eq!(rep.cmp(&active[0]), Ordering::Equal);
            assert_eq!(hash_of(rep), expected_hash);
            assert_eq!(rep.is_zero(), expected_limbs.is_empty());
            assert_eq!(rep.limb_len(), expected_limbs.len());
            assert_eq!(rep.to_u64(), u64_val);
            assert_eq!(rep.to_u128(), u128_val);
            for (idx, &limb) in expected_limbs.iter().enumerate() {
                assert_eq!(rep.limb(idx), limb);
            }
            assert_eq!(rep.limb(expected_limbs.len()), 0);
            assert_eq!(rep.limb(usize::MAX), 0);

            let mut out = [u64::MAX; 24];
            rep.to_le_limbs_into(&mut out);
            assert_eq!(&out[..expected_limbs.len()], expected_limbs);
            assert!(out[expected_limbs.len()..].iter().all(|&x| x == 0));

            let mut si = StackWriter::new();
            write!(si, "{rep}").unwrap();
            assert_eq!(si.as_str(), s0.as_str());

            let mut di = StackWriter::new();
            write!(di, "{rep:?}").unwrap();
            assert_eq!(di.as_str(), d0.as_str());
        }
    };

    // 0
    check_all(
        Some(0),
        Some(0),
        &[0, 0, 0],
        &[0, 0, 0, 0],
        &[],
        &mut unaligned_buf,
    );
    check_all(Some(0), Some(0), &[], &[], &[], &mut unaligned_buf);

    // 1
    check_all(
        Some(1),
        Some(1),
        &[1, 0],
        &[1, 0, 0],
        &[1],
        &mut unaligned_buf,
    );

    // u64::MAX
    let u64_max_bytes = u64::MAX.to_le_bytes();
    check_all(
        Some(u64::MAX),
        Some(u128::from(u64::MAX)),
        &[u64::MAX, 0, 0],
        &u64_max_bytes,
        &[u64::MAX],
        &mut unaligned_buf,
    );

    // u128::MAX
    let u128_max_bytes = u128::MAX.to_le_bytes();
    check_all(
        None,
        Some(u128::MAX),
        &[u64::MAX, u64::MAX, 0],
        &u128_max_bytes,
        &[u64::MAX, u64::MAX],
        &mut unaligned_buf,
    );

    // 1024-bit value (and non-multiple-of-8 byte length)
    let mut limbs_1024 = [0u64; 16];
    for (i, slot) in limbs_1024.iter_mut().enumerate() {
        *slot = 0x1122_3344_5566_7788u64.wrapping_add(i as u64);
    }
    limbs_1024[15] = 0x0000_0000_0000_00ab; // 121 significant bytes
    let mut raw_bytes = [0u8; 128];
    for (i, &limb) in limbs_1024.iter().enumerate() {
        raw_bytes[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_le_bytes());
    }
    let mut padded_limbs = [0u64; 20];
    padded_limbs[..16].copy_from_slice(&limbs_1024);
    check_all(
        None,
        None,
        &padded_limbs,
        &raw_bytes[..121],
        &limbs_1024,
        &mut unaligned_buf,
    );

    // Cross-value Ord across mixed representations
    let n_small_u64 = Nat::from_u64(u64::MAX);
    let n_mid_bytes = Nat::from_le_bytes(&[0, 0, 0, 0, 0, 0, 0, 0, 1]); // 2^64
    let n_u128 = Nat::from_u128(u128::MAX);
    let n_big_limbs = Nat::from_limbs(&[0, 0, 1]); // 2^128
    assert!(Nat::default() < n_small_u64);
    assert!(n_small_u64 < n_mid_bytes);
    assert!(n_mid_bytes < n_u128);
    assert!(n_u128 < n_big_limbs);
    assert_eq!(n_big_limbs.bits(), 129);
    assert!(n_big_limbs.bit(128));
    assert!(!n_big_limbs.bit(127));

    // Nat <-> Uint conversion across L = 2, 16
    let u16 = Uint::<16>::from_limbs(limbs_1024);
    assert_eq!(Nat::from(&u16), Nat::from_limbs(&limbs_1024));
    assert_eq!(Uint::<16>::try_from_nat(Nat::from(&u16)), Some(u16));
    assert_eq!(Uint::<15>::try_from_nat(Nat::from(&u16)), None);
    assert_eq!(
        Uint::<16>::try_from_nat(Nat::from_u64(42)),
        Some(Uint::<16>::from_u64(42))
    );

    let u2_raw = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;
    let u2 = Uint::<2>::from_u128(u2_raw);
    assert_eq!(Nat::from(&u2), Nat::from_u128(u2_raw));
    assert_eq!(Nat::from(&u2), u2.as_nat());
    assert_eq!(Uint::<2>::try_from_nat(u2.as_nat()), Some(u2));
    assert_eq!(Uint::<2>::try_from_nat(n_big_limbs), None);
    assert_eq!(Nat::from(&Uint::<2>::ZERO), Nat::from_u64(0));
    assert_eq!(Nat::from(&Uint::<2>::from_u64(99)), Nat::from_u64(99));
}

#[test]
fn nat_unsuffixed_literal_inference() {
    fn takes<'a>(x: impl Into<Nat<'a>>) -> Nat<'a> {
        x.into()
    }

    fn takes_local<'a>(_anchor: &'a u8, x: impl Into<Nat<'a>>) -> Option<u64> {
        x.into().to_u64()
    }

    assert_eq!(takes(3), Nat::from_u64(3));
    assert_eq!(takes(0), Nat::from_u64(0));
    assert_eq!(Nat::from(7), Nat::from_u64(7));
    let n: Nat<'static> = 9.into();
    assert_eq!(n, Nat::from_u64(9));

    let local = 1u8;
    assert_eq!(takes_local(&local, 42), Some(42));
}

#[test]
fn integer_trait_coverage_and_edge_cases() {
    fn exercise_integer<T: Integer>(high: T, low: T, expected_high_nat: Nat<'_>, bitwidth: u32) {
        assert_eq!(high.as_nat(), expected_high_nat);
        assert_eq!(T::try_from_nat(high.as_nat()), Some(high));
        assert_eq!(T::try_from_nat(low.as_nat()), Some(low));

        let diff = high.checked_sub(low).expect("high >= low");
        assert!(diff <= high);
        if low < high {
            assert_eq!(low.checked_sub(high), None);
        }

        assert_eq!(high.shr(0), high);
        assert_eq!(high.shr(bitwidth), T::default());
        assert_eq!(high.shr(bitwidth + 17), T::default());
        assert_eq!(high.shr(u32::MAX), T::default());

        let (q1, r1) = high.div_rem_word(1);
        assert_eq!(q1, high);
        assert_eq!(r1, 0);

        let (q_big, r_big) = low.div_rem_word(u64::MAX);
        if let Some(low_u64) = low.as_nat().to_u64()
            && low_u64 < u64::MAX
        {
            assert_eq!(q_big, T::default());
            assert_eq!(r_big, low_u64);
        }
    }

    exercise_integer(250u8, 17u8, Nat::from_u64(250), 8);
    exercise_integer(65_000u16, 123u16, Nat::from_u64(65_000), 16);
    exercise_integer(4_000_000_000u32, 999u32, Nat::from_u64(4_000_000_000), 32);
    exercise_integer(u64::MAX, 42u64, Nat::from_u64(u64::MAX), 64);

    let u2 = Uint::<2>::from_u128(u128::MAX);
    exercise_integer(
        u2,
        Uint::<2>::from_u128(12345),
        Nat::from_u128(u128::MAX),
        128,
    );

    let u4 = Uint::<4>::from_limbs([11, 22, 33, 44]);
    exercise_integer(u4, Uint::<4>::ONE, Nat::from_limbs(&[11, 22, 33, 44]), 256);

    let u16 = Uint::<16>::MAX;
    exercise_integer(u16, Uint::<16>::ONE, Nat::from_limbs(&[u64::MAX; 16]), 1024);

    assert_eq!(u8::try_from_nat(Nat::from_u64(256)), None);
    assert_eq!(u16::try_from_nat(Nat::from_u64(65_536)), None);
    assert_eq!(u32::try_from_nat(Nat::from_u64(1u64 << 32)), None);
    assert_eq!(u64::try_from_nat(Nat::from_u128(1u128 << 64)), None);
    assert_eq!(Uint::<2>::try_from_nat(Nat::from_limbs(&[0, 0, 1])), None);
    assert_eq!(
        Uint::<4>::try_from_nat(Nat::from_limbs(&[0, 0, 0, 0, 1])),
        None
    );

    assert_eq!(Integer::div_rem_word(200u8, 1000), (0u8, 200));
    assert_eq!(Integer::div_rem_word(50_000u16, 100_000), (0u16, 50_000));
}

#[test]
fn display_decimal_accuracy_and_zero_allocation() {
    let mut w = StackWriter::new();

    write!(w, "{}", Uint::<4>::ZERO).unwrap();
    assert_eq!(w.as_str(), "0");

    w.len = 0;
    write!(w, "{}", Uint::<4>::MAX).unwrap();
    assert_eq!(
        w.as_str(),
        "115792089237316195423570985008687907853269984665640564039457584007913129639935"
    );

    w.len = 0;
    write!(w, "{}", Uint::<16>::MAX).unwrap();
    assert_eq!(parse_decimal_into_uint::<16>(w.as_str()), Uint::<16>::MAX);

    w.len = 0;
    write!(w, "{}", Uint::<64>::MAX).unwrap();
    assert_eq!(w.as_str().len(), 1234);
    assert_eq!(parse_decimal_into_uint::<64>(w.as_str()), Uint::<64>::MAX);

    let bytes_4096 = [0xffu8; 512];
    let nat_bytes = Nat::from_le_bytes(&bytes_4096);
    let mut w2 = StackWriter::new();
    write!(w2, "{nat_bytes}").unwrap();
    assert_eq!(w2.as_str(), w.as_str());

    // 65 limbs (4160 bits): exercises > 64-limb formatting path under both alloc and no-alloc
    let mut limbs_65 = [0u64; 65];
    limbs_65[64] = 1;
    let u65 = Uint::<65>::from_limbs(limbs_65);
    let mut wu65 = StackWriter::new();
    write!(wu65, "{u65}").unwrap();
    let mut wn65 = StackWriter::new();
    write!(wn65, "{}", Nat::from(&u65)).unwrap();
    assert_eq!(wn65.as_str(), wu65.as_str());
    assert_eq!(parse_decimal_into_uint::<65>(wn65.as_str()), u65);

    #[cfg(feature = "std")]
    {
        let u64_max = Uint::<64>::MAX;
        let u16_val = Uint::<16>::from_limbs([0x1234_5678_9abc_def0; 16]);
        let nat_u16 = u16_val.as_nat();
        let nat_b = Nat::from_le_bytes(&bytes_4096);
        let mut sw = StackWriter::new();

        let allocs = crate::counting_alloc::count_allocations(|| {
            sw.len = 0;
            write!(sw, "{u64_max}").unwrap();
            sw.len = 0;
            write!(sw, "{u16_val}").unwrap();
            sw.len = 0;
            write!(sw, "{nat_u16}").unwrap();
            sw.len = 0;
            write!(sw, "{nat_b}").unwrap();
        });
        assert_eq!(allocs, 0);
    }
}
