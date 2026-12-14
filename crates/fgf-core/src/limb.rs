//! Fixed-capacity unsigned multi-precision limb arithmetic and `GF(2)[x]` helpers.
//!
//! All multi-precision integers use little-endian `u64` limb slices (`limbs[0]`
//! is the least significant 64-bit limb). Operations are deterministic,
//! allocation-free, `const fn` where feasible, and sized for the design
//! ceiling:
//! - 1024-bit prime characteristic (`L <= 16`)
//! - 4096-bit field order (`L <= 64`)
//! - 8192-bit intermediate products (`L <= 128`)

use core::cmp::Ordering;

/// Maximum prime characteristic bit width at the design ceiling.
pub const MAX_PRIME_BITS: u32 = 1024;
/// Maximum prime characteristic limb count (`1024 / 64`).
pub const MAX_PRIME_LIMBS: usize = 16;
/// Maximum field order bit width at the design ceiling.
pub const MAX_ORDER_BITS: u32 = 4096;
/// Maximum field order limb count (`4096 / 64`).
pub const MAX_ORDER_LIMBS: usize = 64;
/// Maximum intermediate wide-product limb count (`2 * MAX_ORDER_LIMBS`).
pub const MAX_WIDE_LIMBS: usize = 128;

/// Returns the prefix `&s[..len]` in `const` context.
#[inline]
#[must_use]
pub const fn prefix(s: &[u64], len: usize) -> &[u64] {
    s.split_at(len).0
}

/// Returns the mutable prefix `&mut s[..len]` in `const` context.
#[inline]
#[must_use]
pub const fn prefix_mut(s: &mut [u64], len: usize) -> &mut [u64] {
    s.split_at_mut(len).0
}

/// Number of significant limbs in `a` (stripping trailing zero limbs).
///
/// Returns `0` when `a` represents zero.
#[inline]
#[must_use]
pub const fn norm_len(a: &[u64]) -> usize {
    let mut len = a.len();
    while len > 0 && a[len - 1] == 0 {
        len -= 1;
    }
    len
}

/// Returns the canonical normalized sub-slice of `a` with no trailing zeros.
#[inline]
#[must_use]
pub const fn normalize(a: &[u64]) -> &[u64] {
    prefix(a, norm_len(a))
}

/// Returns `true` if `a == 0`.
#[inline]
#[must_use]
pub const fn is_zero(a: &[u64]) -> bool {
    norm_len(a) == 0
}

/// Returns `true` if `a == 1`.
#[inline]
#[must_use]
pub const fn is_one(a: &[u64]) -> bool {
    norm_len(a) == 1 && a[0] == 1
}

/// Returns `true` if `a` is even (`a % 2 == 0`).
#[inline]
#[must_use]
pub const fn is_even(a: &[u64]) -> bool {
    a.is_empty() || (a[0] & 1) == 0
}

/// Returns `true` if `a` is odd (`a % 2 == 1`).
#[inline]
#[must_use]
pub const fn is_odd(a: &[u64]) -> bool {
    !a.is_empty() && (a[0] & 1) == 1
}

/// Number of bits needed to represent `a` (`0` for `a == 0`).
#[inline]
#[must_use]
pub const fn bit_len(a: &[u64]) -> u32 {
    let n = norm_len(a);
    if n == 0 {
        0
    } else {
        ((n - 1) as u32) * 64 + (64 - a[n - 1].leading_zeros())
    }
}

/// Returns bit `idx` (0-indexed from LSB) of `a`.
#[inline]
#[must_use]
pub const fn bit(a: &[u64], idx: u32) -> bool {
    let limb_idx = (idx / 64) as usize;
    if limb_idx >= a.len() {
        false
    } else {
        ((a[limb_idx] >> (idx % 64)) & 1) == 1
    }
}

/// Number of trailing zero bits of `a`, or `None` when `a == 0`.
#[inline]
#[must_use]
pub const fn trailing_zeros(a: &[u64]) -> Option<u32> {
    let mut i = 0;
    while i < a.len() {
        if a[i] != 0 {
            return Some((i as u32) * 64 + a[i].trailing_zeros());
        }
        i += 1;
    }
    None
}

/// Extracts `two_adicity = (order - 1).trailing_zeros()` without mutating `order`.
///
/// Returns `None` if `order <= 1` (no multiplicative group of nonzero size).
#[inline]
#[must_use]
pub const fn two_adicity(order: &[u64]) -> Option<u32> {
    let n = norm_len(order);
    if n == 0 || (n == 1 && order[0] <= 1) {
        return None;
    }
    if order[0] == 0 {
        // Subtracting 1 borrows into limb 0, leaving bit 0 set.
        Some(0)
    } else if order[0] == 1 {
        let (_, tail) = order.split_at(1);
        match trailing_zeros(tail) {
            Some(tz) => Some(64 + tz),
            None => None,
        }
    } else {
        Some((order[0] - 1).trailing_zeros())
    }
}

/// Zeroes all limbs of `dst`.
#[inline]
pub const fn zero(dst: &mut [u64]) {
    let mut i = 0;
    while i < dst.len() {
        dst[i] = 0;
        i += 1;
    }
}

/// Copies `src` into `dst`, zero-extending unused high limbs.
///
/// # Panics
/// Panics if `norm_len(src) > dst.len()`.
#[inline]
pub const fn copy(dst: &mut [u64], src: &[u64]) {
    let n = norm_len(src);
    assert!(n <= dst.len(), "limb copy destination too small");
    let mut i = 0;
    while i < n {
        dst[i] = src[i];
        i += 1;
    }
    while i < dst.len() {
        dst[i] = 0;
        i += 1;
    }
}

/// Sets `dst` to the `u64` value `v`.
///
/// # Panics
/// Panics if `v != 0` and `dst.is_empty()`.
#[inline]
pub const fn from_u64(dst: &mut [u64], v: u64) {
    zero(dst);
    if v != 0 {
        assert!(!dst.is_empty(), "limb destination too small for u64");
        dst[0] = v;
    }
}

/// Sets `dst` to the `u128` value `v`.
///
/// # Panics
/// Panics if `v` exceeds `dst`'s limb capacity.
#[inline]
pub const fn from_u128(dst: &mut [u64], v: u128) {
    zero(dst);
    if v == 0 {
        return;
    }
    assert!(!dst.is_empty(), "limb destination too small for u128");
    dst[0] = v as u64;
    let hi = (v >> 64) as u64;
    if hi != 0 {
        assert!(dst.len() >= 2, "limb destination too small for high u64");
        dst[1] = hi;
    }
}

/// Converts `a` to `u64` if it fits.
#[inline]
#[must_use]
pub const fn to_u64(a: &[u64]) -> Option<u64> {
    let n = norm_len(a);
    if n == 0 {
        Some(0)
    } else if n == 1 {
        Some(a[0])
    } else {
        None
    }
}

/// Converts `a` to `u128` if it fits.
#[inline]
#[must_use]
pub const fn to_u128(a: &[u64]) -> Option<u128> {
    let n = norm_len(a);
    if n == 0 {
        Some(0)
    } else if n == 1 {
        Some(a[0] as u128)
    } else if n == 2 {
        Some((a[0] as u128) | ((a[1] as u128) << 64))
    } else {
        None
    }
}

/// Decodes little-endian bytes into `dst`, returning `true` if it fits.
pub const fn from_le_bytes(dst: &mut [u64], bytes: &[u8]) -> bool {
    zero(dst);
    let mut active_bytes = bytes.len();
    while active_bytes > 0 && bytes[active_bytes - 1] == 0 {
        active_bytes -= 1;
    }
    let needed = active_bytes.div_ceil(8);
    if needed > dst.len() {
        return false;
    }
    let mut i = 0;
    while i < active_bytes {
        dst[i / 8] |= (bytes[i] as u64) << ((i % 8) * 8);
        i += 1;
    }
    true
}

/// Encodes `a` into little-endian `dst` bytes, returning `true` if `a` fits.
pub const fn to_le_bytes(dst: &mut [u8], a: &[u64]) -> bool {
    let bits = bit_len(a) as usize;
    if bits > dst.len() * 8 {
        return false;
    }
    let mut i = 0;
    while i < dst.len() {
        let limb_idx = i / 8;
        let val = if limb_idx < a.len() { a[limb_idx] } else { 0 };
        dst[i] = ((val >> ((i % 8) * 8)) & 0xFF) as u8;
        i += 1;
    }
    true
}

/// Unsigned numeric comparison of `a` and `b`, ignoring trailing zeros.
#[inline]
#[must_use]
pub const fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    let na = norm_len(a);
    let nb = norm_len(b);
    if na < nb {
        return Ordering::Less;
    }
    if na > nb {
        return Ordering::Greater;
    }
    let mut i = na;
    while i > 0 {
        i -= 1;
        if a[i] < b[i] {
            return Ordering::Less;
        }
        if a[i] > b[i] {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

/// Numeric equality of `a` and `b`, ignoring trailing zeros.
#[inline]
#[must_use]
pub const fn eq(a: &[u64], b: &[u64]) -> bool {
    matches!(cmp(a, b), Ordering::Equal)
}

/// Computes `out = a + b` modulo `2^(64 * out.len())`, returning the carry-out bit.
///
/// # Panics
/// Panics if `norm_len(a) > out.len()` or `norm_len(b) > out.len()`.
pub const fn add(out: &mut [u64], a: &[u64], b: &[u64]) -> bool {
    let na = norm_len(a);
    let nb = norm_len(b);
    assert!(
        na <= out.len() && nb <= out.len(),
        "add destination too small"
    );
    let mut carry = 0u128;
    let mut i = 0;
    while i < out.len() {
        let av = if i < na { a[i] as u128 } else { 0 };
        let bv = if i < nb { b[i] as u128 } else { 0 };
        let sum = av + bv + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
        i += 1;
    }
    carry != 0
}

/// Computes `dst += rhs` modulo `2^(64 * dst.len())`, returning the carry-out bit.
///
/// # Panics
/// Panics if `norm_len(rhs) > dst.len()`.
pub const fn add_assign(dst: &mut [u64], rhs: &[u64]) -> bool {
    let nr = norm_len(rhs);
    assert!(nr <= dst.len(), "add_assign destination too small");
    let mut carry = 0u128;
    let mut i = 0;
    while i < dst.len() {
        let rv = if i < nr { rhs[i] as u128 } else { 0 };
        let sum = (dst[i] as u128) + rv + carry;
        dst[i] = sum as u64;
        carry = sum >> 64;
        if i >= nr && carry == 0 {
            break;
        }
        i += 1;
    }
    carry != 0
}

/// Computes `dst += v` modulo `2^(64 * dst.len())`, returning the carry-out bit.
pub const fn add_u64_assign(dst: &mut [u64], v: u64) -> bool {
    if v == 0 {
        return false;
    }
    if dst.is_empty() {
        return true;
    }
    let mut carry = v as u128;
    let mut i = 0;
    while i < dst.len() && carry != 0 {
        let sum = (dst[i] as u128) + carry;
        dst[i] = sum as u64;
        carry = sum >> 64;
        i += 1;
    }
    carry != 0
}

/// Computes `out = a - b` modulo `2^(64 * out.len())`, returning `true` on borrow (`a < b`).
///
/// # Panics
/// Panics if `norm_len(a) > out.len()` or `norm_len(b) > out.len()`.
pub const fn sub(out: &mut [u64], a: &[u64], b: &[u64]) -> bool {
    let na = norm_len(a);
    let nb = norm_len(b);
    assert!(
        na <= out.len() && nb <= out.len(),
        "sub destination too small"
    );
    let mut borrow = 0u64;
    let mut i = 0;
    while i < out.len() {
        let av = if i < na { a[i] } else { 0 };
        let bv = if i < nb { b[i] } else { 0 };
        let (d1, b1) = av.overflowing_sub(bv);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = if b1 || b2 { 1 } else { 0 };
        i += 1;
    }
    borrow != 0
}

/// Computes `dst -= rhs` modulo `2^(64 * dst.len())`, returning `true` on borrow.
///
/// # Panics
/// Panics if `norm_len(rhs) > dst.len()`.
pub const fn sub_assign(dst: &mut [u64], rhs: &[u64]) -> bool {
    let nr = norm_len(rhs);
    assert!(nr <= dst.len(), "sub_assign destination too small");
    let mut borrow = 0u64;
    let mut i = 0;
    while i < dst.len() {
        let rv = if i < nr { rhs[i] } else { 0 };
        let (d1, b1) = dst[i].overflowing_sub(rv);
        let (d2, b2) = d1.overflowing_sub(borrow);
        dst[i] = d2;
        borrow = if b1 || b2 { 1 } else { 0 };
        if i >= nr && borrow == 0 {
            break;
        }
        i += 1;
    }
    borrow != 0
}

/// Computes `dst -= v` modulo `2^(64 * dst.len())`, returning `true` on borrow.
pub const fn sub_u64_assign(dst: &mut [u64], v: u64) -> bool {
    if v == 0 {
        return false;
    }
    if dst.is_empty() {
        return true;
    }
    let (d, b) = dst[0].overflowing_sub(v);
    dst[0] = d;
    if !b {
        return false;
    }
    let mut i = 1;
    while i < dst.len() {
        let (di, bi) = dst[i].overflowing_sub(1);
        dst[i] = di;
        if !bi {
            return false;
        }
        i += 1;
    }
    true
}

/// Shifts `dst` left by 1 bit in place, returning the shifted-out MSB.
pub const fn shl1_assign(dst: &mut [u64]) -> bool {
    let mut carry = 0u64;
    let mut i = 0;
    while i < dst.len() {
        let next = dst[i] >> 63;
        dst[i] = (dst[i] << 1) | carry;
        carry = next;
        i += 1;
    }
    carry != 0
}

/// Shifts `dst` right by 1 bit in place.
pub const fn shr1_assign(dst: &mut [u64]) {
    let mut carry = 0u64;
    let mut i = dst.len();
    while i > 0 {
        i -= 1;
        let next = dst[i] << 63;
        dst[i] = (dst[i] >> 1) | carry;
        carry = next;
    }
}

/// Shifts `dst` left by `bits` in place, returning `true` if any nonzero bits were shifted out.
pub const fn shl_assign(dst: &mut [u64], bits: u32) -> bool {
    if bits == 0 || dst.is_empty() {
        return false;
    }
    let word_shift = (bits / 64) as usize;
    let bit_shift = bits % 64;
    let len = dst.len();
    if word_shift >= len {
        let overflow = !is_zero(dst);
        zero(dst);
        return overflow;
    }
    let mut overflow = false;
    let mut i = len - word_shift;
    while i < len {
        if dst[i] != 0 {
            overflow = true;
            break;
        }
        i += 1;
    }
    if bit_shift != 0 && (dst[len - 1 - word_shift] >> (64 - bit_shift)) != 0 {
        overflow = true;
    }
    let mut i = len;
    while i > word_shift {
        i -= 1;
        let lo = dst[i - word_shift] << bit_shift;
        let hi = if bit_shift != 0 && i > word_shift {
            dst[i - word_shift - 1] >> (64 - bit_shift)
        } else {
            0
        };
        dst[i] = lo | hi;
    }
    let mut i = 0;
    while i < word_shift {
        dst[i] = 0;
        i += 1;
    }
    overflow
}

/// Shifts `dst` right by `bits` in place.
pub const fn shr_assign(dst: &mut [u64], bits: u32) {
    if bits == 0 || dst.is_empty() {
        return;
    }
    let word_shift = (bits / 64) as usize;
    let bit_shift = bits % 64;
    let len = dst.len();
    if word_shift >= len {
        zero(dst);
        return;
    }
    let mut i = 0;
    while i < len - word_shift {
        let lo = dst[i + word_shift] >> bit_shift;
        let hi = if bit_shift != 0 && i + word_shift + 1 < len {
            dst[i + word_shift + 1] << (64 - bit_shift)
        } else {
            0
        };
        dst[i] = lo | hi;
        i += 1;
    }
    while i < len {
        dst[i] = 0;
        i += 1;
    }
}

/// Computes `out = src << bits` modulo `2^(64 * out.len())`.
///
/// # Panics
/// Panics if `norm_len(src) > out.len()`.
pub const fn shl(out: &mut [u64], src: &[u64], bits: u32) -> bool {
    copy(out, src);
    shl_assign(out, bits)
}

/// Computes `out = src >> bits`.
pub const fn shr(out: &mut [u64], src: &[u64], bits: u32) {
    zero(out);
    let word_shift = (bits / 64) as usize;
    let bit_shift = bits % 64;
    let ns = norm_len(src);
    if word_shift >= ns {
        return;
    }
    let active = ns - word_shift;
    let limit = if active < out.len() {
        active
    } else {
        out.len()
    };
    let mut i = 0;
    while i < limit {
        let lo = src[i + word_shift] >> bit_shift;
        let hi = if bit_shift != 0 && i + word_shift + 1 < ns {
            src[i + word_shift + 1] << (64 - bit_shift)
        } else {
            0
        };
        out[i] = lo | hi;
        i += 1;
    }
}

/// Computes `out = a * b` (exact full product).
///
/// # Panics
/// Panics if `out.len() < norm_len(a) + norm_len(b)`.
pub const fn mul(out: &mut [u64], a: &[u64], b: &[u64]) {
    zero(out);
    let na = norm_len(a);
    let nb = norm_len(b);
    if na == 0 || nb == 0 {
        return;
    }
    assert!(out.len() >= na + nb, "mul destination too small");
    let mut i = 0;
    while i < na {
        let ai = a[i] as u128;
        let mut carry = 0u128;
        let mut j = 0;
        while j < nb {
            let prod = ai * (b[j] as u128) + (out[i + j] as u128) + carry;
            out[i + j] = prod as u64;
            carry = prod >> 64;
            j += 1;
        }
        out[i + nb] = carry as u64;
        i += 1;
    }
}

/// Computes `out = a^2` (exact square).
///
/// # Panics
/// Panics if `out.len() < 2 * norm_len(a)`.
pub const fn sqr(out: &mut [u64], a: &[u64]) {
    zero(out);
    let na = norm_len(a);
    if na == 0 {
        return;
    }
    assert!(out.len() >= 2 * na, "sqr destination too small");
    let mut i = 0;
    while i < na {
        let ai = a[i] as u128;
        let mut carry = 0u128;
        let mut j = i + 1;
        while j < na {
            let prod = ai * (a[j] as u128) + (out[i + j] as u128) + carry;
            out[i + j] = prod as u64;
            carry = prod >> 64;
            j += 1;
        }
        out[i + na] = carry as u64;
        i += 1;
    }
    let _ = shl1_assign(prefix_mut(out, 2 * na));
    let mut carry = 0u128;
    let mut i = 0;
    while i < na {
        let sq = (a[i] as u128) * (a[i] as u128);
        let lo = (sq as u64) as u128 + (out[2 * i] as u128) + carry;
        out[2 * i] = lo as u64;
        let hi = (sq >> 64) + (out[2 * i + 1] as u128) + (lo >> 64);
        out[2 * i + 1] = hi as u64;
        carry = hi >> 64;
        i += 1;
    }
}

/// Computes `out = a * b`, writing up to `norm_len(a) + 1` limbs and returning the carry if `out` is shorter.
///
/// # Panics
/// Panics if `out.len() < norm_len(a)`.
pub const fn mul_u64(out: &mut [u64], a: &[u64], b: u64) -> u64 {
    zero(out);
    let na = norm_len(a);
    if na == 0 || b == 0 {
        return 0;
    }
    assert!(out.len() >= na, "mul_u64 destination too small");
    let bw = b as u128;
    let mut carry = 0u128;
    let mut i = 0;
    while i < na {
        let prod = (a[i] as u128) * bw + carry;
        out[i] = prod as u64;
        carry = prod >> 64;
        i += 1;
    }
    let top = carry as u64;
    if na < out.len() {
        out[na] = top;
        0
    } else {
        top
    }
}

/// Computes `quot = a / divisor` and returns `a % divisor`.
///
/// # Panics
/// Panics if `divisor == 0` or `quot.len() < norm_len(a)`.
pub const fn div_rem_u64(quot: &mut [u64], a: &[u64], divisor: u64) -> u64 {
    assert!(divisor != 0, "division by zero");
    zero(quot);
    let na = norm_len(a);
    if na == 0 {
        return 0;
    }
    assert!(quot.len() >= na, "div_rem_u64 quotient buffer too small");
    let d = divisor as u128;
    let mut rem = 0u128;
    let mut i = na;
    while i > 0 {
        i -= 1;
        let cur = (rem << 64) | (a[i] as u128);
        quot[i] = (cur / d) as u64;
        rem = cur % d;
    }
    rem as u64
}

/// Returns `a % divisor`.
///
/// # Panics
/// Panics if `divisor == 0`.
#[must_use]
pub const fn rem_u64(a: &[u64], divisor: u64) -> u64 {
    assert!(divisor != 0, "division by zero");
    let na = norm_len(a);
    if na == 0 {
        return 0;
    }
    let d = divisor as u128;
    let mut rem = 0u128;
    let mut i = na;
    while i > 0 {
        i -= 1;
        let cur = (rem << 64) | (a[i] as u128);
        rem = cur % d;
    }
    rem as u64
}

/// Computes `quot = a / b` and `rem = a % b` using Knuth's Algorithm D.
///
/// Supports dividends and divisors up to [`MAX_WIDE_LIMBS`] limbs.
///
/// # Panics
/// Panics if `b == 0`, if operand sizes exceed [`MAX_WIDE_LIMBS`], or if output slices are too small.
pub const fn div_rem(quot: &mut [u64], rem: &mut [u64], a: &[u64], b: &[u64]) {
    let na = norm_len(a);
    let nb = norm_len(b);
    assert!(nb > 0, "division by zero");
    assert!(
        na <= MAX_WIDE_LIMBS && nb <= MAX_WIDE_LIMBS,
        "dividend or divisor exceeds MAX_WIDE_LIMBS"
    );
    zero(quot);
    zero(rem);
    if na < nb {
        assert!(rem.len() >= na, "remainder buffer too small");
        copy(prefix_mut(rem, na), prefix(a, na));
        return;
    }
    assert!(rem.len() >= nb, "remainder buffer too small");
    assert!(quot.len() > na - nb, "quotient buffer too small");
    if nb == 1 {
        let r = div_rem_u64(quot, prefix(a, na), b[0]);
        rem[0] = r;
        return;
    }

    let shift = b[nb - 1].leading_zeros();
    let mut vn = [0u64; MAX_WIDE_LIMBS];
    let mut un = [0u64; MAX_WIDE_LIMBS + 1];
    let _ = shl(prefix_mut(&mut vn, nb), prefix(b, nb), shift);
    let top_carry = shl(prefix_mut(&mut un, na), prefix(a, na), shift);
    if top_carry {
        // Carry out when `shift > 0` lives in `un[na]`.
        un[na] = a[na - 1] >> (64 - shift);
    }

    let v_top = vn[nb - 1] as u128;
    let v_next = vn[nb - 2] as u128;
    let mut j = na - nb + 1;
    while j > 0 {
        j -= 1;
        let u_hi = un[j + nb] as u128;
        let u_lo = un[j + nb - 1] as u128;
        let u2 = (u_hi << 64) | u_lo;
        let (mut q_hat, mut r_hat) = if u_hi >= v_top {
            (u64::MAX as u128, u_lo + v_top)
        } else {
            (u2 / v_top, u2 % v_top)
        };
        while r_hat < (1u128 << 64) {
            let lhs = q_hat * v_next;
            let rhs = (r_hat << 64) | (un[j + nb - 2] as u128);
            if lhs > rhs {
                q_hat -= 1;
                r_hat += v_top;
            } else {
                break;
            }
        }

        // Multiply and subtract: un[j..=j+nb] -= q_hat * vn[0..nb]
        let mut mul_carry = 0u128;
        let mut sub_borrow = 0u64;
        let mut i = 0;
        while i < nb {
            let prod = q_hat * (vn[i] as u128) + mul_carry;
            let prod_lo = prod as u64;
            mul_carry = prod >> 64;
            let (d1, b1) = un[j + i].overflowing_sub(prod_lo);
            let (d2, b2) = d1.overflowing_sub(sub_borrow);
            un[j + i] = d2;
            sub_borrow = if b1 || b2 { 1 } else { 0 };
            i += 1;
        }
        let (d1, b1) = un[j + nb].overflowing_sub(mul_carry as u64);
        let (d2, b2) = d1.overflowing_sub(sub_borrow);
        un[j + nb] = d2;
        let underflow = b1 || b2;

        quot[j] = q_hat as u64;
        if underflow {
            quot[j] -= 1;
            let mut add_carry = 0u128;
            let mut i = 0;
            while i < nb {
                let sum = (un[j + i] as u128) + (vn[i] as u128) + add_carry;
                un[j + i] = sum as u64;
                add_carry = sum >> 64;
                i += 1;
            }
            un[j + nb] = un[j + nb].wrapping_add(add_carry as u64);
        }
    }

    shr(prefix_mut(rem, nb), prefix(&un, nb), shift);
}

/// Computes `rem_out = a % m`.
///
/// # Panics
/// Panics if `m == 0` or `rem_out.len() < norm_len(m)`.
pub const fn rem(rem_out: &mut [u64], a: &[u64], m: &[u64]) {
    let mut quot = [0u64; MAX_WIDE_LIMBS + 1];
    div_rem(&mut quot, rem_out, a, m);
}

/// Computes `out = (a + b) mod m`, assuming `a < m` and `b < m`.
pub const fn add_mod(out: &mut [u64], a: &[u64], b: &[u64], m: &[u64]) {
    let l = norm_len(m);
    assert!(l > 0 && out.len() >= l, "invalid modulus or output size");
    zero(out);
    let carry = add(prefix_mut(out, l), a, b);
    if carry || !matches!(cmp(prefix(out, l), prefix(m, l)), Ordering::Less) {
        let _ = sub_assign(prefix_mut(out, l), prefix(m, l));
    }
}

/// Computes `out = (a - b) mod m`, assuming `a < m` and `b < m`.
pub const fn sub_mod(out: &mut [u64], a: &[u64], b: &[u64], m: &[u64]) {
    let l = norm_len(m);
    assert!(l > 0 && out.len() >= l, "invalid modulus or output size");
    zero(out);
    if sub(prefix_mut(out, l), a, b) {
        let _ = add_assign(prefix_mut(out, l), prefix(m, l));
    }
}

/// Computes `out = (-a) mod m`, assuming `a < m`.
pub const fn neg_mod(out: &mut [u64], a: &[u64], m: &[u64]) {
    let l = norm_len(m);
    assert!(l > 0 && out.len() >= l, "invalid modulus or output size");
    zero(out);
    if !is_zero(a) {
        let _ = sub(prefix_mut(out, l), prefix(m, l), a);
    }
}

/// Computes `out = (a * b) mod m` by multiplication and division.
pub const fn mul_mod(out: &mut [u64], a: &[u64], b: &[u64], m: &[u64]) {
    let l = norm_len(m);
    assert!(l > 0 && out.len() >= l, "invalid modulus or output size");
    let mut wide = [0u64; MAX_WIDE_LIMBS];
    mul(&mut wide, a, b);
    let nw = norm_len(&wide);
    rem(out, prefix(&wide, nw), prefix(m, l));
}

/// Computes the Montgomery parameter `n0 = -m^{-1} mod 2^64` for odd `m`.
///
/// # Panics
/// Panics if `m0` is even.
#[inline]
#[must_use]
pub const fn mont_n0(m0: u64) -> u64 {
    assert!(m0 & 1 == 1, "Montgomery modulus must be odd");
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg()
}

/// Computes `r_out = 2^(64 * r_out.len()) mod m`.
///
/// # Panics
/// Panics if `m == 0` or `r_out.len() < norm_len(m)` or `r_out.len() > MAX_ORDER_LIMBS`.
pub const fn mont_r(r_out: &mut [u64], m: &[u64]) {
    let l = r_out.len();
    let nm = norm_len(m);
    assert!(
        nm > 0 && l >= nm && l <= MAX_ORDER_LIMBS,
        "invalid mont_r size"
    );
    let mut num = [0u64; MAX_ORDER_LIMBS + 1];
    num[l] = 1;
    rem(r_out, prefix(&num, l + 1), prefix(m, nm));
}

/// Computes `r2_out = (2^(64 * r2_out.len()))^2 mod m`.
///
/// # Panics
/// Panics if `m == 0` or `r2_out.len() < norm_len(m)` or `r2_out.len() > MAX_ORDER_LIMBS`.
pub const fn mont_r2(r2_out: &mut [u64], m: &[u64]) {
    let l = r2_out.len();
    let nm = norm_len(m);
    assert!(
        nm > 0 && l >= nm && l <= MAX_ORDER_LIMBS,
        "invalid mont_r2 size"
    );
    let mut r = [0u64; MAX_ORDER_LIMBS];
    mont_r(prefix_mut(&mut r, l), prefix(m, nm));
    let mut wide = [0u64; MAX_WIDE_LIMBS];
    sqr(prefix_mut(&mut wide, 2 * l), prefix(&r, l));
    rem(r2_out, prefix(&wide, 2 * l), prefix(m, nm));
}

/// Montgomery multiplication `out = a * b * R^{-1} mod m` using CIOS, where `R = 2^(64 * m.len())`.
///
/// Requires `m.len() <= MAX_ORDER_LIMBS`, `m[0]` odd, `a < m`, `b < m`, and `out.len() >= m.len()`.
pub const fn mont_mul(out: &mut [u64], a: &[u64], b: &[u64], modulus: &[u64], n0: u64) {
    let len = modulus.len();
    assert!(
        len > 0 && len <= MAX_ORDER_LIMBS,
        "invalid Montgomery width"
    );
    assert!(modulus[0] & 1 == 1, "Montgomery modulus must be odd");
    assert!(out.len() >= len, "mont_mul destination too small");
    let mut acc = [0u64; MAX_ORDER_LIMBS + 2];
    let mut row = 0;
    while row < len {
        let ai = if row < a.len() { a[row] as u128 } else { 0 };
        let mut carry = 0u128;
        let mut col = 0;
        while col < len {
            let bj = if col < b.len() { b[col] as u128 } else { 0 };
            let prod = (acc[col] as u128) + ai * bj + carry;
            acc[col] = prod as u64;
            carry = prod >> 64;
            col += 1;
        }
        let sum = (acc[len] as u128) + carry;
        acc[len] = sum as u64;
        acc[len + 1] = (sum >> 64) as u64;

        let factor = acc[0].wrapping_mul(n0) as u128;
        let mut carry = ((acc[0] as u128) + factor * (modulus[0] as u128)) >> 64;
        let mut col = 1;
        while col < len {
            let prod = (acc[col] as u128) + factor * (modulus[col] as u128) + carry;
            acc[col - 1] = prod as u64;
            carry = prod >> 64;
            col += 1;
        }
        let sum = (acc[len] as u128) + carry;
        acc[len - 1] = sum as u64;
        acc[len] = acc[len + 1] + ((sum >> 64) as u64);
        acc[len + 1] = 0;
        row += 1;
    }
    zero(out);
    if acc[len] != 0 || !matches!(cmp(prefix(&acc, len), modulus), Ordering::Less) {
        let _ = sub(prefix_mut(out, len), prefix(&acc, len), modulus);
    } else {
        copy(prefix_mut(out, len), prefix(&acc, len));
    }
}

/// Montgomery reduction `out = t * R^{-1} mod m` where `R = 2^(64 * m.len())` and `t < m * R`.
///
/// # Panics
/// Panics if `t.len() > 2 * m.len()`, `m` is even, or `out.len() < m.len()`.
pub const fn mont_reduce(out: &mut [u64], prod: &[u64], modulus: &[u64], n0: u64) {
    let len = modulus.len();
    assert!(
        len > 0 && len <= MAX_ORDER_LIMBS,
        "invalid Montgomery width"
    );
    assert!(modulus[0] & 1 == 1, "Montgomery modulus must be odd");
    assert!(prod.len() <= 2 * len, "mont_reduce input wider than 2 * L");
    assert!(out.len() >= len, "mont_reduce destination too small");
    let mut buf = [0u64; MAX_WIDE_LIMBS + 1];
    copy(prefix_mut(&mut buf, 2 * len), prod);
    let mut row = 0;
    while row < len {
        let factor = buf[row].wrapping_mul(n0) as u128;
        let mut carry = ((buf[row] as u128) + factor * (modulus[0] as u128)) >> 64;
        let mut col = 1;
        while col < len {
            let step_prod = (buf[row + col] as u128) + factor * (modulus[col] as u128) + carry;
            buf[row + col] = step_prod as u64;
            carry = step_prod >> 64;
            col += 1;
        }
        let mut tail = row + len;
        while carry != 0 {
            let sum = (buf[tail] as u128) + carry;
            buf[tail] = sum as u64;
            carry = sum >> 64;
            tail += 1;
        }
        row += 1;
    }
    let (_, upper) = buf.split_at(len);
    zero(out);
    if upper[len] != 0 || !matches!(cmp(prefix(upper, len), modulus), Ordering::Less) {
        let _ = sub(prefix_mut(out, len), prefix(upper, len), modulus);
    } else {
        copy(prefix_mut(out, len), prefix(upper, len));
    }
}

/// Montgomery squaring `out = a^2 * R^{-1} mod m`.
pub const fn mont_sqr(out: &mut [u64], a: &[u64], m: &[u64], n0: u64) {
    let l = m.len();
    let mut wide = [0u64; MAX_WIDE_LIMBS];
    sqr(prefix_mut(&mut wide, 2 * l), a);
    mont_reduce(out, prefix(&wide, 2 * l), m, n0);
}

/// Montgomery exponentiation `out = base_mont^exp` (in Montgomery form) mod `m`.
///
/// `base_mont` and `r_mont` (`1` in Montgomery form) must be `< m`.
pub const fn mont_pow(
    out: &mut [u64],
    base_mont: &[u64],
    exp: &[u64],
    m: &[u64],
    r_mont: &[u64],
    n0: u64,
) {
    let l = m.len();
    assert!(out.len() >= l, "mont_pow destination too small");
    zero(out);
    let bits = bit_len(exp);
    if bits == 0 {
        copy(prefix_mut(out, l), prefix(r_mont, l));
        return;
    }
    let mut acc = [0u64; MAX_ORDER_LIMBS];
    let mut tmp = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut acc, l), prefix(base_mont, l));
    let mut b = bits - 1;
    while b > 0 {
        b -= 1;
        mont_sqr(prefix_mut(&mut tmp, l), prefix(&acc, l), m, n0);
        if bit(exp, b) {
            mont_mul(prefix_mut(&mut acc, l), prefix(&tmp, l), base_mont, m, n0);
        } else {
            copy(prefix_mut(&mut acc, l), prefix(&tmp, l));
        }
    }
    copy(prefix_mut(out, l), prefix(&acc, l));
}

/// Computes `out = base^exp mod m` for arbitrary `m > 0`.
pub const fn pow_mod(out: &mut [u64], base: &[u64], exp: &[u64], m: &[u64]) {
    let l = norm_len(m);
    assert!(l > 0 && out.len() >= l, "invalid modulus or output size");
    zero(out);
    if is_one(m) {
        return;
    }
    if is_zero(exp) {
        out[0] = 1;
        return;
    }
    let m_norm = prefix(m, l);
    if l == 1 && m_norm[0] == 2 {
        out[0] = if is_odd(base) { 1 } else { 0 };
        return;
    }
    let mut base_rem = [0u64; MAX_ORDER_LIMBS];
    rem(prefix_mut(&mut base_rem, l), base, m_norm);
    if is_zero(prefix(&base_rem, l)) {
        return;
    }
    if is_odd(m_norm) {
        let n0 = mont_n0(m_norm[0]);
        let mut r = [0u64; MAX_ORDER_LIMBS];
        let mut r2 = [0u64; MAX_ORDER_LIMBS];
        let mut base_m = [0u64; MAX_ORDER_LIMBS];
        let mut res_m = [0u64; MAX_ORDER_LIMBS];
        mont_r(prefix_mut(&mut r, l), m_norm);
        mont_r2(prefix_mut(&mut r2, l), m_norm);
        mont_mul(
            prefix_mut(&mut base_m, l),
            prefix(&base_rem, l),
            prefix(&r2, l),
            m_norm,
            n0,
        );
        mont_pow(
            prefix_mut(&mut res_m, l),
            prefix(&base_m, l),
            exp,
            m_norm,
            prefix(&r, l),
            n0,
        );
        mont_reduce(out, prefix(&res_m, l), m_norm, n0);
        return;
    }

    // Even composite modulus fallback.
    let bits = bit_len(exp);
    let mut acc = [0u64; MAX_ORDER_LIMBS];
    let mut tmp = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut acc, l), prefix(&base_rem, l));
    let mut b = bits - 1;
    while b > 0 {
        b -= 1;
        let mut wide = [0u64; MAX_WIDE_LIMBS];
        sqr(prefix_mut(&mut wide, 2 * l), prefix(&acc, l));
        rem(prefix_mut(&mut tmp, l), prefix(&wide, 2 * l), m_norm);
        if bit(exp, b) {
            mul_mod(
                prefix_mut(&mut acc, l),
                prefix(&tmp, l),
                prefix(&base_rem, l),
                m_norm,
            );
        } else {
            copy(prefix_mut(&mut acc, l), prefix(&tmp, l));
        }
    }
    copy(prefix_mut(out, l), prefix(&acc, l));
}

/// Halves `x` modulo odd `m` by `k` bits (`1 <= k <= 64`) using `n0 = -m^{-1} mod 2^64`.
///
/// Computes `x * 2^{-k} mod m` in place; requires `x < m` and `m` odd.
const fn mont_div_pow2(elem: &mut [u64], modulus: &[u64], n0: u64, shift_bits: u32) {
    let len = modulus.len();
    let mask = if shift_bits == 64 {
        u64::MAX
    } else {
        (1u64 << shift_bits) - 1
    };
    let factor = (elem[0].wrapping_mul(n0)) & mask;
    if factor == 0 {
        shr_assign(prefix_mut(elem, len), shift_bits);
        return;
    }
    let f_wide = factor as u128;
    let mut buf = [0u64; MAX_ORDER_LIMBS + 1];
    let mut carry = 0u128;
    let mut idx = 0;
    while idx < len {
        let sum = (elem[idx] as u128) + f_wide * (modulus[idx] as u128) + carry;
        buf[idx] = sum as u64;
        carry = sum >> 64;
        idx += 1;
    }
    buf[len] = carry as u64;
    if shift_bits == 64 {
        let mut idx = 0;
        while idx < len {
            elem[idx] = buf[idx + 1];
            idx += 1;
        }
    } else {
        let mut idx = 0;
        while idx < len {
            elem[idx] = (buf[idx] >> shift_bits) | (buf[idx + 1] << (64 - shift_bits));
            idx += 1;
        }
    }
}

/// Modular multiplicative inverse `out = a^{-1} mod m` via non-exponentiation binary extended GCD.
///
/// Returns `true` and writes `out` in `0..m` when `gcd(a, m) == 1` (and `m > 1`);
/// returns `false` and zeroes `out` when `a` is not invertible modulo `m`.
pub const fn inv_mod(out: &mut [u64], a: &[u64], modulus: &[u64]) -> bool {
    let len = norm_len(modulus);
    assert!(
        len > 0 && out.len() >= len,
        "invalid modulus or output size"
    );
    zero(out);
    if is_one(modulus) {
        return false;
    }
    let m_norm = prefix(modulus, len);
    let mut a_rem = [0u64; MAX_ORDER_LIMBS];
    rem(prefix_mut(&mut a_rem, len), a, m_norm);
    if is_zero(prefix(&a_rem, len)) {
        return false;
    }
    if len == 1 && m_norm[0] == 2 {
        out[0] = 1;
        return true;
    }
    if is_even(m_norm) {
        return inv_mod_euclid_even(out, prefix(&a_rem, len), m_norm);
    }

    let n0 = mont_n0(m_norm[0]);
    let mut lhs = [0u64; MAX_ORDER_LIMBS];
    let mut rhs = [0u64; MAX_ORDER_LIMBS];
    let mut coeff1 = [0u64; MAX_ORDER_LIMBS];
    let mut coeff2 = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut lhs, len), prefix(&a_rem, len));
    copy(prefix_mut(&mut rhs, len), m_norm);
    coeff1[0] = 1;

    loop {
        while let Some(tz) = trailing_zeros(prefix(&lhs, len)) {
            if tz == 0 {
                break;
            }
            let step = if tz > 64 { 64 } else { tz };
            shr_assign(prefix_mut(&mut lhs, len), step);
            mont_div_pow2(prefix_mut(&mut coeff1, len), m_norm, n0, step);
        }
        while let Some(tz) = trailing_zeros(prefix(&rhs, len)) {
            if tz == 0 {
                break;
            }
            let step = if tz > 64 { 64 } else { tz };
            shr_assign(prefix_mut(&mut rhs, len), step);
            mont_div_pow2(prefix_mut(&mut coeff2, len), m_norm, n0, step);
        }
        if is_one(prefix(&lhs, len)) {
            copy(prefix_mut(out, len), prefix(&coeff1, len));
            return true;
        }
        if is_one(prefix(&rhs, len)) {
            copy(prefix_mut(out, len), prefix(&coeff2, len));
            return true;
        }
        match cmp(prefix(&lhs, len), prefix(&rhs, len)) {
            Ordering::Equal => return false,
            Ordering::Greater => {
                let _ = sub_assign(prefix_mut(&mut lhs, len), prefix(&rhs, len));
                let borrow = sub_assign(prefix_mut(&mut coeff1, len), prefix(&coeff2, len));
                if borrow {
                    let _ = add_assign(prefix_mut(&mut coeff1, len), m_norm);
                }
            }
            Ordering::Less => {
                let _ = sub_assign(prefix_mut(&mut rhs, len), prefix(&lhs, len));
                let borrow = sub_assign(prefix_mut(&mut coeff2, len), prefix(&coeff1, len));
                if borrow {
                    let _ = add_assign(prefix_mut(&mut coeff2, len), m_norm);
                }
            }
        }
    }
}

/// Extended Euclidean fallback for general even moduli `m > 2`.
const fn inv_mod_euclid_even(out: &mut [u64], a: &[u64], m: &[u64]) -> bool {
    let l = m.len();
    let mut r0 = [0u64; MAX_ORDER_LIMBS];
    let mut r1 = [0u64; MAX_ORDER_LIMBS];
    let mut t0 = [0u64; MAX_ORDER_LIMBS];
    let mut t1 = [0u64; MAX_ORDER_LIMBS];
    copy(prefix_mut(&mut r0, l), m);
    copy(prefix_mut(&mut r1, l), a);
    t1[0] = 1;
    let mut q = [0u64; MAX_ORDER_LIMBS];
    let mut rem_buf = [0u64; MAX_ORDER_LIMBS];
    let mut prod = [0u64; MAX_ORDER_LIMBS];
    let mut next_t = [0u64; MAX_ORDER_LIMBS];
    while !is_zero(prefix(&r1, l)) {
        div_rem(
            prefix_mut(&mut q, l),
            prefix_mut(&mut rem_buf, l),
            prefix(&r0, l),
            prefix(&r1, l),
        );
        mul_mod(prefix_mut(&mut prod, l), prefix(&q, l), prefix(&t1, l), m);
        sub_mod(
            prefix_mut(&mut next_t, l),
            prefix(&t0, l),
            prefix(&prod, l),
            m,
        );
        copy(prefix_mut(&mut r0, l), prefix(&r1, l));
        copy(prefix_mut(&mut r1, l), prefix(&rem_buf, l));
        copy(prefix_mut(&mut t0, l), prefix(&t1, l));
        copy(prefix_mut(&mut t1, l), prefix(&next_t, l));
    }
    if !is_one(prefix(&r0, l)) {
        return false;
    }
    copy(prefix_mut(out, l), prefix(&t0, l));
    true
}

/// Computes `out = floor(sqrt(a))`.
///
/// # Panics
/// Panics if `a` has more than [`MAX_ORDER_LIMBS`] limbs or `out` is too small.
pub const fn isqrt(out: &mut [u64], a: &[u64]) {
    zero(out);
    let na = norm_len(a);
    if na == 0 {
        return;
    }
    assert!(na <= MAX_ORDER_LIMBS, "isqrt input exceeds MAX_ORDER_LIMBS");
    let needed = na.div_ceil(2);
    assert!(out.len() >= needed, "isqrt output too small");
    if let Some(val) = to_u128(prefix(a, na)) {
        let root = isqrt_u128(val);
        from_u128(out, root);
        return;
    }
    let bits = bit_len(prefix(a, na));
    let half = (bits - 1) / 2 + 1;
    let mut est = [0u64; MAX_ORDER_LIMBS + 1];
    est[(half / 64) as usize] = 1u64 << (half % 64);
    let mut quot = [0u64; MAX_ORDER_LIMBS + 1];
    let mut rem_buf = [0u64; MAX_ORDER_LIMBS + 1];
    let mut next = [0u64; MAX_ORDER_LIMBS + 1];
    let width = (half / 64) as usize + 1;
    loop {
        div_rem(&mut quot, &mut rem_buf, prefix(a, na), prefix(&est, width));
        let _ = add(
            prefix_mut(&mut next, width + 1),
            prefix(&est, width),
            prefix(&quot, width),
        );
        shr1_assign(prefix_mut(&mut next, width + 1));
        if !matches!(
            cmp(prefix(&next, width + 1), prefix(&est, width)),
            Ordering::Less
        ) {
            copy(prefix_mut(out, needed), prefix(&est, width));
            return;
        }
        copy(prefix_mut(&mut est, width), prefix(&next, width));
    }
}

/// Exact integer square root of a `u128`.
#[inline]
#[must_use]
pub const fn isqrt_u128(v: u128) -> u128 {
    if v == 0 {
        return 0;
    }
    let shift = v.ilog2() / 2 + 1;
    let mut x = 1u128 << shift;
    loop {
        let q = v / x;
        let next = (x & q) + ((x ^ q) >> 1);
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Returns `true` if `a` is a perfect integer square (`a == floor(sqrt(a))^2`).
#[must_use]
pub const fn is_perfect_square(a: &[u64]) -> bool {
    // Squares mod 64 can only be {0, 1, 4, 9, 16, 17, 25, 33, 36, 41, 49, 57}.
    const SQ_MOD64: u64 = (1 << 0)
        | (1 << 1)
        | (1 << 4)
        | (1 << 9)
        | (1 << 16)
        | (1 << 17)
        | (1 << 25)
        | (1 << 33)
        | (1 << 36)
        | (1 << 41)
        | (1 << 49)
        | (1 << 57);
    let na = norm_len(a);
    if na == 0 {
        return true;
    }
    if ((SQ_MOD64 >> (a[0] & 63)) & 1) == 0 {
        return false;
    }
    if let Some(tz) = trailing_zeros(prefix(a, na))
        && (tz & 1) == 1
    {
        return false;
    }
    let mut root = [0u64; MAX_ORDER_LIMBS];
    let mut sq = [0u64; MAX_WIDE_LIMBS];
    let needed = na.div_ceil(2);
    isqrt(prefix_mut(&mut root, needed), prefix(a, na));
    sqr(prefix_mut(&mut sq, 2 * needed), prefix(&root, needed));
    eq(prefix(&sq, 2 * needed), prefix(a, na))
}

// ---------------------------------------------------------------------------
// Binary polynomial arithmetic over GF(2)[x] (`u64` / `u128`)
// ---------------------------------------------------------------------------

/// Degree of nonzero polynomial `p` over GF(2), or `None` when `p == 0`.
#[inline]
#[must_use]
pub const fn gf2_poly_deg(p: u128) -> Option<u32> {
    if p == 0 { None } else { Some(p.ilog2()) }
}

/// Carry-less product of two 64-bit polynomials over GF(2).
#[inline]
#[must_use]
pub const fn gf2_poly_clmul_u64(a: u64, b: u64) -> u128 {
    let mut acc = 0u128;
    let mut x = a as u128;
    let mut y = b;
    while y != 0 {
        let tz = y.trailing_zeros();
        x <<= tz;
        acc ^= x;
        y >>= tz;
        y ^= 1;
    }
    acc
}

/// Carry-less square of a 64-bit polynomial over GF(2) (bit spreading).
#[inline]
#[must_use]
pub const fn gf2_poly_sqr_u64(a: u64) -> u128 {
    let mut acc = 0u128;
    let mut bits = a;
    while bits != 0 {
        let pos = bits.trailing_zeros();
        acc |= 1u128 << (2 * pos);
        bits &= bits - 1;
    }
    acc
}

/// Remainder of `a` modulo `b` in `GF(2)[x]`.
///
/// # Panics
/// Panics if `b == 0`.
#[inline]
#[must_use]
pub const fn gf2_poly_rem(mut a: u128, b: u128) -> u128 {
    assert!(b != 0, "GF(2)[x] division by zero");
    let db = b.ilog2();
    while a != 0 {
        let da = a.ilog2();
        if da < db {
            break;
        }
        a ^= b << (da - db);
    }
    a
}

/// Quotient and remainder of `a` by `b` in `GF(2)[x]`.
///
/// # Panics
/// Panics if `b == 0`.
#[inline]
#[must_use]
pub const fn gf2_poly_div_rem(mut a: u128, b: u128) -> (u128, u128) {
    assert!(b != 0, "GF(2)[x] division by zero");
    let db = b.ilog2();
    let mut q = 0u128;
    while a != 0 {
        let da = a.ilog2();
        if da < db {
            break;
        }
        let shift = da - db;
        q |= 1u128 << shift;
        a ^= b << shift;
    }
    (q, a)
}

/// Greatest common divisor of `a` and `b` in `GF(2)[x]`.
#[inline]
#[must_use]
pub const fn gf2_poly_gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = gf2_poly_rem(a, b);
        a = b;
        b = r;
    }
    a
}

/// Modular product `(a * b) mod poly` in `GF(2)[x]`, for `poly` of degree `1..=64`.
#[inline]
#[must_use]
pub const fn gf2_poly_mul_mod(a: u64, b: u64, poly: u128) -> u64 {
    let prod = gf2_poly_clmul_u64(a, b);
    gf2_poly_rem(prod, poly) as u64
}

/// Modular square `a^2 mod poly` in `GF(2)[x]`, for `poly` of degree `1..=64`.
#[inline]
#[must_use]
pub const fn gf2_poly_sqr_mod(a: u64, poly: u128) -> u64 {
    let sq = gf2_poly_sqr_u64(a);
    gf2_poly_rem(sq, poly) as u64
}

/// Modular inverse `a^{-1} mod poly` in `GF(2)[x]`, mapping zero to zero.
#[must_use]
pub const fn gf2_poly_inv_mod(a: u64, poly: u128) -> u64 {
    let deg = match gf2_poly_deg(poly) {
        Some(d) if d >= 1 && d <= 64 => d,
        _ => panic!("invalid GF(2) modulus polynomial degree"),
    };
    let mask = if deg == 64 {
        u64::MAX
    } else {
        (1u64 << deg) - 1
    };
    let masked = a & mask;
    if masked == 0 {
        return 0;
    }
    let mut u = masked as u128;
    let mut v = poly;
    let mut g1 = 1u128;
    let mut g2 = 0u128;
    while u != 1 {
        let mut du = u.ilog2();
        let mut dv = v.ilog2();
        if du < dv {
            let tu = u;
            u = v;
            v = tu;
            let tg = g1;
            g1 = g2;
            g2 = tg;
            let td = du;
            du = dv;
            dv = td;
        }
        let shift = du - dv;
        u ^= v << shift;
        g1 ^= g2 << shift;
        if u == 0 {
            return 0;
        }
    }
    (g1 as u64) & mask
}

/// Modular exponentiation `base^exp mod poly` in `GF(2)[x]`.
#[must_use]
pub const fn gf2_poly_pow_mod(base: u64, mut exp: u128, poly: u128) -> u64 {
    let deg = poly.ilog2();
    let mask = if deg >= 64 {
        u64::MAX
    } else {
        (1u64 << deg) - 1
    };
    let mut result = 1u64;
    let mut cur = base & mask;
    while exp > 0 {
        if exp & 1 == 1 {
            result = gf2_poly_mul_mod(result, cur, poly);
        }
        exp >>= 1;
        if exp > 0 {
            cur = gf2_poly_sqr_mod(cur, poly);
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Canonical decimal and hexadecimal formatting helpers
// ---------------------------------------------------------------------------

/// Formats `a` in canonical lowercase hexadecimal (`0x` prefix omitted) into `buf`.
///
/// Returns `None` if `buf` is too small.
pub fn format_hex<'b>(buf: &'b mut [u8], a: &[u64]) -> Option<&'b str> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let n = norm_len(a);
    if n == 0 {
        if buf.is_empty() {
            return None;
        }
        buf[0] = b'0';
        return core::str::from_utf8(&buf[..1]).ok();
    }
    let digits = (bit_len(a) as usize).div_ceil(4);
    if buf.len() < digits {
        return None;
    }
    let mut idx = digits;
    let mut limb_idx = 0;
    while limb_idx < n && idx > 0 {
        let mut word = a[limb_idx];
        let mut k = 0;
        while k < 16 && idx > 0 {
            idx -= 1;
            buf[idx] = HEX[(word & 0xF) as usize];
            word >>= 4;
            k += 1;
        }
        limb_idx += 1;
    }
    core::str::from_utf8(&buf[..digits]).ok()
}

/// Formats `a` in canonical decimal into `buf`.
///
/// Supports values up to [`MAX_ORDER_LIMBS`] limbs (4096 bits, ~1234 decimal digits).
/// Returns `None` if `buf` is too small or `a` exceeds [`MAX_ORDER_LIMBS`].
pub fn format_decimal<'b>(buf: &'b mut [u8], a: &[u64]) -> Option<&'b str> {
    const CHUNK_BASE: u64 = 10_000_000_000_000_000_000;
    let n = norm_len(a);
    if n > MAX_ORDER_LIMBS {
        return None;
    }
    if n == 0 {
        if buf.is_empty() {
            return None;
        }
        buf[0] = b'0';
        return core::str::from_utf8(&buf[..1]).ok();
    }
    let mut work = [0u64; MAX_ORDER_LIMBS];
    let mut q = [0u64; MAX_ORDER_LIMBS];
    copy(&mut work[..n], &a[..n]);
    let mut active = n;
    let mut write_pos = buf.len();
    while active > 0 {
        let rem = div_rem_u64(&mut q[..active], &work[..active], CHUNK_BASE);
        work[..active].copy_from_slice(&q[..active]);
        active = norm_len(&work[..active]);
        let mut r = rem;
        if active > 0 {
            for _ in 0..19 {
                if write_pos == 0 {
                    return None;
                }
                write_pos -= 1;
                buf[write_pos] = b'0' + (r % 10) as u8;
                r /= 10;
            }
        } else {
            while r > 0 {
                if write_pos == 0 {
                    return None;
                }
                write_pos -= 1;
                buf[write_pos] = b'0' + (r % 10) as u8;
                r /= 10;
            }
        }
    }
    let len = buf.len() - write_pos;
    buf.copy_within(write_pos.., 0);
    core::str::from_utf8(&buf[..len]).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_cmp_add_sub_roundtrip() {
        let a = [0xFFFF_FFFF_FFFF_FFFF, 0, 0];
        let b = [1, 0];
        assert_eq!(norm_len(&a), 1);
        assert_eq!(cmp(&a, &b), Ordering::Greater);
        assert_eq!(cmp(&[5, 0, 0], &[5]), Ordering::Equal);

        let mut sum = [0u64; 3];
        assert!(!add(&mut sum, &a, &b));
        assert_eq!(sum, [0, 1, 0]);

        let mut diff = [0u64; 2];
        assert!(!sub(&mut diff, &sum, &b));
        assert_eq!(diff, [u64::MAX, 0]);
        assert!(sub(&mut diff, &b, &sum));
    }

    #[test]
    fn mul_sqr_div_rem_1024_bit() {
        let mut a = [0u64; 16];
        let mut b = [0u64; 16];
        for i in 0..16 {
            a[i] = 0x1234_5678_9ABC_DEF0u64.wrapping_mul((i as u64) + 1);
            b[i] = 0xFEDC_BA98_7654_3210u64.wrapping_add((i as u64) * 17);
        }
        let mut prod = [0u64; 32];
        mul(&mut prod, &a, &b);
        let mut sq_a = [0u64; 32];
        let mut mul_aa = [0u64; 32];
        sqr(&mut sq_a, &a);
        mul(&mut mul_aa, &a, &a);
        assert_eq!(sq_a, mul_aa);

        let max16 = [u64::MAX; 16];
        sqr(&mut sq_a, &max16);
        mul(&mut mul_aa, &max16, &max16);
        assert_eq!(sq_a, mul_aa);

        // Division round-trip: (a * b + r) / b == a rem r.
        let mut rem_in = [0u64; 16];
        rem_in.copy_from_slice(&a);
        rem_in[15] &= 0x0FFF_FFFF_FFFF_FFFF;
        // Ensure rem_in < b
        let mut b_copy = b;
        b_copy[15] |= 0x8000_0000_0000_0000;
        mul(&mut prod, &a, &b_copy);
        let mut dividend = [0u64; 33];
        dividend[..32].copy_from_slice(&prod);
        let carry = add_assign(&mut dividend[..32], &rem_in);
        if carry {
            dividend[32] = 1;
        }
        let mut q = [0u64; 33];
        let mut r = [0u64; 16];
        div_rem(&mut q, &mut r, &dividend, &b_copy);
        assert!(eq(&q, &a));
        assert!(eq(&r, &rem_in));
    }

    #[test]
    fn knuth_d_addback_edge_case() {
        // Hacker's Delight tricky add-back test case where q_hat = 2^64 - 1 overflows.
        let u = [0u64, 0u64, 0x8000_0000_0000_0000u64];
        let v = [1u64, 0x8000_0000_0000_0000u64];
        let mut q = [0u64; 3];
        let mut r = [0u64; 2];
        div_rem(&mut q, &mut r, &u, &v);
        let mut check = [0u64; 4];
        mul(&mut check, &q, &v);
        add_assign(&mut check, &r);
        assert!(eq(&check, &u));
        assert_eq!(cmp(&r, &v), Ordering::Less);
    }

    #[test]
    fn montgomery_and_inv_mod_1024_bit() {
        // True 1024-bit prime: 2^1024 - 105.
        let mut modulus = [u64::MAX; 16];
        modulus[0] = u64::MAX - 104;
        let n0 = mont_n0(modulus[0]);
        assert_eq!(modulus[0].wrapping_mul(n0), u64::MAX);

        let mut mont_r_val = [0u64; 16];
        let mut r2 = [0u64; 16];
        mont_r(&mut mont_r_val, &modulus);
        mont_r2(&mut r2, &modulus);

        let mut elem_a = [0u64; 16];
        for (i, slot) in elem_a.iter_mut().enumerate() {
            *slot = 0x0102_0304_0506_0708u64.wrapping_mul((i as u64) + 3);
        }
        elem_a[15] >>= 2; // < modulus
        let mut inv = [0u64; 16];
        assert!(inv_mod(&mut inv, &elem_a, &modulus));
        let mut prod = [0u64; 16];
        mul_mod(&mut prod, &elem_a, &inv, &modulus);
        assert!(is_one(&prod));

        // Verify Montgomery mul matches mul_mod.
        let mut elem_b = elem_a;
        elem_b[0] ^= 0x5555;
        let mut am = [0u64; 16];
        let mut bm = [0u64; 16];
        let mut pm = [0u64; 16];
        let mut p_out = [0u64; 16];
        mont_mul(&mut am, &elem_a, &r2, &modulus, n0);
        mont_mul(&mut bm, &elem_b, &r2, &modulus, n0);
        mont_mul(&mut pm, &am, &bm, &modulus, n0);
        mont_reduce(&mut p_out, &pm, &modulus, n0);
        mul_mod(&mut prod, &elem_a, &elem_b, &modulus);
        assert_eq!(p_out, prod);

        // Non-invertible element returns false.
        let mut zero_buf = [0u64; 16];
        assert!(!inv_mod(&mut zero_buf, &modulus, &modulus));
        assert!(!inv_mod(&mut zero_buf, &[0], &modulus));
    }

    #[test]
    fn inv_mod_const_eval_and_even_mod() {
        const P25519: [u64; 4] = [
            0xFFFF_FFFF_FFFF_FFED,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        const A: [u64; 4] = [123_456_789, 987_654_321, 555_555_555, 42];
        const INV_A: [u64; 4] = {
            let mut out = [0u64; 4];
            assert!(inv_mod(&mut out, &A, &P25519));
            out
        };
        const P1024: [u64; 16] = [
            u64::MAX - 104,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
        ];
        const A1024: [u64; 16] = [
            0x1234_5678,
            0x9ABC_DEF0,
            7,
            11,
            13,
            17,
            19,
            23,
            29,
            31,
            37,
            41,
            43,
            47,
            53,
            59,
        ];
        const INV_1024: [u64; 16] = {
            let mut out = [0u64; 16];
            assert!(inv_mod(&mut out, &A1024, &P1024));
            out
        };
        let mut prod = [0u64; 4];
        mul_mod(&mut prod, &A, &INV_A, &P25519);
        assert!(is_one(&prod));
        let mut prod1024 = [0u64; 16];
        mul_mod(&mut prod1024, &A1024, &INV_1024, &P1024);
        assert!(is_one(&prod1024));

        // Even modulus 12: 5^-1 = 5, 6^-1 = None.
        let mut out = [0u64; 1];
        assert!(inv_mod(&mut out, &[5], &[12]));
        assert_eq!(out[0], 5);
        assert!(!inv_mod(&mut out, &[6], &[12]));
    }

    #[test]
    fn isqrt_and_perfect_square_checks() {
        for v in 0..=200u128 {
            let s = isqrt_u128(v);
            assert!(s * s <= v && (s + 1) * (s + 1) > v);
        }
        assert_eq!(isqrt_u128(u128::MAX), (1u128 << 64) - 1);

        // 1024-bit perfect square and adjacent non-squares.
        let mut root = [0u64; 8];
        for (i, slot) in root.iter_mut().enumerate() {
            *slot = 0xAAAA_BBBB_CCCC_DDDDu64.wrapping_add(i as u64);
        }
        let mut sq = [0u64; 16];
        sqr(&mut sq, &root);
        assert!(is_perfect_square(&sq));
        let mut got_root = [0u64; 8];
        isqrt(&mut got_root, &sq);
        assert_eq!(got_root, root);

        let mut plus1 = sq;
        add_u64_assign(&mut plus1, 1);
        assert!(!is_perfect_square(&plus1));
        isqrt(&mut got_root, &plus1);
        assert_eq!(got_root, root);

        let mut minus1 = sq;
        sub_u64_assign(&mut minus1, 1);
        assert!(!is_perfect_square(&minus1));
        isqrt(&mut got_root, &minus1);
        let mut expected_minus1 = root;
        sub_u64_assign(&mut expected_minus1, 1);
        assert_eq!(got_root, expected_minus1);
    }

    #[test]
    fn two_adicity_and_formatting() {
        assert_eq!(two_adicity(&[0]), None);
        assert_eq!(two_adicity(&[1]), None);
        assert_eq!(two_adicity(&[2]), Some(0));
        assert_eq!(two_adicity(&[0, 1]), Some(0)); // 2^64
        assert_eq!(two_adicity(&[1, 1]), Some(64)); // 2^64 + 1
        assert_eq!(two_adicity(&[0xFFFF_FFFF_0000_0001]), Some(32)); // Goldilocks

        let mut buf = [0u8; 64];
        assert_eq!(format_decimal(&mut buf, &[0]).unwrap(), "0");
        assert_eq!(
            format_decimal(&mut buf, &[0xFFFF_FFFF_0000_0001]).unwrap(),
            "18446744069414584321"
        );
        assert_eq!(
            format_decimal(&mut buf, &[0, 1]).unwrap(),
            "18446744073709551616"
        );
        assert_eq!(
            format_hex(&mut buf, &[0xDEAD_BEEF, 0x1]).unwrap(),
            "100000000deadbeef"
        );
    }

    #[test]
    fn gf2_poly_ops_degree_64() {
        let poly = (1u128 << 64) | 0x1B;
        let a = 0x1234_5678_9ABC_DEF1u64;
        let inv = gf2_poly_inv_mod(a, poly);
        assert_eq!(gf2_poly_mul_mod(a, inv, poly), 1);
        assert_eq!(gf2_poly_sqr_mod(a, poly), gf2_poly_mul_mod(a, a, poly));
        assert_eq!(gf2_poly_inv_mod(0, poly), 0);
        assert_eq!(gf2_poly_pow_mod(a, (1u128 << 64) - 1, poly), 1);
    }
}
