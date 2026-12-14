//! Arbitrary-width integer and element literal parsing for `field!` and `elem!`.

use core::cmp::Ordering;

use fgf_core::limb::{bit_len, cmp, div_rem_u64, norm_len};
use proc_macro2::Span;
use syn::parse::ParseStream;
use syn::{LitInt, Token, bracketed};

/// Arbitrary-depth element literal AST shared by `field!` and `elem!`.
#[derive(Clone, Debug)]
pub(crate) enum ElemLitAst {
    /// Integer scalar (`k` or `-k`), normalized little-endian `u64` limbs (`vec![]` iff `k == 0`).
    Scalar {
        limbs: Vec<u64>,
        negative: bool,
        span: Span,
    },
    /// Bracketed component list `[e_0, e_1, ..., e_{D-1}]`, constant term first.
    List { items: Vec<ElemLitAst>, span: Span },
}

impl ElemLitAst {
    /// Returns the source span covering this literal node.
    #[must_use]
    pub(crate) fn span(&self) -> Span {
        match self {
            Self::Scalar { span, .. } | Self::List { span, .. } => *span,
        }
    }
}

/// Parses an element literal (`integer`, `-integer`, or `[e_0, ...]`) from `input`.
pub(crate) fn parse_elem_lit(input: ParseStream<'_>) -> syn::Result<ElemLitAst> {
    if input.peek(syn::token::Bracket) {
        let content;
        let bracket_tok = bracketed!(content in input);
        let mut items = Vec::new();
        while !content.is_empty() {
            items.push(parse_elem_lit(&content)?);
            if content.is_empty() {
                break;
            }
            let _: Token![,] = content.parse()?;
        }
        Ok(ElemLitAst::List {
            items,
            span: bracket_tok.span.join(),
        })
    } else if input.peek(Token![-]) {
        let minus: Token![-] = input.parse()?;
        if !input.peek(LitInt) {
            return Err(syn::Error::new(
                minus.span,
                "expected integer literal immediately after `-`",
            ));
        }
        let lit: LitInt = input.parse()?;
        let limbs = parse_unsigned_int_limbs(&lit)?;
        let span = minus.span.join(lit.span()).unwrap_or_else(|| lit.span());
        Ok(ElemLitAst::Scalar {
            limbs,
            negative: true,
            span,
        })
    } else if input.peek(LitInt) {
        let lit: LitInt = input.parse()?;
        let limbs = parse_unsigned_int_limbs(&lit)?;
        Ok(ElemLitAst::Scalar {
            limbs,
            negative: false,
            span: lit.span(),
        })
    } else {
        Err(input
            .error("expected integer literal, `-integer`, or `[...]` extension component list"))
    }
}

/// Parses an unsigned Rust integer literal (`dec`, `0x`, `0b`, `0o`, `_`, no suffix) into
/// normalized little-endian `u64` limbs (`vec![]` for `0`).
pub(crate) fn parse_unsigned_int_limbs(lit: &LitInt) -> syn::Result<Vec<u64>> {
    if !lit.suffix().is_empty() {
        return Err(syn::Error::new(
            lit.span(),
            format!(
                "unexpected integer literal suffix `{}` in field/element literal",
                lit.suffix()
            ),
        ));
    }
    let text = lit.to_string();
    parse_radix_limbs(&text, lit.span())
}

fn parse_radix_limbs(raw: &str, span: Span) -> syn::Result<Vec<u64>> {
    let stripped: String = raw.chars().filter(|&c| c != '_').collect();
    if stripped.starts_with('-') {
        return Err(syn::Error::new(
            span,
            "expected non-negative integer literal",
        ));
    }
    let (radix, digits) = if let Some(rest) = stripped
        .strip_prefix("0x")
        .or_else(|| stripped.strip_prefix("0X"))
    {
        (16u32, rest)
    } else if let Some(rest) = stripped
        .strip_prefix("0b")
        .or_else(|| stripped.strip_prefix("0B"))
    {
        (2u32, rest)
    } else if let Some(rest) = stripped
        .strip_prefix("0o")
        .or_else(|| stripped.strip_prefix("0O"))
    {
        (8u32, rest)
    } else {
        (10u32, stripped.as_str())
    };
    if digits.is_empty() {
        return Err(syn::Error::new(span, "empty integer literal"));
    }

    let mut limbs: Vec<u64> = Vec::new();
    for ch in digits.chars() {
        let Some(d) = ch.to_digit(radix) else {
            return Err(syn::Error::new(
                span,
                format!("invalid base-{radix} digit `{ch}` in integer literal"),
            ));
        };
        limbs_mul_add_small(&mut limbs, u64::from(radix), u64::from(d));
    }
    normalize_limbs(&mut limbs);
    Ok(limbs)
}

fn limbs_mul_add_small(limbs: &mut Vec<u64>, mul: u64, add: u64) {
    let mut carry = u128::from(add);
    let m = u128::from(mul);
    for slot in limbs.iter_mut() {
        let prod = u128::from(*slot) * m + carry;
        *slot = prod as u64;
        carry = prod >> 64;
    }
    if carry != 0 {
        limbs.push(carry as u64);
    }
}

/// Removes trailing zero limbs so canonical `0` is empty `&[]`.
pub(crate) fn normalize_limbs(limbs: &mut Vec<u64>) {
    while matches!(limbs.last(), Some(&0)) {
        limbs.pop();
    }
}

/// Returns bit length of arbitrary normalized/unnormalized limbs.
#[must_use]
pub(crate) fn limbs_bits(limbs: &[u64]) -> u32 {
    bit_len(limbs)
}

/// Compares two limb slices in little-endian order.
#[must_use]
pub(crate) fn limbs_cmp(a: &[u64], b: &[u64]) -> Ordering {
    cmp(a, b)
}

/// Returns `a - b` in `width` limbs assuming `a >= b`.
#[must_use]
pub(crate) fn limbs_sub_fixed(a: &[u64], b: &[u64], width: usize) -> Vec<u64> {
    let mut out = vec![0u64; width];
    let mut borrow: u128 = 0;
    for (i, slot) in out.iter_mut().enumerate() {
        let av = u128::from(a.get(i).copied().unwrap_or(0));
        let bv = u128::from(b.get(i).copied().unwrap_or(0));
        if av >= bv + borrow {
            *slot = (av - bv - borrow) as u64;
            borrow = 0;
        } else {
            *slot = ((1u128 << 64) + av - bv - borrow) as u64;
            borrow = 1;
        }
    }
    out
}

/// Formats normalized little-endian `u64` limbs as a decimal string.
#[must_use]
pub(crate) fn limbs_to_decimal(limbs: &[u64]) -> String {
    let n = norm_len(limbs);
    if n == 0 {
        return String::from("0");
    }
    if n == 1 {
        return limbs[0].to_string();
    }
    const BASE: u64 = 1_000_000_000_000_000_000;
    let mut work = limbs[..n].to_vec();
    let mut chunks = Vec::new();
    while let Some(len) = Some(norm_len(&work)).filter(|&l| l > 0) {
        let mut q = vec![0u64; len];
        let rem = div_rem_u64(&mut q, &work[..len], BASE);
        chunks.push(rem);
        work.truncate(len);
        work.copy_from_slice(&q);
    }
    let mut out = String::new();
    if let Some((&top, rest)) = chunks.split_last() {
        out.push_str(&top.to_string());
        for &c in rest.iter().rev() {
            use core::fmt::Write as _;
            let _ = write!(out, "{c:018}");
        }
    }
    out
}

/// Converts normalized `u64` limbs to `u64` if value fits.
#[must_use]
pub(crate) fn limbs_to_u64(limbs: &[u64]) -> Option<u64> {
    let n = norm_len(limbs);
    match n {
        0 => Some(0),
        1 => Some(limbs[0]),
        _ => None,
    }
}

/// Converts normalized `u64` limbs to `u128` if value fits.
#[must_use]
pub(crate) fn limbs_to_u128(limbs: &[u64]) -> Option<u128> {
    let n = norm_len(limbs);
    match n {
        0 => Some(0),
        1 => Some(u128::from(limbs[0])),
        2 => Some(u128::from(limbs[0]) | (u128::from(limbs[1]) << 64)),
        _ => None,
    }
}
