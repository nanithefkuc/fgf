//! Syntax parser for `fgf::field!`.

use proc_macro2::{Span, TokenStream};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::{
    Attribute, Ident, LitBool, LitInt, LitStr, Path, Token, Visibility, bracketed, parenthesized,
};

use crate::lit::{ElemLitAst, parse_elem_lit, parse_unsigned_int_limbs};

/// Top-level parsed invocation of `field_impl!`.
pub(crate) struct FieldBlockInput {
    pub(crate) internal: bool,
    pub(crate) krate: TokenStream,
    pub(crate) decls: Vec<FieldDecl>,
}

/// One field declaration inside a `field!` block.
pub(crate) struct FieldDecl {
    pub(crate) attrs: Vec<Attribute>,
    pub(crate) vis: Visibility,
    pub(crate) name: Ident,
    pub(crate) kind: CtorKind,
    pub(crate) opts: FieldOptions,
}

/// Constructor form after `Vis Name = ...`.
pub(crate) enum CtorKind {
    Prime {
        modulus: Vec<u64>,
        modulus_span: Span,
    },
    Binary {
        poly: Vec<u64>,
        poly_span: Span,
    },
    Extension {
        base: Path,
        relation: ElemLitAst,
    },
    InternalGf1 {
        ctor_span: Span,
    },
}

/// Parsed factor entry (`limbs`, source span) and enclosing bracket span.
pub(crate) type GroupOrderFactorsOpt = (Vec<(Vec<u64>, Span)>, Span);

/// Optional named arguments following the defining constructor parameter(s).
#[derive(Default)]
pub(crate) struct FieldOptions {
    pub(crate) name: Option<(String, Span)>,
    pub(crate) storage: Option<(StorageOpt, Span)>,
    pub(crate) basis: Option<(BasisOpt, Span)>,
    pub(crate) generator: Option<(ElemLitAst, Span)>,
    pub(crate) two_adic_root: Option<(ElemLitAst, Span)>,
    pub(crate) group_order_factors: Option<GroupOrderFactorsOpt>,
    pub(crate) probable_prime: Option<(bool, Span)>,
    pub(crate) display: Option<(DisplayOpt, Span)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StorageOpt {
    Components,
    Packed,
}

#[derive(Clone)]
pub(crate) enum BasisOpt {
    Normal { elem: Vec<u64>, span: Span },
    Cantor { seed: Vec<u64>, span: Span },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisplayOpt {
    Standard,
    BareBinaryHex,
}

impl Parse for FieldBlockInput {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut internal = false;
        let mut krate: Option<TokenStream> = None;

        while input.peek(Token![@]) {
            let _: Token![@] = input.parse()?;
            let tag: Ident = input.call(Ident::parse_any)?;
            match tag.to_string().as_str() {
                "internal" => internal = true,
                "crate" => {
                    let inner;
                    parenthesized!(inner in input);
                    krate = Some(inner.parse()?);
                }
                other => {
                    return Err(syn::Error::new(
                        tag.span(),
                        format!("unknown internal macro tag `@{other}`"),
                    ));
                }
            }
        }

        let krate = krate.ok_or_else(|| {
            syn::Error::new(
                Span::call_site(),
                "field_impl! requires `@crate(...)` from `fgf::field!`",
            )
        })?;

        let mut decls = Vec::new();
        while !input.is_empty() {
            decls.push(parse_decl(input, internal)?);
        }
        if decls.is_empty() {
            return Err(syn::Error::new(
                Span::call_site(),
                "expected at least one field declaration in `field! { ... }`",
            ));
        }

        Ok(Self {
            internal,
            krate,
            decls,
        })
    }
}

fn parse_decl(input: ParseStream<'_>, internal: bool) -> syn::Result<FieldDecl> {
    let attrs = input.call(Attribute::parse_outer)?;
    let vis: Visibility = input.parse()?;
    let name: Ident = input.parse()?;
    let _: Token![=] = input.parse()?;
    let ctor: Ident = input.parse()?;
    let args;
    parenthesized!(args in input);
    let _: Token![;] = input.parse()?;

    let ctor_str = ctor.to_string();
    let kind = match ctor_str.as_str() {
        "prime" => {
            if args.peek(Token![-]) {
                let minus: Token![-] = args.parse()?;
                return Err(syn::Error::new(
                    minus.span,
                    "prime modulus must be an odd integer >= 3",
                ));
            }
            let lit: LitInt = args.parse()?;
            let modulus = parse_unsigned_int_limbs(&lit)?;
            if !args.is_empty() {
                let _: Token![,] = args.parse()?;
            }
            CtorKind::Prime {
                modulus,
                modulus_span: lit.span(),
            }
        }
        "binary" => {
            if args.peek(Token![-]) {
                let minus: Token![-] = args.parse()?;
                return Err(syn::Error::new(
                    minus.span,
                    "binary defining polynomial must be positive",
                ));
            }
            let lit: LitInt = args.parse()?;
            let poly = parse_unsigned_int_limbs(&lit)?;
            if !args.is_empty() {
                let _: Token![,] = args.parse()?;
            }
            CtorKind::Binary {
                poly,
                poly_span: lit.span(),
            }
        }
        "extension" => {
            let base: Path = args.parse()?;
            let _: Token![,] = args.parse()?;
            let relation = parse_elem_lit(&args)?;
            if !args.is_empty() {
                let _: Token![,] = args.parse()?;
            }
            CtorKind::Extension { base, relation }
        }
        "__gf1" => {
            if !internal {
                return Err(syn::Error::new(
                    ctor.span(),
                    "degree-1 binary form `__gf1` is internal to `fgf`; use `fgf::binary::Gf1`",
                ));
            }
            CtorKind::InternalGf1 {
                ctor_span: ctor.span(),
            }
        }
        _ => {
            return Err(syn::Error::new(
                ctor.span(),
                format!(
                    "unknown field constructor `{ctor_str}`; expected `prime`, `binary`, or `extension`"
                ),
            ));
        }
    };

    let opts = parse_options(&args, internal, &kind)?;
    Ok(FieldDecl {
        attrs,
        vis,
        name,
        kind,
        opts,
    })
}

fn parse_options(
    input: ParseStream<'_>,
    internal: bool,
    kind: &CtorKind,
) -> syn::Result<FieldOptions> {
    let mut opts = FieldOptions::default();

    while !input.is_empty() {
        let key: Ident = input.parse()?;
        let key_span = key.span();
        let key_str = key.to_string();

        if key_str == "certificate" {
            return Err(syn::Error::new(
                key_span,
                "reserved option `certificate` is not supported in fgf 5.0",
            ));
        }

        let _: Token![=] = input.parse()?;

        match key_str.as_str() {
            "name" => {
                if opts.name.is_some() {
                    return Err(syn::Error::new(key_span, "duplicate option `name`"));
                }
                let s: LitStr = input.parse()?;
                opts.name = Some((s.value(), s.span()));
            }
            "storage" => {
                if opts.storage.is_some() {
                    return Err(syn::Error::new(key_span, "duplicate option `storage`"));
                }
                if !matches!(kind, CtorKind::Extension { .. }) {
                    return Err(syn::Error::new(
                        key_span,
                        "`storage` option is valid only on `extension(...)` declarations",
                    ));
                }
                let val: Ident = input.parse()?;
                let mode = match val.to_string().as_str() {
                    "components" => StorageOpt::Components,
                    "packed" => StorageOpt::Packed,
                    other => {
                        return Err(syn::Error::new(
                            val.span(),
                            format!("unknown storage `{other}`; expected `components` or `packed`"),
                        ));
                    }
                };
                opts.storage = Some((mode, val.span()));
            }
            "basis" => {
                if opts.basis.is_some() {
                    return Err(syn::Error::new(key_span, "duplicate option `basis`"));
                }
                if !matches!(kind, CtorKind::Binary { .. }) {
                    return Err(syn::Error::new(
                        key_span,
                        "`basis` option is valid only on `binary(...)` declarations",
                    ));
                }
                let basis_ident: Ident = input.parse()?;
                let inner;
                parenthesized!(inner in input);
                if inner.peek(Token![-]) {
                    let minus: Token![-] = inner.parse()?;
                    return Err(syn::Error::new(
                        minus.span,
                        "basis parameter must be a non-negative integer literal",
                    ));
                }
                let lit: LitInt = inner.parse()?;
                if !inner.is_empty() {
                    return Err(inner.error("unexpected extra tokens inside `basis = ...(...)`"));
                }
                let words = parse_unsigned_int_limbs(&lit)?;
                let basis = match basis_ident.to_string().as_str() {
                    "normal" => BasisOpt::Normal {
                        elem: words,
                        span: lit.span(),
                    },
                    "cantor" => BasisOpt::Cantor {
                        seed: words,
                        span: lit.span(),
                    },
                    other => {
                        return Err(syn::Error::new(
                            basis_ident.span(),
                            format!(
                                "unknown binary basis `{other}`; expected `normal(...)` or `cantor(...)`"
                            ),
                        ));
                    }
                };
                opts.basis = Some((basis, key_span));
            }
            "generator" => {
                if opts.generator.is_some() {
                    return Err(syn::Error::new(key_span, "duplicate option `generator`"));
                }
                let ast = parse_elem_lit(input)?;
                let span = ast.span();
                opts.generator = Some((ast, span));
            }
            "two_adic_root" => {
                if opts.two_adic_root.is_some() {
                    return Err(syn::Error::new(
                        key_span,
                        "duplicate option `two_adic_root`",
                    ));
                }
                if matches!(kind, CtorKind::Binary { .. } | CtorKind::InternalGf1 { .. }) {
                    return Err(syn::Error::new(
                        key_span,
                        "binary fields have TWO_ADICITY == 0 and do not accept `two_adic_root`",
                    ));
                }
                let ast = parse_elem_lit(input)?;
                let span = ast.span();
                opts.two_adic_root = Some((ast, span));
            }
            "group_order_factors" => {
                if opts.group_order_factors.is_some() {
                    return Err(syn::Error::new(
                        key_span,
                        "duplicate option `group_order_factors`",
                    ));
                }
                let list;
                let bracket = bracketed!(list in input);
                let mut factors = Vec::new();
                while !list.is_empty() {
                    if list.peek(Token![-]) {
                        let minus: Token![-] = list.parse()?;
                        return Err(syn::Error::new(
                            minus.span,
                            "group-order prime factors must be positive integers >= 2",
                        ));
                    }
                    let lit: LitInt = list.parse()?;
                    let limbs = parse_unsigned_int_limbs(&lit)?;
                    factors.push((limbs, lit.span()));
                    if list.is_empty() {
                        break;
                    }
                    let _: Token![,] = list.parse()?;
                }
                opts.group_order_factors = Some((factors, bracket.span.join()));
            }
            "probable_prime" => {
                if opts.probable_prime.is_some() {
                    return Err(syn::Error::new(
                        key_span,
                        "duplicate option `probable_prime`",
                    ));
                }
                if !matches!(kind, CtorKind::Prime { .. }) {
                    return Err(syn::Error::new(
                        key_span,
                        "`probable_prime` option is valid only on `prime(...)` declarations",
                    ));
                }
                let flag: LitBool = input.parse()?;
                opts.probable_prime = Some((flag.value(), flag.span()));
            }
            "display" => {
                if !internal {
                    return Err(syn::Error::new(
                        key_span,
                        "unknown option `display` in `field!` declaration",
                    ));
                }
                if opts.display.is_some() {
                    return Err(syn::Error::new(key_span, "duplicate option `display`"));
                }
                if !matches!(
                    kind,
                    CtorKind::Binary { .. }
                        | CtorKind::Extension { .. }
                        | CtorKind::InternalGf1 { .. }
                ) {
                    return Err(syn::Error::new(
                        key_span,
                        "`display` option is valid only on internal binary declarations",
                    ));
                }
                let style: Ident = input.parse()?;
                let opt = match style.to_string().as_str() {
                    "bare_binary_hex" => DisplayOpt::BareBinaryHex,
                    "standard" => DisplayOpt::Standard,
                    other => {
                        return Err(syn::Error::new(
                            style.span(),
                            format!("unknown internal display mode `{other}`"),
                        ));
                    }
                };
                opts.display = Some((opt, key_span));
            }
            other => {
                return Err(syn::Error::new(
                    key_span,
                    format!("unknown field option `{other}`"),
                ));
            }
        }

        if input.is_empty() {
            break;
        }
        let _: Token![,] = input.parse()?;
    }

    Ok(opts)
}
