//! Expansion logic for `fgf::elem!(FieldType, <literal>)`.

use proc_macro2::{Literal, Span, TokenStream};
use quote::quote;
use syn::ext::IdentExt;
use syn::parenthesized;
use syn::parse::{Parse, ParseStream};

use crate::lit::{ElemLitAst, parse_elem_lit};

/// Parsed input to `elem_impl!`.
pub(crate) struct ElemMacroInput {
    pub(crate) krate: TokenStream,
    pub(crate) field_ty: syn::Type,
    pub(crate) lit: ElemLitAst,
}

impl Parse for ElemMacroInput {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let _: syn::Token![@] = input.parse()?;
        let tag: syn::Ident = input.call(syn::Ident::parse_any)?;
        if tag != "crate" {
            return Err(syn::Error::new(
                tag.span(),
                "elem_impl! requires `@crate(...)` from `fgf::elem!`",
            ));
        }
        let krate_buf;
        parenthesized!(krate_buf in input);
        let krate: TokenStream = krate_buf.parse()?;

        let field_buf;
        parenthesized!(field_buf in input);
        let field_ty: syn::Type = field_buf.parse()?;
        if !field_buf.is_empty() {
            return Err(field_buf.error("expected a single field type"));
        }

        let lit = parse_elem_lit(input)?;
        if !input.is_empty() {
            return Err(input.error("unexpected extra tokens in `elem!` literal"));
        }

        Ok(Self {
            krate,
            field_ty,
            lit,
        })
    }
}

/// Emits a `const` `Elem<FieldType>` construction expression with compile-time validation.
pub(crate) fn expand_elem(input: ElemMacroInput) -> syn::Result<TokenStream> {
    let krate = &input.krate;
    let ty = quote::ToTokens::to_token_stream(&input.field_ty);
    validate_list_min_len(&input.lit)?;
    let body = emit_elem_expr(krate, &ty, &input.lit);
    Ok(quote! {
        const {
            let () = <#ty as #krate::__private::FieldLit>::CHECK_VALID;
            #body
        }
    })
}

fn validate_list_min_len(ast: &ElemLitAst) -> syn::Result<()> {
    if let ElemLitAst::List { items, span } = ast {
        if items.len() < 2 {
            return Err(syn::Error::new(
                *span,
                format!(
                    "extension component list requires at least 2 elements (got {})",
                    items.len()
                ),
            ));
        }
        for item in items {
            validate_list_min_len(item)?;
        }
    }
    Ok(())
}

fn emit_elem_expr(krate: &TokenStream, ty: &TokenStream, ast: &ElemLitAst) -> TokenStream {
    match ast {
        ElemLitAst::Scalar {
            limbs,
            negative: false,
            ..
        } if limbs.is_empty() => {
            quote! {
                {
                    let () = <#ty as #krate::__private::FieldLit>::CHECK_VALID;
                    <#krate::Elem<#ty> as #krate::FieldElem>::ZERO
                }
            }
        }
        ElemLitAst::Scalar {
            limbs, negative, ..
        } => {
            let limb_lits: Vec<Literal> = limbs.iter().map(|&w| Literal::u64_suffixed(w)).collect();
            let neg_bool = if *negative {
                quote! { true }
            } else {
                quote! { false }
            };
            quote! {
                #krate::__private::ElemLitBuilder::<
                    #ty,
                    <#ty as #krate::__private::FieldLit>::Marker,
                >::scalar(&[#(#limb_lits),*], #neg_bool)
            }
        }
        ElemLitAst::List { items, .. } => {
            let base_ty = quote! { <#ty as #krate::__private::ExtLitBase>::LitBase };
            let comp_exprs: Vec<TokenStream> = items
                .iter()
                .map(|item| emit_elem_expr(krate, &base_ty, item))
                .collect();
            let tree_expr = emit_lit_node(krate, ast);
            // Mixed site avoids shadowing user identifiers in nested expressions.
            let tree_ident = syn::Ident::new("__FGF_ELEM_LIT_TREE", Span::mixed_site());
            quote! {
                {
                    const #tree_ident: #krate::__private::LitNode<'static> = #tree_expr;
                    #krate::__private::ElemLitBuilder::<
                        #ty,
                        <#ty as #krate::__private::FieldLit>::Marker,
                    >::ext(&#tree_ident, [#(#comp_exprs),*])
                }
            }
        }
    }
}

fn emit_lit_node(krate: &TokenStream, ast: &ElemLitAst) -> TokenStream {
    match ast {
        ElemLitAst::Scalar {
            limbs,
            negative: false,
            ..
        } if limbs.is_empty() => quote! { #krate::__private::LitNode::Zero },
        ElemLitAst::Scalar {
            limbs, negative, ..
        } => {
            let limb_lits: Vec<Literal> = limbs.iter().map(|&w| Literal::u64_suffixed(w)).collect();
            let neg_bool = if *negative {
                quote! { true }
            } else {
                quote! { false }
            };
            quote! {
                #krate::__private::LitNode::Scalar {
                    limbs: &[#(#limb_lits),*],
                    negative: #neg_bool,
                }
            }
        }
        ElemLitAst::List { items, .. } => {
            let nodes: Vec<TokenStream> = items.iter().map(|i| emit_lit_node(krate, i)).collect();
            quote! {
                #krate::__private::LitNode::Ext(&[#(#nodes),*])
            }
        }
    }
}
