//! Hygienic Rust code generation for `fgf::field!`.

use fgf_core::descriptor::{Descriptor, Node, Storage};
use proc_macro2::{Literal, Span, TokenStream};
use quote::{format_ident, quote};

use crate::lit::limbs_bits;
use crate::parse::{DisplayOpt, StorageOpt};
use crate::validate::{BaseTarget, ValidatedBlock, ValidatedDecl, ValidatedKind};

/// Emits zero-overhead static `Spec` modules and single-item type aliases for a validated block.
pub(crate) fn emit_block(block: ValidatedBlock) -> TokenStream {
    let krate = &block.krate;
    let items: Vec<TokenStream> = block
        .items
        .into_iter()
        .map(|decl| emit_decl(krate, block.internal, decl))
        .collect();
    quote! { #(#items)* }
}

fn spec_mod_ident(name: &syn::Ident) -> syn::Ident {
    format_ident!("__fgf_spec_{}", name, span = Span::mixed_site())
}

fn emit_decl(krate: &TokenStream, internal: bool, decl: ValidatedDecl) -> TokenStream {
    let attrs = &decl.attrs;
    let cfg_attrs: Vec<&syn::Attribute> =
        attrs.iter().filter(|a| a.path().is_ident("cfg")).collect();
    let vis = &decl.vis;
    let ident = &decl.ident;
    let spec_mod = spec_mod_ident(ident);

    if matches!(decl.kind, ValidatedKind::InternalGf1) {
        return quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(non_snake_case, dead_code, unnameable_types)]
            mod #spec_mod {
                const _INTERNAL_SEAL: () = #krate::field::__INTERNAL_MACRO_SEAL;
                pub type FieldTy = #krate::field::binary_family::Gf1;
            }
            #(#attrs)*
            #vis use #krate::field::binary_family::Gf1;
        };
    }

    let name_lit = Literal::string(&decl.name);

    let internal_seal = if internal {
        quote! { const _INTERNAL_SEAL: () = #krate::field::__INTERNAL_MACRO_SEAL; }
    } else {
        quote! {}
    };

    let mut base_check = quote! {};
    let mod_body = match &decl.kind {
        ValidatedKind::Prime {
            modulus,
            word_bits,
            mont_n0,
            mont_r,
            mont_r2,
            two_adicity,
            generator,
            two_adic_root,
            fingerprint,
        } => {
            let w_ty = word_type_tokens(krate, *word_bits);
            let mod_expr = word_value_expr(krate, *word_bits, modulus);
            let mr_expr = word_value_expr(krate, *word_bits, mont_r);
            let mr2_expr = word_value_expr(krate, *word_bits, mont_r2);
            let n0_lit = Literal::u64_unsuffixed(*mont_n0);
            let ta_lit = Literal::u32_unsuffixed(*two_adicity);
            let fp_lit = Literal::u128_unsuffixed(*fingerprint);

            let gen_opt_expr = match generator {
                Some(gw) => {
                    let e = word_value_expr(krate, *word_bits, gw);
                    quote! { ::core::option::Option::Some(#e) }
                }
                None => quote! { ::core::option::Option::None },
            };
            let root_opt_expr = match two_adic_root {
                Some(rw) => {
                    let e = word_value_expr(krate, *word_bits, rw);
                    quote! { ::core::option::Option::Some(#e) }
                }
                None => quote! { ::core::option::Option::None },
            };

            let gen_impl = match generator {
                Some(gw) => {
                    let e = word_value_expr(krate, *word_bits, gw);
                    quote! {
                        impl #krate::__private::GeneratorSpec<FieldTy> for Spec {
                            const GENERATOR: #krate::Elem<FieldTy> =
                                #krate::Elem::<FieldTy>::from_raw(#e);
                        }
                    }
                }
                None => quote! {},
            };
            let root_impl = match two_adic_root {
                Some(rw) => {
                    let e = word_value_expr(krate, *word_bits, rw);
                    quote! {
                        impl #krate::__private::TwoAdicRootSpec<FieldTy> for Spec {
                            const TWO_ADIC_ROOT: #krate::Elem<FieldTy> =
                                #krate::Elem::<FieldTy>::from_raw(#e);
                        }
                    }
                }
                None => quote! {},
            };

            quote! {
                pub type FieldTy = #krate::prime::Prime<Spec, #w_ty>;
                impl #krate::__private::PrimeSpec<#w_ty> for Spec {
                    const NAME: &'static str = #name_lit;
                    const MODULUS: #w_ty = #mod_expr;
                    const MONT_N0: u64 = #n0_lit;
                    const MONT_R: #w_ty = #mr_expr;
                    const MONT_R2: #w_ty = #mr2_expr;
                    const TWO_ADICITY: u32 = #ta_lit;
                    const GENERATOR: ::core::option::Option<#w_ty> = #gen_opt_expr;
                    const TWO_ADIC_ROOT: ::core::option::Option<#w_ty> = #root_opt_expr;
                    const FINGERPRINT: u128 = #fp_lit;
                }
                #gen_impl
                #root_impl
            }
        }
        ValidatedKind::BinaryPoly {
            word_bits,
            degree,
            poly,
            generator,
            display,
            fingerprint,
        } => {
            let w_ty = word_type_tokens(krate, *word_bits);
            let deg_lit = Literal::u32_unsuffixed(*degree);
            let poly_lit = Literal::u128_unsuffixed(*poly);
            let fp_lit = Literal::u128_unsuffixed(*fingerprint);
            let disp_expr = display_expr(krate, *display);

            let gen_opt_expr = match generator {
                Some(g) => {
                    let g_lit = Literal::u64_unsuffixed(*g);
                    quote! { ::core::option::Option::Some(#g_lit) }
                }
                None => quote! { ::core::option::Option::None },
            };
            let gen_impl = match generator {
                Some(g) => {
                    let g_lit = Literal::u64_unsuffixed(*g);
                    quote! {
                        impl #krate::__private::GeneratorSpec<FieldTy> for Spec {
                            const GENERATOR: #krate::Elem<FieldTy> =
                                #krate::Elem::<FieldTy>::from_raw(#g_lit);
                        }
                    }
                }
                None => quote! {},
            };

            quote! {
                pub type FieldTy = #krate::binary::Polynomial<Spec, #w_ty>;
                impl #krate::__private::BinaryPolySpec<#w_ty> for Spec {
                    const NAME: &'static str = #name_lit;
                    const DEGREE: u32 = #deg_lit;
                    const POLY: u128 = #poly_lit;
                    const GENERATOR: ::core::option::Option<#w_ty> = #gen_opt_expr;
                    const DISPLAY: #krate::__private::DisplayKind = #disp_expr;
                    const FINGERPRINT: u128 = #fp_lit;
                }
                #gen_impl
            }
        }
        ValidatedKind::BinaryNormal {
            degree,
            poly,
            element,
            to_base,
            from_base,
            generator,
            display,
            fingerprint,
        } => {
            let deg_lit = Literal::u32_unsuffixed(*degree);
            let poly_lit = Literal::u128_unsuffixed(*poly);
            let el_lit = Literal::u8_unsuffixed(*element);
            let to_arr = u8_array_tokens(to_base);
            let from_arr = u8_array_tokens(from_base);
            let fp_lit = Literal::u128_unsuffixed(*fingerprint);
            let disp_expr = display_expr(krate, *display);

            let gen_opt_expr = match generator {
                Some(g) => {
                    let g_lit = Literal::u8_unsuffixed(*g);
                    quote! { ::core::option::Option::Some(#g_lit) }
                }
                None => quote! { ::core::option::Option::None },
            };
            let gen_impl = match generator {
                Some(g) => {
                    let g_lit = Literal::u8_unsuffixed(*g);
                    quote! {
                        impl #krate::__private::GeneratorSpec<FieldTy> for Spec {
                            const GENERATOR: #krate::Elem<FieldTy> =
                                #krate::Elem::<FieldTy>::from_raw(#g_lit);
                        }
                    }
                }
                None => quote! {},
            };

            quote! {
                pub type FieldTy = #krate::binary::Normal<Spec, u8>;
                impl #krate::__private::BinaryNormalSpec<u8> for Spec {
                    const NAME: &'static str = #name_lit;
                    const DEGREE: u32 = #deg_lit;
                    const POLY: u128 = #poly_lit;
                    const ELEMENT: u8 = #el_lit;
                    const TO_BASE: [u8; 8] = #to_arr;
                    const FROM_BASE: [u8; 8] = #from_arr;
                    const GENERATOR: ::core::option::Option<u8> = #gen_opt_expr;
                    const DISPLAY: #krate::__private::DisplayKind = #disp_expr;
                    const FINGERPRINT: u128 = #fp_lit;
                }
                #gen_impl
            }
        }
        ValidatedKind::BinaryCantor {
            degree,
            poly,
            seed,
            to_base,
            from_base,
            generator,
            display,
            fingerprint,
        } => {
            let deg_lit = Literal::u32_unsuffixed(*degree);
            let poly_lit = Literal::u128_unsuffixed(*poly);
            let seed_lit = Literal::u8_unsuffixed(*seed);
            let to_arr = u8_array_tokens(to_base);
            let from_arr = u8_array_tokens(from_base);
            let fp_lit = Literal::u128_unsuffixed(*fingerprint);
            let disp_expr = display_expr(krate, *display);

            let gen_opt_expr = match generator {
                Some(g) => {
                    let g_lit = Literal::u8_unsuffixed(*g);
                    quote! { ::core::option::Option::Some(#g_lit) }
                }
                None => quote! { ::core::option::Option::None },
            };
            let gen_impl = match generator {
                Some(g) => {
                    let g_lit = Literal::u8_unsuffixed(*g);
                    quote! {
                        impl #krate::__private::GeneratorSpec<FieldTy> for Spec {
                            const GENERATOR: #krate::Elem<FieldTy> =
                                #krate::Elem::<FieldTy>::from_raw(#g_lit);
                        }
                    }
                }
                None => quote! {},
            };

            quote! {
                pub type FieldTy = #krate::binary::Cantor<Spec, u8>;
                impl #krate::__private::BinaryCantorSpec<u8> for Spec {
                    const NAME: &'static str = #name_lit;
                    const DEGREE: u32 = #deg_lit;
                    const POLY: u128 = #poly_lit;
                    const SEED: u8 = #seed_lit;
                    const TO_BASE: [u8; 8] = #to_arr;
                    const FROM_BASE: [u8; 8] = #from_arr;
                    const GENERATOR: ::core::option::Option<u8> = #gen_opt_expr;
                    const DISPLAY: #krate::__private::DisplayKind = #disp_expr;
                    const FINGERPRINT: u128 = #fp_lit;
                }
                #gen_impl
            }
        }
        ValidatedKind::Extension {
            base,
            rel_degree,
            storage,
            packed_bits,
            group_order,
            relation_words,
            two_adicity,
            generator_words,
            two_adic_root_words,
            display,
            fingerprint,
        } => {
            let base_ty_inside = match &**base {
                BaseTarget::Local { ident: b_ident } => {
                    let b_mod = spec_mod_ident(b_ident);
                    quote! { super::#b_mod::FieldTy }
                }
                BaseTarget::Shipped { user_path, shipped } => {
                    let m_ident = format_ident!("{}", shipped.module);
                    let s_ident = format_ident!("{}", shipped.ident);
                    let canonical = quote! { #krate::#m_ident::#s_ident };
                    base_check = quote! {
                        #(#cfg_attrs)*
                        const _: () = {
                            let () = <#user_path as #krate::__private::SameField<#canonical>>::EQ;
                        };
                    };
                    canonical
                }
            };

            let stor_ty = match storage {
                StorageOpt::Components => quote! { #krate::__private::ComponentsStorage },
                StorageOpt::Packed => {
                    let w_ty = word_type_tokens(krate, *packed_bits);
                    quote! { #krate::__private::PackedStorage<#w_ty> }
                }
            };

            let go_bits = limbs_bits(group_order);
            let go_cap = if go_bits <= 8 {
                8
            } else if go_bits <= 16 {
                16
            } else if go_bits <= 32 {
                32
            } else if go_bits <= 64 {
                64
            } else {
                64 * (go_bits.div_ceil(64) as u16)
            };
            let int_ty = word_type_tokens(krate, go_cap);
            let go_expr = word_value_expr(krate, go_cap, group_order);

            let rel_arr = u64_slice_tokens(relation_words);
            let ta_lit = Literal::u32_unsuffixed(*two_adicity);
            let fp_lit = Literal::u128_unsuffixed(*fingerprint);
            let disp_expr = display_expr(krate, *display);
            let d_lit = Literal::usize_unsuffixed(*rel_degree);

            let gen_opt_words = match generator_words {
                Some(gw) => {
                    let arr = u64_slice_tokens(gw);
                    quote! { ::core::option::Option::Some(#arr) }
                }
                None => quote! { ::core::option::Option::None },
            };
            let root_opt_words = match two_adic_root_words {
                Some(rw) => {
                    let arr = u64_slice_tokens(rw);
                    quote! { ::core::option::Option::Some(#arr) }
                }
                None => quote! { ::core::option::Option::None },
            };

            let gen_impl = match generator_words {
                Some(gw) => {
                    let elem_expr = emit_const_elem_for_node(
                        krate,
                        &decl.desc,
                        decl.desc.root_index(),
                        &quote! { FieldTy },
                        gw,
                    );
                    quote! {
                        impl #krate::__private::GeneratorSpec<FieldTy> for Spec {
                            const GENERATOR: #krate::Elem<FieldTy> = #elem_expr;
                        }
                    }
                }
                None => quote! {},
            };
            let root_impl = match two_adic_root_words {
                Some(rw) => {
                    let elem_expr = emit_const_elem_for_node(
                        krate,
                        &decl.desc,
                        decl.desc.root_index(),
                        &quote! { FieldTy },
                        rw,
                    );
                    quote! {
                        impl #krate::__private::TwoAdicRootSpec<FieldTy> for Spec {
                            const TWO_ADIC_ROOT: #krate::Elem<FieldTy> = #elem_expr;
                        }
                    }
                }
                None => quote! {},
            };

            quote! {
                pub type FieldTy = #krate::extension::Extension<Spec, #d_lit>;
                impl #krate::__private::ExtensionSpec<#d_lit> for Spec {
                    type Base = #base_ty_inside;
                    type Storage = #stor_ty;
                    type Int = #int_ty;
                    const GROUP_ORDER: Self::Int = #go_expr;
                    const NAME: &'static str = #name_lit;
                    const RELATION_WORDS: &'static [u64] = #rel_arr;
                    const TWO_ADICITY: u32 = #ta_lit;
                    const GENERATOR_WORDS: ::core::option::Option<&'static [u64]> = #gen_opt_words;
                    const TWO_ADIC_ROOT_WORDS: ::core::option::Option<&'static [u64]> = #root_opt_words;
                    const DISPLAY: #krate::__private::DisplayKind = #disp_expr;
                    const FINGERPRINT: u128 = #fp_lit;
                }
                #gen_impl
                #root_impl
            }
        }
        ValidatedKind::InternalGf1 => unreachable!("handled above"),
    };

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(non_snake_case, dead_code, unnameable_types, clippy::unreadable_literal)]
        mod #spec_mod {
            #internal_seal
            #[allow(unnameable_types)]
            pub struct Spec;
            #mod_body
        }
        #base_check
        #(#attrs)*
        #vis type #ident = #spec_mod::FieldTy;
    }
}

/// Recursively emits a pure `const` `Elem<#node_ty>` construction expression from canonical `desc` words.
fn emit_const_elem_for_node(
    krate: &TokenStream,
    desc: &Descriptor,
    node_idx: u8,
    node_ty: &TokenStream,
    words: &[u64],
) -> TokenStream {
    match *desc.node(node_idx) {
        Node::Unused => quote! { compile_error!("unused node") },
        Node::Gf1 | Node::Polynomial { .. } | Node::Basis { .. } => {
            let val = Literal::u64_suffixed(words[0]);
            quote! { #krate::Elem::<#node_ty>::from_raw(#val as _) }
        }
        Node::Prime { word_bits, .. } => {
            let expr = word_value_expr(krate, word_bits, words);
            quote! { #krate::Elem::<#node_ty>::from_raw(#expr) }
        }
        Node::Extension {
            base,
            relative_degree,
            characteristic_is_two,
            base_degree,
            storage,
            ..
        } => {
            if let Storage::Packed { width } = storage {
                let fn_ident = format_ident!("const_from_packed_u{}", width);
                let val = word_value_expr(krate, u16::from(width), words);
                return quote! { #krate::Elem::<#node_ty>::#fn_ident(#val) };
            }
            let d = usize::from(relative_degree);
            let base_ty = quote! { <#node_ty as #krate::__private::ExtLitBase>::LitBase };
            let mut comps = Vec::with_capacity(d);
            if characteristic_is_two {
                let packed = words[0];
                let bd = u32::from(base_degree);
                let mask = if bd == 64 { u64::MAX } else { (1u64 << bd) - 1 };
                for i in 0..d {
                    let sub_w = (packed >> ((i as u32) * bd)) & mask;
                    comps.push(emit_const_elem_for_node(
                        krate,
                        desc,
                        base,
                        &base_ty,
                        &[sub_w],
                    ));
                }
            } else {
                let bw = desc.element_words(base);
                for i in 0..d {
                    comps.push(emit_const_elem_for_node(
                        krate,
                        desc,
                        base,
                        &base_ty,
                        &words[i * bw..(i + 1) * bw],
                    ));
                }
            }
            quote! {
                #krate::Elem::<#node_ty>::const_from_components([#(#comps),*])
            }
        }
    }
}

fn word_type_tokens(krate: &TokenStream, bits: u16) -> TokenStream {
    match bits {
        8 => quote! { u8 },
        16 => quote! { u16 },
        32 => quote! { u32 },
        64 => quote! { u64 },
        _ => {
            let l = Literal::usize_unsuffixed(usize::from(bits / 64));
            quote! { #krate::Uint<#l> }
        }
    }
}

fn word_value_expr(krate: &TokenStream, bits: u16, limbs: &[u64]) -> TokenStream {
    let v = limbs.first().copied().unwrap_or(0);
    match bits {
        8 => {
            let lit = Literal::u8_unsuffixed(v as u8);
            quote! { #lit }
        }
        16 => {
            let lit = Literal::u16_unsuffixed(v as u16);
            quote! { #lit }
        }
        32 => {
            let lit = Literal::u32_unsuffixed(v as u32);
            quote! { #lit }
        }
        64 => {
            let lit = Literal::u64_unsuffixed(v);
            quote! { #lit }
        }
        _ => {
            let count = usize::from(bits / 64);
            let mut arr = Vec::with_capacity(count);
            for i in 0..count {
                let l = limbs.get(i).copied().unwrap_or(0);
                arr.push(Literal::u64_suffixed(l));
            }
            quote! { #krate::Uint::from_limbs([#(#arr),*]) }
        }
    }
}

fn display_expr(krate: &TokenStream, opt: DisplayOpt) -> TokenStream {
    match opt {
        DisplayOpt::Standard => quote! { #krate::__private::DisplayKind::Standard },
        DisplayOpt::BareBinaryHex => quote! { #krate::__private::DisplayKind::BareBinaryHex },
    }
}

fn u8_array_tokens(bytes: &[u8; 8]) -> TokenStream {
    let items: Vec<Literal> = bytes.iter().map(|&b| Literal::u8_unsuffixed(b)).collect();
    quote! { [#(#items),*] }
}

fn u64_slice_tokens(words: &[u64]) -> TokenStream {
    let items: Vec<Literal> = words.iter().map(|&w| Literal::u64_suffixed(w)).collect();
    quote! { &[#(#items),*] }
}
