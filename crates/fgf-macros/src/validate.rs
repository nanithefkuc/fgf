//! Expansion-time (E0) semantic validation for `fgf::field!` using `fgf-core`.

use core::cmp::Ordering;
use std::collections::HashMap;

use fgf_core::descriptor::{Descriptor, Node, PrimePresentation, Storage, checked_order_limbs};
use fgf_core::fingerprint::{
    fingerprint_binary_cantor, fingerprint_binary_normal, fingerprint_binary_poly,
    fingerprint_extension, fingerprint_prime,
};
use fgf_core::group::{
    FactorArena, derive_two_adic_root, factor_order_minus_one, validate_group_order_factors,
    verify_generator, verify_two_adic_root,
};
use fgf_core::irreducibility::{
    validate_binary_poly, validate_cantor_basis, validate_extension_node, validate_normal_basis,
};
use fgf_core::limb::{
    MAX_ORDER_LIMBS, MAX_PRIME_BITS, mont_n0, mont_r, mont_r2, norm_len, two_adicity,
};
use fgf_core::primality::{
    DETERMINISTIC_13_BOUND, Primality, classify_primality, verify_lucas_with_deterministic_factors,
};
use proc_macro2::Span;
use syn::spanned::Spanned;

use crate::caps::{
    GENERATOR_FACTOR_WORK_BUDGET, LAUNCH_MAX_DEGREE, LAUNCH_MAX_NODES, LAUNCH_MAX_ORDER_BITS,
    LAUNCH_MAX_PRIME_BITS,
};
use crate::lit::{
    ElemLitAst, limbs_bits, limbs_cmp, limbs_sub_fixed, limbs_to_decimal, limbs_to_u64,
    limbs_to_u128,
};
use crate::parse::{
    BasisOpt, CtorKind, DisplayOpt, FieldBlockInput, FieldDecl, GroupOrderFactorsOpt, StorageOpt,
};
use crate::shipped::{ShippedField, resolve_shipped_path};

/// Validated field block ready for code generation.
pub(crate) struct ValidatedBlock {
    pub(crate) krate: proc_macro2::TokenStream,
    pub(crate) internal: bool,
    pub(crate) items: Vec<ValidatedDecl>,
}

/// Validated declaration entry.
pub(crate) struct ValidatedDecl {
    pub(crate) attrs: Vec<syn::Attribute>,
    pub(crate) vis: syn::Visibility,
    pub(crate) ident: syn::Ident,
    pub(crate) name: String,
    pub(crate) desc: Descriptor,
    pub(crate) kind: ValidatedKind,
}

#[derive(Clone)]
pub(crate) enum BaseTarget {
    Local {
        ident: syn::Ident,
    },
    Shipped {
        user_path: syn::Path,
        shipped: Box<ShippedField>,
    },
}

pub(crate) enum ValidatedKind {
    Prime {
        modulus: Vec<u64>,
        word_bits: u16,
        mont_n0: u64,
        mont_r: Vec<u64>,
        mont_r2: Vec<u64>,
        two_adicity: u32,
        generator: Option<Vec<u64>>,
        two_adic_root: Option<Vec<u64>>,
        fingerprint: u128,
    },
    BinaryPoly {
        word_bits: u16,
        degree: u32,
        poly: u128,
        generator: Option<u64>,
        display: DisplayOpt,
        fingerprint: u128,
    },
    BinaryNormal {
        degree: u32,
        poly: u128,
        element: u8,
        to_base: [u8; 8],
        from_base: [u8; 8],
        generator: Option<u8>,
        display: DisplayOpt,
        fingerprint: u128,
    },
    BinaryCantor {
        degree: u32,
        poly: u128,
        seed: u8,
        to_base: [u8; 8],
        from_base: [u8; 8],
        generator: Option<u8>,
        display: DisplayOpt,
        fingerprint: u128,
    },
    Extension {
        base: Box<BaseTarget>,
        rel_degree: usize,
        storage: StorageOpt,
        packed_bits: u16,
        group_order: Vec<u64>,
        relation_words: Vec<u64>,
        two_adicity: u32,
        generator_words: Option<Vec<u64>>,
        two_adic_root_words: Option<Vec<u64>>,
        display: DisplayOpt,
        fingerprint: u128,
    },
    InternalGf1,
}

struct LocalInfo {
    ident: syn::Ident,
    name: String,
    desc: Descriptor,
}

/// Validates every declaration in sequential order so later extensions may name earlier locals.
pub(crate) fn validate_block(input: FieldBlockInput) -> syn::Result<ValidatedBlock> {
    let mut locals: Vec<LocalInfo> = Vec::with_capacity(input.decls.len());
    let mut local_index: HashMap<String, usize> = HashMap::new();
    let mut items = Vec::with_capacity(input.decls.len());

    for decl in input.decls {
        let ident_key = decl.name.to_string();
        if local_index.contains_key(&ident_key) {
            return Err(syn::Error::new(
                decl.name.span(),
                format!("duplicate field name `{ident_key}` in `field!` block"),
            ));
        }

        let validated = validate_one(decl, &locals, &local_index)?;
        local_index.insert(ident_key, locals.len());
        locals.push(LocalInfo {
            ident: validated.ident.clone(),
            name: validated.name.clone(),
            desc: validated.desc,
        });
        items.push(validated);
    }

    Ok(ValidatedBlock {
        krate: input.krate,
        internal: input.internal,
        items,
    })
}

fn validate_one(
    decl: FieldDecl,
    locals: &[LocalInfo],
    local_index: &HashMap<String, usize>,
) -> syn::Result<ValidatedDecl> {
    let display = decl
        .opts
        .display
        .as_ref()
        .map_or(DisplayOpt::Standard, |&(d, _)| d);

    match decl.kind {
        CtorKind::Prime {
            modulus,
            modulus_span,
        } => validate_prime(
            decl.attrs,
            decl.vis,
            decl.name,
            modulus,
            modulus_span,
            &decl.opts,
        ),
        CtorKind::Binary { poly, poly_span } => validate_binary(
            decl.attrs, decl.vis, decl.name, poly, poly_span, display, &decl.opts,
        ),
        CtorKind::Extension { base, relation } => validate_extension(
            decl.attrs,
            decl.vis,
            decl.name,
            base,
            relation,
            display,
            &decl.opts,
            locals,
            local_index,
        ),
        CtorKind::InternalGf1 { ctor_span } => {
            validate_internal_gf1(decl.attrs, decl.vis, decl.name, ctor_span, &decl.opts)
        }
    }
}

fn validate_internal_gf1(
    attrs: Vec<syn::Attribute>,
    vis: syn::Visibility,
    ident: syn::Ident,
    ctor_span: Span,
    opts: &crate::parse::FieldOptions,
) -> syn::Result<ValidatedDecl> {
    let name = opts
        .name
        .as_ref()
        .map_or_else(|| String::from("GF(2)"), |(s, _)| s.clone());
    if name != "GF(2)" {
        return Err(syn::Error::new(
            opts.name.as_ref().map_or(ctor_span, |(_, sp)| *sp),
            "`__gf1` must use shipped name \"GF(2)\"",
        ));
    }
    let desc = Descriptor::gf1();
    if let Some((gen_ast, gen_span)) = &opts.generator {
        let w = eval_lit_for_node(&desc, desc.root_index(), gen_ast)?;
        if w != vec![1] {
            return Err(syn::Error::new(*gen_span, "`__gf1` generator must be `1`"));
        }
    }
    Ok(ValidatedDecl {
        attrs,
        vis,
        ident,
        name,
        desc,
        kind: ValidatedKind::InternalGf1,
    })
}

fn validate_prime(
    attrs: Vec<syn::Attribute>,
    vis: syn::Visibility,
    ident: syn::Ident,
    modulus: Vec<u64>,
    modulus_span: Span,
    opts: &crate::parse::FieldOptions,
) -> syn::Result<ValidatedDecl> {
    if modulus.is_empty() || modulus == [1] {
        return Err(syn::Error::new(
            modulus_span,
            "prime modulus must be an odd prime >= 3",
        ));
    }
    if modulus == [2] {
        return Err(syn::Error::new(
            modulus_span,
            "characteristic-2 prime fields are represented by `fgf::binary::Gf1`, not `prime(2)`",
        ));
    }
    if (modulus[0] & 1) == 0 {
        return Err(syn::Error::new(
            modulus_span,
            "prime modulus must be odd (>= 3)",
        ));
    }

    let bits = limbs_bits(&modulus);
    if bits > LAUNCH_MAX_PRIME_BITS {
        return Err(syn::Error::new(
            modulus_span,
            format!(
                "prime modulus has {bits} bits, exceeding the fgf 5.0 launch policy cap of {LAUNCH_MAX_PRIME_BITS} bits (runtime ceiling {MAX_PRIME_BITS} bits)"
            ),
        ));
    }

    let primality = classify_primality(&modulus);
    if matches!(primality, Primality::Composite) {
        return Err(syn::Error::new(
            modulus_span,
            "prime modulus is composite (failed deterministic/Baillie-PSW primality test)",
        ));
    }

    let (word_bits, word_limbs): (u16, u8) = if bits <= 8 {
        (8, 1)
    } else if bits <= 16 {
        (16, 1)
    } else if bits <= 32 {
        (32, 1)
    } else if bits <= 64 {
        (64, 1)
    } else {
        let limbs = modulus.len() as u8;
        (64 * u16::from(limbs), limbs)
    };

    let presentation = if modulus == [0x7FFF_FFFF] && word_bits == 32 {
        PrimePresentation::MersenneFold
    } else if modulus == [0xFFFF_FFFF_0000_0001] && word_bits == 64 {
        PrimePresentation::GoldilocksFold
    } else {
        PrimePresentation::Residue
    };

    let desc = Descriptor::prime(&modulus, word_bits, word_limbs, presentation)
        .map_err(|e| syn::Error::new(modulus_span, format!("invalid prime descriptor: {e:?}")))?;

    let name = opts.name.as_ref().map_or_else(
        || format!("GF({})", limbs_to_decimal(&modulus)),
        |(s, _)| s.clone(),
    );

    let parsed_factors = parse_and_classify_factors(opts.group_order_factors.as_ref())?;
    let gen_words = match &opts.generator {
        Some((ast, _)) => Some(eval_lit_for_node(&desc, desc.root_index(), ast)?),
        None => None,
    };

    // Enforce deterministic primality, Lucas upgrade, or explicit probable_prime = true.
    let probable_opt_in = opts.probable_prime.map(|(v, _)| v);
    if matches!(primality, Primality::Probable) {
        if probable_opt_in == Some(false) {
            return Err(syn::Error::new(
                opts.probable_prime.map_or(modulus_span, |(_, sp)| sp),
                "primes >= 3_317_044_064_679_887_385_961_981 require `probable_prime = true` or a valid Lucas witness (`group_order_factors` + `generator`)",
            ));
        }

        let lucas_upgraded = if let (Some(pf), Some(gw)) = (&parsed_factors, &gen_words) {
            if pf.has_probable_factor {
                if probable_opt_in == Some(true) {
                    false
                } else {
                    return Err(syn::Error::new(
                        pf.span,
                        "Lucas primality upgrade requires all prime factors of `p - 1` to be < 3_317_044_064_679_887_385_961_981; pass `probable_prime = true` to accept a probable prime",
                    ));
                }
            } else {
                let slices: Vec<(&[u64], u32, Primality)> = pf
                    .entries
                    .iter()
                    .map(|(f, exp, tag)| (f.as_slice(), *exp, *tag))
                    .collect();
                match verify_lucas_with_deterministic_factors(&modulus, gw, &slices) {
                    Ok(Primality::Proven) => true,
                    Ok(_) => false,
                    Err(err) => {
                        return Err(syn::Error::new(
                            opts.generator.as_ref().map_or(modulus_span, |(_, sp)| *sp),
                            format!("failed Lucas primality / generator verification: {err:?}"),
                        ));
                    }
                }
            }
        } else {
            false
        };

        if !lucas_upgraded && probable_opt_in != Some(true) {
            return Err(syn::Error::new(
                modulus_span,
                "prime >= 3_317_044_064_679_887_385_961_981 exceeds deterministic bound: add `probable_prime = true` or upgrade via Lucas (`group_order_factors` + `generator`)",
            ));
        }
    }

    let order_arr = desc.order();
    let arena = validate_or_factor_group(
        &order_arr,
        parsed_factors.as_ref(),
        opts.generator.is_some(),
    )?;
    if let (Some(gw), Some(arena)) = (&gen_words, &arena) {
        let gen_span = opts.generator.as_ref().map_or(modulus_span, |(_, sp)| *sp);
        verify_generator_checked(&desc, gw, arena, gen_span)?;
    }

    let two_adicity_val = two_adicity(&order_arr).unwrap_or(0);
    let two_adic_root = resolve_two_adic_root(
        &desc,
        two_adicity_val,
        gen_words.as_deref(),
        opts.two_adic_root.as_ref(),
    )?;

    let mont_n0_val = mont_n0(modulus[0]);
    let mut padded_mod = vec![0u64; usize::from(word_limbs)];
    padded_mod[..modulus.len()].copy_from_slice(&modulus);
    let mut mr = vec![0u64; usize::from(word_limbs)];
    let mut mr2 = vec![0u64; usize::from(word_limbs)];
    mont_r(&mut mr, &padded_mod);
    mont_r2(&mut mr2, &padded_mod);

    let fp = fingerprint_prime(
        name.as_bytes(),
        &padded_mod,
        word_bits,
        word_limbs,
        presentation,
        mont_n0_val,
        &mr,
        &mr2,
        two_adicity_val,
        gen_words.as_deref(),
        two_adic_root.as_deref(),
    );

    Ok(ValidatedDecl {
        attrs,
        vis,
        ident,
        name,
        desc,
        kind: ValidatedKind::Prime {
            modulus: padded_mod,
            word_bits,
            mont_n0: mont_n0_val,
            mont_r: mr,
            mont_r2: mr2,
            two_adicity: two_adicity_val,
            generator: gen_words,
            two_adic_root,
            fingerprint: fp,
        },
    })
}

fn validate_binary(
    attrs: Vec<syn::Attribute>,
    vis: syn::Visibility,
    ident: syn::Ident,
    poly_limbs: Vec<u64>,
    poly_span: Span,
    display: DisplayOpt,
    opts: &crate::parse::FieldOptions,
) -> syn::Result<ValidatedDecl> {
    let Some(poly) = limbs_to_u128(&poly_limbs) else {
        return Err(syn::Error::new(
            poly_span,
            "binary defining polynomial exceeds degree 64",
        ));
    };
    let bit_width = limbs_bits(&poly_limbs);
    if bit_width <= 2 {
        return Err(syn::Error::new(
            poly_span,
            "binary defining polynomial must have degree in 2..=64 (use `fgf::binary::Gf1` for GF(2))",
        ));
    }
    let degree = bit_width - 1;
    if degree > LAUNCH_MAX_DEGREE {
        return Err(syn::Error::new(
            poly_span,
            format!(
                "binary field degree {degree} exceeds maximum supported degree {LAUNCH_MAX_DEGREE}"
            ),
        ));
    }

    if let Err(err) = validate_binary_poly(poly, degree) {
        return Err(syn::Error::new(
            poly_span,
            format!("invalid degree-{degree} binary polynomial `0x{poly:X}`: {err:?}"),
        ));
    }

    let poly_desc = Descriptor::polynomial(degree as u8, poly)
        .map_err(|e| syn::Error::new(poly_span, format!("invalid binary descriptor: {e:?}")))?;

    let (desc, default_name, kind_no_gen) = match &opts.basis {
        None => {
            let word_bits = if degree <= 8 {
                8
            } else if degree <= 16 {
                16
            } else if degree <= 32 {
                32
            } else {
                64
            };
            (
                poly_desc,
                format!("GF(2^{degree})/0x{poly:X}"),
                BinaryVariant::Poly { word_bits },
            )
        }
        Some((BasisOpt::Normal { elem, span }, _)) => {
            if !matches!(degree, 2 | 4 | 8) {
                return Err(syn::Error::new(
                    *span,
                    format!(
                        "normal basis is only supported for binary degrees 2, 4, and 8 (got degree {degree})"
                    ),
                ));
            }
            let Some(el_u64) = limbs_to_u64(elem) else {
                return Err(syn::Error::new(
                    *span,
                    "normal basis generator element out of range",
                ));
            };
            let mask = (1u64 << degree) - 1;
            if (el_u64 & !mask) != 0 {
                return Err(syn::Error::new(
                    *span,
                    format!("normal basis element `0x{el_u64:X}` exceeds 2^{degree}"),
                ));
            }
            let el = el_u64 as u8;
            let matrices = validate_normal_basis(poly, degree, el).map_err(|e| {
                syn::Error::new(
                    *span,
                    format!("invalid normal basis element `0x{el:X}`: {e:?}"),
                )
            })?;
            let desc = poly_desc
                .append_basis(
                    fgf_core::descriptor::BasisKind::Normal { element: el },
                    matrices.to_base,
                    matrices.from_base,
                )
                .map_err(|e| {
                    syn::Error::new(
                        *span,
                        format!("failed to build normal basis descriptor: {e:?}"),
                    )
                })?;
            (
                desc,
                format!("GF(2^{degree})/0x{poly:X}/normal(0x{el:X})"),
                BinaryVariant::Normal {
                    element: el,
                    to_base: matrices.to_base,
                    from_base: matrices.from_base,
                },
            )
        }
        Some((BasisOpt::Cantor { seed, span }, _)) => {
            if !degree.is_power_of_two() {
                return Err(syn::Error::new(
                    *span,
                    format!(
                        "Cantor basis requires a power-of-two degree (got degree {degree}, which is not a power of two)"
                    ),
                ));
            }
            if !matches!(degree, 2 | 4 | 8) {
                return Err(syn::Error::new(
                    *span,
                    format!(
                        "Cantor basis in `binary(...)` supports degrees 2, 4, and 8 (got degree {degree})"
                    ),
                ));
            }
            let Some(seed_u64) = limbs_to_u64(seed) else {
                return Err(syn::Error::new(*span, "Cantor basis seed out of range"));
            };
            let mask = (1u64 << degree) - 1;
            if (seed_u64 & !mask) != 0 {
                return Err(syn::Error::new(
                    *span,
                    format!("Cantor basis seed `0x{seed_u64:X}` exceeds 2^{degree}"),
                ));
            }
            let seed_u8 = seed_u64 as u8;
            let matrices = validate_cantor_basis(poly, degree, seed_u8).map_err(|e| {
                syn::Error::new(
                    *span,
                    format!("invalid Cantor basis seed `0x{seed_u8:X}`: {e:?}"),
                )
            })?;
            let desc = poly_desc
                .append_basis(
                    fgf_core::descriptor::BasisKind::Cantor { seed: seed_u8 },
                    matrices.to_base,
                    matrices.from_base,
                )
                .map_err(|e| {
                    syn::Error::new(
                        *span,
                        format!("failed to build Cantor basis descriptor: {e:?}"),
                    )
                })?;
            (
                desc,
                format!("GF(2^{degree})/0x{poly:X}/cantor(0x{seed_u8:X})"),
                BinaryVariant::Cantor {
                    seed: seed_u8,
                    to_base: matrices.to_base,
                    from_base: matrices.from_base,
                },
            )
        }
    };

    let name = opts.name.as_ref().map_or(default_name, |(s, _)| s.clone());

    let parsed_factors = parse_and_classify_factors(opts.group_order_factors.as_ref())?;
    let gen_words = match &opts.generator {
        Some((ast, _)) => Some(eval_lit_for_node(&desc, desc.root_index(), ast)?),
        None => None,
    };
    let order_arr = desc.order();
    let arena = validate_or_factor_group(
        &order_arr,
        parsed_factors.as_ref(),
        opts.generator.is_some(),
    )?;
    if let (Some(gw), Some(arena)) = (&gen_words, &arena) {
        let gen_span = opts.generator.as_ref().map_or(poly_span, |(_, sp)| *sp);
        verify_generator_checked(&desc, gw, arena, gen_span)?;
    }

    let kind = match kind_no_gen {
        BinaryVariant::Poly { word_bits } => {
            let gen_u64 = gen_words.as_ref().map(|w| w[0]);
            let fp = fingerprint_binary_poly(name.as_bytes(), degree, poly, word_bits, gen_u64);
            ValidatedKind::BinaryPoly {
                word_bits,
                degree,
                poly,
                generator: gen_u64,
                display,
                fingerprint: fp,
            }
        }
        BinaryVariant::Normal {
            element,
            to_base,
            from_base,
        } => {
            let gen_u8 = gen_words.as_ref().map(|w| w[0] as u8);
            let fp = fingerprint_binary_normal(
                name.as_bytes(),
                degree,
                poly,
                element,
                &to_base,
                &from_base,
                gen_u8.map(u64::from),
            );
            ValidatedKind::BinaryNormal {
                degree,
                poly,
                element,
                to_base,
                from_base,
                generator: gen_u8,
                display,
                fingerprint: fp,
            }
        }
        BinaryVariant::Cantor {
            seed,
            to_base,
            from_base,
        } => {
            let gen_u8 = gen_words.as_ref().map(|w| w[0] as u8);
            let fp = fingerprint_binary_cantor(
                name.as_bytes(),
                degree,
                poly,
                seed,
                &to_base,
                &from_base,
                gen_u8.map(u64::from),
            );
            ValidatedKind::BinaryCantor {
                degree,
                poly,
                seed,
                to_base,
                from_base,
                generator: gen_u8,
                display,
                fingerprint: fp,
            }
        }
    };

    Ok(ValidatedDecl {
        attrs,
        vis,
        ident,
        name,
        desc,
        kind,
    })
}

enum BinaryVariant {
    Poly {
        word_bits: u16,
    },
    Normal {
        element: u8,
        to_base: [u8; 8],
        from_base: [u8; 8],
    },
    Cantor {
        seed: u8,
        to_base: [u8; 8],
        from_base: [u8; 8],
    },
}

#[allow(clippy::too_many_arguments)]
fn validate_extension(
    attrs: Vec<syn::Attribute>,
    vis: syn::Visibility,
    ident: syn::Ident,
    base_path: syn::Path,
    relation: ElemLitAst,
    display: DisplayOpt,
    opts: &crate::parse::FieldOptions,
    locals: &[LocalInfo],
    local_index: &HashMap<String, usize>,
) -> syn::Result<ValidatedDecl> {
    let (base_target, base_desc, base_name) = resolve_base(&base_path, locals, local_index)?;

    let ElemLitAst::List {
        items,
        span: rel_span,
    } = &relation
    else {
        return Err(syn::Error::new(
            relation.span(),
            "extension defining relation must be a bracketed list `[c_0, ..., c_{D-1}]` of base elements",
        ));
    };

    let d = items.len();
    if d < 2 {
        return Err(syn::Error::new(
            *rel_span,
            format!("extension relative degree must be >= 2 (got {d})"),
        ));
    }

    let base_deg = base_desc.degree();
    let Some(total_deg) = base_deg.checked_mul(d as u32) else {
        return Err(syn::Error::new(
            *rel_span,
            "extension total degree overflows u32",
        ));
    };
    if total_deg > LAUNCH_MAX_DEGREE {
        return Err(syn::Error::new(
            *rel_span,
            format!(
                "extension total degree {total_deg} exceeds maximum supported degree {LAUNCH_MAX_DEGREE}"
            ),
        ));
    }

    if usize::from(base_desc.node_count()) >= LAUNCH_MAX_NODES {
        return Err(syn::Error::new(
            base_path.span(),
            format!(
                "extension tower node depth exceeds maximum {LAUNCH_MAX_NODES} descriptor nodes"
            ),
        ));
    }

    let storage_opt = opts
        .storage
        .as_ref()
        .map_or(StorageOpt::Components, |&(s, _)| s);
    let storage_span = opts.storage.as_ref().map_or(*rel_span, |&(_, sp)| sp);

    if storage_opt == StorageOpt::Packed && !base_desc.is_binary() {
        return Err(syn::Error::new(
            storage_span,
            "`storage = packed` is only supported for characteristic-2 extensions",
        ));
    }
    if display == DisplayOpt::BareBinaryHex && !base_desc.is_binary() {
        return Err(syn::Error::new(
            opts.display.as_ref().map_or(*rel_span, |(_, sp)| *sp),
            "`display = bare_binary_hex` is valid only on characteristic-2 fields",
        ));
    }

    let (core_storage, packed_bits) = match storage_opt {
        StorageOpt::Components => (Storage::Components, 0u16),
        StorageOpt::Packed => {
            let width = fgf_core::descriptor::narrowest_packed_width(total_deg);
            (Storage::Packed { width }, u16::from(width))
        }
    };

    let mut relation_words = Vec::new();
    for item in items {
        let mut w = eval_lit_for_node(&base_desc, base_desc.root_index(), item)?;
        relation_words.append(&mut w);
    }

    // Check order size against launch cap before constructing Descriptor (which enforces 4096 ceiling).
    let ch_slice = base_desc.characteristic();
    let order_arr = checked_order_limbs(ch_slice, total_deg).map_err(|e| {
        syn::Error::new(
            *rel_span,
            format!("extension field order exceeds runtime ceiling (< 2^4096): {e:?}"),
        )
    })?;
    let order_len = norm_len(&order_arr);
    let order_bits = limbs_bits(&order_arr[..order_len]);
    if order_bits > LAUNCH_MAX_ORDER_BITS {
        return Err(syn::Error::new(
            *rel_span,
            format!(
                "extension field order has {order_bits} bits, exceeding the fgf 5.0 launch policy cap of {LAUNCH_MAX_ORDER_BITS} bits"
            ),
        ));
    }

    let ext_desc = if base_desc.is_binary() {
        base_desc.append_binary_extension_words(d as u8, &relation_words, core_storage)
    } else {
        base_desc.append_extension_flat(d as u8, &relation_words, core_storage)
    }
    .map_err(|e| syn::Error::new(*rel_span, format!("invalid extension specification: {e:?}")))?;

    validate_extension_node(&ext_desc, ext_desc.root_index()).map_err(|e| {
        syn::Error::new(
            *rel_span,
            format!("defining extension polynomial is reducible or invalid: {e:?}"),
        )
    })?;

    let default_name = if matches!(
        base_desc.node(base_desc.root_index()),
        Node::Extension { .. }
    ) {
        format!("({base_name})^{d}")
    } else {
        format!("{base_name}^{d}")
    };
    let name = opts.name.as_ref().map_or(default_name, |(s, _)| s.clone());

    let parsed_factors = parse_and_classify_factors(opts.group_order_factors.as_ref())?;
    let gen_words = match &opts.generator {
        Some((ast, _)) => Some(eval_lit_for_node(&ext_desc, ext_desc.root_index(), ast)?),
        None => None,
    };

    let arena = validate_or_factor_group(
        &order_arr,
        parsed_factors.as_ref(),
        opts.generator.is_some(),
    )?;
    if let (Some(gw), Some(arena)) = (&gen_words, &arena) {
        let gen_span = opts.generator.as_ref().map_or(*rel_span, |(_, sp)| *sp);
        verify_generator_checked(&ext_desc, gw, arena, gen_span)?;
    }

    let two_adicity_val = two_adicity(&order_arr).unwrap_or(0);
    let two_adic_root_words = resolve_two_adic_root(
        &ext_desc,
        two_adicity_val,
        gen_words.as_deref(),
        opts.two_adic_root.as_ref(),
    )?;

    let mut group_order = limbs_sub_fixed(&order_arr[..order_len], &[1], order_len);
    crate::lit::normalize_limbs(&mut group_order);

    let fp = fingerprint_extension(
        name.as_bytes(),
        &ext_desc,
        d as u8,
        total_deg as u8,
        core_storage,
        two_adicity_val,
        gen_words.as_deref(),
        two_adic_root_words.as_deref(),
    );

    Ok(ValidatedDecl {
        attrs,
        vis,
        ident,
        name,
        desc: ext_desc,
        kind: ValidatedKind::Extension {
            base: Box::new(base_target),
            rel_degree: d,
            storage: storage_opt,
            packed_bits,
            group_order,
            relation_words,
            two_adicity: two_adicity_val,
            generator_words: gen_words,
            two_adic_root_words,
            display,
            fingerprint: fp,
        },
    })
}

fn resolve_base(
    path: &syn::Path,
    locals: &[LocalInfo],
    local_index: &HashMap<String, usize>,
) -> syn::Result<(BaseTarget, Descriptor, String)> {
    if path.leading_colon.is_none()
        && path.segments.len() == 1
        && path.segments[0].arguments.is_empty()
    {
        let key = path.segments[0].ident.to_string();
        if let Some(&idx) = local_index.get(&key) {
            let local = &locals[idx];
            return Ok((
                BaseTarget::Local {
                    ident: local.ident.clone(),
                },
                local.desc,
                local.name.clone(),
            ));
        }
    }

    if let Some(shipped) = resolve_shipped_path(path) {
        let shipped_name = shipped_name_for_default(shipped.ident);
        return Ok((
            BaseTarget::Shipped {
                user_path: path.clone(),
                shipped: Box::new(shipped.clone()),
            },
            shipped.desc,
            shipped_name,
        ));
    }

    if path.segments.len() > 1 {
        Err(syn::Error::new(
            path.span(),
            "foreign base field path is unsupported in fgf 5.0; reference a field declared in the same `field!` block or a shipped `fgf` field",
        ))
    } else {
        Err(syn::Error::new(
            path.span(),
            format!(
                "unknown base field `{}`; must be declared earlier in this `field!` block or be a shipped `fgf` field",
                path.segments
                    .first()
                    .map(|s| s.ident.to_string())
                    .unwrap_or_default()
            ),
        ))
    }
}

fn shipped_name_for_default(ident: &str) -> String {
    match ident {
        "Mersenne31" => String::from("GF(2^31 - 1)"),
        "Goldilocks" => String::from("GF(2^64 - 2^32 + 1)"),
        "Gf1" => String::from("GF(2)"),
        "Aes8" => String::from("GF(2^8)/0x11B"),
        "Rs8" => String::from("GF(2^8)/0x11D"),
        "Rijndael16" => String::from("GF(2^16)"),
        "Rijndael32" => String::from("GF(2^32)"),
        "Rijndael64" => String::from("GF(2^64)"),
        "FanPaar2" => String::from("Fan-Paar GF(2^2)"),
        "FanPaar4" => String::from("Fan-Paar GF(2^4)"),
        "FanPaar8" => String::from("Fan-Paar GF(2^8)"),
        "FanPaar16" => String::from("Fan-Paar GF(2^16)"),
        "FanPaar32" => String::from("Fan-Paar GF(2^32)"),
        "FanPaar64" => String::from("Fan-Paar GF(2^64)"),
        "QuadMersenne31" => String::from("GF((2^31 - 1)^2)"),
        _ => String::from(ident),
    }
}

struct ParsedFactors {
    entries: Vec<(Vec<u64>, u32, Primality)>,
    has_probable_factor: bool,
    span: Span,
}

fn parse_and_classify_factors(
    opt: Option<&GroupOrderFactorsOpt>,
) -> syn::Result<Option<ParsedFactors>> {
    let Some((raw, span)) = opt else {
        return Ok(None);
    };
    let mut grouped: Vec<(Vec<u64>, u32, Primality)> = Vec::new();
    let mut has_probable = false;

    for (limbs, fspan) in raw {
        if limbs.is_empty() || limbs == &[1] {
            return Err(syn::Error::new(
                *fspan,
                "`group_order_factors` entries must be prime integers >= 2",
            ));
        }
        let prim = classify_primality(limbs);
        match prim {
            Primality::Composite => {
                return Err(syn::Error::new(
                    *fspan,
                    "composite integer in `group_order_factors`",
                ));
            }
            Primality::Probable => has_probable = true,
            Primality::Deterministic | Primality::Proven => {}
        }
        if let Some(existing) = grouped.iter_mut().find(|(f, _, _)| f == limbs) {
            existing.1 = existing.1.saturating_add(1);
        } else {
            let is_det = limbs_bits(limbs) <= 81
                && limbs_to_u128(limbs).is_some_and(|v| v < DETERMINISTIC_13_BOUND);
            let tag = if is_det {
                Primality::Deterministic
            } else {
                prim
            };
            grouped.push((limbs.clone(), 1, tag));
        }
    }

    Ok(Some(ParsedFactors {
        entries: grouped,
        has_probable_factor: has_probable,
        span: *span,
    }))
}

fn validate_or_factor_group(
    order_arr: &[u64; MAX_ORDER_LIMBS],
    parsed: Option<&ParsedFactors>,
    need_for_generator: bool,
) -> syn::Result<Option<FactorArena>> {
    if let Some(pf) = parsed {
        let refs: Vec<(&[u64], u32)> = pf
            .entries
            .iter()
            .map(|(f, e, _)| (f.as_slice(), *e))
            .collect();
        let arena = validate_group_order_factors(order_arr, &refs, true).map_err(|e| {
            syn::Error::new(
                pf.span,
                format!("invalid `group_order_factors` for `ORDER - 1`: {e:?}"),
            )
        })?;
        return Ok(Some(arena));
    }

    if !need_for_generator {
        return Ok(None);
    }

    let arena = factor_order_minus_one(order_arr, GENERATOR_FACTOR_WORK_BUDGET, true).map_err(
        |e| {
            syn::Error::new(
                Span::call_site(),
                format!(
                    "could not automatically factor `ORDER - 1` within work budget ({e:?}); supply `group_order_factors = [...]` explicitly"
                ),
            )
        },
    )?;
    Ok(Some(arena))
}

fn verify_generator_checked(
    desc: &Descriptor,
    gen_words: &[u64],
    arena: &FactorArena,
    span: Span,
) -> syn::Result<()> {
    verify_generator(desc, gen_words, arena).map_err(|e| {
        syn::Error::new(
            span,
            format!(
                "stated `generator` is not a primitive element of the multiplicative group: {e:?}"
            ),
        )
    })
}

fn resolve_two_adic_root(
    desc: &Descriptor,
    s: u32,
    gen_words: Option<&[u64]>,
    stated_root: Option<&(ElemLitAst, Span)>,
) -> syn::Result<Option<Vec<u64>>> {
    let root_idx = desc.root_index();
    let w = desc.element_words(root_idx);

    if s == 0 {
        if let Some((_, sp)) = stated_root {
            return Err(syn::Error::new(
                *sp,
                "field has TWO_ADICITY == 0 and has no nontrivial two-adic root",
            ));
        }
        return Ok(None);
    }

    if s == 1 {
        let mut derived = vec![0u64; w];
        derive_two_adic_root(desc, None, &mut derived).map_err(|e| {
            syn::Error::new(Span::call_site(), format!("failed deriving `-ONE`: {e:?}"))
        })?;
        if let Some((ast, sp)) = stated_root {
            let explicit = eval_lit_for_node(desc, root_idx, ast)?;
            if explicit != derived {
                return Err(syn::Error::new(
                    *sp,
                    "`two_adic_root` for a field with TWO_ADICITY == 1 must equal `-ONE`",
                ));
            }
        }
        return Ok(Some(derived));
    }

    // s >= 2
    let derived_from_gen = match gen_words {
        Some(gw) => {
            let mut out = vec![0u64; w];
            derive_two_adic_root(desc, Some(gw), &mut out).map_err(|e| {
                syn::Error::new(
                    Span::call_site(),
                    format!("failed deriving two-adic root: {e:?}"),
                )
            })?;
            Some(out)
        }
        None => None,
    };

    match (stated_root, derived_from_gen) {
        (Some((ast, sp)), Some(from_gen)) => {
            let explicit = eval_lit_for_node(desc, root_idx, ast)?;
            verify_two_adic_root(desc, &explicit, None).map_err(|e| {
                syn::Error::new(
                    *sp,
                    format!(
                        "stated `two_adic_root` is not a primitive 2^{s}-th root of unity: {e:?}"
                    ),
                )
            })?;
            if explicit != from_gen {
                return Err(syn::Error::new(
                    *sp,
                    "stated `two_adic_root` disagrees with `GENERATOR^((ORDER - 1) / 2^TWO_ADICITY)`",
                ));
            }
            Ok(Some(explicit))
        }
        (Some((ast, sp)), None) => {
            let explicit = eval_lit_for_node(desc, root_idx, ast)?;
            verify_two_adic_root(desc, &explicit, None).map_err(|e| {
                syn::Error::new(
                    *sp,
                    format!(
                        "stated `two_adic_root` is not a primitive 2^{s}-th root of unity: {e:?}"
                    ),
                )
            })?;
            Ok(Some(explicit))
        }
        (None, Some(from_gen)) => Ok(Some(from_gen)),
        (None, None) => Ok(None),
    }
}

/// Evaluates an `ElemLitAst` into canonical `desc` words (converting `Normal`/`Cantor` poly-basis words via `from_base`).
pub(crate) fn eval_lit_for_node(
    desc: &Descriptor,
    node_idx: u8,
    ast: &ElemLitAst,
) -> syn::Result<Vec<u64>> {
    let w = desc.element_words(node_idx);
    match *desc.node(node_idx) {
        Node::Unused => Err(syn::Error::new(
            ast.span(),
            "internal error: unused descriptor node",
        )),
        Node::Gf1 => match ast {
            ElemLitAst::Scalar {
                limbs,
                negative,
                span,
            } => {
                if *negative {
                    return Err(syn::Error::new(
                        *span,
                        "characteristic-2 field does not accept negative literals",
                    ));
                }
                let val = limbs_to_u64(limbs).filter(|&v| v <= 1).ok_or_else(|| {
                    syn::Error::new(*span, "GF(2) element literal must be `0` or `1`")
                })?;
                Ok(vec![val])
            }
            ElemLitAst::List { span, .. } => Err(syn::Error::new(
                *span,
                "GF(2) does not accept extension component list `[...]`",
            )),
        },
        Node::Prime {
            modulus,
            modulus_limbs,
            ..
        } => {
            let pl = usize::from(modulus_limbs);
            let p_slice = &modulus[..pl];
            match ast {
                ElemLitAst::Scalar {
                    limbs,
                    negative,
                    span,
                } => {
                    if !matches!(limbs_cmp(limbs, p_slice), Ordering::Less) {
                        return Err(syn::Error::new(
                            *span,
                            "prime element literal must be strictly less than modulus",
                        ));
                    }
                    if *negative {
                        if limbs.is_empty() {
                            return Err(syn::Error::new(
                                *span,
                                "negated prime literal requires positive magnitude `1 <= k < p`",
                            ));
                        }
                        Ok(limbs_sub_fixed(p_slice, limbs, pl))
                    } else {
                        let mut out = vec![0u64; pl];
                        out[..limbs.len()].copy_from_slice(limbs);
                        Ok(out)
                    }
                }
                ElemLitAst::List { span, .. } => Err(syn::Error::new(
                    *span,
                    "prime field does not accept extension component list `[...]`",
                )),
            }
        }
        Node::Polynomial { degree, .. } => {
            let deg = u32::from(degree);
            match ast {
                ElemLitAst::Scalar {
                    limbs,
                    negative,
                    span,
                } => {
                    if *negative {
                        return Err(syn::Error::new(
                            *span,
                            "characteristic-2 field does not accept negative literals",
                        ));
                    }
                    let mask = if deg == 64 {
                        u64::MAX
                    } else {
                        (1u64 << deg) - 1
                    };
                    let val = limbs_to_u64(limbs)
                        .filter(|&v| (v & !mask) == 0)
                        .ok_or_else(|| {
                            syn::Error::new(*span, format!("binary literal exceeds 2^{deg}"))
                        })?;
                    Ok(vec![val])
                }
                ElemLitAst::List { span, .. } => Err(syn::Error::new(
                    *span,
                    "flat binary field does not accept extension component list `[...]`",
                )),
            }
        }
        Node::Basis {
            base, from_base, ..
        } => {
            let Node::Polynomial { degree, .. } = *desc.node(base) else {
                return Err(syn::Error::new(
                    ast.span(),
                    "internal error: basis node base must be polynomial",
                ));
            };
            let deg = u32::from(degree);
            match ast {
                ElemLitAst::Scalar {
                    limbs,
                    negative,
                    span,
                } => {
                    if *negative {
                        return Err(syn::Error::new(
                            *span,
                            "characteristic-2 field does not accept negative literals",
                        ));
                    }
                    let mask = (1u64 << deg) - 1;
                    let poly_word = limbs_to_u64(limbs)
                        .filter(|&v| (v & !mask) == 0)
                        .ok_or_else(|| {
                            syn::Error::new(
                                *span,
                                format!("polynomial-basis coordinate word exceeds 2^{deg}"),
                            )
                        })? as u8;
                    let basis_word = apply_basis_u8(&from_base, poly_word);
                    Ok(vec![u64::from(basis_word)])
                }
                ElemLitAst::List { span, .. } => Err(syn::Error::new(
                    *span,
                    "binary basis field does not accept extension component list `[...]`",
                )),
            }
        }
        Node::Extension {
            base,
            relative_degree,
            characteristic_is_two,
            base_degree,
            ..
        } => match ast {
            ElemLitAst::Scalar {
                limbs,
                negative,
                span,
            } => {
                if limbs.is_empty() && !*negative {
                    Ok(vec![0u64; w])
                } else {
                    Err(syn::Error::new(
                        *span,
                        "bare nonzero scalar literal is rejected over extension base degree > 1; only `0` or `[c_0, ...]` is permitted",
                    ))
                }
            }
            ElemLitAst::List { items, span } => {
                if items.len() != usize::from(relative_degree) {
                    return Err(syn::Error::new(
                        *span,
                        format!(
                            "expected {} extension components, found {}",
                            relative_degree,
                            items.len()
                        ),
                    ));
                }
                if characteristic_is_two {
                    let mut packed = 0u64;
                    let bd = u32::from(base_degree);
                    for (i, item) in items.iter().enumerate() {
                        let cw = eval_lit_for_node(desc, base, item)?;
                        packed |= cw[0] << ((i as u32) * bd);
                    }
                    Ok(vec![packed])
                } else {
                    let mut out = Vec::with_capacity(w);
                    for item in items {
                        let mut cw = eval_lit_for_node(desc, base, item)?;
                        out.append(&mut cw);
                    }
                    Ok(out)
                }
            }
        },
    }
}

fn apply_basis_u8(cols: &[u8; 8], x: u8) -> u8 {
    let mut acc = 0u8;
    for (i, &col) in cols.iter().enumerate() {
        if ((x >> i) & 1) != 0 {
            acc ^= col;
        }
    }
    acc
}
