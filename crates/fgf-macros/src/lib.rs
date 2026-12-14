//! Procedural macro backend for `fgf::field!` and `fgf::elem!`.

#![deny(missing_docs)]
#![deny(unsafe_code)]

mod caps;
mod codegen;
mod elem;
mod lit;
mod parse;
mod shipped;
mod validate;

use proc_macro::TokenStream;

use crate::elem::{ElemMacroInput, expand_elem};
use crate::parse::FieldBlockInput;
use crate::validate::validate_block;

/// Internal expansion entrypoint backing `fgf::field!`.
#[proc_macro]
pub fn field_impl(input: TokenStream) -> TokenStream {
    let parsed = match syn::parse::<FieldBlockInput>(input) {
        Ok(v) => v,
        Err(err) => return err.into_compile_error().into(),
    };
    let validated = match validate_block(parsed) {
        Ok(v) => v,
        Err(err) => return err.into_compile_error().into(),
    };
    codegen::emit_block(validated).into()
}

/// Internal expansion entrypoint backing `fgf::elem!`.
#[proc_macro]
pub fn elem_impl(input: TokenStream) -> TokenStream {
    let parsed = match syn::parse::<ElemMacroInput>(input) {
        Ok(v) => v,
        Err(err) => return err.into_compile_error().into(),
    };
    match expand_elem(parsed) {
        Ok(ts) => ts.into(),
        Err(err) => err.into_compile_error().into(),
    }
}
