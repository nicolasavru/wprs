// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Deterministic wire-schema hasher for `src/serialization/`.
//!
//! Shared between `build.rs` and `tests/schema_hash.rs` via `#[path = ...]` so
//! the exact schema extraction, transitive wire-type selection, and FIPS 180-4
//! SHA-256 implementation can be verified directly by unit tests.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use proc_macro2::Delimiter;
use proc_macro2::Spacing;
use proc_macro2::TokenStream;
use proc_macro2::TokenTree;
use quote::ToTokens;
use syn::Attribute;
use syn::Fields;
use syn::GenericArgument;
use syn::GenericParam;
use syn::Generics;
use syn::Item;
use syn::ItemConst;
use syn::ItemEnum;
use syn::ItemStruct;
use syn::ItemType;
use syn::Meta;
use syn::PathArguments;
use syn::ReturnType;
use syn::Token;
use syn::Type;
use syn::TypeParamBound;
use syn::WhereClause;
use syn::punctuated::Punctuated;

const SCHEMA_DOMAIN_PREFIX: &str = "wprs-schema-v1\n";

/// Result of hashing a parsed set of serialization source files.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SchemaDigest {
    /// 64-character lowercase hex SHA-256 digest.
    pub hash: String,
    /// Sorted `<module_path>::<ident>` list of all hashed wire types.
    pub hashed_types: Vec<String>,
    /// Sorted `<module_path>::<ident>` list of all hashed wire constants.
    pub hashed_consts: Vec<String>,
}

/// Output produced when computing the schema hash from a package manifest root.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SchemaBuildOutput {
    pub digest: SchemaDigest,
    /// Paths relative to the manifest directory (with `/` separators) for
    /// `cargo:rerun-if-changed=...` emission.
    pub watched_files: Vec<String>,
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let deltas = [a, b, c, d, e, f, g, h];
        for (s, delta) in state.iter_mut().zip(deltas) {
            *s = s.wrapping_add(delta);
        }
    }

    let mut state = H0;
    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        compress(&mut state, block);
    }

    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64)
        .checked_mul(8)
        .expect("SHA-256 input length exceeds 2^61 bytes");
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail);

    let mut out = [0u8; 32];
    for (word, chunk) in state.into_iter().zip(out.as_chunks_mut::<4>().0) {
        *chunk = word.to_be_bytes();
    }
    out
}

/// Formats a 32-byte digest as a 64-character lowercase ASCII hex string.
pub fn bytes_to_hex(bytes: &[u8; 32]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in bytes {
        _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn parse_toml_quoted(value: &str) -> Option<&str> {
    let trimmed = value.trim();
    trimmed
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
}

fn push_quoted_strings(line: &str, out: &mut Vec<String>) {
    let mut rest = line;
    while let Some(start) = rest.find('"') {
        let after_start = &rest[start + 1..];
        let Some(end) = after_start.find('"') else {
            break;
        };
        out.push(after_start[..end].to_string());
        rest = &after_start[end + 1..];
    }
}

/// Extracts the exact locked `rkyv` crate version for `wprs-proto` (or `wprs`)
/// from `Cargo.lock`.
pub fn parse_rkyv_version(lockfile: &str) -> Result<String, String> {
    #[derive(Default)]
    struct LockPackage {
        name: Option<String>,
        version: Option<String>,
        dependencies: Vec<String>,
    }

    let mut packages: Vec<LockPackage> = Vec::new();
    let mut current: Option<LockPackage> = None;
    let mut in_deps = false;

    for raw_line in lockfile.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[package]]" {
            if let Some(pkg) = current.take() {
                packages.push(pkg);
            }
            current = Some(LockPackage::default());
            in_deps = false;
            continue;
        }
        if line.starts_with('[') {
            if let Some(pkg) = current.take() {
                packages.push(pkg);
            }
            in_deps = false;
            continue;
        }
        let Some(pkg) = current.as_mut() else {
            continue;
        };
        if in_deps {
            let content = line.split(']').next().unwrap_or(line);
            push_quoted_strings(content, &mut pkg.dependencies);
            if line.contains(']') {
                in_deps = false;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("name =") {
            if let Some(name) = parse_toml_quoted(rest) {
                pkg.name = Some(name.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("version =") {
            if let Some(version) = parse_toml_quoted(rest) {
                pkg.version = Some(version.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("dependencies =")
            && let Some(bracket) = rest.find('[')
        {
            let after_open = &rest[bracket + 1..];
            let content = after_open.split(']').next().unwrap_or(after_open);
            push_quoted_strings(content, &mut pkg.dependencies);
            in_deps = !after_open.contains(']');
        }
    }
    if let Some(pkg) = current.take() {
        packages.push(pkg);
    }

    let rkyv_versions: Vec<&str> = packages
        .iter()
        .filter(|pkg| pkg.name.as_deref() == Some("rkyv"))
        .filter_map(|pkg| pkg.version.as_deref())
        .filter(|ver| !ver.is_empty())
        .collect();

    if rkyv_versions.is_empty() {
        return Err("Could not find a `rkyv` package version in Cargo.lock.".to_string());
    }

    if let Some(proto_pkg) = packages
        .iter()
        .find(|pkg| pkg.name.as_deref() == Some("wprs-proto"))
        .or_else(|| {
            packages
                .iter()
                .find(|pkg| pkg.name.as_deref() == Some("wprs"))
        })
    {
        for dep in &proto_pkg.dependencies {
            if let Some(ver) = dep.strip_prefix("rkyv ") {
                if rkyv_versions.contains(&ver) {
                    return Ok(ver.to_string());
                }
                return Err(format!(
                    "`{}` depends on `rkyv {ver}` in Cargo.lock, but no matching [[package]] entry exists.",
                    proto_pkg.name.as_deref().unwrap_or("wprs-proto"),
                ));
            }
        }
    }

    if rkyv_versions.len() == 1 {
        return Ok(rkyv_versions[0].to_string());
    }

    Err(format!(
        "Multiple `rkyv` versions found in Cargo.lock ({rkyv_versions:?}) and `wprs-proto` does not disambiguate which version it uses."
    ))
}

fn canonicalize_token_stream_into(stream: TokenStream, out: &mut String) {
    let mut prev_was_joint_punct = false;
    let mut first = true;
    for tree in stream {
        match tree {
            TokenTree::Group(group) => {
                if !first && !prev_was_joint_punct {
                    out.push(' ');
                }
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ('(', ')'),
                    Delimiter::Bracket => ('[', ']'),
                    Delimiter::Brace => ('{', '}'),
                    Delimiter::None => ('\0', '\0'),
                };
                if open != '\0' {
                    out.push(open);
                }
                canonicalize_token_stream_into(group.stream(), out);
                if close != '\0' {
                    out.push(close);
                }
                prev_was_joint_punct = false;
            },
            TokenTree::Ident(ident) => {
                if !first && !prev_was_joint_punct {
                    out.push(' ');
                }
                _ = write!(out, "{ident}");
                prev_was_joint_punct = false;
            },
            TokenTree::Literal(lit) => {
                if !first && !prev_was_joint_punct {
                    out.push(' ');
                }
                _ = write!(out, "{lit}");
                prev_was_joint_punct = false;
            },
            TokenTree::Punct(punct) => {
                if !first && !prev_was_joint_punct {
                    out.push(' ');
                }
                out.push(punct.as_char());
                prev_was_joint_punct = punct.spacing() == Spacing::Joint;
            },
        }
        first = false;
    }
}

fn canonicalize_tokens<T: ToTokens>(value: &T) -> String {
    let mut out = String::new();
    canonicalize_token_stream_into(value.to_token_stream(), &mut out);
    out
}

fn canonicalize_meta(meta: &Meta) -> String {
    match meta {
        Meta::Path(path) => canonicalize_tokens(path),
        Meta::NameValue(nv) => format!(
            "{}={}",
            canonicalize_tokens(&nv.path),
            canonicalize_tokens(&nv.value),
        ),
        Meta::List(list) => {
            let path = canonicalize_tokens(&list.path);
            let inner = match list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            {
                Ok(nested) => nested
                    .iter()
                    .map(canonicalize_meta)
                    .collect::<Vec<_>>()
                    .join(","),
                Err(_) => {
                    let mut raw = String::new();
                    canonicalize_token_stream_into(list.tokens.clone(), &mut raw);
                    raw
                },
            };
            format!("{path}({inner})")
        },
    }
}

fn cfg_meta_requires_test(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => path.is_ident("test"),
        Meta::List(list) if list.path.is_ident("all") => {
            let Ok(nested) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            else {
                return false;
            };
            nested.iter().any(cfg_meta_requires_test)
        },
        Meta::List(_) | Meta::NameValue(_) => false,
    }
}

fn is_cfg_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("cfg") {
            return false;
        }
        attr.parse_args::<Meta>()
            .is_ok_and(|meta| cfg_meta_requires_test(&meta))
    })
}

fn wire_derive_name(path: &syn::Path) -> Option<&'static str> {
    let last = path.segments.last()?.ident.to_string();
    match last.as_str() {
        "Archive" => Some("Archive"),
        "TryFromPrimitive" => Some("TryFromPrimitive"),
        "IntoPrimitive" => Some("IntoPrimitive"),
        _ => None,
    }
}

fn extract_wire_derives_from_meta(meta: &Meta, out: &mut Vec<&'static str>) {
    let Meta::List(list) = meta else {
        return;
    };
    if !list.path.is_ident("derive") {
        return;
    }
    let Ok(paths) = list.parse_args_with(Punctuated::<syn::Path, Token![,]>::parse_terminated)
    else {
        return;
    };
    for path in &paths {
        if let Some(name) = wire_derive_name(path) {
            out.push(name);
        }
    }
}

fn has_direct_wire_attr(attrs: &[Attribute]) -> bool {
    let mut derives = Vec::new();
    for attr in attrs {
        if attr.path().is_ident("repr") {
            return true;
        }
        if attr.path().is_ident("derive") {
            extract_wire_derives_from_meta(&attr.meta, &mut derives);
            if !derives.is_empty() {
                return true;
            }
        }
        if attr.path().is_ident("cfg_attr")
            && let Meta::List(list) = &attr.meta
            && let Ok(args) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            && let Some(pred) = args.first()
            && !cfg_meta_requires_test(pred)
        {
            for inner in args.iter().skip(1) {
                if inner.path().is_ident("repr") {
                    return true;
                }
                extract_wire_derives_from_meta(inner, &mut derives);
                if !derives.is_empty() {
                    return true;
                }
            }
        }
    }
    false
}

fn extract_wire_attrs(attrs: &[Attribute], include_repr_and_derives: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut wire_derives = Vec::new();

    for attr in attrs {
        let path = attr.path();
        if path.is_ident("rkyv")
            || path.is_ident("cfg")
            || (include_repr_and_derives && path.is_ident("repr"))
        {
            out.push(canonicalize_meta(&attr.meta));
        } else if include_repr_and_derives && path.is_ident("derive") {
            extract_wire_derives_from_meta(&attr.meta, &mut wire_derives);
        } else if path.is_ident("cfg_attr")
            && let Meta::List(list) = &attr.meta
            && let Ok(args) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            && let Some(pred) = args.first()
            && !cfg_meta_requires_test(pred)
        {
            let pred_str = canonicalize_meta(pred);
            for inner in args.iter().skip(1) {
                if inner.path().is_ident("rkyv")
                    || (include_repr_and_derives && inner.path().is_ident("repr"))
                {
                    out.push(format!("cfg_attr({pred_str},{})", canonicalize_meta(inner)));
                } else if include_repr_and_derives && inner.path().is_ident("derive") {
                    let mut cond_derives = Vec::new();
                    extract_wire_derives_from_meta(inner, &mut cond_derives);
                    cond_derives.sort_unstable();
                    cond_derives.dedup();
                    for derive in cond_derives {
                        out.push(format!("cfg_attr({pred_str},derive({derive}))"));
                    }
                }
            }
        }
    }

    wire_derives.sort_unstable();
    wire_derives.dedup();
    for derive in wire_derives {
        out.push(format!("derive({derive})"));
    }

    out.sort();
    out.dedup();
    out
}

fn format_generics(generics: &Generics) -> (String, String) {
    let mut params = Vec::new();
    for param in &generics.params {
        match param {
            GenericParam::Lifetime(lt) => {
                let mut s = canonicalize_tokens(&lt.lifetime);
                if !lt.bounds.is_empty() {
                    let bounds: Vec<String> = lt.bounds.iter().map(canonicalize_tokens).collect();
                    _ = write!(&mut s, ":{}", bounds.join("+"));
                }
                params.push(s);
            },
            GenericParam::Type(tp) => {
                let mut s = tp.ident.to_string();
                if !tp.bounds.is_empty() {
                    let bounds: Vec<String> = tp.bounds.iter().map(canonicalize_tokens).collect();
                    _ = write!(&mut s, ":{}", bounds.join("+"));
                }
                if let Some(default) = &tp.default {
                    _ = write!(&mut s, "={}", canonicalize_tokens(default));
                }
                params.push(s);
            },
            GenericParam::Const(cp) => {
                let mut s = format!("const {}:{}", cp.ident, canonicalize_tokens(&cp.ty));
                if let Some(default) = &cp.default {
                    _ = write!(&mut s, "={}", canonicalize_tokens(default));
                }
                params.push(s);
            },
        }
    }

    let where_str = match &generics.where_clause {
        Some(WhereClause { predicates, .. }) => predicates
            .iter()
            .map(canonicalize_tokens)
            .collect::<Vec<_>>()
            .join(","),
        None => String::new(),
    };

    (params.join(","), where_str)
}

fn format_fields_into(fields: &Fields, out: &mut String) {
    match fields {
        Fields::Named(named) => {
            out.push_str("fields=named\n");
            for field in &named.named {
                if is_cfg_test(&field.attrs) {
                    continue;
                }
                let name = field
                    .ident
                    .as_ref()
                    .expect("named field must have an identifier");
                let ty = canonicalize_tokens(&field.ty);
                let attrs = extract_wire_attrs(&field.attrs, false);
                _ = writeln!(out, "field {name}:{ty} attrs=[{}]", attrs.join(","));
            }
        },
        Fields::Unnamed(unnamed) => {
            out.push_str("fields=unnamed\n");
            for (idx, field) in unnamed.unnamed.iter().enumerate() {
                if is_cfg_test(&field.attrs) {
                    continue;
                }
                let ty = canonicalize_tokens(&field.ty);
                let attrs = extract_wire_attrs(&field.attrs, false);
                _ = writeln!(out, "field {idx}:{ty} attrs=[{}]", attrs.join(","));
            }
        },
        Fields::Unit => {
            out.push_str("fields=unit\n");
        },
    }
}

#[derive(Debug, Clone)]
struct TypeRef {
    qualifier: Option<String>,
    ident: String,
}

fn collect_type_refs_in_bounds(
    bounds: &Punctuated<TypeParamBound, Token![+]>,
    generic_params: &BTreeSet<String>,
    out: &mut Vec<TypeRef>,
) {
    for bound in bounds {
        if let TypeParamBound::Trait(tb) = bound {
            for seg in &tb.path.segments {
                collect_type_refs_in_path_args(&seg.arguments, generic_params, out);
            }
        }
    }
}

fn collect_type_refs_in_path_args(
    args: &PathArguments,
    generic_params: &BTreeSet<String>,
    out: &mut Vec<TypeRef>,
) {
    match args {
        PathArguments::None => {},
        PathArguments::AngleBracketed(ab) => {
            for arg in &ab.args {
                match arg {
                    GenericArgument::Type(ty) => collect_type_refs(ty, generic_params, out),
                    GenericArgument::AssocType(assoc) => {
                        collect_type_refs(&assoc.ty, generic_params, out);
                    },
                    GenericArgument::Constraint(constraint) => {
                        collect_type_refs_in_bounds(&constraint.bounds, generic_params, out);
                    },
                    _ => {},
                }
            }
        },
        PathArguments::Parenthesized(paren) => {
            for input in &paren.inputs {
                collect_type_refs(input, generic_params, out);
            }
            if let ReturnType::Type(_, ret_ty) = &paren.output {
                collect_type_refs(ret_ty, generic_params, out);
            }
        },
    }
}

fn collect_type_refs(ty: &Type, generic_params: &BTreeSet<String>, out: &mut Vec<TypeRef>) {
    match ty {
        Type::Path(tp) => {
            if let Some(qself) = &tp.qself {
                collect_type_refs(&qself.ty, generic_params, out);
            }
            if let Some(last) = tp.path.segments.last() {
                let ident = last.ident.to_string();
                if !generic_params.contains(&ident) {
                    let qualifier = if tp.path.segments.len() >= 2 {
                        let prev = tp.path.segments[tp.path.segments.len() - 2]
                            .ident
                            .to_string();
                        if matches!(prev.as_str(), "crate" | "self" | "super") {
                            None
                        } else {
                            Some(prev)
                        }
                    } else {
                        None
                    };
                    out.push(TypeRef { qualifier, ident });
                }
            }
            for seg in &tp.path.segments {
                collect_type_refs_in_path_args(&seg.arguments, generic_params, out);
            }
        },
        Type::Array(arr) => collect_type_refs(&arr.elem, generic_params, out),
        Type::Slice(slice) => collect_type_refs(&slice.elem, generic_params, out),
        Type::Tuple(tuple) => {
            for elem in &tuple.elems {
                collect_type_refs(elem, generic_params, out);
            }
        },
        Type::Reference(reference) => collect_type_refs(&reference.elem, generic_params, out),
        Type::Ptr(ptr) => collect_type_refs(&ptr.elem, generic_params, out),
        Type::Paren(paren) => collect_type_refs(&paren.elem, generic_params, out),
        Type::Group(group) => collect_type_refs(&group.elem, generic_params, out),
        Type::BareFn(bare_fn) => {
            for input in &bare_fn.inputs {
                collect_type_refs(&input.ty, generic_params, out);
            }
            if let ReturnType::Type(_, ret_ty) = &bare_fn.output {
                collect_type_refs(ret_ty, generic_params, out);
            }
        },
        Type::ImplTrait(it) => collect_type_refs_in_bounds(&it.bounds, generic_params, out),
        Type::TraitObject(to) => collect_type_refs_in_bounds(&to.bounds, generic_params, out),
        _ => {},
    }
}

fn generic_type_param_names(generics: &Generics) -> BTreeSet<String> {
    generics
        .type_params()
        .map(|tp| tp.ident.to_string())
        .collect()
}

fn collect_generic_type_refs(
    generics: &Generics,
    generic_params: &BTreeSet<String>,
    out: &mut Vec<TypeRef>,
) {
    for param in &generics.params {
        match param {
            GenericParam::Type(tp) => {
                collect_type_refs_in_bounds(&tp.bounds, generic_params, out);
                if let Some(default) = &tp.default {
                    collect_type_refs(default, generic_params, out);
                }
            },
            GenericParam::Const(cp) => collect_type_refs(&cp.ty, generic_params, out),
            GenericParam::Lifetime(_) => {},
        }
    }
    if let Some(where_clause) = &generics.where_clause {
        for pred in &where_clause.predicates {
            if let syn::WherePredicate::Type(pt) = pred {
                collect_type_refs(&pt.bounded_ty, generic_params, out);
                collect_type_refs_in_bounds(&pt.bounds, generic_params, out);
            }
        }
    }
}

fn collect_fields_type_refs(
    fields: &Fields,
    generic_params: &BTreeSet<String>,
    out: &mut Vec<TypeRef>,
) {
    for field in fields {
        if is_cfg_test(&field.attrs) {
            continue;
        }
        collect_type_refs(&field.ty, generic_params, out);
    }
}

struct TypeDef {
    module_path: String,
    ident: String,
    is_direct_wire: bool,
    referenced_types: Vec<TypeRef>,
    canonical: String,
}

struct ConstDef {
    module_path: String,
    ident: String,
    canonical: String,
}

fn canonicalize_struct(module_path: &str, item: &ItemStruct) -> TypeDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, true);
    let (generics, where_clause) = format_generics(&item.generics);
    let mut canonical = String::new();
    _ = writeln!(&mut canonical, "type {module_path}::{ident}");
    canonical.push_str("kind=struct\n");
    _ = writeln!(&mut canonical, "attrs=[{}]", attrs.join(","));
    _ = writeln!(&mut canonical, "generics=<{generics}>");
    _ = writeln!(&mut canonical, "where=<{where_clause}>");
    format_fields_into(&item.fields, &mut canonical);
    canonical.push_str("end\n");

    let generic_params = generic_type_param_names(&item.generics);
    let mut referenced_types = Vec::new();
    collect_generic_type_refs(&item.generics, &generic_params, &mut referenced_types);
    collect_fields_type_refs(&item.fields, &generic_params, &mut referenced_types);

    TypeDef {
        module_path: module_path.to_string(),
        ident,
        is_direct_wire: has_direct_wire_attr(&item.attrs),
        referenced_types,
        canonical,
    }
}

fn canonicalize_enum(module_path: &str, item: &ItemEnum) -> TypeDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, true);
    let (generics, where_clause) = format_generics(&item.generics);
    let mut canonical = String::new();
    _ = writeln!(&mut canonical, "type {module_path}::{ident}");
    canonical.push_str("kind=enum\n");
    _ = writeln!(&mut canonical, "attrs=[{}]", attrs.join(","));
    _ = writeln!(&mut canonical, "generics=<{generics}>");
    _ = writeln!(&mut canonical, "where=<{where_clause}>");

    let generic_params = generic_type_param_names(&item.generics);
    let mut referenced_types = Vec::new();
    collect_generic_type_refs(&item.generics, &generic_params, &mut referenced_types);

    for variant in &item.variants {
        if is_cfg_test(&variant.attrs) {
            continue;
        }
        let v_attrs = extract_wire_attrs(&variant.attrs, false);
        let disc = variant
            .discriminant
            .as_ref()
            .map(|(_, expr)| canonicalize_tokens(expr))
            .unwrap_or_default();
        _ = writeln!(
            &mut canonical,
            "variant {} disc=[{disc}] attrs=[{}]",
            variant.ident,
            v_attrs.join(","),
        );
        format_fields_into(&variant.fields, &mut canonical);
        collect_fields_type_refs(&variant.fields, &generic_params, &mut referenced_types);
    }
    canonical.push_str("end\n");

    TypeDef {
        module_path: module_path.to_string(),
        ident,
        is_direct_wire: has_direct_wire_attr(&item.attrs),
        referenced_types,
        canonical,
    }
}

fn canonicalize_type_alias(module_path: &str, item: &ItemType) -> TypeDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, true);
    let (generics, where_clause) = format_generics(&item.generics);
    let aliased = canonicalize_tokens(&item.ty);
    let mut canonical = String::new();
    _ = writeln!(&mut canonical, "type {module_path}::{ident}");
    canonical.push_str("kind=type\n");
    _ = writeln!(&mut canonical, "attrs=[{}]", attrs.join(","));
    _ = writeln!(&mut canonical, "generics=<{generics}>");
    _ = writeln!(&mut canonical, "where=<{where_clause}>");
    _ = writeln!(&mut canonical, "aliased={aliased}");
    canonical.push_str("end\n");

    let generic_params = generic_type_param_names(&item.generics);
    let mut referenced_types = Vec::new();
    collect_generic_type_refs(&item.generics, &generic_params, &mut referenced_types);
    collect_type_refs(&item.ty, &generic_params, &mut referenced_types);

    TypeDef {
        module_path: module_path.to_string(),
        ident,
        is_direct_wire: has_direct_wire_attr(&item.attrs),
        referenced_types,
        canonical,
    }
}

fn is_duration_type(ty: &Type) -> bool {
    let Type::Path(tp) = ty else {
        return false;
    };
    tp.path
        .segments
        .last()
        .is_some_and(|seg| seg.ident == "Duration")
}

/// Purely internal runtime/tuning constants in `src/serialization/` that do
/// not affect wire framing or protocol compatibility.
///
/// All other non-`Duration`, non-`DEFAULT_*` top-level constants in
/// `src/serialization/` are hashed automatically so newly added protocol flags,
/// header sizes, or wire bounds never slip past schema validation.
const NON_WIRE_CONSTS: &[(&str, &str)] = &[
    // Internal transport channel/batching/scratch limits in `mod.rs`.
    ("mod.rs", "CHANNEL_SIZE"),
    ("mod.rs", "MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER"),
    ("mod.rs", "MAX_RETAINED_SERIALIZE_BUF_BYTES"),
    ("mod.rs", "MAX_BATCHED_OBJECT_BYTES"),
    ("mod.rs", "OBJECT_FRAME_OVERHEAD_BYTES"),
    // Client-local L1 cache limits and write-loop coalescing threshold.
    ("framing.rs", "MAX_TILE_CACHE_L1_MIB"),
    ("framing.rs", "MAX_TILE_CACHE_L1_BYTES"),
    ("framing.rs", "MAX_COALESCED_TILE_BYTES"),
    ("speshka/format.rs", "MAX_TILE_CACHE_L1_MIB"),
    ("speshka/format.rs", "MAX_TILE_CACHE_L1_BYTES"),
    ("speshka/format.rs", "MAX_COALESCED_TILE_BYTES"),
    // Local server concurrency cap in `handshake.rs`.
    ("handshake.rs", "MAX_CONCURRENT_HANDSHAKES"),
    // Local server pending activation token queue cap in `wayland.rs`.
    ("wayland.rs", "MAX_PENDING_ACTIVATION_TOKENS"),
];

fn is_wire_const(module_path: &str, item: &ItemConst) -> bool {
    let name = item.ident.to_string();
    if name == "_" || name.starts_with("DEFAULT_") || is_duration_type(&item.ty) {
        return false;
    }
    !NON_WIRE_CONSTS.contains(&(module_path, name.as_str()))
}

fn canonicalize_const(module_path: &str, item: &ItemConst) -> ConstDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, false);
    let ty = canonicalize_tokens(&item.ty);
    let expr = canonicalize_tokens(&item.expr);
    let mut canonical = String::new();
    _ = writeln!(&mut canonical, "const {module_path}::{ident}");
    _ = writeln!(&mut canonical, "attrs=[{}]", attrs.join(","));
    _ = writeln!(&mut canonical, "ty={ty}");
    _ = writeln!(&mut canonical, "expr={expr}");
    canonical.push_str("end\n");

    ConstDef {
        module_path: module_path.to_string(),
        ident,
        canonical,
    }
}

fn collect_module_items(
    module_path: &str,
    items: &[Item],
    type_defs: &mut Vec<TypeDef>,
    const_defs: &mut Vec<ConstDef>,
    framed_seeds: &mut Vec<(String, TypeRef)>,
) {
    for item in items {
        match item {
            Item::Struct(item_struct) => {
                if !is_cfg_test(&item_struct.attrs) {
                    type_defs.push(canonicalize_struct(module_path, item_struct));
                }
            },
            Item::Enum(item_enum) => {
                if !is_cfg_test(&item_enum.attrs) {
                    type_defs.push(canonicalize_enum(module_path, item_enum));
                }
            },
            Item::Type(item_type) => {
                if !is_cfg_test(&item_type.attrs) {
                    type_defs.push(canonicalize_type_alias(module_path, item_type));
                }
            },
            Item::Const(item_const) => {
                if !is_cfg_test(&item_const.attrs) && is_wire_const(module_path, item_const) {
                    const_defs.push(canonicalize_const(module_path, item_const));
                }
            },
            Item::Impl(item_impl) => {
                if is_cfg_test(&item_impl.attrs) {
                    continue;
                }
                if let Some((_, trait_path, _)) = &item_impl.trait_
                    && trait_path
                        .segments
                        .last()
                        .is_some_and(|seg| seg.ident == "Framed")
                    && let Type::Path(tp) = item_impl.self_ty.as_ref()
                    && let Some(last) = tp.path.segments.last()
                {
                    framed_seeds.push((
                        module_path.to_string(),
                        TypeRef {
                            qualifier: None,
                            ident: last.ident.to_string(),
                        },
                    ));
                }
            },
            Item::Mod(item_mod) => {
                if !is_cfg_test(&item_mod.attrs)
                    && let Some((_, inner_items)) = &item_mod.content
                {
                    let child_path = format!("{module_path}::{}", item_mod.ident);
                    collect_module_items(
                        &child_path,
                        inner_items,
                        type_defs,
                        const_defs,
                        framed_seeds,
                    );
                }
            },
            _ => {},
        }
    }
}

fn module_stem(module_path: &str) -> &str {
    let without_inline = module_path.split("::").next().unwrap_or(module_path);
    let file_name = without_inline.rsplit('/').next().unwrap_or(without_inline);
    file_name.strip_suffix(".rs").unwrap_or(file_name)
}

fn resolve_type_ref(
    from_module: &str,
    type_ref: &TypeRef,
    type_defs: &[TypeDef],
    by_ident: &BTreeMap<String, Vec<usize>>,
) -> Vec<usize> {
    let Some(candidates) = by_ident.get(&type_ref.ident) else {
        return Vec::new();
    };
    if let Some(qualifier) = &type_ref.qualifier {
        let qualified: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&idx| {
                let mp = &type_defs[idx].module_path;
                module_stem(mp) == qualifier || mp.ends_with(&format!("::{qualifier}"))
            })
            .collect();
        if !qualified.is_empty() {
            return qualified;
        }
    } else {
        let local: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&idx| type_defs[idx].module_path == from_module)
            .collect();
        if !local.is_empty() {
            return local;
        }
    }
    candidates.clone()
}

/// Top-level wire root types whose transitively referenced local types are
/// always included in the schema digest (in addition to all `Archive`,
/// `TryFromPrimitive`, `IntoPrimitive`, `#[repr(...)]`, and `impl Framed`
/// definitions).
const WIRE_ROOT_TYPES: &[&str] = &[
    "Request",
    "Event",
    "MessageType",
    "CompressionMode",
    "RawBufferHeader",
    "FrameHeaderPrefix",
    "VideoFrame",
    "CompressedTileStream",
    "ClientHandshake",
    "ServerHandshake",
];

/// Parses `sources` (`(relative_module_path, rust_source)`) and computes the
/// deterministic SHA-256 wire-schema digest.
pub fn compute_schema_from_sources(
    rkyv_version: &str,
    sources: &[(&str, &str)],
) -> Result<SchemaDigest, String> {
    if rkyv_version.is_empty() {
        return Err("`rkyv` version must not be empty.".to_string());
    }

    let mut sorted_sources: Vec<(&str, &str)> = sources.to_vec();
    sorted_sources.sort_by_key(|(path, _)| *path);

    let mut type_defs = Vec::new();
    let mut const_defs = Vec::new();
    let mut framed_seeds = Vec::new();

    for (rel_path, source) in sorted_sources {
        let parsed = syn::parse_file(source)
            .map_err(|err| format!("Failed to parse {rel_path} with syn: {err}"))?;
        collect_module_items(
            rel_path,
            &parsed.items,
            &mut type_defs,
            &mut const_defs,
            &mut framed_seeds,
        );
    }

    let mut by_ident: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, def) in type_defs.iter().enumerate() {
        by_ident.entry(def.ident.clone()).or_default().push(idx);
    }

    let mut included = vec![false; type_defs.len()];
    let mut queue = VecDeque::new();

    for (idx, def) in type_defs.iter().enumerate() {
        if def.is_direct_wire || WIRE_ROOT_TYPES.contains(&def.ident.as_str()) {
            included[idx] = true;
            queue.push_back(idx);
        }
    }
    for (from_module, seed_ref) in &framed_seeds {
        for idx in resolve_type_ref(from_module, seed_ref, &type_defs, &by_ident) {
            if !included[idx] {
                included[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    while let Some(idx) = queue.pop_front() {
        let from_module = type_defs[idx].module_path.as_str();
        for type_ref in &type_defs[idx].referenced_types {
            for target_idx in resolve_type_ref(from_module, type_ref, &type_defs, &by_ident) {
                if !included[target_idx] {
                    included[target_idx] = true;
                    queue.push_back(target_idx);
                }
            }
        }
    }

    let mut selected_types: Vec<&TypeDef> = type_defs
        .iter()
        .enumerate()
        .filter_map(|(idx, def)| included[idx].then_some(def))
        .collect();
    selected_types.sort_by(|a, b| {
        a.module_path
            .cmp(&b.module_path)
            .then_with(|| a.ident.cmp(&b.ident))
    });

    const_defs.sort_by(|a, b| {
        a.module_path
            .cmp(&b.module_path)
            .then_with(|| a.ident.cmp(&b.ident))
    });

    let mut canonical_doc = String::new();
    canonical_doc.push_str(SCHEMA_DOMAIN_PREFIX);
    _ = writeln!(&mut canonical_doc, "rkyv={rkyv_version}");

    let mut hashed_types = Vec::with_capacity(selected_types.len());
    for def in selected_types {
        hashed_types.push(format!("{}::{}", def.module_path, def.ident));
        canonical_doc.push_str(&def.canonical);
    }

    let mut hashed_consts = Vec::with_capacity(const_defs.len());
    for def in &const_defs {
        hashed_consts.push(format!("{}::{}", def.module_path, def.ident));
        canonical_doc.push_str(&def.canonical);
    }

    let hash = bytes_to_hex(&sha256(canonical_doc.as_bytes()));
    Ok(SchemaDigest {
        hash,
        hashed_types,
        hashed_consts,
    })
}

fn is_production_serialization_file(file_name: &str) -> bool {
    file_name.ends_with(".rs")
        && file_name != "tests.rs"
        && !file_name.ends_with("_tests.rs")
        && !file_name.ends_with("_kani.rs")
        && !file_name.ends_with("_loom.rs")
}

fn walk_serialization_dir(
    base_dir: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|err| format!("Failed to read directory {}: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry
            .map_err(|err| format!("Failed to read directory entry in {}: {err}", dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| format!("Failed to inspect {}: {err}", path.display()))?;
        let os_name = entry.file_name();
        let Some(file_name) = os_name.to_str() else {
            return Err(format!(
                "Non-UTF-8 path in serialization tree: {}",
                path.display()
            ));
        };
        if file_type.is_dir() {
            if file_name == "tests" {
                continue;
            }
            walk_serialization_dir(base_dir, &path, out)?;
        } else if file_type.is_file() && is_production_serialization_file(file_name) {
            let rel = path.strip_prefix(base_dir).map_err(|err| {
                format!(
                    "Failed to compute relative path for {}: {err}",
                    path.display()
                )
            })?;
            let rel_str = rel
                .iter()
                .map(|part| {
                    part.to_str()
                        .ok_or_else(|| format!("Non-UTF-8 path component in {}", path.display()))
                })
                .collect::<Result<Vec<_>, _>>()?
                .join("/");
            out.push((rel_str, path));
        }
    }
    Ok(())
}

/// Collects all production `.rs` files under `serialization_dir` in
/// deterministic sorted relative-path order (skipping `tests.rs`, `*_tests.rs`,
/// `*_kani.rs`, `*_loom.rs`, and `tests/` directories).
pub fn collect_serialization_files(
    serialization_dir: &Path,
) -> Result<Vec<(String, PathBuf)>, String> {
    let mut files = Vec::new();
    walk_serialization_dir(serialization_dir, serialization_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    if files.is_empty() {
        return Err(format!(
            "No production serialization `.rs` files found under {}.",
            serialization_dir.display()
        ));
    }
    Ok(files)
}

/// Locates the governing `Cargo.lock` for `manifest_dir` by checking
/// `manifest_dir` and its ancestor directories (handling both standalone crates
/// and Cargo workspace members).
pub fn find_cargo_lock(manifest_dir: &Path) -> Result<PathBuf, String> {
    for ancestor in manifest_dir.ancestors() {
        let candidate = ancestor.join("Cargo.lock");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "Could not locate Cargo.lock in {} or any ancestor directory.",
        manifest_dir.display()
    ))
}

/// Computes the deterministic serialization schema digest for the package at
/// `manifest_dir`.
pub fn compute_schema_for_manifest_dir(manifest_dir: &Path) -> Result<SchemaBuildOutput, String> {
    let lock_path = find_cargo_lock(manifest_dir)?;
    let lockfile = fs::read_to_string(&lock_path)
        .map_err(|err| format!("Failed to read {}: {err}", lock_path.display()))?;
    let rkyv_version = parse_rkyv_version(&lockfile)?;

    let serialization_dir = manifest_dir.join("src/serialization");
    let files = collect_serialization_files(&serialization_dir)?;

    let mut owned_sources = Vec::with_capacity(files.len() + 1);
    let mut watched_files = Vec::with_capacity(files.len() + 2);
    let mut rel_lock = None;
    for (depth, ancestor) in manifest_dir.ancestors().enumerate() {
        if ancestor.join("Cargo.lock") == lock_path {
            let mut prefix = String::new();
            for _ in 0..depth {
                prefix.push_str("../");
            }
            prefix.push_str("Cargo.lock");
            rel_lock = Some(prefix);
            break;
        }
    }
    watched_files.push(rel_lock.unwrap_or_else(|| lock_path.to_string_lossy().replace('\\', "/")));
    for (rel_path, full_path) in files {
        let source = fs::read_to_string(&full_path)
            .map_err(|err| format!("Failed to read {}: {err}", full_path.display()))?;
        watched_files.push(format!("src/serialization/{rel_path}"));
        owned_sources.push((rel_path, source));
    }

    let speshka_format = manifest_dir.join("../speshka/src/format.rs");
    if speshka_format.is_file() {
        let source = fs::read_to_string(&speshka_format)
            .map_err(|err| format!("Failed to read {}: {err}", speshka_format.display()))?;
        watched_files.push("../speshka/src/format.rs".to_string());
        owned_sources.push(("speshka/format.rs".to_string(), source));
    }
    watched_files.sort();

    let source_refs: Vec<(&str, &str)> = owned_sources
        .iter()
        .map(|(path, src)| (path.as_str(), src.as_str()))
        .collect();
    let digest = compute_schema_from_sources(&rkyv_version, &source_refs)?;

    Ok(SchemaBuildOutput {
        digest,
        watched_files,
    })
}
