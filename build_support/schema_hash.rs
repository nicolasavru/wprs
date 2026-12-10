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
use syn::Expr;
use syn::Fields;
use syn::FieldsNamed;
use syn::GenericArgument;
use syn::GenericParam;
use syn::Generics;
use syn::ImplItem;
use syn::Item;
use syn::ItemEnum;
use syn::ItemImpl;
use syn::ItemStruct;
use syn::ItemType;
use syn::Meta;
use syn::PathArguments;
use syn::Token;
use syn::Type;
use syn::parse::ParseStream;
use syn::punctuated::Punctuated;
use syn::token;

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

/// Configuration controlling wire-root seeding and non-wire constant exclusion.
#[derive(Debug, Clone, Copy)]
pub struct SchemaConfig<'a> {
    /// Top-level wire root type names whose transitively referenced local types
    /// are always included in the schema digest (in addition to all `Archive`,
    /// `TryFromPrimitive`, `IntoPrimitive`, `#[repr(...)]`, and wire trait
    /// `impl` definitions).
    pub wire_root_types: &'a [&'a str],
    /// Purely internal `(module_path, const_name)` entries excluded from the
    /// schema digest (inherent wire-type associated constants use
    /// `"Type::CONST"`).
    pub non_wire_consts: &'a [(&'a str, &'a str)],
    /// When true, every entry in `wire_root_types` and `non_wire_consts` must
    /// match at least one parsed item or an error is returned.
    pub require_all_entries_matched: bool,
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

/// Extracts the locked `rkyv` crate version for `wprs` from `Cargo.lock`.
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

    let rkyv_versions: BTreeSet<&str> = packages
        .iter()
        .filter(|pkg| pkg.name.as_deref() == Some("rkyv"))
        .filter_map(|pkg| pkg.version.as_deref())
        .filter(|ver| !ver.is_empty())
        .collect();

    if rkyv_versions.is_empty() {
        return Err("Could not find a `rkyv` package version in Cargo.lock.".to_string());
    }

    if let Some(wprs_pkg) = packages
        .iter()
        .find(|pkg| pkg.name.as_deref() == Some("wprs"))
    {
        let mut dep_versions: BTreeSet<&str> = BTreeSet::new();
        for dep in &wprs_pkg.dependencies {
            if let Some(rest) = dep.strip_prefix("rkyv ") {
                let Some(ver) = rest.split_whitespace().next() else {
                    return Err(format!(
                        "`wprs` has malformed `rkyv` dependency entry `{dep}` in Cargo.lock."
                    ));
                };
                if !rkyv_versions.contains(ver) {
                    return Err(format!(
                        "`wprs` depends on `rkyv {ver}` in Cargo.lock, but no matching [[package]] entry exists."
                    ));
                }
                dep_versions.insert(ver);
            }
        }
        if dep_versions.len() == 1 {
            return Ok(dep_versions.into_iter().next().unwrap().to_string());
        }
        if dep_versions.len() > 1 {
            return Err(format!(
                "`wprs` depends on multiple `rkyv` versions in Cargo.lock ({dep_versions:?})."
            ));
        }
    }

    if rkyv_versions.len() == 1 {
        return Ok(rkyv_versions.into_iter().next().unwrap().to_string());
    }

    Err(format!(
        "Multiple `rkyv` versions found in Cargo.lock ({rkyv_versions:?}) and `wprs` does not disambiguate which version it uses."
    ))
}

fn rkyv_semver_prefix(version: &str) -> Result<String, String> {
    let core = version.split('+').next().unwrap_or(version).trim();
    if core.is_empty() {
        return Err("`rkyv` version must not be empty.".to_string());
    }
    if core.contains('-') {
        return Ok(core.to_string());
    }
    let nums: Vec<u64> = core
        .split('.')
        .map(|part| {
            part.parse::<u64>()
                .map_err(|_| format!("Invalid `rkyv` version `{version}`."))
        })
        .collect::<Result<_, _>>()?;
    match nums.as_slice() {
        [major, ..] if *major >= 1 && nums.len() <= 3 => Ok(major.to_string()),
        [0, minor] | [0, minor, _] if *minor >= 1 => Ok(format!("0.{minor}")),
        [0, 0, patch] => Ok(format!("0.0.{patch}")),
        _ => Err(format!("Invalid `rkyv` version `{version}`.")),
    }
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

fn visit_active_attr_meta(
    meta: &Meta,
    cond_prefixes: &mut Vec<String>,
    visit: &mut impl FnMut(&[String], &Meta),
) {
    if meta.path().is_ident("cfg_attr") {
        if let Meta::List(list) = meta
            && let Ok(args) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            && let Some(pred) = args.first()
            && !cfg_meta_requires_test(pred)
        {
            cond_prefixes.push(canonicalize_meta(pred));
            for inner in args.iter().skip(1) {
                visit_active_attr_meta(inner, cond_prefixes, visit);
            }
            cond_prefixes.pop();
        }
        return;
    }
    visit(cond_prefixes, meta);
}

fn for_each_active_attr_meta(attrs: &[Attribute], mut visit: impl FnMut(&[String], &Meta)) {
    let mut cond_prefixes = Vec::new();
    for attr in attrs {
        visit_active_attr_meta(&attr.meta, &mut cond_prefixes, &mut visit);
    }
}

fn has_direct_wire_attr(attrs: &[Attribute]) -> bool {
    let mut found = false;
    for_each_active_attr_meta(attrs, |_, meta| {
        if found {
            return;
        }
        if meta.path().is_ident("repr") {
            found = true;
        } else if meta.path().is_ident("derive") {
            let mut derives = Vec::new();
            extract_wire_derives_from_meta(meta, &mut derives);
            found = !derives.is_empty();
        }
    });
    found
}

fn wrap_cfg_prefixes(cond_prefixes: &[String], inner: String) -> String {
    cond_prefixes
        .iter()
        .rev()
        .fold(inner, |acc, pred| format!("cfg_attr({pred},{acc})"))
}

fn extract_scope_cfg_attrs(attrs: &[Attribute]) -> Vec<String> {
    let mut out = Vec::new();
    for_each_active_attr_meta(attrs, |cond_prefixes, meta| {
        if meta.path().is_ident("cfg") {
            out.push(wrap_cfg_prefixes(cond_prefixes, canonicalize_meta(meta)));
        }
    });
    out.sort();
    out.dedup();
    out
}

fn merge_cfgs(base: &[String], extra: &[String]) -> Vec<String> {
    let mut merged = base.to_vec();
    merged.extend(extra.iter().cloned());
    merged.sort();
    merged.dedup();
    merged
}

fn extract_wire_attrs(
    attrs: &[Attribute],
    inherited_cfgs: &[String],
    include_repr_and_derives: bool,
) -> Vec<String> {
    let mut out = inherited_cfgs.to_vec();
    for_each_active_attr_meta(attrs, |cond_prefixes, meta| {
        let path = meta.path();
        if path.is_ident("cfg")
            || path.is_ident("rkyv")
            || path.is_ident("num_enum")
            || path.is_ident("catch_all")
            || (include_repr_and_derives && path.is_ident("repr"))
        {
            out.push(wrap_cfg_prefixes(cond_prefixes, canonicalize_meta(meta)));
        } else if include_repr_and_derives && path.is_ident("derive") {
            let mut derives = Vec::new();
            extract_wire_derives_from_meta(meta, &mut derives);
            for derive in derives {
                out.push(wrap_cfg_prefixes(
                    cond_prefixes,
                    format!("derive({derive})"),
                ));
            }
        }
    });

    out.sort();
    out.dedup();
    out
}

fn format_named_fields_into(named: &FieldsNamed, out: &mut String) {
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
        let attrs = extract_wire_attrs(&field.attrs, &[], false);
        _ = writeln!(out, "field {name}:{ty} attrs=[{}]", attrs.join(","));
    }
}

fn format_fields_into(fields: &Fields, out: &mut String) {
    match fields {
        Fields::Named(named) => format_named_fields_into(named, out),
        Fields::Unnamed(unnamed) => {
            out.push_str("fields=unnamed\n");
            for (idx, field) in unnamed
                .unnamed
                .iter()
                .filter(|field| !is_cfg_test(&field.attrs))
                .enumerate()
            {
                let ty = canonicalize_tokens(&field.ty);
                let attrs = extract_wire_attrs(&field.attrs, &[], false);
                _ = writeln!(out, "field {idx}:{ty} attrs=[{}]", attrs.join(","));
            }
        },
        Fields::Unit => {
            out.push_str("fields=unit\n");
        },
    }
}

fn skip_tokens_until_top_level_comma(input: ParseStream<'_>) -> syn::Result<()> {
    let mut angle_depth: usize = 0;
    let mut prev_was_arrow_lead = false;
    while !input.is_empty() && (angle_depth > 0 || !input.peek(Token![,])) {
        let tt: TokenTree = input.parse()?;
        if let TokenTree::Punct(punct) = &tt {
            match punct.as_char() {
                '<' => angle_depth += 1,
                '>' if !prev_was_arrow_lead => {
                    angle_depth = angle_depth.saturating_sub(1);
                },
                _ => {},
            }
            prev_was_arrow_lead =
                matches!(punct.as_char(), '-' | '=') && punct.spacing() == Spacing::Joint;
        } else {
            prev_was_arrow_lead = false;
        }
    }
    Ok(())
}

struct TypeRefCollector {
    generic_params: BTreeSet<String>,
    idents: Vec<String>,
    unsupported: Option<String>,
}

impl TypeRefCollector {
    fn new(generics: &Generics) -> Self {
        Self {
            generic_params: generics
                .type_params()
                .map(|tp| tp.ident.to_string())
                .collect(),
            idents: Vec::new(),
            unsupported: None,
        }
    }

    fn note_unsupported(&mut self, reason: impl Into<String>) {
        if self.unsupported.is_none() {
            self.unsupported = Some(reason.into());
        }
    }

    fn collect_path_args(&mut self, args: &PathArguments) {
        match args {
            PathArguments::None => {},
            PathArguments::AngleBracketed(ab) => {
                for arg in &ab.args {
                    match arg {
                        GenericArgument::Type(inner_ty) => self.collect_type(inner_ty),
                        GenericArgument::Lifetime(_) | GenericArgument::Const(_) => {},
                        _ => self
                            .note_unsupported("associated type/const/constraint generic argument"),
                    }
                }
            },
            PathArguments::Parenthesized(_) => {
                self.note_unsupported("parenthesized path arguments");
            },
        }
    }

    fn collect_type(&mut self, ty: &Type) {
        match ty {
            Type::Path(tp) => {
                if tp.qself.is_some() {
                    self.note_unsupported("qualified self type (`<T as Trait>::Assoc`)");
                    return;
                }
                let leading_is_generic_or_self = tp.path.leading_colon.is_none()
                    && tp.path.segments.first().is_some_and(|seg| {
                        seg.ident == "Self" || self.generic_params.contains(&seg.ident.to_string())
                    });
                if leading_is_generic_or_self {
                    if tp.path.segments.len() > 1 {
                        self.note_unsupported(
                            "associated type projection on generic parameter or `Self`",
                        );
                    }
                    return;
                }
                if let Some(last) = tp.path.segments.last() {
                    self.idents.push(last.ident.to_string());
                }
                for seg in &tp.path.segments {
                    self.collect_path_args(&seg.arguments);
                }
            },
            Type::Array(arr) => self.collect_type(&arr.elem),
            Type::Slice(slice) => self.collect_type(&slice.elem),
            Type::Tuple(tuple) => {
                for elem in &tuple.elems {
                    self.collect_type(elem);
                }
            },
            Type::Reference(reference) => self.collect_type(&reference.elem),
            Type::Paren(paren) => self.collect_type(&paren.elem),
            Type::Group(group) => self.collect_type(&group.elem),
            Type::Never(_) => {},
            _ => self.note_unsupported(format!(
                "unsupported type syntax `{}`",
                canonicalize_tokens(ty)
            )),
        }
    }

    fn collect_generics(&mut self, generics: &Generics) {
        if generics.where_clause.is_some() {
            self.note_unsupported("`where` clause on wire type");
        }
        for param in &generics.params {
            match param {
                GenericParam::Type(tp) => {
                    if !tp.bounds.is_empty() {
                        self.note_unsupported("generic type parameter bounds on wire type");
                    }
                    if let Some(default) = &tp.default {
                        self.collect_type(default);
                    }
                },
                GenericParam::Const(cp) => self.collect_type(&cp.ty),
                GenericParam::Lifetime(_) => {},
            }
        }
    }

    fn collect_rkyv_attrs(&mut self, attrs: &[Attribute]) {
        for_each_active_attr_meta(attrs, |_, meta| {
            if !meta.path().is_ident("rkyv") {
                return;
            }
            let Meta::List(list) = meta else {
                return;
            };
            let mut parsed = Self {
                generic_params: self.generic_params.clone(),
                idents: Vec::new(),
                unsupported: None,
            };
            let parser = syn::meta::parser(|nested| {
                if nested.path.is_ident("as")
                    || nested.path.is_ident("with")
                    || nested.path.is_ident("remote")
                    || nested.path.is_ident("niche")
                {
                    if nested.input.peek(Token![=]) {
                        let _: Token![=] = nested.input.parse()?;
                        let ty: Type = nested.input.parse()?;
                        parsed.collect_type(&ty);
                    }
                } else if nested.input.peek(Token![=]) {
                    let _: Token![=] = nested.input.parse()?;
                    skip_tokens_until_top_level_comma(nested.input)?;
                } else if nested.input.peek(token::Paren)
                    || nested.input.peek(token::Bracket)
                    || nested.input.peek(token::Brace)
                {
                    let _: TokenTree = nested.input.parse()?;
                }
                Ok(())
            });
            if syn::parse::Parser::parse2(parser, list.tokens.clone()).is_ok() {
                self.idents.extend(parsed.idents);
                if let Some(reason) = parsed.unsupported {
                    self.note_unsupported(reason);
                }
            }
        });
    }

    fn collect_fields(&mut self, fields: &Fields) {
        for field in fields {
            if is_cfg_test(&field.attrs) {
                continue;
            }
            self.collect_rkyv_attrs(&field.attrs);
            self.collect_type(&field.ty);
        }
    }
}

struct TypeDef {
    module_path: String,
    ident: String,
    is_direct_wire: bool,
    referenced_types: Vec<String>,
    unsupported_reason: Option<String>,
    canonical: String,
}

struct ConstDef {
    module_path: String,
    ident: String,
    canonical: String,
}

struct AssocConstDef {
    target_ident: String,
    unsupported_reason: Option<String>,
    const_def: ConstDef,
}

fn type_header(
    module_path: &str,
    ident: &str,
    kind: &str,
    attrs: &[String],
    generics: &Generics,
) -> String {
    let generics_str = canonicalize_tokens(generics);
    let where_str = generics
        .where_clause
        .as_ref()
        .map(canonicalize_tokens)
        .unwrap_or_default();
    let mut out = String::new();
    _ = writeln!(&mut out, "type {module_path}::{ident}");
    _ = writeln!(&mut out, "kind={kind}");
    _ = writeln!(&mut out, "attrs=[{}]", attrs.join(","));
    _ = writeln!(&mut out, "generics={generics_str}");
    _ = writeln!(&mut out, "where={where_str}");
    out
}

fn canonicalize_struct(module_path: &str, inherited_cfgs: &[String], item: &ItemStruct) -> TypeDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, inherited_cfgs, true);
    let mut canonical = type_header(module_path, &ident, "struct", &attrs, &item.generics);
    format_fields_into(&item.fields, &mut canonical);
    canonical.push_str("end\n");

    let mut refs = TypeRefCollector::new(&item.generics);
    refs.collect_rkyv_attrs(&item.attrs);
    refs.collect_generics(&item.generics);
    refs.collect_fields(&item.fields);

    TypeDef {
        module_path: module_path.to_string(),
        ident,
        is_direct_wire: has_direct_wire_attr(&item.attrs),
        referenced_types: refs.idents,
        unsupported_reason: refs.unsupported,
        canonical,
    }
}

fn canonicalize_enum(module_path: &str, inherited_cfgs: &[String], item: &ItemEnum) -> TypeDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, inherited_cfgs, true);
    let mut canonical = type_header(module_path, &ident, "enum", &attrs, &item.generics);

    let mut refs = TypeRefCollector::new(&item.generics);
    refs.collect_rkyv_attrs(&item.attrs);
    refs.collect_generics(&item.generics);

    for variant in &item.variants {
        if is_cfg_test(&variant.attrs) {
            continue;
        }
        let v_attrs = extract_wire_attrs(&variant.attrs, &[], false);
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
        refs.collect_rkyv_attrs(&variant.attrs);
        refs.collect_fields(&variant.fields);
    }
    canonical.push_str("end\n");

    TypeDef {
        module_path: module_path.to_string(),
        ident,
        is_direct_wire: has_direct_wire_attr(&item.attrs),
        referenced_types: refs.idents,
        unsupported_reason: refs.unsupported,
        canonical,
    }
}

fn canonicalize_type_alias(
    module_path: &str,
    inherited_cfgs: &[String],
    item: &ItemType,
) -> TypeDef {
    let ident = item.ident.to_string();
    let attrs = extract_wire_attrs(&item.attrs, inherited_cfgs, true);
    let mut canonical = type_header(module_path, &ident, "type", &attrs, &item.generics);
    _ = writeln!(&mut canonical, "aliased={}", canonicalize_tokens(&item.ty));
    canonical.push_str("end\n");

    let mut refs = TypeRefCollector::new(&item.generics);
    refs.collect_rkyv_attrs(&item.attrs);
    refs.collect_generics(&item.generics);
    refs.collect_type(&item.ty);

    TypeDef {
        module_path: module_path.to_string(),
        ident,
        is_direct_wire: has_direct_wire_attr(&item.attrs),
        referenced_types: refs.idents,
        unsupported_reason: refs.unsupported,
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

fn is_implicitly_non_wire_const(const_name: &str, ty: &Type) -> bool {
    const_name == "_"
        || const_name == "DEFAULT"
        || const_name.starts_with("DEFAULT_")
        || is_duration_type(ty)
}

fn match_non_wire_const(
    config: SchemaConfig<'_>,
    module_path: &str,
    qualified_name: &str,
    matched_non_wire_consts: &mut [bool],
) -> bool {
    let mut matched = false;
    for (idx, &(cfg_mod, cfg_name)) in config.non_wire_consts.iter().enumerate() {
        if cfg_mod == module_path && cfg_name == qualified_name {
            matched_non_wire_consts[idx] = true;
            matched = true;
        }
    }
    matched
}

fn canonicalize_const_parts(
    module_path: &str,
    ident: String,
    attrs: &[Attribute],
    inherited_cfgs: &[String],
    ty: &Type,
    expr: &Expr,
) -> ConstDef {
    let wire_attrs = extract_wire_attrs(attrs, inherited_cfgs, false);
    let mut canonical = String::new();
    _ = writeln!(&mut canonical, "const {module_path}::{ident}");
    _ = writeln!(&mut canonical, "attrs=[{}]", wire_attrs.join(","));
    _ = writeln!(&mut canonical, "ty={}", canonicalize_tokens(ty));
    _ = writeln!(&mut canonical, "expr={}", canonicalize_tokens(expr));
    canonical.push_str("end\n");

    ConstDef {
        module_path: module_path.to_string(),
        ident,
        canonical,
    }
}

fn extract_inherent_impl_target(
    ty: &Type,
    generics: &Generics,
) -> Option<(String, Option<String>)> {
    match ty {
        Type::Paren(paren) => extract_inherent_impl_target(&paren.elem, generics),
        Type::Group(group) => extract_inherent_impl_target(&group.elem, generics),
        Type::Path(tp) if tp.qself.is_none() => {
            if tp
                .path
                .get_ident()
                .is_some_and(|id| generics.type_params().any(|param| param.ident == *id))
            {
                return None;
            }
            let target_ident = tp.path.segments.last()?.ident.to_string();
            let unsupported = if !generics.params.is_empty() || generics.where_clause.is_some() {
                Some("generic or where-bounded inherent impls are not supported".to_string())
            } else if tp
                .path
                .segments
                .iter()
                .any(|seg| !matches!(seg.arguments, PathArguments::None))
            {
                Some("specialized inherent impls are not supported".to_string())
            } else {
                None
            };
            Some((target_ident, unsupported))
        },
        _ => None,
    }
}

fn collect_wire_impl_seeds(
    module_path: &str,
    item_impl: &ItemImpl,
    wire_impl_seeds: &mut Vec<String>,
) -> Result<(), String> {
    let Some((None, trait_path, _)) = &item_impl.trait_ else {
        return Ok(());
    };
    let Some(last_seg) = trait_path.segments.last() else {
        return Ok(());
    };
    let trait_name = last_seg.ident.to_string();
    if !matches!(trait_name.as_str(), "Framed" | "Archive" | "ArchiveWith") {
        return Ok(());
    }
    let mut refs = TypeRefCollector::new(&item_impl.generics);
    refs.collect_type(&item_impl.self_ty);
    if trait_name == "ArchiveWith" {
        refs.collect_path_args(&last_seg.arguments);
    }
    if let Some(reason) = refs.unsupported {
        return Err(format!(
            "Unsupported syntax in `impl {trait_name}` in `{module_path}`: {reason}"
        ));
    }
    wire_impl_seeds.extend(refs.idents);
    Ok(())
}

struct CollectedItems {
    type_defs: Vec<TypeDef>,
    const_defs: Vec<ConstDef>,
    assoc_const_defs: Vec<AssocConstDef>,
    wire_impl_seeds: Vec<String>,
    matched_non_wire_consts: Vec<bool>,
}

fn collect_module_items(
    module_path: &str,
    inherited_cfgs: &[String],
    items: &[Item],
    config: SchemaConfig<'_>,
    collected: &mut CollectedItems,
) -> Result<(), String> {
    for item in items {
        match item {
            Item::Struct(item_struct) if !is_cfg_test(&item_struct.attrs) => {
                collected.type_defs.push(canonicalize_struct(
                    module_path,
                    inherited_cfgs,
                    item_struct,
                ));
            },
            Item::Enum(item_enum) if !is_cfg_test(&item_enum.attrs) => {
                collected
                    .type_defs
                    .push(canonicalize_enum(module_path, inherited_cfgs, item_enum));
            },
            Item::Union(item_union) if !is_cfg_test(&item_union.attrs) => {
                return Err(format!(
                    "Unsupported `union` definition `{module_path}::{}` in serialization tree.",
                    item_union.ident
                ));
            },
            Item::Type(item_type) if !is_cfg_test(&item_type.attrs) => {
                collected.type_defs.push(canonicalize_type_alias(
                    module_path,
                    inherited_cfgs,
                    item_type,
                ));
            },
            Item::Const(item_const) if !is_cfg_test(&item_const.attrs) => {
                let name = item_const.ident.to_string();
                if !is_implicitly_non_wire_const(&name, &item_const.ty)
                    && !match_non_wire_const(
                        config,
                        module_path,
                        &name,
                        &mut collected.matched_non_wire_consts,
                    )
                {
                    collected.const_defs.push(canonicalize_const_parts(
                        module_path,
                        name,
                        &item_const.attrs,
                        inherited_cfgs,
                        &item_const.ty,
                        &item_const.expr,
                    ));
                }
            },
            Item::Impl(item_impl) if !is_cfg_test(&item_impl.attrs) => {
                if item_impl.trait_.is_some() {
                    collect_wire_impl_seeds(
                        module_path,
                        item_impl,
                        &mut collected.wire_impl_seeds,
                    )?;
                } else if let Some((target_ident, unsupported_reason)) =
                    extract_inherent_impl_target(&item_impl.self_ty, &item_impl.generics)
                {
                    let impl_cfgs =
                        merge_cfgs(inherited_cfgs, &extract_scope_cfg_attrs(&item_impl.attrs));
                    for impl_item in &item_impl.items {
                        let ImplItem::Const(assoc_const) = impl_item else {
                            continue;
                        };
                        if is_cfg_test(&assoc_const.attrs) {
                            continue;
                        }
                        let const_name = assoc_const.ident.to_string();
                        if is_implicitly_non_wire_const(&const_name, &assoc_const.ty) {
                            continue;
                        }
                        let const_def = canonicalize_const_parts(
                            module_path,
                            format!("{target_ident}::{const_name}"),
                            &assoc_const.attrs,
                            &impl_cfgs,
                            &assoc_const.ty,
                            &assoc_const.expr,
                        );
                        collected.assoc_const_defs.push(AssocConstDef {
                            target_ident: target_ident.clone(),
                            unsupported_reason: unsupported_reason.clone(),
                            const_def,
                        });
                    }
                }
            },
            Item::Mod(item_mod)
                if !is_cfg_test(&item_mod.attrs)
                    && let Some((_, inner_items)) = &item_mod.content =>
            {
                let child_path = format!("{module_path}::{}", item_mod.ident);
                let child_cfgs =
                    merge_cfgs(inherited_cfgs, &extract_scope_cfg_attrs(&item_mod.attrs));
                collect_module_items(&child_path, &child_cfgs, inner_items, config, collected)?;
            },
            _ => {},
        }
    }
    Ok(())
}

fn resolve_type_ident<'a>(
    ident: &str,
    type_defs: &[TypeDef],
    by_ident: &'a BTreeMap<String, Vec<usize>>,
) -> Result<&'a [usize], String> {
    let Some(candidates) = by_ident.get(ident) else {
        return Ok(&[]);
    };
    let first_module = type_defs[candidates[0]].module_path.as_str();
    if candidates
        .iter()
        .any(|&idx| type_defs[idx].module_path != first_module)
    {
        let modules: BTreeSet<&str> = candidates
            .iter()
            .map(|&idx| type_defs[idx].module_path.as_str())
            .collect();
        return Err(format!(
            "Ambiguous wire type reference `{ident}` matches definitions in multiple modules: {modules:?}"
        ));
    }
    Ok(candidates.as_slice())
}

/// Purely internal runtime/tuning constants in `src/serialization/` that do
/// not affect wire framing or protocol compatibility.
///
/// All other non-`Duration`, non-`DEFAULT`, non-`DEFAULT_*` top-level constants
/// and inherent wire-type associated constants (matched here as
/// `(module_path, "Type::CONST")`) in `src/serialization/` are hashed
/// automatically so newly added protocol flags, header sizes, or wire bounds
/// never slip past schema validation.
const NON_WIRE_CONSTS: &[(&str, &str)] = &[
    // Internal transport channel limit in `mod.rs`.
    ("mod.rs", "CHANNEL_SIZE"),
];

/// Top-level wire root types whose transitively referenced local types are
/// always included in the schema digest (in addition to all `Archive`,
/// `TryFromPrimitive`, `IntoPrimitive`, `#[repr(...)]`, and wire trait
/// `impl` definitions).
const WIRE_ROOT_TYPES: &[&str] = &["Request", "Event", "MessageType"];

const LIVE_SCHEMA_CONFIG: SchemaConfig<'static> = SchemaConfig {
    wire_root_types: WIRE_ROOT_TYPES,
    non_wire_consts: NON_WIRE_CONSTS,
    require_all_entries_matched: true,
};

/// Parses `sources` (`(relative_module_path, rust_source)`) using `config` and
/// computes the deterministic SHA-256 wire-schema digest.
pub fn compute_schema_from_sources_with_config(
    rkyv_version: &str,
    sources: &[(&str, &str)],
    config: SchemaConfig<'_>,
) -> Result<SchemaDigest, String> {
    let rkyv_prefix = rkyv_semver_prefix(rkyv_version)?;

    let mut sorted_sources: Vec<(&str, &str)> = sources.to_vec();
    sorted_sources.sort_by_key(|(path, _)| *path);

    let mut collected = CollectedItems {
        type_defs: Vec::new(),
        const_defs: Vec::new(),
        assoc_const_defs: Vec::new(),
        wire_impl_seeds: Vec::new(),
        matched_non_wire_consts: vec![false; config.non_wire_consts.len()],
    };

    for (rel_path, source) in sorted_sources {
        let parsed = syn::parse_file(source)
            .map_err(|err| format!("Failed to parse {rel_path} with syn: {err}"))?;
        if is_cfg_test(&parsed.attrs) {
            continue;
        }
        let file_cfgs = extract_scope_cfg_attrs(&parsed.attrs);
        collect_module_items(rel_path, &file_cfgs, &parsed.items, config, &mut collected)?;
    }

    let mut by_ident: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, def) in collected.type_defs.iter().enumerate() {
        by_ident.entry(def.ident.clone()).or_default().push(idx);
    }

    let mut included = vec![false; collected.type_defs.len()];
    let mut queue = VecDeque::new();

    for (idx, def) in collected.type_defs.iter().enumerate() {
        if def.is_direct_wire {
            included[idx] = true;
            queue.push_back(idx);
        }
    }

    let mut unmatched_roots = Vec::new();
    for &root in config.wire_root_types {
        let candidates = resolve_type_ident(root, &collected.type_defs, &by_ident)?;
        if config.require_all_entries_matched && candidates.is_empty() {
            unmatched_roots.push(root);
        }
        for &idx in candidates {
            if !included[idx] {
                included[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    for seed_ident in &collected.wire_impl_seeds {
        for &idx in resolve_type_ident(seed_ident, &collected.type_defs, &by_ident)? {
            if !included[idx] {
                included[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    while let Some(idx) = queue.pop_front() {
        for ref_ident in &collected.type_defs[idx].referenced_types {
            for &target_idx in resolve_type_ident(ref_ident, &collected.type_defs, &by_ident)? {
                if !included[target_idx] {
                    included[target_idx] = true;
                    queue.push_back(target_idx);
                }
            }
        }
    }

    for (idx, def) in collected.type_defs.iter().enumerate() {
        if included[idx]
            && let Some(reason) = &def.unsupported_reason
        {
            return Err(format!(
                "Unsupported syntax on wire type `{}::{}`: {reason}",
                def.module_path, def.ident
            ));
        }
    }

    for assoc in collected.assoc_const_defs {
        let Some(candidates) = by_ident.get(&assoc.target_ident) else {
            continue;
        };
        if !candidates.iter().any(|&idx| included[idx]) {
            continue;
        }
        resolve_type_ident(&assoc.target_ident, &collected.type_defs, &by_ident)?;
        if let Some(reason) = assoc.unsupported_reason {
            return Err(format!(
                "Unsupported inherent associated const `{}::{}` on wire type: {reason}",
                assoc.const_def.module_path, assoc.const_def.ident
            ));
        }
        if !match_non_wire_const(
            config,
            &assoc.const_def.module_path,
            &assoc.const_def.ident,
            &mut collected.matched_non_wire_consts,
        ) {
            collected.const_defs.push(assoc.const_def);
        }
    }

    if config.require_all_entries_matched {
        let unmatched_consts: Vec<String> = config
            .non_wire_consts
            .iter()
            .enumerate()
            .filter(|(idx, _)| !collected.matched_non_wire_consts[*idx])
            .map(|(_, (mod_path, name))| format!("{mod_path}::{name}"))
            .collect();
        if !unmatched_roots.is_empty() || !unmatched_consts.is_empty() {
            return Err(format!(
                "Unmatched schema config entries: wire_root_types={unmatched_roots:?}, non_wire_consts={unmatched_consts:?}"
            ));
        }
    }

    let mut selected_types: Vec<&TypeDef> = collected
        .type_defs
        .iter()
        .enumerate()
        .filter_map(|(idx, def)| included[idx].then_some(def))
        .collect();
    selected_types.sort_by(|a, b| {
        a.module_path
            .cmp(&b.module_path)
            .then_with(|| a.ident.cmp(&b.ident))
            .then_with(|| a.canonical.cmp(&b.canonical))
    });

    collected.const_defs.sort_by(|a, b| {
        a.module_path
            .cmp(&b.module_path)
            .then_with(|| a.ident.cmp(&b.ident))
            .then_with(|| a.canonical.cmp(&b.canonical))
    });

    let mut canonical_doc = String::new();
    canonical_doc.push_str(SCHEMA_DOMAIN_PREFIX);
    _ = writeln!(&mut canonical_doc, "rkyv={rkyv_prefix}");

    let mut hashed_types = Vec::with_capacity(selected_types.len());
    for def in selected_types {
        hashed_types.push(format!("{}::{}", def.module_path, def.ident));
        canonical_doc.push_str(&def.canonical);
    }

    let mut hashed_consts = Vec::with_capacity(collected.const_defs.len());
    for def in &collected.const_defs {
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

/// Parses `sources` (`(relative_module_path, rust_source)`) using the default
/// non-strict wire root/constant lists and computes the deterministic SHA-256
/// wire-schema digest.
#[allow(dead_code)] // Called by integration tests (not build.rs).
pub fn compute_schema_from_sources(
    rkyv_version: &str,
    sources: &[(&str, &str)],
) -> Result<SchemaDigest, String> {
    compute_schema_from_sources_with_config(
        rkyv_version,
        sources,
        SchemaConfig {
            wire_root_types: WIRE_ROOT_TYPES,
            non_wire_consts: NON_WIRE_CONSTS,
            require_all_entries_matched: false,
        },
    )
}

fn is_production_serialization_file(file_name: &str) -> bool {
    file_name.ends_with(".rs") && file_name != "tests.rs" && !file_name.ends_with("_tests.rs")
}

/// Collects all production `.rs` files directly under `serialization_dir` in
/// deterministic sorted order (skipping hidden entries, `tests`, `tests.rs`,
/// and `*_tests.rs`). Returns an error if any other subdirectory is present.
pub fn collect_serialization_files(
    serialization_dir: &Path,
) -> Result<Vec<(String, PathBuf)>, String> {
    let mut files = Vec::new();
    for entry in fs::read_dir(serialization_dir).map_err(|err| {
        format!(
            "Failed to read directory {}: {err}",
            serialization_dir.display()
        )
    })? {
        let entry = entry.map_err(|err| {
            format!(
                "Failed to read directory entry in {}: {err}",
                serialization_dir.display()
            )
        })?;
        let path = entry.path();
        let os_name = entry.file_name();
        let Some(file_name) = os_name.to_str() else {
            return Err(format!(
                "Non-UTF-8 path in serialization tree: {}",
                path.display()
            ));
        };
        if file_name.starts_with('.')
            || file_name == "tests"
            || (file_name.ends_with(".rs") && !is_production_serialization_file(file_name))
        {
            continue;
        }
        let metadata = fs::metadata(&path)
            .map_err(|err| format!("Failed to inspect {}: {err}", path.display()))?;
        if metadata.is_dir() {
            return Err(format!(
                "Unexpected subdirectory `{file_name}` in {}; nested serialization modules are not supported.",
                serialization_dir.display()
            ));
        }
        if metadata.is_file() && is_production_serialization_file(file_name) {
            files.push((file_name.to_string(), path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    if files.is_empty() {
        return Err(format!(
            "No production serialization `.rs` files found under {}.",
            serialization_dir.display()
        ));
    }
    Ok(files)
}

/// Computes the deterministic serialization schema digest for the package at
/// `manifest_dir` using `config`.
pub fn compute_schema_for_manifest_dir_with_config(
    manifest_dir: &Path,
    config: SchemaConfig<'_>,
) -> Result<SchemaBuildOutput, String> {
    let lock_path = manifest_dir.join("Cargo.lock");
    let lockfile = fs::read_to_string(&lock_path)
        .map_err(|err| format!("Failed to read {}: {err}", lock_path.display()))?;
    let rkyv_version = parse_rkyv_version(&lockfile)?;

    let serialization_dir = manifest_dir.join("src/serialization");
    let files = collect_serialization_files(&serialization_dir)?;

    let mut owned_sources = Vec::with_capacity(files.len());
    let mut watched_files = Vec::with_capacity(files.len());
    for (rel_path, full_path) in files {
        let source = fs::read_to_string(&full_path)
            .map_err(|err| format!("Failed to read {}: {err}", full_path.display()))?;
        watched_files.push(format!("src/serialization/{rel_path}"));
        owned_sources.push((rel_path, source));
    }

    let source_refs: Vec<(&str, &str)> = owned_sources
        .iter()
        .map(|(path, src)| (path.as_str(), src.as_str()))
        .collect();
    let digest = compute_schema_from_sources_with_config(&rkyv_version, &source_refs, config)?;

    Ok(SchemaBuildOutput {
        digest,
        watched_files,
    })
}

/// Computes the deterministic serialization schema digest for the package at
/// `manifest_dir` with strict live-entry validation.
pub fn compute_schema_for_manifest_dir(manifest_dir: &Path) -> Result<SchemaBuildOutput, String> {
    compute_schema_for_manifest_dir_with_config(manifest_dir, LIVE_SCHEMA_CONFIG)
}
