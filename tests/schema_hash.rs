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

//! Unit and invariance tests for the `syn`-based serialization schema hasher.

#[path = "../build_support/schema_hash.rs"]
mod schema_hash;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use super::schema_hash;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        let cases: &[(&[u8], &str)] = &[
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            // 55 bytes: padding fits in single 64-byte block.
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnop",
            "aa353e009edbaebfc6e494c8d847696896cb8b398e0173a4b5c1b636292d87c7",
        ),
        (
            // 56 bytes (448 bits): exact FIPS 180-4 2-block boundary vector.
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            // 64 bytes: exact full block + trailing padding block.
            b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "a8ae6e6ee929abea3afcfc5258c8ccd6f85273e0d4626d26c7279f3250f77c8e",
        ),
        (
            // 112 bytes (896 bits): official NIST multi-block vector.
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
    ];

        for (input, expected) in cases {
            let actual = schema_hash::bytes_to_hex(&schema_hash::sha256(input));
            assert_eq!(
                actual,
                *expected,
                "SHA-256 mismatch for len={}",
                input.len()
            );
        }
    }

    #[test]
    fn parse_rkyv_version_extracts_exact_version_and_fails_cleanly() {
        let single = r#"
version = 4

[[package]]
name = "rkyv"
version = "0.8.18"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "wprs"
version = "0.1.0"
dependencies = [
 "rkyv",
]
"#;
        assert_eq!(schema_hash::parse_rkyv_version(single).unwrap(), "0.8.18");

        let disambiguated = r#"
[[package]]
name = "rkyv"
version = "0.7.45"

[[package]]
name = "rkyv"
version = "0.8.18"

[[package]]
name = "wprs"
version = "0.1.0"
dependencies = [
 "rkyv 0.8.18",
]
"#;
        assert_eq!(
            schema_hash::parse_rkyv_version(disambiguated).unwrap(),
            "0.8.18"
        );

        let source_qualified = r#"
[[package]]
name = "rkyv"
version = "0.7.45"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "rkyv"
version = "0.8.18"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "wprs"
version = "0.1.0"
dependencies = [
 "rkyv 0.8.18 (registry+https://github.com/rust-lang/crates.io-index)",
]
"#;
        assert_eq!(
            schema_hash::parse_rkyv_version(source_qualified).unwrap(),
            "0.8.18"
        );

        let multi_wprs_deps = r#"
[[package]]
name = "rkyv"
version = "0.7.45"

[[package]]
name = "rkyv"
version = "0.8.18"

[[package]]
name = "wprs"
version = "0.1.0"
dependencies = [
 "rkyv 0.7.45",
 "rkyv 0.8.18",
]
"#;
        assert!(schema_hash::parse_rkyv_version(multi_wprs_deps).is_err());

        let unmatched_dep = r#"
[[package]]
name = "rkyv"
version = "0.8.18"

[[package]]
name = "wprs"
version = "0.1.0"
dependencies = [
 "rkyv 0.9.0 (registry+https://github.com/rust-lang/crates.io-index)",
]
"#;
        assert!(schema_hash::parse_rkyv_version(unmatched_dep).is_err());

        let ambiguous = r#"
[[package]]
name = "rkyv"
version = "0.7.45"

[[package]]
name = "rkyv"
version = "0.8.18"
"#;
        assert!(schema_hash::parse_rkyv_version(ambiguous).is_err());

        let missing = r#"
[[package]]
name = "wprs"
version = "0.1.0"
"#;
        assert!(schema_hash::parse_rkyv_version(missing).is_err());

        let empty_ver = r#"
[[package]]
name = "rkyv"
version = ""
"#;
        assert!(schema_hash::parse_rkyv_version(empty_ver).is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn rkyv_semver_prefix_invariance_and_sensitivity() {
        let sources = &[("mod.rs", "#[derive(Archive)]\npub struct Ping(u64);\n")];
        let hash_for = |ver: &str| {
            schema_hash::compute_schema_from_sources(ver, sources)
                .unwrap_or_else(|err| panic!("version {ver:?} must hash cleanly: {err}"))
                .hash
        };

        assert_eq!(hash_for("0.8.18"), hash_for("0.8.19"));
        assert_eq!(hash_for("0.8.18"), hash_for("0.8"));
        assert_ne!(hash_for("0.8"), hash_for("0.9"));
        assert_eq!(hash_for("1.0.0"), hash_for("1.2.3"));
        assert_ne!(hash_for("1.0.0"), hash_for("2.0.0"));
        assert_ne!(hash_for("0.0.1"), hash_for("0.0.2"));
        assert!(schema_hash::compute_schema_from_sources("", sources).is_err());
        assert!(schema_hash::compute_schema_from_sources("0", sources).is_err());
        assert!(schema_hash::compute_schema_from_sources("invalid", sources).is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn live_serialization_tree_matches_build_env_and_selects_wire_items() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let first = schema_hash::compute_schema_for_manifest_dir(manifest_dir)
            .expect("live serialization schema hash must succeed");
        let second = schema_hash::compute_schema_for_manifest_dir(manifest_dir)
            .expect("second live serialization schema hash must succeed");

        assert_eq!(
            first, second,
            "schema hash computation must be deterministic"
        );
        assert_eq!(first.digest.hash.len(), 64);
        assert!(
            first
                .digest
                .hash
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "expected 64 lowercase hex chars, got {}",
            first.digest.hash
        );
        assert_eq!(
            first.digest.hash,
            env!("SERIALIZATION_TREE_HASH"),
            "build.rs SERIALIZATION_TREE_HASH must match live schema hash"
        );

        assert_eq!(
            first.watched_files,
            vec![
                "src/serialization/framing.rs",
                "src/serialization/geometry.rs",
                "src/serialization/mod.rs",
                "src/serialization/tuple.rs",
                "src/serialization/wayland.rs",
                "src/serialization/xdg_shell.rs",
            ]
        );

        let hashed_types: BTreeSet<&str> = first
            .digest
            .hashed_types
            .iter()
            .map(String::as_str)
            .collect();
        for expected_wire_type in [
            "mod.rs::ClientId",
            "mod.rs::Capabilities",
            "mod.rs::Request",
            "mod.rs::Event",
            "mod.rs::MessageType",
            "geometry.rs::Point",
            "geometry.rs::Size",
            "geometry.rs::Rectangle",
            "wayland.rs::BufferFormat",
            "wayland.rs::BufferMetadata",
            "wayland.rs::ClientSurface",
            "wayland.rs::SurfaceState",
            "xdg_shell.rs::XdgToplevelState",
        ] {
            assert!(
                hashed_types.contains(expected_wire_type),
                "wire type {expected_wire_type} missing from hashed set"
            );
        }

        for excluded_non_wire_type in ["mod.rs::Serializer", "mod.rs::SendType", "mod.rs::RecvType"]
        {
            assert!(
                !hashed_types.contains(excluded_non_wire_type),
                "non-wire type {excluded_non_wire_type} must NOT be hashed"
            );
        }

        let hashed_consts: BTreeSet<&str> = first
            .digest
            .hashed_consts
            .iter()
            .map(String::as_str)
            .collect();
        assert!(
            hashed_consts.contains("framing.rs::WIRE_FRAMING_VERSION"),
            "wire framing version constant framing.rs::WIRE_FRAMING_VERSION must be hashed"
        );
        assert!(
            !hashed_consts.contains("mod.rs::CHANNEL_SIZE"),
            "non-wire constant mod.rs::CHANNEL_SIZE must NOT be hashed"
        );
    }

    const BASE_MOD_RS: &str = r#"
use std::fmt;

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum Request {
    Ping(u64),
    Data(Vec<u8>),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum MessageType {
    Object = 0,
    RawBuffer = 1,
}

impl Framed for MessageType {
    fn framed_write(&self) -> u8 {
        *self as u8
    }
}

const CHANNEL_SIZE: usize = 1024;

pub struct Serializer {
    pending: usize,
}

impl Serializer {
    pub fn pending(&self) -> usize {
        self.pending
    }
}
"#;

    const BASE_FRAMING_RS: &str = r#"
use std::time::Duration;

pub const TILE_W: usize = 256;
pub const DEFAULT_JPEG_QUALITY: u8 = 90;
const MAX_COALESCED_TILE_BYTES: usize = 256 * 1024;

pub type WireSlotId = u32;

#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Eq, PartialEq)]
#[rkyv(bytecheck(verify))]
pub struct JpegQuality(u8);

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RawBufferHeader {
    pub slot: WireSlotId,
    pub rects: Vec<TileRect>,
}

pub struct ObjectCompressor {
    level: i32,
}

pub const LOCAL_TIMEOUT: Duration = Duration::from_secs(5);
"#;

    const BASE_HANDSHAKE_RS: &str = r#"
pub(crate) const HANDSHAKE_PROTOCOL_VERSION: u8 = 2;

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ClientHandshake {
    pub(crate) version: String,
}
"#;

    const BASE_SCHEMA_CONFIG: schema_hash::SchemaConfig<'static> = schema_hash::SchemaConfig {
        wire_root_types: &[
            "Request",
            "MessageType",
            "RawBufferHeader",
            "ClientHandshake",
        ],
        non_wire_consts: &[
            ("mod.rs", "CHANNEL_SIZE"),
            ("framing.rs", "MAX_COALESCED_TILE_BYTES"),
        ],
        require_all_entries_matched: true,
    };

    fn base_digest() -> schema_hash::SchemaDigest {
        schema_hash::compute_schema_from_sources_with_config(
            "0.8.18",
            &[
                ("mod.rs", BASE_MOD_RS),
                ("framing.rs", BASE_FRAMING_RS),
                ("handshake.rs", BASE_HANDSHAKE_RS),
            ],
            BASE_SCHEMA_CONFIG,
        )
        .expect("base synthetic schema must hash cleanly")
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Pure-safe syn AST parsing is slow under Miri.
    fn schema_config_validation_rejects_unmatched_entries() {
        let sources = &[
            ("mod.rs", BASE_MOD_RS),
            ("framing.rs", BASE_FRAMING_RS),
            ("handshake.rs", BASE_HANDSHAKE_RS),
        ];

        assert!(
            schema_hash::compute_schema_from_sources_with_config(
                "0.8.18",
                sources,
                schema_hash::SchemaConfig {
                    wire_root_types: &["Request", "StaleRootType"],
                    non_wire_consts: BASE_SCHEMA_CONFIG.non_wire_consts,
                    require_all_entries_matched: true,
                },
            )
            .is_err(),
            "unmatched WIRE_ROOT_TYPES entry must fail loudly"
        );

        assert!(
            schema_hash::compute_schema_from_sources_with_config(
                "0.8.18",
                sources,
                schema_hash::SchemaConfig {
                    wire_root_types: BASE_SCHEMA_CONFIG.wire_root_types,
                    non_wire_consts: &[
                        ("mod.rs", "CHANNEL_SIZE"),
                        ("mod.rs", "STALE_NON_WIRE_CONST"),
                    ],
                    require_all_entries_matched: true,
                },
            )
            .is_err(),
            "unmatched NON_WIRE_CONSTS entry must fail loudly"
        );

        let non_wire_assoc = &[(
            "mod.rs",
            "pub struct Internal;\nimpl Internal { pub const CAP: usize = 1; }\n#[derive(Archive)]\npub struct Wire(u8);\n",
        )];
        assert!(
            schema_hash::compute_schema_from_sources_with_config(
                "0.8.18",
                non_wire_assoc,
                schema_hash::SchemaConfig {
                    wire_root_types: &[],
                    non_wire_consts: &[("mod.rs", "Internal::CAP")],
                    require_all_entries_matched: true,
                },
            )
            .is_err(),
            "NON_WIRE_CONSTS entry targeting a non-wire type's associated const must fail loudly"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Pure-safe syn AST parsing is slow under Miri.
    fn schema_hash_invariance_ignores_non_wire_edits() {
        let baseline = base_digest();

        let heavily_edited_mod = r#"
//! Module doc comment that should not affect schema hash.
use std::collections::HashMap;
use std::fmt;

/// Reordered, reformatted, extra non-wire derives, visibility tweaks, and impls.
#[allow(dead_code)]
#[cfg_attr(test, rkyv(bytecheck(verify)))]
#[derive(Copy, Clone, Debug, EnumAsInner, TryFromPrimitive, IntoPrimitive, PartialEq, Eq)]
#[repr( u8 , )]
pub(crate) enum MessageType {
    /// First variant doc.
    #[default]
    Object = /* comment */ 0,
    // Line comment.
    RawBuffer = 1 ,
}

// Byte-preserving refactor of an `impl Framed` body must keep the hash stable.
impl Framed for MessageType {
    fn framed_write(&self) -> u8 {
        match self {
            Self::Object => 0,
            Self::RawBuffer => 1,
        }
    }
}

#[doc = "Explicit doc attribute."]
#[derive(Serialize, Deserialize, Archive, Clone, Debug, PartialEq, Eq, serde_derive::Serialize)]
pub enum Request {
    /// Doc on variant.
    Ping ( u64 ) ,
    Data ( Vec < u8 > ) ,
}

const CHANNEL_SIZE: usize = 999_999;
const _: () = assert!(1 + 1 == 2);

#[cfg_attr(test, derive(Archive))]
#[cfg_attr(test, repr(u8))]
pub struct Serializer {
    pending: usize,
    extra_runtime_field: String,
}

impl Serializer {
    pub fn pending(&self) -> usize {
        self.pending + 42
    }

    pub fn new_helper() -> Self {
        Self {
            pending: 0,
            extra_runtime_field: String::new(),
        }
    }
}

fn free_helper_fn(x: u32) -> u32 {
    x.wrapping_add(1)
}

#[cfg(test)]
mod tests {
    #[derive(Archive)]
    struct TestOnlyArchived {
        secret: u128,
    }

    pub const TEST_ONLY_CONST: u32 = 12345;
}

#[cfg(all(test, unix))]
#[derive(Archive)]
pub struct AllTestOnly(u64);
"#;

        let heavily_edited_framing = r#"
use std::time::Duration;

/// Docs and formatting changes on wire types + modified non-wire structs/consts.
pub const DEFAULT_JPEG_QUALITY: u8 = 75;
const MAX_COALESCED_TILE_BYTES: usize = 4 * 1024 * 1024;
pub const LOCAL_TIMEOUT: Duration = Duration::from_secs(99);
pub const TILE_W: usize = /* width */ 256;

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RawBufferHeader {
    #[allow(clippy::all)]
    slot: WireSlotId,
    /// Trailing comma and spacing differences.
    pub(crate) rects: Vec < TileRect > ,
    #[cfg(test)]
    pub test_only_field: bool,
}

pub type WireSlotId = u32;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct TileRect {
    x: u32,
    y: u32,
}

#[rkyv( bytecheck ( verify , ) , )]
#[derive(PartialEq, Eq, Clone, Copy, Debug, Serialize, Deserialize, rkyv::Archive)]
pub struct JpegQuality ( #[cfg(test)] u32 , u8 ) ;

pub struct ObjectCompressor {
    level: i64,
    scratch: Vec<u8>,
}
"#;

        let edited = schema_hash::compute_schema_from_sources_with_config(
            "0.8.18",
            &[
                ("handshake.rs", BASE_HANDSHAKE_RS),
                ("framing.rs", heavily_edited_framing),
                ("mod.rs", heavily_edited_mod),
                (
                    "test_helper.rs",
                    "#![cfg(test)]\n#[derive(Archive)]\npub struct FileCfgTest(u32);\n",
                ),
            ],
            BASE_SCHEMA_CONFIG,
        )
        .expect("edited synthetic schema must hash cleanly");

        assert_eq!(
            baseline.hash, edited.hash,
            "non-wire edits must leave schema hash completely unchanged"
        );
        assert_eq!(baseline.hashed_types, edited.hashed_types);
        assert_eq!(baseline.hashed_consts, edited.hashed_consts);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Pure-safe syn AST parsing is slow under Miri.
    fn schema_hash_sensitivity_detects_every_wire_change() {
        let baseline = base_digest();

        let assert_changes =
            |label: &str, rkyv_ver: &str, mod_rs: &str, framing_rs: &str, hs_rs: &str| {
                let mutated = schema_hash::compute_schema_from_sources_with_config(
                    rkyv_ver,
                    &[
                        ("mod.rs", mod_rs),
                        ("framing.rs", framing_rs),
                        ("handshake.rs", hs_rs),
                    ],
                    BASE_SCHEMA_CONFIG,
                )
                .unwrap_or_else(|err| panic!("mutation {label:?} failed to parse: {err}"));
                assert_ne!(
                    mutated.hash, baseline.hash,
                    "wire mutation {label:?} MUST change schema hash"
                );
            };

        // 1. rkyv breaking minor bump (0.8 -> 0.9).
        assert_changes(
            "rkyv minor version bump",
            "0.9.0",
            BASE_MOD_RS,
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 2. Adding a field to a wire struct.
        assert_changes(
            "add struct field",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("pub y: u32,", "pub y: u32, pub w: u32,"),
            BASE_HANDSHAKE_RS,
        );

        // 3. Removing a field from a wire struct.
        assert_changes(
            "remove struct field",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("pub y: u32,", ""),
            BASE_HANDSHAKE_RS,
        );

        // 4. Reordering struct fields.
        assert_changes(
            "reorder struct fields",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace(
                "pub x: u32,\n    pub y: u32,",
                "pub y: u32,\n    pub x: u32,",
            ),
            BASE_HANDSHAKE_RS,
        );

        // 5. Changing a field type.
        assert_changes(
            "change field type",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("pub x: u32,", "pub x: u64,"),
            BASE_HANDSHAKE_RS,
        );

        // 6. Changing a reachable type alias.
        assert_changes(
            "change type alias",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("pub type WireSlotId = u32;", "pub type WireSlotId = u64;"),
            BASE_HANDSHAKE_RS,
        );

        // 7. Adding an enum variant.
        assert_changes(
            "add enum variant",
            "0.8.18",
            &BASE_MOD_RS.replace("Data(Vec<u8>),", "Data(Vec<u8>), Reset,"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 8. Reordering enum variants.
        assert_changes(
            "reorder enum variants",
            "0.8.18",
            &BASE_MOD_RS.replace(
                "Ping(u64),\n    Data(Vec<u8>),",
                "Data(Vec<u8>),\n    Ping(u64),",
            ),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 9. Changing an explicit enum discriminant.
        assert_changes(
            "change enum discriminant",
            "0.8.18",
            &BASE_MOD_RS.replace("RawBuffer = 1,", "RawBuffer = 2,"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 10. Changing #[repr(...)].
        assert_changes(
            "change #[repr]",
            "0.8.18",
            &BASE_MOD_RS.replace("#[repr(u8)]", "#[repr(u16)]"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 11. Changing #[rkyv(...)].
        assert_changes(
            "change #[rkyv]",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("#[rkyv(bytecheck(verify))]", "#[rkyv(compare(PartialEq))]"),
            BASE_HANDSHAKE_RS,
        );

        // 12. Changing a wire constant in handshake.rs.
        assert_changes(
            "change handshake protocol version const",
            "0.8.18",
            BASE_MOD_RS,
            BASE_FRAMING_RS,
            &BASE_HANDSHAKE_RS.replace("= 2;", "= 3;"),
        );

        // 13. Changing a wire constant in framing.rs.
        assert_changes(
            "change TILE_W const",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("TILE_W: usize = 256;", "TILE_W: usize = 128;"),
            BASE_HANDSHAKE_RS,
        );

        // 14. Adding a new Archive type.
        assert_changes(
            "add new Archive type",
            "0.8.18",
            &format!("{BASE_MOD_RS}\n#[derive(Archive)]\npub struct ExtraMsg(u32);\n"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 15. Adding a new hand-framed type implementing `Framed`.
        assert_changes(
            "add new Framed type",
            "0.8.18",
            BASE_MOD_RS,
            &format!(
                "{BASE_FRAMING_RS}\npub struct CustomWire {{ pub tag: u8 }}\nimpl Framed for CustomWire {{}}\n"
            ),
            BASE_HANDSHAKE_RS,
        );

        // 16. Adding a non-test #[cfg(...)] on a wire field.
        assert_changes(
            "add non-test cfg on field",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace("pub x: u32,", "#[cfg(target_os = \"linux\")] pub x: u32,"),
            BASE_HANDSHAKE_RS,
        );

        // 17. Changing #[num_enum(...)] and #[catch_all] on a wire enum.
        assert_changes(
            "add num_enum attribute",
            "0.8.18",
            &BASE_MOD_RS.replace("Object = 0,", "#[num_enum(default)] Object = 0,"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );
        assert_changes(
            "add catch_all attribute",
            "0.8.18",
            &BASE_MOD_RS.replace("RawBuffer = 1,", "#[catch_all] RawBuffer = 1,"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );

        // 18. Non-test #[cfg_attr(...)] carrying derive(Archive), repr, rkyv, cfg,
        // and nested cfg_attr.
        assert_changes(
            "non-test cfg_attr derive(Archive)",
            "0.8.18",
            &format!(
                "{BASE_MOD_RS}\n#[cfg_attr(unix, derive(Archive))]\npub struct CondWire(u32);\n"
            ),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );
        assert_changes(
            "non-test cfg_attr repr",
            "0.8.18",
            &format!("{BASE_MOD_RS}\n#[cfg_attr(unix, repr(u8))]\npub enum CondRepr {{ A = 0 }}\n"),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );
        assert_changes(
            "non-test cfg_attr rkyv",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace(
                "#[rkyv(bytecheck(verify))]",
                "#[rkyv(bytecheck(verify))]\n#[cfg_attr(unix, rkyv(compare(PartialEq)))]",
            ),
            BASE_HANDSHAKE_RS,
        );
        assert_changes(
            "nested cfg_attr derive(Archive)",
            "0.8.18",
            &format!(
                "{BASE_MOD_RS}\n#[cfg_attr(unix, cfg_attr(feature = \"wire\", derive(Archive)))]\npub struct NestedCondWire(u32);\n"
            ),
            BASE_FRAMING_RS,
            BASE_HANDSHAKE_RS,
        );
        assert_changes(
            "cfg inside cfg_attr on wire field",
            "0.8.18",
            BASE_MOD_RS,
            &BASE_FRAMING_RS.replace(
                "pub x: u32,",
                "#[cfg_attr(unix, cfg(feature = \"a\"))] pub x: u32,",
            ),
            BASE_HANDSHAKE_RS,
        );

        // 19. File-level #![cfg(...)] and inline mod #[cfg(...)].
        let file_cfg_linux = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[(
                "mod.rs",
                &format!("#![cfg(target_os = \"linux\")]\n{BASE_MOD_RS}"),
            )],
        )
        .unwrap();
        let file_cfg_macos = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[(
                "mod.rs",
                &format!("#![cfg(target_os = \"macos\")]\n{BASE_MOD_RS}"),
            )],
        )
        .unwrap();
        assert_ne!(
            file_cfg_linux.hash, file_cfg_macos.hash,
            "file-level #![cfg(...)] change MUST change schema hash"
        );

        let mod_cfg_linux = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[(
                "mod.rs",
                "#[cfg(target_os = \"linux\")]\nmod inner {\n#[derive(Archive)]\npub struct S(u8);\n}\n",
            )],
        )
        .unwrap();
        let mod_cfg_macos = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[(
                "mod.rs",
                "#[cfg(target_os = \"macos\")]\nmod inner {\n#[derive(Archive)]\npub struct S(u8);\n}\n",
            )],
        )
        .unwrap();
        assert_ne!(
            mod_cfg_linux.hash, mod_cfg_macos.hash,
            "inline mod #[cfg(...)] change MUST change schema hash"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn wire_impl_seeding_handles_polarity_archive_archive_with_and_compound_self_ty() {
        let digest = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[
                (
                    "mod.rs",
                    r#"
pub struct ManualArchive(pub u32);
pub struct CustomAdapter;
pub struct ArchiveWithTarget(pub u16);
pub struct PairA(pub u8);
pub struct PairB(pub u8);
pub struct GenericWire<T>(pub T);
pub struct VecElem(pub u32);
pub struct NegFramed(pub u8);
pub struct NegArchive(pub u8);
pub struct NegAdapter;
pub struct NegTarget(pub u8);
pub struct NonWire(pub u8);

impl rkyv::Archive for ManualArchive {}
impl rkyv::with::ArchiveWith<ArchiveWithTarget> for CustomAdapter {}
impl Framed for (PairA, PairB) {}
impl<T> Framed for GenericWire<T> {}
impl Framed for Vec<VecElem> {}
impl framing::Framed for framing::QualWire {}

impl !Framed for NegFramed {}
impl !Archive for NegArchive {}
impl !ArchiveWith<NegTarget> for NegAdapter {}
impl Clone for NonWire {}
"#,
                ),
                ("framing.rs", "pub struct QualWire(pub u64);\n"),
            ],
        )
        .unwrap();

        let types: BTreeSet<&str> = digest.hashed_types.iter().map(String::as_str).collect();
        for expected in [
            "framing.rs::QualWire",
            "mod.rs::ManualArchive",
            "mod.rs::CustomAdapter",
            "mod.rs::ArchiveWithTarget",
            "mod.rs::PairA",
            "mod.rs::PairB",
            "mod.rs::GenericWire",
            "mod.rs::VecElem",
        ] {
            assert!(
                types.contains(expected),
                "expected wire impl seed {expected} in {types:?}"
            );
        }
        for excluded in [
            "mod.rs::NegFramed",
            "mod.rs::NegArchive",
            "mod.rs::NegAdapter",
            "mod.rs::NegTarget",
            "mod.rs::NonWire",
        ] {
            assert!(
                !types.contains(excluded),
                "negative or non-wire impl {excluded} must NOT be seeded: {types:?}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn duplicate_cfg_items_are_declaration_order_invariant() {
        let first = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[
                (
                    "mod.rs",
                    r#"
#[cfg(target_os = "linux")]
pub struct PlatformMsg(u32);

#[cfg(target_os = "macos")]
pub struct PlatformMsg(u64);

#[cfg(target_os = "linux")]
pub const PLATFORM_TAG: u8 = 1;

#[cfg(target_os = "macos")]
pub const PLATFORM_TAG: u8 = 2;
"#,
                ),
                (
                    "wayland.rs",
                    "#[derive(Archive)]\npub struct Consumer(pub PlatformMsg);\n",
                ),
            ],
        )
        .unwrap();
        let swapped = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[
                (
                    "mod.rs",
                    r#"
#[cfg(target_os = "macos")]
pub struct PlatformMsg(u64);

#[cfg(target_os = "linux")]
pub struct PlatformMsg(u32);

#[cfg(target_os = "macos")]
pub const PLATFORM_TAG: u8 = 2;

#[cfg(target_os = "linux")]
pub const PLATFORM_TAG: u8 = 1;
"#,
                ),
                (
                    "wayland.rs",
                    "#[derive(Archive)]\npub struct Consumer(pub PlatformMsg);\n",
                ),
            ],
        )
        .unwrap();
        assert_eq!(first, swapped);
        assert_eq!(
            first
                .hashed_types
                .iter()
                .filter(|t| t.as_str() == "mod.rs::PlatformMsg")
                .count(),
            2,
            "cross-module ref to same-module #[cfg] duplicate must include both variants"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn transitive_type_refs_handle_rkyv_attrs_and_generic_param_shadowing() {
        let digest = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[
                (
                    "mod.rs",
                    r#"
pub struct ShadowedParam(pub u16);
pub struct LocalWith(pub u8);
pub struct LocalAs(pub u8);
pub struct LocalNiche(pub u8);
pub struct LocalRemote(pub u8);
pub struct CondWith(pub u8);
pub struct BoundsWith(pub u8);
pub struct FlagWith(pub u8);

#[derive(Archive)]
#[rkyv(as = LocalAs, compare(PartialEq), omit_bounds)]
pub struct Wrapper<ShadowedParam, T> {
    pub raw: ShadowedParam,
    pub mode: framing::WireMode,
    #[cfg_attr(unix, rkyv(with = CondWith))]
    pub cond_field: u32,
    #[rkyv(serialize_bounds(__S: Writer), with = BoundsWith)]
    pub bounds_with_field: u32,
    #[rkyv(omit_bounds, with = FlagWith)]
    pub flag_with_field: u32,
    pub marker: T,
}

#[derive(Archive)]
#[rkyv(remote = LocalRemote, archived = ArchivedRemoteWrapper, resolver = RemoteWrapperResolver)]
pub struct RemoteWrapper {
    #[rkyv(getter = get_val, with = LocalWith, niche = LocalNiche)]
    pub with_field: u32,
}

#[derive(Archive)]
pub enum VariantAttr {
    A(#[rkyv(with = framing::VariantWith)] u32),
}
"#,
                ),
                (
                    "framing.rs",
                    r#"
pub struct WireMode(pub u8);
pub struct VariantWith(pub u8);
"#,
                ),
            ],
        )
        .unwrap();

        let types: BTreeSet<&str> = digest.hashed_types.iter().map(String::as_str).collect();
        for expected in [
            "framing.rs::WireMode",
            "framing.rs::VariantWith",
            "mod.rs::LocalWith",
            "mod.rs::LocalAs",
            "mod.rs::LocalNiche",
            "mod.rs::LocalRemote",
            "mod.rs::CondWith",
            "mod.rs::BoundsWith",
            "mod.rs::FlagWith",
            "mod.rs::Wrapper",
            "mod.rs::RemoteWrapper",
            "mod.rs::VariantAttr",
        ] {
            assert!(
                types.contains(expected),
                "expected transitive wire type {expected} in {types:?}"
            );
        }
        assert!(
            !types.contains("mod.rs::ShadowedParam"),
            "generic param must not pull in shadowing local mod.rs::ShadowedParam: {types:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn unsupported_wire_constructs_and_cross_module_ambiguity_fail_loudly() {
        // Non-test `union` fails loudly; `#[cfg(test)] union` is ignored.
        assert!(
            schema_hash::compute_schema_from_sources(
                "0.8.18",
                &[("mod.rs", "#[repr(C)]\npub union WireUnion { pub a: u32 }\n")],
            )
            .is_err()
        );
        assert!(
            schema_hash::compute_schema_from_sources(
                "0.8.18",
                &[(
                    "mod.rs",
                    "#[cfg(test)]\npub union TestOnlyUnion { pub a: u32 }\n#[derive(Archive)]\npub struct OkWire(u32);\n"
                )],
            )
            .is_ok()
        );

        // Cross-module ambiguous wire reference fails loudly; unreferenced non-wire
        // cross-module duplicates are allowed.
        assert!(
            schema_hash::compute_schema_from_sources(
                "0.8.18",
                &[
                    ("mod.rs", "pub struct Dup(u8);\n#[derive(Archive)]\npub struct Root(pub framing::Dup);\n"),
                    ("framing.rs", "pub struct Dup(u16);\n"),
                ],
            )
            .is_err()
        );
        assert!(
            schema_hash::compute_schema_from_sources(
                "0.8.18",
                &[
                    (
                        "mod.rs",
                        "struct NonWireDup;\n#[derive(Archive)]\npub struct Root(u8);\n"
                    ),
                    ("framing.rs", "struct NonWireDup;\n"),
                ],
            )
            .is_ok()
        );

        // Unsupported wire-type syntax fails post-BFS on wire types, while non-wire
        // types with `where`, `dyn`, or generic impl associated consts stay allowed.
        for (label, src) in [
            (
                "where clause on wire type",
                "#[derive(Archive)]\npub struct Bad<T>(T) where T: Copy;\n",
            ),
            (
                "generic bound on wire type",
                "#[derive(Archive)]\npub struct Bad<T: Copy>(T);\n",
            ),
            (
                "qself on wire type",
                "#[derive(Archive)]\npub struct Bad(<u32 as Trait>::Assoc);\n",
            ),
            (
                "shorthand assoc on wire type",
                "#[derive(Archive)]\npub struct Bad<T>(T::Assoc);\n",
            ),
            (
                "dyn Trait on wire type",
                "#[derive(Archive)]\npub struct Bad(Box<dyn Send>);\n",
            ),
            (
                "fn pointer on wire type",
                "#[derive(Archive)]\npub struct Bad(fn(u32));\n",
            ),
            (
                "raw pointer on wire type",
                "#[derive(Archive)]\npub struct Bad(*const u8);\n",
            ),
            (
                "specialized inherent impl const on wire type",
                "#[derive(Archive)]\npub struct Packet<T>(T);\nimpl Packet<u32> { pub const TAG: u8 = 1; }\n",
            ),
            (
                "generic inherent impl const on wire type",
                "#[derive(Archive)]\npub struct Packet<T>(T);\nimpl<T> Packet<T> { pub const TAG: u8 = 1; }\n",
            ),
        ] {
            assert!(
                schema_hash::compute_schema_from_sources("0.8.18", &[("mod.rs", src)]).is_err(),
                "{label} must fail loudly"
            );
        }

        let non_wire_complex = r#"
pub struct Serializer<T>(T) where T: Send;
impl<T> Serializer<T> where T: Send {
    pub const INTERNAL_CAP: usize = 64;
}
pub struct CloseHandle(Box<dyn Fn() + Send>);
#[derive(Archive)]
pub struct PlainWire(u32);
"#;
        let ok =
            schema_hash::compute_schema_from_sources("0.8.18", &[("mod.rs", non_wire_complex)])
                .expect("non-wire types with where/dyn/generic impl consts must not error");
        assert_eq!(ok.hashed_types, vec!["mod.rs::PlainWire"]);
        assert!(ok.hashed_consts.is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn inherent_associated_consts_hash_wire_types_and_skip_non_wire() {
        let base_mod = r#"
use std::time::Duration;

#[derive(Archive)]
pub struct HostProtocolCaps(u32);

impl HostProtocolCaps {
    pub const EMPTY: Self = Self(0);
    pub const POINTER_WARP: Self = Self(1 << 0);
    pub const ALL: Self = Self(Self::POINTER_WARP.0);
    pub const IGNORED_FLAG: u32 = 1 << 7;
    pub const DEFAULT: Self = Self(0);
    pub const DEFAULT_FLAGS: u32 = 0;
    pub const TIMEOUT: Duration = Duration::from_secs(1);
    const _: () = assert!(true);
    #[cfg(test)]
    pub const TEST_BIT: Self = Self(1 << 31);
}

#[cfg(target_os = "linux")]
impl HostProtocolCaps {
    pub const OS_BIT: Self = Self(1 << 8);
}

#[cfg(target_os = "macos")]
impl HostProtocolCaps {
    pub const OS_BIT: Self = Self(1 << 9);
}

#[cfg(test)]
impl HostProtocolCaps {
    pub const TEST_IMPL_BIT: Self = Self(1 << 30);
}

pub struct TileCacheConfig {
    pub l2_budget_bytes: u32,
}

impl TileCacheConfig {
    pub const WIRE_LEN: usize = 8;
    pub const DEFAULT: Self = Self { l2_budget_bytes: 64 };
}

pub struct RawBufferHeader {
    pub cache: TileCacheConfig,
}

pub struct Serializer {
    pending: usize,
}

impl Serializer {
    pub const INTERNAL_CAP: usize = 64;
}
"#;

        let config = schema_hash::SchemaConfig {
            wire_root_types: &["RawBufferHeader"],
            non_wire_consts: &[("mod.rs", "HostProtocolCaps::IGNORED_FLAG")],
            require_all_entries_matched: true,
        };

        let baseline = schema_hash::compute_schema_from_sources_with_config(
            "0.8.18",
            &[("mod.rs", base_mod)],
            config,
        )
        .unwrap();

        let consts: BTreeSet<&str> = baseline.hashed_consts.iter().map(String::as_str).collect();
        for expected in [
            "mod.rs::HostProtocolCaps::EMPTY",
            "mod.rs::HostProtocolCaps::POINTER_WARP",
            "mod.rs::HostProtocolCaps::ALL",
            "mod.rs::HostProtocolCaps::OS_BIT",
            "mod.rs::TileCacheConfig::WIRE_LEN",
        ] {
            assert!(
                consts.contains(expected),
                "expected wire associated const {expected} in {consts:?}"
            );
        }
        for excluded in [
            "mod.rs::HostProtocolCaps::IGNORED_FLAG",
            "mod.rs::HostProtocolCaps::DEFAULT",
            "mod.rs::HostProtocolCaps::DEFAULT_FLAGS",
            "mod.rs::HostProtocolCaps::TIMEOUT",
            "mod.rs::HostProtocolCaps::_",
            "mod.rs::HostProtocolCaps::TEST_BIT",
            "mod.rs::HostProtocolCaps::TEST_IMPL_BIT",
            "mod.rs::TileCacheConfig::DEFAULT",
            "mod.rs::Serializer::INTERNAL_CAP",
        ] {
            assert!(
                !consts.contains(excluded),
                "non-wire or excluded associated const {excluded} must NOT be hashed: {consts:?}"
            );
        }

        // Sensitivity: mutating wire associated consts or their impl cfg changes the hash.
        for (label, mod_src) in [
            ("bitmask flag value", base_mod.replace("1 << 0", "1 << 5")),
            (
                "transitive wire type WIRE_LEN",
                base_mod.replace("WIRE_LEN: usize = 8;", "WIRE_LEN: usize = 12;"),
            ),
            (
                "impl cfg attr",
                base_mod.replace(
                    "#[cfg(target_os = \"linux\")]",
                    "#[cfg(target_os = \"freebsd\")]",
                ),
            ),
        ] {
            let mutated = schema_hash::compute_schema_from_sources_with_config(
                "0.8.18",
                &[("mod.rs", &mod_src)],
                config,
            )
            .unwrap();
            assert_ne!(
                baseline.hash, mutated.hash,
                "mutation {label:?} MUST change schema hash"
            );
        }

        // Invariance: mutating excluded/non-wire associated consts and swapping cfg impl order.
        let edited_mod = base_mod
            .replace("IGNORED_FLAG: u32 = 1 << 7;", "IGNORED_FLAG: u32 = 1 << 6;")
            .replace(
                "pub const DEFAULT: Self = Self(0);",
                "pub const DEFAULT: Self = Self(99);",
            )
            .replace(
                "pub const DEFAULT_FLAGS: u32 = 0;",
                "pub const DEFAULT_FLAGS: u32 = 7;",
            )
            .replace("Duration::from_secs(1)", "Duration::from_secs(99)")
            .replace("assert!(true)", "assert!(1 + 1 == 2)")
            .replace("1 << 31", "1 << 29")
            .replace("1 << 30", "1 << 28")
            .replace("l2_budget_bytes: 64", "l2_budget_bytes: 128")
            .replace("INTERNAL_CAP: usize = 64;", "INTERNAL_CAP: usize = 999;")
            .replace(
                "#[cfg(target_os = \"linux\")]\nimpl HostProtocolCaps {\n    pub const OS_BIT: Self = Self(1 << 8);\n}\n\n#[cfg(target_os = \"macos\")]\nimpl HostProtocolCaps {\n    pub const OS_BIT: Self = Self(1 << 9);\n}",
                "#[cfg(target_os = \"macos\")]\nimpl HostProtocolCaps {\n    pub const OS_BIT: Self = Self(1 << 9);\n}\n\n#[cfg(target_os = \"linux\")]\nimpl HostProtocolCaps {\n    pub const OS_BIT: Self = Self(1 << 8);\n}",
            );
        let invariant = schema_hash::compute_schema_from_sources_with_config(
            "0.8.18",
            &[("mod.rs", &edited_mod)],
            config,
        )
        .unwrap();
        assert_eq!(
            baseline, invariant,
            "excluded/non-wire associated const edits and cfg impl order must be hash-invariant"
        );
    }

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let unique = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!("{prefix}_{}_{unique}", process::id()));
            if root.exists() {
                fs::remove_dir_all(&root).unwrap();
            }
            fs::create_dir_all(&root).unwrap();
            Self(root)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_walker_skips_test_files_and_test_dirs() {
        let guard = TempDirGuard::new("wprs_schema_hash_walk");
        let root = guard.path();
        let ser_dir = root.join("src/serialization");
        fs::create_dir_all(ser_dir.join("tests")).unwrap();
        fs::write(
            root.join("Cargo.lock"),
            "[[package]]\nname = \"rkyv\"\nversion = \"0.8.18\"\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join("mod.rs"),
            "#[derive(Archive)]\npub struct Req { pub id: u32 }\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join("tests.rs"),
            "#[derive(Archive)]\npub struct IgnoredTestMod { pub v: u32 }\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join("framing_tests.rs"),
            "#[derive(Archive)]\npub struct IgnoredFramingTests { pub v: u32 }\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join("tests/sub.rs"),
            "#[derive(Archive)]\npub struct IgnoredTestDir { pub v: u32 }\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join(".hidden.rs"),
            "#[derive(Archive)]\npub struct IgnoredHiddenFile { pub v: u32 }\n",
        )
        .unwrap();

        #[cfg(unix)]
        // Dangling hidden editor lockfile (e.g., Emacs `.#framing.rs`) must be skipped before stat.
        std::os::unix::fs::symlink("user@host.1234:1700000000", ser_dir.join(".#framing.rs"))
            .unwrap();

        let empty_cfg = schema_hash::SchemaConfig {
            wire_root_types: &[],
            non_wire_consts: &[],
            require_all_entries_matched: true,
        };

        let before =
            schema_hash::compute_schema_for_manifest_dir_with_config(root, empty_cfg).unwrap();
        assert_eq!(before.watched_files, vec!["src/serialization/mod.rs"]);
        assert_eq!(before.digest.hashed_types, vec!["mod.rs::Req"]);

        // Editing test files MUST NOT alter the computed schema hash.
        fs::write(
            ser_dir.join("tests.rs"),
            "#[derive(Archive)]\npub struct MutatedTestMod { pub v: u64, pub z: bool }\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join("framing_tests.rs"),
            "pub const CHANGED_TEST_CONST: u32 = 999;\n",
        )
        .unwrap();
        fs::write(ser_dir.join("tests/sub.rs"), "pub struct Changed;\n").unwrap();

        let after =
            schema_hash::compute_schema_for_manifest_dir_with_config(root, empty_cfg).unwrap();
        assert_eq!(before, after);

        // Dangling `tests` symlink is skipped before metadata lookup.
        #[cfg(unix)]
        {
            fs::remove_dir_all(ser_dir.join("tests")).unwrap();
            std::os::unix::fs::symlink(root.join("nonexistent_tests"), ser_dir.join("tests"))
                .unwrap();
            let with_dangling_tests =
                schema_hash::compute_schema_for_manifest_dir_with_config(root, empty_cfg).unwrap();
            assert_eq!(before, with_dangling_tests);
        }

        // Unexpected non-`tests` subdirectories fail loudly.
        fs::create_dir_all(ser_dir.join("sub")).unwrap();
        assert!(
            schema_hash::compute_schema_for_manifest_dir_with_config(root, empty_cfg).is_err(),
            "unexpected subdirectory under src/serialization must fail loudly"
        );
    }
}
