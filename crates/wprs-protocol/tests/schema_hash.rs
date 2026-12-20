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

    use wprs_protocol::serialization::DisconnectReason;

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
                "../../Cargo.lock",
                "../speshka/src/format.rs",
                "src/serialization/framing.rs",
                "src/serialization/geometry.rs",
                "src/serialization/handshake.rs",
                "src/serialization/mod.rs",
                "src/serialization/tablet.rs",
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
            "mod.rs::LogTarget",
            "mod.rs::OpenUrlRequest",
            "mod.rs::OpenUrlResult",
            "mod.rs::Request",
            "mod.rs::Event",
            "mod.rs::MessageType",
            "speshka/format.rs::JpegQuality",
            "speshka/format.rs::JpegSubsamp",
            "speshka/format.rs::CompressionMode",
            "speshka/format.rs::TileCacheConfig",
            "speshka/format.rs::CacheHitRegion",
            "speshka/format.rs::CachePut",
            "speshka/format.rs::CacheHitRef",
            "speshka/format.rs::CompressionTag",
            "speshka/format.rs::TileRect",
            "speshka/format.rs::CopyRect",
            "speshka/format.rs::FrameHeaderPrefix",
            "speshka/format.rs::RawBufferHeader",
            "speshka/format.rs::EncodedBytes",
            "speshka/format.rs::AlphaChannelTag",
            "speshka/format.rs::AlphaChannel",
            "speshka/format.rs::LeafPayload",
            "speshka/format.rs::SubTile",
            "speshka/format.rs::TilePayload",
            "speshka/format.rs::PayloadTag",
            "speshka/format.rs::CompressedTile",
            "speshka/format.rs::TileStreamMarker",
            "speshka/format.rs::CompressedTileStream",
            "speshka/format.rs::BufferFormat",
            "speshka/format.rs::BufferMetadata",
            "framing.rs::JpegQualityRemote",
            "framing.rs::CompressionModeRemote",
            "framing.rs::TileCacheConfigRemote",
            "framing.rs::BufferFormatRemote",
            "framing.rs::BufferMetadataRemote",
            "framing.rs::VideoFrame",
            "handshake.rs::HandshakeStatus",
            "handshake.rs::ClientHandshake",
            "handshake.rs::ServerHandshake",
            "handshake.rs::TileCacheResumeToken",
            "geometry.rs::Point",
            "geometry.rs::Size",
            "geometry.rs::Rectangle",
            "wayland.rs::VideoCodec",
            "wayland.rs::VideoColorSpace",
            "wayland.rs::ClientSurface",
            "wayland.rs::RegionRect",
            "wayland.rs::SurfaceState",
            "wayland.rs::FileDropMimeKind",
            "wayland.rs::FileDropMessage",
            "tablet.rs::TabletEvent",
            "tablet.rs::TabletRequest",
            "xdg_shell.rs::XdgToplevelState",
        ] {
            assert!(
                hashed_types.contains(expected_wire_type),
                "wire type {expected_wire_type} missing from hashed set"
            );
        }

        for excluded_non_wire_type in [
            "mod.rs::Serializer",
            "mod.rs::SerializerWriter",
            "mod.rs::SendType",
            "mod.rs::RecvType",
            "mod.rs::OutboundPriority",
            "mod.rs::CoalesceOutcome",
            "mod.rs::PrioritySender",
            "mod.rs::PriorityReceiver",
            "mod.rs::ConnectionSlot",
            "framing.rs::ObjectCompressor",
            "framing.rs::ObjectDecompressor",
            "framing.rs::InvalidJpegQualityError",
            "framing.rs::PendingVideoFrame",
            "speshka/format.rs::RowBand",
            "speshka/format.rs::CompressedTiles",
            "speshka/format.rs::StreamingCompressedTiles",
            "speshka/format.rs::TileInterleaveAction",
            "speshka/format.rs::TilePaceOutcome",
            "speshka/format.rs::TileStreamWriteOutcome",
            "speshka/format.rs::TileStreamReadOutcome",
            "handshake.rs::ServerOptions",
            "handshake.rs::ClientAttachInfo",
            "handshake.rs::ClientConnectOptions",
            "handshake.rs::DisconnectReason",
            "handshake.rs::HandshakeDecision",
            "wayland.rs::IdleNotifyKey",
        ] {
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
        for expected_wire_const in [
            "mod.rs::MAX_LOOPBACK_CHUNK_BYTES",
            "handshake.rs::HANDSHAKE_MAGIC",
            "handshake.rs::HANDSHAKE_PROTOCOL_VERSION",
            "handshake.rs::HANDSHAKE_FLAG_FORCE",
            "handshake.rs::HANDSHAKE_FLAG_LOCAL_SHM",
            "handshake.rs::HANDSHAKE_FLAG_VIDEO_ONLY",
            "handshake.rs::HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE",
            "handshake.rs::TILE_CACHE_RESUME_TOKEN_LEN",
            "handshake.rs::MAX_HANDSHAKE_VERSION_BYTES",
            "speshka/format.rs::MIN_JPEG_QUALITY",
            "speshka/format.rs::MAX_JPEG_QUALITY",
            "speshka/format.rs::TILE_W",
            "speshka/format.rs::TILE_H",
            "speshka/format.rs::SUBTILE_W",
            "speshka/format.rs::SUBTILE_H",
            "speshka/format.rs::MAX_COPY_RECTS",
            "speshka/format.rs::RAW_BUFFER_HEADER_LEN",
            "speshka/format.rs::L2_SLOT_OVERHEAD_BYTES",
            "framing.rs::VIDEO_FRAME_HEADER_LEN",
            "framing.rs::MAX_RAW_OBJECT_BYTES",
            "wayland.rs::FRACTIONAL_SCALE_DENOMINATOR",
            "tablet.rs::MAX_TABLET_PAD_GROUPS",
        ] {
            assert!(
                hashed_consts.contains(expected_wire_const),
                "wire constant {expected_wire_const} missing from hashed set"
            );
        }

        for excluded_non_wire_const in [
            "mod.rs::CHANNEL_SIZE",
            "mod.rs::MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER",
            "mod.rs::MAX_RETAINED_SERIALIZE_BUF_BYTES",
            "mod.rs::MAX_BATCHED_OBJECT_BYTES",
            "mod.rs::OBJECT_FRAME_OVERHEAD_BYTES",
            "speshka/format.rs::DEFAULT_JPEG_QUALITY",
            "speshka/format.rs::DEFAULT_TILE_CACHE_L1_MIB",
            "speshka/format.rs::MAX_TILE_CACHE_L1_MIB",
            "speshka/format.rs::MAX_COALESCED_TILE_BYTES",
            "handshake.rs::SERVER_HANDSHAKE_READ_TIMEOUT",
            "handshake.rs::CLIENT_HANDSHAKE_TIMEOUT",
            "handshake.rs::MAX_CONCURRENT_HANDSHAKES",
            "wayland.rs::DEFAULT_TOPLEVEL_ICON_SIZES",
            "wayland.rs::MAX_PENDING_ACTIVATION_TOKENS",
        ] {
            assert!(
                !hashed_consts.contains(excluded_non_wire_const),
                "non-wire constant {excluded_non_wire_const} must NOT be hashed"
            );
        }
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

    fn base_digest() -> schema_hash::SchemaDigest {
        schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[
                ("mod.rs", BASE_MOD_RS),
                ("framing.rs", BASE_FRAMING_RS),
                ("handshake.rs", BASE_HANDSHAKE_RS),
            ],
        )
        .expect("base synthetic schema must hash cleanly")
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
#[cfg_attr(test, derive(Hash))]
#[derive(Copy, Clone, Debug, EnumAsInner, TryFromPrimitive, IntoPrimitive, PartialEq, Eq)]
#[repr( u8 , )]
pub(crate) enum MessageType {
    /// First variant doc.
    #[default]
    Object = /* comment */ 0,
    // Line comment.
    RawBuffer = 1 ,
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
pub struct JpegQuality ( u8 ) ;

pub struct ObjectCompressor {
    level: i64,
    scratch: Vec<u8>,
}
"#;

        let edited = schema_hash::compute_schema_from_sources(
            "0.8.18",
            &[
                ("handshake.rs", BASE_HANDSHAKE_RS),
                ("framing.rs", heavily_edited_framing),
                ("mod.rs", heavily_edited_mod),
            ],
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
                let mutated = schema_hash::compute_schema_from_sources(
                    rkyv_ver,
                    &[
                        ("mod.rs", mod_rs),
                        ("framing.rs", framing_rs),
                        ("handshake.rs", hs_rs),
                    ],
                )
                .unwrap_or_else(|err| panic!("mutation {label:?} failed to parse: {err}"));
                assert_ne!(
                    mutated.hash, baseline.hash,
                    "wire mutation {label:?} MUST change schema hash"
                );
            };

        // 1. rkyv version bump.
        assert_changes(
            "rkyv version bump",
            "0.8.19",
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
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_walker_skips_test_files_and_test_dirs() {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let unique = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root: PathBuf = std::env::temp_dir().join(format!(
            "wprs_schema_hash_walk_{}_{}",
            process::id(),
            unique
        ));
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
            ser_dir.join("mod_loom.rs"),
            "#[derive(Archive)]\npub struct IgnoredLoomTests { pub v: u32 }\n",
        )
        .unwrap();
        fs::write(
            ser_dir.join("tests/sub.rs"),
            "#[derive(Archive)]\npub struct IgnoredTestDir { pub v: u32 }\n",
        )
        .unwrap();

        let before = schema_hash::compute_schema_for_manifest_dir(&root).unwrap();
        assert_eq!(
            before.watched_files,
            vec!["Cargo.lock", "src/serialization/mod.rs"]
        );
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
        fs::write(
            ser_dir.join("mod_loom.rs"),
            "pub const CHANGED_LOOM_CONST: u32 = 777;\n",
        )
        .unwrap();
        fs::write(ser_dir.join("tests/sub.rs"), "pub struct Changed;\n").unwrap();

        let after = schema_hash::compute_schema_for_manifest_dir(&root).unwrap();
        assert_eq!(before, after);

        _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn disconnect_reason_version_mismatch_reports_both_hashes_clearly() {
        let local = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let remote = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        let reason = DisconnectReason::VersionMismatch {
            client_version: local.to_string(),
            server_version: remote.to_string(),
        };
        assert!(!reason.should_reconnect());
        let msg = reason.to_string();
        assert!(
            msg.contains(local),
            "message must include local hash: {msg}"
        );
        assert!(
            msg.contains(remote),
            "message must include remote hash: {msg}"
        );
        assert!(
            msg.contains("schema hash") && msg.contains("wprsc") && msg.contains("wprsd"),
            "message must clearly explain incompatible schema hashes for wprsc/wprsd: {msg}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn live_serialization_tree_has_zero_feature_cfg_gates() {
        use quote::ToTokens;
        use syn::Attribute;
        use syn::Fields;
        use syn::Item;

        fn assert_no_feature_cfg(attrs: &[Attribute], context: &str) {
            for attr in attrs {
                let path = attr.path();
                if path.is_ident("cfg") || path.is_ident("cfg_attr") {
                    let tokens = attr.meta.to_token_stream().to_string();
                    assert!(
                        !tokens.contains("feature"),
                        "{context} must not carry feature-gated attribute `{tokens}` so SERIALIZATION_TREE_HASH stays identical across all Cargo feature combinations"
                    );
                }
            }
        }

        fn check_fields(fields: &Fields, context: &str) {
            match fields {
                Fields::Named(named) => {
                    for f in &named.named {
                        let name = f
                            .ident
                            .as_ref()
                            .map_or_else(|| "_".to_string(), ToString::to_string);
                        assert_no_feature_cfg(&f.attrs, &format!("{context}::{name}"));
                    }
                },
                Fields::Unnamed(unnamed) => {
                    for (idx, f) in unnamed.unnamed.iter().enumerate() {
                        assert_no_feature_cfg(&f.attrs, &format!("{context}::{idx}"));
                    }
                },
                Fields::Unit => {},
            }
        }

        fn check_items(items: &[Item], rel_path: &str) {
            for item in items {
                match item {
                    Item::Struct(s) => {
                        let ctx = format!("src/serialization/{rel_path}::{}", s.ident);
                        assert_no_feature_cfg(&s.attrs, &ctx);
                        check_fields(&s.fields, &ctx);
                    },
                    Item::Enum(e) => {
                        let ctx = format!("src/serialization/{rel_path}::{}", e.ident);
                        assert_no_feature_cfg(&e.attrs, &ctx);
                        for v in &e.variants {
                            let vctx = format!("{ctx}::{}", v.ident);
                            assert_no_feature_cfg(&v.attrs, &vctx);
                            check_fields(&v.fields, &vctx);
                        }
                    },
                    Item::Type(t) => {
                        let ctx = format!("src/serialization/{rel_path}::{}", t.ident);
                        assert_no_feature_cfg(&t.attrs, &ctx);
                    },
                    Item::Const(c) => {
                        let ctx = format!("src/serialization/{rel_path}::{}", c.ident);
                        assert_no_feature_cfg(&c.attrs, &ctx);
                    },
                    Item::Mod(m) => {
                        if let Some((_, inner)) = &m.content {
                            let child = format!("{rel_path}::{}", m.ident);
                            check_items(inner, &child);
                        }
                    },
                    _ => {},
                }
            }
        }

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut files =
            schema_hash::collect_serialization_files(&manifest_dir.join("src/serialization"))
                .expect("production serialization files must be discoverable");
        files.push((
            "speshka/format.rs".to_string(),
            manifest_dir.join("../speshka/src/format.rs"),
        ));
        for (rel_path, full_path) in files {
            let source = fs::read_to_string(&full_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", full_path.display()));
            for forbidden in [
                "\"av1\"",
                "\"rav1d-asm\"",
                "\"dbus\"",
                "\"dmabuf\"",
                "\"quic\"",
            ] {
                assert!(
                    !source.contains(forbidden),
                    "{rel_path} must not reference feature {forbidden}"
                );
            }
            let parsed = syn::parse_file(&source)
                .unwrap_or_else(|err| panic!("failed to parse {rel_path}: {err}"));
            check_items(&parsed.items, &rel_path);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn live_capabilities_xwayland_display_is_included_in_schema_hash() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lockfile_path = schema_hash::find_cargo_lock(manifest_dir).unwrap();
        let lockfile = fs::read_to_string(&lockfile_path).unwrap();
        let rkyv_version = schema_hash::parse_rkyv_version(&lockfile).unwrap();
        let mut files =
            schema_hash::collect_serialization_files(&manifest_dir.join("src/serialization"))
                .unwrap();
        files.push((
            "speshka/format.rs".to_string(),
            manifest_dir.join("../speshka/src/format.rs"),
        ));
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let mut owned_sources: Vec<(String, String)> = files
            .into_iter()
            .map(|(rel, full)| (rel, fs::read_to_string(&full).unwrap()))
            .collect();

        let baseline = {
            let refs: Vec<(&str, &str)> = owned_sources
                .iter()
                .map(|(p, s)| (p.as_str(), s.as_str()))
                .collect();
            schema_hash::compute_schema_from_sources(&rkyv_version, &refs).unwrap()
        };
        assert_eq!(baseline.hash, env!("SERIALIZATION_TREE_HASH"));
        assert_eq!(
            wprs_protocol::serialization::serialization_version(),
            env!("SERIALIZATION_TREE_HASH")
        );

        let mod_src = &mut owned_sources
            .iter_mut()
            .find(|(p, _)| p == "mod.rs")
            .expect("mod.rs must exist in serialization tree")
            .1;
        let field_decl = "pub xwayland_display: Option<u32>,";
        assert!(
            mod_src.contains(field_decl),
            "Capabilities::xwayland_display declaration must exist in src/serialization/mod.rs"
        );
        *mod_src = mod_src.replacen(field_decl, "pub xwayland_display: Option<u16>,", 1);

        let mutated = {
            let refs: Vec<(&str, &str)> = owned_sources
                .iter()
                .map(|(p, s)| (p.as_str(), s.as_str()))
                .collect();
            schema_hash::compute_schema_from_sources(&rkyv_version, &refs).unwrap()
        };
        assert_ne!(
            mutated.hash, baseline.hash,
            "mutating Capabilities::xwayland_display MUST change SERIALIZATION_TREE_HASH"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn live_speshka_format_types_and_consts_are_included_in_schema_hash() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lockfile_path = schema_hash::find_cargo_lock(manifest_dir).unwrap();
        let lockfile = fs::read_to_string(&lockfile_path).unwrap();
        let rkyv_version = schema_hash::parse_rkyv_version(&lockfile).unwrap();
        let mut files =
            schema_hash::collect_serialization_files(&manifest_dir.join("src/serialization"))
                .unwrap();
        files.push((
            "speshka/format.rs".to_string(),
            manifest_dir.join("../speshka/src/format.rs"),
        ));
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let owned_sources: Vec<(String, String)> = files
            .into_iter()
            .map(|(rel, full)| (rel, fs::read_to_string(&full).unwrap()))
            .collect();

        let hash_sources = |sources: &[(String, String)]| {
            let refs: Vec<(&str, &str)> = sources
                .iter()
                .map(|(p, s)| (p.as_str(), s.as_str()))
                .collect();
            schema_hash::compute_schema_from_sources(&rkyv_version, &refs)
                .unwrap()
                .hash
        };
        let baseline = hash_sources(&owned_sources);
        assert_eq!(baseline, env!("SERIALIZATION_TREE_HASH"));

        // Mutating a wire constant in `speshka/format.rs` must change the hash.
        let mut const_mut = owned_sources.clone();
        let speshka_src = &mut const_mut
            .iter_mut()
            .find(|(p, _)| p == "speshka/format.rs")
            .unwrap()
            .1;
        let const_decl = "pub const TILE_W: usize = 256;";
        assert!(speshka_src.contains(const_decl));
        *speshka_src = speshka_src.replacen(const_decl, "pub const TILE_W: usize = 128;", 1);
        assert_ne!(
            hash_sources(&const_mut),
            baseline,
            "mutating speshka::format::TILE_W MUST change SERIALIZATION_TREE_HASH"
        );

        // Mutating a wire struct field in `speshka/format.rs` must change the hash.
        let mut type_mut = owned_sources;
        let speshka_src = &mut type_mut
            .iter_mut()
            .find(|(p, _)| p == "speshka/format.rs")
            .unwrap()
            .1;
        let field_decl = "pub cache_seq: u64,";
        assert!(speshka_src.contains(field_decl));
        *speshka_src = speshka_src.replacen(field_decl, "pub cache_seq: u32,", 1);
        assert_ne!(
            hash_sources(&type_mut),
            baseline,
            "mutating speshka::format::RawBufferHeader::cache_seq MUST change SERIALIZATION_TREE_HASH"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn live_video_mode_and_video_only_flag_are_included_in_schema_hash() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lockfile_path = schema_hash::find_cargo_lock(manifest_dir).unwrap();
        let lockfile = fs::read_to_string(&lockfile_path).unwrap();
        let rkyv_version = schema_hash::parse_rkyv_version(&lockfile).unwrap();
        let mut files =
            schema_hash::collect_serialization_files(&manifest_dir.join("src/serialization"))
                .unwrap();
        files.push((
            "speshka/format.rs".to_string(),
            manifest_dir.join("../speshka/src/format.rs"),
        ));
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let owned_sources: Vec<(String, String)> = files
            .into_iter()
            .map(|(rel, full)| (rel, fs::read_to_string(&full).unwrap()))
            .collect();

        let hash_sources = |sources: &[(String, String)]| {
            let refs: Vec<(&str, &str)> = sources
                .iter()
                .map(|(p, s)| (p.as_str(), s.as_str()))
                .collect();
            schema_hash::compute_schema_from_sources(&rkyv_version, &refs)
                .unwrap()
                .hash
        };
        let baseline = hash_sources(&owned_sources);
        assert_eq!(baseline, env!("SERIALIZATION_TREE_HASH"));

        // Mutating `HANDSHAKE_FLAG_VIDEO_ONLY` must change the hash.
        let mut flag_mut = owned_sources.clone();
        let hs_src = &mut flag_mut
            .iter_mut()
            .find(|(p, _)| p == "handshake.rs")
            .unwrap()
            .1;
        let flag_decl = "pub const HANDSHAKE_FLAG_VIDEO_ONLY: u8 = 0x04;";
        assert!(hs_src.contains(flag_decl));
        *hs_src = hs_src.replacen(
            flag_decl,
            "pub const HANDSHAKE_FLAG_VIDEO_ONLY: u8 = 0x08;",
            1,
        );
        assert_ne!(
            hash_sources(&flag_mut),
            baseline,
            "mutating HANDSHAKE_FLAG_VIDEO_ONLY MUST change SERIALIZATION_TREE_HASH"
        );

        // Mutating `CompressionMode::Video` must change the hash.
        let mut mode_mut = owned_sources;
        let fmt_src = &mut mode_mut
            .iter_mut()
            .find(|(p, _)| p == "speshka/format.rs")
            .unwrap()
            .1;
        let mode_snippet = "        subsamp: JpegSubsamp,\n    },\n    Video,\n}";
        assert!(fmt_src.contains(mode_snippet));
        *fmt_src = fmt_src.replacen(
            mode_snippet,
            "        subsamp: JpegSubsamp,\n    },\n    VideoFull,\n}",
            1,
        );
        assert_ne!(
            hash_sources(&mode_mut),
            baseline,
            "mutating CompressionMode::Video MUST change SERIALIZATION_TREE_HASH"
        );
    }
}
