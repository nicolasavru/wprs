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

//! Pure-Rust CTAPHID packet reassembly, CTAP2 CBOR / CTAP1 U2F inspection,
//! `KEEPALIVE(UPNEEDED)` tracking, and touch-prompt lifecycle state machine.

#![forbid(unsafe_code)]

#[cfg(not(kani))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::io::Cursor;

use ciborium::Value;

#[cfg(kani)]
use self::kani_proofs::KaniMap as HashMap;
use crate::protocol::HID_REPORT_LEN;

#[cfg(kani)]
#[path = "ctaphid_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "ctaphid_tests.rs"]
mod tests;

/// CTAPHID broadcast channel ID used for `CTAPHID_INIT`.
pub const CTAPHID_BROADCAST_CID: u32 = 0xFFFF_FFFF;

/// CTAPHID command: echo test (`PING`).
pub const CTAPHID_PING: u8 = 0x81;
/// CTAPHID command: CTAP1 / U2F raw APDU (`MSG`).
pub const CTAPHID_MSG: u8 = 0x83;
/// CTAPHID command: exclusive channel lock (`LOCK`).
pub const CTAPHID_LOCK: u8 = 0x84;
/// CTAPHID command: channel allocation / capability negotiation (`INIT`).
pub const CTAPHID_INIT: u8 = 0x86;
/// CTAPHID command: visual identification (`WINK`).
pub const CTAPHID_WINK: u8 = 0x88;
/// CTAPHID command: CTAP2 CBOR request/response (`CBOR`).
pub const CTAPHID_CBOR: u8 = 0x90;
/// CTAPHID command: cancel active request (`CANCEL`).
pub const CTAPHID_CANCEL: u8 = 0x91;
/// CTAPHID command: authenticator keepalive status (`KEEPALIVE`).
pub const CTAPHID_KEEPALIVE: u8 = 0xBB;
/// CTAPHID command: transport error (`ERROR`).
pub const CTAPHID_ERROR: u8 = 0xBF;

/// `CTAPHID_KEEPALIVE` status: authenticator is processing.
pub const KEEPALIVE_STATUS_PROCESSING: u8 = 0x01;
/// `CTAPHID_KEEPALIVE` status: authenticator is waiting for user presence touch.
pub const KEEPALIVE_STATUS_UPNEEDED: u8 = 0x02;

/// `CTAPHID_ERROR` status: invalid or disallowed command.
pub const CTAPHID_ERR_INVALID_CMD: u8 = 0x01;
/// `CTAPHID_ERROR` status: invalid command parameter (e.g. malformed or duplicate-key CBOR).
pub const CTAPHID_ERR_INVALID_PAR: u8 = 0x02;
/// `CTAPHID_ERROR` status: invalid message length.
pub const CTAPHID_ERR_INVALID_LEN: u8 = 0x03;
/// `CTAPHID_ERROR` status: channel busy / queue full.
pub const CTAPHID_ERR_CHANNEL_BUSY: u8 = 0x06;
/// `CTAPHID_ERROR` status: unspecified error (used when no local key exists).
pub const CTAPHID_ERR_OTHER: u8 = 0x7F;

/// First vendor-specific CTAPHID command byte (`0xC0..=0xFF`).
pub const CTAPHID_VENDOR_FIRST: u8 = 0xC0;
/// Last vendor-specific CTAPHID command byte (`0xC0..=0xFF`).
pub const CTAPHID_VENDOR_LAST: u8 = 0xFF;

/// Maximum consecutive PIN verification errors permitted per session when
/// `--allow-client-pin` is enabled without `--allow-admin-commands`, keeping
/// remote PIN failures well below a hardware key's 8-try permanent lockout.
pub const MAX_CONSECUTIVE_PIN_ERRORS: u8 = 3;

/// Maximum CTAPHID message payload bytes (`57 + 128 * 59 = 7609`).
pub const MAX_CTAPHID_PAYLOAD: usize = 7609;

/// Maximum CBOR container nesting depth accepted in CTAP2 requests.
///
/// Standard CTAP2 commands (`MakeCredential`, `GetAssertion`, `ClientPIN`) nest
/// at most 4–6 levels; capping at 16 leaves room for WebAuthn extensions while
/// preventing deeply nested stack-exhaustion payloads.
pub const MAX_CTAP2_CBOR_DEPTH: usize = 16;

/// Maximum number of concurrent CTAPHID channel IDs tracked in memory.
pub const MAX_CONCURRENT_CIDS: usize = 16;

const INIT_PACKET_FLAG: u8 = 0x80;
const INIT_HEADER_LEN: usize = 7;
const INIT_DATA_LEN: usize = HID_REPORT_LEN - INIT_HEADER_LEN; // 57
const CONT_HEADER_LEN: usize = 5;
const CONT_DATA_LEN: usize = HID_REPORT_LEN - CONT_HEADER_LEN; // 59

const CTAP2_CMD_MAKE_CREDENTIAL: u8 = 0x01;
const CTAP2_CMD_GET_ASSERTION: u8 = 0x02;
const CTAP2_CMD_GET_INFO: u8 = 0x04;
const CTAP2_CMD_CLIENT_PIN: u8 = 0x06;
const CTAP2_CMD_RESET: u8 = 0x07;
const CTAP2_CMD_GET_NEXT_ASSERTION: u8 = 0x08;
const CTAP2_CMD_BIO_ENROLLMENT: u8 = 0x09;
const CTAP2_CMD_CREDENTIAL_MANAGEMENT: u8 = 0x0A;
const CTAP2_CMD_SELECTION: u8 = 0x0B;
const CTAP2_CMD_LARGE_BLOBS: u8 = 0x0C;
const CTAP2_CMD_CONFIG: u8 = 0x0D;
const CTAP2_CMD_BIO_ENROLLMENT_PROTOTYPE: u8 = 0x40;
const CTAP2_CMD_CREDENTIAL_MANAGEMENT_PROTOTYPE: u8 = 0x41;

const CTAP2_CLIENT_PIN_SUBCMD_SET_PIN: u64 = 0x03;
const CTAP2_CLIENT_PIN_SUBCMD_CHANGE_PIN: u64 = 0x04;

const CTAP2_STATUS_OK: u8 = 0x00;
const CTAP2_ERR_PIN_INVALID: u8 = 0x31;
const CTAP2_ERR_PIN_BLOCKED: u8 = 0x32;
const CTAP2_ERR_PIN_AUTH_BLOCKED: u8 = 0x34;

const U2F_INS_REGISTER: u8 = 0x01;
const U2F_INS_AUTHENTICATE: u8 = 0x02;
const U2F_INS_VERSION: u8 = 0x03;
const U2F_AUTH_CHECK_ONLY: u8 = 0x07;
const U2F_AUTH_DONT_ENFORCE_UP: u8 = 0x08;

const MAX_RP_ID_DISPLAY_CHARS: usize = 64;
const MAX_SUBTITLE_DISPLAY_CHARS: usize = 64;

/// High-level FIDO operation classification derived from a CTAPHID command.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum CtapOperation {
    /// CTAP2 `authenticatorMakeCredential` (`0x01`).
    MakeCredential,
    /// CTAP2 `authenticatorGetAssertion` (`0x02`).
    GetAssertion,
    /// CTAP2 `authenticatorGetInfo` (`0x04`).
    GetInfo,
    /// CTAP2 `authenticatorClientPIN` (`0x06`).
    ClientPin,
    /// CTAP2 `authenticatorReset` (`0x07`).
    Reset,
    /// CTAP2 `authenticatorGetNextAssertion` (`0x08`).
    GetNextAssertion,
    /// CTAP2 `authenticatorBioEnrollment` (`0x09` / `0x40`).
    BioEnrollment,
    /// CTAP2 `authenticatorCredentialManagement` (`0x0A` / `0x41`).
    CredentialManagement,
    /// CTAP2 `authenticatorSelection` (`0x0B`).
    Selection,
    /// CTAP2 `authenticatorLargeBlobs` (`0x0C`).
    LargeBlobs,
    /// CTAP2 `authenticatorConfig` (`0x0D`).
    Config,
    /// CTAP1 / U2F `REGISTER` (`INS=0x01`).
    U2fRegister,
    /// CTAP1 / U2F `AUTHENTICATE` (`INS=0x02`).
    U2fAuthenticate,
    /// CTAP1 / U2F `VERSION` (`INS=0x03`).
    U2fVersion,
    /// Other or unrecognized CTAP command.
    Other,
}

/// Sanitized metadata shown to the user when a touch prompt is displayed.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TouchPromptInfo {
    /// Active CTAPHID channel ID for cancellation and completion matching.
    pub cid: u32,
    /// Classified FIDO operation.
    pub operation: CtapOperation,
    /// Short prompt title (e.g. `"Touch security key"`).
    pub title: String,
    /// Sanitized relying party ID (`rpId`), when available.
    pub rp_id: Option<String>,
    /// Optional sanitized secondary line (user name, RP name, or action detail).
    pub subtitle: Option<String>,
}

/// Result of inspecting a reassembled host-to-authenticator CTAPHID message.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct InspectedCommand {
    /// Classified operation.
    pub operation: CtapOperation,
    /// Whether this command is expected to require a physical user touch now.
    pub requires_prompt: bool,
    /// Sanitized prompt metadata (used immediately if `requires_prompt` is
    /// `true`, or later if the key sends `KEEPALIVE(UPNEEDED)`).
    pub prompt: TouchPromptInfo,
}

/// Reassembled CTAPHID message spanning one or more 64-byte HID packets.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CtapHidMessage {
    /// Channel ID (`0x0000_0001..=0xFFFF_FFFF`).
    pub cid: u32,
    /// Command byte (bit 7 always set).
    pub cmd: u8,
    /// Exact payload bytes (`len <= MAX_CTAPHID_PAYLOAD`).
    pub payload: Vec<u8>,
}

/// Prompt lifecycle event emitted by [`CtapHidTracker`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum TrackerEvent {
    /// Open or refresh the user-presence touch prompt.
    ShowPrompt(TouchPromptInfo),
    /// Close the active prompt for `cid` (response completed or cancelled).
    ClosePrompt { cid: u32 },
}

/// Command-forwarding allowlist enforced by local `fidofwd` before forwarding
/// remote CTAPHID/CTAP2 requests to the physical security key.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct CommandPolicy {
    /// Allow CTAP2 `authenticatorClientPIN` (`0x06`) authentication commands
    /// (still blocks `setPIN`/`changePIN` and enforces
    /// [`MAX_CONSECUTIVE_PIN_ERRORS`] unless `allow_admin_commands` is set).
    pub allow_client_pin: bool,
    /// Allow administrative and vendor commands (`Reset`, `Config`,
    /// `CredentialManagement`, `BioEnrollment`, `LargeBlobs`, `CTAPHID_LOCK`,
    /// `setPIN`/`changePIN`, and vendor `0xC0..=0xFF`).
    pub allow_admin_commands: bool,
}

/// Decision returned by [`CtapHidTracker::filter_and_track_host_packet`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum HostPacketAction {
    /// Packet buffered as part of an allowed multi-packet message; wait for
    /// reassembly and validation before forwarding.
    Buffered,
    /// Message passed policy and canonical CBOR checks; forward `packets` to
    /// the physical key and apply `event` (if any) to the touch prompt.
    Forward {
        packets: Vec<[u8; HID_REPORT_LEN]>,
        event: Option<TrackerEvent>,
    },
    /// Message rejected by command policy or CBOR validation; do NOT forward
    /// to the physical key and reply with `error_packet` to the host.
    Reject {
        error_packet: [u8; HID_REPORT_LEN],
        reason: &'static str,
    },
    /// Drop packet silently (invalid CID `0`, stray continuation, or trailing
    /// continuation of an already-rejected message).
    Drop,
}

/// Extracts the 32-bit big-endian CTAPHID channel ID from a 64-byte packet.
#[inline]
pub const fn extract_cid(pkt: &[u8; HID_REPORT_LEN]) -> u32 {
    u32::from_be_bytes([pkt[0], pkt[1], pkt[2], pkt[3]])
}

/// Builds a 64-byte `CTAPHID_CANCEL` (`0x91`) packet for `cid`.
pub const fn build_cancel_packet(cid: u32) -> [u8; HID_REPORT_LEN] {
    let mut pkt = [0u8; HID_REPORT_LEN];
    let cid_bytes = cid.to_be_bytes();
    pkt[0] = cid_bytes[0];
    pkt[1] = cid_bytes[1];
    pkt[2] = cid_bytes[2];
    pkt[3] = cid_bytes[3];
    pkt[4] = CTAPHID_CANCEL;
    pkt
}

/// Builds a 64-byte `CTAPHID_ERROR` (`0xBF`) packet for `cid` with `err_code`.
pub const fn build_error_packet(cid: u32, err_code: u8) -> [u8; HID_REPORT_LEN] {
    let mut pkt = [0u8; HID_REPORT_LEN];
    let cid_bytes = cid.to_be_bytes();
    pkt[0] = cid_bytes[0];
    pkt[1] = cid_bytes[1];
    pkt[2] = cid_bytes[2];
    pkt[3] = cid_bytes[3];
    pkt[4] = CTAPHID_ERROR;
    pkt[5] = 0;
    pkt[6] = 1;
    pkt[7] = err_code;
    pkt
}

fn is_forbidden_display_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

/// Sanitizes untrusted FIDO display strings (`rpId`, user name, RP name) by
/// stripping ASCII/Unicode control and BiDi spoofing characters, collapsing
/// whitespace, and capping length at `max_chars` Unicode scalar values.
pub fn sanitize_display_text(input: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut cleaned = Vec::new();
    let mut prev_space = true;
    for ch in input.chars() {
        if is_forbidden_display_char(ch) {
            if matches!(ch, '\n' | '\r' | '\t') && !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        cleaned.push(ch);
        prev_space = false;
    }
    while cleaned.last() == Some(&' ') {
        cleaned.pop();
    }
    if cleaned.len() <= max_chars {
        cleaned.into_iter().collect()
    } else if max_chars >= 4 {
        let mut s: String = cleaned.into_iter().take(max_chars - 3).collect();
        while s.ends_with(' ') {
            s.pop();
        }
        s.push_str("...");
        s
    } else {
        cleaned.into_iter().take(max_chars).collect()
    }
}

fn cbor_map_get_int(entries: &[(Value, Value)], target_key: u64) -> Option<&Value> {
    entries.iter().find_map(|(k, v)| match k {
        Value::Integer(int) => {
            let val: Result<u64, _> = (*int).try_into();
            (val.ok() == Some(target_key)).then_some(v)
        },
        _ => None,
    })
}

fn cbor_map_get_text<'a>(entries: &'a [(Value, Value)], target_key: &str) -> Option<&'a Value> {
    entries.iter().find_map(|(k, v)| match k {
        Value::Text(key) if key == target_key => Some(v),
        _ => None,
    })
}

fn cbor_as_text(val: &Value) -> Option<&str> {
    match val {
        Value::Text(text) => Some(text.as_str()),
        _ => None,
    }
}

fn cbor_as_bool(val: &Value) -> Option<bool> {
    match val {
        Value::Bool(flag) => Some(*flag),
        _ => None,
    }
}

fn cbor_as_map(val: &Value) -> Option<&[(Value, Value)]> {
    match val {
        Value::Map(entries) => Some(entries.as_slice()),
        _ => None,
    }
}

fn cbor_value_exceeds_depth(root: &Value, start_depth: usize) -> bool {
    #[cfg(not(kani))]
    let mut stack = Vec::with_capacity(MAX_CTAP2_CBOR_DEPTH + 2);
    #[cfg(kani)]
    let mut stack = self::kani_proofs::KaniCborStack::new();
    stack.push((root, start_depth));
    while let Some((value, depth)) = stack.pop() {
        if depth > MAX_CTAP2_CBOR_DEPTH {
            return true;
        }
        match value {
            Value::Map(entries) => {
                for (k, v) in entries {
                    stack.push((k, depth + 1));
                    stack.push((v, depth + 1));
                }
            },
            Value::Array(items) => {
                for item in items {
                    stack.push((item, depth + 1));
                }
            },
            Value::Tag(_, inner) => {
                stack.push((inner, depth + 1));
            },
            _ => {},
        }
    }
    false
}

fn cbor_has_duplicate_map_keys(value: &Value) -> bool {
    match value {
        Value::Map(entries) => {
            let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(entries.len());
            for (k, v) in entries {
                let mut key_bytes = Vec::new();
                if ciborium::into_writer(k, &mut key_bytes).is_err() {
                    return true;
                }
                if !seen.insert(key_bytes) {
                    return true;
                }
                if cbor_has_duplicate_map_keys(k) || cbor_has_duplicate_map_keys(v) {
                    return true;
                }
            }
            false
        },
        Value::Array(items) => items.iter().any(cbor_has_duplicate_map_keys),
        Value::Tag(_, inner) => cbor_has_duplicate_map_keys(inner),
        _ => false,
    }
}

/// Parses a single canonical CTAP2 CBOR map, rejecting malformed CBOR,
/// excessive nesting depth (`>` [`MAX_CTAP2_CBOR_DEPTH`]), trailing bytes,
/// non-map values, and duplicate map keys at any nesting depth.
pub fn parse_canonical_cbor_map(bytes: &[u8]) -> Result<Vec<(Value, Value)>, &'static str> {
    let mut cursor = Cursor::new(bytes);
    let value: Value =
        ciborium::de::from_reader_with_recursion_limit(&mut cursor, MAX_CTAP2_CBOR_DEPTH)
            .map_err(|_| "malformed or overly nested CBOR payload")?;
    if cursor.position() as usize != bytes.len() {
        return Err("trailing bytes after CBOR map");
    }
    if cbor_value_exceeds_depth(&value, 0) {
        return Err("CBOR nesting depth exceeds limit");
    }
    if cbor_has_duplicate_map_keys(&value) {
        return Err("duplicate CBOR map key");
    }
    match value {
        Value::Map(entries) => Ok(entries),
        _ => Err("CTAP2 CBOR payload is not a map"),
    }
}

fn parse_cbor_map(bytes: &[u8]) -> Option<Vec<(Value, Value)>> {
    parse_canonical_cbor_map(bytes).ok()
}

fn non_empty_sanitized(raw: &str, max_chars: usize) -> Option<String> {
    let cleaned = sanitize_display_text(raw, max_chars);
    (!cleaned.is_empty()).then_some(cleaned)
}

fn inspect_cbor_command(cid: u32, payload: &[u8]) -> InspectedCommand {
    let Some((&cmd_byte, cbor_body)) = payload.split_first() else {
        return InspectedCommand {
            operation: CtapOperation::Other,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Other,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        };
    };

    match cmd_byte {
        CTAP2_CMD_MAKE_CREDENTIAL => {
            let mut rp_id = None;
            let mut rp_name = None;
            let mut user_label = None;

            if let Some(entries) = parse_cbor_map(cbor_body) {
                if let Some(rp_entries) = cbor_map_get_int(&entries, 2).and_then(cbor_as_map) {
                    rp_id = cbor_map_get_text(rp_entries, "id")
                        .and_then(cbor_as_text)
                        .and_then(|s| non_empty_sanitized(s, MAX_RP_ID_DISPLAY_CHARS));
                    rp_name = cbor_map_get_text(rp_entries, "name")
                        .and_then(cbor_as_text)
                        .and_then(|s| non_empty_sanitized(s, MAX_SUBTITLE_DISPLAY_CHARS));
                }
                if let Some(user_entries) = cbor_map_get_int(&entries, 3).and_then(cbor_as_map) {
                    user_label = cbor_map_get_text(user_entries, "name")
                        .and_then(cbor_as_text)
                        .and_then(|s| non_empty_sanitized(s, MAX_SUBTITLE_DISPLAY_CHARS))
                        .or_else(|| {
                            cbor_map_get_text(user_entries, "displayName")
                                .and_then(cbor_as_text)
                                .and_then(|s| non_empty_sanitized(s, MAX_SUBTITLE_DISPLAY_CHARS))
                        });
                }
            }

            let subtitle = match (user_label, rp_name) {
                (Some(user), _) => Some(format!("Register: {user}")),
                (None, Some(name)) if rp_id.as_deref() != Some(name.as_str()) => {
                    Some(format!("Register: {name}"))
                },
                _ => Some("Create passkey / register key".to_string()),
            };
            // CTAP2 forbids `options.up` on MakeCredential; never suppress the
            // touch prompt even if an untrusted host includes `options.up=false`.
            InspectedCommand {
                operation: CtapOperation::MakeCredential,
                requires_prompt: true,
                prompt: TouchPromptInfo {
                    cid,
                    operation: CtapOperation::MakeCredential,
                    title: "Touch security key".to_string(),
                    rp_id,
                    subtitle,
                },
            }
        },
        CTAP2_CMD_GET_ASSERTION => {
            let mut rp_id = None;
            let mut up_option = None;

            if let Some(entries) = parse_cbor_map(cbor_body) {
                rp_id = cbor_map_get_int(&entries, 1)
                    .and_then(cbor_as_text)
                    .and_then(|s| non_empty_sanitized(s, MAX_RP_ID_DISPLAY_CHARS));
                if let Some(opt_entries) = cbor_map_get_int(&entries, 5).and_then(cbor_as_map) {
                    up_option = cbor_map_get_text(opt_entries, "up").and_then(cbor_as_bool);
                }
            }

            // `options.up == Some(false)` is a silent pre-flight probe (for
            // example checking whether credentials exist); never prompt for it.
            let requires_prompt = up_option != Some(false);
            InspectedCommand {
                operation: CtapOperation::GetAssertion,
                requires_prompt,
                prompt: TouchPromptInfo {
                    cid,
                    operation: CtapOperation::GetAssertion,
                    title: "Touch security key".to_string(),
                    rp_id,
                    subtitle: Some("Sign in / authenticate".to_string()),
                },
            }
        },
        CTAP2_CMD_GET_INFO => InspectedCommand {
            operation: CtapOperation::GetInfo,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::GetInfo,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        },
        CTAP2_CMD_CLIENT_PIN => InspectedCommand {
            operation: CtapOperation::ClientPin,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::ClientPin,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: Some("Confirm PIN / UV operation".to_string()),
            },
        },
        CTAP2_CMD_RESET => InspectedCommand {
            operation: CtapOperation::Reset,
            requires_prompt: true,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Reset,
                title: "Reset security key".to_string(),
                rp_id: None,
                subtitle: Some("Touch key to confirm factory reset".to_string()),
            },
        },
        CTAP2_CMD_GET_NEXT_ASSERTION => InspectedCommand {
            operation: CtapOperation::GetNextAssertion,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::GetNextAssertion,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        },
        CTAP2_CMD_BIO_ENROLLMENT | CTAP2_CMD_BIO_ENROLLMENT_PROTOTYPE => InspectedCommand {
            operation: CtapOperation::BioEnrollment,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::BioEnrollment,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: Some("Biometric enrollment".to_string()),
            },
        },
        CTAP2_CMD_CREDENTIAL_MANAGEMENT | CTAP2_CMD_CREDENTIAL_MANAGEMENT_PROTOTYPE => {
            InspectedCommand {
                operation: CtapOperation::CredentialManagement,
                requires_prompt: false,
                prompt: TouchPromptInfo {
                    cid,
                    operation: CtapOperation::CredentialManagement,
                    title: "Touch security key".to_string(),
                    rp_id: None,
                    subtitle: Some("Manage resident credentials".to_string()),
                },
            }
        },
        CTAP2_CMD_SELECTION => InspectedCommand {
            operation: CtapOperation::Selection,
            requires_prompt: true,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Selection,
                title: "Select security key".to_string(),
                rp_id: None,
                subtitle: Some("Touch the key you want to use".to_string()),
            },
        },
        CTAP2_CMD_LARGE_BLOBS => InspectedCommand {
            operation: CtapOperation::LargeBlobs,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::LargeBlobs,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: Some("Large blob storage".to_string()),
            },
        },
        CTAP2_CMD_CONFIG => InspectedCommand {
            operation: CtapOperation::Config,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Config,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: Some("Authenticator configuration".to_string()),
            },
        },
        _ => InspectedCommand {
            operation: CtapOperation::Other,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Other,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        },
    }
}

fn inspect_u2f_apdu(cid: u32, payload: &[u8]) -> InspectedCommand {
    if payload.len() < 4 {
        return InspectedCommand {
            operation: CtapOperation::Other,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Other,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        };
    }
    let ins = payload[1];
    let p1 = payload[2];
    match ins {
        U2F_INS_REGISTER => InspectedCommand {
            operation: CtapOperation::U2fRegister,
            requires_prompt: true,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::U2fRegister,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: Some("U2F / CTAP1 registration".to_string()),
            },
        },
        U2F_INS_AUTHENTICATE => {
            // `P1 == 0x07` is check-only; `P1 == 0x08` is dont-enforce-up.
            let requires_prompt = !matches!(p1, U2F_AUTH_CHECK_ONLY | U2F_AUTH_DONT_ENFORCE_UP);
            InspectedCommand {
                operation: CtapOperation::U2fAuthenticate,
                requires_prompt,
                prompt: TouchPromptInfo {
                    cid,
                    operation: CtapOperation::U2fAuthenticate,
                    title: "Touch security key".to_string(),
                    rp_id: None,
                    subtitle: Some("U2F / CTAP1 authentication".to_string()),
                },
            }
        },
        U2F_INS_VERSION => InspectedCommand {
            operation: CtapOperation::U2fVersion,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::U2fVersion,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        },
        _ => InspectedCommand {
            operation: CtapOperation::Other,
            requires_prompt: false,
            prompt: TouchPromptInfo {
                cid,
                operation: CtapOperation::Other,
                title: "Touch security key".to_string(),
                rp_id: None,
                subtitle: None,
            },
        },
    }
}

/// Inspects a complete host-to-authenticator [`CtapHidMessage`] and classifies
/// whether it warrants a user-presence touch prompt.
pub fn inspect_host_message(msg: &CtapHidMessage) -> Option<InspectedCommand> {
    match msg.cmd {
        CTAPHID_CBOR => Some(inspect_cbor_command(msg.cid, &msg.payload)),
        CTAPHID_MSG => Some(inspect_u2f_apdu(msg.cid, &msg.payload)),
        _ => None,
    }
}

#[derive(Debug)]
struct PartialAssembly {
    cmd: u8,
    expected_len: usize,
    next_seq: u8,
    order: u64,
    data: Vec<u8>,
    packets: Vec<[u8; HID_REPORT_LEN]>,
}

/// Bounded per-channel CTAPHID packet reassembler.
#[derive(Debug, Default)]
pub struct CtapHidReassembler {
    in_flight: HashMap<u32, PartialAssembly>,
    next_order: u64,
}

impl CtapHidReassembler {
    /// Creates an empty [`CtapHidReassembler`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops any incomplete assembly buffered for `cid`.
    pub fn clear_cid(&mut self, cid: u32) {
        self.in_flight.remove(&cid);
    }

    /// Drops all incomplete assemblies.
    pub fn clear_all(&mut self) {
        self.in_flight.clear();
    }

    /// Returns the number of currently incomplete assemblies buffered.
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    fn evict_if_full(&mut self, incoming_cid: u32) {
        if self.in_flight.len() < MAX_CONCURRENT_CIDS || self.in_flight.contains_key(&incoming_cid)
        {
            return;
        }
        if let Some((&oldest_cid, _)) = self.in_flight.iter().min_by_key(|(_, entry)| entry.order) {
            self.in_flight.remove(&oldest_cid);
        }
    }

    /// Processes a single 64-byte CTAPHID packet, returning the reassembled
    /// [`CtapHidMessage`] alongside all raw 64-byte packets that formed it.
    pub fn push_packet_with_raw(
        &mut self,
        pkt: &[u8; HID_REPORT_LEN],
    ) -> Option<(CtapHidMessage, Vec<[u8; HID_REPORT_LEN]>)> {
        let cid = extract_cid(pkt);
        if cid == 0 {
            return None;
        }
        let cmd_or_seq = pkt[4];
        if cmd_or_seq & INIT_PACKET_FLAG != 0 {
            let cmd = cmd_or_seq;
            let expected_len = usize::from(u16::from_be_bytes([pkt[5], pkt[6]]));
            if expected_len > MAX_CTAPHID_PAYLOAD {
                self.in_flight.remove(&cid);
                return None;
            }
            if expected_len <= INIT_DATA_LEN {
                self.in_flight.remove(&cid);
                return Some((
                    CtapHidMessage {
                        cid,
                        cmd,
                        payload: pkt[INIT_HEADER_LEN..INIT_HEADER_LEN + expected_len].to_vec(),
                    },
                    vec![*pkt],
                ));
            }
            self.evict_if_full(cid);
            let mut data = Vec::with_capacity(expected_len);
            data.extend_from_slice(&pkt[INIT_HEADER_LEN..HID_REPORT_LEN]);
            let order = self.next_order;
            self.next_order = self.next_order.wrapping_add(1);
            self.in_flight.insert(
                cid,
                PartialAssembly {
                    cmd,
                    expected_len,
                    next_seq: 0,
                    order,
                    data,
                    packets: vec![*pkt],
                },
            );
            None
        } else {
            let seq = cmd_or_seq;
            let entry = self.in_flight.get_mut(&cid)?;
            if seq != entry.next_seq {
                self.in_flight.remove(&cid);
                return None;
            }
            let remaining = entry.expected_len.saturating_sub(entry.data.len());
            let take = remaining.min(CONT_DATA_LEN);
            entry
                .data
                .extend_from_slice(&pkt[CONT_HEADER_LEN..CONT_HEADER_LEN + take]);
            entry.packets.push(*pkt);
            if entry.data.len() >= entry.expected_len {
                let completed = self
                    .in_flight
                    .remove(&cid)
                    .expect("entry just verified present");
                Some((
                    CtapHidMessage {
                        cid,
                        cmd: completed.cmd,
                        payload: completed.data,
                    },
                    completed.packets,
                ))
            } else {
                entry.next_seq = entry.next_seq.saturating_add(1);
                None
            }
        }
    }

    /// Processes a single 64-byte CTAPHID packet, returning a completed
    /// [`CtapHidMessage`] when all payload bytes have arrived.
    pub fn push_packet(&mut self, pkt: &[u8; HID_REPORT_LEN]) -> Option<CtapHidMessage> {
        self.push_packet_with_raw(pkt).map(|(msg, _)| msg)
    }
}

#[derive(Debug)]
struct ActiveTransaction {
    prompt: TouchPromptInfo,
    wants_prompt: bool,
    cancelled: bool,
    response_remaining: Option<usize>,
    response_next_seq: u8,
    order: u64,
}

fn check_init_command_policy(
    cmd: u8,
    bcnt: usize,
    cbor_cmd_byte: Option<u8>,
    policy: CommandPolicy,
    consecutive_pin_errors: u8,
) -> Result<(), (u8, &'static str)> {
    if bcnt > MAX_CTAPHID_PAYLOAD {
        return Err((
            CTAPHID_ERR_INVALID_LEN,
            "CTAPHID payload exceeds 7609 bytes",
        ));
    }
    match cmd {
        CTAPHID_PING | CTAPHID_MSG | CTAPHID_INIT | CTAPHID_WINK | CTAPHID_CANCEL => Ok(()),
        CTAPHID_LOCK => {
            if policy.allow_admin_commands {
                Ok(())
            } else {
                Err((
                    CTAPHID_ERR_INVALID_CMD,
                    "CTAPHID_LOCK blocked by default policy",
                ))
            }
        },
        CTAPHID_VENDOR_FIRST..=CTAPHID_VENDOR_LAST => {
            if policy.allow_admin_commands {
                Ok(())
            } else {
                Err((
                    CTAPHID_ERR_INVALID_CMD,
                    "Vendor CTAPHID command blocked by default policy",
                ))
            }
        },
        CTAPHID_CBOR => {
            if bcnt == 0 {
                return Err((CTAPHID_ERR_INVALID_LEN, "Empty CTAPHID_CBOR payload"));
            }
            let Some(subcmd) = cbor_cmd_byte else {
                return Err((CTAPHID_ERR_INVALID_LEN, "Missing CTAP2 command byte"));
            };
            match subcmd {
                CTAP2_CMD_MAKE_CREDENTIAL
                | CTAP2_CMD_GET_ASSERTION
                | CTAP2_CMD_GET_INFO
                | CTAP2_CMD_GET_NEXT_ASSERTION
                | CTAP2_CMD_SELECTION => Ok(()),
                CTAP2_CMD_CLIENT_PIN => {
                    if policy.allow_admin_commands {
                        Ok(())
                    } else if !policy.allow_client_pin {
                        Err((
                            CTAPHID_ERR_INVALID_CMD,
                            "CTAP2 ClientPIN blocked (enable --allow-client-pin to permit)",
                        ))
                    } else if consecutive_pin_errors >= MAX_CONSECUTIVE_PIN_ERRORS {
                        Err((
                            CTAPHID_ERR_INVALID_CMD,
                            "CTAP2 ClientPIN paused after consecutive PIN errors to prevent lockout",
                        ))
                    } else {
                        Ok(())
                    }
                },
                CTAP2_CMD_RESET
                | CTAP2_CMD_BIO_ENROLLMENT
                | CTAP2_CMD_BIO_ENROLLMENT_PROTOTYPE
                | CTAP2_CMD_CREDENTIAL_MANAGEMENT
                | CTAP2_CMD_CREDENTIAL_MANAGEMENT_PROTOTYPE
                | CTAP2_CMD_LARGE_BLOBS
                | CTAP2_CMD_CONFIG => {
                    if policy.allow_admin_commands {
                        Ok(())
                    } else {
                        Err((
                            CTAPHID_ERR_INVALID_CMD,
                            "Administrative CTAP2 command blocked by default policy",
                        ))
                    }
                },
                _ => {
                    if policy.allow_admin_commands {
                        Ok(())
                    } else {
                        Err((
                            CTAPHID_ERR_INVALID_CMD,
                            "Unknown CTAP2 command blocked by default policy",
                        ))
                    }
                },
            }
        },
        _ => {
            if policy.allow_admin_commands {
                Ok(())
            } else {
                Err((
                    CTAPHID_ERR_INVALID_CMD,
                    "Unknown CTAPHID command blocked by default policy",
                ))
            }
        },
    }
}

fn validate_completed_cbor_message(
    payload: &[u8],
    policy: CommandPolicy,
) -> Result<(), (u8, &'static str)> {
    let Some((&cmd_byte, cbor_body)) = payload.split_first() else {
        return Err((CTAPHID_ERR_INVALID_LEN, "Empty CTAP2 CBOR payload"));
    };
    if cbor_body.is_empty() {
        return Ok(());
    }
    let entries =
        parse_canonical_cbor_map(cbor_body).map_err(|reason| (CTAPHID_ERR_INVALID_PAR, reason))?;

    if cmd_byte == CTAP2_CMD_CLIENT_PIN && !policy.allow_admin_commands {
        let subcmd = cbor_map_get_int(&entries, 2).and_then(|v| match v {
            Value::Integer(int) => u64::try_from(*int).ok(),
            _ => None,
        });
        if matches!(
            subcmd,
            Some(CTAP2_CLIENT_PIN_SUBCMD_SET_PIN | CTAP2_CLIENT_PIN_SUBCMD_CHANGE_PIN)
        ) {
            return Err((
                CTAPHID_ERR_INVALID_CMD,
                "CTAP2 ClientPIN setPIN/changePIN blocked without --allow-admin-commands",
            ));
        }
    }
    Ok(())
}

/// Bidirectional CTAPHID tracker driving touch-prompt open/close lifecycle and
/// default command-allowlist enforcement.
#[derive(Debug, Default)]
pub struct CtapHidTracker {
    host_reassembler: CtapHidReassembler,
    active: HashMap<u32, ActiveTransaction>,
    displayed_cid: Option<u32>,
    rejected_cids: HashMap<u32, u64>,
    consecutive_pin_errors: u8,
    next_order: u64,
}

impl CtapHidTracker {
    /// Creates an empty [`CtapHidTracker`].
    pub fn new() -> Self {
        Self::default()
    }

    fn evict_if_full(&mut self, incoming_cid: u32) {
        if self.active.len() < MAX_CONCURRENT_CIDS || self.active.contains_key(&incoming_cid) {
            return;
        }
        // Never evict the currently displayed prompt CID if another candidate exists.
        let victim = self
            .active
            .iter()
            .filter(|(cid, _)| self.displayed_cid != Some(**cid))
            .min_by_key(|(_, tx)| tx.order)
            .or_else(|| self.active.iter().min_by_key(|(_, tx)| tx.order))
            .map(|(&cid, _)| cid);
        if let Some(oldest_cid) = victim {
            self.active.remove(&oldest_cid);
            if self.displayed_cid == Some(oldest_cid) {
                self.displayed_cid = None;
            }
        }
    }

    fn mark_rejected_cid(&mut self, cid: u32) {
        if self.rejected_cids.len() >= MAX_CONCURRENT_CIDS
            && !self.rejected_cids.contains_key(&cid)
            && let Some((&oldest_cid, _)) = self.rejected_cids.iter().min_by_key(|(_, ord)| **ord)
        {
            self.rejected_cids.remove(&oldest_cid);
        }
        let order = self.next_order;
        self.next_order = self.next_order.wrapping_add(1);
        self.rejected_cids.insert(cid, order);
    }

    fn next_prompt_candidate(&self) -> Option<(u32, TouchPromptInfo)> {
        self.active
            .iter()
            .filter(|(_, tx)| tx.wants_prompt && !tx.cancelled)
            .min_by_key(|(_, tx)| tx.order)
            .map(|(&cid, tx)| (cid, tx.prompt.clone()))
    }

    fn release_displayed_cid(&mut self, cid: u32) -> Option<TrackerEvent> {
        if self.displayed_cid != Some(cid) {
            return None;
        }
        if let Some((next_cid, next_prompt)) = self.next_prompt_candidate() {
            self.displayed_cid = Some(next_cid);
            Some(TrackerEvent::ShowPrompt(next_prompt))
        } else {
            self.displayed_cid = None;
            Some(TrackerEvent::ClosePrompt { cid })
        }
    }

    /// Returns the currently displayed active prompt channel ID, if any.
    pub fn active_prompt_cid(&self) -> Option<u32> {
        self.displayed_cid
    }

    /// Returns the number of consecutive `ClientPIN` failure responses observed.
    pub const fn consecutive_pin_errors(&self) -> u8 {
        self.consecutive_pin_errors
    }

    /// Marks `cid` as cancelled after sending `CTAPHID_CANCEL` so any racing
    /// `KEEPALIVE(UPNEEDED)` packet already buffered from the key does not
    /// re-open the prompt before the cancellation reply arrives.
    ///
    /// Returns a follow-up [`TrackerEvent`] when `cid` was the displayed prompt
    /// (closing it or promoting the next waiting CID).
    pub fn mark_cancelled_event(&mut self, cid: u32) -> Option<TrackerEvent> {
        self.host_reassembler.clear_cid(cid);
        self.rejected_cids.remove(&cid);
        if let Some(tx) = self.active.get_mut(&cid) {
            tx.wants_prompt = false;
            tx.cancelled = true;
        }
        self.release_displayed_cid(cid)
    }

    /// Marks `cid` as cancelled, returning `true` if `cid` was currently
    /// displayed.
    pub fn mark_cancelled(&mut self, cid: u32) -> bool {
        let was_displayed = self.displayed_cid == Some(cid);
        let _ = self.mark_cancelled_event(cid);
        was_displayed
    }

    /// Clears tracked state for `cid`, returning a follow-up [`TrackerEvent`]
    /// if `cid` was the currently displayed prompt.
    pub fn clear_cid_event(&mut self, cid: u32) -> Option<TrackerEvent> {
        self.host_reassembler.clear_cid(cid);
        self.rejected_cids.remove(&cid);
        self.active.remove(&cid);
        self.release_displayed_cid(cid)
    }

    /// Clears tracked state for `cid`, returning `true` if `cid` was displayed.
    pub fn clear_cid(&mut self, cid: u32) -> bool {
        let was_displayed = self.displayed_cid == Some(cid);
        let _ = self.clear_cid_event(cid);
        was_displayed
    }

    /// Clears all tracked state (e.g. on key unplug or socket disconnect) and
    /// returns the CIDs that had an active prompt.
    pub fn clear_all(&mut self) -> Vec<u32> {
        self.host_reassembler.clear_all();
        self.rejected_cids.clear();
        self.displayed_cid = None;
        let prompted: Vec<u32> = self
            .active
            .iter()
            .filter_map(|(&cid, tx)| tx.wants_prompt.then_some(cid))
            .collect();
        self.active.clear();
        prompted
    }

    fn track_completed_host_message(&mut self, msg: &CtapHidMessage) -> Option<TrackerEvent> {
        let inspected = inspect_host_message(msg)?;
        let cid = msg.cid;
        self.evict_if_full(cid);
        let order = self.next_order;
        self.next_order = self.next_order.wrapping_add(1);
        let prompt = inspected.prompt.clone();
        self.active.insert(
            cid,
            ActiveTransaction {
                prompt: inspected.prompt,
                wants_prompt: inspected.requires_prompt,
                cancelled: false,
                response_remaining: None,
                response_next_seq: 0,
                order,
            },
        );

        if inspected.requires_prompt {
            // Do not allow a secondary CID to hijack or overwrite the active
            // touch prompt of another in-flight CID (prevents cross-CID
            // `CHANNEL_BUSY` prompt suppression and rpId spoofing).
            if self.displayed_cid.is_none() || self.displayed_cid == Some(cid) {
                self.displayed_cid = Some(cid);
                Some(TrackerEvent::ShowPrompt(prompt))
            } else {
                None
            }
        } else {
            self.release_displayed_cid(cid)
        }
    }

    /// Filters, reassembles, validates canonical CBOR, and tracks a 64-byte
    /// packet flowing from the remote host (`/dev/uhid`) toward the local
    /// security key.
    pub fn filter_and_track_host_packet(
        &mut self,
        pkt: &[u8; HID_REPORT_LEN],
        policy: CommandPolicy,
    ) -> HostPacketAction {
        let cid = extract_cid(pkt);
        if cid == 0 {
            return HostPacketAction::Drop;
        }
        let cmd_or_seq = pkt[4];
        if cmd_or_seq == CTAPHID_CANCEL {
            let event = self.mark_cancelled_event(cid);
            return HostPacketAction::Forward {
                packets: vec![*pkt],
                event,
            };
        }

        if cmd_or_seq & INIT_PACKET_FLAG != 0 {
            self.rejected_cids.remove(&cid);
            self.host_reassembler.clear_cid(cid);
            let cmd = cmd_or_seq;
            let bcnt = usize::from(u16::from_be_bytes([pkt[5], pkt[6]]));
            let cbor_cmd = (bcnt > 0).then_some(pkt[INIT_HEADER_LEN]);
            if let Err((err_code, reason)) =
                check_init_command_policy(cmd, bcnt, cbor_cmd, policy, self.consecutive_pin_errors)
            {
                if bcnt > INIT_DATA_LEN {
                    self.mark_rejected_cid(cid);
                }
                return HostPacketAction::Reject {
                    error_packet: build_error_packet(cid, err_code),
                    reason,
                };
            }
        } else if self.rejected_cids.contains_key(&cid) {
            return HostPacketAction::Drop;
        }

        let Some((msg, packets)) = self.host_reassembler.push_packet_with_raw(pkt) else {
            return if (cmd_or_seq & INIT_PACKET_FLAG != 0)
                || self.host_reassembler.in_flight.contains_key(&cid)
            {
                HostPacketAction::Buffered
            } else {
                HostPacketAction::Drop
            };
        };

        if msg.cmd == CTAPHID_CBOR
            && let Err((err_code, reason)) = validate_completed_cbor_message(&msg.payload, policy)
        {
            return HostPacketAction::Reject {
                error_packet: build_error_packet(cid, err_code),
                reason,
            };
        }

        let event = self.track_completed_host_message(&msg);
        HostPacketAction::Forward { packets, event }
    }

    /// Observes a 64-byte packet flowing from the remote host (`/dev/uhid`) to
    /// the local security key without enforcing [`CommandPolicy`] (useful for
    /// passive inspection tests).
    pub fn on_host_packet(&mut self, pkt: &[u8; HID_REPORT_LEN]) -> Option<TrackerEvent> {
        let cid = extract_cid(pkt);
        if cid == 0 {
            return None;
        }
        if pkt[4] == CTAPHID_CANCEL {
            return self.mark_cancelled_event(cid);
        }

        let msg = self.host_reassembler.push_packet(pkt)?;
        self.track_completed_host_message(&msg)
    }

    /// Observes a 64-byte packet flowing from the local security key back to
    /// the remote host (`/dev/uhid`).
    pub fn on_device_packet(&mut self, pkt: &[u8; HID_REPORT_LEN]) -> Option<TrackerEvent> {
        let cid = extract_cid(pkt);
        if cid == 0 {
            return None;
        }
        let cmd_or_seq = pkt[4];
        if cmd_or_seq & INIT_PACKET_FLAG != 0 {
            let cmd = cmd_or_seq;
            let bcnt = usize::from(u16::from_be_bytes([pkt[5], pkt[6]]));
            if cmd == CTAPHID_KEEPALIVE {
                if bcnt >= 1 && pkt[7] == KEEPALIVE_STATUS_UPNEEDED {
                    if let Some(tx) = self.active.get_mut(&cid) {
                        if tx.cancelled {
                            return None;
                        }
                        tx.wants_prompt = true;
                        if self.displayed_cid != Some(cid) {
                            let prompt = tx.prompt.clone();
                            self.displayed_cid = Some(cid);
                            return Some(TrackerEvent::ShowPrompt(prompt));
                        }
                        return None;
                    }
                    self.evict_if_full(cid);
                    let order = self.next_order;
                    self.next_order = self.next_order.wrapping_add(1);
                    let prompt = TouchPromptInfo {
                        cid,
                        operation: CtapOperation::Other,
                        title: "Touch security key".to_string(),
                        rp_id: None,
                        subtitle: Some("Security key waiting for touch".to_string()),
                    };
                    self.active.insert(
                        cid,
                        ActiveTransaction {
                            prompt: prompt.clone(),
                            wants_prompt: true,
                            cancelled: false,
                            response_remaining: None,
                            response_next_seq: 0,
                            order,
                        },
                    );
                    self.displayed_cid = Some(cid);
                    return Some(TrackerEvent::ShowPrompt(prompt));
                }
                return None;
            }

            if cmd == CTAPHID_CBOR
                && bcnt >= 1
                && self
                    .active
                    .get(&cid)
                    .is_some_and(|tx| tx.prompt.operation == CtapOperation::ClientPin)
            {
                match pkt[7] {
                    CTAP2_STATUS_OK => self.consecutive_pin_errors = 0,
                    CTAP2_ERR_PIN_INVALID | CTAP2_ERR_PIN_BLOCKED | CTAP2_ERR_PIN_AUTH_BLOCKED => {
                        self.consecutive_pin_errors = self.consecutive_pin_errors.saturating_add(1);
                    },
                    _ => {},
                }
            }

            if matches!(cmd, CTAPHID_CBOR | CTAPHID_MSG | CTAPHID_ERROR) {
                if bcnt <= INIT_DATA_LEN || bcnt > MAX_CTAPHID_PAYLOAD {
                    self.active.remove(&cid);
                    return self.release_displayed_cid(cid);
                }
                if let Some(tx) = self.active.get_mut(&cid) {
                    tx.response_remaining = Some(bcnt - INIT_DATA_LEN);
                    tx.response_next_seq = 0;
                }
            }
            None
        } else {
            let seq = cmd_or_seq;
            let tx = self.active.get_mut(&cid)?;
            let remaining = tx.response_remaining?;
            if seq != tx.response_next_seq {
                self.active.remove(&cid);
                return self.release_displayed_cid(cid);
            }
            let next_remaining = remaining.saturating_sub(CONT_DATA_LEN);
            if next_remaining == 0 {
                self.active.remove(&cid);
                return self.release_displayed_cid(cid);
            }
            tx.response_remaining = Some(next_remaining);
            tx.response_next_seq = tx.response_next_seq.saturating_add(1);
            None
        }
    }
}
