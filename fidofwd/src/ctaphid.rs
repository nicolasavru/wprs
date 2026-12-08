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

use std::collections::HashMap;
use std::io::Cursor;

use ciborium::Value;

use crate::protocol::HID_REPORT_LEN;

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

/// `CTAPHID_ERROR` status: unspecified error (used when no local key exists).
pub const CTAPHID_ERR_OTHER: u8 = 0x7F;

/// Maximum CTAPHID message payload bytes (`57 + 128 * 59 = 7609`).
pub const MAX_CTAPHID_PAYLOAD: usize = 7609;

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
const CTAP2_CMD_CREDENTIAL_MANAGEMENT: u8 = 0x0A;
const CTAP2_CMD_SELECTION: u8 = 0x0B;
const CTAP2_CMD_CREDENTIAL_MANAGEMENT_PROTOTYPE: u8 = 0x41;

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
    /// CTAP2 `authenticatorCredentialManagement` (`0x0A` / `0x41`).
    CredentialManagement,
    /// CTAP2 `authenticatorSelection` (`0x0B`).
    Selection,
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

fn parse_cbor_map(bytes: &[u8]) -> Option<Vec<(Value, Value)>> {
    let value: Value = ciborium::from_reader(Cursor::new(bytes)).ok()?;
    match value {
        Value::Map(entries) => Some(entries),
        _ => None,
    }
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
            let mut up_option = None;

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
                if let Some(opt_entries) = cbor_map_get_int(&entries, 7).and_then(cbor_as_map) {
                    up_option = cbor_map_get_text(opt_entries, "up").and_then(cbor_as_bool);
                }
            }

            let subtitle = match (user_label, rp_name) {
                (Some(user), _) => Some(format!("Register: {user}")),
                (None, Some(name)) if rp_id.as_deref() != Some(name.as_str()) => {
                    Some(format!("Register: {name}"))
                },
                _ => Some("Create passkey / register key".to_string()),
            };
            InspectedCommand {
                operation: CtapOperation::MakeCredential,
                requires_prompt: up_option != Some(false),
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

    /// Processes a single 64-byte CTAPHID packet, returning a completed
    /// [`CtapHidMessage`] when all payload bytes have arrived.
    pub fn push_packet(&mut self, pkt: &[u8; HID_REPORT_LEN]) -> Option<CtapHidMessage> {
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
                return Some(CtapHidMessage {
                    cid,
                    cmd,
                    payload: pkt[INIT_HEADER_LEN..INIT_HEADER_LEN + expected_len].to_vec(),
                });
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
            if entry.data.len() >= entry.expected_len {
                let completed = self
                    .in_flight
                    .remove(&cid)
                    .expect("entry just verified present");
                Some(CtapHidMessage {
                    cid,
                    cmd: completed.cmd,
                    payload: completed.data,
                })
            } else {
                entry.next_seq = entry.next_seq.saturating_add(1);
                None
            }
        }
    }
}

#[derive(Debug)]
struct ActiveTransaction {
    prompt: TouchPromptInfo,
    prompt_shown: bool,
    cancelled: bool,
    response_remaining: Option<usize>,
    response_next_seq: u8,
    order: u64,
}

/// Bidirectional CTAPHID tracker driving touch-prompt open/close lifecycle.
#[derive(Debug, Default)]
pub struct CtapHidTracker {
    host_reassembler: CtapHidReassembler,
    active: HashMap<u32, ActiveTransaction>,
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
        if let Some((&oldest_cid, _)) = self.active.iter().min_by_key(|(_, tx)| tx.order) {
            self.active.remove(&oldest_cid);
        }
    }

    /// Returns the most recently prompted active channel ID, if any.
    pub fn active_prompt_cid(&self) -> Option<u32> {
        self.active
            .iter()
            .filter(|(_, tx)| tx.prompt_shown)
            .max_by_key(|(_, tx)| tx.order)
            .map(|(&cid, _)| cid)
    }

    /// Marks `cid` as cancelled after sending `CTAPHID_CANCEL` so any racing
    /// `KEEPALIVE(UPNEEDED)` packet already buffered from the key does not
    /// re-open the prompt before the cancellation reply arrives.
    pub fn mark_cancelled(&mut self, cid: u32) -> bool {
        self.host_reassembler.clear_cid(cid);
        if let Some(tx) = self.active.get_mut(&cid) {
            let was_prompted = tx.prompt_shown;
            tx.prompt_shown = false;
            tx.cancelled = true;
            return was_prompted;
        }
        false
    }

    /// Clears tracked state for `cid`, returning `true` if a prompt was active.
    pub fn clear_cid(&mut self, cid: u32) -> bool {
        self.host_reassembler.clear_cid(cid);
        self.active.remove(&cid).is_some_and(|tx| tx.prompt_shown)
    }

    /// Clears all tracked state (e.g. on key unplug or socket disconnect) and
    /// returns the CIDs that had an active prompt.
    pub fn clear_all(&mut self) -> Vec<u32> {
        self.host_reassembler.clear_all();
        let prompted: Vec<u32> = self
            .active
            .iter()
            .filter_map(|(&cid, tx)| tx.prompt_shown.then_some(cid))
            .collect();
        self.active.clear();
        prompted
    }

    /// Observes a 64-byte packet flowing from the remote host (`/dev/uhid`) to
    /// the local security key.
    pub fn on_host_packet(&mut self, pkt: &[u8; HID_REPORT_LEN]) -> Option<TrackerEvent> {
        let cid = extract_cid(pkt);
        if cid == 0 {
            return None;
        }
        if pkt[4] == CTAPHID_CANCEL {
            let was_prompted = self.mark_cancelled(cid);
            return was_prompted.then_some(TrackerEvent::ClosePrompt { cid });
        }

        let msg = self.host_reassembler.push_packet(pkt)?;
        let inspected = inspect_host_message(&msg)?;

        self.evict_if_full(cid);
        let order = self.next_order;
        self.next_order = self.next_order.wrapping_add(1);
        let prompt = inspected.prompt.clone();
        let prev_was_prompted = self
            .active
            .insert(
                cid,
                ActiveTransaction {
                    prompt: inspected.prompt,
                    prompt_shown: inspected.requires_prompt,
                    cancelled: false,
                    response_remaining: None,
                    response_next_seq: 0,
                    order,
                },
            )
            .is_some_and(|prev| prev.prompt_shown);

        if inspected.requires_prompt {
            Some(TrackerEvent::ShowPrompt(prompt))
        } else if prev_was_prompted {
            Some(TrackerEvent::ClosePrompt { cid })
        } else {
            None
        }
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
                        if !tx.prompt_shown {
                            tx.prompt_shown = true;
                            return Some(TrackerEvent::ShowPrompt(tx.prompt.clone()));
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
                            prompt_shown: true,
                            cancelled: false,
                            response_remaining: None,
                            response_next_seq: 0,
                            order,
                        },
                    );
                    return Some(TrackerEvent::ShowPrompt(prompt));
                }
                return None;
            }

            if matches!(cmd, CTAPHID_CBOR | CTAPHID_MSG | CTAPHID_ERROR) {
                if bcnt <= INIT_DATA_LEN || bcnt > MAX_CTAPHID_PAYLOAD {
                    let was_prompted = self.active.remove(&cid).is_some_and(|tx| tx.prompt_shown);
                    return was_prompted.then_some(TrackerEvent::ClosePrompt { cid });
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
                let was_prompted = self
                    .active
                    .remove(&cid)
                    .is_some_and(|removed| removed.prompt_shown);
                return was_prompted.then_some(TrackerEvent::ClosePrompt { cid });
            }
            let next_remaining = remaining.saturating_sub(CONT_DATA_LEN);
            if next_remaining == 0 {
                let was_prompted = self
                    .active
                    .remove(&cid)
                    .is_some_and(|removed| removed.prompt_shown);
                return was_prompted.then_some(TrackerEvent::ClosePrompt { cid });
            }
            tx.response_remaining = Some(next_remaining);
            tx.response_next_seq = tx.response_next_seq.saturating_add(1);
            None
        }
    }
}
