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

//! Kani bounded model-checking proofs for CTAPHID/CTAP2 command allowlisting,
//! packet reassembly bounds, CBOR nesting depth enforcement, and display-text
//! spoofing sanitization.

use ciborium::Value;

use super::CTAP2_CMD_CLIENT_PIN;
use super::CTAP2_CMD_GET_ASSERTION;
use super::CTAP2_CMD_GET_INFO;
use super::CTAP2_CMD_GET_NEXT_ASSERTION;
use super::CTAP2_CMD_MAKE_CREDENTIAL;
use super::CTAP2_CMD_SELECTION;
use super::CTAPHID_CANCEL;
use super::CTAPHID_CBOR;
use super::CTAPHID_ERR_INVALID_CMD;
use super::CTAPHID_ERR_INVALID_LEN;
use super::CTAPHID_ERROR;
use super::CTAPHID_INIT;
use super::CTAPHID_LOCK;
use super::CTAPHID_MSG;
use super::CTAPHID_PING;
use super::CTAPHID_VENDOR_FIRST;
use super::CTAPHID_VENDOR_LAST;
use super::CTAPHID_WINK;
use super::CommandPolicy;
use super::CtapHidReassembler;
use super::CtapOperation;
use super::INIT_DATA_LEN;
use super::INIT_PACKET_FLAG;
use super::MAX_CONCURRENT_CIDS;
use super::MAX_CONSECUTIVE_PIN_ERRORS;
use super::MAX_CTAP2_CBOR_DEPTH;
use super::MAX_CTAPHID_PAYLOAD;
use super::U2F_AUTH_CHECK_ONLY;
use super::U2F_AUTH_DONT_ENFORCE_UP;
use super::U2F_INS_AUTHENTICATE;
use super::U2F_INS_REGISTER;
use super::build_cancel_packet;
use super::build_error_packet;
use super::cbor_value_exceeds_depth;
use super::check_init_command_policy;
use super::extract_cid;
use super::inspect_u2f_apdu;
use super::is_forbidden_display_char;
use super::sanitize_display_text;
use crate::protocol::HID_REPORT_LEN;

const KANI_MAP_CAP: usize = 4;

/// Fixed-capacity map substituting `std::collections::HashMap` exclusively
/// under `#[cfg(kani)]` so `CtapHidReassembler` runs without SipHash/getrandom.
#[derive(Debug)]
pub(super) struct KaniMap<K, V> {
    slots: [Option<(K, V)>; KANI_MAP_CAP],
}

impl<K, V> Default for KaniMap<K, V> {
    fn default() -> Self {
        Self {
            slots: [const { None }; KANI_MAP_CAP],
        }
    }
}

impl<K: Eq, V> KaniMap<K, V> {
    pub(super) fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub(super) fn contains_key(&self, key: &K) -> bool {
        self.slots
            .iter()
            .any(|slot| matches!(slot, Some((k, _)) if k == key))
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        for slot in &self.slots {
            if let Some((k, v)) = slot
                && k == key
            {
                return Some(v);
            }
        }
        None
    }

    pub(super) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        for slot in &mut self.slots {
            if let Some((k, v)) = slot
                && k == key
            {
                return Some(v);
            }
        }
        None
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        for slot in &mut self.slots {
            if let Some((k, v)) = slot
                && *k == key
            {
                return Some(std::mem::replace(v, value));
            }
        }
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some((key, value));
                return None;
            }
        }
        panic!("KaniMap capacity exceeded ({KANI_MAP_CAP})");
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        for slot in &mut self.slots {
            if matches!(slot, Some((k, _)) if k == key) {
                return slot.take().map(|(_, v)| v);
            }
        }
        None
    }

    pub(super) fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(k, v)| (k, v)))
    }
}

#[kani::proof]
fn verify_ctaphid_ctap2_command_allowlist_full_domain() {
    let cmd: u8 = kani::any();
    let bcnt: usize = kani::any();
    let cbor_cmd: Option<u8> = if kani::any() { Some(kani::any()) } else { None };
    let policy = CommandPolicy {
        allow_client_pin: kani::any(),
        allow_admin_commands: kani::any(),
    };
    let pin_errors: u8 = kani::any();

    let res = check_init_command_policy(cmd, bcnt, cbor_cmd, policy, pin_errors);

    // Oversized payloads are unconditionally rejected regardless of policy.
    if bcnt > MAX_CTAPHID_PAYLOAD {
        assert_eq!(res.unwrap_err().0, CTAPHID_ERR_INVALID_LEN);
        return;
    }

    // Empty CBOR payload or missing CTAP2 subcommand byte is always rejected.
    if cmd == CTAPHID_CBOR && (bcnt == 0 || cbor_cmd.is_none()) {
        assert_eq!(res.unwrap_err().0, CTAPHID_ERR_INVALID_LEN);
        return;
    }

    // Under default policy (`!allow_client_pin && !allow_admin_commands`),
    // ONLY the explicit transport commands and 5 non-admin CTAP2 commands pass.
    if !policy.allow_client_pin && !policy.allow_admin_commands {
        let allowed_default = matches!(
            cmd,
            CTAPHID_PING | CTAPHID_MSG | CTAPHID_INIT | CTAPHID_WINK | CTAPHID_CANCEL
        ) || (cmd == CTAPHID_CBOR
            && matches!(
                cbor_cmd,
                Some(
                    CTAP2_CMD_MAKE_CREDENTIAL
                        | CTAP2_CMD_GET_ASSERTION
                        | CTAP2_CMD_GET_INFO
                        | CTAP2_CMD_GET_NEXT_ASSERTION
                        | CTAP2_CMD_SELECTION
                )
            ));
        assert_eq!(res.is_ok(), allowed_default);
        if !allowed_default {
            assert_eq!(res.unwrap_err().0, CTAPHID_ERR_INVALID_CMD);
        }
    }

    // Vendor commands and `CTAPHID_LOCK` are NEVER allowed without
    // `allow_admin_commands`.
    if !policy.allow_admin_commands
        && (cmd == CTAPHID_LOCK || (CTAPHID_VENDOR_FIRST..=CTAPHID_VENDOR_LAST).contains(&cmd))
    {
        assert_eq!(res.unwrap_err().0, CTAPHID_ERR_INVALID_CMD);
    }

    // With `allow_client_pin` and without `allow_admin_commands`, ClientPIN is
    // strictly gated on `pin_errors < MAX_CONSECUTIVE_PIN_ERRORS`.
    if cmd == CTAPHID_CBOR
        && cbor_cmd == Some(CTAP2_CMD_CLIENT_PIN)
        && policy.allow_client_pin
        && !policy.allow_admin_commands
    {
        assert_eq!(res.is_ok(), pin_errors < MAX_CONSECUTIVE_PIN_ERRORS);
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_ctaphid_packet_helpers_and_reassembly_bounds() {
    let cid: u32 = kani::any();
    let err_code: u8 = kani::any();
    let cancel_pkt = build_cancel_packet(cid);
    assert_eq!(extract_cid(&cancel_pkt), cid);
    assert_eq!(cancel_pkt[4], CTAPHID_CANCEL);

    let err_pkt = build_error_packet(cid, err_code);
    assert_eq!(extract_cid(&err_pkt), cid);
    assert_eq!(err_pkt[4], CTAPHID_ERROR);
    assert_eq!(u16::from_be_bytes([err_pkt[5], err_pkt[6]]), 1);
    assert_eq!(err_pkt[7], err_code);

    // Reassembler rejects CID 0 and oversized `bcnt > MAX_CTAPHID_PAYLOAD`,
    // and completes single-packet messages (`bcnt <= INIT_DATA_LEN`) with
    // exact payload length while keeping `in_flight_len() <= MAX_CONCURRENT_CIDS`.
    let mut reasm = CtapHidReassembler::new();
    let mut pkt = [0u8; HID_REPORT_LEN];
    let cid_be = cid.to_be_bytes();
    pkt[0] = cid_be[0];
    pkt[1] = cid_be[1];
    pkt[2] = cid_be[2];
    pkt[3] = cid_be[3];
    let cmd: u8 = kani::any();
    pkt[4] = cmd | INIT_PACKET_FLAG;
    let bcnt: u16 = kani::any();
    // Test either single-packet (`<= 4` to keep CBMC copy tiny) or oversized
    // (`> MAX_CTAPHID_PAYLOAD`), plus 2-packet (`INIT_DATA_LEN + 1`).
    let mode: u8 = kani::any();
    let chosen_bcnt: u16 = match mode % 3 {
        0 => {
            kani::assume(usize::from(bcnt) <= 4);
            bcnt
        },
        1 => {
            kani::assume(usize::from(bcnt) > MAX_CTAPHID_PAYLOAD);
            bcnt
        },
        _ => (INIT_DATA_LEN + 2) as u16,
    };
    let bcnt_be = chosen_bcnt.to_be_bytes();
    pkt[5] = bcnt_be[0];
    pkt[6] = bcnt_be[1];

    let out = reasm.push_packet_with_raw(&pkt);
    assert!(reasm.in_flight_len() <= MAX_CONCURRENT_CIDS);
    if cid == 0 || usize::from(chosen_bcnt) > MAX_CTAPHID_PAYLOAD {
        assert!(out.is_none());
        assert_eq!(reasm.in_flight_len(), 0);
    } else if usize::from(chosen_bcnt) <= INIT_DATA_LEN {
        let (msg, raw_pkts) = out.expect("single-packet message must complete immediately");
        assert_eq!(msg.cid, cid);
        assert_eq!(msg.cmd, pkt[4]);
        assert_eq!(msg.payload.len(), usize::from(chosen_bcnt));
        assert_eq!(raw_pkts.len(), 1);
        assert_eq!(reasm.in_flight_len(), 0);
    } else {
        assert!(out.is_none());
        assert_eq!(reasm.in_flight_len(), 1);
        // Continuation with wrong sequence number drops the partial assembly;
        // sequence 0 completes it with exact `expected_len` bytes.
        let mut cont = [0u8; HID_REPORT_LEN];
        cont[0..4].copy_from_slice(&cid_be);
        let seq: u8 = kani::any();
        kani::assume(seq < INIT_PACKET_FLAG);
        cont[4] = seq;
        let out2 = reasm.push_packet_with_raw(&cont);
        assert_eq!(reasm.in_flight_len(), 0);
        if seq == 0 {
            let (msg, raw_pkts) = out2.expect("seq 0 continuation must complete 2-packet message");
            assert_eq!(msg.payload.len(), usize::from(chosen_bcnt));
            assert_eq!(raw_pkts.len(), 2);
        } else {
            assert!(out2.is_none());
        }
    }
}

const KANI_CBOR_STACK_CAP: usize = 4;

/// Fixed-capacity DFS stack substituting the temporary `Vec` inside
/// `cbor_value_exceeds_depth` exclusively under `#[cfg(kani)]`.
pub(super) struct KaniCborStack<'a> {
    items: [Option<(&'a Value, usize)>; KANI_CBOR_STACK_CAP],
    len: usize,
}

impl<'a> KaniCborStack<'a> {
    pub(super) const fn new() -> Self {
        Self {
            items: [None; KANI_CBOR_STACK_CAP],
            len: 0,
        }
    }

    pub(super) fn push(&mut self, item: (&'a Value, usize)) {
        assert!(
            self.len < KANI_CBOR_STACK_CAP,
            "KaniCborStack capacity exceeded"
        );
        self.items[self.len] = Some(item);
        self.len += 1;
    }

    pub(super) fn pop(&mut self) -> Option<(&'a Value, usize)> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.items[self.len].take()
    }
}

#[kani::proof]
#[kani::unwind(3)]
fn verify_cbor_depth_guard_leaf_and_tag() {
    let start_depth: usize = kani::any();
    kani::assume(start_depth <= MAX_CTAP2_CBOR_DEPTH + 4);

    if kani::any() {
        let leaf = Value::Integer(1.into());
        assert_eq!(
            cbor_value_exceeds_depth(&leaf, start_depth),
            start_depth > MAX_CTAP2_CBOR_DEPTH
        );
    } else {
        let tagged = Value::Tag(1, Box::new(Value::Integer(1.into())));
        assert_eq!(
            cbor_value_exceeds_depth(&tagged, start_depth),
            start_depth + 1 > MAX_CTAP2_CBOR_DEPTH
        );
        std::mem::forget(tagged);
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_cbor_depth_guard_array_and_map() {
    let start_depth: usize = kani::any();
    kani::assume(start_depth <= MAX_CTAP2_CBOR_DEPTH + 4);

    if kani::any() {
        let arr = Value::Array(vec![Value::Integer(1.into())]);
        assert_eq!(
            cbor_value_exceeds_depth(&arr, start_depth),
            start_depth + 1 > MAX_CTAP2_CBOR_DEPTH
        );
        std::mem::forget(arr);
    } else {
        let map = Value::Map(vec![(Value::Integer(1.into()), Value::Integer(2.into()))]);
        assert_eq!(
            cbor_value_exceeds_depth(&map, start_depth),
            start_depth + 1 > MAX_CTAP2_CBOR_DEPTH
        );
        std::mem::forget(map);
    }
}

#[kani::proof]
fn verify_u2f_apdu_prompt_classification() {
    let cid: u32 = kani::any();
    let cla: u8 = kani::any();
    let ins: u8 = kani::any();
    let p1: u8 = kani::any();
    let p2: u8 = kani::any();
    let payload = [cla, ins, p1, p2];
    let inspected = inspect_u2f_apdu(cid, &payload);
    assert_eq!(inspected.prompt.cid, cid);
    match ins {
        U2F_INS_REGISTER => {
            assert_eq!(inspected.operation, CtapOperation::U2fRegister);
            assert!(inspected.requires_prompt);
        },
        U2F_INS_AUTHENTICATE => {
            assert_eq!(inspected.operation, CtapOperation::U2fAuthenticate);
            assert_eq!(
                inspected.requires_prompt,
                !matches!(p1, U2F_AUTH_CHECK_ONLY | U2F_AUTH_DONT_ENFORCE_UP)
            );
        },
        _ => {
            assert!(!inspected.requires_prompt);
        },
    }
}

#[kani::proof]
fn verify_is_forbidden_display_char_full_domain() {
    let ch: char = kani::any();
    if ch.is_control()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
    {
        assert!(is_forbidden_display_char(ch));
    } else {
        assert!(!is_forbidden_display_char(ch));
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_sanitize_display_text_strips_bidi_control_and_caps_len() {
    let max_chars: usize = kani::any();
    kani::assume(max_chars <= 2);
    let cleaned = sanitize_display_text("\u{202E}a\0b", max_chars);
    assert!(cleaned.len() <= max_chars);
    assert!(!cleaned.chars().any(is_forbidden_display_char));
}
