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

use super::*;

fn fragment_ctaphid(cid: u32, cmd: u8, payload: &[u8]) -> Vec<[u8; HID_REPORT_LEN]> {
    assert!(payload.len() <= MAX_CTAPHID_PAYLOAD);
    let mut packets = Vec::new();
    let mut init = [0u8; HID_REPORT_LEN];
    init[0..4].copy_from_slice(&cid.to_be_bytes());
    init[4] = cmd;
    init[5..7].copy_from_slice(&(payload.len() as u16).to_be_bytes());
    let first = payload.len().min(INIT_DATA_LEN);
    init[INIT_HEADER_LEN..INIT_HEADER_LEN + first].copy_from_slice(&payload[..first]);
    packets.push(init);

    let mut offset = first;
    let mut seq = 0u8;
    while offset < payload.len() {
        let mut cont = [0u8; HID_REPORT_LEN];
        cont[0..4].copy_from_slice(&cid.to_be_bytes());
        cont[4] = seq;
        let chunk = (payload.len() - offset).min(CONT_DATA_LEN);
        cont[CONT_HEADER_LEN..CONT_HEADER_LEN + chunk]
            .copy_from_slice(&payload[offset..offset + chunk]);
        packets.push(cont);
        offset += chunk;
        seq += 1;
    }
    packets
}

fn encode_cbor_cmd(cmd_byte: u8, map_entries: Vec<(Value, Value)>) -> Vec<u8> {
    let mut out = vec![cmd_byte];
    ciborium::into_writer(&Value::Map(map_entries), &mut out).unwrap();
    out
}

#[test]
fn reassembler_handles_single_multi_and_max_payload() {
    let mut reasm = CtapHidReassembler::new();

    // Single-packet message.
    let single = fragment_ctaphid(0x0102_0304, CTAPHID_PING, b"hello");
    assert_eq!(single.len(), 1);
    let msg = reasm.push_packet(&single[0]).unwrap();
    assert_eq!(msg.cid, 0x0102_0304);
    assert_eq!(msg.cmd, CTAPHID_PING);
    assert_eq!(msg.payload, b"hello");

    // Maximum payload (7609 bytes = 1 init + 128 continuations).
    let max_payload: Vec<u8> = (0..MAX_CTAPHID_PAYLOAD).map(|i| (i & 0xFF) as u8).collect();
    let pkts = fragment_ctaphid(0x1122_3344, CTAPHID_CBOR, &max_payload);
    assert_eq!(pkts.len(), 129);
    for pkt in &pkts[..pkts.len() - 1] {
        assert!(reasm.push_packet(pkt).is_none());
    }
    let msg = reasm.push_packet(pkts.last().unwrap()).unwrap();
    assert_eq!(msg.cid, 0x1122_3344);
    assert_eq!(msg.cmd, CTAPHID_CBOR);
    assert_eq!(msg.payload, max_payload);
    assert_eq!(reasm.in_flight_len(), 0);
}

#[test]
fn reassembler_rejects_invalid_packets_and_bounds_cids() {
    let mut reasm = CtapHidReassembler::new();

    // CID == 0 ignored.
    let zero_cid = fragment_ctaphid(0, CTAPHID_PING, b"x");
    assert!(reasm.push_packet(&zero_cid[0]).is_none());

    // Oversized bcnt > 7609 rejected.
    let mut oversized = [0u8; HID_REPORT_LEN];
    oversized[0..4].copy_from_slice(&1u32.to_be_bytes());
    oversized[4] = CTAPHID_CBOR;
    oversized[5..7].copy_from_slice(&((MAX_CTAPHID_PAYLOAD + 1) as u16).to_be_bytes());
    assert!(reasm.push_packet(&oversized).is_none());
    assert_eq!(reasm.in_flight_len(), 0);

    // Out-of-order seq drops the in-flight assembly.
    let pkts = fragment_ctaphid(7, CTAPHID_CBOR, &[0xAA; 120]);
    assert!(reasm.push_packet(&pkts[0]).is_none());
    assert!(reasm.push_packet(&pkts[2]).is_none()); // seq 1 instead of 0
    assert_eq!(reasm.in_flight_len(), 0);

    // Concurrent CID table stays bounded at MAX_CONCURRENT_CIDS.
    for cid in 1..=(MAX_CONCURRENT_CIDS as u32 + 5) {
        let partial = fragment_ctaphid(cid, CTAPHID_CBOR, &[0x55; 100]);
        assert!(reasm.push_packet(&partial[0]).is_none());
    }
    assert_eq!(reasm.in_flight_len(), MAX_CONCURRENT_CIDS);
}

#[test]
fn cbor_make_credential_extracts_rpid_and_user_across_packets() {
    let payload = encode_cbor_cmd(
        CTAP2_CMD_MAKE_CREDENTIAL,
        vec![
            (Value::Integer(1.into()), Value::Bytes(vec![0x11; 32])),
            (
                Value::Integer(2.into()),
                Value::Map(vec![
                    (
                        Value::Text("id".to_string()),
                        Value::Text("github.com".to_string()),
                    ),
                    (
                        Value::Text("name".to_string()),
                        Value::Text("GitHub".to_string()),
                    ),
                ]),
            ),
            (
                Value::Integer(3.into()),
                Value::Map(vec![
                    (
                        Value::Text("id".to_string()),
                        Value::Bytes(vec![1, 2, 3, 4]),
                    ),
                    (
                        Value::Text("name".to_string()),
                        Value::Text("alice@example.com".to_string()),
                    ),
                ]),
            ),
        ],
    );
    assert!(payload.len() > INIT_DATA_LEN);

    let mut tracker = CtapHidTracker::new();
    let pkts = fragment_ctaphid(0x0000_0042, CTAPHID_CBOR, &payload);
    let mut shown = None;
    for pkt in &pkts {
        if let Some(ev) = tracker.on_host_packet(pkt) {
            shown = Some(ev);
        }
    }
    let Some(TrackerEvent::ShowPrompt(info)) = shown else {
        panic!("expected ShowPrompt for MakeCredential");
    };
    assert_eq!(info.cid, 0x42);
    assert_eq!(info.operation, CtapOperation::MakeCredential);
    assert_eq!(info.rp_id.as_deref(), Some("github.com"));
    assert_eq!(
        info.subtitle.as_deref(),
        Some("Register: alice@example.com")
    );
    assert_eq!(tracker.active_prompt_cid(), Some(0x42));

    // Multi-packet CBOR response must keep prompt open until final packet.
    let resp_pkts = fragment_ctaphid(0x42, CTAPHID_CBOR, &[0x00; 200]);
    assert!(resp_pkts.len() >= 3);
    for pkt in &resp_pkts[..resp_pkts.len() - 1] {
        assert_eq!(tracker.on_device_packet(pkt), None);
    }
    assert_eq!(
        tracker.on_device_packet(resp_pkts.last().unwrap()),
        Some(TrackerEvent::ClosePrompt { cid: 0x42 }),
    );
    assert_eq!(tracker.active_prompt_cid(), None);
}

#[test]
fn cbor_get_assertion_respects_up_option() {
    // Silent pre-flight (`options.up = false`) must NOT prompt.
    let silent_payload = encode_cbor_cmd(
        CTAP2_CMD_GET_ASSERTION,
        vec![
            (
                Value::Integer(1.into()),
                Value::Text("example.org".to_string()),
            ),
            (
                Value::Integer(5.into()),
                Value::Map(vec![(Value::Text("up".to_string()), Value::Bool(false))]),
            ),
        ],
    );
    let mut tracker = CtapHidTracker::new();
    for pkt in fragment_ctaphid(0x10, CTAPHID_CBOR, &silent_payload) {
        assert_eq!(tracker.on_host_packet(&pkt), None);
    }
    assert_eq!(tracker.active_prompt_cid(), None);

    // Real assertion (default `up` omitted) MUST prompt with sanitized rpId.
    let real_payload = encode_cbor_cmd(
        CTAP2_CMD_GET_ASSERTION,
        vec![(
            Value::Integer(1.into()),
            Value::Text("accounts.\u{202E}example.org\n\x07".to_string()),
        )],
    );
    let pkts = fragment_ctaphid(0x11, CTAPHID_CBOR, &real_payload);
    let ev = tracker.on_host_packet(&pkts[0]);
    let Some(TrackerEvent::ShowPrompt(info)) = ev else {
        panic!("expected ShowPrompt for GetAssertion");
    };
    assert_eq!(info.operation, CtapOperation::GetAssertion);
    assert_eq!(info.rp_id.as_deref(), Some("accounts.example.org"));

    // Host CANCEL closes prompt immediately.
    assert_eq!(
        tracker.on_host_packet(&build_cancel_packet(0x11)),
        Some(TrackerEvent::ClosePrompt { cid: 0x11 }),
    );
    assert_eq!(tracker.active_prompt_cid(), None);
}

#[test]
fn silent_ctap2_ops_and_keepalive_upneeded_escalation() {
    let mut tracker = CtapHidTracker::new();

    // GetInfo, GetNextAssertion, ClientPIN, CredentialManagement are silent initially.
    for (cid, cmd_byte) in [
        (1, CTAP2_CMD_GET_INFO),
        (2, CTAP2_CMD_GET_NEXT_ASSERTION),
        (3, CTAP2_CMD_CLIENT_PIN),
        (4, CTAP2_CMD_CREDENTIAL_MANAGEMENT),
    ] {
        let pkts = fragment_ctaphid(cid, CTAPHID_CBOR, &[cmd_byte]);
        assert_eq!(tracker.on_host_packet(&pkts[0]), None);
    }

    // KEEPALIVE(PROCESSING) does not prompt.
    let processing = fragment_ctaphid(3, CTAPHID_KEEPALIVE, &[KEEPALIVE_STATUS_PROCESSING]);
    assert_eq!(tracker.on_device_packet(&processing[0]), None);

    // KEEPALIVE(UPNEEDED) escalates ClientPIN on cid 3 to a prompt, once.
    let upneeded = fragment_ctaphid(3, CTAPHID_KEEPALIVE, &[KEEPALIVE_STATUS_UPNEEDED]);
    let Some(TrackerEvent::ShowPrompt(info)) = tracker.on_device_packet(&upneeded[0]) else {
        panic!("expected UPNEEDED to open prompt");
    };
    assert_eq!(info.cid, 3);
    assert_eq!(info.operation, CtapOperation::ClientPin);
    assert_eq!(tracker.on_device_packet(&upneeded[0]), None);

    // CTAPHID_ERROR closes prompt immediately.
    assert_eq!(
        tracker.on_device_packet(&build_error_packet(3, CTAPHID_ERR_OTHER)),
        Some(TrackerEvent::ClosePrompt { cid: 3 }),
    );

    // Reset and Selection prompt immediately.
    let reset = fragment_ctaphid(5, CTAPHID_CBOR, &[CTAP2_CMD_RESET]);
    assert!(matches!(
        tracker.on_host_packet(&reset[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.operation == CtapOperation::Reset
    ));
    let selection = fragment_ctaphid(6, CTAPHID_CBOR, &[CTAP2_CMD_SELECTION]);
    assert!(matches!(
        tracker.on_host_packet(&selection[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.operation == CtapOperation::Selection
    ));
}

#[test]
fn u2f_apdu_prompting_rules() {
    let mut tracker = CtapHidTracker::new();

    // U2F VERSION (INS=0x03) -> silent.
    let ver = fragment_ctaphid(0x20, CTAPHID_MSG, &[0x00, U2F_INS_VERSION, 0x00, 0x00]);
    assert_eq!(tracker.on_host_packet(&ver[0]), None);

    // U2F AUTHENTICATE check-only (P1=0x07) -> silent.
    let check_only = fragment_ctaphid(
        0x21,
        CTAPHID_MSG,
        &[0x00, U2F_INS_AUTHENTICATE, U2F_AUTH_CHECK_ONLY, 0x00],
    );
    assert_eq!(tracker.on_host_packet(&check_only[0]), None);

    // U2F AUTHENTICATE enforce-up (P1=0x03) -> prompt.
    let auth = fragment_ctaphid(0x22, CTAPHID_MSG, &[0x00, U2F_INS_AUTHENTICATE, 0x03, 0x00]);
    assert!(matches!(
        tracker.on_host_packet(&auth[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.operation == CtapOperation::U2fAuthenticate
    ));

    // U2F REGISTER (INS=0x01) -> prompt.
    let reg = fragment_ctaphid(0x23, CTAPHID_MSG, &[0x00, U2F_INS_REGISTER, 0x00, 0x00]);
    assert!(matches!(
        tracker.on_host_packet(&reg[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.operation == CtapOperation::U2fRegister
    ));
}

#[test]
fn sanitize_display_text_and_packet_builders() {
    assert_eq!(
        sanitize_display_text("  \u{202E}evil\x00\x1b[31m  site.com\t\n ", 64),
        "evil[31m site.com",
    );
    assert_eq!(sanitize_display_text("abcdefghij", 8), "abcde...");
    assert_eq!(sanitize_display_text("abc", 0), "");

    let cancel = build_cancel_packet(0xDEAD_BEEF);
    assert_eq!(extract_cid(&cancel), 0xDEAD_BEEF);
    assert_eq!(cancel[4], CTAPHID_CANCEL);
    assert_eq!(&cancel[5..7], &[0, 0]);

    let err = build_error_packet(0xCAFE_BABE, CTAPHID_ERR_OTHER);
    assert_eq!(extract_cid(&err), 0xCAFE_BABE);
    assert_eq!(err[4], CTAPHID_ERROR);
    assert_eq!(&err[5..8], &[0, 1, CTAPHID_ERR_OTHER]);
}

#[test]
fn non_prompt_command_replaces_prompt_and_cancel_suppresses_racing_keepalive() {
    let mut tracker = CtapHidTracker::new();

    // Prompt opens for Reset on cid 0x30.
    let reset = fragment_ctaphid(0x30, CTAPHID_CBOR, &[CTAP2_CMD_RESET]);
    assert!(matches!(
        tracker.on_host_packet(&reset[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.cid == 0x30
    ));

    // A subsequent silent GetInfo on the same cid closes the prior prompt.
    let get_info = fragment_ctaphid(0x30, CTAPHID_CBOR, &[CTAP2_CMD_GET_INFO]);
    assert_eq!(
        tracker.on_host_packet(&get_info[0]),
        Some(TrackerEvent::ClosePrompt { cid: 0x30 }),
    );
    assert_eq!(tracker.active_prompt_cid(), None);

    // Re-open prompt on cid 0x31, then user cancels it.
    let sel = fragment_ctaphid(0x31, CTAPHID_CBOR, &[CTAP2_CMD_SELECTION]);
    assert!(matches!(
        tracker.on_host_packet(&sel[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.cid == 0x31
    ));
    assert!(tracker.mark_cancelled(0x31));

    // Racing KEEPALIVE(UPNEEDED) already in flight from the key must NOT
    // re-open the cancelled prompt.
    let upneeded = fragment_ctaphid(0x31, CTAPHID_KEEPALIVE, &[KEEPALIVE_STATUS_UPNEEDED]);
    assert_eq!(tracker.on_device_packet(&upneeded[0]), None);
    assert_eq!(tracker.active_prompt_cid(), None);

    // Key's cancellation reply clears the cancelled entry cleanly.
    let cancel_reply = fragment_ctaphid(0x31, CTAPHID_CBOR, &[0x2D]);
    assert_eq!(tracker.on_device_packet(&cancel_reply[0]), None);

    // A fresh request on cid 0x31 prompts normally again.
    let next_sel = fragment_ctaphid(0x31, CTAPHID_CBOR, &[CTAP2_CMD_SELECTION]);
    assert!(matches!(
        tracker.on_host_packet(&next_sel[0]),
        Some(TrackerEvent::ShowPrompt(info)) if info.cid == 0x31
    ));
}
