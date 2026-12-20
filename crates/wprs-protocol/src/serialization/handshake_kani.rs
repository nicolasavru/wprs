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

//! Kani bounded model-checking proofs for wire handshake state-table invariants.

use super::HandshakeDecision;
use super::TILE_CACHE_RESUME_TOKEN_LEN;
use super::TileCacheConfig;
use super::TileCacheResumeToken;
use super::decide_handshake;
use super::decide_tile_cache_resume;

#[kani::proof]
#[kani::unwind(6)]
fn verify_decide_handshake_state_table() {
    // Bounded symbolic ASCII version strings cover equal/unequal lengths and bytes.
    let c_len: usize = kani::any();
    let s_len: usize = kani::any();
    kani::assume(c_len <= 4 && s_len <= 4);
    let c_bytes: [u8; 4] = kani::any();
    let s_bytes: [u8; 4] = kani::any();
    for b in &c_bytes[..c_len] {
        kani::assume(b.is_ascii());
    }
    for b in &s_bytes[..s_len] {
        kani::assume(b.is_ascii());
    }
    // SAFETY: Every byte in `c_bytes[..c_len]` and `s_bytes[..s_len]` is ASCII.
    let client_version = unsafe { std::str::from_utf8_unchecked(&c_bytes[..c_len]) };
    // SAFETY: Every byte in `s_bytes[..s_len]` is valid ASCII (hence UTF-8).
    let server_version = unsafe { std::str::from_utf8_unchecked(&s_bytes[..s_len]) };

    let client_force: bool = kani::any();
    let server_allow_force_disconnect: bool = kani::any();
    let has_active_peer: bool = kani::any();

    let decision = decide_handshake(
        client_version,
        server_version,
        client_force,
        server_allow_force_disconnect,
        has_active_peer,
    );

    if client_version != server_version {
        assert_eq!(decision, HandshakeDecision::RejectVersionMismatch);
    } else if !has_active_peer {
        assert_eq!(decision, HandshakeDecision::Accept);
    } else if client_force && server_allow_force_disconnect {
        assert_eq!(decision, HandshakeDecision::DisplaceAndAccept);
    } else {
        assert_eq!(decision, HandshakeDecision::RejectAlreadyConnected);
    }
}

#[kani::proof]
fn verify_decide_tile_cache_resume_state_table() {
    let has_live_cache: bool = kani::any();
    let server_config = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    };
    let client_config = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    };
    let server_session_id: [u8; 16] = kani::any();
    let expected_digest: Option<u64> = if kani::any() { Some(kani::any()) } else { None };
    let resume = TileCacheResumeToken {
        session_id: kani::any(),
        last_applied_seq: kani::any(),
        state_digest: kani::any(),
    };

    let decision = decide_tile_cache_resume(
        has_live_cache,
        server_config,
        client_config,
        server_session_id,
        expected_digest,
        resume,
    );

    // Must be invariant under pre-clamping both configs.
    let pre_clamped = decide_tile_cache_resume(
        has_live_cache,
        server_config.clamped(),
        client_config.clamped(),
        server_session_id,
        expected_digest,
        resume,
    );
    assert_eq!(decision, pre_clamped);

    let expected = has_live_cache
        && server_config.clamped().is_enabled()
        && client_config.clamped() == server_config.clamped()
        && server_session_id != [0u8; 16]
        && resume.session_id == server_session_id
        && resume.last_applied_seq > 0
        && expected_digest == Some(resume.state_digest);
    assert_eq!(decision, expected);

    // Negative security/lockstep preconditions must unconditionally reject.
    if !has_live_cache
        || resume.is_none()
        || server_session_id == [0u8; 16]
        || expected_digest.is_none()
        || resume.last_applied_seq == 0
    {
        assert!(!decision);
    }
}

#[kani::proof]
fn verify_tile_cache_resume_token_wire_roundtrip() {
    let token = TileCacheResumeToken {
        session_id: kani::any(),
        last_applied_seq: kani::any(),
        state_digest: kani::any(),
    };
    let encoded = token.to_bytes();
    assert_eq!(TileCacheResumeToken::from_bytes(encoded), token);
    assert_eq!(
        token.is_none(),
        encoded == [0u8; TILE_CACHE_RESUME_TOKEN_LEN]
    );

    let raw: [u8; TILE_CACHE_RESUME_TOKEN_LEN] = kani::any();
    let decoded = TileCacheResumeToken::from_bytes(raw);
    assert_eq!(decoded.to_bytes(), raw);
    assert_eq!(decoded.is_none(), raw == [0u8; TILE_CACHE_RESUME_TOKEN_LEN]);
}
