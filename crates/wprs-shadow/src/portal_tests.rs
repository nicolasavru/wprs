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

use std::collections::HashMap;

use super::*;

#[test]
fn sender_and_request_object_paths_format_and_validate() {
    assert_eq!(sender_path_segment(":1.42").expect("valid"), "1_42");
    assert_eq!(
        request_object_path(":1.105", "wprs_req_abc123").expect("valid"),
        "/org/freedesktop/portal/desktop/request/1_105/wprs_req_abc123"
    );
    assert!(sender_path_segment("").is_err());
    assert!(sender_path_segment(":1/bad").is_err());
    assert!(request_object_path(":1.2", "").is_err());
    assert!(request_object_path(":1.2", "bad-token").is_err());
}

#[test]
fn decide_start_outcome_handles_rotation_and_stale_token_retry() {
    // Rotated token should be persisted.
    assert_eq!(
        decide_start_outcome(true, true, false, Some("tok-v2"), Some("tok-v1")),
        StartDecision::Accept {
            persist_token: Some("tok-v2".to_string()),
        }
    );
    // Unchanged token skips redundant write.
    assert_eq!(
        decide_start_outcome(true, true, false, Some("tok-v1"), Some("tok-v1")),
        StartDecision::Accept {
            persist_token: None,
        }
    );
    // Stale token returning zero streams retries interactively once.
    assert_eq!(
        decide_start_outcome(true, true, true, None, Some("tok-v1")),
        StartDecision::RetryInteractiveAfterDelete
    );
    // Stale token returning zero streams in --no-interactive fails loudly.
    assert_eq!(
        decide_start_outcome(true, false, true, None, Some("tok-v1")),
        StartDecision::FailNoStreamsNonInteractive
    );
    // Fresh interactive run returning zero streams does not loop.
    assert_eq!(
        decide_start_outcome(false, true, true, None, None),
        StartDecision::FailNoStreams
    );
}

#[test]
fn parse_start_streams_and_restore_token_from_variants() {
    let mut stream_props: HashMap<String, OwnedVariant> = HashMap::new();
    stream_props.insert(
        "id".to_string(),
        OwnedVariant::try_from(Variant::from("DP-1")).expect("str variant"),
    );
    stream_props.insert(
        "mapping_id".to_string(),
        OwnedVariant::try_from(Variant::from("map-dp1")).expect("str variant"),
    );
    stream_props.insert(
        "object.serial".to_string(),
        OwnedVariant::try_from(Variant::from(777u64)).expect("u64 variant"),
    );
    stream_props.insert(
        "position".to_string(),
        OwnedVariant::try_from(Variant::from((1920i32, 0i32))).expect("pos variant"),
    );
    stream_props.insert(
        "size".to_string(),
        OwnedVariant::try_from(Variant::from((2560i32, 1440i32))).expect("size variant"),
    );
    stream_props.insert(
        "source_type".to_string(),
        OwnedVariant::try_from(Variant::from(1u32)).expect("u32 variant"),
    );

    let streams_val = vec![(55u32, stream_props)];
    let mut results: HashMap<String, OwnedVariant> = HashMap::new();
    results.insert(
        "streams".to_string(),
        OwnedVariant::try_from(Variant::from(streams_val)).expect("streams variant"),
    );
    results.insert(
        "restore_token".to_string(),
        OwnedVariant::try_from(Variant::from("tok-abc")).expect("token variant"),
    );

    let parsed = parse_start_streams(&results).expect("parse streams");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].node_id, 55);
    assert_eq!(parsed[0].object_serial, Some(777));
    assert_eq!(parsed[0].id.as_deref(), Some("DP-1"));
    assert_eq!(parsed[0].mapping_id.as_deref(), Some("map-dp1"));
    assert_eq!(parsed[0].position, Some((1920, 0)));
    assert_eq!(parsed[0].size, Some((2560, 1440)));
    assert_eq!(parsed[0].source_type, Some(1));
    assert_eq!(parsed[0].display_label(), "DP-1");
    assert_eq!(parse_restore_token(&results).as_deref(), Some("tok-abc"));
}

#[test]
fn classify_response_code_distinguishes_ok_and_errors() {
    assert_eq!(classify_response_code(0), Ok(()));
    assert_eq!(classify_response_code(1), Err(1));
    assert_eq!(classify_response_code(2), Err(2));
}
