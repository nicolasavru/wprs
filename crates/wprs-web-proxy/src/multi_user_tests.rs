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

use wprs_web_session::config::DEFAULT_SESSION_TTL_SECS;

use super::*;

#[test]
fn multi_user_session_store_handles_expiry_eviction_revoke_and_drain() {
    let mut store: MultiUserSessionStore<u32> = MultiUserSessionStore::new(5_000, 12_000, 2);

    assert!(
        store
            .insert_session(
                "c1".to_string(),
                "b1".to_string(),
                "alice".to_string(),
                1000,
                1,
                1_000,
            )
            .is_empty()
    );
    assert!(
        store
            .insert_session(
                "c2".to_string(),
                "b2".to_string(),
                "bob".to_string(),
                1001,
                2,
                2_000,
            )
            .is_empty()
    );
    assert_eq!(store.len(), 2);

    // Touch c1 at t=4_000 so c2 becomes LRU.
    let c1_cancel = match store.validate("c1", 4_000) {
        SessionLookup::Valid(s) => {
            assert_eq!(s.backend_session_id, "b1");
            assert_eq!(s.username, "alice");
            assert_eq!(s.uid, 1000);
            assert_eq!(s.channel, 1);
            assert!(!*s.cancel_rx.borrow());
            s.cancel_rx
        },
        other => panic!("expected Valid, got {other:?}"),
    };

    // Inserting c3 at capacity evicts LRU session c2 and returns it for close.
    let evicted = store.insert_session(
        "c3".to_string(),
        "b3".to_string(),
        "carol".to_string(),
        1002,
        3,
        4_500,
    );
    assert_eq!(evicted, vec![("b2".to_string(), 2)]);
    assert!(matches!(
        store.validate("c2", 4_600),
        SessionLookup::Missing
    ));

    // Idle expiry removes c1, signals its cancellation channel, and returns it.
    match store.validate("c1", 9_100) {
        SessionLookup::Expired {
            backend_session_id,
            channel,
        } => {
            assert_eq!(backend_session_id, "b1");
            assert_eq!(channel, 1);
        },
        other => panic!("expected Expired, got {other:?}"),
    }
    assert!(*c1_cancel.borrow());
    assert_eq!(store.len(), 1);

    // Revoke removes c3 and signals cancellation; drain_all empties remaining sessions.
    let c3_cancel = match store.validate("c3", 9_200) {
        SessionLookup::Valid(s) => s.cancel_rx,
        other => panic!("expected Valid, got {other:?}"),
    };
    assert_eq!(store.revoke("c3"), Some(("b3".to_string(), 3)));
    assert!(*c3_cancel.borrow());
    assert_eq!(store.len(), 0);

    // Custom helper-supplied TTL overrides default store max_ttl_ms (`P10`).
    store.insert_session_with_ttl(
        "c4".to_string(),
        "b4".to_string(),
        "dave".to_string(),
        1003,
        4,
        10_000,
        3_000,
    );
    assert!(matches!(
        store.validate("c4", 12_500),
        SessionLookup::Valid(_)
    ));
    assert_eq!(store.sweep_expired(13_000), vec![("b4".to_string(), 4)]);
    assert_eq!(store.len(), 0);

    store.insert_session(
        "c5".to_string(),
        "b5".to_string(),
        "erin".to_string(),
        1004,
        5,
        23_000,
    );
    assert_eq!(store.drain_all(), vec![("b5".to_string(), 5)]);
    assert_eq!(store.len(), 0);
}

#[test]
fn default_session_ttl_matches_between_helper_and_proxy() {
    assert_eq!(
        DEFAULT_SESSION_TTL_SECS * 1_000,
        DEFAULT_SESSION_MAX_TTL_MS,
        "wprs-web-session and wprs-web-proxy must share identical default absolute session TTLs"
    );
}

#[test]
fn copy_forwarded_request_headers_strips_cookie_and_sets_authoritative_proto() {
    let mut src = HeaderMap::new();
    src.insert(header::HOST, HeaderValue::from_static("wprs.example:8443"));
    src.insert(
        header::ORIGIN,
        HeaderValue::from_static("https://wprs.example:8443"),
    );
    src.insert(
        header::COOKIE,
        HeaderValue::from_static("wprs_session=secret-cookie"),
    );
    src.insert(
        HeaderName::from_static("x-forwarded-proto"),
        HeaderValue::from_static("http"),
    );
    src.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    src.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));

    let mut dst = HeaderMap::new();
    copy_forwarded_request_headers(&src, &mut dst, Scheme::Https, false);

    assert_eq!(dst.get(header::HOST).unwrap(), "wprs.example:8443");
    assert_eq!(
        dst.get(header::ORIGIN).unwrap(),
        "https://wprs.example:8443"
    );
    assert_eq!(dst.get(header::CONTENT_TYPE).unwrap(), "application/json");
    assert_eq!(dst.get("x-forwarded-proto").unwrap(), "https");
    assert!(!dst.contains_key(header::COOKIE));
    assert!(!dst.contains_key(header::CONNECTION));
}

#[test]
fn copy_worker_response_headers_strips_set_cookie_clear_site_data_and_hop_by_hop() {
    let mut src = HeaderMap::new();
    src.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    src.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    src.insert(
        header::SET_COOKIE,
        HeaderValue::from_static("wprs_session=forged; Path=/"),
    );
    src.insert(
        HeaderName::from_static("clear-site-data"),
        HeaderValue::from_static("\"cookies\""),
    );
    src.insert(header::CONNECTION, HeaderValue::from_static("close"));
    src.insert(
        header::TRANSFER_ENCODING,
        HeaderValue::from_static("chunked"),
    );

    let mut dst = HeaderMap::new();
    copy_worker_response_headers(&src, &mut dst);

    assert_eq!(dst.get(header::CONTENT_TYPE).unwrap(), "application/json");
    assert_eq!(dst.get(header::CACHE_CONTROL).unwrap(), "no-store");
    assert!(!dst.contains_key(header::SET_COOKIE));
    assert!(!dst.contains_key("clear-site-data"));
    assert!(!dst.contains_key(header::CONNECTION));
    assert!(!dst.contains_key(header::TRANSFER_ENCODING));
}
