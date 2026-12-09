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

use http::HeaderMap;
use http::HeaderValue;
use http::header;

use super::*;

#[test]
fn session_idle_max_ttl_and_revocation() {
    let mut store = SessionStore::new(10_000, 25_000, 8);
    store.insert_session("tok-1".to_string(), "alice".to_string(), 1_000);

    // Refresh before idle TTL extends idle window.
    assert_eq!(store.validate("tok-1", 9_000).as_deref(), Some("alice"));
    assert_eq!(store.validate("tok-1", 18_000).as_deref(), Some("alice"));

    // Exceeding max TTL expires even if active.
    assert_eq!(store.validate("tok-1", 26_000), None);
    assert_eq!(store.len(), 0);

    // Idle expiry removes session.
    store.insert_session("tok-2".to_string(), "alice".to_string(), 1_000);
    assert_eq!(store.validate("tok-2", 11_000), None);

    // Explicit revocation removes session.
    store.insert_session("tok-3".to_string(), "alice".to_string(), 1_000);
    assert!(store.revoke("tok-3"));
    assert!(!store.revoke("tok-3"));
    assert_eq!(store.validate("tok-3", 2_000), None);
}

#[test]
fn session_store_bounds_capacity_by_evicting_lru() {
    let mut store = SessionStore::new(60_000, 120_000, 2);
    store.insert_session("a".to_string(), "alice".to_string(), 100);
    store.insert_session("b".to_string(), "alice".to_string(), 200);
    // Touch "a" so "b" becomes least recently used.
    assert_eq!(store.validate("a", 300).as_deref(), Some("alice"));

    store.insert_session("c".to_string(), "alice".to_string(), 400);
    assert_eq!(store.len(), 2);
    assert_eq!(store.validate("b", 401), None);
    assert_eq!(store.validate("a", 401).as_deref(), Some("alice"));
    assert_eq!(store.validate("c", 401).as_deref(), Some("alice"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn csprng_session_tokens_are_unique_256_bit_base64url() {
    let mut store = SessionStore::default();
    let t1 = store.create("alice".to_string(), 1_000).unwrap();
    let t2 = store.create("alice".to_string(), 1_000).unwrap();
    assert_ne!(t1, t2);
    // 32 random bytes base64url without padding == 43 chars.
    assert_eq!(t1.len(), 43);
    assert_eq!(t2.len(), 43);
}

#[test]
fn cookie_extract_and_format_helpers() {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::COOKIE,
        HeaderValue::from_static("theme=dark; wprs_session=abc123; foo=bar"),
    );
    assert_eq!(extract_session_cookie(&headers), Some("abc123"));

    let http_cookie = format_set_cookie("abc123", false, 3600);
    assert_eq!(
        http_cookie,
        "wprs_session=abc123; Path=/; HttpOnly; SameSite=Strict; Max-Age=3600"
    );

    let https_cookie = format_set_cookie("abc123", true, 3600);
    assert_eq!(
        https_cookie,
        "wprs_session=abc123; Path=/; HttpOnly; SameSite=Strict; Max-Age=3600; Secure"
    );

    assert_eq!(
        format_clear_cookie(true),
        "wprs_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0; Secure"
    );
}
