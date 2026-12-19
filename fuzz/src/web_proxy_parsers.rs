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

use std::hint::black_box;
use std::net::IpAddr;
use std::net::Ipv4Addr;

use http::HeaderMap;
use http::HeaderName;
use http::HeaderValue;
use http::Method;
use wprs_web_proxy::desktop_entry;
use wprs_web_proxy::origin;
use wprs_web_proxy::origin::AllowedHosts;
use wprs_web_proxy::rate_limit::LoginRateLimiter;
use wprs_web_proxy::session;
use wprs_web_proxy::session::SessionStore;
use wprs_web_proxy::session_control;
use wprs_web_proxy::ws_bridge;
use wprs_web_session::pam;
use wprs_web_session::protocol as session_proto;

fn parse_headers_from_text(text: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for line in text.lines().take(32) {
        let Some((name_raw, val_raw)) = line.split_once(':') else {
            continue;
        };
        if let Ok(name) = HeaderName::from_bytes(name_raw.trim().as_bytes())
            && let Ok(val) = HeaderValue::from_str(val_raw.trim())
        {
            headers.append(name, val);
        }
    }
    headers
}

fn fuzz_origin_and_ws(data: &[u8]) {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    let headers = parse_headers_from_text(&text);

    let tls_active = (flags & 0x01) != 0;
    let trust_proxy = (flags & 0x02) != 0;
    let scheme = origin::effective_scheme(tls_active, trust_proxy, &headers);
    let peer = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let client_ip = origin::effective_client_ip(peer, trust_proxy, &headers);
    black_box((scheme, client_ip));

    let allowed = if (flags & 0x04) != 0 {
        AllowedHosts::any()
    } else {
        AllowedHosts::loopback_default()
    };
    drop(origin::validate_host(&headers, scheme, &allowed));
    drop(origin::validate_host_and_origin(&headers, scheme, &allowed));
    drop(origin::validate_same_origin(&headers, scheme));

    let mut lines = text.lines();
    let authority = lines.next().unwrap_or("");
    let origin_hdr = lines.next();
    black_box(origin::normalize_allowed_host(authority));
    drop(origin::validate_wt_authority_and_origin(
        authority,
        origin_hdr,
        &allowed,
        Some(8443),
        tls_active,
        trust_proxy,
    ));

    let method = match (flags >> 3) & 0x03 {
        0 => Method::GET,
        1 => Method::POST,
        2 => Method::OPTIONS,
        _ => Method::HEAD,
    };
    drop(ws_bridge::validate_ws_upgrade(&method, &headers));
    black_box(ws_bridge::compute_websocket_accept(authority));
}

fn fuzz_cookies_and_sessions(data: &[u8]) {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    let headers = parse_headers_from_text(&text);
    if let Some(cookie_id) = session::extract_session_cookie(&headers) {
        let mut store = SessionStore::new(60_000, 300_000, 16);
        store.insert_session(cookie_id.to_string(), "alice".to_string(), 1_000);
        assert_eq!(store.validate(cookie_id, 2_000).as_deref(), Some("alice"));
        assert!(store.revoke(cookie_id));
        assert!(store.validate(cookie_id, 2_000).is_none());
    }
    let clean_token: String = text
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    let set_cookie = session::format_set_cookie(&clean_token, (flags & 0x01) != 0, 3600);
    assert!(!set_cookie.contains('\r') && !set_cookie.contains('\n'));
    let clear_cookie = session::format_clear_cookie((flags & 0x01) != 0);
    assert!(!clear_cookie.contains('\r') && !clear_cookie.contains('\n'));
}

fn fuzz_desktop_entries(data: &[u8]) {
    let text = String::from_utf8_lossy(data);
    let (id_part, body) = text.split_once('\n').unwrap_or((&text, ""));
    drop(desktop_entry::validate_desktop_environment(id_part));
    if let Ok(canonical_id) = desktop_entry::validate_desktop_app_id(id_part) {
        assert!(!canonical_id.contains('/'));
        assert!(!canonical_id.contains(".."));
        assert!(!canonical_id.contains('\0'));
    }
    drop(desktop_entry::parse_desktop_exec(body));
    drop(desktop_entry::parse_desktop_entry(id_part, body));
    drop(desktop_entry::parse_apps_config_json(&text, &[]));
    drop(session_control::validate_systemd_unit_name(id_part));
}

fn fuzz_session_protocol_and_rate_limit(data: &[u8]) {
    let Some((&sub, rest)) = data.split_first() else {
        return;
    };
    match sub % 3 {
        0 => {
            if let Ok(req) = session_proto::decode_request(rest) {
                let encoded = session_proto::encode_request(&req)
                    .expect("decoded ControlRequest must encode");
                let reparsed = session_proto::decode_request(encoded.as_bytes())
                    .expect("encoded ControlRequest must round-trip");
                assert_eq!(reparsed, req);
            }
            if let Ok(resp) = session_proto::decode_response(rest) {
                let encoded = session_proto::encode_response(&resp)
                    .expect("decoded ControlResponse must encode");
                let reparsed = session_proto::decode_response(&encoded)
                    .expect("encoded ControlResponse must round-trip");
                assert_eq!(reparsed, resp);
            }
        },
        1 => {
            let text = String::from_utf8_lossy(rest);
            for line in text.lines().take(32) {
                if let Some((k, v)) = pam::parse_pam_env_entry(line) {
                    assert!(!k.is_empty());
                    black_box((k, v));
                }
            }
        },
        _ => {
            let mut limiter = LoginRateLimiter::new(3, 3, 60_000, 8);
            let mut now_ms = 0u64;
            let mut cursor = rest;
            for _ in 0..48 {
                if cursor.len() < 4 {
                    break;
                }
                let ip = IpAddr::V4(Ipv4Addr::new(10, 0, cursor[0] & 0x0F, cursor[1] & 0x0F));
                let dt = u64::from(cursor[2]) * 1_000;
                let acct_len = usize::from(cursor[3] & 0x1F);
                cursor = &cursor[4..];
                let take = acct_len.min(cursor.len());
                let account = String::from_utf8_lossy(&cursor[..take]);
                cursor = &cursor[take..];
                now_ms = now_ms.saturating_add(dt);
                black_box(limiter.check_and_record(ip, &account, now_ms).is_ok());
            }
        },
    }
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 4 {
        0 => fuzz_origin_and_ws(rest),
        1 => fuzz_cookies_and_sessions(rest),
        2 => fuzz_desktop_entries(rest),
        _ => fuzz_session_protocol_and_rate_limit(rest),
    }
}
