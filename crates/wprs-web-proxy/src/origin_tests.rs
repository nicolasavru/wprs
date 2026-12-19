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

use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;

use http::HeaderMap;
use http::HeaderValue;
use http::header;

use super::*;

#[test]
fn effective_scheme_ignores_forwarded_proto_unless_trusted() {
    let mut headers = HeaderMap::new();
    headers.insert("x-forwarded-proto", HeaderValue::from_static("https"));

    assert_eq!(effective_scheme(false, false, &headers), Scheme::Http);
    assert_eq!(effective_scheme(true, false, &headers), Scheme::Https);
    assert_eq!(effective_scheme(false, true, &headers), Scheme::Https);

    headers.insert("x-forwarded-proto", HeaderValue::from_static("http, https"));
    assert_eq!(effective_scheme(false, true, &headers), Scheme::Https);

    headers.insert("x-forwarded-proto", HeaderValue::from_static("https, http"));
    assert_eq!(effective_scheme(true, true, &headers), Scheme::Http);

    // Invalid forwarded value falls back to actual local TLS state.
    headers.insert("x-forwarded-proto", HeaderValue::from_static("ftp"));
    assert_eq!(effective_scheme(false, true, &headers), Scheme::Http);
    assert_eq!(effective_scheme(true, true, &headers), Scheme::Https);
}

#[test]
fn effective_client_ip_uses_rightmost_forwarded_ip_only_when_trusted() {
    let peer = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-forwarded-for",
        HeaderValue::from_static("1.2.3.4, 198.51.100.42"),
    );

    assert_eq!(effective_client_ip(peer, false, &headers), peer);
    assert_eq!(
        effective_client_ip(peer, true, &headers),
        IpAddr::V4(Ipv4Addr::new(198, 51, 100, 42))
    );

    headers.insert("x-forwarded-for", HeaderValue::from_static("not-an-ip"));
    assert_eq!(effective_client_ip(peer, true, &headers), peer);

    headers.insert("x-forwarded-for", HeaderValue::from_static("2001:db8::7"));
    assert_eq!(
        effective_client_ip(peer, true, &headers),
        IpAddr::V6(Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 7))
    );
}

#[test]
fn same_origin_accepts_exact_and_default_port_equivalents() {
    let cases = [
        ("example.com", "https://example.com", Scheme::Https),
        ("example.com:443", "https://example.com", Scheme::Https),
        ("example.com", "https://EXAMPLE.COM:443", Scheme::Https),
        ("127.0.0.1:8080", "http://127.0.0.1:8080", Scheme::Http),
        ("localhost:80", "http://localhost", Scheme::Http),
        ("[::1]:8080", "http://[::1]:8080", Scheme::Http),
        ("[2001:DB8::1]:443", "https://[2001:db8::1]", Scheme::Https),
    ];

    for (host, origin, scheme) in cases {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_str(host).unwrap());
        headers.insert(header::ORIGIN, HeaderValue::from_str(origin).unwrap());
        assert_eq!(
            validate_same_origin(&headers, scheme),
            Ok(()),
            "expected match for host={host}, origin={origin}, scheme={scheme:?}"
        );
    }
}

#[test]
fn same_origin_rejects_missing_mismatched_and_malformed_headers() {
    let mut missing_origin = HeaderMap::new();
    missing_origin.insert(header::HOST, HeaderValue::from_static("localhost:8080"));
    assert_eq!(
        validate_same_origin(&missing_origin, Scheme::Http),
        Err(OriginError::MissingOrigin)
    );

    let mut missing_host = HeaderMap::new();
    missing_host.insert(
        header::ORIGIN,
        HeaderValue::from_static("http://localhost:8080"),
    );
    assert_eq!(
        validate_same_origin(&missing_host, Scheme::Http),
        Err(OriginError::MissingHost)
    );

    let reject_cases = [
        (
            "localhost:8080",
            "https://localhost:8080",
            Scheme::Http,
            OriginError::OriginMismatch,
        ),
        (
            "localhost:8080",
            "http://evil.example:8080",
            Scheme::Http,
            OriginError::OriginMismatch,
        ),
        (
            "localhost:8080",
            "http://localhost:9090",
            Scheme::Http,
            OriginError::OriginMismatch,
        ),
        (
            "localhost:8080",
            "null",
            Scheme::Http,
            OriginError::InvalidOrigin,
        ),
        (
            "localhost:8080",
            "http://localhost:8080/",
            Scheme::Http,
            OriginError::InvalidOrigin,
        ),
        (
            "localhost:8080",
            "http://user@localhost:8080",
            Scheme::Http,
            OriginError::InvalidOrigin,
        ),
        (
            "localhost:8080",
            "ws://localhost:8080",
            Scheme::Http,
            OriginError::InvalidOrigin,
        ),
    ];

    for (host, origin, scheme, expected_err) in reject_cases {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_str(host).unwrap());
        headers.insert(header::ORIGIN, HeaderValue::from_str(origin).unwrap());
        assert_eq!(
            validate_same_origin(&headers, scheme),
            Err(expected_err),
            "unexpected result for host={host}, origin={origin}"
        );
    }

    let mut dup_origin = HeaderMap::new();
    dup_origin.insert(header::HOST, HeaderValue::from_static("localhost:8080"));
    dup_origin.append(
        header::ORIGIN,
        HeaderValue::from_static("http://localhost:8080"),
    );
    dup_origin.append(
        header::ORIGIN,
        HeaderValue::from_static("http://evil.example"),
    );
    assert_eq!(
        validate_same_origin(&dup_origin, Scheme::Http),
        Err(OriginError::InvalidOrigin)
    );
}

#[test]
fn allowed_hosts_blocks_dns_rebinding_and_accepts_allowlisted_names() {
    let loopback = AllowedHosts::loopback_default();

    let mut rebind = HeaderMap::new();
    rebind.insert(header::HOST, HeaderValue::from_static("evil.example:8080"));
    rebind.insert(
        header::ORIGIN,
        HeaderValue::from_static("http://evil.example:8080"),
    );
    assert_eq!(
        validate_host(&rebind, Scheme::Http, &loopback),
        Err(OriginError::HostNotAllowed)
    );
    assert_eq!(
        validate_host_and_origin(&rebind, Scheme::Http, &loopback),
        Err(OriginError::HostNotAllowed)
    );

    let mut ok_v6 = HeaderMap::new();
    ok_v6.insert(
        header::HOST,
        HeaderValue::from_static("[0:0:0:0:0:0:0:1]:8080"),
    );
    ok_v6.insert(
        header::ORIGIN,
        HeaderValue::from_static("http://[::1]:8080"),
    );
    assert_eq!(
        validate_host_and_origin(&ok_v6, Scheme::Http, &loopback),
        Ok(())
    );

    let mut custom = AllowedHosts::loopback_default();
    custom.extend(["Workstation.Example."]);
    let mut allowed = HeaderMap::new();
    allowed.insert(
        header::HOST,
        HeaderValue::from_static("workstation.example:8443"),
    );
    allowed.insert(
        header::ORIGIN,
        HeaderValue::from_static("https://workstation.example:8443"),
    );
    assert_eq!(
        validate_host_and_origin(&allowed, Scheme::Https, &custom),
        Ok(())
    );

    assert_eq!(normalize_allowed_host("bad:8080"), None);
    assert_eq!(normalize_allowed_host("bad/path"), None);
    assert_eq!(normalize_allowed_host("::1").as_deref(), Some("[::1]"));
}
