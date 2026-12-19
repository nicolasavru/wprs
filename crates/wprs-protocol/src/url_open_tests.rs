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

#[test]
fn valid_http_and_https_urls_pass_and_canonicalize() {
    let cases = [
        ("http://example.com", "http://example.com/"),
        (
            "https://example.com/path?a=1&b=2#frag",
            "https://example.com/path?a=1&b=2#frag",
        ),
        (
            "HTTPS://EXAMPLE.COM:8443/Test",
            "https://example.com:8443/Test",
        ),
        (
            "http://127.0.0.1:8080/callback",
            "http://127.0.0.1:8080/callback",
        ),
        (
            "https://[::1]:4430/v1/status",
            "https://[::1]:4430/v1/status",
        ),
        ("https://[2001:db8::1]/docs", "https://[2001:db8::1]/docs"),
        (
            "https://bücher.example/straße",
            "https://xn--bcher-kva.example/stra%C3%9Fe",
        ),
        (
            "https://example.com/@profile/posts",
            "https://example.com/@profile/posts",
        ),
    ];

    for (raw, expected) in cases {
        let validated = validate_open_url(raw)
            .unwrap_or_else(|err| panic!("expected valid URL for {raw:?}, got {err}"));
        assert_eq!(validated.as_str(), expected);
        assert_eq!(validated.to_string(), expected);
        assert!(validated.url().has_host());
        assert_eq!(validated.into_string(), expected);
    }
}

#[test]
fn exact_max_length_accepted_and_oversized_rejected() {
    let prefix = "https://example.com/";
    let exact_raw = format!("{prefix}{}", "a".repeat(MAX_OPEN_URL_LEN - prefix.len()));
    assert_eq!(exact_raw.len(), MAX_OPEN_URL_LEN);
    let validated = validate_open_url(&exact_raw).expect("exact MAX_OPEN_URL_LEN must succeed");
    assert_eq!(validated.as_str().len(), MAX_OPEN_URL_LEN);

    let too_long_raw = format!("{exact_raw}b");
    assert_eq!(too_long_raw.len(), MAX_OPEN_URL_LEN + 1);
    let err = validate_open_url(&too_long_raw).unwrap_err();
    assert!(err.to_string().contains("maximum length"), "got: {err}");

    // Raw input fits within `MAX_OPEN_URL_LEN`, but percent-encoding a non-ASCII
    // character expands canonical output past `MAX_OPEN_URL_LEN`.
    let expanding_raw = format!(
        "{prefix}{}é",
        "a".repeat(MAX_OPEN_URL_LEN - prefix.len() - "é".len())
    );
    assert_eq!(expanding_raw.len(), MAX_OPEN_URL_LEN);
    let err = validate_open_url(&expanding_raw).unwrap_err();
    assert!(
        err.to_string()
            .contains("Canonical URL exceeds maximum length"),
        "got: {err}"
    );
}

#[test]
fn rejects_empty_and_control_characters() {
    assert!(validate_open_url("").is_err());

    for ch in ['\0', '\r', '\n', '\t', '\x01', '\x1f', '\x7f'] {
        let bad = format!("https://example.com/a{ch}b");
        let err = validate_open_url(&bad).unwrap_err();
        assert!(
            err.to_string().contains("control characters"),
            "char {:?} error: {err}",
            ch
        );
    }

    // Leading/trailing control characters must also fail before WHATWG trimming.
    assert!(validate_open_url("\nhttps://example.com/").is_err());
    assert!(validate_open_url("https://example.com/\r").is_err());
    assert!(validate_open_url("\thttps://example.com/").is_err());
}

#[test]
fn rejects_disallowed_schemes() {
    let disallowed = [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "ssh://user@host.example",
        "mailto:user@example.com",
        "ftp://example.com/file.txt",
        "smb://files.example/share",
        "about:blank",
        "chrome://settings",
        "vscode://file/etc/hosts",
        "xdg-open://example.com",
        "-https://example.com/",
        "--help",
        "example.com/no-scheme",
    ];

    for raw in disallowed {
        assert!(
            validate_open_url(raw).is_err(),
            "expected rejection for {raw:?}"
        );
    }

    // Oversized unknown scheme name produces a bounded error message.
    let long_scheme = format!("{}://example.com/", "a".repeat(64));
    let err = validate_open_url(&long_scheme).unwrap_err().to_string();
    assert!(err.contains("Unsupported URL scheme"), "got: {err}");
    assert!(err.len() < 128, "error should stay concise: {err}");
}

#[test]
fn rejects_missing_host_and_embedded_userinfo() {
    for missing_host in [
        "http://",
        "https://",
        "http:///path",
        "https:///path",
        "http://\\example.com",
        "http:example.com",
        " https://example.com/",
    ] {
        assert!(
            validate_open_url(missing_host).is_err(),
            "expected missing host rejection for {missing_host:?}"
        );
    }

    for with_userinfo in [
        "https://alice@example.com/",
        "https://alice:secret@example.com/",
        "http://:secret@example.com/",
        "https://:@example.com/",
        "https://@example.com/",
        "https://example.com@evil.example/",
    ] {
        let err = validate_open_url(with_userinfo).unwrap_err();
        assert!(
            err.to_string().contains("username or password"),
            "expected userinfo rejection for {with_userinfo:?}, got: {err}"
        );
    }
}

#[test]
fn sanitize_open_url_error_strips_controls_and_bounds_utf8() {
    assert_eq!(
        sanitize_open_url_error("line1\nline2\r\t\0end"),
        "line1 line2   end"
    );

    let long_utf8 = "é".repeat(MAX_OPEN_URL_ERROR_LEN);
    let bounded = sanitize_open_url_error(&long_utf8);
    assert!(bounded.len() <= MAX_OPEN_URL_ERROR_LEN);
    assert_eq!(bounded.len() % "é".len(), 0);
}

#[test]
fn detect_loopback_target_direct_urls() {
    let cases = [
        (
            "http://localhost:8080/app",
            Some(LoopbackTarget {
                port: 8080,
                host_kind: LoopbackHostKind::Localhost,
                kind: LoopbackKind::Direct,
            }),
        ),
        (
            "https://LOCALHOST.:8443/dashboard",
            Some(LoopbackTarget {
                port: 8443,
                host_kind: LoopbackHostKind::Localhost,
                kind: LoopbackKind::Direct,
            }),
        ),
        (
            "http://127.0.0.1:1024/",
            Some(LoopbackTarget {
                port: 1024,
                host_kind: LoopbackHostKind::Ipv4,
                kind: LoopbackKind::Direct,
            }),
        ),
        (
            "https://127.0.0.1:65535/secure",
            Some(LoopbackTarget {
                port: 65535,
                host_kind: LoopbackHostKind::Ipv4,
                kind: LoopbackKind::Direct,
            }),
        ),
        (
            "http://[::1]:3000/dev",
            Some(LoopbackTarget {
                port: 3000,
                host_kind: LoopbackHostKind::Ipv6,
                kind: LoopbackKind::Direct,
            }),
        ),
        (
            "https://[::1]:9443/dev",
            Some(LoopbackTarget {
                port: 9443,
                host_kind: LoopbackHostKind::Ipv6,
                kind: LoopbackKind::Direct,
            }),
        ),
        // Top-level loopback takes precedence over loopback query parameters.
        (
            "http://127.0.0.1:8080/start?redirect_uri=http%3A%2F%2F127.0.0.1%3A9090%2Fcb",
            Some(LoopbackTarget {
                port: 8080,
                host_kind: LoopbackHostKind::Ipv4,
                kind: LoopbackKind::Direct,
            }),
        ),
    ];

    for (raw, expected) in cases {
        let validated = validate_open_url(raw).unwrap();
        assert_eq!(
            detect_loopback_target(&validated),
            expected,
            "direct case {raw:?}"
        );
    }
}

#[test]
fn detect_loopback_target_oauth_redirect_params() {
    let cases = [
        (
            "https://accounts.example.com/oauth2/auth?client_id=abc&redirect_uri=http%3A%2F%2F127.0.0.1%3A8085%2Fcallback&response_type=code",
            Some(LoopbackTarget {
                port: 8085,
                host_kind: LoopbackHostKind::Ipv4,
                kind: LoopbackKind::OAuthRedirect,
            }),
        ),
        (
            "https://auth.example.org/login?REDIRECT_URL=http%3A%2F%2Flocalhost%3A4200%2Fdone",
            Some(LoopbackTarget {
                port: 4200,
                host_kind: LoopbackHostKind::Localhost,
                kind: LoopbackKind::OAuthRedirect,
            }),
        ),
        (
            "https://idp.example.net/v1?callback=https%3A%2F%2F%5B%3A%3A1%5D%3A9443%2Fcb",
            Some(LoopbackTarget {
                port: 9443,
                host_kind: LoopbackHostKind::Ipv6,
                kind: LoopbackKind::OAuthRedirect,
            }),
        ),
        (
            "https://idp.example.net/v1?Callback=http%3A%2F%2FLOCALHOST.%3A5173%2Fcb",
            Some(LoopbackTarget {
                port: 5173,
                host_kind: LoopbackHostKind::Localhost,
                kind: LoopbackKind::OAuthRedirect,
            }),
        ),
        // Invalid first redirect_uri is skipped cleanly; valid subsequent callback matches.
        (
            "https://idp.example.net/v1?redirect_uri=file%3A%2F%2F%2Fetc%2Fpasswd&callback=http%3A%2F%2F127.0.0.1%3A7070%2Fok",
            Some(LoopbackTarget {
                port: 7070,
                host_kind: LoopbackHostKind::Ipv4,
                kind: LoopbackKind::OAuthRedirect,
            }),
        ),
        // First valid loopback redirect parameter wins.
        (
            "https://idp.example.net/v1?redirect_uri=http%3A%2F%2F127.0.0.1%3A7001%2Fa&callback=http%3A%2F%2F127.0.0.1%3A7002%2Fb",
            Some(LoopbackTarget {
                port: 7001,
                host_kind: LoopbackHostKind::Ipv4,
                kind: LoopbackKind::OAuthRedirect,
            }),
        ),
    ];

    for (raw, expected) in cases {
        let validated = validate_open_url(raw).unwrap();
        assert_eq!(
            detect_loopback_target(&validated),
            expected,
            "oauth case {raw:?}"
        );
    }
}

#[test]
fn detect_loopback_target_rejects_privileged_ports_non_loopback_and_malformed_params() {
    let rejected = [
        // Missing explicit port.
        "http://localhost/foo",
        "https://localhost/foo",
        "http://127.0.0.1/foo",
        "https://[::1]/foo",
        // Privileged ports (< 1024), including explicit default ports 80/443.
        "http://localhost:80/foo",
        "https://localhost:443/foo",
        "http://127.0.0.1:443/foo",
        "https://127.0.0.1:80/foo",
        "http://127.0.0.1:22/",
        "http://127.0.0.1:0/",
        "http://127.0.0.1:1023/",
        "http://[::1]:1023/",
        // Non-loopback hosts and lookalike domains.
        "http://127.0.0.2:8080/",
        "http://127.0.1.1:8080/",
        "http://0.0.0.0:8080/",
        "http://[::]:8080/",
        "http://[::ffff:127.0.0.1]:8080/",
        "http://localhost.evil.com:8080/",
        "http://evil-localhost.com:8080/",
        "http://sub.localhost:8080/",
        "http://localhost..:8080/",
        "https://example.com:8080/",
        // Unrelated query parameter names.
        "https://example.com/auth?next=http%3A%2F%2F127.0.0.1%3A8080%2Fcb",
        "https://example.com/auth?return_to=http%3A%2F%2Flocalhost%3A8080%2Fcb",
        // Disallowed schemes, userinfo, control chars, or privileged ports inside redirect_uri.
        "https://example.com/auth?redirect_uri=javascript%3Aalert(1)",
        "https://example.com/auth?redirect_uri=file%3A%2F%2F%2Fetc%2Fpasswd",
        "https://example.com/auth?redirect_uri=http%3A%2F%2Fuser%3Apass%40127.0.0.1%3A8080%2Fcb",
        "https://example.com/auth?redirect_uri=http%3A%2F%2F127.0.0.1%3A1023%2Fcb",
        "https://example.com/auth?redirect_uri=http%3A%2F%2Flocalhost%2Fcb",
        "https://example.com/auth?redirect_uri=http%3A%2F%2F127.0.0.2%3A8080%2Fcb",
        "https://example.com/auth?redirect_uri=http%3A%2F%2F127.0.0.1%3A8080%2Fcb%0Aevil",
    ];

    for raw in rejected {
        let validated = validate_open_url(raw)
            .unwrap_or_else(|err| panic!("outer URL {raw:?} should be valid: {err}"));
        assert_eq!(
            detect_loopback_target(&validated),
            None,
            "expected None for {raw:?}"
        );
    }
}
