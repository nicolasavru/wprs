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
