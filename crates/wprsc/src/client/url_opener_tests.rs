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

use std::ffi::OsStr;

use super::*;

#[derive(Debug, Default)]
struct RecordingUrlOpener {
    opened: Vec<String>,
    fail_with: Option<String>,
}

impl UrlOpener for RecordingUrlOpener {
    fn open(&mut self, url: &ValidatedOpenUrl) -> Result<()> {
        if let Some(msg) = &self.fail_with {
            bail!("{msg}");
        }
        self.opened.push(url.as_str().to_string());
        Ok(())
    }
}

fn command_args(cmd: &Command) -> Vec<&OsStr> {
    cmd.get_args().collect()
}

#[test]
fn build_open_url_command_uses_double_dash_except_for_xdg_open() {
    let url = url_open::validate_open_url("https://example.com/path?a=1#frag").unwrap();

    for xdg in ["xdg-open", "/usr/bin/xdg-open", "/usr/local/bin/xdg-open"] {
        let cmd = build_open_url_command(&url, Some(xdg));
        assert_eq!(cmd.get_program(), OsStr::new(xdg));
        assert_eq!(
            command_args(&cmd),
            vec![OsStr::new("https://example.com/path?a=1#frag")],
            "xdg-open must NOT receive `--`"
        );
    }

    for non_xdg in [
        "open",
        "/usr/bin/open",
        "firefox",
        "/usr/bin/firefox",
        "/usr/bin/gio",
        "/tmp/custom-xdg-open.sh",
    ] {
        let cmd = build_open_url_command(&url, Some(non_xdg));
        assert_eq!(cmd.get_program(), OsStr::new(non_xdg));
        assert_eq!(
            command_args(&cmd),
            vec![
                OsStr::new("--"),
                OsStr::new("https://example.com/path?a=1#frag"),
            ],
            "{non_xdg} must receive `--` before URL"
        );
    }

    // Platform-default selector returns `"open"` on macOS and `"xdg-open"` otherwise.
    assert_eq!(default_open_url_command_for_os(true), "open");
    assert_eq!(default_open_url_command_for_os(false), "xdg-open");

    // Default platform opener matches `DEFAULT_OPEN_URL_COMMAND`.
    let default_cmd = build_open_url_command(&url, None);
    assert_eq!(
        default_cmd.get_program(),
        OsStr::new(DEFAULT_OPEN_URL_COMMAND)
    );
    if DEFAULT_OPEN_URL_COMMAND == "xdg-open" {
        assert_eq!(
            command_args(&default_cmd),
            vec![OsStr::new("https://example.com/path?a=1#frag")]
        );
    } else {
        assert_eq!(
            command_args(&default_cmd),
            vec![
                OsStr::new("--"),
                OsStr::new("https://example.com/path?a=1#frag"),
            ]
        );
    }
}

#[test]
fn rate_limiter_enforces_cap_and_sliding_window_refill() {
    let t0 = Instant::now();
    let mut limiter = UrlOpenRateLimiter::new(3, Duration::from_secs(10));

    assert!(limiter.check_and_record(t0));
    assert!(limiter.check_and_record(t0 + Duration::from_secs(2)));
    assert!(limiter.check_and_record(t0 + Duration::from_secs(4)));
    // Cap reached at 3 opens within [t0, t0+10s).
    assert!(!limiter.check_and_record(t0 + Duration::from_secs(9)));
    assert!(!limiter.check_and_record(t0 + Duration::from_millis(9_999)));

    // At t0 + 10s, the first timestamp expires -> 1 slot opens.
    assert!(limiter.check_and_record(t0 + Duration::from_secs(10)));
    assert!(!limiter.check_and_record(t0 + Duration::from_secs(11)));

    // At t0 + 12s, the t0 + 2s timestamp expires -> 1 slot opens.
    assert!(limiter.check_and_record(t0 + Duration::from_secs(12)));

    // After a full window passes, all slots refill.
    let later = t0 + Duration::from_secs(30);
    assert!(limiter.check_and_record(later));
    assert!(limiter.check_and_record(later));
    assert!(limiter.check_and_record(later));
    assert!(!limiter.check_and_record(later));
}

#[test]
fn url_open_service_enforces_disabled_validation_and_rate_limit() {
    let t0 = Instant::now();

    // 1. Disabled by default: rejects valid URLs without invoking opener.
    let mut disabled = UrlOpenService::with_opener(
        false,
        UrlOpenRateLimiter::new(2, Duration::from_secs(10)),
        RecordingUrlOpener::default(),
    );
    let err = disabled
        .handle_open_url("https://example.com/", t0)
        .unwrap_err();
    assert_eq!(err.to_string(), OPEN_URL_DISABLED_MSG);
    assert!(disabled.opener.opened.is_empty());

    // 2. Enabled: invalid URLs fail before consuming rate-limit budget.
    let mut enabled = UrlOpenService::with_opener(
        true,
        UrlOpenRateLimiter::new(2, Duration::from_secs(10)),
        RecordingUrlOpener::default(),
    );
    for bad in [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@example.com/",
        "https://example.com/\n",
        "",
    ] {
        assert!(enabled.handle_open_url(bad, t0).is_err());
    }
    assert!(enabled.opener.opened.is_empty());

    // Both rate-limit slots remain available for valid URLs.
    enabled
        .handle_open_url("https://example.com/one", t0)
        .unwrap();
    enabled
        .handle_open_url("http://example.org", t0 + Duration::from_secs(1))
        .unwrap();
    assert_eq!(
        enabled.opener.opened,
        vec![
            "https://example.com/one".to_string(),
            "http://example.org/".to_string(),
        ]
    );

    // 3rd call within window is rate-limited.
    let err = enabled
        .handle_open_url("https://example.com/three", t0 + Duration::from_secs(2))
        .unwrap_err();
    assert!(
        err.to_string().contains("Too many open-URL requests"),
        "got: {err}"
    );
    assert_eq!(enabled.opener.opened.len(), 2);

    // Opener error propagates cleanly after window refills.
    enabled.opener.fail_with = Some("opener binary missing".to_string());
    let err = enabled
        .handle_open_url("https://example.com/four", t0 + Duration::from_secs(11))
        .unwrap_err();
    assert!(
        err.to_string().contains("opener binary missing"),
        "got: {err}"
    );
}

#[test]
fn command_url_opener_rejects_empty_and_nul_override() {
    let url = url_open::validate_open_url("https://example.com/").unwrap();

    let mut empty = CommandUrlOpener::new(Some(String::new()));
    assert!(empty.open(&url).is_err());

    let mut with_nul = CommandUrlOpener::new(Some("/usr/bin/foo\0bar".to_string()));
    assert!(with_nul.open(&url).is_err());
}
