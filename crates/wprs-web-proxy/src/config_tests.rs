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

fn parse_args(args: &[&str]) -> ProxyConfig {
    cli_parser_with_runtime_dir(PathBuf::from("/run/user/1000"))
        .run_inner(args)
        .unwrap()
}

#[test]
fn cli_defaults_and_non_loopback_plain_http_are_allowed() {
    let cfg = parse_args(&[]);
    assert_eq!(cfg.listen, "127.0.0.1:8080".parse::<SocketAddr>().unwrap());
    assert_eq!(cfg.auth, CliAuthMode::Pam);
    assert_eq!(cfg.pam_service, "wprs-web");
    assert!(cfg.coop_coep());
    assert!(!cfg.trust_proxy);
    assert!(!cfg.allow_insecure_trust_proxy);
    assert!(!cfg.auto_start_desktop);
    assert!(cfg.validate().is_ok());

    // Plain HTTP on 0.0.0.0 without --trust-proxy is allowed.
    let v4_any = parse_args(&["--listen", "0.0.0.0:8443", "--auth", "none"]);
    assert!(v4_any.validate().is_ok());

    // --trust-proxy on loopback is allowed without the insecure override.
    let loopback_tp = parse_args(&["--listen", "[::1]:8080", "--trust-proxy", "--no-coop-coep"]);
    assert!(!loopback_tp.coop_coep());
    assert!(loopback_tp.trust_proxy);
    assert!(loopback_tp.validate().is_ok());

    // --trust-proxy on non-loopback is rejected unless explicitly overridden.
    let v6_any = parse_args(&["--listen", "[::]:8080", "--trust-proxy"]);
    assert!(v6_any.validate().is_err());

    let v6_any_override = parse_args(&[
        "--listen",
        "[::]:8080",
        "--trust-proxy",
        "--allow-insecure-trust-proxy",
    ]);
    assert!(v6_any_override.validate().is_ok());
}

#[test]
fn config_validation_rejects_incomplete_tls_missing_token_stdio_worker_fd_and_bad_hosts() {
    let only_cert = parse_args(&["--tls-cert", "/tmp/cert.pem"]);
    assert!(only_cert.validate().is_err());

    let only_key = parse_args(&["--tls-key", "/tmp/key.pem"]);
    assert!(only_key.validate().is_err());

    let both_tls = parse_args(&["--tls-cert", "/tmp/cert.pem", "--tls-key", "/tmp/key.pem"]);
    assert!(both_tls.validate().is_ok());

    let token_no_file = parse_args(&["--auth", "token"]);
    assert!(token_no_file.validate().is_err());

    let token_with_file = parse_args(&["--auth", "token", "--token-file", "/tmp/tok"]);
    assert!(token_with_file.validate().is_ok());

    let pam_with_token_file = parse_args(&["--auth", "pam", "--token-file", "/tmp/tok"]);
    assert!(pam_with_token_file.validate().is_err());

    let worker_valid = parse_args(&["--worker-fd", "3"]);
    assert!(worker_valid.validate().is_ok());

    // Negative and stdio descriptors (0, 1, 2) must all be rejected.
    for bad_fd in ["-1", "0", "1", "2"] {
        let cfg = parse_args(&[&format!("--worker-fd={bad_fd}")]);
        assert!(
            cfg.validate().is_err(),
            "expected --worker-fd={bad_fd} to fail validation"
        );
    }

    let worker_tls = parse_args(&[
        "--worker-fd",
        "3",
        "--tls-cert",
        "/tmp/cert.pem",
        "--tls-key",
        "/tmp/key.pem",
    ]);
    assert!(worker_tls.validate().is_err());

    let valid_host = parse_args(&["--allowed-host", "workstation.example"]);
    assert!(valid_host.validate().is_ok());

    let bad_host = parse_args(&["--allowed-host", "workstation.example:8080"]);
    assert!(bad_host.validate().is_err());

    let wt_valid = parse_args(&["--wt-listen", "127.0.0.1:4443", "--auth", "none"]);
    assert_eq!(
        wt_valid.wt_listen,
        Some("127.0.0.1:4443".parse::<SocketAddr>().unwrap())
    );
    assert!(wt_valid.validate().is_ok());

    let worker_wt = parse_args(&["--worker-fd", "3", "--wt-listen", "127.0.0.1:4443"]);
    assert!(worker_wt.validate().is_err());

    // Multi-user validation rules.
    let multi_ok = parse_args(&[
        "--multi-user",
        "--session-socket",
        "/run/wprs-web-session/session.sock",
    ]);
    assert!(multi_ok.multi_user);
    assert!(multi_ok.validate().is_ok());

    let multi_with_worker = parse_args(&["--multi-user", "--worker-fd", "3"]);
    assert!(multi_with_worker.validate().is_err());

    let multi_with_wt = parse_args(&["--multi-user", "--wt-listen", "127.0.0.1:4443"]);
    assert!(multi_with_wt.validate().is_err());

    let multi_with_token = parse_args(&[
        "--multi-user",
        "--auth",
        "token",
        "--token-file",
        "/tmp/tok",
    ]);
    assert!(multi_with_token.validate().is_err());

    let multi_with_none = parse_args(&["--multi-user", "--auth", "none"]);
    assert!(multi_with_none.validate().is_err());

    let multi_non_loopback_tp =
        parse_args(&["--multi-user", "--listen", "0.0.0.0:8080", "--trust-proxy"]);
    assert!(multi_non_loopback_tp.validate().is_err());

    let bad_de = parse_args(&["--allow-de", "evil"]);
    assert!(bad_de.validate().is_err());
    let good_de = parse_args(&["--allow-de", "sway", "--allow-de", "labwc"]);
    assert!(good_de.validate().is_ok());
}
