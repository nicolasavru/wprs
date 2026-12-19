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
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use http::HeaderMap;
use http::HeaderName;
use http::HeaderValue;
use http::header;
use wprs_protocol::time::BootTime;

use super::*;

#[derive(Debug)]
struct MockPamVerifier {
    expected_service: String,
    expected_password: String,
    calls: AtomicUsize,
    last_remote_ip: StdMutex<Option<IpAddr>>,
}

impl PamVerifier for MockPamVerifier {
    fn verify(
        &self,
        service: &str,
        _username: &str,
        password: &str,
        remote_ip: Option<IpAddr>,
    ) -> Result<PamOutcome> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.last_remote_ip.lock().unwrap() = remote_ip;
        if service != self.expected_service {
            bail!("Unexpected PAM service {service:?}.");
        }
        if password == self.expected_password {
            Ok(PamOutcome::Authenticated)
        } else {
            Ok(PamOutcome::Denied("Authentication failure".to_string()))
        }
    }
}

#[test]
fn token_verifier_enforces_min_length_and_constant_time_match() {
    assert!(TokenVerifier::from_secret("short", "alice".to_string()).is_err());
    assert!(TokenVerifier::from_secret("   too-short   ", "alice".to_string()).is_err());

    let verifier =
        TokenVerifier::from_secret("  super-secret-token-value-1234  \n", "alice".to_string())
            .unwrap();
    assert!(verifier.verify("super-secret-token-value-1234"));
    assert!(verifier.verify(" super-secret-token-value-1234\n"));
    assert!(!verifier.verify("super-secret-token-value-1235"));
    assert!(!verifier.verify(""));
}

#[test]
fn zeroizing_bytes_clears_buffer_and_auth_mode_metadata() {
    let mut zb = ZeroizingBytes::from_string("s3cr3t".to_string());
    assert_eq!(zb.as_bytes(), b"s3cr3t");
    assert_eq!(zb.as_str(), Some("s3cr3t"));
    zb.clear();
    assert!(zb.is_empty());
    drop(zb);

    let auth_multi = Authenticator::MultiUserPam;
    assert!(auth_multi.requires_session());
    assert_eq!(auth_multi.implicit_username(), None);
    assert_eq!(auth_multi.mode().as_str(), "pam");

    let auth_none = Authenticator::None {
        username: "alice".to_string(),
    };
    assert!(!auth_none.requires_session());
    assert_eq!(auth_none.implicit_username(), Some("alice"));
    assert_eq!(auth_none.mode().as_str(), "none");

    let auth_worker = Authenticator::WorkerImplicit {
        username: "alice".to_string(),
    };
    assert!(!auth_worker.requires_session());
    assert_eq!(auth_worker.implicit_username(), Some("alice"));
    assert_eq!(auth_worker.mode().as_str(), "worker");
}

#[test]
fn strip_worker_response_headers_removes_set_cookie_and_clear_site_data() {
    let mut headers = HeaderMap::new();
    headers.insert(header::SET_COOKIE, HeaderValue::from_static("evil=1"));
    headers.insert(
        HeaderName::from_static("clear-site-data"),
        HeaderValue::from_static("\"cookies\""),
    );
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );

    strip_worker_response_headers(&mut headers);
    assert!(headers.get(header::SET_COOKIE).is_none());
    assert!(headers.get("clear-site-data").is_none());
    assert_eq!(
        headers.get(header::CONTENT_TYPE).unwrap(),
        "application/json"
    );
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn pam_auth_rejects_other_users_passes_rhost_and_enforces_uniform_failure_floor() {
    let mock = Arc::new(MockPamVerifier {
        expected_service: "wprs-web".to_string(),
        expected_password: "correct-horse-battery".to_string(),
        calls: AtomicUsize::new(0),
        last_remote_ip: StdMutex::new(None),
    });
    let auth = Authenticator::pam_with_failure_delay(
        "alice".to_string(),
        "wprs-web".to_string(),
        mock.clone(),
        (50, 70),
    );
    let client_ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 7));

    // Different username is rejected before PAM is ever called, yet still
    // honors the failure delay floor to prevent username enumeration.
    let t0 = BootTime::now();
    let res = auth
        .authenticate(
            Some("root".to_string()),
            Some(ZeroizingBytes::from_text("correct-horse-battery")),
            None,
            Some(client_ip),
        )
        .await
        .unwrap();
    let wrong_user_elapsed = t0.elapsed();
    assert_eq!(res, LoginResult::Rejected);
    assert_eq!(mock.calls.load(Ordering::SeqCst), 0);
    assert!(
        wrong_user_elapsed >= Duration::from_millis(45),
        "expected >= 45ms failure floor for invalid username, got {wrong_user_elapsed:?}"
    );

    // Wrong password for expected user calls PAM with remote_ip and honors the
    // same failure floor.
    let t1 = BootTime::now();
    let res = auth
        .authenticate(
            Some("alice".to_string()),
            Some(ZeroizingBytes::from_text("wrong-password")),
            None,
            Some(client_ip),
        )
        .await
        .unwrap();
    let wrong_pass_elapsed = t1.elapsed();
    assert_eq!(res, LoginResult::Rejected);
    assert_eq!(mock.calls.load(Ordering::SeqCst), 1);
    assert_eq!(*mock.last_remote_ip.lock().unwrap(), Some(client_ip));
    assert!(
        wrong_pass_elapsed >= Duration::from_millis(45),
        "expected >= 45ms failure floor for wrong password, got {wrong_pass_elapsed:?}"
    );

    // Matching user and password authenticates promptly without failure delay.
    let res = auth
        .authenticate(
            Some("alice".to_string()),
            Some(ZeroizingBytes::from_text("correct-horse-battery")),
            None,
            Some(client_ip),
        )
        .await
        .unwrap();
    assert_eq!(
        res,
        LoginResult::Authenticated {
            username: "alice".to_string()
        }
    );
    assert_eq!(mock.calls.load(Ordering::SeqCst), 2);
}
