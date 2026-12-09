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

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use super::*;

#[derive(Debug)]
struct MockPamVerifier {
    expected_service: String,
    expected_password: String,
    calls: AtomicUsize,
}

impl PamVerifier for MockPamVerifier {
    fn verify(&self, service: &str, _username: &str, password: &str) -> Result<PamOutcome> {
        self.calls.fetch_add(1, Ordering::SeqCst);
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
    let mut zb = ZeroizingBytes::from_str("s3cr3t");
    assert_eq!(zb.as_bytes(), b"s3cr3t");
    zb.0[0] = b'x';
    drop(zb);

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

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn pam_auth_rejects_other_users_without_invoking_pam() {
    let mock = Arc::new(MockPamVerifier {
        expected_service: "wprs-web".to_string(),
        expected_password: "correct-horse-battery".to_string(),
        calls: AtomicUsize::new(0),
    });
    let auth = Authenticator::Pam {
        expected_username: "alice".to_string(),
        service: "wprs-web".to_string(),
        verifier: mock.clone(),
    };

    // Different username is rejected before PAM is ever called.
    let res = auth
        .authenticate(
            Some("root".to_string()),
            Some("correct-horse-battery".to_string()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(res, LoginResult::Rejected);
    assert_eq!(mock.calls.load(Ordering::SeqCst), 0);

    // Wrong password for expected user calls PAM and is rejected.
    let res = auth
        .authenticate(
            Some("alice".to_string()),
            Some("wrong-password".to_string()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(res, LoginResult::Rejected);
    assert_eq!(mock.calls.load(Ordering::SeqCst), 1);

    // Matching user and password authenticates.
    let res = auth
        .authenticate(
            Some("alice".to_string()),
            Some("correct-horse-battery".to_string()),
            None,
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
