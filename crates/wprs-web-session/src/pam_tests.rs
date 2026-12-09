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

use std::sync::Mutex;

use super::*;

#[derive(Debug, Clone, Eq, PartialEq)]
enum FailAt {
    None,
    SetRhost,
    Authenticate,
    AcctMgmt,
    EstablishCred,
    OpenSession,
    CloseSession,
}

#[derive(Debug)]
struct MockPamHandle {
    password: Option<ZeroizingBytes>,
}

#[derive(Debug)]
struct RecordingPamBackend {
    events: Mutex<Vec<String>>,
    expected_password: String,
    fail_at: FailAt,
    env: Vec<(String, String)>,
}

impl RecordingPamBackend {
    fn new(expected_password: &str, fail_at: FailAt) -> Arc<Self> {
        Arc::new(Self {
            events: Mutex::new(Vec::new()),
            expected_password: expected_password.to_string(),
            fail_at,
            env: vec![
                ("XDG_SESSION_ID".to_string(), "7".to_string()),
                ("LD_PRELOAD".to_string(), "/tmp/bad.so".to_string()),
            ],
        })
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn record(&self, event: impl Into<String>) {
        self.events.lock().unwrap().push(event.into());
    }
}

impl PamSessionBackend for RecordingPamBackend {
    type Handle = MockPamHandle;

    fn start(
        &self,
        service: &str,
        username: &str,
        password: ZeroizingBytes,
    ) -> Result<Self::Handle> {
        self.record(format!("start:{service}:{username}"));
        Ok(MockPamHandle {
            password: Some(password),
        })
    }

    fn set_rhost(&self, _handle: &mut Self::Handle, client_ip: &str) -> Result<(), PamCallError> {
        self.record(format!("set_rhost:{client_ip}"));
        if self.fail_at == FailAt::SetRhost {
            return Err(PamCallError {
                code: 5,
                message: "rhost failed".to_string(),
            });
        }
        Ok(())
    }

    fn authenticate(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.record("authenticate");
        if self.fail_at == FailAt::Authenticate {
            return Err(PamCallError {
                code: 7,
                message: "auth denied".to_string(),
            });
        }
        let matches = handle
            .password
            .as_ref()
            .is_some_and(|pw| pw.as_bytes() == self.expected_password.as_bytes());
        if matches {
            Ok(())
        } else {
            Err(PamCallError {
                code: 7,
                message: "bad password".to_string(),
            })
        }
    }

    fn clear_password(&self, handle: &mut Self::Handle) {
        self.record("clear_password");
        if let Some(mut pw) = handle.password.take() {
            pw.clear();
        }
    }

    fn acct_mgmt(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        // Password must already be cleared before acct_mgmt runs.
        assert!(handle.password.is_none());
        self.record("acct_mgmt");
        if self.fail_at == FailAt::AcctMgmt {
            return Err(PamCallError {
                code: 10,
                message: "account expired".to_string(),
            });
        }
        Ok(())
    }

    fn establish_cred(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.record("setcred:ESTABLISH");
        if self.fail_at == FailAt::EstablishCred {
            return Err(PamCallError {
                code: 17,
                message: "cred error".to_string(),
            });
        }
        Ok(())
    }

    fn open_session(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.record("open_session");
        if self.fail_at == FailAt::OpenSession {
            return Err(PamCallError {
                code: 14,
                message: "session open failed".to_string(),
            });
        }
        Ok(())
    }

    fn getenvlist(&self, _handle: &mut Self::Handle) -> Vec<(String, String)> {
        self.record("getenvlist");
        self.env.clone()
    }

    fn close_session(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.record("close_session");
        if self.fail_at == FailAt::CloseSession {
            return Err(PamCallError {
                code: 14,
                message: "close failed".to_string(),
            });
        }
        Ok(())
    }

    fn delete_cred(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.record("setcred:DELETE");
        Ok(())
    }

    fn end(&self, _handle: Self::Handle, last_status: i32) {
        self.record(format!("end:{last_status}"));
    }
}

#[test]
fn pam_session_full_happy_path_runs_exact_sequence_and_closes_cleanly() {
    let backend = RecordingPamBackend::new("good-pass", FailAt::None);
    let (session, env) = ActivePamSession::open(
        Arc::clone(&backend),
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        "198.51.100.4",
    )
    .unwrap();
    assert_eq!(env.len(), 2);
    session.close();

    assert_eq!(
        backend.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:198.51.100.4",
            "authenticate",
            "clear_password",
            "acct_mgmt",
            "setcred:ESTABLISH",
            "open_session",
            "getenvlist",
            "close_session",
            "setcred:DELETE",
            "end:0",
        ]
    );
}

#[test]
fn pam_session_rolls_back_cleanly_at_every_mid_sequence_failure() {
    // 1. Failure at set_rhost clears password and calls end.
    let b = RecordingPamBackend::new("good-pass", FailAt::SetRhost);
    let err = ActivePamSession::open(
        Arc::clone(&b),
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        "127.0.0.1",
    )
    .unwrap_err();
    assert!(matches!(err, PamOpenError::SystemError(_)));
    assert_eq!(
        b.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:127.0.0.1",
            "clear_password",
            "end:5"
        ]
    );

    // 2. Failure at authenticate still clears password and calls end.
    let b = RecordingPamBackend::new("good-pass", FailAt::Authenticate);
    let err = ActivePamSession::open(
        Arc::clone(&b),
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        "127.0.0.1",
    )
    .unwrap_err();
    assert!(matches!(err, PamOpenError::AuthDenied(_)));
    assert_eq!(
        b.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:127.0.0.1",
            "authenticate",
            "clear_password",
            "end:7",
        ]
    );

    // 3. Failure at acct_mgmt calls end with no setcred/open_session.
    let b = RecordingPamBackend::new("good-pass", FailAt::AcctMgmt);
    let err = ActivePamSession::open(
        Arc::clone(&b),
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        "127.0.0.1",
    )
    .unwrap_err();
    assert!(matches!(err, PamOpenError::AuthDenied(_)));
    assert_eq!(
        b.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:127.0.0.1",
            "authenticate",
            "clear_password",
            "acct_mgmt",
            "end:10",
        ]
    );

    // 4. Failure at establish_cred calls end without delete_cred.
    let b = RecordingPamBackend::new("good-pass", FailAt::EstablishCred);
    let err = ActivePamSession::open(
        Arc::clone(&b),
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        "127.0.0.1",
    )
    .unwrap_err();
    assert!(matches!(err, PamOpenError::SystemError(_)));
    assert_eq!(
        b.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:127.0.0.1",
            "authenticate",
            "clear_password",
            "acct_mgmt",
            "setcred:ESTABLISH",
            "end:17",
        ]
    );

    // 5. Failure at open_session rolls back credentials via delete_cred -> end.
    let b = RecordingPamBackend::new("good-pass", FailAt::OpenSession);
    let err = ActivePamSession::open(
        Arc::clone(&b),
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        "127.0.0.1",
    )
    .unwrap_err();
    assert!(matches!(err, PamOpenError::SystemError(_)));
    assert_eq!(
        b.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:127.0.0.1",
            "authenticate",
            "clear_password",
            "acct_mgmt",
            "setcred:ESTABLISH",
            "open_session",
            "setcred:DELETE",
            "end:14",
        ]
    );
}

#[test]
fn pam_session_drop_still_runs_delete_cred_and_end_even_when_close_session_fails() {
    let backend = RecordingPamBackend::new("good-pass", FailAt::CloseSession);
    {
        let (_session, _) = ActivePamSession::open(
            Arc::clone(&backend),
            "wprs-web",
            "alice",
            ZeroizingBytes::from_bytes(b"good-pass"),
            "::1",
        )
        .unwrap();
        // Drop without calling explicit `.close()`.
    }

    assert_eq!(
        backend.events(),
        vec![
            "start:wprs-web:alice",
            "set_rhost:::1",
            "authenticate",
            "clear_password",
            "acct_mgmt",
            "setcred:ESTABLISH",
            "open_session",
            "getenvlist",
            "close_session",
            "setcred:DELETE",
            "end:14",
        ]
    );
}

#[test]
fn parse_pam_env_entry_splits_key_value_and_rejects_empty_key() {
    assert_eq!(
        parse_pam_env_entry("XDG_SESSION_ID=c1=extra"),
        Some(("XDG_SESSION_ID".to_string(), "c1=extra".to_string()))
    );
    assert_eq!(parse_pam_env_entry("=value"), None);
    assert_eq!(parse_pam_env_entry("NO_EQUALS"), None);
}
