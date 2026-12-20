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

use std::net::Ipv4Addr;
use std::sync::Barrier;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;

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

// ---------------------------------------------------------------------------
// Fake-vtable `PamLibrary` FFI contract tests (Miri SB + TB safe; catches
// SB8 failed-`pam_start` sentinel `pam_end` UB and SB9 `PAM_LOCK` / `Drop`
// concurrency violations).
// ---------------------------------------------------------------------------

static FAKE_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static FAKE_OVERLAP_DETECTED: AtomicBool = AtomicBool::new(false);
static FAKE_FAIL_START_END_CALLS: AtomicUsize = AtomicUsize::new(0);
static FAKE_FAIL_START_STRERROR_WAS_NULL: AtomicBool = AtomicBool::new(false);
static FAKE_LAST_ITEM_TYPE: AtomicI32 = AtomicI32::new(0);
static FAKE_LAST_AUTH_FLAGS: AtomicI32 = AtomicI32::new(0);
static FAKE_FAIL_DELAY_CALLS: AtomicUsize = AtomicUsize::new(0);
static FAKE_END_CALLS: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct FakePamState {
    conv: PamConv,
    auth_rc: c_int,
}

fn enter_fake_pam() {
    if FAKE_IN_FLIGHT.fetch_add(1, Ordering::SeqCst) != 0 {
        FAKE_OVERLAP_DETECTED.store(true, Ordering::SeqCst);
    }
}

fn leave_fake_pam() {
    FAKE_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
}

static mut FAKE_SENTINEL_STORAGE: u8 = 0;

/// # Safety
/// Caller must pass a valid, writable `pamh` out-pointer and serialize calls
/// under `PAM_LOCK`.
unsafe extern "C" fn fake_fail_pam_start(
    _service: *const c_char,
    _user: *const c_char,
    _conv: *const PamConv,
    pamh: *mut *mut PamHandle,
) -> c_int {
    enter_fake_pam();
    // Deliberately write a non-null sentinel pointer into `*pamh` while
    // returning an error code, mirroring broken/undefined `pam_start(3)` output
    // on failure (SB8 regression).
    // SAFETY: Caller passes a valid writable `pamh` out-pointer.
    unsafe {
        *pamh = (&raw mut FAKE_SENTINEL_STORAGE).cast::<PamHandle>();
    }
    leave_fake_pam();
    7
}

/// # Safety
/// No pointer preconditions; ignores `_pamh` and records the call count.
unsafe extern "C" fn fake_fail_pam_end(_pamh: *mut PamHandle, _status: c_int) -> c_int {
    FAKE_FAIL_START_END_CALLS.fetch_add(1, Ordering::SeqCst);
    PAM_SUCCESS
}

/// # Safety
/// No pointer dereference; inspects only whether `pamh` is null and returns a
/// static NUL-terminated string.
unsafe extern "C" fn fake_fail_pam_strerror(pamh: *mut PamHandle, _errnum: c_int) -> *const c_char {
    FAKE_FAIL_START_STRERROR_WAS_NULL.store(pamh.is_null(), Ordering::SeqCst);
    c"simulated pam_start error".as_ptr()
}

/// # Safety
/// No pointer preconditions; ignores `_pamh` and returns `PAM_SUCCESS`.
unsafe extern "C" fn fake_noop_flags(_pamh: *mut PamHandle, _flags: c_int) -> c_int {
    PAM_SUCCESS
}

static FAKE_FAIL_START_LIB: PamLibrary = PamLibrary {
    pam_start: fake_fail_pam_start,
    pam_set_item: None,
    pam_fail_delay: None,
    pam_authenticate: fake_noop_flags,
    pam_acct_mgmt: fake_noop_flags,
    pam_setcred: fake_noop_flags,
    pam_open_session: fake_noop_flags,
    pam_close_session: fake_noop_flags,
    pam_getenvlist: None,
    pam_end: fake_fail_pam_end,
    pam_strerror: fake_fail_pam_strerror,
};

#[test]
fn failed_pam_start_with_non_null_sentinel_never_calls_pam_end_or_passes_handle_to_strerror() {
    FAKE_FAIL_START_END_CALLS.store(0, Ordering::SeqCst);
    FAKE_FAIL_START_STRERROR_WAS_NULL.store(false, Ordering::SeqCst);

    let backend = LibPamSessionBackend::with_library(&FAKE_FAIL_START_LIB);
    let err = backend
        .start(
            "wprs-web",
            "alice",
            ZeroizingBytes::from_bytes(b"secret-pw"),
        )
        .unwrap_err();
    assert!(format!("{err:#}").contains("simulated pam_start error"));
    assert_eq!(
        FAKE_FAIL_START_END_CALLS.load(Ordering::SeqCst),
        0,
        "pam_end must NEVER be called when pam_start returns != PAM_SUCCESS"
    );
    assert!(
        FAKE_FAIL_START_STRERROR_WAS_NULL.load(Ordering::SeqCst),
        "pam_strerror must receive null handle when pam_start failed"
    );
}

/// # Safety
/// Caller must pass a valid readable `conv`, a writable `pamh` out-pointer,
/// and serialize calls under `PAM_LOCK`.
unsafe extern "C" fn fake_ok_pam_start(
    _service: *const c_char,
    _user: *const c_char,
    conv: *const PamConv,
    pamh: *mut *mut PamHandle,
) -> c_int {
    enter_fake_pam();
    // SAFETY: Caller passes a valid readable `PamConv` pointer.
    let conv_val = unsafe { ptr::read(conv) };
    let state = Box::new(FakePamState {
        conv: conv_val,
        auth_rc: PAM_SUCCESS,
    });
    // SAFETY: Caller passes a valid writable `pamh` out-pointer.
    unsafe {
        *pamh = Box::into_raw(state).cast::<PamHandle>();
    }
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; `item` is only null-checked.
unsafe extern "C" fn fake_ok_pam_set_item(
    _pamh: *mut PamHandle,
    item_type: c_int,
    item: *const c_void,
) -> c_int {
    enter_fake_pam();
    FAKE_LAST_ITEM_TYPE.store(item_type, Ordering::SeqCst);
    assert!(!item.is_null());
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn fake_ok_pam_fail_delay(_pamh: *mut PamHandle, usec: c_uint) -> c_int {
    enter_fake_pam();
    assert_eq!(usec, 0);
    FAKE_FAIL_DELAY_CALLS.fetch_add(1, Ordering::SeqCst);
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must pass a `pamh` returned by `fake_ok_pam_start` (not yet passed
/// to `fake_ok_pam_end`) and serialize calls under `PAM_LOCK`.
unsafe extern "C" fn fake_ok_pam_authenticate(pamh: *mut PamHandle, flags: c_int) -> c_int {
    enter_fake_pam();
    FAKE_LAST_AUTH_FLAGS.store(flags, Ordering::SeqCst);
    // SAFETY: `pamh` was allocated by `fake_ok_pam_start` and is exclusively accessed under `PAM_LOCK`.
    let state = unsafe { &mut *pamh.cast::<FakePamState>() };

    // Drive `pam_conversation_cb` with ECHO_OFF + ECHO_ON + TEXT_INFO to
    // verify `PamResponses` ownership transfer and password matching under Miri.
    let m0 = PamMessage {
        msg_style: PAM_PROMPT_ECHO_OFF,
        msg: c"Password:".as_ptr(),
    };
    let m1 = PamMessage {
        msg_style: PAM_PROMPT_ECHO_ON,
        msg: c"User:".as_ptr(),
    };
    let m2 = PamMessage {
        msg_style: PAM_TEXT_INFO,
        msg: c"Welcome".as_ptr(),
    };
    let msgs: [*const PamMessage; 3] = [&raw const m0, &raw const m1, &raw const m2];
    let mut resp_ptr: *mut PamResponse = ptr::null_mut();
    // SAFETY: `msgs`, `resp_ptr`, and `state.conv.appdata_ptr` are valid for the conversation callback.
    let conv_rc =
        unsafe { (state.conv.conv)(3, msgs.as_ptr(), &raw mut resp_ptr, state.conv.appdata_ptr) };
    let rc = if conv_rc != PAM_SUCCESS || resp_ptr.is_null() {
        PAM_CONV_ERR
    } else {
        // SAFETY: On `PAM_SUCCESS`, `pam_conversation_cb` allocated a 3-element `PamResponse` array via `calloc` with NUL-terminated strings.
        let pw_ok = unsafe {
            let r0 = (*resp_ptr).resp;
            !r0.is_null() && CStr::from_ptr(r0).to_bytes() == b"good-pass"
        };
        // Free the C-allocated response array just like real `libpam`.
        // SAFETY: `resp_ptr` and each non-null `.resp` came from `calloc`/`malloc` inside `pam_conversation_cb`.
        unsafe {
            for i in 0..3 {
                let p = (*resp_ptr.add(i)).resp;
                if !p.is_null() {
                    libc::free(p.cast::<c_void>());
                }
            }
            libc::free(resp_ptr.cast::<c_void>());
        }
        if pw_ok { PAM_SUCCESS } else { 7 }
    };
    state.auth_rc = rc;
    leave_fake_pam();
    rc
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn fake_ok_pam_acct_mgmt(_pamh: *mut PamHandle, flags: c_int) -> c_int {
    enter_fake_pam();
    assert_eq!(flags, PAM_SILENT | PAM_DISALLOW_NULL_AUTHTOK);
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn fake_ok_pam_setcred(_pamh: *mut PamHandle, _flags: c_int) -> c_int {
    enter_fake_pam();
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn fake_ok_pam_session(_pamh: *mut PamHandle, _flags: c_int) -> c_int {
    enter_fake_pam();
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must pass a `pamh` returned by `fake_ok_pam_start` at most once and
/// serialize calls under `PAM_LOCK`.
unsafe extern "C" fn fake_ok_pam_end(pamh: *mut PamHandle, _status: c_int) -> c_int {
    enter_fake_pam();
    FAKE_END_CALLS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: `pamh` came from `Box::into_raw` in `fake_ok_pam_start` and is freed once here.
    unsafe {
        drop(Box::from_raw(pamh.cast::<FakePamState>()));
    }
    leave_fake_pam();
    PAM_SUCCESS
}

/// # Safety
/// No pointer preconditions; ignores `_pamh` and returns a static NUL-terminated string.
unsafe extern "C" fn fake_ok_pam_strerror(_pamh: *mut PamHandle, _errnum: c_int) -> *const c_char {
    c"Authentication failure".as_ptr()
}

static FAKE_OK_LIB: PamLibrary = PamLibrary {
    pam_start: fake_ok_pam_start,
    pam_set_item: Some(fake_ok_pam_set_item),
    pam_fail_delay: Some(fake_ok_pam_fail_delay),
    pam_authenticate: fake_ok_pam_authenticate,
    pam_acct_mgmt: fake_ok_pam_acct_mgmt,
    pam_setcred: fake_ok_pam_setcred,
    pam_open_session: fake_ok_pam_session,
    pam_close_session: fake_ok_pam_session,
    pam_getenvlist: None,
    pam_end: fake_ok_pam_end,
    pam_strerror: fake_ok_pam_strerror,
};

#[test]
fn concurrent_libpam_calls_and_implicit_drops_are_strictly_serialized_under_pam_lock() {
    FAKE_OVERLAP_DETECTED.store(false, Ordering::SeqCst);
    let before_ends = FAKE_END_CALLS.load(Ordering::SeqCst);

    const THREADS: usize = 4;
    const ITERS: usize = 4;
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut joins = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let b = Arc::clone(&barrier);
        joins.push(thread::spawn(move || {
            // Each thread uses a distinct `LibPamSessionBackend` instance to
            // prove serialization uses the process-wide `PAM_LOCK` (SB9).
            let backend = LibPamSessionBackend::with_library(&FAKE_OK_LIB);
            b.wait();
            for _ in 0..ITERS {
                let mut h = backend
                    .start(
                        "wprs-web",
                        "alice",
                        ZeroizingBytes::from_bytes(b"good-pass"),
                    )
                    .unwrap();
                backend.set_rhost(&mut h, "127.0.0.1").unwrap();
                backend.disable_fail_delay(&mut h);
                backend.authenticate(&mut h).unwrap();
                backend.clear_password(&mut h);
                backend.acct_mgmt(&mut h).unwrap();
                if tid % 2 == 0 {
                    // Explicit `end`.
                    backend.end(h, PAM_SUCCESS);
                } else {
                    // Implicit `Drop` must also acquire `PAM_LOCK` before `pam_end`.
                    drop(h);
                }
            }
        }));
    }
    for j in joins {
        j.join().unwrap();
    }

    assert!(
        !FAKE_OVERLAP_DETECTED.load(Ordering::SeqCst),
        "Concurrent libpam FFI call overlap detected (broken PAM_LOCK serialization)"
    );
    assert!(
        FAKE_END_CALLS.load(Ordering::SeqCst) >= before_ends + THREADS * ITERS,
        "Every started LibPamHandle must be ended exactly once"
    );
}

#[test]
fn verify_credentials_sets_rhost_flags_fail_delay_and_cleans_up_conv_errors() {
    FAKE_LAST_ITEM_TYPE.store(0, Ordering::SeqCst);
    FAKE_LAST_AUTH_FLAGS.store(0, Ordering::SeqCst);
    let fail_delay_before = FAKE_FAIL_DELAY_CALLS.load(Ordering::SeqCst);

    let backend = LibPamSessionBackend::with_library(&FAKE_OK_LIB);
    let ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 9));

    let ok = verify_credentials_with_backend(
        &backend,
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"good-pass"),
        Some(ip),
    )
    .unwrap();
    assert_eq!(ok, PamVerifyOutcome::Authenticated);
    assert_eq!(FAKE_LAST_ITEM_TYPE.load(Ordering::SeqCst), PAM_RHOST);
    assert_eq!(
        FAKE_LAST_AUTH_FLAGS.load(Ordering::SeqCst),
        PAM_SILENT | PAM_DISALLOW_NULL_AUTHTOK
    );
    assert!(FAKE_FAIL_DELAY_CALLS.load(Ordering::SeqCst) > fail_delay_before);

    let denied = verify_credentials_with_backend(
        &backend,
        "wprs-web",
        "alice",
        ZeroizingBytes::from_bytes(b"wrong-pass"),
        Some(ip),
    )
    .unwrap();
    assert_eq!(
        denied,
        PamVerifyOutcome::Denied("Authentication failure".to_string())
    );

    // Exercise `PamResponses` RAII early-return zeroization/deallocation when
    // an unsupported PAM message style appears after a password prompt.
    let conv_data = PamConvData {
        username: ZeroizingBytes::from_bytes(b"alice"),
        password: Some(ZeroizingBytes::from_bytes(b"secret-pw")),
    };
    let m0 = PamMessage {
        msg_style: PAM_PROMPT_ECHO_OFF,
        msg: c"Password:".as_ptr(),
    };
    let m1 = PamMessage {
        msg_style: 99,
        msg: c"Unsupported".as_ptr(),
    };
    let msgs: [*const PamMessage; 2] = [&raw const m0, &raw const m1];
    let mut resp_ptr: *mut PamResponse = ptr::null_mut();
    // SAFETY: `msgs`, `resp_ptr`, and `conv_data` are live for the callback.
    let rc = unsafe {
        pam_conversation_cb(
            2,
            msgs.as_ptr(),
            &raw mut resp_ptr,
            (&raw const conv_data).cast_mut().cast::<c_void>(),
        )
    };
    assert_eq!(rc, PAM_CONV_ERR);
    assert!(resp_ptr.is_null());
}
