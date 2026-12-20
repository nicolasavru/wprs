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

use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use loom::sync::atomic::AtomicUsize;
use loom::thread;

use super::ActivePamSession;
use super::LibPamSessionBackend;
use super::PAM_CONV_ERR;
use super::PAM_DISALLOW_NULL_AUTHTOK;
use super::PAM_PROMPT_ECHO_OFF;
use super::PAM_PROMPT_ECHO_ON;
use super::PAM_RHOST;
use super::PAM_SILENT;
use super::PAM_SUCCESS;
use super::PamConv;
use super::PamHandle;
use super::PamLibrary;
use super::PamMessage;
use super::PamOpenError;
use super::PamResponse;
use super::PamSessionBackend;
use super::PamVerifyOutcome;
use super::verify_credentials_with_backend;
use crate::zeroize::ZeroizingBytes;

loom::lazy_static! {
    static ref LOOM_IN_PAM: AtomicUsize = AtomicUsize::new(0);
    static ref LOOM_LIVE_HANDLES: AtomicUsize = AtomicUsize::new(0);
    static ref LOOM_END_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ref LOOM_DELETE_CRED_CALLS: AtomicUsize = AtomicUsize::new(0);
}

struct LoomPamState {
    conv: PamConv,
}

fn enter_loom_pam() {
    let prev = LOOM_IN_PAM.fetch_add(1, Ordering::AcqRel);
    assert_eq!(
        prev, 0,
        "concurrent libpam FFI entry detected (PAM_LOCK serialization violated)"
    );
}

fn leave_loom_pam() {
    let prev = LOOM_IN_PAM.fetch_sub(1, Ordering::AcqRel);
    assert_eq!(prev, 1, "unbalanced libpam FFI exit");
}

/// # Safety
/// Caller must pass a valid readable `pam_conversation`, a writable `pamh`
/// out-pointer, and serialize calls under `PAM_LOCK`.
unsafe extern "C" fn loom_pam_start(
    _service: *const c_char,
    _user: *const c_char,
    pam_conversation: *const PamConv,
    pamh: *mut *mut PamHandle,
) -> c_int {
    enter_loom_pam();
    // SAFETY: Caller (`LibPamSessionBackend::start`) passes valid pointers.
    let conv = unsafe {
        PamConv {
            conv: (*pam_conversation).conv,
            appdata_ptr: (*pam_conversation).appdata_ptr,
        }
    };
    let state = Box::into_raw(Box::new(LoomPamState { conv }));
    // SAFETY: `pamh` is a writable out-pointer provided by `start`.
    unsafe {
        *pamh = state.cast::<PamHandle>();
    }
    LOOM_LIVE_HANDLES.fetch_add(1, Ordering::AcqRel);
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; `item` is only null-checked.
unsafe extern "C" fn loom_pam_set_item(
    _pamh: *mut PamHandle,
    item_type: c_int,
    item: *const c_void,
) -> c_int {
    enter_loom_pam();
    assert_eq!(item_type, PAM_RHOST);
    assert!(!item.is_null());
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn loom_pam_fail_delay(_pamh: *mut PamHandle, usec: c_uint) -> c_int {
    enter_loom_pam();
    assert_eq!(usec, 0);
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must pass a `pamh` returned by `loom_pam_start` (not yet passed to
/// `loom_pam_end`) and serialize calls under `PAM_LOCK`.
unsafe extern "C" fn loom_pam_authenticate(pamh: *mut PamHandle, flags: c_int) -> c_int {
    enter_loom_pam();
    assert_eq!(flags, PAM_SILENT | PAM_DISALLOW_NULL_AUTHTOK);
    // SAFETY: `pamh` was allocated in `loom_pam_start` and stays live until `loom_pam_end`.
    let state = unsafe { &*pamh.cast::<LoomPamState>() };

    let m0 = PamMessage {
        msg_style: PAM_PROMPT_ECHO_OFF,
        msg: c"Password:".as_ptr(),
    };
    let m1 = PamMessage {
        msg_style: PAM_PROMPT_ECHO_ON,
        msg: c"User:".as_ptr(),
    };
    let msgs: [*const PamMessage; 2] = [&raw const m0, &raw const m1];
    let mut resp_ptr: *mut PamResponse = ptr::null_mut();
    // SAFETY: `msgs`, `resp_ptr`, and `state.conv.appdata_ptr` are valid for this call.
    let conv_rc =
        unsafe { (state.conv.conv)(2, msgs.as_ptr(), &raw mut resp_ptr, state.conv.appdata_ptr) };
    let rc = if conv_rc != PAM_SUCCESS || resp_ptr.is_null() {
        PAM_CONV_ERR
    } else {
        // SAFETY: `resp_ptr` is a `calloc`-allocated array of 2 `PamResponse`s.
        let pw_ok = unsafe {
            let r0 = (*resp_ptr).resp;
            !r0.is_null() && CStr::from_ptr(r0).to_bytes() == b"good-pass"
        };
        // SAFETY: Free responses allocated by `pam_conversation_cb` just like `libpam`.
        unsafe {
            for i in 0..2 {
                let p = (*resp_ptr.add(i)).resp;
                if !p.is_null() {
                    libc::free(p.cast::<c_void>());
                }
            }
            libc::free(resp_ptr.cast::<c_void>());
        }
        if pw_ok { PAM_SUCCESS } else { 7 }
    };
    leave_loom_pam();
    rc
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn loom_pam_acct_mgmt(_pamh: *mut PamHandle, flags: c_int) -> c_int {
    enter_loom_pam();
    assert_eq!(flags, PAM_SILENT | PAM_DISALLOW_NULL_AUTHTOK);
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn loom_pam_setcred(_pamh: *mut PamHandle, flags: c_int) -> c_int {
    enter_loom_pam();
    if flags & super::PAM_DELETE_CRED != 0 {
        LOOM_DELETE_CRED_CALLS.fetch_add(1, Ordering::AcqRel);
    }
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn loom_pam_open_session_ok(_pamh: *mut PamHandle, _flags: c_int) -> c_int {
    enter_loom_pam();
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn loom_pam_open_session_fail(_pamh: *mut PamHandle, _flags: c_int) -> c_int {
    enter_loom_pam();
    leave_loom_pam();
    14
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh`.
unsafe extern "C" fn loom_pam_close_session(_pamh: *mut PamHandle, _flags: c_int) -> c_int {
    enter_loom_pam();
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must pass a `pamh` returned by `loom_pam_start` at most once and
/// serialize calls under `PAM_LOCK`.
unsafe extern "C" fn loom_pam_end(pamh: *mut PamHandle, _status: c_int) -> c_int {
    enter_loom_pam();
    let prev = LOOM_LIVE_HANDLES.fetch_sub(1, Ordering::AcqRel);
    assert!(prev >= 1, "double pam_end detected");
    LOOM_END_CALLS.fetch_add(1, Ordering::AcqRel);
    // SAFETY: `pamh` came from `Box::into_raw` in `loom_pam_start` and is freed once here.
    unsafe {
        drop(Box::from_raw(pamh.cast::<LoomPamState>()));
    }
    leave_loom_pam();
    PAM_SUCCESS
}

/// # Safety
/// Caller must serialize calls under `PAM_LOCK`; ignores `_pamh` and returns a
/// static NUL-terminated string.
unsafe extern "C" fn loom_pam_strerror(_pamh: *mut PamHandle, _errnum: c_int) -> *const c_char {
    enter_loom_pam();
    leave_loom_pam();
    c"Authentication failure".as_ptr()
}

static LOOM_OK_LIB: PamLibrary = PamLibrary {
    pam_start: loom_pam_start,
    pam_set_item: Some(loom_pam_set_item),
    pam_fail_delay: Some(loom_pam_fail_delay),
    pam_authenticate: loom_pam_authenticate,
    pam_acct_mgmt: loom_pam_acct_mgmt,
    pam_setcred: loom_pam_setcred,
    pam_open_session: loom_pam_open_session_ok,
    pam_close_session: loom_pam_close_session,
    pam_getenvlist: None,
    pam_end: loom_pam_end,
    pam_strerror: loom_pam_strerror,
};

static LOOM_FAIL_OPEN_LIB: PamLibrary = PamLibrary {
    pam_start: loom_pam_start,
    pam_set_item: Some(loom_pam_set_item),
    pam_fail_delay: Some(loom_pam_fail_delay),
    pam_authenticate: loom_pam_authenticate,
    pam_acct_mgmt: loom_pam_acct_mgmt,
    pam_setcred: loom_pam_setcred,
    pam_open_session: loom_pam_open_session_fail,
    pam_close_session: loom_pam_close_session,
    pam_getenvlist: None,
    pam_end: loom_pam_end,
    pam_strerror: loom_pam_strerror,
};

#[test]
fn loom_libpam_concurrent_verify_and_implicit_drop_serialized() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let t1 = thread::spawn(|| {
            // Distinct `LibPamSessionBackend` instance proves serialization uses
            // process-wide `PAM_LOCK`, not per-backend state.
            let backend = LibPamSessionBackend::with_library(&LOOM_OK_LIB);
            let h = backend
                .start(
                    "wprs-web",
                    "alice",
                    ZeroizingBytes::from_bytes(b"good-pass"),
                )
                .unwrap();
            // Implicit `Drop` must acquire `PAM_LOCK` before calling `pam_end`.
            drop(h);
        });

        let backend = LibPamSessionBackend::with_library(&LOOM_OK_LIB);
        let outcome = verify_credentials_with_backend(
            &backend,
            "wprs-web",
            "alice",
            ZeroizingBytes::from_bytes(b"good-pass"),
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
        )
        .unwrap();
        assert_eq!(outcome, PamVerifyOutcome::Authenticated);

        t1.join().unwrap();
        assert_eq!(LOOM_IN_PAM.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_LIVE_HANDLES.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_END_CALLS.load(Ordering::Acquire), 2);
    });
}

#[test]
fn loom_libpam_three_threads_open_close_denied_and_drop_serialized() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let t1 = thread::spawn(|| {
            let backend = Arc::new(LibPamSessionBackend::with_library(&LOOM_OK_LIB));
            let (session, _env) = ActivePamSession::open(
                backend,
                "wprs-web",
                "alice",
                ZeroizingBytes::from_bytes(b"good-pass"),
                "127.0.0.1",
            )
            .unwrap();
            session.close();
        });

        let t2 = thread::spawn(|| {
            let backend = LibPamSessionBackend::with_library(&LOOM_OK_LIB);
            let outcome = verify_credentials_with_backend(
                &backend,
                "wprs-web",
                "alice",
                ZeroizingBytes::from_bytes(b"wrong-pass"),
                None,
            )
            .unwrap();
            assert_eq!(
                outcome,
                PamVerifyOutcome::Denied("Authentication failure".to_string())
            );
        });

        let backend = LibPamSessionBackend::with_library(&LOOM_OK_LIB);
        let h = backend
            .start("wprs-web", "bob", ZeroizingBytes::from_bytes(b"good-pass"))
            .unwrap();
        drop(h);

        t1.join().unwrap();
        t2.join().unwrap();
        assert_eq!(LOOM_IN_PAM.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_LIVE_HANDLES.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_END_CALLS.load(Ordering::Acquire), 3);
    });
}

#[test]
fn loom_libpam_open_session_failure_rollback_races_concurrent_verify() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let t1 = thread::spawn(|| {
            let backend = Arc::new(LibPamSessionBackend::with_library(&LOOM_FAIL_OPEN_LIB));
            let err = ActivePamSession::open(
                backend,
                "wprs-web",
                "alice",
                ZeroizingBytes::from_bytes(b"good-pass"),
                "127.0.0.1",
            )
            .expect_err("open_session failure must roll back credentials and end handle");
            assert!(matches!(err, PamOpenError::SystemError(_)));
        });

        let backend = LibPamSessionBackend::with_library(&LOOM_OK_LIB);
        let outcome = verify_credentials_with_backend(
            &backend,
            "wprs-web",
            "alice",
            ZeroizingBytes::from_bytes(b"good-pass"),
            None,
        )
        .unwrap();
        assert_eq!(outcome, PamVerifyOutcome::Authenticated);

        t1.join().unwrap();
        assert_eq!(LOOM_IN_PAM.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_LIVE_HANDLES.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_END_CALLS.load(Ordering::Acquire), 2);
        assert_eq!(LOOM_DELETE_CRED_CALLS.load(Ordering::Acquire), 1);
    });
}

#[test]
fn loom_active_pam_session_send_and_drop_across_threads_serialized() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let backend = Arc::new(LibPamSessionBackend::with_library(&LOOM_OK_LIB));
        let (session, _env) = ActivePamSession::open(
            backend,
            "wprs-web",
            "alice",
            ZeroizingBytes::from_bytes(b"good-pass"),
            "127.0.0.1",
        )
        .unwrap();

        // Transfer `ActivePamSession` across threads (`Send`) so `Drop` tears
        // it down on a different thread while main thread calls `verify_credentials`.
        let dropper = thread::spawn(move || {
            drop(session);
        });

        let verify_backend = LibPamSessionBackend::with_library(&LOOM_OK_LIB);
        let outcome = verify_credentials_with_backend(
            &verify_backend,
            "wprs-web",
            "alice",
            ZeroizingBytes::from_bytes(b"good-pass"),
            None,
        )
        .unwrap();
        assert_eq!(outcome, PamVerifyOutcome::Authenticated);

        dropper.join().unwrap();
        assert_eq!(LOOM_IN_PAM.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_LIVE_HANDLES.load(Ordering::Acquire), 0);
        assert_eq!(LOOM_END_CALLS.load(Ordering::Acquire), 2);
        assert_eq!(LOOM_DELETE_CRED_CALLS.load(Ordering::Acquire), 1);
    });
}
