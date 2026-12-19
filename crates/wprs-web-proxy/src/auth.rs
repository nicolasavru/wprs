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

//! Authentication backends: single-user Linux-PAM via `dlopen("libpam.so.0")`,
//! constant-time shared token file, `--auth=none`, and supervisor worker mode.

use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::fs;
use std::mem;
use std::net::IpAddr;
use std::path::Path;
use std::ptr;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::sync::atomic::compiler_fence;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use http::HeaderMap;
use http::HeaderName;
use http::header;
use nix::unistd::Uid;
use nix::unistd::User;
use rand::TryRng;
use rand::rngs::SysRng;
use sha2::Digest;
use sha2::Sha256;
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use wprs_protocol::time::BootTime;

/// Minimum byte length enforced for `--token-file` secrets.
pub const MIN_TOKEN_BYTES: usize = 16;

/// Maximum concurrent in-flight blocking PAM transactions per proxy instance
/// so authentication bursts cannot exhaust Tokio's blocking thread pool.
pub const MAX_CONCURRENT_PAM_AUTHS: usize = 4;

/// Default randomized minimum response floor `(min_ms, max_ms)` enforced on
/// every PAM rejection outside `PAM_LOCK` to prevent username-enumeration
/// timing oracles while avoiding lock-held `pam_faildelay` sleeps.
pub const DEFAULT_PAM_FAILURE_DELAY_MS: (u64, u64) = (1_500, 2_500);

/// Configured authentication mode for the proxy.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum AuthModeKind {
    Pam,
    Token,
    None,
    Worker,
}

impl AuthModeKind {
    /// Returns the wire string exposed by `GET /api/auth/status`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pam => "pam",
            Self::Token => "token",
            Self::None => "none",
            Self::Worker => "worker",
        }
    }
}

/// Outcome returned by a [`PamVerifier`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum PamOutcome {
    Authenticated,
    Denied(String),
}

/// Abstraction over Linux-PAM authentication so tests verify all login paths
/// without real PAM credentials.
pub trait PamVerifier: Send + Sync + std::fmt::Debug {
    fn verify(
        &self,
        service: &str,
        username: &str,
        password: &str,
        remote_ip: Option<IpAddr>,
    ) -> Result<PamOutcome>;
}

/// Resolves the Unix account username of the current effective UID.
pub fn current_process_username() -> Result<String> {
    let uid = Uid::effective();
    let user = User::from_uid(uid)
        .context("Failed to look up current process UID in passwd database.")?
        .ok_or_else(|| anyhow!("No passwd entry found for current UID {uid}."))?;
    Ok(user.name)
}

/// Strips origin-scoped state-mutating headers (`Set-Cookie` and
/// `Clear-Site-Data`) that an unprivileged per-user worker must never inject
/// onto a shared proxy origin.
pub fn strip_worker_response_headers(headers: &mut HeaderMap) {
    headers.remove(header::SET_COOKIE);
    headers.remove(HeaderName::from_static("clear-site-data"));
}

/// Secret byte buffer zeroized in place before deallocation.
pub(crate) struct ZeroizingBytes(Vec<u8>);

impl ZeroizingBytes {
    pub(crate) fn from_string(s: String) -> Self {
        Self(s.into_bytes())
    }

    pub(crate) fn from_str(s: &str) -> Self {
        Self(s.as_bytes().to_vec())
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.0).ok()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Debug for ZeroizingBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<redacted>")
    }
}

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        for byte in &mut self.0 {
            // SAFETY: `byte` is a valid, aligned, exclusively borrowed `&mut u8`
            // inside `self.0`'s initialized buffer.
            unsafe {
                ptr::write_volatile(byte, 0);
            }
        }
        compiler_fence(Ordering::SeqCst);
    }
}

// Linux-PAM ABI constants from `<security/_pam_types.h>`.
const PAM_SUCCESS: c_int = 0;
const PAM_BUF_ERR: c_int = 5;
const PAM_CONV_ERR: c_int = 19;
const PAM_DISALLOW_NULL_AUTHTOK: c_int = 0x0001;
const PAM_SILENT: c_int = 0x8000;
const PAM_RHOST: c_int = 3;
const PAM_PROMPT_ECHO_OFF: c_int = 1;
const PAM_PROMPT_ECHO_ON: c_int = 2;
const PAM_ERROR_MSG: c_int = 3;
const PAM_TEXT_INFO: c_int = 4;
const MAX_PAM_CONV_MESSAGES: usize = 64;

/// Process-wide mutex serializing all `libpam.so.0` FFI calls because standard
/// PAM modules (`pam_unix`, `pam_sss`, `pam_krb5`, NSS helpers) are not
/// thread-safe.
static PAM_LOCK: Mutex<()> = Mutex::new(());

#[repr(C)]
struct PamHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct PamMessage {
    msg_style: c_int,
    msg: *const c_char,
}

#[repr(C)]
struct PamResponse {
    resp: *mut c_char,
    resp_retcode: c_int,
}

type PamConvFn = unsafe extern "C" fn(
    num_msg: c_int,
    msg: *const *const PamMessage,
    resp: *mut *mut PamResponse,
    appdata_ptr: *mut c_void,
) -> c_int;

#[repr(C)]
struct PamConv {
    conv: PamConvFn,
    appdata_ptr: *mut c_void,
}

type PamStartFn = unsafe extern "C" fn(
    service_name: *const c_char,
    user: *const c_char,
    pam_conversation: *const PamConv,
    pamh: *mut *mut PamHandle,
) -> c_int;
type PamAuthenticateFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamAcctMgmtFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamEndFn = unsafe extern "C" fn(pamh: *mut PamHandle, pam_status: c_int) -> c_int;
type PamStrerrorFn = unsafe extern "C" fn(pamh: *mut PamHandle, errnum: c_int) -> *const c_char;
type PamSetItemFn =
    unsafe extern "C" fn(pamh: *mut PamHandle, item_type: c_int, item: *const c_void) -> c_int;
type PamFailDelayFn = unsafe extern "C" fn(pamh: *mut PamHandle, usec: c_uint) -> c_int;

struct PamLibrary {
    pam_start: PamStartFn,
    pam_authenticate: PamAuthenticateFn,
    pam_acct_mgmt: PamAcctMgmtFn,
    pam_end: PamEndFn,
    pam_strerror: PamStrerrorFn,
    pam_set_item: Option<PamSetItemFn>,
    pam_fail_delay: Option<PamFailDelayFn>,
}

struct PamConvData {
    username: ZeroizingBytes,
    password: ZeroizingBytes,
}

fn c_alloc_cstr(bytes: &[u8]) -> *mut c_char {
    if bytes.contains(&0) {
        return ptr::null_mut();
    }
    let Some(alloc_len) = bytes.len().checked_add(1) else {
        return ptr::null_mut();
    };
    // SAFETY: `alloc_len >= 1`; `libc::malloc` returns either null or a freshly
    // allocated, writable buffer of `alloc_len` bytes that PAM modules free via
    // C `free()`.
    let buf = unsafe { libc::malloc(alloc_len).cast::<u8>() };
    if buf.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `bytes.as_ptr()` is valid for `bytes.len()` bytes, `buf` is
    // freshly allocated with `bytes.len() + 1` bytes and cannot overlap `bytes`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
        buf.add(bytes.len()).write(0);
    }
    buf.cast::<c_char>()
}

/// # Safety
/// `responses` must be a `calloc`-allocated array of at least `filled`
/// `PamResponse` entries whose non-null `resp` pointers are valid NUL-terminated
/// C strings allocated by `c_alloc_cstr` (`libc::malloc`).
unsafe fn free_pam_responses(responses: *mut PamResponse, filled: usize) {
    for j in 0..filled {
        // SAFETY: `j < filled` is in bounds of `responses`.
        let entry = unsafe { &mut *responses.add(j) };
        if !entry.resp.is_null() {
            // SAFETY: `entry.resp` is a valid writable NUL-terminated buffer
            // allocated by `c_alloc_cstr`; zeroize secret bytes before freeing.
            unsafe {
                let len = CStr::from_ptr(entry.resp).to_bytes().len();
                let bytes = entry.resp.cast::<u8>();
                for k in 0..len {
                    ptr::write_volatile(bytes.add(k), 0);
                }
                compiler_fence(Ordering::SeqCst);
                libc::free(entry.resp.cast::<c_void>());
            }
            entry.resp = ptr::null_mut();
        }
    }
    // SAFETY: `responses` was allocated by `libc::calloc`.
    unsafe { libc::free(responses.cast::<c_void>()) };
}

/// RAII owner for the `calloc`-allocated `PamResponse` array inside
/// [`pam_conversation_cb`], ensuring partial allocations are zeroized and freed
/// on any early return before ownership transfers to `libpam`.
struct PamResponses {
    // Safety invariant: when non-null, `ptr` points to a `calloc`-allocated
    // array of `capacity` `PamResponse` entries, the first `filled` of which
    // hold either null or `c_alloc_cstr`-allocated NUL-terminated strings.
    ptr: *mut PamResponse,
    capacity: usize,
    filled: usize,
}

impl PamResponses {
    fn new(count: usize) -> Option<Self> {
        // SAFETY: `count >= 1` and `count <= MAX_PAM_CONV_MESSAGES`, so `calloc`
        // size cannot overflow; `libpam` frees the returned array via `free()`.
        let ptr =
            unsafe { libc::calloc(count, mem::size_of::<PamResponse>()).cast::<PamResponse>() };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                capacity: count,
                filled: 0,
            })
        }
    }

    fn push(&mut self, reply: *mut c_char) {
        assert!(self.filled < self.capacity);
        // SAFETY: `self.filled < self.capacity` within the `calloc`-allocated array.
        unsafe {
            let slot = &mut *self.ptr.add(self.filled);
            slot.resp = reply;
            slot.resp_retcode = 0;
        }
        self.filled += 1;
    }

    fn into_raw(mut self) -> *mut PamResponse {
        let ptr = self.ptr;
        self.ptr = ptr::null_mut();
        self.filled = 0;
        ptr
    }
}

impl Drop for PamResponses {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` and `self.filled` satisfy the `PamResponses`
            // invariant and ownership has not been transferred to `libpam`.
            unsafe { free_pam_responses(self.ptr, self.filled) };
            self.ptr = ptr::null_mut();
            self.filled = 0;
        }
    }
}

/// # Safety
/// Called by `libpam.so.0` during `pam_authenticate` with `appdata_ptr`
/// pointing to a live [`PamConvData`] valid for the duration of the PAM call,
/// `msg` pointing to `num_msg` message pointers, and `resp` pointing to an out
/// pointer where Linux-PAM expects a `calloc`-allocated `PamResponse` array
/// whose ownership transfers to `libpam` on `PAM_SUCCESS`.
unsafe extern "C" fn pam_conversation_cb(
    num_msg: c_int,
    msg: *const *const PamMessage,
    resp: *mut *mut PamResponse,
    appdata_ptr: *mut c_void,
) -> c_int {
    if num_msg <= 0 || msg.is_null() || resp.is_null() || appdata_ptr.is_null() {
        return PAM_CONV_ERR;
    }
    let Ok(count) = usize::try_from(num_msg) else {
        return PAM_CONV_ERR;
    };
    if count > MAX_PAM_CONV_MESSAGES {
        return PAM_CONV_ERR;
    }

    // SAFETY: `appdata_ptr` was set to `&conv_data as *const PamConvData` in
    // `LinuxPamVerifier::verify` and remains alive and immutable for the entire
    // `pam_authenticate` call.
    let data = unsafe { &*appdata_ptr.cast::<PamConvData>() };

    let Some(mut responses) = PamResponses::new(count) else {
        return PAM_BUF_ERR;
    };

    for i in 0..count {
        // SAFETY: `msg` is guaranteed by Linux-PAM to hold `count` pointers.
        let message_ptr = unsafe { *msg.add(i) };
        if message_ptr.is_null() {
            return PAM_CONV_ERR;
        }
        // SAFETY: `message_ptr` is non-null and points to a valid `PamMessage`.
        let style = unsafe { (*message_ptr).msg_style };
        let reply = match style {
            PAM_PROMPT_ECHO_OFF => {
                let p = c_alloc_cstr(data.password.as_bytes());
                if p.is_null() {
                    return PAM_BUF_ERR;
                }
                p
            },
            PAM_PROMPT_ECHO_ON => {
                let p = c_alloc_cstr(data.username.as_bytes());
                if p.is_null() {
                    return PAM_BUF_ERR;
                }
                p
            },
            PAM_ERROR_MSG | PAM_TEXT_INFO => ptr::null_mut(),
            _ => return PAM_CONV_ERR,
        };
        responses.push(reply);
    }

    // SAFETY: `resp` is non-null and writable per the Linux-PAM conv contract.
    unsafe {
        *resp = responses.into_raw();
    }
    PAM_SUCCESS
}

/// # Safety
/// `handle` must be a valid `dlopen` handle kept open for `'static`, and `T`
/// must match the exact C ABI function pointer signature of `symbol`.
unsafe fn resolve_optional_pam_symbol<T: Copy>(handle: *mut c_void, symbol: &CStr) -> Option<T> {
    // SAFETY: `handle` is valid and `symbol` is a valid NUL-terminated C string.
    let ptr = unsafe { libc::dlsym(handle, symbol.as_ptr()) };
    if ptr.is_null() {
        return None;
    }
    assert_eq!(
        mem::size_of::<T>(),
        mem::size_of::<*mut c_void>(),
        "Resolved C symbol target type must be pointer-sized."
    );
    // SAFETY: `ptr` is non-null and the caller guarantees `T` is the exact C
    // function pointer type for `symbol` on a POSIX target where `dlsym`
    // returns function addresses as `*mut c_void`.
    Some(unsafe { mem::transmute_copy(&ptr) })
}

/// # Safety
/// `handle` must be a valid `dlopen` handle kept open for `'static`, and `T`
/// must match the exact C ABI function pointer signature of `symbol`.
unsafe fn resolve_pam_symbol<T: Copy>(handle: *mut c_void, symbol: &CStr) -> Result<T> {
    // SAFETY: Caller upholds `handle` validity and `T`'s exact C ABI signature.
    unsafe { resolve_optional_pam_symbol(handle, symbol) }.ok_or_else(|| {
        anyhow!(
            "Failed to resolve symbol {:?} from libpam.so.0.",
            symbol.to_string_lossy()
        )
    })
}

fn load_pam_library() -> Result<&'static PamLibrary> {
    static LIB: OnceLock<Result<PamLibrary, String>> = OnceLock::new();
    let loaded = LIB.get_or_init(|| {
        // SAFETY: `c"libpam.so.0"` is a valid static NUL-terminated C string.
        // The handle is intentionally never `dlclose`d so resolved function
        // pointers remain valid for `'static`.
        let handle =
            unsafe { libc::dlopen(c"libpam.so.0".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(
                "Failed to dlopen libpam.so.0; install libpam or select --auth=token/none."
                    .to_string(),
            );
        }
        let result = (|| -> Result<PamLibrary> {
            // SAFETY: Each target type matches Linux-PAM's `<security/pam_appl.h>`
            // C ABI signature, and `handle` stays open for the process lifetime.
            unsafe {
                Ok(PamLibrary {
                    pam_start: resolve_pam_symbol(handle, c"pam_start")?,
                    pam_authenticate: resolve_pam_symbol(handle, c"pam_authenticate")?,
                    pam_acct_mgmt: resolve_pam_symbol(handle, c"pam_acct_mgmt")?,
                    pam_end: resolve_pam_symbol(handle, c"pam_end")?,
                    pam_strerror: resolve_pam_symbol(handle, c"pam_strerror")?,
                    pam_set_item: resolve_optional_pam_symbol(handle, c"pam_set_item"),
                    pam_fail_delay: resolve_optional_pam_symbol(handle, c"pam_fail_delay"),
                })
            }
        })();
        result.map_err(|err| err.to_string())
    });

    loaded.as_ref().map_err(|err| anyhow!("{err}"))
}

/// # Safety
/// `handle` must be either null or a live `pam_handle_t*` returned by
/// `pam_start` that has not yet been passed to `pam_end`, and the caller must
/// hold `PAM_LOCK`.
unsafe fn pam_error_string(lib: &PamLibrary, handle: *mut PamHandle, code: c_int) -> String {
    // SAFETY: Caller guarantees `handle` is null or live and `PAM_LOCK` is held.
    let msg_ptr = unsafe { (lib.pam_strerror)(handle, code) };
    if msg_ptr.is_null() {
        format!("PAM error {code}")
    } else {
        // SAFETY: `msg_ptr` is non-null and NUL-terminated per Linux-PAM.
        unsafe { CStr::from_ptr(msg_ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// RAII wrapper around a live `pam_handle_t*` started by `pam_start`.
///
/// Holds a reference to the `PAM_LOCK` guard so `pam_end` always runs under the
/// same serialization lock and is never called when `pam_start` failed.
struct PamTransaction<'a> {
    lib: &'a PamLibrary,
    // Safety invariant: live `pam_handle_t*` from a successful `pam_start`,
    // ended exactly once in `Drop` while `_lock` is still held.
    handle: NonNull<PamHandle>,
    final_rc: c_int,
    _lock: &'a MutexGuard<'static, ()>,
}

impl<'a> PamTransaction<'a> {
    /// # Safety
    /// `conv` and the `PamConvData` referenced by `conv.appdata_ptr` must
    /// outlive the returned [`PamTransaction`].
    unsafe fn start(
        lib: &'a PamLibrary,
        lock: &'a MutexGuard<'static, ()>,
        service: &CStr,
        user: &CStr,
        conv: &PamConv,
    ) -> Result<Self> {
        let mut raw_handle: *mut PamHandle = ptr::null_mut();
        // SAFETY: `service` and `user` are NUL-terminated C strings, `conv`
        // outlives the transaction per caller contract, and `lock` serializes
        // `libpam` access.
        let start_rc =
            unsafe { (lib.pam_start)(service.as_ptr(), user.as_ptr(), conv, &mut raw_handle) };
        if start_rc != PAM_SUCCESS {
            // Do NOT call `pam_end` on a failed `pam_start`: Linux-PAM leaves
            // `*pamh` uninitialized or already freed on failure.
            // SAFETY: Null handle is valid for `pam_strerror` under `PAM_LOCK`.
            let err_msg = unsafe { pam_error_string(lib, ptr::null_mut(), start_rc) };
            bail!(
                "pam_start({:?}) failed: {err_msg}.",
                service.to_string_lossy()
            );
        }
        let Some(handle) = NonNull::new(raw_handle) else {
            bail!(
                "pam_start({:?}) returned PAM_SUCCESS with a null handle.",
                service.to_string_lossy()
            );
        };
        Ok(Self {
            lib,
            handle,
            final_rc: PAM_SUCCESS,
            _lock: lock,
        })
    }

    fn set_rhost(&self, rhost: &CStr) {
        if let Some(pam_set_item) = self.lib.pam_set_item {
            // SAFETY: `self.handle` is live, `PAM_RHOST` expects a NUL-terminated
            // `const char*` (copied internally by `libpam`), and `PAM_LOCK` is held.
            let _ = unsafe {
                pam_set_item(
                    self.handle.as_ptr(),
                    PAM_RHOST,
                    rhost.as_ptr().cast::<c_void>(),
                )
            };
        }
    }

    fn disable_fail_delay(&self) {
        if let Some(pam_fail_delay) = self.lib.pam_fail_delay {
            // SAFETY: `self.handle` is live and `PAM_LOCK` is held; setting
            // `usec = 0` prevents Linux-PAM's internal 2s failure sleep from
            // executing while holding `PAM_LOCK` (the proxy applies its own
            // randomized failure floor outside the lock).
            let _ = unsafe { pam_fail_delay(self.handle.as_ptr(), 0) };
        }
    }

    fn authenticate(&mut self) -> c_int {
        // SAFETY: `self.handle` is live, `conv`/`conv_data` outlive `self`,
        // and `PAM_LOCK` is held.
        let rc = unsafe {
            (self.lib.pam_authenticate)(
                self.handle.as_ptr(),
                PAM_SILENT | PAM_DISALLOW_NULL_AUTHTOK,
            )
        };
        self.final_rc = rc;
        rc
    }

    fn acct_mgmt(&mut self) -> c_int {
        // SAFETY: `self.handle` is live and `PAM_LOCK` is held.
        let rc = unsafe {
            (self.lib.pam_acct_mgmt)(self.handle.as_ptr(), PAM_SILENT | PAM_DISALLOW_NULL_AUTHTOK)
        };
        self.final_rc = rc;
        rc
    }

    fn error_string(&self, code: c_int) -> String {
        // SAFETY: `self.handle` is live and `PAM_LOCK` is held.
        unsafe { pam_error_string(self.lib, self.handle.as_ptr(), code) }
    }
}

impl Drop for PamTransaction<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from a successful `pam_start`, is ended
        // exactly once here, and `_lock` still holds `PAM_LOCK`.
        unsafe { (self.lib.pam_end)(self.handle.as_ptr(), self.final_rc) };
    }
}

/// Linux-PAM verifier backed by runtime `dlopen("libpam.so.0")` with zero
/// compile-time `-lpam` dependency.
#[derive(Debug, Default)]
pub struct LinuxPamVerifier;

impl PamVerifier for LinuxPamVerifier {
    fn verify(
        &self,
        service: &str,
        username: &str,
        password: &str,
        remote_ip: Option<IpAddr>,
    ) -> Result<PamOutcome> {
        let lib = load_pam_library()?;
        let service_c =
            CString::new(service).context("PAM service name contains an interior NUL byte.")?;
        let user_c = CString::new(username).context("Username contains an interior NUL byte.")?;
        if password.contains('\0') {
            return Ok(PamOutcome::Denied("Invalid credentials.".to_string()));
        }
        let rhost_c = remote_ip.and_then(|ip| CString::new(ip.to_string()).ok());

        let conv_data = PamConvData {
            username: ZeroizingBytes::from_str(username),
            password: ZeroizingBytes::from_str(password),
        };
        let conv = PamConv {
            conv: pam_conversation_cb,
            appdata_ptr: ptr::from_ref(&conv_data).cast_mut().cast::<c_void>(),
        };

        let pam_guard = PAM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outcome = {
            // SAFETY: `conv` and `conv_data` remain pinned on this stack frame
            // and live until after `txn` drops at the end of this block.
            let mut txn =
                unsafe { PamTransaction::start(lib, &pam_guard, &service_c, &user_c, &conv)? };
            if let Some(rhost) = rhost_c.as_deref() {
                txn.set_rhost(rhost);
            }
            txn.disable_fail_delay();

            let auth_rc = txn.authenticate();
            let final_rc = if auth_rc == PAM_SUCCESS {
                txn.acct_mgmt()
            } else {
                auth_rc
            };
            if final_rc == PAM_SUCCESS {
                PamOutcome::Authenticated
            } else {
                PamOutcome::Denied(txn.error_string(final_rc))
            }
        };
        drop(pam_guard);
        drop(conv_data);
        Ok(outcome)
    }
}

/// Constant-time token verifier storing only the SHA-256 digest of the token.
#[derive(Clone)]
pub struct TokenVerifier {
    expected_digest: [u8; 32],
    username: String,
}

impl std::fmt::Debug for TokenVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenVerifier")
            .field("username", &self.username)
            .field("expected_digest", &"<redacted>")
            .finish()
    }
}

impl TokenVerifier {
    /// Constructs a verifier from a raw secret string, enforcing
    /// [`MIN_TOKEN_BYTES`].
    pub fn from_secret(secret: &str, username: String) -> Result<Self> {
        let trimmed = secret.trim();
        if trimmed.len() < MIN_TOKEN_BYTES {
            bail!("Auth token must be at least {MIN_TOKEN_BYTES} bytes after trimming whitespace.");
        }
        let digest: [u8; 32] = Sha256::digest(trimmed.as_bytes()).into();
        Ok(Self {
            expected_digest: digest,
            username,
        })
    }

    /// Loads and validates a secret token from `--token-file`.
    pub fn from_file(path: &Path, username: String) -> Result<Self> {
        let raw = ZeroizingBytes::from_string(
            fs::read_to_string(path)
                .with_context(|| format!("Failed to read --token-file {}.", path.display()))?,
        );
        let text = raw
            .as_str()
            .context("--token-file contents must be valid UTF-8.")?;
        Self::from_secret(text, username)
    }

    /// Performs constant-time verification of `candidate`.
    pub fn verify(&self, candidate: &str) -> bool {
        let candidate_digest: [u8; 32] = Sha256::digest(candidate.trim().as_bytes()).into();
        bool::from(self.expected_digest.ct_eq(&candidate_digest))
    }

    /// Returns the Unix username associated with authenticated token sessions.
    pub fn username(&self) -> &str {
        &self.username
    }
}

/// Result of evaluating a `POST /api/login` submission.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum LoginResult {
    Authenticated { username: String },
    Rejected,
}

fn sample_failure_delay(range_ms: (u64, u64)) -> Duration {
    let (min_ms, max_ms) = range_ms;
    if max_ms == 0 {
        return Duration::ZERO;
    }
    if min_ms >= max_ms {
        return Duration::from_millis(min_ms);
    }
    let span = max_ms - min_ms + 1;
    let mut rand_bytes = [0u8; 8];
    let offset = if SysRng.try_fill_bytes(&mut rand_bytes).is_ok() {
        u64::from_le_bytes(rand_bytes) % span
    } else {
        span / 2
    };
    Duration::from_millis(min_ms.saturating_add(offset))
}

async fn enforce_failure_floor(started: BootTime, range_ms: (u64, u64)) {
    let target = sample_failure_delay(range_ms);
    let remaining = target.saturating_sub(started.elapsed());
    if !remaining.is_zero() {
        tokio::time::sleep(remaining).await;
    }
}

/// Configured proxy authentication backend.
#[derive(Debug, Clone)]
pub enum Authenticator {
    Pam {
        expected_username: String,
        service: String,
        verifier: Arc<dyn PamVerifier>,
        failure_delay_ms: (u64, u64),
        concurrency_limit: Arc<Semaphore>,
    },
    Token(TokenVerifier),
    None {
        username: String,
    },
    WorkerImplicit {
        username: String,
    },
}

impl Authenticator {
    /// Creates a single-user PAM [`Authenticator`] with default bounded
    /// concurrency and randomized failure floor (`1500..=2500 ms`).
    pub fn pam(expected_username: String, service: String, verifier: Arc<dyn PamVerifier>) -> Self {
        Self::pam_with_failure_delay(
            expected_username,
            service,
            verifier,
            DEFAULT_PAM_FAILURE_DELAY_MS,
        )
    }

    /// Creates a single-user PAM [`Authenticator`] with an explicit
    /// `(min_ms, max_ms)` rejection timing floor.
    pub fn pam_with_failure_delay(
        expected_username: String,
        service: String,
        verifier: Arc<dyn PamVerifier>,
        failure_delay_ms: (u64, u64),
    ) -> Self {
        Self::Pam {
            expected_username,
            service,
            verifier,
            failure_delay_ms,
            concurrency_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_PAM_AUTHS)),
        }
    }

    /// Returns the public auth mode label.
    pub fn mode(&self) -> AuthModeKind {
        match self {
            Self::Pam { .. } => AuthModeKind::Pam,
            Self::Token(_) => AuthModeKind::Token,
            Self::None { .. } => AuthModeKind::None,
            Self::WorkerImplicit { .. } => AuthModeKind::Worker,
        }
    }

    /// Returns `true` when requests require an active session cookie.
    pub fn requires_session(&self) -> bool {
        matches!(self, Self::Pam { .. } | Self::Token(_))
    }

    /// Returns the implicitly authenticated username when sessions are not
    /// required (`--auth=none` or `--worker-fd`).
    pub fn implicit_username(&self) -> Option<&str> {
        match self {
            Self::None { username } | Self::WorkerImplicit { username } => Some(username),
            Self::Pam { .. } | Self::Token(_) => None,
        }
    }

    /// Derives the account key used for per-account login rate limiting.
    pub fn rate_limit_account_key<'a>(&self, submitted_username: Option<&'a str>) -> &'a str {
        match self {
            Self::Pam { .. } => submitted_username
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("_empty"),
            Self::Token(_) => "__token__",
            Self::None { .. } | Self::WorkerImplicit { .. } => "__implicit__",
        }
    }

    /// Verifies credentials submitted to `POST /api/login`.
    ///
    /// In single-user PAM mode, rejects any username other than the current
    /// process user *before* invoking PAM while enforcing the same randomized
    /// failure floor across all rejections to eliminate username enumeration.
    pub(crate) async fn authenticate(
        &self,
        username: Option<String>,
        password: Option<ZeroizingBytes>,
        token: Option<ZeroizingBytes>,
        remote_ip: Option<IpAddr>,
    ) -> Result<LoginResult> {
        match self {
            Self::Pam {
                expected_username,
                service,
                verifier,
                failure_delay_ms,
                concurrency_limit,
            } => {
                let started = BootTime::now();
                let Some(submitted_user) = username else {
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                };
                let Some(submitted_pass) = password else {
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                };
                if submitted_user.is_empty() || submitted_pass.is_empty() {
                    drop(submitted_pass);
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                }
                // Single-user invariant: never invoke PAM for a different user.
                if !bool::from(
                    submitted_user
                        .as_bytes()
                        .ct_eq(expected_username.as_bytes()),
                ) {
                    drop(submitted_pass);
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                }

                let verifier = Arc::clone(verifier);
                let service = service.clone();
                let expected = expected_username.clone();
                let outcome = {
                    let _permit = concurrency_limit
                        .acquire()
                        .await
                        .context("PAM concurrency semaphore closed.")?;
                    tokio::task::spawn_blocking(move || {
                        let pass = submitted_pass.as_str().unwrap_or("");
                        let res = verifier.verify(&service, &expected, pass, remote_ip);
                        drop(submitted_pass);
                        res
                    })
                    .await
                    .context("PAM authentication worker task panicked.")??
                };

                match outcome {
                    PamOutcome::Authenticated => Ok(LoginResult::Authenticated {
                        username: expected_username.clone(),
                    }),
                    PamOutcome::Denied(_) => {
                        enforce_failure_floor(started, *failure_delay_ms).await;
                        Ok(LoginResult::Rejected)
                    },
                }
            },
            Self::Token(verifier) => {
                let Some(submitted) = token else {
                    return Ok(LoginResult::Rejected);
                };
                let matched = submitted
                    .as_str()
                    .is_some_and(|candidate| verifier.verify(candidate));
                drop(submitted);
                if matched {
                    Ok(LoginResult::Authenticated {
                        username: verifier.username().to_string(),
                    })
                } else {
                    Ok(LoginResult::Rejected)
                }
            },
            Self::None { username } | Self::WorkerImplicit { username } => {
                Ok(LoginResult::Authenticated {
                    username: username.clone(),
                })
            },
        }
    }
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
