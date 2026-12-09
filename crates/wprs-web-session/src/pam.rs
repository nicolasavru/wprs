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

//! Full Linux-PAM session lifecycle (`pam_start` -> `pam_set_item(PAM_RHOST)`
//! -> `pam_authenticate` -> `pam_acct_mgmt` -> `pam_setcred(ESTABLISH)` ->
//! `pam_open_session` -> `pam_getenvlist` -> `pam_close_session` ->
//! `pam_setcred(DELETE)` -> `pam_end`) via runtime `dlopen("libpam.so.0")`
//! with zero compile-time `-lpam` dependency.

use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_void;
use std::fmt;
use std::mem;
use std::ptr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::sync::atomic::compiler_fence;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use tracing::warn;

use crate::zeroize::ZeroizingBytes;

/// Error returned by an individual PAM C call with its raw PAM status code.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PamCallError {
    pub code: i32,
    pub message: String,
}

impl fmt::Display for PamCallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (code {})", self.message, self.code)
    }
}

impl std::error::Error for PamCallError {}

/// Categorized failure opening a PAM session so the server maps auth denials to
/// `AuthFailed` and infrastructure failures to `Error`.
#[derive(Debug)]
pub enum PamOpenError {
    AuthDenied(String),
    SystemError(anyhow::Error),
}

impl fmt::Display for PamOpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AuthDenied(reason) => write!(f, "Authentication denied: {reason}"),
            Self::SystemError(err) => write!(f, "PAM session error: {err}"),
        }
    }
}

impl std::error::Error for PamOpenError {}

/// Low-level PAM session operations abstracted for deterministic unit and
/// integration testing (including under Miri).
pub trait PamSessionBackend: Send + Sync + fmt::Debug {
    type Handle: Send + fmt::Debug;

    fn start(
        &self,
        service: &str,
        username: &str,
        password: ZeroizingBytes,
    ) -> Result<Self::Handle>;
    fn set_rhost(&self, handle: &mut Self::Handle, client_ip: &str) -> Result<(), PamCallError>;
    fn authenticate(&self, handle: &mut Self::Handle) -> Result<(), PamCallError>;
    fn clear_password(&self, handle: &mut Self::Handle);
    fn acct_mgmt(&self, handle: &mut Self::Handle) -> Result<(), PamCallError>;
    fn establish_cred(&self, handle: &mut Self::Handle) -> Result<(), PamCallError>;
    fn open_session(&self, handle: &mut Self::Handle) -> Result<(), PamCallError>;
    fn getenvlist(&self, handle: &mut Self::Handle) -> Vec<(String, String)>;
    fn close_session(&self, handle: &mut Self::Handle) -> Result<(), PamCallError>;
    fn delete_cred(&self, handle: &mut Self::Handle) -> Result<(), PamCallError>;
    fn end(&self, handle: Self::Handle, last_status: i32);
}

/// Active Linux-PAM session handle enforcing exact setup/rollback/teardown
/// sequencing and guaranteed cleanup on [`Drop`].
#[derive(Debug)]
pub struct ActivePamSession<B: PamSessionBackend> {
    backend: Arc<B>,
    handle: Option<B::Handle>,
}

impl<B: PamSessionBackend> ActivePamSession<B> {
    /// Executes the full PAM authentication and session open sequence:
    /// `start` -> `set_rhost` -> `authenticate` -> `clear_password` ->
    /// `acct_mgmt` -> `establish_cred` -> `open_session` -> `getenvlist`.
    ///
    /// Rolls back credentials and always calls `end` on any failure.
    pub fn open(
        backend: Arc<B>,
        service: &str,
        username: &str,
        password: ZeroizingBytes,
        client_ip: &str,
    ) -> Result<(Self, Vec<(String, String)>), PamOpenError> {
        if password.as_bytes().contains(&0) {
            return Err(PamOpenError::AuthDenied("Invalid credentials.".to_string()));
        }

        let mut handle = backend
            .start(service, username, password)
            .map_err(PamOpenError::SystemError)?;

        if let Err(err) = backend.set_rhost(&mut handle, client_ip) {
            backend.clear_password(&mut handle);
            backend.end(handle, err.code);
            return Err(PamOpenError::SystemError(anyhow!(
                "pam_set_item(PAM_RHOST) failed: {err}."
            )));
        }

        let auth_res = backend.authenticate(&mut handle);
        // Zeroize password immediately after `pam_authenticate`, regardless of
        // whether authentication succeeded or failed.
        backend.clear_password(&mut handle);
        if let Err(err) = auth_res {
            backend.end(handle, err.code);
            return Err(PamOpenError::AuthDenied(err.message));
        }

        if let Err(err) = backend.acct_mgmt(&mut handle) {
            backend.end(handle, err.code);
            return Err(PamOpenError::AuthDenied(err.message));
        }

        if let Err(err) = backend.establish_cred(&mut handle) {
            backend.end(handle, err.code);
            return Err(PamOpenError::SystemError(anyhow!(
                "pam_setcred(PAM_ESTABLISH_CRED) failed: {err}."
            )));
        }

        if let Err(err) = backend.open_session(&mut handle) {
            // Roll back established credentials before ending the PAM handle.
            let _ = backend.delete_cred(&mut handle);
            backend.end(handle, err.code);
            return Err(PamOpenError::SystemError(anyhow!(
                "pam_open_session failed: {err}."
            )));
        }

        let pam_env = backend.getenvlist(&mut handle);
        Ok((
            Self {
                backend,
                handle: Some(handle),
            },
            pam_env,
        ))
    }

    fn close_inner(&mut self) {
        let Some(mut handle) = self.handle.take() else {
            return;
        };
        let mut last_status = PAM_SUCCESS;
        if let Err(err) = self.backend.close_session(&mut handle) {
            warn!(error = %err, "pam_close_session failed during session teardown.");
            last_status = err.code;
        }
        if let Err(err) = self.backend.delete_cred(&mut handle) {
            warn!(error = %err, "pam_setcred(PAM_DELETE_CRED) failed during session teardown.");
            if last_status == PAM_SUCCESS {
                last_status = err.code;
            }
        }
        self.backend.end(handle, last_status);
    }

    /// Explicitly closes the PAM session (`pam_close_session` ->
    /// `pam_setcred(PAM_DELETE_CRED)` -> `pam_end`).
    pub fn close(mut self) {
        self.close_inner();
    }
}

impl<B: PamSessionBackend> Drop for ActivePamSession<B> {
    fn drop(&mut self) {
        self.close_inner();
    }
}

// Linux-PAM ABI constants from `<security/_pam_types.h>`.
const PAM_SUCCESS: c_int = 0;
const PAM_BUF_ERR: c_int = 5;
const PAM_CONV_ERR: c_int = 19;
const PAM_DISALLOW_NULL_AUTHTOK: c_int = 0x0001;
const PAM_ESTABLISH_CRED: c_int = 0x0002;
const PAM_DELETE_CRED: c_int = 0x0004;
const PAM_RHOST: c_int = 4;
const PAM_PROMPT_ECHO_OFF: c_int = 1;
const PAM_PROMPT_ECHO_ON: c_int = 2;
const PAM_ERROR_MSG: c_int = 3;
const PAM_TEXT_INFO: c_int = 4;
const MAX_PAM_CONV_MESSAGES: usize = 64;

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
type PamSetItemFn =
    unsafe extern "C" fn(pamh: *mut PamHandle, item_type: c_int, item: *const c_void) -> c_int;
type PamAuthenticateFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamAcctMgmtFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamSetcredFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamOpenSessionFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamCloseSessionFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamGetenvlistFn = unsafe extern "C" fn(pamh: *mut PamHandle) -> *mut *mut c_char;
type PamEndFn = unsafe extern "C" fn(pamh: *mut PamHandle, pam_status: c_int) -> c_int;
type PamStrerrorFn = unsafe extern "C" fn(pamh: *mut PamHandle, errnum: c_int) -> *const c_char;

struct PamLibrary {
    pam_start: PamStartFn,
    pam_set_item: PamSetItemFn,
    pam_authenticate: PamAuthenticateFn,
    pam_acct_mgmt: PamAcctMgmtFn,
    pam_setcred: PamSetcredFn,
    pam_open_session: PamOpenSessionFn,
    pam_close_session: PamCloseSessionFn,
    pam_getenvlist: Option<PamGetenvlistFn>,
    pam_end: PamEndFn,
    pam_strerror: PamStrerrorFn,
}

struct PamConvData {
    username: ZeroizingBytes,
    password: Option<ZeroizingBytes>,
}

fn c_alloc_cstr(bytes: &[u8]) -> *mut c_char {
    if bytes.contains(&0) {
        return ptr::null_mut();
    }
    let Some(alloc_len) = bytes.len().checked_add(1) else {
        return ptr::null_mut();
    };
    // SAFETY:
    // Operation: `libc::malloc(alloc_len)`.
    // Evidence: `alloc_len >= 1`; `malloc` returns null or a fresh writable
    // allocation of `alloc_len` bytes that Linux-PAM frees via C `free()`.
    let buf = unsafe { libc::malloc(alloc_len).cast::<u8>() };
    if buf.is_null() {
        return ptr::null_mut();
    }
    // SAFETY:
    // Operations: `ptr::copy_nonoverlapping` and `ptr::write`.
    // Evidence: `bytes.as_ptr()` is valid for reads of `bytes.len()` bytes;
    // `buf` is freshly allocated for `bytes.len() + 1` bytes and cannot overlap
    // `bytes`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
        buf.add(bytes.len()).write(0);
    }
    buf.cast::<c_char>()
}

/// # Safety
///
/// `responses` must be a `libc::calloc`-allocated array of at least `filled`
/// `PamResponse` entries whose non-null `resp` pointers are valid
/// NUL-terminated C strings allocated via `libc::malloc`. Ownership of
/// `responses` and its `resp` strings is consumed by this call.
unsafe fn free_pam_responses(responses: *mut PamResponse, filled: usize) {
    for j in 0..filled {
        // SAFETY: By `# Safety`, `responses` has at least `filled` entries and
        // `j < filled`.
        let entry = unsafe { &mut *responses.add(j) };
        if !entry.resp.is_null() {
            // SAFETY: By `# Safety`, `entry.resp` is a non-null NUL-terminated
            // `malloc` buffer exclusively owned here; volatile wipe zeroes
            // secret bytes before C `free()`.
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
    // SAFETY: By `# Safety`, `responses` was allocated by `libc::calloc` and is
    // freed exactly once here.
    unsafe { libc::free(responses.cast::<c_void>()) };
}

/// # Safety
///
/// Called by `libpam.so.0` during PAM transactions with `appdata_ptr` pointing
/// to a live, non-concurrently-mutated [`PamConvData`], `msg` pointing to
/// `num_msg` message pointers, and `resp` pointing to a writable out-pointer
/// that takes ownership of the `calloc`-allocated response array on
/// `PAM_SUCCESS`.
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

    // SAFETY: By `# Safety` and `LibPamHandle`'s field invariant, `appdata_ptr`
    // points to a live, aligned, initialized `PamConvData` allocated via
    // `Box::into_raw` that is not mutated concurrently during this PAM call.
    let data = unsafe { &*appdata_ptr.cast::<PamConvData>() };

    // SAFETY: `1 <= count <= MAX_PAM_CONV_MESSAGES`, so `calloc` byte count
    // cannot overflow; Linux-PAM frees the returned array on `PAM_SUCCESS`.
    let responses =
        unsafe { libc::calloc(count, mem::size_of::<PamResponse>()).cast::<PamResponse>() };
    if responses.is_null() {
        return PAM_BUF_ERR;
    }

    for i in 0..count {
        // SAFETY: By `# Safety`, `msg` holds `count` pointers and `i < count`.
        let message_ptr = unsafe { *msg.add(i) };
        if message_ptr.is_null() {
            // SAFETY: `responses` holds `i` entries populated by this loop.
            unsafe { free_pam_responses(responses, i) };
            return PAM_CONV_ERR;
        }
        // SAFETY: `message_ptr` was checked non-null and points to a valid
        // `PamMessage` provided by Linux-PAM.
        let style = unsafe { (*message_ptr).msg_style };
        let reply = match style {
            PAM_PROMPT_ECHO_OFF => {
                let Some(password) = &data.password else {
                    // Password was already wiped after `pam_authenticate`.
                    // SAFETY: `responses` holds `i` entries populated above.
                    unsafe { free_pam_responses(responses, i) };
                    return PAM_CONV_ERR;
                };
                let p = c_alloc_cstr(password.as_bytes());
                if p.is_null() {
                    // SAFETY: `responses` holds `i` entries populated above.
                    unsafe { free_pam_responses(responses, i) };
                    return PAM_BUF_ERR;
                }
                p
            },
            PAM_PROMPT_ECHO_ON => {
                let p = c_alloc_cstr(data.username.as_bytes());
                if p.is_null() {
                    // SAFETY: `responses` holds `i` entries populated above.
                    unsafe { free_pam_responses(responses, i) };
                    return PAM_BUF_ERR;
                }
                p
            },
            PAM_ERROR_MSG | PAM_TEXT_INFO => ptr::null_mut(),
            _ => {
                // SAFETY: `responses` holds `i` entries populated above.
                unsafe { free_pam_responses(responses, i) };
                return PAM_CONV_ERR;
            },
        };
        // SAFETY: `i < count` within the `calloc`-allocated `responses` array.
        unsafe {
            (*responses.add(i)).resp = reply;
            (*responses.add(i)).resp_retcode = 0;
        }
    }

    // SAFETY: `resp` is checked non-null and writable per Linux-PAM's contract.
    unsafe {
        *resp = responses;
    }
    PAM_SUCCESS
}

/// # Safety
///
/// `handle` must be a valid `dlopen` handle kept open for `'static`, and `T`
/// must match the exact C ABI function pointer signature of `symbol`.
unsafe fn resolve_pam_symbol<T: Copy>(handle: *mut c_void, symbol: &CStr) -> Result<T> {
    // SAFETY: `handle` is valid per `# Safety` and `symbol` is a valid C string.
    let sym = unsafe { libc::dlsym(handle, symbol.as_ptr()) };
    if sym.is_null() {
        bail!(
            "Failed to resolve symbol {:?} from libpam.so.0.",
            symbol.to_string_lossy()
        );
    }
    assert_eq!(
        mem::size_of::<T>(),
        mem::size_of::<*mut c_void>(),
        "Resolved C symbol target type must be pointer-sized."
    );
    // SAFETY: `sym` is non-null and by `# Safety`, `T` is the exact C function
    // pointer type for `symbol` on POSIX targets where `dlsym` returns code
    // pointers via `*mut c_void`.
    Ok(unsafe { mem::transmute_copy(&sym) })
}

fn load_pam_library() -> Result<&'static PamLibrary> {
    static LIB: OnceLock<Result<PamLibrary, String>> = OnceLock::new();
    let loaded = LIB.get_or_init(|| {
        // SAFETY: `c"libpam.so.0"` is a static NUL-terminated C string. The
        // returned handle is intentionally kept open for the process lifetime
        // so resolved function pointers stay valid for `'static`.
        let handle =
            unsafe { libc::dlopen(c"libpam.so.0".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err("Failed to dlopen libpam.so.0; install libpam.".to_string());
        }
        let result = (|| -> Result<PamLibrary> {
            // SAFETY: Each target function pointer type matches Linux-PAM's
            // `<security/pam_appl.h>` / `<security/_pam_types.h>` C ABI, and
            // `handle` remains loaded for `'static`.
            unsafe {
                Ok(PamLibrary {
                    pam_start: resolve_pam_symbol(handle, c"pam_start")?,
                    pam_set_item: resolve_pam_symbol(handle, c"pam_set_item")?,
                    pam_authenticate: resolve_pam_symbol(handle, c"pam_authenticate")?,
                    pam_acct_mgmt: resolve_pam_symbol(handle, c"pam_acct_mgmt")?,
                    pam_setcred: resolve_pam_symbol(handle, c"pam_setcred")?,
                    pam_open_session: resolve_pam_symbol(handle, c"pam_open_session")?,
                    pam_close_session: resolve_pam_symbol(handle, c"pam_close_session")?,
                    pam_getenvlist: resolve_pam_symbol(handle, c"pam_getenvlist").ok(),
                    pam_end: resolve_pam_symbol(handle, c"pam_end")?,
                    pam_strerror: resolve_pam_symbol(handle, c"pam_strerror")?,
                })
            }
        })();
        result.map_err(|err| err.to_string())
    });

    loaded.as_ref().map_err(|err| anyhow!("{err}"))
}

fn pam_error_string(lib: &PamLibrary, handle: *mut PamHandle, code: c_int) -> String {
    // SAFETY: `pam_strerror` accepts a live or null `pam_handle_t*` and returns
    // null or a library-owned NUL-terminated error message.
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

/// Parses a `"KEY=VALUE"` entry from `pam_getenvlist`.
pub(crate) fn parse_pam_env_entry(raw: &str) -> Option<(String, String)> {
    let (key, val) = raw.split_once('=')?;
    if key.is_empty() {
        return None;
    }
    Some((key.to_string(), val.to_string()))
}

/// Live `libpam.so.0` handle paired with its heap-pinned conversation data.
pub struct LibPamHandle {
    lib: &'static PamLibrary,
    // Safety invariant: `pamh` is either null (already ended) or a valid,
    // exclusively owned `pam_handle_t*` returned by `pam_start`.
    pamh: *mut PamHandle,
    // Safety invariant: `conv_data` is either null (already freed after
    // `pam_end`) or a live pointer allocated by `Box::into_raw` whose address
    // was registered as `PamConv::appdata_ptr` in `pam_start`.
    conv_data: *mut PamConvData,
}

impl fmt::Debug for LibPamHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LibPamHandle")
            .field("active", &(!self.pamh.is_null()))
            .finish()
    }
}

// SAFETY:
// `LibPamHandle` owns `pamh` and `conv_data` exclusively and exposes no shared
// interior mutation (`!Sync`). All `libpam` operations on `LibPamHandle` take
// `&mut self` or `self` by value (and `LibPamSessionBackend` serializes C calls
// with an internal mutex), so moving `LibPamHandle` across threads never causes
// concurrent access to `pamh` or `conv_data`.
unsafe impl Send for LibPamHandle {}

impl LibPamHandle {
    fn finish(&mut self, last_status: c_int) {
        if !self.pamh.is_null() {
            let pamh = mem::replace(&mut self.pamh, ptr::null_mut());
            // SAFETY: By `LibPamHandle`'s `pamh` invariant, `pamh` is a live
            // handle returned by `pam_start` and is ended exactly once here.
            // `conv_data` remains live until after `pam_end` returns.
            unsafe { (self.lib.pam_end)(pamh, last_status) };
        }
        if !self.conv_data.is_null() {
            let conv_data = mem::replace(&mut self.conv_data, ptr::null_mut());
            // SAFETY: `pamh` has already been ended above, so `libpam` can no
            // longer invoke `pam_conversation_cb`. `conv_data` was allocated
            // with `Box::into_raw` and is reconstructed and dropped once here.
            unsafe {
                drop(Box::from_raw(conv_data));
            }
        }
    }
}

impl Drop for LibPamHandle {
    fn drop(&mut self) {
        self.finish(PAM_SUCCESS);
    }
}

/// Production Linux-PAM session backend using runtime `dlopen("libpam.so.0")`.
///
/// Serializes C calls into `libpam.so.0` with a dedicated mutex so non-reentrant
/// PAM modules cannot race across concurrent login/teardown threads.
#[derive(Debug, Default)]
pub struct LibPamSessionBackend {
    pam_lock: Mutex<()>,
}

impl LibPamSessionBackend {
    fn check_rc(lib: &PamLibrary, pamh: *mut PamHandle, rc: c_int) -> Result<(), PamCallError> {
        if rc == PAM_SUCCESS {
            Ok(())
        } else {
            Err(PamCallError {
                code: rc,
                message: pam_error_string(lib, pamh, rc),
            })
        }
    }
}

impl PamSessionBackend for LibPamSessionBackend {
    type Handle = LibPamHandle;

    fn start(
        &self,
        service: &str,
        username: &str,
        password: ZeroizingBytes,
    ) -> Result<Self::Handle> {
        let lib = load_pam_library()?;
        let service_c =
            CString::new(service).context("PAM service name contains an interior NUL byte.")?;
        let user_c = CString::new(username).context("Username contains an interior NUL byte.")?;

        let conv_data_ptr = Box::into_raw(Box::new(PamConvData {
            username: ZeroizingBytes::from_bytes(username.as_bytes()),
            password: Some(password),
        }));
        let conv = PamConv {
            conv: pam_conversation_cb,
            appdata_ptr: conv_data_ptr.cast::<c_void>(),
        };

        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        let mut pamh: *mut PamHandle = ptr::null_mut();
        // SAFETY:
        // Operation: `(lib.pam_start)(service_c, user_c, &conv, &mut pamh)`.
        // Evidence: `service_c` and `user_c` are valid NUL-terminated C strings;
        // `conv` points to a valid `PamConv` referencing heap-pinned
        // `conv_data_ptr` (which stays live until after `pam_end`); `pamh` is a
        // writable out-pointer.
        let rc = unsafe {
            (lib.pam_start)(
                service_c.as_ptr(),
                user_c.as_ptr(),
                &raw const conv,
                &raw mut pamh,
            )
        };
        if rc != PAM_SUCCESS || pamh.is_null() {
            let msg = pam_error_string(lib, pamh, rc);
            if !pamh.is_null() {
                // SAFETY: `pamh` was initialized by `pam_start` and is ended once.
                unsafe { (lib.pam_end)(pamh, rc) };
            }
            // SAFETY: `pamh` is ended (or null), so `conv_data_ptr` is unreferenced
            // and can be reclaimed once via `Box::from_raw`.
            unsafe {
                drop(Box::from_raw(conv_data_ptr));
            }
            bail!("pam_start({service:?}) failed: {msg}.");
        }

        Ok(LibPamHandle {
            lib,
            pamh,
            conv_data: conv_data_ptr,
        })
    }

    fn set_rhost(&self, handle: &mut Self::Handle, client_ip: &str) -> Result<(), PamCallError> {
        let Ok(ip_c) = CString::new(client_ip) else {
            return Err(PamCallError {
                code: PAM_BUF_ERR,
                message: "Client IP contains an interior NUL byte.".to_string(),
            });
        };
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live per `LibPamHandle`'s invariant, and
        // `ip_c` is a NUL-terminated C string that Linux-PAM copies internally
        // for `PAM_RHOST`.
        let rc = unsafe {
            (handle.lib.pam_set_item)(handle.pamh, PAM_RHOST, ip_c.as_ptr().cast::<c_void>())
        };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn authenticate(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` and its `conv_data` are live and exclusively
        // accessed via `&mut handle`.
        let rc = unsafe { (handle.lib.pam_authenticate)(handle.pamh, PAM_DISALLOW_NULL_AUTHTOK) };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn clear_password(&self, handle: &mut Self::Handle) {
        if !handle.conv_data.is_null() {
            // SAFETY: `handle.conv_data` is live per `LibPamHandle`'s invariant
            // and `&mut handle` guarantees exclusive access (no concurrent PAM
            // callback is active).
            let data = unsafe { &mut *handle.conv_data };
            if let Some(mut pw) = data.password.take() {
                pw.clear();
            }
        }
    }

    fn acct_mgmt(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live and exclusively borrowed.
        let rc = unsafe { (handle.lib.pam_acct_mgmt)(handle.pamh, PAM_DISALLOW_NULL_AUTHTOK) };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn establish_cred(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live and exclusively borrowed.
        let rc = unsafe { (handle.lib.pam_setcred)(handle.pamh, PAM_ESTABLISH_CRED) };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn open_session(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live and exclusively borrowed.
        let rc = unsafe { (handle.lib.pam_open_session)(handle.pamh, 0) };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn getenvlist(&self, handle: &mut Self::Handle) -> Vec<(String, String)> {
        let Some(getenvlist_fn) = handle.lib.pam_getenvlist else {
            return Vec::new();
        };
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live; `pam_getenvlist` returns null or a
        // `malloc`-allocated NULL-terminated array of `malloc`-allocated C
        // strings that the caller must free with C `free()`.
        let list = unsafe { getenvlist_fn(handle.pamh) };
        if list.is_null() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut idx = 0usize;
        loop {
            // SAFETY: `list` is a NULL-terminated array allocated by Linux-PAM;
            // iteration stops at the terminating null pointer.
            let entry_ptr = unsafe { *list.add(idx) };
            if entry_ptr.is_null() {
                break;
            }
            // SAFETY: Each non-null element is a NUL-terminated C string
            // allocated by `libpam` and freed once immediately after reading.
            unsafe {
                let raw = CStr::from_ptr(entry_ptr).to_string_lossy();
                if let Some(pair) = parse_pam_env_entry(&raw) {
                    out.push(pair);
                }
                libc::free(entry_ptr.cast::<c_void>());
            }
            idx += 1;
        }
        // SAFETY: All elements were freed above; now free the outer array once.
        unsafe { libc::free(list.cast::<c_void>()) };
        out
    }

    fn close_session(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live and exclusively borrowed.
        let rc = unsafe { (handle.lib.pam_close_session)(handle.pamh, 0) };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn delete_cred(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        // SAFETY: `handle.pamh` is live and exclusively borrowed.
        let rc = unsafe { (handle.lib.pam_setcred)(handle.pamh, PAM_DELETE_CRED) };
        Self::check_rc(handle.lib, handle.pamh, rc)
    }

    fn end(&self, mut handle: Self::Handle, last_status: i32) {
        let _guard = self.pam_lock.lock().expect("PAM mutex poisoned.");
        handle.finish(last_status);
    }
}

#[cfg(test)]
#[path = "pam_tests.rs"]
mod tests;
