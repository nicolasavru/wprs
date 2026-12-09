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
use std::ffi::c_void;
use std::fs;
use std::mem;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::sync::atomic::compiler_fence;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use nix::unistd::Uid;
use nix::unistd::User;
use sha2::Digest;
use sha2::Sha256;
use subtle::ConstantTimeEq;

/// Minimum byte length enforced for `--token-file` secrets.
pub const MIN_TOKEN_BYTES: usize = 16;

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
    fn verify(&self, service: &str, username: &str, password: &str) -> Result<PamOutcome>;
}

/// Resolves the Unix account username of the current effective UID.
pub fn current_process_username() -> Result<String> {
    let uid = Uid::effective();
    let user = User::from_uid(uid)
        .context("Failed to look up current process UID in passwd database.")?
        .ok_or_else(|| anyhow!("No passwd entry found for current UID {uid}."))?;
    Ok(user.name)
}

/// Secret byte buffer zeroized in place before deallocation.
struct ZeroizingBytes(Vec<u8>);

impl ZeroizingBytes {
    fn from_str(s: &str) -> Self {
        Self(s.as_bytes().to_vec())
    }

    fn as_bytes(&self) -> &[u8] {
        &self.0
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
const PAM_SILENT: c_int = 0x8000;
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
type PamAuthenticateFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamAcctMgmtFn = unsafe extern "C" fn(pamh: *mut PamHandle, flags: c_int) -> c_int;
type PamEndFn = unsafe extern "C" fn(pamh: *mut PamHandle, pam_status: c_int) -> c_int;
type PamStrerrorFn = unsafe extern "C" fn(pamh: *mut PamHandle, errnum: c_int) -> *const c_char;

struct PamLibrary {
    pam_start: PamStartFn,
    pam_authenticate: PamAuthenticateFn,
    pam_acct_mgmt: PamAcctMgmtFn,
    pam_end: PamEndFn,
    pam_strerror: PamStrerrorFn,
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

/// SAFETY: Called by `libpam.so.0` during `pam_authenticate` with `appdata_ptr`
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

    // SAFETY: `count >= 1` and `count <= MAX_PAM_CONV_MESSAGES`, so `calloc`
    // size does not overflow; Linux-PAM frees the returned array with `free()`.
    let responses =
        unsafe { libc::calloc(count, mem::size_of::<PamResponse>()).cast::<PamResponse>() };
    if responses.is_null() {
        return PAM_BUF_ERR;
    }

    for i in 0..count {
        // SAFETY: `msg` is guaranteed by Linux-PAM to hold `count` pointers.
        let message_ptr = unsafe { *msg.add(i) };
        if message_ptr.is_null() {
            // SAFETY: `responses` holds `i` initialized entries allocated via `malloc`.
            unsafe { free_pam_responses(responses, i) };
            return PAM_CONV_ERR;
        }
        // SAFETY: `message_ptr` is non-null and points to a valid `PamMessage`.
        let style = unsafe { (*message_ptr).msg_style };
        let reply = match style {
            PAM_PROMPT_ECHO_OFF => {
                let p = c_alloc_cstr(data.password.as_bytes());
                if p.is_null() {
                    // SAFETY: `responses` holds `i` initialized entries allocated via `malloc`.
                    unsafe { free_pam_responses(responses, i) };
                    return PAM_BUF_ERR;
                }
                p
            },
            PAM_PROMPT_ECHO_ON => {
                let p = c_alloc_cstr(data.username.as_bytes());
                if p.is_null() {
                    // SAFETY: `responses` holds `i` initialized entries allocated via `malloc`.
                    unsafe { free_pam_responses(responses, i) };
                    return PAM_BUF_ERR;
                }
                p
            },
            PAM_ERROR_MSG | PAM_TEXT_INFO => ptr::null_mut(),
            _ => {
                // SAFETY: `responses` holds `i` initialized entries allocated via `malloc`.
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

    // SAFETY: `resp` is non-null and writable per the Linux-PAM conv contract.
    unsafe {
        *resp = responses;
    }
    PAM_SUCCESS
}

/// SAFETY: `responses` must be a `calloc`-allocated array of at least `filled`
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

/// SAFETY: `handle` must be a valid `dlopen` handle kept open for `'static`,
/// and `T` must match the exact C ABI function pointer signature of `symbol`.
unsafe fn resolve_pam_symbol<T: Copy>(handle: *mut c_void, symbol: &CStr) -> Result<T> {
    // SAFETY: `handle` is valid and `symbol` is a valid NUL-terminated C string.
    let ptr = unsafe { libc::dlsym(handle, symbol.as_ptr()) };
    if ptr.is_null() {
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
    // SAFETY: `ptr` is non-null and the caller guarantees `T` is the exact C
    // function pointer type for `symbol` on a POSIX target where `dlsym`
    // returns function addresses as `*mut c_void`.
    Ok(unsafe { mem::transmute_copy(&ptr) })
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
                })
            }
        })();
        result.map_err(|err| err.to_string())
    });

    loaded.as_ref().map_err(|err| anyhow!("{err}"))
}

fn pam_error_string(lib: &PamLibrary, handle: *mut PamHandle, code: c_int) -> String {
    // SAFETY: `pam_strerror` accepts a valid or null `pam_handle_t*` and returns
    // a static/library-owned NUL-terminated description string (or null).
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

/// Linux-PAM verifier backed by runtime `dlopen("libpam.so.0")` with zero
/// compile-time `-lpam` dependency.
#[derive(Debug, Default)]
pub struct LinuxPamVerifier;

impl PamVerifier for LinuxPamVerifier {
    fn verify(&self, service: &str, username: &str, password: &str) -> Result<PamOutcome> {
        let lib = load_pam_library()?;
        let service_c =
            CString::new(service).context("PAM service name contains an interior NUL byte.")?;
        let user_c = CString::new(username).context("Username contains an interior NUL byte.")?;
        if password.contains('\0') {
            return Ok(PamOutcome::Denied("Invalid credentials.".to_string()));
        }

        let conv_data = PamConvData {
            username: ZeroizingBytes::from_str(username),
            password: ZeroizingBytes::from_str(password),
        };
        let conv = PamConv {
            conv: pam_conversation_cb,
            appdata_ptr: ptr::from_ref(&conv_data).cast_mut().cast::<c_void>(),
        };

        let mut handle: *mut PamHandle = ptr::null_mut();
        // SAFETY: `service_c`, `user_c`, and `conv` (plus `conv_data`) stay
        // alive and valid across the entire PAM transaction until `pam_end`.
        let start_rc =
            unsafe { (lib.pam_start)(service_c.as_ptr(), user_c.as_ptr(), &conv, &mut handle) };
        if start_rc != PAM_SUCCESS || handle.is_null() {
            if !handle.is_null() {
                // SAFETY: `handle` was initialized by `pam_start`.
                unsafe { (lib.pam_end)(handle, start_rc) };
            }
            bail!(
                "pam_start({service:?}) failed: {}.",
                pam_error_string(lib, ptr::null_mut(), start_rc)
            );
        }

        // SAFETY: `handle` is live and `conv`/`conv_data` remain valid while
        // `pam_authenticate` invokes `pam_conversation_cb`.
        let auth_rc = unsafe { (lib.pam_authenticate)(handle, PAM_SILENT) };
        let final_rc = if auth_rc == PAM_SUCCESS {
            // SAFETY: `handle` is live; verifies account validity/expiry.
            unsafe { (lib.pam_acct_mgmt)(handle, PAM_SILENT) }
        } else {
            auth_rc
        };
        let outcome = if final_rc == PAM_SUCCESS {
            PamOutcome::Authenticated
        } else {
            PamOutcome::Denied(pam_error_string(lib, handle, final_rc))
        };

        // SAFETY: `handle` was returned by `pam_start` and is ended exactly once.
        unsafe { (lib.pam_end)(handle, final_rc) };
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
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read --token-file {}.", path.display()))?;
        Self::from_secret(&raw, username)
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

/// Configured proxy authentication backend.
#[derive(Debug, Clone)]
pub enum Authenticator {
    Pam {
        expected_username: String,
        service: String,
        verifier: Arc<dyn PamVerifier>,
    },
    Token(TokenVerifier),
    None {
        username: String,
    },
    WorkerImplicit {
        username: String,
    },
    MultiUserPam,
}

impl Authenticator {
    /// Returns the public auth mode label.
    pub fn mode(&self) -> AuthModeKind {
        match self {
            Self::Pam { .. } | Self::MultiUserPam => AuthModeKind::Pam,
            Self::Token(_) => AuthModeKind::Token,
            Self::None { .. } => AuthModeKind::None,
            Self::WorkerImplicit { .. } => AuthModeKind::Worker,
        }
    }

    /// Returns `true` when requests require an active session cookie.
    pub fn requires_session(&self) -> bool {
        matches!(self, Self::Pam { .. } | Self::Token(_) | Self::MultiUserPam)
    }

    /// Returns the implicitly authenticated username when sessions are not
    /// required (`--auth=none` or `--worker-fd`).
    pub fn implicit_username(&self) -> Option<&str> {
        match self {
            Self::None { username } | Self::WorkerImplicit { username } => Some(username),
            Self::Pam { .. } | Self::Token(_) | Self::MultiUserPam => None,
        }
    }

    /// Derives the account key used for per-account login rate limiting.
    pub fn rate_limit_account_key<'a>(&self, submitted_username: Option<&'a str>) -> &'a str {
        match self {
            Self::Pam { .. } | Self::MultiUserPam => submitted_username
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
    /// process user *before* invoking PAM.
    pub async fn authenticate(
        &self,
        username: Option<String>,
        password: Option<String>,
        token: Option<String>,
    ) -> Result<LoginResult> {
        match self {
            Self::Pam {
                expected_username,
                service,
                verifier,
            } => {
                let Some(submitted_user) = username else {
                    return Ok(LoginResult::Rejected);
                };
                let Some(submitted_pass) = password else {
                    return Ok(LoginResult::Rejected);
                };
                if submitted_user.is_empty() || submitted_pass.is_empty() {
                    return Ok(LoginResult::Rejected);
                }
                // Single-user invariant: never invoke PAM for a different user.
                if !bool::from(
                    submitted_user
                        .as_bytes()
                        .ct_eq(expected_username.as_bytes()),
                ) {
                    return Ok(LoginResult::Rejected);
                }

                let verifier = Arc::clone(verifier);
                let service = service.clone();
                let expected = expected_username.clone();
                let outcome = tokio::task::spawn_blocking(move || {
                    verifier.verify(&service, &expected, &submitted_pass)
                })
                .await
                .context("PAM authentication worker task panicked.")??;

                match outcome {
                    PamOutcome::Authenticated => Ok(LoginResult::Authenticated {
                        username: expected_username.clone(),
                    }),
                    PamOutcome::Denied(_) => Ok(LoginResult::Rejected),
                }
            },
            Self::Token(verifier) => {
                let Some(submitted) = token else {
                    return Ok(LoginResult::Rejected);
                };
                if verifier.verify(&submitted) {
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
            Self::MultiUserPam => {
                bail!("Multi-user PAM login must be handled through MultiUserFrontEnd.");
            },
        }
    }
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
