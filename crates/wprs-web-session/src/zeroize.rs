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

//! Secret byte buffer that overwrites its contents with zeros before drop.

use std::fmt;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::atomic::compiler_fence;

/// Overwrites every byte in `buf` with `0` using volatile writes followed by a
/// sequentially consistent compiler fence so dead-store elimination cannot
/// remove the wipe.
pub fn zeroize_slice(buf: &mut [u8]) {
    for byte in buf {
        // SAFETY:
        // Operation: `ptr::write_volatile(byte, 0)`.
        // Contract: `byte` must be valid for writes, properly aligned, and not
        // aliased for the duration of the write.
        // Evidence: `byte` is an exclusive `&mut u8` yielded by iterating `&mut [u8]`,
        // which Rust's borrow rules guarantee is non-null, aligned, live, and unique.
        unsafe {
            ptr::write_volatile(byte, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Owned byte buffer holding sensitive credential material that is zeroized in
/// place on [`Drop`].
#[derive(Clone, Eq, PartialEq)]
pub struct ZeroizingBytes(Vec<u8>);

impl fmt::Debug for ZeroizingBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ZeroizingBytes(<redacted>)")
    }
}

impl ZeroizingBytes {
    /// Copies `bytes` into a new zeroizing buffer.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(bytes.to_vec())
    }

    /// Takes ownership of `vec` directly without extra copies.
    pub fn from_vec(vec: Vec<u8>) -> Self {
        Self(vec)
    }

    /// Takes ownership of `string`'s backing bytes without copying.
    pub fn from_string(string: String) -> Self {
        Self(string.into_bytes())
    }

    /// Copies UTF-8 `text` into a new zeroizing buffer.
    pub fn from_text(text: &str) -> Self {
        Self(text.as_bytes().to_vec())
    }

    /// Returns the stored bytes as a slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Returns the stored bytes as a UTF-8 string slice when valid UTF-8.
    pub fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.0).ok()
    }

    /// Returns `true` when the buffer contains no bytes.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Immediately overwrites all stored bytes with zeros and empties the buffer.
    pub fn clear(&mut self) {
        zeroize_slice(&mut self.0);
        self.0.clear();
    }
}

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        zeroize_slice(&mut self.0);
    }
}

#[cfg(test)]
#[path = "zeroize_tests.rs"]
mod tests;
