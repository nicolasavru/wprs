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

#[test]
fn zeroize_slice_wipes_every_byte() {
    let mut data = *b"top-secret-password";
    zeroize_slice(&mut data);
    assert!(data.iter().all(|&b| b == 0));
}

#[test]
fn zeroizing_bytes_redacts_debug_and_clears_buffer() {
    let mut secret = ZeroizingBytes::from_string("s3cr3t-pass".to_string());
    assert_eq!(secret.as_bytes(), b"s3cr3t-pass");
    assert_eq!(secret.as_str(), Some("s3cr3t-pass"));
    assert!(!secret.is_empty());
    let dbg = format!("{secret:?}");
    assert!(!dbg.contains("s3cr3t"));
    assert!(dbg.contains("redacted"));

    secret.clear();
    assert!(secret.is_empty());
}
