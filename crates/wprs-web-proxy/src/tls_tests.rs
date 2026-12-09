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

use std::fs;
use std::path::PathBuf;

use super::*;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-proxy-tls-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
#[cfg_attr(miri, ignore)]
fn load_tls_acceptor_accepts_valid_pem_and_rejects_invalid_or_mismatched() {
    let dir = temp_test_dir("valid");
    let (cert_pem, key_pem, _) = test_pki::generate_ephemeral_localhost_pem();
    let (_, other_key_pem, _) = test_pki::generate_ephemeral_localhost_pem();

    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");
    let other_key_path = dir.join("other_key.pem");
    let empty_cert_path = dir.join("empty.pem");

    fs::write(&cert_path, &cert_pem).unwrap();
    fs::write(&key_path, &key_pem).unwrap();
    fs::write(&other_key_path, &other_key_pem).unwrap();
    fs::write(&empty_cert_path, "not a pem certificate\n").unwrap();

    assert!(load_tls_acceptor(&cert_path, &key_path).is_ok());
    assert!(load_tls_acceptor(&cert_path, &other_key_path).is_err());
    assert!(load_tls_acceptor(&empty_cert_path, &key_path).is_err());
    assert!(load_tls_acceptor(&dir.join("missing.pem"), &key_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}
