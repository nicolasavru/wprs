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

use rustls::ClientConfig;
use rustls::NamedGroup;
use rustls::ProtocolVersion;
use rustls::RootCertStore;
use rustls_pki_types::ServerName;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio_rustls::TlsConnector;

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
fn load_tls_acceptor_accepts_valid_pem_extracts_sans_and_rejects_invalid() {
    let dir = temp_test_dir("valid");
    let (cert_pem, key_pem, cert_der) = test_pki::generate_ephemeral_localhost_pem();
    let (_, other_key_pem, _) = test_pki::generate_ephemeral_localhost_pem();

    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");
    let other_key_path = dir.join("other_key.pem");
    let empty_cert_path = dir.join("empty.pem");

    fs::write(&cert_path, &cert_pem).unwrap();
    fs::write(&key_path, &key_pem).unwrap();
    fs::write(&other_key_path, &other_key_pem).unwrap();
    fs::write(&empty_cert_path, "not a pem certificate\n").unwrap();

    let loaded = load_tls(&cert_path, &key_path).unwrap();
    assert_eq!(loaded.san_hosts, vec!["localhost", "127.0.0.1"]);
    assert_eq!(
        extract_cert_san_hosts(&cert_der),
        vec!["localhost", "127.0.0.1"]
    );
    assert!(load_tls_acceptor(&cert_path, &other_key_path).is_err());
    assert!(load_tls_acceptor(&empty_cert_path, &key_path).is_err());
    assert!(load_tls_acceptor(&dir.join("missing.pem"), &key_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn extract_cert_san_hosts_handles_truncated_and_malformed_der() {
    assert!(extract_cert_san_hosts(&CertificateDer::from(Vec::<u8>::new())).is_empty());
    assert!(extract_cert_san_hosts(&CertificateDer::from(vec![0x30, 0x82, 0x01])).is_empty());
    assert!(extract_cert_san_hosts(&CertificateDer::from(vec![0x30, 0x02, 0x30, 0x00])).is_empty());
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn tls_negotiates_tls13_with_pqc_x25519mlkem768() {
    let dir = temp_test_dir("pqc");
    let (cert_pem, key_pem, cert_der) = test_pki::generate_ephemeral_localhost_pem();
    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");
    fs::write(&cert_path, &cert_pem).unwrap();
    fs::write(&key_path, &key_pem).unwrap();

    let acceptor = load_tls_acceptor(&cert_path, &key_path).unwrap();

    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();
    let client_cfg = ClientConfig::builder_with_provider(tls_crypto_provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = TlsConnector::from(Arc::new(client_cfg));

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let server_task = tokio::spawn(async move { acceptor.accept(server_io).await });
    let client_stream = connector
        .connect(ServerName::try_from("localhost").unwrap(), client_io)
        .await
        .unwrap();
    let server_stream = server_task.await.unwrap().unwrap();

    let (_, server_conn) = server_stream.get_ref();
    let (_, client_conn) = client_stream.get_ref();
    assert_eq!(
        server_conn.protocol_version(),
        Some(ProtocolVersion::TLSv1_3)
    );
    assert_eq!(
        client_conn.protocol_version(),
        Some(ProtocolVersion::TLSv1_3)
    );
    assert_eq!(
        server_conn.negotiated_key_exchange_group().unwrap().name(),
        NamedGroup::X25519MLKEM768
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn tls_rejects_tls12_only_client_hello() {
    let dir = temp_test_dir("reject-tls12");
    let (cert_pem, key_pem, _) = test_pki::generate_ephemeral_localhost_pem();
    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");
    fs::write(&cert_path, &cert_pem).unwrap();
    fs::write(&key_path, &key_pem).unwrap();

    let acceptor = load_tls_acceptor(&cert_path, &key_path).unwrap();
    let (mut client_io, server_io) = tokio::io::duplex(16 * 1024);
    let server_task = tokio::spawn(async move { acceptor.accept(server_io).await });

    // Minimal valid TLS 1.2 ClientHello (legacy_version = 0x0303, cipher suite
    // TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 = 0xC02B, no TLS 1.3
    // supported_versions extension).
    let mut body = Vec::new();
    body.extend_from_slice(&[0x03, 0x03]); // client_version = TLS 1.2
    body.extend_from_slice(&[0x42; 32]); // random
    body.push(0); // session_id len
    body.extend_from_slice(&[0x00, 0x02, 0xC0, 0x2B]); // 1 TLS 1.2 cipher suite
    body.extend_from_slice(&[0x01, 0x00]); // compression: null
    body.extend_from_slice(&[0x00, 0x00]); // extensions len = 0

    let mut hs = Vec::new();
    hs.push(0x01); // HandshakeType::ClientHello
    let hs_len = body.len();
    hs.push(((hs_len >> 16) & 0xFF) as u8);
    hs.push(((hs_len >> 8) & 0xFF) as u8);
    hs.push((hs_len & 0xFF) as u8);
    hs.extend_from_slice(&body);

    let mut record = Vec::new();
    record.push(0x16); // ContentType::Handshake
    record.extend_from_slice(&[0x03, 0x01]); // record_version = TLS 1.0
    record.extend_from_slice(&(hs.len() as u16).to_be_bytes());
    record.extend_from_slice(&hs);

    client_io.write_all(&record).await.unwrap();
    let mut alert_buf = [0u8; 64];
    let n = client_io.read(&mut alert_buf).await.unwrap();
    // Server must emit a fatal TLS Alert record (0x15) and reject the handshake.
    assert!(n >= 7 && alert_buf[0] == 0x15 && alert_buf[5] == 0x02);
    assert!(server_task.await.unwrap().is_err());

    let _ = fs::remove_dir_all(&dir);
}
